"""
GPT Pre-training Script
========================
完整的大模型预训练流程。

训练特性:
  - 混合精度训练 (BF16/FP16) — 通过 torch.amp 自动管理
  - 梯度累积 — 模拟更大的有效 batch size
  - 梯度裁剪 — 防止梯度爆炸
  - 学习率调度 — Cosine Decay with Linear Warmup
  - 权重衰减 — AdamW 优化器对权重矩阵施加 L2 正则化
  - 训练日志 — TensorBoard / WandB
  - Checkpoint — 定期保存和自动清理
  - 分布式训练 — PyTorch DDP 多 GPU 数据并行
  - 梯度检查点 — 以计算换显存

训练流程:
  准备数据 → 初始化模型 → 训练循环 → 保存模型
     ▲                        │
     └── 恢复 checkpoint ◄────┘

Usage:
    # 单 GPU 训练
    python train.py --config configs/pretrain.yaml

    # 多 GPU 训练 (DDP)
    torchrun --nproc_per_node=4 train.py --config configs/pretrain.yaml

    # 从 checkpoint 恢复训练
    python train.py --config configs/pretrain.yaml --resume checkpoints/step_10000
"""

import os
# 减少 PyTorch CUDA 显存碎片 (必须在 import torch 之前设置)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import yaml

from model import GPTConfig, GPTForCausalLM
# 原 .bin 数据集保留注释，改为使用流式原始文本数据集
# from data import PretrainDataset, create_dataloader
from data import StreamingTextDataset, create_dataloader
from tokenizer import GPTTokenizer


# ══════════════════════════════════════════════════════════════════════════════
# 训练配置
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainConfig:
    """训练超参数配置。
    
    所有训练相关的超参数均在此定义，可通过 YAML 文件加载。
    参数按功能分组，每个参数均有详细说明。
    """

    # ── 数据路径 ──
    # train_data_path: str = "data/train.bin"
    train_data_path: str = "data/train_split.txt"
    """训练数据路径 (直接读取原始 .txt / .jsonl 文件)。"""
    
    val_data_path: Optional[str] = None
    """验证数据路径 (直接读取原始 .txt / .jsonl 文件)。
    为 None 时禁用验证；配置了路径但文件不存在时会直接报错。"""
    
    tokenizer_path: str = "tokenizer_output"
    """分词器目录路径。"""

    text_key: str = "text"
    """JSONL 数据文件中的文本字段名。"""

    # ── 模型配置 ──
    model_config: str = "base"
    """模型规模预设: mini (~56M) / small (~344M) / base (~1.1B) / large (~5.9B)。"""
    
    vocab_size: int = 32000
    """词表大小，需与分词器一致。"""
    
    max_seq_len: int = 4096
    """最大训练序列长度。"""

    # ── 训练超参数 ──
    batch_size: int = 8
    """每个 GPU 的 micro batch size。
    有效 batch size = batch_size × gradient_accumulation_steps × num_gpus。"""
    
    gradient_accumulation_steps: int = 4
    """梯度累积步数。累积 N 个 micro batch 的梯度后再更新参数。
    等效于将 batch size 扩大 N 倍，但不增加显存占用。"""
    
    max_steps: int = 100000
    """最大训练步数 (一步 = 完成一次 optimizer 参数更新，而不是一次 micro-batch)。"""
    
    max_epochs: Optional[int] = None
    """最大训练 epoch 数，与 max_steps 二选一，先达到的为准。"""

    # ── 优化器 (AdamW) ──
    learning_rate: float = 3e-4
    """峰值学习率。warmup 结束后达到此值，然后开始衰减。"""
    
    min_learning_rate: float = 3e-5
    """最小学习率 (cosine decay 终点)。通常设为峰值的 1/10。"""
    
    weight_decay: float = 0.1
    """权重衰减系数 (仅对权重矩阵，不对 bias 和 norm 层)。"""
    
    beta1: float = 0.9
    """AdamW 一阶动量系数。"""
    
    beta2: float = 0.95
    """AdamW 二阶动量系数。LLM 训练常用 0.95 (比默认 0.999 更小)。"""
    
    eps: float = 1e-8
    """AdamW epsilon，防止除零。"""
    
    max_grad_norm: float = 1.0
    """全局梯度范数裁剪阈值。防止梯度爆炸。"""

    # ── 学习率调度 ──
    warmup_steps: int = 2000
    """线性预热步数。从 0 线性增长到 learning_rate。"""
    
    lr_scheduler: str = "cosine"
    """学习率调度策略: cosine / linear / constant。"""

    # ── 混合精度 ──
    dtype: str = "bfloat16"
    """训练精度: bfloat16 (推荐) / float16 / float32。
    BF16 比 FP16 有更大的指数范围，不容易溢出。"""
    
    compile_model: bool = False
    """是否使用 torch.compile (PyTorch 2.0+ 编译优化)。"""

    # ── 显存优化 ──
    gradient_checkpointing: bool = True
    """是否启用梯度检查点。减少约 60% 显存，增加约 30% 训练时间。"""

    # ── 保存与日志 ──
    output_dir: str = "output"
    """训练输出目录 (checkpoint、最终模型等)。"""
    
    save_steps: int = 5000
    """每 N 次参数更新保存一次 checkpoint。"""
    
    save_total_limit: int = 3
    """最多保留 N 个 checkpoint，自动删除最旧的。"""
    
    eval_steps: int = 1000
    """每 N 次参数更新在验证集上评估一次。"""
    
    log_steps: int = 10
    """每 N 次参数更新打印一次训练日志。"""

    num_workers: int = 2
    """DataLoader 数据加载进程数。CPU 核数充足时可提高到 4-8。"""
    
    logging_dir: str = "logs"
    """TensorBoard 日志目录。"""
    
    use_wandb: bool = False
    """是否使用 Weights & Biases 记录实验。"""
    
    wandb_project: str = "gpt-pretrain"
    """WandB 项目名称。"""
    
    wandb_run_name: Optional[str] = None
    """WandB run 名称。为 None 时自动生成。"""

    # ── 其他 ──
    seed: int = 42
    """随机种子，确保可重复性。"""

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        """从 YAML 配置文件加载训练配置。
        
        Args:
            path: YAML 文件路径
            
        Returns:
            TrainConfig 实例
        """
        with open(path, "r", encoding="utf-8") as f:
            config_dict = json.loads(json.dumps(yaml.safe_load(f)))
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered)


# ══════════════════════════════════════════════════════════════════════════════
# 学习率调度器
# ══════════════════════════════════════════════════════════════════════════════

def get_lr(step: int, config: TrainConfig) -> float:
    """计算当前步的学习率 (带 warmup 的 cosine decay)。
    
    学习率变化曲线:
    
    lr ▲
       │        ╱‾‾‾‾╲
       │       ╱       ╲
       │      ╱         ╲
       │     ╱            ╲_____ min_lr
       │    ╱
       │   ╱
       │  ╱  ← warmup
       │ ╱
       └──────────────────────→ step
         0   warmup  ...  max_steps
    
    三个阶段:
    1. Warmup (0 ~ warmup_steps): 线性增长 0 → lr
    2. Decay (warmup_steps ~ max_steps): cosine/linear 衰减 lr → min_lr
    3. Tail (> max_steps): 保持 min_lr
    
    Args:
        step: 当前训练步数
        config: 训练配置
        
    Returns:
        float: 当前步的学习率
    """
    # 阶段 1: 线性预热
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps

    # 阶段 3: 超过最大步数
    if step >= config.max_steps:
        return config.min_learning_rate

    # 阶段 2: 衰减
    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)

    if config.lr_scheduler == "cosine":
        # Cosine Decay: lr 按余弦曲线平滑下降
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    elif config.lr_scheduler == "linear":
        # Linear Decay: lr 线性下降
        coeff = 1.0 - progress
    else:
        # Constant: 保持峰值学习率
        coeff = 1.0

    return config.min_learning_rate + coeff * (config.learning_rate - config.min_learning_rate)


# ══════════════════════════════════════════════════════════════════════════════
# 训练器
# ══════════════════════════════════════════════════════════════════════════════

class Trainer:
    """GPT 预训练器。
    
    管理整个训练生命周期:
      初始化 → 训练循环 → 评估 → Checkpoint → 保存最终模型
    
    支持:
      - 单 GPU 训练
      - 多 GPU 分布式训练 (DDP)
      - 混合精度 (AMP)
      - 梯度累积
      - 训练中断恢复
    """

    training_name = "GPT Pre-training"
    TOKENIZER_FILENAMES = {
        "added_tokens.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
    }

    def __init__(self, config: TrainConfig):
        self.config = config
        self.setup_distributed()
        self.setup_device()
        self.setup_seed()
        self.setup_model()
        self.setup_data()
        self.setup_optimizer()
        self.setup_logging()

        self.global_step = 0
        self.micro_step = 0
        self._micro_steps_in_update = 0
        self._accumulated_loss = None
        self.tokens_processed = 0
        self.best_val_loss = float("inf")
        self.start_time = time.time()

    # ── 初始化方法 ──────────────────────────────────────────────────────

    def setup_distributed(self):
        """初始化分布式训练环境 (DDP)。
        
        检测是否通过 torchrun 启动:
        - 是: 初始化 NCCL 进程组，获取 rank 和 world_size
        - 否: 单 GPU 模式，rank=0, world_size=1
        """
        self.ddp = int(os.environ.get("RANK", -1)) != -1
        if self.ddp:
            dist.init_process_group(backend="nccl")
            self.rank = dist.get_rank()
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.world_size = dist.get_world_size()
        else:
            self.rank = 0
            self.local_rank = 0
            self.world_size = 1
        self.is_master = self.rank == 0  # 只有 master 进程打印日志和保存

    def setup_device(self):
        """设置计算设备和混合精度上下文。"""
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")

        # 配置混合精度
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.train_dtype = dtype_map.get(self.config.dtype, torch.float32)
        self.use_amp = self.train_dtype != torch.float32

        if self.use_amp and self.device.type == "cuda":
            self.amp_ctx = torch.amp.autocast(device_type="cuda", dtype=self.train_dtype)
            # GradScaler 仅在 FP16 时需要 (BF16 范围足够大不需要)
            self.scaler = torch.amp.GradScaler("cuda", enabled=(self.train_dtype == torch.float16))
        else:
            self.amp_ctx = nullcontext()
            self.scaler = torch.amp.GradScaler("cuda", enabled=False)

        if self.is_master:
            print(f"[Trainer] Device: {self.device}, dtype: {self.config.dtype}, AMP: {self.use_amp}")

    def setup_seed(self):
        """设置随机种子 (每个 rank 使用不同种子确保数据多样性)。"""
        torch.manual_seed(self.config.seed + self.rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.config.seed + self.rank)

    def setup_model(self):
        """初始化模型，可选 torch.compile 和 DDP。"""
        # 通过工厂方法创建模型配置
        config_factory = {
            "mini": GPTConfig.mini,
            "small": GPTConfig.small,
            "base": GPTConfig.base,
            "large": GPTConfig.large,
        }
        model_config = config_factory[self.config.model_config]()
        model_config.vocab_size = self.config.vocab_size
        model_config.max_position_embeddings = self.config.max_seq_len
        model_config.gradient_checkpointing = self.config.gradient_checkpointing

        self.model = GPTForCausalLM(model_config)
        self.model.to(self.device)

        if self.is_master:
            n_params = self.model.get_num_params()
            n_params_non_emb = self.model.get_num_params(non_embedding=True)
            print(f"[Model] Config: {self.config.model_config}")
            print(f"[Model] Parameters: {n_params:,} ({n_params / 1e6:.1f}M)")
            print(f"[Model] Non-embedding parameters: {n_params_non_emb:,} ({n_params_non_emb / 1e6:.1f}M)")

        # torch.compile: 编译优化 (PyTorch 2.0+)
        if self.config.compile_model and hasattr(torch, "compile"):
            if self.is_master:
                print("[Model] Compiling model with torch.compile ...")
            self.model = torch.compile(self.model)

        # DDP 包裹 (多 GPU 训练时)
        if self.ddp:
            self.model = DDP(self.model, device_ids=[self.local_rank])

        # 保持对原始模型的引用 (用于保存权重等)
        self.raw_model = self.model.module if self.ddp else self.model

    def setup_data(self):
        """初始化训练集和验证集的 Dataset + DataLoader (直接读取原始文本文件)。"""
        # ── 原先读取 .bin 文件的逻辑 (保留注释) ──────────────────────────────
        # self.train_dataset = PretrainDataset(
        #     self.config.train_data_path,
        #     seq_len=self.config.max_seq_len,
        # )
        #
        # # DDP 模式下使用 DistributedSampler 确保每个 GPU 处理不同的数据
        # if self.ddp:
        #     self.train_sampler = DistributedSampler(
        #         self.train_dataset,
        #         num_replicas=self.world_size,
        #         rank=self.rank,
        #         shuffle=True,
        #         seed=self.config.seed,
        #     )
        #     shuffle = False  # Sampler 负责打乱
        # else:
        #     self.train_sampler = None
        #     shuffle = True
        #
        # self.train_loader = DataLoader(
        #     self.train_dataset,
        #     batch_size=self.config.batch_size,
        #     shuffle=shuffle,
        #     sampler=self.train_sampler,
        #     num_workers=4,
        #     pin_memory=True,     # 锁页内存加速 CPU→GPU 传输
        #     drop_last=True,      # 丢弃最后不完整的 batch
        #     persistent_workers=True,
        # )
        #
        # # 验证集 (可选)
        # self.val_loader = None
        # if self.config.val_data_path and os.path.exists(self.config.val_data_path):
        #     val_dataset = PretrainDataset(
        #         self.config.val_data_path,
        #         seq_len=self.config.max_seq_len,
        #     )
        #     self.val_loader = DataLoader(
        #         val_dataset,
        #         batch_size=self.config.batch_size,
        #         shuffle=False,
        #         num_workers=2,
        #         pin_memory=True,
        #         drop_last=True,
        #     )
        #
        # if self.is_master:
        #     print(f"[Data] Train samples: {len(self.train_dataset):,}")
        #     if self.val_loader:
        #         print(f"[Data] Val samples: {len(val_dataset):,}")

        # ── 新逻辑: 直接流式读取原始数据文件并实时使用 GPTTokenizer 分词 ──────
        self.tokenizer = GPTTokenizer(self.config.tokenizer_path)
        self.train_sampler = None

        train_data_path = self._resolve_raw_data_path(self.config.train_data_path)
        if not os.path.exists(train_data_path):
            raise FileNotFoundError(
                f"训练数据文件不存在: '{self.config.train_data_path}'。\n"
                f"请确认以下任一操作:\n"
                f"  1) 先运行数据准备脚本生成切分文件: python scripts/prepare_data.py --input_files <你的语料> --train_tokenizer\n"
                f"  2) 或通过 --train_data_path 直接指定原始语料路径: python train.py --config configs/pretrain_mini.yaml --train_data_path <你的语料路径>"
            )

        self.train_dataset = StreamingTextDataset(
            file_paths=train_data_path,
            tokenizer=self.tokenizer,
            seq_len=self.config.max_seq_len,
            text_key=self.config.text_key,
            rank=self.rank,
            world_size=self.world_size,
        )

        train_workers = max(0, self.config.num_workers)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,       # IterableDataset 由内部按分片流式读取
            num_workers=train_workers,
            pin_memory=True,     # 锁页内存加速 CPU→GPU 传输
            drop_last=True,      # 丢弃最后不完整的 batch
            persistent_workers=train_workers > 0,
        )

        # 验证集 (可选)
        self.val_loader = None
        val_data_path = None
        if self.config.val_data_path:
            val_data_path = self._resolve_raw_data_path(self.config.val_data_path)
            if not os.path.exists(val_data_path):
                raise FileNotFoundError(
                    f"验证数据文件不存在: '{self.config.val_data_path}'。"
                    "如果不需要验证，请在配置中将 val_data_path 设为 null。"
                )

            val_dataset = StreamingTextDataset(
                file_paths=val_data_path,
                tokenizer=self.tokenizer,
                seq_len=self.config.max_seq_len,
                text_key=self.config.text_key,
                rank=self.rank,
                world_size=self.world_size,
            )
            val_workers = max(0, min(1, self.config.num_workers))
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=val_workers,
                pin_memory=True,
                drop_last=True,
                persistent_workers=val_workers > 0,
            )

        if self.is_master:
            print(f"[Data] Streaming raw text from: {train_data_path}")
            if self.val_loader is not None:
                print(f"[Data] Streaming val text from: {val_data_path}")

    @staticmethod
    def _resolve_raw_data_path(path: str) -> str:
        """解析原始数据文件路径：若默认 .txt 不存在，自动尝试同名的 .jsonl 文件。"""
        if os.path.exists(path):
            return path
        if path.endswith(".txt"):
            jsonl_path = path[:-4] + ".jsonl"
            if os.path.exists(jsonl_path):
                return jsonl_path
        return path

    def setup_optimizer(self):
        """初始化 AdamW 优化器，分离 weight decay 参数。
        
        Weight Decay 策略:
          - 权重矩阵 (2D 参数): 施加 weight_decay
          - bias、LayerNorm/RMSNorm 参数 (1D 参数): 不施加 weight_decay
        
        这是因为正则化应该作用于模型的"容量"参数（权重矩阵），
        而 bias 和 norm 参数不应该被正则化。
        """
        decay_params = []
        no_decay_params = []
        for name, param in self.raw_model.named_parameters():
            if not param.requires_grad:
                continue
            # 1D 参数 (bias, norm weight) 不做 weight decay
            if param.ndim == 1 or "bias" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        # 检查是否可用 fused AdamW (CUDA 优化版本)
        use_fused = (
            self.device.type == "cuda"
            and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        )

        self.optimizer = torch.optim.AdamW(
            optim_groups,
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
            fused=use_fused if use_fused else False,
        )

        if self.is_master:
            n_decay = sum(p.numel() for p in decay_params)
            n_no_decay = sum(p.numel() for p in no_decay_params)
            print(f"[Optimizer] AdamW (fused={use_fused})")
            print(f"[Optimizer] Decay params: {n_decay:,}, No-decay params: {n_no_decay:,}")

    def setup_logging(self):
        """初始化日志记录 (TensorBoard / WandB)。"""
        if not self.is_master:
            return

        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.logging_dir, exist_ok=True)

        # TensorBoard
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.config.logging_dir)
        except ImportError:
            self.writer = None
            print("[Logging] TensorBoard not available, skipping ...")

        # WandB
        if self.config.use_wandb:
            try:
                import wandb
                wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.wandb_run_name or f"gpt-{self.config.model_config}",
                    config=vars(self.config),
                )
            except ImportError:
                print("[Logging] WandB not available, skipping ...")

    # ── 训练循环 ────────────────────────────────────────────────────────

    def train(self):
        """主训练循环。
        
        流程:
          while step < max_steps:
              1. 获取 batch
              2. 更新学习率
              3. Forward + Backward (带梯度累积)
              4. 参数更新 (带梯度裁剪)
              5. 日志记录 (每 log_steps 步)
              6. 验证评估 (每 eval_steps 步)
              7. 保存 checkpoint (每 save_steps 步)
          保存最终模型
        """
        if self.is_master:
            print("=" * 70)
            print(f"  {self.training_name}")
            print("=" * 70)
            # 保存训练配置到输出目录
            config_save_path = os.path.join(self.config.output_dir, "train_config.json")
            with open(config_save_path, "w") as f:
                json.dump(vars(self.config), f, indent=2, default=str)

        self.model.train()
        epoch = 0
        data_iter = iter(self.train_loader)

        while self.global_step < self.config.max_steps:
            local_exhausted = False
            batch = None
            try:
                batch = next(data_iter)
            except StopIteration:
                local_exhausted = True

            # IterableDataset 的各 rank 分片大小可能不同。任一 rank 耗尽时，
            # 所有 rank 必须同时结束当前 epoch 并重建 iterator，否则 DDP 会失步。
            epoch_finished = self._any_rank_exhausted(local_exhausted)
            if epoch_finished:
                epoch += 1
                if self.config.max_epochs and epoch >= self.config.max_epochs:
                    break

                data_iter = iter(self.train_loader)
                local_exhausted = False
                try:
                    batch = next(data_iter)
                except StopIteration:
                    local_exhausted = True

                if self._any_rank_exhausted(local_exhausted):
                    raise RuntimeError(
                        "训练数据无法形成任何完整 batch。请确保每个 rank/worker 至少能分到 "
                        f"batch_size={self.config.batch_size} 条非空文本，并检查 num_workers 与 DDP 分片。"
                    )

                if self.is_master:
                    print(f"\n[Train] Epoch {epoch} started")

            if batch is None:
                raise RuntimeError("训练迭代器未产生 batch，请检查数据文件和 DataLoader 配置。")

            # 动态调整学习率
            lr = get_lr(self.global_step, self.config)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Forward + Backward (带梯度累积)。global_step 只在参数真正更新后递增。
            loss, did_update = self._train_step(batch)
            if not did_update:
                continue

            # 日志
            if (
                self.global_step == 1 or self.global_step % self.config.log_steps == 0
            ) and self.is_master:
                self._log_step(loss, lr, epoch)

            # 评估：所有 rank 都必须进入，否则后续 DDP 参数更新可能挂起。
            if (
                self.val_loader is not None
                and self.global_step % self.config.eval_steps == 0
            ):
                val_loss = self.evaluate()
                if self.is_master and math.isfinite(val_loss):
                    self._log_eval(val_loss)
                self.model.train()

            # 保存 checkpoint (方法内部包含 master 判断和 DDP barrier)
            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint()

        # 训练完成，保存最终模型
        self._distributed_barrier()
        if self.is_master:
            self.save_final_model()
            print("\n" + "=" * 70)
            print("  Training completed!")
            print("=" * 70)

        if self.ddp:
            self._distributed_barrier()
            dist.destroy_process_group()

    def _any_rank_exhausted(self, local_exhausted: bool) -> bool:
        """DDP 下返回任一 rank 是否已到达当前 epoch 末尾。"""
        if not self.ddp:
            return local_exhausted

        flag = torch.tensor(
            [int(local_exhausted)], dtype=torch.int32, device=self.device
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def _distributed_barrier(self):
        """DDP 同步点；单卡模式下为空操作。"""
        if self.ddp:
            dist.barrier()

    def _train_step(self, batch: dict) -> tuple[Optional[float], bool]:
        """单步训练 (含梯度累积和混合精度)。
        
        梯度累积工作原理:
          - 每个 micro step: 计算 loss / accum_steps，累积梯度
          - 每个 accum_steps: 裁剪梯度，更新参数，清零梯度
          
        DDP 优化:
          - 在累积期间禁用梯度同步 (model.no_sync())
          - 仅在最后一个 micro step 时同步梯度
        
        Args:
            batch: 包含 input_ids 和 labels 的字典
            
        Returns:
            (loss, did_update):
                loss 为完成参数更新时本次累积窗口的平均 loss；
                未完成累积时 loss 为 None。
        """
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # 判断本次 micro-step 是否完成一个梯度累积窗口。
        is_update_step = (
            self._micro_steps_in_update + 1
            >= self.config.gradient_accumulation_steps
        )

        # DDP: 中间步不同步梯度 (节省通信开销)
        maybe_no_sync = (
            self.model.no_sync()
            if (self.ddp and not is_update_step)
            else nullcontext()
        )

        with maybe_no_sync:
            with self.amp_ctx:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_logits=False,
                )
                # 将 loss 除以累积步数，确保梯度量级正确
                loss = outputs.loss / self.config.gradient_accumulation_steps

            # 反向传播 (通过 GradScaler 管理 FP16 的缩放)
            self.scaler.scale(loss).backward()

        self.micro_step += 1
        self._micro_steps_in_update += 1
        if self._accumulated_loss is None:
            self._accumulated_loss = outputs.loss.detach().clone()
        else:
            self._accumulated_loss = self._accumulated_loss + outputs.loss.detach()

        # 统计真实训练 token；SFT 的右侧 padding 不应计入吞吐量。
        if attention_mask is not None:
            local_tokens = attention_mask.sum().item()
        else:
            local_tokens = input_ids.numel()
        self.tokens_processed += int(local_tokens) * self.world_size

        if not is_update_step:
            return None, False

        # 累积完成后更新参数
        if self.config.max_grad_norm > 0:
            # 先 unscale 梯度 (FP16 需要)，然后裁剪
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm
            )

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)  # set_to_none 更高效

        logged_loss = (
            self._accumulated_loss / self._micro_steps_in_update
        ).item()
        self.global_step += 1
        self._micro_steps_in_update = 0
        self._accumulated_loss = None
        return logged_loss, True

    # ── 评估 ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self) -> float:
        """在所有 rank 的验证集分片上计算 token-weighted loss。

        Returns:
            float: 全局验证集平均 loss；没有有效 token 时返回 NaN。
        """
        if self.val_loader is None:
            return float("nan")

        self.model.eval()
        total_loss = torch.zeros((), dtype=torch.float64, device=self.device)
        total_valid_tokens = torch.zeros((), dtype=torch.float64, device=self.device)
        max_eval_batches = 100  # 每个 rank 最多评估 100 个 batch

        for num_batches, batch in enumerate(self.val_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            valid_tokens = (labels[..., 1:] != -100).sum().to(torch.float64)

            with self.amp_ctx:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_logits=False,
                )

            total_loss += outputs.loss.detach().to(torch.float64) * valid_tokens
            total_valid_tokens += valid_tokens

            if num_batches >= max_eval_batches:
                break

        if self.ddp:
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_valid_tokens, op=dist.ReduceOp.SUM)

        if total_valid_tokens.item() == 0:
            return float("nan")
        return (total_loss / total_valid_tokens).item()

    # ── 日志 ────────────────────────────────────────────────────────────

    def _log_step(self, loss: float, lr: float, epoch: int):
        """打印训练步的日志。"""
        elapsed = time.time() - self.start_time
        tokens_per_sec = self.tokens_processed / elapsed if elapsed > 0 else 0

        print(
            f"Step {self.global_step:>7d} | "
            f"Loss {loss:.4f} | "
            f"LR {lr:.2e} | "
            f"Tokens {self.tokens_processed:>12,} | "
            f"TPS {tokens_per_sec:>8,.0f} | "
            f"Epoch {epoch}"
        )

        if self.writer:
            self.writer.add_scalar("train/loss", loss, self.global_step)
            self.writer.add_scalar("train/lr", lr, self.global_step)
            self.writer.add_scalar("train/tokens_per_sec", tokens_per_sec, self.global_step)
            self.writer.add_scalar("train/tokens_processed", self.tokens_processed, self.global_step)

        if self.config.use_wandb:
            try:
                import wandb
                wandb.log({
                    "train/loss": loss,
                    "train/lr": lr,
                    "train/tokens_per_sec": tokens_per_sec,
                    "train/tokens_processed": self.tokens_processed,
                    "train/step": self.global_step,
                })
            except Exception:
                pass

    def _log_eval(self, val_loss: float):
        """打印验证评估日志。"""
        ppl = math.exp(min(val_loss, 20))  # 防止 overflow
        print(f"  → Val Loss: {val_loss:.4f} | Perplexity: {ppl:.2f}")

        if self.writer:
            self.writer.add_scalar("eval/loss", val_loss, self.global_step)
            self.writer.add_scalar("eval/perplexity", ppl, self.global_step)

    # ── Checkpoint ──────────────────────────────────────────────────────

    def save_checkpoint(self):
        """保存训练 checkpoint (包含模型权重、优化器状态、训练进度)。

        所有 rank 都进入此方法，但只有 master 写盘；前后 barrier 保证
        其他 rank 不会在 checkpoint 完成前继续推进训练。
        """
        self._distributed_barrier()
        if not self.is_master:
            self._distributed_barrier()
            return

        ckpt_dir = os.path.join(self.config.output_dir, "checkpoints", f"step_{self.global_step}")
        os.makedirs(ckpt_dir, exist_ok=True)

        checkpoint = {
            "global_step": self.global_step,
            "micro_step": self.micro_step,
            "step_unit": "optimizer_update",
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "tokens_processed": self.tokens_processed,
            "best_val_loss": self.best_val_loss,
            "model_state_dict": self.raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "config": vars(self.config),
        }

        torch.save(checkpoint, os.path.join(ckpt_dir, "trainer_state.pt"))
        self.raw_model.config.save_pretrained(ckpt_dir)

        print(f"  → Checkpoint saved to {ckpt_dir}")
        self._cleanup_checkpoints()
        self._distributed_barrier()

    def _cleanup_checkpoints(self):
        """保留最新的 N 个 checkpoint，删除旧的。"""
        ckpt_base = os.path.join(self.config.output_dir, "checkpoints")
        if not os.path.exists(ckpt_base):
            return

        ckpt_dirs = sorted(
            Path(ckpt_base).iterdir(),
            key=lambda p: p.stat().st_mtime,
        )

        while len(ckpt_dirs) > self.config.save_total_limit:
            oldest = ckpt_dirs.pop(0)
            shutil.rmtree(oldest)
            print(f"  → Removed old checkpoint: {oldest}")

    def resume_from_checkpoint(self, ckpt_path: str):
        """从 checkpoint 恢复训练状态。
        
        恢复内容: 模型权重、优化器状态、GradScaler 状态、训练步数。
        
        Args:
            ckpt_path: checkpoint 目录路径
        """
        ckpt_file = os.path.join(ckpt_path, "trainer_state.pt")
        checkpoint = torch.load(ckpt_file, map_location=self.device, weights_only=False)

        if checkpoint.get("step_unit") != "optimizer_update":
            raise ValueError(
                "该 checkpoint 来自旧版训练代码，global_step 是 micro-batch 计数，"
                "且旧 loss 存在重复 shift。为避免错误恢复，请使用修复后的代码重新训练。"
            )

        self.raw_model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.micro_step = checkpoint.get("micro_step", 0)
        self._micro_steps_in_update = 0
        self._accumulated_loss = None
        self.tokens_processed = checkpoint["tokens_processed"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        if self.is_master:
            print(f"[Trainer] Resumed from step {self.global_step} ({ckpt_path})")

    # ── 保存最终模型 ────────────────────────────────────────────────────

    def save_final_model(self):
        """保存最终的完整模型 (HuggingFace 风格格式)。
        
        输出目录 output/final_model/ 包含:
          config.json, model.safetensors, generation_config.json,
          tokenizer.json, tokenizer_config.json, special_tokens_map.json,
          README.md (Model Card)
        """
        final_dir = os.path.join(self.config.output_dir, "final_model")
        print(f"\n[Trainer] Saving final model to {final_dir} ...")

        # 保存模型权重 + config
        self.raw_model.save_pretrained(final_dir)

        # 仅复制分词器文件。tokenizer_path 可能直接指向模型目录，不能把其中的
        # config.json 或 model.safetensors 覆盖到刚训练完成的模型上。
        self._copy_tokenizer_files(self.config.tokenizer_path, final_dir)

        # 生成 README (Model Card)
        self._save_model_card(final_dir)

        print(f"[Trainer] Final model saved to {final_dir}")
        print(f"[Trainer] Output files:")
        for f in sorted(os.listdir(final_dir)):
            size = os.path.getsize(os.path.join(final_dir, f))
            print(f"  - {f} ({size:,} bytes)")

    @classmethod
    def _copy_tokenizer_files(cls, tokenizer_dir: str, output_dir: str):
        """把已知的 tokenizer 文件复制到最终模型目录。"""
        if not os.path.isdir(tokenizer_dir):
            return

        for fname in sorted(cls.TOKENIZER_FILENAMES):
            src = os.path.join(tokenizer_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(output_dir, fname))

    def _save_model_card(self, output_dir: str):
        """生成模型卡片 (Model Card README.md)。"""
        n_params = self.raw_model.get_num_params()
        config = self.raw_model.config

        card = f"""---
language:
  - zh
  - en
tags:
  - gpt
  - pretrained
  - causal-lm
license: apache-2.0
---

# GPT ({n_params / 1e6:.0f}M)

A decoder-only transformer language model pre-trained from scratch.

## Model Details

| Property | Value |
|---|---|
| Parameters | {n_params:,} |
| Hidden size | {config.hidden_size} |
| Layers | {config.num_hidden_layers} |
| Attention heads | {config.num_attention_heads} |
| KV heads (GQA) | {config.num_key_value_heads} |
| Vocabulary | {config.vocab_size:,} |
| Max sequence length | {config.max_position_embeddings} |
| Activation | SwiGLU |
| Normalization | RMSNorm |
| Position encoding | RoPE (θ={config.rope_theta}) |

## Training

- Tokens processed: {self.tokens_processed:,}
- Optimizer updates: {self.global_step:,}
- Micro-batches: {self.micro_step:,}
- Precision: {self.config.dtype}
"""
        with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
            f.write(card)


# ══════════════════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="GPT Pre-training")
    parser.add_argument("--config", type=str, default=None, help="YAML 配置文件路径")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint 路径 (恢复训练)")

    # 允许通过命令行覆盖配置中的常用参数
    parser.add_argument("--model_config", type=str, default=None)
    parser.add_argument("--train_data_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    # 加载配置
    if args.config:
        config = TrainConfig.from_yaml(args.config)
    else:
        config = TrainConfig()

    # 命令行参数覆盖
    for key in ["model_config", "train_data_path", "batch_size", "max_steps", "learning_rate", "output_dir"]:
        val = getattr(args, key, None)
        if val is not None:
            setattr(config, key, val)

    # 创建训练器并开始训练
    trainer = Trainer(config)
    if args.resume:
        trainer.resume_from_checkpoint(args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
