"""
GPT Instruction Fine-tuning (Supervised Fine-tuning)
====================================================
从项目预训练生成的 ``final_model`` 加载权重，在 instruction/response JSONL
数据上继续做因果语言建模。训练时只对 assistant 回复计算 loss。

Usage:
    python train_sft.py --config configs/sft_mini.yaml

    torchrun --nproc_per_node=4 train_sft.py --config configs/sft_mini.yaml

    python train_sft.py \
        --config configs/sft_mini.yaml \
        --pretrained_model_path output_mini/final_model \
        --train_data_path data/sft_train.jsonl
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from dataclasses import dataclass
from typing import Optional

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from data import StreamingInstructionDataset
from model import GPTForCausalLM
from tokenizer import GPTTokenizer
from train import TrainConfig, Trainer


@dataclass
class SFTConfig(TrainConfig):
    """指令微调配置。

    SFT 从已有预训练权重开始，因此无需重复配置 model_config。学习率使用
    比预训练低约一个数量级的值，避免破坏基座模型已有能力。
    """

    pretrained_model_path: str = "output_mini/final_model"
    """预训练产物目录，需包含 config.json 和 model.safetensors/pytorch_model.bin。"""

    tokenizer_path: Optional[str] = None
    """分词器目录。设为 null 时从 pretrained_model_path 读取。"""

    train_data_path: str = "data/sft_train.jsonl"
    """SFT 训练数据。"""

    val_data_path: Optional[str] = None
    """SFT 验证数据；null 表示关闭验证。"""

    max_seq_len: int = 2048
    """SFT 序列长度，不能超过预训练模型的 max_position_embeddings。"""

    batch_size: int = 2
    """每张 GPU 的 micro batch size。"""

    gradient_accumulation_steps: int = 8
    """梯度累积步数。"""

    max_steps: int = 2000
    """最大 optimizer 更新步数。"""

    max_epochs: Optional[int] = None
    """最大 epoch 数；与 max_steps 同时设置时先到者停止。"""

    learning_rate: float = 2e-5
    """SFT 峰值学习率，通常为 1e-5 到 5e-5。"""

    min_learning_rate: float = 2e-6
    """Cosine/Linear 衰减终点。"""

    warmup_steps: int = 50
    """线性 warmup 步数。"""

    output_dir: str = "output_sft"
    """Checkpoint、日志配置和 final_model 的输出目录。"""

    save_steps: int = 500
    """每 N 次 optimizer 更新保存 checkpoint。"""

    eval_steps: int = 100
    """每 N 次 optimizer 更新执行验证。"""

    log_steps: int = 10
    """每 N 次 optimizer 更新打印训练日志。"""

    logging_dir: str = "logs_sft"
    """TensorBoard 日志目录。"""

    num_workers: int = 2
    """DataLoader worker 数量。"""

    tokenizer_batch_size: int = 128
    """流式 SFT 数据每批 tokenization 的记录数。"""

    wandb_project: str = "gpt-sft"
    """WandB 项目名称。"""


class SFTTrainer(Trainer):
    """复用预训练 Trainer 的 DDP、AMP、梯度累积与 checkpoint 流程。"""

    training_name = "GPT Instruction Fine-tuning (SFT)"

    def setup_model(self):
        model_path = self.config.pretrained_model_path
        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"预训练模型目录不存在: '{model_path}'。"
                "请通过 --pretrained_model_path 指向 final_model 目录。"
            )

        try:
            self.model = GPTForCausalLM.from_pretrained(
                model_path, device=str(self.device)
            )
        except Exception as exc:
            raise RuntimeError(
                f"无法从 '{model_path}' 加载预训练模型。"
                "请确认目录中包含 config.json，以及 model.safetensors 或 pytorch_model.bin。"
            ) from exc

        if self.config.max_seq_len > self.model.config.max_position_embeddings:
            raise ValueError(
                f"SFT max_seq_len={self.config.max_seq_len} 超过模型的 "
                f"max_position_embeddings={self.model.config.max_position_embeddings}"
            )

        self.model.config.gradient_checkpointing = self.config.gradient_checkpointing
        # GPTModel 在构造时复制了该开关，仅在 config 上修改不会影响前向。
        self.model.model.gradient_checkpointing = self.config.gradient_checkpointing
        self.model.to(self.device)

        if self.is_master:
            n_params = self.model.get_num_params()
            print(f"[Model] Loaded pretrained checkpoint: {model_path}")
            print(f"[Model] Parameters: {n_params:,} ({n_params / 1e6:.1f}M)")
            print(
                f"[Model] Layers: {self.model.config.num_hidden_layers}, "
                f"hidden_size: {self.model.config.hidden_size}, "
                f"vocab_size: {self.model.config.vocab_size:,}"
            )

        if self.config.compile_model and hasattr(torch, "compile"):
            if self.is_master:
                print("[Model] Compiling model with torch.compile ...")
            self.model = torch.compile(self.model)

        if self.ddp:
            self.model = DDP(self.model, device_ids=[self.local_rank])

        self.raw_model = self.model.module if self.ddp else self.model

    def setup_data(self):
        tokenizer_path = self.config.tokenizer_path or self.config.pretrained_model_path
        self.tokenizer = GPTTokenizer(tokenizer_path)

        # 最终模型保存逻辑以目录为单位复制 tokenizer 文件。
        if os.path.isfile(tokenizer_path):
            self.config.tokenizer_path = os.path.dirname(tokenizer_path) or "."
        else:
            self.config.tokenizer_path = tokenizer_path

        model_config = self.raw_model.config
        if self.tokenizer.vocab_size != model_config.vocab_size:
            raise ValueError(
                "Tokenizer 与模型词表不一致: "
                f"tokenizer={self.tokenizer.vocab_size}, "
                f"model={model_config.vocab_size}"
            )

        # tokenizer 是特殊 token ID 的唯一事实来源，并同步到模型生成配置。
        model_config.bos_token_id = self.tokenizer.bos_token_id
        model_config.eos_token_id = self.tokenizer.eos_token_id
        model_config.pad_token_id = self.tokenizer.pad_token_id

        train_data_path = self._resolve_raw_data_path(self.config.train_data_path)
        if not os.path.exists(train_data_path):
            raise FileNotFoundError(
                f"SFT 训练数据不存在: '{self.config.train_data_path}'"
            )

        self.train_dataset = StreamingInstructionDataset(
            file_paths=train_data_path,
            tokenizer=self.tokenizer,
            max_seq_len=self.config.max_seq_len,
            batch_size=self.config.tokenizer_batch_size,
            rank=self.rank,
            world_size=self.world_size,
        )
        train_workers = max(0, self.config.num_workers)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=train_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=True,
            persistent_workers=train_workers > 0,
        )

        self.val_loader = None
        val_data_path = None
        if self.config.val_data_path:
            val_data_path = self._resolve_raw_data_path(self.config.val_data_path)
            if not os.path.exists(val_data_path):
                raise FileNotFoundError(
                    f"SFT 验证数据不存在: '{self.config.val_data_path}'"
                )

            val_dataset = StreamingInstructionDataset(
                file_paths=val_data_path,
                tokenizer=self.tokenizer,
                max_seq_len=self.config.max_seq_len,
                batch_size=self.config.tokenizer_batch_size,
                rank=self.rank,
                world_size=self.world_size,
            )
            val_workers = max(0, min(1, self.config.num_workers))
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=val_workers,
                pin_memory=self.device.type == "cuda",
                drop_last=False,
                persistent_workers=val_workers > 0,
            )

        if self.is_master:
            print(f"[Data] SFT train file: {train_data_path}")
            if val_data_path:
                print(f"[Data] SFT val file: {val_data_path}")
            print(
                f"[Data] max_seq_len={self.config.max_seq_len}, "
                f"workers={train_workers}"
            )

    def _save_model_card(self, output_dir: str):
        """生成 instruction-tuned 模型卡。"""
        config = self.raw_model.config
        n_params = self.raw_model.get_num_params()
        card = f"""---
language:
  - zh
  - en
tags:
  - gpt
  - instruction-tuned
  - supervised-fine-tuning
  - causal-lm
license: apache-2.0
---

# GPT ({n_params / 1e6:.0f}M) Instruction-Tuned

This model was initialized from `{self.config.pretrained_model_path}` and
supervised-fine-tuned on assistant responses.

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
| Position encoding | RoPE (theta={config.rope_theta}) |

## Training

- Training mode: Supervised Fine-tuning (SFT)
- Train tokens: {self.tokens_processed:,}
- Optimizer updates: {self.global_step:,}
- Micro-batches: {self.micro_step:,}
- Precision: {self.config.dtype}
- Peak learning rate: {self.config.learning_rate}
"""
        with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
            f.write(card)


def parse_args():
    parser = argparse.ArgumentParser(description="GPT Instruction Fine-tuning")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sft_mini.yaml",
        help="YAML 配置文件路径",
    )
    parser.add_argument("--resume", type=str, default=None, help="SFT checkpoint 路径")
    parser.add_argument("--pretrained_model_path", type=str, default=None)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--train_data_path", type=str, default=None)
    parser.add_argument("--val_data_path", type=str, default=None)
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"SFT 配置文件不存在: '{args.config}'")

    config = SFTConfig.from_yaml(args.config)

    for key in [
        "pretrained_model_path",
        "tokenizer_path",
        "train_data_path",
        "val_data_path",
        "max_seq_len",
        "batch_size",
        "gradient_accumulation_steps",
        "max_steps",
        "learning_rate",
        "output_dir",
    ]:
        value = getattr(args, key)
        if value is not None:
            if key == "val_data_path" and value.lower() in {"none", "null"}:
                value = None
            setattr(config, key, value)

    if config.learning_rate <= 0 or config.max_steps <= 0:
        raise ValueError("learning_rate 和 max_steps 必须大于 0")
    if config.batch_size <= 0 or config.gradient_accumulation_steps <= 0:
        raise ValueError("batch_size 和 gradient_accumulation_steps 必须大于 0")

    trainer = SFTTrainer(config)
    if args.resume:
        trainer.resume_from_checkpoint(args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
