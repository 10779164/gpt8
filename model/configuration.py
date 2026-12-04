"""
GPT Model Configuration
========================
定义 GPT 模型的全部超参数，参考 LLaMA-3 / Mistral / Qwen2 的架构设计。

本配置支持:
  - 序列化为 JSON (兼容 HuggingFace config.json 格式)
  - 从 JSON 反序列化加载
  - 多种预设规模 (mini / small / base / large)

架构特性 (通过配置控制):
  - RMSNorm (Pre-Normalization)
  - Rotary Position Embedding (RoPE) 旋转位置编码
  - SwiGLU 门控激活函数
  - Grouped Query Attention (GQA) 分组查询注意力
  - 可选 Flash Attention
  - 可选梯度检查点 (Gradient Checkpointing)

典型使用方式:
    >>> config = GPTConfig.base()          # 使用预设配置
    >>> config = GPTConfig(hidden_size=1024, num_hidden_layers=12)  # 自定义
    >>> config.save_pretrained("output/")  # 保存为 config.json
    >>> config = GPTConfig.from_pretrained("output/")  # 从文件加载
"""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class GPTConfig:
    """GPT 模型配置类。
    
    该类以 Python dataclass 形式定义模型的所有超参数，
    每个字段都对应模型架构中的一个可配置维度。

    属性分组说明:
        - 模型标识: model_type
        - 词表与嵌入: vocab_size, hidden_size, intermediate_size
        - Transformer 结构: num_hidden_layers, num_attention_heads, num_key_value_heads
        - 位置编码: max_position_embeddings, rope_theta
        - 正则化: rms_norm_eps, attention_dropout, hidden_dropout
        - 激活函数: hidden_act
        - 训练控制: initializer_range, tie_word_embeddings, use_cache
        - 加速选项: use_flash_attention, gradient_checkpointing
        - 特殊 token: bos_token_id, eos_token_id, pad_token_id
    """

    # ── 模型标识 ──────────────────────────────────────────────────────
    model_type: str = "gpt"
    """模型类型标识符，用于 HuggingFace 自动加载时识别模型架构。"""

    # ── 词表与嵌入维度 ────────────────────────────────────────────────
    vocab_size: int = 32000
    """词表大小。BPE 分词器训练后的 token 总数，包含所有特殊 token。
    常见设置: LLaMA=32000, GPT-2=50257, Qwen=151936。"""

    hidden_size: int = 2048
    """隐藏层维度 (d_model)。Transformer 中所有隐藏状态的维度大小。
    也称为 embedding dimension，决定了模型的"宽度"。
    必须能被 num_attention_heads 整除。"""

    intermediate_size: int = 5504
    """前馈网络 (FFN/MLP) 的中间层维度。
    对于 SwiGLU 激活，推荐设置为 hidden_size 的 2.7 倍左右
    (即 8/3 × hidden_size，然后取 128 的倍数以优化硬件效率)。
    计算公式: intermediate_size ≈ ceil(8/3 × hidden_size / 128) × 128。"""

    # ── Transformer 层配置 ────────────────────────────────────────────
    num_hidden_layers: int = 22
    """Transformer Decoder 层的数量，决定了模型的"深度"。
    更多的层数意味着更强的表示能力，但也需要更多的显存和计算。"""

    num_attention_heads: int = 32
    """多头注意力中 Query 的头数 (H_q)。
    每个头的维度 = hidden_size / num_attention_heads。
    例: hidden_size=2048, heads=32 → head_dim=64。"""

    num_key_value_heads: int = 8
    """Grouped Query Attention (GQA) 中 Key 和 Value 的头数 (H_kv)。
    - 当 H_kv == H_q 时: 退化为标准多头注意力 (MHA)
    - 当 H_kv == 1 时: 退化为多查询注意力 (MQA)
    - 当 1 < H_kv < H_q 时: 分组查询注意力 (GQA)
    GQA 在保持接近 MHA 质量的同时，大幅减少 KV Cache 的显存占用。
    要求: num_attention_heads 必须能被 num_key_value_heads 整除。"""

    # ── 位置编码 ──────────────────────────────────────────────────────
    max_position_embeddings: int = 4096
    """最大序列长度 (上下文窗口大小)。
    模型能处理的最长输入序列的 token 数。
    RoPE 允许一定程度的长度外推，但训练时建议不超过此值。"""

    rope_theta: float = 500000.0
    """RoPE (Rotary Position Embedding) 的基础频率参数 θ。
    控制位置编码的频率分布:
    - 较大的 θ 值支持更好的长序列处理能力
    - LLaMA-1 使用 10000, LLaMA-3 使用 500000
    - 更大的值使高频分量衰减更慢，有利于捕获远距离依赖。"""

    # ── 正则化参数 ────────────────────────────────────────────────────
    rms_norm_eps: float = 1e-5
    """RMSNorm 的 epsilon 参数，用于数值稳定性。
    防止在计算 RMS (均方根) 时出现除零错误。
    通常设为 1e-5 或 1e-6，不需要调整。"""

    attention_dropout: float = 0.0
    """注意力权重的 Dropout 概率。
    在预训练大模型时通常设为 0 (不使用 dropout)，
    因为大规模数据本身提供了足够的正则化。"""

    hidden_dropout: float = 0.0
    """隐藏层输出的 Dropout 概率。
    同样，预训练时通常设为 0。仅在微调小数据集时可能需要。"""

    # ── 激活函数 ──────────────────────────────────────────────────────
    hidden_act: str = "silu"
    """前馈网络中 SwiGLU 使用的激活函数名称。
    SwiGLU(x) = SiLU(x·W_gate) ⊙ (x·W_up)，其中 SiLU(x) = x·σ(x)。
    'silu' 即 Swish 激活函数，是当前 LLM 的主流选择。"""

    # ── 训练相关 ──────────────────────────────────────────────────────
    initializer_range: float = 0.02
    """权重初始化的标准差。
    所有线性层和嵌入层的权重使用 N(0, initializer_range) 初始化。
    0.02 是 Transformer 模型的常用设置。"""

    tie_word_embeddings: bool = False
    """是否共享输入嵌入层和输出 LM Head 的权重。
    - True: lm_head.weight = embed_tokens.weight (节省参数)
    - False: 两者独立 (更灵活，大模型通常选择 False)
    LLaMA 系列模型不共享权重 (False)。"""

    use_cache: bool = True
    """推理时是否启用 KV Cache。
    KV Cache 缓存历史 token 的 Key 和 Value，避免重复计算，
    将自回归生成的时间复杂度从 O(n²) 降低到 O(n)。
    训练时无效，仅影响推理。"""

    # ── Flash Attention ───────────────────────────────────────────────
    use_flash_attention: bool = True
    """是否使用 Flash Attention 加速注意力计算。
    通过 PyTorch 2.0+ 的 torch.nn.functional.scaled_dot_product_attention
    自动选择最优的注意力实现 (Flash Attention 2 / Memory-Efficient Attention)。
    Flash Attention 将注意力计算的显存复杂度从 O(n²) 降低到 O(n)。"""

    # ── 梯度检查点 ────────────────────────────────────────────────────
    gradient_checkpointing: bool = False
    """是否启用梯度检查点 (Gradient Checkpointing / Activation Checkpointing)。
    启用后，前向传播时不保存中间激活值，而是在反向传播时重新计算。
    - 优点: 大幅减少显存使用 (约减少 60-70%)
    - 缺点: 增加约 30% 的训练时间
    适用于显存紧张的场景。"""

    # ── 特殊 token ID ─────────────────────────────────────────────────
    bos_token_id: int = 0
    """Begin of Sequence token 的 ID。标记序列的开始。"""

    eos_token_id: int = 1
    """End of Sequence token 的 ID。标记序列的结束。"""

    pad_token_id: int = 2
    """Padding token 的 ID。用于将不同长度的序列填充到相同长度。"""

    # ── 计算属性 ──────────────────────────────────────────────────────

    @property
    def head_dim(self) -> int:
        """每个注意力头的维度。
        
        计算方式: hidden_size / num_attention_heads
        例: 2048 / 32 = 64
        
        Returns:
            int: 单个注意力头的维度大小
        """
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        """GQA 中每个 KV 头对应的 Query 头数量 (分组大小)。
        
        计算方式: num_attention_heads / num_key_value_heads
        例: 32 / 8 = 4，即每 4 个 Query 头共享 1 组 KV 头。
        
        Returns:
            int: 分组大小
        """
        return self.num_attention_heads // self.num_key_value_heads

    # ── 序列化 ────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """将配置转为字典，附加 HuggingFace 兼容的元信息。
        
        Returns:
            dict: 包含所有配置参数以及 architectures、torch_dtype 等元信息
        """
        d = asdict(self)
        d["architectures"] = ["GPTForCausalLM"]
        d["torch_dtype"] = "bfloat16"
        return d

    def save_pretrained(self, output_dir: str):
        """保存配置到 config.json 文件 (兼容 HuggingFace 格式)。
        
        Args:
            output_dir: 输出目录路径，如果不存在会自动创建
        """
        os.makedirs(output_dir, exist_ok=True)
        config_path = os.path.join(output_dir, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[Config] Saved to {config_path}")

    @classmethod
    def from_pretrained(cls, config_path: str) -> "GPTConfig":
        """从 config.json 文件加载配置。
        
        Args:
            config_path: config.json 的文件路径，或包含该文件的目录路径
            
        Returns:
            GPTConfig: 加载后的配置实例
            
        Raises:
            FileNotFoundError: 如果找不到 config.json
        """
        if os.path.isdir(config_path):
            config_path = os.path.join(config_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        # 过滤掉不属于 dataclass 字段的键 (如 architectures, torch_dtype 等)
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered)

    # ── 预设配置工厂方法 ──────────────────────────────────────────────

    @classmethod
    def mini(cls) -> "GPTConfig":
        """迷你配置 (~56M 参数)。
        
        适用于: 代码调试、单元测试、流程验证。
        可在消费级 GPU (4GB+) 上运行。
        """
        return cls(
            hidden_size=512,
            intermediate_size=1376,
            num_hidden_layers=8,
            num_attention_heads=8,
            num_key_value_heads=4,
            max_position_embeddings=2048,
        )

    @classmethod
    def small(cls) -> "GPTConfig":
        """小型配置 (~344M 参数)。
        
        适用于: 小规模实验、概念验证、学术研究。
        推荐 GPU: 8GB+ VRAM。
        """
        return cls(
            hidden_size=1024,
            intermediate_size=2752,
            num_hidden_layers=24,
            num_attention_heads=16,
            num_key_value_heads=8,
            max_position_embeddings=4096,
        )

    @classmethod
    def base(cls) -> "GPTConfig":
        """基础配置 (~1.1B 参数)。
        
        适用于: 标准预训练实验。
        推荐 GPU: 24GB+ VRAM (单卡) 或多卡并行。
        """
        return cls(
            hidden_size=2048,
            intermediate_size=5504,
            num_hidden_layers=22,
            num_attention_heads=32,
            num_key_value_heads=8,
            max_position_embeddings=4096,
        )

    @classmethod
    def large(cls) -> "GPTConfig":
        """大型配置 (~5.9B 参数)。
        
        适用于: 大规模预训练。
        推荐 GPU: 多卡 80GB A100/H100。
        """
        return cls(
            hidden_size=4096,
            intermediate_size=11008,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            max_position_embeddings=8192,
        )
