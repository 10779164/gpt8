"""
GPT Model Architecture (Decoder-Only Transformer)
====================================================
基于现代 LLM 架构 (LLaMA-3 / Mistral / Qwen2) 的完整实现。

整体架构 (自底向上):
  ┌───────────────────────────────────────────────────────────┐
  │ GPTForCausalLM                                            │
  │  ├── GPTModel (Base Transformer)                          │
  │  │    ├── nn.Embedding (Token Embeddings)                 │
  │  │    ├── GPTDecoderLayer × N (Transformer Blocks)        │
  │  │    │    ├── RMSNorm (Pre-Norm for Attention)           │
  │  │    │    ├── GPTAttention (GQA + RoPE)                  │
  │  │    │    │    ├── Q/K/V Linear Projections              │
  │  │    │    │    ├── RotaryEmbedding (RoPE)                │
  │  │    │    │    ├── Scaled Dot-Product Attention          │
  │  │    │    │    └── Output Linear Projection              │
  │  │    │    ├── Residual Connection                        │
  │  │    │    ├── RMSNorm (Pre-Norm for FFN)                 │
  │  │    │    ├── GPTMLP (SwiGLU FFN)                        │
  │  │    │    │    ├── Gate Projection (W_gate)              │
  │  │    │    │    ├── Up Projection (W_up)                  │
  │  │    │    │    ├── SiLU Activation                       │
  │  │    │    │    └── Down Projection (W_down)              │
  │  │    │    └── Residual Connection                        │
  │  │    └── RMSNorm (Final Norm)                            │
  │  └── nn.Linear (LM Head → logits)                        │
  └───────────────────────────────────────────────────────────┘

核心技术组件:
  1. RMSNorm         - 高效的层归一化，省去 mean-centering
  2. RotaryEmbedding - 旋转位置编码，编码相对位置信息
  3. GPTAttention    - 分组查询注意力 (GQA)，支持 KV Cache
  4. GPTMLP          - SwiGLU 前馈网络
  5. GPTDecoderLayer - 完整的 Transformer Decoder 层
  6. GPTModel        - 基础 Transformer 堆叠
  7. GPTForCausalLM  - 因果语言模型 (含 loss 计算和文本生成)
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .configuration import GPTConfig


# ══════════════════════════════════════════════════════════════════════════════
# 1. RMSNorm (Root Mean Square Layer Normalization)
# ══════════════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization。
    
    RMSNorm 是 LayerNorm 的简化版本，仅进行缩放 (re-scaling)，
    移除了 LayerNorm 中的去均值 (mean-centering) 操作。
    
    数学公式:
        RMSNorm(x) = (x / RMS(x)) * γ
        其中 RMS(x) = √(mean(x²) + ε)
        γ 是可学习的缩放参数 (权重)
    
    与 LayerNorm 的对比:
        - LayerNorm: (x - μ) / σ * γ + β  (需要计算均值和方差)
        - RMSNorm:   x / RMS(x) * γ        (只需计算均方根)
    
    优势:
        - 计算量更小 (省去均值计算和偏置参数)
        - 在实践中效果与 LayerNorm 相当
        - LLaMA、Qwen 等主流 LLM 均采用 RMSNorm
    
    参考论文: "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
    论文链接: https://arxiv.org/abs/1910.07467

    Args:
        hidden_size: 输入特征维度 (即 hidden_size / d_model)
        eps: 防止除零的小常数，默认 1e-5

    Shape:
        - Input:  (batch_size, seq_len, hidden_size)
        - Output: (batch_size, seq_len, hidden_size)
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))  # 可学习缩放参数 γ
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算 RMSNorm。
        
        实现细节:
            1. 先将输入转为 float32 以保证数值精度
            2. 计算均方根 RMS(x)
            3. 对输入进行缩放
            4. 乘以可学习权重 γ
            5. 转回原始 dtype
        
        Args:
            x: 输入张量 (batch_size, seq_len, hidden_size)
            
        Returns:
            归一化后的张量，shape 不变
        """
        input_dtype = x.dtype
        x = x.float()  # 转 float32 保证归一化精度
        variance = x.pow(2).mean(-1, keepdim=True)  # E[x²]
        x = x * torch.rsqrt(variance + self.eps)     # x / √(E[x²] + ε)
        # 权重乘法的结果保持在 FP32 计算，最后统一转回输入 dtype。
        # 这样可避免 RMSNorm 将 BF16/FP16 hidden state 意外提升为 FP32。
        return (self.weight * x).to(input_dtype)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Rotary Position Embedding (RoPE) 旋转位置编码
# ══════════════════════════════════════════════════════════════════════════════

class RotaryEmbedding(nn.Module):
    """旋转位置编码 (Rotary Position Embedding, RoPE)。
    
    RoPE 通过对 Query 和 Key 向量施加旋转变换来编码位置信息。
    其核心思想是：让位置为 m 的 token 的 Query 和位置为 n 的 token 的 Key
    之间的内积自然地包含相对位置信息 (m - n)。
    
    数学原理:
        对于 d 维向量的第 i 对分量 (x_{2i}, x_{2i+1})，位置 m 的旋转变换为:
        
        [cos(m·θ_i)  -sin(m·θ_i)] [x_{2i}  ]
        [sin(m·θ_i)   cos(m·θ_i)] [x_{2i+1}]
        
        其中频率 θ_i = base^(-2i/d), base 默认为 500000
    
    性质:
        1. 自动编码相对位置: q_m · k_n 仅依赖于 (m-n) 而非 m 和 n 各自的值
        2. 长度外推: 由于是连续函数，对未见过的位置也能给出合理编码
        3. 无需额外参数: 位置编码完全由公式确定，不引入可学习参数
        4. 与注意力机制天然兼容: 直接作用于 Q 和 K，不影响 V
    
    参考论文: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    论文链接: https://arxiv.org/abs/2104.09864

    Args:
        dim: 旋转编码的维度 (通常等于 head_dim)
        max_position_embeddings: 预计算缓存的最大位置数
        base: 频率基数 θ_base，越大则高频分量衰减越慢

    注意:
        cos/sin 缓存会在 __init__ 时预计算，如果推理时序列超过
        max_position_embeddings，会自动扩展缓存。
    """

    def __init__(self, dim: int, max_position_embeddings: int = 4096, base: float = 500000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # 计算逆频率: θ_i = 1 / (base^(2i/d)), i = 0, 1, ..., d/2 - 1
        # shape: (dim/2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 预计算 cos/sin 值，避免训练/推理时重复计算
        self._build_cache(max_position_embeddings)

    def _build_cache(self, seq_len: int):
        """预计算位置 0 ~ seq_len-1 的 cos 和 sin 值。
        
        缓存策略:
            freqs[m, i] = m * θ_i  (位置 m 的第 i 个频率)
            cos_cached[m] = [cos(freqs[m, 0]), ..., cos(freqs[m, d/2-1]),
                             cos(freqs[m, 0]), ..., cos(freqs[m, d/2-1])]
        
        Args:
            seq_len: 需要缓存的序列长度
        """
        self.max_position_embeddings = seq_len
        t = torch.arange(
            seq_len, dtype=torch.float32, device=self.inv_freq.device
        )                                                     # 位置索引 [0, 1, ..., seq_len-1]
        freqs = torch.outer(t, self.inv_freq)                 # (seq_len, dim/2): 位置×频率
        emb = torch.cat([freqs, freqs], dim=-1)               # (seq_len, dim): 复制一份用于完整旋转
        self.register_buffer("cos_cached", emb.cos(), persistent=False)  # (seq_len, dim)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)  # (seq_len, dim)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """根据位置 ID 查表获取对应的 cos 和 sin 值。
        
        Args:
            x: 任意张量，仅用于获取 dtype 和 device (不参与计算)
            position_ids: 位置索引 (batch_size, seq_len)，值范围 [0, max_pos)

        Returns:
            cos: 余弦值 (batch_size, seq_len, dim)
            sin: 正弦值 (batch_size, seq_len, dim)
        """
        seq_len = position_ids.max().item() + 1
        # 如果请求的位置超出缓存范围，动态扩展
        if seq_len > self.max_position_embeddings:
            self._build_cache(seq_len)

        cos = self.cos_cached[position_ids].to(x.dtype)  # 通过索引查表
        sin = self.sin_cached[position_ids].to(x.dtype)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """旋转操作的辅助函数：将向量的后半部分取负并与前半部分交换。
    
    对于向量 [x1, x2, x3, x4, ...] → [-x_{d/2+1}, ..., -x_d, x_1, ..., x_{d/2}]
    这是 RoPE 旋转矩阵的一部分:
        rotate(x) · sin(θ) + x · cos(θ) = 旋转后的向量
    
    Args:
        x: 输入张量 (..., dim)，dim 必须是偶数
        
    Returns:
        旋转后的张量，shape 不变
    """
    x1 = x[..., : x.shape[-1] // 2]   # 前半部分
    x2 = x[..., x.shape[-1] // 2 :]   # 后半部分
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """将 RoPE 旋转位置编码应用到 Query 和 Key 上。
    
    计算公式 (对每个位置 m):
        q_rotated = q * cos(m·θ) + rotate_half(q) * sin(m·θ)
        k_rotated = k * cos(m·θ) + rotate_half(k) * sin(m·θ)
    
    这等价于对 Q 和 K 的每对分量 (x_{2i}, x_{2i+1}) 施加 2D 旋转矩阵。
    
    Args:
        q: Query 张量 (batch, num_heads, seq_len, head_dim)
        k: Key 张量 (batch, num_kv_heads, seq_len, head_dim)
        cos: 余弦值 (batch, seq_len, head_dim)
        sin: 正弦值 (batch, seq_len, head_dim)
    
    Returns:
        q_embed: 旋转后的 Query (batch, num_heads, seq_len, head_dim)
        k_embed: 旋转后的 Key (batch, num_kv_heads, seq_len, head_dim)
    """
    # 扩展 cos/sin 维度: (batch, seq_len, head_dim) → (batch, 1, seq_len, head_dim)
    # 这样可以广播到所有注意力头
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ══════════════════════════════════════════════════════════════════════════════
# 3. Grouped Query Attention (GQA) 分组查询注意力
# ══════════════════════════════════════════════════════════════════════════════

class GPTAttention(nn.Module):
    """Grouped Query Attention (GQA) with RoPE。
    
    GQA 是多头注意力 (MHA) 的高效变体，通过让多个 Query 头共享
    同一组 Key-Value 头来减少参数量和 KV Cache 的显存占用。
    
    架构示意 (以 num_heads=8, num_kv_heads=2 为例):
    
        Q heads:  [Q0] [Q1] [Q2] [Q3] [Q4] [Q5] [Q6] [Q7]  ← 8 个 Query 头
                   ↓    ↓    ↓    ↓    ↓    ↓    ↓    ↓
        KV heads:  [K0, V0]  [K0, V0]  [K1, V1]  [K1, V1]  ← 2 个 KV 头，每个被 4 个 Q 头共享
                   ^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^
                       Group 0              Group 1
    
    计算流程:
        1. 线性投影: hidden_states → Q, K, V
        2. 多头拆分: Q → (batch, H_q, seq, head_dim)
                     K → (batch, H_kv, seq, head_dim)
                     V → (batch, H_kv, seq, head_dim)
        3. 应用 RoPE: 对 Q 和 K 添加旋转位置编码
        4. KV Cache:  拼接历史 K, V (推理时)
        5. KV 重复:   将 H_kv 个 KV 头扩展到 H_q 个
        6. 注意力计算: Softmax(Q·K^T / √d) · V
        7. 输出投影:   拼接所有头并投影回 hidden_size
    
    参考论文: "GQA: Training Generalized Multi-Query Transformer Models from
              Multi-Head Checkpoints" (Ainslie et al., 2023)
    论文链接: https://arxiv.org/abs/2305.13245

    Args:
        config: 模型配置
        layer_idx: 当前层的索引 (用于日志和调试)
    """

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size       # d_model
        self.num_heads = config.num_attention_heads  # H_q: Query 头数
        self.num_kv_heads = config.num_key_value_heads  # H_kv: Key-Value 头数
        self.head_dim = config.head_dim              # d_k = d_model / H_q
        self.num_kv_groups = config.num_kv_groups    # H_q / H_kv: 每个 KV 组的 Q 头数

        # 线性投影层 (无偏置，这是现代 LLM 的标准做法)
        # Q 投影: hidden_size → num_heads * head_dim
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        # K 投影: hidden_size → num_kv_heads * head_dim (比 Q 少，因为 GQA)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        # V 投影: hidden_size → num_kv_heads * head_dim
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        # 输出投影: num_heads * head_dim → hidden_size
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # 注意力 Dropout (预训练时通常为 0)
        self.attn_dropout = nn.Dropout(config.attention_dropout)

        # 旋转位置编码
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def _repeat_kv(self, hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        """将 KV heads 重复 n_rep 次以匹配 Query heads 数量。
        
        这是 GQA 的关键操作: 每个 KV 头被多个 Q 头共享，
        实现方式是将 KV 头复制 n_rep 份。
        
        变换示意:
            输入: (batch, 2, seq, 64)   # 2 个 KV 头
            n_rep=4 →
            输出: (batch, 8, seq, 64)   # 扩展到 8 个头 (与 Q 匹配)
        
        Args:
            hidden_states: KV 张量 (batch, num_kv_heads, seq_len, head_dim)
            n_rep: 每个 KV 头需要重复的次数 (= num_kv_groups)
        
        Returns:
            扩展后的张量 (batch, num_kv_heads * n_rep, seq_len, head_dim)
        """
        if n_rep == 1:
            return hidden_states  # MHA 模式，无需重复
        batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
        # 插入新维度并扩展: (B, H_kv, 1, S, D) → (B, H_kv, n_rep, S, D)
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_kv_heads, n_rep, seq_len, head_dim
        )
        # 合并维度: (B, H_kv * n_rep, S, D) = (B, H_q, S, D)
        return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """GPT 注意力层的前向计算。
        
        Args:
            hidden_states: 输入隐藏状态 (batch_size, seq_len, hidden_size)
            position_ids: 位置索引 (batch_size, seq_len)
            attention_mask: 注意力掩码 (batch_size, 1, seq_len, seq_len) 或 None
                           值为 0 表示允许关注，值为 -inf 表示禁止关注
            past_key_value: 历史 KV Cache (key, value)，推理时使用
                           key/value shape: (batch, num_kv_heads, past_seq_len, head_dim)
            use_cache: 是否返回新的 KV Cache
        
        Returns:
            attn_output: 注意力输出 (batch_size, seq_len, hidden_size)
            new_past_key_value: 更新后的 KV Cache (仅当 use_cache=True)
        """
        batch_size, seq_len, _ = hidden_states.shape

        # ---- Step 1: QKV 线性投影 ----
        q = self.q_proj(hidden_states)  # (B, S, H_q * D)
        k = self.k_proj(hidden_states)  # (B, S, H_kv * D)
        v = self.v_proj(hidden_states)  # (B, S, H_kv * D)

        # ---- Step 2: 多头拆分 (reshape + transpose) ----
        # (B, S, H*D) → (B, S, H, D) → (B, H, S, D)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # ---- Step 3: 应用 RoPE 旋转位置编码 ----
        cos, sin = self.rotary_emb(q, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # ---- Step 4: KV Cache 拼接 (推理时) ----
        if past_key_value is not None:
            # 将当前的 K, V 拼接到历史缓存后面
            k = torch.cat([past_key_value[0], k], dim=2)  # 在 seq_len 维度拼接
            v = torch.cat([past_key_value[1], v], dim=2)

        new_past_key_value = (k, v) if use_cache else None

        # ---- Step 5: GQA — 重复 KV heads 以匹配 Q heads ----
        k = self._repeat_kv(k, self.num_kv_groups)  # (B, H_kv, S, D) → (B, H_q, S, D)
        v = self._repeat_kv(v, self.num_kv_groups)

        # ---- Step 6: 注意力计算 ----
        if self.config.use_flash_attention and hasattr(F, "scaled_dot_product_attention"):
            # PyTorch 2.0+ SDPA: 自动选择 Flash Attention 2 / Memory-Efficient 实现
            # 优势: IO 感知算法，显存 O(n) 而非 O(n²)，速度快 2-4 倍
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.config.attention_dropout if self.training else 0.0,
                is_causal=(attention_mask is None and past_key_value is None),
            )
        else:
            # 手动实现标准注意力 (用于不支持 SDPA 的环境)
            # Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V
            scale = 1.0 / math.sqrt(self.head_dim)
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, S_q, S_k)

            # 应用注意力掩码 (causal mask + padding mask)
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask

            # Softmax (在 float32 下计算以保证数值稳定)
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_weights = self.attn_dropout(attn_weights)
            attn_output = torch.matmul(attn_weights, v)  # (B, H, S, D)

        # ---- Step 7: 合并多头并输出投影 ----
        # (B, H, S, D) → (B, S, H, D) → (B, S, H*D)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)  # (B, S, hidden_size)

        return attn_output, new_past_key_value


# ══════════════════════════════════════════════════════════════════════════════
# 4. SwiGLU Feed-Forward Network (前馈网络)
# ══════════════════════════════════════════════════════════════════════════════

class GPTMLP(nn.Module):
    """SwiGLU Feed-Forward Network (门控线性单元前馈网络)。
    
    SwiGLU 是 GLU (Gated Linear Unit) 家族的一种变体，
    使用 SiLU (Swish) 作为门控激活函数。
    
    计算公式:
        SwiGLU(x) = (SiLU(x · W_gate) ⊙ (x · W_up)) · W_down
        
        其中:
        - W_gate ∈ R^{d_model × d_ff}: 门控投影
        - W_up   ∈ R^{d_model × d_ff}: 上投影
        - W_down ∈ R^{d_ff × d_model}: 下投影
        - SiLU(x) = x · σ(x): Swish 激活函数 (σ 为 Sigmoid)
        - ⊙: 逐元素乘法 (Hadamard product)
    
    与标准 FFN 的对比:
        标准 FFN:   ReLU(x · W1) · W2        → 2 个权重矩阵
        SwiGLU:     SiLU(x · W_gate) ⊙ (x · W_up) · W_down  → 3 个权重矩阵
    
    为了保持相同的参数量，SwiGLU 的 d_ff 通常设为标准 FFN 的 2/3。
    即: d_ff_swiglu ≈ (8/3) × d_model (然后取 128 的倍数)
    
    参考论文: "GLU Variants Improve Transformer" (Shazeer, 2020)
    论文链接: https://arxiv.org/abs/2002.05202

    Args:
        config: 模型配置

    Shape:
        - Input:  (batch_size, seq_len, hidden_size)
        - Output: (batch_size, seq_len, hidden_size)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        # 门控投影: d_model → d_ff (控制信息流的"阀门")
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # 上投影: d_model → d_ff (提取特征信息)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # 下投影: d_ff → d_model (投影回原始维度)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        # SiLU 激活函数 (即 Swish): SiLU(x) = x * sigmoid(x)
        self.act_fn = nn.SiLU()
        # Dropout (预训练时通常为 0)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算 SwiGLU FFN。
        
        计算步骤:
            1. gate = SiLU(x · W_gate)   # 门控信号
            2. up   = x · W_up           # 特征信息
            3. fused = gate ⊙ up         # 门控过滤
            4. output = fused · W_down   # 投影回原始维度
        
        Args:
            x: 输入张量 (batch_size, seq_len, hidden_size)
            
        Returns:
            输出张量 (batch_size, seq_len, hidden_size)
        """
        return self.dropout(
            self.down_proj(
                self.act_fn(self.gate_proj(x)) * self.up_proj(x)
            )
        )


# ══════════════════════════════════════════════════════════════════════════════
# 5. Transformer Decoder Layer (解码器层)
# ══════════════════════════════════════════════════════════════════════════════

class GPTDecoderLayer(nn.Module):
    """单层 Transformer Decoder Block (Pre-Norm 架构)。
    
    一个完整的 Decoder Layer 包含两个子层，每个子层都使用
    Pre-Norm + Residual Connection 的结构:
    
    数据流:
        输入 x
         │
         ├──→ [RMSNorm] → [Self-Attention (GQA + RoPE)] ──→ (+) ← Residual
         │                                                    │
         ├──→ [RMSNorm] → [Feed-Forward (SwiGLU)] ────────→ (+) ← Residual
         │                                                    │
         输出 x'
    
    Pre-Norm vs Post-Norm:
        - Post-Norm (原始 Transformer):  x + Norm(SubLayer(x))
        - Pre-Norm  (现代 LLM):          x + SubLayer(Norm(x))
        
        Pre-Norm 的优势:
        1. 训练更稳定，不需要学习率预热也能收敛
        2. 梯度流更顺畅，深层模型更容易训练
        3. LLaMA、GPT-3、PaLM 等均采用 Pre-Norm

    Args:
        config: 模型配置
        layer_idx: 当前层的索引 (0-based)
    """

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        # 自注意力子层 (GQA + RoPE)
        self.self_attn = GPTAttention(config, layer_idx)
        # 前馈网络子层 (SwiGLU)
        self.mlp = GPTMLP(config)
        # 自注意力前的 RMSNorm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # 前馈网络前的 RMSNorm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Decoder Layer 前向计算。
        
        Args:
            hidden_states: 输入 (batch_size, seq_len, hidden_size)
            position_ids: 位置索引 (batch_size, seq_len)
            attention_mask: 注意力掩码，None 或 (batch, 1, seq, seq)
            past_key_value: 历史 KV Cache
            use_cache: 是否输出新的 KV Cache
            
        Returns:
            hidden_states: 输出 (batch_size, seq_len, hidden_size)
            present_key_value: 新的 KV Cache (仅当 use_cache=True)
        """
        # ---- 子层 1: Self-Attention (Pre-Norm + Residual) ----
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)        # RMSNorm
        hidden_states, present_key_value = self.self_attn(         # GQA + RoPE
            hidden_states, position_ids, attention_mask, past_key_value, use_cache
        )
        hidden_states = residual + hidden_states                   # Residual Connection

        # ---- 子层 2: Feed-Forward (Pre-Norm + Residual) ----
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)  # RMSNorm
        hidden_states = self.mlp(hidden_states)                      # SwiGLU FFN
        hidden_states = residual + hidden_states                     # Residual Connection

        return hidden_states, present_key_value


# ══════════════════════════════════════════════════════════════════════════════
# 6. GPT Base Model (基础 Transformer 模型)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GPTOutput:
    """GPT 基础模型的输出数据类。
    
    Attributes:
        last_hidden_state: 最后一层的隐藏状态
            shape: (batch_size, seq_len, hidden_size)
        past_key_values: 所有层的 KV Cache 列表
            每个元素是 (key, value) 元组
            key/value shape: (batch, num_kv_heads, seq_len, head_dim)
    """
    last_hidden_state: torch.Tensor
    past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None


@dataclass
class CausalLMOutput:
    """因果语言模型的输出数据类。
    
    Attributes:
        loss: 交叉熵损失 (仅当提供 labels 时计算)
        logits: 词表上的 logits 分布
            shape: (batch_size, seq_len, vocab_size)
        past_key_values: 所有层的 KV Cache
    """
    loss: Optional[torch.Tensor] = None
    logits: torch.Tensor = None
    past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None


class GPTModel(nn.Module):
    """GPT Base Transformer Model (不含 LM Head)。
    
    这是完整 GPT 模型的核心部分，负责将 token IDs 转换为
    上下文化的隐藏表示 (contextualized hidden representations)。
    
    结构:
        Token IDs
         │
         ▼
        [Embedding Layer]  ─── 将离散 token 映射到连续向量空间
         │
         ▼
        [Decoder Layer 0]  ─── 第 1 层 Transformer Block
         │
         ▼
        [Decoder Layer 1]  ─── 第 2 层 ...
         │
         ...
         │
        [Decoder Layer N-1] ── 第 N 层
         │
         ▼
        [Final RMSNorm]    ─── 最终归一化
         │
         ▼
        Hidden States      ─── 输出: (batch, seq_len, hidden_size)
    
    Args:
        config: 模型配置 (GPTConfig 实例)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Token 嵌入层: vocab_size → hidden_size
        # 将离散的 token ID 映射为稠密的向量表示
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # N 层 Transformer Decoder
        self.layers = nn.ModuleList([
            GPTDecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)
        ])

        # 最终的 RMSNorm (在最后一层输出之后、LM Head 之前)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 梯度检查点开关 (训练时使用)
        self.gradient_checkpointing = config.gradient_checkpointing

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> GPTOutput:
        """GPT Base Model 前向计算。
        
        Args:
            input_ids: 输入 token IDs (batch_size, seq_len)
            attention_mask: Padding 掩码 (batch_size, seq_len)
                           1 = 有效 token, 0 = padding token
            position_ids: 位置索引 (batch_size, seq_len)
                         如果为 None，自动生成 [0, 1, 2, ...]
            past_key_values: 历史 KV Cache (推理时使用)
                            长度为 num_layers 的列表
            use_cache: 是否返回新的 KV Cache
            
        Returns:
            GPTOutput: 包含 last_hidden_state 和可选的 past_key_values
        """
        batch_size, seq_len = input_ids.shape

        # ---- 1. Token Embedding ----
        hidden_states = self.embed_tokens(input_ids)  # (B, S) → (B, S, D)

        # ---- 2. 生成 Position IDs (如果未提供) ----
        if position_ids is None:
            # 推理时需要考虑 KV Cache 中已有的位置偏移
            past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            position_ids = torch.arange(
                past_len, past_len + seq_len, device=input_ids.device
            ).unsqueeze(0).expand(batch_size, -1)

        # ---- 3. 构建注意力掩码 ----
        if attention_mask is not None and past_key_values is None:
            # 训练模式: 组合 causal mask + padding mask
            # Causal mask: 上三角为 -inf (防止看到未来的 token)
            causal_mask = self._make_causal_mask(seq_len, hidden_states.dtype, hidden_states.device)
            # Padding mask: padding 位置为 -inf
            padding_mask = attention_mask[:, None, None, :].to(hidden_states.dtype)
            padding_mask = (1.0 - padding_mask) * torch.finfo(hidden_states.dtype).min
            attention_mask = causal_mask + padding_mask
        elif attention_mask is None and past_key_values is None:
            # 无 padding 的训练模式
            if not (self.config.use_flash_attention and hasattr(F, "scaled_dot_product_attention")):
                # 非 SDPA: 需要显式 causal mask
                attention_mask = self._make_causal_mask(seq_len, hidden_states.dtype, hidden_states.device)
            else:
                attention_mask = None  # SDPA 自动处理 is_causal=True
        else:
            attention_mask = None  # KV Cache 模式: 只计算最新 token，不需要完整 mask

        # ---- 4. 逐层前向计算 ----
        present_key_values = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:
                # 梯度检查点: 不保存中间激活，反向传播时重新计算
                # 显存减少约 60-70%，但训练时间增加约 30%
                hidden_states, present_kv = checkpoint(
                    layer, hidden_states, position_ids, attention_mask, past_kv, use_cache,
                    use_reentrant=False,  # 推荐使用 non-reentrant 模式
                )
            else:
                hidden_states, present_kv = layer(
                    hidden_states, position_ids, attention_mask, past_kv, use_cache
                )

            if use_cache:
                present_key_values.append(present_kv)

        # ---- 5. 最终归一化 ----
        hidden_states = self.norm(hidden_states)

        return GPTOutput(
            last_hidden_state=hidden_states,
            past_key_values=present_key_values,
        )

    @staticmethod
    def _make_causal_mask(
        seq_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """创建因果注意力掩码 (Causal Attention Mask)。
        
        生成一个上三角矩阵，对角线以上的位置为 -inf，
        以此确保每个 token 只能关注自身及之前的 token (自回归性质)。
        
        示例 (seq_len=4):
            [  0, -inf, -inf, -inf]
            [  0,    0, -inf, -inf]
            [  0,    0,    0, -inf]
            [  0,    0,    0,    0]
        
        Args:
            seq_len: 序列长度
            dtype: 数据类型
            device: 计算设备
            
        Returns:
            掩码张量 (1, 1, seq_len, seq_len)，广播到 batch 和 head 维度
        """
        mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device)
        mask = torch.triu(mask, diagonal=1)      # 上三角 (不含对角线) 为 -inf
        return mask.unsqueeze(0).unsqueeze(0)     # (1, 1, S, S) 用于广播


# ══════════════════════════════════════════════════════════════════════════════
# 7. GPT for Causal Language Modeling (因果语言模型)
# ══════════════════════════════════════════════════════════════════════════════

class GPTForCausalLM(nn.Module):
    """GPT 因果语言模型 (Causal Language Model)。
    
    在 GPTModel 的基础上添加了:
    1. LM Head: 将隐藏状态投影到词表维度，输出每个位置的 token 概率分布
    2. Loss 计算: 交叉熵损失，用于预训练
    3. 文本生成: 自回归生成，支持 Top-K / Top-P / 温度采样
    
    整体结构:
        input_ids → [GPTModel] → hidden_states → [LM Head] → logits → [Loss]
                                                                    ↘ [Generate]
    
    预训练目标:
        Next Token Prediction (NTP):
        对于输入序列 [t1, t2, ..., tn]，模型预测 [t2, t3, ..., t_{n+1}]。
        损失函数为交叉熵: L = -Σ log P(t_{i+1} | t1, ..., ti)

    Args:
        config: 模型配置 (GPTConfig 实例)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # 基础 Transformer 模型
        self.model = GPTModel(config)

        # LM Head: 将 hidden_size 维的向量投影到 vocab_size 维
        # 输出的 logits 经过 softmax 后即为每个 token 的预测概率
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 可选: 权重共享 (Weight Tying)
        # 将 LM Head 的权重与 Embedding 层共享，减少参数量
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # 初始化所有权重
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """权重初始化策略。
        
        使用截断正态分布初始化:
        - 线性层: N(0, initializer_range) ≈ N(0, 0.02)
        - 嵌入层: N(0, initializer_range) ≈ N(0, 0.02)
        - 偏置: 零初始化
        
        这是 GPT-2 / LLaMA 等模型的标准初始化方式。
        
        Args:
            module: 要初始化的 nn.Module
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        return_logits: bool = True,
        loss_chunk_size: int = 2048,
    ) -> CausalLMOutput:
        """GPT 因果语言模型前向计算。
        
        Args:
            input_ids: 输入 token IDs (batch_size, seq_len)
            attention_mask: Padding 掩码 (batch_size, seq_len)
            position_ids: 位置索引 (batch_size, seq_len)
            labels: 训练标签 (batch_size, seq_len)
                   值为 -100 的位置将被忽略 (用于 padding)
                   对于语言建模，labels 通常等于 input_ids
            past_key_values: 历史 KV Cache
            use_cache: 是否返回新的 KV Cache
            return_logits: 是否返回完整 logits 张量。
                训练/评估时设为 False 可结合分块 Cross-Entropy
                          避免一次性分配 (B, S, vocab_size) 巨型张量，节省数 GB 显存
            loss_chunk_size: 分块计算 LM Head + Cross-Entropy 时的每块 token 数
            
        Returns:
            CausalLMOutput:
                - loss: 交叉熵损失 (仅当 labels 不为 None 时)
                - logits: 词表概率分布 (batch_size, seq_len, vocab_size)，return_logits=False 时为 None
                - past_key_values: KV Cache
        """
        # Base Transformer 前向传播
        outputs = self.model(
            input_ids, attention_mask, position_ids, past_key_values, use_cache
        )

        # 训练/评估优化路径: 不构造完整 (B, S, V) logits，分块计算 LM Head + CrossEntropy
        # 可避免 F.cross_entropy 内部分配数 GB 的 float32 临时缓冲区
        if labels is not None and not return_logits:
            loss = self._chunked_cross_entropy(
                outputs.last_hidden_state, labels, chunk_size=loss_chunk_size
            )
            return CausalLMOutput(
                loss=loss,
                logits=None,
                past_key_values=outputs.past_key_values,
            )

        # LM Head: hidden_states → logits
        logits = self.lm_head(outputs.last_hidden_state)  # (B, S, V)

        # 计算语言模型损失
        loss = None
        if labels is not None:
            # 数据层返回与 input_ids 对齐的 labels，这里只做一次标准 causal shift。
            # hidden/logit 位置 i 预测 labels 位置 i+1。
            shift_logits = logits[..., :-1, :].contiguous()  # (B, S-1, V)
            shift_labels = labels[..., 1:].contiguous()      # (B, S-1)
            # 交叉熵损失，ignore_index=-100 忽略 padding 位置
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),  # (B*(S-1), V)
                shift_labels.view(-1),                          # (B*(S-1),)
                ignore_index=-100,
            )

        return CausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )

    def _chunked_cross_entropy(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        """分块计算 LM Head + Cross-Entropy 损失 (显存优化)。

        原理:
            标准做法先算 logits (B, S, V) 再做 cross_entropy，当 B=16, S=2048, V=32000 时
            仅 logits + fp32 softmax 缓冲区就需要 ~6GB 显存。
            分块后每次只处理 chunk_size (如 2048) 个 token，峰值显存仅 ~256MB，
            且梯度与损失在数学上与全量计算完全等价。
        """
        # labels 在数据层保持未移位，分块路径与完整 logits 路径执行相同的一次 shift。
        shift_hidden = hidden_states[..., :-1, :].contiguous().view(-1, self.config.hidden_size)
        shift_labels = labels[..., 1:].contiguous().view(-1)

        total_tokens = shift_labels.numel()
        valid_tokens = (shift_labels != -100).sum()

        # 如果全部为 ignore_index，返回 0 损失但保留计算图
        if valid_tokens == 0:
            return (shift_hidden[:1] * 0.0).sum()

        total_loss = shift_hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            chunk_logits = self.lm_head(shift_hidden[start:end])
            chunk_loss = F.cross_entropy(
                chunk_logits.float(),
                shift_labels[start:end],
                ignore_index=-100,
                reduction="sum",
            )
            total_loss = total_loss + chunk_loss

        return total_loss / valid_tokens.float()

    def get_num_params(self, non_embedding: bool = False) -> int:
        """计算模型的总参数量。
        
        Args:
            non_embedding: 如果为 True，排除嵌入层的参数
                          (用于计算"有效"参数量，因为嵌入层参数
                           与模型深度无关)
        Returns:
            int: 参数总量
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.model.embed_tokens.weight.numel()
        return n_params

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """自回归文本生成 (带 KV Cache 加速)。
        
        生成策略:
            1. 将整个 prompt 一次性编码 (prefill 阶段)
            2. 每步生成一个新 token (decode 阶段)，利用 KV Cache 避免重复计算
            3. 应用重复惩罚 → 温度缩放 → Top-K 过滤 → Top-P (Nucleus) 过滤 → 采样
        
        采样参数说明:
            - temperature: 温度参数，>1 增加随机性，<1 减少随机性，=0 贪婪解码
            - top_k: 只从概率最高的 K 个 token 中采样
            - top_p: Nucleus 采样，从累计概率 ≥ p 的最小 token 集合中采样
            - repetition_penalty: 重复惩罚，>1 降低已出现 token 的概率
        
        Args:
            input_ids: 输入 prompt 的 token IDs (batch_size, prompt_len)
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度 (0 = greedy, 1 = 标准采样)
            top_k: Top-K 采样的 K 值 (0 = 不使用)
            top_p: Top-P (Nucleus) 采样的阈值 (1.0 = 不使用)
            repetition_penalty: 重复惩罚系数 (1.0 = 不使用)
            eos_token_id: EOS token ID，遇到时停止生成
            
        Returns:
            generated: 包含 prompt + 生成 token 的完整序列
                      (batch_size, prompt_len + generated_len)
        """
        self.eval()
        device = input_ids.device
        batch_size = input_ids.shape[0]
        eos_token_id = eos_token_id or self.config.eos_token_id

        past_key_values = None
        generated = input_ids
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            # 如果有 KV Cache，只需输入最后一个 token (decode 阶段)
            # 否则输入完整序列 (prefill 阶段)
            if past_key_values is not None:
                curr_input = generated[:, -1:]
            else:
                curr_input = generated

            # 前向计算 (带 KV Cache)
            outputs = self.forward(
                curr_input,
                past_key_values=past_key_values,
                use_cache=True,
            )

            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]  # 取最后一个位置的 logits (B, V)

            # ---- 重复惩罚 (Repetition Penalty) ----
            # 对已经出现过的 token 降低其 logits 值
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in set(generated[i].tolist()):
                        if next_token_logits[i, token_id] > 0:
                            next_token_logits[i, token_id] /= repetition_penalty
                        else:
                            next_token_logits[i, token_id] *= repetition_penalty

            # ---- 温度缩放 (Temperature Scaling) ----
            # logits / T: T>1 更平滑 (更随机), T<1 更尖锐 (更确定)
            if temperature > 0:
                next_token_logits = next_token_logits / temperature
            else:
                # 贪婪解码: 直接取概率最高的 token
                next_token = next_token_logits.argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)
                if (next_token.squeeze(-1) == eos_token_id).all():
                    break
                continue

            # ---- Top-K 过滤 ----
            # 仅保留概率最高的 K 个 token，其余设为 -inf
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float("-inf")

            # ---- Top-P (Nucleus) 过滤 ----
            # 保留累计概率 ≥ p 的最小 token 集合
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                # 移除累计概率超过 top_p 的 token (但保留第一个超过阈值的)
                sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
                sorted_logits[sorted_mask] = float("-inf")
                next_token_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

            # ---- 多项式采样 ----
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            generated = torch.cat([generated, next_token], dim=1)

            # 检查是否所有样本都生成了 EOS
            finished = finished | (next_token.squeeze(-1) == eos_token_id)
            if finished.all():
                break

        return generated

    # ── 模型持久化 ────────────────────────────────────────────────────

    def save_pretrained(self, output_dir: str):
        """保存模型权重和配置到指定目录 (HuggingFace 风格格式)。
        
        输出文件:
            - config.json: 模型配置
            - model.safetensors (或 pytorch_model.bin): 模型权重
            - model.safetensors.index.json: 仅 safetensors 格式生成，不是分片 checkpoint
            - generation_config.json: 默认生成参数
        
        Args:
            output_dir: 输出目录路径
        """
        import os
        import json

        os.makedirs(output_dir, exist_ok=True)

        # 1. 保存配置
        self.config.save_pretrained(output_dir)

        # 2. 保存模型权重 (优先使用 safetensors 格式)
        state_dict = self.state_dict()
        try:
            from safetensors.torch import save_file
            save_file(state_dict, os.path.join(output_dir, "model.safetensors"))
            weight_file = "model.safetensors"
            print(f"[Model] Saved weights in safetensors format to {output_dir}")
        except ImportError:
            # safetensors 未安装时回退到 PyTorch 原生格式
            torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))
            weight_file = "pytorch_model.bin"
            print(f"[Model] Saved weights in PyTorch format to {output_dir}")

        # 3. 单文件 safetensors 可附带索引；PyTorch 回退格式不生成错误索引。
        index_path = os.path.join(output_dir, "model.safetensors.index.json")
        if weight_file == "model.safetensors":
            index = {
                "metadata": {
                    "total_size": sum(
                        value.numel() * value.element_size()
                        for value in state_dict.values()
                    ),
                },
                "weight_map": {key: weight_file for key in state_dict},
            }
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(index, f, indent=2)
        elif os.path.exists(index_path):
            os.remove(index_path)

        # 4. 保存默认生成配置
        gen_config = {
            "bos_token_id": self.config.bos_token_id,
            "eos_token_id": self.config.eos_token_id,
            "pad_token_id": self.config.pad_token_id,
            "do_sample": True,
            "temperature": 0.8,
            "top_k": 50,
            "top_p": 0.9,
            "max_new_tokens": 256,
            "repetition_penalty": 1.1,
        }
        with open(os.path.join(output_dir, "generation_config.json"), "w") as f:
            json.dump(gen_config, f, indent=2)

    @classmethod
    def from_pretrained(cls, model_path: str, device: str = "cpu") -> "GPTForCausalLM":
        """从保存的权重文件加载模型。
        
        自动检测权重格式 (safetensors 或 PyTorch)。
        
        Args:
            model_path: 模型目录路径 (包含 config.json 和权重文件)
            device: 加载到的设备 ("cpu", "cuda", "cuda:0" 等)
            
        Returns:
            加载好权重的模型实例
            
        Raises:
            FileNotFoundError: 如果找不到模型权重文件
        """
        import os

        # 加载配置
        config = GPTConfig.from_pretrained(model_path)
        model = cls(config)

        # 尝试加载 safetensors 格式
        safetensors_path = os.path.join(model_path, "model.safetensors")
        pytorch_path = os.path.join(model_path, "pytorch_model.bin")

        if os.path.exists(safetensors_path):
            from safetensors.torch import load_file
            state_dict = load_file(safetensors_path, device=device)
            model.load_state_dict(state_dict)
            print(f"[Model] Loaded from safetensors: {safetensors_path}")
        elif os.path.exists(pytorch_path):
            state_dict = torch.load(pytorch_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            print(f"[Model] Loaded from PyTorch: {pytorch_path}")
        else:
            raise FileNotFoundError(f"No model weights found in {model_path}")

        return model.to(device)
