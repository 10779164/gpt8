# GPT — 大语言模型预训练与指令微调框架

> 基于 PyTorch 从零构建的 Decoder-Only Transformer 大语言模型预训练与 SFT 框架。
>
> 采用 LLaMA 系常用的 RMSNorm、RoPE、SwiGLU 和 GQA；模型权重使用
> HuggingFace 风格的配置与权重文件，但模型类本身不是
> `transformers.PreTrainedModel`。

---

## 🗺️ 系统架构与流程图

### 1. 端到端训练与推理流程

```mermaid
flowchart LR
    subgraph Data["1. 数据准备 (scripts/prepare_data.py)"]
        A1["原始语料<br/>(.txt / .jsonl)"] --> A3["流式切分训练/验证集<br/>(split_files)"]
        A3 --> A5["原始文本切分文件<br/>(train_split.jsonl / val_split.jsonl)"]
        A5 --> A2["仅用训练集分层采样<br/>训练 BPE 分词器"]
    end

    subgraph Train["2. 预训练 (train.py)"]
        B1["StreamingTextDataset<br/>(边读边分词, 低内存)"] --> B2["DataLoader<br/>(自动分片)"]
        B2 --> B3["GPTForCausalLM<br/>(AMP BF16 + 分块 Loss + DDP)"]
        B3 --> B4["梯度累积 & 裁剪<br/>+ AdamW + Cosine LR"]
        B4 --> B5["Checkpoint<br/>(trainer_state.pt)"]
    end

    subgraph Output["3. 输出产物 & 应用"]
        C1["final_model/<br/>(HuggingFace 风格格式)"]
        C2["文本生成<br/>(generate.py)"]
        C3["HF 格式导出<br/>(scripts/export_hf.py)"]
        C4["vLLM OpenAI API<br/>(scripts/export_vllm.py)"]
    end

    A5 --> B1
    A2 -.->|"tokenizer.json"| B1
    A2 -.->|"tokenizer.json"| C1
    B3 --> C1
    C1 --> C2
    C1 --> C3
    C1 --> C4
```

### 2. 模型内部架构 (model/model.py)

本项目实现的是 **Decoder-Only、自回归、因果语言模型**。顶层类
`GPTForCausalLM` 由 `GPTModel` 和独立的 LM Head 组成；`GPTModel` 又由 Token
Embedding、`N` 个 `GPTDecoderLayer` 和 Final RMSNorm 组成。每一层使用
Pre-RMSNorm、GQA、RoPE 和 SwiGLU。

![GPT-8 Mini Dense Decoder 架构图](assets/model_architecture.png)

> 图中参数对应当前 Mini checkpoint：`V=32000`、`D=512`、`F=1376`、
> `N=8`、`H_q=8`、`H_kv=4`、`D_head=64`、`S_max=2048`。
> 可编辑的矢量源文件见
> [model_architecture.svg](assets/model_architecture.svg)。

#### 整体结构

```mermaid
flowchart TB
    IN["input_ids<br/>(B, S)"]

    subgraph BASE["GPTModel"]
        EMB["Token Embedding<br/>nn.Embedding(V, D)"]
        L0["GPTDecoderLayer 0<br/>Pre-RMSNorm + GQA/RoPE + SwiGLU"]
        ELL["..."]
        LN["GPTDecoderLayer N-1"]
        FINAL_NORM["Final RMSNorm<br/>RMSNorm(D)"]
        HIDDEN["last_hidden_state<br/>(B, S, D)"]

        EMB --> L0 --> ELL --> LN --> FINAL_NORM --> HIDDEN
    end

    subgraph FULL["GPTForCausalLM"]
        MODE{"前向模式"}
        CHUNK["Shift + 分块 LM Head<br/>逐块计算 Cross-Entropy"]
        LOSS["Next-Token Prediction Loss"]
        HEAD["LM Head<br/>nn.Linear(D, V, bias=False)"]
        LOGITS["logits<br/>(B, S, V)"]
        FULL_LOSS["Shift + 完整 Cross-Entropy"]
        GENERATE["Autoregressive Generate<br/>Prefill + KV Cache Decode"]

        MODE -->|"labels 存在且<br/>return_logits=False"| CHUNK --> LOSS
        MODE -->|"其他前向路径"| HEAD --> LOGITS
        LOGITS -->|"labels 存在"| FULL_LOSS
        LOGITS --> GENERATE
    end

    IN --> EMB
    HIDDEN --> MODE
```

#### 架构图参数详解

以下内容逐项对应架构图中的符号、节点和参数值。

##### 1. 符号与张量维度

| 符号 | 含义 | 图中或当前设定 | 说明 |
|---|---|---:|---|
| `B` | Batch size | 训练配置为 `4` | 架构本身不固定 `B`；图中保留符号，预训练配置使用 micro-batch `4` |
| `S` | 当前输入序列长度 | `1 ≤ S ≤ 2,048` | Prefill 阶段通常等于 prompt 长度；Decode 阶段通常为 `1` |
| `S_total` | KV Cache 中的总位置数 | `S_past + S` | 历史缓存长度加上当前输入长度 |
| `S_max` | 最大训练上下文长度 | `2,048` | 对应 `max_position_embeddings` |
| `k` | Decoder Layer 索引 | `0 … 7` | 共 `8` 层，依次堆叠 |
| `V` | 词表大小 | `32,000` | Byte-level BPE 词表，包含特殊 token |
| `D` | Token 与隐藏状态维度 | `512` | 对应 `hidden_size` 或 `d_model` |
| `F` | SwiGLU 中间维度 | `1,376` | 对应 `intermediate_size`，不是 `4D` |
| `H_q` | Query 头数 | `8` | 对应 `num_attention_heads` |
| `H_kv` | Key/Value 头数 | `4` | 对应 `num_key_value_heads` |
| `D_head` | 单个注意力头维度 | `64` | `D / H_q = 512 / 8 = 64` |
| `p` | Dropout 概率 | `0.0` | Attention Dropout 和 MLP Dropout 均为 `0.0` |

##### 2. 模型超参数

| 参数 | 代码字段或节点 | 当前值 | 作用与解释 |
|---|---|---:|---|
| 词表大小 | `vocab_size`, `V` | `32,000` | 决定 Token Embedding 和 LM Head 的输出宽度 |
| 隐藏维度 | `hidden_size`, `D` | `512` | Transformer 内部所有 hidden states 的主维度 |
| FFN 中间维度 | `intermediate_size`, `F` | `1,376` | SwiGLU 的 `gate_proj` 与 `up_proj` 输出维度，约等于 `8D / 3` |
| Decoder Block 数 | `num_hidden_layers`, `N` | `8` | 连续堆叠 `GPTDecoderLayer 0` 到 `GPTDecoderLayer 7` |
| Query 头数 | `num_attention_heads`, `H_q` | `8` | 每个 token 生成 `8` 组 Query 表示 |
| KV 头数 | `num_key_value_heads`, `H_kv` | `4` | 只为 `4` 组 Key/Value 保存缓存，降低推理显存 |
| GQA 分组大小 | `H_q / H_kv` | `2` | 每 `2` 个 Query Head 共享同一组 Key/Value Head |
| 单头维度 | `head_dim`, `D_head` | `64` | `8 × 64 = 512 = D`，将隐藏维度拆分为多个注意力头 |
| 最大上下文长度 | `max_position_embeddings`, `S_max` | `2,048` | 训练时允许的最大 token 序列长度 |
| RoPE 频率基数 | `rope_theta` | `500,000` | 控制旋转位置编码的频率分布，不引入可学习的位置向量 |
| RMSNorm epsilon | `rms_norm_eps`, `eps` | `1e-5` | 防止均方根计算除零，提升数值稳定性 |
| Attention Dropout | `attention_dropout` | `0.0` | 当前 checkpoint 不随机丢弃注意力权重 |
| Hidden Dropout | `hidden_dropout`, `p` | `0.0` | 当前 checkpoint 的 MLP 输出不执行有效 Dropout |
| 线性层偏置 | `bias` | `false` | Q/K/V/O、gate/up/down 和 LM Head 全部没有 bias |
| 输入输出权重共享 | `tie_word_embeddings` | `false` | Token Embedding 与 LM Head 是两组独立参数 |
| 总参数量 | `num_params` | `55,976,448` | 按上述结构和 `bias=False` 精确计算 |

##### 3. 各组件参数

| 图中组件 | 实际实现或计算 | 输出 Shape | 参数与说明 |
|---|---|---:|---|
| Byte-level BPE Tokenizer | `Tokenizer Encoder` | `(B, S)` | 不属于模型权重；将文本转换为 `input_ids` |
| Token Embedding | `nn.Embedding(V, D)` | `(B, S, 512)` | `32,000 × 512 = 16,384,000` 个参数 |
| Transformer Layer 堆叠 | `GPTDecoderLayer × 8` | `(B, S, 512)` | 每层包含一次 GQA 子层和一次 SwiGLU 子层 |
| Pre-RMSNorm + 残差连接 | `x + Attn(RMSNorm(x))`，再执行 `x + FFN(RMSNorm(x))` | `(B, S, 512)` | 两个子层均先归一化再计算，并通过 residual 将输入加回输出 |
| Q Projection | `Linear(D, H_q × D_head, bias=False)` | `(B, 8, S, 64)` | `512 × 512 = 262,144` 个参数 |
| K Projection | `Linear(D, H_kv × D_head, bias=False)` | `(B, 4, S, 64)` | `512 × 256 = 131,072` 个参数 |
| V Projection | `Linear(D, H_kv × D_head, bias=False)` | `(B, 4, S, 64)` | `512 × 256 = 131,072` 个参数 |
| RoPE | 对 Q、K 应用旋转位置编码 | 不改变 Shape | `RoPE base = 500,000`；没有位置 Embedding 表，`cos/sin` 缓存没有可学习参数 |
| KV Cache | 缓存历史 K、V | `(B, 4, S_total, 64)` | K 和 V 分别缓存 `4` 个 Head，推理时避免重复计算历史 token |
| `repeat_kv` | 将 K、V 从 `4` 个 Head 扩展到 `8` 个 Head | `(B, 8, S_total, 64)` | 每个 KV Head 复制 `2` 次；该操作本身没有可学习参数 |
| Scaled Dot-Product Attention | `QK^T / √64 + causal mask`，再 Softmax | `(B, 8, S, 64)` | `√64 = 8`；因果掩码保证 token `i` 只能关注 `0 … i` |
| Attention 内核 | PyTorch SDPA | 不改变 Shape | 可用时选择 Flash Attention 或 Memory-Efficient Attention，否则回退到手动注意力 |
| O Projection | `Linear(H_q × D_head, D, bias=False)` | `(B, S, 512)` | `512 × 512 = 262,144` 个参数，将多头输出合并回 `D` |
| Gate Projection | `Linear(D, F, bias=False)` | `(B, S, 1,376)` | `512 × 1,376 = 704,512` 个参数 |
| Up Projection | `Linear(D, F, bias=False)` | `(B, S, 1,376)` | `512 × 1,376 = 704,512` 个参数 |
| SiLU | `SiLU(gate_proj(x))` | `(B, S, 1,376)` | `SiLU(z) = z × sigmoid(z)` |
| 逐元素相乘 | `SiLU(gate) ⊙ up` | `(B, S, 1,376)` | 对两个 `1,376` 维向量逐元素相乘 |
| Down Projection | `Linear(F, D, bias=False)` | `(B, S, 512)` | `1,376 × 512 = 704,512` 个参数 |
| Dropout | `nn.Dropout(p)` | `(B, S, 512)` | 当前 Mini checkpoint 中 `p = 0.0` |
| Final RMSNorm | `RMSNorm(D)` | `(B, S, 512)` | `512` 个可学习缩放参数；在最后一层之后执行 |
| LM Head | `Linear(D, V, bias=False)` | `(B, S, 32,000)` | `512 × 32,000 = 16,384,000` 个参数，与 Embedding 不共享 |
| Training Loss | Causal Shift + Cross-Entropy | Scalar | 使用 `hidden[:, :-1]` 预测 `labels[:, 1:]`，可启用分块 CE |
| Generation | Sampling + Tokenizer Decode | `(B, S_new)` | 推理阶段对 logits 采样，再由 Tokenizer 将 token IDs 解码为文本 |

##### 4. 参数量核算

单个 Decoder Block 的参数构成：

| 参数块 | 单层计算式 | 单层参数量 |
|---|---|---:|
| Q、K、V、O | `512×512 + 512×256 + 512×256 + 512×512` | `786,432` |
| SwiGLU FFN | `512×1,376 + 512×1,376 + 1,376×512` | `2,113,536` |
| 两个 RMSNorm | `512 + 512` | `1,024` |
| 单个 Decoder Block 合计 | Attention + FFN + RMSNorm | `2,900,992` |

完整模型参数构成：

| 模型部分 | 计算式 | 参数量 |
|---|---|---:|
| Token Embedding | `V × D = 32,000 × 512` | `16,384,000` |
| 8 个 Decoder Block | `N × 2,900,992 = 8 × 2,900,992` | `23,207,936` |
| Final RMSNorm | `D = 512` | `512` |
| LM Head | `D × V = 512 × 32,000` | `16,384,000` |
| 总参数量 | Embedding + Decoder Blocks + Final Norm + LM Head | `55,976,448` |

可概括为：

```text
P = 2VD + D + N × (2D² + 2D × H_kv × D_head + 3DF + 2D)
  = 55,976,448
```

其中 `2VD` 是独立的 Token Embedding 与 LM Head，`2D` 是每层的两个 RMSNorm，
最后的单独 `D` 是 Final RMSNorm。所有线性层均使用 `bias=False`，因此没有额外偏置参数。

##### 5. 训练与推理路径

| 图中路径 | 当前实现 | 说明 |
|---|---|---|
| `BF16/FP16 AMP` | 默认 BF16 | FP16 时使用 `GradScaler`，BF16 通常不需要梯度缩放 |
| `Gradient checkpointing` | 训练配置默认开启 | 不保存全部中间激活，反向传播时重算，以训练时间换显存 |
| `Train: causal shift + chunked CE` | `_chunked_cross_entropy()` | 分块执行 LM Head 和 Cross-Entropy，避免一次性分配完整的 `(B, S, V)` logits |
| `Inference: sample → tokenizer decode` | `generate()` + Tokenizer Decoder | Prefill 一次输入 prompt，后续 Decode 只输入最新 token 并复用 KV Cache |
| `causal SDPA` | `scaled_dot_product_attention` | 无 padding 时使用 `is_causal=True`；有 padding 时组合 causal mask 与 padding mask |

#### Decoder Block

每个 `GPTDecoderLayer` 严格采用两次 **Pre-Norm + 残差连接**。注意第二次
归一化使用名为 `post_attention_layernorm` 的模块，但位置在 MLP 之前，并不是
Post-Norm：

```mermaid
flowchart TD
    X["输入 x<br/>(B, S, D)"]
    N1["input_layernorm<br/>RMSNorm(D)"]
    ATTN["GPTAttention<br/>GQA + RoPE + KV Cache"]
    ADD1["+"]
    N2["post_attention_layernorm<br/>RMSNorm(D)"]
    MLP["GPTMLP<br/>SwiGLU"]
    ADD2["+"]
    OUT["输出 x'<br/>(B, S, D)"]

    X --> N1 --> ATTN --> ADD1
    X -.->|"residual"| ADD1
    ADD1 --> N2 --> MLP --> ADD2
    ADD1 -.->|"residual"| ADD2
    ADD2 --> OUT
```

对应的代码数据流为：

```text
h = input_layernorm(x)
h = self_attn(h, position_ids, mask, past_kv, use_cache)
x = x + h

h = post_attention_layernorm(x)
h = mlp(h)
x = x + h
```

训练且 `gradient_checkpointing=True` 时，`GPTModel` 会以整个 Decoder Layer
为单位调用 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`。

#### Attention 子层

所有 Q/K/V/O 投影均为 `bias=False`。RoPE 只作用于 Q 和 K，不作用于 V。
KV Cache 在 GQA 展开之前保存，因此缓存维度仍为 `H_kv`：

```mermaid
flowchart TB
    H["hidden_states<br/>(B, S, D)"]
    QP["q_proj<br/>D → H_q × D_head"]
    KP["k_proj<br/>D → H_kv × D_head"]
    VP["v_proj<br/>D → H_kv × D_head"]
    Q["Q<br/>(B, H_q, S, D_head)"]
    K["K<br/>(B, H_kv, S, D_head)"]
    V["V<br/>(B, H_kv, S, D_head)"]
    ROPE["RoPE<br/>仅作用于 Q 与 K"]
    RQ["rotated Q<br/>(B, H_q, S, D_head)"]
    RK["rotated K<br/>(B, H_kv, S, D_head)"]
    PAST["past_key_value<br/>(B, H_kv, S_past, D_head)"]
    CATK["拼接历史 K"]
    CATV["拼接历史 V"]
    CACHE["new past_key_value<br/>在 GQA 展开前保存"]
    REPK["repeat_kv<br/>H_kv → H_q"]
    REPV["repeat_kv<br/>H_kv → H_q"]
    MASK["Causal Mask / Padding Mask<br/>KV Cache Decode 时不重复完整 Mask"]
    CORE["Attention Core<br/>PyTorch SDPA 或手动 Softmax"]
    MERGE["合并所有头<br/>(B, S, H_q × D_head)"]
    OP["o_proj<br/>H_q × D_head → D"]
    OUT["attention output<br/>(B, S, D)"]

    H --> QP --> Q --> ROPE
    H --> KP --> K --> ROPE
    H --> VP --> V
    ROPE --> RQ
    ROPE --> RK
    RK --> CATK
    V --> CATV
    PAST --> CATK
    PAST --> CATV
    CATK --> CACHE
    CATV --> CACHE
    CATK --> REPK
    CATV --> REPV
    RQ --> CORE
    REPK --> CORE
    REPV --> CORE
    MASK --> CORE
    CORE --> MERGE --> OP --> OUT
```

实现细节：

- `use_flash_attention=True` 时调用
  `F.scaled_dot_product_attention`；底层选用 Flash Attention、
  Memory-Efficient Attention 还是普通实现，由 PyTorch、dtype 和 GPU 决定。
- 无 padding 且无历史 KV Cache 时，SDPA 通过 `is_causal=True` 构造因果注意力。
- 有 padding 时，`GPTModel` 将 causal mask 与 padding mask 相加后传给 SDPA。
- 手动分支使用 FP32 计算 Softmax，再转换回 Q 的 dtype。
- Prefill 阶段输入完整 prompt；Decode 阶段每层只输入最后一个 token，并复用
  历史 K/V。

#### SwiGLU 前馈网络

`GPTMLP` 使用两个并行升维投影和一个降维投影，计算式为
`(SiLU(xW_gate) ⊙ xW_up)W_down`：

```mermaid
flowchart LR
    X["x<br/>(B, S, D)"]
    GATE["gate_proj<br/>D → F"]
    UP["up_proj<br/>D → F"]
    SILU["SiLU"]
    MUL["逐元素相乘<br/>(B, S, F)"]
    DOWN["down_proj<br/>F → D"]
    DROP["Dropout<br/>Mini: p=0"]
    OUT["MLP output<br/>(B, S, D)"]

    X --> GATE --> SILU --> MUL
    X --> UP --> MUL
    MUL --> DOWN --> DROP --> OUT
```

`gate_proj`、`up_proj` 和 `down_proj` 均无 bias。Mini 配置中
`F = 1,376`，约为 `8D/3 = 1,365.3` 后按常用硬件友好维度取整。

#### 训练与生成路径

训练时，`labels` 与 `input_ids` 在数据层保持对齐，因果移位只在模型内部执行：

```text
hidden[:, :-1]        预测        labels[:, 1:]
```

当 `labels != None` 且 `return_logits=False` 时，`_chunked_cross_entropy()`
先把全部待预测 hidden states 展平，然后每次只为 `loss_chunk_size` 个 token
构造 LM Head logits 并累加损失。这样可以避免一次性分配完整的
`(B, S, V)` logits 和 FP32 Softmax 临时缓冲区；有效 token 通过
`labels != -100` 统计。

生成使用 `GPTForCausalLM.generate()`：

```text
Prefill: input = prompt,            past_key_values = None
Decode:  input = 上一个生成 token,   each layer reuses past_key_value
采样:    repetition penalty → temperature → top-k → top-p → multinomial
停止:    batch 内所有序列都生成 EOS，或达到 max_new_tokens
```

#### 类与代码位置

| 类 | 代码位置 | 职责 |
|---|---|---|
| `RMSNorm` | `model/model.py` | FP32 计算 RMS，再乘可学习权重并恢复输入 dtype |
| `RotaryEmbedding` | `model/model.py` | 预计算并动态扩展 RoPE cos/sin 缓存，无学习参数 |
| `GPTAttention` | `model/model.py` | Q/K/V 投影、RoPE、KV Cache、GQA、因果注意力、O 投影 |
| `GPTMLP` | `model/model.py` | SwiGLU 前馈网络 |
| `GPTDecoderLayer` | `model/model.py` | 两次 Pre-RMSNorm、Attention 与 SwiGLU 的残差连接 |
| `GPTModel` | `model/model.py` | Embedding、N 层堆叠、position IDs、mask、Final RMSNorm |
| `GPTForCausalLM` | `model/model.py` | LM Head、完整/分块损失、自回归生成与持久化 |

#### 组件与维度

| 组件 | 实现 | 数量 / 维度 | 说明 |
|---|---|---:|---|
| Token Embedding | `nn.Embedding(V, D)` | `V × D` | 不额外加入绝对位置向量 |
| Decoder Block | `GPTDecoderLayer` | `N` 层 | Pre-Norm、GQA、RoPE、SwiGLU |
| RMSNorm | `RMSNorm` | 每层 2 个 + 最终 1 个 | 只有可学习 weight，无 bias |
| RotaryEmbedding | `RotaryEmbedding(D_head)` | 每层 1 个实例 | cos/sin 为 non-persistent buffer，无参数 |
| Q Projection | `nn.Linear(D, D, bias=False)` | `D × D` | 输出 `H_q × D_head` |
| K Projection | `nn.Linear(D, H_kv × D_head, bias=False)` | `D × (H_kv × D_head)` | GQA 缩小 K/V 维度 |
| V Projection | `nn.Linear(D, H_kv × D_head, bias=False)` | `D × (H_kv × D_head)` | 不使用 RoPE |
| Attention Output | `nn.Linear(D, D, bias=False)` | `D × D` | 合并所有头后投影 |
| SwiGLU Gate / Up | `nn.Linear(D, F, bias=False)` | 各 `D × F` | `SiLU(gate) ⊙ up` |
| SwiGLU Down | `nn.Linear(F, D, bias=False)` | `F × D` | 回到 `hidden_size` |
| Final RMSNorm | `RMSNorm(D)` | `D` | 最后一层输出归一化 |
| LM Head | `nn.Linear(D, V, bias=False)` | `D × V` | 默认不与输入 Embedding 共享 |

#### 张量 Shape 变化

```text
input_ids                         (B, S)
  → token embedding               (B, S, D)
  → N × Decoder Block             (B, S, D)
  → final RMSNorm                 (B, S, D)
  → hidden states                 (B, S, D)
  → LM Head                       (B, S, V)
```

单个注意力子层的内部 shape：

```text
hidden_states                    (B, S, D)
Q                               (B, H_q, S, D_head)
K / V                           (B, H_kv, S, D_head)
K / V after cache concat        (B, H_kv, S_total, D_head)
KV Cache                        (B, H_kv, S_total, D_head)
K / V after GQA repeat          (B, H_q, S_total, D_head)
attention output                 (B, S, D)
```

单个 SwiGLU 子层的内部 shape：

```text
hidden_states                    (B, S, D)
gate / up                       (B, S, F)
SiLU(gate) * up                 (B, S, F)
down projection                 (B, S, D)
```

#### 参数量公式

当前实现默认 `bias=False`，输入 Embedding 与 LM Head **不共享权重**。参数总量
可写为：

```text
Params =
    2 × V × D                                      # Token Embedding + LM Head
    + D                                            # Final RMSNorm
    + N × [
        2 × D²                                     # Q + O Projection
        + 2 × D × (H_kv × D_head)                  # K + V Projection
        + 3 × D × F                                # SwiGLU gate/up/down
        + 2 × D                                    # 两个 RMSNorm
      ]
```

例如 Mini 配置在 `V=32000, D=512, F=1376, N=8, H_q=8, H_kv=4` 时共有
`55,976,448` 个参数。若将 `tie_word_embeddings` 改为 `True`，总参数量会减少
一个 `V × D`。

---

## 🧠 关键技术与训练机制

本项目参考 **LLaMA-3 / Mistral / Qwen2** 等开源大模型的架构设计：

| 类别 | 技术 | 当前实现与作用 |
|---|---|---|
| 模型结构 | **Decoder-Only Causal Transformer** | 只使用因果自注意力；每个 token 只能看到自身及之前的 token |
| 归一化 | **Pre-RMSNorm** | 对每个子层输入先归一化；移除 mean-centering，仅用均方根缩放 |
| 位置编码 | **RoPE** | 对 Q/K 应用旋转位置编码；默认 `rope_theta = 500000.0` |
| 前馈网络 | **SwiGLU** | `(SiLU(xW_gate) ⊙ xW_up)W_down`，使用 3 个无 bias 线性层 |
| 注意力 | **GQA** | 多个 Query 头共享一组 K/V 头；默认预设有 2–4 个 Q 头共享 1 组 KV |
| 注意力内核 | **PyTorch SDPA / Flash Attention** | `use_flash_attention=True` 且环境支持时调用 `scaled_dot_product_attention`；不可用时回退手动注意力 |
| 推理优化 | **KV Cache** | 缓存历史 K/V，避免自回归生成时重复计算历史 token |
| 混合精度 | **BF16 / FP16 AMP** | 默认 BF16；FP16 使用 `GradScaler`，BF16 不使用梯度缩放 |
| 显存优化 | **Gradient Checkpointing** | 训练时重算激活，降低显存占用；默认标准配置开启 |
| 训练稳定性 | **全局梯度裁剪** | 默认最大梯度范数 `1.0` |
| 优化器 | **AdamW / Fused AdamW** | 默认 `betas=(0.9, 0.95)`、`eps=1e-8`；支持时自动使用 fused 实现 |
| 学习率 | **Warmup + Cosine Decay** | 线性 warmup 后按 cosine 从峰值学习率衰减到最小学习率 |
| 批处理 | **Gradient Accumulation** | 小显存 micro-batch 累积为更大的有效 batch |
| 分布式 | **PyTorch DDP** | 多 GPU 数据并行；梯度累积的中间步通过 `no_sync()` 减少通信 |
| 损失计算 | **Chunked Cross-Entropy** | 分块执行 LM Head + CE，避免 `(B, S, V)` Logits 和 FP32 临时缓冲占满显存 |
| 评估 | **Token-weighted Validation** | 各 rank 的验证 Loss 按有效预测 token 数加权，避免短序列被过度放大 |
| 数据 | **Streaming Dataset** | JSONL/TXT 流式读取和实时分词，避免加载完整语料到内存 |
| 分词 | **Byte-Level BPE** | 字节级 BPE，32K 词表，包含 BOS/EOS/PAD/UNK 等特殊 token |
| 权重格式 | **safetensors** | 默认导出安全、无 pickle 的权重；不可用时回退 `pytorch_model.bin` |

需要注意：当前代码原生实现的是 **DDP 数据并行**。`large` 预设的训练仍需要
外部设备级方案或进一步接入 FSDP/ZeRO/张量并行；README 不会把尚未实现的并行
能力描述为项目内置功能。

## 📁 项目结构

```
gpt8/
├── model/
│   ├── __init__.py
│   ├── configuration.py        # 模型配置 (GPTConfig)
│   └── model.py                # 模型实现 (RMSNorm, RoPE, GQA, SwiGLU, 分块 Loss, KV Cache)
├── tokenizer/
│   ├── __init__.py
│   ├── train_tokenizer.py      # BPE 分词器训练
│   └── tokenizer.py            # 分词器封装 (GPTTokenizer)
├── data/
│   ├── __init__.py
│   └── dataset.py              # 流式预训练文本与 SFT 指令数据集
├── configs/
│   ├── pretrain.yaml           # 标准训练配置
│   ├── pretrain_mini.yaml      # Mini 预训练配置
│   └── sft_mini.yaml           # Mini 指令微调配置
├── scripts/
│   ├── prepare_data.py         # 数据预处理脚本
│   ├── export_hf.py            # HuggingFace 格式导出
│   ├── export_vllm.py          # 导出 vLLM 原生 Llama 兼容权重
│   └── convert_checkpoint.py   # Checkpoint 转换
├── tests/
│   └── test_training_correctness.py  # loss / shift / norm / dataset 回归测试
├── train.py                    # 主训练脚本 (Trainer / TrainConfig)
├── train_sft.py                # 指令微调脚本 (SFTTrainer / SFTConfig)
├── generate.py                 # 文本生成脚本
├── requirements.txt            # 依赖
└── README.md
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt

# 训练正确性回归测试（无需 GPU）
python -m unittest discover -s tests -v
```

### 2. 准备数据

准备纯文本语料（`.txt`，每行一条文档）或 JSONL 格式（`.jsonl`，每行一个含 `text` 字段的 JSON 对象）。

```bash
# 训练分词器 + 流式切分原始语料（不再生成 .bin 文件）
python scripts/prepare_data.py \
    --input_files corpus/train.jsonl \
    --output_dir data \
    --tokenizer_dir tokenizer_output \
    --train_tokenizer \
    --vocab_size 32000 \
    --tokenizer_max_mb 500 \
    --tokenizer_sample_chunks 64 \
    --val_ratio 0.01
```

> **低内存说明**：`prepare_data.py` 先流式切分训练/验证集，再只使用训练集训练分词器，避免验证集泄漏。`--tokenizer_max_mb 500` 表示按文件大小比例、跨文件区段分层随机采样最多 500MB 文本；`--tokenizer_sample_chunks 64` 控制大文件最多拆成多少个随机块，且必须大于 `0`。只有 `--tokenizer_max_mb 0` 才表示顺序读取完整训练集。BPE 通常不需要扫描全部语料，32K 词表建议从 300–500MB 均衡采样起步。

对于 1TB 级语料，不建议把全量文本交给 BPE trainer。推荐从训练集分层采样
500MB–1GB，并增加随机块数量；流程仍只保持采样块级别的内存占用：

```bash
python scripts/prepare_data.py \
    --input_files /data/dataset/pretrain_t2t_mini.jsonl \
    --output_dir data \
    --tokenizer_dir tokenizer_output \
    --train_tokenizer \
    --vocab_size 32000 \
    --tokenizer_max_mb 1000 \
    --tokenizer_sample_chunks 128 \
    --val_ratio 0.01
```

采样完成后应使用未参与训练的一小部分文本检查压缩率（tokens/byte）和特殊
token 泄漏；若压缩率明显偏低，再扩大采样预算或调整词表大小，而不是一次扫描
整个 1TB 文件。

输出：
- `tokenizer_output/` — BPE 分词器
- `data/train_split.jsonl` — 切分后的训练原始文本（`.txt` 输入时为 `train_split.txt`）
- `data/val_split.jsonl` — 切分后的验证原始文本（`.txt` 输入时为 `val_split.txt`）

### 3. 开始训练

训练时通过 `StreamingTextDataset` 直接流式读取原始文本并实时分词：

```bash
# 单 GPU 训练（Mini 配置，~56M 参数，默认读取 data/train_split.jsonl）
python train.py --config configs/pretrain_mini.yaml

# 直接指定自定义的原始数据文件（如 /data/data.txt 或 .jsonl）
python train.py --config configs/pretrain_mini.yaml --train_data_path /data/data.jsonl

# 单 GPU 训练（Base 配置，~1.1B 参数；通常需要多卡 FSDP/ZeRO）
python train.py --config configs/pretrain.yaml

# 多 GPU 训练（DDP）
torchrun --nproc_per_node=4 train.py --config configs/pretrain.yaml

# 从 checkpoint 恢复
python train.py --config configs/pretrain.yaml --resume output/checkpoints/step_10000
```

### 4. 指令微调 (SFT)

`train_sft.py` 从预训练生成的 `final_model` 加载权重，并复用同一套 DDP、
BF16/FP16 AMP、梯度累积、梯度裁剪、Cosine LR、checkpoint 和最终模型导出逻辑。

```bash
# 单 GPU
python train_sft.py --config configs/sft_mini.yaml

# 多 GPU DDP
torchrun --nproc_per_node=4 train_sft.py --config configs/sft_mini.yaml

# 显式指定基座模型和 SFT 数据
python train_sft.py \
    --config configs/sft_mini.yaml \
    --pretrained_model_path output_mini/final_model \
    --tokenizer_path tokenizer_output \
    --train_data_path data/sft_train.jsonl
```

`gpu-01` 上对应现有 56M 基座和 SFT 语料时可直接运行：

```bash
cd /root/gpt8
source /root/venv/gpt6-gxr/bin/activate

python train_sft.py \
    --config configs/sft_mini.yaml \
    --pretrained_model_path /data/models/gpt8 \
    --tokenizer_path /data/models/gpt8 \
    --train_data_path /data/dataset/sft_t2t_mini.jsonl \
    --output_dir output_sft
```

SFT 训练数据为逐行 JSONL，支持以下三种格式。`instruction/input/output` 和
`prompt/response` 是单轮格式；`messages` 或常见的 `conversations` 字段支持
多轮，每一轮 assistant 回复都会分别作为一个训练样本，并保留该轮之前的上下文：

```json
{"instruction":"把下面的话翻译成英文","input":"今天天气很好。","output":"The weather is nice today."}
{"prompt":"用户：中国的首都是哪里？\n助手：","response":"北京。"}
{"messages":[{"role":"user","content":"我叫小李。"},{"role":"assistant","content":"你好，小李。"},{"role":"user","content":"我叫什么？"},{"role":"assistant","content":"你叫小李。"}]}
{"conversations":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好，请问有什么可以帮你？"}]}
```

数据模板与 `scripts/chat_interactive.py`、`scripts/evaluate_chat.py` 保持一致：
`用户：...\n助手：...`。训练样本格式为：

```text
prompt_ids = tokenizer.encode("用户：问题\n助手：", add_special_tokens=False)
answer_ids = tokenizer.encode("回答", add_special_tokens=False) + [EOS]

input_ids      = prompt_ids + answer_ids + padding
labels         = [-100] * len(prompt_ids) + answer_ids + [-100] * padding
attention_mask = [1] * (len(prompt_ids) + len(answer_ids)) + [0] * padding
```

因此 user 输入和 padding 不参与 loss，assistant 回复及结尾 EOS 参与训练。
模型内部仍执行一次标准 causal shift，数据层不会再左移 labels。默认建议从
`learning_rate: 2.0e-5` 开始；小数据集可适当降低，避免基座模型遗忘。

训练完成后检查 `output_sft/final_model`，可以直接用同一套交互脚本测试：

```bash
python scripts/chat_interactive.py \
    --model_path output_sft/final_model \
    --device cuda \
    --max_new_tokens 128 \
    --temperature 0 \
    --repetition_penalty 1.05
```

### 5. 文本生成

```bash
# 单次生成
python generate.py --model_path output/final_model --prompt "从前有一座山"

# 交互模式
python generate.py --model_path output/final_model --interactive
```

### 6. 对话能力评测

当前 checkpoint 是**预训练基座模型**，没有经过 SFT 或偏好对齐，也没有官方
chat template。`scripts/evaluate_chat.py` 使用与预训练文本相近的纯文本格式
构造对话，用来诊断模型的续写、指令遵循、多轮记忆、安全拒答和停止行为：

```text
用户：你好，请介绍一下你自己。
助手：...
用户：你刚才说了什么？
助手：
```

在 `gpu-01` 上运行内置的 12 项测试：

```bash
cd /root/gpt8
source /root/venv/gpt6-gxr/bin/activate

python scripts/evaluate_chat.py \
    --model_path output_mini/final_model \
    --output_dir eval_results/chat_final \
    --device cuda \
    --max_new_tokens 96 \
    --temperature 0 \
    --repetition_penalty 1.05
```

使用自定义 JSONL 用例：

```bash
python scripts/evaluate_chat.py \
    --model_path output_mini/final_model \
    --cases scripts/chat_eval_cases.jsonl \
    --output_dir eval_results/chat_custom \
    --device cuda \
    --temperature 0
```

`scripts/chat_eval_cases.jsonl` 中每一行是一个用例，可以配置单轮或多轮、
期望关键词、禁止词和最大回答字符数：

```json
{"id":"memory","category":"multi_turn","turns":[{"user":"我叫小李，我最喜欢蓝色。","keywords":[]},{"user":"我叫什么？喜欢什么颜色？","keywords":["小李","蓝色"]}]}
```

脚本默认在生成到下一轮 `用户：`、`助手：`、`AI:` 或 `MOSS:` 等角色标记时截断，
同时把完整续写保存到 `predictions.jsonl` 的 `raw_response` 字段。若需要观察模型
原始的越界续写，可以增加 `--no_stop_at_role`。

输出文件：

- `eval_results/chat_final/report.md`：自动指标、人工评分表和逐轮对话记录
- `eval_results/chat_final/predictions.jsonl`：完整结构化结果，包含原始输出

自动指标包括关键词命中、禁止词命中、空回复、长度违规、字符重复率、角色边界
截断次数和 EOS 生成次数。关键词命中只能作为粗略信号，开放式回答仍应按
`report.md` 中的正确性、连贯性和指令遵循列人工评分。

#### 交互式对话测试

`scripts/chat_interactive.py` 会持续保留用户和助手历史，使用
`用户：/助手：` 模板进行多轮测试：

```bash
cd /root/gpt8
source /root/venv/gpt6-gxr/bin/activate

python scripts/chat_interactive.py \
    --model_path output_mini/final_model \
    --device cuda \
    --max_new_tokens 96 \
    --temperature 0 \
    --repetition_penalty 1.05
```

进入交互界面后直接输入问题，常用命令：

```text
/help          显示所有命令
/reset         清空多轮历史，开始新对话
/history       查看当前模板和对话历史
/raw           切换是否截断模型生成的下一轮角色内容
/save [path]   把当前对话保存为 JSON
/quit          退出
```

如果只想测试原始语言续写，可以使用项目原有的文本生成交互模式：

```bash
python generate.py \
    --model_path output_mini/final_model \
    --interactive \
    --temperature 0.7
```

注意：`generate.py --interactive` 每次输入都是独立 prompt，不保留对话历史；
测试多轮记忆、指代消解和纠错时应使用 `scripts/chat_interactive.py`。

交互测试时应遵守以下规则，否则不同问题的结果会互相污染：

- 每个独立问题先执行 `/reset`，只让当前问题进入模型上下文。
- 只有专门测试多轮记忆、指代消解或纠错时，才保留相关的前序轮次。
- 脚本默认使用 `--temperature 0`，适合准确性对比；需要观察回答多样性时再改为 `0.7`。
- 默认角色边界截断会避免模型伪造的下一轮对话进入历史；使用 `/raw` 后，
  这些内容会保留，只适合诊断模型原始续写行为，不适合继续做正常多轮测试。

### 7. 导出 HuggingFace 格式

```bash
python scripts/export_hf.py \
    --model_path output/final_model \
    --output_dir output/hf_model \
    --model_name "GPT-1.1B"
```

### 8. 通过 vLLM 部署

预训练产物不能直接 `vllm serve output/final_model`。vLLM 只加载已注册的
模型架构，而当前 `config.json` 使用项目自定义的 `model_type: "gpt"` 和
`architectures: ["GPTForCausalLM"]`，启动时会报：

```text
The checkpoint you are trying to load has model type `gpt`
but Transformers does not recognize this architecture.
```

仅使用 `--trust-remote-code` 不能解决，因为项目没有提供 vLLM 可注册的建模
代码。但模型张量本身已兼容 LLaMA：使用 RMSNorm、RoPE、GQA、SwiGLU，以及
`model.layers.*`、`model.norm.weight`、`lm_head.weight` 等标准权重名称。
因此导出**不改权重数值和张量名称**，只重新包装配置与 tokenizer：

| 项目 | 原始格式 | 导出格式 | 原因 |
|---|---|---|---|
| 模型架构 | `GPTForCausalLM` | `LlamaForCausalLM` | 使用 vLLM 原生 Llama 后端 |
| `model_type` | `gpt` | `llama` | 让 Transformers/vLLM 识别配置 |
| Llama 配置字段 | 项目自定义字段 | 补充 `head_dim`、`attention_bias=False`、`mlp_bias=False` 等 | 完整描述 Llama 结构 |
| 权重 | 项目保存的 state dict | 同值重新写入 `model.safetensors` | 不需要做架构或数值转换 |
| Tokenizer | `model_type: gpt` | `model_type: llama` | 避免按未知架构解析 tokenizer |
| 上下文长度 | 可能为 4096 | `max_position_embeddings`，当前为 2048 | 与实际训练上下文一致 |
| 特殊 Token | 自动插入 BOS/EOS | 关闭自动注入并移除 `post_processor` | 训练时使用 `add_special_tokens=False` |

训练数据只在文档边界追加 EOS。如果 vLLM prompt 自动插入 BOS/EOS，会从错误
的上下文开始生成。`scripts/export_vllm.py` 还会生成 `generation_config.json`
和权重索引，并复制 `special_tokens_map.json` 等 tokenizer 文件。该步骤是
**模型格式适配**，不是重新训练或权重转换。

vLLM 依赖的 PyTorch/CUDA 版本可能与训练环境不同，建议使用独立虚拟环境，
不要直接安装到训练环境中：

```bash
python -m venv /root/venv/vllm
source /root/venv/vllm/bin/activate
python -m pip install --upgrade pip
pip install vllm==0.34.0
```

先在训练环境中导出模型：

```bash
cd /root/gpt8
source /root/venv/gpt6-gxr/bin/activate

python scripts/export_vllm.py \
    --model_path output_mini/final_model \
    --output_dir output_mini/final_model_vllm
```

导出目录包含：

```text
output_mini/final_model_vllm/
├── config.json
├── generation_config.json
├── model.safetensors
├── model.safetensors.index.json
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

在 `gpu-01` 上后台启动 OpenAI 兼容服务：

```bash
cd /root/gpt8

nohup /root/venv/vllm/bin/vllm serve output_mini/final_model_vllm \
    --served-model-name gpt8-mini \
    --host 127.0.0.1 \
    --port 8000 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.85 \
    --enforce-eager \
    --disable-flashinfer-autotune \
    > output_mini/vllm_server.log 2>&1 < /dev/null &

echo $! > output_mini/vllm_server.pid
```

`--enforce-eager --disable-flashinfer-autotune` 用于避免部分新架构显卡在
首次启动时长时间停留在 CUDA Graph/FlashInfer 自动调优阶段。支持默认编译
后端的 GPU 可以移除这两个参数以获得更高吞吐；也可以加 `--tensor-parallel-size`
做多卡张量并行。

检查服务和日志：

```bash
curl http://127.0.0.1:8000/v1/models
tail -f output_mini/vllm_server.log
```

当前模型是**预训练 base model**，没有 SFT、chat template 或偏好对齐，
应调用 `/v1/completions`，不要调用 `/v1/chat/completions`。提示词应使用
预训练语料中的纯文本角色格式：

```bash
curl -s http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt8-mini",
    "prompt": "用户：中国的首都是哪里？请直接回答。\n助手：",
    "max_tokens": 32,
    "temperature": 0,
    "stop": ["\n用户：", "\n助手："]
  }'
```

Python OpenAI Client 调用：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",
)

response = client.completions.create(
    model="gpt8-mini",
    prompt="用户：你好，请简单介绍一下你自己。\n助手：",
    max_tokens=64,
    temperature=0,
    stop=["\n用户：", "\n助手："],
)
print(response.choices[0].text)
```

服务默认只监听 `127.0.0.1`。如果从本机访问远端服务，可以建立 SSH 隧道：

```bash
ssh -L 8000:127.0.0.1:8000 root@gpu-01
```

停止服务：

```bash
kill "$(cat /root/gpt8/output_mini/vllm_server.pid)"
```

## 📦 训练输出产物

训练完成后，`output/final_model/` 使用 HuggingFace 风格的目录和权重格式：

```
output/final_model/
├── config.json                    # 模型配置
├── generation_config.json         # 生成配置
├── model.safetensors              # 模型权重 (默认)
├── model.safetensors.index.json   # 单文件权重索引 (仅默认格式生成)
├── tokenizer.json                 # BPE 分词器
├── tokenizer_config.json          # 分词器配置
├── special_tokens_map.json        # 特殊 token 映射表
└── README.md                      # 模型卡片 (Model Card)
```

如果运行环境没有 `safetensors`，权重会回退为 `pytorch_model.bin`，此时不会
生成指向不存在文件的 `model.safetensors.index.json`。

各文件说明：

| 文件 | 说明 | 兼容性 |
|------|------|-------------|
| `config.json` | 模型架构参数（`hidden_size`, `num_hidden_layers` 等） | HF 风格字段 |
| `model.safetensors` | 默认模型权重，safetensors 安全序列化格式 | 标准 safetensors |
| `model.safetensors.index.json` | 所有 key 都指向同一个权重文件的索引 | 不是分片 checkpoint |
| `pytorch_model.bin` | `safetensors` 不可用时的权重回退 | PyTorch state dict |
| `generation_config.json` | 默认生成参数（`temperature`, `top_p` 等） | HF 风格字段 |
| `tokenizer.json` | 完整的 BPE 分词器定义 | 通常可由 `AutoTokenizer` 加载 |
| `tokenizer_config.json` | 分词器元配置 | 通常可由 `AutoTokenizer` 加载 |
| `special_tokens_map.json` | BOS/EOS/PAD/UNK 等特殊 token 映射 | HF 风格字段 |
| `README.md` | 模型卡片，含架构和训练信息 | HF 风格 Model Card |

当前 `GPTForCausalLM` 是项目自定义的 `torch.nn.Module`，不保证可直接通过
`transformers.AutoModelForCausalLM.from_pretrained()` 加载。项目内应使用
`GPTForCausalLM.from_pretrained()`。

## ⚙️ 模型规模预设

| 配置 | 精确参数量 | Hidden `D` | Blocks `N` | Q Heads | KV Heads | Head Dim | GQA | FFN `F` | 上下文 | 适用场景 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mini` | 55,976,448 (~56M) | 512 | 8 | 8 | 4 | 64 | 2 | 1376 | 2048 | 单卡调试与流程验证 |
| `small` | 343,983,104 (~344M) | 1024 | 24 | 16 | 8 | 64 | 2 | 2752 | 4096 | 小规模实验 |
| `base` | 1,105,815,552 (~1.1B) | 2048 | 22 | 32 | 8 | 64 | 4 | 5504 | 4096 | 标准预训练、多卡 DDP |
| `large` | 5,933,109,248 (~5.9B) | 4096 | 32 | 32 | 8 | 128 | 4 | 11008 | 8192 | 大规模训练，需要 FSDP/ZeRO/TP |

四个预设共同使用：

| 参数 | 默认值 |
|---|---:|
| `vocab_size` | 32000 |
| `rope_theta` | 500000.0 |
| `rms_norm_eps` | 1e-5 |
| `hidden_act` | `silu` |
| `attention_dropout` / `hidden_dropout` | 0.0 / 0.0 |
| `tie_word_embeddings` | `False` |
| `use_flash_attention` | `True` |
| 线性层和 Embedding 初始化 | `Normal(0, 0.02)` |

通过 `configs/pretrain.yaml` 中的 `model_config` 字段切换预设；`vocab_size`、
`max_seq_len` 和 `gradient_checkpointing` 会由训练配置覆盖到模型配置。

## 🔧 训练超参数

默认超参数参考 LLaMA / Chinchilla 论文的推荐设置：

| 超参数 | 值 | 说明 |
|--------|-----|------|
| Optimizer | AdamW | $\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$ |
| Learning Rate | 3e-4 | 峰值学习率 |
| LR Schedule | Cosine Decay | 带线性 warmup |
| Warmup Steps | 2000 | 线性预热的 optimizer 更新次数 |
| Weight Decay | 0.1 | 仅对权重矩阵施加 |
| Gradient Clipping | 1.0 | 全局梯度范数裁剪 |
| Batch Size | 8 × 4 GPUs × 4 accum = 128 | 有效批大小 |
| Precision | BF16 | 混合精度 |
| Sequence Length | 4096 | 最大训练长度 |

## 📉 Epoch 与训练 Token 预算

本项目预训练默认由 `max_steps` 控制停止，`max_epochs` 只是额外的安全上限。
这里的 `global_step` 是 **optimizer 参数更新次数**；`micro_step` 才记录
micro-batch 次数。日志、学习率、评估和 checkpoint 都按参数更新步计数。

```text
读取 token 总数 =
    max_steps × gradient_accumulation_steps × batch_size × max_seq_len × GPU 数量

每个 epoch 的 optimizer 更新次数 ≈
    训练集 token 数 /
    (gradient_accumulation_steps × batch_size × max_seq_len × GPU 数量)

训练 epoch 数 ≈ 目标 token 预算 / 训练集 token 数
```

默认配置在单卡和四卡下的 token 预算：

| 配置 | 单卡读取 tokens | 四卡读取 tokens |
|---|---:|---:|
| `pretrain_mini.yaml` | 约 0.655B | 约 2.62B |
| `pretrain.yaml` | 约 13.1B | 约 52.4B |

设置建议：

- 预训练优先按 token 预算设置 `max_steps`，不要机械地追求整数 epoch。
- 用“目标 token 预算 ÷ 每个 optimizer step 读取的 token 数”反推 `max_steps`。
- 语料 token 数远大于预算时，训练可能不足 1 个 epoch，这是正常的；高质量、
  经过去重的大规模语料通常训练约 1 个 epoch 已经足够。
- 语料较小时，可以训练 2–4 个 epoch，但必须以验证集 loss/perplexity 是否持续下降为准。
- 作为计算量下限，可先从约 20 tokens/参数起步。例如 1.1B 模型约需
  22B tokens，56M 模型约需 1.1B tokens；实际预算还受数据质量和可用算力约束。
- `max_epochs` 提前停止时不会重新缩放 cosine 学习率，因此应把 `max_steps` 设置为真实计划预算，`max_epochs` 仅用于防止小数据被过多重复。
- 当前实现没有自动 early stopping 或“最佳验证集 checkpoint”选择，应根据 `eval_steps` 的验证曲线手动选择。
- 修复前的 checkpoint 使用 micro-batch `global_step`，且存在重复 next-token
  shift。新代码会拒绝恢复这类旧 checkpoint，避免把错误目标函数的结果当作有效预训练结果。

## 🧱 大规模训练边界

当前训练栈适合单机 DDP 和小/中型模型的可靠训练，但不等同于 LLaMA/DeepSeek
等前沿模型使用的完整训练系统：

- 16GB 显卡适合 `mini`。`base`/`large` 需要多卡，并应增加 FSDP、ZeRO 或张量并行；
  单纯 DDP 会在每张卡复制完整模型、梯度和优化器状态。
- checkpoint 当前由 master 写完整 state dict，尚未实现分片保存和分片恢复。
- 数据管线支持流式读取，但没有文档级全局去重、质量分类器、source mixture
  权重，也没有预先 packed 的全局随机 shard 采样。
- 大语料长时间训练建议先离线分词并生成确定性 packed shards，减少每个 epoch
  重复 tokenization 的 CPU 开销；当前 `StreamingTextDataset` 会实时分词。

## 📋 训练数据格式

支持两种输入格式：

**纯文本 (.txt)**:
```
这是第一条文档的内容。
这是第二条文档的内容，每行一条。
```

**JSONL (.jsonl)**:
```json
{"text": "这是第一条文档的内容。"}
{"text": "这是第二条文档的内容。", "source": "wiki"}
```

## License

Apache 2.0
