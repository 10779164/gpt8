# GPT — 大语言模型预训练框架

> 基于 PyTorch 从零构建的 Decoder-Only Transformer 大语言模型预训练框架。  
> 采用当前主流 LLM 架构技术，输出产物兼容 HuggingFace 开源模型格式。

---

## 🗺️ 系统架构与流程图

### 1. 端到端训练与推理流程

```mermaid
flowchart LR
    subgraph Data["1. 数据准备 (scripts/prepare_data.py)"]
        A1["原始语料<br/>(.txt / .jsonl)"] --> A3["流式切分训练/验证集<br/>(split_files)"]
        A3 --> A5["原始文本切分文件<br/>(train_split.txt / val_split.txt)"]
        A5 --> A2["仅用训练集分层采样<br/>训练 BPE 分词器"]
    end

    subgraph Train["2. 预训练 (train.py)"]
        B1["StreamingTextDataset<br/>(边读边分词, 低内存)"] --> B2["DataLoader<br/>(自动分片)"]
        B2 --> B3["GPTForCausalLM<br/>(AMP BF16 + 分块 Loss + DDP)"]
        B3 --> B4["梯度累积 & 裁剪<br/>+ AdamW + Cosine LR"]
        B4 --> B5["Checkpoint<br/>(trainer_state.pt)"]
    end

    subgraph Output["3. 输出产物 & 应用"]
        C1["final_model/<br/>(HuggingFace 兼容格式)"]
        C2["文本生成<br/>(generate.py)"]
        C3["HF 格式导出<br/>(scripts/export_hf.py)"]
    end

    A5 --> B1
    A2 -.->|"tokenizer.json"| B1
    A2 -.->|"tokenizer.json"| C1
    B3 --> C1
    C1 --> C2
    C1 --> C3
```

### 2. 模型内部架构 (model/model.py)

```mermaid
flowchart TD
    IN["Input IDs: (B, S)"] --> EMB["nn.Embedding<br/>vocab_size → hidden_size"]
    EMB --> L0

    subgraph Layer["GPTDecoderLayer × N (Pre-Norm)"]
        L0["Hidden States: (B, S, D)"] --> N1["RMSNorm"]
        N1 --> ATTN["GPTAttention<br/>(Q/K/V Proj → RoPE → KV Cache → GQA → SDPA/FlashAttn → O Proj)"]
        L0 --> ADD1(("+"))
        ATTN --> ADD1

        ADD1 --> N2["RMSNorm"]
        N2 --> MLP["GPTMLP (SwiGLU)<br/>(SiLU(x·W_gate) ⊙ (x·W_up)) · W_down"]
        ADD1 --> ADD2(("+"))
        MLP --> ADD2
    end

    ADD2 --> FN["Final RMSNorm"]
    FN --> HEAD["LM Head (nn.Linear)<br/>hidden_size → vocab_size"]
    HEAD --> LOGITS["Logits: (B, S, V)"]
    LOGITS --> LOSS["Cross-Entropy Loss<br/>(Shift Next-Token Prediction)"]
    LOGITS --> GEN["Auto-Regressive Generate<br/>(Repetition Penalty → Temp → Top-K/P)"]
```

---

## 🏗️ 架构特性

本项目参考 **LLaMA-3 / Mistral / Qwen2** 等开源大模型的架构设计：

| 技术 | 说明 |
|------|------|
| **RMSNorm** | Pre-Normalization，移除 mean-centering，比 LayerNorm 更高效 |
| **RoPE** | 旋转位置编码，支持长序列外推 ($\theta=500000$) |
| **SwiGLU** | 门控线性单元激活函数，性能优于 ReLU/GELU |
| **GQA** | Grouped Query Attention，减少 KV Cache 显存占用 |
| **Flash Attention** | 通过 PyTorch 2.0+ `scaled_dot_product_attention` 自动启用 |
| **KV Cache** | 推理时缓存历史 Key/Value，加速自回归生成 |
| **BPE 分词器** | Byte-Pair Encoding，字节级分词，无 OOV 问题 |
| **Mixed Precision** | BF16/FP16 混合精度训练 |
| **Gradient Checkpointing** | 以计算换显存，降低激活显存占用 |
| **DDP** | 多 GPU 分布式数据并行 |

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
│   └── dataset.py              # 流式原始文本数据集 (StreamingTextDataset) & 预留 .bin 逻辑
├── configs/
│   ├── pretrain.yaml           # 标准训练配置
│   └── pretrain_mini.yaml      # Mini 配置 (调试用)
├── scripts/
│   ├── prepare_data.py         # 数据预处理脚本
│   ├── export_hf.py            # HuggingFace 格式导出
│   └── convert_checkpoint.py   # Checkpoint 转换
├── train.py                    # 主训练脚本 (Trainer / TrainConfig)
├── generate.py                 # 文本生成脚本
├── requirements.txt            # 依赖
└── README.md
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

准备纯文本语料（`.txt`，每行一条文档）或 JSONL 格式（`.jsonl`，每行一个含 `text` 字段的 JSON 对象）。

```bash
# 训练分词器 + 流式切分原始语料（不再生成 .bin 文件）
python scripts/prepare_data.py \
    --input_files corpus/train.txt \
    --output_dir data \
    --tokenizer_dir tokenizer_output \
    --train_tokenizer \
    --vocab_size 32000 \
    --tokenizer_max_mb 500 \
    --tokenizer_sample_chunks 64 \
    --val_ratio 0.01
```

> **低内存说明**：`prepare_data.py` 先流式切分训练/验证集，再只使用训练集训练分词器，避免验证集泄漏。`--tokenizer_max_mb 500` 表示按文件大小比例、跨文件区段分层随机采样最多 500MB 文本；`--tokenizer_sample_chunks 64` 控制大文件最多拆成多少个随机块；设为 `0` 则顺序读取完整训练集。BPE 通常不需要扫描全部语料，32K 词表建议从 300–500MB 均衡采样起步。

输出：
- `tokenizer_output/` — BPE 分词器
- `data/train_split.txt` — 切分后的训练原始文本（若输入为 `.jsonl` 则为 `train_split.jsonl`）
- `data/val_split.txt` — 切分后的验证原始文本（若输入为 `.jsonl` 则为 `val_split.jsonl`）

### 3. 开始训练

训练时通过 `StreamingTextDataset` 直接流式读取原始文本并实时分词：

```bash
# 单 GPU 训练（Mini 配置，~56M 参数，默认读取 data/train_split.txt）
python train.py --config configs/pretrain_mini.yaml

# 直接指定自定义的原始数据文件（如 /data/data.txt 或 .jsonl）
python train.py --config configs/pretrain_mini.yaml --train_data_path /data/data.txt

# 单 GPU 训练（Base 配置，~1.3B 参数）
python train.py --config configs/pretrain.yaml

# 多 GPU 训练（DDP）
torchrun --nproc_per_node=4 train.py --config configs/pretrain.yaml

# 从 checkpoint 恢复
python train.py --config configs/pretrain.yaml --resume output/checkpoints/step_10000
```

### 4. 文本生成

```bash
# 单次生成
python generate.py --model_path output/final_model --prompt "从前有一座山"

# 交互模式
python generate.py --model_path output/final_model --interactive
```

### 5. 导出 HuggingFace 格式

```bash
python scripts/export_hf.py \
    --model_path output/final_model \
    --output_dir output/hf_model \
    --model_name "GPT-1.3B"
```

## 📦 训练输出产物

训练完成后，`output/final_model/` 目录下的文件与开源大模型（如 LLaMA、Qwen）的输出格式完全一致：

```
output/final_model/
├── config.json                    # 模型配置
├── generation_config.json         # 生成配置
├── model.safetensors              # 模型权重 (safetensors 格式)
├── model.safetensors.index.json   # 权重索引 (分片信息)
├── tokenizer.json                 # BPE 分词器
├── tokenizer_config.json          # 分词器配置
├── special_tokens_map.json        # 特殊 token 映射表
└── README.md                      # 模型卡片 (Model Card)
```

各文件说明：

| 文件 | 说明 | 对标开源模型 |
|------|------|-------------|
| `config.json` | 模型架构参数（`hidden_size`, `num_hidden_layers` 等） | ✅ LLaMA / Qwen / Mistral |
| `model.safetensors` | 模型权重，safetensors 安全序列化格式 | ✅ HuggingFace 标准 |
| `model.safetensors.index.json` | 权重文件索引（大模型分片时使用） | ✅ HuggingFace 标准 |
| `generation_config.json` | 默认生成参数（`temperature`, `top_p` 等） | ✅ HuggingFace 标准 |
| `tokenizer.json` | 完整的 BPE 分词器定义 | ✅ HuggingFace tokenizers |
| `tokenizer_config.json` | 分词器元配置 | ✅ HuggingFace 标准 |
| `special_tokens_map.json` | BOS/EOS/PAD/UNK 等特殊 token 映射 | ✅ HuggingFace 标准 |
| `README.md` | 模型卡片，含架构和训练信息 | ✅ HuggingFace Model Card |

## ⚙️ 模型规模预设

| 配置 | 参数量 | Hidden | Layers | Heads | KV Heads | FFN | 适用场景 |
|------|--------|--------|--------|-------|----------|-----|---------|
| `mini` | ~50M | 512 | 8 | 8 | 4 | 1376 | 调试验证 |
| `small` | ~470M | 1024 | 24 | 16 | 8 | 2752 | 小规模实验 |
| `base` | ~1.3B | 2048 | 22 | 32 | 8 | 5504 | 标准训练 |
| `large` | ~7B | 4096 | 32 | 32 | 8 | 11008 | 大规模训练 |

通过 `configs/pretrain.yaml` 中的 `model_config` 字段切换。

## 🔧 训练超参数

默认超参数参考 LLaMA / Chinchilla 论文的推荐设置：

| 超参数 | 值 | 说明 |
|--------|-----|------|
| Optimizer | AdamW | $\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$ |
| Learning Rate | 3e-4 | 峰值学习率 |
| LR Schedule | Cosine Decay | 带线性 warmup |
| Warmup Steps | 2000 | 线性预热步数 |
| Weight Decay | 0.1 | 仅对权重矩阵施加 |
| Gradient Clipping | 1.0 | 全局梯度范数裁剪 |
| Batch Size | 8 × 4 GPUs × 4 accum = 128 | 有效批大小 |
| Precision | BF16 | 混合精度 |
| Sequence Length | 4096 | 最大训练长度 |

## 📉 Epoch 与训练 Token 预算

本项目预训练默认由 `max_steps` 控制停止，`max_epochs` 只是额外的安全上限。这里的 `global_step` 是 **micro-batch 步数**，不是参数更新次数：

```text
优化器更新次数 = max_steps / gradient_accumulation_steps
读取 token 总数 = max_steps × batch_size × max_seq_len × GPU 数量
每个 epoch 的步数 ≈ 训练集 token 数 / (batch_size × max_seq_len × GPU 数量)
训练 epoch 数 ≈ 目标 token 预算 / 训练集 token 数
```

默认配置在单卡和四卡下的 token 预算：

| 配置 | 单卡读取 tokens | 四卡读取 tokens |
|---|---:|---:|
| `pretrain_mini.yaml` | 约 0.082B | 约 0.328B |
| `pretrain.yaml` | 约 3.28B | 约 13.1B |

设置建议：

- 预训练优先按 token 预算设置 `max_steps`，不要机械地追求整数 epoch。
- 语料 token 数远大于预算时，训练可能不足 1 个 epoch，这是正常的；大数据语料通常 1 个 epoch 左右已经足够。
- 语料较小时，可以训练 2–4 个 epoch，但必须以验证集 loss/perplexity 是否持续下降为准。
- 作为计算量下限，可先从约 20 tokens/参数起步。例如 1.3B 模型约需 26B tokens，50M 模型约需 1B tokens；实际预算还受数据质量和可用算力约束。
- `max_epochs` 提前停止时不会重新缩放 cosine 学习率，因此应把 `max_steps` 设置为真实计划预算，`max_epochs` 仅用于防止小数据被过多重复。
- 当前实现没有自动 early stopping 或“最佳验证集 checkpoint”选择，应根据 `eval_steps` 的验证曲线手动选择。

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
