"""
Pre-training Data Pipeline
============================
支持多种数据格式的预训练数据加载和预处理。

数据流:
  原始语料 (.txt / .jsonl)
      │
      ▼
  [pretokenize_data]  ── 分词 + 序列化
      │
      ▼
  二进制文件 (.bin)   ── Memory-mapped 存储
      │
      ▼
  [PretrainDataset]   ── 高效随机访问
      │
      ▼
  [DataLoader]        ── 批量加载到 GPU

支持的输入格式:
  - 纯文本文件 (.txt): 每行一条文档
  - JSONL 文件 (.jsonl): 每行一个 JSON 对象，text 字段为内容

二进制文件格式 (.bin):
  ┌──────────────────────────────────────────┐
  │ Header (24 bytes)                         │
  │  ├── Magic: "GPTPRE\\x00\\x00" (8 bytes) │
  │  ├── Token Count (uint64, 8 bytes)        │
  │  ├── Dtype Size (uint8, 1 byte)           │
  │  └── Padding (7 bytes)                    │
  ├──────────────────────────────────────────┤
  │ Data (uint16 or uint32 array)             │
  │  token_0, token_1, ..., token_N           │
  └──────────────────────────────────────────┘

大规模训练推荐使用预分词的二进制文件以获得最佳 IO 性能。
"""

import json
import mmap
import os
import struct
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset


# ══════════════════════════════════════════════════════════════════════════════
# 数据预处理: 文本 → 预分词二进制文件
# ══════════════════════════════════════════════════════════════════════════════

def pretokenize_data(
    input_files: List[str],
    tokenizer,
    output_path: str,
    max_seq_len: int = 4096,
    text_key: str = "text",
    eos_token_id: Optional[int] = None,
    chunk_size: int = 1_000_000,
    batch_size: int = 1024,
):
    """将文本数据流式预分词并分块写入 memory-mapped 二进制文件 (低内存版)。

    优化说明 (针对大语料 + 有限内存):
      旧版将所有 token 存在 Python List[int] 中，1.2GB 语料 (~4亿 token)
      会占用 15~20GB+ 内存导致 OOM Kill。
      新版采用【批量编码 + 分块流式写入】:
        1. 每次仅读取 batch_size 条文本进行批量编码
        2. 缓冲区积累到 chunk_size (默认 100 万 token ≈ 2MB) 就立即转为
           np.ndarray 追加写入磁盘并清空缓冲区
        3. 全程内存占用稳定在 < 100MB，可处理任意大小的语料

    Args:
        input_files: 输入文件列表 (.txt 或 .jsonl)
        tokenizer: 分词器实例 (需要有 encode / batch_encode 方法和 eos_token_id 属性)
        output_path: 输出 .bin 文件路径
        max_seq_len: 最大序列长度 (当前版本未在此处截断)
        text_key: JSONL 文件中文本字段的 key 名
        eos_token_id: 文档分隔用的 EOS token ID (默认从分词器获取)
        chunk_size: 每次刷写磁盘的 token 缓冲区大小 (默认 1,000,000)
        batch_size: 批量分词的文本条数 (默认 1024)
    """
    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id

    vocab_size = tokenizer.vocab_size
    dtype = np.uint16 if vocab_size < 65535 else np.uint32
    dtype_str = "uint16" if vocab_size < 65535 else "uint32"
    dtype_size = 2 if dtype == np.uint16 else 4

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    total_tokens = 0
    doc_count = 0
    token_buffer: List[int] = []
    text_batch: List[str] = []

    def _flush_texts(f_out):
        """批量编码文本并按需刷写 token 缓冲区到磁盘。"""
        nonlocal total_tokens, doc_count, token_buffer, text_batch
        if not text_batch:
            return

        # 优先使用 batch_encode (Rust 多线程并行分词，速度更快)
        if hasattr(tokenizer, "batch_encode"):
            encoded_batch = tokenizer.batch_encode(text_batch, add_special_tokens=False)["input_ids"]
        else:
            encoded_batch = [tokenizer.encode(t, add_special_tokens=False) for t in text_batch]

        for tokens in encoded_batch:
            if tokens:
                token_buffer.extend(tokens)
                token_buffer.append(eos_token_id)
                doc_count += 1

        text_batch.clear()

        # 缓冲区达到阈值时立即写入磁盘并释放内存
        if len(token_buffer) >= chunk_size:
            arr = np.array(token_buffer, dtype=dtype)
            f_out.write(arr.tobytes())
            total_tokens += len(token_buffer)
            token_buffer.clear()

        if doc_count % 50000 == 0 and doc_count > 0:
            print(f"[Data] Processed {doc_count:,} documents, {total_tokens + len(token_buffer):,} tokens ...")

    with open(output_path, "wb") as f_out:
        # 先写入占位 Header (24 bytes)，结束时再回写 total_tokens
        f_out.write(b"GPTPRE\x00\x00")
        f_out.write(struct.pack("<Q", 0))
        f_out.write(struct.pack("<B", dtype_size))
        f_out.write(b"\x00" * 7)

        for filepath in input_files:
            filepath = str(filepath)
            is_jsonl = filepath.endswith(".jsonl") or filepath.endswith(".json")

            with open(filepath, "r", encoding="utf-8", errors="ignore") as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue

                    if is_jsonl:
                        try:
                            text = json.loads(line).get(text_key, "")
                        except json.JSONDecodeError:
                            continue
                    else:
                        text = line

                    if not text:
                        continue

                    text_batch.append(text)
                    if len(text_batch) >= batch_size:
                        _flush_texts(f_out)

        # 处理剩余文本和剩余 token 缓冲区
        _flush_texts(f_out)
        if token_buffer:
            arr = np.array(token_buffer, dtype=dtype)
            f_out.write(arr.tobytes())
            total_tokens += len(token_buffer)
            token_buffer.clear()

        # 回写准确的 total_tokens 到 Header
        f_out.seek(8)
        f_out.write(struct.pack("<Q", total_tokens))

    print(f"[Data] Total: {doc_count:,} documents, {total_tokens:,} tokens")

    # 保存元信息文件 (人类可读的 JSON)
    meta = {
        "num_tokens": total_tokens,
        "num_documents": doc_count,
        "dtype": dtype_str,
        "vocab_size": vocab_size,
    }
    meta_path = output_path + ".meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[Data] Saved to {output_path} ({total_tokens:,} tokens, {dtype_str})")
    print(f"[Data] Meta saved to {meta_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Memory-Mapped Dataset (推荐用于大规模训练)
# ══════════════════════════════════════════════════════════════════════════════

class PretrainDataset(Dataset):
    """Memory-mapped 预训练数据集。
    
    从预分词的二进制文件中高效加载训练样本。
    
    工作原理:
      使用 numpy 的 memory-mapping (np.memmap) 技术，将硬盘上的
      二进制文件直接映射到内存地址空间。读取数据时由操作系统按需
      加载对应的页面，不需要将整个文件加载到内存中。
    
    优势:
      1. 极低内存占用: 100GB 的数据文件只占用几 MB 内存
      2. 随机访问: O(1) 时间复杂度访问任意位置
      3. 多进程友好: 多个 DataLoader worker 可以共享同一个映射
      4. 自动缓存: 操作系统 page cache 会缓存热点数据
    
    数据采样方式:
      将连续的 token 序列按固定长度 (seq_len) 切分为训练样本。
      支持通过 stride 参数控制滑动窗口步长 (默认无重叠)。
      
      input_ids = tokens[i : i + seq_len]
      labels    = input_ids  (模型内部执行 next-token shift)

    Args:
        data_path: 预分词二进制文件路径 (.bin)
        seq_len: 训练序列长度 (每个样本的 token 数)
        stride: 滑动窗口步长，默认等于 seq_len (无重叠)
            设置为 seq_len // 2 可实现 50% 重叠
    """

    HEADER_SIZE = 24  # 文件头大小 (bytes)

    def __init__(
        self,
        data_path: str,
        seq_len: int = 4096,
        stride: Optional[int] = None,
    ):
        self.seq_len = seq_len
        self.stride = stride or seq_len

        # 读取文件头
        with open(data_path, "rb") as f:
            magic = f.read(8)
            assert magic == b"GPTPRE\x00\x00", f"Invalid file format: {data_path}"
            self.num_tokens = struct.unpack("<Q", f.read(8))[0]
            dtype_size = struct.unpack("<B", f.read(1))[0]
            f.read(7)  # skip padding

        self.dtype = np.uint16 if dtype_size == 2 else np.uint32

        # Memory-map 数据区域 (跳过 header)
        self.data = np.memmap(
            data_path,
            dtype=self.dtype,
            mode="r",          # 只读模式
            offset=self.HEADER_SIZE,
            shape=(self.num_tokens,),
        )

        # 模型内部会对 logits/labels 做一次 next-token shift，因此这里只切 seq_len。
        self.num_samples = max(0, (self.num_tokens - seq_len) // self.stride + 1)
        print(f"[Dataset] Loaded {self.num_tokens} tokens, {self.num_samples} samples (seq_len={seq_len})")

    def __len__(self) -> int:
        """返回样本总数。"""
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取第 idx 个训练样本。
        
        每个样本包含:
          - input_ids: 输入 token 序列 (seq_len,)
          - labels:    目标 token 序列 (seq_len,)，与 input_ids 相同
                       模型会在 forward 中统一执行一次 causal shift
        
        Args:
            idx: 样本索引
            
        Returns:
            包含 input_ids 和 labels 的字典
        """
        start = idx * self.stride
        end = start + self.seq_len

        # 确保不越界
        end = min(end, self.num_tokens)
        chunk = self.data[start:end].astype(np.int64)

        input_ids = torch.from_numpy(chunk)
        labels = input_ids.clone()

        # 如果最后一个样本不足 seq_len，用 padding 补齐
        if len(input_ids) < self.seq_len:
            pad_len = self.seq_len - len(input_ids)
            input_ids = F.pad(input_ids, (0, pad_len), value=0)
            labels = F.pad(labels, (0, pad_len), value=-100)  # -100 表示忽略

        return {
            "input_ids": input_ids,
            "labels": labels,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 文本数据集 (小规模实验用)
# ══════════════════════════════════════════════════════════════════════════════

class TextDataset(Dataset):
    """直接从文本文件加载数据的简单数据集。
    
    适合小规模实验和调试。对于大规模训练，请使用
    pretokenize_data + PretrainDataset 组合。
    
    工作方式:
      1. 读取所有文本文件
      2. 对每条文本分词并拼接
      3. 在内存中按 seq_len 切分为固定长度的样本
    
    注意: 所有数据会一次性加载到内存中，不适合大数据集。

    Args:
        file_paths: 输入文件路径列表
        tokenizer: 分词器实例
        seq_len: 训练序列长度
        text_key: JSONL 文件中的文本字段名
    """

    def __init__(
        self,
        file_paths: List[str],
        tokenizer,
        seq_len: int = 4096,
        text_key: str = "text",
    ):
        self.seq_len = seq_len
        self.samples: List[torch.Tensor] = []

        # 将所有文本分词并拼接
        all_tokens = []
        for filepath in file_paths:
            is_jsonl = filepath.endswith(".jsonl") or filepath.endswith(".json")
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if is_jsonl:
                        try:
                            text = json.loads(line).get(text_key, "")
                        except json.JSONDecodeError:
                            continue
                    else:
                        text = line
                    if text:
                        tokens = tokenizer.encode(text, add_special_tokens=False)
                        all_tokens.extend(tokens)
                        all_tokens.append(tokenizer.eos_token_id)

        # 按固定长度切分为样本；labels 保持未移位，避免模型内部二次 shift。
        for i in range(0, len(all_tokens) - seq_len + 1, seq_len):
            chunk = all_tokens[i : i + seq_len]
            self.samples.append(torch.tensor(chunk, dtype=torch.long))

        print(f"[TextDataset] {len(all_tokens)} tokens → {len(self.samples)} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        chunk = self.samples[idx]
        return {
            "input_ids": chunk,
            "labels": chunk.clone(),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 流式文本数据集 (直接读取原始 .txt / .jsonl 文件，低内存占用)
# ══════════════════════════════════════════════════════════════════════════════

class StreamingTextDataset(IterableDataset):
    """流式文本预训练数据集 (直接读取原始 .txt / .jsonl 文件，无需转换 .bin)。

    特点:
      1. 边读边用 GPTTokenizer 批量分词，不生成中间 .bin 文件
      2. 内存占用恒定 (< 50MB)，支持任意大小语料
      3. 原生支持多 GPU (DDP) 和 DataLoader 多 worker 分片读取，避免数据重复

    Args:
        file_paths: 原始数据文件路径列表 (支持 .txt 或 .jsonl/.json)
        tokenizer: GPTTokenizer 实例
        seq_len: 训练序列长度
        text_key: JSONL 文件中的文本字段名
        batch_size: 每次批量分词的文本行数
        rank: DDP 当前进程 rank
        world_size: DDP 总进程数
    """

    def __init__(
        self,
        file_paths: Union[str, List[str]],
        tokenizer,
        seq_len: int = 4096,
        text_key: str = "text",
        batch_size: int = 256,
        rank: int = 0,
        world_size: int = 1,
    ):
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        for fp in file_paths:
            if not os.path.exists(fp):
                raise FileNotFoundError(
                    f"Raw data file not found: '{fp}'. "
                    f"请先运行 scripts/prepare_data.py 生成切分文件，或通过 --train_data_path 指定正确的原始文本/JSONL文件路径。"
                )
        self.file_paths = file_paths
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_key = text_key
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size

    def _iter_texts(self, shard_id: int, num_shards: int) -> Iterator[List[str]]:
        """按分片流式读取原始文本并分批返回。"""
        batch: List[str] = []
        line_idx = 0

        for filepath in self.file_paths:
            filepath = str(filepath)
            is_jsonl = filepath.endswith(".jsonl") or filepath.endswith(".json")
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    # 按行号取模分片，确保多卡/多 worker 不重复读取同一行
                    if line_idx % num_shards != shard_id:
                        line_idx += 1
                        continue
                    line_idx += 1

                    if is_jsonl:
                        try:
                            text = json.loads(line).get(self.text_key, "")
                        except json.JSONDecodeError:
                            continue
                    else:
                        text = line

                    if text:
                        batch.append(text)
                        if len(batch) >= self.batch_size:
                            yield batch
                            batch = []

        if batch:
            yield batch

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """流式产出 (seq_len,) 长度的 input_ids 和 labels。"""
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
        else:
            num_workers = 1
            worker_id = 0

        num_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        eos_id = self.tokenizer.eos_token_id
        token_buffer: List[int] = []

        for text_batch in self._iter_texts(shard_id, num_shards):
            if hasattr(self.tokenizer, "batch_encode"):
                encoded_batch = self.tokenizer.batch_encode(
                    text_batch, add_special_tokens=False
                )["input_ids"]
            else:
                encoded_batch = [
                    self.tokenizer.encode(t, add_special_tokens=False)
                    for t in text_batch
                ]

            for tokens in encoded_batch:
                if tokens:
                    token_buffer.extend(tokens)
                    token_buffer.append(eos_id)

                # 多保留一个 token 作为下一窗口的衔接边界。
                while len(token_buffer) >= self.seq_len + 1:
                    chunk = token_buffer[: self.seq_len + 1]
                    del token_buffer[: self.seq_len]
                    chunk_tensor = torch.tensor(chunk, dtype=torch.long)
                    yield {
                        "input_ids": chunk_tensor[:-1],
                        "labels": chunk_tensor[:-1].clone(),
                    }


# ══════════════════════════════════════════════════════════════════════════════
# DataLoader 工厂函数
# ══════════════════════════════════════════════════════════════════════════════

def create_dataloader(
    dataset: Dataset,
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """创建 DataLoader，封装常用的默认参数。
    
    Args:
        dataset: PyTorch Dataset 实例
        batch_size: 批大小
        num_workers: 数据加载的子进程数 (推荐 4-8)
        shuffle: 是否随机打乱
        pin_memory: 是否将数据锁页 (加速 CPU→GPU 传输)
        drop_last: 是否丢弃最后一个不完整的 batch
        
    Returns:
        DataLoader 实例
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,  # 保持 worker 进程存活，避免反复创建
    )
