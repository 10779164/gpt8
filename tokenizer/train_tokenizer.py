"""
BPE Tokenizer Training Script
==============================
使用 HuggingFace tokenizers 库训练一个 Byte-Pair Encoding (BPE) 分词器。

BPE 算法简介:
  1. 从字节级别的基础字符表开始
  2. 统计相邻 token 对的频率
  3. 将最高频的 token 对合并为新 token
  4. 重复步骤 2-3 直到达到目标词表大小

训练完成后输出兼容 HuggingFace transformers 格式的分词器文件:
  - tokenizer.json:          完整分词器定义
  - tokenizer_config.json:   分词器配置
  - special_tokens_map.json: 特殊 token 映射

Usage:
    >>> from tokenizer import train_bpe_tokenizer
    >>> tokenizer = train_bpe_tokenizer(
    ...     input_files=["corpus/train.txt"],
    ...     vocab_size=32000,
    ...     output_dir="tokenizer_output",
    ... )
"""

import argparse
import json
import math
import os
import random
from typing import Iterator, List, Optional

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from tokenizers.processors import TemplateProcessing


# ── 特殊 token 定义 ──────────────────────────────────────────────────────────
# 参考 LLaMA-3 的特殊 token 命名规范
SPECIAL_TOKENS = [
    "<|begin_of_text|>",   # BOS: 序列开始标记
    "<|end_of_text|>",     # EOS: 序列结束标记
    "<|pad|>",             # PAD: 填充标记 (用于批处理中的序列对齐)
    "<|unk|>",             # UNK: 未知词标记 (分词器遇到无法编码的字符时使用)
    "<|start_header_id|>", # 对话格式: 角色头开始 (预留给 chat 模板)
    "<|end_header_id|>",   # 对话格式: 角色头结束
    "<|eot_id|>",          # End of turn: 对话轮次结束
]


_MIN_SAMPLE_CHUNK_BYTES = 1024 * 1024
_MAX_SAMPLED_LINE_BYTES = 32 * 1024 * 1024


def _decode_text_line(
    raw_line: bytes,
    encoding: str,
    text_key: str,
    is_jsonl: bool,
) -> Optional[str]:
    """解码并清洗一行语料，非法 JSON 行会被跳过。"""
    line = raw_line.rstrip(b"\r\n").decode(encoding, errors="ignore").strip()
    if not line:
        return None

    if not is_jsonl:
        return line

    try:
        text = json.loads(line).get(text_key, "")
    except (json.JSONDecodeError, AttributeError):
        return None

    if not isinstance(text, str):
        return None
    text = text.strip()
    return text or None


def _iter_bounded_lines(f, max_line_bytes: int) -> Iterator[bytes]:
    """逐行读取文件，并跳过超过上限的异常超长行。"""
    while True:
        raw_line = f.readline(max_line_bytes + 1)
        if not raw_line:
            return
        if len(raw_line) <= max_line_bytes:
            yield raw_line
            continue

        # 超长行会导致单次 Python 字符串占用过大；丢弃到下一个换行符。
        if not raw_line.endswith(b"\n"):
            while True:
                tail = f.readline(max_line_bytes + 1)
                if not tail or tail.endswith(b"\n"):
                    break


def _iter_full_file(
    filepath: str,
    encoding: str,
    text_key: str,
) -> Iterator[str]:
    """顺序读取一个完整语料文件。"""
    is_jsonl = str(filepath).endswith((".jsonl", ".json"))
    with open(filepath, "rb") as f:
        for raw_line in _iter_bounded_lines(f, _MAX_SAMPLED_LINE_BYTES):
            text = _decode_text_line(raw_line, encoding, text_key, is_jsonl)
            if text is not None:
                yield text


def _iter_sampled_chunks(
    filepath: str,
    byte_quota: int,
    encoding: str,
    text_key: str,
    sample_chunks: int,
    rng: random.Random,
) -> Iterator[str]:
    """从文件的不同区域抽取多个行对齐的字节块。

    每个块从文件的一个分层区间中随机选择起点，再丢弃起点所在的半行。
    这样不会偏向文件开头，也不需要把采样语料整体保存在内存中。
    """
    file_size = os.path.getsize(filepath)
    if file_size <= 0 or byte_quota <= 0:
        return

    if byte_quota >= file_size:
        yield from _iter_full_file(filepath, encoding, text_key)
        return

    num_chunks = max(1, min(sample_chunks, math.ceil(byte_quota / _MIN_SAMPLE_CHUNK_BYTES)))
    chunk_quota = max(1, math.ceil(byte_quota / num_chunks))
    is_jsonl = str(filepath).endswith((".jsonl", ".json"))

    with open(filepath, "rb") as f:
        for chunk_idx in range(num_chunks):
            segment_start = file_size * chunk_idx // num_chunks
            segment_end = file_size * (chunk_idx + 1) // num_chunks
            latest_start = max(segment_start, segment_end - chunk_quota)
            offset = rng.randint(segment_start, latest_start)

            f.seek(offset)
            if offset > 0:
                f.readline()  # 丢弃随机起点所在的半行

            data = f.read(chunk_quota)
            if not data:
                continue
            reached_eof = f.tell() >= file_size

            last_newline = data.rfind(b"\n")
            if last_newline < 0:
                # 极长单行可能超过一个 chunk，补读该行剩余部分。
                remainder = f.readline(_MAX_SAMPLED_LINE_BYTES)
                if not remainder.endswith(b"\n") and len(remainder) >= _MAX_SAMPLED_LINE_BYTES:
                    continue
                data += remainder
                last_newline = data.rfind(b"\n")
                reached_eof = f.tell() >= file_size

            # 文件末行可能没有换行符；此时 f.read() 已读到完整末行，
            # splitlines() 仍会返回它。仅当后面还有数据时，才丢弃截断的半行。
            if last_newline >= 0 and not reached_eof:
                data = data[: last_newline + 1]
            for raw_line in data.splitlines():
                text = _decode_text_line(raw_line, encoding, text_key, is_jsonl)
                if text is not None:
                    yield text


def _allocate_file_quotas(sizes: List[int], max_bytes: int) -> List[int]:
    """按文件大小比例分配采样字节数，并尽量用完采样预算。"""
    total_size = sum(sizes)
    if total_size <= 0 or max_bytes <= 0:
        return [0] * len(sizes)
    if total_size <= max_bytes:
        return sizes.copy()

    exact = [max_bytes * size / total_size for size in sizes]
    quotas = [int(value) for value in exact]
    remainder = max_bytes - sum(quotas)
    order = sorted(range(len(sizes)), key=lambda idx: exact[idx] - quotas[idx], reverse=True)
    for idx in order[:remainder]:
        quotas[idx] += 1
    return quotas


def _text_iterator(
    files: List[str],
    encoding: str = "utf-8",
    text_key: str = "text",
    max_bytes: Optional[int] = None,
    batch_size: int = 1000,
    sample_chunks: int = 64,
    seed: int = 42,
) -> Iterator[List[str]]:
    """从多个文本/JSONL文件中分批、低内存地读取 BPE 训练语料。

    支持:
      - 纯文本 (.txt): 逐行读取
      - JSONL (.jsonl / .json): 自动提取 text_key 字段，避免 JSON 语法污染词表
      - max_bytes: 限制读取的最大源文件字节数
      - 分层随机块采样: 大文件不再只取开头，避免文件顺序和局部内容偏差

    Args:
        files: 文件路径列表
        encoding: 文件编码，默认 UTF-8
        text_key: JSONL 文件中的文本字段名
        max_bytes: 最大读取的源文件字节数 (None 表示不限制)
        batch_size: 每次 yield 的文本条数 (减少 Python↔Rust 调用开销)
        sample_chunks: 每个文件最多抽取多少个分层随机块
        seed: 采样随机种子

    Yields:
        List[str]: 一批非空文本
    """
    if not files:
        return
    if max_bytes is not None and max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if sample_chunks <= 0:
        raise ValueError("sample_chunks must be positive")

    sizes = [os.path.getsize(filepath) for filepath in files]
    quotas = sizes.copy() if max_bytes is None else _allocate_file_quotas(sizes, max_bytes)
    rng = random.Random(seed)
    batch: List[str] = []

    for filepath, quota in zip(files, quotas):
        if quota <= 0:
            continue

        texts = _iter_sampled_chunks(
            filepath,
            quota,
            encoding=encoding,
            text_key=text_key,
            sample_chunks=sample_chunks,
            rng=rng,
        )
        for text in texts:
            batch.append(text)
            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch


def train_bpe_tokenizer(
    input_files: List[str],
    vocab_size: int = 32000,
    min_frequency: int = 2,
    output_dir: str = "tokenizer_output",
    max_token_length: int = 16,
    text_key: str = "text",
    max_train_mb: Optional[int] = None,
    sample_chunks: int = 64,
    seed: int = 42,
) -> Tokenizer:
    """训练 BPE 分词器。

    完整的分词器训练流程:
      1. 创建 BPE 模型骨架
      2. 配置文本预处理 (Normalizer)
      3. 配置预分词器 (Pre-tokenizer)
      4. 配置解码器 (Decoder)
      5. 配置 BPE 训练器并执行训练
      6. 配置后处理器 (添加 BOS/EOS)
      7. 保存分词器及其配置文件

    Args:
        input_files: 训练语料文件路径列表 (支持 .txt / .jsonl 格式)
        vocab_size: 目标词表大小 (默认 32000，与 LLaMA 类似)
            包含特殊 token 和通过 BPE 合并得到的子词
        min_frequency: 最小词频阈值，出现次数少于此值的 token 对不会被合并
        output_dir: 输出目录路径
        max_token_length: 单个 token 的最大字符长度，
            防止生成过长的 token (通常设为 16)
        text_key: JSONL 文件中文本字段名
        max_train_mb: 最多读取多少 MB 文本来训练分词器 (None 或 0 表示全量；
            内存受限时建议设为 300~500，足以学出高质量 32K 词表)
        sample_chunks: 每个文件最多抽取多少个分层随机块
        seed: 大语料分层采样随机种子

    Returns:
        Tokenizer: 训练好的 HuggingFace Tokenizer 实例
    """
    os.makedirs(output_dir, exist_ok=True)

    # ---- 1. 创建 BPE 模型 ----
    # BPE 模型使用 <|unk|> 作为未知 token
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))

    # ---- 2. Normalizer: Unicode 归一化 ----
    # NFKC 归一化将兼容字符统一为标准形式
    # 例: "ﬁ" → "fi", "①" → "1", 全角 "Ａ" → 半角 "A"
    tokenizer.normalizer = normalizers.NFKC()

    # ---- 3. Pre-tokenizer: 字节级别预分词 ----
    # ByteLevel 将输入文本转换为字节序列，这样分词器可以处理任意文本
    # (包括中文、emoji、特殊符号等)，永远不会产生 UNK
    # add_prefix_space=False: 不在每个单词前添加空格前缀
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # ---- 4. Decoder: 字节级别解码 ----
    # 与 Pre-tokenizer 配对，将字节序列还原为原始文本
    tokenizer.decoder = decoders.ByteLevel()

    # ---- 5. 配置 BPE Trainer 并执行训练 ----
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,     # 预留特殊 token 位置
        show_progress=True,                 # 显示训练进度条
        max_token_length=max_token_length,  # 限制单个 token 最大长度
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # 初始字母表 (256 个字节)
    )

    print(f"[Tokenizer] Training BPE tokenizer with vocab_size={vocab_size} ...")
    print(f"[Tokenizer] Input files: {input_files}")
    if max_train_mb is not None and max_train_mb < 0:
        raise ValueError("max_train_mb must be non-negative")

    max_bytes = max_train_mb * 1024 * 1024 if max_train_mb else None
    if max_train_mb:
        print(
            f"[Tokenizer] Sampling up to {max_train_mb} MB "
            f"with {sample_chunks} stratified chunks per file"
        )
    tokenizer.train_from_iterator(
        _text_iterator(
            input_files,
            text_key=text_key,
            max_bytes=max_bytes,
            sample_chunks=sample_chunks,
            seed=seed,
        ),
        trainer=trainer,
    )
    print(f"[Tokenizer] Training completed. Vocab size: {tokenizer.get_vocab_size()}")

    # ---- 6. Post-processor: 自动添加 BOS/EOS ----
    # 编码时自动在序列首尾添加特殊 token
    bos_id = tokenizer.token_to_id("<|begin_of_text|>")
    eos_id = tokenizer.token_to_id("<|end_of_text|>")

    tokenizer.post_processor = TemplateProcessing(
        single="<|begin_of_text|> $A <|end_of_text|>",
        pair="<|begin_of_text|> $A <|end_of_text|> <|begin_of_text|> $B <|end_of_text|>",
        special_tokens=[
            ("<|begin_of_text|>", bos_id),
            ("<|end_of_text|>", eos_id),
        ],
    )

    # ---- 7. 保存 ----
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)

    # 生成 HuggingFace 兼容的配置文件
    _save_hf_tokenizer_config(tokenizer, output_dir, vocab_size)

    print(f"[Tokenizer] Saved to {output_dir}")
    return tokenizer


def _save_hf_tokenizer_config(
    tokenizer: Tokenizer,
    output_dir: str,
    vocab_size: int,
):
    """保存 HuggingFace transformers 兼容的分词器配置文件。
    
    这些配置文件使得分词器可以通过 HuggingFace 的
    AutoTokenizer.from_pretrained() 加载。
    
    Args:
        tokenizer: 训练好的分词器实例
        output_dir: 输出目录
        vocab_size: 词表大小
    """
    # tokenizer_config.json: 分词器元配置
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_type": "gpt",
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|end_of_text|>",
        "unk_token": "<|unk|>",
        "pad_token": "<|pad|>",
        "vocab_size": vocab_size,
        "model_max_length": 4096,
        "clean_up_tokenization_spaces": False,
    }
    with open(os.path.join(output_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)

    # special_tokens_map.json: 特殊 token 名称到字符串的映射
    special_tokens_map = {
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|end_of_text|>",
        "unk_token": "<|unk|>",
        "pad_token": "<|pad|>",
        "additional_special_tokens": [
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ],
    }
    with open(os.path.join(output_dir, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump(special_tokens_map, f, indent=2, ensure_ascii=False)


# ── CLI 入口 ─────────────────────────────────────────────────────────────────

def main():
    """命令行入口: 训练 BPE 分词器。"""
    parser = argparse.ArgumentParser(description="Train BPE tokenizer for GPT")
    parser.add_argument(
        "--input_files", nargs="+", required=True,
        help="训练语料文件路径（支持多个文件）",
    )
    parser.add_argument("--vocab_size", type=int, default=32000, help="词表大小")
    parser.add_argument("--min_frequency", type=int, default=2, help="最小词频")
    parser.add_argument("--output_dir", type=str, default="tokenizer_output", help="输出目录")
    parser.add_argument(
        "--max_train_mb",
        type=int,
        default=None,
        help="最多采样多少 MB 语料，0 表示使用全量",
    )
    parser.add_argument(
        "--sample_chunks",
        type=int,
        default=64,
        help="每个文件最多抽取多少个分层随机块",
    )
    parser.add_argument("--seed", type=int, default=42, help="分层采样随机种子")
    args = parser.parse_args()

    max_train_mb = args.max_train_mb
    if max_train_mb == 0:
        max_train_mb = None

    train_bpe_tokenizer(
        input_files=args.input_files,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        output_dir=args.output_dir,
        max_train_mb=max_train_mb,
        sample_chunks=args.sample_chunks,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
