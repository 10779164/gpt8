"""
数据预处理脚本
===============
流式切分原始语料，并可选地从训练集采样训练 BPE 分词器。

完整流程:
  1. 流式切分训练/验证集
  2. 仅从训练集分层采样并训练 BPE 分词器
  3. 输出训练脚本可直接读取的原始文本文件

Usage:
    # 训练分词器 + 预处理数据
    python scripts/prepare_data.py \\
        --input_files corpus/train.txt corpus/wiki.jsonl \\
        --output_dir data \\
        --tokenizer_dir tokenizer_output \\
        --train_tokenizer \\
        --vocab_size 32000 \\
        --tokenizer_max_mb 500 \\
        --tokenizer_sample_chunks 64 \\
        --val_ratio 0.01

    # 仅预处理数据（使用已有分词器）
    python scripts/prepare_data.py \\
        --input_files corpus/train.txt \\
        --output_dir data \\
        --tokenizer_dir tokenizer_output
"""

import argparse
import gc
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tokenizer import train_bpe_tokenizer, GPTTokenizer


def split_files(
    input_files: list,
    output_dir: str,
    val_ratio: float = 0.01,
    seed: int = 42,
    text_key: str = "text",
    progress_lines: int = 1_000_000,
) -> tuple:
    """将输入文件流式按行切分为训练集和验证集 (零内存积压)。

    优化说明:
      旧版将整个语料读入 all_lines 列表后再 "\n".join()，1.2GB 文件会占用 6~10GB+ 内存。
      新版采用逐行流式读取 + 概率采样直接写入目标文件，内存占用恒定 < 10MB。
      若输入包含 .jsonl/.json 文件，则统一输出为 .jsonl 格式以保留文档边界。

    Args:
        input_files: 输入文件列表
        output_dir: 输出目录
        val_ratio: 验证集比例
        seed: 随机种子
        text_key: JSONL 文件中的文本字段名
        progress_lines: 每处理多少行打印一次进度

    Returns:
        (train_path, val_path): 训练集和验证集的文件路径
    """
    import json

    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    input_files = [str(path) for path in input_files]
    missing = [path for path in input_files if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"Input files not found: {missing}")

    rng = random.Random(seed)
    os.makedirs(output_dir, exist_ok=True)

    has_jsonl = any(str(p).endswith(".jsonl") or str(p).endswith(".json") for p in input_files)
    ext = ".jsonl" if has_jsonl else ".txt"
    train_path = os.path.join(output_dir, f"train_split{ext}")
    val_path = os.path.join(output_dir, f"val_split{ext}")

    n_train = 0
    n_val = 0
    total_lines = 0
    total_input_bytes = sum(os.path.getsize(path) for path in input_files)
    print(f"[Split] Input size: {total_input_bytes / (1024 ** 2):.2f} MB")

    with open(train_path, "w", encoding="utf-8") as f_train, \
         open(val_path, "w", encoding="utf-8") as f_val:
        for filepath in input_files:
            is_jsonl = str(filepath).endswith(".jsonl") or str(filepath).endswith(".json")
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue

                    if has_jsonl and not is_jsonl:
                        out_line = json.dumps({text_key: line}, ensure_ascii=False)
                    else:
                        out_line = line

                    if rng.random() < val_ratio:
                        f_val.write(out_line + "\n")
                        n_val += 1
                    else:
                        f_train.write(out_line + "\n")
                        n_train += 1

                    total_lines += 1
                    if progress_lines > 0 and total_lines % progress_lines == 0:
                        print(
                            f"[Split] Processed {total_lines:,} lines "
                            f"(train={n_train:,}, val={n_val:,}) ..."
                        )

    print(f"[Split] Train: {n_train:,} lines → {train_path}")
    print(f"[Split] Val: {n_val:,} lines → {val_path}")

    return train_path, val_path


def main():
    parser = argparse.ArgumentParser(description="Prepare training data for GPT")
    parser.add_argument("--input_files", nargs="+", required=True, help="输入语料文件")
    parser.add_argument("--output_dir", type=str, default="data", help="输出目录")
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer_output", help="分词器目录")
    parser.add_argument("--train_tokenizer", action="store_true", help="是否训练新分词器")
    parser.add_argument("--vocab_size", type=int, default=32000, help="词表大小")
    parser.add_argument("--val_ratio", type=float, default=0.01, help="验证集比例")
    parser.add_argument("--max_seq_len", type=int, default=4096, help="最大序列长度")
    parser.add_argument("--text_key", type=str, default="text", help="JSONL 文本字段名")
    parser.add_argument(
        "--tokenizer_max_mb",
        type=int,
        default=500,
        help="Tokenizer 训练最多分层采样的语料大小 (MB)，0 表示使用全量训练集",
    )
    parser.add_argument(
        "--tokenizer_sample_chunks",
        type=int,
        default=64,
        help="Tokenizer 训练时每个文件最多抽取的分层随机块数",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if args.tokenizer_max_mb < 0:
        parser.error("--tokenizer_max_mb must be non-negative")
    if args.tokenizer_sample_chunks <= 0:
        parser.error("--tokenizer_sample_chunks must be positive")

    # Step 1: 切分训练/验证集
    print("\n" + "=" * 50)
    print("  Step 1: Splitting Data")
    print("=" * 50)
    train_path, val_path = split_files(
        args.input_files, args.output_dir, args.val_ratio, args.seed, text_key=args.text_key
    )

    # Step 2: 只从训练集采样并训练分词器，避免验证集泄漏和从文件开头截断
    if args.train_tokenizer:
        print("\n" + "=" * 50)
        print("  Step 2: Training BPE Tokenizer")
        print("=" * 50)
        max_mb = args.tokenizer_max_mb if args.tokenizer_max_mb > 0 else None
        tok = train_bpe_tokenizer(
            input_files=[train_path],
            vocab_size=args.vocab_size,
            output_dir=args.tokenizer_dir,
            text_key=args.text_key,
            max_train_mb=max_mb,
            sample_chunks=args.tokenizer_sample_chunks,
            seed=args.seed,
        )
        del tok
        gc.collect()
    else:
        print(f"\n[Tokenizer] Using existing tokenizer from {args.tokenizer_dir}")

    tokenizer = GPTTokenizer(args.tokenizer_dir)
    print(f"[Tokenizer] Loaded. Vocab size: {tokenizer.vocab_size}")

    print("\n" + "=" * 50)
    print("  Data preparation completed! (raw text mode)")
    print("=" * 50)
    print(f"  Tokenizer: {args.tokenizer_dir}")
    print(f"  Train data: {train_path}")
    print(f"  Val data: {val_path}")


if __name__ == "__main__":
    main()
