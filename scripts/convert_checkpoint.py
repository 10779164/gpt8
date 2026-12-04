"""
模型转换工具: Checkpoint → 推理模型
====================================
将训练 checkpoint (trainer_state.pt) 转换为可直接推理的完整模型。

Usage:
    python scripts/convert_checkpoint.py \\
        --checkpoint output/checkpoints/step_50000 \\
        --tokenizer_dir tokenizer_output \\
        --output_dir output/model_step_50000
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from model import GPTConfig, GPTForCausalLM


def convert_checkpoint(checkpoint_dir: str, tokenizer_dir: str, output_dir: str):
    """将训练 checkpoint 转换为推理模型。
    
    Args:
        checkpoint_dir: checkpoint 目录 (包含 trainer_state.pt 和 config.json)
        tokenizer_dir: 分词器目录
        output_dir: 输出模型目录
    """
    os.makedirs(output_dir, exist_ok=True)

    ckpt_file = os.path.join(checkpoint_dir, "trainer_state.pt")
    print(f"[Convert] Loading checkpoint: {ckpt_file}")
    checkpoint = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    config = GPTConfig.from_pretrained(checkpoint_dir)
    model = GPTForCausalLM(config)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"[Convert] Step: {checkpoint['global_step']}")
    print(f"[Convert] Tokens processed: {checkpoint['tokens_processed']:,}")

    model.save_pretrained(output_dir)

    # 复制分词器
    if os.path.isdir(tokenizer_dir):
        for fname in os.listdir(tokenizer_dir):
            src = os.path.join(tokenizer_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(output_dir, fname))

    print(f"[Convert] Saved to {output_dir}")
    print("Output files:")
    for f in sorted(os.listdir(output_dir)):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"  {f:<40s} {size:>12,} bytes")


def main():
    parser = argparse.ArgumentParser(description="Convert checkpoint to inference model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizer_output")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    convert_checkpoint(args.checkpoint, args.tokenizer_dir, args.output_dir)


if __name__ == "__main__":
    main()
