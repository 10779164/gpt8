"""
GPT 文本生成脚本
=================
从训练好的模型加载权重并进行交互式文本生成。

Usage:
    python generate.py --model_path output/final_model --prompt "从前有一座山"
    python generate.py --model_path output/final_model --interactive
"""

import argparse
import sys
import time

import torch

from model import GPTForCausalLM
from tokenizer import GPTTokenizer


def generate_text(
    model: GPTForCausalLM,
    tokenizer: GPTTokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: str = "cuda",
) -> str:
    """使用训练好的模型生成文本。
    
    Args:
        model: GPT 模型实例
        tokenizer: 分词器实例
        prompt: 输入 prompt 文本
        max_new_tokens: 最大生成 token 数
        temperature: 采样温度
        top_k: Top-K 采样参数
        top_p: Top-P (Nucleus) 采样参数
        repetition_penalty: 重复惩罚系数
        device: 计算设备
        
    Returns:
        str: 生成的完整文本 (包含 prompt)
    """
    # 编码 prompt
    input_ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)

    # 自回归生成
    start_time = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - start_time

    # 解码
    generated_ids = output_ids[0].tolist()
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # 统计
    num_new_tokens = len(generated_ids) - len(input_ids[0])
    tokens_per_sec = num_new_tokens / elapsed if elapsed > 0 else 0

    print(f"\n[Stats] Generated {num_new_tokens} tokens in {elapsed:.2f}s ({tokens_per_sec:.1f} tok/s)")

    return text


def interactive_mode(model, tokenizer, device, **gen_kwargs):
    """交互式文本生成模式。"""
    print("=" * 60)
    print("  GPT Interactive Generation")
    print("  Type 'quit' or 'exit' to exit")
    print("=" * 60)

    while True:
        try:
            prompt = input("\n>>> ").strip()
            if prompt.lower() in ("quit", "exit"):
                break
            if not prompt:
                continue

            text = generate_text(model, tokenizer, prompt, device=device, **gen_kwargs)
            print(f"\n{text}")

        except KeyboardInterrupt:
            print("\nBye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="GPT Text Generation")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--prompt", type=str, default=None, help="输入 prompt")
    parser.add_argument("--interactive", action="store_true", help="交互模式")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    # 设备
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[Device] Using {device}")

    # 加载模型
    print(f"[Model] Loading from {args.model_path} ...")
    model = GPTForCausalLM.from_pretrained(args.model_path, device=device)
    model.eval()

    n_params = model.get_num_params()
    print(f"[Model] Parameters: {n_params:,} ({n_params / 1e6:.1f}M)")

    # 加载分词器
    tokenizer = GPTTokenizer(args.model_path)
    print(f"[Tokenizer] Vocab size: {tokenizer.vocab_size}")

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
    }

    if args.interactive:
        interactive_mode(model, tokenizer, device, **gen_kwargs)
    elif args.prompt:
        text = generate_text(model, tokenizer, args.prompt, device=device, **gen_kwargs)
        print(f"\n{text}")
    else:
        print("Please provide --prompt or --interactive")


if __name__ == "__main__":
    main()
