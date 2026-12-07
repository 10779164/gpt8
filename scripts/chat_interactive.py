"""
Interactive dialogue tester for a pre-trained checkpoint.

The checkpoint is a base language model without a chat template. Each user
message is rendered into a plain-text transcript:

    用户：...
    助手：...
    用户：...
    助手：

Usage:
    python scripts/chat_interactive.py \
        --model_path output_mini/final_model \
        --device cuda

Commands:
    /help          Show available commands
    /reset         Clear conversation history
    /history       Print the current transcript
    /raw           Toggle role-boundary truncation
    /save [path]   Save the transcript as JSON
    /quit          Exit
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate_chat import choose_device, generate_reply, render_conversation  # noqa: E402
from model import GPTForCausalLM  # noqa: E402
from tokenizer import GPTTokenizer  # noqa: E402


def print_help() -> None:
    print(
        "\n命令：\n"
        "  /help          显示帮助\n"
        "  /reset         清空多轮对话历史\n"
        "  /history       打印当前对话历史\n"
        "  /raw           切换角色越界截断；开启 raw 后保留模型完整续写\n"
        "  /save [path]   将当前对话保存为 JSON\n"
        "  /quit          退出"
    )


def print_history(messages: List[Dict[str, str]]) -> None:
    if not messages:
        print("\n[History] empty")
        return
    print("\n[History]")
    print(render_conversation(messages))


def save_history(
    path: Path,
    messages: List[Dict[str, str]],
    args: argparse.Namespace,
    stop_at_role: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_path": args.model_path,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "decoding": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "stop_at_role": stop_at_role,
        },
        "messages": messages,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n[Saved] {path}")


def interactive_loop(
    model: GPTForCausalLM,
    tokenizer: GPTTokenizer,
    args: argparse.Namespace,
) -> None:
    messages: List[Dict[str, str]] = []
    stop_at_role = args.stop_at_role
    default_save_path = (
        Path("eval_results")
        / f"interactive_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    print("\nInteractive dialogue test")
    print("Base model only: replies may repeat or continue with another role.")
    print("Type /help for commands, /quit to exit.\n")

    while True:
        try:
            user_text = input("用户：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_text:
            continue

        if user_text.startswith("/"):
            command, _, argument = user_text.partition(" ")
            argument = argument.strip()

            if command in {"/quit", "/exit"}:
                print("Bye!")
                break
            if command == "/help":
                print_help()
                continue
            if command == "/reset":
                messages.clear()
                print("\n[History] cleared")
                continue
            if command == "/history":
                print_history(messages)
                continue
            if command == "/raw":
                stop_at_role = not stop_at_role
                mode = "disabled" if stop_at_role else "enabled"
                print(f"\n[Raw continuation] {mode}")
                continue
            if command == "/save":
                path = Path(argument) if argument else default_save_path
                save_history(path, messages, args, stop_at_role)
                continue

            print(f"\nUnknown command: {command}")
            print_help()
            continue

        messages.append({"role": "user", "content": user_text})
        (
            response,
            _raw_response,
            elapsed,
            generated_tokens,
            eos_generated,
            role_boundary_truncated,
        ) = generate_reply(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            stop_at_role=stop_at_role,
        )
        messages.append({"role": "assistant", "content": response})

        print(f"\n助手：{response or '[empty output]'}")
        tokens_per_sec = generated_tokens / elapsed if elapsed > 0 else 0.0
        print(
            f"[Stats] tokens={generated_tokens}, time={elapsed:.2f}s, "
            f"speed={tokens_per_sec:.1f} tok/s, "
            f"eos={eos_generated}, boundary_truncated={role_boundary_truncated}\n"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive dialogue test for a pre-trained checkpoint"
    )
    parser.add_argument("--model_path", required=True, help="Checkpoint directory")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda")
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature; 0 uses greedy decoding",
    )
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no_stop_at_role",
        dest="stop_at_role",
        action="store_false",
        help="Keep generated follow-up dialogue after the first assistant reply",
    )
    parser.set_defaults(stop_at_role=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.device = choose_device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[Device] {args.device}")
    print(f"[Model] Loading {args.model_path}")
    model = GPTForCausalLM.from_pretrained(args.model_path, device=args.device)
    model.eval()
    if args.device.startswith("cuda"):
        model.to(dtype=torch.bfloat16)

    tokenizer = GPTTokenizer(args.model_path)
    print(f"[Model] Parameters: {model.get_num_params():,}; vocab={tokenizer.vocab_size}")
    interactive_loop(model, tokenizer, args)


if __name__ == "__main__":
    main()
