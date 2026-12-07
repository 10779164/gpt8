"""
Export the custom GPT checkpoint to a vLLM-compatible Llama checkpoint.

The model uses LLaMA-style parameter names, RMSNorm, RoPE, GQA and SwiGLU.
The exported config advertises LlamaForCausalLM so that vLLM can load it with
its native Llama implementation.

Usage:
    python scripts/export_vllm.py \
        --model_path output_mini/final_model \
        --output_dir output_mini/final_model_vllm
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model import GPTForCausalLM  # noqa: E402


def build_llama_config(config) -> dict:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "torch_dtype": "bfloat16",
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.hidden_size // config.num_attention_heads,
        "max_position_embeddings": config.max_position_embeddings,
        "rope_theta": config.rope_theta,
        "rope_scaling": None,
        "rms_norm_eps": config.rms_norm_eps,
        "hidden_act": config.hidden_act,
        "attention_bias": False,
        "attention_dropout": config.attention_dropout,
        "mlp_bias": False,
        "initializer_range": config.initializer_range,
        "tie_word_embeddings": config.tie_word_embeddings,
        "use_cache": True,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }


def copy_tokenizer_files(model_path: Path, output_dir: Path, max_length: int) -> None:
    for filename in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]:
        source = model_path / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing tokenizer file: {source}")
        shutil.copy2(source, output_dir / filename)

    tokenizer_config_path = output_dir / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    tokenizer_config["model_type"] = "llama"
    tokenizer_config["model_max_length"] = max_length
    # The training pipeline tokenizes documents with add_special_tokens=False and
    # appends EOS at document boundaries.  Do not inject BOS/EOS into a vLLM
    # completion prompt, otherwise generation starts after an artificial EOS.
    tokenizer_config["add_bos_token"] = False
    tokenizer_config["add_eos_token"] = False
    tokenizer_config_path.write_text(
        json.dumps(tokenizer_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    tokenizer_data["post_processor"] = None
    tokenizer_path.write_text(
        json.dumps(tokenizer_data, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def export_vllm_checkpoint(model_path: str, output_dir: str) -> None:
    source_dir = Path(model_path)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Export] Loading {model_path}")
    model = GPTForCausalLM.from_pretrained(str(source_dir), device="cpu")
    config = model.config

    llama_config = build_llama_config(config)
    (target_dir / "config.json").write_text(
        json.dumps(llama_config, indent=2) + "\n",
        encoding="utf-8",
    )

    state_dict = {
        key: value.detach().cpu().contiguous().clone()
        for key, value in model.state_dict().items()
    }

    from safetensors.torch import save_file

    weights_path = target_dir / "model.safetensors"
    save_file(state_dict, str(weights_path), metadata={"format": "pt"})

    total_size = sum(tensor.numel() * tensor.element_size() for tensor in state_dict.values())
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": {key: weights_path.name for key in state_dict},
    }
    (target_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n",
        encoding="utf-8",
    )

    generation_config = {
        "_from_model_config": True,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
        "do_sample": False,
        "max_new_tokens": 256,
        "repetition_penalty": 1.05,
    }
    (target_dir / "generation_config.json").write_text(
        json.dumps(generation_config, indent=2) + "\n",
        encoding="utf-8",
    )

    copy_tokenizer_files(source_dir, target_dir, config.max_position_embeddings)

    print(f"[Export] Wrote {len(state_dict)} tensors to {weights_path}")
    print(f"[Export] Output: {target_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a project checkpoint for the vLLM Llama backend"
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_vllm_checkpoint(args.model_path, args.output_dir)


if __name__ == "__main__":
    main()
