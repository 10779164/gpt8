"""
HuggingFace 格式导出脚本
==========================
将训练好的 GPT 模型导出为 HuggingFace 风格的目录与权重格式。
tokenizer 通常可由 transformers 加载；模型类仍是项目自定义实现，不能保证
AutoModelForCausalLM.from_pretrained() 可直接加载。

输出产物:
  ├── config.json
  ├── generation_config.json
  ├── model.safetensors 或 pytorch_model.bin
  ├── tokenizer.json
  ├── tokenizer_config.json
  ├── special_tokens_map.json
  └── README.md

Usage:
    python scripts/export_hf.py \\
        --model_path output/final_model \\
        --output_dir output/hf_model \\
        --model_name "GPT-1.1B"
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from model import GPTForCausalLM, GPTConfig


def export_to_huggingface(
    model_path: str,
    output_dir: str,
    model_name: str = "GPT",
):
    """导出为 HuggingFace 风格格式。
    
    Args:
        model_path: 训练好的模型目录路径
        output_dir: HuggingFace 格式输出目录
        model_name: 模型显示名称
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"[Export] Loading model from {model_path} ...")
    model = GPTForCausalLM.from_pretrained(model_path, device="cpu")
    config = model.config

    # 1. config.json
    hf_config = {
        "architectures": ["GPTForCausalLM"],
        "model_type": "gpt",
        "torch_dtype": "bfloat16",
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "max_position_embeddings": config.max_position_embeddings,
        "rope_theta": config.rope_theta,
        "rms_norm_eps": config.rms_norm_eps,
        "hidden_act": config.hidden_act,
        "attention_dropout": config.attention_dropout,
        "tie_word_embeddings": config.tie_word_embeddings,
        "use_cache": True,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(hf_config, f, indent=2)
    print("  ✓ config.json")

    # 2. model.safetensors (safetensors 不可用时回退到 pytorch_model.bin)
    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    try:
        from safetensors.torch import save_file
        state_dict = model.state_dict()
        save_file(state_dict, os.path.join(output_dir, "model.safetensors"))
        print("  ✓ model.safetensors")

        weight_map = {k: "model.safetensors" for k in state_dict.keys()}
        total_size = sum(v.numel() * v.element_size() for v in state_dict.values())
        index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        with open(os.path.join(output_dir, "model.safetensors.index.json"), "w") as f:
            json.dump(index, f, indent=2)
        print("  ✓ model.safetensors.index.json")
    except ImportError:
        torch.save(model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
        if os.path.exists(index_path):
            os.remove(index_path)
        print("  ✓ pytorch_model.bin (safetensors not available)")

    # 3. generation_config.json
    gen_config = {
        "_from_model_config": True,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
        "do_sample": True,
        "temperature": 0.8,
        "top_k": 50,
        "top_p": 0.9,
        "max_new_tokens": 512,
        "repetition_penalty": 1.1,
    }
    with open(os.path.join(output_dir, "generation_config.json"), "w") as f:
        json.dump(gen_config, f, indent=2)
    print("  ✓ generation_config.json")

    # 4. 复制分词器文件
    for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        src = os.path.join(model_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_dir, fname))
            print(f"  ✓ {fname}")

    # 5. README.md (Model Card)
    n_params = model.get_num_params()
    readme = f"""---
language: [zh, en]
tags: [gpt, pretrained, causal-lm, transformer]
license: apache-2.0
pipeline_tag: text-generation
---

# {model_name}

Decoder-only transformer language model ({n_params / 1e9:.1f}B parameters).

## Architecture

| Property | Value |
|---|---|
| Parameters | {n_params:,} |
| Hidden size | {config.hidden_size} |
| Layers | {config.num_hidden_layers} |
| Attention | GQA ({config.num_attention_heads}Q / {config.num_key_value_heads}KV) |
| FFN | SwiGLU (d_ff={config.intermediate_size}) |
| Norm | RMSNorm (ε={config.rms_norm_eps}) |
| Position | RoPE (θ={config.rope_theta}) |
| Max Seq Len | {config.max_position_embeddings} |
| Vocab | {config.vocab_size:,} |

## Usage

```python
import torch

from model import GPTForCausalLM
from tokenizer import GPTTokenizer

model = GPTForCausalLM.from_pretrained("{output_dir}")
tokenizer = GPTTokenizer("{output_dir}")

input_ids = tokenizer.encode("Hello")
output = model.generate(torch.tensor([input_ids]))
print(tokenizer.decode(output[0].tolist()))
```
"""
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)
    print("  ✓ README.md")

    # 总结
    print(f"\n{'=' * 60}")
    print(f"  Export completed: {output_dir}")
    print(f"{'=' * 60}")
    total_size = 0
    for f_name in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, f_name)
        size = os.path.getsize(fpath)
        total_size += size
        print(f"    {f_name:<40s} {size:>12,} bytes")
    print(f"    {'TOTAL':<40s} {total_size:>12,} bytes")


def main():
    parser = argparse.ArgumentParser(description="Export GPT to HuggingFace format")
    parser.add_argument("--model_path", type=str, required=True, help="训练好的模型路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出路径")
    parser.add_argument("--model_name", type=str, default="GPT", help="模型名称")
    args = parser.parse_args()
    export_to_huggingface(args.model_path, args.output_dir, args.model_name)


if __name__ == "__main__":
    main()
