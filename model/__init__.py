"""
GPT Model Package
==================
本包提供 GPT (Decoder-Only Transformer) 大语言模型的完整实现，
包括模型配置、模型架构两大核心模块。

导出的类:
    - GPTConfig:        模型超参数配置（层数、维度、头数等）
    - GPTModel:         基础 Transformer 模型（不含语言模型头）
    - GPTForCausalLM:   因果语言模型（含 LM Head，用于预训练和生成）
"""

from .configuration import GPTConfig
from .model import GPTForCausalLM, GPTModel

__all__ = ["GPTConfig", "GPTModel", "GPTForCausalLM"]
