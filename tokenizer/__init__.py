"""
GPT Tokenizer Package
======================
提供 BPE 分词器的训练和使用接口。

导出:
    - train_bpe_tokenizer: 训练 BPE 分词器
    - GPTTokenizer: 分词器封装类
"""

from .train_tokenizer import train_bpe_tokenizer
from .tokenizer import GPTTokenizer

__all__ = ["train_bpe_tokenizer", "GPTTokenizer"]
