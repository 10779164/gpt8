"""
GPT Tokenizer Wrapper
======================
对 HuggingFace tokenizers 库的封装，提供简洁易用的编码/解码接口。

这是一个轻量级的分词器封装类，主要功能:
  - 文本编码 (text → token IDs)
  - 文本解码 (token IDs → text)
  - 批量编码/解码
  - 特殊 token 管理 (BOS, EOS, PAD, UNK)

使用方式:
    >>> tokenizer = GPTTokenizer("tokenizer_output/")
    >>> ids = tokenizer.encode("Hello, world!")
    >>> text = tokenizer.decode(ids)
"""

import os
from typing import Dict, List, Optional, Union

from tokenizers import Tokenizer


class GPTTokenizer:
    """GPT 分词器，封装 HuggingFace tokenizers 库的 BPE 分词器。
    
    本类提供统一的分词接口，底层使用 HuggingFace tokenizers 的
    Rust 实现，速度极快。
    
    特殊 Token:
        - <|begin_of_text|>  (BOS): 序列开始标记
        - <|end_of_text|>    (EOS): 序列结束标记
        - <|pad|>            (PAD): 填充标记
        - <|unk|>            (UNK): 未知词标记
    
    Args:
        tokenizer_path: tokenizer.json 文件路径，或包含该文件的目录路径
        
    Raises:
        FileNotFoundError: 如果找不到 tokenizer.json 文件
    """

    def __init__(self, tokenizer_path: str):
        # 支持传入目录路径或文件路径
        if os.path.isdir(tokenizer_path):
            tokenizer_path = os.path.join(tokenizer_path, "tokenizer.json")

        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

        # 加载底层 HuggingFace tokenizer
        self._tokenizer = Tokenizer.from_file(tokenizer_path)

        # 缓存特殊 token 的字符串表示和 ID
        self.bos_token = "<|begin_of_text|>"
        self.eos_token = "<|end_of_text|>"
        self.pad_token = "<|pad|>"
        self.unk_token = "<|unk|>"

        self.bos_token_id = self._tokenizer.token_to_id(self.bos_token)
        self.eos_token_id = self._tokenizer.token_to_id(self.eos_token)
        self.pad_token_id = self._tokenizer.token_to_id(self.pad_token)
        self.unk_token_id = self._tokenizer.token_to_id(self.unk_token)

    @property
    def vocab_size(self) -> int:
        """词表大小 (包含所有特殊 token)。"""
        return self._tokenizer.get_vocab_size()

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """将文本编码为 token ID 列表。
        
        Args:
            text: 输入文本字符串
            add_special_tokens: 是否添加 BOS/EOS 特殊 token
                - True:  [BOS] + tokens + [EOS]
                - False: tokens (原始分词结果)
            max_length: 最大 token 数，超过时截断
            
        Returns:
            token ID 列表
        """
        if not add_special_tokens:
            # 临时禁用 post_processor 以跳过特殊 token 的添加
            saved_processor = self._tokenizer.post_processor
            self._tokenizer.post_processor = None
            encoding = self._tokenizer.encode(text)
            self._tokenizer.post_processor = saved_processor
        else:
            encoding = self._tokenizer.encode(text)

        ids = encoding.ids
        if max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """将 token ID 列表解码为文本。
        
        Args:
            ids: token ID 列表
            skip_special_tokens: 是否跳过特殊 token (BOS, EOS 等)
            
        Returns:
            解码后的文本字符串
        """
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def batch_encode(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = False,
    ) -> Dict[str, List[List[int]]]:
        """批量编码多条文本。
        
        Args:
            texts: 文本列表
            add_special_tokens: 是否添加特殊 token
            max_length: 最大长度 (截断和/或填充到此长度)
            padding: 是否将所有序列填充到 max_length
            
        Returns:
            字典，包含:
            - "input_ids": token ID 列表的列表
            - "attention_mask": 注意力掩码 (1=有效, 0=padding)
        """
        if padding and max_length:
            self._tokenizer.enable_padding(
                pad_id=self.pad_token_id,
                pad_token=self.pad_token,
                length=max_length,
            )
            self._tokenizer.enable_truncation(max_length=max_length)

        encodings = self._tokenizer.encode_batch(texts)
        input_ids = [enc.ids for enc in encodings]
        attention_mask = [enc.attention_mask for enc in encodings]

        if max_length and not padding:
            input_ids = [ids[:max_length] for ids in input_ids]
            attention_mask = [mask[:max_length] for mask in attention_mask]

        # 重置 padding 和 truncation 设置
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def batch_decode(self, batch_ids: List[List[int]], skip_special_tokens: bool = True) -> List[str]:
        """批量解码多条 token ID 序列。
        
        Args:
            batch_ids: token ID 列表的列表
            skip_special_tokens: 是否跳过特殊 token
            
        Returns:
            解码后的文本列表
        """
        return self._tokenizer.decode_batch(batch_ids, skip_special_tokens=skip_special_tokens)

    def get_vocab(self) -> Dict[str, int]:
        """返回完整词表 (token → ID 映射)。"""
        return self._tokenizer.get_vocab()

    def __len__(self) -> int:
        """返回词表大小。"""
        return self.vocab_size

    def __repr__(self) -> str:
        return f"GPTTokenizer(vocab_size={self.vocab_size})"
