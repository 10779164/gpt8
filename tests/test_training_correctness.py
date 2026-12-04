import json
import os
import tempfile
import unittest

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from data.dataset import StreamingTextDataset
from model.model import GPTConfig, GPTForCausalLM, RMSNorm
from tokenizer.tokenizer import GPTTokenizer


def make_tiny_model() -> GPTForCausalLM:
    config = GPTConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        use_flash_attention=False,
        gradient_checkpointing=False,
    )
    model = GPTForCausalLM(config)
    model.eval()
    return model


class FakeTokenizer:
    eos_token_id = 2

    @staticmethod
    def batch_encode(texts, add_special_tokens=False):
        token_ids = {
            "alpha": [4, 5, 6, 7],
            "beta": [8, 9, 10, 11],
            "gamma": [12, 13, 14, 15],
        }
        return {
            "input_ids": [token_ids[text] for text in texts],
            "attention_mask": [[1] * 4 for _ in texts],
        }


class TrainingCorrectnessTest(unittest.TestCase):
    def test_full_loss_is_standard_next_token_prediction(self):
        torch.manual_seed(0)
        model = make_tiny_model()
        input_ids = torch.tensor([[3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3]])

        with torch.no_grad():
            output = model(input_ids, labels=input_ids, return_logits=True)
            expected = F.cross_entropy(
                output.logits[:, :-1, :].float().reshape(-1, model.config.vocab_size),
                input_ids[:, 1:].reshape(-1),
            )

        self.assertTrue(torch.allclose(output.loss, expected))

    def test_chunked_loss_matches_full_loss(self):
        torch.manual_seed(1)
        model = make_tiny_model()
        input_ids = torch.tensor(
            [
                [3, 4, 5, 6, 7, 8, 9],
                [9, 8, 7, 6, 5, 4, 3],
            ]
        )

        with torch.no_grad():
            full = model(input_ids, labels=input_ids, return_logits=True)
            chunked = model(
                input_ids,
                labels=input_ids,
                return_logits=False,
                loss_chunk_size=3,
            )

        self.assertTrue(torch.allclose(full.loss, chunked.loss, atol=1e-6, rtol=1e-6))

    def test_rmsnorm_preserves_bfloat16_dtype(self):
        norm = RMSNorm(16)
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        y = norm(x)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertEqual(y.shape, x.shape)

    def test_streaming_dataset_returns_unshifted_labels(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = os.path.join(tmp_dir, "corpus.jsonl")
            with open(data_path, "w", encoding="utf-8") as f:
                for text in ["alpha", "beta", "gamma"]:
                    f.write(json.dumps({"text": text}) + "\n")

            dataset = StreamingTextDataset(
                data_path,
                FakeTokenizer(),
                seq_len=4,
                batch_size=2,
            )
            samples = list(dataset)

        self.assertGreater(len(samples), 0)
        expected_stream = [4, 5, 6, 7, 2, 8, 9, 10, 11, 2, 12, 13, 14, 15, 2]
        actual_stream = []
        for sample in samples:
            self.assertEqual(tuple(sample["input_ids"].shape), (4,))
            self.assertTrue(torch.equal(sample["labels"], sample["input_ids"]))
            actual_stream.extend(sample["input_ids"].tolist())
        self.assertEqual(actual_stream, expected_stream[: len(actual_stream)])

    def test_batch_encode_can_disable_post_processor(self):
        vocab = {
            "<|begin_of_text|>": 0,
            "<|end_of_text|>": 1,
            "<|pad|>": 2,
            "<|unk|>": 3,
            "hello": 4,
        }
        raw_tokenizer = Tokenizer(WordLevel(vocab, unk_token="<|unk|>"))
        raw_tokenizer.pre_tokenizer = Whitespace()
        raw_tokenizer.post_processor = TemplateProcessing(
            single="<|begin_of_text|> $A <|end_of_text|>",
            special_tokens=[
                ("<|begin_of_text|>", 0),
                ("<|end_of_text|>", 1),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_tokenizer.save(os.path.join(tmp_dir, "tokenizer.json"))
            tokenizer = GPTTokenizer(tmp_dir)
            plain_ids = tokenizer.batch_encode(
                ["hello"], add_special_tokens=False
            )["input_ids"][0]
            wrapped_ids = tokenizer.batch_encode(
                ["hello"], add_special_tokens=True
            )["input_ids"][0]

        self.assertEqual(plain_ids, [4])
        self.assertEqual(wrapped_ids, [0, 4, 1])


if __name__ == "__main__":
    unittest.main()
