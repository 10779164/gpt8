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

from data.dataset import StreamingInstructionDataset, StreamingTextDataset
from model.model import GPTConfig, GPTForCausalLM, RMSNorm
from tokenizer.tokenizer import GPTTokenizer
from train import Trainer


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


class FakeInstructionTokenizer:
    eos_token_id = 1
    pad_token_id = 2

    def __init__(self, token_ids):
        self.token_ids = token_ids

    def batch_encode(self, texts, add_special_tokens=False):
        return {
            "input_ids": [self.token_ids[text] for text in texts],
            "attention_mask": [[1] * len(self.token_ids[text]) for text in texts],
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

    def test_final_model_copy_does_not_overwrite_model_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tokenizer_dir = os.path.join(tmp_dir, "tokenizer_source")
            output_dir = os.path.join(tmp_dir, "final_model")
            os.makedirs(tokenizer_dir)
            os.makedirs(output_dir)

            for name in ["tokenizer.json", "tokenizer_config.json", "config.json", "model.safetensors"]:
                with open(os.path.join(tokenizer_dir, name), "w", encoding="utf-8") as f:
                    f.write(name)

            Trainer._copy_tokenizer_files(tokenizer_dir, output_dir)

            self.assertTrue(os.path.exists(os.path.join(output_dir, "tokenizer.json")))
            self.assertTrue(os.path.exists(os.path.join(output_dir, "tokenizer_config.json")))
            self.assertFalse(os.path.exists(os.path.join(output_dir, "config.json")))
            self.assertFalse(os.path.exists(os.path.join(output_dir, "model.safetensors")))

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

    def test_instruction_dataset_masks_prompt_and_padding(self):
        prompt = "用户：问题\n助手："
        tokenizer = FakeInstructionTokenizer(
            {
                prompt: [4, 5, 6, 7],
                "答案": [8, 9],
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = os.path.join(tmp_dir, "sft.jsonl")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "instruction": "问题",
                            "output": "答案",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            dataset = StreamingInstructionDataset(
                data_path,
                tokenizer,
                max_seq_len=9,
            )
            samples = list(dataset)

        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["input_ids"].tolist(), [4, 5, 6, 7, 8, 9, 1, 2, 2])
        self.assertEqual(sample["labels"].tolist(), [-100, -100, -100, -100, 8, 9, 1, -100, -100])
        self.assertEqual(sample["attention_mask"].tolist(), [1, 1, 1, 1, 1, 1, 1, 0, 0])

    def test_instruction_dataset_supervises_each_assistant_turn(self):
        first_prompt = "用户：你好\n助手："
        second_prompt = "用户：你好\n助手：你好\n用户：名字\n助手："
        tokenizer = FakeInstructionTokenizer(
            {
                first_prompt: [10, 11],
                second_prompt: [10, 11, 12, 13, 14],
                "你好": [20],
                "Alice": [20, 21],
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = os.path.join(tmp_dir, "sft.jsonl")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": "你好"},
                                {"role": "assistant", "content": "你好"},
                                {"role": "user", "content": "名字"},
                                {"role": "assistant", "content": "Alice"},
                            ]
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            dataset = StreamingInstructionDataset(
                data_path,
                tokenizer,
                max_seq_len=6,
            )
            samples = list(dataset)

        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["input_ids"].tolist(), [10, 11, 20, 1, 2, 2])
        self.assertEqual(samples[0]["labels"].tolist(), [-100, -100, 20, 1, -100, -100])
        self.assertEqual(samples[1]["input_ids"].tolist(), [12, 13, 14, 20, 21, 1])
        self.assertEqual(samples[1]["labels"].tolist(), [-100, -100, -100, 20, 21, 1])

    def test_instruction_dataset_supports_conversations_field(self):
        prompt = "用户：你好\n助手："
        tokenizer = FakeInstructionTokenizer(
            {
                prompt: [4, 5],
                "你好": [6, 7],
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = os.path.join(tmp_dir, "sft.jsonl")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "conversations": [
                                {"role": "user", "content": "你好"},
                                {"role": "assistant", "content": "你好"},
                            ]
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            dataset = StreamingInstructionDataset(
                data_path,
                tokenizer,
                max_seq_len=5,
            )
            samples = list(dataset)

        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["input_ids"].tolist(), [4, 5, 6, 7, 1])
        self.assertEqual(sample["labels"].tolist(), [-100, -100, 6, 7, 1])
        self.assertEqual(sample["attention_mask"].tolist(), [1, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
