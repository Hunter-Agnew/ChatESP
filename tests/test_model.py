"""Tiny random Llama. Exercises real training and reload without network or gated assets."""

import importlib.util
import tempfile
import unittest

from chatesp import models


@unittest.skipUnless(importlib.util.find_spec("peft"), "model extra required")
class ModelSmoke(unittest.TestCase):
    def test_adapter_roundtrip(self):
        import torch
        from peft import PeftModel, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(42)
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        base = LlamaForCausalLM(config)
        original = {k: v.clone() for k, v in base.state_dict().items()}
        model = get_peft_model(base, models.lora())
        ids = torch.tensor([[1, 5, 7, 3, 2]])
        labels = torch.tensor([[-100, -100, 7, 3, 2]])
        optim = torch.optim.AdamW(model.parameters(), lr=0.01)
        loss = model(input_ids=ids, labels=labels).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optim.step()
        model.eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            expected = model(input_ids=ids).logits
            with model.disable_adapter():
                self.assertFalse(torch.allclose(model(input_ids=ids).logits, expected))
            model.save_pretrained(tmp)
            clean = LlamaForCausalLM(config)
            clean.load_state_dict(original)
            loaded = PeftModel.from_pretrained(clean, tmp).eval()
            torch.testing.assert_close(loaded(input_ids=ids).logits, expected)

    def test_cpu_training_pipeline(self):
        from pathlib import Path
        from unittest.mock import patch

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        from chatesp.__main__ import DEMO
        from chatesp.data import load

        vocab = {
            "[UNK]": 0,
            "[PAD]": 1,
            "[EOS]": 2,
            "user": 3,
            "assistant": 4,
            "the": 5,
        }
        backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="[PAD]",
            eos_token="[EOS]",
            unk_token="[UNK]",
        )
        tok.chat_template = (
            "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' + eos_token + ' ' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}"
        )
        config = LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            num_key_value_heads=2,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                models, "load_base", return_value=(LlamaForCausalLM(config), tok)
            ),
        ):
            dest = Path(tmp) / "run"
            models.train(load(DEMO)[1], dest, steps=1)
            for name in (
                "adapter_config.json",
                "adapter_model.safetensors",
                "eval_results.json",
            ):
                self.assertTrue((dest / name).is_file())
