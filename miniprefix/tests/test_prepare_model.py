"""Checkpoint contract tests without network access, Torch or model weights."""
import json
from pathlib import Path
import tempfile
import unittest

from miniprefix.tools.prepare_model import checkpoint_format, secondary_eos


class ExportTests(unittest.TestCase):
    def test_qwen_requires_complete_qkv_bias_and_full_attention(self):
        config = dict(model_type="qwen2", num_hidden_layers=2, hidden_size=8,
                      num_attention_heads=2, hidden_act="silu", use_sliding_window=False)
        biases = [f"model.layers.{i}.self_attn.{p}_proj.bias" for i in range(2) for p in "qkv"]
        self.assertEqual(checkpoint_format(config, biases), "MPFX0002")
        self.assertEqual(checkpoint_format(dict(config, model_type="llama"), []), "MPFX0001")
        for invalid in (biases[1:], biases + ["model.layers.0.self_attn.o_proj.bias"]):
            with self.assertRaises(ValueError):
                checkpoint_format(config, invalid)
        for field in (dict(model_type="llama"), dict(use_sliding_window=True),
                      dict(rope_scaling={}), dict(head_dim=8)):
            with self.assertRaises(ValueError):
                checkpoint_format(dict(config, **field), biases)

    def test_secondary_eos(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(secondary_eos(root, 7), -1)
            path = root / "generation_config.json"
            path.write_text(json.dumps({"eos_token_id": [7, 5]}))
            self.assertEqual(secondary_eos(root, 7), 5)
            with self.assertRaises(ValueError):
                secondary_eos(root, 8)
