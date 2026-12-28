import base64
import sys
import json
from pathlib import Path
import struct
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_qwen4_cyrillic_vocab import BYTE_DECODER

import build_qwen36_cyrillic_vocab as v


class Tests(unittest.TestCase):
    def test_padding_and_special_promotion(self):
        model = {
            "model_components": {"text": {"config": {"vocab_size": 12}}},
            "mtp_proposal": {"token_ids": base64.b64encode(struct.pack("<8I", 1, 2, 3, 4, 5, 6, 7, 8)).decode()},
        }
        meta = {"shifter.schema": "shifter-ggml-0.1", "shifter.profile": "qwen35-mapped-sq",
                "shifter.model_map": json.dumps(model), "tokenizer.ggml.tokens": ["я", "!", "?"]}
        order, stats = v.from_meta(meta, 4, None)
        self.assertEqual(order, [1, 2, 3, 4, 0, 5, 6, 7])
        self.assertEqual(stats["actual_size"], 8)
        with self.assertRaises(ValueError):
            v.from_meta(dict(meta, **{"shifter.profile": "other"}), 4, None)

    def test_baseline_and_special_promotion(self):
        tokens = [None] * 248010
        tokens[1] = "hello"
        tokens[4] = "Привет"
        tokens[9] = "world"
        tokens[248001] = "<special>"
        prop = [9, 1, 2, 3, 5, 6, 7, 8, 248001, 0, 10, 11]
        order, stats = v.build(tokens, prop, len(tokens), 8)
        self.assertEqual(stats["minimum_size"], 12)
        effective = v.effective(v.unique(order + prop, len(tokens)), len(tokens), 12)
        self.assertEqual(effective[0], 248001)
        self.assertTrue(set(v.effective(prop, len(tokens), 8)).issubset(effective))
        self.assertIn(4, effective)
        with self.assertRaises(ValueError):
            v.build(tokens, prop, len(tokens), 8, 8)
        with self.assertRaises(ValueError):
            v.build(tokens, prop, len(tokens), 7)

    def test_byte_level(self):
        enc = {value: key for key, value in BYTE_DECODER.items()}
        encoded = "".join(enc[b] for b in " русский".encode())
        self.assertTrue(v.has_cyrillic(encoded))
        self.assertTrue(v.has_cyrillic("Привет"))
        self.assertFalse(v.has_cyrillic("hello"))
        self.assertFalse(v.has_cyrillic(enc[0xD0]))  # an incomplete UTF-8 byte is not a letter

    def test_real_gguf_contract(self):
        tokens = {"hello": 0, "world": 1, "Привет": 6}
        tk = json.dumps({"model": {"vocab": tokens}, "added_tokens": []}, ensure_ascii=False).encode()
        prop = [0, 1, 2, 3, 4, 5, 7, 8]
        model = {
            "model_components": {"text": {"config": {"vocab_size": 12, "num_hidden_layers": 1}}},
            "mtp_proposal": {"token_ids": base64.b64encode(struct.pack("<8I", *prop)).decode()},
            "storage": [{"name": "resources.text.tokenizer.json", "bytes": len(tk)}],
        }

        def st(s):
            b = s.encode()
            return struct.pack("<Q", len(b)) + b

        items = {
            "shifter.schema": "shifter-ggml-0.1",
            "shifter.profile": "qwen35-mapped-sq",
            "shifter.model_map": json.dumps(model),
        }
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, len(items))
        header += b"".join(st(k) + struct.pack("<I", 8) + st(x) for k, x in items.items())
        header += st("resources.text.tokenizer.json") + struct.pack("<IQIQ", 1, len(tk), 0, 0)
        header += bytes((-len(header)) % 32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fake.gguf"
            path.write_bytes(header + tk)
            order, stats = v.from_meta(v.metadata(path), 4, None)
            self.assertEqual(stats["size"], 8)
            self.assertIn(6, order)
            self.assertEqual(set(order[:4]), set(prop[:4]))
            with self.assertRaises(ValueError):
                v.from_meta(v.metadata(path), 4, 4)


if __name__ == "__main__":
    unittest.main()
