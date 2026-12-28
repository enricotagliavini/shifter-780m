import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import shifter_serve.prompt


def _fake_gguf(pre=None, arch=None):
    # Deliberately give 2-digit merges (37, 58, 36, 71) higher rank than 3-digit
    # merges (375, 367), mirroring Inkling-2-Mini's merge table where bare GPT-2
    # ByteLevel (\p{N}+) splits 3758 -> 37 58 while inkling2 (\p{N}{1,3}) splits
    # 3758 -> 375 8.
    tokens = [
        ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "37", "58", "36", "71", "375", "367",
    ]
    merges = [
        "3 7",
        "5 8",
        "3 6",
        "7 1",
        "37 5",
        "36 7",
    ]
    meta = {
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.token_type": [1] * len(tokens),
    }
    if pre is not None:
        meta["tokenizer.ggml.pre"] = pre
    if arch is not None:
        meta["general.architecture"] = arch
    return types.SimpleNamespace(table={}, meta=meta)


class TestGgufTokenizerFallback(unittest.TestCase):
    def _load(self, g):
        with tempfile.TemporaryDirectory() as td:
            return shifter_serve.prompt._load_tokenizer(g, os.path.join(td, "model.gguf"))

    def test_inkling2_splits_4_digit_numbers_3_plus_1(self):
        tk = self._load(_fake_gguf(pre="inkling2"))
        self.assertEqual(tk.encode(",3758,3671", add_special_tokens=False).tokens,
                         [",", "375", "8", ",", "367", "1"])

    def test_inkling2_arch_fallback_when_pre_missing(self):
        tk = self._load(_fake_gguf(pre=None, arch="inkling2_loop"))
        self.assertEqual(tk.encode(",3758,3671", add_special_tokens=False).tokens,
                         [",", "375", "8", ",", "367", "1"])

    def test_qwen_splits_digits_individually(self):
        for pre in ("qwen2", "qwen4"):
            tk = self._load(_fake_gguf(pre=pre))
            self.assertEqual(tk.encode(",3758", add_special_tokens=False).tokens,
                             [",", "3", "7", "5", "8"])

    def test_unknown_pre_falls_back_cleanly(self):
        tk = self._load(_fake_gguf(pre="gpt2"))
        self.assertEqual(tk.encode(",3758", add_special_tokens=False).tokens,
                         [",", "37", "58"])


if __name__ == "__main__":
    unittest.main()
