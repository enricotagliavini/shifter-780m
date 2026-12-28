#!/usr/bin/env python3
"""Attention partial scratch invariants: buffer bounded by PartMaxTokens."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class AttentionScratchTest(unittest.TestCase):
    def test_partial_buffer_not_sized_by_full_capacity(self):
        model_hpp = (ROOT / "src/model.hpp").read_text(encoding="utf-8")
        qwen = (ROOT / "src/qwen4.cpp").read_text(encoding="utf-8")
        prefill = (ROOT / "src/prefill.cpp").read_text(encoding="utf-8")
        self.assertIn("PartMaxTokens = 1280", model_hpp)
        self.assertIn('region("part", uint64_t(PartMaxTokens) * c.heads * 258 * 4)', prefill)
        self.assertIn('region("part", uint64_t(PartMaxTokens) * c.heads * 258u * 4)', qwen)
        self.assertIn('region("part", uint64_t(c.heads) * 17u * 258 * 4)', qwen)
        self.assertIn("uint64_t(PartMaxTokens) * c.heads * 258", prefill)
        self.assertNotIn("partFa", qwen)
        self.assertNotIn("partVerify", qwen)
        # QSA verify needs T * heads * (T * (top/32) + 1) rows; T<=8, top<=512.
        self.assertLessEqual(8 * (8 * (512 // 32) + 1), 1280)


if __name__ == "__main__":
    unittest.main()
