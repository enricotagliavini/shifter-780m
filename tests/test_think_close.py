#!/usr/bin/env python3
"""Tests for streaming think-close-tag detection in the chat handler.

The close tag must be recognised at a line boundary (start of the buffer, start
of a line, or just arrived at the end of the buffer), matching llama.cpp's
``\\n</think>`` / ``</think>`` rule. A tag found mid-line (text before and after
it) is kept as reasoning so it cannot close early and leak reasoning into the
answer.
"""

import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compaction  # noqa: E402
from shifter_serve import http_api  # noqa: E402
from shifter_serve.http_api import Handler, _think_close_index  # noqa: E402

CLOSE = "</think" + ">"


def think_model(deltas):
    """A stub model whose run yields the given text deltas, each as its own
    token-sized delta, and reports the stats contract _chat_run needs."""
    model = types.SimpleNamespace(
        name="stub",
        is_inkling=False,
        is_qwen4=True,
        eos={0},
        compaction_config=compaction.CompactionConfig(mode="off"),
        _count_text_tokens=lambda s: 0,
        sampling=lambda body: {},
        notify_turn_finished=lambda *a, **k: None,
    )

    def run(ids, body, **kwargs):
        stats = kwargs.get("stats_out")
        if stats is not None:
            stats.update({
                "prompt_tokens": 2, "original_prompt_tokens": 2, "effective_prompt_tokens": 2,
                "prefilled": 2, "prefill_s": 0.01, "cache": "miss", "decode_s": 0.02,
                "tok_s": 50.0, "spec_str": "", "completion_tokens": len(deltas), "cached_tokens": 0,
            })
        for d in deltas:
            yield d, None
        yield "", "stop"

    model.run = run
    return model


def run_streaming(deltas, thinking=True):
    """Run _chat_run with a capture callback; return (reasoning, content, chunks)."""
    model = think_model(deltas)
    handler = Handler.__new__(Handler)
    handler.model = model
    handler.log_message = lambda *a: None
    ctx = {
        "body": {"tools": None},
        "ephemeral": False,
        "ids": [1, 2],
        "images": [],
        "comp_ctx": (None, 0),
        "budget": None,
        "thinking": thinking,
        "prompt": "hi\n" + CLOSE,
        "split": None, "sys_split": None, "query_split": None, "preuser_split": None,
    }
    reasoning_chunks, content_chunks = [], []

    def on_delta(kind, piece):
        (reasoning_chunks if kind == "reasoning" else content_chunks).append(piece)

    handler._chat_run(ctx, serial=None, on_delta=on_delta)
    reasoning = "".join(reasoning_chunks)
    content = "".join(content_chunks)
    return reasoning, content, (reasoning_chunks, content_chunks)


class TestThinkCloseIndex(unittest.TestCase):
    def test_tag_at_start_of_buffer(self):
        self.assertEqual(_think_close_index(CLOSE), 0)

    def test_tag_at_start_of_line(self):
        self.assertEqual(_think_close_index("reasoning\n" + CLOSE), len("reasoning\n"))

    def test_tag_just_arrived_at_end(self):
        self.assertEqual(_think_close_index("the answer is" + CLOSE), len("the answer is"))

    def test_multiline_start_of_line(self):
        self.assertEqual(_think_close_index("a\nb\n" + CLOSE), len("a\nb\n"))

    def test_no_tag(self):
        self.assertIsNone(_think_close_index("just reasoning text"))

    def test_mid_line_is_not_a_close(self):
        # text before and after the tag: not at a boundary, so not a close.
        self.assertIsNone(_think_close_index("the tag" + CLOSE + " is unusual"))

    def test_skips_mid_line_to_a_boundary_close(self):
        # A mid-line tag is skipped; the boundary close after it is returned.
        self.assertEqual(
            _think_close_index("ab" + CLOSE + " cd" + CLOSE),
            len("ab" + CLOSE + " cd"),
        )

    def test_mid_line_followed_by_text_after_newline(self):
        # The tag is preceded by a newline (start of a line) even though text
        # follows: llama.cpp closes here, so this IS a close.
        self.assertEqual(
            _think_close_index("reasoning\n" + CLOSE + " answer"),
            len("reasoning\n"),
        )


class TestStreamingThinkClose(unittest.TestCase):
    def test_standard_close_at_line_boundary(self):
        reasoning, content, _ = run_streaming(["Let me think.", "\n", CLOSE, "\n\n", "The answer is 42."])
        self.assertEqual(reasoning, "Let me think.\n")
        self.assertEqual(content, "The answer is 42.")
        self.assertNotIn(CLOSE, content)

    def test_compact_close_tag_at_end_of_buffer(self):
        reasoning, content, _ = run_streaming(["The answer is", CLOSE, "42"])
        self.assertEqual(reasoning, "The answer is")
        self.assertEqual(content, "42")
        self.assertNotIn(CLOSE, content)

    def test_immediate_close(self):
        reasoning, content, _ = run_streaming([CLOSE, "answer"])
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "answer")

    def test_mid_line_tag_stays_as_reasoning(self):
        # The tag appears mid-line; it must not close early, so it stays in the
        # reasoning and never leaks into the content.
        reasoning, content, _ = run_streaming(["The tag", CLOSE + " is unusual here"])
        self.assertEqual(reasoning, "The tag" + CLOSE + " is unusual here")
        self.assertEqual(content, "")
        self.assertNotIn(CLOSE, content)

    def test_no_close_runs_to_end_as_reasoning(self):
        reasoning, content, _ = run_streaming(["just thinking", " with no close"])
        self.assertEqual(reasoning, "just thinking with no close")
        self.assertEqual(content, "")

    def test_real_close_after_a_mid_line_tag(self):
        # A mid-line tag stays in reasoning; a later boundary close still ends
        # the block so the answer reaches content.
        deltas = ["reasoning", " " + CLOSE + " more", CLOSE, "answer"]
        reasoning, content, _ = run_streaming(deltas)
        self.assertEqual(reasoning, "reasoning " + CLOSE + " more")
        self.assertEqual(content, "answer")
        self.assertNotIn(CLOSE, content)

    def test_tag_never_leaks_into_content(self):
        for deltas in (
            ["think\n", CLOSE, "answer"],
            ["a" + CLOSE, "b"],
            ["reasoning", " " + CLOSE + " stays reasoning"],
        ):
            reasoning, content, _ = run_streaming(deltas)
            self.assertNotIn(CLOSE, content, deltas)


if __name__ == "__main__":
    unittest.main()
