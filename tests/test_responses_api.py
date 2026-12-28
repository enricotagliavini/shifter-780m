#!/usr/bin/env python3
"""HTTP + conversion tests for the OpenAI Responses API endpoint in serve.py.

Covers the request conversion (responses_to_chat), the non-streaming Responses
object (build_responses_response), and the streaming SSE event sequence
(ResponsesStream) as exercised through Handler.do_POST at POST /v1/responses
and POST /responses.
"""

import io
import json
import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compaction  # noqa: E402
from shifter_serve.http_api import Handler  # noqa: E402
from shifter_serve import responses as responses_api


# --- stub model -------------------------------------------------------------

def _run(deltas, finish, kwargs, prompt_tokens, completion_tokens, cached_tokens):
    stats_out = kwargs.get("stats_out")
    if stats_out is not None:
        stats_out.update({
            "prompt_tokens": prompt_tokens, "original_prompt_tokens": prompt_tokens,
            "effective_prompt_tokens": prompt_tokens, "prefilled": prompt_tokens,
            "prefill_s": 0.01, "cache": "miss", "decode_s": 0.02, "tok_s": 50.0,
            "spec_str": "", "completion_tokens": completion_tokens, "cached_tokens": cached_tokens,
        })
    for i, delta in enumerate(deltas):
        yield delta, finish if i == len(deltas) - 1 else None


def make_responses_model(deltas, finish="stop", *, prompt_tokens=2,
                         completion_tokens=1, cached_tokens=0,
                         prepare_chat=("hi", [1, 2], [], ({}, {}, None, 0)),
                         is_inkling=False):
    model = types.SimpleNamespace(
        name="stub",
        is_inkling=is_inkling,
        engine=types.SimpleNamespace(begin_fg_wait=lambda: None, end_fg_wait=lambda: None,
                                     capacity=4096, preempt=False),
        prepare_chat=lambda body, ephemeral=False, tkw=None: prepare_chat,
        compute_splits=lambda body, ids, prep_ctx=None: (None, None, None, None),
        run=lambda *args, **kwargs: _run(deltas, finish, kwargs, prompt_tokens,
                                         completion_tokens, cached_tokens),
        compaction_config=compaction.CompactionConfig(mode="off"),
        _count_text_tokens=lambda s: 0,
        template_kwargs=lambda *a, **k: {},
        chat_reasoning_budget=lambda *a, **k: -1,
        notify_turn_finished=lambda *a, **k: None,
    )
    return model


def post_responses(body, model=None, path="/v1/responses"):
    data = json.dumps(body).encode()
    handler = Handler.__new__(Handler)
    handler.path = path
    handler.requestline = "POST %s HTTP/1.1" % path
    handler.request_version = "HTTP/1.1"
    handler.command = "POST"
    handler.client_address = ("127.0.0.1", 51000)
    handler.log_message = lambda *a: None
    handler.headers = {"Content-Length": str(len(data))}
    handler.rfile = io.BytesIO(data)
    handler.wfile = io.BytesIO()
    handler.model = model if model is not None else make_responses_model(["hi"])
    handler.do_POST()
    return handler.wfile.getvalue()


def split_response(raw):
    head, body = raw.split(b"\r\n\r\n", 1)
    return head, body


def resp_sse_frames(raw):
    """Parse a chunked Responses SSE stream into (event_name, payload) pairs."""
    _, body = split_response(raw)
    frames = []
    name = None
    for line in body.splitlines():
        if line.startswith(b"event: "):
            name = line[len(b"event: "):].decode()
        elif line.startswith(b"data: "):
            payload = json.loads(line[len(b"data: "):])
            frames.append((name, payload))
            name = None
    return frames


# --- conversion (responses_to_chat) -----------------------------------------

class ResponsesToChatTest(unittest.TestCase):
    def test_string_input_becomes_user_message(self):
        chat = responses_api.responses_to_chat({"input": "hello"})
        self.assertEqual(chat["messages"], [{"role": "user", "content": "hello"}])

    def test_instructions_becomes_system_message(self):
        chat = responses_api.responses_to_chat({"input": "hi", "instructions": "be nice"})
        self.assertEqual(chat["messages"][0], {"role": "system", "content": "be nice"})
        self.assertNotIn("instructions", chat)

    def test_array_input_text_parts(self):
        body = {"input": [
            {"type": "input_message", "role": "user",
             "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]}]}
        chat = responses_api.responses_to_chat(body)
        self.assertEqual(chat["messages"][0]["content"],
                         [{"text": "a", "type": "text"}, {"text": "b", "type": "text"}])

    def test_tools_are_functionified_and_strict(self):
        body = {"input": "hi", "tools": [{"type": "function",
                                          "function": {"name": "f", "parameters": {}}}]}
        chat = responses_api.responses_to_chat(body)
        self.assertEqual(chat["tools"],
                         [{"type": "function", "function": {
                             "function": {"name": "f", "parameters": {}}, "strict": True}}])

    def test_max_output_tokens_becomes_max_tokens(self):
        chat = responses_api.responses_to_chat({"input": "hi", "max_output_tokens": 128})
        self.assertEqual(chat["max_tokens"], 128)
        self.assertNotIn("max_output_tokens", chat)

    def test_reasoning_effort_is_forwarded(self):
        chat = responses_api.responses_to_chat({"input": "hi", "reasoning": {"effort": "high"}})
        self.assertEqual(chat["reasoning_effort"], "high")
        self.assertNotIn("reasoning", chat)

    def test_text_format_json_schema(self):
        body = {"input": "hi", "text": {"format": {"type": "json_schema", "name": "n",
                                                   "schema": {"type": "object"}}}}
        chat = responses_api.responses_to_chat(body)
        self.assertEqual(chat["response_format"], {
            "type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}}})

    def test_text_format_json_object(self):
        chat = responses_api.responses_to_chat({"input": "hi", "text": {"format": {"type": "json_object"}}})
        self.assertEqual(chat["response_format"], {"type": "json_object"})

    def test_previous_response_id_rejected(self):
        with self.assertRaises(ValueError):
            responses_api.responses_to_chat({"input": "hi", "previous_response_id": "x"})

    def test_missing_input_rejected(self):
        with self.assertRaises(ValueError):
            responses_api.responses_to_chat({"instructions": "x"})

    def test_input_file_rejected(self):
        with self.assertRaises(ValueError):
            responses_api.responses_to_chat({"input": [{"type": "input_message", "role": "user",
                                                        "content": [{"type": "input_file"}]}]})


# --- non-streaming object ---------------------------------------------------

class ResponsesNonStreamingTest(unittest.TestCase):
    def _post(self, body, model=None):
        raw = post_responses(body, model=model)
        head, body_bytes = split_response(raw)
        return head, json.loads(body_bytes)

    def test_completed_response_shape(self):
        head, payload = self._post({"input": "hi"},
                                   model=make_responses_model(["hello there"], completion_tokens=3))
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload["object"], "response")
        self.assertTrue(payload["id"].startswith("resp_"))
        self.assertEqual(payload["model"], "stub")
        self.assertEqual(payload["status"], "completed")
        self.assertIsNone(payload["incomplete_details"])
        self.assertEqual(payload["output"][0]["type"], "message")
        self.assertEqual(payload["output"][0]["content"][0]["text"], "hello there")

    def test_usage_is_mapped(self):
        _, payload = self._post({"input": "hi"},
                                model=make_responses_model(["hi"], prompt_tokens=10,
                                                           completion_tokens=4, cached_tokens=2))
        self.assertEqual(payload["usage"], {
            "input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
            "input_tokens_details": {"cached_tokens": 2}})

    def test_finish_length_marks_incomplete(self):
        _, payload = self._post({"input": "hi"},
                                model=make_responses_model(["cut off"], finish="length"))
        self.assertEqual(payload["status"], "incomplete")
        self.assertEqual(payload["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual(payload["output"][0]["status"], "incomplete")

    def test_tool_calls_become_function_call_items(self):
        markup = "Done. \n\n" + (
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nSF\n</parameter>\n</function>\n</tool_call>")
        body = {"input": "hi", "tools": [{"type": "function",
                                          "function": {"name": "get_weather", "parameters": {}}}]}
        _, payload = self._post(body, model=make_responses_model([markup]))
        call_items = [o for o in payload["output"] if o["type"] == "function_call"]
        self.assertEqual(len(call_items), 1)
        self.assertEqual(call_items[0]["name"], "get_weather")
        self.assertEqual(json.loads(call_items[0]["arguments"])["city"], "SF")
        self.assertTrue(call_items[0]["call_id"].startswith("call_"))
        self.assertTrue(call_items[0]["id"].startswith("fc_"))
        self.assertEqual(payload["status"], "completed")


# --- streaming SSE ------------------------------------------------------------

class ResponsesStreamingTest(unittest.TestCase):
    def test_event_sequence_for_text(self):
        raw = post_responses({"input": "hi", "stream": True},
                             model=make_responses_model(["hello"]))
        frames = resp_sse_frames(raw)
        types_ = [name for name, _ in frames]
        self.assertEqual(types_[:2], ["response.created", "response.in_progress"])
        self.assertIn("response.output_item.added", types_)
        self.assertIn("response.content_part.added", types_)
        self.assertIn("response.output_text.delta", types_)
        self.assertIn("response.output_text.done", types_)
        self.assertIn("response.content_part.done", types_)
        self.assertIn("response.output_item.done", types_)
        self.assertEqual(types_[-1], "response.completed")

    def test_stream_created_event_carries_id(self):
        frames = resp_sse_frames(post_responses({"input": "hi", "stream": True},
                                                model=make_responses_model(["hi"])))
        _, created = frames[0]
        self.assertEqual(created["response"]["object"], "response")
        self.assertTrue(created["response"]["id"].startswith("resp_"))
        self.assertEqual(created["response"]["status"], "in_progress")

    def test_stream_usage_in_terminal_event(self):
        model = make_responses_model(["hi"], prompt_tokens=10, completion_tokens=4, cached_tokens=2)
        frames = resp_sse_frames(post_responses({"input": "hi", "stream": True}, model=model))
        terminal_name, terminal = frames[-1]
        self.assertEqual(terminal_name, "response.completed")
        self.assertEqual(terminal["response"]["usage"], {
            "input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
            "input_tokens_details": {"cached_tokens": 2}})

    def test_stream_incomplete_on_length(self):
        frames = resp_sse_frames(post_responses({"input": "hi", "stream": True},
                                                model=make_responses_model(["cut"], finish="length")))
        terminal_name, terminal = frames[-1]
        self.assertEqual(terminal_name, "response.incomplete")
        self.assertEqual(terminal["response"]["status"], "incomplete")
        self.assertEqual(terminal["response"]["incomplete_details"],
                         {"reason": "max_output_tokens"})


# --- routing & validation ---------------------------------------------------

class ResponsesRoutingTest(unittest.TestCase):
    def test_responses_without_v1_prefix(self):
        head, body_bytes = split_response(post_responses({"input": "hi"},
                                                         model=make_responses_model(["hi"]),
                                                         path="/responses"))
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        payload = json.loads(body_bytes)
        self.assertEqual(payload["object"], "response")

    def test_missing_input_returns_json_400_before_stream(self):
        raw = post_responses({})
        head, body_bytes = split_response(raw)
        self.assertTrue(head.startswith(b"HTTP/1.1 400"))
        payload = json.loads(body_bytes)
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertIn("'input' is required", payload["error"]["message"])


if __name__ == "__main__":
    unittest.main()
