"""OpenAI Responses API request conversion and response assembly.

The shared generation pipeline speaks chat completions, so a Responses request
is first converted into a chat-completions body (``responses_to_chat``); the
generation result is then formatted back into a Responses object
(``build_responses_response``) or its SSE event stream (``ResponsesStream``).

Modeled on llama.cpp's ``server_chat_convert_responses_to_chatcmpl`` and
``to_json_oaicompat_resp`` / ``to_json_oaicompat_resp_stream``.
"""

import time
import uuid


def _new_id(prefix):
    return prefix + uuid.uuid4().hex


def _split_call_id(call_id):
    """Return the raw id behind a chat-completions tool-call id.

    shifter-780m emits tool-call ids as ``call_<hex>``. The Responses wire
    format wants the function_call item id as ``fc_<hex>`` and its ``call_id``
    as ``call_<hex>``, so strip any existing ``call_`` prefix and rebuild both
    from the raw id (llama.cpp always re-prefixes).
    """
    if isinstance(call_id, str) and call_id.startswith("call_"):
        return call_id[len("call_"):]
    return call_id or ""


def _responses_usage(usage):
    """Map shifter's chat-completions usage dict onto the Responses shape."""
    in_details = usage.get("prompt_tokens_details") or {}
    out_details = usage.get("completion_tokens_details") or {}
    mapped = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "input_tokens_details": {"cached_tokens": in_details.get("cached_tokens", 0)},
    }
    reasoning_tokens = out_details.get("reasoning_tokens", 0)
    if reasoning_tokens:
        mapped["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return mapped


def _termination(finish):
    """(incomplete, incomplete_details) for a shifter finish reason.

    shifter reports "length" when the token budget cut the reply off; the
    Responses API surfaces that as status "incomplete" with reason
    "max_output_tokens". "stop" and "tool_calls" are normal completions.
    """
    if finish == "length":
        return True, {"reason": "max_output_tokens"}
    return False, None


def _convert_responses_tools(tools):
    if not isinstance(tools, list):
        raise ValueError("'tools' must be an array of objects")
    chat_tools = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("'tools' must be an array of objects")
        if tool.get("type", "") != "function":
            # Non-function Responses tools have no Chat Completions equivalent.
            continue
        fn = {k: v for k, v in tool.items() if k != "type"}
        fn.setdefault("strict", True)
        chat_tools.append({"type": "function", "function": fn})
    return chat_tools


def _convert_input_item(item, messages):
    """Append one Responses input item to ``messages`` (merging into the last
    assistant message when the item continues it), mirroring llama.cpp's
    input-item dispatch."""
    if not isinstance(item, dict):
        raise ValueError("Cannot determine type of 'item'")
    merge_prev = bool(messages) and messages[-1].get("role") == "assistant"

    # Only an "Input message" carries item["content"] as a bare string; normalize
    # it to an array of input_text parts so the array branches below apply.
    if isinstance(item.get("content"), str):
        item = dict(item)
        item["content"] = [{"text": item["content"], "type": "input_text"}]

    role = item.get("role")
    itype = item.get("type")
    content = item.get("content")

    if isinstance(content, list) and role in ("user", "system", "developer"):
        # Input message.
        chat_content = []
        for part in content:
            ptype = part.get("type", "") if isinstance(part, dict) else ""
            if ptype == "input_text":
                if not isinstance(part, dict) or "text" not in part:
                    raise ValueError("'Input text' requires 'text'")
                chat_content.append({"text": part["text"], "type": "text"})
            elif ptype == "input_image":
                if not isinstance(part, dict) or "image_url" not in part:
                    raise ValueError("'image_url' is required")
                chat_content.append({"image_url": {"url": part["image_url"]}, "type": "image_url"})
            elif ptype == "input_file":
                raise ValueError("'input_file' is not supported at this moment")
            else:
                raise ValueError("'type' must be one of 'input_text', 'input_image', or 'input_file'")
        msg = {k: v for k, v in item.items() if k not in ("type", "status")}
        msg["content"] = chat_content
        messages.append(msg)
    elif role == "assistant" and itype == "message":
        # Output message (assistant text from a previous turn).
        chat_content = []
        if isinstance(content, str):
            chat_content.append({"text": content, "type": "text"})
        elif isinstance(content, list):
            for part in content:
                ptype = part.get("type", "") if isinstance(part, dict) else ""
                if ptype in ("output_text", "input_text"):
                    if not isinstance(part, dict) or "text" not in part:
                        raise ValueError("'Output text' requires 'text'")
                    chat_content.append({"text": part["text"], "type": "text"})
                elif ptype == "refusal":
                    if not isinstance(part, dict) or "refusal" not in part:
                        raise ValueError("'Refusal' requires 'refusal'")
                    chat_content.append({"refusal": part["refusal"], "type": "refusal"})
                else:
                    raise ValueError("'type' must be one of 'output_text' or 'refusal'")
        if merge_prev:
            prev = messages[-1]
            if not isinstance(prev.get("content"), list):
                prev["content"] = []
            prev["content"].extend(chat_content)
        else:
            msg = {k: v for k, v in item.items() if k not in ("type", "status")}
            msg["content"] = chat_content
            messages.append(msg)
    elif (itype == "function_call"
          and all(isinstance(item.get(k), str) for k in ("arguments", "call_id", "name"))):
        # Function tool call from a previous turn.
        tool_call = {
            "function": {"arguments": item["arguments"], "name": item["name"]},
            "id": item["call_id"],
            "type": "function",
        }
        if merge_prev:
            prev = messages[-1]
            if not isinstance(prev.get("tool_calls"), list):
                prev["tool_calls"] = []
            prev["tool_calls"].append(tool_call)
        else:
            messages.append({"role": "assistant", "tool_calls": [tool_call]})
    elif itype == "function_call_output" and isinstance(item.get("call_id"), str) and "output" in item:
        # Function tool call output -> a "tool" role message.
        output = item["output"]
        if isinstance(output, str):
            messages.append({"content": output, "role": "tool", "tool_call_id": item["call_id"]})
        elif isinstance(output, list):
            chat_outputs = []
            for out in output:
                if not isinstance(out, dict) or "type" not in out:
                    raise ValueError("Output of tool call missing 'type' field")
                otype = out["type"]
                if otype not in ("input_text", "input_image"):
                    raise ValueError("Output of tool call should be 'Input text' or 'Input image'")
                out = dict(out)
                if otype == "input_text":
                    out["type"] = "text"
                else:
                    if "image_url" not in out:
                        raise ValueError("'image_url' is required")
                    out["type"] = "image_url"
                    out["image_url"] = {"url": out["image_url"]}
                chat_outputs.append(out)
            messages.append({"content": chat_outputs, "role": "tool", "tool_call_id": item["call_id"]})
        else:
            raise ValueError("Cannot determine type of 'item'")
    elif itype == "reasoning" and isinstance(item.get("summary"), list):
        # Reasoning item from a previous turn.
        if not isinstance(content, list):
            raise ValueError("item['content'] is not an array")
        if not content:
            raise ValueError("item['content'] is empty")
        if not isinstance(content[0], dict) or "text" not in content[0]:
            raise ValueError("item['content']['text'] is not a string")
        text = content[0]["text"]
        if merge_prev:
            messages[-1]["reasoning_content"] = text
        else:
            messages.append({"role": "assistant", "content": [], "reasoning_content": text})
    else:
        raise ValueError("Cannot determine type of 'item'")


def responses_to_chat(body):
    """Convert a Responses API request body into a chat-completions body."""
    if "input" not in body:
        raise ValueError("'input' is required")
    if body.get("previous_response_id"):
        raise ValueError("previous_response_id is not supported")

    input_value = body["input"]
    chat_body = dict(body)
    chat_body.pop("input", None)
    messages = []

    if "instructions" in body:
        messages.append({"role": "system", "content": body["instructions"]})
        chat_body.pop("instructions", None)

    if isinstance(input_value, str):
        messages.append({"role": "user", "content": input_value})
    elif isinstance(input_value, list):
        for item in input_value:
            _convert_input_item(item, messages)
    else:
        raise ValueError("'input' must be a string or array of objects")

    chat_body["messages"] = messages

    if "tools" in body:
        chat_tools = _convert_responses_tools(body["tools"])
        chat_body.pop("tools", None)
        if chat_tools:
            chat_body["tools"] = chat_tools

    if "max_output_tokens" in body:
        chat_body.pop("max_output_tokens", None)
        chat_body["max_tokens"] = body["max_output_tokens"]

    if "reasoning" in body:
        reasoning = body["reasoning"]
        if isinstance(reasoning, dict) and "effort" in reasoning:
            chat_body["reasoning_effort"] = reasoning["effort"]
        chat_body.pop("reasoning", None)

    if "text" in body:
        text = body["text"]
        if not isinstance(text, dict):
            raise ValueError("'text' must be an object")
        chat_body.pop("text", None)
        fmt = text.get("format")
        if fmt is not None:
            if not isinstance(fmt, dict):
                raise ValueError("'text.format' must be an object")
            ftype = fmt.get("type", "")
            if ftype == "json_schema":
                schema = dict(fmt)
                schema.pop("type", None)
                chat_body["response_format"] = {"type": "json_schema", "json_schema": schema}
            elif ftype in ("json_object", "text"):
                chat_body["response_format"] = fmt
            elif ftype:
                raise ValueError("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'")

    # llama.cpp/shifter extra params (e.g. seed, min_p) ride under extra_params.
    if "extra_params" in body:
        chat_body.pop("extra_params", None)
        extra = body["extra_params"]
        if isinstance(extra, dict):
            chat_body.update(extra)

    return chat_body


def build_responses_response(resp_id, model, created_at, reasoning, content, calls, finish, usage):
    """Assemble the non-streaming Responses object."""
    calls = calls or []
    incomplete, incomplete_details = _termination(finish)
    status = "incomplete" if incomplete else "completed"
    completed_at = None if incomplete else int(time.time())

    message_incomplete = incomplete and not calls
    reasoning_incomplete = message_incomplete and not content

    output = []
    if reasoning:
        output.append({
            "id": _new_id("rs_"),
            "summary": [],
            "type": "reasoning",
            "content": [{"text": reasoning, "type": "reasoning_text"}],
            "encrypted_content": "",
            "status": "incomplete" if reasoning_incomplete else "completed",
        })
    if content:
        output.append({
            "content": [{"type": "output_text", "annotations": [], "logprobs": [], "text": content}],
            "id": _new_id("msg_"),
            "role": "assistant",
            "status": "incomplete" if message_incomplete else "completed",
            "type": "message",
        })
    for i, call in enumerate(calls):
        call_incomplete = incomplete and i + 1 == len(calls)
        raw = _split_call_id(call["id"])
        output.append({
            "id": "fc_" + raw,
            "type": "function_call",
            "status": "incomplete" if call_incomplete else "completed",
            "arguments": call["function"]["arguments"],
            "call_id": "call_" + raw,
            "name": call["function"]["name"],
        })

    return {
        "completed_at": completed_at,
        "created_at": created_at,
        "id": resp_id,
        "model": model,
        "object": "response",
        "output": output,
        "status": status,
        "incomplete_details": incomplete_details,
        "usage": _responses_usage(usage),
    }


class ResponsesStream:
    """Emits the OpenAI Responses API SSE event sequence for one streaming reply.

    Each method returns a list of event dicts (with a ``type`` field); the HTTP
    layer writes them as ``event: <type>`` + ``data: <json>`` SSE frames.
    """

    def __init__(self, resp_id, model, created_at):
        self.resp_id = resp_id
        self.model = model
        self.created_at = created_at
        self.reasoning_id = _new_id("rs_")
        self.message_id = _new_id("msg_")
        self._reasoning_started = False
        self._content_started = False

    def start_events(self):
        minimal = {"id": self.resp_id, "object": "response", "status": "in_progress"}
        return [
            {"type": "response.created", "response": dict(minimal)},
            {"type": "response.in_progress", "response": dict(minimal)},
        ]

    def reasoning_delta(self, piece):
        events = []
        if not self._reasoning_started:
            events.append({"type": "response.output_item.added", "output_index": 0, "item": {
                "id": self.reasoning_id, "summary": [], "type": "reasoning",
                "content": [], "encrypted_content": "", "status": "in_progress"}})
            self._reasoning_started = True
        events.append({"type": "response.reasoning_text.delta", "output_index": 0,
                       "content_index": 0, "delta": piece, "item_id": self.reasoning_id})
        return events

    def content_delta(self, piece):
        events = []
        if not self._content_started:
            idx = 1 if self._reasoning_started else 0
            events.append({"type": "response.output_item.added", "output_index": idx, "item": {
                "content": [], "id": self.message_id, "role": "assistant",
                "status": "in_progress", "type": "message"}})
            events.append({"type": "response.content_part.added", "item_id": self.message_id,
                           "output_index": idx, "content_index": 0,
                           "part": {"type": "output_text", "text": ""}})
            self._content_started = True
        events.append({"type": "response.output_text.delta", "item_id": self.message_id,
                       "output_index": 1 if self._reasoning_started else 0,
                       "content_index": 0, "delta": piece})
        return events

    def final_events(self, reasoning, content, calls, finish, usage):
        calls = calls or []
        incomplete, incomplete_details = _termination(finish)
        status = "incomplete" if incomplete else "completed"
        completed_at = None if incomplete else int(time.time())

        message_incomplete = incomplete and not calls
        reasoning_incomplete = message_incomplete and not content

        events = []
        output = []
        output_index = 0

        if reasoning:
            item = {
                "id": self.reasoning_id, "summary": [], "type": "reasoning",
                "content": [{"text": reasoning, "type": "reasoning_text"}],
                "encrypted_content": "",
                "status": "incomplete" if reasoning_incomplete else "completed",
            }
            events.append({"type": "response.output_item.done", "output_index": output_index, "item": item})
            output.append(item)
            output_index += 1

        if content:
            idx = output_index
            events.append({"type": "response.output_text.done", "item_id": self.message_id,
                           "output_index": idx, "content_index": 0, "text": content})
            content_part = {"type": "output_text", "annotations": [], "logprobs": [], "text": content}
            events.append({"type": "response.content_part.done", "item_id": self.message_id,
                           "output_index": idx, "content_index": 0, "part": content_part})
            item = {
                "type": "message",
                "status": "incomplete" if message_incomplete else "completed",
                "id": self.message_id,
                "content": [content_part],
                "role": "assistant",
            }
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
            output.append(item)
            output_index += 1

        for i, call in enumerate(calls):
            call_incomplete = incomplete and i + 1 == len(calls)
            raw = _split_call_id(call["id"])
            item_id = "fc_" + raw
            idx = output_index
            events.append({"type": "response.output_item.added", "output_index": idx, "item": {
                "id": item_id, "arguments": "", "call_id": "call_" + raw,
                "name": call["function"]["name"], "type": "function_call", "status": "in_progress"}})
            if not call_incomplete:
                events.append({"type": "response.function_call_arguments.done", "item_id": item_id,
                               "output_index": idx, "arguments": call["function"]["arguments"]})
            item = {
                "id": item_id,
                "type": "function_call",
                "status": "incomplete" if call_incomplete else "completed",
                "arguments": call["function"]["arguments"],
                "call_id": "call_" + raw,
                "name": call["function"]["name"],
            }
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
            output.append(item)
            output_index += 1

        terminal = "response.incomplete" if incomplete else "response.completed"
        events.append({"type": terminal, "response": {
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "completed_at": completed_at,
            "status": status,
            "incomplete_details": incomplete_details,
            "model": self.model,
            "output": output,
            "usage": _responses_usage(usage),
        }})
        return events