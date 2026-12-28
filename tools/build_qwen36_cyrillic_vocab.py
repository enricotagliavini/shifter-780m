#!/usr/bin/env python3
"""Generate Qwen3.6 MTP shortlist from GGUF metadata; never reads weight tensors."""

import argparse
import base64
import json
import struct

from build_qwen4_cyrillic_vocab import has_cyrillic, publish
from sqref import Gguf


def metadata(path):
    part = Gguf(path)
    try:
        meta = part.meta
        if part.map is None:
            raise ValueError("expected Shifter model metadata")
        if "tokenizer.ggml.tokens" not in meta:
            key = "resources.text.tokenizer.json"
            records = [
                item for item in part.map["storage"] if item["name"] == key
            ]
            if len(records) != 1 or key not in part.table:
                raise ValueError("missing or ambiguous embedded tokenizer")
            length = records[0]["bytes"]
            start = part.data + part.table[key]
            if not (0 < length <= 256 * 1024**2 and start + length <= len(part.mm)):
                raise ValueError("invalid embedded tokenizer size")
            meta["embedded_tokenizer"] = json.loads(part.mm[start : start + length])
        return meta
    finally:
        part.mm.close()
        part.f.close()


def unique(seq, vocab):
    return list(dict.fromkeys(i for i in seq if 0 <= i < vocab))


def effective(prop, vocab, requested):
    if requested <= 0 or requested >= vocab or not prop:
        raise ValueError("requested size must enable shortlist")
    target = min(requested, len(prop)) // 4 * 4
    order = unique([i for i in prop if i >= 248000] + prop, vocab)
    if len(order) < target:
        raise ValueError("proposal list has too few unique valid IDs")
    return order[:target]


def build(tokens, prop, vocab, base_size=65536, size=None):
    if len(tokens) != vocab:
        raise ValueError(f"token count {len(tokens)} != model vocab {vocab}")
    if base_size % 4 or base_size <= 0:
        raise ValueError("base size must be positive and divisible by 4")
    if len(prop) < base_size:
        raise ValueError("proposal is shorter than baseline")
    base = effective(prop, vocab, base_size)
    if len(base) != base_size:
        raise ValueError("baseline is not full sized")
    cyr = {i for i, t in enumerate(tokens) if t is not None and has_cyrillic(t)}
    baseline = set(base)
    missing = sorted(cyr - baseline)
    needed = len(base) + len(missing)
    minimum = (needed + 3) // 4 * 4
    target = minimum if size is None else size
    if target % 4 or target < minimum or target >= vocab:
        raise ValueError(f"size must be divisible by 4 and >= {minimum}, < full vocab {vocab}")
    # With the file in place, the engine prepends file IDs then appends prop.
    order = unique(base + missing + prop, vocab)
    if len(order) < target:
        raise ValueError("not enough distinct file/default proposal IDs for requested size")
    order = order[:target]
    actual = effective(unique(order + prop, vocab), vocab, target)
    if not baseline.issubset(actual) or not cyr.issubset(actual):
        raise ValueError("mandatory engine IDs displaced baseline or Cyrillic tokens")
    return order, dict(
        vocab=vocab,
        proposal_count=len(prop),
        baseline=len(base),
        cyrillic_total=len(cyr),
        cyrillic_in_baseline=len(cyr & baseline),
        cyrillic_added=len(missing),
        minimum_size=minimum,
        size=target,
        actual_size=len(actual),
    )


def from_meta(meta, base_size, size):
    if meta.get("shifter.schema") != "shifter-ggml-0.1" or meta.get("shifter.profile") != "qwen35-mapped-sq":
        raise ValueError("expected Shifter qwen35-mapped-sq GGUF")
    model = json.loads(meta["shifter.model_map"])
    raw = base64.b64decode(model["mtp_proposal"]["token_ids"], validate=True)
    if len(raw) % 4:
        raise ValueError("invalid proposal byte length")
    prop = [x[0] for x in struct.iter_unpack("<I", raw)]
    # IDs beyond the tokenizer's last ID can be padded model output rows.
    config = model["model_components"]["text"]["config"]
    vocab = config["vocab_size"]
    if type(vocab) is not int or not 1 <= vocab <= 2**24:
        raise ValueError("invalid model vocabulary")
    if "tokenizer.ggml.tokens" in meta:
        tokens = meta["tokenizer.ggml.tokens"]
        if len(tokens) > vocab:
            raise ValueError("tokenizer exceeds model vocab")
        tokens = tokens + [None] * (vocab - len(tokens))
    else:
        tokenizer = meta["embedded_tokenizer"]
        tokens = [None] * vocab
        entries = list(tokenizer["model"]["vocab"].items())
        entries += [(x["content"], x["id"]) for x in tokenizer.get("added_tokens", [])]
        for text, i in entries:
            if type(i) is not int or not 0 <= i < vocab:
                raise ValueError("invalid tokenizer id")
            if tokens[i] is not None and tokens[i] != text:
                raise ValueError("conflicting tokenizer ID")
            tokens[i] = text
    return build(tokens, prop, vocab, base_size, size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out")
    p.add_argument("--base-size", type=int, default=65536)
    p.add_argument(
        "--size", type=int, help="multiple of 4; default smallest preserving baseline and all Cyrillic"
    )
    a = p.parse_args()
    try:
        order, stats = from_meta(metadata(a.model), a.base_size, a.size)
        if a.out:
            content = "# Qwen3.6 MTP vocabulary with additional Cyrillic tokens\n"
            publish(a.out, content + "".join(f"{x}\n" for x in order))
        print(json.dumps(stats, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, struct.error, AssertionError) as e:
        p.exit(2, f"error: {e}\n")


if __name__ == "__main__":
    main()
