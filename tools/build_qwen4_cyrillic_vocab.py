#!/usr/bin/env python3
"""Build a Cyrillic-aware Qwen4 MTP proposal order without reading any conversations.

The engine reserves 56 special tokens in addition to the proposal order. The
first --base-size actual shortlist IDs are preserved, followed by every missing
Cyrillic-bearing tokenizer token in token-ID order, followed by default IDs.
ByteLevel BPE token strings are decoded before examining Unicode characters.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unicodedata

SPECIAL_START, SPECIAL_END = 248044, 248100
FENCE = 71093
DEFAULT_END = 131072


def byte_decoder():
    # GPT-2/ByteLevel's reversible bytes-to-Unicode alphabet.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    bs = visible[:]
    cs = visible[:]
    n = 0
    for b in range(256):
        if b not in visible:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_DECODER = byte_decoder()


def decoded_token(token):
    # Preserve literal Unicode too, for added tokens or non-bytelevel vocab entries.
    data = bytearray()
    for char in token:
        if char in BYTE_DECODER:
            data.append(BYTE_DECODER[char])
        else:
            data.extend(char.encode('utf-8'))
    return bytes(data).decode('utf-8', errors='replace')


def has_cyrillic(token):
    return any('CYRILLIC' in unicodedata.name(ch, '') for ch in decoded_token(token))


def build_order(vocab, size, base_size, special_start=SPECIAL_START, special_end=SPECIAL_END,
                fence=FENCE, default_end=DEFAULT_END):
    ids = set(vocab.values())
    if len(ids) != len(vocab) or any(type(i) is not int or not 0 <= i < 2**32 for i in ids):
        raise ValueError('model.vocab must map unique tokens to unsigned 32-bit IDs')
    specials = list(range(special_start, special_end))
    if size % 4 or base_size % 4:
        raise ValueError('size and base-size must be multiples of 4 (engine rounds down)')
    if not (len(specials) < base_size <= size):
        raise ValueError('special count < base-size <= size is required')
    # Qwen4 reserves these model output IDs even when tokenizer.json omits
    # unused entries (the engine unconditionally includes them when in range).
    # The checkpoint proposes numeric rows even for gaps in tokenizer.json.
    default = [fence] + [i for i in range(default_end) if i != fence]
    # The engine's target is capped by the number of unique proposal IDs available.
    if size >= special_end:
        raise ValueError('size must enable a valid draft shortlist')
    seen = set(specials)
    order = []
    for i in default:
        if len(seen) >= base_size:
            break
        if i not in seen:
            seen.add(i)
            order.append(i)
    if len(seen) != base_size:
        raise ValueError('default proposal order is too short to preserve requested baseline')
    baseline = seen.copy()
    cyr = {i for token, i in vocab.items() if has_cyrillic(token)}
    missing = sorted(cyr - seen)
    if len(seen) + len(missing) > size:
        raise ValueError(f'not enough slots: baseline {base_size} + {len(missing)} missing Cyrillic IDs '
                         f'= {len(seen) + len(missing)}, exceeds size {size}')
    order.extend(missing)
    seen.update(missing)
    for i in default:
        if len(seen) >= size:
            break
        if i not in seen:
            seen.add(i)
            order.append(i)
    if len(seen) != size:
        raise ValueError('not enough distinct default proposal IDs to fill requested size')
    return order, {'baseline': len(baseline), 'size': len(seen), 'cyrillic_total': len(cyr),
                   'cyrillic_already_baseline': len(cyr & baseline),
                   'cyrillic_added': len(missing), 'cyrillic_covered': len(cyr & seen)}


def load_vocab(path):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    vocab = data.get('model', {}).get('vocab')
    if not isinstance(vocab, dict):
        raise ValueError('expected tokenizer JSON model.vocab object')
    vocab = dict(vocab)
    for item in data.get('added_tokens', []):
        token, token_id = item['content'], item['id']
        if token in vocab and vocab[token] != token_id:
            raise ValueError('added token conflicts with model vocabulary')
        vocab[token] = token_id
    return vocab


def publish(path, content):
    """Make a completed order visible atomically, without clobbering another."""
    dest = Path(path)
    with tempfile.NamedTemporaryFile(dir=dest.parent, mode='w', encoding='utf-8') as f:
        f.write(content)
        f.flush()
        os.link(f.name, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', required=True, help='model tokenizer.json')
    p.add_argument('--out', help='output file; default stdout')
    p.add_argument('--size', type=int, default=83768, help='actual --mtp-vocab size (default 83768)')
    p.add_argument('--base-size', type=int, default=65536, help='baseline size preserved (default 65536)')
    args = p.parse_args()
    try:
        order, stats = build_order(load_vocab(args.tokenizer), args.size, args.base_size)
        content = '# Qwen4 MTP proposal order: preserved default baseline, then Cyrillic, then default.\n'
        content += ''.join(f'{i}\n' for i in order)
        if args.out:
            publish(args.out, content)
        else:
            sys.stdout.write(content)
        print(json.dumps(stats, sort_keys=True), file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        p.exit(2, f'error: {e}\n')


if __name__ == '__main__':
    main()
