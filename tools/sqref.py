#!/usr/bin/env python3
"""Reference Qwen3.6-35B-A3B over a Shifter SQ4 GGUF ("qwen35-mapped-sq").

Numpy, float64, one token at a time. This is the oracle the Vulkan engine is
checked against; it is written for clarity, not speed (seconds per token).

Two activation modes for every quantized projection:
  float  - the weights' exact integer reconstruction, float activations (oracle)
  a8     - Shifter's protected-A8 arithmetic: per-token INT8 activations with
           scale peak/127, values above 6x RMS (at most 32) kept in FP32

Sources for the math: the Shifter paper (2611.33080v2) section 3.2, Shifter's
ggml_codecs.py / channel_quant.cuh, and llama.cpp's qwen35moe graph (with the
Hugging Face value-head grouping that Shifter's GDN kernel uses: qk = v // 2).
"""
import json
import mmap
import struct
import sys

import numpy as np

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
           10: "Q", 11: "q", 12: "d"}
SQ_BITS = {"sq4-g8-a1s1-v1": 4, "sq5-g8-a1s1-v1": 5, "sq6-g8-a1s1-v1": 6}
SHI4P = "shi4-g8-planar-v1"  # codes [N][K/2] + corrections [N][K/16]; P = clamp(16q + r)


# ---------------------------------------------------------------- container

class Gguf:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        p = 0

        def u(fmt):
            nonlocal p
            fmt = "<" + fmt
            v = struct.unpack_from(fmt, self.mm, p)
            p += struct.calcsize(fmt)
            return v

        def s():
            nonlocal p
            n, = u("Q")
            v = bytes(self.mm[p:p + n])
            p += n
            return v

        def val(kind):
            if kind == 8:
                return s().decode()
            if kind in SCALARS:
                return u(SCALARS[kind])[0]
            sub, n = u("IQ")
            if sub == 8:
                return [s().decode() for _ in range(n)]
            return list(u(f"{n}{SCALARS[sub]}"))

        magic, ver, nt, nf = u("4sIQQ")
        assert magic == b"GGUF" and ver == 3
        self.meta = {}
        for _ in range(nf):
            k = s().decode()
            kind, = u("I")
            self.meta[k] = val(kind)
        self.table = {}
        for _ in range(nt):
            name = s().decode()
            rank, = u("I")
            u(f"{rank}Q")
            dtype, off = u("IQ")
            self.table[name] = off
        self.data = (p + 31) // 32 * 32
        self.storage = {}
        if "shifter.model_map" not in self.meta:
            # A plain llama.cpp GGUF (e.g. Unsloth): metadata and tensor table only, no Shifter map.
            self.map = None
            return
        self.map = json.loads(self.meta["shifter.model_map"])
        # The map's storage offsets describe Shifter's source artifact; the
        # GGUF tensor table is authoritative. Expert stacks are renamed.
        layers = self.map["model_components"]["text"]["config"]["num_hidden_layers"]
        for e in self.map["storage"]:
            name = e["name"] if e["name"] in self.table else gguf_name(e["name"], layers)
            self.storage[e["name"]] = dict(e, offset=self.table[name])

    def raw(self, name):
        e = self.storage[name]
        o = self.data + e["offset"]
        return np.frombuffer(self.mm, np.uint8, e["bytes"], o)

    def verify(self):
        import hashlib
        bad = []
        for n, e in self.storage.items():
            if hashlib.sha256(self.raw(n)).hexdigest() != e["sha256"]:
                bad.append(n)
        return bad

    def bf16(self, name):
        return (self.raw(name).view("<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    def f32(self, name):
        return self.raw(name).view("<f4").astype(np.float64)


def gguf_name(name, layers):
    import re
    m = re.fullmatch(r"(text|mtp)\.layers\.(\d+)\.moe\.experts\.0\.(gate|down)\.weight", name)
    if not m:
        return name
    layer = int(m[2]) + (layers if m[1] == "mtp" else 0)
    return f"blk.{layer}.ffn_{'gate_up' if m[3] == 'gate' else 'down'}_exps.weight"


# ---------------------------------------------------------------- SQ codec

def sq_decode(blocks, bits):
    """blocks: uint8 [n, 4*bits+1] -> int8 [n*32] reconstructed operands."""
    n = blocks.shape[0]
    base_bytes = 4 * bits
    b = np.unpackbits(blocks[:, :base_bytes], axis=1, bitorder="little")
    b = b.reshape(n, 32, bits).astype(np.int32)
    q = (b << np.arange(bits, dtype=np.int32)).sum(axis=2)
    sign = 1 << (bits - 1)
    q = (q ^ sign) - sign
    st = blocks[:, base_bytes].astype(np.int32)
    states = np.stack([(st >> (2 * g)) & 3 for g in range(4)], axis=1)  # [n,4]
    states = np.repeat(states, 8, axis=1)
    v = (q * 2 + (states & 1)) << (states >> 1)
    assert v.min() >= -128 and v.max() <= 127
    return v.astype(np.int8).reshape(-1)


def hadamard(x, block=512):
    """Normalized Sylvester Hadamard on consecutive `block` chunks of the last axis."""
    shape = x.shape
    v = x.reshape(-1, block).copy()
    h = 1
    while h < block:
        v = v.reshape(-1, block // (2 * h), 2, h)
        a, b = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :], v[:, :, 1, :] = a + b, a - b
        h *= 2
    return (v.reshape(shape) / np.sqrt(float(block)))


def hadamard512(x):
    """Normalized Sylvester Hadamard on consecutive 512 blocks of the last axis."""
    return hadamard(x, 512)


def protected_a8(x):
    """Shifter channel_quantize: returns (codes int, scale, outlier cols, values)."""
    k = x.shape[-1]
    thr = 6.0 * np.sqrt(np.sum(x * x) / k)
    for _ in range(32):
        out = np.abs(x) > thr
        peak = np.max(np.abs(x[~out])) if (~out).any() else 0.0
        scale = max(peak / 127.0, 1e-30)
        if out.sum() <= 32:
            break
        thr *= 2.0
    codes = np.where(out, 0, np.clip(np.rint(x / scale), -127, 127))
    cols = np.nonzero(out)[0]
    return codes, scale, cols, x[cols]


# ---------------------------------------------------------------- projections

class Projection:
    def __init__(self, g, rec):
        self.g, self.rec = g, rec
        self.codec = rec["codec"]
        self.n, self.k = rec["shape"]
        self.core = rec["core"]
        self._cache = None
        if self.codec == "bf16":
            return
        self.scale_out = g.bf16(rec["output_scale"])
        nseg = len(rec["input_scale_segments"])
        self.scale_in = g.bf16(rec["input_scale"]).reshape(nseg, self.k)
        self.segments = [(s["begin"], s["end"], s["scale_index"]) for s in rec["input_scale_segments"]]
        self.signs = g.bf16(rec["signs"]) if "signs" in rec else None
        self.hadamard_block = 512
        if "rotation" in rec:
            assert rec["rotation"]["block"] in (128, 256, 512)
            assert rec["rotation"]["order"] == "signs_then_hadamard_then_input_scale"
            self.hadamard_block = rec["rotation"]["block"]
        if self.codec == SHI4P:
            self.corr = rec["corrections"]
        if self.codec in SQ_BITS:
            q = rec["quantization"]
            assert (q["group"], q["append_bits"], q["shift_bits"], q["drop_lsb_bits"],
                    q["saturation"], q["order"]) == (8, 1, 1, 0, "none", "append_then_shift")
        self._cache = None

    def rows(self, r0, r1):
        """Integer operands (or BF16 values) for rows [r0, r1)."""
        if self._cache is not None:
            return self._cache[r0:r1]
        raw = self.g.raw(self.core)
        if self.codec == "bf16":
            w = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
            return w.reshape(self.n, self.k)[r0:r1].astype(np.float64)
        if self.codec.startswith("int8-channel"):
            return raw.view(np.int8).reshape(self.n, self.k)[r0:r1]
        if self.codec == SHI4P:
            codes = raw.reshape(self.n, self.k // 2)[r0:r1].astype(np.int32)
            q = np.stack([codes & 15, codes >> 4], axis=2).reshape(r1 - r0, self.k)
            q = np.where(q >= 8, q - 16, q)
            cb = self.g.raw(self.corr).reshape(self.n, self.k // 16)[r0:r1].astype(np.int32)
            r = np.stack([cb & 15, cb >> 4], axis=2).reshape(r1 - r0, self.k // 8)
            r = np.where(r >= 8, r - 16, r)
            return np.clip(16 * q + np.repeat(r, 8, axis=1), -128, 127).astype(np.int8)
        bits = SQ_BITS[self.codec]
        bpr = self.k // 32 * (4 * bits + 1)
        blocks = raw[r0 * bpr:r1 * bpr].reshape(-1, 4 * bits + 1)
        return sq_decode(blocks, bits).reshape(r1 - r0, self.k)

    def cache(self):
        out = np.empty((self.n, self.k), np.int8)
        for r in range(0, self.n, 8192):
            out[r:r + 8192] = self.rows(r, min(r + 8192, self.n))
        self._cache = out

    def apply(self, x, r0, r1, mode):
        if self.codec == "bf16":
            return self.rows(r0, r1) @ x
        segs = [s for s in self.segments if s[0] < r1 and s[1] > r0]
        out = []
        for b, e, si in segs:
            a, z = max(b, r0), min(e, r1)
            v = x
            if self.signs is not None:
                v = hadamard(v * self.signs, self.hadamard_block)
            v = v * self.scale_in[si]
            P = self.rows(a, z)
            if mode == "float":
                y = P.astype(np.float64) @ v
            else:
                codes, scale, cols, vals = protected_a8(v)
                y = (P.astype(np.int64) @ codes.astype(np.int64)).astype(np.float64) * scale
                if len(cols):
                    y = y + P[:, cols].astype(np.float64) @ vals
            out.append(y * self.scale_out[a:z])
        return np.concatenate(out)


class Weights:
    def __init__(self, g):
        self.g = g
        self.recs = {w["name"]: w for w in g.map["weights"]}
        self.params = g.map["parameters"]
        self.proj = {}

    def projection(self, name):
        if name not in self.proj:
            self.proj[name] = Projection(self.g, self.recs[name])
        return self.proj[name]

    def linear(self, param, x, mode):
        entry = self.params[param]
        if "parts" in entry:
            parts = entry["parts"]
        else:
            p = self.projection(entry["tensor"])
            parts = [{"tensor": entry["tensor"], "range": [0, p.n * p.k]}]
        ys = []
        for part in parts:
            p = self.projection(part["tensor"])
            r0, r1 = part["range"][0] // p.k, part["range"][1] // p.k
            assert part["range"][0] % p.k == 0 and part["range"][1] % p.k == 0
            ys.append(p.apply(x, r0, r1, mode))
        return np.concatenate(ys)

    def vector(self, param):
        name = self.params[param]["tensor"]
        codec = self.recs[name]["codec"]
        return self.g.bf16(name) if codec == "bf16" else self.g.f32(name)


# ---------------------------------------------------------------- model

def rmsnorm(x, w, eps, offset):
    r = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return r * (w + 1.0 if offset else w)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Model:
    # Set from the weights by check_norm_convention(); see README.
    NORM_OFFSET = None

    def __init__(self, path, mode="float"):
        self.g = Gguf(path)
        self.w = Weights(self.g)
        self.mode = mode
        c = self.g.map["model_components"]["text"]["config"]
        self.c = c
        self.eps = c["rms_norm_eps"]
        self.layer_types = c["layer_types"]
        self.hd = c["head_dim"]
        self.nh, self.nkv = c["num_attention_heads"], c["num_key_value_heads"]
        self.rot = int(self.hd * c["rope_parameters"]["partial_rotary_factor"])
        self.theta = c["rope_parameters"]["rope_theta"]
        self.lk, self.lv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.nlk, self.nlv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.topk = c["num_experts_per_tok"]
        if Model.NORM_OFFSET is None:
            Model.NORM_OFFSET = self.check_norm_convention()
        self.reset()

    def check_norm_convention(self):
        w = self.w.vector("text/layers/0/input_norm")
        return bool(abs(np.mean(w)) < 0.5)  # stored as (w - 1): zero-centred

    def reset(self):
        self.trace = None
        self.pos = 0
        self.kv = {}
        self.conv = {}
        self.state = {}

    def lin(self, p, x):
        return self.w.linear(p, x, self.mode)

    def norm(self, p, x, offset=None):
        return rmsnorm(x, self.w.vector(p), self.eps, Model.NORM_OFFSET if offset is None else offset)

    def embed(self, tok):
        p = self.w.projection("text.token_embedding")
        row = p.rows(tok, tok + 1)[0].astype(np.float64)
        return row * p.scale_out[tok] * p.scale_in[0]

    def rope(self, x, pos):
        half = self.rot // 2
        inv = self.theta ** (-np.arange(half, dtype=np.float64) * 2 / self.rot)
        ang = pos * inv
        cos, sin = np.cos(ang), np.sin(ang)
        y = x.copy()
        a, b = x[..., :half], x[..., half:self.rot]
        y[..., :half] = a * cos - b * sin
        y[..., half:self.rot] = b * cos + a * sin
        return y

    def attention(self, i, x):
        L = f"text/layers/{i}/attention/"
        q = self.lin(L + "query", x).reshape(self.nh, self.hd)
        gate = self.lin(L + "gate", x)
        k = self.lin(L + "key", x).reshape(self.nkv, self.hd)
        v = self.lin(L + "value", x).reshape(self.nkv, self.hd)
        q = self.norm(L + "query_norm", q)
        k = self.norm(L + "key_norm", k)
        q, k = self.rope(q, self.pos), self.rope(k, self.pos)
        K, V = self.kv.setdefault(i, ([], []))
        K.append(k)
        V.append(v)
        Ks, Vs = np.stack(K), np.stack(V)  # [t, nkv, hd]
        out = np.empty((self.nh, self.hd))
        grp = self.nh // self.nkv
        for h in range(self.nh):
            s = Ks[:, h // grp, :] @ q[h] / np.sqrt(self.hd)
            p = np.exp(s - s.max())
            p /= p.sum()
            out[h] = p @ Vs[:, h // grp, :]
        out = out.reshape(-1) * sigmoid(gate)
        return self.lin(L + "output", out)

    def gdn(self, i, x):
        L = f"text/layers/{i}/gdn/"
        q = self.lin(L + "query", x)
        k = self.lin(L + "key", x)
        v = self.lin(L + "value", x)
        z = self.lin(L + "z", x)
        a = self.lin(L + "a_projection", x)
        b = self.lin(L + "b_projection", x)
        qkv = np.concatenate([q, k, v])
        w = self.w.vector(L + "convolution").reshape(4, -1)  # [tap, channel]
        hist = self.conv.get(i, np.zeros((3, qkv.size)))
        win = np.concatenate([hist, qkv[None]], axis=0)
        self.conv[i] = win[1:]
        y = silu((win * w).sum(axis=0))
        nq, nk = self.nlk * self.lk, self.nlk * self.lk
        q = y[:nq].reshape(self.nlk, self.lk)
        k = y[nq:nq + nk].reshape(self.nlk, self.lk)
        v = y[nq + nk:].reshape(self.nlv, self.lv)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + self.eps)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + self.eps)
        q = q / np.sqrt(self.lk)
        beta = sigmoid(b)
        g = -np.exp(self.w.vector(L + "a_log")) * softplus(a + self.w.vector(L + "dt_bias"))
        S = self.state.get(i, np.zeros((self.nlv, self.lk, self.lv)))
        out = np.empty((self.nlv, self.lv))
        grp = self.nlv // self.nlk
        for h in range(self.nlv):
            kh, qh = k[h // grp], q[h // grp]
            Sh = S[h] * np.exp(g[h])
            delta = (v[h] - kh @ Sh) * beta[h]
            Sh = Sh + np.outer(kh, delta)
            S[h] = Sh
            out[h] = qh @ Sh
        self.state[i] = S
        out = rmsnorm(out, self.w.vector(L + "norm"), self.eps, False) * silu(z.reshape(self.nlv, self.lv))
        return self.lin(L + "output", out.reshape(-1))

    def moe(self, i, x):
        L = f"text/layers/{i}/moe/"
        logits = self.lin(L + "router", x)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(-p, kind="stable")[: self.topk]
        wts = p[top] / p[top].sum()
        y = np.zeros_like(x)
        for e, wt in zip(top, wts):
            E = f"{L}experts/{e}/"
            h = silu(self.lin(E + "gate", x)) * self.lin(E + "up", x)
            y += wt * self.lin(E + "down", h)
        h = silu(self.lin(L + "shared/gate", x)) * self.lin(L + "shared/up", x)
        s = sigmoid(self.lin(L + "shared_score", x))[0]
        self.last_route = (top, wts)
        return y + s * self.lin(L + "shared/down", h)

    def step(self, tok, upto=None):
        """Feed one token; return logits (or the hidden state after layer `upto`)."""
        x = self.embed(tok)
        for i, t in enumerate(self.layer_types):
            h = self.norm(f"text/layers/{i}/input_norm", x)
            x = x + (self.gdn(i, h) if t == "linear_attention" else self.attention(i, h))
            h = self.norm(f"text/layers/{i}/post_attention_norm", x)
            x = x + self.moe(i, h)
            if self.trace is not None:
                self.trace.append(x.copy())
            if upto == i:
                self.pos += 1
                return x
        self.pos += 1
        h = self.norm("text/final_norm", x)
        self.hidden = h
        head = self.w.projection("text.output_head")
        if head._cache is None:
            head.cache()
        return self.lin("text/output_head", h)


def tokenizer(g):
    from tokenizers import Tokenizer
    return Tokenizer.from_str(bytes(g.raw("resources.text.tokenizer.json")).decode())


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--mode", default="float", choices=("float", "a8"))
    ap.add_argument("--out", help="save per-step logits to this .npz")
    a = ap.parse_args()
    m = Model(a.gguf, a.mode)
    tk = tokenizer(m.g)
    ids = tk.encode(a.prompt).ids
    print("norm offset:", Model.NORM_OFFSET, "prompt ids:", ids, file=sys.stderr)
    saved = []
    t0 = time.time()
    for t in ids[:-1]:
        m.step(t)
    tok = ids[-1]
    gen = []
    for _ in range(a.tokens):
        logits = m.step(tok)
        saved.append(logits.astype(np.float32))
        tok = int(np.argmax(logits))
        gen.append(tok)
        print(repr(tk.decode(gen)), f"{time.time() - t0:.1f}s", file=sys.stderr)
    if a.out:
        np.savez(a.out, ids=np.array(ids), gen=np.array(gen), logits=np.stack(saved))
