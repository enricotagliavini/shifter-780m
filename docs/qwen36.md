# Qwen3.6-35B-A3B (`qwen35`) Technical Details

Model-specific performance comparisons, MTP speculative decoding breakdown, checkpoint format rules, and tooling for **Qwen3.6-35B-A3B** on **AMD Radeon 780M (`gfx1103`, Zen 4 / Mesa RADV)**.

- **SQ4 GGUF Checkpoint:** [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) (`Qwen3.6-35B-A3B-SQ4.gguf`)
- **Upstream Model:** [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- **Full Benchmark & Accuracy Gates:** [`../PERFORMANCE.md`](../PERFORMANCE.md)
- **Quick Start & API Docs:** [`../README.md`](../README.md) · [`../SERVING.md`](../SERVING.md) · [`../ARCHITECTURE.md`](../ARCHITECTURE.md) · [`../INT4.md`](../INT4.md)

---

## Architecture summary

- **Layers:** `40`-layer hybrid GDN linear-attention + GQA MoE (`~21.77 GiB` Vulkan resident @ 65K MTP shortlist, `204,800` default virtual sparse paged KV capacity).
- **Format:** `sq4-g8-a1s1` (`4.25 bpw`) routed gate+up experts, `sq5-g8-a1s1` (`5.25 bpw`) routed down experts, `sq6-g8-a1s1` output head (all behind signed `H512` Hadamard rotation), `int8-channel` attention/GDN/shared-expert/embedding weights with BF16 scales, BF16 router and GDN `a`/`b` projections.
- **Built-in drafter:** `mtp.layers.0` (`blk.40`, `--spec-k 3 --mtp-vocab 65536` default in `serve.py`).
- **Thinking control:** Binary `enable_thinking` (`true`/`false`) or OpenAI `reasoning_effort`.

---

## Measured performance vs. `llama.cpp` Vulkan

Same machine (**AMD Radeon 780M, Ryzen 7 8745HS, DDR5-5600, RADV**) vs. `llama.cpp` Vulkan (`llama-bench -ngl 99 -fa 1`, unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M`, 20.6 GiB). Full breakdown and accuracy gates in [`../PERFORMANCE.md`](../PERFORMANCE.md):

| Workload | `llama.cpp` Vulkan (Q4_K_M) | `shifter-780m` Vulkan (SQ4) | Speedup |
|---|---:|---:|---:|
| **Prefill, 1,000 tokens** | 435 tok/s | **1,030 tok/s** (`0.97 s`) | **2.37×** |
| **Prefill, 4,000 tokens** | 427 tok/s | **1,260 tok/s** (`3.18 s`) | **2.95×** |
| **Prefill, 8,000 tokens** | 342 tok/s | **1,218 tok/s** (`6.57 s`) | **3.56×** |
| **Decode, short context (1-tok)** | 24.6 tok/s | **27.4 tok/s** (`36.4 ms`) | **1.11×** |
| **Decode, 8,000-token context (1-tok)** | 20.1 tok/s | **25.8 tok/s** (`38.8 ms`) | **1.28×** |
| **Decode + lossless MTP (`K=3`), coding / 1K** | 24.6 tok/s | **49.7 – 54.9 tok/s** | **2.02 – 2.23×** |
| **Decode + lossless MTP (`K=3`), `pos=4000` (`ids4000`)** | — | **43.3 tok/s** (`2.80 tok/rnd`, 72.2% accept) | — |
| **Decode + lossless MTP (`K=3`), 8K – 10K** | 20.1 tok/s | **36.4 – 47.1 tok/s** | **1.81 – 2.34×** |

---

## MTP drafter & verification breakdown

- **MTP drafter:** With contiguous packed shortlist weights (`mtpHeadCore_`/`mtpHeadScale_`), GPU 2-pass `argmax + softmax` (`8` B readback), and LDS-staged Q in `attn_dec.comp` (`VGPRs: 128 → 80`, `12` waves/SIMD), 1 draft token takes **`2.31 ms` GPU / `2.74 ms` wall** at `pos=4000` (`vocab=65536`, `mtp.head = 1.295 ms` @ `~81 GB/s`, `mtp.attn_core = 0.140 ms`, `mtp.argmax = 0.013 ms`), **`1.62 ms` GPU / `1.91 ms` wall** at `pos=32` (`vocab=32768`), and `5.98 ms` GPU / `6.38 ms` wall on full `248,320` vocab.
- **Verification:** Small-batch `T=2..5` verify with barrier-free FP16 WMMA attention (`attn_dec_b.comp`) runs in `48.0 – 61.8 ms` (`maxKL <= 3.15e-3`, 100% `argmax` match) with parallel 30-layer GDN rollback (`2.6 – 3.1 ms`).

---

## Checkpoint format details (`qwen35-mapped-sq` / `protected-a8`)

- Profile `qwen35-mapped-sq`, execution profile `protected-a8`. The embedded JSON `shifter.model_map` lists every weight's codec, logical slices (`parameters`), input-scale segments and rotation.
- **Authoritative GGUF tensor table:** The map's `storage` offsets are not the file's; the GGUF tensor table is authoritative, the 82 expert stacks are renamed `blk.N.ffn_{gate_up,down}_exps.weight` (MTP layer = `blk.40`), and all 1138 tensors match their stored SHA-256 under that mapping.
- **SQ block encoding:** 32 weights = `4*bits` bytes of signed codes (LSB-first bitstream) + one byte of four 2-bit group states. Operand = `(2q + (s&1)) << (s>>1)`, always within INT8. Weight = `scale_out[row] * P[row,k] * scale_in[seg][k]` in the `H512`-rotated basis.
- **Protected-A8 activations (`channel_quant.cuh`):** Per vector, threshold `6*RMS`; values above it (at most 32, doubling the threshold until so) remain FP32 and are added cleanly; the rest quantize to INT8 with scale `peak/127`.
- **Norms, GDN, conv:** Layer, q/k, and final RMSNorm weights are zero-centred (`w + 1`); the GDN gated norm is plain. GDN value head `h` uses key head `h // 2`. Conv taps are `[tap][channel]` (tap 3 = current token).

---

## Bounding long prompt attention on the 780M

For Qwen3.6 with 16 query heads and two KV heads, one unsplit prefill
dispatch can take much longer as the prefix grows. Try the following
settings separately, keeping the model, prompt, `--chunk`, capacity
and layers per submission fixed.

| `QWEN36_FA_SLICE` | Behavior |
|---|---|
| unset | Keep the original dispatch |
| `1` | Limit the query rows per submission using a budget of 2²⁷ query-key pairs per head |
| `aligned` | Apply the same limit and consider 96-row boundaries at 131072 positions and above |

Both options keep the full KV history, the original projection batch and
the existing attention shader. Only the unsplit FP16 output path is sliced.
The alternative split-K path and short split-and-merge calls are unchanged.
The budget is a scheduling heuristic. It cannot guarantee a particular GPU
duration or raise the device's maximum buffer size.

The shader handles 16 queries per workgroup for each KV head. With two KV
heads, 96 rows give 12 workgroups. The aligned option rounds down only if
the estimated number of workgroup rounds falls, the final submission does
not grow and at most two additional submissions are needed. More submissions
cost CPU time. Compare elapsed prefill time on a long prefix before adopting
this setting.

Run `make test-fa-slice` for the CPU geometry checks. On a suitable Vulkan
device, `make test-fa-slice-gpu` also compares split and single dispatches
on small inputs, including partial groups and nonzero prefix lengths.

## Direct CLI and tools

```sh
build/engine --model models/Qwen3.6-35B-A3B-SQ4.gguf --ids 760,6511,314,9338,369 --gen 32
```

Oracle & inspection tooling: `tools/sqref.py` (float64 + `--mode a8` reference: `"The capital of France is"` → `" Paris, a city renowned for"` greedy) and `tools/gguf_dump.py`.
