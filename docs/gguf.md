# llama.cpp GGUF quants (Qwen4-35B-A3B)

`build/engine` and `serve.py` also load **standard llama.cpp GGUF quants** of Qwen4-35B-A3B, such as Unsloth's
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), without converting the weights.
Pass the first shard as `--model`. A GGUF is recognised by its `general.architecture` (`qwen4exp`) and its tensor
types, so the SHI4 checkpoint path does not change.

## What is read from the GGUF

| Part | How it runs |
|---|---|
| Routed experts (`ffn_{gate,up,down}_exps`) | Stay in their ggml quantization on the GPU: `gemv_iq` (decode), `gemm_iq` (MTP verify, int8 `dotPacked4x8` on Q8 activations from `quant_q8b`), `gemm_iqh` (prefill, FP16 WMMA) |
| Output head (`output.weight`) and MTP shortlist | ggml quantization, the same three kernels |
| MTP / nextn block (`blk.40.*`) | Experts as above; its dense weights as INT8 |
| Attention, GDN, router, shared expert | Dequantized to INT8 at load (SQ4/SQ5 decode copies with `ENGINE_DENSE_SQ=4|5`) |
| Token embedding | Kept in its quantization, dequantized per token on the fly |
| Engram (PLE n-gram table) | `--engram` can be the second Unsloth shard (`IQ4_NL`) instead of the separate Q8_0 file |

## Supported tensor types

`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
`IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `MXFP4` for the expert/head kernels, plus `F16`, `BF16`, `F32` for dense tensors.
One GLSL decoder (`src/shaders/ggml_dec.glsl`, tables in `iq_tables.glsl`) serves all three kernels.

They are checked bit-exact against ggml's reference dequantization:

```sh
make build/test_ggml_kernels build/test_gemv_iq
./build/test_ggml_kernels                       # every type, gemv_iq / gemm_iq / gemm_iqh vs the CPU reference
./build/test_gemv_iq models/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf [tensor ...]   # real expert tensors from a GGUF
./build/test_ggml_kernels --dump /tmp/ggml && python3 tools/check_ggml_ref.py /tmp/ggml   # CPU reference vs gguf-py
```

## Known gaps

- **RDNA2 (680M) is untested** with GGUF weights; the kernels use the same Wave32 paths, but nobody has run them there.
- **Only Qwen4-35B-A3B** GGUFs are wired up (the `qwen4exp` loader).

## Running it

```sh
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ2_S/*" "mmproj-F16.gguf" --local-dir models/qwen4-gguf
export ENGINE_KV_Q8=1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json   # RADV: +18-26% prefill vs AMDVLK here
.venv/bin/python serve.py \
  --model  models/qwen4-gguf/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  --engram models/qwen4-gguf/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf \
  --mmproj models/qwen4-gguf/mmproj-F16.gguf \
  --capacity 131072 --spec-k 1 --mtp-vocab 32768 \
  --session-slots 2 --session-max-tokens 65536 --kv-budget 131072
```

For Q4 KV cache instead of Q8, use `ENGINE_KV_Q4=1` and leave `ENGINE_KV_Q8` unset. If both are set, Q8 takes precedence with a warning; see [`qwen4.md`](qwen4.md) for the row layouts and memory figures.

On a 24 GB machine `--kv-budget` keeps the live conversation plus parked conversations and pinned prefixes within
what fits next to the weights (see `SERVING.md`).

**`ENGINE_DENSE_SQ` on GGUF:** the GGUF loader applies it to the INT8-dequantized dense projections, so unlike SHI4
it is not a no-op here. With Unsloth `UD-IQ2_S` and `ENGINE_DENSE_SQ=4` the #42 tool-call request kept its call in
120/120 replies (t=0.2 and 0.6, English and Italian prompts), but the effect depends on the weights: check it on
your quant, as for EXL3.

## Results (Radeon 780M, 24 GB LPDDR5X-6400, Mesa RADV)

Unsloth `UD-IQ2_S` (`Qwen4-35B-A3B-UD-IQ2_S-0000{1,2}-of-00002.gguf`, same files for every engine), `ENGINE_DENSE_SQ=4
ENGINE_KV_Q8=1`, `--spec-k 1 --mtp-vocab 32768`, Ryzen 7 H 255, Dec 2026:

| | shifter (GGUF) | llama.cpp b13171 ROCm | llama.cpp Vulkan (master, Dec 17) |
|---|---:|---:|---:|
| Perplexity (Italian text, 20 × 512) | 13.99 | — | — |
| Perplexity (Italian, decode path, vs llama-perplexity) | 13.86 | 13.86 | — |
| Prefill 2.5K / 9.7K / 19K / 38K tokens (tok/s) | **610 / 667 / 664 / 638** | 282 / 288 / 283 / 256 | 198 / 224 / 212 / 191 |
| Decode, Italian answers of 116 / 318 / 594 tokens (tok/s, MTP) | **22.3 / 21.6 / 19.4** (75% accepted) | 19–23 | 16–18 |
| Tool-call suite (12 cases) | 12/12 | 12/12 | 10/12 |
| Resident memory, 128K context | 16.6 GiB | — | — |
| Server start (warm page cache) | 33 s | 33 s | 178 s |

Unsloth `UD-IQ1_M` (16 expert tensors in `IQ1_M`, the rest `IQ2_XXS`/`IQ2_XS`/`IQ2_S`) on the same machine and flags:
13.7 GiB resident, perplexity 15.97 (20 × 512, against 13.99 for `UD-IQ2_S`), prefill 625–680 tok/s, decode
22.8 / 22.1 / 20.4 tok/s (77% accepted), tool-call suite 12/12.

On a Radeon 780M with 32 GB DDR5-5600 (Swift GSQ-RCO `IQ3_XXS`, `blk.1` `IQ1_M` tensors rewritten to `Q8_0`) the
same path measured 806 / 932 / 894 tok/s prefill at 2.7K / 21.6K / 43.2K and 35–40 tok/s MTP decode, against
~400 / ~315 / ~300 and 24–27 tok/s for llama.cpp Vulkan on the same GGUF (#8).

The gap to the ~1,000 tok/s prefill of the SHI4/EXL3 checkpoints on faster machines is memory bandwidth (about
50 GB/s on this LPDDR5X box), not the GGUF kernels.
