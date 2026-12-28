# Performance (Radeon 780M, Ryzen 7 8745HS, RADV, current numbers only)

For driver checks, long contexts and reproducible A/B tests, see the
[Radeon 780M profiling guide](docs/radeon-780m.md).

Same machine, same model. Baseline: llama.cpp Vulkan build (`llama-bench -ngl 99 -fa 1`)
with unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M` (20.6 GiB), `-p 1000,4000,8000` and
decode `-n 128` (`-d 8000` for the long context). shifter-780m: `build/engine --prefill`
(4096-token chunks, 4 layers/submit) and greedy decode, wall time per token.
Measured 2026-12-02 (decode numbers vary by ~3% with desktop load).

| | llama.cpp Q4_K_M | shifter-780m SQ4 | vs. llama.cpp |
|---|---:|---:|---:|
| prefill 1,000 tokens | 435 tok/s | **1,030 tok/s** (`0.97 s`) | **2.37×** |
| prefill 4,000 tokens | 427 tok/s | **1,260 tok/s** (`3.18 s`) | **2.95×** |
| prefill 8,000 tokens | 342 tok/s | **1,218 tok/s** (`6.57 s`) | **3.56×** |
| decode, short context (1-tok) | 24.6 tok/s | **27.4 tok/s** (`36.4 ms`) | **1.11×** |
| decode, 8,000-token context (1-tok) | 20.1 tok/s | **25.8 tok/s** (`38.8 ms`) | **1.28×** |
| decode + MTP (`K=3`, 65K shortlist), coding / 1K | 24.6 tok/s | **49.7 – 54.9 tok/s** | **2.02 – 2.23×** |
| decode + MTP (`K=3`, 65K shortlist), 8K–10K | 20.1 tok/s | **36.4 – 47.1 tok/s** | **1.81 – 2.34×** |

## MTP Speculative Decoding (lossless, 2026-12-02)

Uses the checkpoint's built-in `mtp.layers.0` (`blk.40`, `845 MiB` INT8 + `1`
extra KV layer) and frequency-ranked `mtp_proposal.token_ids` shortlist
(`--spec-k 3 --mtp-vocab 65536`, default in `serve.py`). Exact greedy matching
at `temperature = 0` and exact lossless Leviathan rejection sampling at
`temperature > 0`:

- **Short-context coding (`serve.py`, `temp=0.6`, streaming):** **51.7 tok/s** (`3.46 tok/rnd`, 83.1% accept) on fresh code generation, **54.9 tok/s** (`3.83 tok/rnd`, 95.7% accept) on code edits.
- **1K technical markdown (`ids1000.txt`, greedy):** **49.7 tok/s** (`3.32 tok/rnd`, 81.5% accept) vs `27.3 tok/s` baseline (**1.82×**).
- **10K OpenCode sessions (`opencode run`, `pinned@9984` / `live@10249`):** **35.5 – 47.1 tok/s** (`2.79–3.67 tok/rnd`) vs `~25 tok/s` baseline (**1.42–1.88×**).
- **8K high-entropy prose (`ids8000.txt`, greedy):** **36.4 tok/s** at `K=3, 65K` (up from `29.9–33.3 tok/s` pre-pass; up to `38.1 tok/s` with `K=4` adaptive) vs `25.8 tok/s` baseline (**1.41–1.48×**), and **48.8–51.0 tok/s** on short/medium prompts (`ids1000[:64]` / Paris `gen 256` with `K=4` adaptive).
- **Prefill overhead:** **~3%** (`7.06 s` / `1,134 tok/s` with `--spec-k 3 --timing` vs `6.85 s` / `1,168 tok/s` clean at 8K — prefill only runs MTP input projection + attention QKV + RoPE, skipping MTP attention core and MoE).
- **Small-batch verification (`T=4` @ 8K):** **58.9 ms** GPU / **60.5 ms** wall (down from `63.2 ms` GPU / `65.4 ms` wall: `gdn.in` 10.3 ms, `moe.gateup` 14.7 ms, `moe.down` 9.9 ms, `head` 5.2 ms, **`attn.core` 3.91 ms** down from `7.55 ms` via two-phase barrier-free FP16 WMMA `attn_dec_b.comp`). Zero-copy `state_`/`specState_` swap on full accept (`0 ms`); parallel 30-layer zero-spill FP32 GDN replay rollback on partial accept (**`~2.9–3.2 ms`**, down from `3.9 ms`, cutting 60 serial barriers to 2).
- **Adaptive confidence early-exit:** Lossless cumulative top-1 draft softmax threshold (`{stop_next=0.40, drop_d=0.15, drop_0=0.25}`, configurable via `ENGINE_SPEC_CONF`, `0` disables) skips doomed drafts on uncertain tokens while keeping full `K` on high-confidence spans (+6–18% end-to-end).
- **MTP draft latency:** `1.81 ms` (`32K` shortlist), `2.59 ms` (`65K`), `4.04 ms` (`131K`), `6.10 ms` (full `248K` vocab).
- **Memory & cache persistence:** **21.91 GiB** resident at startup for `131072` virtual context (`22.18 GiB` at `262144` virtual context!) via Vulkan sparse virtual paged KV (`VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT`, committing `22 MiB` physical slabs per 1,024 tokens on demand vs `2.75 GiB` eager). Disk-persisted pinned system-prompt KV snapshots (`~278 MiB` at 10K, including MTP KV and `lastHidden`) save in `0.15 s` and reload at server startup in `0.04 s`.

Decode is memory-bandwidth bound (~85–88% of DDR5-5600 practical ceiling):
~2.68 GB of weights and state per token at 8K context (INT8 attention/GDN/
shared expert, SQ4/5/6 routed experts and head, GDN state RMW, FP16 KV) at
70–80 GB/s on the major kernels. Steady-state 8K decode is ~39.0 ms/tok
(clean tokens down to 38.7 ms); short-context decode is ~36.4 ms/tok.

Prefill at 8,000 tokens (`6.85 s` / `1,168 tok/s` clean wall; `7.06 s` wall / `7.02 s` GPU time with `--spec-k 3 --timing`):
`gdn.in` 1.47 s, `moe.gateup` 1.27 s, `moe.down` 0.90 s, `attn.core` 0.78 s,
`gdn.out` 0.50 s, `gdn.rec` 0.44 s, `attn.in` 0.40 s, `combine_moe` 0.25 s,
`moe.quant1` 0.22 s, `router.gemm` 0.21 s, `attn.out` 0.16 s, `norm` 0.12 s,
`moe.quant2` 0.11 s, `gdn.conv` 0.11 s, `mtp.kv` 0.06 s, `router` 0.02 s.
Kernel microbenchmarks (`build/bench_*`, exact-reference checked):
- Dense INT8 GEMM (`gemm_i8.comp`, `128×128`, `SW=2`): **6.57 TOPS** (`gdn.in`), **5.62 TOPS** (`attn.in`) vs 15.4 TOPS peak.
- SQ4 expert GEMMs (`bench_moe_vk`, T=1024): **4.04 / 2.53 TOPS** (gate/up / down); `gemm_sq128.comp` (`128×128`) used for `Tn >= 1536`, `gemm.comp` (`128×64`) for smaller chunks, both with coalesced 32-bit `packHalf2x16` FP16 stores.
- Prefill Flash Attention (`attn_fa.comp`, transposed `BN=64` register-softmax, 8K): **70.1–75.4 ms/layer (7.29–7.84 TFLOPS useful)**, rel err `3.98e-4`.
- Decode attention (`attn_dec.comp`, coalesced 32-lane `H8` K loads + `V_FMA_MIX_F32`): **~400–416 µs/layer at 8K**, rel err `≤ 7.65e-7`.

Key RDNA3 (gfx1103) optimizations landed on 2026-12-02:
- **Dense & MoE WMMA GEMMs & outlier pipeline:** 256-thread `128×128` conflict-free 72-byte LDS (`ds_load_b64`) INT8 (`gemm_i8.comp`, `SW=2`) and SQ4/5/6 (`gemm_sq128.comp`, `gemm.comp`) tiles with branchless global prefetch (`min(k0+KS, K-KS)` avoiding ACO PHI `vmcnt(0)` stalls), merged `j=0,1` epilogues with 16-lane coalesced outlier preloading + 4-way MLP (`subgroupShuffle` eliminating serial `vmcnt(0)` pointer-chase stalls, cutting dense projections by `~790 ms` at 8K), row-local 32×32 transposed `outlier_gather.comp` (`155 ms` -> coalesced cache-line reads), coalesced `packHalf2x16` FP16 outputs, wave-uniform `mt=1..4` partial-tile WMMA specialization, coalesced 64B A8 and 2× coalesced SQ weight loads, compacted 1D MoE tile lists (`group.comp` + `vkCmdDispatchIndirect`), biased full-rate SWAR SQ4/5/6 decoding, `chunk=4096` / `layersPerSubmit=4`, and fully overlapped 2-segment `moe.shared.gate` prep & GEMMs (eliminating 5 barriers/layer and saving `~165 ms` on `moe.gateup`).
- **FP16 prefill intermediates:** End-to-end FP16 activation/output handoffs across `xrot` (`h512_rot.comp` -> `moe.quant1`), GDN `big`/`z`/`conv`/`gated` (`gemm_i8.comp` -> `gdn_conv_b.comp` -> `gdn_rec_b.comp` -> `gdn.out`), `attn_o` (`attn_fa.comp` -> `attn.out`), `tmp` (`combine_norm.comp`), and MoE `gu`/`gus`/`yd`/`ys` (`combine_moe_norm.comp`), keeping residual `x`, conv `ring`, and GDN state `S` in exact FP32.
- **Warp-resident H512 quantization & fusions:** Barrier-free wave32 H512 (`quant.comp` via DPP / `V_PERMLANEX16_B32`), shared pre-rotation (`h512_rot.comp`), fused SwiGLU+quant (`SWIGLU=1`), fused residual combine + RMSNorm (`combine_norm.comp`, `combine_moe_norm.comp`), and FP16 WMMA `gemm_bf16.comp` / vectorized `gemv_bf16.comp`.
- **GDN linear attention:** Chunkwise `B=32` parallel FP16 WMMA recurrence (`gdn_rec_b.comp`: 16 waves, 0 spills, VGPR-resident FP32 state, exact FP32 forward substitution in `Sh` preserving LDS-resident `K` with zero global reload, fused RMSNorm+SiLU), barrier-free `F4`/`V2U` parallel `gdn_conv_b.comp` / `gdn_conv.comp`, and zero-spill fused decode/verify `gdn_rec.comp` / `gdn_rec_s.comp` (pre-offset state pointers cutting VGPRs from `136–142` with spills down to `80–82` with `0 B` scratch).
- **Transposed Flash & decode/verify attention:** Zero-spill 8-wave transposed `BN=64` Flash Attention (`attn_fa.comp`, computing `S^T = K @ Q^T` and `O^T = V^T @ P^T` with shared `KV` LDS, zero manual `V` transpose, 100% in-register online softmax & `O *= alpha` rescale skip, branchless interior fast path, `7.29–7.84 TFLOPS` useful), coalesced 128-bit `H8` `attn_dec.comp`, and two-phase barrier-free wave-split FP16 WMMA `attn_dec_b.comp` (`1,332` insts vs `6,250` scalar, `0` spills, `<= 32 KB` LDS / `8–12` waves/SIMD across `BT=2..5`, `3–4×` faster `1K–16K` at up to `47.8–57.2 GB/s`).
- **Parallel speculative rollback & lossless early-exit:** `verify_commit` fans all 30 independent GDN rollback layers across disjoint `R("conv")` slots (60 serial barriers -> 2, `3.9 -> 2.9–3.2 ms`), paired with lossless cumulative-confidence adaptive MTP drafting in both CLI (`main.cpp`) and server (`serve.cpp`).
- **Column-permutation SwiGLU epilogue fusion (2026-12-26):** Interleaving routed `moe.experts.0.gate` rows in 16-row blocks via an in-place GPU compute shader (`permute_gu.comp`, zero scratch VRAM, `~0.34 s` on Qwen4 `SHI4`, `ENGINE_NO_FUSE_SWIGLU=1` disables) lets prefill `gemm_sq128.comp` / `gemm.comp` compute `silu(gate) * up` in registers and halve `gu` writes + `moe.quant2` reads (`quant_h_512` instead of `quant_swiglu_h_512`), cutting `moe.quant2` by **`-28.2%`** (`55.1 → 39.5 ms` @ 4K on Qwen3.6 `SQ4`, `56.1 → 40.7 ms` on Qwen4 `SHI4`) and `moe.gateup` by `-2.2%` on `SQ4` (`4K`: `1,206–1,216 → 1,216–1,234 tok/s`, `8K`: `1,168 → 1,197 tok/s`), with decode/verify handled via `quant_swiglu_p_512`.
- **Vulkan runtime polish:** On-demand sparse virtual paged KV cache (`VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT`, saving `~2.75 GiB` at 128K and unlocking 256K virtual context), persistent disk `VkPipelineCache` (`~/.cache/shifter-780m/pipeline.cache`), and optional `VK_KHR_pipeline_executable_properties` VGPR/LDS/spill/ISA diagnostics (`SHIFTER_DUMP_STATS=1`, `SHIFTER_DUMP_ISA=<name>`).

Accuracy gates (all current):
- Greedy `"The capital of France is"` continues `" Paris, a city renowned for its rich"` (exact float64 oracle match, bit-identical with `--spec-k 3`).
- Decode vs. batched prefill (`--check-decode`, with `--mtp`, sparse KV @ 128K): `KL(prefill||decode) = 7.56e-5` at 1K (`argmax 328 == 328`), `1.67e-5` at 8K (`argmax 8049 == 8049`).
- Small-batch speculative verification & GDN rollback (`--check-verify`, `T=2..5` @ 8K, sparse KV @ 128K): `maxKL <= 8.57e-5`, `nextKL <= 2.73e-5`, 100% `argmax` match across all `T=2..5` and post-rollback steps; serial Paris (`gen 32`) bit-exact across `K=0, 3, 4`.
- Microbenchmarks: `bench_gemm_vk` exact, `bench_moe_vk` exact, `bench_fa` rel err `3.98e-4`, `bench_attn` rel err `≤ 7.65e-7`.
- WikiText-2 perplexity (ctx 512, 80 chunks, measured before the final prefill speedups): SQ4 `6.4827`.

## SHI4 checkpoints (2026-12-02)

WikiText-2 perplexity (ctx 512, 80 chunks; baseline measurements from `INT4.md`):
official SQ4 `6.4812` (`6.4827` post-attention rewrite), llama.cpp Q4_K_M `6.4725`,
SHI4 experts (A8) `6.4849` (`6.4778` post-attention), SHI4 experts with A4 `6.5398`,
SHI4 everything (A8) `6.6586` (`6.6605`), SHI4 everything with A4 `6.8894`.
Decode after a 1500-token prompt (pre-fusion baseline): SQ4 `24.7 tok/s`,
SHI4 `26.2`, SHI4 experts `23.9`. Details, native INT4 kernel numbers and the
MoE projection in `INT4.md`.
