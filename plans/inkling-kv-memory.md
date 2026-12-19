# Inkling-2-Mini KV memory — investigation & implementation plan

Branch: `fix_inkling_memory` · Status: **investigation complete, plan ready**

This document records (1) the full investigation into why Inkling-2-Mini consumes far more
context memory than Qwen4-35B-A3B on this engine, and (2) the implementation plan for the fix.

- **Option 3 — SWA-aware windowed KV allocation** is the **primary solution** (§3). It is the
  real fix: it removes the bulk of the waste at the source.
- **Option 2 — Q8 KV for Inkling** is **optional** and should be done **only after Option 3**
  (§4). It is a ~2× refinement on top of Option 3, not a substitute.

---

## 1. Symptom

| Model | Baseline (weights+state) | KV per token | Context that fits in 32 GB |
|---|---|---|---|
| Qwen4-35B-A3B | ~17 GiB | **~23.1 KiB** | **~120k tokens** (≈26–27 GB total) |
| Inkling-2-Mini | smaller than Qwen4 | **~204 KiB** | **~40k tokens** |

Inkling is the *smaller* model, yet its KV cost per token is **~8.8×** Qwen4's, so it hits the
32 GB unified-memory wall at a fraction of the context.

---

## 2. Root cause (verified)

### 2.1 Geometry

**Qwen4-35B-A3B** — 40 layers = 30 GDN (linear attention, O(1) recurrent state, **no per-token
KV**) + 10 full-attention (QSA) layers. `kvHeads=2`, `headDim=256`. KV is F16 or Q8
(`ENGINE_KV_Q8`, Qwen4-only). → **~23.1 KiB/token** total.

**Inkling-2-Mini** — a *looped* MoE: 24 physical layers, `loop_config {core_start:6,
core_end:18, num_passes:3}`. The engine materialises **`inkSlots_ = 48` virtual KV slots**
(24 + (3−1)×(18−6) = 24 + 24), each with its **own** KV cache:

```
src/inkling.cpp:74   inkSlots_ = c.layers + (c.loopPasses > 1 ? (c.loopPasses - 1) * (c.loopEnd - c.loopStart) : 0u);
src/inkling.cpp:75   kvElemBytes_ = c.headDim * 2u;   // 256 B per KV head per position (F16)
```

`kvHeads=8`, `headDim=128`, **F16-only** (no Q8 path yet). Per slot per position:
`2 (K+V) × 8 heads × 256 B = 4096 B = 4 KiB`.

### 2.2 Per-token arithmetic

```
Inkling main KV / token = 48 slots × 4096 B            = 196,608 B = 192 KiB
DSpark drafter   / token = 3 layers × 2 × 8 × 256 B     =  12,288 B =  12 KiB
                                                    total ≈ 204 KiB/token
Qwen4            / token                                 ≈  23.1 KiB/token
ratio Inkling/Qwen4 ≈ 8.8×
```

Three compounding factors:
1. **48 loop-slot KV caches** vs Qwen4's 10 attention layers (every loop pass re-stores KV).
2. **8×128 KV rows** vs Qwen4's 2×256 — more, smaller rows, and F16-only (no Q8).
3. **DSpark drafter on by default** (`scripts/serve-inkling.sh` passes `--spec-k 7`), adding its
   own sparse KV at the same capacity (+12 KiB/token, +~406 MiB at 40k).

### 2.3 The ~40k wall is system RAM, not a software cap

At 40k tokens: main KV ≈ 192 KiB × 40,000 ≈ **7.3 GiB**, DSpark ≈ **0.46 GiB**, plus the
~17 GiB baseline (weights, GDN/conv state, pinned prefix-cache snapshots) ≈ **25 GiB**, plus OS
→ the 32 GB APU budget is exhausted. The engine's default `capacity` is 204,800 (200k), so the
limit is physical memory, not a configured ceiling.

### 2.4 The waste Option 3 removes: SWA layers store the full history they never read

Inkling's upstream config marks **20 of 24 layers as sliding-window attention**
(`local_layer_ids = [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22]`, `sliding_window_size
= 1024`). `tools/pack_inkling_shi4.py:149` converts this to `sliding_window_pattern`, parsed into
`Checkpoint::isSwa` (`src/checkpoint.cpp:192-212`, `src/checkpoint.hpp:68`).

Mapping phys layers → the 48 loop slots:

| Pass | Slots | Phys layers | Global (full-attn) | SWA (windowed) |
|---|---|---|---|---|
| 1 | 0–23 | 0–23 | 5, 11, 17, 23 | 20 |
| 2 | 24–35 | 6–17 | 11, 17 | 10 |
| 3 | 36–47 | 6–17 | 11, 17 | 10 |
| **total** | **48** | | **8 global** | **40 SWA** |

**The read path is already windowed** — attention only reads the last `swaWindow=1024` positions
(`src/inkling.cpp:878` `pStartMin = (isSwa && pos0+1 > swaWindow) ? pos0+1-swaWindow : 0`, and
`extent = isSwa ? swaWindow : relExtent` at `:875`). **But the write path stores absolute
positions across the full capacity for every slot** (`src/inkling.cpp:835-855`: `kc/vc` are
offset by `slot × 2 × kvLayerBytes` where `kvLayerBytes = kvHeads × capacity × kvElemBytes_`, and
the `SconvPush` dispatches write at `pos0` with `capacity`). So the 40 SWA slots each reserve
`capacity` positions of KV that attention will never read beyond 1024.

That is the waste: **40 of 48 slots pay for 204,800 positions but only ever use 1024.**

### 2.5 Secondary cost: prefix-cache snapshots

The four-tier prefix cache keeps GPU snapshots (`Snapshot` struct, `src/model.hpp:312-327`;
`Model::snapshot` `src/model.cpp:1061-1110`). Each pinned snapshot holds a **full KV copy**. With
`PIN_MAX_TOKENS=32768` and `PIN_SLOTS=2` (`serve.py`), a pinned Inkling snapshot is ~6 GiB vs
~640 MiB for Qwen4 — the same per-token factor amplified. Option 3 shrinks these proportionally.

---

## 3. Option 3 (PRIMARY): SWA-aware windowed KV allocation

> **This is the real solution.** Bound the 40 SWA slots to a 1024-position ring; keep the 8
> global slots at full capacity. Removes ~83% of Inkling's KV at long context.

### 3.1 Goal & expected memory

| | Today (all 48 slots @ capacity) | After Option 3 |
|---|---|---|
| SWA slots (40) | 40 × 4 KiB × 204,800 ≈ **31.3 GiB** | 40 × 4 KiB × 1024 = **160 MiB** (fixed) |
| Global slots (8) | 8 × 4 KiB × 204,800 ≈ 6.25 GiB | 8 × 4 KiB × capacity (unchanged) |
| **Main KV @ 200k** | **≈ 37.5 GiB** | **≈ 6.4 GiB** (~5.9× less) |
| **Marginal / token** | **192 KiB** | **32 KiB** (global slots only; 6× less) |
| Main KV @ 120k | ≈ 22 GiB | ≈ **3.8 GiB** |

DSpark (+12 KiB/token) is unaffected by Option 3 and can be dropped separately (Option 1, §5) or
quantised (Option 2, §4). With DSpark on, total marginal ≈ 44 KiB/token.

### 3.2 Design

Give each KV slot a **per-slot position space**:

- **SWA slot** → a **ring buffer** of `swaWindow` (1024) positions. Absolute position `p` maps to
  ring index `p & (swaWindow-1)` (1024 is a power of two → cheap mask).
- **Global slot** → contiguous `capacity` positions, exactly as today.

Addressing becomes slot-aware:

```
kvAddr(slot, plane, head, pos):
  if isSwa(slot):  base + (plane*heads + head) * swaWindow * rowBytes + (pos & (swaWindow-1)) * rowBytes
  else:            base + (plane*heads + head) * capacity  * rowBytes + pos * rowBytes
```

**Why a ring (not a contiguous cap):** attention already reads exactly the last `swaWindow`
positions, so a 1024-ring holds precisely the live window with **zero data movement**. The
alternative — a contiguous buffer that block-copies the window forward on overflow — keeps reads
contiguous but adds a periodic `swaWindow × rowBytes` memmove and extra base-offset bookkeeping.
The ring is preferred (no copy, clean memory bound); the block-copy variant is an acceptable
fallback if ring-wrap in the FlashAttention kernel proves troublesome. See §3.6.

### 3.3 Implementation surface

**C++ — allocation & layout (`src/inkling.cpp`)**
- `:253-268` — split the single `kvTotalBytes` allocation into the SWA ring region and the global
  region. The current layout is `inkSlots_ × 2 × kvHeads` uniform sparse slices of `capacity`
  positions each (`kv_slice_count()` = 768, `src/model.cpp:836-844`), committed **in lockstep**
  (`bind_sparse_slices` commits the same `[kvCommitted_, target)` range for every slice,
  `src/model.cpp:518`). Lockstep commit cannot handle mixed slice sizes, so **group the slices**:
  either (a) two buffers — `kv_` for the 8 global slots (existing paged path, fewer slices) plus a
  new dense `kvSwa_` ring for the 40 SWA slots, or (b) one buffer with SWA slices laid out
  contiguously before global slices so each group commits independently. **Recommend (a)** — it
  keeps the existing paged/GTT-fallback path untouched for global slots and makes the SWA ring a
  simple fixed-size dense allocation.
- Maintain a `slot → (buffer, baseOffset, isSwa, ringMask)` table built once at init from
  `c.isSwa[]` and the slot→phys mapping.

**C++ — write path (`src/inkling.cpp:835-855`)**
- `kc/vc` computation must route through the per-slot table instead of `slot × 2 × kvLayerBytes`.
- `SconvPush` gains the ring parameters (ring size / mask, or a pre-resolved base) so the write
  shader lands on the ring index.

**C++ — read path (`src/inkling.cpp:875-927`)**
- The three attention dispatches (`inkling_attn_b`, `inkling_attn_fa`+merge, fallback
  `inkling_attn`+merge) already clamp to the window via `pStartMin`/`extent`. They must now also
  translate absolute read positions to ring indices (and handle wrap), or receive a resolved base.

**Shaders (`src/shaders/`)**
- **Write:** `inkling_sconv.comp`, `inkling_sconv_b.comp`, `inkling_sconv_save.comp` — KV store
  addressing changes from absolute `pos` to ring index for SWA slots.
- **Read/prep:** `inkling_attn_prep.comp`, `inkling_attn.comp`, `inkling_attn_b.comp`,
  `inkling_attn_fa.comp`, `inkling_attn_merge.comp`, `inkling_attn_fa_merge.comp` — KV load
  addressing with ring wrap. (Qwen4's `attn_prep.comp` is the reference for a per-row addressing
  mode switch.)

**C++ — commit / reset / snapshot (`src/model.cpp`)**
- `ensure_kv` (`:506-521`) — SWA ring commits `swaWindow` once at init and never grows; only the
  global group commits in lockstep up to `target`.
- `reset` (`:523-537`) — zero-fill the SWA ring and the committed global slices.
- `snapshot` / `save_snapshot` / `load_snapshot` (`:1061-1110`, `:1145-1151`, `:1236`, `:1330`) —
  an SWA slot's snapshot stores only the 1024-position window, not `pos` positions. This shrinks
  pinned snapshots ~proportionally (§2.5).
- `serve.py` — snapshot size accounting / the KV-format gating comment (~`:217`) stays valid;
  verify pinned-slot sizing reflects the smaller SWA region.

### 3.4 Correctness verification

- **Reference oracle:** `tools/inkling_ref.py` (float64) already models the windowed read
  (`p0 = max(0, pos+1-swa)`) and per-slot `k_cache`/`v_cache`. Run `tools/verify_inkling_shi4.py`
  against it **before and after** the change; logits must match within existing tolerance. This is
  the gate — the change must be numerically invisible.
- **Memory check:** the engine's verbose init log prints `kv %.1f MiB` (`src/inkling.cpp:296`);
  confirm the SWA region collapses to ~160 MiB and marginal growth is ~32 KiB/token.
- **Long-context soak:** run past 1024 tokens (where the ring first wraps) and past a snapshot
  save/restore boundary to exercise wrap + snapshot paths.

### 3.5 Risks & open questions

- **Ring wrap in FlashAttention:** the read range `[pStartMin, pos0+T)` spans the whole ring and
  wraps. The FA kernel must iterate with modulo or split into two contiguous segments. This is the
  main shader complexity; the block-copy fallback (§3.2) avoids it at the cost of a memmove.
- **Relative-bias / RoPE positions:** distances and any absolute-position-dependent terms must
  still use the *absolute* position, not the ring index. Keep `pos0`/`dists` absolute; only the
  KV *address* wraps.
- **DSpark SWA layers:** the drafter has its own KV; check whether its layers are SWA and whether
  the same windowing applies (likely a smaller, separate win).
- **Snapshot format:** older snapshots written with the full-capacity layout won't load into the
  windowed layout. Bump the snapshot/format version and reject mismatches (serve.py already gates
  on KV format).
- **RDNA2 / non-APU path:** the GTT fallback in `src/vk.cpp` only affects global slots; confirm
  the dense SWA ring allocates cleanly on all targets.

---

## 4. Option 2 (OPTIONAL — do AFTER Option 3): Q8 KV for Inkling

> **Status: optional refinement, deferred.** Option 3 is the real solution and removes the bulk of
> the waste. Option 2 is a ~2× quantisation on top of it — worthwhile later, but **not** a
> substitute for Option 3 and **should not be attempted first.**

### 4.1 What it is

Mirror Qwen4's existing Q8 KV path for Inkling. Qwen4 already does this
(`src/qwen4.cpp:157-163`: `ENGINE_KV_Q8=1` → `kvQ8_ = true`, `kvElemBytes_ = 272` = 256 int8 codes
+ 8 fp16 block maxima per KV head per position; `kv_row_bytes()` returns `kvElemBytes_` when
`kvQ8_`, `src/model.hpp:75`). The shader codec lives in `src/shaders/common.glsl:51-62`
(`KVQ8_ROW = 272`, `kvq8_ld8`, `kvq8_ld4`, plus store/load helpers), selected by a `kq`
specialisation constant.

### 4.2 Why it's optional / deferred

- **Option 3 already removes ~83%** of the KV. Option 2 only ~halves what remains (global slots
  32→16 KiB/token marginal, SWA ring 160→80 MiB, DSpark 12→6 KiB/token).
- **It needs quality validation.** Quantising Inkling's K/V introduces error; Inkling's `qkClip` /
  `relClip` L2 clipping may help tolerance, but this must be measured against
  `tools/inkling_ref.py` / `tools/verify_inkling_shi4.py` before shipping.
- **Codec adaptation required.** Qwen4's Q8 row is tuned for `headDim=256` (8 blocks of 32 dims).
  Inkling is `headDim=128` → 4 blocks of 32 → a different row size (~136 B vs 256 B F16). The
  codec and `KVQ8_ROW` handling must be generalised or parameterised for 128 dims.

### 4.3 Implementation sketch (for later)

- Set `kvQ8_` and the Q8 `kvElemBytes_` in `inkling_init` under `ENGINE_KV_Q8` (pattern:
  `src/qwen4.cpp:157-163`).
- Add KVQ8 store/load branches to the Inkling sconv (write) and attn (read) shaders, reusing the
  `kvq8_*` helpers in `common.glsl`; adapt block count / row size for `headDim=128`.
- Halve `kv_row_bytes()` / slice strides for Inkling; update `ensure_kv` slab granularity
  (`kvSlabTokens_` is already 4096 for Q8 rows, `src/model.hpp:290`).
- **Snapshot coupling:** a snapshot only loads into an engine with the same KV format (serve.py
  ~`:217`). Bump the snapshot format version so Q8 and F16 snapshots aren't mixed.

### 4.4 Memory math (after Option 3)

| Component | F16 (post-Opt-3) | Q8 (post-Opt-2) |
|---|---|---|
| Global slots marginal | 32 KiB/token | ~16 KiB/token |
| SWA ring (fixed) | 160 MiB | ~80 MiB |
| DSpark marginal | 12 KiB/token | ~6 KiB/token |

### 4.5 Risks

- Quantisation quality regression (validate against the float64 oracle).
- Extra shader branches may cost a little decode throughput.
- Snapshot/format versioning must stay consistent with Option 3's changes.

---

## 5. Option 1 (for completeness): drop DSpark

Not planned here, but noted: disabling the drafter (`--spec-k 0` / omit `--spec-k 7` from
`scripts/serve-inkling.sh`) removes the +12 KiB/token and +~406 MiB at 40k (~6% of the 40k
budget). Trades away speculative-decoding speed. Independent of Options 2/3.

---

## 6. Recommended order

1. **Option 3** — SWA-aware windowed KV allocation (§3). The real fix; ~6× marginal reduction.
   Verify against `tools/inkling_ref.py` before/after.
2. **Option 2** — Q8 KV (§4), *only if* further headroom is wanted after Option 3, and only after
   quality validation. Optional.
3. Option 1 — drop DSpark, if speculative decoding isn't needed.