#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace eng {

struct FaPush {
  uint64_t qh, kcache, vcache, gate, out;
  uint32_t nh, nkv, pos0, capacity, T, gateStride;
  uint64_t part = 0;    // split-K partials (attn_fa_s)
  uint32_t kbPer = 0, pad = 0;
};

// Cap query-key pairs per head, not the number of cached tokens. Round down
// to whole 16-query workgroups so the causal mask and WMMA tiles stay exact.
inline uint32_t fa_query_step(const FaPush &p) {
  constexpr uint64_t pairs = 128ull << 20;
  const uint64_t end = uint64_t(p.pos0) + p.T;
  if (!p.T || end <= pairs / p.T) return p.T;
  return std::max(16u, uint32_t(pairs / end) & ~15u);
}

// At 54 KiB of LDS per workgroup, target one group per CU on 12-CU
// devices. Two KV heads give 12 workgroups per 96 query rows. Round
// down only if this saves a scheduling round over the entire chunk.
// The final slice shares a submission with later work, so it must not
// grow either.
inline uint32_t fa_aligned_step(const FaPush &p) {
  const uint32_t step = fa_query_step(p);
  constexpr uint32_t rows = 96;
  if (p.nkv != 2 || step >= p.T || step < rows || step % rows == 0) return step;
  const uint32_t aligned = step / rows * rows;
  auto tail = [&](uint32_t s) { return 1u + (p.T - 1u) % s; };
  auto rounds = [&](uint32_t s) {
    return p.T / s * ((s + rows - 1) / rows) + (p.T % s + rows - 1) / rows;
  };
  // Whole rounds have the same total cost for every multiple of rows.
  // If the nearest one would enlarge the last submit, try a smaller one
  // (e.g. 992 -> 672 for T=4096). Bound extra submissions even on tails.
  if (rounds(aligned) >= rounds(step)) return step;
  for (uint32_t s = aligned; s && (p.T - 1) / s <= (p.T - 1) / step + 2; s -= rows)
    if (tail(s) <= tail(step)) return s;
  return step;
}

inline uint32_t fa_slice_step(const FaPush &p, const char *mode) {
  if (!mode || p.nh != 16 || p.nkv != 2) return p.T;
  if (!std::strcmp(mode, "aligned"))
    return uint64_t(p.pos0) + p.T >= 131072u ? fa_aligned_step(p) : fa_query_step(p);
  return !std::strcmp(mode, "1") ? fa_query_step(p) : p.T;
}

// Only the non-split, FP16 output path uses this view. Gates are FP32 with
// a separate row stride. K/V remain indexed by absolute position.
inline FaPush fa_query_tile(FaPush p, uint32_t start, uint32_t step) {
  const uint64_t offset = uint64_t(start) * p.nh * 256 * 2;
  p.qh += offset;
  p.out += offset;
  p.gate += uint64_t(start) * p.gateStride * 4;
  p.pos0 += start;
  p.T = std::min(p.T - start, step);
  return p;
}

} // namespace eng
