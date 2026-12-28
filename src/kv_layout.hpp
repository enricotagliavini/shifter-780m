#pragma once

#include "checkpoint.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace eng {

// Layer-major KV. Keep K and V for each layer (including MTP) in one
// buffer so the attention shaders retain their original addressing.
struct KvLayout {
  uint64_t layerBytes = 0;
  uint32_t layersPerBank = 0;
  uint32_t slicesPerLayer = 0;
  uint32_t layers = 0;

  static KvLayout plan(uint32_t layers, uint32_t heads, uint64_t stride, uint64_t limit) {
    const uint64_t slices = 2ull * heads;
    if (!layers || !slices || !stride || slices > std::numeric_limits<uint32_t>::max() / layers ||
        stride > limit / slices || stride > std::numeric_limits<uint64_t>::max() / slices / layers)
      throw sq::Error("invalid KV geometry or a single KV layer exceeds the device buffer limit");
    const uint64_t bytes = slices * stride;
    return {bytes, uint32_t(std::min<uint64_t>(layers, limit / bytes)), uint32_t(slices), layers};
  }

  uint32_t count() const { return 1u + (layers - 1u) / layersPerBank; }
  uint32_t bank(uint32_t layer) const { return layer / layersPerBank; }
  uint64_t offset(uint32_t layer) const { return (layer % layersPerBank) * layerBytes; }
  uint32_t slices(uint32_t bank) const {
    return std::min(layersPerBank, layers - bank * layersPerBank) * slicesPerLayer;
  }
};

} // namespace eng
