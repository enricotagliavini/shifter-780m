// CPU-only coverage of layer addressing and compact snapshot order.
#include "../src/kv_layout.hpp"

#include <stdexcept>

using eng::KvLayout;

static void check(bool ok) {
  if (!ok) throw std::runtime_error("incorrect KV layout");
}

static void verify(uint32_t layers, uint64_t stride, uint64_t limit, uint32_t expected) {
  const auto layout = KvLayout::plan(layers, 2, stride, limit);
  check(layout.count() == expected);
  check(layout.layerBytes == 4 * stride);

  uint32_t first = 0;
  for (uint32_t bank = 0; bank < layout.count(); ++bank) {
    const auto slices = layout.slices(bank);
    check(slices && slices % 4 == 0 && slices * stride <= limit);
    for (uint32_t slice = 0; slice < slices; ++slice) {
      // The serialized order is layer, K/V, head, independent of capacity.
      const uint32_t index = first + slice;
      check(layout.bank(index / 4) == bank);
      check(layout.offset(index / 4) + (index % 4) * stride == slice * stride);
    }
    first += slices;
  }
  check(first == 4 * layers);
}

int main() {
  constexpr uint64_t limit = 0xfffffffcu;
  constexpr uint64_t stride = 262144ull * 512;
  for (uint32_t layers : {10u, 11u}) { // no MTP, one extra MTP layer
    verify(layers, stride, limit, 2);
    verify(layers, stride / 2, limit, 1);
    verify(layers, 262144ull * 272, limit, 1); // Q8
    verify(layers, stride, layers * 4 * stride, 1);
    verify(layers, stride, layers * 4 * stride - 1, 2);
    verify(layers, stride, 4 * stride, layers);
  }
  // With ten layers per bank only MTP crosses the boundary.
  verify(11, stride, 40 * stride, 2);
  const auto reject = [](uint32_t layers, uint32_t heads, uint64_t rowStride, uint64_t size) {
    try {
      KvLayout::plan(layers, heads, rowStride, size);
    } catch (const sq::Error &) {
      return;
    }
    throw std::runtime_error("accepted invalid KV layout");
  };
  reject(0, 2, stride, limit);
  reject(10, 0, stride, limit);
  reject(10, 2, 0, limit);
  reject(10, 2, limit / 4 + 1, limit);
  reject(UINT32_MAX, 2, stride, limit);
  reject(10, 2, UINT64_MAX / 4, UINT64_MAX);
}
