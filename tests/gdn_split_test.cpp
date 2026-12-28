// CPU-only check of Qwen4 GDN pipeline specialization. Run make test-gdn-split.
#include "../src/gdn_split.hpp"

#include <cstdio>

int main() {
  using eng::qwen4_gdn_split;
  if (qwen4_gdn_split(nullptr) != 4) return 1;
  for (uint32_t split : {1u, 2u, 4u, 8u, 16u}) {
    const auto value = std::to_string(split);
    if (qwen4_gdn_split(value.c_str()) != split) return 1;
  }
  for (auto value : {"", "0", "3", "5", "6", "12", "17", "32", "512", "-1",
                     "4x", " 4", "4 ", "auto", "4294967300"}) {
    try {
      qwen4_gdn_split(value);
    } catch (const sq::Error &) {
      continue;
    }
    std::fprintf(stderr, "accepted invalid ENGINE_GDN_SPL='%s'\n", value);
    return 1;
  }
}
