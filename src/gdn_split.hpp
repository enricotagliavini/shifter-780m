#pragma once

#include "checkpoint.hpp"

#include <charconv>
#include <cstdint>
#include <string_view>

namespace eng {

inline uint32_t qwen4_gdn_split(const char *value) {
  if (!value) return 4;
  const std::string_view text(value);
  uint32_t split = 0;
  const char *end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, split);
  // gdn_rec_s4 assigns eight state columns to each Wave32 subgroup.
  // Partition all 16 subgroups per head evenly across workgroups.
  if (ec != std::errc{} || ptr != end || split == 0 || 16u % split != 0)
    throw sq::Error("ENGINE_GDN_SPL must be 1, 2, 4, 8 or 16");
  return split;
}

} // namespace eng
