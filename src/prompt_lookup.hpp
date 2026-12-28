// Prompt-lookup (n-gram) drafting: a token history mirroring the engine's KV positions, with a
// hash index from each n-gram to the position where it last ended.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace eng {

class PromptLookup {
public:
  PromptLookup() = default;
  PromptLookup(uint32_t maxN, uint32_t minN) : maxN_(maxN), minN_(minN < 1 ? 1 : minN) {
    if (maxN_ < minN_)
      maxN_ = minN_;
    if (maxN_ > kMaxN)
      maxN_ = kMaxN;
    if (minN_ > maxN_)
      minN_ = maxN_;
  }
  bool enabled() const { return maxN_ > 0; }
  size_t size() const { return h_.size(); }

  void append(uint32_t t) { h_.push_back(t); }
  void clear() {
    h_.clear();
    idx_.clear();
    indexed_ = 0;
  }
  void assign(const std::vector<uint32_t> &h) {
    clear();
    h_ = h;
  }
  const std::vector<uint32_t> &history() const { return h_; }

  // Tokens that followed the most recent earlier occurrence of the history's last n-1 tokens plus
  // `next` (longest n first), at most `maxOut`, read through `next` as the virtual token after the
  // history. Empty when nothing matches. The query's own n-gram is never indexed, so a match is
  // always an earlier occurrence.
  std::vector<uint32_t> propose(uint32_t next, uint32_t maxOut) {
    std::vector<uint32_t> out;
    if (!enabled() || maxOut == 0 || h_.empty())
      return out;
    sync();
    const size_t L = h_.size();
    for (uint32_t n = maxN_; n >= minN_; --n) {
      if (n > L + 1)
        continue;
      uint32_t q[kMaxN];
      for (uint32_t k = 0; k + 1 < n; ++k)
        q[k] = h_[L - (n - 1) + k];
      q[n - 1] = next;
      auto it = idx_.find(hash(q, n, n));
      if (it == idx_.end())
        continue;
      const size_t j = it->second;   // index of the n-gram's last token, j < L
      bool same = j + 1 >= n;
      for (uint32_t k = 0; same && k < n; ++k)
        same = h_[j + 1 - n + k] == q[k];
      if (!same)
        continue;
      for (size_t p = j + 1; p <= L && out.size() < maxOut; ++p)
        out.push_back(p < L ? h_[p] : next);
      return out;
    }
    return out;
  }

private:
  static constexpr uint32_t kMaxN = 16;
  static uint64_t hash(const uint32_t *t, uint32_t n, uint32_t salt) {
    uint64_t x = 0xcbf29ce484222325ull ^ salt;
    for (uint32_t k = 0; k < n; ++k)
      x = (x ^ t[k]) * 0x100000001b3ull;
    return x ^ (x >> 29);
  }
  // Index the n-grams ending at each history position not yet indexed.
  void sync() {
    for (; indexed_ < h_.size(); ++indexed_) {
      for (uint32_t n = minN_; n <= maxN_; ++n)
        if (indexed_ + 1 >= n)
          idx_[hash(&h_[indexed_ + 1 - n], n, n)] = uint32_t(indexed_);
    }
  }

  uint32_t maxN_ = 0, minN_ = 2;
  std::vector<uint32_t> h_;
  std::unordered_map<uint64_t, uint32_t> idx_;
  size_t indexed_ = 0;
};

} // namespace eng
