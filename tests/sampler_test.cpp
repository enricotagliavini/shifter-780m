#include "../src/sampler.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main() {
  std::mt19937_64 g(761);
  std::unordered_set<uint32_t> seen;
  for (size_t n : {1, 15, 16, 17, 31, 32, 63, 128, 255, 4096}) {
    std::vector<float> logits(n);
    for (int r = 0; r < 30; ++r) {
      for (auto &x : logits) x = float(int(g() % 1024) - 512);
      if (r == 0) logits[0] = NAN;
      if (r == 1) logits[n - 1] = NAN;
      if (r == 2) std::fill(logits.begin(), logits.end(), -INFINITY);
      if (r == 3) logits[n / 2] = logits[n - 1] = INFINITY;
      uint32_t expected = 0;
      for (uint32_t j = 1; j < n; ++j)
        if (logits[j] > logits[expected]) expected = j;
      assert(eng::sample(logits, {}, g, seen) == expected);
    }
  }
  // Greedy ties and remapping.
  std::vector<float> x(64, 0);
  x[31] = x[32] = 2;
  std::vector<uint32_t> ids(64);
  for (unsigned i = 0; i < 64; ++i) ids[i] = 63 - i;
  assert(eng::sample_dist(x, ids, {}, {}).items.front().first == 31);
  eng::SampleParams sp;
  sp.presence = 1;
  assert(eng::sample(x, sp, g, {31}) == 32);

  // Top-k exact order vs scalar reference (unmapped and mapped).
  sp = {};
  sp.temperature = 0.6f;
  for (uint32_t n : {2048, 2049, 2079, 65536}) {
    std::vector<float> z(n);
    std::vector<uint32_t> map(n);
    std::iota(map.begin(), map.end(), 0);
    std::shuffle(map.begin(), map.end(), g);
    for (auto &t : z) t = float(g() % 1024) / 512;
    for (bool mapped : {false, true}) {
      auto m = mapped ? std::span<const uint32_t>(map) : std::span<const uint32_t>{};
      std::vector<std::pair<float, uint32_t>> ref;
      for (uint32_t i = 0; i < n; ++i) ref.emplace_back(-z[i], mapped ? map[i] : i);
      std::sort(ref.begin(), ref.end());
      for (uint32_t k : {1u, 16u, 20u, 63u, 256u, 257u}) {
        sp.topK = k;
        auto d = eng::sample_dist(z, m, sp, {});
        assert(d.items.size() == k);
        for (unsigned i = 0; i < k; ++i)
          assert(d.items[i].first == ref[i].second);
      }
    }
  }
  std::cout << "OK: sampler greedy ties/tails/NaNs/remap + top-k exact\n";
}
