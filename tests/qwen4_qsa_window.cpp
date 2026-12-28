// Build from the repository root with
// c++ -std=c++20 -O2 -Isrc tests/qwen4_qsa_window.cpp build/vk.o -lvulkan -o build/qsa_check
// build/qsa_check build/spv [--bench]
#include "vk.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {
constexpr uint32_t K = 512, Rows = 12, Stride = 65536;
struct Push {
  uint64_t scores, selPools;
  uint32_t pos0, scoreStride, topK;
};
float score(float v) { return v > 0.0f ? v : 0.0f; }

std::vector<uint32_t> reference(const float *row, uint32_t n) {
  if (n <= K) {
    std::vector<uint32_t> all(n);
    std::iota(all.begin(), all.end(), 0u);
    return all;
  }
  std::vector<float> work(n);
  std::transform(row, row + n, work.begin(), score);
  std::nth_element(work.begin(), work.begin() + K - 1, work.end(), std::greater<float>());
  const float cutoff = work[K - 1];
  std::vector<uint32_t> result;
  for (uint32_t j = 0; j < n; ++j)
    if (score(row[j]) > cutoff) result.push_back(j);
  for (uint32_t j = 0; j < n && result.size() < K; ++j)
    if (score(row[j]) == cutoff) result.push_back(j);
  return result;
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2 && (argc != 3 || std::string(argv[2]) != "--bench")) return 2;
  const std::filesystem::path dir(argv[1]);
  vk::Gpu gpu(true);
  auto old = gpu.pipeline(dir / "qwen4_qsa_topk.spv", sizeof(Push));
  auto fast = gpu.pipeline(dir / "qwen4_qsa_window.spv", sizeof(Push));
  auto scores = gpu.alloc_host(Rows * Stride * 4, "scores");
  auto pools = gpu.alloc_host((Rows * K + 8) * 4, "selection");
  auto *src = static_cast<float *>(scores.map);
  auto *dst = static_cast<uint32_t *>(pools.map);
  std::mt19937 rng(815854);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  constexpr float inf = std::numeric_limits<float>::infinity();
  uint32_t checked = 0;
  auto dispatch = [&](const vk::Pipeline &pipe, Push push, uint32_t rows, int inner = 1) {
    gpu.begin();
    for (int i = 0; i < inner; ++i) {
      if (i) gpu.barrier();
      gpu.dispatch(pipe, push, rows);
    }
    gpu.host_barrier();
    gpu.submit_wait();
  };
  for (uint32_t size : {515u, 1024u, 2049u, 2052u, 3072u, 4095u, 4096u, 4097u,
                        8192u, 16383u, 32769u, 60416u, 65535u, 65536u}) {
    const uint32_t stride = (size + 3u) & ~3u;
    const uint32_t pos = size * 4 - Rows;
    std::array<std::vector<uint32_t>, Rows> expected;
    for (uint32_t t = 0; t < Rows; ++t) {
      auto *row = src + t * stride;
      const uint32_t n = (pos + t + 1) >> 2;
      for (uint32_t j = 0; j < n; ++j) {
        float v = unit(rng);
        switch (t) {
        case 0: v = 0; break;
        case 1: v = 1; break;
        case 2: v = float(rng() % 7); break;
        case 3: v *= 1e-10f; break;
        case 4: v *= 1e8f; break;
        case 5: v = 1.0f + (rng() % 8) * std::numeric_limits<float>::epsilon(); break;
        case 6: v = j % 3 ? -v : -0.0f; break;
        case 7: v = j % 2 ? std::numeric_limits<float>::quiet_NaN() : inf; break;
        case 8: v = j == n - 1 ? inf : (j < K - 1 ? v : 0.0f); break;
        case 9: v = j < K ? (j % 4 == 0 ? 1.5f : 1.50001f) : 1.0f; break;
        case 10: v = std::max(v - 0.9f, 0.0f); break;
        }
        row[j] = v;
      }
      std::fill(row + n, row + stride, inf);
      expected[t] = reference(row, n);
    }
    for (auto *p : {&old, &fast}) {
      std::fill_n(dst, Rows * K + 8, ~0u);
      dispatch(*p, {scores.address, pools.address, pos, stride, K}, Rows);
      for (uint32_t t = 0; t < Rows; ++t) {
        for (uint32_t j = 0; j < K; ++j) {
          if (dst[t*K+j] != expected[t][j]) {
            std::fprintf(stderr, "%s n=%u case=%u slot=%u got=%u expected=%u\n",
                         p->name.c_str(), size, t, j, dst[t*K+j], expected[t][j]);
            return 1;
          }
        }
      }
      for (uint32_t j = 0; j < 8; ++j)
        if (dst[Rows*K+j] != ~0u) return 1;
    }
    checked += Rows;
  }
  std::printf("Both shaders matched CPU order on %u rows (%u indices each).\n", checked, K);
  if (argc == 3) {
    std::generate_n(src, Rows * Stride, [&] { return std::max(0.0f, 2.0f * unit(rng) - 0.25f); });
    for (uint32_t n : {4096u, 8192u, 16384u, 32768u, 60416u, 65536u})
      for (uint32_t batch : {1u, 4u, Rows}) {
        Push push{scores.address, pools.address, 4*n-batch, Stride, K};
        for (auto *p : {&old, &fast}) {
          dispatch(*p, push, batch);
          std::array<double, 9> us;
          for (auto &v : us) {
            auto start = std::chrono::steady_clock::now();
            dispatch(*p, push, batch, 12);
            v = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/12;
          }
          std::sort(us.begin(), us.end());
          std::printf("%s length=%u batch=%u median_us=%.2f\n", p->name.c_str(), 4*n, batch, us[4]);
        }
      }
  }
  gpu.free(pools);
  gpu.free(scores);
}
