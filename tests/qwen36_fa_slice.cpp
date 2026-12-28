#include "fa_slice.hpp"
#include <cstdio>
#include <stdexcept>

#ifdef TEST_FA_GPU
#include "vk.hpp"
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>
#endif

using namespace eng;

static void check(bool ok) {
  if (!ok) throw std::runtime_error("invalid attention slice");
}

int main(int argc, char **argv) {
  constexpr uint32_t heads = 16, kv = 2, dim = heads * 256, stride = 9216;
  FaPush input{64, 128, 256, 512, 1024, heads, kv, 0, 262144, 4096, stride};
  static_assert(sizeof(FaPush) == 80);
  for (uint32_t end : {32768u, 65536u, 131071u, 131072u, 135168u, 147456u,
                       163840u, 167936u, 196608u, 229375u, 262143u, 262144u}) {
    for (input.T = 1; input.T <= 4096; ++input.T) {
      input.pos0 = end - input.T;
      check(fa_slice_step(input, nullptr) == input.T);
      check(fa_slice_step(input, "0") == input.T);
      const auto plain = fa_slice_step(input, "1");
      const auto step = fa_slice_step(input, "aligned");
      check(step && step <= plain && (input.T - 1) % step <= (input.T - 1) % plain);
      check((input.T - 1) / step <= (input.T - 1) / plain + 2);
      if (end < 131072) check(step == plain);
      uint32_t done = 0;
      while (done < input.T) {
        auto a = fa_query_tile(input, done, step);
        check(done % 16 == 0 && a.pos0 == input.pos0 + done && a.T > 0);
        check(uint64_t(a.T) * end <= (128ull << 20));
        check(a.qh == input.qh + done * dim * 2 && a.out == input.out + done * dim * 2);
        check(a.gate == input.gate + done * stride * 4);
        check(a.kcache == input.kcache && a.vcache == input.vcache && a.capacity == input.capacity);
        done += a.T;
      }
      check(done == input.T);
    }
  }
  input.T = 4096;
  input.pos0 = 262144 - input.T;
  check(fa_slice_step(input, "1") == 512 && fa_slice_step(input, "aligned") == 480);
  input.pos0 = 135168 - input.T;
  check(fa_slice_step(input, "aligned") == 672);
  input.nkv = 4;
  check(fa_slice_step(input, "aligned") == input.T);
  std::puts("PASS CPU slice geometry and bounds");
#ifndef TEST_FA_GPU
  (void)argc;
  (void)argv;
#else
  if (argc != 2) return 2;
  constexpr unsigned cap = 4096;
  vk::Gpu g;
  constexpr unsigned batch = 512, guard = 128, bytes = batch*dim*2+2*guard;
  auto q = g.alloc_host(batch*dim*2, "query");
  auto k = g.alloc_host(cap*kv*512, "key");
  auto v = g.alloc_host(cap*kv*512, "value");
  auto gate = g.alloc_host(batch*stride*4, "gate");
  auto out = g.alloc_host(bytes, "out");
  std::mt19937 rng(872951);
  std::uniform_real_distribution<float> d(-1,1);
  for (auto *b : {&q,&k,&v}) {
    auto x = static_cast<_Float16 *>(b->map);
    for (size_t i=0; i<b->size/2; ++i) x[i] = _Float16(d(rng));
  }
  for (unsigned i=0; i<batch*stride; ++i) static_cast<float *>(gate.map)[i] = d(rng);
  const auto pipe = g.pipeline(std::filesystem::path(argv[1]) / "attn_fa.spv", sizeof(FaPush), {1u, 0u});
  std::vector<char> ref(bytes);
  for (uint32_t pos : {0u, 37u, 4096u - batch}) {
    for (uint32_t n : {17u, 63u, 133u, 499u, batch}) {
      FaPush p{q.address, k.address, v.address, gate.address, out.address + guard, heads, kv, pos, cap, n, stride};
      auto launch = [&](uint32_t step) {
        std::memset(out.map, 0x55, bytes);
        for (uint32_t i = 0; i < n; i += step) {
          g.begin();
          auto a = fa_query_tile(p, i, step);
          g.dispatch(pipe, a, (a.T + 15) / 16, kv);
          g.host_barrier();
          g.submit_wait();
        }
      };
      launch(n);
      std::memcpy(ref.data(), out.map, bytes);
      for (unsigned i = 0; i < bytes; ++i)
        if (i < guard || i >= guard + n * dim * 2) check(ref[i] == 0x55);
      for (uint32_t step : {16u, 80u, 256u}) {
        launch(step);
        check(!std::memcmp(ref.data(), out.map, bytes));
      }
    }
  }
  std::puts("PASS bitwise GPU slice comparison and guard regions");
#endif
}
