// Q4 KV cache check (ENGINE_KV_Q4): writer (attn_prep KVFMT=2) and decode reader
// (attn_dec KVFMT=2). Run with: build/bench_kvq4 [spv_dir]
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct PrepPush {
  uint64_t x, qnorm, knorm, q, kcache, vcache, qh;
  uint32_t nh, nkv, pos0, capacity, rot, xStride;
  float eps, theta;
  uint64_t ropePosBuf = 0;
  int32_t ropeOffset = 0;
  uint32_t ropeBufBase = 0;
};
struct AttnPush {
  uint64_t q, kcache, vcache, part;
  uint32_t nh, nkv, n, capacity, chunks;
};

static constexpr uint32_t Row4 = 144;
static double h2d(uint16_t x) { _Float16 f; std::memcpy(&f, &x, 2); return double(f); }
static uint16_t d2h(double v) { _Float16 f = _Float16(float(v)); uint16_t x; std::memcpy(&x, &f, 2); return x; }

// CPU reference of kvq4_store: per 32-wide block, amax rounded to fp16 and
// signed codes round(v / amax * 7), packed low nibble first.
static void quant_row4(const double *v, uint8_t *row) {
  std::memset(row, 0, Row4);
  for (int b = 0; b < 8; ++b) {
    double am = 0;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(v[b * 32 + i]));
    uint16_t mh = d2h(am);
    double m = h2d(mh);
    for (int i = 0; i < 32; ++i) {
      int d = b * 32 + i;
      int c = m > 0 ? int(std::lround(std::clamp(v[d] / m * 7.0, -7.0, 7.0))) : 0;
      if (d & 1) row[d / 2] |= uint8_t((c & 15) << 4);
      else row[d / 2] |= uint8_t(c & 15);
    }
    std::memcpy(row + 128 + b * 2, &mh, 2);
  }
}
static double deq4(const uint8_t *row, int d) {
  uint16_t mh;
  std::memcpy(&mh, row + 128 + (d / 32) * 2, 2);
  int c = (row[d / 2] >> ((d & 1) * 4)) & 15;
  if (c & 8) c -= 16;
  return double(c) / 7.0 * h2d(mh);
}

int main(int argc, char **argv) {
  std::string dir = argc > 1 ? argv[1] : "build/spv";
  vk::Gpu gpu;
  std::mt19937 rng(19);
  std::normal_distribution<float> nd(0.f, 1.f);
  int fails = 0;

  // Writer: compare the Q4 rows with the FP16 rows produced by the same input.
  {
    const uint32_t nh = 16, nkv = 2, cap = 4096, T = 32, pos0 = 100;
    const uint32_t QW = (2 * nh + 2 * nkv) * 256;
    vk::Buffer x = gpu.alloc(size_t(T) * QW * 4, "x");
    vk::Buffer nrm = gpu.alloc(256 * 2, "norm");
    vk::Buffer q = gpu.alloc(size_t(T) * nh * 256 * 4, "q");
    vk::Buffer kv16 = gpu.alloc(size_t(2) * nkv * cap * 512, "kv16");
    vk::Buffer kv4 = gpu.alloc(size_t(2) * nkv * cap * Row4, "kv4");
    std::vector<float> xf(size_t(T) * QW);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = nd(rng) * (i % 97 == 0 ? 8.f : 1.f);
    gpu.upload(x, 0, xf.data(), xf.size() * 4);
    std::vector<uint16_t> zn(256, 0);
    gpu.upload(nrm, 0, zn.data(), 512);
    auto p16 = gpu.pipeline(dir + "/attn_prep.spv", sizeof(PrepPush), {0u});
    auto p4 = gpu.pipeline(dir + "/attn_prep.spv", sizeof(PrepPush), {2u});
    const uint64_t kvb16 = uint64_t(nkv) * cap * 512, kvb4 = uint64_t(nkv) * cap * Row4;
    PrepPush a{x.address, nrm.address, nrm.address, q.address, kv16.address, kv16.address + kvb16, 0,
               nh, nkv, pos0, cap, 64, QW, 1e-6f, 1e7f};
    PrepPush b = a;
    b.kcache = kv4.address;
    b.vcache = kv4.address + kvb4;
    gpu.begin();
    gpu.dispatch(p16, a, nh + 2 * nkv, T);
    gpu.dispatch(p4, b, nh + 2 * nkv, T);
    gpu.submit_wait();
    std::vector<uint16_t> h16(size_t(2) * nkv * cap * 256);
    std::vector<uint8_t> h4(size_t(2) * nkv * cap * Row4);
    gpu.download(kv16, 0, h16.data(), h16.size() * 2);
    gpu.download(kv4, 0, h4.data(), h4.size());
    double worstStep = 0, num = 0, den = 0;
    for (uint32_t sel = 0; sel < 2; ++sel)
      for (uint32_t kh = 0; kh < nkv; ++kh)
        for (uint32_t t = 0; t < T; ++t) {
          size_t r = (size_t(sel) * nkv + kh) * cap + pos0 + t;
          const uint8_t *row = &h4[r * Row4];
          for (int d = 0; d < 256; ++d) {
            uint16_t mh;
            std::memcpy(&mh, row + 128 + (d / 32) * 2, 2);
            double step = h2d(mh) / 7.0;
            double ref = h2d(h16[r * 256 + d]), got = deq4(row, d);
            if (step > 0) worstStep = std::max(worstStep, std::fabs(ref - got) / step);
            num += (ref - got) * (ref - got);
            den += ref * ref;
          }
        }
    double relErr = std::sqrt(num / den);
    // Q4 has only 15 symmetric levels; a relative RMS error around 0.15 is expected.
    bool ok = worstStep <= 0.6 && relErr < 0.20;
    fails += !ok;
    std::printf("writer: worst |fp16 - q4| = %.3f code steps (<= 0.6 allowed), rel rms err %.2e  %s\n",
                worstStep, relErr, ok ? "OK" : "FAIL");
  }

  // Reader: check attention against the exact values stored in each cache.
  {
    const uint32_t cap = 4096, n = 300, nkv = 2, nh = 16, chunks = (n + 127) / 128;
    const size_t kvb16 = size_t(nkv) * cap * 512, kvb4 = size_t(nkv) * cap * Row4;
    vk::Buffer kv16 = gpu.alloc(2 * kvb16, "kv16");
    vk::Buffer kv4 = gpu.alloc(2 * kvb4, "kv4");
    vk::Buffer q = gpu.alloc(nh * 256 * 4, "q");
    vk::Buffer part = gpu.alloc(size_t(nh) * chunks * 258 * 4, "part");
    std::vector<uint16_t> h16(2 * kvb16 / 2);
    std::vector<uint8_t> h4(2 * kvb4);
    std::vector<double> rowv(256);
    for (size_t r = 0; r < size_t(2) * nkv * cap; ++r) {
      for (int d = 0; d < 256; ++d) {
        double v = nd(rng) * (d % 61 == 0 ? 6.0 : 1.0);
        h16[r * 256 + d] = d2h(v);
        rowv[d] = h2d(h16[r * 256 + d]);
      }
      quant_row4(rowv.data(), &h4[r * Row4]);
    }
    gpu.upload(kv16, 0, h16.data(), 2 * kvb16);
    gpu.upload(kv4, 0, h4.data(), 2 * kvb4);
    std::vector<float> qf(nh * 256);
    for (auto &v : qf) v = nd(rng) * 2.0f;
    gpu.upload(q, 0, qf.data(), qf.size() * 4);
    auto pipe16 = gpu.pipeline(dir + "/attn_dec.spv", sizeof(AttnPush), {0u});
    auto pipe4 = gpu.pipeline(dir + "/attn_dec.spv", sizeof(AttnPush), {2u});
    double err[2] = {0, 0};
    for (int mode = 0; mode < 2; ++mode) {
      bool q4 = mode == 1;
      AttnPush p{q.address, q4 ? kv4.address : kv16.address,
                 q4 ? kv4.address + kvb4 : kv16.address + kvb16,
                 part.address, nh, nkv, n, cap, chunks};
      gpu.begin();
      gpu.dispatch(q4 ? pipe4 : pipe16, p, nkv, chunks);
      gpu.submit_wait();
      std::vector<float> pv(size_t(nh) * chunks * 258);
      gpu.download(part, 0, pv.data(), pv.size() * 4);
      auto val = [&](size_t sel, uint32_t t, int d) {
        size_t r = (sel * nkv) * cap + t; // head zero uses KV head zero
        return q4 ? deq4(&h4[r * Row4], d) : h2d(h16[r * 256 + d]);
      };
      const uint32_t hd = 0;
      std::vector<double> sc(n), ref(256, 0.0), got(256, 0.0);
      double mx = -1e300, l = 0;
      for (uint32_t t = 0; t < n; ++t) {
        double s = 0;
        for (int d = 0; d < 256; ++d) s += double(qf[hd * 256 + d]) * val(0, t, d);
        sc[t] = s / 16.0;
        mx = std::max(mx, sc[t]);
      }
      for (uint32_t t = 0; t < n; ++t) {
        double e = std::exp(sc[t] - mx);
        l += e;
        for (int d = 0; d < 256; ++d) ref[d] += e * val(1, t, d);
      }
      double gm = -1e300;
      for (uint32_t c = 0; c < chunks; ++c) gm = std::max(gm, double(pv[(size_t(hd) * chunks + c) * 258]));
      double gl = 0;
      for (uint32_t c = 0; c < chunks; ++c) {
        const float *pc = &pv[(size_t(hd) * chunks + c) * 258];
        double f = std::exp(double(pc[0]) - gm);
        gl += pc[1] * f;
        for (int d = 0; d < 256; ++d) got[d] += pc[2 + d] * f;
      }
      double num = 0, den = 0;
      for (int d = 0; d < 256; ++d) {
        double a = ref[d] / l, b = got[d] / gl;
        num += (a - b) * (a - b);
        den += a * a;
      }
      err[mode] = std::sqrt(num / den);
    }
    bool ok = err[0] < 5e-3 && err[1] < 5e-3 && std::isfinite(err[0]) && std::isfinite(err[1]);
    fails += !ok;
    std::printf("reader: fp16 rel err %.2e, q4 rel err %.2e  %s\n", err[0], err[1], ok ? "OK" : "FAIL");
  }
  std::printf(fails ? "FAILED (%d)\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
