// Correctness of the GGUF expert kernels for every ggml type ggml_dec.glsl decodes, on random blocks:
// gemv_iq (decode), gemm_iq (MTP verify, actExp list) and gemm_iqh (prefill FP16 WMMA, tiles) against the
// CPU reference of src/ggml_ref.hpp.
//   build/test_ggml_kernels              GPU tests
//   build/test_ggml_kernels --dump DIR   write DIR/<type>.blocks and DIR/<type>.f32 (CPU reference) for a
//                                        cross-check of ggml_ref against gguf-py (tools/check_ggml_ref.py)
#include "../src/ggml_ref.hpp"
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct GemvIqPush { uint64_t w, a8, out, sel; uint32_t K, rowsPerExpert, rowBytes, a8Stride, outStride, outOff; };
struct GemmIqPush { uint64_t w, a8, out, tiles, cnt, off, tok; uint32_t K, rowsPerExpert, rowBytes, a8Stride, outStride, outOff, tm; };
struct GemmIqhPush { uint64_t w, x, y, tiles, cnt, off, tok; uint32_t K, rowsPerExpert, rowBytes, xStride, yStride, yColOff; };

static uint16_t f2h(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t s = (u >> 16) & 0x8000u;
  const int e = int((u >> 23) & 255u) - 112;
  const uint32_t m = u & 0x7FFFFFu;
  if (e <= 0) return uint16_t(s);
  uint32_t h = s | (uint32_t(e) << 10) | (m >> 13);
  if (m & 0x1000u) ++h;
  return uint16_t(h);
}
static float h2f(uint16_t h) { uint8_t b[2]; std::memcpy(b, &h, 2); return ggml_ref::h2f(b); }

// Random block with sane scale fields (fp16 d / dmin / m, MXFP4 exponent).
static void random_block(uint32_t t, uint8_t *b, std::mt19937 &rng) {
  const ggml_ref::Info in = ggml_ref::info(t);
  std::uniform_int_distribution<int> by(0, 255);
  for (uint32_t i = 0; i < in.bytes; ++i) b[i] = uint8_t(by(rng));
  std::uniform_real_distribution<float> sc(0.0005f, 0.004f);
  auto put = [&](uint32_t off, float v) { uint16_t h = f2h(v); std::memcpy(b + off, &h, 2); };
  using namespace ggml_ref;
  switch (t) {
  case Q4_1: case Q5_1: put(0, sc(rng)); put(2, (by(rng) & 1 ? -1.f : 1.f) * sc(rng) * 8.f); break;
  case Q4_K: case Q5_K: put(0, sc(rng)); put(2, sc(rng)); break;
  case Q2_K: put(80, sc(rng)); put(82, sc(rng)); break;
  case Q3_K: put(108, sc(rng)); break;
  case Q6_K: put(208, sc(rng)); break;
  case MXFP4: b[0] = uint8_t(118 + by(rng) % 8); break;
  case IQ1_M: { // fp16 block scale spread over the top nibbles of the four scale words
    const uint16_t h = f2h(sc(rng));
    for (int i = 0; i < 4; ++i) b[49 + 2 * i] = uint8_t((b[49 + 2 * i] & 15) | (((h >> (4 * i)) & 15) << 4));
    break;
  }
  default: put(0, sc(rng)); break;
  }
}

static const uint32_t kTypes[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39};

int main(int argc, char **argv) {
  std::mt19937 rng(1234);
  if (argc == 3 && std::string(argv[1]) == "--dump") {
    for (uint32_t t : kTypes) {
      const ggml_ref::Info in = ggml_ref::info(t);
      const uint32_t nb = 64;
      std::vector<uint8_t> blk(size_t(nb) * in.bytes);
      for (uint32_t i = 0; i < nb; ++i) random_block(t, &blk[size_t(i) * in.bytes], rng);
      std::vector<float> ref(size_t(nb) * in.qk);
      ggml_ref::dequant_row(t, blk.data(), ref.data(), ref.size());
      const std::string base = std::string(argv[2]) + "/" + in.name;
      FILE *f = std::fopen((base + ".blocks").c_str(), "wb");
      std::fwrite(blk.data(), 1, blk.size(), f);
      std::fclose(f);
      f = std::fopen((base + ".f32").c_str(), "wb");
      std::fwrite(ref.data(), 4, ref.size(), f);
      std::fclose(f);
    }
    std::printf("dumped %zu types\n", sizeof(kTypes) / sizeof(kTypes[0]));
    return 0;
  }

  vk::Gpu gpu;
  int fails = 0;
  const uint32_t E = 4, REC = 4608;
  for (uint32_t t : kTypes) {
    const ggml_ref::Info in = ggml_ref::info(t);
    for (uint32_t K : {2048u, 512u}) {
      const uint32_t N = K == 2048u ? 128u : 256u, lanes = K == 512u ? 16u : 32u;
      const uint64_t rb = ggml_ref::row_bytes(t, K);
      std::vector<uint8_t> w(rb * N * E);
      for (size_t o = 0; o < w.size(); o += in.bytes) random_block(t, &w[o], rng);
      std::vector<float> wf(size_t(N) * E * K);
      for (uint32_t r = 0; r < N * E; ++r) ggml_ref::dequant_row(t, &w[r * rb], &wf[size_t(r) * K], K);

      // Q8B records (FP32 scale per 32 values, INT8 codes at 512) and the same values as FP16 for gemm_iqh.
      const uint32_t R = 80; // records: verify uses 3 per expert, prefill 70 for expert 1 (two tiles)
      std::vector<uint8_t> rec(size_t(R) * REC, 0);
      std::vector<float> xf(size_t(R) * K);
      std::vector<uint16_t> xh(size_t(R) * K);
      std::uniform_int_distribution<int> cd(-127, 127);
      std::uniform_real_distribution<float> sd(0.002f, 0.02f);
      for (uint32_t r = 0; r < R; ++r) {
        float *s = reinterpret_cast<float *>(&rec[size_t(r) * REC]);
        int8_t *c = reinterpret_cast<int8_t *>(&rec[size_t(r) * REC + 512]);
        for (uint32_t b = 0; b < K / 32; ++b) s[b] = sd(rng);
        for (uint32_t k = 0; k < K; ++k) {
          c[k] = int8_t(cd(rng));
          xh[size_t(r) * K + k] = f2h(c[k] * s[k / 32]);
          xf[size_t(r) * K + k] = c[k] * s[k / 32]; // Q8B paths: exact record value
        }
      }
      auto refdot = [&](uint32_t e, uint32_t row, uint32_t r, bool half) {
        double a = 0;
        const float *wr = &wf[(size_t(e) * N + row) * K];
        for (uint32_t k = 0; k < K; ++k) a += double(wr[k]) * (half ? h2f(xh[size_t(r) * K + k]) : xf[size_t(r) * K + k]);
        return a;
      };
      auto report = [&](const char *kern, double maxAbs, double ref2, uint64_t n, double tol) {
        const double rel = maxAbs / std::sqrt(ref2 / double(n));
        const bool ok = rel < tol && std::isfinite(rel);
        fails += !ok;
        std::printf("%-8s K %4u %-9s rel %.2e %s\n", in.name, K, kern, rel, ok ? "OK" : "FAIL");
      };

      vk::Buffer W = gpu.alloc(w.size(), "w"), A = gpu.alloc(rec.size(), "rec"), X = gpu.alloc(xh.size() * 2, "x");
      gpu.upload(W, 0, w.data(), w.size());
      gpu.upload(A, 0, rec.data(), rec.size());
      gpu.upload(X, 0, xh.data(), xh.size() * 2);

      { // gemv_iq: slot s uses expert s and record s
        vk::Pipeline pp = gpu.pipeline("build/spv/gemv_iq.spv", sizeof(GemvIqPush), {lanes, t, 4u});
        uint32_t sel[E] = {0, 1, 2, 3};
        vk::Buffer S = gpu.alloc(sizeof sel, "sel"), O = gpu.alloc(size_t(E) * N * 4, "o");
        gpu.upload(S, 0, sel, sizeof sel);
        GemvIqPush p{W.address, A.address, O.address, S.address, K, N, uint32_t(rb), REC, N, 0};
        gpu.begin();
        gpu.dispatch(pp, p, N / (4 * (32 / lanes) * 4), E);
        gpu.submit_wait();
        std::vector<float> got(size_t(E) * N);
        gpu.download(O, 0, got.data(), got.size() * 4);
        double mx = 0, r2 = 0;
        for (uint32_t s = 0; s < E; ++s)
          for (uint32_t row = 0; row < N; ++row) {
            const double ref = refdot(s, row, s, false);
            mx = std::max(mx, std::fabs(ref - got[size_t(s) * N + row]));
            r2 += ref * ref;
          }
        report("gemv_iq", mx, r2, uint64_t(E) * N, 1e-4);
      }
      { // gemm_iq, verify mode: actExp = {0..3}, 3 records per expert (records 0..11 in expert order)
        vk::Pipeline pp = gpu.pipeline("build/spv/gemm_iq.spv", sizeof(GemmIqPush), {lanes, t, 0u, 8u});
        std::vector<uint32_t> act = {0, 1, 2, 3}, cnt(256, 0), off(256, 0);
        for (uint32_t e = 0; e < E; ++e) { cnt[e] = 3; off[e] = 3 * e; }
        vk::Buffer T = gpu.alloc(16, "t"), C = gpu.alloc(1024, "c"), F = gpu.alloc(1024, "f"), O = gpu.alloc(size_t(12) * N * 4, "o");
        gpu.upload(T, 0, act.data(), 16);
        gpu.upload(C, 0, cnt.data(), 1024);
        gpu.upload(F, 0, off.data(), 1024);
        GemmIqPush p{W.address, A.address, O.address, T.address, C.address, F.address, 0, K, N, uint32_t(rb), REC, N, 0, 0};
        gpu.begin();
        gpu.dispatch(pp, p, N / (4 * (32 / lanes)), E);
        gpu.submit_wait();
        std::vector<float> got(size_t(12) * N);
        gpu.download(O, 0, got.data(), got.size() * 4);
        double mx = 0, r2 = 0;
        for (uint32_t r = 0; r < 12; ++r)
          for (uint32_t row = 0; row < N; ++row) {
            const double ref = refdot(r / 3, row, r, false);
            mx = std::max(mx, std::fabs(ref - got[size_t(r) * N + row]));
            r2 += ref * ref;
          }
        report("gemm_iq", mx, r2, uint64_t(12) * N, 1e-4);
      }
      { // gemm_iqh: expert 0 gets 5 records, expert 1 gets 70 (two 64-record tiles), experts 2/3 one each
        vk::Pipeline pp = gpu.pipeline("build/spv/gemm_iqh.spv", sizeof(GemmIqhPush), {t, 0u});
        std::vector<uint32_t> cnt(256, 0), off(256, 0), tiles;
        cnt[0] = 5; cnt[1] = 70; cnt[2] = 1; cnt[3] = 1;
        for (uint32_t e = 1; e < 256; ++e) off[e] = off[e - 1] + cnt[e - 1];
        for (uint32_t e = 0; e < E; ++e)
          for (uint32_t ti = 0; ti * 64 < cnt[e]; ++ti) tiles.push_back((e << 16) | ti);
        const uint32_t nrec = off[3] + cnt[3];
        vk::Buffer T = gpu.alloc(tiles.size() * 4, "t"), C = gpu.alloc(1024, "c"), F = gpu.alloc(1024, "f"),
                   O = gpu.alloc(size_t(nrec) * N * 2, "o");
        gpu.upload(T, 0, tiles.data(), tiles.size() * 4);
        gpu.upload(C, 0, cnt.data(), 1024);
        gpu.upload(F, 0, off.data(), 1024);
        GemmIqhPush p{W.address, X.address, O.address, T.address, C.address, F.address, 0, K, N, uint32_t(rb), K, N, 0};
        gpu.begin();
        gpu.dispatch(pp, p, N / 128, uint32_t(tiles.size()));
        gpu.submit_wait();
        std::vector<uint16_t> got(size_t(nrec) * N);
        gpu.download(O, 0, got.data(), got.size() * 2);
        double mx = 0, r2 = 0;
        for (uint32_t e = 0; e < E; ++e)
          for (uint32_t i = 0; i < cnt[e]; ++i) {
            const uint32_t r = off[e] + i;
            for (uint32_t row = 0; row < N; ++row) {
              const double ref = refdot(e, row, r, true);
              mx = std::max(mx, std::fabs(ref - h2f(got[size_t(r) * N + row])));
              r2 += ref * ref;
            }
          }
        report("gemm_iqh", mx, r2, uint64_t(nrec) * N, 2e-2);
      }
    }
  }
  std::printf(fails ? "%d FAILED\n" : "all OK\n", fails);
  return fails ? 1 : 0;
}
