// gemv_iq.comp against llama.cpp's reference dequantization (dequantize_row_iq2_s / iq3_xxs / iq3_s), on
// real expert tensors of a GGUF file, plus decode-shaped timing (8 experts of one projection).
// bench_gemm_iq: grouped IQ GEMM (prefill) speed and correctness on real GGUF experts.
#include "../src/vk.hpp"
#include "iq_ref_tables.h"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct GemvIqPush { uint64_t w, a8, out, sel; uint32_t K, rowsPerExpert, rowBytes, a8Stride, outStride, outOff; };
struct T { uint32_t type; std::vector<uint64_t> dims; const uint8_t *data; };

static float h2f(uint16_t h) {
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, u;
  if (e == 0) { float f = std::ldexp(float(m), -24); return s ? -f : f; }
  if (e == 31) u = (s << 31) | 0x7F800000u | (m << 13);
  else u = (s << 31) | ((e + 112) << 23) | (m << 13);
  float f; std::memcpy(&f, &u, 4); return f;
}
static uint32_t blk_bytes(uint32_t t) { return t == 22 ? 82 : t == 18 ? 98 : t == 21 ? 110 : 0; }
static uint32_t kern(uint32_t t) { return t; } // kernels are specialized on the ggml type id

// Reference dequantization of one row of K weights (ggml-quants.c).
static void dequant(uint32_t type, const uint8_t *x, float *y, uint32_t K) {
  for (uint32_t b = 0; b < K / 256; ++b, x += blk_bytes(type)) {
    uint16_t dh; std::memcpy(&dh, x, 2);
    const float d = h2f(dh);
    if (type == 22) {
      const uint8_t *qs = x + 2, *qh = x + 66, *sc = x + 74, *signs = qs + 32;
      for (int ib = 0; ib < 8; ++ib) {
        float db[2] = {d * (0.5f + (sc[ib] & 15)) * 0.25f, d * (0.5f + (sc[ib] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
          const uint8_t *g = (const uint8_t *)(iq2s_grid + (qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)));
          for (int j = 0; j < 8; ++j) *y++ = db[l / 2] * g[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
        }
        qs += 4; signs += 4;
      }
    } else if (type == 18) {
      const uint8_t *qs = x + 2, *ss = x + 66;
      for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux; std::memcpy(&aux, ss + 4 * ib, 4);
        const float db = d * (0.5f + (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
          const uint8_t s = ksigns_iq2xs[(aux >> 7 * l) & 127];
          const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l]), *g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
          for (int j = 0; j < 4; ++j) {
            y[j] = db * g1[j] * (s & kmask_iq2xs[j] ? -1.f : 1.f);
            y[j + 4] = db * g2[j] * (s & kmask_iq2xs[j + 4] ? -1.f : 1.f);
          }
          y += 8;
        }
        qs += 8;
      }
    } else {
      const uint8_t *qs = x + 2, *qh = x + 66, *signs = x + 74, *sc = x + 106;
      for (int ib = 0; ib < 8; ib += 2) {
        const float db1 = d * (1 + 2 * (sc[ib / 2] & 15)), db2 = d * (1 + 2 * (sc[ib / 2] >> 4));
        for (int half = 0; half < 2; ++half) {
          const float db = half ? db2 : db1;
          for (int l = 0; l < 4; ++l) {
            const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2 * l] | ((qh[half] << (8 - 2 * l)) & 256)));
            const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; ++j) {
              y[j] = db * g1[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
              y[j + 4] = db * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
          }
          qs += 8; signs += 4;
        }
        qh += 2;
      }
    }
  }
}

static std::map<std::string, T> read_gguf(const std::string &first) {
  std::map<std::string, T> out;
  std::vector<std::string> files{first};
  auto pos = first.find("-00001-of-");
  if (pos != std::string::npos) {
    int n = std::atoi(first.c_str() + pos + 10);
    for (int i = 2; i <= n; ++i) {
      char b[16]; std::snprintf(b, sizeof b, "%05d", i);
      std::string f = first; f.replace(pos + 1, 5, b); files.push_back(f);
    }
  }
  for (auto &fn : files) {
    int fd = open(fn.c_str(), O_RDONLY); struct stat sb; fstat(fd, &sb);
    const uint8_t *base = (const uint8_t *)mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    size_t off = 8;
    auto u32 = [&] { uint32_t v; std::memcpy(&v, base + off, 4); off += 4; return v; };
    auto u64 = [&] { uint64_t v; std::memcpy(&v, base + off, 8); off += 8; return v; };
    auto str = [&] { uint64_t n = u64(); std::string s((const char *)base + off, n); off += n; return s; };
    uint64_t nt = u64(), nkv = u64();
    static const uint32_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    std::function<void(uint32_t)> skip = [&](uint32_t t) {
      if (t == 8) { str(); return; }
      if (t == 9) { uint32_t at = u32(); uint64_t n = u64(); if (at == 8 || at == 9) for (uint64_t i = 0; i < n; ++i) skip(at); else off += n * sz[at]; return; }
      off += sz[t];
    };
    uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) { std::string k = str(); uint32_t t = u32(); if (k == "general.alignment") align = u32(); else skip(t); }
    std::vector<std::pair<std::string, std::pair<T, uint64_t>>> loc;
    for (uint64_t i = 0; i < nt; ++i) {
      std::string name = str(); T t; uint32_t nd = u32();
      for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(u64());
      t.type = u32(); uint64_t rel = u64(); loc.push_back({name, {t, rel}});
    }
    size_t ds = (off + align - 1) / align * align;
    for (auto &[n, tr] : loc) { tr.first.data = base + ds + tr.second; out[n] = tr.first; }
  }
  return out;
}
struct GemmIqPush { uint64_t w, a8, out, tiles, cnt, off, tok; uint32_t K, rowsPerExpert, rowBytes, a8Stride, outStride, outOff, tm; };

struct GemmIqhPush { uint64_t w, x, y, tiles, cnt, off, tok; uint32_t K, rowsPerExpert, rowBytes, xStride, yStride, yColOff; };
static uint16_t f2h(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000u; int e = int((u >> 23) & 255u) - 112; uint32_t m = u & 0x7FFFFFu;
  if (e <= 0) return uint16_t(s);
  uint32_t h = s | (uint32_t(e) << 10) | (m >> 13);
  if (m & 0x1000u) ++h;
  return uint16_t(h);
}
static uint32_t envu(const char *n, uint32_t d) { const char *v = std::getenv(n); return v ? uint32_t(std::atoi(v)) : d; }

int main(int argc, char **argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: bench_gemm_iq MODEL.gguf [tensor ...]  env NR NT REP SPV\n"); return 2; }
  auto ts = read_gguf(argv[1]);
  std::vector<std::string> names;
  for (int i = 2; i < argc; ++i) names.push_back(argv[i]);
  if (names.empty()) names = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.30.ffn_down_exps.weight"};
  const uint32_t NR = envu("NR", 64), NT = envu("NT", 8), REP = envu("REP", 8), TM = 64;
  const std::string spv = std::getenv("SPV") ? std::getenv("SPV") : "build/spv/gemm_iq.spv";
  vk::Gpu gpu;
  int fails = 0;
  std::mt19937 rng(7);
  for (auto &nm : names) {
    auto it = ts.find(nm);
    if (it == ts.end()) { std::printf("%s: missing\n", nm.c_str()); ++fails; continue; }
    const T &t = it->second;
    const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]), E = uint32_t(t.dims[2]);
    const uint32_t rb = K / 256 * blk_bytes(t.type);
    const uint64_t bytes = uint64_t(rb) * N * E;
    vk::Buffer W = gpu.alloc(bytes, "w");
    gpu.upload(W, 0, t.data, bytes);
    const uint32_t REC = 4608, NE = std::min(envu("NE", 8), E), R = NE * NR;
    std::vector<uint32_t> sel(NE);
    { const uint32_t s8[8] = {0, 3, 17, 64, 100, 128, 200, E - 1}; for (uint32_t i = 0; i < NE; ++i) sel[i] = NE <= 8 ? s8[i] : i; }
    std::vector<uint8_t> recs(size_t(R) * REC, 0);
    std::uniform_int_distribution<int> cd(-127, 127);
    std::uniform_real_distribution<float> sd(0.001f, 0.05f);
    for (uint32_t r = 0; r < R; ++r) {
      float *sc = reinterpret_cast<float *>(&recs[size_t(r) * REC]);
      for (uint32_t b = 0; b < K / 32; ++b) sc[b] = sd(rng);
      int8_t *c = reinterpret_cast<int8_t *>(&recs[size_t(r) * REC + 512]);
      for (uint32_t k = 0; k < K; ++k) c[k] = int8_t(cd(rng));
    }
    std::vector<uint32_t> cnt(256, 0), off(256, 0), tiles;
    for (uint32_t s = 0; s < NE; ++s) cnt[sel[s]] = NR;
    for (uint32_t e = 0, o = 0; e < 256; ++e) { off[e] = o; o += cnt[e]; }
    for (uint32_t e = 0; e < 256; ++e)
      for (uint32_t ti = 0; ti * TM < cnt[e]; ++ti) tiles.push_back((e << 16) | ti);
    vk::Buffer A = gpu.alloc(recs.size(), "a8"), O = gpu.alloc(uint64_t(R) * N * 4, "out");
    vk::Buffer C = gpu.alloc(1024, "cnt"), F = gpu.alloc(1024, "off"), Tl = gpu.alloc(tiles.size() * 4, "tiles");
    gpu.upload(A, 0, recs.data(), recs.size());
    gpu.upload(C, 0, cnt.data(), 1024);
    gpu.upload(F, 0, off.data(), 1024);
    gpu.upload(Tl, 0, tiles.data(), tiles.size() * 4);
    if (envu("WMMA", 0)) {
      // FP16 activations = the record values, FP16 out.
      std::vector<uint16_t> xh(size_t(R) * K);
      std::vector<float> xf(size_t(R) * K);
      for (uint32_t r = 0; r < R; ++r) {
        const float *sc = reinterpret_cast<const float *>(&recs[size_t(r) * REC]);
        const int8_t *c = reinterpret_cast<const int8_t *>(&recs[size_t(r) * REC + 512]);
        for (uint32_t k = 0; k < K; ++k) {
          xh[size_t(r) * K + k] = f2h(c[k] * sc[k / 32]);
          xf[size_t(r) * K + k] = h2f(xh[size_t(r) * K + k]);
        }
      }
      vk::Buffer X = gpu.alloc(xh.size() * 2, "x"), Y = gpu.alloc(uint64_t(R) * N * 2, "y");
      gpu.upload(X, 0, xh.data(), xh.size() * 2);
      vk::Pipeline ph = gpu.pipeline(std::getenv("SPVH") ? std::getenv("SPVH") : "build/spv/gemm_iqh.spv", sizeof(GemmIqhPush), {kern(t.type), 0u});
      GemmIqhPush q{W.address, X.address, Y.address, Tl.address, C.address, F.address, 0, K, N, rb, K, N, 0};
      auto runh = [&](int reps) {
        gpu.begin(); gpu.write_ts(0);
        for (int r = 0; r < reps; ++r) { gpu.dispatch(ph, q, N / 128, uint32_t(tiles.size())); gpu.barrier(); }
        gpu.write_ts(1); gpu.submit_wait();
        return gpu.read_ts(2)[1] / 1e3 / reps;
      };
      runh(1);
      std::vector<uint16_t> yh(size_t(R) * N);
      gpu.download(Y, 0, yh.data(), yh.size() * 2);
      std::vector<float> row(K);
      double maxAbs = 0, ref2 = 0; uint64_t nref = 0;
      for (uint32_t s2 = 0; s2 < NE; ++s2)
        for (uint32_t j : {0u, NR - 1u}) {
          uint32_t rr = off[sel[s2]] + j;
          for (uint32_t r = 0; r < N; r += 7) {
            dequant(t.type, t.data + (uint64_t(sel[s2]) * N + r) * rb, row.data(), K);
            double acc = 0;
            for (uint32_t k = 0; k < K; ++k) acc += double(row[k]) * xf[size_t(rr) * K + k];
            maxAbs = std::max(maxAbs, std::fabs(acc - h2f(yh[size_t(rr) * N + r])));
            ref2 += acc * acc; ++nref;
          }
        }
      double rel = maxAbs / std::sqrt(ref2 / nref);
      double us = 1e9;
      for (int i = 0; i < 5; ++i) us = std::min(us, runh(20));
      bool ok = rel < 2e-2;
      fails += !ok;
      std::printf("%-28s type %2u K %4u N %4u NE %3u NR %4u WMMA: rel %.1e %s | %8.1f us, %6.1f GMAC/s\n", nm.c_str(), t.type, K, N, NE, NR,
                  rel, ok ? "OK" : "FAIL", us, double(R) * N * K / us / 1e3);
      continue;
    }
    const uint32_t lanes = K == 512 ? 16 : 32, perWg = 4 * (32 / lanes) * REP;
    vk::Pipeline pp = gpu.pipeline(spv, sizeof(GemmIqPush), {lanes, kern(t.type), 0u, NT, REP});
    GemmIqPush p{W.address, A.address, O.address, Tl.address, C.address, F.address, 0, K, N, rb, REC, N, 0, TM};
    auto run = [&](int reps) {
      gpu.begin(); gpu.write_ts(0);
      for (int r = 0; r < reps; ++r) { gpu.dispatch(pp, p, N / perWg, uint32_t(tiles.size())); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      return gpu.read_ts(2)[1] / 1e3 / reps;
    };
    run(1);
    std::vector<float> got(size_t(R) * N);
    gpu.download(O, 0, got.data(), got.size() * 4);
    std::vector<float> row(K);
    double maxAbs = 0, ref2 = 0; uint64_t nref = 0;
    for (uint32_t s = 0; s < NE; ++s)
      for (uint32_t j : {0u, NR - 1u}) {
        uint32_t rr = off[sel[s]] + j;
        const float *sc = reinterpret_cast<const float *>(&recs[size_t(rr) * REC]);
        const int8_t *c = reinterpret_cast<const int8_t *>(&recs[size_t(rr) * REC + 512]);
        for (uint32_t r = 0; r < N; r += 7) {
          dequant(t.type, t.data + (uint64_t(sel[s]) * N + r) * rb, row.data(), K);
          double acc = 0;
          for (uint32_t k = 0; k < K; ++k) acc += double(row[k]) * c[k] * sc[k / 32];
          maxAbs = std::max(maxAbs, std::fabs(acc - got[size_t(rr) * N + r]));
          ref2 += acc * acc; ++nref;
        }
      }
    double rel = maxAbs / std::sqrt(ref2 / nref);
    double us = 1e9;
    for (int i = 0; i < 5; ++i) us = std::min(us, run(20));
    bool ok = rel < 1e-3;
    fails += !ok;
    double gmac = double(R) * N * K / us / 1e3;
    std::printf("%-28s type %2u K %4u N %4u NR %4u NT %2u REP %2u: rel %.1e %s | %8.1f us, %6.1f GMAC/s\n", nm.c_str(), t.type, K,
                N, NR, NT, REP, rel, ok ? "OK" : "FAIL", us, gmac);
  }
  return fails ? 1 : 0;
}
