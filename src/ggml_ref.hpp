// CPU reference for the llama.cpp GGML tensor types shifter reads from GGUF files: block geometry and
// row dequantization, ported from ggml-quants.c (MIT License, Copyright (c) 2023-2024 The ggml authors).
// Used by the GGUF loader (dense weights, token embedding) and by the GPU kernel tests.
#pragma once
#include "ggml_tables.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ggml_ref {

enum Type : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
  Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30,
  MXFP4 = 39
};

struct Info {
  uint32_t qk = 0;   // weights per block (1 for plain float types)
  uint32_t bytes = 0; // bytes per block
  const char *name = "?";
  bool gpu = false;  // decodable by the GPU expert kernels (ggml_dec.glsl)
};

inline Info info(uint32_t t) {
  switch (t) {
  case F32: return {1, 4, "F32", false};
  case F16: return {1, 2, "F16", false};
  case BF16: return {1, 2, "BF16", false};
  case Q4_0: return {32, 18, "Q4_0", true};
  case Q4_1: return {32, 20, "Q4_1", true};
  case Q5_0: return {32, 22, "Q5_0", true};
  case Q5_1: return {32, 24, "Q5_1", true};
  case Q8_0: return {32, 34, "Q8_0", true};
  case Q2_K: return {256, 84, "Q2_K", true};
  case Q3_K: return {256, 110, "Q3_K", true};
  case Q4_K: return {256, 144, "Q4_K", true};
  case Q5_K: return {256, 176, "Q5_K", true};
  case Q6_K: return {256, 210, "Q6_K", true};
  case IQ2_XXS: return {256, 66, "IQ2_XXS", true};
  case IQ2_XS: return {256, 74, "IQ2_XS", true};
  case IQ3_XXS: return {256, 98, "IQ3_XXS", true};
  case IQ4_NL: return {32, 18, "IQ4_NL", true};
  case IQ3_S: return {256, 110, "IQ3_S", true};
  case IQ2_S: return {256, 82, "IQ2_S", true};
  case IQ4_XS: return {256, 136, "IQ4_XS", true};
  case IQ1_S: return {256, 50, "IQ1_S", true};
  case IQ1_M: return {256, 56, "IQ1_M", true};
  case MXFP4: return {32, 17, "MXFP4", true};
  default: return {};
  }
}

// Bytes of one row of K weights; 0 if the type is unknown or K is not a whole number of blocks.
inline uint64_t row_bytes(uint32_t t, uint64_t K) {
  const Info i = info(t);
  if (!i.qk || K % i.qk) return 0;
  return K / i.qk * i.bytes;
}

inline float h2f(const uint8_t *p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  float f;
  if (e == 0) f = std::ldexp(float(m), -24);
  else if (e == 31) f = m ? NAN : INFINITY;
  else f = std::ldexp(float(m | 1024u), int(e) - 25);
  return s ? -f : f;
}
inline uint16_t u16(const uint8_t *p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t u32(const uint8_t *p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline void scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m) {
  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
  else { d = uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)); m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}
inline float sgn(uint8_t signs, int j) { return (signs >> j) & 1 ? -1.f : 1.f; }

// Dequantize one block of info(t).qk weights.
inline void dequant_block(uint32_t t, const uint8_t *x, float *y) {
  using namespace ggml_tables;
  switch (t) {
  case Q4_0: {
    const float d = h2f(x);
    for (int j = 0; j < 16; ++j) { y[j] = d * ((x[2 + j] & 15) - 8); y[j + 16] = d * ((x[2 + j] >> 4) - 8); }
    return;
  }
  case Q4_1: {
    const float d = h2f(x), m = h2f(x + 2);
    for (int j = 0; j < 16; ++j) { y[j] = d * (x[4 + j] & 15) + m; y[j + 16] = d * (x[4 + j] >> 4) + m; }
    return;
  }
  case Q5_0: {
    const float d = h2f(x);
    const uint32_t qh = u32(x + 2);
    for (int j = 0; j < 16; ++j) {
      y[j] = d * (int((x[6 + j] & 15) | (((qh >> j) << 4) & 0x10)) - 16);
      y[j + 16] = d * (int((x[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16);
    }
    return;
  }
  case Q5_1: {
    const float d = h2f(x), m = h2f(x + 2);
    const uint32_t qh = u32(x + 4);
    for (int j = 0; j < 16; ++j) {
      y[j] = d * float((x[8 + j] & 15) | (((qh >> j) << 4) & 0x10)) + m;
      y[j + 16] = d * float((x[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) + m;
    }
    return;
  }
  case Q8_0: {
    const float d = h2f(x);
    for (int j = 0; j < 32; ++j) y[j] = d * float(int8_t(x[2 + j]));
    return;
  }
  case IQ4_NL: {
    const float d = h2f(x);
    for (int j = 0; j < 16; ++j) { y[j] = d * kvalues_iq4nl[x[2 + j] & 15]; y[j + 16] = d * kvalues_iq4nl[x[2 + j] >> 4]; }
    return;
  }
  case MXFP4: {
    const uint8_t e = x[0];
    uint32_t bits = e < 2 ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    float d;
    std::memcpy(&d, &bits, 4);
    for (int j = 0; j < 16; ++j) { y[j] = d * kvalues_fp4[x[1 + j] & 15]; y[j + 16] = d * kvalues_fp4[x[1 + j] >> 4]; }
    return;
  }
  case Q2_K: {
    const uint8_t *sc = x, *q = x + 16;
    const float d = h2f(x + 80), mn = h2f(x + 82);
    int is = 0;
    for (int n = 0; n < 256; n += 128, q += 32)
      for (int shift = 0; shift < 8; shift += 2) {
        uint8_t s = sc[is++];
        for (int l = 0; l < 16; ++l) *y++ = d * (s & 15) * ((q[l] >> shift) & 3) - mn * (s >> 4);
        s = sc[is++];
        for (int l = 0; l < 16; ++l) *y++ = d * (s & 15) * ((q[l + 16] >> shift) & 3) - mn * (s >> 4);
      }
    return;
  }
  case Q3_K: {
    const uint8_t *hm = x, *q = x + 32, *s = x + 96;
    const float d = h2f(x + 108);
    auto scale = [&](int i) { return int((i < 8 ? s[i] & 15 : s[i - 8] >> 4) | (((s[8 + (i & 3)] >> (2 * (i >> 2))) & 3) << 4)) - 32; };
    int is = 0;
    uint8_t m = 1;
    for (int n = 0; n < 256; n += 128, q += 32)
      for (int shift = 0; shift < 8; shift += 2, m <<= 1) {
        float dl = d * scale(is++);
        for (int l = 0; l < 16; ++l) *y++ = dl * (int((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
        dl = d * scale(is++);
        for (int l = 0; l < 16; ++l) *y++ = dl * (int((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
      }
    return;
  }
  case Q4_K: {
    const float d = h2f(x), mn = h2f(x + 2);
    const uint8_t *sc = x + 4, *q = x + 16;
    for (int is = 0; is < 8; is += 2, q += 32) {
      uint8_t s, m;
      scale_min_k4(is, sc, s, m);
      const float d1 = d * s, m1 = mn * m;
      scale_min_k4(is + 1, sc, s, m);
      const float d2 = d * s, m2 = mn * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 15) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
    }
    return;
  }
  case Q5_K: {
    const float d = h2f(x), mn = h2f(x + 2);
    const uint8_t *sc = x + 4, *qh = x + 16, *ql = x + 48;
    uint8_t u1 = 1, u2 = 2;
    for (int is = 0; is < 8; is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
      uint8_t s, m;
      scale_min_k4(is, sc, s, m);
      const float d1 = d * s, m1 = mn * m;
      scale_min_k4(is + 1, sc, s, m);
      const float d2 = d * s, m2 = mn * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 15) + (qh[l] & u1 ? 16 : 0)) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
    }
    return;
  }
  case Q6_K: {
    const uint8_t *ql = x, *qh = x + 128;
    const int8_t *sc = reinterpret_cast<const int8_t *>(x + 192);
    const float d = h2f(x + 208);
    for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8)
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        y[l] = d * sc[is] * (int((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32);
        y[l + 32] = d * sc[is + 2] * (int((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
        y[l + 64] = d * sc[is + 4] * (int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        y[l + 96] = d * sc[is + 6] * (int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
      }
    return;
  }
  case IQ2_XXS: {
    const float d = h2f(x);
    for (int ib = 0; ib < 8; ++ib) {
      const uint32_t a0 = u32(x + 2 + 8 * ib), a1 = u32(x + 6 + 8 * ib);
      const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = iq2xxs_grid[(a0 >> (8 * l)) & 255];
        const uint8_t s = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
        for (int j = 0; j < 8; ++j) *y++ = db * float((g >> (8 * j)) & 255) * sgn(s, j);
      }
    }
    return;
  }
  case IQ2_XS: {
    const float d = h2f(x);
    for (int ib = 0; ib < 8; ++ib) {
      const uint8_t sc = x[66 + ib];
      const float db[2] = {d * (0.5f + (sc & 15)) * 0.25f, d * (0.5f + (sc >> 4)) * 0.25f};
      for (int l = 0; l < 4; ++l) {
        const uint16_t q = u16(x + 2 + 2 * (4 * ib + l));
        const uint64_t g = iq2xs_grid[q & 511];
        const uint8_t s = ksigns_iq2xs[q >> 9];
        for (int j = 0; j < 8; ++j) *y++ = db[l / 2] * float((g >> (8 * j)) & 255) * sgn(s, j);
      }
    }
    return;
  }
  case IQ2_S: {
    const float d = h2f(x);
    const uint8_t *qs = x + 2, *signs = x + 34, *qh = x + 66, *sc = x + 74;
    for (int ib = 0; ib < 8; ++ib, qs += 4, signs += 4) {
      const float db[2] = {d * (0.5f + (sc[ib] & 15)) * 0.25f, d * (0.5f + (sc[ib] >> 4)) * 0.25f};
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
        for (int j = 0; j < 8; ++j) *y++ = db[l / 2] * float((g >> (8 * j)) & 255) * sgn(signs[l], j);
      }
    }
    return;
  }
  case IQ3_XXS: {
    const float d = h2f(x);
    const uint8_t *qs = x + 2;
    for (int ib = 0; ib < 8; ++ib, qs += 8) {
      const uint32_t aux = u32(x + 66 + 4 * ib);
      const float db = d * (0.5f + (aux >> 28)) * 0.5f;
      for (int l = 0; l < 4; ++l, y += 8) {
        const uint8_t s = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const uint32_t g1 = iq3xxs_grid[qs[2 * l]], g2 = iq3xxs_grid[qs[2 * l + 1]];
        for (int j = 0; j < 4; ++j) {
          y[j] = db * float((g1 >> (8 * j)) & 255) * sgn(s, j);
          y[j + 4] = db * float((g2 >> (8 * j)) & 255) * sgn(s, j + 4);
        }
      }
    }
    return;
  }
  case IQ3_S: {
    const float d = h2f(x);
    const uint8_t *qs = x + 2, *qh = x + 66, *signs = x + 74, *sc = x + 106;
    for (int ib = 0; ib < 8; ib += 2, qh += 2) {
      const float dbs[2] = {d * (1 + 2 * (sc[ib / 2] & 15)), d * (1 + 2 * (sc[ib / 2] >> 4))};
      for (int half = 0; half < 2; ++half, qs += 8, signs += 4)
        for (int l = 0; l < 4; ++l, y += 8) {
          const uint32_t g1 = iq3s_grid[qs[2 * l] | ((qh[half] << (8 - 2 * l)) & 256)];
          const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)];
          for (int j = 0; j < 4; ++j) {
            y[j] = dbs[half] * float((g1 >> (8 * j)) & 255) * sgn(signs[l], j);
            y[j + 4] = dbs[half] * float((g2 >> (8 * j)) & 255) * sgn(signs[l], j + 4);
          }
        }
    }
    return;
  }
  case IQ1_S: { // d, qs[32], qh[8] (uint16)
    const float d = h2f(x);
    for (int ib = 0; ib < 8; ++ib) {
      const uint32_t qh = u16(x + 34 + 2 * ib);
      const float dl = d * (2 * ((qh >> 12) & 7) + 1);
      const float delta = qh & 0x8000 ? -0.125f : 0.125f;
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = iq1s_grid[x[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
        for (int j = 0; j < 8; ++j) *y++ = dl * (float(int8_t((g >> (8 * j)) & 255)) + delta);
      }
    }
    return;
  }
  case IQ1_M: { // qs[32], qh[16], scales[8] (uint16 x4: 3-bit sub-block scales + fp16 block scale in the top nibbles)
    uint16_t sc[4];
    for (int i = 0; i < 4; ++i) sc[i] = u16(x + 48 + 2 * i);
    const uint16_t su = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    uint8_t sb[2] = {uint8_t(su & 255), uint8_t(su >> 8)};
    const float d = h2f(sb);
    for (int ib = 0; ib < 8; ++ib) {
      const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
      const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
      const uint8_t *qs = x + 4 * ib, *qh = x + 32 + 2 * ib;
      const uint32_t idx[4] = {uint32_t(qs[0] | ((qh[0] << 8) & 0x700)), uint32_t(qs[1] | ((qh[0] << 4) & 0x700)),
                               uint32_t(qs[2] | ((qh[1] << 8) & 0x700)), uint32_t(qs[3] | ((qh[1] << 4) & 0x700))};
      const float delta[4] = {qh[0] & 0x08 ? -0.125f : 0.125f, qh[0] & 0x80 ? -0.125f : 0.125f,
                              qh[1] & 0x08 ? -0.125f : 0.125f, qh[1] & 0x80 ? -0.125f : 0.125f};
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = iq1s_grid[idx[l]];
        const float dl = l < 2 ? dl1 : dl2;
        for (int j = 0; j < 8; ++j) *y++ = dl * (float(int8_t((g >> (8 * j)) & 255)) + delta[l]);
      }
    }
    return;
  }
  case IQ4_XS: {
    const float d = h2f(x);
    const uint16_t sh = u16(x + 2);
    const uint8_t *sl = x + 4, *qs = x + 8;
    for (int ib = 0; ib < 8; ++ib, qs += 16, y += 32) {
      const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
      const float dl = d * (ls - 32);
      for (int j = 0; j < 16; ++j) { y[j] = dl * kvalues_iq4nl[qs[j] & 15]; y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4]; }
    }
    return;
  }
  default: throw std::runtime_error("ggml_ref: no dequantizer for ggml type " + std::to_string(t));
  }
}

// Dequantize a row of K weights (K a multiple of the block size).
inline void dequant_row(uint32_t t, const uint8_t *x, float *y, uint64_t K) {
  switch (t) {
  case F32: std::memcpy(y, x, K * 4); return;
  case F16: for (uint64_t i = 0; i < K; ++i) y[i] = h2f(x + 2 * i); return;
  case BF16:
    for (uint64_t i = 0; i < K; ++i) { uint32_t u = uint32_t(u16(x + 2 * i)) << 16; std::memcpy(&y[i], &u, 4); }
    return;
  default: {
    const Info in = info(t);
    if (!in.qk || K % in.qk) throw std::runtime_error("ggml_ref: bad row for ggml type " + std::to_string(t));
    for (uint64_t b = 0; b < K / in.qk; ++b) dequant_block(t, x + b * in.bytes, y + b * in.qk);
  }
  }
}

} // namespace ggml_ref
