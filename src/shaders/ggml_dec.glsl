// Generic decoder of llama.cpp GGML weight blocks for the GGUF expert kernels (block layouts and math from
// ggml-common.h / ggml-quants.c, MIT License, Copyright (c) 2023-2024 The ggml authors).
// The including shader defines `TYPE` (a specialization constant holding the ggml type id) before this file.
// dec32(block, j, ...) decodes the j-th 32-weight sub-block of a block into eight words of signed INT8
// values q (four per word, weight order), and per 16-weight half h a float scale a_h and offset m_h:
//   weight[k] = a_h * q[k] - m_h,   h = k / 16.
// HAS_OFF is false for the symmetric types (m_h = 0), so dot-product kernels can skip the offset term.
// grid_load() fills the shared lookup table (i-quant grids, 4-bit value tables) before use.
#include "iq_tables.glsl"

const uint QK = (TYPE == 2u || TYPE == 3u || TYPE == 6u || TYPE == 7u || TYPE == 8u || TYPE == 20u || TYPE == 39u) ? 32u : 256u;
const uint BLK = TYPE == 2u ? 18u : TYPE == 3u ? 20u : TYPE == 6u ? 22u : TYPE == 7u ? 24u : TYPE == 8u ? 34u :
                 TYPE == 10u ? 84u : TYPE == 11u ? 110u : TYPE == 12u ? 144u : TYPE == 13u ? 176u : TYPE == 14u ? 210u :
                 TYPE == 16u ? 66u : TYPE == 17u ? 74u : TYPE == 18u ? 98u : TYPE == 20u ? 18u : TYPE == 21u ? 110u :
                 TYPE == 22u ? 82u : TYPE == 23u ? 136u : TYPE == 39u ? 17u : TYPE == 19u ? 50u : TYPE == 29u ? 56u : 0u;
const uint SPB = QK / 32u; // 32-weight sub-blocks per block
const bool HAS_OFF = TYPE == 2u || TYPE == 3u || TYPE == 6u || TYPE == 7u || TYPE == 10u || TYPE == 11u ||
                     TYPE == 12u || TYPE == 13u || TYPE == 14u;
const uint GRID_N = TYPE == 16u ? 512u : TYPE == 17u ? 1024u : (TYPE == 22u || TYPE == 19u || TYPE == 29u) ? 2048u : TYPE == 18u ? 256u :
                    TYPE == 21u ? 512u : (TYPE == 20u || TYPE == 23u || TYPE == 39u) ? 4u : 1u;
shared uint grid[GRID_N];

void grid_load(uint tid, uint nthr) {
  for (uint i = tid; i < GRID_N; i += nthr)
    grid[i] = TYPE == 16u ? IQ2XXS_GRID[i] : TYPE == 17u ? IQ2XS_GRID[i] : TYPE == 22u ? IQ2S_GRID[i] :
              TYPE == 18u ? IQ3XXS_GRID[i] : TYPE == 21u ? IQ3S_GRID[i] : (TYPE == 19u || TYPE == 29u) ? IQ1S_GRID[i] : TYPE == 39u ? KVALUES_FP4[i] :
              (TYPE == 20u || TYPE == 23u) ? KVALUES_IQ4NL[i] : 0u;
}

uint ld8(uint64_t a) { return uint(U8(a).v[0]); }
uint ld16(uint64_t a) { return uint(U16(a).v[0]); } // a 2-byte aligned
uint ld32(uint64_t a) { return uint(U16(a).v[0]) | (uint(U16(a + 2u).v[0]) << 16); } // a 2-byte aligned
uint ld32b(uint64_t a) { return ld8(a) | (ld8(a + 1u) << 8) | (ld8(a + 2u) << 16) | (ld8(a + 3u) << 24); }
float ldh(uint64_t a) { return unpackHalf2x16(ld16(a)).x; }

// Four sign bits -> negate the matching bytes (grid bytes are small positives, so no carry leaves a byte).
uint apply_sign(uint w, uint nib) {
  uint m = ((nib * 0x00204081u) & 0x01010101u) * 0xFFu;
  return (w ^ m) + (m & 0x01010101u);
}
uint ksign(uint i) { return i | ((bitCount(i) & 1u) << 7); }
// Four nibbles (one per byte, values 0..15) -> the 4-bit value table bytes held in grid[0..3].
uint lut4(uint n) {
  uint r = 0u;
  [[unroll]] for (uint b = 0; b < 4u; ++b) {
    uint i = (n >> (8u * b)) & 15u;
    r |= ((grid[i >> 2] >> (8u * (i & 3u))) & 0xFFu) << (8u * b);
  }
  return r;
}
// Bits 0..3 of x -> bit 0 of bytes 0..3.
uint spread4(uint x) { return (x & 1u) | ((x & 2u) << 7) | ((x & 4u) << 14) | ((x & 8u) << 21); }
// IQ1 grid values v = g + 1 (0..2, one per byte) -> INT8 codes 8*g + 8*delta = 8*v + c, c = -7 (delta +1/8) or -9
// (delta -1/8). With the scale dl/8 the weight dl * (g + delta) is exact, so IQ1 stays a symmetric type.
// k = c + 16 (9 or 7) keeps 8*v + k in 7..25, then 16 is taken from every byte without borrows between bytes.
uint iq1_codes(uint v4, uint k) {
  uint w = v4 * 8u + k * 0x01010101u;
  return ((w | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
}
void scale_min_k4(uint j, uint64_t q, out uint d, out uint m) {
  if (j < 4u) {
    d = ld8(q + j) & 63u;
    m = ld8(q + j + 4u) & 63u;
  } else {
    d = (ld8(q + j + 4u) & 15u) | ((ld8(q + j - 4u) >> 6) << 4);
    m = (ld8(q + j + 4u) >> 4) | ((ld8(q + j) >> 6) << 4);
  }
}

void dec32(uint64_t base, uint j, out uint wq[8], out float a0, out float a1, out float m0, out float m1) {
  m0 = 0.0;
  m1 = 0.0;
  if (TYPE == 2u || TYPE == 3u || TYPE == 6u || TYPE == 7u || TYPE == 8u || TYPE == 20u || TYPE == 39u) {
    // 32-weight blocks: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4
    float d;
    if (TYPE == 39u) {
      uint e = ld8(base);
      d = uintBitsToFloat(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
    } else {
      d = ldh(base);
    }
    a0 = a1 = d;
    if (TYPE == 8u) {
      [[unroll]] for (uint i = 0; i < 8u; ++i) wq[i] = ld32(base + 2u + 4u * i);
    } else {
      const uint qoff = TYPE == 2u || TYPE == 20u ? 2u : TYPE == 3u ? 4u : TYPE == 6u ? 6u : TYPE == 7u ? 8u : 1u;
      uint qh = TYPE == 6u ? ld32(base + 2u) : TYPE == 7u ? ld32(base + 4u) : 0u;
      [[unroll]] for (uint i = 0; i < 4u; ++i) {
        uint w = TYPE == 39u ? ld32b(base + qoff + 4u * i) : ld32(base + qoff + 4u * i);
        uint lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
        if (TYPE == 6u || TYPE == 7u) {
          lo |= spread4(qh >> (4u * i)) << 4;
          hi |= spread4(qh >> (16u + 4u * i)) << 4;
        }
        if (TYPE == 20u || TYPE == 39u) {
          lo = lut4(lo);
          hi = lut4(hi);
        }
        wq[i] = lo;
        wq[4u + i] = hi;
      }
      if (TYPE == 2u) m0 = m1 = 8.0 * d;
      else if (TYPE == 6u) m0 = m1 = 16.0 * d;
      else if (TYPE == 3u || TYPE == 7u) m0 = m1 = -ldh(base + 2u);
    }
  } else if (TYPE == 10u) { // Q2_K: scales[16], qs[64], d, dmin
    uint n = j >> 2, jj = j & 3u;
    uint64_t q = base + 16u + 32u * n;
    [[unroll]] for (uint i = 0; i < 8u; ++i) wq[i] = (ld32(q + 4u * i) >> (2u * jj)) & 0x03030303u;
    uint s0 = ld8(base + 8u * n + 2u * jj), s1 = ld8(base + 8u * n + 2u * jj + 1u);
    float d = ldh(base + 80u), dm = ldh(base + 82u);
    a0 = d * float(s0 & 15u);
    a1 = d * float(s1 & 15u);
    m0 = dm * float(s0 >> 4);
    m1 = dm * float(s1 >> 4);
  } else if (TYPE == 11u) { // Q3_K: hmask[32], qs[64], scales[12], d
    uint n = j >> 2, jj = j & 3u, hb = 4u * n + jj;
    uint64_t q = base + 32u + 32u * n;
    [[unroll]] for (uint i = 0; i < 8u; ++i)
      wq[i] = ((ld32(q + 4u * i) >> (2u * jj)) & 0x03030303u) | (((ld32(base + 4u * i) >> hb) & 0x01010101u) << 2);
    float d = ldh(base + 108u);
    uint i0 = 8u * n + 2u * jj;
    int sc[2];
    [[unroll]] for (uint h = 0; h < 2u; ++h) {
      uint i = i0 + h;
      uint lo = i < 8u ? (ld8(base + 96u + i) & 15u) : (ld8(base + 96u + i - 8u) >> 4);
      uint hi = (ld8(base + 104u + (i & 3u)) >> (2u * (i >> 2))) & 3u;
      sc[h] = int(lo | (hi << 4)) - 32;
    }
    a0 = d * float(sc[0]);
    a1 = d * float(sc[1]);
    m0 = 4.0 * a0;
    m1 = 4.0 * a1;
  } else if (TYPE == 12u || TYPE == 13u) { // Q4_K: d, dmin, scales[12], qs[128]; Q5_K adds qh[32] before qs
    uint s, mn;
    scale_min_k4(j, base + 4u, s, mn);
    float d = ldh(base), dm = ldh(base + 2u);
    a0 = a1 = d * float(s);
    m0 = m1 = dm * float(mn);
    uint64_t q = base + (TYPE == 12u ? 16u : 48u) + 32u * (j >> 1);
    uint sh = 4u * (j & 1u);
    [[unroll]] for (uint i = 0; i < 8u; ++i) {
      uint v = (ld32(q + 4u * i) >> sh) & 0x0F0F0F0Fu;
      if (TYPE == 13u) v |= ((ld32(base + 16u + 4u * i) >> j) & 0x01010101u) << 4;
      wq[i] = v;
    }
  } else if (TYPE == 14u) { // Q6_K: ql[128], qh[64], scales[16] (int8), d
    uint n = j >> 2, part = j & 3u;
    uint64_t ql = base + 64u * n + 32u * (part & 1u), qh = base + 128u + 32u * n;
    uint sh = part >= 2u ? 4u : 0u;
    [[unroll]] for (uint i = 0; i < 8u; ++i)
      wq[i] = ((ld32(ql + 4u * i) >> sh) & 0x0F0F0F0Fu) | (((ld32(qh + 4u * i) >> (2u * part)) & 0x03030303u) << 4);
    float d = ldh(base + 208u);
    uint sb = 192u + 8u * n + 2u * part;
    a0 = d * float(int(ld8(base + sb) << 24) >> 24);
    a1 = d * float(int(ld8(base + sb + 1u) << 24) >> 24);
    m0 = 32.0 * a0;
    m1 = 32.0 * a1;
  } else if (TYPE == 16u) { // IQ2_XXS: d, qs[32] (uint16)
    uint q = ld32(base + 2u + 8u * j), aux = ld32(base + 6u + 8u * j);
    [[unroll]] for (uint l = 0; l < 4u; ++l) {
      uint idx = (q >> (8u * l)) & 0xFFu, sb = ksign((aux >> (7u * l)) & 127u);
      wq[2u * l] = apply_sign(grid[2u * idx], sb & 15u);
      wq[2u * l + 1u] = apply_sign(grid[2u * idx + 1u], sb >> 4);
    }
    a0 = a1 = ldh(base) * 0.125 * float(2u * (aux >> 28) + 1u);
  } else if (TYPE == 17u) { // IQ2_XS: d, qs[32] (uint16: 9-bit grid index, 7-bit sign index), scales[8]
    [[unroll]] for (uint l = 0; l < 4u; ++l) {
      uint q = ld16(base + 2u + 2u * (4u * j + l));
      uint idx = q & 511u, sb = ksign(q >> 9);
      wq[2u * l] = apply_sign(grid[2u * idx], sb & 15u);
      wq[2u * l + 1u] = apply_sign(grid[2u * idx + 1u], sb >> 4);
    }
    uint sc = ld8(base + 66u + j);
    float d = ldh(base) * 0.125;
    a0 = d * float(2u * (sc & 15u) + 1u);
    a1 = d * float(2u * (sc >> 4) + 1u);
  } else if (TYPE == 22u) { // IQ2_S: d, qs[32], signs[32], qh[8], scales[8]
    uint q = ld32(base + 2u + 4u * j), sg = ld32(base + 34u + 4u * j);
    uint qh = ld8(base + 66u + j), sc = ld8(base + 74u + j);
    [[unroll]] for (uint l = 0; l < 4u; ++l) {
      uint idx = ((q >> (8u * l)) & 0xFFu) | ((qh << (8u - 2u * l)) & 0x300u);
      uint sb = (sg >> (8u * l)) & 0xFFu;
      wq[2u * l] = apply_sign(grid[2u * idx], sb & 15u);
      wq[2u * l + 1u] = apply_sign(grid[2u * idx + 1u], sb >> 4);
    }
    float d = ldh(base) * 0.125;
    a0 = d * float(2u * (sc & 15u) + 1u);
    a1 = d * float(2u * (sc >> 4) + 1u);
  } else if (TYPE == 18u) { // IQ3_XXS: d, qs[64], scales_and_signs[32]
    uint q0 = ld32(base + 2u + 8u * j), q1 = ld32(base + 6u + 8u * j);
    uint aux = ld32(base + 66u + 4u * j);
    [[unroll]] for (uint l = 0; l < 4u; ++l) {
      uint qq = l < 2u ? q0 : q1;
      uint sh = 16u * (l & 1u);
      uint sb = ksign((aux >> (7u * l)) & 127u);
      wq[2u * l] = apply_sign(grid[(qq >> sh) & 0xFFu], sb & 15u);
      wq[2u * l + 1u] = apply_sign(grid[(qq >> (sh + 8u)) & 0xFFu], sb >> 4);
    }
    a0 = a1 = ldh(base) * 0.25 * float(2u * (aux >> 28) + 1u);
  } else if (TYPE == 21u) { // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    uint q0 = ld32(base + 2u + 8u * j), q1 = ld32(base + 6u + 8u * j);
    uint qh = ld8(base + 66u + j), sg = ld32(base + 74u + 4u * j);
    uint sc = (ld8(base + 106u + (j >> 1)) >> (4u * (j & 1u))) & 15u;
    [[unroll]] for (uint l = 0; l < 4u; ++l) {
      uint qq = l < 2u ? q0 : q1;
      uint sh = 16u * (l & 1u);
      uint i1 = ((qq >> sh) & 0xFFu) | ((qh << (8u - 2u * l)) & 256u);
      uint i2 = ((qq >> (sh + 8u)) & 0xFFu) | ((qh << (7u - 2u * l)) & 256u);
      uint sb = (sg >> (8u * l)) & 0xFFu;
      wq[2u * l] = apply_sign(grid[i1], sb & 15u);
      wq[2u * l + 1u] = apply_sign(grid[i2], sb >> 4);
    }
    a0 = a1 = ldh(base) * float(2u * sc + 1u);
  } else if (TYPE == 19u) { // IQ1_S: d, qs[32], qh[8] (uint16: 3x3 grid index bits, 3-bit scale, delta sign)
    uint qh = ld16(base + 34u + 2u * j);
    uint c = (qh & 0x8000u) != 0u ? 7u : 9u;
    [[unroll]] for (uint l = 0; l < 4u; ++l) {
      uint g = grid[ld8(base + 2u + 4u * j + l) | (((qh >> (3u * l)) & 7u) << 8)];
      wq[2u * l] = iq1_codes(g & 0x0F0F0F0Fu, c);
      wq[2u * l + 1u] = iq1_codes((g >> 4) & 0x0F0F0F0Fu, c);
    }
    a0 = a1 = ldh(base) * float(2u * ((qh >> 12) & 7u) + 1u) * 0.125;
  } else if (TYPE == 29u) { // IQ1_M: qs[32], qh[16], scales[8] (fp16 block scale in the top nibbles)
    uint s0 = ld16(base + 48u), s1 = ld16(base + 50u), s2 = ld16(base + 52u), s3 = ld16(base + 54u);
    float d = unpackHalf2x16((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u)).x;
    uint s = ld16(base + 48u + 2u * (j >> 1)) >> (6u * (j & 1u));
    uint qh = ld8(base + 32u + 2u * j) | (ld8(base + 33u + 2u * j) << 8);
    [[unroll]] for (uint l = 0; l < 4u; ++l) {
      uint h = (qh >> (4u * l)) & 15u; // l even: low nibble of its qh byte, l odd: high nibble
      uint g = grid[ld8(base + 4u * j + l) | ((h & 7u) << 8)];
      uint c = (h & 8u) != 0u ? 7u : 9u;
      wq[2u * l] = iq1_codes(g & 0x0F0F0F0Fu, c);
      wq[2u * l + 1u] = iq1_codes((g >> 4) & 0x0F0F0F0Fu, c);
    }
    a0 = d * float(2u * (s & 7u) + 1u) * 0.125;
    a1 = d * float(2u * ((s >> 3) & 7u) + 1u) * 0.125;
  } else { // 23: IQ4_XS: d, scales_h (uint16), scales_l[4], qs[128]
    uint ls = ((ld8(base + 4u + (j >> 1)) >> (4u * (j & 1u))) & 15u) | (((ld16(base + 2u) >> (2u * j)) & 3u) << 4);
    a0 = a1 = ldh(base) * float(int(ls) - 32);
    [[unroll]] for (uint i = 0; i < 4u; ++i) {
      uint w = ld32(base + 8u + 16u * j + 4u * i);
      wq[i] = lut4(w & 0x0F0F0F0Fu);
      wq[4u + i] = lut4((w >> 4) & 0x0F0F0F0Fu);
    }
  }
}
