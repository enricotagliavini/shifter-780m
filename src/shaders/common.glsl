// Shared declarations. Every buffer is a 64-bit device address in push constants.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8 { int8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer V2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V4U { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V2U { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F16V2 { f16vec2 v[]; };

float bf16(uint16_t x) { return uintBitsToFloat(uint(x) << 16); }
float bf16_at(uint64_t base, uint index) { return bf16(U16(base).v[index]); }

// Compute 1D or interleaved 3D MRoPE position coordinate for frequency pair i (sections [11, 11, 10]).
uint rope_pos_coord(uint i, uint kvPos, uint64_t ropePosBuf, int ropeOffset, uint ropeBufBase) {
  if (ropePosBuf == uint64_t(0)) return uint(int(kvPos) + ropeOffset);
  uvec4 rp = V4U(ropePosBuf).v[kvPos - ropeBufBase];
  uint mod3 = i % 3u;
  if (mod3 == 1u && i < 33u) return rp.y;
  if (mod3 == 2u && i < 30u) return rp.z;
  return rp.x;
}

// Quantized activation record ("A8"): FP32 scale, outlier list, INT8 codes.
//   word 0: scale   word 1: outlier count   words 2..33: columns   34..65: values
//   words 66..97: the outliers' ranks in the segment's union (INT8 prefill)
//   bytes 512..512+K: codes
const uint A8_CODES = 512u;
const uint A8_MAX_OUT = 32u;

float silu(float x) { return x / (1.0 + exp(-x)); }
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float softplus(float x) { return x > 20.0 ? x : log(1.0 + exp(x)); }

// ---- Quantized KV cache rows (Qwen4) ------------------------------------------------------------
// FP16 rows are 512 B. Q8 rows contain 256 int8 codes + 8 fp16 block maxima
// (one per 32 dims), for 272 B. Q4 rows contain 256 signed 4-bit codes packed
// two per byte + the same 8 fp16 block maxima, for 144 B.
// value[d] = code[d] / 127 * amax[d / 32] for Q8, and code[d] / 7 * amax[d / 32]
// for Q4. Codes are symmetric; Q4 uses -7..7 and stores the low nibble first.
const uint KVQ8_ROW = 272u;
const uint KVQ4_ROW = 144u;

// Halfs [i8 * 8, i8 * 8 + 8) of a row, packed like an FP16 uvec4 load.
uvec4 kvq8_ld8(uint64_t row, uint i8) {
  uvec2 w = V2U(row + uint64_t(i8) * 8u).v[0];
  float d = float(F16(row + 256u + uint64_t(i8 >> 2u) * 2u).v[0]);
  vec4 a = unpackSnorm4x8(w.x) * d, b = unpackSnorm4x8(w.y) * d;
  return uvec4(packHalf2x16(a.xy), packHalf2x16(a.zw), packHalf2x16(b.xy), packHalf2x16(b.zw));
}
// Halfs [i4 * 4, i4 * 4 + 4) of a row, packed like an FP16 uvec2 load.
uvec2 kvq8_ld4(uint64_t row, uint i4) {
  uint w = U32(row + uint64_t(i4) * 4u).v[0];
  float d = float(F16(row + 256u + uint64_t(i4 >> 3u) * 2u).v[0]);
  vec4 a = unpackSnorm4x8(w) * d;
  return uvec2(packHalf2x16(a.xy), packHalf2x16(a.zw));
}
// Halfs [i2 * 2, i2 * 2 + 2) of a row.
f16vec2 kvq8_ld2(uint64_t row, uint i2) {
  uint w = uint(U16(row + uint64_t(i2) * 2u).v[0]);
  float d = float(F16(row + 256u + uint64_t(i2 >> 4u) * 2u).v[0]);
  return f16vec2(unpackSnorm4x8(w).xy * d);
}

float kvq4_decode(uint w, uint i, float scale) {
  int c = int((w >> (i * 4u)) & 0xfu);
  if ((c & 8) != 0) c -= 16;
  return float(c) * (scale / 7.0);
}
// Halfs [i8 * 8, i8 * 8 + 8) of a Q4 row. Eight nibbles occupy four bytes.
uvec4 kvq4_ld8(uint64_t row, uint i8) {
  uint w = U32(row + uint64_t(i8) * 4u).v[0];
  float d = float(F16(row + 128u + uint64_t(i8 >> 2u) * 2u).v[0]);
  vec4 a = vec4(kvq4_decode(w, 0u, d), kvq4_decode(w, 1u, d),
                kvq4_decode(w, 2u, d), kvq4_decode(w, 3u, d));
  vec4 b = vec4(kvq4_decode(w, 4u, d), kvq4_decode(w, 5u, d),
                kvq4_decode(w, 6u, d), kvq4_decode(w, 7u, d));
  return uvec4(packHalf2x16(a.xy), packHalf2x16(a.zw), packHalf2x16(b.xy), packHalf2x16(b.zw));
}
// Halfs [i4 * 4, i4 * 4 + 4) of a Q4 row. Four nibbles occupy two bytes.
uvec2 kvq4_ld4(uint64_t row, uint i4) {
  uint w = uint(U16(row + uint64_t(i4) * 2u).v[0]);
  float d = float(F16(row + 128u + uint64_t(i4 >> 3u) * 2u).v[0]);
  vec4 a = vec4(kvq4_decode(w, 0u, d), kvq4_decode(w, 1u, d),
                kvq4_decode(w, 2u, d), kvq4_decode(w, 3u, d));
  return uvec2(packHalf2x16(a.xy), packHalf2x16(a.zw));
}

// Format: 0 = FP16, 1 = Q8, 2 = Q4. Keeping this in one specialization
// constant makes all dense and QSA readers agree on the row layout.
uvec4 kv_ld8(uint64_t row, uint i8, uint fmt) {
  if (fmt == 2u) return kvq4_ld8(row, i8);
  if (fmt == 1u) return kvq8_ld8(row, i8);
  return V4(row + uint64_t(i8) * 16u).v[0];
}
uvec2 kv_ld4(uint64_t row, uint i4, uint fmt) {
  if (fmt == 2u) return kvq4_ld4(row, i4);
  if (fmt == 1u) return kvq8_ld4(row, i4);
  return V2U(row + uint64_t(i4) * 8u).v[0];
}
