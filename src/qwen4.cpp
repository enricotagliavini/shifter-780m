// Qwen4-35B-A3B (Hyper-Connections + GDN sigmoid + QSA Lightning Indexer +
// SSD-backed PLE n-gram embeddings + built-in QSA/HC MTP) on Vulkan.
#include "model.hpp"
#include "gdn_split.hpp"
#include "ggml_ref.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <fstream>
#include <regex>
#include <future>
#include <string>
#include <vector>

namespace eng {

namespace {

// Push-constant blocks mirroring shaders (scalar layout).
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemvI8BPush { uint64_t w, a8, scaleOut, out; uint32_t K, rows, a8Stride, outStride; };
static constexpr uint64_t DqExpandBytes = 32ull << 20; // largest SQ dense weight expanded to INT8

struct GemvSqPush { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvSqBPush { uint64_t w, a8, scaleOut, out, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };
struct GemvShi4Push { uint64_t w, corr, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvIqPush { uint64_t w, a8, out, sel; uint32_t K, rowsPerExpert, rowBytes, a8Stride, outStride, outOff; };
struct GemmIqPush { uint64_t w, a8, out, tiles, cnt, off, tok; uint32_t K, rowsPerExpert, rowBytes, a8Stride, outStride, outOff, tm; };
struct GemmIqhPush { uint64_t w, x, y, tiles, cnt, off, tok; uint32_t K, rowsPerExpert, rowBytes, xStride, yStride, yColOff; };
struct Q8bPush { uint64_t x, out; uint32_t K, xStride, outStride; };
// GGUF expert kernels (gemv_iq / gemm_iq / gemm_iqh) are specialized on the ggml type id itself.
static uint32_t iq_kernel_type(uint32_t ggmlType) {
  if (!ggml_ref::info(ggmlType).gpu)
    throw sq::Error("no GGML expert kernel for ggml type " + std::to_string(ggmlType));
  return ggmlType;
}
struct GemvShi4BPush { uint64_t w, corr, a8, scaleOut, out, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };
struct Exl3QuantPush { uint64_t x, suh, sel, tok, out; uint32_t K, xStride, outStride, pad; };
struct Exl3QuantGuPush { uint64_t x, suh_g, suh_u, sel, pos_or_tok, out_g, out_u; uint32_t K, E, xStride, outStride; };
struct Exl3GemvPush { uint64_t trellis, a_rec, svh, out, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct Exl3GemvBPush { uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff, T; };
struct Exl3GemmPush { uint64_t trellis, a_rec, svh, y, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff; };
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct Bf16BatchedPush { uint64_t w, x, y, yBias; uint32_t K, wStride, xStride, rows, yStride; };
struct Bf16BPush { uint64_t w, x, y; uint32_t K, rows, T; };
struct ConvPush { uint64_t x, w, ring, y; uint32_t C, qkHeads, dk; float eps; };
struct ConvBPush { uint64_t x, w, ring, y, ringOut; uint32_t C, qkHeads, dk, T, xStride; float eps; };
struct RecPush { uint64_t qkv, ab, alog, dtb, state, out, normW, gate; uint32_t qkHeads, vHeads; float eps; };
struct RecBPush { uint64_t qkv, ab, alog, dtb, state, out, normW, gate; uint32_t qkHeads, vHeads, T, C; float eps; };
struct RecSPush { uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate; uint32_t qkHeads, vHeads, T, C, gateStride; float eps; };
struct PrepPush { uint64_t x, qnorm, knorm, q, kcache, vcache, qh; uint32_t nh, nkv, pos0, capacity, rot, xStride; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct AttnPush { uint64_t q, kcache, vcache, part; uint32_t nh, nkv, n, capacity, chunks; };
struct MergePush { uint64_t part, gate, out; uint32_t chunks, n0, gateStride, nh, chunkSize; };
struct FaPush { uint64_t qh, kcache, vcache, gate, out; uint32_t nh, nkv, pos0, capacity, T, gateStride; uint64_t part = 0; uint32_t kbPer = 0, pad = 0; };
struct FaMergePush { uint64_t part, gate, out; uint32_t splits, T, nh, gateStride; };
struct TopkPush { uint64_t logits, sel, wts; uint32_t E, K; };
struct H512Push { uint64_t x, signs, y; uint32_t K; };
struct QuantMoePush { uint64_t x, signs, scaleIn, sel, scaleMap, pos, out_; uint32_t K, E, outStride; };
struct GroupPush { uint64_t sel, cnt, off, tok, exp, pos, ind, tiles; uint32_t T, K, E, gxGu, gxDn, tm; };
struct GroupSmallPush { uint64_t sel, cnt, off, tok, exp, pos, actExp, ind; uint32_t T, K, E, gxGu, gxDn; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct LogprobPush { uint64_t logits, out; uint32_t n, target, slot; };
struct MtpArgmaxP1Push { uint64_t logits, wgVal, wgSum, wgIdx; uint32_t N, stride; };
struct MtpArgmaxP2Push { uint64_t wgVal, wgSum, wgIdx, outPair; uint32_t numWg; };

// Qwen4-specific push structs
struct HcReplicatePush { uint64_t src, dst; uint32_t H, pad_; };
struct HcNormPush { uint64_t x, w, y, a8Out; uint32_t H, hc, a8Stride; float eps; };
struct HcSiluPush { uint64_t in, lo, inject; uint32_t lr, hc, inStride; };
struct HcSiluQuantPush { uint64_t in, inject, a8Out; uint32_t T, hc, inStride, a8Stride; };
struct HcInjectPush { uint64_t w, a8, scaleOut, out; uint32_t K, T, a8Stride; float invHc; };
struct HcUpMixGemmPush { uint64_t w, a8, scaleOut, wu, xn, out; uint32_t H, T; };
struct HcUpMixDecPush { uint64_t w, a8, scaleOut, xn, out; uint32_t H, pad_; };
struct HcMixPush { uint64_t xn, gate, out; uint32_t H, hc; };
struct HcCombinePush {
  uint64_t res, yd, ys, wts, pos, inject, nextNormW, nextXn, a8Out;
  uint32_t H, K, a8Stride;
  float eps;
  uint64_t nextInjW = 0, nextInjScale = 0, nextInjOut = 0;
};
struct PleGatePush { uint64_t key, res, val, normK, normQ, normC, gated, normOut; uint32_t H, hc; float eps; };
struct PleConvPush { uint64_t norm, gated, res, w, ring, ringOut; uint32_t C, T; };
struct Q4MtpPrepPush { uint64_t emb, hid, enorm, hnorm, out; uint32_t H, hc; float eps; };
struct QsaPrepPush { uint64_t qk, qNorm, iqr, rawK; uint32_t pos0, rot, qkStride; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct QsaPoolPush { uint64_t rawK, kNorm, pooledK; uint32_t firstPool, rot; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct QsaScorePush { uint64_t iqr, pooledK, scores; uint32_t pos0, scoreStride; };
struct QsaScoreWmmaPush { uint64_t iqr, pooledK, scores; uint32_t pos0, scoreStride, bt, maxRealPools; };
struct QsaTopkPush { uint64_t scores, selPools; uint32_t pos0, scoreStride, topK; };
struct QsaUnionPush { uint64_t selPools, unionBuf, unionCnt; uint32_t pos0, bt, topK, maxUnion; };
struct QsaFaPush { uint64_t qh, kcache, vcache, unionBuf, unionCnt, gate, out; uint32_t nh, nkv, pos0, capacity, bt, gateStride, maxUnion; };
struct QsaAttnBPush { uint64_t q, kcache, vcache, unionBuf, unionCnt, part; uint32_t nh, nkv, pos0, capacity, chunks, pad_; };
struct QsaMergePush { uint64_t part, gate, out, unionCnt; uint32_t chunks, gateStride, nh, pad_; };
struct QsaAttnPush { uint64_t q, kcache, vcache, selPools, partOrOut, gate; uint32_t nh, nkv, pos0, capacity, chunks, topK, gateStride; };

constexpr uint32_t Rec256 = 768;  // 512 header + 256 codes (compact HC low-rank A8)
constexpr uint32_t Rec4k = 4608;
constexpr uint32_t Rec8k = 8704; // 512 header + 8192 codes
constexpr uint32_t Exl3Rec2k = 2304;  // 16 header + 2048 codes (half of Rec4k: fits gate+up in rece!)
constexpr uint32_t Exl3Rec512 = 768;  // 16 header + 512 codes (compact prefill SwiGLU down record)
constexpr uint32_t A8Slots = 18;      // holds 2*E + 1 slots (gate + up + shared_gate)
constexpr uint32_t AttnChunk = 128;
constexpr uint32_t AttnGroup = 32; // tokens per batched split-K attention dispatch (prefill)
constexpr uint32_t QsaBatch = 128; // baseline score buffer capacity at max context
constexpr uint32_t QsaMaxBatch = 512; // dynamic prefill sub-batch cap (up to 32 x 16-tok tiles)
constexpr uint32_t QsaMaxUnion = 8192; // worst-case 16 * 512 union pools per 16-tok tile
constexpr uint32_t QsaSubmitTokenBudget = 1024; // non-cooperative long-chunk within-layer QSA submit token budget
constexpr uint32_t QsaTopPools = 512;
constexpr uint32_t QsaDenseLimit = 2051; // 512 * 4 + 3
constexpr uint64_t WuBytes = 12288ull * 2048;

std::string T4(uint32_t i) { return "text.layers." + std::to_string(i) + "."; }

bool q4_window_enabled() {
  static const bool enabled = []() {
    const char *e = std::getenv("QWEN4_QSA_WINDOW");
    return e && std::strcmp(e, "1") == 0;
  }();
  return enabled;
}

const char *q4_topk_key(uint32_t pools, uint32_t stride) {
  // Retain the four-register path up to 2048 pools. The windowed kernel
  // holds 64 scores per lane in two masks and reads padded vectors of four.
  return q4_window_enabled() && pools > 2048u && pools <= 65536u && (stride & 3u) == 0u
             ? "q4_qsa_window" : "q4_qsa_topk";
}

bool exl3_moe_res() {
  static const bool v = []() {
    const char *e = std::getenv("EXL3_MOE_RES");
    return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
  }();
  return v;
}

std::filesystem::path find_engram_file(const std::filesystem::path &modelPath) {
  std::vector<std::filesystem::path> dirs;
  if (std::filesystem::is_directory(modelPath)) {
    dirs.push_back(modelPath);
    dirs.push_back(modelPath.parent_path() / "qwen4");
  }
  dirs.push_back(modelPath.parent_path());
  static const char *cands[] = {
      "Qwen4-35B-A3B-engram-Q8_0.gguf_file",
      "Qwen4-35B-A3B-engram-Q5_1.gguf_file",
      "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
      "Qwen4-35B-A3B-engram-BF16.gguf_file",
      "engram-Q8_0.gguf_file",
      "engram-Q5_1.gguf_file",
      "engram-IQ4_NL.gguf_file",
  };
  for (const auto &dir : dirs) {
    for (const char *c : cands) {
      auto p = dir / c;
      if (std::filesystem::exists(p)) return p;
    }
  }
  // A split llama.cpp GGUF (Unsloth) keeps the n-gram table in one shard of its own.
  if (std::filesystem::is_regular_file(modelPath)) {
    static const std::regex re("(.*)-00001-of-(\\d{5})\\.gguf");
    std::smatch m;
    const std::string s = modelPath.string();
    if (std::regex_match(s, m, re)) {
      const int n = std::stoi(m[2].str());
      for (int i = 1; i <= n; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "-%05d-of-%s.gguf", i, m[2].str().c_str());
        const std::filesystem::path p = m[1].str() + buf;
        std::ifstream f(p, std::ios::binary);
        std::string head(1u << 16, '\0');
        f.read(head.data(), std::streamsize(head.size()));
        if (head.find("per_layer_token_embd.weight") != std::string::npos) return p;
      }
    }
  }
  return {};
}

} // namespace

void Model::qwen4_init(const std::filesystem::path &spv) {
  auto tInit = std::chrono::steady_clock::now();
  const auto &c = ck_.config();
  if (c.hidden != 2048 || c.hcCount != 4 || c.hcLowrank != 256 || c.headDim != 256 ||
      c.linKeyDim != 128 || c.linValueDim != 128 || c.experts != 256 || c.topK + 1 > A8Slots)
    throw sq::Error("Qwen4 model geometry differs from kernels' assumptions");

  gdnSpl_ = qwen4_gdn_split(std::getenv("ENGINE_GDN_SPL"));

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };
  // Pipelines built from cooperative-matrix/WMMA shaders (RDNA3 only).
  const bool hasCoop = gpu_.info().cooperativeMatrix;
  auto kvEnv = [](const char *name) {
    const char *e = std::getenv(name);
    return e && *e && std::string(e) != "0";
  };
  const bool kvQ8 = kvEnv("ENGINE_KV_Q8"), kvQ4 = kvEnv("ENGINE_KV_Q4");
  if ((kvQ8 || kvQ4) && !hasCoop) {
    std::fprintf(stderr,
                 "kv cache: ENGINE_KV_Q4/Q8=1 requires cooperativeMatrix (RDNA3); using FP16 KV\n");
  } else if (kvQ8) {
    if (kvQ4) std::fprintf(stderr, "kv cache: both Q4 and Q8 requested; using Q8 for compatibility\n");
    kvQ8_ = true;
    kvElemBytes_ = 272;    // 256 int8 codes + 8 fp16 block maxima per KV head per position
    kvSlabTokens_ = 4096;  // 4096 * 272 = 17 * 64 KiB; keeps sparse slab binds aligned
    std::fprintf(stderr, "kv cache: Q8 rows (%u B per head per position instead of 512)\n", kvElemBytes_);
  } else if (kvQ4) {
    kvQ4_ = true;
    kvElemBytes_ = 144;    // 128 packed int4 bytes + 8 fp16 block maxima per KV head per position
    kvSlabTokens_ = 4096;  // 4096 * 144 = 9 * 64 KiB; keeps sparse slab binds aligned
    std::fprintf(stderr, "kv cache: Q4 rows (%u B per head per position instead of 512)\n", kvElemBytes_);
  }
  const uint32_t kq = kvQ8_ ? 1u : kvQ4_ ? 2u : 0u; // KVFMT specialization constant of the KV shaders

  // Quantization pipelines: K = 256 (H128 C=2), 512, 2048, 4096, 8192
  pipe_["quant_256"] = mk("quant", sizeof(QuantPush), {32u, 0u, 0u, 128u, 2u});
  pipe_["quant_h_256"] = mk("quant", sizeof(QuantPush), {32u, 0u, 1u, 128u, 2u});
  for (uint32_t k : {512u, 2048u, 4096u, 8192u}) {
    pipe_["quant_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / 16, 0u, 0u, 512u, 4u});
    pipe_["quant_h_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / 16, 0u, 1u, 512u, 4u});
  }
  pipe_["quant_swiglu_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 0u, 512u, 4u});
  pipe_["quant_swiglu_h_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 1u, 512u, 4u});
  pipe_["quant_swiglu_p_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 0u, 512u, 4u, 1u});
  pipe_["h512_rot"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 0u});
  pipe_["h512_rot_h"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 1u});
  pipe_["h512_rot_hh"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 1u, 512u, 1u});
  pipe_["quant_moe_h_2048"] = mk("quant_moe_h512", sizeof(QuantMoePush), {c.hidden / 16, 1u, 512u});

  // Decode & verify linear/MoE GEMVs
  pipe_["gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push), {32u});
  pipe_["gemv_i8_16"] = mk("gemv_i8", sizeof(GemvI8Push), {16u});
  for (uint32_t bt = 2; bt <= 5; ++bt) {
    pipe_["gemv_i8_b" + std::to_string(bt)] = mk("gemv_i8_b", sizeof(GemvI8BPush), {bt});
    pipe_["gemv_i8_b" + std::to_string(bt) + "_s4"] = mk("gemv_i8_b", sizeof(GemvI8BPush), {bt, 4u});
    pipe_["gemv_i8_bt" + std::to_string(bt)] = mk("gemv_i8_b_tile", sizeof(GemvI8BPush), {bt});
    pipe_["gemv_bf16_b" + std::to_string(bt)] = mk("gemv_bf16_b", sizeof(Bf16BatchedPush), {bt, 0u});
    if (hasCoop) {
      pipe_["attn_dec_b" + std::to_string(bt)] = mk("attn_dec_b", sizeof(AttnPush), {bt, kq});
      pipe_["q4_qsa_attn_b" + std::to_string(bt)] = mk("qwen4_qsa_attn_b", sizeof(QsaAttnBPush), {bt, kq});
    }
  }
  for (uint32_t bt = 1; bt <= 5; ++bt) {
    pipe_["q4_hc_up_mix_dec" + std::to_string(bt)] = mk("qwen4_hc_up_mix_dec", sizeof(HcUpMixDecPush), {bt, 1u, Rec256});
  }
  pipe_["gemv_bf16"] = mk("gemv_bf16", sizeof(Bf16Push));
  if (hasCoop) {
    pipe_["gemm_bf16"] = mk("gemm_bf16", sizeof(Bf16BPush));
    pipe_["gemm_bf16_h"] = mk("gemm_bf16", sizeof(Bf16BPush), {0u, 1u});
  } else {
    // RDNA2: Wave32 FP32-FMA 64x64 tile, same push constants and grid.
    pipe_["gemm_bf16"] = mk("gemm_bf16_rdna2", sizeof(Bf16BPush), {0u, 0u});
    pipe_["gemm_bf16_h"] = mk("gemm_bf16_rdna2", sizeof(Bf16BPush), {0u, 1u});
  }
  for (uint32_t lanes : {16u, 32u})
    pipe_["shi4_" + std::to_string(lanes)] = mk("gemv_shi4", sizeof(GemvShi4Push), {lanes});
  pipe_["shi4b_32"] = mk("gemv_shi4_b", sizeof(GemvShi4BPush), {32u, 5u, 0u});
  pipe_["shi4b_16"] = mk("gemv_shi4_b", sizeof(GemvShi4BPush), {16u, 5u, 0u});
  pipe_["sq4_32"] = mk("gemv_sq", sizeof(GemvSqPush), {4u, 32u, 0u});
  pipe_["sq5_32"] = mk("gemv_sq", sizeof(GemvSqPush), {5u, 32u, 0u});
  pipe_["sqbv4_32"] = mk("gemv_sq_b", sizeof(GemvSqBPush), {4u, 32u, MaxVerify});
  pipe_["sqbv5_32"] = mk("gemv_sq_b", sizeof(GemvSqBPush), {5u, 32u, MaxVerify});
  pipe_["sq_expand_4"] = mk("sq_expand", 24, {4u});
  pipe_["sq_expand_5"] = mk("sq_expand", 24, {5u});
  pipe_["sq6_32"] = mk("gemv_sq", sizeof(GemvSqPush), {6u, 32u, 0u});
  pipe_["sqb6_32"] = mk("gemv_sq_b", sizeof(GemvSqBPush), {6u, 32u, 5u});

  if (ck_.is_exl3()) {
    // GGUF experts (ENGINE_GGUF_EXPERTS): kernels only for the ggml types the trunk layers actually use.
    std::set<uint32_t> ggTypes;
    std::vector<std::string> expPrefixes;
    for (uint32_t L = 0; L < c.layers; ++L) expPrefixes.push_back(T4(L));
    if (ck_.has_mtp()) expPrefixes.push_back("mtp.layers.0.");
    for (const auto &pfx : expPrefixes)
      for (const char *pr : {"gate", "up", "down"}) {
        const sq::Weight &ew = ck_.weight(pfx + "moe.experts.0." + pr);
        if (ew.codec == sq::Codec::GGML) ggTypes.insert(iq_kernel_type(ew.ggmlType));
      }
    if (const sq::Weight &hw = ck_.weight("text.output_head"); hw.codec == sq::Codec::GGML) {
      ggTypes.insert(iq_kernel_type(hw.ggmlType));
      std::vector<uint32_t> cnt(size_t(MaxVerify + 1) * 256u, 0u);
      for (uint32_t t = 1; t <= MaxVerify; ++t) cnt[size_t(t) * 256u] = t;
      ggHeadCnt_ = gpu_.alloc(cnt.size() * 4, "gguf head counts");
      gpu_.upload(ggHeadCnt_, 0, cnt.data(), cnt.size() * 4);
      std::vector<uint32_t> zero(256u, 0u);
      ggHeadZero_ = gpu_.alloc(zero.size() * 4, "gguf head zeros");
      gpu_.upload(ggHeadZero_, 0, zero.data(), zero.size() * 4);
    }
    if (!ggTypes.empty()) {
      // quant_q8b: one invocation per 32 values (64 per workgroup), scales in the 512-byte record header.
      if (c.hidden > 2048u || c.expertFf > 2048u || c.hidden % 32u || c.expertFf % 32u)
        throw sq::Error("GGUF experts: hidden and expert sizes must be multiples of 32, at most 2048");
      pipe_["q8b"] = mk("quant_q8b", sizeof(Q8bPush), {0u});
      pipe_["q8b_sw"] = mk("quant_q8b", sizeof(Q8bPush), {1u});
      // gemm_iq row groups per workgroup for the experts (grid table + barrier once per 16 rows: gate/up -8%)
      iqRep_ = std::getenv("ENGINE_IQ_REP") ? uint32_t(std::atoi(std::getenv("ENGINE_IQ_REP"))) : 4u;
      const uint32_t iqNt = std::getenv("ENGINE_IQ_NT") ? uint32_t(std::atoi(std::getenv("ENGINE_IQ_NT"))) : 4u;  // verify T<=MaxVerify: 4 records per decode (8 costs registers, -15% gate/up)
      for (uint32_t t : ggTypes) {
        const std::string ts = std::to_string(t);
        for (uint32_t lanes : {16u, 32u}) {
          // decode GEMV: 32 lanes per row (K = 2048) or 16 (K = 512); MTP verify: grouped GEMM, FP32 out
          pipe_["iq_" + ts + "_" + std::to_string(lanes)] = mk("gemv_iq", sizeof(GemvIqPush), {lanes, t, 4u});
          pipe_["gemm_iq_" + ts + "_" + std::to_string(lanes)] = mk("gemm_iq", sizeof(GemmIqPush), {lanes, t, 0u, iqNt, iqRep_});
          pipe_["gemm_iq_" + ts + "_" + std::to_string(lanes) + "_r1"] = mk("gemm_iq", sizeof(GemmIqPush), {lanes, t, 0u, iqNt, 1u});
        }
        // prefill: FP16 WMMA grouped GEMM (gate/up; down with SwiGLU fused)
        pipe_["gemm_iqh_" + ts] = mk("gemm_iqh", sizeof(GemmIqhPush), {t, 0u});
        pipe_["gemm_iqh_" + ts + "_sw"] = mk("gemm_iqh", sizeof(GemmIqhPush), {t, 1u});
      }
    }
    // EXL3 quantizers (K=2048 -> 16 waves = 512 threads; K=512 -> 4 waves = 128 threads)
    pipe_["exl3_q2048_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {512u, 0u, 0u, 0u});
    pipe_["exl3_q2048_r1"] = mk("exl3_quant", sizeof(Exl3QuantPush), {512u, 0u, 0u, 1u});
    pipe_["exl3_q2048_h_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {512u, 0u, 1u, 0u});
    pipe_["exl3_q512_sw_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {128u, 1u, 0u, 0u});
    pipe_["exl3_q512_sw_r1"] = mk("exl3_quant", sizeof(Exl3QuantPush), {128u, 1u, 0u, 1u});
    pipe_["exl3_q512_sw_h_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {128u, 1u, 1u, 0u});
    pipe_["exl3_qgu_s_r0"] = mk("exl3_quant_gu", sizeof(Exl3QuantGuPush), {0u, 0u, 0u});
    pipe_["exl3_qgu_s_r1"] = mk("exl3_quant_gu", sizeof(Exl3QuantGuPush), {0u, 0u, 1u});
    pipe_["exl3_qgu_t_h_r0"] = mk("exl3_quant_gu", sizeof(Exl3QuantGuPush), {1u, 1u, 0u});
    for (uint32_t b : {3u, 4u, 5u}) {
      std::string sb = std::to_string(b);
      pipe_["exl3_gemv_" + sb + "_r0"] = mk("exl3_gemv", sizeof(Exl3GemvPush), {b, 0u, 0u, 1u});
      pipe_["exl3_gemv_" + sb + "_r1"] = mk("exl3_gemv", sizeof(Exl3GemvPush), {b, 1u, 0u, 1u});
      for (uint32_t ft : {2u, 3u, 4u, 5u}) {
        std::string sft = std::to_string(ft);
        uint32_t nwB = (ft >= 5u) ? 4u : 2u; // N_WAVES=2 gives exact 5 full-wave loads for T=2..4; 4 caps VGPRs at T=5!
        pipe_["exl3_gemv_bt" + sft + "_" + sb + "_r1"] =
            mk("exl3_gemv_b", sizeof(Exl3GemvBPush), {b, ft, 1u, 1u, nwB});
      }
    }
    for (uint32_t b : {3u, 4u}) {
      std::string sb = std::to_string(b);
      pipe_["exl3_gemv_b2_" + sb + "_r0"] = mk("exl3_gemv_b", sizeof(Exl3GemvBPush), {b, 2u, 0u, 0u, 1u});
      pipe_["exl3_gemv_b2_" + sb + "_r1"] = mk("exl3_gemv_b", sizeof(Exl3GemvBPush), {b, 2u, 1u, 0u, 2u});
      if (hasCoop) {
        pipe_["exl3_gemm_" + sb + "_64_h"] = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 64u, 1u});
        pipe_["exl3_gemm_" + sb + "_128_h"] = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 128u, 1u});
      } else {
        pipe_["exl3_gemm_" + sb + "_64_h"] = mk("exl3_gemm_rdna2", sizeof(Exl3GemmPush), {b, 64u, 1u});
      }
    }
  }

  // Prefill GEMMs (4K stride and 8K stride for HC down_inject)
  pipe_["outlier_union_256"] = mk("outlier_union", 24, {Rec256});
  pipe_["outlier_union"] = mk("outlier_union", 24, {Rec4k});
  pipe_["outlier_union_8k"] = mk("outlier_union", 24, {Rec8k});
  pipe_["outlier_gather"] = mk("outlier_gather", 40);
  pipe_["permute_gu"] = mk("permute_gu", 24);
  if (hasCoop) {
    pipe_["gemm_i8_128"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u, Rec4k});
    pipe_["gemm_i8_128_h"] = mk("gemm_i8", sizeof(GemmPush), {2u, 1u, Rec4k});
    pipe_["gemm_i8_128_8k"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u, Rec8k});
    pipe_["gemm8_32"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 0u, Rec4k});
    pipe_["gemm8_32_h"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 1u, Rec4k});
    pipe_["gemm8_32_8k"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 0u, Rec8k});
    pipe_["gemm14_16"] = mk("gemm", sizeof(GemmPush), {14u, 16u, 0u, Rec4k});
    pipe_["gemm14_32"] = mk("gemm", sizeof(GemmPush), {14u, 32u, 0u, Rec4k});
    pipe_["gemm14_32_h"] = mk("gemm", sizeof(GemmPush), {14u, 32u, 1u, Rec4k});
    pipe_["gemm14_32_hs"] = mk("gemm", sizeof(GemmPush), {14u, 32u, 1u, Rec4k, 1u});
    pipe_["gemm128_14"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u});
    pipe_["gemm128_h_14"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 1u});
    pipe_["gemm128_hs_14"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 1u, 1u});
  } else {
    // RDNA2: one Wave32 dp4a kernel (TN = 128, TM = 64) serves both the 128-wide
    // and the 32-row-format call sites; SW only affects L2 tile locality.
    pipe_["gemm_i8_128"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {4u, 0u, Rec4k});
    pipe_["gemm_i8_128_h"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {4u, 1u, Rec4k});
    pipe_["gemm_i8_128_8k"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {4u, 0u, Rec8k});
    pipe_["gemm8_32"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {4u, 0u, Rec4k});
    pipe_["gemm8_32_h"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {4u, 1u, Rec4k});
    pipe_["gemm8_32_8k"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {4u, 0u, Rec8k});
  }

  // GDN (Qwen4: tiled kh = h % 16, sigmoid gate)
  pipe_["gdn_conv"] = mk("gdn_conv", sizeof(ConvPush));
  pipe_["gdn_conv_b"] = mk("gdn_conv_b", sizeof(ConvBPush), {0u, 0u});
  pipe_["gdn_conv_b_h"] = mk("gdn_conv_b", sizeof(ConvBPush), {1u, 1u});
  pipe_["gdn_rec_q4"] = mk("gdn_rec", sizeof(RecPush), {1u});
  pipe_["gdn_rec_s_q4"] = mk("gdn_rec_s", sizeof(RecSPush), {1u});
  pipe_["gdn_rec_s4_q4"] = mk("gdn_rec_s4", sizeof(RecSPush), {1u, gdnSpl_, 512u / gdnSpl_});
  pipe_["gdn_norm_gate_q4"] = mk("gdn_norm_gate", sizeof(RecSPush), {1u});
  if (hasCoop)
    pipe_["gdn_rec_b_q4"] = mk("gdn_rec_b", sizeof(RecBPush), {1u, 1u, 1u, 1u});

  // Dense Attention + QSA Lightning Indexer
  pipe_["attn_prep"] = mk("attn_prep", sizeof(PrepPush), {kq});
  pipe_["attn_dec"] = mk("attn_dec", sizeof(AttnPush), {kq});
  pipe_["attn_merge"] = mk("attn_merge", sizeof(MergePush));
  if (hasCoop) {
    pipe_["attn_fa"] = mk("attn_fa", 80, {0u, 0u, kq});
    pipe_["attn_fa_h"] = mk("attn_fa", 80, {1u, 0u, kq});
    pipe_["attn_fa_s"] = mk("attn_fa", 80, {1u, 1u, kq});
  } else {
    // RDNA2 dense prefill attention: Wave32 FP32-FMA FlashAttention (no WMMA).
    pipe_["attn_fa_h"] = mk("attn_fa_rdna2", 80, {1u, 0u});
    pipe_["attn_fa_s"] = mk("attn_fa_rdna2", 80, {1u, 1u});
  }
  pipe_["attn_fa_merge_h"] = mk("attn_fa_merge", 40, {1u});
  pipe_["q4_qsa_prep"] = mk("qwen4_qsa_prep", sizeof(QsaPrepPush));
  pipe_["q4_qsa_pool"] = mk("qwen4_qsa_pool", sizeof(QsaPoolPush));
  pipe_["q4_qsa_score"] = mk("qwen4_qsa_score", sizeof(QsaScorePush));
  if (hasCoop)
    pipe_["q4_qsa_score_wmma"] = mk("qwen4_qsa_score_wmma", sizeof(QsaScoreWmmaPush));
  pipe_["q4_qsa_topk"] = mk("qwen4_qsa_topk", sizeof(QsaTopkPush));
  if (q4_window_enabled())
    pipe_["q4_qsa_window"] = mk("qwen4_qsa_window", sizeof(QsaTopkPush));
  pipe_["q4_qsa_union"] = mk("qwen4_qsa_union", sizeof(QsaUnionPush));
  if (hasCoop)
    pipe_["q4_qsa_fa_h"] = mk("qwen4_qsa_fa", sizeof(QsaFaPush), {1u, kq});
  else
    pipe_["q4_qsa_fa_h"] = mk("qwen4_qsa_fa_rdna2", sizeof(QsaFaPush), {1u});
  pipe_["q4_qsa_merge"] = mk("qwen4_qsa_merge", sizeof(QsaMergePush));
  pipe_["q4_qsa_attn_dec"] = mk("qwen4_qsa_attn", sizeof(QsaAttnPush), {1u, 0u, kq});
  pipe_["q4_qsa_attn_pf"] = mk("qwen4_qsa_attn", sizeof(QsaAttnPush), {0u, 0u, kq});
  pipe_["q4_qsa_attn_pf_h"] = mk("qwen4_qsa_attn", sizeof(QsaAttnPush), {0u, 1u, kq});

  // HC + PLE + MTP + MoE routing
  pipe_["q4_hc_replicate"] = mk("qwen4_hc_replicate", sizeof(HcReplicatePush));
  pipe_["q4_hc_norm"] = mk("qwen4_hc_norm", sizeof(HcNormPush), {0u});
  pipe_["q4_hc_norm_x16"] = mk("qwen4_hc_norm", sizeof(HcNormPush), {1u});
  pipe_["q4_hc_silu"] = mk("qwen4_hc_silu", sizeof(HcSiluPush));
  pipe_["q4_hc_silu_quant"] = mk("qwen4_hc_silu_quant", sizeof(HcSiluQuantPush));
  pipe_["q4_hc_inject"] = mk("qwen4_hc_inject", sizeof(HcInjectPush));
  if (hasCoop) {
    pipe_["q4_hc_up_mix_gemm"] = mk("qwen4_hc_up_mix_gemm", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 0u});
    pipe_["q4_hc_up_mix_gemm_h"] = mk("qwen4_hc_up_mix_gemm", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 1u});
  } else {
    pipe_["q4_hc_up_mix_gemm"] = mk("qwen4_hc_up_mix_gemm_rdna2", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 0u});
    pipe_["q4_hc_up_mix_gemm_h"] = mk("qwen4_hc_up_mix_gemm_rdna2", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 1u});
  }
  pipe_["q4_hc_mix"] = mk("qwen4_hc_mix", sizeof(HcMixPush), {0u, 0u});
  pipe_["q4_hc_mix_h"] = mk("qwen4_hc_mix", sizeof(HcMixPush), {1u, 0u});
  pipe_["q4_hc_combine"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 0u, 0u});
  pipe_["q4_hc_combine_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 0u, 1u});
  pipe_["q4_hc_combine_h"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 1u, 0u});
  pipe_["q4_hc_combine_h_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 1u, 1u});
  pipe_["q4_hc_combine_moe"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 0u, 0u});
  pipe_["q4_hc_combine_moe_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 0u, 1u});
  pipe_["q4_hc_combine_moe_h"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 1u, 0u});
  pipe_["q4_hc_combine_moe_h_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 1u, 1u});
  pipe_["q4_ple_gate"] = mk("qwen4_ple_gate", sizeof(PleGatePush));
  pipe_["q4_ple_conv_add"] = mk("qwen4_ple_conv_add", sizeof(PleConvPush));
  pipe_["q4_mtp_prep"] = mk("qwen4_mtp_prep", sizeof(Q4MtpPrepPush));
  pipe_["topk"] = mk("topk", sizeof(TopkPush));
  pipe_["group"] = mk("group", sizeof(GroupPush));
  pipe_["group_small"] = mk("group_small", sizeof(GroupSmallPush));
  pipe_["logprob"] = mk("logprob", sizeof(LogprobPush));
  pipe_["mtp_argmax_p1"] = mk("mtp_argmax_p1", sizeof(MtpArgmaxP1Push));
  pipe_["mtp_argmax_p2"] = mk("mtp_argmax_p2", sizeof(MtpArgmaxP2Push));

  mtpEnabled_ = (opt_.mtp || opt_.specK > 0) && ck_.has_mtp();

  // Open optional SSD-backed PLE engram table
  if (!c.pleLayers.empty()) {
    std::filesystem::path ep = opt_.engram.empty() ? find_engram_file(modelPath_) : opt_.engram;
    if (!ep.empty() && std::filesystem::exists(ep)) {
      ple::Params pp;
      pp.ngramSize = int32_t(c.pleNgramSize);
      pp.headsPerNgram = int32_t(c.pleHeadsPerNgram);
      pp.multipliers = c.pleMultipliers;
      pp.headVocabSizes = c.pleHeadVocabSizes;
      pp.headOffsets = c.pleHeadOffsets;
      pp.eosToken = c.pleEosTokenId;
      pp.headDim = c.pleHeadDim;
      pleTable_ = std::make_unique<ple::EngramTable>(ep, pp);
      if (opt_.verbose)
        std::fprintf(stderr, "ple: loaded SSD engram %s (type=%u, rows=%llu, %zu B/row)\n",
                     ep.filename().c_str(), pleTable_->ggml_type(),
                     (unsigned long long)pleTable_->rows(), pleTable_->row_bytes());
    } else if (opt_.verbose) {
      std::fprintf(stderr, "ple: warning: no engram file found; PLE injection disabled\n");
    }
  }

  if (hasCoop && !opt_.mmproj.empty())
    vision_ = std::make_unique<VisionModel>(gpu_, opt_.mmproj, spv, opt_.verbose);

  // RDNA2: defer the weight upload until after the working set (scratch, state,
  // pre-committed KV/QSA slabs, spec buffers, batch) has claimed VRAM. Otherwise
  // the 13-14 GiB of weight arenas fill the carve first and everything else is
  // evicted into GTT (verified 3.48x attn.core slowdown + 2 s ring timeouts).
  if (hasCoop)
    qwen4_upload_weights();

  // Decode scratch buffer
  uint64_t at = 0;
  auto region = [&](const char *name, uint64_t bytes) {
    off_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  const uint32_t H = c.hidden, F = c.expertFf, HC = c.hcCount, HCD = HC * H;
  const uint32_t maxPools = (opt_.capacity + 3u) / 4u;
  region("res", HCD * 4);
  region("xn", HCD * 4);
  region("cur", H * 4);
  region("hc_di", (c.hcLowrank + HC) * 4);
  region("hc_lo", c.hcLowrank * 4);
  region("hc_inj", HC * 4);
  region("hc_gate", HCD * 4);
  region("ple_emb", H * 4);
  region("ple_key", HCD * 4);
  region("ple_val", H * 4);
  region("ple_gated", HCD * 4);
  region("ple_norm", HCD * 4);
  region("a8", std::max<uint64_t>(uint64_t(A8Slots) * Rec4k, uint64_t(4) * Rec8k));
  region("big", 12288 * 4);
  region("conv", 8192 * 4);
  region("ab", 64 * 4);
  region("gated", 4096 * 4);
  region("q", c.heads * 256 * 4);
  region("iqk", 640 * 4);
  region("iqr", 4 * 128 * 2);
  region("qsa_scores", uint64_t(maxPools) * 4);
  region("qsa_sel", uint64_t(QsaTopPools) * 4);
  // Decode/verify QSA dense attention uses <= ceil(2052/128)=17 chunks
  // (beyond QsaDenseLimit the sparse path uses <= 512/32=16 chunks).
  region("part", uint64_t(c.heads) * 17u * 258 * 4);
  region("attn_o", c.heads * 256 * 4);
  region("tmp", H * 4);
  region("rlog", (c.experts + 1) * 4);
  region("sel", 16 * 4);
  region("wts", 16 * 4);
  region("gu", (c.topK + 1) * 2 * F * 4);
  region("yd", (c.topK + 1) * H * 4);
  region("lp", 32 * 4);
  region("mtp_last_h", HCD * 4);
  region("mtp_chain_h", HCD * 4);
  region("mtp_emb", H * 4);
  region("mtp_cat", uint64_t(HC) * 2 * H * 4);
  scratch_ = gpu_.alloc(at, "qwen4 scratch");

  // Recurrent state (30 GDN layers + 1 PLE 9-token conv ring)
  uint32_t gdnLayers = 0, attnLayers = 0;
  for (bool full : c.fullAttention) (full ? attnLayers : gdnLayers)++;
  gdnLayers_ = gdnLayers;
  mtpKvLayer_ = attnLayers;
  qsaLayers_ = attnLayers + (mtpEnabled_ ? 1u : 0u);
  uint64_t gdnBytes = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
  pleRingOff_ = uint64_t(gdnLayers) * gdnBytes;
  uint64_t pleRingBytes = 9ull * HCD * 4;
  state_ = gpu_.alloc(pleRingOff_ + pleRingBytes, "qwen4 state");

  // Attention KV cache (sparse virtual paged when supported)
  const uint64_t kvTotalBytes = allocate_kv_banks(qsaLayers_);

  // QSA Indexer rawK ([qsaLayers, capacity, 128] FP16) & pooledK ([qsaLayers, capacity/4, 128] FP16)
  uint64_t rawSliceStride = uint64_t(opt_.capacity) * 256u;
  uint64_t poolSliceStride = uint64_t(opt_.capacity / 4u) * 256u;
  uint64_t rawTotal = uint64_t(qsaLayers_) * rawSliceStride;
  uint64_t poolTotal = uint64_t(qsaLayers_) * poolSliceStride;
  if (gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV")) {
    vk::Buffer spR = gpu_.alloc_sparse(rawTotal, "qsa rawK");
    vk::Buffer spP = gpu_.alloc_sparse(poolTotal, "qsa pooledK");
    if (spR.sparseAlign > 0 && spP.sparseAlign > 0 &&
        (rawSliceStride % spR.sparseAlign) == 0 && (uint64_t(1024) * 256u % spR.sparseAlign) == 0 &&
        (poolSliceStride % spP.sparseAlign) == 0 && (uint64_t(256) * 256u % spP.sparseAlign) == 0) {
      qsaRawK_ = std::move(spR);
      qsaPooledK_ = std::move(spP);
      qsaCommitted_ = 0;
    } else {
      gpu_.free(spR);
      gpu_.free(spP);
      qsaRawK_ = gpu_.alloc(rawTotal, "qsa rawK");
      qsaPooledK_ = gpu_.alloc(poolTotal, "qsa pooledK");
      qsaCommitted_ = opt_.capacity;
    }
  } else {
    qsaRawK_ = gpu_.alloc(rawTotal, "qsa rawK");
    qsaPooledK_ = gpu_.alloc(poolTotal, "qsa pooledK");
    qsaCommitted_ = opt_.capacity;
  }

  if (mtpEnabled_) {
    uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    specState_ = gpu_.alloc(state_.size, "spec state backup");
    specGdnQkv_ = gpu_.alloc(uint64_t(gdnLayers) * MaxVerify * C * 4, "spec gdn qkv");
    specGdnAb_ = gpu_.alloc(uint64_t(gdnLayers) * MaxVerify * 2 * c.linValueHeads * 4, "spec gdn ab");
    specHiddens_ = gpu_.alloc(uint64_t(MaxVerify) * HCD * 4, "spec hiddens");
    specPleNorm_ = gpu_.alloc(uint64_t(MaxVerify) * HCD * 4, "spec ple norm");
  }

  uint64_t logitsRegion = uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
  ioLogitsOff_ = uint64_t(HCD) * 4 + 256;
  ioEmbedOff_ = (ioLogitsOff_ + logitsRegion + uint64_t(c.layers) * H * 4 + 4095) & ~uint64_t(4095);
  // Reserve 3 * chunk * H * 4 at ioEmbedOff_: [0..chunk) = token embeddings,
  // [chunk..3*chunk) = double-buffered async PLE staging slots.
  io_ = gpu_.alloc_host(ioEmbedOff_ + 3ull * opt_.chunk * H * 4, "qwen4 io");
  qwen4_alloc_batch();

  if (!hasCoop) {
    // Pre-commit the initial sparse KV/QSA slabs while VRAM is still free, then
    // upload weights (hot tensors first) so batch_/kv_/state_ stay resident.
    ensure_kv(std::min<uint32_t>(opt_.capacity, 4096u));
    qwen4_upload_weights();
    if (!opt_.mmproj.empty())
      vision_ = std::make_unique<VisionModel>(gpu_, opt_.mmproj, spv, opt_.verbose);
  }

  if (!ck_.is_exl3()) {
    auto emb = ck_.weight("text.token_embedding");
    embed_ = ck_.tensor(emb.core).data;
    embedScaleOut_ = ck_.bf16_vector(emb.outputScale);
    embedScaleIn_ = ck_.bf16_vector(emb.inputScale);
  }
  auto tReset = std::chrono::steady_clock::now();
  qwen4_reset();
  double resetSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tReset).count();
  double initSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tInit).count();

  if (opt_.verbose)
    std::fprintf(stderr,
                 "qwen4: %u layers (%u GDN + %u QSA%s), resident %.2f GiB, state %.1f MiB, kv %.1f MiB (%u pos%s)"
                 " [init %.1f s, reset %.2f s]\n",
                 c.layers, gdnLayers, attnLayers, mtpEnabled_ ? " + MTP" : "",
                 gpu_.allocated() / 1073741824.0, state_.size / 1048576.0,
                 (kvTotalBytes + qsaRawK_.size + qsaPooledK_.size) / 1048576.0, opt_.capacity,
                 kv_.sparse ? ", sparse paged" : "", initSec, resetSec);
}

void Model::qwen4_upload_weights() {
  auto tUploadStart = std::chrono::steady_clock::now();
  std::vector<std::string> names;
  std::map<std::string, uint64_t> sizes;
  const auto &m = ck_;
  auto add = [&](const std::string &t) {
    if (!t.empty() && !sizes.count(t))
      names.push_back(t), sizes[t] = m.tensor_size(t);
  };

  std::vector<const sq::Weight *> all;
  for (const char *top : {"text.output_head", "text.hc_head.norm", "text.hc_head.down", "text.hc_head.up"})
    all.push_back(&m.weight(top));

  for (uint32_t i = 0; i < m.config().layers; ++i) {
    std::string p = T4(i);
    std::vector<std::string> ws = {
        p + "hc_attn.norm", p + "hc_attn.down_inject", p + "hc_attn.up",
        p + "hc_ffn.norm",  p + "hc_ffn.down_inject",  p + "hc_ffn.up",
        p + "moe.router",   p + "moe.experts.0.gate",  p + "moe.experts.0.down",
        p + "moe.shared.gate", p + "moe.shared.down",
    };
    if (m.is_exl3()) ws.push_back(p + "moe.experts.0.up");
    if (m.config().fullAttention[i]) {
      for (auto s : {"attention.query", "attention.output", "attention.query_norm",
                     "attention.key_norm", "indexer.qk_proj", "indexer.q_norm", "indexer.k_norm"})
        ws.push_back(p + s);
    } else {
      for (auto s : {"gdn.query", "gdn.output", "gdn.a_projection", "gdn.a_log",
                     "gdn.dt_bias", "gdn.convolution", "gdn.norm"})
        ws.push_back(p + s);
    }
    if (std::find(m.config().pleLayers.begin(), m.config().pleLayers.end(), i) != m.config().pleLayers.end()) {
      for (auto s : {"ple.key", "ple.value", "ple.norm_key", "ple.norm_query", "ple.norm_conv", "ple.conv1d"})
        ws.push_back(p + s);
    }
    for (auto &n : ws) all.push_back(&m.weight(n));
  }

  if (mtpEnabled_) {
    std::vector<const char *> mw = {
        "mtp.input_projection", "mtp.embedding_norm", "mtp.hidden_norm",
        "mtp.hc_head.norm", "mtp.hc_head.down", "mtp.hc_head.up",
        "mtp.layers.0.hc_attn.norm", "mtp.layers.0.hc_attn.down_inject", "mtp.layers.0.hc_attn.up",
        "mtp.layers.0.hc_ffn.norm", "mtp.layers.0.hc_ffn.down_inject", "mtp.layers.0.hc_ffn.up",
        "mtp.layers.0.attention.query", "mtp.layers.0.attention.output",
        "mtp.layers.0.attention.query_norm", "mtp.layers.0.attention.key_norm",
        "mtp.layers.0.indexer.qk_proj", "mtp.layers.0.indexer.q_norm", "mtp.layers.0.indexer.k_norm",
        "mtp.layers.0.moe.router", "mtp.layers.0.moe.experts.0.gate",
        "mtp.layers.0.moe.experts.0.down", "mtp.layers.0.moe.shared.gate",
        "mtp.layers.0.moe.shared.down"};
    if (m.is_exl3()) mw.push_back("mtp.layers.0.moe.experts.0.up");
    for (const char *wname : mw)
      all.push_back(&m.weight(wname));
  }

  for (auto *w : all) {
    add(w->core), add(w->inputScale), add(w->outputScale), add(w->signs), add(w->corrections);
    add(w->suh), add(w->svh);
    add(w->dq), add(w->dqScale), add(w->dqSigns);
    // Check if INT8 / SQ6 has all-1.0 (or absent) inputScale so quant can skip reading scaleIn
    if (w->codec == sq::Codec::I8 || w->codec == sq::Codec::SQ6) {
      if (w->inputScale.empty()) {
        unitInScale_.insert(w->name);
      } else {
        auto si = m.bf16_vector(w->inputScale);
        bool allOne = true;
        for (float v : si) if (v != 1.0f) { allOne = false; break; }
        if (allOne) unitInScale_.insert(w->name);
      }
    }
  }

  if (!m.is_exl3()) {
    for (uint32_t i = 0; i < m.config().layers; ++i)
      for (auto s : {"moe.experts.0.gate", "moe.experts.0.down"}) {
        auto &w = m.weight(T4(i) + s);
        auto map = expert_scale_rows(w);
        vk::Buffer b = gpu_.alloc(map.size() * 4, "scale map");
        gpu_.upload(b, 0, map.data(), map.size() * 4);
        scaleMaps_[w.name] = b;
      }
  }

  if (mtpEnabled_) {
    if (!m.is_exl3()) {
      for (auto s : {"mtp.layers.0.moe.experts.0.gate", "mtp.layers.0.moe.experts.0.down"}) {
        auto &w = m.weight(s);
        auto map = expert_scale_rows(w);
        vk::Buffer b = gpu_.alloc(map.size() * 4, "scale map");
        gpu_.upload(b, 0, map.data(), map.size() * 4);
        scaleMaps_[w.name] = b;
      }
    }
    // Build packed INT8 MTP shortlist head if mtp_proposal is available
    const auto prop = mtp_proposal_order(m.mtp_proposal(), m.config().vocab);
    if (opt_.mtpVocab > 0 && opt_.mtpVocab < m.config().vocab && !prop.empty()) {
      uint32_t target = std::min<uint32_t>(opt_.mtpVocab, uint32_t(prop.size()));
      target = (target / 4u) * 4u;
      std::vector<uint8_t> seen(m.config().vocab, 0);
      mtpVocabIds_.clear();
      mtpVocabIds_.reserve(target);
      // Always include Qwen4 special tokens [248044..248100)
      for (uint32_t id = 248044u; id < 248100u && id < m.config().vocab; ++id) {
        seen[id] = 1;
        mtpVocabIds_.push_back(id);
      }
      for (uint32_t id : prop) {
        if (mtpVocabIds_.size() >= target) break;
        if (id < m.config().vocab && !seen[id]) {
          seen[id] = 1;
          mtpVocabIds_.push_back(id);
        }
      }
      mtpShortlist_ = gpu_.alloc(mtpVocabIds_.size() * 4, "mtp shortlist");
      gpu_.upload(mtpShortlist_, 0, mtpVocabIds_.data(), mtpVocabIds_.size() * 4);
      const auto &hw = m.weight("text.output_head");
      if (hw.codec == sq::Codec::I8 || hw.codec == sq::Codec::SQ6) {
        sq::Bytes hwCore = m.tensor(hw.core);
        sq::Bytes hwScale = m.tensor(hw.outputScale);
        uint64_t rowBytes = hwCore.size / m.config().vocab;
        std::vector<uint8_t> packedCore(mtpVocabIds_.size() * rowBytes);
        std::vector<uint16_t> packedScale(mtpVocabIds_.size());
        const uint16_t *srcScale = reinterpret_cast<const uint16_t *>(hwScale.data);
        for (size_t r = 0; r < mtpVocabIds_.size(); ++r) {
          uint32_t id = mtpVocabIds_[r];
          std::memcpy(packedCore.data() + r * rowBytes, hwCore.data + uint64_t(id) * rowBytes, rowBytes);
          packedScale[r] = srcScale[id];
        }
        mtpHeadCore_ = gpu_.alloc(packedCore.size(), "mtp head core");
        mtpHeadScale_ = gpu_.alloc(packedScale.size() * 2, "mtp head scale");
        gpu_.upload(mtpHeadCore_, 0, packedCore.data(), packedCore.size());
        gpu_.upload(mtpHeadScale_, 0, packedScale.data(), packedScale.size() * 2);
      } else if (hw.codec == sq::Codec::EXL3 || hw.codec == sq::Codec::GGML) {
        std::vector<uint8_t> packedCore;
        std::vector<uint16_t> packedScale;
        auto tShort = std::chrono::steady_clock::now();
        m.decode_head_shortlist(mtpVocabIds_, packedCore, packedScale);
        if (opt_.verbose)
          std::fprintf(stderr, "qwen4 upload: mtp shortlist decode (%zu ids) in %.2f s\n",
                       mtpVocabIds_.size(),
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - tShort).count());
        mtpHeadCore_ = gpu_.alloc(packedCore.size(), "mtp head core");
        mtpHeadScale_ = gpu_.alloc(packedScale.size() * 2, "mtp head scale");
        gpu_.upload(mtpHeadCore_, 0, packedCore.data(), packedCore.size());
        gpu_.upload(mtpHeadScale_, 0, packedScale.data(), packedScale.size() * 2);
      }
    }
    mtpArgmaxBuf_ = gpu_.alloc(4096, "mtp argmax");
  }

  // First-fit decreasing arena placement (up to 1 GiB per arena)
  const uint64_t cap = 1ull << 30;
  std::vector<std::string> order = names;
  std::stable_sort(order.begin(), order.end(),
                   [&](const std::string &a, const std::string &b) { return sizes[a] > sizes[b]; });
  if (!gpu_.info().cooperativeMatrix) {
    // RDNA2: Tier 1 = hot always-read tensors (dense/HC/GDN/QSA/shared/head),
    // Tier 2 = cold routed 256-expert cores. Both stay largest-first inside
    // their tier, so Tier 1 claims the first arenas (VRAM) and only cold
    // routed experts spill into GTT.
    std::stable_partition(order.begin(), order.end(), [](const std::string &n) {
      return n.find("moe.experts.") == std::string::npos;
    });
  }
  std::vector<uint64_t> used, capOf;
  for (auto &n : order) {
    uint64_t sz = (sizes[n] + 64 + 255) & ~uint64_t(255);
    uint32_t a = 0;
    while (a < used.size() && used[a] + sz > capOf[a]) ++a;
    if (a == used.size()) {
      used.push_back(0);
      capOf.push_back(std::max(cap, sz));
    }
    weights_[n] = {a, used[a], sizes[n]};
    used[a] += sz;
  }
  auto tAlloc = std::chrono::steady_clock::now();
  uint64_t arenaBytes = 0;
  for (std::size_t a = 0; a < used.size(); ++a) {
    arenas_.push_back(gpu_.alloc(used[a], "weight arena"));
    arenaBytes += used[a];
  }
  if (opt_.verbose)
    std::fprintf(stderr, "qwen4 upload: %zu arenas (%.2f GiB) allocated in %.2f s\n",
                 arenas_.size(), arenaBytes / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - tAlloc).count());

  auto tCopy = std::chrono::steady_clock::now();
  uint64_t copiedBytes = 0;
  // Optional 16-row interleaved gate/up permutation (§4.2) performed in-place on GPU arenas.
  std::vector<std::string> permTensors;
  permGateUp_ = false;
  if (gpu_.info().cooperativeMatrix && !m.is_exl3() && (m.config().expertFf % 16u == 0u) &&
      (m.config().expertFf <= 512u) && !std::getenv("ENGINE_NO_FUSE_SWIGLU")) {
    bool allShi4 = true;
    for (uint32_t i = 0; i < m.config().layers && allShi4; ++i)
      if (m.weight(T4(i) + "moe.experts.0.gate").codec != sq::Codec::SHI4P)
        allShi4 = false;
    if (allShi4 && mtpEnabled_ &&
        m.weight("mtp.layers.0.moe.experts.0.gate").codec != sq::Codec::SHI4P)
      allShi4 = false;
    if (allShi4) {
      permGateUp_ = true;
      for (uint32_t i = 0; i < m.config().layers; ++i) {
        const auto &gw = m.weight(T4(i) + "moe.experts.0.gate");
        if (!gw.core.empty()) permTensors.push_back(gw.core);
        if (!gw.outputScale.empty()) permTensors.push_back(gw.outputScale);
        if (!gw.corrections.empty()) permTensors.push_back(gw.corrections);
      }
      if (mtpEnabled_) {
        const auto &gw = m.weight("mtp.layers.0.moe.experts.0.gate");
        if (!gw.core.empty()) permTensors.push_back(gw.core);
        if (!gw.outputScale.empty()) permTensors.push_back(gw.outputScale);
        if (!gw.corrections.empty()) permTensors.push_back(gw.corrections);
      }
    }
  }
  // Source mmapped EXL3 shard bytes via pread(): minor-fault page-in through
  // the mmap benchmarks ~2.4x slower than pread on this machine (~200 vs ~680
  // MB/s), and this loop faults in the bulk of the 13.7 GiB checkpoint.
  for (auto &n : names) {
    const Placed &pl = weights_[n];
    if (const auto *sc = m.scatter(n)) {
      uint64_t cur = pl.off;
      for (const auto &chunk : *sc) {
        int fd;
        std::size_t foff;
        if (m.shard_locate(chunk.data, fd, foff))
          gpu_.upload_stage_fd(fd, foff, arenas_[pl.arena], cur, chunk.size);
        else
          gpu_.upload_stage(arenas_[pl.arena], cur, chunk.data, chunk.size);
        cur += chunk.size;
        copiedBytes += chunk.size;
      }
    } else {
      auto b = m.tensor(n);
      int fd;
      std::size_t foff;
      if (m.shard_locate(b.data, fd, foff))
        gpu_.upload_stage_fd(fd, foff, arenas_[pl.arena], pl.off, b.size);
      else
        gpu_.upload_stage(arenas_[pl.arena], pl.off, b.data, b.size);
      copiedBytes += b.size;
    }
  }
  gpu_.upload_flush(); // one submit per staging fill; all arena writes land before any dispatch
  if (permGateUp_ && !permTensors.empty()) {
    auto tPerm = std::chrono::steady_clock::now();
    const uint32_t nExp = m.config().experts, twoF = 2u * m.config().expertFf, nBlks = m.config().expertFf / 16u;
    struct PermPush { uint64_t base; uint32_t nExp, nBlks, blkBytes; };
    gpu_.begin();
    for (const auto &tn : permTensors) {
      const Placed &pl = weights_.at(tn);
      if (pl.size % (uint64_t(nExp) * twoF) != 0) continue;
      const uint32_t blkBytes = uint32_t(16u * (pl.size / (uint64_t(nExp) * twoF)));
      if (blkBytes == 0u || (blkBytes & 15u) != 0u) continue;
      PermPush pp{arenas_[pl.arena].address + pl.off, nExp, nBlks, blkBytes};
      gpu_.dispatch(pipe_["permute_gu"], pp, ((blkBytes >> 4) + 255u) / 256u, nExp);
    }
    gpu_.barrier();
    gpu_.submit_wait();
    if (opt_.verbose)
      std::fprintf(stderr, "qwen4 upload: in-place GPU gate/up permute in %.3f s\n",
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - tPerm).count());
  }
  double copySec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tCopy).count();
  uint64_t stageCpuNs = 0, stageGpuNs = 0, stageDirectNs = 0;
  uint32_t stageFlushes = 0;
  gpu_.upload_stats(stageCpuNs, stageGpuNs, stageDirectNs, stageFlushes);
  if (opt_.verbose)
    std::fprintf(stderr,
                 "qwen4 upload: staged copy split: memcpy %.2f s, gpu %.2f s, "
                 "direct %.2f s (%u flushes)\n",
                 stageCpuNs / 1e9, stageGpuNs / 1e9, stageDirectNs / 1e9, stageFlushes);
  if (opt_.verbose)
    std::fprintf(stderr, "qwen4 upload: %zu tensors (%.2f GiB) uploaded in %.2f s (%.2f GiB/s)\n",
                 names.size(), copiedBytes / 1073741824.0, copySec,
                 copiedBytes / 1073741824.0 / std::max(copySec, 1e-9));

  auto tFadvise = std::chrono::steady_clock::now();
  ck_.release_owned(names, embed_);
  ck_.release_exl3_page_cache();
  if (opt_.verbose)
    std::fprintf(stderr,
                 "qwen4 upload: done in %.2f s total (page-cache release %.2f s)\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - tUploadStart).count(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - tFadvise).count());
}

void Model::qwen4_alloc_batch() {
  const auto &c = ck_.config();
  const uint64_t B = opt_.chunk, H = c.hidden, HC = c.hcCount, HCD = HC * H;
  const uint64_t E = c.topK, F = c.expertFf;
  const uint32_t maxPools = (opt_.capacity + 3u) / 4u;
  uint64_t at = 0;
  auto region = [&](const char *name, uint64_t bytes) {
    boff_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  region("res", B * HCD * 4);
  region("xn", B * HCD * 4);
  region("cur", B * H * 4);
  region("xrot", B * H * 4);
  region("hc_di", B * (c.hcLowrank + HC) * 4);
  region("hc_lo", B * c.hcLowrank * 4);
  region("hc_inj", B * HC * 4);
  region("hc_inj2", B * HC * 4);
  region("hc_gate", B * HCD * 4);
  region("ple_emb", B * H * 4);
  region("ple_key", B * HCD * 4);
  region("ple_val", B * H * 4);
  region("ple_gated", B * HCD * 4);
  region("ple_norm", B * HCD * 4);
  region("recd", std::max<uint64_t>(4 * B * Rec4k, B * Rec8k));
  region("ucols", 2 * 4 * (8192 + 1));
  region("wu", WuBytes);
  region("rece", E * B * Rec4k);
  region("big", B * 12288 * 4);
  region("z", B * 4096 * 4);
  region("conv", B * 8192 * 4);
  region("ab", B * 64 * 4);
  region("gated", B * 4096 * 4);
  region("q", B * c.heads * 256 * 4);
  region("qh", B * c.heads * 256 * 2);
  region("iqk", B * 640 * 4);
  region("iqr", B * 4 * 128 * 2);
  region("qsa_scores", uint64_t(QsaBatch) * maxPools * 4);
  region("qsa_sel", uint64_t(QsaMaxBatch) * QsaTopPools * 4);
  region("qsa_union", uint64_t(QsaMaxBatch / 16u) * QsaMaxUnion * 8);
  region("qsa_union_cnt", uint64_t(QsaMaxBatch / 16u) * 4);
  region("part", uint64_t(PartMaxTokens) * c.heads * 258u * 4);
  region("attn_o", B * c.heads * 256 * 4);
  region("tmp", B * H * 4);
  region("rlog", B * (c.experts + 1) * 4);
  region("sel", B * E * 4);
  region("wts", B * (E + 1) * 4);
  region("cnt", c.experts * 4);
  region("off", c.experts * 4);
  region("actExp", c.experts * 4);
  region("tiles", (c.experts + (B * E) / 64 + 64) * 4);
  region("ind", 6 * 4);
  region("rtok", B * E * 4);
  region("rexp", B * E * 4);
  region("pos", B * E * 4);
  region("gu", B * E * 2 * F * 4);
  region("yd", B * E * H * 4);
  region("gus", B * 2 * F * 4);
  region("ys", B * H * 4);
  region("mtp_emb", B * H * 4);
  region("mtp_cat", B * HC * 2 * H * 4);
  region("dqexp", DqExpandBytes);
  region("dqzero", 256);
  batch_ = gpu_.alloc(at, "qwen4 prefill scratch");
  gpu_.fill_zero(batch_);
}

void Model::qwen4_ensure_qsa(uint32_t needPositions) {
  if (!qsaRawK_.sparse || needPositions <= qsaCommitted_)
    return;
  constexpr uint32_t SlabTokens = 1024;
  uint32_t target = ((needPositions + SlabTokens - 1) / SlabTokens) * SlabTokens;
  if (target > opt_.capacity) target = opt_.capacity;
  if (target <= qsaCommitted_) return;
  gpu_.bind_sparse_slices(qsaRawK_, qsaLayers_, uint64_t(opt_.capacity) * 256u,
                          uint64_t(qsaCommitted_) * 256u, uint64_t(target) * 256u, "qsa rawK slab");
  gpu_.bind_sparse_slices(qsaPooledK_, qsaLayers_, uint64_t(opt_.capacity / 4u) * 256u,
                          uint64_t(qsaCommitted_ / 4u) * 256u, uint64_t(target / 4u) * 256u, "qsa pool slab");
  qsaCommitted_ = target;
}

void Model::qwen4_reset() {
  pos_ = 0;
  mropeActive_ = false;
  ropeDelta_ = 0;
  ropeCoords_.clear();
  pleTokenRing_[0] = ple::missing_token;
  pleTokenRing_[1] = ple::missing_token;
  lastLogits_.clear();
  gpu_.fill_zero(state_);
  reset_kv_banks();
  if (qsaRawK_.sparse) {
    if (qsaCommitted_ > 0) {
      gpu_.fill_zero_slices(qsaRawK_, qsaLayers_, uint64_t(opt_.capacity) * 256u,
                            uint64_t(qsaCommitted_) * 256u);
      gpu_.fill_zero_slices(qsaPooledK_, qsaLayers_, uint64_t(opt_.capacity / 4u) * 256u,
                            uint64_t(qsaCommitted_ / 4u) * 256u);
    }
  } else {
    gpu_.fill_zero(qsaRawK_);
    gpu_.fill_zero(qsaPooledK_);
  }
}

void Model::qwen4_linear(const std::string &name, uint64_t in, uint32_t T, uint64_t y,
                         uint32_t ldy, uint32_t split, uint64_t y2, uint32_t ldy2,
                         bool batchMode, bool verifyMode, bool inFp16, bool outFp16,
                         bool swiglu, uint32_t xStride) {
  const sq::Weight &w = ck_.weight(name);
  if (w.codec != sq::Codec::I8)
    throw sq::Error("qwen4_linear: expected I8 on " + name);
  const uint32_t K = uint32_t(w.k), N = uint32_t(w.n);
  const uint32_t recStride = (K > 4096u) ? Rec8k : Rec4k;
  const uint64_t siAddr = unitInScale_.count(w.name) ? 0ull : addr(w.inputScale);
  const uint64_t signs = w.rotated ? addr(w.signs) : 0ull;
  const uint32_t xs = xStride ? xStride : K;
  const std::string qKey = std::string(swiglu ? "quant_swiglu" : "quant") +
                           (inFp16 ? "_h_" : "_") + std::to_string(K);

  const bool dq = !w.dq.empty();
  if (dq && (siAddr != 0ull || swiglu)) throw sq::Error("qwen4_linear: SQ copy needs unit input scale on " + name);
  if (dq && !batchMode) {
    // Rotated SQ copy (decode and MTP verify): activations quantized with the copy's
    // H512 signs; one batch column per gl_WorkGroupID.y, rows addressed through a zero
    // selector so every column reads the same weight rows.
    const uint64_t recs = verifyMode ? batch_.address + boff_["recd"] : scratch_.address + off_["a8"];
    QuantPush q{in, addr(w.dqSigns), 0, 0, 0, 0, recs, K, xs, 0, 0, recStride};
    gpu_.dispatch(pipe_.at(qKey), q, T);
    gpu_.barrier();
    const auto &gp = pipe_.at(w.dqBits == 4u ? "sq4_32" : "sq5_32");
    const uint64_t rowBytes = uint64_t(K / 32u) * (4u * w.dqBits + 1u);
    const uint64_t zero = batch_.address + boff_["dqzero"];
    const bool batched = verifyMode && T >= 2u && T <= MaxVerify;
    auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
      if (a >= b) return;
      if (batched) {
        // MTP verify: decode each SQ block once and apply it to all T records.
        GemvSqBPush g{addr(w.dq) + a * rowBytes, recs, addr(w.dqScale) + a * 2, dst + (a - origin) * 4,
                      0, 0, 0, K, uint32_t(b - a), recStride, ld, T};
        gpu_.dispatch(pipe_.at(w.dqBits == 4u ? "sqbv4_32" : "sqbv5_32"), g, uint32_t((b - a + 3) / 4), 1);
        return;
      }
      GemvSqPush g{addr(w.dq) + a * rowBytes, recs, addr(w.dqScale) + a * 2,
                   dst + (a - origin) * 4, zero, K, uint32_t(b - a), recStride, ld};
      gpu_.dispatch(gp, g, uint32_t((b - a + 3) / 4), T);
    };
    if (split == 0) run(0, N, y, ldy, 0);
    else { run(0, split, y, ldy, 0); run(split, N, y2, ldy2, split); }
    return;
  }

  if (!batchMode && !verifyMode) {
    // T == 1 decode (or T == 4 for MTP eh_proj when T > 1 uses verify path)
    const uint64_t recs = scratch_.address + off_["a8"];
    QuantPush q{in, signs, siAddr, 0, 0, 0, recs, K, xs, 0, 0, recStride};
    gpu_.dispatch(pipe_.at(qKey), q, T);
    gpu_.barrier();
    const bool use16 = (K <= 512u);
    const auto &gp = pipe_.at(use16 ? "gemv_i8_16" : "gemv_i8");
    const uint32_t rowsPerWg = use16 ? 8u : 4u;
    auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
      if (a >= b) return;
      GemvI8Push g{addr(w.core) + a * K, recs, addr(w.outputScale) + a * 2,
                   dst + (a - origin) * 4, 0, K, uint32_t(b - a), recStride, ld};
      gpu_.dispatch(gp, g, uint32_t((b - a + rowsPerWg - 1) / rowsPerWg), T);
    };
    if (split == 0) run(0, N, y, ldy, 0);
    else { run(0, split, y, ldy, 0); run(split, N, y2, ldy2, split); }
    return;
  }

  if (verifyMode) {
    const uint64_t recs = batch_.address + boff_["recd"];
    QuantPush q{in, signs, siAddr, 0, 0, 0, recs, K, xs, 0, 0, recStride};
    gpu_.dispatch(pipe_.at(qKey), q, T);
    gpu_.barrier();
    const auto &gp = pipe_.at("gemv_i8_b" + std::to_string(T));
    auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
      if (a >= b) return;
      GemvI8BPush g{addr(w.core) + a * K, recs, addr(w.outputScale) + a * 2,
                    dst + (a - origin) * 4, K, uint32_t(b - a), recStride, ld};
      gpu_.dispatch(gp, g, uint32_t((b - a + 3) / 4));
    };
    if (split == 0) run(0, N, y, ldy, 0);
    else { run(0, split, y, ldy, 0); run(split, N, y2, ldy2, split); }
    return;
  }

  // Prefill GEMM path (batchMode == true)
  const uint64_t BA = batch_.address;
  const uint64_t recs = BA + boff_["recd"];
  const uint64_t ucols = BA + boff_["ucols"];
  const uint64_t wu = BA + boff_["wu"];
  uint64_t wCore, wScale, qSigns = signs;
  if (dq) {
    if (uint64_t(N) * K > DqExpandBytes) throw sq::Error("qwen4_linear: SQ expand scratch too small for " + name);
    gpu_.barrier(); // the previous GEMM may still read the expand scratch
    struct { uint64_t src, dst; uint32_t blocks; } ex{addr(w.dq), BA + boff_["dqexp"], N * (K / 32u)};
    gpu_.dispatch(pipe_.at(w.dqBits == 4u ? "sq_expand_4" : "sq_expand_5"), ex, (ex.blocks + 63u) / 64u);
    wCore = BA + boff_["dqexp"];
    wScale = addr(w.dqScale);
    qSigns = addr(w.dqSigns);
  } else {
    wCore = addr(w.core);
    wScale = addr(w.outputScale);
  }
  QuantPush q{in, qSigns, siAddr, 0, 0, 0, recs, K, xs, 0, 0, recStride};
  gpu_.dispatch(pipe_.at(qKey), q, T);
  gpu_.barrier();

  struct { uint64_t a8, ucols; uint32_t T, K; } un{recs, ucols, T, K};
  gpu_.dispatch(pipe_.at(K > 4096u ? "outlier_union_8k" : "outlier_union"), un, 1);
  gpu_.barrier();
  struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } ga{wCore, ucols, wu, K, 0, N};
  gpu_.dispatch(pipe_["outlier_gather"], ga, (N + 31u) / 32u, K / 32u);
  gpu_.barrier();

  const bool use128 = gpu_.info().cooperativeMatrix && (T >= 128u);
  const std::string gp = use128
      ? (K > 4096u ? "gemm_i8_128_8k" : (outFp16 ? "gemm_i8_128_h" : "gemm_i8_128"))
      : (K > 4096u ? "gemm8_32_8k" : (outFp16 ? "gemm8_32_h" : "gemm8_32"));
  const uint32_t tm = use128 ? 128u : 64u;
  auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
    if (a >= b) return;
    GemmPush g{wCore, recs, wScale, dst, 0, 0, wu, 0,
               K, uint32_t(b - a), 0, uint32_t(a), T, ld, uint32_t(a - origin), N, 0};
    gpu_.dispatch(pipe_.at(gp), g, uint32_t((b - a + 127) / 128), (T + tm - 1) / tm, 1);
  };
  if (split == 0) run(0, N, y, ldy, 0);
  else { run(0, split, y, ldy, 0); run(split, N, y2, ldy2, split); }
}

void Model::qwen4_hc_mix(const std::string &prefix, bool hasInject, uint64_t xn, uint32_t T,
                         uint64_t curOut, uint64_t injOut, bool batchMode, bool verifyMode,
                         bool a8Ready, bool outFp16) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, LR = c.hcLowrank, HCD = HC * H;
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  uint64_t di = base + om.at("hc_di");
  const uint32_t diRows = hasInject ? (LR + HC) : LR;
  const std::string downName = prefix + (hasInject ? ".down_inject" : ".down");
  const sq::Weight &wd = ck_.weight(downName);
  const sq::Weight &wuW = ck_.weight(prefix + ".up");
  const uint64_t recs = base + om.at((batchMode || verifyMode) ? "recd" : "a8");

  if (!a8Ready || wd.rotated || !unitInScale_.count(wd.name)) {
    const uint64_t siAddr = unitInScale_.count(wd.name) ? 0ull : addr(wd.inputScale);
    const uint64_t signs = wd.rotated ? addr(wd.signs) : 0ull;
    QuantPush q{xn, signs, siAddr, 0, 0, 0, recs, HCD, HCD, 0, 0, Rec8k};
    gpu_.dispatch(pipe_["quant_h_8192"], q, T);
    gpu_.barrier();
  }

  if (batchMode) {
    const uint64_t ucols = base + om.at("ucols");
    const uint64_t wu = base + om.at("wu");

    struct { uint64_t a8, ucols; uint32_t T, K; } un{recs, ucols, T, HCD};
    gpu_.dispatch(pipe_["outlier_union_8k"], un, 1);
    gpu_.barrier();
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } ga{addr(wd.core), ucols, wu, HCD, 0, LR};
    gpu_.dispatch(pipe_["outlier_gather"], ga, (LR + 31u) / 32u, HCD / 32u);
    gpu_.barrier();

    const bool use128 = gpu_.info().cooperativeMatrix && (T >= 128u);
    const uint32_t tm = use128 ? 128u : 64u;
    GemmPush g{addr(wd.core), recs, addr(wd.outputScale), di, 0, 0, wu, 0,
               HCD, LR, 0, 0, T, LR, 0, LR, 0};
    gpu_.dispatch(pipe_.at(use128 ? "gemm_i8_128_8k" : "gemm8_32_8k"), g, (LR + 127u) / 128u, (T + tm - 1u) / tm, 1);
    if (hasInject && injOut != 0ull) {
      HcInjectPush gi{addr(wd.core) + uint64_t(LR) * HCD, recs, addr(wd.outputScale) + uint64_t(LR) * 2u,
                      injOut, HCD, T, Rec8k, 1.0f / float(HC)};
      gpu_.dispatch(pipe_["q4_hc_inject"], gi, (T + 15u) / 16u);
    }
    gpu_.barrier();

    HcSiluQuantPush sqp{di, 0ull, recs, T, HC, LR, Rec256};
    gpu_.dispatch(pipe_["q4_hc_silu_quant"], sqp, (T + 3u) / 4u);
    gpu_.barrier();

    struct { uint64_t a8, ucols; uint32_t T, K; } unUp{recs, ucols, T, LR};
    gpu_.dispatch(pipe_["outlier_union_256"], unUp, 1);
    gpu_.barrier();
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaUp{addr(wuW.core), ucols, wu, LR, 0, HCD};
    gpu_.dispatch(pipe_["outlier_gather"], gaUp, (HCD + 31u) / 32u, LR / 32u);
    gpu_.barrier();

    const uint32_t upTm = gpu_.info().cooperativeMatrix ? 128u : 64u;
    HcUpMixGemmPush um{addr(wuW.core), recs, addr(wuW.outputScale), wu, xn, curOut, H, T};
    gpu_.dispatch(pipe_[outFp16 ? "q4_hc_up_mix_gemm_h" : "q4_hc_up_mix_gemm"], um, H / 32u, (T + upTm - 1u) / upTm);
    gpu_.barrier();
    return;
  }

  // Fast fused decode (T=1) & verify (T=2..5) HC path:
  //   down_inject (gemv_i8 / gemv_i8_bt) -> q4_hc_silu_quant -> q4_hc_up_mix_dec (3 dispatches, 3 barriers!)
  if (!verifyMode) {
    GemvI8Push g{addr(wd.core), recs, addr(wd.outputScale), di, 0, HCD, diRows, Rec8k, diRows};
    gpu_.dispatch(pipe_["gemv_i8"], g, (diRows + 3u) / 4u, T);
  } else {
    GemvI8BPush g{addr(wd.core), recs, addr(wd.outputScale), di, HCD, diRows, Rec8k, diRows};
    // HC down (K = 8192, ~260 rows): one row per workgroup, K split over its 4 subgroups
    if (std::getenv("ENGINE_NO_HC_SPLIT")) gpu_.dispatch(pipe_.at("gemv_i8_b" + std::to_string(T)), g, (diRows + 3u) / 4u);
    else gpu_.dispatch(pipe_.at("gemv_i8_b" + std::to_string(T) + "_s4"), g, diRows);
  }
  gpu_.barrier();

  HcSiluQuantPush sqp{di, hasInject ? injOut : 0ull, recs, T, HC, diRows, Rec256};
  gpu_.dispatch(pipe_["q4_hc_silu_quant"], sqp, (T + 3u) / 4u);
  gpu_.barrier();

  HcUpMixDecPush um{addr(wuW.core), recs, addr(wuW.outputScale), xn, curOut, H, 0u};
  gpu_.dispatch(pipe_.at("q4_hc_up_mix_dec" + std::to_string(T)), um, H / 8u);
  gpu_.barrier();
}

void Model::qwen4_record_qsa_layer(const std::string &p, uint32_t attnIdx, uint64_t cur, uint32_t T,
                                   uint32_t pos0, uint64_t outAddr, bool batchMode, bool verifyMode,
                                   bool outFp16, bool inFp16) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  auto R = [&](const char *n) { return base + om.at(n); };

  const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256;
  const uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kv_row_bytes();
  const uint64_t kc = kv_layer_address(attnIdx), vc = kc + kvBytes;
  const uint64_t rawK = qsaRawK_.address + uint64_t(attnIdx) * uint64_t(opt_.capacity) * 256u;
  const uint64_t pooledK = qsaPooledK_.address + uint64_t(attnIdx) * uint64_t(opt_.capacity / 4u) * 256u;

  // 1. QKV+gate projection & indexer QK projection in parallel
  // For decode/verify, launch indexer.qk_proj BEFORE qwen4_linear's quant barrier to fill idle CUs!
  if (!batchMode) {
    if (verifyMode) {
      Bf16BatchedPush iq{addr(p + "indexer.qk_proj"), cur, R("iqk"), 0ull, H, H, H, 640u, 640u};
      gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(T)), iq, (640u + 3u) / 4u);
    } else {
      Bf16Push iq{addr(p + "indexer.qk_proj"), cur, R("iqk"), H, 640u};
      gpu_.dispatch(pipe_["gemv_bf16"], iq, (640u + 3u) / 4u);
    }
    qwen4_linear(p + "attention.query", cur, T, R("big"), QW, 0, 0, 0, false, verifyMode, false, false);
  } else {
    qwen4_linear(p + "attention.query", cur, T, R("big"), QW, 0, 0, 0, true, false, inFp16, false);
    Bf16BPush iq{addr(p + "indexer.qk_proj"), cur, R("iqk"), H, 640u, T};
    gpu_.dispatch(pipe_[inFp16 ? "gemm_bf16_h" : "gemm_bf16"], iq, (640u + 63u) / 64u, (T + 63u) / 64u);
  }
  gpu_.barrier();
  stamp("attn.in");

  // 2. Attention prep (Q/K norm + RoPE + KV write) & Indexer prep (Q norm+RoPE + rawK write)
  const uint64_t rpBuf = mropeActive_ ? ropePosBuf_.address : 0ull;
  PrepPush pp{R("big"), addr(p + "attention.query_norm"), addr(p + "attention.key_norm"),
              R("q"), kc, vc, batchMode ? R("qh") : 0ull,
              c.heads, c.kvHeads, pos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta, rpBuf, 0, 0u};
  gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, T);
  QsaPrepPush qp{R("iqk"), addr(p + "indexer.q_norm"), R("iqr"), rawK,
                 pos0, c.rotaryDim, 640u, c.eps, c.ropeTheta, rpBuf, 0, 0u};
  gpu_.dispatch(pipe_["q4_qsa_prep"], qp, 5u, T);
  gpu_.barrier();

  // 3. Build any newly completed 4-token indexer pools
  const uint32_t prevPools = pos0 >> 2;
  const uint32_t newPools = (pos0 + T) >> 2;
  if (newPools > prevPools) {
    QsaPoolPush pl{rawK, addr(p + "indexer.k_norm"), pooledK, prevPools, c.rotaryDim, c.eps, c.ropeTheta,
                   rpBuf, 0, 0u};
    gpu_.dispatch(pipe_["q4_qsa_pool"], pl, newPools - prevPools);
    gpu_.barrier();
  }

  // 4. Attention core: exact dense path when pos + 1 <= 2051, exact QSA top-512 sparse path beyond!
  const uint64_t gateBase = R("big") + uint64_t(c.heads * 256 + c.kvHeads * 256) * 4;
  if (!batchMode) {
    const uint32_t maxPos = pos0 + T;
    if (maxPos <= QsaDenseLimit) {
      if (!verifyMode) {
        uint32_t chunks = (maxPos + AttnChunk - 1) / AttnChunk;
        AttnPush at{R("q"), kc, vc, R("part"), c.heads, c.kvHeads, maxPos, opt_.capacity, chunks};
        gpu_.dispatch(pipe_["attn_dec"], at, c.kvHeads, chunks);
        gpu_.barrier();
        MergePush mg{R("part"), gateBase, R("attn_o"), chunks, maxPos, 0, c.heads, AttnChunk};
        gpu_.dispatch(pipe_["attn_merge"], mg, c.heads);
      } else {
        const uint32_t chunks = (maxPos + AttnChunk - 1) / AttnChunk;
        if (gpu_.info().cooperativeMatrix) {
          AttnPush at{R("q"), kc, vc, R("part"), c.heads, c.kvHeads, pos0, opt_.capacity, chunks};
          gpu_.dispatch(pipe_.at("attn_dec_b" + std::to_string(T)), at, c.kvHeads, chunks);
        } else {
          // RDNA2: one attn_dec dispatch per verify token. chunksT <= chunks so
          // attn_dec.comp:108 (p.n - chunk*CHUNK) never underflows.
          for (uint32_t t = 0; t < T; ++t) {
            const uint32_t nt = pos0 + t + 1;
            const uint32_t chunksT = (nt + AttnChunk - 1) / AttnChunk;
            AttnPush at{R("q") + uint64_t(t) * c.heads * 256u * 4u, kc, vc,
                        R("part") + uint64_t(t) * c.heads * chunks * 258u * 4u,
                        c.heads, c.kvHeads, nt, opt_.capacity, chunks};
            gpu_.dispatch(pipe_["attn_dec"], at, c.kvHeads, chunksT);
          }
        }
        gpu_.barrier();
        MergePush mg{R("part"), gateBase, R("attn_o"), chunks, pos0 + 1, QW, c.heads, AttnChunk};
        gpu_.dispatch(pipe_["attn_merge"], mg, c.heads, T);
      }
    } else {
      // Long context (pos + 1 > 2051): QSA score -> radix top-512 -> O(1) sparse attention!
      const uint32_t maxRealPools = (pos0 + T) >> 2;
      const uint32_t scoreStride = (opt_.capacity + 3u) / 4u;
      QsaScorePush sc{R("iqr"), pooledK, R("qsa_scores"), pos0, scoreStride};
      gpu_.dispatch(pipe_["q4_qsa_score"], sc, (maxRealPools + 3u) / 4u, T);
      gpu_.barrier();
      QsaTopkPush tk{R("qsa_scores"), R("qsa_sel"), pos0, scoreStride, QsaTopPools};
      gpu_.dispatch(pipe_.at(q4_topk_key(maxRealPools, scoreStride)), tk, T);
      gpu_.barrier();
      if (!verifyMode || !gpu_.info().cooperativeMatrix) {
        const uint32_t chunks = QsaTopPools / 32u; // 16 chunks of 32 pools (128 cells each)
        QsaAttnPush sa{R("q"), kc, vc, R("qsa_sel"), R("part"), gateBase,
                       c.heads, c.kvHeads, pos0, opt_.capacity, chunks, QsaTopPools, QW};
        gpu_.dispatch(pipe_["q4_qsa_attn_dec"], sa, c.kvHeads, chunks, T);
        gpu_.barrier();
        // Verify tokens are gated per row, so gateStride must be QW (not 0).
        MergePush mg{R("part"), gateBase, R("attn_o"), chunks, (chunks - 1u) * 128u + 1u,
                     verifyMode ? QW : 0u, c.heads, 128u};
        gpu_.dispatch(pipe_["attn_merge"], mg, c.heads, T);
      } else {
        // Grouped WMMA QSA attention across all T verify tokens (loads shared KV union ONCE!)
        QsaUnionPush un{R("qsa_sel"), R("qsa_union"), R("qsa_union_cnt"), pos0, T, QsaTopPools, QsaMaxUnion};
        gpu_.dispatch(pipe_["q4_qsa_union"], un, 1u);
        gpu_.barrier();
        const uint32_t chunks = T * (QsaTopPools / 32u) + 1u;
        QsaAttnBPush sab{R("q"), kc, vc, R("qsa_union"), R("qsa_union_cnt"), R("part"),
                         c.heads, c.kvHeads, pos0, opt_.capacity, chunks, 0u};
        gpu_.dispatch(pipe_.at("q4_qsa_attn_b" + std::to_string(T)), sab, c.kvHeads, chunks);
        gpu_.barrier();
        QsaMergePush mg{R("part"), gateBase, R("attn_o"), R("qsa_union_cnt"), chunks, QW, c.heads, 0u};
        gpu_.dispatch(pipe_["q4_qsa_merge"], mg, c.heads, T);
      }
    }
    gpu_.barrier();
    stamp("attn.core");
    qwen4_linear(p + "attention.output", R("attn_o"), T, outAddr, H, 0, 0, 0, false, verifyMode, false, false);
    gpu_.barrier();
    stamp("attn.out");
    return;
  }

  // Prefill attention core (batchMode == true):
  // - Dense WMMA FlashAttention for prefix tokens with pos < 2051
  // - QSA block-sparse attention in sub-batches of QsaBatch for tokens with pos >= 2051
  const uint32_t denseT = (pos0 < QsaDenseLimit) ? std::min(T, QsaDenseLimit - pos0) : 0u;
  if (denseT > 0) {
    if (!gpu_.info().cooperativeMatrix) {
      // RDNA2: Wave32 FP32-FMA FlashAttention (attn_fa_rdna2, BM=16, BN=64).
      // fa_splits splits short chunks over 64-key blocks; full denseT=2051 runs
      // in ~30-40 ms/layer (well below amdgpu's 2,000 ms compute ring timeout).
      uint32_t kbPer = 0;
      uint32_t splits = fa_splits(denseT, pos0, kbPer);
      if (splits > 1) {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW, R("part"), kbPer, 0};
        gpu_.dispatch(pipe_["attn_fa_s"], fa, (denseT + 15u) / 16u, c.kvHeads, splits);
        gpu_.barrier();
        FaMergePush mg{R("part"), gateBase, R("attn_o"), splits, denseT, c.heads, QW};
        gpu_.dispatch(pipe_["attn_fa_merge_h"], mg, denseT, c.heads);
      } else {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW};
        gpu_.dispatch(pipe_["attn_fa_h"], fa, (denseT + 15u) / 16u, c.kvHeads);
      }
      gpu_.barrier();
    } else {
      uint32_t kbPer = 0;
      uint32_t splits = fa_splits(denseT, pos0, kbPer);
      if (splits > 1) {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW, R("part"), kbPer, 0};
        gpu_.dispatch(pipe_["attn_fa_s"], fa, (denseT + 15u) / 16u, c.kvHeads, splits);
        gpu_.barrier();
        FaMergePush mg{R("part"), gateBase, R("attn_o"), splits, denseT, c.heads, QW};
        gpu_.dispatch(pipe_["attn_fa_merge_h"], mg, denseT, c.heads);
      } else {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW};
        gpu_.dispatch(pipe_["attn_fa_h"], fa, (denseT + 15u) / 16u, c.kvHeads);
      }
      gpu_.barrier();
    }
  }
  if (denseT < T) {
    const uint64_t qsaScoresBytes = uint64_t(QsaBatch) * ((opt_.capacity + 3u) / 4u) * 4u;
    const uint32_t totalMaxPools = (pos0 + T) >> 2;
    const uint32_t scoreStride = std::max<uint32_t>(16u, (totalMaxPools + 3u) & ~3u);
    uint32_t maxBt = uint32_t(std::min<uint64_t>(QsaMaxBatch, qsaScoresBytes / (uint64_t(scoreStride) * 4u)));
    maxBt = std::max<uint32_t>(16u, maxBt & ~15u);
    // Non-cooperative long-chunk guard: split a QSA layer's sparse sub-batches
    // into multiple GPU submissions so no single submit approaches the amdgpu 2 s
    // compute ring timeout. Semantics are unchanged (same dispatches/order).
    // The capability gate matches the MTP tail-drain and src/vision.cpp:611.
    const bool qsaSplit = !gpu_.info().cooperativeMatrix && batchMode && T > 2048 && !verifyMode;
    uint32_t qsaSubmitTokens = 0;
    for (uint32_t t0 = denseT; t0 < T; t0 += maxBt) {
      const uint32_t bt = std::min(maxBt, T - t0);
      const uint32_t bPos0 = pos0 + t0;
      const uint32_t maxRealPools = (bPos0 + bt) >> 2;
      if (gpu_.info().cooperativeMatrix) {
        if (bt >= 16u) {
          QsaScoreWmmaPush sc{R("iqr") + uint64_t(t0) * 4u * 256u, pooledK, R("qsa_scores"),
                              bPos0, scoreStride, bt, maxRealPools};
          gpu_.dispatch(pipe_["q4_qsa_score_wmma"], sc, (maxRealPools + 63u) / 64u, (bt + 15u) / 16u);
        } else {
          QsaScorePush sc{R("iqr") + uint64_t(t0) * 4u * 256u, pooledK, R("qsa_scores"), bPos0, scoreStride};
          gpu_.dispatch(pipe_["q4_qsa_score"], sc, (maxRealPools + 3u) / 4u, bt);
        }
      } else {
        // RDNA2: always the non-WMMA pool scorer (grid y = token sub-batch).
        QsaScorePush sc{R("iqr") + uint64_t(t0) * 4u * 256u, pooledK, R("qsa_scores"), bPos0, scoreStride};
        gpu_.dispatch(pipe_["q4_qsa_score"], sc, (maxRealPools + 3u) / 4u, bt);
      }
      gpu_.barrier();
      QsaTopkPush tk{R("qsa_scores"), R("qsa_sel"), bPos0, scoreStride, QsaTopPools};
      gpu_.dispatch(pipe_.at(q4_topk_key(maxRealPools, scoreStride)), tk, bt);
      gpu_.barrier();
      const uint32_t numTiles = (bt + 15u) / 16u;
      QsaUnionPush un{R("qsa_sel"), R("qsa_union"), R("qsa_union_cnt"), bPos0, bt, QsaTopPools, QsaMaxUnion};
      gpu_.dispatch(pipe_["q4_qsa_union"], un, numTiles);
      gpu_.barrier();
      QsaFaPush qf{R("qh") + uint64_t(t0) * c.heads * 256u * 2u, kc, vc,
                   R("qsa_union"), R("qsa_union_cnt"),
                   gateBase + uint64_t(t0) * QW * 4u,
                   R("attn_o") + uint64_t(t0) * c.heads * 256u * 2u,
                   c.heads, c.kvHeads, bPos0, opt_.capacity, bt, QW, QsaMaxUnion};
      gpu_.dispatch(pipe_["q4_qsa_fa_h"], qf, numTiles, c.kvHeads);
      gpu_.barrier();
      if (qsaSplit) {
        qsaSubmitTokens += bt;
        if (qsaSubmitTokens >= QsaSubmitTokenBudget && (t0 + bt) < T) {
          stamp("attn.core");
          gpu_.submit_wait();
          collect_timing();
          gpu_.begin();
          stamps_.clear();
          stamp("start");
          qsaSubmitTokens = 0;
        }
      }
    }
  }
  stamp("attn.core");

  qwen4_linear(p + "attention.output", R("attn_o"), T, outAddr, H, 0, 0, 0, true, false, true, outFp16);
  gpu_.barrier();
  stamp("attn.out");
}

void Model::qwen4_layer_decode(uint32_t i, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                               bool normDone, uint64_t nextNormW) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };
  const std::string p = T4(i);

  // Optional PLE injection at layer 1 (before hc_attn)
  const bool isPle = pleTable_ && std::find(c.pleLayers.begin(), c.pleLayers.end(), i) != c.pleLayers.end();
  if (isPle) {
    qwen4_linear(p + "ple.key", R("ple_emb"), 1, R("ple_key"), HCD, 0, 0, 0, false, false);
    gpu_.barrier();
    qwen4_linear(p + "ple.value", R("ple_emb"), 1, R("ple_val"), H, 0, 0, 0, false, false);
    gpu_.barrier();
    PleGatePush pg{R("ple_key"), R("res"), R("ple_val"),
                   addr(p + "ple.norm_key"), addr(p + "ple.norm_query"), addr(p + "ple.norm_conv"),
                   R("ple_gated"), R("ple_norm"), H, HC, c.eps};
    gpu_.dispatch(pipe_["q4_ple_gate"], pg, HC, 1);
    gpu_.barrier();
    PleConvPush pc{R("ple_norm"), R("ple_gated"), R("res"), addr(p + "ple.conv1d"),
                   state_.address + pleRingOff_, 0ull, HCD, 1};
    gpu_.dispatch(pipe_["q4_ple_conv_add"], pc, HCD / 128u);
    gpu_.barrier();
    stamp("ple");
    normDone = false;
  }

  if (!normDone) {
    HcNormPush nm{R("res"), addr(p + "hc_attn.norm"), R("xn"), R("a8"), H, HC, Rec8k, c.eps};
    gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, 1);
    gpu_.barrier();
  }
  qwen4_hc_mix(p + "hc_attn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);
  stamp("hc.attn");

  if (!c.fullAttention[i]) {
    const uint64_t gdnBytes = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t st = state_.address + uint64_t(gdnIdx) * gdnBytes;
    const uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    // Launch gdn.a_projection BEFORE gdn.query's quant barrier to overlap with 1-WG quant!
    Bf16Push ab{addr(p + "gdn.a_projection"), R("cur"), R("ab"), H, 2 * c.linValueHeads};
    gpu_.dispatch(pipe_["gemv_bf16"], ab, (2 * c.linValueHeads + 3) / 4);
    qwen4_linear(p + "gdn.query", R("cur"), 1, R("big"), 12288, 0, 0, 0, false, false);
    gpu_.barrier();
    stamp("gdn.in");
    ConvPush cv{R("big"), addr(p + "gdn.convolution"), ring, R("conv"), C, c.linKeyHeads, 128, c.eps};
    gpu_.dispatch(pipe_["gdn_conv"], cv, C / 128);
    gpu_.barrier();
    RecPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
               st, R("gated"), addr(p + "gdn.norm"), R("big") + uint64_t(C) * 4,
               c.linKeyHeads, c.linValueHeads, c.eps};
    if (std::getenv("ENGINE_NO_GDN_SPLIT")) {
      gpu_.dispatch(pipe_["gdn_rec_q4"], rc, c.linValueHeads);
    } else {
      // as verify: the split small-batch recurrence with T = 1, state updated in place
      RecSPush rs{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"), st, st, R("gated"),
                  addr(p + "gdn.norm"), R("big") + uint64_t(C) * 4, c.linKeyHeads, c.linValueHeads, 1u, C, 0u, c.eps};
      gpu_.dispatch(pipe_["gdn_rec_s4_q4"], rs, c.linValueHeads * gdnSpl_);
      gpu_.barrier();
      gpu_.dispatch(pipe_["gdn_norm_gate_q4"], rs, c.linValueHeads, 1u);
    }
    gpu_.barrier();
    stamp("gdn.core");
    qwen4_linear(p + "gdn.output", R("gated"), 1, R("tmp"), H, 0, 0, 0, false, false);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    qwen4_record_qsa_layer(p, attnIdx, R("cur"), 1, pos0, R("tmp"), false, false, false);
  }

  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr(p + "hc_ffn.norm"), R("xn"), R("a8"), H, 0, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_x16"], hc1, 1);
  gpu_.barrier();
  qwen4_hc_mix(p + "hc_ffn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);
  stamp("hc.ffn");

  // MoE + shared expert (overlap 1-WG shared-gate quant with router!)
  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sg = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sd = ck_.weight(p + "moe.shared.down");
  const uint64_t sgA8 = R("a8") + uint64_t(gw.codec == sq::Codec::EXL3 ? 2u * E : E) * Rec4k;
  Bf16Push rt{addr(p + "moe.router"), R("cur"), R("rlog"), H, c.experts + 1};
  gpu_.dispatch(pipe_["gemv_bf16"], rt, (c.experts + 1 + 3) / 4);
  // Shared expert: with decode-only SQ copies (ENGINE_DENSE_SQ) its activations are quantized with the
  // copies' H512 signs, so the SQ GEMVs below read about half the bytes of the INT8 rows.
  const bool sharedSq = gw.codec == sq::Codec::EXL3 && !sg.dq.empty() && !sd.dq.empty() && unitInScale_.count(sg.name) && unitInScale_.count(sd.name);
  QuantPush q1s{R("cur"), sharedSq ? addr(sg.dqSigns) : 0ull,
                unitInScale_.count(sg.name) ? 0ull : addr(sg.inputScale), 0, 0, 0, sgA8, H, 0, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_2048"], q1s, 1);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, 1);
  gpu_.barrier();
  stamp("router");

  if (gw.codec == sq::Codec::EXL3) {
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    const bool mr = exl3_moe_res();
    const std::string qgu = mr ? "exl3_qgu_s_r1" : "exl3_qgu_s_r0";
    const std::string q512 = mr ? "exl3_q512_sw_r1" : "exl3_q512_sw_r0";
    const std::string gPipe = "exl3_gemv_" + std::to_string(gw.exl3Bits) + (mr ? "_r1" : "_r0");
    const std::string dPipe = "exl3_gemv_" + std::to_string(dw.exl3Bits) + (mr ? "_r1" : "_r0");
    const uint32_t gStrideB = uint32_t(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = uint32_t(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t a8G = R("a8");
    const uint64_t a8U = R("a8") + uint64_t(E) * Rec4k;

    Exl3QuantGuPush qg{R("cur"), addr(gw.suh), addr(uw.suh), R("sel"), 0, a8G, a8U, H, E, 0u, Rec4k};
    gpu_.dispatch(pipe_.at(qgu), qg, E);
    gpu_.barrier();
    stamp("moe.quant1");

    Exl3GemvPush gu{addr(gw.core), a8G, addr(gw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, 0u};
    gpu_.dispatch(pipe_.at(gPipe), gu, F / 128u, E);
    Exl3GemvPush uu{addr(uw.core), a8U, addr(uw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, F};
    gpu_.dispatch(pipe_.at(gPipe), uu, F / 128u, E);
    if (sharedSq) {
      GemvSqPush gus{addr(sg.dq), sgA8, addr(sg.dqScale), R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
      gpu_.dispatch(pipe_.at(sg.dqBits == 4u ? "sq4_32" : "sq5_32"), gus, (2 * F + 3) / 4, 1);
    } else {
      GemvI8Push gus{addr(sg.core), sgA8, addr(sg.outputScale),
                     R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
      gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    }
    gpu_.barrier();
    stamp("moe.gateup");

    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("sel"), 0, R("a8"), F, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_.at(q512), qd, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, sharedSq ? addr(sd.dqSigns) : 0ull,
                  unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    stamp("moe.quant2");

    Exl3GemvPush dn{addr(dw.core), R("a8"), addr(dw.svh), R("yd"), R("sel"),
                    F, H, dStrideB, Rec4k, H, 0u};
    gpu_.dispatch(pipe_.at(dPipe), dn, H / 128u, E);
    if (sharedSq) {
      GemvSqPush dns{addr(sd.dq), R("a8") + uint64_t(E) * Rec4k, addr(sd.dqScale), R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
      gpu_.dispatch(pipe_.at(sd.dqBits == 4u ? "sq4_32" : "sq5_32"), dns, (H + 3) / 4, 1);
    } else {
      GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                     R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
      gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    }
    gpu_.barrier();
    stamp("moe.down");
  } else if (gw.codec == sq::Codec::GGML) {
    // llama.cpp i-quant experts: unrotated activations with one scale per 32 values (Q8B records),
    // one shared record for gate/up.
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    Q8bPush q1{R("cur"), R("a8"), H, 0, Rec4k};
    gpu_.dispatch(pipe_["q8b"], q1, 1);
    gpu_.barrier();
    stamp("moe.quant1");

    GemvIqPush gu{addr(gw.core), R("a8"), R("gu"), R("sel"), H, F, gw.ggmlRowBytes, 0, 2 * F, 0};
    gpu_.dispatch(pipe_.at("iq_" + std::to_string(iq_kernel_type(gw.ggmlType)) + "_32"), gu, F / 16, E);
    GemvIqPush uu{addr(uw.core), R("a8"), R("gu"), R("sel"), H, F, uw.ggmlRowBytes, 0, 2 * F, F};
    gpu_.dispatch(pipe_.at("iq_" + std::to_string(iq_kernel_type(uw.ggmlType)) + "_32"), uu, F / 16, E);
    GemvI8Push gus{addr(sg.core), R("a8") + uint64_t(E) * Rec4k, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    Q8bPush q2{R("gu"), R("a8"), F, 2 * F, Rec4k};
    gpu_.dispatch(pipe_["q8b_sw"], q2, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    stamp("moe.quant2");

    GemvIqPush dn{addr(dw.core), R("a8"), R("yd"), R("sel"), F, H, dw.ggmlRowBytes, Rec4k, H, 0};
    gpu_.dispatch(pipe_.at("iq_" + std::to_string(iq_kernel_type(dw.ggmlType)) + "_16"), dn, H / 32, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
    stamp("moe.down");
  } else {
    QuantPush q1{R("cur"), addr(gw.signs), addr(gw.inputScale), R("sel"), scale_map(gw), 0,
                 R("a8"), H, 0, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q1, E);
    gpu_.barrier();
    stamp("moe.quant1");

    GemvShi4Push gu{addr(gw.core), addr(gw.corrections), R("a8"), addr(gw.outputScale), R("gu"),
                    R("sel"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(pipe_["shi4_32"], gu, (2 * F) / 4, E);
    GemvI8Push gus{addr(sg.core), R("a8") + uint64_t(E) * Rec4k, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("sel"), scale_map(dw), 0,
                 R("a8"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_[permGateUp_ ? "quant_swiglu_p_512" : "quant_swiglu_512"], q2, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    stamp("moe.quant2");

    GemvShi4Push dn{addr(dw.core), addr(dw.corrections), R("a8"), addr(dw.outputScale), R("yd"),
                    R("sel"), F, H, Rec4k, H};
    gpu_.dispatch(pipe_["shi4_16"], dn, H / 8, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
    stamp("moe.down");
  }

  HcCombinePush hc2{R("res"), R("yd"), 0, R("wts"), 0, R("hc_inj"), nextNormW, R("xn"),
                    nextNormW ? R("a8") : 0ull, H, E, nextNormW ? Rec8k : 0u, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_x16"], hc2, 1);
  gpu_.barrier();
  stamp("combine");
}

void Model::qwen4_layer_batch(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                              bool normDone, uint64_t nextNormW) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };
  const std::string p = T4(i);

  const bool isPle = pleTable_ && std::find(c.pleLayers.begin(), c.pleLayers.end(), i) != c.pleLayers.end();
  if (isPle) {
    qwen4_linear(p + "ple.key", R("ple_emb"), Tn, R("ple_key"), HCD, 0, 0, 0, true, false);
    gpu_.barrier();
    qwen4_linear(p + "ple.value", R("ple_emb"), Tn, R("ple_val"), H, 0, 0, 0, true, false);
    gpu_.barrier();
    PleGatePush pg{R("ple_key"), R("res"), R("ple_val"),
                   addr(p + "ple.norm_key"), addr(p + "ple.norm_query"), addr(p + "ple.norm_conv"),
                   R("ple_gated"), R("ple_norm"), H, HC, c.eps};
    gpu_.dispatch(pipe_["q4_ple_gate"], pg, HC, Tn);
    gpu_.barrier();
    PleConvPush pc{R("ple_norm"), R("ple_gated"), R("res"), addr(p + "ple.conv1d"),
                   state_.address + pleRingOff_, 0ull, HCD, Tn};
    gpu_.dispatch(pipe_["q4_ple_conv_add"], pc, HCD / 128u);
    gpu_.barrier();
    stamp("ple");
    normDone = false;
  }

  if (!normDone) {
    HcNormPush nm{R("res"), addr(p + "hc_attn.norm"), R("xn"), R("recd"), H, HC, Rec8k, c.eps};
    gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, Tn);
    gpu_.barrier();
  }
  const sq::Weight &wAttnDi = ck_.weight(p + "hc_attn.down_inject");
  const bool attnInjReady = normDone && !wAttnDi.rotated && unitInScale_.count(wAttnDi.name);
  qwen4_hc_mix(p + "hc_attn", true, R("xn"), Tn, R("cur"), attnInjReady ? 0ull : R("hc_inj"), true, false, true, true);
  stamp("hc.attn");

  if (!c.fullAttention[i]) {
    const uint64_t gdnBytes = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t st = state_.address + uint64_t(gdnIdx) * gdnBytes;
    const uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    const bool coopGdn = gpu_.info().cooperativeMatrix;
    qwen4_linear(p + "gdn.query", R("cur"), Tn, R("big"), C, C, R("z"), c.linValueHeads * 128,
                 true, false, true, coopGdn);
    Bf16BPush ab{addr(p + "gdn.a_projection"), R("cur"), R("ab"), H, 2 * c.linValueHeads, Tn};
    gpu_.dispatch(pipe_["gemm_bf16_h"], ab, (2 * c.linValueHeads + 63) / 64, (Tn + 63) / 64);
    gpu_.barrier();
    stamp("gdn.in");
    ConvBPush cv{R("big"), addr(p + "gdn.convolution"), ring, R("conv"), 0, C, c.linKeyHeads, 128, Tn, C, c.eps};
    gpu_.dispatch(pipe_[coopGdn ? "gdn_conv_b_h" : "gdn_conv_b"], cv, C / 128);
    gpu_.barrier();
    stamp("gdn.conv");
    if (coopGdn) {
      RecBPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
                  st, R("gated"), addr(p + "gdn.norm"), R("z"),
                  c.linKeyHeads, c.linValueHeads, Tn, C, c.eps};
      gpu_.dispatch(pipe_["gdn_rec_b_q4"], rc, c.linValueHeads);
    } else {
      // RDNA2: sequential FP32 recurrence in place (stateIn == stateOut), same
      // numerics as the decode kernel.
      RecSPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
                  st, st, R("gated"), addr(p + "gdn.norm"), R("z"),
                  c.linKeyHeads, c.linValueHeads, Tn, C, c.linValueHeads * 128, c.eps};
      gpu_.dispatch(pipe_["gdn_rec_s_q4"], rc, c.linValueHeads);
    }
    gpu_.barrier();
    stamp("gdn.rec");
    qwen4_linear(p + "gdn.output", R("gated"), Tn, R("tmp"), H, 0, 0, 0, true, false, coopGdn, true);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    qwen4_record_qsa_layer(p, attnIdx, R("cur"), Tn, pos0, R("tmp"), true, false, true, true);
  }

  const uint32_t LR = c.hcLowrank;
  const sq::Weight &wFfnDi = ck_.weight(p + "hc_ffn.down_inject");
  const bool fuseFfnInj = (!wFfnDi.rotated && unitInScale_.count(wFfnDi.name));
  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr(p + "hc_ffn.norm"), R("xn"), R("recd"),
                    H, 0, Rec8k, c.eps,
                    fuseFfnInj ? (addr(wFfnDi.core) + uint64_t(LR) * HCD) : 0ull,
                    fuseFfnInj ? (addr(wFfnDi.outputScale) + uint64_t(LR) * 2u) : 0ull,
                    fuseFfnInj ? R("hc_inj2") : 0ull};
  gpu_.dispatch(pipe_["q4_hc_combine_h_x16"], hc1, Tn);
  gpu_.barrier();
  qwen4_hc_mix(p + "hc_ffn", true, R("xn"), Tn, R("cur"), fuseFfnInj ? 0ull : R("hc_inj2"), true, false, true, true);
  stamp("hc.ffn");

  // MoE + shared expert (grouped WMMA GEMM, shared expert fully overlapped with router/routed MoE!)
  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sgw = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sdw = ck_.weight(p + "moe.shared.down");
  const uint64_t sgSi = unitInScale_.count(sgw.name) ? 0ull : addr(sgw.inputScale);
  const uint64_t sdSi = unitInScale_.count(sdw.name) ? 0ull : addr(sdw.inputScale);

  Bf16BPush rt{addr(p + "moe.router"), R("cur"), R("rlog"), H, c.experts + 1, Tn};
  gpu_.dispatch(pipe_["gemm_bf16_h"], rt, (c.experts + 1 + 63) / 64, (Tn + 63) / 64);
  QuantPush qsg{R("cur"), sgw.rotated ? addr(sgw.signs) : 0ull, sgSi, 0, 0, 0, R("recd"), H, H, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_h_2048"], qsg, Tn);
  gpu_.barrier();

  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, Tn);
  struct { uint64_t a8, ucols; uint32_t T, K; } unSg{R("recd"), R("ucols"), Tn, H};
  gpu_.dispatch(pipe_["outlier_union"], unSg, 1);
  gpu_.barrier();

  const bool isExl3Moe = (gw.codec == sq::Codec::EXL3);
  const bool isGgMoe = (gw.codec == sq::Codec::GGML);
  const bool use128 = gpu_.info().cooperativeMatrix && (Tn >= 512u);
  const uint32_t moeTm = (use128 && !isGgMoe) ? 128u : 64u;
  const uint32_t gxGu = isGgMoe ? (F / 128u) : isExl3Moe ? ((F + 127u) / 128u) : ((2 * F + 127) / 128);
  const uint32_t gxDn = (H + 127) / 128;
  GroupPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("ind"), R("tiles"),
               Tn, E, c.experts, gxGu, gxDn, moeTm};
  gpu_.dispatch(pipe_["group"], gr, 1);
  struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaSg{addr(sgw.core), R("ucols"), R("wu"), H, 0, 2 * F};
  gpu_.dispatch(pipe_["outlier_gather"], gaSg, (2 * F + 31u) / 32u, H / 32u);
  gpu_.barrier();
  stamp("router");

  if (isGgMoe) {
    // GGUF i-quant experts: FP16 WMMA grouped GEMM straight on the FP16 activations (gemm_iqh.comp).
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    GemmIqhPush gu{addr(gw.core), R("cur"), R("gu"), R("tiles"), R("cnt"), R("off"), R("rtok"),
                   H, F, gw.ggmlRowBytes, H, 2 * F, 0u};
    gpu_.dispatch_indirect(pipe_.at("gemm_iqh_" + std::to_string(iq_kernel_type(gw.ggmlType))), gu, batch_, boff_["ind"]);
    GemmIqhPush uu{addr(uw.core), R("cur"), R("gu"), R("tiles"), R("cnt"), R("off"), R("rtok"),
                   H, F, uw.ggmlRowBytes, H, 2 * F, F};
    gpu_.dispatch_indirect(pipe_.at("gemm_iqh_" + std::to_string(iq_kernel_type(uw.ggmlType))), uu, batch_, boff_["ind"]);
    {
      const bool sg128 = (Tn >= 128u);
      const uint32_t tm = sg128 ? 128u : 64u;
      GemmPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), 0, 0, R("wu"), 0,
                   H, 2 * F, 0, 0, Tn, 2 * F, 0, 2 * F, 0};
      gpu_.dispatch(pipe_.at(sg128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsg, (2 * F + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.gateup");

    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_h_512"], qsd, Tn);
    gpu_.barrier();
    struct { uint64_t a8, ucols; uint32_t T, K; } unSd{R("recd"), R("ucols"), Tn, F};
    gpu_.dispatch(pipe_["outlier_union"], unSd, 1);
    gpu_.barrier();
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaSd{addr(sdw.core), R("ucols"), R("wu"), F, 0, H};
    gpu_.dispatch(pipe_["outlier_gather"], gaSd, (H + 31u) / 32u, F / 32u);
    gpu_.barrier();
    stamp("moe.quant2");

    GemmIqhPush dn{addr(dw.core), R("gu"), R("yd"), R("tiles"), R("cnt"), R("off"), 0,
                   F, H, dw.ggmlRowBytes, 2 * F, H, 0u};
    gpu_.dispatch_indirect(pipe_.at("gemm_iqh_" + std::to_string(iq_kernel_type(dw.ggmlType)) + "_sw"), dn, batch_, boff_["ind"] + 12);
    {
      const bool sd128 = (Tn >= 128u);
      const uint32_t tm = sd128 ? 128u : 64u;
      GemmPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), 0, 0, R("wu"), 0,
                   F, H, 0, 0, Tn, H, 0, H, 0};
      gpu_.dispatch(pipe_.at(sd128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsd, (H + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.down");
  } else if (isExl3Moe) {
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    const std::string gmG = "exl3_gemm_" + std::to_string(gw.exl3Bits) + (use128 ? "_128_h" : "_64_h");
    const std::string gmD = "exl3_gemm_" + std::to_string(dw.exl3Bits) + (use128 ? "_128_h" : "_64_h");
    const uint32_t gStrideB = uint32_t(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = uint32_t(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t receG = R("rece");
    const uint64_t receU = R("rece") + uint64_t(Tn) * E * Exl3Rec2k;

    Exl3QuantGuPush qgu{R("cur"), addr(gw.suh), addr(uw.suh), R("sel"), R("pos"), receG, receU, H, E, H, Exl3Rec2k};
    gpu_.dispatch(pipe_["exl3_qgu_t_h_r0"], qgu, Tn);
    gpu_.barrier();
    stamp("moe.quant1");

    Exl3GemmPush gu{addr(gw.core), receG, addr(gw.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                    H, F, gStrideB, Exl3Rec2k, 2 * F, 0u};
    gpu_.dispatch_indirect(pipe_.at(gmG), gu, batch_, boff_["ind"]);
    Exl3GemmPush uu{addr(uw.core), receU, addr(uw.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                    H, F, gStrideB, Exl3Rec2k, 2 * F, F};
    gpu_.dispatch_indirect(pipe_.at(gmG), uu, batch_, boff_["ind"]);
    {
      const bool sg128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sg128 ? 128u : 64u;
      GemmPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), 0, 0, R("wu"), 0,
                   H, 2 * F, 0, 0, Tn, 2 * F, 0, 2 * F, 0};
      gpu_.dispatch(pipe_.at(sg128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsg, (2 * F + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.gateup");

    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("rexp"), 0, R("rece"), F, 2 * F, Exl3Rec512, 0};
    gpu_.dispatch(pipe_["exl3_q512_sw_h_r0"], qd, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_h_512"], qsd, Tn);
    gpu_.barrier();
    struct { uint64_t a8, ucols; uint32_t T, K; } unSd{R("recd"), R("ucols"), Tn, F};
    gpu_.dispatch(pipe_["outlier_union"], unSd, 1);
    gpu_.barrier();
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaSd{addr(sdw.core), R("ucols"), R("wu"), F, 0, H};
    gpu_.dispatch(pipe_["outlier_gather"], gaSd, (H + 31u) / 32u, F / 32u);
    gpu_.barrier();
    stamp("moe.quant2");

    Exl3GemmPush dn{addr(dw.core), R("rece"), addr(dw.svh), R("yd"), R("cnt"), R("off"), R("tiles"),
                    F, H, dStrideB, Exl3Rec512, H, 0u};
    gpu_.dispatch_indirect(pipe_.at(gmD), dn, batch_, boff_["ind"] + 12);
    {
      const bool sd128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sd128 ? 128u : 64u;
      GemmPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), 0, 0, R("wu"), 0,
                   F, H, 0, 0, Tn, H, 0, H, 0};
      gpu_.dispatch(pipe_.at(sd128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsd, (H + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.down");
  } else {
    QuantMoePush q1{R("cur"), addr(gw.signs), addr(gw.inputScale), R("sel"), scale_map(gw), R("pos"),
                    R("rece"), H, E, Rec4k};
    gpu_.dispatch(pipe_["quant_moe_h_2048"], q1, Tn);
    gpu_.barrier();
    stamp("moe.quant1");

    const std::string gpGu = use128 ? (permGateUp_ ? "gemm128_hs_14" : "gemm128_h_14")
                                    : (permGateUp_ ? "gemm14_32_hs" : "gemm14_32_h");
    GemmPush gu{addr(gw.core), R("rece"), addr(gw.outputScale), R("gu"), R("cnt"), R("off"),
                addr(gw.corrections), R("tiles"), H, 2 * F, 2 * F, 0, Tn * E, permGateUp_ ? F : 2 * F, 0, 0, 0};
    gpu_.dispatch_indirect(pipe_.at(gpGu), gu, batch_, boff_["ind"]);
    {
      const bool sg128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sg128 ? 128u : 64u;
      GemmPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), 0, 0, R("wu"), 0,
                   H, 2 * F, 0, 0, Tn, 2 * F, 0, 2 * F, 0};
      gpu_.dispatch(pipe_.at(sg128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsg, (2 * F + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.gateup");

    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("rexp"), scale_map(dw), 0,
                 R("rece"), F, permGateUp_ ? F : 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_[permGateUp_ ? "quant_h_512" : "quant_swiglu_h_512"], q2, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_h_512"], qsd, Tn);
    gpu_.barrier();
    struct { uint64_t a8, ucols; uint32_t T, K; } unSd{R("recd"), R("ucols"), Tn, F};
    gpu_.dispatch(pipe_["outlier_union"], unSd, 1);
    gpu_.barrier();
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaSd{addr(sdw.core), R("ucols"), R("wu"), F, 0, H};
    gpu_.dispatch(pipe_["outlier_gather"], gaSd, (H + 31u) / 32u, F / 32u);
    gpu_.barrier();
    stamp("moe.quant2");

    const std::string gpDn = use128 ? "gemm128_h_14" : "gemm14_32_h";
    GemmPush dn{addr(dw.core), R("rece"), addr(dw.outputScale), R("yd"), R("cnt"), R("off"),
                addr(dw.corrections), R("tiles"), F, H, H, 0, Tn * E, H, 0, 0, 0};
    gpu_.dispatch_indirect(pipe_.at(gpDn), dn, batch_, boff_["ind"] + 12);
    {
      const bool sd128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sd128 ? 128u : 64u;
      GemmPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), 0, 0, R("wu"), 0,
                   F, H, 0, 0, Tn, H, 0, H, 0};
      gpu_.dispatch(pipe_.at(sd128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsd, (H + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.down");
  }

  const bool nextIsLayer = (nextNormW != 0 && i + 1 < c.layers);
  uint64_t nxtInjW = 0, nxtInjS = 0, nxtInjO = 0;
  if (nextIsLayer) {
    const sq::Weight &wNxtDi = ck_.weight(T4(i + 1) + "hc_attn.down_inject");
    if (!wNxtDi.rotated && unitInScale_.count(wNxtDi.name)) {
      nxtInjW = addr(wNxtDi.core) + uint64_t(LR) * HCD;
      nxtInjS = addr(wNxtDi.outputScale) + uint64_t(LR) * 2u;
      nxtInjO = R("hc_inj");
    }
  }
  HcCombinePush hc2{R("res"), R("yd"), R("ys"), R("wts"), R("pos"), R("hc_inj2"), nextNormW, R("xn"),
                    nextIsLayer ? R("recd") : 0ull, H, E, nextIsLayer ? Rec8k : 0u, c.eps,
                    nxtInjW, nxtInjS, nxtInjO};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_h_x16"], hc2, Tn);
  gpu_.barrier();
  stamp("combine");
}

void Model::qwen4_layer_verify(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                               bool normDone, uint64_t nextNormW) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };
  const std::string p = T4(i);

  const bool isPle = pleTable_ && std::find(c.pleLayers.begin(), c.pleLayers.end(), i) != c.pleLayers.end();
  if (isPle) {
    qwen4_linear(p + "ple.key", R("ple_emb"), Tn, R("ple_key"), HCD, 0, 0, 0, false, true);
    gpu_.barrier();
    qwen4_linear(p + "ple.value", R("ple_emb"), Tn, R("ple_val"), H, 0, 0, 0, false, true);
    gpu_.barrier();
    PleGatePush pg{R("ple_key"), R("res"), R("ple_val"),
                   addr(p + "ple.norm_key"), addr(p + "ple.norm_query"), addr(p + "ple.norm_conv"),
                   R("ple_gated"), specPleNorm_.address, H, HC, c.eps};
    gpu_.dispatch(pipe_["q4_ple_gate"], pg, HC, Tn);
    gpu_.barrier();
    PleConvPush pc{specPleNorm_.address, R("ple_gated"), R("res"), addr(p + "ple.conv1d"),
                   state_.address + pleRingOff_, specState_.address + pleRingOff_, HCD, Tn};
    gpu_.dispatch(pipe_["q4_ple_conv_add"], pc, HCD / 128u);
    gpu_.barrier();
    stamp("ple");
    normDone = false;
  }

  if (!normDone) {
    HcNormPush nm{R("res"), addr(p + "hc_attn.norm"), R("xn"), R("recd"), H, HC, Rec8k, c.eps};
    gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, Tn);
    gpu_.barrier();
  }
  qwen4_hc_mix(p + "hc_attn", true, R("xn"), Tn, R("cur"), R("hc_inj"), false, true, true);
  stamp("hc.attn");

  if (!c.fullAttention[i]) {
    const uint64_t gdnStride = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t stIn = state_.address + uint64_t(gdnIdx) * gdnStride;
    const uint64_t stOut = specState_.address + uint64_t(gdnIdx) * gdnStride;
    const uint64_t ringIn = stIn + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint64_t ringOut = stOut + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    const uint64_t qkvDst = specGdnQkv_.address + uint64_t(gdnIdx) * MaxVerify * C * 4;
    const uint64_t abDst = specGdnAb_.address + uint64_t(gdnIdx) * MaxVerify * 2 * c.linValueHeads * 4;

    Bf16BatchedPush ab{addr(p + "gdn.a_projection"), R("cur"), abDst, 0ull, H, H, H, 2 * c.linValueHeads, 2 * c.linValueHeads};
    gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(Tn)), ab, (2 * c.linValueHeads + 3) / 4);
    qwen4_linear(p + "gdn.query", R("cur"), Tn, qkvDst, C, C, R("z"), c.linValueHeads * 128, false, true);
    gpu_.barrier();
    stamp("gdn.in");

    ConvBPush cv{qkvDst, addr(p + "gdn.convolution"), ringIn, R("conv"), ringOut, C, c.linKeyHeads, 128, Tn, C, c.eps};
    gpu_.dispatch(pipe_["gdn_conv_b"], cv, C / 128);
    gpu_.barrier();
    if (std::getenv("ENGINE_HC_STAMPS")) stamp("gdx.conv");
    RecSPush rc{R("conv"), abDst, addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
                stIn, stOut, R("gated"), addr(p + "gdn.norm"), R("z"),
                c.linKeyHeads, c.linValueHeads, Tn, C, c.linValueHeads * 128, c.eps};
    if (std::getenv("ENGINE_NO_GDN_SPLIT")) {
      gpu_.dispatch(pipe_["gdn_rec_s_q4"], rc, c.linValueHeads);
    } else {
      // 4 workgroups per head (32 state columns each): 128 workgroups instead of 32 stream the 2 MB state
      // of the layer; RMSNorm + gate in a second tiny kernel (same expressions, bit-identical).
      gpu_.dispatch(pipe_["gdn_rec_s4_q4"], rc, c.linValueHeads * gdnSpl_);
      gpu_.barrier();
      gpu_.dispatch(pipe_["gdn_norm_gate_q4"], rc, c.linValueHeads, Tn);
    }
    gpu_.barrier();
    stamp("gdn.core");

    qwen4_linear(p + "gdn.output", R("gated"), Tn, R("tmp"), H, 0, 0, 0, false, true);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    qwen4_record_qsa_layer(p, attnIdx, R("cur"), Tn, pos0, R("tmp"), false, true, false);
  }

  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr(p + "hc_ffn.norm"), R("xn"), R("recd"), H, 0, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_x16"], hc1, Tn);
  gpu_.barrier();
  qwen4_hc_mix(p + "hc_ffn", true, R("xn"), Tn, R("cur"), R("hc_inj"), false, true, true);
  stamp("hc.ffn");

  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sgw = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sdw = ck_.weight(p + "moe.shared.down");
  const uint64_t sgSi = unitInScale_.count(sgw.name) ? 0ull : addr(sgw.inputScale);
  const uint64_t sdSi = unitInScale_.count(sdw.name) ? 0ull : addr(sdw.inputScale);
  const auto &i8Bt = pipe_.at("gemv_i8_b" + std::to_string(Tn));

  const bool isExl3Moe = (gw.codec == sq::Codec::EXL3);
  const bool isGgMoe = (gw.codec == sq::Codec::GGML);
  Bf16BatchedPush rt{addr(p + "moe.router"), R("cur"), R("rlog"), 0ull, H, H, H, c.experts + 1, c.experts + 1};
  gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(Tn)), rt, (c.experts + 1 + 3) / 4);
  if (!isExl3Moe && !isGgMoe) {
    H512Push hr{R("cur"), addr(gw.signs), R("xrot"), H};
    gpu_.dispatch(pipe_["h512_rot"], hr, Tn);
  }
  QuantPush qsg{R("cur"), sgw.rotated ? addr(sgw.signs) : 0ull, sgSi, 0, 0, 0, R("recd"), H, H, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_2048"], qsg, Tn);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, Tn);
  gpu_.barrier();
  const uint32_t gxGu = isGgMoe ? (F / 4u / iqRep_) : isExl3Moe ? (F / 128u) : ((2 * F) / 4);
  const uint32_t gxDn = isExl3Moe ? (H / 128u) : isGgMoe ? (H / 8 / iqRep_) : (H / 8);
  GroupSmallPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("actExp"),
                    R("ind"), Tn, E, c.experts, gxGu, gxDn};
  gpu_.dispatch(pipe_["group_small"], gr, 1);
  gpu_.barrier();
  stamp("router");

  if (isGgMoe) {
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    Q8bPush q1{R("cur"), R("rece"), H, H, Rec4k};
    gpu_.dispatch(pipe_["q8b"], q1, Tn);
    gpu_.barrier();
    stamp("moe.quant1");
    GemmIqPush gu{addr(gw.core), R("rece"), R("gu"), R("actExp"), R("cnt"), R("off"), R("rtok"),
                  H, F, gw.ggmlRowBytes, Rec4k, 2 * F, 0u, 0u};
    gpu_.dispatch_indirect(pipe_.at("gemm_iq_" + std::to_string(iq_kernel_type(gw.ggmlType)) + "_32"), gu, batch_, boff_["ind"]);
    GemmIqPush uu{addr(uw.core), R("rece"), R("gu"), R("actExp"), R("cnt"), R("off"), R("rtok"),
                  H, F, uw.ggmlRowBytes, Rec4k, 2 * F, F, 0u};
    gpu_.dispatch_indirect(pipe_.at("gemm_iq_" + std::to_string(iq_kernel_type(uw.ggmlType)) + "_32"), uu, batch_, boff_["ind"]);
    GemvI8BPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(i8Bt, gsg, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    Q8bPush q2{R("gu"), R("rece"), F, 2 * F, Rec4k};
    gpu_.dispatch(pipe_["q8b_sw"], q2, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], qsd, Tn);
    gpu_.barrier();
    stamp("moe.quant2");

    GemmIqPush dn{addr(dw.core), R("rece"), R("yd"), R("actExp"), R("cnt"), R("off"), 0,
                  F, H, dw.ggmlRowBytes, Rec4k, H, 0u, 0u};
    gpu_.dispatch_indirect(pipe_.at("gemm_iq_" + std::to_string(iq_kernel_type(dw.ggmlType)) + "_16"), dn, batch_, boff_["ind"] + 12);
    GemvI8BPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), F, H, Rec4k, H};
    gpu_.dispatch(i8Bt, gsd, (H + 3) / 4);
    gpu_.barrier();
    stamp("moe.down");
  } else if (isExl3Moe) {
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    const bool mr = exl3_moe_res();
    const std::string qgu = mr ? "exl3_qgu_s_r1" : "exl3_qgu_s_r0";
    const std::string q512 = mr ? "exl3_q512_sw_r1" : "exl3_q512_sw_r0";
    const std::string gPipe = "exl3_gemv_b2_" + std::to_string(gw.exl3Bits) + (mr ? "_r1" : "_r0");
    const std::string dPipe = "exl3_gemv_b2_" + std::to_string(dw.exl3Bits) + (mr ? "_r1" : "_r0");
    const uint32_t gStrideB = uint32_t(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = uint32_t(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t receG = R("rece");
    const uint64_t receU = R("rece") + uint64_t(Tn) * E * Rec4k;

    Exl3QuantGuPush qg{R("cur"), addr(gw.suh), addr(uw.suh), R("rexp"), R("rtok"), receG, receU, H, E, H, Rec4k};
    gpu_.dispatch(pipe_.at(qgu), qg, Tn * E);
    gpu_.barrier();
    stamp("moe.quant1");

    Exl3GemvBPush gu{addr(gw.core), receG, addr(gw.svh), R("gu"), R("actExp"), R("cnt"), R("off"),
                     H, F, gStrideB, Rec4k, 2 * F, 0u, Tn};
    gpu_.dispatch_indirect(pipe_.at(gPipe), gu, batch_, boff_["ind"]);
    Exl3GemvBPush uu{addr(uw.core), receU, addr(uw.svh), R("gu"), R("actExp"), R("cnt"), R("off"),
                     H, F, gStrideB, Rec4k, 2 * F, F, Tn};
    gpu_.dispatch_indirect(pipe_.at(gPipe), uu, batch_, boff_["ind"]);
    GemvI8BPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(i8Bt, gsg, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("rexp"), 0, R("rece"), F, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_.at(q512), qd, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], qsd, Tn);
    gpu_.barrier();
    stamp("moe.quant2");

    Exl3GemvBPush dn{addr(dw.core), R("rece"), addr(dw.svh), R("yd"), R("actExp"), R("cnt"), R("off"),
                     F, H, dStrideB, Rec4k, H, 0u, Tn};
    gpu_.dispatch_indirect(pipe_.at(dPipe), dn, batch_, boff_["ind"] + 12);
    GemvI8BPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), F, H, Rec4k, H};
    gpu_.dispatch(i8Bt, gsd, (H + 3) / 4);
    gpu_.barrier();
    stamp("moe.down");
  } else {
    QuantPush q1{R("xrot"), 0, addr(gw.inputScale), R("rexp"), scale_map(gw), R("rtok"),
                 R("rece"), H, H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q1, Tn * E);
    gpu_.barrier();
    stamp("moe.quant1");

    GemvShi4BPush gu{addr(gw.core), addr(gw.corrections), R("rece"), addr(gw.outputScale), R("gu"),
                     R("actExp"), R("cnt"), R("off"), H, 2 * F, Rec4k, 2 * F, Tn};
    gpu_.dispatch_indirect(pipe_["shi4b_32"], gu, batch_, boff_["ind"]);
    GemvI8BPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(i8Bt, gsg, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("rexp"), scale_map(dw), 0,
                 R("rece"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_[permGateUp_ ? "quant_swiglu_p_512" : "quant_swiglu_512"], q2, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], qsd, Tn);
    gpu_.barrier();
    stamp("moe.quant2");

    GemvShi4BPush dn{addr(dw.core), addr(dw.corrections), R("rece"), addr(dw.outputScale), R("yd"),
                     R("actExp"), R("cnt"), R("off"), F, H, Rec4k, H, Tn};
    gpu_.dispatch_indirect(pipe_["shi4b_16"], dn, batch_, boff_["ind"] + 12);
    GemvI8BPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), F, H, Rec4k, H};
    gpu_.dispatch(i8Bt, gsd, (H + 3) / 4);
    gpu_.barrier();
    stamp("moe.down");
  }

  HcCombinePush hc2{R("res"), R("yd"), R("ys"), R("wts"), R("pos"), R("hc_inj"), nextNormW, R("xn"),
                    nextNormW ? R("recd") : 0ull, H, E, nextNormW ? Rec8k : 0u, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_x16"], hc2, Tn);
  gpu_.barrier();
  stamp("combine");
}

void Model::qwen4_head(uint64_t xnAddr, uint32_t T, uint64_t outLogits, bool batchMode, bool verifyMode,
                       bool a8Ready) {
  const auto &c = ck_.config();
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  uint64_t cur = base + om.at("cur");

  qwen4_hc_mix("text.hc_head", false, xnAddr, T, cur, 0ull, batchMode, verifyMode, a8Ready);
  const sq::Weight &hw = ck_.weight("text.output_head");
  if (hw.codec == sq::Codec::EXL3) {
    const uint32_t H = c.hidden;
    const uint64_t recs = base + om.at((batchMode || verifyMode) ? "recd" : "a8");
    Exl3QuantPush q{cur, addr(hw.suh), 0, 0, recs, H, H, Rec4k, 0};
    gpu_.dispatch(pipe_["exl3_q2048_r1"], q, T);
    gpu_.barrier();
    const std::string sb = std::to_string(hw.exl3Bits);
    if (T == 1u) {
      Exl3GemvPush hd{addr(hw.core), recs, addr(hw.svh), outLogits, 0, H, c.vocab, 0u, Rec4k, c.vocab, 0u};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + sb + "_r1"), hd, c.vocab / 128u, 1u);
    } else {
      Exl3GemvBPush hd{addr(hw.core), recs, addr(hw.svh), outLogits, 0, 0, 0,
                       H, c.vocab, 0u, Rec4k, c.vocab, 0u, T};
      gpu_.dispatch(pipe_.at("exl3_gemv_bt" + std::to_string(T) + "_" + sb + "_r1"), hd, c.vocab / 128u, 1u);
    }
  } else if (hw.codec == sq::Codec::SQ6) {
    const uint32_t H = c.hidden;
    const uint64_t recs = base + om.at((batchMode || verifyMode) ? "recd" : "a8");
    const uint64_t signs = hw.rotated ? addr(hw.signs) : 0ull;
    const uint64_t siAddr = unitInScale_.count(hw.name) ? 0ull : addr(hw.inputScale);
    QuantPush q{cur, signs, siAddr, 0, 0, 0, recs, H, H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q, T);
    gpu_.barrier();
    if (T == 1u) {
      GemvSqPush hd{addr(hw.core), recs, addr(hw.outputScale), outLogits, 0, H, c.vocab, Rec4k, c.vocab};
      gpu_.dispatch(pipe_["sq6_32"], hd, (c.vocab + 3u) / 4u, 1u);
    } else {
      GemvSqBPush hd{addr(hw.core), recs, addr(hw.outputScale), outLogits, 0, 0, 0,
                     H, c.vocab, Rec4k, c.vocab, T};
      gpu_.dispatch(pipe_["sqb6_32"], hd, (c.vocab + 3u) / 4u, 1u);
    }
  } else if (hw.codec == sq::Codec::GGML) {
    // GGUF head in its own format: Q8B records of the T rows, gemv_iq (T = 1) or gemm_iq over T records.
    if (batchMode || T > MaxVerify) throw sq::Error("GGML output head: T = " + std::to_string(T) + " not supported");
    const uint32_t H = c.hidden;
    const uint64_t recs = base + om.at(verifyMode ? "recd" : "a8");
    Q8bPush q{cur, recs, H, H, Rec4k};
    gpu_.dispatch(pipe_["q8b"], q, T);
    gpu_.barrier();
    const std::string ts = std::to_string(iq_kernel_type(hw.ggmlType));
    if (T == 1u) {
      GemvIqPush hd{addr(hw.core), recs, outLogits, 0, H, c.vocab, hw.ggmlRowBytes, Rec4k, c.vocab, 0};
      gpu_.dispatch(pipe_.at("iq_" + ts + "_32"), hd, c.vocab / 16u, 1u);
    } else {
      GemmIqPush hd{addr(hw.core), recs, outLogits, ggHeadZero_.address, ggHeadCnt_.address + uint64_t(T) * 1024u,
                    ggHeadZero_.address, 0, H, c.vocab, hw.ggmlRowBytes, Rec4k, c.vocab, 0u, 0u};
      gpu_.dispatch(pipe_.at("gemm_iq_" + ts + "_32_r1"), hd, c.vocab / 4u, 1u);  // head: REP 1 is faster
    }
  } else {
    qwen4_linear("text.output_head", cur, T, outLogits, c.vocab, 0, 0, 0, batchMode, verifyMode);
  }
  gpu_.barrier();
}

void Model::qwen4_mtp_kv(uint64_t embAddr, uint64_t hidAddr, uint32_t T, uint32_t mtpPos0,
                         bool batchMode, bool verifyMode) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount;
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  auto R = [&](const char *n) { return base + om.at(n); };

  // 1. Full hc*H hidden norm + H embedding norm -> [enorm(e) ; hnorm(h)_s] -> eh_proj -> res_hc [T, 4, 2048]
  Q4MtpPrepPush mp{embAddr, hidAddr, addr("mtp.embedding_norm"), addr("mtp.hidden_norm"),
                   R("mtp_cat"), H, HC, c.eps};
  gpu_.dispatch(pipe_["q4_mtp_prep"], mp, T);
  gpu_.barrier();
  // eh_proj operates on T*4 rows of width 4096 -> output T*4 rows of width 2048
  if (batchMode) {
    qwen4_linear("mtp.input_projection", R("mtp_cat"), T * HC, R("res"), H, 0, 0, 0, true, false);
  } else if (T == 1) {
    // 4 rows (the 4 HC streams) in one gemv_i8_b4 dispatch!
    const uint64_t recs = batch_.address + boff_["recd"];
    const sq::Weight &eh = ck_.weight("mtp.input_projection");
    QuantPush q{R("mtp_cat"), 0, unitInScale_.count(eh.name) ? 0ull : addr(eh.inputScale),
                0, 0, 0, recs, 2 * H, 2 * H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_4096"], q, HC);
    gpu_.barrier();
    GemvI8BPush g{addr(eh.core), recs, addr(eh.outputScale), R("res"), 2 * H, H, Rec4k, H};
    gpu_.dispatch(pipe_["gemv_i8_b4"], g, (H + 3) / 4);
  } else {
    // Small batch T = 2..5 -> T*4 rows (8..20 rows) via prefill gemm8_32!
    qwen4_linear("mtp.input_projection", R("mtp_cat"), T * HC, R("res"), H, 0, 0, 0, true, false);
  }
  gpu_.barrier();

  // 2. MTP layer 0 hc_attn mix -> QKV + indexer QK -> KV cache & QSA rawK/pooledK append
  const uint64_t recsAddr = base + om.at((batchMode || verifyMode) ? "recd" : "a8");
  HcNormPush nm{R("res"), addr("mtp.layers.0.hc_attn.norm"), R("xn"),
                recsAddr, H, HC, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, T);
  gpu_.barrier();
  qwen4_hc_mix("mtp.layers.0.hc_attn", true, R("xn"), T, R("cur"), 0ull, batchMode, verifyMode, true);

  const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256;
  if (!batchMode) {
    if (verifyMode) {
      Bf16BatchedPush iq{addr("mtp.layers.0.indexer.qk_proj"), R("cur"), R("iqk"), 0ull, H, H, H, 640u, 640u};
      gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(T)), iq, (640u + 3u) / 4u);
    } else {
      Bf16Push iq{addr("mtp.layers.0.indexer.qk_proj"), R("cur"), R("iqk"), H, 640u};
      gpu_.dispatch(pipe_["gemv_bf16"], iq, (640u + 3u) / 4u);
    }
    qwen4_linear("mtp.layers.0.attention.query", R("cur"), T, R("big"), QW, 0, 0, 0, false, verifyMode);
  } else {
    qwen4_linear("mtp.layers.0.attention.query", R("cur"), T, R("big"), QW, 0, 0, 0, true, false);
    Bf16BPush iq{addr("mtp.layers.0.indexer.qk_proj"), R("cur"), R("iqk"), H, 640u, T};
    gpu_.dispatch(pipe_["gemm_bf16"], iq, (640u + 63u) / 64u, (T + 63u) / 64u);
  }
  gpu_.barrier();

  const uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kv_row_bytes();
  const uint64_t kc = kv_layer_address(mtpKvLayer_), vc = kc + kvBytes;
  const uint64_t rawK = qsaRawK_.address + uint64_t(mtpKvLayer_) * uint64_t(opt_.capacity) * 256u;
  const uint64_t pooledK = qsaPooledK_.address + uint64_t(mtpKvLayer_) * uint64_t(opt_.capacity / 4u) * 256u;
  const uint64_t rpBuf = mropeActive_ ? ropePosBuf_.address : 0ull;
  PrepPush pp{R("big"), addr("mtp.layers.0.attention.query_norm"), addr("mtp.layers.0.attention.key_norm"),
              R("q"), kc, vc, 0ull, c.heads, c.kvHeads, mtpPos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta,
              rpBuf, 0, 0u};
  gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, T);
  QsaPrepPush qp{R("iqk"), addr("mtp.layers.0.indexer.q_norm"), R("iqr"), rawK,
                 mtpPos0, c.rotaryDim, 640u, c.eps, c.ropeTheta, rpBuf, 0, 0u};
  gpu_.dispatch(pipe_["q4_qsa_prep"], qp, 5u, T);
  gpu_.barrier();

  const uint32_t prevPools = mtpPos0 >> 2;
  const uint32_t newPools = (mtpPos0 + T) >> 2;
  if (newPools > prevPools) {
    QsaPoolPush pl{rawK, addr("mtp.layers.0.indexer.k_norm"), pooledK, prevPools, c.rotaryDim, c.eps, c.ropeTheta,
                   rpBuf, 0, 0u};
    gpu_.dispatch(pipe_["q4_qsa_pool"], pl, newPools - prevPools);
    gpu_.barrier();
  }
}

void Model::qwen4_mtp_draft_forward(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                                    bool useShortlist, bool gpuArgmax) {
  if (!mtpEnabled_) throw sq::Error("mtp_draft called with MTP disabled");
  if (mtpPos >= opt_.capacity) throw sq::Error("mtp context capacity exhausted");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };

  std::vector<float> emb(H);
  embed_token(token, emb.data());
  std::memcpy(io_.map, emb.data(), H * 4);

  const bool doShort = useShortlist && !mtpVocabIds_.empty() && mtpHeadCore_.buffer != VK_NULL_HANDLE;
  const uint32_t outRows = doShort ? uint32_t(mtpVocabIds_.size()) : c.vocab;
  ensure_kv(mtpPos + 1);
  if (mropeActive_) {
    uint32_t rp = uint32_t(int64_t(mtpPos) + ropeDelta_);
    std::array<uint32_t, 4> c4{rp, rp, rp, 0u};
    if (ropeCoords_.size() <= mtpPos) ropeCoords_.resize(mtpPos + 1u);
    ropeCoords_[mtpPos] = c4;
    gpu_.upload(ropePosBuf_, uint64_t(mtpPos) * 16u, c4.data(), 16u);
  }

  gpu_.begin();
  stamps_.clear();
  timing_.clear();
  stamp("start");
  gpu_.copy(io_, 0, scratch_, off_["mtp_emb"], H * 4);
  gpu_.barrier();

  // 1. MTP prep + eh_proj across 4 HC streams -> res [4, 2048]
  Q4MtpPrepPush mp{R("mtp_emb"), R(useChainHidden ? "mtp_chain_h" : "mtp_last_h"),
                   addr("mtp.embedding_norm"), addr("mtp.hidden_norm"), R("mtp_cat"), H, HC, c.eps};
  gpu_.dispatch(pipe_["q4_mtp_prep"], mp, 1);
  gpu_.barrier();
  {
    const uint64_t recs = batch_.address + boff_["recd"];
    const sq::Weight &eh = ck_.weight("mtp.input_projection");
    QuantPush q{R("mtp_cat"), 0, unitInScale_.count(eh.name) ? 0ull : addr(eh.inputScale),
                0, 0, 0, recs, 2 * H, 2 * H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_4096"], q, HC);
    gpu_.barrier();
    GemvI8BPush g{addr(eh.core), recs, addr(eh.outputScale), R("res"), 2 * H, H, Rec4k, H};
    gpu_.dispatch(pipe_["gemv_i8_b4"], g, (H + 3) / 4);
    gpu_.barrier();
  }
  stamp("mtp.in");

  // 2. MTP layer 0 HC attn + QSA attn + HC combine
  HcNormPush nm{R("res"), addr("mtp.layers.0.hc_attn.norm"), R("xn"), R("a8"), H, HC, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, 1);
  gpu_.barrier();
  qwen4_hc_mix("mtp.layers.0.hc_attn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);
  qwen4_record_qsa_layer("mtp.layers.0.", mtpKvLayer_, R("cur"), 1, mtpPos, R("tmp"), false, false, false);

  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr("mtp.layers.0.hc_ffn.norm"), R("xn"), R("a8"), H, 0, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_x16"], hc1, 1);
  gpu_.barrier();
  qwen4_hc_mix("mtp.layers.0.hc_ffn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);

  // 3. MTP layer 0 MoE (overlap 1-WG shared-gate quant with router!)
  const sq::Weight &gw = ck_.weight("mtp.layers.0.moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight("mtp.layers.0.moe.experts.0.down");
  const sq::Weight &sg = ck_.weight("mtp.layers.0.moe.shared.gate");
  const sq::Weight &sd = ck_.weight("mtp.layers.0.moe.shared.down");
  const uint64_t sgA8 = R("a8") + uint64_t(gw.codec == sq::Codec::EXL3 ? 2u * E : E) * Rec4k;
  Bf16Push rt{addr("mtp.layers.0.moe.router"), R("cur"), R("rlog"), H, c.experts + 1};
  gpu_.dispatch(pipe_["gemv_bf16"], rt, (c.experts + 1 + 3) / 4);
  QuantPush q1s{R("cur"), 0, unitInScale_.count(sg.name) ? 0ull : addr(sg.inputScale), 0, 0, 0,
                sgA8, H, 0, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_2048"], q1s, 1);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, 1);
  gpu_.barrier();

  if (gw.codec == sq::Codec::EXL3) {
    const sq::Weight &uw = ck_.weight("mtp.layers.0.moe.experts.0.up");
    const bool mr = exl3_moe_res();
    const std::string qgu = mr ? "exl3_qgu_s_r1" : "exl3_qgu_s_r0";
    const std::string q512 = mr ? "exl3_q512_sw_r1" : "exl3_q512_sw_r0";
    const std::string gPipe = "exl3_gemv_" + std::to_string(gw.exl3Bits) + (mr ? "_r1" : "_r0");
    const std::string dPipe = "exl3_gemv_" + std::to_string(dw.exl3Bits) + (mr ? "_r1" : "_r0");
    const uint32_t gStrideB = uint32_t(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = uint32_t(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t a8G = R("a8");
    const uint64_t a8U = R("a8") + uint64_t(E) * Rec4k;

    Exl3QuantGuPush qg{R("cur"), addr(gw.suh), addr(uw.suh), R("sel"), 0, a8G, a8U, H, E, 0u, Rec4k};
    gpu_.dispatch(pipe_.at(qgu), qg, E);
    gpu_.barrier();
    Exl3GemvPush gu{addr(gw.core), a8G, addr(gw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, 0u};
    gpu_.dispatch(pipe_.at(gPipe), gu, F / 128u, E);
    Exl3GemvPush uu{addr(uw.core), a8U, addr(uw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, F};
    gpu_.dispatch(pipe_.at(gPipe), uu, F / 128u, E);
    GemvI8Push gus{addr(sg.core), sgA8, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("sel"), 0, R("a8"), F, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_.at(q512), qd, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    Exl3GemvPush dn{addr(dw.core), R("a8"), addr(dw.svh), R("yd"), R("sel"), F, H, dStrideB, Rec4k, H, 0u};
    gpu_.dispatch(pipe_.at(dPipe), dn, H / 128u, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
  } else if (gw.codec == sq::Codec::GGML) {
    // GGUF MTP experts (ENGINE_GGUF_MTP): as the trunk decode path, Q8B records, one shared record for gate/up.
    const sq::Weight &uw = ck_.weight("mtp.layers.0.moe.experts.0.up");
    Q8bPush q1{R("cur"), R("a8"), H, 0, Rec4k};
    gpu_.dispatch(pipe_["q8b"], q1, 1);
    gpu_.barrier();
    GemvIqPush gu{addr(gw.core), R("a8"), R("gu"), R("sel"), H, F, gw.ggmlRowBytes, 0, 2 * F, 0};
    gpu_.dispatch(pipe_.at("iq_" + std::to_string(iq_kernel_type(gw.ggmlType)) + "_32"), gu, F / 16, E);
    GemvIqPush uu{addr(uw.core), R("a8"), R("gu"), R("sel"), H, F, uw.ggmlRowBytes, 0, 2 * F, F};
    gpu_.dispatch(pipe_.at("iq_" + std::to_string(iq_kernel_type(uw.ggmlType)) + "_32"), uu, F / 16, E);
    GemvI8Push gus{addr(sg.core), sgA8, addr(sg.outputScale), R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    Q8bPush q2{R("gu"), R("a8"), F, 2 * F, Rec4k};
    gpu_.dispatch(pipe_["q8b_sw"], q2, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    GemvIqPush dn{addr(dw.core), R("a8"), R("yd"), R("sel"), F, H, dw.ggmlRowBytes, Rec4k, H, 0};
    gpu_.dispatch(pipe_.at("iq_" + std::to_string(iq_kernel_type(dw.ggmlType)) + "_16"), dn, H / 32, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
  } else {
    QuantPush q1{R("cur"), addr(gw.signs), addr(gw.inputScale), R("sel"), scale_map(gw), 0,
                 R("a8"), H, 0, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q1, E);
    gpu_.barrier();
    GemvShi4Push gu{addr(gw.core), addr(gw.corrections), R("a8"), addr(gw.outputScale), R("gu"),
                    R("sel"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(pipe_["shi4_32"], gu, (2 * F) / 4, E);
    GemvI8Push gus{addr(sg.core), R("a8") + uint64_t(E) * Rec4k, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("sel"), scale_map(dw), 0,
                 R("a8"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_[permGateUp_ ? "quant_swiglu_p_512" : "quant_swiglu_512"], q2, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    GemvShi4Push dn{addr(dw.core), addr(dw.corrections), R("a8"), addr(dw.outputScale), R("yd"),
                    R("sel"), F, H, Rec4k, H};
    gpu_.dispatch(pipe_["shi4_16"], dn, H / 8, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
  }

  // 4. HC combine + fused mtp.hc_head.norm; save updated res_hc to mtp_chain_h for chaining
  HcCombinePush hc2{R("res"), R("yd"), 0, R("wts"), 0, R("hc_inj"), addr("mtp.hc_head.norm"), R("xn"), R("a8"), H, E, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_x16"], hc2, 1);
  gpu_.barrier();
  gpu_.copy(scratch_, off_["res"], scratch_, off_["mtp_chain_h"], uint64_t(HCD) * 4);
  qwen4_hc_mix("mtp.hc_head", false, R("xn"), 1, R("cur"), 0ull, false, false, true);
  stamp("mtp.moe");

  // 5. Output head (packed I8/SQ6 shortlist or full vocab) + optional GPU argmax
  const sq::Weight &hw = ck_.weight("text.output_head");
  const uint64_t logitsAddr = io_.address + ioLogitsOff_;
  if (hw.codec == sq::Codec::GGML && !doShort) {
    Q8bPush qh{R("cur"), R("a8"), H, H, Rec4k};
    gpu_.dispatch(pipe_["q8b"], qh, 1);
    gpu_.barrier();
    GemvIqPush hd{addr(hw.core), R("a8"), logitsAddr, 0, H, outRows, hw.ggmlRowBytes, Rec4k, outRows, 0};
    gpu_.dispatch(pipe_.at("iq_" + std::to_string(iq_kernel_type(hw.ggmlType)) + "_32"), hd, outRows / 16u, 1u);
  } else if (hw.codec == sq::Codec::EXL3 && !doShort) {
    Exl3QuantPush qh{R("cur"), addr(hw.suh), 0, 0, R("a8"), H, 0, Rec4k, 0};
    gpu_.dispatch(pipe_["exl3_q2048_r1"], qh, 1);
    gpu_.barrier();
    Exl3GemvPush hd{addr(hw.core), R("a8"), addr(hw.svh), logitsAddr, 0, H, outRows, 0u, Rec4k, outRows, 0u};
    gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(hw.exl3Bits) + "_r1"), hd, outRows / 128u, 1u);
  } else {
    const bool sq4Short = hw.codec == sq::Codec::EXL3 || hw.codec == sq::Codec::GGML; // shortlist rows decoded at load
    const bool unrotatedShort = doShort && sq4Short;
    QuantPush qh{R("cur"), (!unrotatedShort && hw.rotated) ? addr(hw.signs) : 0ull,
                 (unrotatedShort || unitInScale_.count(hw.name)) ? 0ull : addr(hw.inputScale),
                 0, 0, 0, R("a8"), H, 0, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], qh, 1);
    gpu_.barrier();
    if (sq4Short) {
      GemvSqPush hd{mtpHeadCore_.address, R("a8"), mtpHeadScale_.address, logitsAddr, 0, H, outRows, Rec4k, 0};
      gpu_.dispatch(pipe_["sq4_32"], hd, (outRows + 3u) / 4u, 1u);
    } else if (hw.codec == sq::Codec::SQ6) {
      GemvSqPush hd{doShort ? mtpHeadCore_.address : addr(hw.core), R("a8"),
                    doShort ? mtpHeadScale_.address : addr(hw.outputScale),
                    logitsAddr, 0, H, outRows, Rec4k, 0};
      gpu_.dispatch(pipe_["sq6_32"], hd, (outRows + 3u) / 4u, 1u);
    } else {
      GemvI8Push hd{doShort ? mtpHeadCore_.address : addr(hw.core), R("a8"),
                    doShort ? mtpHeadScale_.address : addr(hw.outputScale),
                    logitsAddr, 0, H, outRows, Rec4k, 0};
      gpu_.dispatch(pipe_["gemv_i8"], hd, (outRows + 3u) / 4u);
    }
  }
  if (gpuArgmax) {
    gpu_.barrier();
    const uint32_t numWg = std::min<uint32_t>(256u, (outRows + 255u) / 256u);
    const uint64_t abuf = mtpArgmaxBuf_.address;
    MtpArgmaxP1Push p1{logitsAddr, abuf, abuf + 1024ull, abuf + 2048ull, outRows, numWg * 256u};
    gpu_.dispatch(pipe_["mtp_argmax_p1"], p1, numWg);
    gpu_.barrier();
    MtpArgmaxP2Push p2{abuf, abuf + 1024ull, abuf + 2048ull, abuf + 3072ull, numWg};
    gpu_.dispatch(pipe_["mtp_argmax_p2"], p2, 1);
    gpu_.barrier();
    gpu_.copy(mtpArgmaxBuf_, 3072ull, io_, ioLogitsOff_, 8ull);
  }
  int32_t prefPrev[2] = {useChainHidden ? mtpPleRing_[0] : pleTokenRing_[0],
                         useChainHidden ? mtpPleRing_[1] : pleTokenRing_[1]};
  mtpPleRing_[0] = prefPrev[1];
  mtpPleRing_[1] = int32_t(token);

  stamp("mtp.head");
  gpu_.host_barrier();
  gpu_.submit();
  {
    auto t0 = std::chrono::steady_clock::now();
    if (pleTable_) pleTable_->prefetch(token, prefPrev);
    auto t1 = std::chrono::steady_clock::now();
    gpu_.wait();
    auto t2 = std::chrono::steady_clock::now();
    if (std::getenv("ENGINE_PLE_TRACE"))
      std::fprintf(stderr, "PLETR prefetch %.3f gpuwait %.3f\n", std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
  collect_timing();
}

std::vector<float> Model::qwen4_step(uint32_t token, int stopAfter) {
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity) throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + 1);
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  if (mropeActive_) {
    uint32_t rp = uint32_t(int64_t(pos_) + ropeDelta_);
    std::array<uint32_t, 4> c4{rp, rp, rp, 0u};
    if (ropeCoords_.size() <= pos_) ropeCoords_.resize(pos_ + 1u);
    ropeCoords_[pos_] = c4;
    gpu_.upload(ropePosBuf_, uint64_t(pos_) * 16u, c4.data(), 16u);
  }

  // Prepare token embedding (replicated across 4 HC streams) + PLE n-gram embedding
  float *ioBase = reinterpret_cast<float *>(io_.map);
  embed_token(token, ioBase);
  for (uint32_t s = 1; s < HC; ++s)
    std::memcpy(ioBase + uint64_t(s) * H, ioBase, H * 4);
  const uint32_t last = stopAfter >= 0 ? uint32_t(stopAfter) : c.layers - 1;
  const uint64_t pleIoOff = ioEmbedOff_;
  const bool overlapPle =
      pleTable_ && last >= 1 &&
      std::find(c.pleLayers.begin(), c.pleLayers.end(), 0u) == c.pleLayers.end();
  if (pleTable_ && !overlapPle) {
    pleTable_->gather(&token, 1, pleTokenRing_,
                      reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleIoOff));
  }

  const uint64_t S = scratch_.address;
  stamps_.clear();
  timing_.clear();
  if (overlapPle) gpu_.begin_aux();
  else gpu_.begin();
  stamp("start");
  if (mtpEnabled_ && pos_ > 0 && stopAfter < 0) {
    gpu_.copy(io_, 0, scratch_, off_["mtp_emb"], H * 4);
    gpu_.barrier();
    qwen4_mtp_kv(S + off_["mtp_emb"], S + off_["mtp_last_h"], 1, pos_ - 1, false, false);
  }
  gpu_.copy(io_, 0, scratch_, off_["res"], uint64_t(HCD) * 4);
  if (pleTable_ && !overlapPle) gpu_.copy(io_, pleIoOff, scratch_, off_["ple_emb"], H * 4);
  gpu_.barrier();

  const uint64_t traceOff = ioLogitsOff_ + uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
  uint32_t gdnIdx = 0, attnIdx = 0;
  bool normDone = false;
  for (uint32_t i = 0; i <= last; ++i) {
    bool nextIsPle = pleTable_ && (i + 1 < c.layers) &&
                     (std::find(c.pleLayers.begin(), c.pleLayers.end(), i + 1) != c.pleLayers.end());
    uint64_t nextNormW = 0;
    if (i < last && !nextIsPle) nextNormW = addr(T4(i + 1) + "hc_attn.norm");
    else if (i == last && stopAfter < 0) nextNormW = addr("text.hc_head.norm");
    qwen4_layer_decode(i, pos_, gdnIdx, attnIdx, normDone, nextNormW);
    normDone = (nextNormW != 0);
    if (c.fullAttention[i]) ++attnIdx;
    else ++gdnIdx;
    if (opt_.trace)
      gpu_.copy(scratch_, off_["res"], io_, traceOff + uint64_t(i) * H * 4, H * 4);
    if (overlapPle && i == 0) {
      gpu_.submit_aux();
      pleTable_->gather(&token, 1, pleTokenRing_,
                        reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleIoOff));
      gpu_.begin_cont();
      gpu_.copy(io_, pleIoOff, scratch_, off_["ple_emb"], H * 4);
      gpu_.barrier();
    }
  }

  if (stopAfter >= 0) {
    gpu_.copy(scratch_, off_["res"], io_, 0, H * 4);
  } else {
    if (mtpEnabled_)
      gpu_.copy(scratch_, off_["res"], scratch_, off_["mtp_last_h"], uint64_t(HCD) * 4);
    qwen4_head(S + off_["xn"], 1, io_.address + ioLogitsOff_, false, false);
    stamp("head");
  }
  gpu_.host_barrier();
  gpu_.submit_wait();

  pleTokenRing_[0] = pleTokenRing_[1];
  pleTokenRing_[1] = int32_t(token);
  ++pos_;
  collect_timing();

  if (opt_.trace) {
    trace_.resize(uint64_t(last + 1) * H);
    std::memcpy(trace_.data(), static_cast<const char *>(io_.map) + traceOff, trace_.size() * 4);
  }
  if (stopAfter >= 0) {
    std::vector<float> out(H);
    std::memcpy(out.data(), io_.map, H * 4);
    return out;
  }
  std::vector<float> logits(c.vocab);
  std::memcpy(logits.data(), static_cast<const char *>(io_.map) + ioLogitsOff_, uint64_t(c.vocab) * 4);
  lastLogits_ = logits;
  return logits;
}

void Model::qwen4_prefill(const std::vector<uint32_t> &ids, const std::vector<ImageSpan> *images) {
  if (ids.empty()) return;
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  if (pos_ + ids.size() > opt_.capacity) throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + uint32_t(ids.size()));

  const uint32_t nAll = uint32_t(ids.size());
  const bool hasImages = images && !images->empty();
  if (lpTargets_) lpOut_.assign(nAll, 0.0f);
  // For tiny prefills without images or logprobs, step sequentially (avoids GEMM overhead)
  if (nAll == 1 && !hasImages && !lpTargets_) {
    qwen4_step(ids[0], -1);
    return;
  }
  // ENGINE_SERIAL_PREFILL forces the one-token-at-a-time decode path (used by
  // --check-decode to compare the batched prefill against decode).
  if (std::getenv("ENGINE_SERIAL_PREFILL")) {
    if (hasImages)
      throw sq::Error("multimodal prefill requires VK_KHR_cooperative_matrix");
    for (uint32_t k = 0; k < nAll; ++k) {
      auto logits = qwen4_step(ids[k], -1);
      if (lpTargets_ && k < lpOut_.size() && (*lpTargets_)[k] < logits.size()) {
        double m = *std::max_element(logits.begin(), logits.end()), z = 0.0;
        for (float v : logits) z += std::exp(double(v) - m);
        lpOut_[k] = float(logits[(*lpTargets_)[k]] - m - std::log(z));
      }
      emit_prefill_progress(k, 1u, nAll, 1u, 1u);
    }
    return;
  }

  std::vector<const ImageSpan *> sortedImgs;
  if (hasImages) {
    sortedImgs.reserve(images->size());
    for (const auto &im : *images) {
      if (im.nx == 0 || im.ny == 0 || uint64_t(im.tokenOffset) + uint64_t(im.nx) * im.ny > nAll)
        throw sq::Error("image span out of range of prefill tokens");
      if (im.emb.size() != size_t(im.nx) * im.ny * H)
        throw sq::Error("image span embedding size mismatch");
      sortedImgs.push_back(&im);
    }
    std::sort(sortedImgs.begin(), sortedImgs.end(),
              [](const ImageSpan *a, const ImageSpan *b) { return a->tokenOffset < b->tokenOffset; });
    for (size_t i = 1; i < sortedImgs.size(); ++i) {
      uint32_t prevEnd = sortedImgs[i - 1]->tokenOffset + sortedImgs[i - 1]->nx * sortedImgs[i - 1]->ny;
      if (sortedImgs[i]->tokenOffset < prevEnd)
        throw sq::Error("overlapping image spans in prefill");
    }
    if (!mropeActive_) {
      if (!ropePosBuf_.buffer)
        ropePosBuf_ = gpu_.alloc(uint64_t(opt_.capacity) * 16u, "qwen4 rope pos");
      mropeActive_ = true;
      ropeCoords_.resize(pos_);
      for (uint32_t i = 0; i < pos_; ++i) ropeCoords_[i] = {i, i, i, 0u};
      if (pos_ > 0) gpu_.upload(ropePosBuf_, 0, ropeCoords_.data(), uint64_t(pos_) * 16u);
    }
  }

  if (mropeActive_) {
    uint32_t curRp = uint32_t(int64_t(pos_) + ropeDelta_);
    size_t imgCursor = 0;
    ropeCoords_.resize(pos_ + nAll);
    for (uint32_t k = 0; k < nAll;) {
      if (imgCursor < sortedImgs.size() && sortedImgs[imgCursor]->tokenOffset == k) {
        const auto *im = sortedImgs[imgCursor++];
        const uint32_t nImg = im->nx * im->ny;
        for (uint32_t j = 0; j < nImg; ++j)
          ropeCoords_[pos_ + k + j] = {curRp, curRp + j / im->nx, curRp + j % im->nx, 0u};
        curRp += std::max(im->nx, im->ny);
        k += nImg;
      } else {
        ropeCoords_[pos_ + k] = {curRp, curRp, curRp, 0u};
        ++curRp;
        ++k;
      }
    }
    ropeDelta_ = int32_t(curRp) - int32_t(pos_ + nAll);
    gpu_.upload(ropePosBuf_, uint64_t(pos_) * 16u, ropeCoords_.data() + pos_, uint64_t(nAll) * 16u);
  }

  timing_.clear();
  const uint64_t BA = batch_.address;
  const uint32_t effLps = std::max(1u, opt_.layersPerSubmit);
  const uint64_t pleSlotBytes = uint64_t(opt_.chunk) * H * 4;
  const uint64_t pleSlotOff[2] = {ioEmbedOff_ + pleSlotBytes, ioEmbedOff_ + 2ull * pleSlotBytes};

  uint32_t firstPleLayer = c.layers;
  if (pleTable_) {
    for (uint32_t l : c.pleLayers)
      if (l < firstPleLayer) firstPleLayer = l;
  }
  const bool usePle = (pleTable_ != nullptr && firstPleLayer < c.layers);

  auto ring_before = [&](uint32_t start) -> std::array<int32_t, 2> {
    if (start == 0) return {pleTokenRing_[0], pleTokenRing_[1]};
    if (start == 1) return {pleTokenRing_[1], int32_t(ids[0])};
    return {int32_t(ids[start - 2]), int32_t(ids[start - 1])};
  };

  auto launch_ple = [&](uint32_t start, uint32_t count, uint32_t slot) -> std::future<void> {
    std::array<int32_t, 2> prev2 = ring_before(start);
    float *dst = reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleSlotOff[slot]);
    return std::async(std::launch::async, [this, &ids, start, count, prev2, dst]() {
      pleTable_->gather(&ids[start], count, prev2.data(), dst);
    });
  };

  std::future<void> pleFut;
  if (usePle)
    pleFut = launch_ple(0, std::min(opt_.chunk, nAll), 0u);

  for (uint32_t chunkIdx = 0, c0 = 0; c0 < nAll; ++chunkIdx, c0 += opt_.chunk) {
    const uint32_t Tn = std::min(opt_.chunk, nAll - c0);
    const uint32_t pos0 = pos_;
    const bool lastChunk = (c0 + Tn == nAll);
    const uint32_t slot = chunkIdx & 1u;
    // Capability gate (matches the MTP tail-drain and src/vision.cpp:611):
    // non-cooperative long chunks use one layer per submission; the local cap
    // intentionally overrides opt_.layersPerSubmit for this chunk only.
    const bool fixActive = !gpu_.info().cooperativeMatrix && Tn > 2048;
    const uint32_t chunkLps = fixActive ? 1u : effLps;

    // 1. CPU embed runs concurrently with async NVMe PLE gather (parallelized for EXL3 ngram_codec!)
    float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
    if (ck_.is_exl3() && Tn >= 32u) {
      const uint32_t nTh = std::min<uint32_t>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())), Tn / 16u);
      std::vector<std::thread> eth;
      eth.reserve(nTh > 1 ? nTh - 1 : 0);
      auto runSlice = [&](uint32_t ti) {
        uint32_t t0 = uint32_t((uint64_t(Tn) * ti) / nTh);
        uint32_t t1 = uint32_t((uint64_t(Tn) * (ti + 1u)) / nTh);
        for (uint32_t t = t0; t < t1; ++t)
          embed_token(ids[c0 + t], embHost + uint64_t(t) * H);
      };
      for (uint32_t ti = 1; ti < nTh; ++ti) eth.emplace_back(runSlice, ti);
      runSlice(0);
      for (auto &th : eth) th.join();
    } else {
      for (uint32_t t = 0; t < Tn; ++t)
        embed_token(ids[c0 + t], embHost + uint64_t(t) * H);
    }
    for (const ImageSpan *im : sortedImgs) {
      const uint32_t imStart = im->tokenOffset;
      const uint32_t imEnd = imStart + im->nx * im->ny;
      const uint32_t ovStart = std::max(c0, imStart);
      const uint32_t ovEnd = std::min(c0 + Tn, imEnd);
      if (ovStart < ovEnd) {
        const uint32_t cnt = ovEnd - ovStart;
        std::memcpy(embHost + uint64_t(ovStart - c0) * H,
                    im->emb.data() + uint64_t(ovStart - imStart) * H,
                    uint64_t(cnt) * H * 4u);
      }
    }

    // If PLE is already finished (typical for chunk 1+ or warm cache) or needed at layer 0,
    // upload it in the initial command buffer and immediately start prefetching the next chunk.
    bool pleUploaded = !usePle;
    if (usePle && (firstPleLayer == 0 ||
                   pleFut.wait_for(std::chrono::seconds(0)) == std::future_status::ready)) {
      pleFut.get();
      if (!lastChunk)
        pleFut = launch_ple(c0 + Tn, std::min(opt_.chunk, nAll - (c0 + Tn)), slot ^ 1u);
      pleUploaded = true;
    }

    // 2. Upload embeddings once + replicate across HC=4 streams in 1 dispatch!
    gpu_.begin();
    stamps_.clear();
    stamp("start");
    gpu_.copy(io_, ioEmbedOff_, batch_, boff_["mtp_emb"], uint64_t(Tn) * H * 4);
    if (usePle && pleUploaded)
      gpu_.copy(io_, pleSlotOff[slot], batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
    gpu_.barrier();
    HcReplicatePush rp{BA + boff_["mtp_emb"], BA + boff_["res"], H, 0u};
    gpu_.dispatch(pipe_["q4_hc_replicate"], rp, Tn);
    gpu_.barrier();

    // If pos0 > 0 and MTP enabled, refresh MTP KV for token 0 using previous chunk's mtp_last_h
    if (mtpEnabled_ && pos0 > 0) {
      qwen4_mtp_kv(BA + boff_["mtp_emb"], scratch_.address + off_["mtp_last_h"], 1, pos0 - 1, false, false);
      // Restore batch res[0] (qwen4_mtp_kv with T=1 used scratch_["res"], not batch_["res"]!)
    }

    // 3. Run all 40 layers in submissions of `chunkLps` layers
    uint32_t gdnIdx = 0, attnIdx = 0;
    bool normDone = false;
    for (uint32_t i = 0; i < c.layers; ++i) {
      if (usePle && !pleUploaded && i == firstPleLayer) {
        // Overlap cold NVMe PLE gather behind layer 0..firstPleLayer-1 on GPU!
        gpu_.submit_wait();
        collect_timing();
        pleFut.get();
        if (!lastChunk)
          pleFut = launch_ple(c0 + Tn, std::min(opt_.chunk, nAll - (c0 + Tn)), slot ^ 1u);
        gpu_.begin();
        stamps_.clear();
        stamp("start");
        gpu_.copy(io_, pleSlotOff[slot], batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
        gpu_.barrier();
        pleUploaded = true;
      } else if (i > 0 && (i % chunkLps) == 0) {
        gpu_.submit_wait();
        collect_timing();
        emit_prefill_progress(c0, Tn, nAll, i, c.layers);
        gpu_.begin();
        stamps_.clear();
        stamp("start");
      }
      bool nextIsPle = usePle && (i + 1 < c.layers) &&
                       (std::find(c.pleLayers.begin(), c.pleLayers.end(), i + 1) != c.pleLayers.end());
      uint64_t nextNormW = 0;
      if (i + 1 < c.layers && !nextIsPle) nextNormW = addr(T4(i + 1) + "hc_attn.norm");
      else if (i + 1 == c.layers) nextNormW = addr("text.hc_head.norm");
      qwen4_layer_batch(i, Tn, pos0, gdnIdx, attnIdx, normDone, nextNormW);
      normDone = (nextNormW != 0);
      if (c.fullAttention[i]) ++attnIdx;
      else ++gdnIdx;
    }

    // 4. Save final res_hc[Tn-1] for MTP, and refresh MTP KV for tokens 1..Tn-1
    if (mtpEnabled_) {
      gpu_.copy(batch_, boff_["res"] + uint64_t(Tn - 1) * HCD * 4,
                scratch_, off_["mtp_last_h"], uint64_t(HCD) * 4);
      gpu_.barrier();
      if (Tn > 1) {
        // Note: qwen4_mtp_kv writes to batch_["res"], so save res[0..Tn-2] -> ple_key?
        // Better: pass hidAddr = batch_["res"], wait - qwen4_mtp_kv writes to batch_["res"] AFTER reading hidAddr
        // in q4_mtp_prep into mtp_cat! Because q4_mtp_prep completes before mtp.input_projection writes res,
        // passing batch_["res"] as hidAddr is 100% race-free!
        if (!gpu_.info().cooperativeMatrix && Tn > 2048) {
          // RDNA2 tail-IB insurance: drain the last layer submission before the
          // MTP KV pass so it never shares an IB with a near-timeout QSA submit.
          gpu_.submit_wait();
          collect_timing();
          gpu_.begin();
          stamps_.clear();
          stamp("start");
        }
        qwen4_mtp_kv(BA + boff_["mtp_emb"] + uint64_t(H) * 4, BA + boff_["res"],
                     Tn - 1, pos0, true, false);
        stamp("mtp.kv");
      }
    }

    // 5. Logits: either per-token logprobs (--ppl) or last token of final chunk
    if (lpTargets_) {
      gpu_.host_barrier();
      gpu_.submit_wait();
      collect_timing();
      for (uint32_t t = 0; t < Tn; ++t) {
        if (t % 32 == 0) gpu_.begin();
        qwen4_head(BA + boff_["xn"] + uint64_t(t) * HCD * 2, 1, io_.address + ioLogitsOff_, false, false, false);
        LogprobPush lp{io_.address + ioLogitsOff_, scratch_.address + off_["lp"],
                       c.vocab, (*lpTargets_)[c0 + t], t % 32};
        gpu_.dispatch(pipe_["logprob"], lp, 1);
        gpu_.barrier();
        if (t % 32 == 31 || t + 1 == Tn) {
          gpu_.host_barrier();
          gpu_.submit_wait();
          float v[32];
          gpu_.download(scratch_, off_["lp"], v, 32 * 4);
          uint32_t base = t - (t % 32);
          for (uint32_t j = 0; j <= t % 32; ++j) lpOut_[c0 + base + j] = v[j];
        }
      }
    } else if (lastChunk) {
      qwen4_head(BA + boff_["xn"] + uint64_t(Tn - 1) * HCD * 2, 1, io_.address + ioLogitsOff_, false, false, false);
      stamp("head");
      gpu_.host_barrier();
      gpu_.submit_wait();
      collect_timing();
      lastLogits_.resize(c.vocab);
      std::memcpy(lastLogits_.data(), static_cast<const char *>(io_.map) + ioLogitsOff_,
                  uint64_t(c.vocab) * 4);
    } else {
      gpu_.submit_wait();
      collect_timing();
    }
    emit_prefill_progress(c0, Tn, nAll, c.layers, c.layers);

    // Update PLE token ring with last 2 tokens of this chunk
    if (Tn >= 2) {
      pleTokenRing_[0] = int32_t(ids[c0 + Tn - 2]);
      pleTokenRing_[1] = int32_t(ids[c0 + Tn - 1]);
    } else {
      pleTokenRing_[0] = pleTokenRing_[1];
      pleTokenRing_[1] = int32_t(ids[c0]);
    }
    pos_ += Tn;
  }
}

void Model::qwen4_verify_forward(const std::vector<uint32_t> &tokens,
                                 std::vector<std::vector<float>> &outLogits) {
  const uint32_t Tn = uint32_t(tokens.size());
  if (Tn < 2 || Tn > max_verify())
    throw sq::Error("qwen4_verify_forward: bad batch size " + std::to_string(Tn));
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  if (pos_ + Tn > opt_.capacity) throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + Tn);
  if (mropeActive_) {
    if (ropeCoords_.size() < pos_ + Tn) ropeCoords_.resize(pos_ + Tn);
    for (uint32_t t = 0; t < Tn; ++t) {
      uint32_t rp = uint32_t(int64_t(pos_ + t) + ropeDelta_);
      ropeCoords_[pos_ + t] = {rp, rp, rp, 0u};
    }
    gpu_.upload(ropePosBuf_, uint64_t(pos_) * 16u, ropeCoords_.data() + pos_, uint64_t(Tn) * 16u);
  }

  float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
  for (uint32_t t = 0; t < Tn; ++t)
    embed_token(tokens[t], embHost + uint64_t(t) * H);
  const uint64_t pleIoOff = ioEmbedOff_ + uint64_t(opt_.chunk) * H * 4;
  float *pleHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleIoOff);
  const bool overlapPle =
      pleTable_ && c.layers >= 2 &&
      std::find(c.pleLayers.begin(), c.pleLayers.end(), 0u) == c.pleLayers.end();
  if (pleTable_ && !overlapPle) {
    { auto g0 = std::chrono::steady_clock::now();
    pleTable_->gather(tokens.data(), Tn, pleTokenRing_, pleHost);
    if (std::getenv("ENGINE_PLE_TRACE")) std::fprintf(stderr, "PLETR gather %.3f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count()); }
  }

  stamps_.clear();
  timing_.clear();
  if (overlapPle) gpu_.begin_aux();
  else gpu_.begin();
  stamp("start");
  gpu_.copy(io_, ioEmbedOff_, batch_, boff_["mtp_emb"], uint64_t(Tn) * H * 4);
  if (pleTable_ && !overlapPle) gpu_.copy(io_, pleIoOff, batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
  gpu_.barrier();
  HcReplicatePush rp{batch_.address + boff_["mtp_emb"], batch_.address + boff_["res"], H, 0u};
  gpu_.dispatch(pipe_["q4_hc_replicate"], rp, Tn);
  gpu_.barrier();

  uint32_t gdnIdx = 0, attnIdx = 0;
  bool normDone = false;
  for (uint32_t i = 0; i < c.layers; ++i) {
    bool nextIsPle = pleTable_ && (i + 1 < c.layers) &&
                     (std::find(c.pleLayers.begin(), c.pleLayers.end(), i + 1) != c.pleLayers.end());
    uint64_t nextNormW = 0;
    if (i + 1 < c.layers && !nextIsPle) nextNormW = addr(T4(i + 1) + "hc_attn.norm");
    else if (i + 1 == c.layers) nextNormW = addr("text.hc_head.norm");
    qwen4_layer_verify(i, Tn, pos_, gdnIdx, attnIdx, normDone, nextNormW);
    normDone = (nextNormW != 0);
    if (c.fullAttention[i]) ++attnIdx;
    else ++gdnIdx;
    if (overlapPle && i == 0) {
      gpu_.submit_aux();
      { auto g0 = std::chrono::steady_clock::now();
      pleTable_->gather(tokens.data(), Tn, pleTokenRing_, pleHost);
      if (std::getenv("ENGINE_PLE_TRACE")) std::fprintf(stderr, "PLETR gather %.3f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count()); }
      gpu_.begin_cont();
      gpu_.copy(io_, pleIoOff, batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
      gpu_.barrier();
    }
  }

  // Save all Tn res_hc states for MTP commit, then compute batched LM head
  gpu_.copy(batch_, boff_["res"], specHiddens_, 0, uint64_t(Tn) * HCD * 4);
  qwen4_head(batch_.address + boff_["xn"], Tn, io_.address + ioLogitsOff_, false, true);
  stamp("head");
  gpu_.host_barrier();
  gpu_.submit_wait();
  collect_timing();

  lastVerifyT_ = Tn;
  outLogits.resize(Tn);
  const float *src = reinterpret_cast<const float *>(static_cast<const char *>(io_.map) + ioLogitsOff_);
  for (uint32_t t = 0; t < Tn; ++t) {
    outLogits[t].resize(c.vocab);
    std::memcpy(outLogits[t].data(), src + uint64_t(t) * c.vocab, uint64_t(c.vocab) * 4);
  }
}

void Model::ple_prefetch_after_commit(const std::vector<uint32_t> &batch, uint32_t keep, uint32_t nextTok) {
  if (!pleTable_ || keep == 0 || keep > batch.size() || std::getenv("ENGINE_NO_PLE_EARLY")) return;
  int32_t r0 = pleTokenRing_[0], r1 = pleTokenRing_[1];
  for (uint32_t k = 0; k < keep; ++k) { r0 = r1; r1 = int32_t(batch[k]); } // ring after the commit
  if (pleFut_.valid()) pleFut_.wait();
  pleFut_ = std::async(std::launch::async, [this, nextTok, r0, r1] {
    const int32_t pv[2] = {r0, r1};
    try { pleTable_->prefetch(nextTok, pv); } catch (...) {}
  });
}

void Model::qwen4_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                                const std::vector<float> &finalLogits, bool mtpHasFirst) {
  if (keep == 0 || keep > lastVerifyT_ || tokens.size() != lastVerifyT_)
    throw sq::Error("qwen4_verify_commit: invalid keep count");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;

  // Prepare embeddings for tokens needing MTP KV refresh
  const uint32_t firstMtp = mtpHasFirst ? 1u : 0u;
  const uint32_t nMtp = (keep > firstMtp) ? (keep - firstMtp) : 0u;
  if (nMtp > 0) {
    float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
    for (uint32_t k = 0; k < nMtp; ++k)
      embed_token(tokens[firstMtp + k], embHost + uint64_t(k) * H);
  }

  gpu_.begin();
  if (keep == lastVerifyT_) {
    // Full accept: zero-copy swap of state_ and specState_ (covers all 30 GDN states + PLE conv ring!)
    std::swap(state_, specState_);
  } else {
    // Partial accept: replay 30 GDN layers in parallel for `keep` tokens + shift PLE conv ring!
    const uint64_t gdnStride = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t convBase = batch_.address + boff_["conv"];
    uint32_t gdnIdx = 0;
    for (uint32_t i = 0; i < c.layers; ++i) {
      if (c.fullAttention[i]) continue;
      uint64_t st = state_.address + uint64_t(gdnIdx) * gdnStride;
      uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
      uint64_t qkvSrc = specGdnQkv_.address + uint64_t(gdnIdx) * MaxVerify * C * 4;
      uint64_t convSlot = convBase + uint64_t(gdnIdx) * MaxVerify * C * 4;
      ConvBPush cv{qkvSrc, addr(T4(i) + "gdn.convolution"), ring, convSlot, ring,
                   C, c.linKeyHeads, 128, keep, C, c.eps};
      gpu_.dispatch(pipe_["gdn_conv_b"], cv, C / 128);
      ++gdnIdx;
    }
    gpu_.barrier();
    gdnIdx = 0;
    for (uint32_t i = 0; i < c.layers; ++i) {
      if (c.fullAttention[i]) continue;
      uint64_t st = state_.address + uint64_t(gdnIdx) * gdnStride;
      uint64_t abSrc = specGdnAb_.address + uint64_t(gdnIdx) * MaxVerify * 2 * c.linValueHeads * 4;
      uint64_t convSlot = convBase + uint64_t(gdnIdx) * MaxVerify * C * 4;
      RecSPush rc{convSlot, abSrc, addr(T4(i) + "gdn.a_log"), addr(T4(i) + "gdn.dt_bias"),
                  st, st, 0ull, 0ull, 0ull, c.linKeyHeads, c.linValueHeads, keep, C, 0u, c.eps};
      if (std::getenv("ENGINE_NO_GDN_SPLIT")) gpu_.dispatch(pipe_["gdn_rec_s_q4"], rc, c.linValueHeads);
      else gpu_.dispatch(pipe_["gdn_rec_s4_q4"], rc, c.linValueHeads * gdnSpl_); // replay: no output, no norm
      ++gdnIdx;
    }
    // Exact PLE conv ring rollback: shift old ring[keep..8] -> ring[0..8-keep] via temp, append specPleNorm_[0..keep-1]
    if (pleTable_) {
      const uint64_t slotBytes = uint64_t(HCD) * 4;
      const uint64_t keepOld = uint64_t(9u - keep) * slotBytes;
      gpu_.copy(state_, pleRingOff_ + uint64_t(keep) * slotBytes, batch_, boff_["ple_norm"], keepOld);
      gpu_.barrier();
      gpu_.copy(batch_, boff_["ple_norm"], state_, pleRingOff_, keepOld);
      gpu_.copy(specPleNorm_, 0, state_, pleRingOff_ + keepOld, uint64_t(keep) * slotBytes);
    }
    gpu_.barrier();
  }

  // Refresh MTP KV for accepted tokens
  if (nMtp > 0) {
    gpu_.copy(io_, ioEmbedOff_, batch_, boff_["mtp_emb"], uint64_t(nMtp) * H * 4);
    gpu_.barrier();
    uint32_t idx = 0;
    if (!mtpHasFirst && pos_ > 0) {
      qwen4_mtp_kv(batch_.address + boff_["mtp_emb"], scratch_.address + off_["mtp_last_h"],
                   1, pos_ - 1, false, false);
      idx = 1;
    }
    if (idx < nMtp) {
      uint32_t rem = nMtp - idx;
      if (rem > 1 && !gpu_.info().cooperativeMatrix) {
        // RDNA2: qwen4_mtp_kv's batched path is a WMMA GEMM; run it per token,
        // advancing both the embedding and the hidden-state source.
        for (uint32_t k = 0; k < rem; ++k) {
          qwen4_mtp_kv(batch_.address + boff_["mtp_emb"] + uint64_t(idx + k) * H * 4,
                       specHiddens_.address + uint64_t(k) * HCD * 4, 1, pos_ + k, false, false);
        }
      } else {
        qwen4_mtp_kv(batch_.address + boff_["mtp_emb"] + uint64_t(idx) * H * 4,
                     specHiddens_.address, rem, pos_, rem > 1, false);
      }
    }
  }

  // Update mtp_last_h to specHiddens_[keep - 1]
  gpu_.copy(specHiddens_, uint64_t(keep - 1) * HCD * 4, scratch_, off_["mtp_last_h"], uint64_t(HCD) * 4);
  gpu_.submit_wait();

  for (uint32_t k = 0; k < keep; ++k) {
    pleTokenRing_[0] = pleTokenRing_[1];
    pleTokenRing_[1] = int32_t(tokens[k]);
  }
  pos_ += keep;
  if (mropeActive_) ropeCoords_.resize(pos_);
  lastLogits_ = finalLogits;
  lastVerifyT_ = 0;
}

} // namespace eng
