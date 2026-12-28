// Small-batch (T = 2..MaxVerify) speculative verification and GDN rollback.
// Reads every dense weight, KV cache entry, GDN state, active MoE expert, and
// LM head row ONCE across all T tokens in registers.
#include "model.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace eng {

namespace {
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvI8BPush { uint64_t w, a8, scaleOut, out; uint32_t K, rows, a8Stride, outStride; };
struct GemvSqBPush { uint64_t w, a8, scaleOut, out, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct PrepPush { uint64_t x, qnorm, knorm, q, kcache, vcache, qh; uint32_t nh, nkv, pos0, capacity, rot, xStride; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct AttnPush { uint64_t q, kcache, vcache, part; uint32_t nh, nkv, pos0, capacity, chunks; };
struct MergePush { uint64_t part, gate, out; uint32_t chunks, n0, gateStride, nh, chunkSize; };
struct TopkPush { uint64_t logits, sel, wts; uint32_t E, K; };
struct CombineNormPush { uint64_t x, add, w, y; uint32_t n, offset; float eps; };
struct CombineMoeNormPush { uint64_t x, yd, ys, wts, pos, normW, yn; uint32_t n, K; float eps; };
struct H512Push { uint64_t x, signs, y; uint32_t K; };
struct GroupSmallPush { uint64_t sel, cnt, off, tok, exp, pos, actExp, ind; uint32_t T, K, E, gxGu, gxDn; };
struct ConvBPush { uint64_t x, w, ring, y, ringOut; uint32_t C, qkHeads, dk, T, xStride; float eps; };
struct RecSPush { uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate; uint32_t qkHeads, vHeads, T, C, gateStride; float eps; };
struct MtpPrepPush { uint64_t emb, hid, embW, hidW, out; uint32_t H, swapOrder; float eps; };

constexpr uint32_t Rec = 4608;
constexpr uint32_t AttnChunk = 128;

std::string L(uint32_t i) { return "text/layers/" + std::to_string(i) + "/"; }
std::string T(uint32_t i) { return "text.layers." + std::to_string(i) + "."; }
} // namespace

void Model::verify_linear(const std::string &name, uint64_t in, uint32_t Tn, uint64_t y,
                          uint32_t ldy, uint32_t split, uint64_t y2, uint32_t ldy2,
                          bool swiglu, uint32_t xStride) {
  const sq::Weight &w = ck_.weight(name);
  if (w.codec != sq::Codec::I8)
    throw sq::Error("verify_linear: unsupported codec on " + name);
  const uint64_t signs = w.rotated ? addr(w.signs) : 0;
  const uint64_t recs = batch_.address + boff_["recd"];
  const uint32_t nseg = uint32_t(w.segments.size());
  if (nseg > 4)
    throw sq::Error("too many input-scale segments in " + name);
  const uint32_t xs = xStride ? xStride : uint32_t(w.k);
  for (uint32_t s = 0; s < nseg; ++s) {
    QuantPush q{in, signs, addr(w.inputScale), 0, 0, 0, recs + uint64_t(s) * Tn * Rec,
                uint32_t(w.k), xs, w.segments[s].scaleIndex, 0, Rec};
    gpu_.dispatch(quant_pipe(uint32_t(w.k), swiglu), q, Tn);
  }
  gpu_.barrier();
  const auto &pipe = pipe_.at("gemv_i8_b" + std::to_string(Tn));
  for (uint32_t s = 0; s < nseg; ++s) {
    uint64_t r0 = w.segments[s].begin, r1 = w.segments[s].end;
    auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
      if (a >= b)
        return;
      GemvI8BPush g{addr(w.core) + a * w.k, recs + uint64_t(s) * Tn * Rec,
                    addr(w.outputScale) + a * 2, dst + (a - origin) * 4,
                    uint32_t(w.k), uint32_t(b - a), Rec, ld};
      gpu_.dispatch(pipe, g, uint32_t((b - a + 3) / 4));
    };
    if (split == 0) {
      run(r0, r1, y, ldy, 0);
    } else {
      run(r0, std::min<uint64_t>(r1, split), y, ldy, 0);
      run(std::max<uint64_t>(r0, split), r1, y2, ldy2, split);
    }
  }
}

void Model::verify_layer(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx) {
  const auto &c = ck_.config();
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK;
  std::string p = T(i);

  if (i == 0) {
    NormPush nm{R("x"), addr(ck_.param_tensor(L(i) + "input_norm")), R("xn"), 0, H, 1, c.eps};
    gpu_.dispatch(pipe_["rmsnorm"], nm, Tn);
    gpu_.barrier();
    stamp("norm");
  }
  if (!c.fullAttention[i]) {
    uint64_t gdnStride = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    uint64_t stIn = state_.address + uint64_t(gdnIdx) * gdnStride;
    uint64_t stOut = specState_.address + uint64_t(gdnIdx) * gdnStride;
    uint64_t ringIn = stIn + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    uint64_t ringOut = stOut + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    uint64_t qkvDst = specGdnQkv_.address + uint64_t(gdnIdx) * MaxVerify * C * 4;
    uint64_t abDst = specGdnAb_.address + uint64_t(gdnIdx) * MaxVerify * 2 * c.linValueHeads * 4;

    verify_linear(p + "gdn.query", R("xn"), Tn, qkvDst, C, C, R("z"), c.linValueHeads * 128);
    Bf16Push ab{addr(p + "gdn.a_projection"), R("xn"), abDst, H, 2 * c.linValueHeads};
    gpu_.dispatch(pipe_["gemv_bf16"], ab, (2 * c.linValueHeads + 3) / 4, Tn);
    gpu_.barrier();
    stamp("gdn.in");

    ConvBPush cv{qkvDst, addr(p + "gdn.convolution"), ringIn, R("conv"), ringOut, C, c.linKeyHeads, 128, Tn, C, c.eps};
    gpu_.dispatch(pipe_["gdn_conv_b"], cv, C / 128);
    gpu_.barrier();
    RecSPush rc{R("conv"), abDst, addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"), stIn, stOut, R("gated"),
                addr(ck_.param_tensor(L(i) + "gdn/norm")), R("z"),
                c.linKeyHeads, c.linValueHeads, Tn, C, c.linValueHeads * 128, c.eps};
    gpu_.dispatch(pipe_["gdn_rec_s"], rc, c.linValueHeads);
    gpu_.barrier();
    stamp("gdn.core");

    verify_linear(p + "gdn.output", R("gated"), Tn, R("tmp"), H);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kv_row_bytes();
    uint64_t kc = kv_layer_address(attnIdx), vc = kc + kvBytes;
    const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256;

    verify_linear(p + "attention.query", R("xn"), Tn, R("big"), QW);
    gpu_.barrier();
    stamp("attn.in");

    PrepPush pp{R("big"), addr(ck_.param_tensor(L(i) + "attention/query_norm")),
                addr(ck_.param_tensor(L(i) + "attention/key_norm")), R("q"), kc, vc, 0,
                c.heads, c.kvHeads, pos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta};
    gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, Tn);
    gpu_.barrier();

    uint32_t chunks = (pos0 + Tn + AttnChunk - 1) / AttnChunk;
    if (gpu_.info().cooperativeMatrix) {
      AttnPush at{R("q"), kc, vc, R("part"), c.heads, c.kvHeads, pos0, opt_.capacity, chunks};
      gpu_.dispatch(pipe_.at("attn_dec_b" + std::to_string(Tn)), at, c.kvHeads, chunks);
    } else {
      // RDNA2: one attn_dec dispatch per verify token. chunksT <= chunks keeps
      // attn_dec.comp's p.n - chunk*CHUNK from underflowing.
      for (uint32_t t = 0; t < Tn; ++t) {
        const uint32_t nt = pos0 + t + 1;
        const uint32_t chunksT = (nt + AttnChunk - 1) / AttnChunk;
        AttnPush at{R("q") + uint64_t(t) * c.heads * 256u * 4u, kc, vc,
                    R("part") + uint64_t(t) * c.heads * chunks * 258u * 4u,
                    c.heads, c.kvHeads, nt, opt_.capacity, chunks};
        gpu_.dispatch(pipe_["attn_dec"], at, c.kvHeads, chunksT);
      }
    }
    gpu_.barrier();

    MergePush mg{R("part"), R("big") + uint64_t(c.heads * 256 + c.kvHeads * 256) * 4, R("attn_o"),
                 chunks, pos0 + 1, QW, c.heads, AttnChunk};
    gpu_.dispatch(pipe_["attn_merge"], mg, c.heads, Tn);
    gpu_.barrier();
    stamp("attn.core");

    verify_linear(p + "attention.output", R("attn_o"), Tn, R("tmp"), H);
    gpu_.barrier();
    stamp("attn.out");
  }

  CombineNormPush cn{R("x"), R("tmp"), addr(ck_.param_tensor(L(i) + "post_attention_norm")),
                     R("xn"), H, 1, c.eps};
  gpu_.dispatch(pipe_["combine_norm"], cn, Tn);
  gpu_.barrier();

  // MoE.
  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  Bf16Push rt{addr(p + "moe.router"), R("xn"), R("rlog"), H, c.experts + 1};
  gpu_.dispatch(pipe_["gemv_bf16"], rt, (c.experts + 1 + 3) / 4, Tn);
  if (gw.rotated) {
    H512Push hr{R("xn"), addr(gw.signs), R("xrot"), H};
    gpu_.dispatch(pipe_["h512_rot"], hr, Tn);
  }
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, Tn);
  gpu_.barrier();
  const uint32_t gxGu = (2 * F) / 4; // K=2048, LANES=32 -> 4 rows/WG
  const uint32_t gxDn = H / 8;       // K=512,  LANES=16 -> 8 rows/WG
  GroupSmallPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("actExp"),
                    R("ind"), Tn, E, c.experts, gxGu, gxDn};
  gpu_.dispatch(pipe_["group_small"], gr, 1);
  gpu_.barrier();
  stamp("router");

  // Routed gate+up + shared gate+up.
  QuantPush q1{gw.rotated ? R("xrot") : R("xn"), 0, addr(gw.inputScale), R("rexp"), scale_map(gw),
               R("rtok"), R("rece"), H, H, 0, 0, Rec};
  gpu_.dispatch(quant_pipe(H), q1, Tn * E);
  verify_linear(p + "moe.shared.gate", R("xn"), Tn, R("gus"), 2 * F);
  gpu_.barrier();
  stamp("moe.quant1");

  int gbits = sq::codec_bits(gw.codec);
  GemvSqBPush gu{addr(gw.core), R("rece"), addr(gw.outputScale), R("gu"), R("actExp"), R("cnt"),
                 R("off"), H, 2 * F, Rec, 2 * F, Tn};
  gpu_.dispatch_indirect(pipe_.at("sqb" + std::to_string(gbits) + "_32"), gu, batch_, boff_["ind"]);
  gpu_.barrier();
  stamp("moe.gateup");

  // SwiGLU + quant for routed down & shared down.
  QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("rexp"), scale_map(dw), 0,
               R("rece"), F, 2 * F, 0, 0, Rec};
  gpu_.dispatch(permGateUp_ ? pipe_["quant_swiglu_p_512"] : quant_pipe(F, true), q2, Tn * E);
  verify_linear(p + "moe.shared.down", R("gus"), Tn, R("ys"), H, 0, 0, 0, true, 2 * F);
  gpu_.barrier();
  stamp("moe.quant2");

  int dbits = sq::codec_bits(dw.codec);
  GemvSqBPush dn{addr(dw.core), R("rece"), addr(dw.outputScale), R("yd"), R("actExp"), R("cnt"),
                 R("off"), F, H, Rec, H, Tn};
  gpu_.dispatch_indirect(pipe_.at("sqb" + std::to_string(dbits) + "_16"), dn, batch_,
                         boff_["ind"] + 12);
  gpu_.barrier();
  stamp("moe.down");

  const bool lastLayer = (i + 1 == c.layers);
  uint64_t nextNormW = addr(ck_.param_tensor(lastLayer ? "text/final_norm" : (L(i + 1) + "input_norm")));
  uint64_t nextYn = lastLayer ? specHiddens_.address : R("xn");
  CombineMoeNormPush cb{R("x"), R("yd"), R("ys"), R("wts"), R("pos"), nextNormW, nextYn, H, E, c.eps};
  gpu_.dispatch(pipe_["combine_moe_norm"], cb, Tn);
  gpu_.barrier();
  stamp("combine");
}

void Model::verify_forward(const std::vector<uint32_t> &tokens,
                           std::vector<std::vector<float>> &outLogits) {
  if (!mtpEnabled_)
    throw sq::Error("verify_forward requires MTP enabled");
  if (isInkling_) {
    inkling_verify_forward(tokens, outLogits);
    return;
  }
  if (isQwen4_) {
    qwen4_verify_forward(tokens, outLogits);
    return;
  }
  const uint32_t Tn = uint32_t(tokens.size());
  if (Tn < 2 || Tn > max_verify())
    throw sq::Error("verify_forward: tokens.size()=" + std::to_string(Tn) +
                    " must be in [2, " + std::to_string(max_verify()) + "]");
  const auto &c = ck_.config();
  if (pos_ + Tn > opt_.capacity)
    throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + Tn);
  const uint32_t H = c.hidden;

  float *xHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
  for (uint32_t t = 0; t < Tn; ++t)
    embed_token(tokens[t], xHost + uint64_t(t) * H);

  stamps_.clear();
  timing_.clear();
  gpu_.begin();
  stamp("start");
  gpu_.copy(io_, ioEmbedOff_, batch_, boff_["x"], uint64_t(Tn) * H * 4);
  gpu_.barrier();

  uint32_t gdnIdx = 0, attnIdx = 0;
  for (uint32_t i = 0; i < c.layers; ++i) {
    verify_layer(i, Tn, pos_, gdnIdx, attnIdx);
    if (c.fullAttention[i]) ++attnIdx;
    else ++gdnIdx;
  }

  // Batched LM head (SQ6, reading weights ONCE for all Tn tokens).
  const sq::Weight &hw = ck_.weight("text.output_head");
  const uint64_t BA = batch_.address;
  QuantPush qh{specHiddens_.address, addr(hw.signs), addr(hw.inputScale), 0, 0, 0,
               BA + boff_["recd"], H, H, 0, 0, Rec};
  gpu_.dispatch(quant_pipe(H), qh, Tn);
  gpu_.barrier();
  GemvSqBPush hd{addr(hw.core), BA + boff_["recd"], addr(hw.outputScale),
                 io_.address + ioLogitsOff_, 0, 0, 0, H, uint32_t(hw.n), Rec, c.vocab, Tn};
  gpu_.dispatch(pipe_["sqb6_32"], hd, uint32_t(hw.n) / 4, 1);
  gpu_.host_barrier();
  stamp("head");
  gpu_.submit_wait();

  if (opt_.timing) {
    auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
    for (std::size_t k = 1; k < stamps_.size(); ++k)
      timing_[stamps_[k]] += (ts[k] - ts[k - 1]) / 1e6;
    timing_["total"] = ts.back() / 1e6;
  }

  outLogits.resize(Tn);
  const float *lgBase = reinterpret_cast<const float *>(static_cast<const char *>(io_.map) + ioLogitsOff_);
  for (uint32_t t = 0; t < Tn; ++t) {
    outLogits[t].resize(c.vocab);
    std::memcpy(outLogits[t].data(), lgBase + uint64_t(t) * c.vocab, uint64_t(c.vocab) * 4);
  }
}

void Model::verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                          const std::vector<float> &finalLogits, bool mtpHasFirst) {
  if (isInkling_) {
    inkling_verify_commit(tokens, keep, finalLogits);
    return;
  }
  if (isQwen4_) {
    qwen4_verify_commit(tokens, keep, finalLogits, mtpHasFirst);
    return;
  }
  const uint32_t Tn = uint32_t(tokens.size());
  if (keep == 0 || keep > Tn)
    throw sq::Error("verify_commit: bad keep count");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };

  // Prepare embeddings on host if we need MTP KV refresh.
  uint32_t mtpStart = mtpHasFirst ? 1u : 0u;
  uint32_t mtpCount = 0;
  uint32_t mtpPos0 = pos_;
  if (mtpEnabled_) {
    if (!mtpHasFirst && pos_ == 0) {
      mtpStart = 1u;
      mtpPos0 = 0;
    } else if (!mtpHasFirst) {
      mtpPos0 = pos_ - 1;
    }
    if (keep > mtpStart) {
      mtpCount = keep - mtpStart;
      float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
      for (uint32_t k = 0; k < mtpCount; ++k)
        embed_token(tokens[mtpStart + k], embHost + uint64_t(k) * H);
    }
  }

  // 1. Update GDN state: zero-copy buffer swap on full acceptance, or
  //    in-place replay on the untouched pre-verify state_ on partial accept.
  if (keep == Tn) {
    std::swap(state_, specState_);
  }

  const bool needGpu = (keep < Tn) || (mtpEnabled_ && mtpCount > 0) || mtpEnabled_;
  if (needGpu) {
    gpu_.begin();
    if (keep < Tn) {
      // All 30 GDN layers have independent state/ring/qkv/ab buffers; fan out
      // across R("conv") slots (chunk * C * 4 B) to cut 60 serial barriers -> 2.
      const uint64_t gdnStride = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
      const uint64_t convLayerBytes = uint64_t(keep) * C * 4;
      const uint32_t maxSlots = std::max<uint32_t>(1u, opt_.chunk / keep);
      struct GdnJob {
        uint32_t layer, gdnIdx;
      };
      std::vector<GdnJob> jobs;
      jobs.reserve(c.layers);
      uint32_t gdnIdx = 0;
      for (uint32_t i = 0; i < c.layers; ++i)
        if (!c.fullAttention[i])
          jobs.push_back({i, gdnIdx++});
      for (std::size_t base = 0; base < jobs.size(); base += maxSlots) {
        const std::size_t cnt = std::min<std::size_t>(maxSlots, jobs.size() - base);
        for (std::size_t k = 0; k < cnt; ++k) {
          const auto &j = jobs[base + k];
          std::string p = T(j.layer);
          uint64_t st = state_.address + uint64_t(j.gdnIdx) * gdnStride;
          uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
          uint64_t qkvSrc = specGdnQkv_.address + uint64_t(j.gdnIdx) * MaxVerify * C * 4;
          uint64_t convDst = R("conv") + uint64_t(k) * convLayerBytes;
          ConvBPush cv{qkvSrc, addr(p + "gdn.convolution"), ring, convDst, 0, C, c.linKeyHeads, 128,
                       keep, C, c.eps};
          gpu_.dispatch(pipe_["gdn_conv_b"], cv, C / 128);
        }
        gpu_.barrier();
        for (std::size_t k = 0; k < cnt; ++k) {
          const auto &j = jobs[base + k];
          std::string p = T(j.layer);
          uint64_t st = state_.address + uint64_t(j.gdnIdx) * gdnStride;
          uint64_t abSrc = specGdnAb_.address + uint64_t(j.gdnIdx) * MaxVerify * 2 * c.linValueHeads * 4;
          uint64_t convSrc = R("conv") + uint64_t(k) * convLayerBytes;
          RecSPush rc{convSrc, abSrc, addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"), st, st, 0,
                      addr(ck_.param_tensor(L(j.layer) + "gdn/norm")), 0,
                      c.linKeyHeads, c.linValueHeads, keep, C, 0, c.eps};
          gpu_.dispatch(pipe_["gdn_rec_s"], rc, c.linValueHeads);
        }
        gpu_.barrier();
      }
    }

    // 2. Refresh MTP KV for accepted tokens using exact main-model hidden states.
    if (mtpEnabled_ && mtpCount > 0) {
      gpu_.copy(io_, ioEmbedOff_, batch_, boff_["tmp"], uint64_t(mtpCount) * H * 4);
      uint64_t hidAddr = specHiddens_.address;
      if (mtpStart == 0u) {
        gpu_.copy(scratch_, off_["mtp_last_h"], batch_, boff_["xn"], uint64_t(H) * 4);
        if (mtpCount > 1)
          gpu_.copy(specHiddens_, 0, batch_, boff_["xn"] + uint64_t(H) * 4,
                    uint64_t(mtpCount - 1) * H * 4);
        hidAddr = R("xn");
      }
      gpu_.barrier();
      if (mtpCount == 1) {
        record_mtp_kv_single(R("tmp"), hidAddr, mtpPos0);
      } else {
        const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256;
        MtpPrepPush mp{R("tmp"), hidAddr, addr(ck_.param_tensor("mtp/embedding_norm")),
                       addr(ck_.param_tensor("mtp/hidden_norm")), R("gated"), H, 0u, c.eps};
        gpu_.dispatch(pipe_["mtp_prep"], mp, mtpCount);
        gpu_.barrier();
        verify_linear("mtp.input_projection", R("gated"), mtpCount, R("tmp"), H);
        gpu_.barrier();
        NormPush nm{R("tmp"), addr(ck_.param_tensor("mtp/layers/0/input_norm")), R("xn"), 0, H, 1, c.eps};
        gpu_.dispatch(pipe_["rmsnorm"], nm, mtpCount);
        gpu_.barrier();
        verify_linear("mtp.layers.0.attention.query", R("xn"), mtpCount, R("big"), QW);
        gpu_.barrier();
        uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kv_row_bytes();
        uint64_t kc = kv_layer_address(mtpKvLayer_), vc = kc + kvBytes;
        PrepPush pp{R("big"), addr(ck_.param_tensor("mtp/layers/0/attention/query_norm")),
                    addr(ck_.param_tensor("mtp/layers/0/attention/key_norm")), R("q"), kc, vc, 0,
                    c.heads, c.kvHeads, mtpPos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta};
        gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, mtpCount);
        gpu_.barrier();
      }
    }

    // 3. Update mtp_last_h to the last committed token's post-final_norm hidden state.
    if (mtpEnabled_) {
      gpu_.copy(specHiddens_, uint64_t(keep - 1) * H * 4, scratch_, off_["mtp_last_h"], H * 4);
    }
    gpu_.submit_wait();
  }

  pos_ += keep;
  lastLogits_ = finalLogits;
}

} // namespace eng
