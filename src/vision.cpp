#include "vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace eng {

namespace {

float f16_to_f32(uint16_t h) noexcept {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) out = sign;
    else {
      float f = std::ldexp(float(mant), -24);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

float bf16_to_f32(uint16_t b) noexcept {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_f16(float f) noexcept {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    int shift = 14 - exp;
    uint32_t half = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) ++half;
    return uint16_t(sign | half);
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  uint32_t roundBit = (mant >> 12) & 1u;
  uint32_t rest = mant & 0xFFFu;
  uint32_t h = sign | (uint32_t(exp) << 10) | (mant >> 13);
  if (roundBit && (rest != 0 || (h & 1u))) ++h;
  return uint16_t(h);
}

struct GgufTensor {
  std::string name;
  std::vector<uint64_t> ne;
  uint32_t type = 0; // 0=F32, 1=F16, 30=BF16
  uint64_t offset = 0;

  uint64_t numel() const {
    uint64_t n = 1;
    for (auto d : ne) n *= d;
    return n;
  }
};

struct MappedFile {
  int fd = -1;
  size_t size = 0;
  const uint8_t *base = nullptr;

  explicit MappedFile(const std::filesystem::path &p) {
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open mmproj: " + p.string());
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      throw std::runtime_error("fstat failed: " + p.string());
    }
    size = size_t(st.st_size);
    void *m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("mmap failed: " + p.string());
    }
    base = static_cast<const uint8_t *>(m);
  }
  ~MappedFile() {
    if (base) ::munmap(const_cast<uint8_t *>(base), size);
    if (fd >= 0) ::close(fd);
  }
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;
};

struct VitGemmPush {
  uint64_t w, x, y, bias, residual;
  uint32_t K, rows, T, geluD;
};

struct VitLnPush {
  uint64_t x, w, b, y;
  uint32_t D;
  float eps;
};

struct VitQkvRopePush {
  uint64_t qkv, posXY, q, k, v;
  uint32_t nHeads, dHead, D;
  float theta;
};

struct VitAttnPush {
  uint64_t q, k, v, o;
  uint32_t T, nHeads, dHead;
  float scale;
};

struct VitGeluPush {
  uint64_t buf;
  uint32_t D, padD, T;
};

} // namespace

VisionModel::VisionModel(vk::Gpu &gpu, const std::filesystem::path &mmprojPath,
                         const std::filesystem::path &spvDir, bool verbose)
    : gpu_(gpu), verbose_(verbose) {
  auto mk = [&](const char *name, uint32_t pushBytes, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spvDir / (std::string(name) + ".spv"), pushBytes, std::move(spec));
  };
  const bool hasCoop = gpu_.info().cooperativeMatrix;
  pipe_["gemm"] = mk(hasCoop ? "vit_gemm_f16" : "vit_gemm_f16_rdna2", sizeof(VitGemmPush));
  if (hasCoop)
    pipe_["gemm_gelu"] = mk("vit_gemm_f16", sizeof(VitGemmPush), {1u});
  pipe_["ln"] = mk("vit_layernorm", sizeof(VitLnPush));
  pipe_["qkv_rope"] = mk("vit_qkv_rope", sizeof(VitQkvRopePush));
  pipe_["attn"] = mk(hasCoop ? "vit_attn" : "vit_attn_rdna2", sizeof(VitAttnPush));
  pipe_["gelu"] = mk("vit_gelu_tanh", sizeof(VitGeluPush));

  load_mmproj(mmprojPath);
  if (const char *e = std::getenv("ENGINE_VIT_LAYERS_PER_SUBMIT")) {
    char *end = nullptr;
    const unsigned long v = std::strtoul(e, &end, 10);
    if (end != e && *end == '\0' && v <= 0xFFFFFFFFul)
      layersPerSubmit_ = uint32_t(v);
  }
  if (verbose_) {
    std::fprintf(stderr, "vision: loaded %s (%uL hidden=%u heads=%u merge=%u out=%u, %.1f MB VRAM)\n",
                 mmprojPath.filename().c_str(), layers_, hidden_, heads_, spatialMerge_,
                 outHidden_, arena_.size / 1e6);
  }
}

VisionModel::~VisionModel() {
  gpu_.free(scratch_);
  gpu_.free(arena_);
}

void VisionModel::load_mmproj(const std::filesystem::path &path) {
  MappedFile mf(path);
  const uint8_t *p = mf.base;
  const uint8_t *end = mf.base + mf.size;

  auto rd_u32 = [&]() {
    if (p + 4 > end) throw std::runtime_error("truncated mmproj GGUF");
    uint32_t v;
    std::memcpy(&v, p, 4);
    p += 4;
    return v;
  };
  auto rd_i32 = [&]() {
    int32_t v;
    uint32_t u = rd_u32();
    std::memcpy(&v, &u, 4);
    return v;
  };
  auto rd_f32 = [&]() {
    float v;
    uint32_t u = rd_u32();
    std::memcpy(&v, &u, 4);
    return v;
  };
  auto rd_u64 = [&]() {
    if (p + 8 > end) throw std::runtime_error("truncated mmproj GGUF");
    uint64_t v;
    std::memcpy(&v, p, 8);
    p += 8;
    return v;
  };
  auto rd_str = [&]() {
    uint64_t n = rd_u64();
    if (p + n > end) throw std::runtime_error("truncated mmproj string");
    std::string s(reinterpret_cast<const char *>(p), n);
    p += n;
    return s;
  };
  auto skip = [&](auto &self, uint32_t t) -> void {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) (void)rd_str();
    else if (t == 9) {
      uint32_t sub = rd_u32();
      uint64_t n = rd_u64();
      for (uint64_t i = 0; i < n; ++i) self(self, sub);
    } else if (t < 13) {
      if (p + sz[t] > end) throw std::runtime_error("truncated mmproj kv");
      p += sz[t];
    } else {
      throw std::runtime_error("unsupported mmproj GGUF kv type");
    }
  };

  if (p + 4 > end || std::memcmp(p, "GGUF", 4) != 0)
    throw std::runtime_error("mmproj is not GGUF: " + path.string());
  p += 4;
  if (rd_u32() != 3) throw std::runtime_error("mmproj GGUF v3 required");
  uint64_t nt = rd_u64(), nkv = rd_u64();

  uint64_t alignment = 32;
  std::string projType;
  for (uint64_t i = 0; i < nkv; ++i) {
    std::string k = rd_str();
    uint32_t vt = rd_u32();
    if (k == "general.alignment" && vt == 4) alignment = rd_u32();
    else if (k == "clip.projector_type" && vt == 8) projType = rd_str();
    else if (k == "clip.vision.block_count" && vt == 4) layers_ = rd_u32();
    else if (k == "clip.vision.embedding_length" && vt == 4) hidden_ = rd_u32();
    else if (k == "clip.vision.attention.head_count" && vt == 4) heads_ = rd_u32();
    else if (k == "clip.vision.feed_forward_length" && vt == 4) ff_ = rd_u32();
    else if (k == "clip.vision.patch_size" && vt == 4) patchSize_ = rd_u32();
    else if (k == "clip.vision.spatial_merge_size" && vt == 4) spatialMerge_ = rd_u32();
    else if (k == "clip.vision.projection_dim" && vt == 4) outHidden_ = rd_u32();
    else if (k == "clip.vision.attention.layer_norm_epsilon" && vt == 6) eps_ = rd_f32();
    else if (k == "clip.vision.image_mean" && vt == 9) {
      uint32_t sub = rd_u32();
      uint64_t n = rd_u64();
      for (uint64_t j = 0; j < n; ++j) {
        float v = (sub == 6) ? rd_f32() : float(rd_i32());
        if (j < 3) mean_[j] = v;
      }
    } else if (k == "clip.vision.image_std" && vt == 9) {
      uint32_t sub = rd_u32();
      uint64_t n = rd_u64();
      for (uint64_t j = 0; j < n; ++j) {
        float v = (sub == 6) ? rd_f32() : float(rd_i32());
        if (j < 3) std_[j] = v;
      }
    } else {
      skip(skip, vt);
    }
  }
  if (!projType.empty() && projType != "qwen3vl_merger")
    throw std::runtime_error("unsupported mmproj clip.projector_type: " + projType);
  headDim_ = hidden_ / heads_;
  ffPad_ = ((ff_ + 31u) / 32u) * 32u;

  std::unordered_map<std::string, GgufTensor> tmap;
  for (uint64_t i = 0; i < nt; ++i) {
    GgufTensor t;
    t.name = rd_str();
    uint32_t nd = rd_u32();
    t.ne.resize(nd);
    for (uint32_t d = 0; d < nd; ++d) t.ne[d] = rd_u64();
    t.type = rd_u32();
    t.offset = rd_u64();
    tmap[t.name] = std::move(t);
  }
  uint64_t dataStart = ((uint64_t(p - mf.base) + alignment - 1u) / alignment) * alignment;

  auto to_f32 = [&](const GgufTensor &t, std::vector<float> &out) {
    const uint64_t n = t.numel();
    out.resize(n);
    const uint8_t *src = mf.base + dataStart + t.offset;
    if (t.type == 0u) {
      std::memcpy(out.data(), src, n * 4u);
    } else if (t.type == 1u) {
      const auto *h = reinterpret_cast<const uint16_t *>(src);
      for (uint64_t i = 0; i < n; ++i) out[i] = f16_to_f32(h[i]);
    } else if (t.type == 30u) {
      const auto *b = reinterpret_cast<const uint16_t *>(src);
      for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(b[i]);
    } else {
      throw std::runtime_error("unsupported mmproj tensor type " + std::to_string(t.type) +
                               " for " + t.name);
    }
  };

  auto to_f16 = [&](const GgufTensor &t, uint32_t rows, uint32_t cols, uint32_t padRows,
                    uint32_t padCols, std::vector<uint16_t> &out) {
    out.assign(size_t(padRows) * padCols, 0u);
    const uint8_t *src = mf.base + dataStart + t.offset;
    for (uint32_t r = 0; r < rows; ++r) {
      uint16_t *dstRow = out.data() + size_t(r) * padCols;
      if (t.type == 1u) {
        std::memcpy(dstRow, src + size_t(r) * cols * 2u, size_t(cols) * 2u);
      } else if (t.type == 30u) {
        const auto *b = reinterpret_cast<const uint16_t *>(src) + size_t(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) dstRow[c] = f32_to_f16(bf16_to_f32(b[c]));
      } else if (t.type == 0u) {
        const auto *f = reinterpret_cast<const float *>(src) + size_t(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) dstRow[c] = f32_to_f16(f[c]);
      } else {
        throw std::runtime_error("unsupported mmproj weight type for " + t.name);
      }
    }
  };

  auto need = [&](const std::string &name) -> const GgufTensor & {
    auto it = tmap.find(name);
    if (it == tmap.end()) throw std::runtime_error("missing mmproj tensor: " + name);
    return it->second;
  };

  // Load learned 2D position embeddings [posGridSide_^2, hidden_] to CPU for exact resize.
  {
    const auto &tp = need("v.position_embd.weight");
    uint64_t nPos = tp.ne.size() >= 2 ? tp.ne[1] : 0;
    posGridSide_ = uint32_t(std::lround(std::sqrt(double(nPos))));
    if (posGridSide_ * posGridSide_ != nPos || tp.ne[0] != hidden_)
      throw std::runtime_error("unexpected v.position_embd.weight shape");
    to_f32(tp, posEmbCpu_);
  }

  // Stage all GPU tensors in host vector before allocating one tight GPU arena.
  struct Staged {
    std::string name;
    uint32_t rows, cols;
    std::vector<uint8_t> bytes;
  };
  std::vector<Staged> items;
  auto add_f32 = [&](const std::string &name, const GgufTensor &t, uint32_t padLen = 0) {
    std::vector<float> f;
    to_f32(t, f);
    if (padLen > f.size()) f.resize(padLen, 0.0f);
    Staged s{name, uint32_t(f.size()), 1u, std::vector<uint8_t>(f.size() * 4u)};
    std::memcpy(s.bytes.data(), f.data(), s.bytes.size());
    items.push_back(std::move(s));
  };
  auto add_f16 = [&](const std::string &name, const GgufTensor &t, uint32_t padRows = 0,
                     uint32_t padCols = 0) {
    uint32_t cols = uint32_t(t.ne[0]);
    uint32_t rows = uint32_t(t.numel() / cols);
    uint32_t pr = padRows ? padRows : rows;
    uint32_t pc = padCols ? padCols : cols;
    std::vector<uint16_t> h;
    to_f16(t, rows, cols, pr, pc, h);
    Staged s{name, pr, pc, std::vector<uint8_t>(h.size() * 2u)};
    std::memcpy(s.bytes.data(), h.data(), s.bytes.size());
    items.push_back(std::move(s));
  };

  // Sum Conv3D(kt=2) dual patch weights (patch_embd.weight + patch_embd.weight.1) for still images.
  {
    const auto &tw0 = need("v.patch_embd.weight");
    const auto &tw1 = need("v.patch_embd.weight.1");
    std::vector<float> f0, f1;
    to_f32(tw0, f0);
    to_f32(tw1, f1);
    if (f0.size() != f1.size()) throw std::runtime_error("patch_embd weight pair size mismatch");
    uint32_t cols = 3u * patchSize_ * patchSize_;
    if (f0.size() != size_t(hidden_) * cols)
      throw std::runtime_error("unexpected patch_embd weight shape");
    std::vector<uint16_t> h(f0.size());
    for (size_t i = 0; i < f0.size(); ++i) h[i] = f32_to_f16(f0[i] + f1[i]);
    Staged s{"v.patch_embd.weight", hidden_, cols, std::vector<uint8_t>(h.size() * 2u)};
    std::memcpy(s.bytes.data(), h.data(), s.bytes.size());
    items.push_back(std::move(s));
    add_f32("v.patch_embd.bias", need("v.patch_embd.bias"));
  }

  for (uint32_t il = 0; il < layers_; ++il) {
    std::string pfx = "v.blk." + std::to_string(il) + ".";
    add_f32(pfx + "ln1.weight", need(pfx + "ln1.weight"));
    add_f32(pfx + "ln1.bias", need(pfx + "ln1.bias"));
    add_f16(pfx + "attn_qkv.weight", need(pfx + "attn_qkv.weight"));
    add_f32(pfx + "attn_qkv.bias", need(pfx + "attn_qkv.bias"));
    add_f16(pfx + "attn_out.weight", need(pfx + "attn_out.weight"));
    add_f32(pfx + "attn_out.bias", need(pfx + "attn_out.bias"));
    add_f32(pfx + "ln2.weight", need(pfx + "ln2.weight"));
    add_f32(pfx + "ln2.bias", need(pfx + "ln2.bias"));
    add_f16(pfx + "ffn_up.weight", need(pfx + "ffn_up.weight"), ffPad_, hidden_);
    add_f32(pfx + "ffn_up.bias", need(pfx + "ffn_up.bias"), ffPad_);
    add_f16(pfx + "ffn_down.weight", need(pfx + "ffn_down.weight"), hidden_, ffPad_);
    add_f32(pfx + "ffn_down.bias", need(pfx + "ffn_down.bias"));
  }

  add_f32("v.post_ln.weight", need("v.post_ln.weight"));
  add_f32("v.post_ln.bias", need("v.post_ln.bias"));
  add_f16("mm.0.weight", need("mm.0.weight"));
  add_f32("mm.0.bias", need("mm.0.bias"));
  add_f16("mm.2.weight", need("mm.2.weight"));
  add_f32("mm.2.bias", need("mm.2.bias"));

  uint64_t totalBytes = 0;
  for (const auto &s : items) totalBytes += (s.bytes.size() + 255ull) & ~255ull;
  arena_ = gpu_.alloc(totalBytes, "vision weights");

  uint64_t off = 0;
  for (const auto &s : items) {
    gpu_.upload(arena_, off, s.bytes.data(), s.bytes.size());
    w_[s.name] = {arena_.address + off, s.rows, s.cols};
    off += (s.bytes.size() + 255ull) & ~255ull;
  }
}

void VisionModel::ensure_scratch(uint32_t nPatches) {
  if (scratchPatches_ >= nPatches) return;
  gpu_.free(scratch_);
  soff_.clear();
  uint32_t P = std::max(nPatches, 64u);
  uint32_t mergeSq = spatialMerge_ * spatialMerge_;
  uint32_t U = (P + mergeSq - 1u) / mergeSq;
  uint32_t patchDim = 3u * patchSize_ * patchSize_;
  uint64_t at = 0;
  auto reg = [&](const char *name, uint64_t bytes) {
    soff_[name] = at;
    at += (bytes + 255ull) & ~255ull;
  };
  reg("patches", uint64_t(P) * patchDim * 4u);
  reg("pos_emb", uint64_t(P) * hidden_ * 4u);
  reg("pos_xy", uint64_t(P) * 8u);
  reg("x", uint64_t(P) * hidden_ * 4u);
  reg("cur", uint64_t(P) * hidden_ * 4u);
  reg("qkv", uint64_t(P) * 3u * hidden_ * 4u);
  reg("q", uint64_t(P) * hidden_ * 2u);
  reg("k", uint64_t(P) * hidden_ * 2u);
  reg("v", uint64_t(P) * hidden_ * 2u);
  reg("attn_o", uint64_t(P) * hidden_ * 4u);
  reg("ffn", uint64_t(P) * ffPad_ * 4u);
  reg("mm_hid", uint64_t(U) * (hidden_ * mergeSq) * 4u);
  reg("mm_out", uint64_t(U) * outHidden_ * 4u);

  scratch_ = gpu_.alloc(at, "vision scratch");
  scratchPatches_ = P;
}

void VisionModel::fill_mrope_coords(uint32_t basePos, uint32_t nx, uint32_t ny,
                                    std::vector<uint32_t> &outTHW) {
  const uint32_t n = nx * ny;
  outTHW.resize(n * 3u);
  for (uint32_t i = 0; i < n; ++i) {
    outTHW[i * 3u + 0u] = basePos;
    outTHW[i * 3u + 1u] = basePos + (i / nx);
    outTHW[i * 3u + 2u] = basePos + (i % nx);
  }
}

void VisionModel::encode_rgb_u8(const uint8_t *rgb, uint32_t width, uint32_t height,
                                std::vector<float> &outEmbeddings) {
  const uint32_t factor = patchSize_ * spatialMerge_;
  if (!rgb || width == 0 || height == 0 || (width % factor) != 0 || (height % factor) != 0)
    throw std::runtime_error("vision image dims must be nonzero multiples of 32");

  const uint32_t Wp = width / patchSize_;
  const uint32_t Hp = height / patchSize_;
  const uint32_t nPatches = Wp * Hp;
  const uint32_t nUnits = nPatches / (spatialMerge_ * spatialMerge_);
  const uint32_t patchDim = 3u * patchSize_ * patchSize_;

  // Progress lines let a ring-timeout crash be attributed to image encoding.
  const auto t0 = std::chrono::steady_clock::now();
  const std::string lps = layersPerSubmit_ ? std::to_string(layersPerSubmit_) : "all";
  std::fprintf(stderr, "vision: encoding %ux%u (%u patches, %u tokens, layers/submit=%s)\n", width,
               height, nPatches, nUnits, lps.c_str());

  ensure_scratch(nPatches);

  // 1. Pack normalized image patches & bilinear-interpolated 2D pos embeddings in 2x2 merge order.
  std::vector<float> patches(size_t(nPatches) * patchDim);
  std::vector<float> posEmb(size_t(nPatches) * hidden_);
  std::vector<uint32_t> posXY(size_t(nPatches) * 2u);

  float invStd[3];
  for (int c = 0; c < 3; ++c) invStd[c] = 1.0f / (255.0f * std_[c]);

  const uint32_t nTy = Hp / spatialMerge_, nTx = Wp / spatialMerge_;
  const uint32_t S = posGridSide_;
  size_t pIdx = 0;
  for (uint32_t ty = 0; ty < nTy; ++ty) {
    for (uint32_t tx = 0; tx < nTx; ++tx) {
      for (uint32_t dy = 0; dy < spatialMerge_; ++dy) {
        for (uint32_t dx = 0; dx < spatialMerge_; ++dx) {
          const uint32_t py = ty * spatialMerge_ + dy;
          const uint32_t px = tx * spatialMerge_ + dx;
          posXY[pIdx * 2u + 0u] = px;
          posXY[pIdx * 2u + 1u] = py;

          float *dstP = patches.data() + pIdx * patchDim;
          const uint32_t yBase = py * patchSize_;
          const uint32_t xBase = px * patchSize_;
          for (uint32_t c = 0; c < 3u; ++c) {
            const float m = mean_[c], is = invStd[c];
            float *dstC = dstP + c * patchSize_ * patchSize_;
            for (uint32_t iy = 0; iy < patchSize_; ++iy) {
              const uint8_t *row = rgb + (size_t(yBase + iy) * width + xBase) * 3u;
              for (uint32_t ix = 0; ix < patchSize_; ++ix) {
                dstC[iy * patchSize_ + ix] = (float(row[ix * 3u + c]) * invStd[c]) - m / std_[c];
                (void)is;
              }
            }
          }

          // Bilinear align_corners=true interpolation of [S, S, hidden_] position embedding.
          const double fy = (Hp > 1u) ? (double(py) * (S - 1u) / double(Hp - 1u)) : 0.0;
          const double fx = (Wp > 1u) ? (double(px) * (S - 1u) / double(Wp - 1u)) : 0.0;
          const uint32_t y0 = std::min(uint32_t(std::floor(fy)), S - 1u);
          const uint32_t x0 = std::min(uint32_t(std::floor(fx)), S - 1u);
          const uint32_t y1 = std::min(y0 + 1u, S - 1u);
          const uint32_t x1 = std::min(x0 + 1u, S - 1u);
          const float wy1 = float(fy - y0), wy0 = 1.0f - wy1;
          const float wx1 = float(fx - x0), wx0 = 1.0f - wx1;
          const float *e00 = posEmbCpu_.data() + (size_t(y0) * S + x0) * hidden_;
          const float *e01 = posEmbCpu_.data() + (size_t(y0) * S + x1) * hidden_;
          const float *e10 = posEmbCpu_.data() + (size_t(y1) * S + x0) * hidden_;
          const float *e11 = posEmbCpu_.data() + (size_t(y1) * S + x1) * hidden_;
          float *dstE = posEmb.data() + pIdx * hidden_;
          const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
          for (uint32_t d = 0; d < hidden_; ++d)
            dstE[d] = w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];

          ++pIdx;
        }
      }
    }
  }

  gpu_.upload(scratch_, soff_["patches"], patches.data(), patches.size() * 4u);
  gpu_.upload(scratch_, soff_["pos_emb"], posEmb.data(), posEmb.size() * 4u);
  gpu_.upload(scratch_, soff_["pos_xy"], posXY.data(), posXY.size() * 4u);

  const uint64_t SA = scratch_.address;
  auto R = [&](const char *name) { return SA + soff_[name]; };
  const bool hasCoop = gpu_.info().cooperativeMatrix;
  const uint32_t gemmTm = hasCoop ? 128u : 64u;
  auto gemm = [&](const std::string &wname, uint64_t x, uint64_t y, uint32_t T,
                  const std::string &bname, uint64_t residual, bool fuseGelu = false, uint32_t geluD = 0u) {
    const Weight &wt = w_.at(wname);
    uint64_t bAddr = bname.empty() ? 0ull : w_.at(bname).addr;
    VitGemmPush p{wt.addr, x, y, bAddr, residual, wt.cols, wt.rows, T, geluD};
    gpu_.dispatch(pipe_[fuseGelu ? "gemm_gelu" : "gemm"], p, (wt.rows + 127u) / 128u, (T + gemmTm - 1u) / gemmTm);
  };

  gpu_.begin();

  // Patch Conv3D(still) + patch bias + 2D learned position embedding -> x [nPatches, hidden_]
  gemm("v.patch_embd.weight", R("patches"), R("x"), nPatches, "v.patch_embd.bias", R("pos_emb"));
  gpu_.barrier();

  const float attnScale = 1.0f / std::sqrt(float(headDim_));
  for (uint32_t il = 0; il < layers_; ++il) {
    std::string pfx = "v.blk." + std::to_string(il) + ".";

    VitLnPush ln1{R("x"), w_.at(pfx + "ln1.weight").addr, w_.at(pfx + "ln1.bias").addr,
                  R("cur"), hidden_, eps_};
    gpu_.dispatch(pipe_["ln"], ln1, nPatches);
    gpu_.barrier();

    gemm(pfx + "attn_qkv.weight", R("cur"), R("qkv"), nPatches, pfx + "attn_qkv.bias", 0ull);
    gpu_.barrier();

    VitQkvRopePush qr{R("qkv"), R("pos_xy"), R("q"), R("k"), R("v"),
                      heads_, headDim_, hidden_, ropeTheta_};
    gpu_.dispatch(pipe_["qkv_rope"], qr, heads_, nPatches);
    gpu_.barrier();

    VitAttnPush at{R("q"), R("k"), R("v"), R("attn_o"), nPatches, heads_, headDim_, attnScale};
    gpu_.dispatch(pipe_["attn"], at, (nPatches + 63u) / 64u, heads_);
    gpu_.barrier();
    if (!hasCoop && nPatches >= 8192u) {
      // Keep large bidirectional attention in its own submission, below the
      // amdgpu 2 s ring-timeout envelope on RDNA2.
      gpu_.submit_wait();
      gpu_.begin();
    }

    gemm(pfx + "attn_out.weight", R("attn_o"), R("x"), nPatches, pfx + "attn_out.bias", R("x"));
    gpu_.barrier();

    VitLnPush ln2{R("x"), w_.at(pfx + "ln2.weight").addr, w_.at(pfx + "ln2.bias").addr,
                  R("cur"), hidden_, eps_};
    gpu_.dispatch(pipe_["ln"], ln2, nPatches);
    gpu_.barrier();

    if (hasCoop) {
      gemm(pfx + "ffn_up.weight", R("cur"), R("ffn"), nPatches, pfx + "ffn_up.bias", 0ull, true, ff_);
      gpu_.barrier();
    } else {
      gemm(pfx + "ffn_up.weight", R("cur"), R("ffn"), nPatches, pfx + "ffn_up.bias", 0ull);
      gpu_.barrier();
      VitGeluPush gl{R("ffn"), ff_, ffPad_, nPatches};
      gpu_.dispatch(pipe_["gelu"], gl, (ffPad_ + 255u) / 256u, nPatches);
      gpu_.barrier();
    }

    gemm(pfx + "ffn_down.weight", R("ffn"), R("x"), nPatches, pfx + "ffn_down.bias", R("x"));
    gpu_.barrier();
    // Optional per-chunk submits keep one ViT job short enough for the amdgpu watchdog
    // (always bound RDNA2 to at most 1 layer per submission).
    if ((!hasCoop || (layersPerSubmit_ && (il + 1) % layersPerSubmit_ == 0)) && il + 1 < layers_) {
      gpu_.submit_wait();
      gpu_.begin();
    }
  }

  // Post-LN per patch -> x holds [nUnits, 4 * hidden_] already contiguous in 2x2 merge order.
  VitLnPush postLn{R("x"), w_.at("v.post_ln.weight").addr, w_.at("v.post_ln.bias").addr,
                   R("x"), hidden_, eps_};
  gpu_.dispatch(pipe_["ln"], postLn, nPatches);
  gpu_.barrier();

  const uint32_t mergeDim = hidden_ * spatialMerge_ * spatialMerge_;
  gemm("mm.0.weight", R("x"), R("mm_hid"), nUnits, "mm.0.bias", 0ull);
  gpu_.barrier();

  VitGeluPush mmAct{R("mm_hid"), mergeDim, mergeDim, nUnits};
  gpu_.dispatch(pipe_["gelu"], mmAct, (mergeDim + 255u) / 256u, nUnits);
  gpu_.barrier();

  gemm("mm.2.weight", R("mm_hid"), R("mm_out"), nUnits, "mm.2.bias", 0ull);
  gpu_.host_barrier();
  gpu_.submit_wait();
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "vision: encoded in %.0f ms\n", ms);

  outEmbeddings.resize(size_t(nUnits) * outHidden_);
  gpu_.download(scratch_, soff_["mm_out"], outEmbeddings.data(), outEmbeddings.size() * 4u);
}

} // namespace eng
