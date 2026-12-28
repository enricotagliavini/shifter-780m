// Shifter "qwen35-mapped-sq" GGUF: mmap, tensor table and model map.
// See README.md for the format rules this reader enforces.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace sq {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// SHI4P: shi4-g8-planar-v1, P = clamp(16q + r): codes [N][K/2] in `core`,
// group corrections [N][K/16] in `corrections`.
// GGML: a llama.cpp GGUF quant type kept in the file's own block layout (ggmlType = ggml_type id).
enum class Codec { BF16, F32, I8, SQ4, SQ5, SQ6, SHI4P, EXL3, GGML, Resource };
int codec_bits(Codec c); // 4/5/6 for SQ, 8 for I8, 0 otherwise
std::size_t row_bytes(Codec c, uint64_t k);

struct Bytes {
  const uint8_t *data = nullptr;
  std::size_t size = 0;
};

struct Segment {
  uint64_t begin, end; // rows
  uint32_t scaleIndex;
};

// One stored weight record ("weights" in the model map).
struct Weight {
  std::string name;
  Codec codec;
  uint64_t n = 0, k = 0; // rows, columns (BF16 vectors: n = 1)
  std::string core, inputScale, outputScale, signs; // tensor names ("" if absent)
  std::string corrections;                          // SHI4P group corrections
  std::string suh, svh;                             // EXL3 input/output FP16 sign-scales
  uint32_t exl3Bits = 0;                            // EXL3 bits per weight (3, 4, 5, ...)
  uint32_t ggmlType = 0;                            // Codec::GGML: ggml_type (18 IQ3_XXS, 21 IQ3_S, 22 IQ2_S)
  uint32_t ggmlRowBytes = 0;                        // Codec::GGML: bytes per row
  std::vector<Segment> segments;
  bool rotated = false; // signs -> normalized Hadamard -> input scale
  uint32_t hadamardBlock = 0;
  // Optional decode-only copy (ENGINE_DENSE_SQ=4|5): H512-rotated SQ{4,5}-G8A1S1 rows.
  std::string dq, dqScale, dqSigns;
  uint32_t dqBits = 0;
};

// A logical parameter's row slice of one weight.
struct Slice {
  const Weight *weight;
  uint64_t row0, row1;
};

struct Config {
  std::string modelType;
  uint32_t hidden = 0, layers = 0, heads = 0, kvHeads = 0, headDim = 0, rotaryDim = 0;
  uint32_t linKeyHeads = 0, linValueHeads = 0, linKeyDim = 0, linValueDim = 0, convKernel = 0;
  uint32_t experts = 0, topK = 0, expertFf = 0, sharedFf = 0, vocab = 0, unpaddedVocab = 0;
  uint32_t swaWindow = 0, dRel = 0, relExtent = 0, attnResBlock = 0, logScaleFloor = 0;
  uint32_t loopStart = 0, loopEnd = 0, loopPasses = 0, loopGateRank = 0;
  float eps = 0, ropeTheta = 0, qkClip = 0, relClip = 0, logScaleAlpha = 0;
  float situBeta = 0, situLinearBeta = 0, routeScale = 1.0f, logitSoftcap = 0;
  std::vector<bool> fullAttention; // per layer
  std::vector<bool> isSwa;         // per layer (Inkling 2)
  // Qwen4 fields
  uint32_t hcCount = 0, hcLowrank = 0;
  uint32_t indexerHeads = 0, indexerHeadDim = 0, indexerBudget = 0, indexerPool = 0;
  std::vector<uint32_t> pleLayers;
  uint32_t pleNgramSize = 0, pleHeadsPerNgram = 0, pleHeadDim = 0, pleConvKernel = 0;
  int32_t pleEosTokenId = 0;
  std::vector<uint64_t> pleMultipliers;
  std::vector<int64_t> pleHeadOffsets;
  std::vector<int64_t> pleHeadVocabSizes;
};

// True for a llama.cpp GGUF (general.architecture set, not a Shifter model-map GGUF).
bool is_llama_gguf(const std::filesystem::path &path);

class Checkpoint {
public:
  explicit Checkpoint(const std::filesystem::path &path);
  ~Checkpoint();
  Checkpoint(const Checkpoint &) = delete;
  Checkpoint &operator=(const Checkpoint &) = delete;

  const Config &config() const { return config_; }
  bool is_exl3() const { return isExl3_; }
  bool has_mtp() const { return hasMtp_; }
  // Load (or replace) MTP weights from a standalone EXL3 safetensors file
  // (e.g. mtp4.safetensors) after construction; must run before Model init.
  void load_mtp_file(const std::filesystem::path &path);
  // Replace the routed experts of the trunk layers with the ones of a llama.cpp GGUF (first shard path;
  // -0000N-of-0000M siblings are opened too). EXL3 checkpoints only; must run before Model init.
  void load_gguf_experts(const std::filesystem::path &path);
  // Whole model from a llama.cpp GGUF (qwen4exp), no EXL3 directory.
  void load_llama_gguf(const std::filesystem::path &first);
  bool gguf_only() const { return ggufOnly_; }
  const std::vector<uint32_t> &mtp_proposal() const { return mtpProposal_; }
  Bytes tensor(const std::string &name) const; // by model-map storage name
  bool has_tensor(const std::string &name) const {
    return storage_.count(name) != 0 || direct_.count(name) != 0 || scatter_.count(name) != 0;
  }
  uint64_t tensor_size(const std::string &name) const;
  const std::vector<Bytes> *scatter(const std::string &name) const;
  // Locate a pointer inside an mmapped EXL3 shard: returns the shard fd and
  // file offset so callers can pread() the bytes instead of faulting them in
  // through the mmap (minor-fault page-in is ~2.4x slower than pread here).
  bool shard_locate(const void *ptr, int &fd, std::size_t &fileOff) const;
  bool embed_exl3(uint32_t token, float *dst) const;
  void release_exl3_page_cache() const;
  // Free host copies of CPU-decoded tensors already uploaded to the GPU (keeps `keep`).
  void release_owned(const std::vector<std::string> &names, const void *keep);
  // MTP draft shortlist rows (unrotated SQ4) of an EXL3 or GGML output head.
  void decode_head_shortlist(const std::vector<uint32_t> &ids, std::vector<uint8_t> &outSq4,
                             std::vector<uint16_t> &outScaleBf16) const;
  void decode_exl3_head_shortlist(const std::vector<uint32_t> &ids, std::vector<uint8_t> &outSq4,
                                  std::vector<uint16_t> &outScaleBf16) const;
  const Weight &weight(const std::string &name) const;
  // Logical parameter ("text/layers/0/gdn/query") -> slices.
  std::vector<Slice> slices(const std::string &param) const;
  // Name of the tensor behind a whole-tensor parameter (norms, vectors).
  const std::string &param_tensor(const std::string &param) const;
  std::vector<float> bf16_vector(const std::string &tensor) const;
  std::vector<float> f32_vector(const std::string &tensor) const;
  std::string resource(const std::string &name) const;
  std::size_t file_size() const { return size_; }

private:
  void parse_header();
  void parse_map(const std::string &json);
  void load_exl3_dir(const std::filesystem::path &dir);
  void load_mtp_into(const void *stStore); // sq::StStore (defined in exl3_loader.cpp)

  struct MappedFile {
    int fd = -1;
    const uint8_t *base = nullptr;
    std::size_t size = 0;
  };
  bool isExl3_ = false;
  std::vector<MappedFile> shards_;
  std::map<std::string, Bytes> direct_;
  std::map<std::string, std::vector<Bytes>> scatter_;
  std::vector<std::vector<uint8_t>> owned_;
  // EXL3 on-the-fly token embedding table (mmap'd, zero extra RAM)
  const uint16_t *exl3EmbedTrellis_ = nullptr;
  const uint16_t *exl3EmbedBf16_ = nullptr;
  uint32_t exl3EmbedRowWords_ = 0;
  uint32_t exl3EmbedGroups_ = 0;
  uint32_t exl3EmbedK_ = 0;
  std::vector<float> exl3EmbedSigns_;
  // GGUF token embedding (ENGINE_GGUF_ALL): rows dequantized on the fly from the mapped file.
  void gguf_config(uint32_t vocab);
  bool ggufOnly_ = false;
  std::map<std::string, std::vector<double>> ggufKv_;
  std::map<std::string, std::string> ggufKvStr_;
  const uint8_t *ggufEmbed_ = nullptr;
  uint32_t ggufEmbedType_ = 0;

  const uint8_t *base_ = nullptr;
  std::size_t size_ = 0;
  int fd_ = -1;
  std::size_t dataStart_ = 0;
  std::string mapJson_;
  std::map<std::string, uint64_t> table_;               // GGUF name -> offset
  std::map<std::string, std::pair<uint64_t, uint64_t>> storage_; // map name -> (abs offset, bytes)
  std::map<std::string, Weight> weights_;
  struct Part {
    std::string tensor;
    uint64_t e0, e1;
  };
  std::map<std::string, std::vector<Part>> params_;
  std::map<std::string, std::string> paramTensor_;
  Config config_;
  bool hasMtp_ = false;
  std::vector<uint32_t> mtpProposal_;
};

} // namespace sq
