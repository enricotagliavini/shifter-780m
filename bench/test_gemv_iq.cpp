// gemv_iq.comp against llama.cpp's reference dequantization (src/ggml_ref.hpp, every type the GGUF expert
// kernels decode), on real expert tensors of a GGUF file, plus decode-shaped timing (8 experts of one projection).
//   build/test_gemv_iq MODEL-00001-of-0000N.gguf [tensor ...]
#include "../src/vk.hpp"
#include "../src/ggml_ref.hpp"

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
struct T { uint32_t type = 0; std::vector<uint64_t> dims; const uint8_t *data = nullptr; };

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
  for (size_t fi = 0; fi < files.size(); ++fi) {
    const std::string &fn = files[fi];
    // The first file must open; a missing sibling shard only means its tensors are not tested.
    int fd = open(fn.c_str(), O_RDONLY);
    struct stat sb{};
    const void *map = MAP_FAILED;
    if (fd >= 0 && fstat(fd, &sb) == 0 && sb.st_size >= 24)
      map = mmap(nullptr, size_t(sb.st_size), PROT_READ, MAP_SHARED, fd, 0);
    if (fd >= 0) close(fd);
    if (map == MAP_FAILED || std::memcmp(map, "GGUF", 4) != 0) {
      if (fi == 0) { std::fprintf(stderr, "%s: cannot open or not a GGUF file\n", fn.c_str()); std::exit(2); }
      std::fprintf(stderr, "warning: %s not found or not a GGUF file, its tensors are skipped\n", fn.c_str());
      continue;
    }
    const uint8_t *base = (const uint8_t *)map;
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

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_gemv_iq MODEL.gguf [tensor ...]\n"
                         "  3-D expert tensors of any type the GGUF expert kernels decode (default: a few expert tensors)\n");
    return 2;
  }
  auto ts = read_gguf(argv[1]);
  std::vector<std::string> names;
  for (int i = 2; i < argc; ++i) names.push_back(argv[i]);
  if (names.empty()) names = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.35.ffn_gate_exps.weight",
                              "blk.30.ffn_down_exps.weight"};
  vk::Gpu gpu;
  std::vector<vk::Pipeline> pipes;
  std::map<std::string, size_t> pidx;
  const uint32_t REP = std::getenv("IQ_REP") ? uint32_t(std::atoi(std::getenv("IQ_REP"))) : 1u;
  pipes.reserve(64);
  auto pipe = [&](uint32_t t, uint32_t lanes) -> const vk::Pipeline & { // kernels are specialized on the ggml type id
    const std::string key = std::to_string(t) + "_" + std::to_string(lanes);
    auto f = pidx.find(key);
    if (f != pidx.end()) return pipes[f->second];
    pidx[key] = pipes.size();
    pipes.push_back(gpu.pipeline(std::getenv("IQ_SPV") ? std::getenv("IQ_SPV") : "build/spv/gemv_iq.spv", sizeof(GemvIqPush), {lanes, t, REP}));
    return pipes.back();
  };
  int fails = 0, skipped = 0;
  std::mt19937 rng(7);
  for (auto &nm : names) {
    auto it = ts.find(nm);
    if (it == ts.end()) { std::printf("%s: missing\n", nm.c_str()); ++fails; continue; }
    const T &t = it->second;
    const ggml_ref::Info in = ggml_ref::info(t.type);
    if (!in.gpu || t.dims.size() < 3 || t.dims[0] % in.qk) {
      std::printf("%-30s type %2u (%s): skipped (not a 3-D expert tensor of a GPU-decoded type)\n", nm.c_str(), t.type, in.name);
      ++skipped;
      continue;
    }
    const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]), E = uint32_t(t.dims[2]);
    const uint32_t rb = uint32_t(ggml_ref::row_bytes(t.type, K));
    const uint64_t bytes = uint64_t(rb) * N * E;
    vk::Buffer W = gpu.alloc(bytes, "w");
    gpu.upload(W, 0, t.data, bytes);
    // Q8B record: FP32 scale per 32 values in the header, INT8 codes at 512.
    const uint32_t REC = 512 + K;
    std::vector<uint8_t> rec(REC, 0);
    std::uniform_int_distribution<int> cd(-127, 127);
    std::uniform_real_distribution<float> sd(0.001f, 0.05f);
    std::vector<int8_t> codes(K);
    std::vector<float> bs(K / 32);
    for (auto &c : codes) c = int8_t(cd(rng));
    for (auto &v : bs) v = sd(rng);
    std::memcpy(rec.data(), bs.data(), bs.size() * 4);
    std::memcpy(rec.data() + 512, codes.data(), K);
    // IQ_SLOTS (default 8) experts per dispatch: more slots = more bytes per dispatch (launch/tail cost check).
    const uint32_t NS = std::getenv("IQ_SLOTS") ? uint32_t(std::atoi(std::getenv("IQ_SLOTS"))) : 8u;
    std::vector<uint32_t> sel(NS);
    const uint32_t sel8[8] = {0, 3, 17, 64, 100, 128, 200, E - 1};
    for (uint32_t i = 0; i < NS; ++i) sel[i] = NS == 8 ? sel8[i] : (i * 37u) % E;
    vk::Buffer A = gpu.alloc(REC, "a8"), S = gpu.alloc(4 * NS, "sel"), O = gpu.alloc(uint64_t(NS) * N * 4, "out");
    gpu.upload(A, 0, rec.data(), REC);
    gpu.upload(S, 0, sel.data(), 4 * NS);
    const uint32_t lanes = std::getenv("IQ_LANES") ? uint32_t(std::atoi(std::getenv("IQ_LANES"))) : K == 512 ? 16 : 32, perWg = 4 * (32 / lanes) * REP;
    const vk::Pipeline &pp = pipe(t.type, lanes);
    GemvIqPush p{W.address, A.address, O.address, S.address, K, N, rb, 0, N, 0};
    auto run = [&](int reps) {
      gpu.begin(); gpu.write_ts(0);
      for (int r = 0; r < reps; ++r) { gpu.dispatch(pp, p, N / perWg, NS); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      return gpu.read_ts(2)[1] / 1e3 / reps;
    };
    run(1);
    std::vector<float> got(size_t(NS) * N);
    gpu.download(O, 0, got.data(), got.size() * 4);
    if (const char *dp = std::getenv("IQ_DUMP")) { // raw outputs, for bit-exact comparison between kernels
      std::string fn = std::string(dp) + "." + nm;
      if (FILE *f = std::fopen(fn.c_str(), "wb")) { std::fwrite(got.data(), 4, got.size(), f); std::fclose(f); }
    }
    std::vector<float> row(K);
    double maxRel = 0, maxAbs = 0, ref2 = 0;
    for (uint32_t s = 0; s < NS; ++s)
      for (uint32_t r = 0; r < N; ++r) {
        ggml_ref::dequant_row(t.type, t.data + (uint64_t(sel[s]) * N + r) * rb, row.data(), K);
        double acc = 0;
        for (uint32_t k = 0; k < K; ++k) acc += double(row[k]) * codes[k] * bs[k / 32];
        double d = std::fabs(acc - got[size_t(s) * N + r]);
        maxAbs = std::max(maxAbs, d);
        ref2 += acc * acc;
      }
    double rms = std::sqrt(ref2 / (double(NS) * N));
    maxRel = maxAbs / rms;
    double us = 1e9;
    for (int i = 0; i < 5; ++i) us = std::min(us, run(50));
    double mb = double(NS) * N * rb / 1e6;
    bool ok = maxRel < 1e-3;
    fails += !ok;
    std::printf("%-30s %-7s K %4u N %4u: max|diff| %.3e (%.1e of rms %.3f) %s | %u experts %.1f us, %.1f GB/s\n",
                nm.c_str(), in.name, K, N, maxAbs, maxRel, rms, ok ? "OK" : "FAIL", NS, us, mb / us * 1e3);
  }
  if (skipped) std::printf("%d tensor(s) skipped\n", skipped);
  std::printf("%s\n", fails ? "FAILED" : "all OK");
  return fails ? 1 : 0;
}
