#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace eng {

#if defined(__x86_64__) && defined(__GNUC__)
// AVX-512F scan of full-vocabulary greedy rows. Keep first index on ties
// (also +/-0), ignore later NaNs like the scalar loop; scalar tail.
__attribute__((target("avx512f")))
static uint32_t avx512_argmax(std::span<const float> x) {
  if (std::isnan(x.front())) return 0;
  __m512 best = _mm512_set1_ps(x.front());
  __m512i ids = _mm512_setzero_si512();
  __m512i idx = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
  size_t i = 0;
  for (; i + 16 <= x.size(); i += 16) {
    __m512 v = _mm512_loadu_ps(x.data() + i);
    auto gt = _mm512_cmp_ps_mask(v, best, _CMP_GT_OQ);
    best = _mm512_mask_mov_ps(best, gt, v);
    ids = _mm512_mask_mov_epi32(ids, gt, idx);
    idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
  }
  float mx = _mm512_reduce_max_ps(best);
  auto win = _mm512_cmp_ps_mask(best, _mm512_set1_ps(mx), _CMP_EQ_OQ);
  uint32_t id = _mm512_mask_reduce_min_epu32(win, ids);
  for (; i < x.size(); ++i)
    if (x[i] > mx) { mx = x[i]; id = uint32_t(i); }
  return id;
}

template<bool Mapped>
__attribute__((target("avx512f")))
static void avx512_topk(std::span<const float> x, std::span<const uint32_t> map,
                        std::vector<std::pair<float, uint32_t>> &heap, uint32_t k) {
  auto higher = [](const std::pair<float, uint32_t> &a,
                   const std::pair<float, uint32_t> &b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  heap.reserve(k);
  auto item = [&](uint32_t j) {
    return std::pair<float, uint32_t>{x[j], Mapped ? map[j] : j};
  };
  for (uint32_t j = 0; j < k; ++j) heap.push_back(item(j));
  std::make_heap(heap.begin(), heap.end(), higher);
  auto offer = [&](uint32_t j) {
    auto c = item(j);
    if (!higher(c, heap.front())) return;
    std::pop_heap(heap.begin(), heap.end(), higher);
    heap.back() = c;
    std::push_heap(heap.begin(), heap.end(), higher);
  };
  size_t i = k;
  for (; i + 16 <= x.size(); i += 16) {
    auto block = _mm512_loadu_ps(x.data() + i);
    auto cutoff = _mm512_set1_ps(heap.front().first);
    unsigned mask = _mm512_cmp_ps_mask(block, cutoff, Mapped ? _CMP_GE_OQ : _CMP_GT_OQ);
    while (mask) {
      offer(uint32_t(i) + __builtin_ctz(mask));
      mask &= mask - 1;
    }
  }
  for (; i < x.size(); ++i) offer(uint32_t(i));
  std::sort_heap(heap.begin(), heap.end(), higher);
}

__attribute__((target("avx512f")))
static bool avx512_has_nan(std::span<const float> x) {
  size_t i = 0;
  for (; i + 16 <= x.size(); i += 16) {
    __m512 v = _mm512_loadu_ps(x.data() + i);
    if (_mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q)) return true;
  }
  for (; i < x.size(); ++i) if (std::isnan(x[i])) return true;
  return false;
}
#endif

SparseDist sample_dist(std::span<const float> logits, std::span<const uint32_t> idMap,
                       const SampleParams &p, const std::unordered_set<uint32_t> &seen,
                       const Allow *allow) {
  const uint32_t n = uint32_t(logits.size());
  const bool mapped = !idMap.empty();
  auto tokId = [&](uint32_t i) -> uint32_t { return mapped ? idMap[i] : i; };
  auto value = [&](uint32_t i) -> float {
    float v = logits[i];
    if ((p.repetition != 1.0f && p.repetition > 0.0f) || p.presence != 0.0f) {
      if (seen.count(tokId(i))) {
        if (p.repetition != 1.0f && p.repetition > 0.0f)
          v = (v < 0.0f) ? (v * p.repetition) : (v / p.repetition);
        if (p.presence != 0.0f)
          v -= p.presence;
      }
    }
    return v;
  };
  SparseDist out;
  auto better = [](const std::pair<float, uint32_t> &a, const std::pair<float, uint32_t> &b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
#if defined(__x86_64__) && defined(__GNUC__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
#endif
  const bool plain = p.presence == 0.0f && p.repetition == 1.0f;
  if (p.temperature <= 0) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (avx512 && !mapped && !allow && n >= 16 && plain) {
      out.items.push_back({avx512_argmax(logits), 1.0});
      return out;
    }
#endif
    uint32_t best = tokId(0);
    float bv = value(0);
    for (uint32_t i = 1; i < n; ++i) {
      float v = value(i);
      uint32_t tid = tokId(i);
      if (v > bv || (v == bv && tid < best))
        bv = v, best = tid;
    }
    if (!allow || (*allow)(best)) {
      out.items.push_back({best, 1.0});
      return out;
    }
    // The argmax is not allowed: the best allowed token, by the same order (ties -> lowest id).
    bool found = false;
    std::pair<float, uint32_t> top{0.0f, 0};
    for (uint32_t i = 0; i < n; ++i) {
      std::pair<float, uint32_t> cand{value(i), tokId(i)};
      if ((!found || better(cand, top)) && (*allow)(cand.second))
        top = cand, found = true;
    }
    if (found)
      out.items.push_back({top.second, 1.0});
    return out;
  }
  uint32_t k = p.topK ? std::min(p.topK, n) : std::min<uint32_t>(n, 1024);
  std::vector<std::pair<float, uint32_t>> c;
  bool avxDone = false;
#if defined(__x86_64__) && defined(__GNUC__)
  if (avx512 && plain && !allow && n >= 2048 && k <= 256 && !avx512_has_nan(logits)) {
    if (mapped) avx512_topk<true>(logits, idMap, c, k);
    else avx512_topk<false>(logits, idMap, c, k);
    avxDone = true;
  }
#endif
  if (!avxDone) {
    if (allow && allow->narrow) {
      // Few tokens pass (a grammar inside a tool call): filter the whole vocabulary first.
      for (uint32_t i = 0; i < n; ++i)
        if ((*allow)(tokId(i)))
          c.push_back({value(i), tokId(i)});
    } else {
      c.resize(n);
      for (uint32_t i = 0; i < n; ++i)
        c[i] = {value(i), tokId(i)};
      if (allow) {
        // Most tokens pass: keep the k best that do, looking among the best candidates first and
        // checking every token only when too few of those are allowed.
        const uint32_t m = std::min(n, std::max<uint32_t>(4 * k, 256));
        std::partial_sort(c.begin(), c.begin() + m, c.end(), better);
        std::vector<std::pair<float, uint32_t>> kept;
        for (uint32_t i = 0; i < m && kept.size() < k; ++i)
          if ((*allow)(c[i].second))
            kept.push_back(c[i]);
        if (kept.size() < k)
          for (uint32_t i = m; i < n; ++i)
            if ((*allow)(c[i].second))
              kept.push_back(c[i]);
        c = std::move(kept);
      }
    }
  }
  if (c.empty())
    return out;   // nothing allowed
  k = std::min<uint32_t>(k, uint32_t(c.size()));
  if (!avxDone)
    std::partial_sort(c.begin(), c.begin() + k, c.end(), better);
  c.resize(k);
  double mx = c[0].first, z = 0;
  std::vector<double> pr(k);
  for (uint32_t i = 0; i < k; ++i)
    z += pr[i] = std::exp((c[i].first - mx) / p.temperature);
  for (auto &v : pr)
    v /= z;
  uint32_t keep = k;
  if (p.topP < 1.0f) {
    double cum = 0;
    for (uint32_t i = 0; i < k; ++i)
      if ((cum += pr[i]) >= p.topP) {
        keep = i + 1;
        break;
      }
  }
  if (p.minP > 0)
    while (keep > 1 && pr[keep - 1] < p.minP * pr[0])
      --keep;
  double total = 0;
  for (uint32_t i = 0; i < keep; ++i)
    total += pr[i];
  out.items.reserve(keep);
  for (uint32_t i = 0; i < keep; ++i)
    out.items.push_back({c[i].second, pr[i] / total});
  return out;
}

uint32_t draw_dist(const SparseDist &d, std::mt19937_64 &rng) {
  if (d.items.size() <= 1)
    return d.items[0].first;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng);
  for (const auto &[tok, pr] : d.items)
    if ((r -= pr) <= 0.0)
      return tok;
  return d.items.back().first;
}

bool verify_sample(uint32_t tok, const SparseDist &q, const SparseDist &p,
                   std::mt19937_64 &rng, uint32_t &correction) {
  if (q.items.size() == 1 && p.items.size() == 1) {
    if (tok == p.items[0].first)
      return true;
    correction = p.items[0].first;
    return false;
  }
  auto prob_of = [](const SparseDist &d, uint32_t id) -> double {
    for (const auto &[t, pr] : d.items)
      if (t == id)
        return pr;
    return 0.0;
  };
  double pTok = prob_of(p, tok);
  double qTok = prob_of(q, tok);
  if (pTok >= qTok && pTok > 0.0)
    return true;
  if (qTok > 0.0) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    if (u(rng) * qTok < pTok)
      return true;
  }
  // Rejected: resample from normalize(max(0, p - q)).
  std::vector<std::pair<uint32_t, double>> res;
  res.reserve(p.items.size());
  double sum = 0.0;
  for (const auto &[t, pr] : p.items) {
    double diff = pr - prob_of(q, t);
    if (diff > 0.0) {
      res.push_back({t, diff});
      sum += diff;
    }
  }
  if (sum <= 1e-12) {
    correction = draw_dist(p, rng);
    return false;
  }
  std::uniform_real_distribution<double> u(0.0, sum);
  double r = u(rng);
  for (const auto &[t, pr] : res)
    if ((r -= pr) <= 0.0) {
      correction = t;
      return false;
    }
  correction = res.back().first;
  return false;
}

uint32_t sample(std::span<const float> logits, const SampleParams &p, std::mt19937_64 &rng,
                const std::unordered_set<uint32_t> &seen, const Allow *allow) {
  SparseDist d = sample_dist(logits, {}, p, seen, allow);
  // Nothing allowed: only a broken token table can do that (a byte-level vocabulary spells every byte), and
  // the grammar then drops back to free decoding (ToolGrammar::force) rather than stall the request.
  if (d.items.empty())
    d = sample_dist(logits, {}, p, seen);
  return draw_dist(d, rng);
}

float draft_confidence(std::span<const float> logits) {
  if (logits.empty())
    return 0.0f;
  float mx = *std::max_element(logits.begin(), logits.end());
  float sum = 0.0f;
  for (float v : logits) {
    float d = v - mx;
    if (d > -20.0f)
      sum += std::exp(d);
  }
  return sum > 0.0f ? (1.0f / sum) : 0.0f;
}

std::array<float, 3> spec_conf_thresholds() {
  static const auto thr = []() {
    std::array<float, 3> v{0.40f, 0.15f, 0.25f};
    if (const char *e = std::getenv("ENGINE_SPEC_CONF")) {
      v = {0.0f, 0.0f, 0.0f};
      std::sscanf(e, "%f,%f,%f", &v[0], &v[1], &v[2]);
    }
    return v;
  }();
  return thr;
}

} // namespace eng
