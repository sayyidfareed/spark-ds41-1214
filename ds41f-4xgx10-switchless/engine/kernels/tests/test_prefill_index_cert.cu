// Bit-exactness property tests & GB10 speedup benchmark for Higham-certified
// prefill indexer pruning (dsk::idx_cert::run_certified_index_topk_p) vs stock dsk::index_topk_p.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/prefill_attn.h"
#include "kernels/prefill_index_cert.h"

namespace {

inline int host_fp4x128_byte(int cb) {
  int cw = cb >> 2;
  return (((cw & 3) << 2) | (cw >> 2)) * 4 + (cb & 3);
}

inline uint32_t host_f_to_e2m1(float x) {
  float a = fabsf(x);
  uint32_t c = 0;
  c = a > 0.25f ? 1u : c;
  c = a >= 0.75f ? 2u : c;
  c = a > 1.25f ? 3u : c;
  c = a >= 1.75f ? 4u : c;
  c = a > 2.5f ? 5u : c;
  c = a >= 3.5f ? 6u : c;
  c = a > 5.0f ? 7u : c;
  uint32_t sign = (std::signbit(x) ? 8u : 0u);
  return c | sign;
}

inline uint8_t host_e8m0_from_amax(float amax, float& scale_out) {
  float v = std::max(amax, 6.0f * 0x1p-126f) / 6.0f;
  uint32_t b;
  std::memcpy(&b, &v, 4);
  int e = (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0);
  uint32_t sb = (uint32_t)(e + 127) << 23;
  std::memcpy(&scale_out, &sb, 4);
  return (uint8_t)(e + 127);
}

void quantize_fp4_vec(const float* in128, uint8_t* out64, uint32_t& out_sc) {
  std::memset(out64, 0, 64);
  out_sc = 0;
  for (int blk = 0; blk < 4; ++blk) {
    float am = 0.f;
    for (int j = 0; j < 32; ++j) am = std::max(am, fabsf(in128[blk * 32 + j]));
    float sc = 1.f;
    uint8_t e = host_e8m0_from_amax(am, sc);
    out_sc |= (uint32_t)e << (blk * 8);
    float inv = 1.0f / sc;
    for (int j = 0; j < 32; j += 2) {
      int d = blk * 32 + j;
      uint32_t c0 = host_f_to_e2m1(std::clamp(in128[d] * inv, -6.f, 6.f));
      uint32_t c1 = host_f_to_e2m1(std::clamp(in128[d + 1] * inv, -6.f, 6.f));
      out64[host_fp4x128_byte(d >> 1)] = (uint8_t)(c0 | (c1 << 4));
    }
  }
}

enum class Dist { Random, Clustered, SparseHot, HeavyTies, MixedSignWeights, NaNPage };

void verify_case(const char* name, Dist dist, int rows, int max_n, int ratio, int batch, bool bench) {
  std::mt19937 rng(42 + (int)dist * 1000 + max_n);
  std::normal_distribution<float> nd(0.f, 1.f);

  std::vector<uint8_t> hk((size_t)max_n * 64);
  std::vector<uint32_t> hksc(max_n);
  std::vector<uint8_t> hq((size_t)rows * 32 * 64);
  std::vector<uint32_t> hqsc((size_t)rows * 32);
  std::vector<float> hw((size_t)rows * 32);
  std::vector<int> hpos(rows);

  // Shared query direction (used for SparseHot & Clustered realistic sparse attention!)
  std::vector<float> q_base(128);
  for (int d = 0; d < 128; ++d) q_base[d] = nd(rng);

  // Build keys
  const int npages = (max_n + 63) / 64;
  std::vector<float> page_center(128), vec(128);
  for (int pg = 0; pg < npages; ++pg) {
    const bool is_hot = (pg < 4 || pg >= npages - 4 || (npages >= 32 && (pg % (npages / 8)) == 0));
    float hot_boost = (pg % 47 == 0 || pg == 0 || pg == npages - 1) ? 2.5f : 0.7f;
    for (int d = 0; d < 128; ++d) {
      if (dist == Dist::SparseHot) {
        page_center[d] = is_hot ? (1.2f * q_base[d] + 0.25f * nd(rng)) : (0.55f * nd(rng));
      } else {
        page_center[d] = nd(rng) * hot_boost;
      }
    }
    for (int i = 0; i < 64 && pg * 64 + i < max_n; ++i) {
      const int idx = pg * 64 + i;
      if (dist == Dist::Random || dist == Dist::MixedSignWeights) {
        for (int d = 0; d < 128; ++d) vec[d] = nd(rng);
      } else if (dist == Dist::Clustered || dist == Dist::SparseHot || dist == Dist::NaNPage) {
        for (int d = 0; d < 128; ++d) vec[d] = page_center[d] + 0.12f * nd(rng);
      } else if (dist == Dist::HeavyTies) {
        // Quantized to only 4 distinct patterns -> massive exact BF16 ties across thousands of positions!
        const int pat = idx & 3;
        for (int d = 0; d < 128; ++d) vec[d] = ((d + pat) & 1) ? 1.0f : -0.5f;
      }
      quantize_fp4_vec(vec.data(), &hk[(size_t)idx * 64], hksc[idx]);
    }
  }
  if (dist == Dist::NaNPage && max_n > 200) {
    // Inject a ue8m0 == 255 NaN sentinel into page 3 to verify it is NEVER pruned
    hksc[3 * 64 + 17] = 0xFF7f7f7fu;
  }

  // Build queries & head weights
  for (int r = 0; r < rows; ++r) {
    // Test causal lengths ending at max_n * ratio - 1 (with some odd tail lengths)
    const int p = (max_n * ratio - 1) - (rows - 1 - r);
    hpos[r] = std::max(ratio * 64, p);
    for (int h = 0; h < 32; ++h) {
      if (dist == Dist::Clustered || dist == Dist::SparseHot || dist == Dist::NaNPage) {
        for (int d = 0; d < 128; ++d) vec[d] = q_base[d] + 0.25f * nd(rng);
      } else {
        for (int d = 0; d < 128; ++d) vec[d] = nd(rng);
      }
      quantize_fp4_vec(vec.data(), &hq[((size_t)r * 32 + h) * 64], hqsc[(size_t)r * 32 + h]);
      if (dist == Dist::MixedSignWeights) {
        hw[(size_t)r * 32 + h] = (h & 1) ? -fabsf(nd(rng)) * 0.05f : fabsf(nd(rng)) * 0.08f;
      } else {
        hw[(size_t)r * 32 + h] = fabsf(nd(rng)) * 0.06f + 0.01f;
      }
    }
  }

  const int kstride = ((max_n + 255) / 256) * 256;
  const int kmax = 512;

  uint8_t *dk, *dq;
  uint32_t *dksc, *dqsc;
  float *dw;
  int *dpos, *dpos_ref, *dpos_got;
  uint16_t *dkeys, *dkey_ref, *dkey_got;
  CUDA_CHECK(cudaMalloc(&dk, hk.size()));
  CUDA_CHECK(cudaMalloc(&dksc, hksc.size() * 4));
  CUDA_CHECK(cudaMalloc(&dq, hq.size()));
  CUDA_CHECK(cudaMalloc(&dqsc, hqsc.size() * 4));
  CUDA_CHECK(cudaMalloc(&dw, hw.size() * 4));
  CUDA_CHECK(cudaMalloc(&dpos, hpos.size() * 4));
  CUDA_CHECK(cudaMalloc(&dkeys, (size_t)batch * kstride * 2));
  CUDA_CHECK(cudaMalloc(&dpos_ref, (size_t)rows * kmax * 4));
  CUDA_CHECK(cudaMalloc(&dkey_ref, (size_t)rows * kmax * 2));
  CUDA_CHECK(cudaMalloc(&dpos_got, (size_t)rows * kmax * 4));
  CUDA_CHECK(cudaMalloc(&dkey_got, (size_t)rows * kmax * 2));

  CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dksc, hksc.data(), hksc.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dqsc, hqsc.data(), hqsc.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dpos, hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice));

  attn::IndexQ q{dq, dqsc, dw};
  attn::IndexKeys ik{dk, reinterpret_cast<uint8_t*>(dksc)};

  // 1. Reference stock full scan
  CUDA_CHECK(cudaMemset(dkeys, 0, (size_t)batch * kstride * 2));
  dsk::index_topk_p(q, dpos, rows, ratio, ik, max_n, batch, dkeys, kstride, kmax, dpos_ref, dkey_ref,
                    nullptr, 0, nullptr, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  // 2. Certified pruned scan
  CUDA_CHECK(cudaMemset(dkeys, 0, (size_t)batch * kstride * 2));
  bool ok_run = dsk::idx_cert::run_certified_index_topk_p(
      q, dpos, rows, ratio, ik, max_n, batch, dkeys, kstride, kmax, dpos_got, dkey_got, 0, true);
  if (!ok_run) die("%s: run_certified_index_topk_p returned false", name);
  CUDA_CHECK(cudaDeviceSynchronize());

  uint64_t hstats[2] = {};
  CUDA_CHECK(cudaMemcpy(hstats, dsk::idx_cert::stats_device_ptr(), sizeof hstats, cudaMemcpyDeviceToHost));
  const double prune_pct = hstats[0] ? 100.0 * (double)hstats[1] / (double)hstats[0] : 0.0;

  std::vector<int> pr((size_t)rows * kmax), pg((size_t)rows * kmax);
  std::vector<uint16_t> kr((size_t)rows * kmax), kg((size_t)rows * kmax);
  CUDA_CHECK(cudaMemcpy(pr.data(), dpos_ref, pr.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(pg.data(), dpos_got, pg.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(kr.data(), dkey_ref, kr.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(kg.data(), dkey_got, kg.size() * 2, cudaMemcpyDeviceToHost));

  int pos_diffs = 0, key_diffs = 0;
  for (size_t i = 0; i < pr.size(); ++i) {
    if (pr[i] != pg[i]) {
      if (pos_diffs < 5) {
        std::fprintf(stderr, "  DIFF [%s] row=%zu idx=%zu: ref=(pos=%d,key=%u) got=(pos=%d,key=%u)\n",
                     name, i / kmax, i % kmax, pr[i], (unsigned)kr[i], pg[i], (unsigned)kg[i]);
      }
      ++pos_diffs;
    }
    if (kr[i] != kg[i]) ++key_diffs;
  }

  if (pos_diffs || key_diffs) {
    die("FAIL [%s]: pos_diffs=%d key_diffs=%d (prune=%.1f%%)", name, pos_diffs, key_diffs, prune_pct);
  }

  if (!bench) {
    std::printf("[PASS] %-28s rows=%4d max_n=%6d ratio=%d | 0/%zu diffs | pruned=%.1f%%\n",
                name, rows, max_n, ratio, pr.size(), prune_pct);
  } else {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 5;
    auto time_fn = [&](bool pruned) {
      // Warmup
      if (pruned)
        dsk::idx_cert::run_certified_index_topk_p(q, dpos, rows, ratio, ik, max_n, batch, dkeys, kstride, kmax, dpos_got, dkey_got, 0, false);
      else
        dsk::index_topk_p(q, dpos, rows, ratio, ik, max_n, batch, dkeys, kstride, kmax, dpos_ref, dkey_ref, nullptr, 0, nullptr, nullptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaEventRecord(e0, 0));
      for (int it = 0; it < iters; ++it) {
        if (pruned)
          dsk::idx_cert::run_certified_index_topk_p(q, dpos, rows, ratio, ik, max_n, batch, dkeys, kstride, kmax, dpos_got, dkey_got, 0, false);
        else
          dsk::index_topk_p(q, dpos, rows, ratio, ik, max_n, batch, dkeys, kstride, kmax, dpos_ref, dkey_ref, nullptr, 0, nullptr, nullptr, 0);
      }
      CUDA_CHECK(cudaEventRecord(e1, 0));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      return ms / iters;
    };
    const float ms_ref = time_fn(false);
    const float ms_prn = time_fn(true);
    std::printf("[BENCH] %-22s rows=%4d max_n=%6d (ctx=%6d) | stock=%6.3f ms -> pruned=%6.3f ms (%5.2fx) | pruned=%.1f%% | 0 diffs\n",
                name, rows, max_n, max_n * ratio, ms_ref, ms_prn, ms_ref / ms_prn, prune_pct);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
  }

  CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dksc));
  CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dqsc));
  CUDA_CHECK(cudaFree(dw)); CUDA_CHECK(cudaFree(dpos));
  CUDA_CHECK(cudaFree(dkeys));
  CUDA_CHECK(cudaFree(dpos_ref)); CUDA_CHECK(cudaFree(dkey_ref));
  CUDA_CHECK(cudaFree(dpos_got)); CUDA_CHECK(cudaFree(dkey_got));
}

}  // namespace

int main() {
  // Exactness property tests across hard edge cases
  verify_case("random_4k_odd_tail",     Dist::Random,           128,   4115, 2, 128, false);
  verify_case("clustered_16k_r2",       Dist::Clustered,        256,  16384, 2, 128, false);
  verify_case("heavy_ties_8k",          Dist::HeavyTies,        128,   8192, 2, 128, false);
  verify_case("mixed_sign_weights_8k",  Dist::MixedSignWeights, 128,   8213, 2, 128, false);
  verify_case("nan_sentinel_page_8k",   Dist::NaNPage,          128,   8192, 2, 128, false);
  verify_case("ratio1_clustered_16k",   Dist::Clustered,        128,  16384, 1, 128, false);

  // Real GB10 wall-clock speedup benchmarks (8192 prefill chunk = 2048 local rows/rank!)
  // A. Realistic sparse long-context (sinks + recent window + matching spans -> ~85-95% pruning)
  verify_case("bench_32k_sparse",       Dist::SparseHot,       2048,  16384, 2, 128, true);
  verify_case("bench_64k_sparse",       Dist::SparseHot,       2048,  32768, 2, 128, true);
  verify_case("bench_128k_sparse",      Dist::SparseHot,       2048,  65536, 2, 128, true);
  verify_case("bench_256k_sparse",      Dist::SparseHot,       2048, 131072, 2, 128, true);
  // B. Worst-case dense isotropic noise (0% pruning -> verifies near-zero worst-case penalty!)
  verify_case("bench_64k_dense_0pct",   Dist::Random,          2048,  32768, 2, 128, true);

  std::printf("ALL CERTIFIED PREFILL INDEXER TESTS PASSED!\n");
  return 0;
}
