// Higham-certified exact sub-page pruning for DeepSeek-V4.1-Flash MXFP4 prefill indexer.
//
// Algorithm credited to knapcio/ds41-fast (MIT License, include/ds41_csa2_prefill_prune.cuh),
// adapted for Pico's transposed fp4x128_byte MXFP4 layout and exact BF16-rounded
// relu_mul_bf16x2 / f2bf score arithmetic with bit-exact ascending-position tie-breaking.
#include "kernels/prefill_index_cert.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/pa_common.cuh"

namespace dsk {
namespace idx_cert {

using attn::kIdxHeads;

constexpr int kPageKeys = 64;
constexpr int kSeedPages = 16;          // 16 * 64 = 1,024 keys >= 512 (kmax)
constexpr int kDefaultMinN = 16384;     // compressed keys (>= 32K ctx at ratio=2)
constexpr int kMaxPagesCap = 8192;      // up to 524,288 compressed keys (1M ctx @ ratio=2)
constexpr int kMaxBatchCap = 256;       // matches kIdxBatch <= 256

int env_prune_mode() {
  static const int mode = [] {
    const char* v = std::getenv("DSGB10_INDEX_CERT_PRUNE");
    if (!v || !*v) return 0;  // opt-in until validated live
    return std::atoi(v);
  }();
  return mode;
}

int env_min_n() {
  static const int min_n = [] {
    const char* v = std::getenv("DSGB10_INDEX_CERT_MIN_N");
    if (v && *v) return std::max(1024, std::atoi(v));
    return kDefaultMinN;
  }();
  return min_n;
}

namespace {

__device__ __forceinline__ uint32_t key_from_bf16(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u); }

__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ uint32_t relu_mul_bf16x2(uint32_t x, uint32_t w) {
  uint32_t r, z = 0;
  asm("{.reg .b32 t; max.bf16x2 t, %1, %3; mul.rn.bf16x2 %0, t, %2;}" : "=r"(r) : "r"(x), "r"(w), "r"(z));
  return r;
}

// Exact directional BF16 rounding toward +inf (returns BF16 bit pattern)
__device__ __forceinline__ uint16_t f2bf_up(float x) {
  if (isnan(x)) return 0x7FC0u;
  uint32_t u = __float_as_uint(x);
  uint16_t b = static_cast<uint16_t>(u >> 16);
  if ((u & 0xFFFFu) == 0u) return b;
  if ((u & 0x80000000u) == 0u) return static_cast<uint16_t>(b + 1u);
  return b;  // negative truncated toward zero is strictly >= x
}

// Exact directional BF16 rounding toward -inf (returns BF16 bit pattern)
__device__ __forceinline__ uint16_t f2bf_dn(float x) {
  if (isnan(x)) return 0x7FC0u;
  uint32_t u = __float_as_uint(x);
  uint16_t b = static_cast<uint16_t>(u >> 16);
  if ((u & 0xFFFFu) == 0u) return b;
  if ((u & 0x80000000u) != 0u) return static_cast<uint16_t>(b + 1u);  // more negative
  return b;
}

// Exact FP32 E2M1 value squared for 3-bit magnitude (exact multiple of 0.25)
__device__ __forceinline__ float e2m1_sq(uint32_t nib) {
  static constexpr float kSq[8] = {0.f, 0.25f, 1.f, 2.25f, 4.f, 9.f, 16.f, 36.f};
  return kSq[nib & 7u];
}

// Exact FP32 sum of squared E2M1 nibbles packed in one 32-bit word (8 nibbles, exact <= 288.0)
__device__ __forceinline__ float word_e2m1_sq_sum(uint32_t w) {
  float s = e2m1_sq(w & 0xFu);
  s += e2m1_sq((w >> 4) & 0xFu);
  s += e2m1_sq((w >> 8) & 0xFu);
  s += e2m1_sq((w >> 12) & 0xFu);
  s += e2m1_sq((w >> 16) & 0xFu);
  s += e2m1_sq((w >> 20) & 0xFu);
  s += e2m1_sq((w >> 24) & 0xFu);
  s += e2m1_sq((w >> 28) & 0xFu);
  return s;
}

// Overflow-safe upward-rounded Euclidean norm of two non-negative scalars sqrt(a^2 + b^2)
__device__ __forceinline__ float hypot_ru(float a, float b) {
  const float m = fmaxf(a, b);
  if (m == 0.f) return 0.f;
  if (!isfinite(m)) return CUDART_INF_F;
  const float ra = __fdiv_ru(a, m);
  const float rb = __fdiv_ru(b, m);
  return __fmul_ru(m, __fsqrt_ru(__fadd_ru(__fmul_ru(ra, ra), __fmul_ru(rb, rb))));
}

// Exact FP32 decode of one element d in [0..127] (exact because e2m1 has <= 2 mantissa bits & ue8m0 is 2^k)
__device__ __forceinline__ float decode_fp4_elem_f(const uint8_t* vec64, uint32_t sc_word, int d, bool& bad) {
  const int blk = d >> 5;
  const uint8_t e = static_cast<uint8_t>((sc_word >> (blk * 8)) & 0xFFu);
  if (e == 255u) {
    bad = true;
    return 0.f;
  }
  const uint8_t byte = vec64[attn::fp4x128_byte(d >> 1)];
  const uint32_t nib = (d & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
  return attn::e2m1_to_f(nib) * attn::ue8m0_to_f(e);
}

// Exclusive prefix scan over 256 threads (safe across loop iterations — includes trailing barrier!)
__device__ __forceinline__ uint32_t blk_excl_scan_256(uint32_t v, uint32_t* wsum, uint32_t* total) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[warp] = x;
  __syncthreads();
  if (warp == 0) {
    uint32_t s = lane < 8 ? wsum[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    if (lane < 8) wsum[lane] = s;
  }
  __syncthreads();
  const uint32_t base = warp > 0 ? wsum[warp - 1] : 0u;
  const uint32_t tot_val = wsum[7];
  __syncthreads();
  if (total) *total = tot_val;
  return base + x - v;
}

// Exclusive prefix scan over 128 threads (4 warps; safe across loop iterations!)
__device__ __forceinline__ uint32_t blk_excl_scan_128(uint32_t v, uint32_t* wsum, uint32_t* total) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[warp] = x;
  __syncthreads();
  if (warp == 0) {
    uint32_t s = lane < 4 ? wsum[lane] : 0u;
    uint32_t y = __shfl_up_sync(0xffffffffu, s, 1);
    if (lane >= 1) s += y;
    y = __shfl_up_sync(0xffffffffu, s, 2);
    if (lane >= 2) s += y;
    if (lane < 4) wsum[lane] = s;
  }
  __syncthreads();
  const uint32_t base = warp > 0 ? wsum[warp - 1] : 0u;
  const uint32_t tot_val = wsum[3];
  __syncthreads();
  if (total) *total = tot_val;
  return base + x - v;
}

// Reusable per-device scratch workspace (~5.2 MiB for 8,192 pages = 524K compressed keys, batch <= 256).
struct Workspace {
  int max_pages = 0;
  int max_batch = 0;
  uint8_t* cert_k = nullptr;     // [max_pages, 64]
  uint32_t* cert_sc = nullptr;   // [max_pages]
  float* r_lo = nullptr;         // [max_pages]
  float* r_hi = nullptr;         // [max_pages]
  float* qnl = nullptr;          // [max_batch, 32]
  float* qnh = nullptr;          // [max_batch, 32]
  uint16_t* ub_key = nullptr;    // [max_batch, max_pages]
  uint16_t* thresh = nullptr;    // [max_batch]
  uint32_t* page_mask = nullptr; // [max_batch, max_pages/32]
  uint32_t* score_mask = nullptr;// [max_batch, max_pages/32]
  uint64_t* stats = nullptr;     // [2]: {total_row_pages, pruned_row_pages}

  bool ensure(int need_pages, int need_batch) {
    need_pages = ((need_pages + 63) & ~63);
    if (need_pages > kMaxPagesCap || need_batch > kMaxBatchCap) return false;
    if (need_pages <= max_pages && need_batch <= max_batch && cert_k) return true;
    release();
    const int p = std::max(need_pages, 1024);
    const int b = std::max(need_batch, 128);
    const int mw = p / 32;
    if (cudaMalloc(&cert_k, static_cast<size_t>(p) * 64) != cudaSuccess ||
        cudaMalloc(&cert_sc, static_cast<size_t>(p) * 4) != cudaSuccess ||
        cudaMalloc(&r_lo, static_cast<size_t>(p) * 4) != cudaSuccess ||
        cudaMalloc(&r_hi, static_cast<size_t>(p) * 4) != cudaSuccess ||
        cudaMalloc(&qnl, static_cast<size_t>(b) * kIdxHeads * 4) != cudaSuccess ||
        cudaMalloc(&qnh, static_cast<size_t>(b) * kIdxHeads * 4) != cudaSuccess ||
        cudaMalloc(&ub_key, static_cast<size_t>(b) * p * 2) != cudaSuccess ||
        cudaMalloc(&thresh, static_cast<size_t>(b) * 2) != cudaSuccess ||
        cudaMalloc(&page_mask, static_cast<size_t>(b) * mw * 4) != cudaSuccess ||
        cudaMalloc(&score_mask, static_cast<size_t>(b) * mw * 4) != cudaSuccess ||
        cudaMalloc(&stats, 2 * sizeof(uint64_t)) != cudaSuccess) {
      release();
      return false;
    }
    max_pages = p;
    max_batch = b;
    return true;
  }

  void release() {
    if (cert_k) cudaFree(cert_k);
    if (cert_sc) cudaFree(cert_sc);
    if (r_lo) cudaFree(r_lo);
    if (r_hi) cudaFree(r_hi);
    if (qnl) cudaFree(qnl);
    if (qnh) cudaFree(qnh);
    if (ub_key) cudaFree(ub_key);
    if (thresh) cudaFree(thresh);
    if (page_mask) cudaFree(page_mask);
    if (score_mask) cudaFree(score_mask);
    if (stats) cudaFree(stats);
    cert_k = nullptr; cert_sc = nullptr; r_lo = nullptr; r_hi = nullptr;
    qnl = nullptr; qnh = nullptr; ub_key = nullptr; thresh = nullptr;
    page_mask = nullptr; score_mask = nullptr; stats = nullptr;
    max_pages = max_batch = 0;
  }
};

inline Workspace& workspace() {
  static Workspace ws;
  return ws;
}

// ============================================================================
// Kernel 1: Build Higham-certified split NoPE/RoPE centroids & radii (100% FP32 + directed rounding!)
// Grid: num_pages, Block: 128 threads
// ============================================================================
__global__ void __launch_bounds__(128) build_page_certs_kernel(
    const uint8_t* __restrict__ k_all,
    const uint32_t* __restrict__ ksc_all,
    int max_n,
    uint8_t* __restrict__ cert_k,
    uint32_t* __restrict__ cert_sc,
    float* __restrict__ r_lo_out,
    float* __restrict__ r_hi_out) {
  const int pg = blockIdx.x;
  const int base = pg * kPageKeys;
  const int d = threadIdx.x;  // 0..127

  // Partial tail page: emit INF radii so it is NEVER pruned
  if (base + kPageKeys > max_n) {
    if (d < 64) cert_k[static_cast<size_t>(pg) * 64 + d] = 0u;
    if (d == 0) {
      cert_sc[pg] = 0x7f7f7f7fu;
      r_lo_out[pg] = CUDART_INF_F;
      r_hi_out[pg] = CUDART_INF_F;
    }
    return;
  }

  __shared__ uint8_t sm_k[64][64];     // 4 KiB
  __shared__ uint32_t sm_sc[64];       // 256 B
  __shared__ float sm_cdec[128];       // 512 B (exact FP32 quantized centroid)
  __shared__ float sm_r2_lo[64];
  __shared__ float sm_r2_hi[64];
  __shared__ float sm_k2_lo[64];
  __shared__ float sm_k2_hi[64];
  __shared__ uint8_t sm_qbytes[64];
  __shared__ uint32_t sm_qsc_bytes[4];
  __shared__ int sm_bad;

  // Stage all 64 keys (4 KiB = 256 uint4s) into shared memory in 2 vectorized loads/thread!
  const uint4* k_src = reinterpret_cast<const uint4*>(k_all + static_cast<size_t>(base) * 64);
  uint4* k_dst = reinterpret_cast<uint4*>(&sm_k[0][0]);
  k_dst[d] = __ldg(k_src + d);
  k_dst[d + 128] = __ldg(k_src + d + 128);
  if (d < 64) sm_sc[d] = __ldg(ksc_all + base + d);
  if (d == 0) sm_bad = 0;
  __syncthreads();

  // Pass 1: per-dimension mean across the 64 keys (1 thread per dim d in 0..127)
  const int blk = d >> 5;
  const int bidx = attn::fp4x128_byte(d >> 1);
  const int shift = (d & 1) ? 4 : 0;
  float sum = 0.f;
  bool any_bad = false;
#pragma unroll 4
  for (int i = 0; i < 64; ++i) {
    const uint8_t e = static_cast<uint8_t>((sm_sc[i] >> (blk * 8)) & 0xFFu);
    if (e == 255u) {
      any_bad = true;
    } else {
      const uint32_t nib = (sm_k[i][bidx] >> shift) & 0xFu;
      sum += attn::e2m1_to_f(nib) * attn::ue8m0_to_f(e);
    }
  }
  if (any_bad) atomicOr(&sm_bad, 1);
  __syncthreads();

  if (sm_bad) {
    if (d < 64) cert_k[static_cast<size_t>(pg) * 64 + d] = 0u;
    if (d == 0) {
      cert_sc[pg] = 0x7f7f7f7fu;
      r_lo_out[pg] = CUDART_INF_F;
      r_hi_out[pg] = CUDART_INF_F;
    }
    return;
  }

  const float mean = sum * (1.f / 64.f);

  // Quantize centroid to Pico MXFP4 per 32-dim warp (blk = d >> 5, lane = d & 31)
  float amax = fabsf(mean);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  uint8_t e_c = 127u;
  if (amax > 0.f) {
    const uint32_t b = __float_as_uint(__fmul_rn(amax, 1.f / 6.f));
    const int e = static_cast<int>((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
    e_c = static_cast<uint8_t>(min(254, max(1, e)));
  }
  const float sc_c = attn::ue8m0_to_f(e_c);
  const float inv = sc_c > 0.f ? (1.f / sc_c) : 0.f;
  const uint32_t qn = attn::f_to_e2m1(fminf(fmaxf(mean * inv, -6.f), 6.f));
  const uint32_t qn_hi = __shfl_down_sync(0xffffffffu, qn, 1);
  if ((d & 1) == 0) sm_qbytes[bidx] = static_cast<uint8_t>((qn & 0xFu) | ((qn_hi & 0xFu) << 4));
  if ((d & 31) == 0) sm_qsc_bytes[blk] = static_cast<uint32_t>(e_c);
  sm_cdec[d] = attn::e2m1_to_f(qn) * sc_c;
  __syncthreads();

  if (d < 64) cert_k[static_cast<size_t>(pg) * 64 + d] = sm_qbytes[d];
  if (d == 0) {
    cert_sc[pg] = sm_qsc_bytes[0] | (sm_qsc_bytes[1] << 8) | (sm_qsc_bytes[2] << 16) | (sm_qsc_bytes[3] << 24);
  }

  // Pass 2: IEEE-754 upward-rounded split radii r_lo (d=0..63) & r_hi (d=64..127)
  // Thread d handles key ki = d & 63, half = d >> 6 (0 = lo, 1 = hi)
  const int ki = d & 63;
  const int half = d >> 6;
  const uint8_t* kptr = &sm_k[ki][0];
  const uint32_t ksc = sm_sc[ki];
  const int d0 = half * 64;
  float r2 = 0.f, k2 = 0.f;
  bool kb = false;
#pragma unroll 4
  for (int j = 0; j < 64; ++j) {
    const float kv = decode_fp4_elem_f(kptr, ksc, d0 + j, kb);
    const float cv = sm_cdec[d0 + j];
    const float df_hi = fmaxf(fabsf(__fsub_ru(kv, cv)), fabsf(__fsub_rd(kv, cv)));
    r2 = __fmaf_ru(df_hi, df_hi, r2);
    k2 = __fmaf_ru(kv, kv, k2);
  }
  if (half == 0) {
    sm_r2_lo[ki] = kb ? CUDART_INF_F : r2;
    sm_k2_lo[ki] = kb ? CUDART_INF_F : k2;
  } else {
    sm_r2_hi[ki] = kb ? CUDART_INF_F : r2;
    sm_k2_hi[ki] = kb ? CUDART_INF_F : k2;
  }
  __syncthreads();

  // Warp 0 reduces lo (64 keys), Warp 1 reduces hi (64 keys) in parallel!
  const int warp = d >> 5;
  const int lane = d & 31;
  if (warp < 2) {
    const float* arr_r = warp == 0 ? sm_r2_lo : sm_r2_hi;
    const float* arr_k = warp == 0 ? sm_k2_lo : sm_k2_hi;
    float mr = fmaxf(arr_r[lane], arr_r[lane + 32]);
    float mk = fmaxf(arr_k[lane], arr_k[lane + 32]);
    const float cv0 = sm_cdec[warp * 64 + lane];
    const float cv1 = sm_cdec[warp * 64 + lane + 32];
    float c2 = __fadd_ru(__fmul_ru(cv0, cv0), __fmul_ru(cv1, cv1));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, o));
      mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, o));
      c2 = __fadd_ru(c2, __shfl_xor_sync(0xffffffffu, c2, o));
    }
    if (lane == 0) {
      // Higham gamma_132 = 132*u32 / (1 - 132*u32) = 7.868e-6 < 1.0e-5f
      constexpr float kGamma132Up = 1.0e-5f;
      const float nr = __fsqrt_ru(mr);
      const float nk = __fsqrt_ru(mk);
      const float nc = __fsqrt_ru(c2);
      const float eff = __fmul_ru(__fadd_ru(nr, __fmul_ru(kGamma132Up, __fadd_ru(nk, nc))), 1.000002f);
      const float out_r = isfinite(eff) ? nextafterf(eff, CUDART_INF_F) : CUDART_INF_F;
      if (warp == 0) r_lo_out[pg] = out_r;
      else r_hi_out[pg] = out_r;
    }
  }
}

// ============================================================================
// Kernel 2: Vectorized 100% FP32 upward-rounded split NoPE/RoPE query norms
// 4 threads per head (each loads 1 uint4 = 16 bytes -> 1 coalesced 64B line per head!)
// Grid: (nr * 32 + 63) / 64 CTAs, Block: 256 threads (64 heads / CTA = 2 rows / CTA!)
// ============================================================================
__global__ void __launch_bounds__(256) q_norms_kernel(
    const uint8_t* __restrict__ q_all,
    const uint32_t* __restrict__ qsc_all,
    int nr,
    float* __restrict__ qnl_out,
    float* __restrict__ qnh_out) {
  const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  const int head_idx = gtid >> 2;  // 0 .. nr * 32 - 1
  const int t = gtid & 3;          // 0..3 within this head
  if (head_idx >= nr * kIdxHeads) return;

  // In Pico's fp4x128_byte 4x4 word transpose, uint4 #t holds 8 nibbles from each of the 4 scale blocks!
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(q_all + static_cast<size_t>(head_idx) * 64) + t);
  float s0 = word_e2m1_sq_sum(v.x);  // Block 0 (dims 0..31)
  float s1 = word_e2m1_sq_sum(v.y);  // Block 1 (dims 32..63)
  float s2 = word_e2m1_sq_sum(v.z);  // Block 2 (dims 64..95)
  float s3 = word_e2m1_sq_sum(v.w);  // Block 3 (dims 96..127)

  // Reduce across the 4 threads of this head (exact: sums of <= 1152.0 in multiples of 0.25!)
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
  s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
  s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
  s3 += __shfl_xor_sync(0xffffffffu, s3, 1);
  s3 += __shfl_xor_sync(0xffffffffu, s3, 2);

  if (t == 0) {
    const uint32_t qsc = __ldg(qsc_all + head_idx);
    const uint8_t e0 = static_cast<uint8_t>(qsc & 0xFFu);
    const uint8_t e1 = static_cast<uint8_t>((qsc >> 8) & 0xFFu);
    const uint8_t e2 = static_cast<uint8_t>((qsc >> 16) & 0xFFu);
    const uint8_t e3 = static_cast<uint8_t>((qsc >> 24) & 0xFFu);
    if (e0 == 255u || e1 == 255u) {
      qnl_out[head_idx] = CUDART_INF_F;
    } else {
      const float b0 = __fmul_ru(__fsqrt_ru(s0), attn::ue8m0_to_f(e0));
      const float b1 = __fmul_ru(__fsqrt_ru(s1), attn::ue8m0_to_f(e1));
      const float nl = __fmul_ru(hypot_ru(b0, b1), 1.000002f);
      qnl_out[head_idx] = isfinite(nl) ? nextafterf(nl, CUDART_INF_F) : CUDART_INF_F;
    }
    if (e2 == 255u || e3 == 255u) {
      qnh_out[head_idx] = CUDART_INF_F;
    } else {
      const float b2 = __fmul_ru(__fsqrt_ru(s2), attn::ue8m0_to_f(e2));
      const float b3 = __fmul_ru(__fsqrt_ru(s3), attn::ue8m0_to_f(e3));
      const float nh = __fmul_ru(hypot_ru(b2, b3), 1.000002f);
      qnh_out[head_idx] = isfinite(nh) ? nextafterf(nh, CUDART_INF_F) : CUDART_INF_F;
    }
  }
}

// Conservative BF16 upper-bound contribution of one head h for dot dc +/- rad and truncated BF16 weight w_bf.
__device__ __forceinline__ float head_bf16_ub(float dc, float qnl, float qnh, float rlo, float rhi, float w_bf, float& abs_acc) {
  const float rad_raw = __fmaf_ru(qnl, rlo, __fmul_ru(qnh, rhi));
  const float rad = __fmaf_ru(rad_raw, 1.00001f, 1e-35f);
  if (!isfinite(dc) || !isfinite(rad) || !isfinite(w_bf)) return CUDART_INF_F;
  if (w_bf == 0.f) return 0.f;
  float term;
  if (w_bf > 0.f) {
    const float hi_d = attn::bf2f(f2bf_up(fmaxf(__fadd_ru(dc, rad), 0.f)));
    term = attn::bf2f(f2bf_up(__fmul_ru(hi_d, w_bf)));
  } else {
    const float lo_d = attn::bf2f(f2bf_dn(fmaxf(__fsub_rd(dc, rad), 0.f)));
    term = attn::bf2f(f2bf_up(__fmul_ru(lo_d, w_bf)));
  }
  abs_acc = __fadd_ru(abs_acc, fabsf(term));
  return term;
}

// ============================================================================
// Kernel 3a: Fast MXFP4 Tensor-Core Page Screening (64x fewer keys than full scan!)
// Grid: (ceil(num_pages/128), ceil(nr/16)), Block: 256 threads (8 warps x 16 pages = 128 pages/CTA)
// ============================================================================
struct ScreenArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const float* qnl;
  const float* qnh;
  const int* pos;
  int nr, ratio;
  const uint8_t* cert_k;
  const uint32_t* cert_sc;
  const float* r_lo;
  const float* r_hi;
  int num_pages, ub_stride;
  uint16_t* ub_key;
};

constexpr int kScrThreads = 256;
constexpr int kScrPages = 128;  // 8 warps * 16 pages/warp
constexpr int kScrRows = 8;

struct ScrSmem {
  uint8_t q[kScrRows][kIdxHeads][64];   // 16 KiB
  uint32_t sc[kScrRows][kIdxHeads];     // 1 KiB
  float w_bf[kScrRows][kIdxHeads];      // 1 KiB
  float qnl[kScrRows][kIdxHeads];       // 1 KiB
  float qnh[kScrRows][kIdxHeads];       // 1 KiB
  int len[kScrRows];
};

__global__ void __launch_bounds__(kScrThreads) screen_pages_kernel(ScreenArgs a) {
  const int pg_base = blockIdx.x * kScrPages;
  const int r0 = blockIdx.y * kScrRows;
  const int nr = min(kScrRows, a.nr - r0);
  if (pg_base >= a.num_pages || nr <= 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  __shared__ __align__(16) ScrSmem sm;

  const uint8_t* qs = a.q + static_cast<size_t>(r0) * kIdxHeads * 64;
  for (int i = tid; i < nr * kIdxHeads * 4; i += kScrThreads) {
    pa::cp16(&sm.q[0][0][0] + i * 16, qs + i * 16, true);
  }
  for (int i = tid; i < nr * kIdxHeads; i += kScrThreads) {
    const int rr = i / kIdxHeads, h = i % kIdxHeads;
    const size_t idx = static_cast<size_t>(r0 + rr) * kIdxHeads + h;
    sm.sc[rr][h] = __ldg(a.qsc + idx);
    const uint32_t wb = __float_as_uint(__ldg(a.w + idx)) & 0xFFFF0000u;
    sm.w_bf[rr][h] = __uint_as_float(wb);
    sm.qnl[rr][h] = __ldg(a.qnl + idx);
    sm.qnh[rr][h] = __ldg(a.qnh + idx);
  }
  if (tid < nr) sm.len[tid] = (__ldg(a.pos + r0 + tid) + 1) / a.ratio;
  pa::cp_commit();

  const int p_warp = pg_base + warp * 16;
  const int p0 = p_warp + g, p1 = p_warp + 8 + g;
  uint4 k0 = make_uint4(0, 0, 0, 0), k1 = make_uint4(0, 0, 0, 0);
  uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
  float rlo0 = CUDART_INF_F, rhi0 = CUDART_INF_F, rlo1 = CUDART_INF_F, rhi1 = CUDART_INF_F;
  if (p0 < a.num_pages) {
    k0 = __ldg(reinterpret_cast<const uint4*>(a.cert_k + static_cast<size_t>(p0) * 64) + t);
    s0 = __ldg(a.cert_sc + p0);
    rlo0 = __ldg(a.r_lo + p0);
    rhi0 = __ldg(a.r_hi + p0);
  }
  if (p1 < a.num_pages) {
    k1 = __ldg(reinterpret_cast<const uint4*>(a.cert_k + static_cast<size_t>(p1) * 64) + t);
    s1 = __ldg(a.cert_sc + p1);
    rlo1 = __ldg(a.r_lo + p1);
    rhi1 = __ldg(a.r_hi + p1);
  }
  const uint32_t sa = (t & 1) ? s1 : s0;

  pa::cp_wait_all();
  __syncthreads();

  for (int rr = 0; rr < nr; ++rr) {
    const int len = sm.len[rr];
    const int full_pages = len >> 6;
    const int valid_pages = (len + 63) >> 6;

    float d[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int h = nt * 8 + g;
      const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[rr][h][16 * t]);
      const uint32_t qs = sm.sc[rr][h];
      d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
      pa::mma_fp4(d[nt], k0.x, k1.x, k0.y, k1.y, qv.x, qv.y, sa & 0xffff, qs & 0xffff);
      pa::mma_fp4(d[nt], k0.z, k1.z, k0.w, k1.w, qv.z, qv.w, sa >> 16, qs >> 16);
    }

    float u0 = 0.f, abs0 = 0.f, u1 = 0.f, abs1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int h0 = nt * 8 + 2 * t;
      const int h1 = h0 + 1;
      u0 = __fadd_ru(u0, head_bf16_ub(d[nt][0], sm.qnl[rr][h0], sm.qnh[rr][h0], rlo0, rhi0, sm.w_bf[rr][h0], abs0));
      u0 = __fadd_ru(u0, head_bf16_ub(d[nt][1], sm.qnl[rr][h1], sm.qnh[rr][h1], rlo0, rhi0, sm.w_bf[rr][h1], abs0));
      u1 = __fadd_ru(u1, head_bf16_ub(d[nt][2], sm.qnl[rr][h0], sm.qnh[rr][h0], rlo1, rhi1, sm.w_bf[rr][h0], abs1));
      u1 = __fadd_ru(u1, head_bf16_ub(d[nt][3], sm.qnl[rr][h1], sm.qnh[rr][h1], rlo1, rhi1, sm.w_bf[rr][h1], abs1));
    }
    u0 = __fadd_ru(u0, __shfl_xor_sync(0xffffffffu, u0, 1));
    u0 = __fadd_ru(u0, __shfl_xor_sync(0xffffffffu, u0, 2));
    abs0 = __fadd_ru(abs0, __shfl_xor_sync(0xffffffffu, abs0, 1));
    abs0 = __fadd_ru(abs0, __shfl_xor_sync(0xffffffffu, abs0, 2));
    u1 = __fadd_ru(u1, __shfl_xor_sync(0xffffffffu, u1, 1));
    u1 = __fadd_ru(u1, __shfl_xor_sync(0xffffffffu, u1, 2));
    abs1 = __fadd_ru(abs1, __shfl_xor_sync(0xffffffffu, abs1, 1));
    abs1 = __fadd_ru(abs1, __shfl_xor_sync(0xffffffffu, abs1, 2));

    if (t == 0) {
      uint16_t* row_ub = a.ub_key + static_cast<size_t>(r0 + rr) * a.ub_stride;
      if (p0 < a.num_pages) {
        uint16_t k;
        if (p0 >= valid_pages) k = 0u;
        else if (p0 >= full_pages || !isfinite(u0) || !isfinite(abs0)) k = 0xFFFFu;
        else {
          const float fin = __fadd_ru(__fmaf_ru(2.0e-5f, abs0, u0), 1e-34f);
          k = isfinite(fin) ? static_cast<uint16_t>(key_from_bf16(f2bf_up(fin))) : 0xFFFFu;
        }
        row_ub[p0] = k;
      }
      if (p1 < a.num_pages) {
        uint16_t k;
        if (p1 >= valid_pages) k = 0u;
        else if (p1 >= full_pages || !isfinite(u1) || !isfinite(abs1)) k = 0xFFFFu;
        else {
          const float fin = __fadd_ru(__fmaf_ru(2.0e-5f, abs1, u1), 1e-34f);
          k = isfinite(fin) ? static_cast<uint16_t>(key_from_bf16(f2bf_up(fin))) : 0xFFFFu;
        }
        row_ub[p1] = k;
      }
    }
  }
}

// ============================================================================
// Kernel 3b: Fast 1-pass radix top-16 seed page selection + exact seed scoring
// + parallel 128-thread kmax threshold + survival bitmasks.
// Grid: nr (1 CTA per query row), Block: 128 threads (4 warps)
// ============================================================================
struct SeedArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int nr, ratio, kmax;
  const uint8_t* k;
  const uint32_t* ksc;
  const uint16_t* ub_key;
  int num_pages, ub_stride;
  uint16_t* keys;
  int keys_stride;
  uint16_t* thresh_out;
  uint32_t* page_mask;
  uint32_t* score_mask;
  int mask_words;
  uint64_t* stats;
};

__global__ void __launch_bounds__(128) seed_and_mask_kernel(SeedArgs a) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int len = (__ldg(a.pos + r) + 1) / a.ratio;
  const int full_pages = min(a.num_pages, len >> 6);
  const int valid_pages = min(a.num_pages, (len + 63) >> 6);

  uint32_t* pm = a.page_mask + static_cast<size_t>(r) * a.mask_words;
  uint32_t* sm_out = a.score_mask + static_cast<size_t>(r) * a.mask_words;
  const uint16_t* rub = a.ub_key + static_cast<size_t>(r) * a.ub_stride;

  // Fallback: too few full pages -> mark all valid pages for full scan (no pruning)
  if (full_pages < kSeedPages || len <= a.kmax) {
    for (int w = tid; w < a.mask_words; w += 128) {
      const int p0 = w * 32;
      uint32_t bits = 0u;
      if (p0 < valid_pages) {
        const int cnt = min(32, valid_pages - p0);
        bits = (cnt == 32) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
      }
      pm[w] = bits;
      sm_out[w] = bits;
    }
    if (tid == 0) a.thresh_out[r] = 0u;
    return;
  }

  __shared__ uint8_t sq[kIdxHeads][64];
  __shared__ uint32_t ssc[kIdxHeads];
  __shared__ float sw[kIdxHeads];
  __shared__ int seed_pg[kSeedPages];
  __shared__ uint16_t seed_keys[kSeedPages * kPageKeys];  // 1024 keys
  __shared__ uint32_t shist[2048];
  __shared__ uint32_t shist2[32];
  __shared__ uint32_t wtmp[4];
  __shared__ uint32_t s_info[4];

  // Stage query row r once asynchronously while picking top-16 seed pages!
  for (int i = tid; i < kIdxHeads * 4; i += 128) {
    pa::cp16(&sq[0][0] + i * 16, a.q + static_cast<size_t>(r) * kIdxHeads * 64 + i * 16, true);
  }
  if (tid < kIdxHeads) {
    ssc[tid] = __ldg(a.qsc + static_cast<size_t>(r) * kIdxHeads + tid);
    sw[tid] = __ldg(a.w + static_cast<size_t>(r) * kIdxHeads + tid);
  }
  pa::cp_commit();

  // Fast 2-pass coarse-histogram top-16 seed selection (ZERO O(16*full_pages) loops!)
  // Map 0xFFFF -> 0 so finite high-UB pages are always preferred as seeds.
  for (int i = tid; i < 2048; i += 128) shist[i] = 0u;
  if (tid < 4) s_info[tid] = 0u;
  __syncthreads();

  for (int p = tid; p < full_pages; p += 128) {
    const uint32_t v = __ldg(rub + p);
    const uint32_t rv = (v == 0xFFFFu) ? 0u : v;
    atomicAdd(&shist[rv >> 5], 1u);
  }
  __syncthreads();

  // Parallel 128-thread descending scan over shist[2047..0] (16 bins/thread) to locate 16th-largest bin
  {
    const int b_hi = 2047 - tid * 16;
    uint32_t my_sum = 0u;
#pragma unroll
    for (int k = 0; k < 16; ++k) my_sum += shist[b_hi - k];
    const uint32_t pre = blk_excl_scan_128(my_sum, wtmp, nullptr);
    if (pre < static_cast<uint32_t>(kSeedPages) && pre + my_sum >= static_cast<uint32_t>(kSeedPages)) {
      uint32_t acc = pre;
      for (int k = 0; k < 16; ++k) {
        const uint32_t c = shist[b_hi - k];
        if (acc + c >= static_cast<uint32_t>(kSeedPages)) {
          s_info[0] = static_cast<uint32_t>(b_hi - k);
          s_info[1] = acc;  // pages strictly above seed_bin
          break;
        }
        acc += c;
      }
    }
  }
  __syncthreads();

  const uint32_t seed_bin = s_info[0];
  const uint32_t seed_above = s_info[1];
  const uint32_t seed_need = static_cast<uint32_t>(kSeedPages) - seed_above;
  // Collect exactly kSeedPages pages: all strictly above seed_bin, plus first seed_need in seed_bin
  if (tid == 0) {
    s_info[2] = 0u;          // cursor for > seed_bin (fills [0 .. seed_above-1])
    s_info[3] = seed_above;  // cursor for == seed_bin (fills [seed_above .. 15])
  }
  __syncthreads();

  for (int p = tid; p < full_pages; p += 128) {
    const uint32_t v = __ldg(rub + p);
    const uint32_t rv = (v == 0xFFFFu) ? 0u : v;
    const uint32_t b = rv >> 5;
    if (b > seed_bin) {
      const uint32_t idx = atomicAdd(&s_info[2], 1u);
      if (idx < seed_above) seed_pg[idx] = p;
    } else if (b == seed_bin) {
      const uint32_t idx = atomicAdd(&s_info[3], 1u);
      if (idx < static_cast<uint32_t>(kSeedPages)) seed_pg[idx] = p;
    }
  }
  (void)seed_need;

  pa::cp_wait_all();
  __syncthreads();

  // Pack wpk exactly like prefill_index.cu
  uint32_t wpk[4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const float2 ww = *reinterpret_cast<const float2*>(&sw[nt * 8 + 2 * t]);
    wpk[nt] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
  }
  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;

  // Exact score of the 16 seed pages (4 warps x 16 keys = 64 keys/page!) with coalesced uint32 stores!
  uint16_t* row_keys = a.keys + static_cast<size_t>(r) * a.keys_stride;
  for (int s = 0; s < kSeedPages; ++s) {
    const int pg = seed_pg[s];
    const int i0 = pg * kPageKeys + warp * 16;
    const int p0 = i0 + g, p1 = i0 + 8 + g;
    const uint4 k0 = __ldg(reinterpret_cast<const uint4*>(a.k + static_cast<size_t>(p0) * 64) + t);
    const uint4 k1 = __ldg(reinterpret_cast<const uint4*>(a.k + static_cast<size_t>(p1) * 64) + t);
    const uint32_t s0 = __ldg(a.ksc + p0);
    const uint32_t s1 = __ldg(a.ksc + p1);
    const uint32_t sa = (t & 1) ? s1 : s0;

    float d[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int h = nt * 8 + g;
      const uint4 qv = *reinterpret_cast<const uint4*>(&sq[h][16 * t]);
      const uint32_t qs = ssc[h];
      d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
      pa::mma_fp4(d[nt], k0.x, k1.x, k0.y, k1.y, qv.x, qv.y, sa & 0xffff, qs & 0xffff);
      pa::mma_fp4(d[nt], k0.z, k1.z, k0.w, k1.w, qv.z, qv.w, sa >> 16, qs >> 16);
    }
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[nt][0], d[nt][1]), wpk[nt]);
      const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[nt][2], d[nt][3]), wpk[nt]);
      acc0 = __fadd_rn(acc0, __uint_as_float(u01 << 16));
      acc0 = __fadd_rn(acc0, __uint_as_float(u01 & 0xffff0000u));
      acc1 = __fadd_rn(acc1, __uint_as_float(u23 << 16));
      acc1 = __fadd_rn(acc1, __uint_as_float(u23 & 0xffff0000u));
    }
    acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
    acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
    acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
    acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
    const uint32_t key0 = key_from_bf16(attn::f2bf(acc0));
    const uint32_t key1 = key_from_bf16(attn::f2bf(acc1));
    const uint32_t kv = (t == 0) ? key0 : key1;
    const uint32_t lo = __shfl_sync(0xffffffffu, kv, src_lo);
    const uint32_t hi = __shfl_sync(0xffffffffu, kv, src_hi);
    if (lane < 8) {
      const uint32_t wd = lo | (hi << 16);
      reinterpret_cast<uint32_t*>(row_keys + i0)[lane] = wd;
      reinterpret_cast<uint32_t*>(seed_keys + s * kPageKeys + warp * 16)[lane] = wd;
    }
  }

  // Exact kmax-th largest key among the 1024 scored seed keys via parallel 128-thread radix scan!
  for (int i = tid; i < 2048; i += 128) shist[i] = 0u;
  if (tid < 32) shist2[tid] = 0u;
  if (tid < 4) s_info[tid] = 0u;
  __syncthreads();

  for (int i = tid; i < kSeedPages * kPageKeys; i += 128) {
    const uint32_t k = seed_keys[i];
    if (k) atomicAdd(&shist[k >> 5], 1u);
  }
  __syncthreads();

  {
    const int b_hi = 2047 - tid * 16;
    uint32_t my_sum = 0u;
#pragma unroll
    for (int k = 0; k < 16; ++k) my_sum += shist[b_hi - k];
    const uint32_t pre = blk_excl_scan_128(my_sum, wtmp, nullptr);
    if (pre < static_cast<uint32_t>(a.kmax) && pre + my_sum >= static_cast<uint32_t>(a.kmax)) {
      uint32_t acc = pre;
      for (int k = 0; k < 16; ++k) {
        const uint32_t c = shist[b_hi - k];
        if (acc + c >= static_cast<uint32_t>(a.kmax)) {
          s_info[0] = static_cast<uint32_t>(b_hi - k);
          s_info[1] = acc;
          break;
        }
        acc += c;
      }
    }
  }
  __syncthreads();

  const uint32_t bin = s_info[0];
  const uint32_t above = s_info[1];
  for (int i = tid; i < kSeedPages * kPageKeys; i += 128) {
    const uint32_t k = seed_keys[i];
    if (k && (k >> 5) == bin) atomicAdd(&shist2[k & 31u], 1u);
  }
  __syncthreads();

  // Warp 0 finds exact sub-bin in 32-lane parallel scan (0 serial loops!)
  if (warp == 0) {
    const uint32_t c = shist2[31 - lane];
    uint32_t x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    const uint32_t pre = above + (x - c);
    if (pre < static_cast<uint32_t>(a.kmax) && pre + c >= static_cast<uint32_t>(a.kmax)) {
      const uint32_t th = (bin << 5) | static_cast<uint32_t>(31 - lane);
      s_info[2] = th;
      a.thresh_out[r] = static_cast<uint16_t>(th);
    }
  }
  __syncthreads();

  // Emit page_mask (all surviving pages) and score_mask (surviving non-seed pages).
  // Strict `<` pruning: only prune when ub_key[r][p] < th (so ties & 0xFFFF tail pages ALWAYS survive!).
  const uint32_t th = s_info[2];
  uint32_t local_pruned = 0u;
  for (int w = tid; w < a.mask_words; w += 128) {
    const int p0 = w * 32;
    uint32_t pbits = 0u, sbits = 0u;
    if (p0 < valid_pages) {
      const int cnt = min(32, valid_pages - p0);
      // Pre-compute seed bitmask for this 32-page word once!
      uint32_t seed_bits = 0u;
#pragma unroll
      for (int s = 0; s < kSeedPages; ++s) {
        const int sp = seed_pg[s];
        if (sp >= p0 && sp < p0 + cnt) seed_bits |= (1u << (sp - p0));
      }
      for (int bit = 0; bit < cnt; ++bit) {
        const uint32_t mask = 1u << bit;
        if (seed_bits & mask) {
          pbits |= mask;
        } else {
          const int p = p0 + bit;
          if (p >= full_pages || __ldg(rub + p) >= th) {
            pbits |= mask;
            sbits |= mask;
          } else {
            ++local_pruned;
          }
        }
      }
    }
    pm[w] = pbits;
    sm_out[w] = sbits;
  }
  if (a.stats) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_pruned += __shfl_xor_sync(0xffffffffu, local_pruned, o);
    if (lane == 0 && local_pruned > 0) atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats[1]), static_cast<unsigned long long>(local_pruned));
    if (tid == 0) atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats[0]), static_cast<unsigned long long>(valid_pages));
  }
}

// ============================================================================
// Kernel 4: Pruned Exact Scoring (4 pages = 256 keys/CTA, 8 warps x 2 tiles/warp
// matching stock score_p_kernel MMA ILP, 64 rows/CTA, double-buffered 8-row Q stages,
// fast 4-page CTA exit AND warp-uniform single-page skipping!)
// Grid: (ceil(num_pages / 4), ceil(nr / 64)), Block: 256 threads (8 warps)
// ============================================================================
struct PrunedScoreArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int nr, ratio;
  const uint8_t* k;
  const uint32_t* ksc;
  int max_n;
  const uint32_t* score_mask;
  int mask_words;
  uint16_t* keys;
  int keys_stride;
};

constexpr int kPRowsCTA = 64;
constexpr int kPStage = 8;
constexpr int kPTiles = 2;  // 2 tiles x 16 = 32 keys/warp -> 2 warps = 1 page (64 keys), 8 warps = 4 pages (256 keys)

struct PSmem {
  uint8_t q[2][kPStage][kIdxHeads][64];  // 32 KiB (double buffered!)
  uint32_t sc[2][kPStage][kIdxHeads];    // 2 KiB
  float w[2][kPStage][kIdxHeads];        // 2 KiB
  int len[2][kPStage];                   // 64 B
  int active_rows[kPRowsCTA];            // 256 B
  uint8_t active_pmask[kPRowsCTA];       // 64 B (4-bit mask of which of the 4 pages row needs)
  int wcnt[2];
  uint32_t any_pmask;
};

__global__ void __launch_bounds__(256) score_pruned_p_kernel(PrunedScoreArgs a) {
  const int pg0 = blockIdx.x * 4;
  const int base = pg0 * kPageKeys;  // multiple of 256
  const int r0 = blockIdx.y * kPRowsCTA;
  const int nr = min(kPRowsCTA, a.nr - r0);
  if (nr <= 0 || base >= a.max_n) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  __shared__ __align__(16) PSmem sm;

  // Warps 0 & 1 inspect all up-to-64 rows in parallel: extract 4-bit nibble for pages pg0..pg0+3
  const int mw = pg0 >> 5;
  const int sh = pg0 & 31;  // always a multiple of 4 in 0..28!
  uint32_t my_pmask = 0u;
  uint32_t my_ballot = 0u;
  if (warp < 2) {
    const int rr = tid;  // 0..63
    if (rr < nr) {
      my_pmask = (__ldg(a.score_mask + static_cast<size_t>(r0 + rr) * a.mask_words + mw) >> sh) & 0xFu;
    }
    my_ballot = __ballot_sync(0xffffffffu, my_pmask != 0u);
    uint32_t or_mask = my_pmask;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) or_mask |= __shfl_xor_sync(0xffffffffu, or_mask, o);
    if (lane == 0) {
      sm.wcnt[warp] = __popc(my_ballot);
      sm.len[0][warp] = static_cast<int>(or_mask);
    }
  }
  __syncthreads();

  const int na0 = sm.wcnt[0];
  const int na = na0 + sm.wcnt[1];
  if (na == 0) return;  // FAST EXIT: all 4 pages x 64 rows pruned!

  const uint32_t any_pmask = static_cast<uint32_t>(sm.len[0][0] | sm.len[0][1]);
  if (warp < 2 && my_pmask != 0u) {
    const int idx = (warp == 0 ? 0 : na0) + __popc(my_ballot & ((1u << lane) - 1u));
    sm.active_rows[idx] = r0 + tid;
    sm.active_pmask[idx] = static_cast<uint8_t>(my_pmask);
  }
  __syncthreads();

  auto stage = [&](int a0, int st) {
    const int cnt = min(kPStage, na - a0);
    for (int i = tid; i < cnt * kIdxHeads * 4; i += 256) {
      const int ai = i >> 7;
      const int rem = i & 127;
      const int r = sm.active_rows[a0 + ai];
      pa::cp16(&sm.q[st][ai][0][0] + rem * 16, a.q + static_cast<size_t>(r) * kIdxHeads * 64 + rem * 16, true);
    }
    for (int i = tid; i < cnt * (kIdxHeads / 4); i += 256) {
      const int ai = i >> 3;
      const int q4 = i & 7;
      const int r = sm.active_rows[a0 + ai];
      pa::cp16(&sm.sc[st][ai][q4 * 4], a.qsc + static_cast<size_t>(r) * kIdxHeads + q4 * 4, true);
      pa::cp16(&sm.w[st][ai][q4 * 4], a.w + static_cast<size_t>(r) * kIdxHeads + q4 * 4, true);
    }
    if (tid < cnt) sm.len[st][tid] = (__ldg(a.pos + sm.active_rows[a0 + tid]) + 1) / a.ratio;
  };

  stage(0, 0);
  pa::cp_commit();

  // Warp owns 2 tiles (32 keys) inside single page pg_in_blk = warp >> 1!
  const uint32_t warp_bit = 1u << (warp >> 1);
  const bool warp_active = (any_pmask & warp_bit) != 0u;

  uint4 k0[kPTiles], k1[kPTiles];
  uint32_t sa[kPTiles];
  if (warp_active) {
#pragma unroll
    for (int j = 0; j < kPTiles; ++j) {
      const int i0 = base + (warp * kPTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
      k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
      uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
      if (p0 < a.max_n) {
        k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + static_cast<size_t>(p0) * 64) + t);
        s0 = __ldg(a.ksc + p0);
      }
      if (p1 < a.max_n) {
        k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + static_cast<size_t>(p1) * 64) + t);
        s1 = __ldg(a.ksc + p1);
      }
      sa[j] = (t & 1) ? s1 : s0;
    }
  }
  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;

  for (int a0 = 0, it = 0; a0 < na; a0 += kPStage, ++it) {
    const int st = it & 1;
    const int cnt = min(kPStage, na - a0);
    pa::cp_wait_all();
    __syncthreads();
    if (a0 + kPStage < na) stage(a0 + kPStage, st ^ 1);
    pa::cp_commit();

    if (!warp_active) continue;

    for (int ai = 0; ai < cnt; ++ai) {
      // Warp-uniform single-page skip: ZERO intra-warp divergence!
      if ((sm.active_pmask[a0 + ai] & warp_bit) == 0u) continue;
      const int r = sm.active_rows[a0 + ai];
      const int len = sm.len[st][ai];
      float d[kPTiles][4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int h = nt * 8 + g;
        const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][ai][h][16 * t]);
        const uint32_t qs = sm.sc[st][ai][h];
#pragma unroll
        for (int j = 0; j < kPTiles; ++j) {
          d[j][nt][0] = d[j][nt][1] = d[j][nt][2] = d[j][nt][3] = 0.f;
          pa::mma_fp4(d[j][nt], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffff, qs & 0xffff);
          pa::mma_fp4(d[j][nt], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
        }
      }
      uint32_t wpk[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][ai][nt * 8 + 2 * t]);
        wpk[nt] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
      }
      uint32_t kv[kPTiles];
#pragma unroll
      for (int j = 0; j < kPTiles; ++j) {
        const int i0 = base + (warp * kPTiles + j) * 16;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][0], d[j][nt][1]), wpk[nt]);
          const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2], d[j][nt][3]), wpk[nt]);
          acc0 = __fadd_rn(acc0, __uint_as_float(u01 << 16));
          acc0 = __fadd_rn(acc0, __uint_as_float(u01 & 0xffff0000u));
          acc1 = __fadd_rn(acc1, __uint_as_float(u23 << 16));
          acc1 = __fadd_rn(acc1, __uint_as_float(u23 & 0xffff0000u));
        }
        acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
        acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
        acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
        acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
        const uint32_t key0 = (i0 + g < len) ? key_from_bf16(attn::f2bf(acc0)) : 0u;
        const uint32_t key1 = (i0 + 8 + g < len) ? key_from_bf16(attn::f2bf(acc1)) : 0u;
        kv[j] = (t == 0) ? key0 : key1;
      }
      uint32_t wd = 0u;
#pragma unroll
      for (int j = 0; j < kPTiles; ++j) {
        const uint32_t lo = __shfl_sync(0xffffffffu, kv[j], src_lo);
        const uint32_t hi = __shfl_sync(0xffffffffu, kv[j], src_hi);
        if ((lane >> 3) == j) wd = lo | (hi << 16);
      }
      const int out_off = base + warp * kPTiles * 16;
      if (lane < 8 * kPTiles && out_off + 2 * lane < a.keys_stride) {
        reinterpret_cast<uint32_t*>(a.keys + static_cast<size_t>(r) * a.keys_stride + out_off)[lane] = wd;
      }
    }
  }
}

// ============================================================================
// Kernel 5: Vectorized Masked Exact Top-K Selection (128-bit uint4 loads = 8 keys/thread,
// 32 pages = 2,048 keys per step, parallel mask compaction & parallel 256-thread radix scan!)
// Grid: nr (1 CTA per query row), Block: 256 threads
// ============================================================================
struct MaskedTopkArgs {
  const uint16_t* keys;
  int keys_stride;
  const int* pos;
  int ratio, kmax;
  const uint32_t* page_mask;
  int mask_words, num_pages;
  int* out_pos;
  uint16_t* out_key;
};

__device__ __forceinline__ void unpack_u4_keys(uint4 v, uint16_t out[8]) {
  out[0] = static_cast<uint16_t>(v.x & 0xFFFFu);
  out[1] = static_cast<uint16_t>(v.x >> 16);
  out[2] = static_cast<uint16_t>(v.y & 0xFFFFu);
  out[3] = static_cast<uint16_t>(v.y >> 16);
  out[4] = static_cast<uint16_t>(v.z & 0xFFFFu);
  out[5] = static_cast<uint16_t>(v.z >> 16);
  out[6] = static_cast<uint16_t>(v.w & 0xFFFFu);
  out[7] = static_cast<uint16_t>(v.w >> 16);
}

__global__ void __launch_bounds__(256) select_masked_topk_kernel(MaskedTopkArgs a) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = (__ldg(a.pos + r) + 1) / a.ratio;
  const int K = min(a.kmax, len);

  const uint16_t* row = a.keys + static_cast<size_t>(r) * a.keys_stride;
  const uint32_t* pm = a.page_mask + static_cast<size_t>(r) * a.mask_words;
  int* opos = a.out_pos + static_cast<size_t>(r) * a.kmax;
  uint16_t* okey = a.out_key + static_cast<size_t>(r) * a.kmax;

  if (K <= 0) {
    for (int i = tid; i < a.kmax; i += 256) { opos[i] = -1; okey[i] = 0; }
    return;
  }

  __shared__ uint32_t hist[2048];               // 8 KiB
  __shared__ uint32_t hist2[32];                // 128 B
  __shared__ uint32_t wtmp[8];                  // 32 B
  __shared__ uint16_t surv_pages[kMaxPagesCap]; // 16 KiB (strictly ascending surviving page IDs)
  __shared__ uint32_t info[4];                  // bin, above, theta, need

  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  if (tid < 32) hist2[tid] = 0u;
  if (tid < 4) info[tid] = 0u;

  // Parallel compaction of surviving pages in strictly ascending order (mask_words <= 256!)
  uint32_t bits = (tid < a.mask_words) ? __ldg(pm + tid) : 0u;
  // Clear any bits beyond num_pages
  if (tid < a.mask_words) {
    const int rem = a.num_pages - (tid << 5);
    if (rem <= 0) bits = 0u;
    else if (rem < 32) bits &= ((1u << rem) - 1u);
  }
  uint32_t ns_u = 0u;
  uint32_t dst = blk_excl_scan_256(static_cast<uint32_t>(__popc(bits)), wtmp, &ns_u);
  while (bits) {
    const int b = __ffs(bits) - 1;
    bits &= bits - 1u;
    surv_pages[dst++] = static_cast<uint16_t>((tid << 5) + b);
  }
  __syncthreads();
  const int ns = static_cast<int>(ns_u);

  const int pg_slot = tid >> 3;    // 0..31 (32 pages per iteration!)
  const int sub8 = (tid & 7) << 3; // 0, 8, 16, ..., 56 within the 64-key page

  // Pass 1: vectorized 128-bit histogram over ONLY surviving pages (32 pages = 2,048 keys/step!)
  for (int base = 0; base < ns; base += 32) {
    const int pi = base + pg_slot;
    if (pi < ns) {
      const int pos0 = static_cast<int>(surv_pages[pi]) * kPageKeys + sub8;
      if (pos0 < len) {
        uint16_t kv[8];
        if (pos0 + 8 <= len) {
          unpack_u4_keys(__ldg(reinterpret_cast<const uint4*>(row + pos0)), kv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (kv[j]) atomicAdd(&hist[kv[j] >> 5], 1u);
          }
        } else {
          for (int j = 0; j < len - pos0; ++j) {
            const uint32_t k = __ldg(row + pos0 + j);
            if (k) atomicAdd(&hist[k >> 5], 1u);
          }
        }
      }
    }
  }
  __syncthreads();

  // Parallel 256-thread descending scan over hist[2047..0] (8 bins/thread — ZERO serial loop!)
  uint32_t total_nz = 0u;
  int K_eff = K;
  {
    const int b_hi = 2047 - tid * 8;
    uint32_t my_sum = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) my_sum += hist[b_hi - k];
    const uint32_t pre = blk_excl_scan_256(my_sum, wtmp, &total_nz);
    K_eff = min(K, static_cast<int>(total_nz));
    if (K_eff > 0 && pre < static_cast<uint32_t>(K_eff) && pre + my_sum >= static_cast<uint32_t>(K_eff)) {
      uint32_t acc = pre;
      for (int k = 0; k < 8; ++k) {
        const uint32_t c = hist[b_hi - k];
        if (acc + c >= static_cast<uint32_t>(K_eff)) {
          info[0] = static_cast<uint32_t>(b_hi - k);
          info[1] = acc;
          break;
        }
        acc += c;
      }
    }
  }
  __syncthreads();

  if (K_eff <= 0) {
    for (int i = tid; i < a.kmax; i += 256) { opos[i] = -1; okey[i] = 0; }
    return;
  }
  const uint32_t bin = info[0];
  const uint32_t above = info[1];

  // Pass 2: vectorized 128-bit sub-bin histogram for `bin` ONLY over surviving pages
  for (int base = 0; base < ns; base += 32) {
    const int pi = base + pg_slot;
    if (pi < ns) {
      const int pos0 = static_cast<int>(surv_pages[pi]) * kPageKeys + sub8;
      if (pos0 < len) {
        if (pos0 + 8 <= len) {
          uint16_t kv[8];
          unpack_u4_keys(__ldg(reinterpret_cast<const uint4*>(row + pos0)), kv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (kv[j] && (kv[j] >> 5) == bin) atomicAdd(&hist2[kv[j] & 31u], 1u);
          }
        } else {
          for (int j = 0; j < len - pos0; ++j) {
            const uint32_t k = __ldg(row + pos0 + j);
            if (k && (k >> 5) == bin) atomicAdd(&hist2[k & 31u], 1u);
          }
        }
      }
    }
  }
  __syncthreads();

  // Warp 0 finds exact (theta, need) in parallel across 32 lanes
  if (warp == 0) {
    const uint32_t c = hist2[31 - lane];
    uint32_t x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    const uint32_t pre = above + (x - c);
    if (pre < static_cast<uint32_t>(K_eff) && pre + c >= static_cast<uint32_t>(K_eff)) {
      info[2] = (bin << 5) | static_cast<uint32_t>(31 - lane);
      info[3] = static_cast<uint32_t>(K_eff) - pre;
    }
  }
  __syncthreads();

  const uint32_t theta = info[2];
  const uint32_t need = info[3];

  // Pass 3: vectorized 128-bit emission of exact top-K in strictly ascending position order!
  uint32_t sel_base = 0u, tie_base = 0u;
  for (int base = 0; base < ns; base += 32) {
    const int pi = base + pg_slot;
    int pos0 = -1;
    int n_elem = 0;
    uint16_t kv[8] = {};
    uint32_t gt_cnt = 0u, eq_cnt = 0u;
    if (pi < ns) {
      pos0 = static_cast<int>(surv_pages[pi]) * kPageKeys + sub8;
      if (pos0 < len) {
        n_elem = min(8, len - pos0);
        if (n_elem == 8) {
          unpack_u4_keys(__ldg(reinterpret_cast<const uint4*>(row + pos0)), kv);
        } else {
          for (int j = 0; j < n_elem; ++j) kv[j] = __ldg(row + pos0 + j);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j < n_elem) {
            const uint32_t k = kv[j];
            if (k > theta) ++gt_cnt;
            else if (k == theta && k != 0u) ++eq_cnt;
          }
        }
      }
    }
    uint32_t tot = 0u;
    const uint32_t p = blk_excl_scan_256((gt_cnt << 16) | eq_cnt, wtmp, &tot);
    uint32_t g_cur = sel_base + (p >> 16);
    uint32_t e_cur = tie_base + (p & 0xFFFFu);
    if (gt_cnt || (eq_cnt && e_cur < need)) {
      for (int j = 0; j < n_elem; ++j) {
        const uint32_t k = kv[j];
        if (k > theta) {
          const uint32_t out_idx = g_cur + min(e_cur, need);
          opos[out_idx] = pos0 + j;
          okey[out_idx] = static_cast<uint16_t>(k);
          ++g_cur;
        } else if (k == theta && k != 0u) {
          if (e_cur < need) {
            const uint32_t out_idx = g_cur + e_cur;
            opos[out_idx] = pos0 + j;
            okey[out_idx] = static_cast<uint16_t>(k);
          }
          ++e_cur;
        }
      }
    }
    sel_base += tot >> 16;
    tie_base += tot & 0xFFFFu;
  }

  for (int i = K_eff + tid; i < a.kmax; i += 256) {
    opos[i] = -1;
    okey[i] = 0;
  }
}

}  // namespace

const uint64_t* stats_device_ptr() { return workspace().stats; }

void clear_workspace(cudaStream_t s) {
  Workspace& ws = workspace();
  if (!ws.cert_k || ws.max_pages <= 0 || ws.max_batch <= 0) return;
  const int p = ws.max_pages, b = ws.max_batch, mw = p / 32;
  CUDA_CHECK(cudaMemsetAsync(ws.cert_k, 0, static_cast<size_t>(p) * 64, s));
  CUDA_CHECK(cudaMemsetAsync(ws.cert_sc, 0, static_cast<size_t>(p) * 4, s));
  CUDA_CHECK(cudaMemsetAsync(ws.r_lo, 0, static_cast<size_t>(p) * 4, s));
  CUDA_CHECK(cudaMemsetAsync(ws.r_hi, 0, static_cast<size_t>(p) * 4, s));
  CUDA_CHECK(cudaMemsetAsync(ws.qnl, 0, static_cast<size_t>(b) * kIdxHeads * 4, s));
  CUDA_CHECK(cudaMemsetAsync(ws.qnh, 0, static_cast<size_t>(b) * kIdxHeads * 4, s));
  CUDA_CHECK(cudaMemsetAsync(ws.ub_key, 0, static_cast<size_t>(b) * p * 2, s));
  CUDA_CHECK(cudaMemsetAsync(ws.thresh, 0, static_cast<size_t>(b) * 2, s));
  CUDA_CHECK(cudaMemsetAsync(ws.page_mask, 0, static_cast<size_t>(b) * mw * 4, s));
  CUDA_CHECK(cudaMemsetAsync(ws.score_mask, 0, static_cast<size_t>(b) * mw * 4, s));
  CUDA_CHECK(cudaMemsetAsync(ws.stats, 0, 2 * sizeof(uint64_t), s));
}

bool run_certified_index_topk_p(
    const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n, int batch,
    uint16_t* keys, int keys_stride, int kmax, int* out_pos, uint16_t* out_key, cudaStream_t s,
    bool collect_stats) {
  if (rows <= 0 || max_n <= 0 || kmax != 512) return false;
  if ((keys_stride & 7) != 0 || (reinterpret_cast<uintptr_t>(keys) & 15u) != 0) return false;
  const int num_pages = (max_n + kPageKeys - 1) / kPageKeys;
  const int eff_batch = std::min(batch, kMaxBatchCap);
  Workspace& ws = workspace();
  if (!ws.ensure(num_pages, eff_batch)) return false;

  const int mask_words = (num_pages + 31) / 32;
  const uint32_t* ksc = reinterpret_cast<const uint32_t*>(ik.sc);

  if (collect_stats) CUDA_CHECK(cudaMemsetAsync(ws.stats, 0, 2 * sizeof(uint64_t), s));

  // Build page certificates ONCE for all `rows` in this chunk!
  build_page_certs_kernel<<<num_pages, 128, 0, s>>>(
      ik.k, ksc, max_n, ws.cert_k, ws.cert_sc, ws.r_lo, ws.r_hi);
  CUDA_CHECK(cudaGetLastError());

  for (int r0 = 0; r0 < rows; r0 += eff_batch) {
    const int nr = std::min(eff_batch, rows - r0);
    const uint8_t* qb = q.q + static_cast<size_t>(r0) * kIdxHeads * 64;
    const uint32_t* qscb = q.sc + static_cast<size_t>(r0) * kIdxHeads;
    const float* wb = q.w + static_cast<size_t>(r0) * kIdxHeads;
    const int* posb = pos + r0;

    // 1. Vectorized 100% FP32 exact split NoPE/RoPE query norms (4 threads / head)
    q_norms_kernel<<<(nr * kIdxHeads + 63) / 64, 256, 0, s>>>(qb, qscb, nr, ws.qnl, ws.qnh);
    CUDA_CHECK(cudaGetLastError());

    // 2. MXFP4 Tensor-Core page screening (1/64th full scan cost)
    ScreenArgs sa{qb, qscb, wb, ws.qnl, ws.qnh, posb, nr, ratio,
                  ws.cert_k, ws.cert_sc, ws.r_lo, ws.r_hi, num_pages, ws.max_pages, ws.ub_key};
    screen_pages_kernel<<<dim3((num_pages + kScrPages - 1) / kScrPages, (nr + kScrRows - 1) / kScrRows),
                          kScrThreads, 0, s>>>(sa);
    CUDA_CHECK(cudaGetLastError());

    // 3. Fast 1-pass radix top-16 seed exact score + parallel kmax threshold + survival bitmasks
    SeedArgs sda{qb, qscb, wb, posb, nr, ratio, kmax, ik.k, ksc, ws.ub_key, num_pages, ws.max_pages,
                 keys, keys_stride, ws.thresh, ws.page_mask, ws.score_mask, mask_words,
                 collect_stats ? ws.stats : nullptr};
    seed_and_mask_kernel<<<nr, 128, 0, s>>>(sda);
    CUDA_CHECK(cudaGetLastError());

    // 4. Pruned exact scoring (64 rows/CTA, double-buffered 8-row stages, fast empty-CTA exit)
    PrunedScoreArgs pa{qb, qscb, wb, posb, nr, ratio, ik.k, ksc, max_n, ws.score_mask, mask_words,
                       keys, keys_stride};
    score_pruned_p_kernel<<<dim3((num_pages + 3) / 4, (nr + kPRowsCTA - 1) / kPRowsCTA), 256, 0, s>>>(pa);
    CUDA_CHECK(cudaGetLastError());

    // 5. Vectorized 128-bit masked exact top-K selection (strictly ascending tie-breaking)
    MaskedTopkArgs ta{keys, keys_stride, posb, ratio, kmax, ws.page_mask, mask_words, num_pages,
                      out_pos + static_cast<size_t>(r0) * kmax, out_key + static_cast<size_t>(r0) * kmax};
    select_masked_topk_kernel<<<nr, 256, 0, s>>>(ta);
    CUDA_CHECK(cudaGetLastError());
  }
  return true;
}

}  // namespace idx_cert
}  // namespace dsk
