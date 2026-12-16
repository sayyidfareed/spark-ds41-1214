#pragma once
#include <cmath>
#include <cstdint>

namespace model::ops {
#ifdef __CUDACC__
#define DS_SAMPLE_INLINE __host__ __device__ __forceinline__
#else
#define DS_SAMPLE_INLINE inline
#endif

// Single source of truth for deterministic Gumbel(0,1) noise shared by k_sample,
// coupled drafts (dspark.cu), and certified Gumbel-max pruning (DSGB10_CERT=2).
DS_SAMPLE_INLINE uint64_t sample_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}

// Gumbel-max needs an OPEN unit interval. The 24-bit midpoint expression
// rounds its largest bin to 1 in float32 (16777215 + 0.5 is a tie rounded up).
// log(-log(1)) then produces -infinity: an arbitrary vocabulary token wins,
// regardless of its logit. Clamp ONLY that endpoint; preserve every other
// bin bit-for-bit, including the minimum, and leave greedy sampling alone.
DS_SAMPLE_INLINE float sample_unit(uint64_t h) {
  const float u = ((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f);
  return u < 1.0f ? u : 0x1.fffffep-1f;
}

DS_SAMPLE_INLINE float sample_gumbel(uint64_t h) {
  return -logf(-logf(sample_unit(h)));
}
#undef DS_SAMPLE_INLINE
}  // namespace model::ops
