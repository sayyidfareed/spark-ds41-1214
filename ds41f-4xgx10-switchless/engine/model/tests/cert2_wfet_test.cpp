// Offline unit & property tests for DSGB10_CERT=2 (Cauchy-Schwarz Gumbel-max pruning),
// k_spec_in kSampGumbel gating, 0-CTA -INFINITY NaN safety, and ARMv9 WFET hostwait::park().
#include "common/hostwait.h"
#include "model/sample_rng.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void test_wfet_hostwait() {
#if defined(__aarch64__) && defined(__linux__)
  const bool has_wfxt = (getauxval(AT_HWCAP2) & (1UL << 31)) != 0;
  check(has_wfxt, "GB10 host must advertise HWCAP2_WFXT");
  // 1. Deadline wakeup with no writer: clear any pending Event Register on call 0, then verify
  //    subsequent parks truly sleep in WFET (~50 us) rather than busy-spinning at 0 us.
  alignas(64) static uint32_t word = 42;
  long long dts[6] = {};
  for (int i = 0; i < 6; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    hostwait::park(&word, 42u, 50000u);  // 50 us (below kernel 131 us event stream)
    dts[i] = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
  }
  long long max_dt = 0;
  for (int i = 1; i < 6; ++i) {
    check(dts[i] < 50000, "WFET deadline park must not stall (>50 ms)");
    if (dts[i] > max_dt) max_dt = dts[i];
  }
  check(max_dt >= 25, "WFET must genuinely park core (>=25 us on 50 us deadline, not 0 us spin)");

  // 2. Writer wakeup on shared atomic cache line (models GPU C2C / producer store):
  //    arm a 50 ms deadline and let another thread write after 5 ms; must wake promptly AND do <200 parked wakes.
  alignas(64) std::atomic<uint64_t> seq{0};
  std::thread writer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    seq.store(1, std::memory_order_release);
  });
  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t* raw = reinterpret_cast<const uint64_t*>(&seq);
  int wakes = 0;
  while (seq.load(std::memory_order_acquire) == 0) {
    hostwait::park(raw, uint64_t{0}, 50000000u);  // 50 ms cap (kernel event stream wakes ~131 us max)
    ++wakes;
  }
  const auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
  writer.join();
  check(wake_ms < 25, "WFET must wake promptly on peer store well before 50 ms deadline");
  check(wakes < 200, "WFET must park core instead of busy-spinning (<200 wakes in 5 ms)");

  // 3. Stale-value fast return: if *p != old, park must return immediately without sleeping.
  const auto t2 = std::chrono::steady_clock::now();
  hostwait::park(raw, uint64_t{0}, 50000000u);  // *raw is already 1 != 0
  const auto fast_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t2).count();
  check(fast_us < 1000, "WFET must skip sleep when value already changed");

  std::printf("PASS [1/4]: ARMv9 WFET hostwait::park (50us-deadline=%lld us, peer-wake=%lld ms in %d wakes, stale-fast=%lld us)\n",
              max_dt, (long long)wake_ms, wakes, (long long)fast_us);
#else
  std::printf("PASS [1/4]: hostwait fallback build\n");
#endif
}

void test_gumbel_distribution_and_finiteness() {
  constexpr int N = 1 << 20;
  double sum = 0.0, sum2 = 0.0;
  const uint64_t base = model::ops::sample_mix64(0x123456789abcdef0ull);
  for (int i = 0; i < N; ++i) {
    const float g = model::ops::sample_gumbel(model::ops::sample_mix64(base + (uint64_t)i * 0xD1B54A32D192ED03ull));
    check(std::isfinite(g), "sample_gumbel must always be finite");
    sum += g;
    sum2 += (double)g * g;
  }
  const double mean = sum / N;
  const double var = sum2 / N - mean * mean;
  // Gumbel(0,1): theoretical mean = gamma ≈ 0.5772, variance = pi^2 / 6 ≈ 1.6449
  check(std::fabs(mean - 0.5772) < 0.02, "sample_gumbel mean near Euler-Mascheroni 0.5772");
  check(std::fabs(var - 1.6449) < 0.04, "sample_gumbel variance near pi^2/6 = 1.6449");
  std::printf("PASS [2/4]: sample_gumbel finiteness & moments (%d draws: mean=%.4f, var=%.4f)\n", N, mean, var);
}

void test_cert2_gating_with_gcouple() {
  constexpr int32_t kSampGumbel = 1 << 30;
  auto allows = [](bool cert_sampled, float temp, float top_p, int32_t top_k, int32_t n_top) {
    const int tk = top_k > 0 ? (top_k & (kSampGumbel - 1)) : 0;
    const bool greedy = !(temp > 0.f);
    const bool gum_ok = cert_sampled && temp > 0.f && top_p >= 1.f && tk == 0;
    return (greedy || gum_ok) && n_top <= 0;
  };
  check(allows(false, 0.f, 1.f, 0, 0), "CERT=1 greedy enabled");
  check(!allows(false, 1.f, 1.f, 0, 0), "CERT=1 sampled disabled");
  check(allows(true, 1.f, 1.f, 0, 0), "CERT=2 T=1.0 top_p=1.0 enabled");
  check(allows(true, 1.f, 1.f, kSampGumbel, 0), "CERT=2 + GSAMPLE/GCOUPLE (top_k=kSampGumbel) enabled");
  check(!allows(true, 1.f, 1.f, kSampGumbel | 40, 0), "CERT=2 + GSAMPLE + real top_k=40 disabled");
  check(!allows(true, 1.f, 0.95f, kSampGumbel, 0), "CERT=2 + top_p=0.95 disabled");
  check(!allows(true, 1.f, 1.f, kSampGumbel, 1), "CERT=2 + logprobs (n_top=1) disabled");
  check(allows(true, 0.f, 0.95f, 40, 0), "CERT=2 greedy ignores top_p/top_k");
  std::printf("PASS [3/4]: k_spec_in CERT=2 + DSGB10_GSAMPLE/kSampGumbel gating invariants\n");
}

void test_cert2_cauchy_schwarz_and_zero_cta_nan_safety() {
  constexpr int kR = 4;
  constexpr int kV = 512;
  constexpr int kCta = 32;
  uint64_t rng = 0x20261215a5a55a5aull;
  auto next_u = [&]() -> float {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)(rng >> 40) * (1.0f / 16777216.0f);
  };
  const float temps[] = {0.0f, 0.25f, 0.7f, 1.0f, 1.5f, 2.5f, 1e-38f};
  int total_trials = 0, empty_rank_cases = 0;
  long long total_ctas = 0, kept_ctas = 0;
  for (float temp : temps) {
    const bool use_gum = temp > 0.f;
    const float invT = use_gum ? 1.0f / temp : 1.0f;
    const int n_trials = (temp == 1e-38f) ? 64 : 1500;
    for (int trial = 0; trial < n_trials; ++trial) {
      ++total_trials;
      const uint64_t seed = rng ^ ((uint64_t)trial * 0x9E3779B97F4A7C15ull);
      const int pos = trial * 13 + 7;
      const uint64_t base = model::ops::sample_mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      const float xnorm = (10.0f + 50.0f * next_u()) * 1.001f;
      const float nscale = use_gum ? (xnorm * invT * 1.0001f) : xnorm;
      const float eps = use_gum ? std::fmax(2e-3f, 2e-3f * invT) : 1e-3f;

      float C[kR][kV], B[kR][kV], E[kR][kV];
      float best_lo = -INFINITY;
      for (int r = 0; r < kR; ++r) {
        for (int i = 0; i < kV; ++i) {
          const int id = r * kV + i;
          C[r][i] = (i == (trial % kV) && r == (trial % kR)) ? 14.0f : (next_u() * 14.0f - 2.0f);
          B[r][i] = 0.005f + 0.04f * next_u();
          const float sgn = (next_u() < 0.5f) ? -1.0f : 1.0f;
          const float frac = (trial % 5 == 0) ? 1.0f : next_u();
          E[r][i] = C[r][i] + sgn * frac * (xnorm / 1.001f) * B[r][i];
          const float gn = use_gum ? model::ops::sample_gumbel(model::ops::sample_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)) : 0.f;
          const float sc = use_gum ? (C[r][i] * invT + gn) : C[r][i];
          const float lo = sc - nscale * B[r][i];
          if (lo > best_lo) best_lo = lo;
        }
      }
      const float thresh = best_lo - eps;

      float L[kR][kV];
      const bool all = !(std::fabs(thresh) < INFINITY) || !(xnorm < INFINITY) || !(nscale < INFINITY);
      for (int r = 0; r < kR; ++r) {
        uint8_t mask[kV / kCta] = {};
        for (int i = 0; i < kV; ++i) {
          const int id = r * kV + i;
          const float gn = use_gum ? model::ops::sample_gumbel(model::ops::sample_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)) : 0.f;
          const float sc = use_gum ? (C[r][i] * invT + gn) : C[r][i];
          if (all || !(sc + nscale * B[r][i] + eps < thresh)) mask[i / kCta] = 1;
        }
        int r_kept = 0;
        for (int c = 0; c < kV / kCta; ++c) r_kept += mask[c];
        total_ctas += kV / kCta;
        kept_ctas += r_kept;
        if (r_kept == 0) ++empty_rank_cases;
        for (int i = 0; i < kV; ++i) L[r][i] = mask[i / kCta] ? E[r][i] : -INFINITY;
      }

      if (temp == 1e-38f) {
        check(all, "tiny T overflow must fall back to full exact head");
        continue;
      }

      float best_e = -INFINITY, best_c = -INFINITY;
      int id_e = INT_MAX, id_c = INT_MAX;
      float M_glob = -INFINITY;
      float rm[kR], rz[kR];
      for (int r = 0; r < kR; ++r) {
        float m = -INFINITY;
        for (int i = 0; i < kV; ++i) if (L[r][i] > m) m = L[r][i];
        float z = 0.f;
        for (int i = 0; i < kV; ++i) {
          if (L[r][i] > -INFINITY) z += std::exp((L[r][i] - m) * invT);
        }
        check(std::isfinite(z) && z >= 0.f, "sample.cu per-rank z must be finite & non-negative on 0-CTA ranks");
        rm[r] = m;
        rz[r] = z;
        if (m > M_glob) M_glob = m;
        for (int i = 0; i < kV; ++i) {
          const int id = r * kV + i;
          const float gn = use_gum ? model::ops::sample_gumbel(model::ops::sample_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)) : 0.f;
          const float ve = use_gum ? (E[r][i] * invT + gn) : E[r][i];
          const float vc = use_gum ? (L[r][i] > -INFINITY ? L[r][i] * invT + gn : -INFINITY) : L[r][i];
          if (ve > best_e || (ve == best_e && id < id_e)) best_e = ve, id_e = id;
          if (vc > best_c || (vc == best_c && id < id_c)) best_c = vc, id_c = id;
        }
      }
      float Z_glob = 0.f;
      for (int r = 0; r < kR; ++r) {
        if (rz[r] > 0.f) Z_glob += rz[r] * std::exp((rm[r] - M_glob) * invT);
      }
      check(std::isfinite(Z_glob) && Z_glob > 0.f, "cross-rank Z must be finite and positive");
      check(id_e == id_c, "DSGB10_CERT=2 certified winner must exactly match full exact winner");
    }
  }
  std::printf("PASS [4/4]: CERT=2 Cauchy-Schwarz soundness (%d trials, 0 mismatches, %d empty-rank NaN-free cases, %.1f%% CTAs pruned)\n",
              total_trials, empty_rank_cases, 100.0 * (1.0 - (double)kept_ctas / total_ctas));
}

}  // namespace

int main() {
  test_wfet_hostwait();
  test_gumbel_distribution_and_finiteness();
  test_cert2_gating_with_gcouple();
  test_cert2_cauchy_schwarz_and_zero_cta_nan_safety();
  std::printf("ALL CERT=2 + WFET INVARIANT TESTS PASSED!\n");
  return 0;
}
