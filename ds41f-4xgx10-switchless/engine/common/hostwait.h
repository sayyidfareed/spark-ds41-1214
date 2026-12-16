// Host waits that park the core instead of spinning: DSGB10_HOST_WFE (a mask, see mask()) on an aarch64 Linux host with
// FEAT_WFxT (GB10's cores have it). Unset (or 0) the waits spin exactly as before; see mask().
//
// park(p, old, ns) arms the core's exclusive monitor on *p with LDAXR and, if *p still holds `old`, waits in
// WFET until a write to that cache line (the GPU's over C2C, the NIC's, another core's) clears the monitor,
// the kernel's timer event stream fires, or `ns` nanoseconds pass. nap(ns) waits in WFET on the deadline alone.
// A spurious or early wake is harmless: every caller re-checks its condition and parks again. Parked cores
// draw far less power than spinning ones, which keeps a fleet under its thermal cap at full clock.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

namespace hostwait {

// DSGB10_HOST_WFE: a mask of the waits that park. 1 the step wait (main thread), 2 the ring proxy, 4 the
// Engram worker; 7 all three. Unset or 0: every wait spins as before.
inline int mask() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_HOST_WFE");
    const int m = e ? (int)std::strtol(e, nullptr, 10) & 7 : 0;
    if (!m) return 0;
#if defined(__aarch64__) && defined(__linux__)
    if (getauxval(AT_HWCAP2) & (1UL << 31)) {  // HWCAP2_WFXT
      std::fprintf(stderr, "hostwait: waits park in WFET instead of spinning (DSGB10_HOST_WFE=%d:%s%s%s)\n", m,
                   m & 1 ? " step" : "", m & 2 ? " proxy" : "", m & 4 ? " engram" : "");
      return m;
    }
#endif
    std::fprintf(stderr, "hostwait: DSGB10_HOST_WFE set, but this CPU has no WFET: waits spin as before\n");
    return 0;
  }();
  return v;
}
inline bool on(int bit) { return (mask() & bit) != 0; }

// A wait's bound in nanoseconds from the environment (a positive integer), else `dflt`.
inline uint32_t env_ns(const char* name, uint32_t dflt) {
  const char* e = std::getenv(name);
  if (!e || !*e) return dflt;
  const long v = std::strtol(e, nullptr, 10);
  return v > 0 && v <= 100000000 ? (uint32_t)v : dflt;
}

#if defined(__aarch64__)
inline uint64_t ticks() {
  uint64_t t;
  asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t)::"memory");
  return t;
}
inline uint64_t deadline(uint32_t ns) {
  static const uint64_t f = [] {
    uint64_t v;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
  }();
  return ticks() + f * (uint64_t)ns / 1000000000ull + 1;
}
inline void wfet(uint64_t dl) {
  asm volatile("mov x0, %0\n\t.inst 0xd5031000" ::"r"(dl) : "x0", "memory");  // wfet x0
}
inline uint64_t ldaxr(const uint64_t* p) {
  uint64_t v;
  asm volatile("ldaxr %0, [%1]" : "=r"(v) : "r"(p) : "memory");
  return v;
}
inline uint32_t ldaxr(const uint32_t* p) {
  uint32_t v;
  asm volatile("ldaxr %w0, [%1]" : "=r"(v) : "r"(p) : "memory");
  return v;
}
#endif

template <class T>
inline void park(const T* p, T old, uint32_t ns) {
#if defined(__aarch64__)
  // Do NOT execute CLREX after WFET: on ARMv9 (GB10), CLREX clears the exclusive monitor and sets the
  // local Event Register, causing the next WFET in the wait loop to return in 0 ns instead of parking.
  // Clear the monitor only on the fast-exit branch when *p already changed; a subsequent LDAXR re-arms it.
  const uint64_t dl = deadline(ns);
  if (ldaxr(p) == old) wfet(dl);
  else asm volatile("clrex" ::: "memory");
#else
  (void)p, (void)old, (void)ns;
#endif
}

inline void nap(uint32_t ns) {
#if defined(__aarch64__)
  wfet(deadline(ns));
#else
  (void)ns;
#endif
}

}  // namespace hostwait
