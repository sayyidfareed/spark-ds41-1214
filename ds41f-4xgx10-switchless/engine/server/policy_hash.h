#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>

namespace server {

// Canonical list of engine, collective, drafter, cache, and security policy
// environment variables that must match across all 4 ranks at startup.
// Values are NEVER logged or transmitted — only the 64-bit FNV-1a digest is exchanged.
inline constexpr const char* kPolicyEnvKeys[] = {
    "DSGB10_AR_BULK",
    "DSGB10_AR_BULK_OPT",
    "DSGB10_BUDGET",
    "DSGB10_CERT",
    "DSGB10_CERT_CHECK",
    "DSGB10_CERT_FORCE",
    "DSGB10_CF_ALPHA",
    "DSGB10_CF_DBG",
    "DSGB10_COPY",
    "DSGB10_COPY_DELTA",
    "DSGB10_COPY_ENTER",
    "DSGB10_COPY_LOG",
    "DSGB10_COPY_MATCH",
    "DSGB10_COPY_MODE",
    "DSGB10_COPY_ROWS",
    "DSGB10_COPY_SHARED",
    "DSGB10_COPY_SW",
    "DSGB10_DRAFT1",
    "DSGB10_DRAFT_DYN",
    "DSGB10_DRAFT_MAX",
    "DSGB10_DRAFT_MAXB",
    "DSGB10_END_EARLY",
    "DSGB10_EXACT_SOLO",
    "DSGB10_FUSED16",
    "DSGB10_GATE_SEP",
    "DSGB10_GCOUPLE",
    "DSGB10_GSAMPLE",
    "DSGB10_HEAD4_C1",
    "DSGB10_HEADG",
    "DSGB10_HOST_WFE",
    "DSGB10_INDEX_CERT_MIN_N",
    "DSGB10_INDEX_CERT_PRUNE",
    "DSGB10_L2PF",
    "DSGB10_L2_PERSIST",
    "DSGB10_NORM_EXACT",
    "DSGB10_OEA",
    "DSGB10_ORDINARY_IMAGE_ASSETS_EPOCH",
    "DSGB10_ORDINARY_IMAGE_DURABLE",
    "DSGB10_ORDINARY_IMAGE_DURABLE_BYTES",
    "DSGB10_ORDINARY_IMAGE_FIXED_WORKSPACE",
    "DSGB10_ORDINARY_IMAGE_PREFIX_CACHE",
    "DSGB10_PF_TUNE",
    "DSGB10_RELAX",
    "DSGB10_RELAX_P",
    "DSGB10_REUSE_EXACT",
    "DSGB10_RING_DIRECT",
    "DSGB10_RING_RSBAL",
    "DSGB10_WIDE",
    "DSGB10_WIDE_AR",
    "DSGB10_WIDE_COST",
    "DSGB10_WIDE_EXACT",
    "DSGB10_WIDE_EXACT_GQ",
    "DSGB10_WIDE_EXACT_MT",
    "DSGB10_WIDE_OEA",
    "DSGB10_WIDE_SH",
};

inline constexpr uint64_t kFnvOffset = 14695981039346656037ull;
inline constexpr uint64_t kFnvPrime = 1099511628211ull;

inline void fnv_mix_bytes(uint64_t& h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
}

inline void fnv_mix_byte(uint64_t& h, uint8_t b) { h = (h ^ b) * kFnvPrime; }

inline void fnv_mix_u64(uint64_t& h, uint64_t v) { fnv_mix_bytes(h, &v, sizeof v); }

inline bool hash_file_contents(const std::string& raw_path, uint64_t& out_hash, uint64_t& out_bytes) {
  std::string path = raw_path;
  if (path.rfind("~/", 0) == 0 && std::getenv("HOME"))
    path = std::string(std::getenv("HOME")) + path.substr(1);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  uint64_t h = kFnvOffset, total = 0;
  uint8_t buf[4096];
  for (;;) {
    const size_t got = std::fread(buf, 1, sizeof buf, f);
    if (got == 0) break;
    fnv_mix_bytes(h, buf, got);
    total += got;
  }
  const bool ok = !std::ferror(f);
  std::fclose(f);
  if (!ok) return false;
  out_hash = h;
  out_bytes = total;
  return true;
}

// Compute a deterministic 64-bit policy hash from explicit env & file-hash callbacks.
// Distinguishes unset vs empty string, and mixes DSGB10_CF_MLP file bytes (never path string)
// so ranks with identical weights at different mount paths still agree, while stale weight files fail fast.
inline uint64_t compute_policy_hash(
    const std::function<const char*(const char*)>& getenv_fn,
    const std::function<bool(const std::string&, uint64_t&, uint64_t&)>& file_hash_fn) {
  uint64_t h = kFnvOffset;
  static constexpr char kTag[] = "DSGB10_POLICY_V1";
  fnv_mix_bytes(h, kTag, sizeof kTag - 1);
  for (const char* key : kPolicyEnvKeys) {
    const std::string_view kv(key);
    fnv_mix_bytes(h, kv.data(), kv.size());
    fnv_mix_byte(h, 0xff);
    const char* val = getenv_fn(key);
    if (!val) {
      fnv_mix_byte(h, 0x00);  // unset
    } else {
      fnv_mix_byte(h, 0x01);  // set (even if empty)
      const std::string_view vv(val);
      fnv_mix_u64(h, vv.size());
      fnv_mix_bytes(h, vv.data(), vv.size());
    }
    fnv_mix_byte(h, 0xfe);
  }
  // DSGB10_CF_MLP: hash content bytes rather than path string
  const char* cf = getenv_fn("DSGB10_CF_MLP");
  static constexpr char kCfTag[] = "DSGB10_CF_MLP_CONTENT";
  fnv_mix_bytes(h, kCfTag, sizeof kCfTag - 1);
  if (!cf || !*cf) {
    fnv_mix_byte(h, 0x00);
  } else {
    uint64_t fh = 0, fbytes = 0;
    if (file_hash_fn(cf, fh, fbytes)) {
      fnv_mix_byte(h, 0x01);
      fnv_mix_u64(h, fbytes);
      fnv_mix_u64(h, fh);
    } else {
      fnv_mix_byte(h, 0x02);  // unreadable (spec.cu will fail with exact path error)
    }
  }
  return h;
}

inline uint64_t process_policy_hash() {
  return compute_policy_hash([](const char* k) { return std::getenv(k); }, hash_file_contents);
}

}  // namespace server
