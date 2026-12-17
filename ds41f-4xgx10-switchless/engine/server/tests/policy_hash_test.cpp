#include "server/policy_hash.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>

int main() {
  using server::compute_policy_hash;
  using server::kPolicyEnvKeys;

  auto run = [](const std::map<std::string, std::string>& env,
                const std::map<std::string, std::pair<uint64_t, uint64_t>>& files = {}) {
    return compute_policy_hash(
        [&](const char* k) -> const char* {
          auto it = env.find(k);
          return it == env.end() ? nullptr : it->second.c_str();
        },
        [&](const std::string& p, uint64_t& fh, uint64_t& fb) {
          auto it = files.find(p);
          if (it == files.end()) return false;
          fh = it->second.first;
          fb = it->second.second;
          return true;
        });
  };

  // 1. Determinism & canonical ordering check
  const uint64_t base = run({});
  assert(base == run({}));
  for (size_t i = 1; i < sizeof(kPolicyEnvKeys) / sizeof(kPolicyEnvKeys[0]); ++i) {
    assert(std::string(kPolicyEnvKeys[i - 1]) < std::string(kPolicyEnvKeys[i]));
  }

  // 2. Unrelated env vars do not affect hash
  assert(base == run({{"PATH", "/usr/bin"}, {"USER", "alice"}, {"FOO", "bar"}}));

  // 3. Unset vs empty string must differ, and every listed key must perturb the hash
  for (const char* k : kPolicyEnvKeys) {
    const uint64_t h_empty = run({{k, ""}});
    const uint64_t h_one = run({{k, "1"}});
    assert(h_empty != base);
    assert(h_one != base);
    assert(h_one != h_empty);
  }

  // 4. CF_MLP hashes content bytes, not path string
  const uint64_t h_path_a = run({{"DSGB10_CF_MLP", "/a/cfmlp.bin"}}, {{"/a/cfmlp.bin", {0x1234ull, 5536ull}}});
  const uint64_t h_path_b = run({{"DSGB10_CF_MLP", "/b/cfmlp.bin"}}, {{"/b/cfmlp.bin", {0x1234ull, 5536ull}}});
  const uint64_t h_diff_c = run({{"DSGB10_CF_MLP", "/a/cfmlp.bin"}}, {{"/a/cfmlp.bin", {0x5678ull, 5536ull}}});
  const uint64_t h_missing = run({{"DSGB10_CF_MLP", "/a/cfmlp.bin"}}, {});
  assert(h_path_a == h_path_b);
  assert(h_path_a != h_diff_c);
  assert(h_path_a != h_missing);
  assert(h_path_a != base);

  // 5. Real file content hashing via temp file
  const std::string tmp = "/tmp/policy_hash_test_cf.bin";
  {
    std::ofstream f(tmp, std::ios::binary);
    f.write("ABCD1234", 8);
  }
  uint64_t fh1 = 0, fb1 = 0;
  assert(server::hash_file_contents(tmp, fh1, fb1));
  assert(fb1 == 8);
  {
    std::ofstream f(tmp, std::ios::binary);
    f.write("ABCD1235", 8);
  }
  uint64_t fh2 = 0, fb2 = 0;
  assert(server::hash_file_contents(tmp, fh2, fb2));
  assert(fb2 == 8 && fh1 != fh2);
  std::remove(tmp.c_str());

  std::printf("policy_hash_test: PASS (%zu policy keys verified)\n",
              sizeof(kPolicyEnvKeys) / sizeof(kPolicyEnvKeys[0]));
  return 0;
}
