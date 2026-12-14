
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "server/image_prefix.h"

bool keep_snap(int s, int E, int every, bool keep_early = false) {
  if (keep_early && (s == 2ll * every || s == 4ll * every || s == 16ll * every ||
                     s == 32ll * every || s == 48ll * every || s == 64ll * every ||
                     s == 96ll * every))
    return true;
  const int64_t d = (int64_t)E - s, dense = 8ll * every;
  if (d < dense) return true;
  int64_t g = 2ll * every;
  for (int64_t lim = 2 * dense; d >= lim; lim *= 2) g *= 2;
  return s % g == 0;
}



int main() {
  assert(srv::image_prefix::kMaxEntries == 64);
  assert(srv::image_prefix::within_budget(33, 64u << 20));
  assert(srv::image_prefix::within_budget(64, 256u << 20));
  assert(!srv::image_prefix::within_budget(65, 64u << 20));
  assert(!srv::image_prefix::within_budget(1, (256u << 20) + 1));

  // req 888 case: E=915613, prompt shortened to 115335 (~100K common prefix)
  int best_default = 0, best_early = 0;
  for (int s = 1024; s <= 100000; s += 1024) {
    if (keep_snap(s, 915613, 1024, false)) best_default = s;
    if (keep_snap(s, 915613, 1024, true)) best_early = s;
  }
  assert(best_default == 0);
  assert(best_early == 98304);

  // req 856 / 1039 case: common prefix 4044 on 64K session
  int best_4044_old = 0, best_4044_new = 0;
  for (int s = 1024; s <= 4044; s += 1024) {
    if (keep_snap(s, 64437, 1024, false)) best_4044_old = s;
    if (keep_snap(s, 64437, 1024, true)) best_4044_new = s;
  }
  assert(best_4044_old == 0);
  assert(best_4044_new == 2048);

  // req 358 case: common prefix 58957 from E=196291 (req 345 lineage)
  int best_358_old = 0, best_358_new = 0;
  for (int s = 1024; s <= 58957; s += 1024) {
    if (keep_snap(s, 196291, 1024, false)) best_358_old = s;
    if (keep_snap(s, 196291, 1024, true)) best_358_new = s;
  }
  assert(best_358_old == 32768);
  assert(best_358_new == 49152);

  // Total retained snapshots at E=915613 stays tightly bounded (<= 42)
  int total = 0;
  for (int s = 1024; s <= 915613; s += 1024)
    if (keep_snap(s, 915613, 1024, true)) ++total;
  assert(total <= 42);
  std::printf("PASS: cache_fix_test (915K snaps=%d, req888: 0->%d, req856: 0->%d, req358: %d->%d)\n",
              total, best_early, best_4044_new, best_358_old, best_358_new);
  return 0;
}
