
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "server/image_prefix.h"

bool keep_snap(int s, int E, int every, bool keep_early = false) {
  if (keep_early && (s == 2ll * every || s == 4ll * every || s == 8ll * every ||
                     s == 16ll * every || s == 32ll * every || s == 48ll * every ||
                     s == 64ll * every || s == 96ll * every))
    return true;
  const int64_t d = (int64_t)E - s, dense = 8ll * every;
  if (d < dense) return true;
  int64_t g = 2ll * every;
  for (int64_t lim = 2 * dense; d >= lim; lim *= 2) g *= 2;
  return s % g == 0;
}

struct Span { uint32_t start; uint32_t rows; };

int main() {
  assert(srv::image_prefix::kMaxEntries == 64);
  assert(srv::image_prefix::kMaxRowBytes == (1024u << 20));
  assert(srv::image_prefix::within_budget(4, 400u << 20));   // 2x 21-image chats + paused chats stay in RAM
  assert(!srv::image_prefix::within_budget(1, (1024u << 20) + 1));
  assert(srv::image_prefix::kIdleSeconds == 28800.0);
  assert(!srv::image_prefix::expired(2000.0, 0.0));    // 33 min idle MUST stay alive (req 240 fix!)
  assert(!srv::image_prefix::expired(28799.0, 0.0));   // 7h59m59s alive
  assert(srv::image_prefix::expired(28800.0, 0.0));    // 8h expired

  // 8,308-token agent system prompt now hits the 8,192 snapshot instead of falling back to 4,096
  int best_8308 = 0;
  for (int s = 1024; s <= 8308; s += 1024)
    if (keep_snap(s, 385314, 1024, true)) best_8308 = s;
  assert(best_8308 == 8192);

  // req 888 (915K -> 100K), req 856 (4044), req 358 (58957) all still hold
  int best_888 = 0, best_856 = 0, best_358 = 0, total = 0;
  for (int s = 1024; s <= 100000; s += 1024) if (keep_snap(s, 915613, 1024, true)) best_888 = s;
  for (int s = 1024; s <= 4044; s += 1024)   if (keep_snap(s, 64437, 1024, true))  best_856 = s;
  for (int s = 1024; s <= 58957; s += 1024)  if (keep_snap(s, 196291, 1024, true)) best_358 = s;
  for (int s = 1024; s <= 915613; s += 1024) if (keep_snap(s, 915613, 1024, true)) ++total;
  assert(best_888 == 98304);
  assert(best_856 == 2048);
  assert(best_358 == 49152);
  assert(total <= 43);

  // strictly_superseded_by tests
  std::vector<int32_t> h1 = {1, 2, 3, 4, 5, 6};
  std::vector<int32_t> h2 = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int32_t> h_div = {1, 2, 3, 99, 5, 6, 7, 8};
  std::vector<Span> sp = {{2, 2}};
  std::vector<uint16_t> r1 = {10, 11, 20, 21};
  std::vector<uint16_t> r2 = {10, 11, 20, 21};
  std::vector<uint16_t> r_bad = {10, 11, 99, 21};

  // 1) Exact linear continuation with full snapshot tree -> superseded
  assert(srv::image_prefix::strictly_superseded_by(2, h1, 5, sp, r1, 2048, 29, h2, 7, sp, r2, 2048, 30));
  // 2) Disk-restored tip (first_restart 164864 > 2048, 3 snaps) MUST NOT drop rich RAM session
  assert(!srv::image_prefix::strictly_superseded_by(2, h1, 5, sp, r1, 2048, 30, h2, 7, sp, r2, 164864, 3));
  // 3) Same first_restart but <=6 snaps vs >6 snaps MUST NOT drop
  assert(!srv::image_prefix::strictly_superseded_by(2, h1, 5, sp, r1, 2048, 30, h2, 7, sp, r2, 2048, 3));
  // 4) Divergent token in middle -> NOT superseded
  assert(!srv::image_prefix::strictly_superseded_by(2, h1, 5, sp, r1, 2048, 29, h_div, 7, sp, r2, 2048, 30));
  // 5) Divergent image pixel row -> NOT superseded
  assert(!srv::image_prefix::strictly_superseded_by(2, h1, 5, sp, r1, 2048, 29, h2, 7, sp, r_bad, 2048, 30));
  // 6) Shorter/equal session -> NOT superseded
  assert(!srv::image_prefix::strictly_superseded_by(2, h2, 7, sp, r2, 2048, 30, h1, 5, sp, r1, 2048, 29));

  // 7) Reasoning-stripped user-turn boundary (req 87 -> req 88): prompt_len=5 (tokens 0..4),
  //    token 4 (<|think|>) replaced by 999 (<|/think|>) in h_stripped -> matches 0..3 (prompt_len-1)!
  std::vector<int32_t> h_stripped = {1, 2, 3, 4, 999, 1000, 1001, 1002};
  assert(srv::image_prefix::strictly_superseded_by(2, h1, 5, sp, r1, 2048, 48, h_stripped, 7, sp, r2, 2048, 47));
  // 8) Divergence BEFORE prompt_len - 1 (at token 3) MUST NOT supersede
  std::vector<int32_t> h_early_div = {1, 2, 3, 888, 999, 1000, 1001, 1002};
  assert(!srv::image_prefix::strictly_superseded_by(2, h1, 5, sp, r1, 2048, 48, h_early_div, 7, sp, r2, 2048, 47));

  std::printf("PASS: cache_fix_test_v4 (8K=%d, 915K_snaps=%d, kIdle=%.0fs, 6/6 superseded checks)\n",
              best_8308, total, srv::image_prefix::kIdleSeconds);
  return 0;
}
