#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace srv::image_prefix {

constexpr uint32_t kFlagCache = 32;  // matches frontend/src/protocol.rs
constexpr uint32_t kFlagDurable = 64;  // explicit ordinary frontend disk opt-in
constexpr size_t kMaxEntries = 64;
constexpr size_t kMaxRowBytes = 1024u << 20;
constexpr double kIdleSeconds = 28800;

// Both span tables have already been validated against their own prompt and
// row buffer. Divergent image positions, lengths, or row bytes cap reuse
// before the first divergent image. In particular, a hash is never identity.
template <class Spans, class Rows>
size_t common(size_t same_tokens, size_t dim, const Spans& old_spans, const Rows& old_rows,
              const Spans& new_spans, const Rows& new_rows) {
  size_t offset = 0;
  for (size_t i = 0; i < std::max(old_spans.size(), new_spans.size()); ++i) {
    const size_t old_start = i < old_spans.size() ? old_spans[i].start : same_tokens;
    const size_t new_start = i < new_spans.size() ? new_spans[i].start : same_tokens;
    const size_t start = std::min(old_start, new_start);
    if (start >= same_tokens) break;
    if (old_start != new_start || old_spans[i].rows != new_spans[i].rows) return start;
    const size_t words = size_t(old_spans[i].rows) * dim;
    if (std::memcmp(old_rows.data() + offset, new_rows.data() + offset, words * sizeof(uint16_t)) != 0)
      return start;
    offset += words;
  }
  return same_tokens;
}

// Complete reused spans need no rank transfer. Send the whole first remaining
// span if the engine's restart point falls within it.
template <class Spans>
size_t suffix(const Spans& spans, size_t restart, size_t& skipped_rows) {
  size_t first = 0;
  skipped_rows = 0;
  while (first < spans.size() && size_t(spans[first].start) + spans[first].rows <= restart)
    skipped_rows += spans[first++].rows;
  return first;
}

inline bool within_budget(size_t entries, size_t bytes) {
  return entries <= kMaxEntries && bytes <= kMaxRowBytes;
}

inline bool expired(double now, double last_used) {
  return now - last_used >= kIdleSeconds;
}

template <class Hist, class Spans, class Rows>
bool strictly_superseded_by(size_t dim,
                            const Hist& old_hist, size_t old_prompt_len, const Spans& old_spans, const Rows& old_rows,
                            int old_first_restart, size_t old_snap_count,
                            const Hist& new_hist, size_t new_prompt_len, const Spans& new_spans, const Rows& new_rows,
                            int new_first_restart, size_t new_snap_count) {
  if (old_hist.empty() || new_hist.size() <= old_hist.size()) return false;
  if (old_prompt_len > 0 && new_prompt_len <= old_prompt_len) return false;
  if (new_spans.size() < old_spans.size()) return false;
  if (old_first_restart >= 0 && (new_first_restart < 0 || new_first_restart > old_first_restart)) return false;
  if (old_snap_count > 6 && new_snap_count <= 6) return false;
  // On user-turn boundaries, clients strip the prior turn's reasoning at prompt_len - 1
  // (<|think|> -> <|/think|>), leaving 100% of old's prompt prefix and images intact in new.
  const size_t target = (old_prompt_len > 1 && old_prompt_len - 1 <= old_hist.size())
                            ? (old_prompt_len - 1)
                            : old_hist.size();
  if (target == 0 || new_hist.size() < target) return false;
  if (old_hist[0] != new_hist[0] || old_hist[target - 1] != new_hist[target - 1]) return false;
  for (size_t i = 0; i < target; ++i) {
    if (old_hist[i] != new_hist[i]) return false;
  }
  return common(target, dim, old_spans, old_rows, new_spans, new_rows) == target;
}

}  // namespace srv::image_prefix
