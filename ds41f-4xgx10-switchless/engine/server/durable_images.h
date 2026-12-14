// Ordinary image restore is a second tier below the connection-local RAM cache.
// The head index is the commit record. Each rank owns its own immutable payload.
#pragma once

#include <cstdio>

#include "server/serve.h"
#include "server/durable_image_index.h"

namespace srv {
class DurableImages {
 public:
  bool open(const ServeOptions& o, model::Model& m, comm::Ring& ring) {
    if (!o.durable_image_bytes || o.durable_image_dir.empty()) return false;
    if (!index_.open(o.durable_image_dir, o.durable_image_namespace,
                     durable_image::Limits{128, o.durable_image_bytes, UINT64_MAX})) return false;
    // Only a successfully read head index is authoritative for orphan cleanup.
    durable_prune(m, ring, index_.ids());
    return true;
  }
  bool enabled() const { return index_.enabled(); }

  struct Hit {
    int h, pos, snap;
    bool encoder_only;
  };

  struct LoadEvidence {
    durable_image::LookupEvidence index;
    bool index_unavailable = false;
    bool invalid_layout = false;
    bool handle_exhausted = false;
    bool rank_refused = false;

    const char* reason() const {
      if (rank_refused) return "rank_load_failed";
      if (handle_exhausted) return "handle_exhausted";
      if (invalid_layout) return "invalid_image_layout";
      if (index_unavailable) return "index_unavailable";
      if (index.restart_ineligible) return "matching_record_restart_ineligible";
      if (index.image_mismatch) return "token_match_image_mismatch";
      return "no_matching_record";
    }
  };

  std::optional<Hit> load(model::Model& m, comm::Ring& ring, int& next_handle,
                          const std::vector<int32_t>& tokens, const std::vector<fe::ImageSpan>& spans,
                          const std::vector<uint16_t>& rows, uint64_t now, bool ced,
                          size_t min_pos = 0, LoadEvidence* evidence = nullptr) {
    if (min_pos >= tokens.size()) return {};
    auto images = durable_image::identify(tokens, spans, rows);
    if (!images) {
      if (evidence) evidence->invalid_layout = true;
      return {};
    }
    std::set<uint64_t> tried;
    // A cold start may try one shorter branch. If a RAM restart exists,
    // limit the extra work to one load and keep RAM on any refusal.
    const int attempts = min_pos ? 1 : 2;
    for (int attempt = 0; attempt < attempts; ++attempt) {
      const auto* e = index_.find(tokens, *images, now, ced, tried, min_pos,
                                  evidence ? &evidence->index : nullptr);
      dispose_evicted(m, ring);
      if (evidence && !index_.enabled()) evidence->index_unavailable = true;
      if (!e) break;
      if (next_handle == INT_MAX) {
        if (evidence) evidence->handle_exhausted = true;
        break;
      }
      Hit hit{next_handle++, static_cast<int>(e->tokens.size()), e->snap, e->encoder_only};
      durable::LoadVotes refusals;
      refusals.fill(durable::LoadResult::Precondition);
      if (durable_state(m, ring, kCmdDurableLoad, hit.h, e->id, hit.snap, hit.encoder_only,
                        &refusals)) {
        failed_.erase(e->id);
        return hit;
      }
      if (evidence) {
        evidence->rank_refused = true;
        std::printf("serve: ordinary durable load refused rank_status=%s,%s,%s,%s\n",
                    durable::load_result_name(refusals[0]), durable::load_result_name(refusals[1]),
                    durable::load_result_name(refusals[2]), durable::load_result_name(refusals[3]));
      }
      const bool pool_only = std::all_of(refusals.begin(), refusals.end(), [](auto result) {
        using Result = durable::LoadResult;
        return result == Result::Ok || result == Result::PoolHeadroom || result == Result::PoolFragmentation;
      });
      if (!pool_only) failed_.insert(e->id);
      tried.insert(e->id);
    }
    return {};
  }

  void save(model::Model& m, comm::Ring& ring, int handle, uint64_t id,
            const std::vector<int32_t>& tokens, const std::vector<fe::ImageSpan>& spans,
            const std::vector<uint16_t>& rows, int snap, bool encoder_only, uint64_t now,
            size_t budget) {
    if (!id || index_.contains(id)) return;
    const auto images = durable_image::identify(tokens, spans, rows);
    if (!images) return;
    const size_t pos = snap & ~1;
    const auto* same = index_.find(tokens, *images, now, true, failed_);
    dispose_evicted(m, ring);
    if (same && same->tokens.size() >= pos) return;
    const size_t bytes = m.state_durable_file_bound(snap);
    if (!bytes || bytes > budget) return;
    const auto reserved = index_.reserve_publish(id, tokens, *images, pos, bytes, now, snap);
    dispose_evicted(m, ring);
    if (!reserved) return;
    if (!durable_state(m, ring, kCmdDurableSave, handle, id, snap, encoder_only)) return;
    if (!index_.publish(id, tokens, *images, pos, bytes, now, snap, encoder_only)) {
      durable_state(m, ring, kCmdDurableDrop, 0, id);
    } else {
      index_.prune_superseded_ancestors(id, tokens, *images, pos);
    }
    dispose_evicted(m, ring);
  }

 private:
  void dispose_evicted(model::Model& m, comm::Ring& ring) {
    for (auto old : index_.take_evicted()) {
      failed_.erase(old);
      durable_state(m, ring, kCmdDurableDrop, 0, old);
    }
  }
  durable_image::Index index_;
  std::set<uint64_t> failed_;
};
}  // namespace srv
