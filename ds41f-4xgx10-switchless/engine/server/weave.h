// The prefill interleave's decisions (serve.cpp: weave, chunk, run), apart from the server's commands and
// I/O, so that tests/weave_model.cpp runs these same functions through every state of a small universe.
// Plain values only: no clock, no I/O.
#pragma once
#include <algorithm>
#include <cstdint>

namespace srv::weave {

// A span ending at the confirmed restart point is already in KV. A partial hit
// still installs image rows in the model shared by all reads.
constexpr bool needs_image_rows(uint32_t start, uint32_t rows, int pos) {
  return uint64_t(start) + rows > uint64_t(pos);
}

constexpr bool can_interleave(int weave_ms, bool ced, bool owns_images) {
  return weave_ms > 0 && ced && !owns_images;
}

constexpr uint64_t kWaitedEvery = 4;  // every fourth chunk is the read's that arrived first

// A prompt read in progress, as the decisions see it.
struct Entry {
  uint64_t serial = 0;  // the server's count of reads
  int n = 0, pos = 0;   // the prompt's positions; the next to read
  bool ced = false;     // a CED read: its sampling chunk replays the last `replay` positions its chunks kept
  bool again = true;    // its next chunk comes right after this one, as far as the server can tell
};

// The read that has chunk number `no`, of the reads in progress: the one with the fewest rows left (a short
// prompt is not held up by a long one); every kWaitedEvery-th chunk the one that arrived first (it ends
// within kWaitedEvery times its chunks whatever arrives, then the next one does).
template <class It>
It pick(It first, It last, uint64_t no) {
  It it = first;
  const bool waited = no % kWaitedEvery == 0;
  for (It k = first; k != last; ++k)
    if (waited ? k->serial < it->serial : k->n - k->pos < it->n - it->pos) it = k;
  return it;
}

// The model's prefill state (the Engram lookups started ahead, CED's kept positions) is that of the read
// whose chunk the last prefill command was, up to where that chunk ended.
struct Last {
  uint64_t serial = 0;
  int end = -1;
};

// A read's next prefill command.
struct Piece {
  int rows = 0;
  bool last = false;       // the read's last: it samples
  bool fresh = false;      // it does not go on from the last prefill command (kPfFresh)
  bool lookahead = false;  // the piece after it comes next: its Engram lookups start with this one
  bool more = false;       // the piece after it may not be parted from this one: it is issued at once
};
inline Piece piece(const Entry& e, Last& pf, int chunk_rows, int replay) {
  Piece p;
  p.rows = std::min(chunk_rows, e.n - e.pos);
  p.last = e.pos + p.rows == e.n;
  p.fresh = pf.serial != e.serial || pf.end != e.pos;
  pf = {e.serial, e.pos + p.rows};
  const int rest = e.n - e.pos - p.rows;
  // a CED remainder shorter than the replay needs the positions the chunk before it kept
  p.more = rest > 0 && e.ced && rest < replay;
  p.lookahead = rest > 0 && (p.more || e.again);
  return p;
}

// What the loop does with reads in progress: a chunk of one, then a run of the requests decoding (which
// the interleave pauses after weave_ms; nothing, when none decodes), and so on.
struct Sched {
  uint64_t reads = 0;       // reads begun
  uint64_t picks = 0;       // chunks given
  bool decode_due = false;  // a chunk ran since the last run: a run is next, else a chunk (chunk_to)
  Last pf;

  // A read begins.
  void admit(Entry& e) { e.serial = ++reads; }
  // The requests decoding had a run (one that a new request cut short does not count), with reads in
  // progress or without: a read that arrives after it has its first chunk before their next.
  void ran() { decode_due = false; }
  // The read that has the next chunk, of chunk_rows rows at most. Its `again`: whether the chunk after
  // that is its own too when nothing arrives.
  template <class It>
  It chunk_to(It first, It last, int chunk_rows) {
    const It it = pick(first, last, ++picks);
    it->pos += chunk_rows;
    it->again = it->pos < it->n && pick(first, last, picks + 1) == it;
    it->pos -= chunk_rows;
    decode_due = true;
    return it;
  }
};

// Turns (--slice) under the interleave: a request's run that the interleave paused after `sampled` tokens
// goes on with what is left of its turn in its next run; without this a run cut every weave_ms would never
// give the requests waiting for a slot their turn.
inline int turn_left(int turn, int slice) { return std::max(1, slice - turn); }
// true: the turn is over (its runs' tokens add up to a turn's)
inline bool turn_spent(int& turn, int slice, int sampled) {
  turn += sampled;
  if (turn < slice) return false;
  turn = 0;
  return true;
}

}  // namespace srv::weave
