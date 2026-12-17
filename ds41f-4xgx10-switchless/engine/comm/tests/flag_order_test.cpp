// flag_order_test: a relay proxy never takes a flag's new seq with the slot's old size and op (comm/flag_word.h). A neighbour's flag
// write is one inline RDMA write the card places in increasing address order (CX-7 data_in_order = 1, ENGINE-FACTS 1552-1557); Flag
// keeps seq at bytes 0..7, so the new seq can land before the new nbytes and op. The test lands a new post's bytes over the slot's
// previous use (seq - kSlots, another size and op) a piece at a time (1, 2, 4 and 8 bytes) and after every piece asks the reader:
//   - ring.cpp's reader (flagword::arrived, over what flagword::stamp sends: kSendBytes, the check word last) must never say "arrived"
//     while nbytes or op is still the old one, and must say it once every byte has landed;
//   - the control, the reader before 12-08 (seq alone, acquire) over the 16 bytes it sent, says "arrived" with the old size: the RED.
// Host only, no device code: Flag's layout and ring_dev.cuh are unchanged. Exit 0 when every check passes.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "comm/flag_word.h"
#include "comm/ring.h"

namespace {
int fails = 0, checks = 0;
// lands `bytes` of src over dst in pieces; after each piece asks `ready` and counts the answers that pair the new seq with an
// old size; *whole: ready after the last piece
template <class R>
int land(const comm::Flag& prev, const comm::Flag& next, size_t bytes, size_t piece, R ready, bool* whole) {
  int bad = 0;
  comm::Flag f = prev;
  for (size_t at = piece; at <= bytes; at += piece) {
    std::memcpy(&f, &next, at);
    if (ready(&f) && (f.nbytes != next.nbytes || f.op != next.op)) ++bad;
  }
  std::memcpy(&f, &next, bytes);
  *whole = ready(&f);
  return bad;
}
void check(bool ok, const char* what) {
  ++checks;
  if (!ok) ++fails;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}
}  // namespace

int main() {
  comm::Flag prev{}, next{};
  comm::flagword::stamp(prev, 1000, 4096, comm::kOpAllExchange);
  comm::flagword::stamp(next, 1000 + comm::kSlots, 65536, comm::kOpReduceScatter);
  const uint64_t s = next.seq;
  for (size_t piece : {1, 2, 4, 8}) {
    bool whole = false, whole_old = false;
    const int bad = land(prev, next, comm::flagword::kSendBytes, piece, [&](const comm::Flag* f) { return comm::flagword::arrived(f, s); }, &whole);
    const int bad_old = land(prev, next, 16, piece, [&](const comm::Flag* f) { return __atomic_load_n(&f->seq, __ATOMIC_ACQUIRE) == s; }, &whole_old);
    char b[200];
    std::snprintf(b, sizeof b, "pieces of %zu bytes: the reader takes the new seq only with its own size and op (%d early), and takes it once whole", piece, bad);
    check(bad == 0 && whole, b);
    std::snprintf(b, sizeof b, "pieces of %zu bytes: control, the reader before 12-08 took the new seq with the old size %d time(s) [red before]", piece, bad_old);
    check(bad_old > 0 && whole_old, b);
  }
  check(offsetof(comm::Flag, seq) == 0 && offsetof(comm::Flag, nbytes) == 8 && offsetof(comm::Flag, op) == 12 && sizeof(comm::Flag) == 64,
        "Flag's layout as the device reads it (ring_dev.cuh): unchanged");
  std::printf("flag_order_test: %d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
