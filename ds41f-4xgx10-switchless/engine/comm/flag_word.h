// The relay proxy's read of a neighbour's flag (host only: ring.cpp and tests/flag_order_test.cpp include it; no .cu does). A
// neighbour posts {seq, nbytes, op} as ONE inline RDMA write, and the card places a write's bytes in increasing address order (CX-7
// qpc.data_in_order = 1, ENGINE-FACTS 1552-1557). Flag puts seq first (bytes 0..7), so a proxy that sees the new seq could read the
// slot's previous nbytes and op (seq - kSlots: another size) and relay a wrong length. The struct and every device access to it
// stay as they are (ring_dev.cuh reads and writes seq, nbytes and op by offset): the sender also writes seq's low 32 bits into
// pad[0] (bytes 16..19, which nothing else uses) and sends 20 bytes; the reader takes nbytes and op only once pad[0] holds them
// too, which the in-order placement puts after them. The GPU's own doorbell (kPost, written by the GPU with a release store after
// nbytes and op) is not read this way.
#pragma once
#include <cstdint>

#include "comm/ring.h"

namespace comm::flagword {

constexpr uint32_t kSendBytes = 20;  // {seq, nbytes, op} and pad[0]
static_assert(offsetof(Flag, pad) == 16 && offsetof(Flag, seq) == 0, "the check word follows {seq, nbytes, op}");

// what a sender writes into its inline source before posting it
inline void stamp(Flag& f, uint64_t seq, uint32_t nbytes, uint32_t op) {
  f.seq = seq, f.nbytes = nbytes, f.op = op, f.pad[0] = (uint32_t)seq;
}
// post `s` arrived whole in flag f: its seq, then its check word (acquire: nbytes and op read after it are s's)
inline bool arrived(const Flag* f, uint64_t s) {
  return __atomic_load_n(&f->seq, __ATOMIC_ACQUIRE) == s && __atomic_load_n(&f->pad[0], __ATOMIC_ACQUIRE) == (uint32_t)s;
}

}  // namespace comm::flagword
