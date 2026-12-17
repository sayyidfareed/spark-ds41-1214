// uring_resubmit_test: SQEs an io_uring_enter did not consume (EAGAIN, EBUSY, a short count) are submitted by the next call
// (engram/uring.h Uring::submit). Three fixed-buffer reads of a temporary file are queued; the first enter is answered EAGAIN
// without reaching the kernel (the injected fault: the kernel could not take them now); then, as store.cpp's worker does, a
// plain submit() and a submit(1) that waits for a completion. Every enter after the fault must ask the kernel to submit the
// three left in the ring, and the three reads must complete with the file's bytes. The test intercepts the engine's own
// syscall() calls (a macro around the header), so it runs on the unchanged header too. Host only; needs io_uring.
// RED, built against the old uring.h: "FAIL enter 2: to_submit 0 with 3 SQEs published and unconsumed: a wait for a completion
// would block forever" (the test answers that enter itself instead of blocking).
//   engram_uring_resubmit_test        exit 0 when every check passes
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace {
int g_enter = 0, g_fails = 0, g_fault = 1;  // enters seen; injected EAGAINs left
unsigned g_pending = 0;                    // SQEs published and not consumed, as the test tracks them
void fail(const char* what) {
  ++g_fails;
  std::printf("FAIL %s\n", what);
}
template <class... A>
long test_syscall(long nr, A... a) {
  if (nr != __NR_io_uring_enter) return ::syscall(nr, a...);
  const long args[] = {(long)a...};
  const unsigned to_submit = (unsigned)args[1], wait_nr = (unsigned)args[2];
  ++g_enter;
  if (g_fault > 0) {
    --g_fault;
    std::printf("enter %d: to_submit %u, answered EAGAIN (injected)\n", g_enter, to_submit);
    errno = EAGAIN;
    return -1;
  }
  std::printf("enter %d: to_submit %u, wait_nr %u (pending %u)\n", g_enter, to_submit, wait_nr, g_pending);
  if (to_submit < g_pending) {
    char b[200];
    std::snprintf(b, sizeof b, "enter %d: to_submit %u with %u SQEs published and unconsumed: a wait for a completion would block forever",
                  g_enter, to_submit, g_pending);
    fail(b);
    if (wait_nr) return 0;  // answered here: the real wait would never return
  }
  const long r = ::syscall(nr, a...);
  if (r > 0) g_pending -= (unsigned)r;
  return r;
}
}  // namespace

#define syscall test_syscall
#include "engram/uring.h"
#undef syscall

int main() {
  char path[] = "/tmp/uring_resubmit_XXXXXX";
  const int fd = mkstemp(path);
  if (fd < 0) return std::printf("mkstemp: %s\n", strerror(errno)), 2;
  unlink(path);
  constexpr unsigned kLen = 4096;
  static uint8_t file[3 * kLen];
  for (unsigned i = 0; i < sizeof file; ++i) file[i] = (uint8_t)(i * 7 + 3);
  if (write(fd, file, sizeof file) != (ssize_t)sizeof file) return std::printf("write failed\n"), 2;
  static uint8_t buf[3 * kLen] __attribute__((aligned(4096)));
  std::memset(buf, 0, sizeof buf);
  engram::Uring ring(4);
  ring.register_files(&fd, 1);
  const iovec iov{buf, sizeof buf};
  ring.register_buffers(&iov, 1);
  for (unsigned k = 0; k < 3; ++k) {
    io_uring_sqe* s = ring.sqe();
    ring.prep_read_fixed(s, 0, buf + k * kLen, kLen, (uint64_t)k * kLen, 0, k);
  }
  g_pending = 3;
  const int r0 = ring.submit();  // the fault: nothing consumed
  if (r0 != 0) fail("the injected EAGAIN did not return 0");
  ring.submit();   // the worker's next pass with nothing new queued (store.cpp:510)
  unsigned done = 0;
  for (int tries = 0; done < 3 && tries < 8; ++tries) {
    ring.submit(1);  // store.cpp:533: block until a read completes
    const unsigned n = ring.cq_ready();
    for (unsigned i = 0; i < n; ++i)
      if (ring.cqe(i).res != (int)kLen) fail("a read did not return its length");
    ring.cq_advance(n);
    done += n;
    if (g_fails) break;
  }
  if (done != 3) fail("the three reads did not all complete");
  else if (std::memcmp(buf, file, sizeof file) != 0) fail("the reads' bytes differ from the file's");
  std::printf("uring_resubmit_test: %u of 3 reads completed, %d failed\n", done, g_fails);
  close(fd);
  return g_fails ? 1 : 0;
}
