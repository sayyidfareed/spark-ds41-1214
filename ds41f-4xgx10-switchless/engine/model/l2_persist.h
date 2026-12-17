#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <vector>

#include "common/check.h"

namespace model {

// Clean-room opt-in CUDA L2 persisting access-policy window for the residual stream `x`.
// Strictly excludes RDMA-registered ring buffers (flags and peer reads).
// Default OFF unless DSGB10_L2_PERSIST=1 is explicitly set.
inline bool l2_persist_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("DSGB10_L2_PERSIST");
    return v && std::atoi(v) == 1;
  }();
  return on;
}

inline bool l2_attr_ok(cudaError_t e) {
  if (e == cudaSuccess) return true;
  if (e == cudaErrorNotSupported || e == cudaErrorUnsupportedLimit || e == cudaErrorInvalidValue) {
    (void)cudaGetLastError();
    return false;
  }
  CUDA_CHECK(e);
  return false;
}

inline void configure_l2_persist(cudaStream_t st, void* base_ptr, size_t bytes) {
  if (!l2_persist_enabled() || !base_ptr || bytes == 0) return;
  int dev = 0, max_persist = 0, max_win = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!l2_attr_ok(cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev)) || max_persist <= 0)
    return;
  if (!l2_attr_ok(cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev)) || max_win <= 0)
    return;
  const size_t win_bytes = std::min(bytes, static_cast<size_t>(max_win));
  const size_t limit = std::min(win_bytes, static_cast<size_t>(max_persist));
  size_t prior = 0;
  if (!l2_attr_ok(cudaDeviceGetLimit(&prior, cudaLimitPersistingL2CacheSize))) return;
  if (prior < limit && !l2_attr_ok(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit))) return;
  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow.base_ptr = base_ptr;
  attr.accessPolicyWindow.num_bytes = win_bytes;
  attr.accessPolicyWindow.hitRatio = static_cast<float>(limit) / static_cast<float>(win_bytes);
  attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  if (!l2_attr_ok(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr)) && prior < limit) {
    (void)l2_attr_ok(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prior));
  }
}

inline void apply_l2_persist_to_graph(cudaStream_t st, cudaGraph_t g) {
  if (!l2_persist_enabled() || !g) return;
  cudaStreamAttrValue attr{};
  if (!l2_attr_ok(cudaStreamGetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr)) ||
      attr.accessPolicyWindow.num_bytes == 0)
    return;
  size_t n = 0;
  CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
  if (n == 0) return;
  std::vector<cudaGraphNode_t> nodes(n);
  CUDA_CHECK(cudaGraphGetNodes(g, nodes.data(), &n));
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType t{};
    CUDA_CHECK(cudaGraphNodeGetType(node, &t));
    if (t == cudaGraphNodeTypeKernel &&
        !l2_attr_ok(cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &attr))) {
      return;
    }
  }
}

}  // namespace model
