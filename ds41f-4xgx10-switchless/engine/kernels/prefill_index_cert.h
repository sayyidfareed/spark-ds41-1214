// Higham-certified exact sub-page pruning for DeepSeek-V4.1-Flash MXFP4 prefill indexer.
//
// Algorithm credited to knapcio/ds41-fast (MIT License, include/ds41_csa2_prefill_prune.cuh),
// adapted for Pico's transposed fp4x128_byte MXFP4 layout and exact BF16-rounded
// relu_mul_bf16x2 / f2bf score arithmetic with bit-exact ascending-position tie-breaking.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "attn/attn.h"

namespace dsk {
namespace idx_cert {

int env_prune_mode();
int env_min_n();
const uint64_t* stats_device_ptr();
void clear_workspace(cudaStream_t s);

// Unified entry point called from dsk::index_topk_p when eligible (bkeys == nullptr, max_n >= min_n, kmax == 512).
// Returns false if workspace cannot satisfy request (caller falls back transparently to stock full scan).
bool run_certified_index_topk_p(
    const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n, int batch,
    uint16_t* keys, int keys_stride, int kmax, int* out_pos, uint16_t* out_key, cudaStream_t s,
    bool collect_stats = false);

}  // namespace idx_cert
}  // namespace dsk
