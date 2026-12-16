// include/strata/kernels/qsa_tile_attn.hpp (qwen4-tp) - prompt-path QSA attention over tiles of 8 consecutive queries
// (src/kernels/cuda/qsa_tile_attn.cu).  int8 K/V pools only, 8 query heads per KV head, head_dim 256.
#pragma once
#include <cstdint>
#include "strata/kernels/qsa_decode_attn.hpp"

namespace strata::kernels {

bool qsa_tile_attn_on();   // STRATA_QSA_TILE=0 turns it off
void qsa_tile_set_max_cells(int64_t n);   // the session's KV capacity in cells (the path needs <= 262144)

/// 1: done.  0: not for these pools / shapes or a context over 262144 cells (`max_cells`): nothing launched.
int qsa_tile_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                        int step_count, int step_width, int n_head, int n_kv_heads, int page_size, int64_t max_cells,
                        float* attn, int64_t n_q, void* stream);

}  // namespace strata::kernels
