// include/strata/kernels/ep_kernels.hpp (qwen4-tp) - two-card expert parallelism without P2P (src/kernels/cuda/ep_kernels.cu)
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// One layer's expert input as card 0 sends it: routing ids and weights (n_tok x K), the int8 rotated input and its
/// per-64 scales (q4s_q8_rows).  Every size is a multiple of 16 bytes for Qwen4 (K 8, n_embd 2048).
struct EpInbox {
    int32_t* ids = nullptr;
    float* w = nullptr;
    int8_t* xq = nullptr;
    float* xs = nullptr;
};

void ep_bump(uint32_t* ctr, void* stream);
/// card 0: ids -> ids0 (its own entries, -1 elsewhere) and the inbox's ids (card 1's, -1 elsewhere); then the rest.
/// An entry is card 0's when res0_layer[id] >= 0 and hand_layer[id] == 0 (hand_layer may be null).
void ep_push(const EpInbox& src, const int32_t* res0_layer, const uint8_t* hand_layer, int32_t* ids0, const EpInbox& inbox,
             int n_tok, int K, int n_embd, uint32_t* flag, const uint32_t* ctr, void* stream);
/// a plan in the verify window's layout for the entries with id >= 0 (n_ent <= 64)
void ep_plan(const int32_t* ids, int n_ent, int K, const int32_t* res_layer, const uint8_t* cache_base,
             const unsigned long long* slot_off, long long blob, int32_t* plan, long long capx, uint32_t* err, void* stream);
void ep_wait(const uint32_t* flag, const uint32_t* ctr, uint32_t spin_max, uint32_t* err, uint32_t code, void* stream);
void ep_pull(const EpInbox& inbox, const EpInbox& dst, int n_tok, int K, int n_embd, void* stream);
void ep_reduce_send(const float* rows, const int32_t* ids, const float* w, int n_tok, int K, int n_embd,
                    float* ret, uint32_t* done, uint32_t* flag, const uint32_t* ctr, void* stream);
void ep_zero_foreign(const int32_t* ids0, float* w, float* parts, int n_ent, int n_embd, void* stream);
void ep_add_rows(float* out, const float* y, int n_tok, int n_embd, void* stream);

/// bytes (a multiple of 16) to mapped memory from `blocks` blocks; the last one stores *ctr in *flag (done: zeroed counter)
void ep_send(const void* src, size_t bytes, void* box, uint32_t* done, uint32_t* flag, const uint32_t* ctr, int blocks,
             void* stream);
/// mapped memory -> VRAM, never a cached copy
void ep_recv(const void* box, void* dst, size_t bytes, void* stream);
/// logits [T][V0 + V1] = card 0's [T][V0] then card 1's [T][V1] (mapped)
void ep_head_merge(float* logits, const float* l0, const float* l1, int T, int V0, int V1, void* stream);
/// Q8_0 rows -> Q4_0 rows (n_blocks blocks of 32 values), ggml layouts and rounding.
void q8_0_to_q4_0_rows(const void* in, void* out, int64_t n_blocks, void* stream);

}  // namespace strata::kernels
