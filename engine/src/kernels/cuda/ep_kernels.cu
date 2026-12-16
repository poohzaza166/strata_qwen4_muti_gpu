// src/kernels/cuda/ep_kernels.cu (qwen4-tp) - expert parallelism on two CUDA cards WITHOUT peer-to-peer access.
// Ported from the SYCL build's ep_kernels.dp.cpp.  Every buffer one card writes and the other reads is pinned, mapped
// host memory (cudaHostAllocMapped | cudaHostAllocPortable: the same UVA pointer works on both cards).  Writers store
// their data, __threadfence_system(), then publish the window's epoch in a flag word; readers spin on the flag with
// volatile loads (bounded: a stuck peer raises an error word instead of hanging the card).
//
// Per MoE layer (decode/verify window):
//   card 0: ep_push   - splits the routing ids (its own -> ids0, the rest -> the inbox, -1 for the other card's),
//                       weights + the int8 expert input (q4s_q8_rows) -> inbox, flag_in = epoch
//           ep_plan(ids0) + its grouped experts; ep_zero_foreign (weight 0 + zero row for card 1's entries);
//           the combine; ep_wait(flag_ret), ep_add_rows (bo += y)
//   card 1: ep_wait(flag_in), ep_pull (inbox -> VRAM), ep_plan(its ids), q4s_expert_grouped_q8,
//           ep_reduce_send: y[t] = sum over its entries of w * row -> ret (mapped), flag_ret = epoch
#include "strata/kernels/ep_kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>

namespace strata::kernels {
namespace {

__device__ __forceinline__ uint32_t ld_volatile(const uint32_t* p) { return *reinterpret_cast<const volatile uint32_t*>(p); }

__global__ void k_ep_bump(uint32_t* ctr) { *ctr += 1u; }

// one block: split the routing ids (card 0 computes an entry when it holds the expert and the expert is not handed to
// card 1 for decode), then copy weights, int8 input and scales (16-byte units) to the mapped inbox, then the epoch
__global__ void __launch_bounds__(256) k_ep_push(const int32_t* __restrict__ ids, int n_ent, const int32_t* __restrict__ res0,
                                                 const uint8_t* __restrict__ hand, int32_t* __restrict__ ids0,
                                                 const uint4* __restrict__ b, int nb16, const uint4* __restrict__ c, int nc16,
                                                 const uint4* __restrict__ d, int nd16, int32_t* inbox_ids,
                                                 uint4* inbox_b, uint4* inbox_c, uint4* inbox_d, uint32_t* flag, const uint32_t* ctr) {
    const int t = static_cast<int>(threadIdx.x);
    for (int i = t; i < n_ent; i += 256) {
        const int32_t id = ids[i];
        const bool mine = id >= 0 && res0[id] >= 0 && !(hand != nullptr && hand[id] != 0);
        ids0[i] = mine ? id : -1;
        inbox_ids[i] = mine ? -1 : id;
    }
    for (int i = t; i < nb16; i += 256) inbox_b[i] = b[i];
    for (int i = t; i < nc16; i += 256) inbox_c[i] = c[i];
    for (int i = t; i < nd16; i += 256) inbox_d[i] = d[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) *reinterpret_cast<volatile uint32_t*>(flag) = *ctr;
}

// A resident plan in the verify window's layout (counts at pl[0..3], start at pl + 4, then dst, tok, and the blob
// pointers at ptr_off) for the entries whose id is >= 0; ids < 0 belong to the other card.  n <= 64 entries.
__global__ void __launch_bounds__(64) k_ep_plan(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                               const uint8_t* cache_base, const unsigned long long* __restrict__ slot_off,
                                               long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* err) {
    __shared__ int s_id[64], s_lead[64], s_g[64], s_cnt[64], s_start[65], s_ng;
    const int t = static_cast<int>(threadIdx.x);
    int id = t < n ? ids[t] : -1;
    const int slot = id >= 0 ? res[id] : -1;
    if (id >= 0 && slot < 0) {   // an expert on neither card: nobody computes it
        if (err != nullptr) *reinterpret_cast<volatile uint32_t*>(err) = 0xE0000000u | static_cast<uint32_t>(id);
        id = -1;
    }
    s_id[t] = id;
    __syncthreads();
    int lead = -1;
    if (id >= 0) {
        lead = t;
        for (int j = 0; j < t; ++j) if (s_id[j] == id) { lead = j; break; }
    }
    s_lead[t] = lead;
    __syncthreads();
    if (id >= 0 && lead == t) {
        int g = 0, c = 0;
        for (int j = 0; j < t; ++j) if (s_id[j] >= 0 && s_lead[j] == j) ++g;
        for (int j = t; j < n; ++j) if (s_id[j] == id) ++c;
        s_g[t] = g;
        s_cnt[g] = c;
    }
    __syncthreads();
    if (t == 0) {
        int ng = 0, tot = 0;
        for (int j = 0; j < n; ++j) if (s_id[j] >= 0 && s_lead[j] == j) { s_start[ng] = tot; tot += s_cnt[ng]; ++ng; }
        s_start[ng] = tot;
        s_ng = ng;
        pl[0] = ng; pl[1] = tot; pl[2] = 0; pl[3] = 0;
    }
    __syncthreads();
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    if (id >= 0) {
        const int g = s_g[lead];
        int rank = 0;
        for (int j = 0; j < t; ++j) if (s_id[j] == id) ++rank;
        const int pos = s_start[g] + rank;
        dst[pos] = t;
        tok[pos] = t / k;
        if (lead == t) {
            start[g] = s_start[g];
            ptr[g] = reinterpret_cast<unsigned long long>(cache_base) +
                     (slot_off != nullptr ? slot_off[slot] : static_cast<unsigned long long>(slot) * static_cast<unsigned long long>(blob));
        }
    }
    if (t == 0) start[s_ng] = s_start[s_ng];
}

__global__ void k_ep_wait(const uint32_t* flag, const uint32_t* ctr, uint32_t spin_max, uint32_t* err, uint32_t code) {
    const uint32_t want = *ctr;
    uint32_t spin = 0;
    // epochs only grow (and wrap): compare the difference
    while (static_cast<int32_t>(ld_volatile(flag) - want) < 0) {
        if (++spin >= spin_max) {
            if (err != nullptr) *reinterpret_cast<volatile uint32_t*>(err) = code;
            break;
        }
    }
    __threadfence_system();
}

// mapped host -> VRAM, 16-byte units, several blocks (PCIe reads in flight)
__global__ void __launch_bounds__(256) k_ep_pull(uint4* __restrict__ dst, const uint4* src, int n16) {
    for (int i = static_cast<int>(blockIdx.x * 256 + threadIdx.x); i < n16; i += static_cast<int>(gridDim.x * 256))
        dst[i] = __ldcv(src + i);   // mapped host memory the other card wrote: never a cached copy
}

// y[t] = sum over k of (res[ids[t*K+k]] >= 0 ? w * rows[t*K+k] : 0) -> mapped `ret`; the last block publishes the epoch.
// grid: (n_embd / 1024, n_tok) blocks of 256 threads, one float4 each
__global__ void __launch_bounds__(256) k_ep_reduce_send(const float* __restrict__ rows, const int32_t* __restrict__ ids,
                                                        const float* __restrict__ w, int K, int n_embd, float* ret, uint32_t* done, uint32_t* flag,
                                                        const uint32_t* ctr) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (c < n_embd) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k < K; ++k) {
            const int e = t * K + k;
            const int32_t id = ids[e];
            if (id >= 0) {
                const float wk = w[e];
                const float4 r = *reinterpret_cast<const float4*>(rows + static_cast<size_t>(e) * n_embd + c);
                acc.x = fmaf(wk, r.x, acc.x); acc.y = fmaf(wk, r.y, acc.y);
                acc.z = fmaf(wk, r.z, acc.z); acc.w = fmaf(wk, r.w, acc.w);
            }
        }
        *reinterpret_cast<float4*>(ret + static_cast<size_t>(t) * n_embd + c) = acc;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned total = gridDim.x * gridDim.y;
        if (atomicAdd(done, 1u) == total - 1u) {
            *done = 0u;
            __threadfence_system();
            *reinterpret_cast<volatile uint32_t*>(flag) = *ctr;
        }
    }
}

// card 0, before its combine: the entries card 1 computes (ids0 < 0) get weight 0 and a zero row (never written)
__global__ void __launch_bounds__(256) k_ep_zero_foreign(const int32_t* __restrict__ ids0, float* w, float* parts, int n_ent,
                                                         int n_embd) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_ent || ids0[e] >= 0) return;
    if (threadIdx.x == 0) w[e] = 0.0f;
    float4* row = reinterpret_cast<float4*>(parts + static_cast<size_t>(e) * n_embd);
    for (int i = static_cast<int>(threadIdx.x); i < n_embd / 4; i += 256) row[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// card 0, after its combine: out[t] += y[t] (read from mapped memory)
__global__ void __launch_bounds__(256) k_ep_add_rows(float* out, const float* y, int n) {
    const int i = static_cast<int>(blockIdx.x * 256 + threadIdx.x);
    if (i < n / 4) {
        const float4 a = reinterpret_cast<float4*>(out)[i];
        const float4 b = __ldcv(reinterpret_cast<const float4*>(y) + i);
        reinterpret_cast<float4*>(out)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

inline cudaStream_t S(void* s) { return static_cast<cudaStream_t>(s); }
inline int n16(size_t bytes) { return static_cast<int>((bytes + 15) / 16); }

}  // namespace

void ep_bump(uint32_t* ctr, void* stream) { k_ep_bump<<<1, 1, 0, S(stream)>>>(ctr); }

void ep_push(const EpInbox& src, const int32_t* res0_layer, const uint8_t* hand_layer, int32_t* ids0, const EpInbox& inbox,
             int n_tok, int K, int n_embd, uint32_t* flag, const uint32_t* ctr, void* stream) {
    const size_t ent = static_cast<size_t>(n_tok) * K;
    k_ep_push<<<1, 256, 0, S(stream)>>>(
        src.ids, static_cast<int>(ent), res0_layer, hand_layer, ids0,
        reinterpret_cast<const uint4*>(src.w), n16(ent * 4),
        reinterpret_cast<const uint4*>(src.xq), n16(static_cast<size_t>(n_tok) * n_embd),
        reinterpret_cast<const uint4*>(src.xs), n16(static_cast<size_t>(n_tok) * (n_embd / 64) * 4),
        inbox.ids, reinterpret_cast<uint4*>(inbox.w), reinterpret_cast<uint4*>(inbox.xq), reinterpret_cast<uint4*>(inbox.xs),
        flag, ctr);
}

void ep_wait(const uint32_t* flag, const uint32_t* ctr, uint32_t spin_max, uint32_t* err, uint32_t code, void* stream) {
    k_ep_wait<<<1, 1, 0, S(stream)>>>(flag, ctr, spin_max, err, code);
}

void ep_pull(const EpInbox& inbox, const EpInbox& dst, int n_tok, int K, int n_embd, void* stream) {
    const size_t ent = static_cast<size_t>(n_tok) * K;
    k_ep_pull<<<1, 256, 0, S(stream)>>>(reinterpret_cast<uint4*>(dst.ids), reinterpret_cast<const uint4*>(inbox.ids), n16(ent * 4));
    k_ep_pull<<<1, 256, 0, S(stream)>>>(reinterpret_cast<uint4*>(dst.w), reinterpret_cast<const uint4*>(inbox.w), n16(ent * 4));
    k_ep_pull<<<8, 256, 0, S(stream)>>>(reinterpret_cast<uint4*>(dst.xq), reinterpret_cast<const uint4*>(inbox.xq),
                                        n16(static_cast<size_t>(n_tok) * n_embd));
    k_ep_pull<<<1, 256, 0, S(stream)>>>(reinterpret_cast<uint4*>(dst.xs), reinterpret_cast<const uint4*>(inbox.xs),
                                        n16(static_cast<size_t>(n_tok) * (n_embd / 64) * 4));
}

void ep_reduce_send(const float* rows, const int32_t* ids, const float* w, int n_tok, int K, int n_embd,
                    float* ret, uint32_t* done, uint32_t* flag, const uint32_t* ctr, void* stream) {
    k_ep_reduce_send<<<dim3(static_cast<unsigned>((n_embd + 1023) / 1024), static_cast<unsigned>(n_tok)), 256, 0, S(stream)>>>(
        rows, ids, w, K, n_embd, ret, done, flag, ctr);
}

void ep_zero_foreign(const int32_t* ids0, float* w, float* parts, int n_ent, int n_embd, void* stream) {
    k_ep_zero_foreign<<<n_ent, 256, 0, S(stream)>>>(ids0, w, parts, n_ent, n_embd);
}

void ep_plan(const int32_t* ids, int n_ent, int K, const int32_t* res_layer, const uint8_t* cache_base,
             const unsigned long long* slot_off, long long blob, int32_t* plan, long long capx, uint32_t* err, void* stream) {
    k_ep_plan<<<1, 64, 0, S(stream)>>>(ids, n_ent, K, res_layer, cache_base, slot_off, blob, plan, capx, err);
}

void ep_add_rows(float* out, const float* y, int n_tok, int n_embd, void* stream) {
    const int n = n_tok * n_embd;
    k_ep_add_rows<<<(n / 4 + 255) / 256, 256, 0, S(stream)>>>(out, y, n);
}


// qwen4-tp: Q8_0 rows -> Q4_0 rows (ggml layouts: {half d; int8 q[32]} -> {half d; uint8 q[16]}, low nibbles the first
// 16 values), for the DFlash2 draft head (STRATA_DF2_HEAD_Q4): ggml's rounding (d = the signed extreme / -8).
__global__ void k_q8_0_to_q4_0(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const uint8_t* src = in + b * 34;
    const float d8 = __half2float(*reinterpret_cast<const __half*>(src));
    const int8_t* q8 = reinterpret_cast<const int8_t*>(src + 2);
    float amax = 0.f, mx = 0.f;
    for (int j = 0; j < 32; ++j) {
        const float v = q8[j] * d8;
        if (fabsf(v) > amax) { amax = fabsf(v); mx = v; }
    }
    const float d = mx / -8.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    uint8_t* dst = out + b * 18;
    *reinterpret_cast<__half*>(dst) = __float2half(d);
    for (int j = 0; j < 16; ++j) {
        const int a = min(15, (int) (q8[j] * d8 * id + 8.5f));
        const int c = min(15, (int) (q8[j + 16] * d8 * id + 8.5f));
        dst[2 + j] = (uint8_t) (max(0, a) | (max(0, c) << 4));
    }
}

// bytes (multiple of 16) -> mapped memory from many blocks; the last block publishes the epoch
__global__ void __launch_bounds__(256) k_ep_send(const uint4* __restrict__ src, uint4* dst, int n16, uint32_t* done,
                                                 uint32_t* flag, const uint32_t* ctr) {
    for (int i = (int) (blockIdx.x * 256 + threadIdx.x); i < n16; i += (int) (gridDim.x * 256)) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(done, 1u) == gridDim.x - 1u) {
        *done = 0u;
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(flag) = *ctr;
    }
}

void ep_send(const void* src, size_t bytes, void* box, uint32_t* done, uint32_t* flag, const uint32_t* ctr, int blocks,
             void* stream) {
    k_ep_send<<<blocks, 256, 0, S(stream)>>>((const uint4*) src, (uint4*) box, n16(bytes), done, flag, ctr);
}

void ep_recv(const void* box, void* dst, size_t bytes, void* stream) {
    const int n = n16(bytes);
    k_ep_pull<<<(n + 255) / 256 < 32 ? (n + 255) / 256 : 32, 256, 0, S(stream)>>>((uint4*) dst, (const uint4*) box, n);
}

// logits [T][V0 + V1] from card 0's rows [T][V0] and card 1's [T][V1] (mapped)
__global__ void __launch_bounds__(256) k_ep_head_merge(float* __restrict__ logits, const float* __restrict__ l0,
                                                       const float* l1, int T, int V0, int V1) {
    const int V = V0 + V1;
    const int64_t n = (int64_t) T * V;
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) {
        const int t = (int) (i / V), r = (int) (i - (int64_t) t * V);
        logits[i] = r < V0 ? l0[(int64_t) t * V0 + r] : __ldcv(l1 + (int64_t) t * V1 + (r - V0));
    }
}

void ep_head_merge(float* logits, const float* l0, const float* l1, int T, int V0, int V1, void* stream) {
    k_ep_head_merge<<<256, 256, 0, S(stream)>>>(logits, l0, l1, T, V0, V1);
}

void q8_0_to_q4_0_rows(const void* in, void* out, int64_t n_blocks, void* stream) {
    k_q8_0_to_q4_0<<<(unsigned) ((n_blocks + 255) / 256), 256, 0, S(stream)>>>((const uint8_t*) in, (uint8_t*) out, n_blocks);
}

}  // namespace strata::kernels
