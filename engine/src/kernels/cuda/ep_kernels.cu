// src/kernels/cuda/ep_kernels.cu (qwen4-tp) - expert parallelism on two CUDA cards WITHOUT peer-to-peer access.
// Ported from the SYCL build's ep_kernels.dp.cpp.  Every buffer one card writes and the other reads is pinned, mapped
// host memory (cudaHostAllocMapped | cudaHostAllocPortable: the same UVA pointer works on both cards).  Writers store
// their data, __threadfence_system(), then publish the window's epoch in a flag word; readers spin on the flag with
// volatile loads (bounded: a stuck peer raises an error word instead of hanging the card).
//
// Per MoE layer (decode/verify window):
//   card 0: ep_push   - routing ids + weights + the int8 expert input (q4s_q8_rows) -> inbox, flag_in = epoch
//   card 1: ep_wait(flag_in), ep_pull (inbox -> VRAM), resident plan of ITS experts, q4s_expert_grouped_q8,
//           ep_reduce_send: y[t] = sum over its entries of w * row  -> ret (mapped), flag_ret = epoch
//   card 0: its own experts; ep_zero_foreign (weight 0 + zero row for card 1's entries) before the combine;
//           after the combine: ep_wait(flag_ret), ep_add_rows (bo += y)
#include "strata/kernels/ep_kernels.hpp"

#include <cuda_runtime.h>
#include <algorithm>

namespace strata::kernels {
namespace {

__device__ __forceinline__ uint32_t ld_volatile(const uint32_t* p) { return *reinterpret_cast<const volatile uint32_t*>(p); }

__global__ void k_ep_bump(uint32_t* ctr) { *ctr += 1u; }

// one block: copy `n16` 16-byte units (src -> mapped dst), then the epoch into the flag
__global__ void __launch_bounds__(256) k_ep_push(const uint4* __restrict__ a, int na16, const uint4* __restrict__ b, int nb16,
                                                 const uint4* __restrict__ c, int nc16, const uint4* __restrict__ d, int nd16,
                                                 uint4* inbox_a, uint4* inbox_b, uint4* inbox_c, uint4* inbox_d,
                                                 uint32_t* flag, const uint32_t* ctr) {
    const int t = static_cast<int>(threadIdx.x);
    for (int i = t; i < na16; i += 256) inbox_a[i] = a[i];
    for (int i = t; i < nb16; i += 256) inbox_b[i] = b[i];
    for (int i = t; i < nc16; i += 256) inbox_c[i] = c[i];
    for (int i = t; i < nd16; i += 256) inbox_d[i] = d[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) *reinterpret_cast<volatile uint32_t*>(flag) = *ctr;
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
                                                        const float* __restrict__ w, const int32_t* __restrict__ res,
                                                        int K, int n_embd, float* ret, uint32_t* done, uint32_t* flag,
                                                        const uint32_t* ctr) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (c < n_embd) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k < K; ++k) {
            const int e = t * K + k;
            const int32_t id = ids[e];
            if (id >= 0 && res[id] >= 0) {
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

// card 0, before its combine: the entries card 1 computes get weight 0 and a zero row (the row was never written)
__global__ void __launch_bounds__(256) k_ep_zero_foreign(const int32_t* __restrict__ ids, const int32_t* __restrict__ res0,
                                                         float* w, float* parts, int n_ent, int n_embd) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_ent) return;
    const int32_t id = ids[e];
    if (id >= 0 && res0[id] >= 0) return;   // card 0's own entry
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

void ep_push(const EpInbox& src, const EpInbox& inbox, int n_tok, int K, int n_embd, uint32_t* flag, const uint32_t* ctr,
             void* stream) {
    const size_t ent = static_cast<size_t>(n_tok) * K;
    k_ep_push<<<1, 256, 0, S(stream)>>>(
        reinterpret_cast<const uint4*>(src.ids), n16(ent * 4), reinterpret_cast<const uint4*>(src.w), n16(ent * 4),
        reinterpret_cast<const uint4*>(src.xq), n16(static_cast<size_t>(n_tok) * n_embd),
        reinterpret_cast<const uint4*>(src.xs), n16(static_cast<size_t>(n_tok) * (n_embd / 64) * 4),
        reinterpret_cast<uint4*>(inbox.ids), reinterpret_cast<uint4*>(inbox.w), reinterpret_cast<uint4*>(inbox.xq),
        reinterpret_cast<uint4*>(inbox.xs), flag, ctr);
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

void ep_reduce_send(const float* rows, const int32_t* ids, const float* w, const int32_t* res, int n_tok, int K, int n_embd,
                    float* ret, uint32_t* done, uint32_t* flag, const uint32_t* ctr, void* stream) {
    k_ep_reduce_send<<<dim3(static_cast<unsigned>((n_embd + 1023) / 1024), static_cast<unsigned>(n_tok)), 256, 0, S(stream)>>>(
        rows, ids, w, res, K, n_embd, ret, done, flag, ctr);
}

void ep_zero_foreign(const int32_t* ids, const int32_t* res0, float* w, float* parts, int n_ent, int n_embd, void* stream) {
    k_ep_zero_foreign<<<n_ent, 256, 0, S(stream)>>>(ids, res0, w, parts, n_ent, n_embd);
}

void ep_add_rows(float* out, const float* y, int n_tok, int n_embd, void* stream) {
    const int n = n_tok * n_embd;
    k_ep_add_rows<<<(n / 4 + 255) / 256, 256, 0, S(stream)>>>(out, y, n);
}

}  // namespace strata::kernels
