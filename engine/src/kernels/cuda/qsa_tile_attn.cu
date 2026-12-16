// src/kernels/cuda/qsa_tile_attn.cu (qwen4-tp) - prompt-path QSA attention over tiles of consecutive queries.
//
// prompt_attn_i8_kernel runs one block per (query, KV head): each block gathers its own ~2048 selected int8 K/V rows
// (~1 MB) and fills 8 of the 16 MMA rows, so a long prompt is bound by those gathers (~1 s of a 20K prompt on an RTX
// 3060).  Consecutive queries select mostly the same cells.  Here a block takes 8 consecutive queries x the 8 query heads
// of one KV head (64 rows): a first kernel builds the tile's union of selected cells (sorted) and, per cell, which of
// the 8 queries selected it; the attention kernel streams the union once (int8 K/V staged by cp.async, dequantized to
// FP16 with their per-64 scales), masks every (query, cell) the query did not select, and runs the online softmax.
// FP16 Q and K/V on the MMAs (the i8 kernel splits Q in hi/lo halves): ~1e-3 relative on the scores.
// STRATA_QSA_TILE=1 turns it on (off by default: 1.4x faster on its own, no end-to-end prompt gain measured).
#include "strata/kernels/qsa_tile_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int HD = 256;
constexpr int TQ = 4;              // queries per tile
constexpr int GH = 8;              // query heads per KV head (Qwen4: 16 / 2)
constexpr int ROWS = TQ * GH;      // 32
constexpr int CH = 16;             // cells per chunk
constexpr int LD = HD + 8;         // fp16 row stride in smem (bank spread for ldmatrix)
constexpr int THREADS = 128;      // 4 warps: m-tile (w & 1) x d-half (w >> 1)
constexpr int MAX_POS = 262144;    // the union bitmap's reach (positions); a longer context keeps the old kernel
constexpr int BM_WORDS = MAX_POS / 32;

struct TileScratch {
    int32_t* cells = nullptr;     // [n_tiles][TQ * cap]
    uint32_t* masks = nullptr;    // [n_tiles][TQ * cap]
    int32_t* count = nullptr;     // [n_tiles]
    size_t cap_tiles = 0, cap_cells = 0;
};
TileScratch g_ts[64];

__device__ __forceinline__ void cp_async16(void* smem, const void* g, bool ok) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(g), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// one block per tile: the union of its queries' selected cells (sorted) and per cell the queries that selected it
constexpr int UTHREADS = 256;
__global__ void __launch_bounds__(UTHREADS) k_tile_union(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                        int step_count, int step_width, int64_t cap, int n_q,
                                                        int32_t* __restrict__ cells, uint32_t* __restrict__ masks,
                                                        int32_t* __restrict__ count, int64_t tile_cap) {
    extern __shared__ uint32_t bm[];          // BM_WORDS bitmap, then BM_WORDS / 32 + 1 ... prefix of word popcounts
    uint32_t* pre = bm + BM_WORDS;            // [BM_WORDS]
    __shared__ int s_maxw, s_bad;
    const int tile = blockIdx.x, t = threadIdx.x;
    const int q0 = tile * TQ;
    const int nq = min(TQ, n_q - q0);
    if (t == 0) { s_maxw = 0; s_bad = 0; }
    __syncthreads();
    int mx = -1;
    for (int j = 0; j < nq; ++j) {
        const int n = steps[(size_t) (q0 + j) * step_count + step_width];
        const int32_t* id = ids + (size_t) (q0 + j) * cap;
        for (int c = t; c < n; c += UTHREADS) mx = max(mx, id[c]);
    }
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) { atomicMax(&s_maxw, mx < 0 ? 0 : (mx >> 5) + 1); if (mx >= MAX_POS) s_bad = 1; }
    __syncthreads();
    const int nw = s_maxw;
    if (s_bad) { if (t == 0) count[tile] = -1; return; }
    for (int w = t; w < nw; w += UTHREADS) bm[w] = 0u;
    __syncthreads();
    for (int j = 0; j < nq; ++j) {
        const int n = steps[(size_t) (q0 + j) * step_count + step_width];
        const int32_t* id = ids + (size_t) (q0 + j) * cap;
        for (int c = t; c < n; c += UTHREADS) {
            const int cell = id[c];
            if (cell >= 0) atomicOr(&bm[cell >> 5], 1u << (cell & 31));
        }
    }
    __syncthreads();
    // exclusive prefix of popcounts: each thread a contiguous run of words, then a block scan of the run totals
    const int per = (nw + UTHREADS - 1) / UTHREADS;
    const int w0 = t * per, w1 = min(nw, w0 + per);
    int run = 0;
    for (int w = w0; w < w1; ++w) run += __popc(bm[w]);
    __shared__ int s_run[UTHREADS];
    s_run[t] = run;
    __syncthreads();
    for (int off = 1; off < UTHREADS; off <<= 1) {
        const int v = t >= off ? s_run[t - off] : 0;
        __syncthreads();
        s_run[t] += v;
        __syncthreads();
    }
    int base = s_run[t] - run;
    for (int w = w0; w < w1; ++w) { pre[w] = (uint32_t) base; base += __popc(bm[w]); }
    __syncthreads();
    const int total = s_run[UTHREADS - 1];
    if (total > tile_cap) { if (t == 0) count[tile] = -1; return; }
    int32_t* uc = cells + (size_t) tile * tile_cap;
    uint32_t* um = masks + (size_t) tile * tile_cap;
    for (int w = t; w < nw; w += UTHREADS) {
        uint32_t b = bm[w];
        int r = (int) pre[w];
        while (b) {
            const int bit = __ffs(b) - 1;
            b &= b - 1;
            uc[r] = w * 32 + bit;
            um[r] = 0u;
            ++r;
        }
    }
    __syncthreads();
    for (int j = 0; j < nq; ++j) {
        const int n = steps[(size_t) (q0 + j) * step_count + step_width];
        const int32_t* id = ids + (size_t) (q0 + j) * cap;
        for (int c = t; c < n; c += UTHREADS) {
            const int cell = id[c];
            if (cell < 0) continue;
            const int w = cell >> 5;
            const int r = (int) pre[w] + __popc(bm[w] & ((1u << (cell & 31)) - 1u));
            atomicOr(&um[r], 1u << j);
        }
    }
    if (t == 0) count[tile] = total;
}

struct AttnSmem {
    __half qs[ROWS][LD];
    __half ks[CH][LD];
    __half vs[CH][LD];
    uint32_t msk[CH];
    float ksc[CH][4];
    float vsc[CH][4];
    uint32_t mor;              // OR of the chunk's masks: which of the 8 queries have a cell in it
    float qscale;
};

__device__ __forceinline__ void pair_sync(int mt) {   // the two warps of m-tile mt (named barrier 1 + mt, 64 threads)
    asm volatile("bar.sync %0, 64;\n" ::"r"(1 + mt));
}

// one block per (tile, KV head); warp w: rows (w & 3) * 16 .. +16 (two queries x 8 heads), dims (w >> 2) * 128 .. +128
__global__ void __launch_bounds__(THREADS, 3) k_tile_attn(const float* __restrict__ q, const int8_t* __restrict__ kq,
                                                          const int8_t* __restrict__ vq, const uint16_t* __restrict__ ksg,
                                                          const uint16_t* __restrict__ vsg, const int32_t* __restrict__ page_table,
                                                          int page_size, int n_kv_heads, const int32_t* __restrict__ cells,
                                                          const uint32_t* __restrict__ masks, const int32_t* __restrict__ count,
                                                          int64_t tile_cap, int n_q, float scale_log2, float* __restrict__ attn,
                                                          int32_t* __restrict__ fallback) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    AttnSmem& S = *reinterpret_cast<AttnSmem*>(smem_raw);
    const int tile = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int mt = warp & 1, dh = warp >> 1;
    const int q0 = tile * TQ;
    const int nq = min(TQ, n_q - q0);
    const int U = count[tile];
    if (U < 0) { if (t == 0 && kvh == 0) atomicAdd(fallback, 1); return; }
    const int n_head = n_kv_heads * GH;
    const int32_t* uc = cells + (size_t) tile * tile_cap;
    const uint32_t* um = masks + (size_t) tile * tile_cap;

    float qm = 0.f;
    for (int i = t; i < ROWS * HD; i += THREADS) {
        const int r = i / HD, d = i - r * HD, j = r / GH;
        if (j < nq) qm = fmaxf(qm, fabsf(q[((size_t) (q0 + j) * n_head + kvh * GH + (r % GH)) * HD + d]));
    }
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    __shared__ float s_qm[THREADS / 32];
    if (lane == 0) s_qm[warp] = qm;
    __syncthreads();
    if (t == 0) {
        float m = 0.f;
        for (int w = 0; w < THREADS / 32; ++w) m = fmaxf(m, s_qm[w]);
        int e = 0;
        if (m > 0.f) frexpf(m, &e);
        S.qscale = ldexpf(1.0f, 14 - e);
    }
    __syncthreads();
    const float qup = S.qscale;
    const float sdown = scale_log2 / qup;
    for (int i = t; i < ROWS * HD / 2; i += THREADS) {
        const int r = (2 * i) / HD, d = (2 * i) - r * HD, j = r / GH;
        float2 x = make_float2(0.f, 0.f);
        if (j < nq) x = *reinterpret_cast<const float2*>(q + ((size_t) (q0 + j) * n_head + kvh * GH + (r % GH)) * HD + d);
        *reinterpret_cast<__half2*>(&S.qs[r][d]) = __floats2half2_rn(x.x * qup, x.y * qup);
    }

    // loader role: cell lc = t >> 3, pieces lp and lp + 8 (16 bytes each) of its K and V rows
    const int lc = t >> 3, lp = t & 7;
    uint4 rk0, rk1, rv0, rv1;
    float sk0, sk1, sv0, sv1;
    uint32_t rm = 0u;
    auto fetch = [&](int c0) {
        const int c = c0 + lc;
        int r = -1;
        if (c < U) {
            const int cell = uc[c];
            const int page = page_table[cell / page_size];
            r = page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
        }
        if (r >= 0) {
            const uint4* kr = reinterpret_cast<const uint4*>(kq + (size_t) r * HD);
            const uint4* vr = reinterpret_cast<const uint4*>(vq + (size_t) r * HD);
            rk0 = kr[lp]; rk1 = kr[lp + 8]; rv0 = vr[lp]; rv1 = vr[lp + 8];
            sk0 = __half2float(__ushort_as_half(ksg[(size_t) r * 4 + (lp >> 2)]));
            sk1 = __half2float(__ushort_as_half(ksg[(size_t) r * 4 + ((lp + 8) >> 2)]));
            sv0 = __half2float(__ushort_as_half(vsg[(size_t) r * 4 + (lp >> 2)]));
            sv1 = __half2float(__ushort_as_half(vsg[(size_t) r * 4 + ((lp + 8) >> 2)]));
        } else {
            rk0 = rk1 = rv0 = rv1 = make_uint4(0, 0, 0, 0);
            sk0 = sk1 = sv0 = sv1 = 0.f;
        }
        rm = (lp == 0 && c < U) ? um[c] : 0u;
    };
    auto cvt4 = [](uint32_t w, uint32_t& lo, uint32_t& hi) {   // 4 int8 -> 4 exact fp16 integers
        const uint32_t x = w ^ 0x80808080u;
        const uint32_t l = __byte_perm(x, 0x64646464u, 0x5140);
        const uint32_t h = __byte_perm(x, 0x64646464u, 0x5342);
        const uint32_t k1152 = 0x64806480u;
        const __half2 rl = __hsub2(*reinterpret_cast<const __half2*>(&l), *reinterpret_cast<const __half2*>(&k1152));
        const __half2 rh = __hsub2(*reinterpret_cast<const __half2*>(&h), *reinterpret_cast<const __half2*>(&k1152));
        lo = *reinterpret_cast<const uint32_t*>(&rl);
        hi = *reinterpret_cast<const uint32_t*>(&rh);
    };
    auto store16 = [&](__half* dst, uint4 w) {
        uint4 a, b;
        cvt4(w.x, a.x, a.y);
        cvt4(w.y, a.z, a.w);
        cvt4(w.z, b.x, b.y);
        cvt4(w.w, b.z, b.w);
        reinterpret_cast<uint4*>(dst)[0] = a;
        reinterpret_cast<uint4*>(dst)[1] = b;
    };
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    const int rowA = mt * 16 + gid, rowB = rowA + 8;
    const int jA = rowA / GH, jB = rowB / GH;

    const int n_chunks = (U + CH - 1) / CH;
    fetch(0);
    for (int ci = 0; ci < n_chunks; ++ci) {
        __syncthreads();   // the previous chunk's MMAs are done with ks / vs
        store16(&S.ks[lc][lp * 16], rk0);
        store16(&S.ks[lc][(lp + 8) * 16], rk1);
        store16(&S.vs[lc][lp * 16], rv0);
        store16(&S.vs[lc][(lp + 8) * 16], rv1);
        if ((lp & 3) == 0) {   // lp 0: groups 0 and 2, lp 4: groups 1 and 3
            S.ksc[lc][lp >> 2] = sk0; S.ksc[lc][(lp + 8) >> 2] = sk1;
            S.vsc[lc][lp >> 2] = sv0; S.vsc[lc][(lp + 8) >> 2] = sv1;
        }
        if (lp == 0) S.msk[lc] = rm;
        if (t == 0) S.mor = 0u;
        __syncthreads();
        if (lp == 0 && rm != 0u) atomicOr(&S.mor, rm);
        __syncthreads();
        const bool busy = ((S.mor >> (2 * mt)) & 3u) != 0u;   // this m-tile's two queries (rows mt * 16: queries 2 mt, 2 mt + 1)
        if (ci + 1 < n_chunks) fetch((ci + 1) * CH);   // in flight during this chunk's MMAs
        if (!busy) continue;   // both warps of the pair skip together (the pair barriers stay matched)
        // scores: 16 rows x 16 cells, per 64-dim group (the K codes' scale is per cell and group)
        float s[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) { s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f; }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float sg[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) { sg[nt][0] = 0.f; sg[nt][1] = 0.f; sg[nt][2] = 0.f; sg[nt][3] = 0.f; }
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k16 = g * 4 + kk;
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                ldsm_x4(a0, a1, a2, a3, &S.qs[mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)][k16 * 16 + (lane >> 4) * 8]);
                ldsm_x4(b0, b1, b2, b3, &S.ks[((lane >> 4) & 1) * 8 + (lane & 7)][k16 * 16 + ((lane >> 3) & 1) * 8]);
                mma(sg[0], a0, a1, a2, a3, b0, b1);
                mma(sg[1], a0, a1, a2, a3, b2, b3);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const float k0 = S.ksc[nt * 8 + 2 * tig][g], k1 = S.ksc[nt * 8 + 2 * tig + 1][g];
                s[nt][0] = fmaf(k0, sg[nt][0], s[nt][0]);
                s[nt][1] = fmaf(k1, sg[nt][1], s[nt][1]);
                s[nt][2] = fmaf(k0, sg[nt][2], s[nt][2]);
                s[nt][3] = fmaf(k1, sg[nt][3], s[nt][3]);
            }
        }
        float cmA = -INFINITY, cmB = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            const uint32_t m0 = S.msk[c0], m1 = S.msk[c0 + 1];
            s[nt][0] = (jA < nq && ((m0 >> jA) & 1u)) ? s[nt][0] * sdown : -INFINITY;
            s[nt][1] = (jA < nq && ((m1 >> jA) & 1u)) ? s[nt][1] * sdown : -INFINITY;
            s[nt][2] = (jB < nq && ((m0 >> jB) & 1u)) ? s[nt][2] * sdown : -INFINITY;
            s[nt][3] = (jB < nq && ((m1 >> jB) & 1u)) ? s[nt][3] * sdown : -INFINITY;
            cmA = fmaxf(cmA, fmaxf(s[nt][0], s[nt][1]));
            cmB = fmaxf(cmB, fmaxf(s[nt][2], s[nt][3]));
        }
        cmA = fmaxf(cmA, __shfl_xor_sync(0xffffffffu, cmA, 1));
        cmA = fmaxf(cmA, __shfl_xor_sync(0xffffffffu, cmA, 2));
        cmB = fmaxf(cmB, __shfl_xor_sync(0xffffffffu, cmB, 1));
        cmB = fmaxf(cmB, __shfl_xor_sync(0xffffffffu, cmB, 2));
        const float nmA = fmaxf(mA, cmA), nmB = fmaxf(mB, cmB);
        const float aA = nmA == -INFINITY ? 1.f : exp2f(mA - nmA);
        const float aB = nmB == -INFINITY ? 1.f : exp2f(mB - nmB);
        float psA = 0.f, psB = 0.f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            s[nt][0] = nmA == -INFINITY ? 0.f : exp2f(s[nt][0] - nmA);
            s[nt][1] = nmA == -INFINITY ? 0.f : exp2f(s[nt][1] - nmA);
            s[nt][2] = nmB == -INFINITY ? 0.f : exp2f(s[nt][2] - nmB);
            s[nt][3] = nmB == -INFINITY ? 0.f : exp2f(s[nt][3] - nmB);
            psA += s[nt][0] + s[nt][1];
            psB += s[nt][2] + s[nt][3];
        }
        psA += __shfl_xor_sync(0xffffffffu, psA, 1);
        psA += __shfl_xor_sync(0xffffffffu, psA, 2);
        psB += __shfl_xor_sync(0xffffffffu, psB, 1);
        psB += __shfl_xor_sync(0xffffffffu, psB, 2);
        lA = lA * aA + psA;
        lB = lB * aB + psB;
        mA = nmA;
        mB = nmB;
#pragma unroll
        for (int i = 0; i < 16; ++i) { o[i][0] *= aA; o[i][1] *= aA; o[i][2] *= aB; o[i][3] *= aB; }
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {   // this warp's two 64-dim groups
            const int g = dh * 2 + gg;
            const float v00 = S.vsc[2 * tig][g], v01 = S.vsc[2 * tig + 1][g];
            const float v10 = S.vsc[8 + 2 * tig][g], v11 = S.vsc[8 + 2 * tig + 1][g];
            const uint32_t a0 = pack_h2(s[0][0] * v00, s[0][1] * v01);
            const uint32_t a1 = pack_h2(s[0][2] * v00, s[0][3] * v01);
            const uint32_t a2 = pack_h2(s[1][0] * v10, s[1][1] * v11);
            const uint32_t a3 = pack_h2(s[1][2] * v10, s[1][3] * v11);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, &S.vs[(lane & 15)][g * 64 + np * 16 + (lane >> 4) * 8]);
                mma(o[gg * 8 + np * 2], a0, a1, a2, a3, b0, b1);
                mma(o[gg * 8 + np * 2 + 1], a0, a1, a2, a3, b2, b3);
            }
        }
    }
    const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int d = dh * 128 + i * 8 + 2 * tig;
        if (jA < nq) {
            float* dst = attn + ((size_t) (q0 + jA) * n_head + kvh * GH + (rowA % GH)) * HD + d;
            *reinterpret_cast<float2*>(dst) = make_float2(o[i][0] * iA, o[i][1] * iA);
        }
        if (jB < nq) {
            float* dst = attn + ((size_t) (q0 + jB) * n_head + kvh * GH + (rowB % GH)) * HD + d;
            *reinterpret_cast<float2*>(dst) = make_float2(o[i][2] * iB, o[i][3] * iB);
        }
    }
}

}  // namespace

static int64_t g_max_cells = -1;   // set by the engine (the session's KV capacity); unknown: the tile path stays off
void qsa_tile_set_max_cells(int64_t n) { g_max_cells = n; }

bool qsa_tile_attn_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QSA_TILE"); return v != nullptr && v[0] == '1'; }();   // opt-in: no end-to-end gain measured
    return on;
}

int qsa_tile_attn_batch(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap,
                        int step_count, int step_width, int n_head, int n_kv_heads, int page_size, int64_t max_cells,
                        float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return 1;
    if (max_cells < 0) max_cells = g_max_cells;
    if (max_cells < 0 || max_cells > MAX_POS || p.k_q == nullptr || p.v_q == nullptr || p.k_scale == nullptr || p.v_scale == nullptr || p.page_table == nullptr ||
        n_head != n_kv_heads * GH || qsa_pools_fp8(p))
        return 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return 0;
    static bool attr[64] = {};
    const int ubytes = 2 * BM_WORDS * 4;
    const int abytes = (int) sizeof(AttnSmem);
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(k_tile_union, cudaFuncAttributeMaxDynamicSharedMemorySize, ubytes) != cudaSuccess ||
            cudaFuncSetAttribute(k_tile_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, abytes) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        attr[dev] = true;
    }
    TileScratch& ts = g_ts[dev];
    const size_t n_tiles = (size_t) ((n_q + TQ - 1) / TQ);
    const size_t tile_cap = (size_t) cap * TQ;
    if (n_tiles > ts.cap_tiles || tile_cap > ts.cap_cells) {
        if (ts.cells) { cudaFree(ts.cells); cudaFree(ts.masks); cudaFree(ts.count); }
        ts.cap_tiles = n_tiles > ts.cap_tiles ? n_tiles : ts.cap_tiles;
        ts.cap_cells = tile_cap > ts.cap_cells ? tile_cap : ts.cap_cells;
        if (cudaMalloc((void**) &ts.cells, ts.cap_tiles * ts.cap_cells * 4) != cudaSuccess ||
            cudaMalloc((void**) &ts.masks, ts.cap_tiles * ts.cap_cells * 4) != cudaSuccess ||
            cudaMalloc((void**) &ts.count, (ts.cap_tiles + 1) * 4) != cudaSuccess) {
            cudaGetLastError();
            ts.cells = nullptr; ts.masks = nullptr; ts.count = nullptr; ts.cap_tiles = ts.cap_cells = 0;
            return 0;
        }
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    int32_t* fb = ts.count + ts.cap_tiles;
    cudaMemsetAsync(fb, 0, 4, st);
    k_tile_union<<<(unsigned) n_tiles, UTHREADS, ubytes, st>>>(ids, steps, step_count, step_width, cap, (int) n_q, ts.cells,
                                                              ts.masks, ts.count, (int64_t) ts.cap_cells);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    k_tile_attn<<<dim3((unsigned) n_tiles, (unsigned) n_kv_heads), THREADS, abytes, st>>>(
        q, p.k_q, p.v_q, p.k_scale, p.v_scale, p.page_table, page_size, n_kv_heads, ts.cells, ts.masks, ts.count,
        (int64_t) ts.cap_cells, (int) n_q, scale_log2, attn, fb);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_tile_attn: %s\n", cudaGetErrorString(e)); return 0; }
    static const bool stats = std::getenv("STRATA_QSA_TILE_STATS") != nullptr;
    static int said = 0;
    if (stats && said < 6) {   // union size per tile against the cells per query (debug: syncs the stream)
        std::vector<int32_t> cnt(n_tiles), stp((size_t) n_q * step_count);
        cudaMemcpyAsync(cnt.data(), ts.count, n_tiles * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(stp.data(), steps, stp.size() * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        double u = 0, c = 0;
        for (size_t i = 0; i < n_tiles; ++i) u += cnt[i];
        for (int64_t i = 0; i < n_q; ++i) c += stp[(size_t) i * step_count + step_width];
        std::fprintf(stderr, "qsa_tile: %lld queries, %.0f cells per query, %.0f per 8-query union (x%.2f)\n", (long long) n_q,
                     c / (double) n_q, u / (double) n_tiles, (u / (double) n_tiles) / (c / (double) n_q));
        ++said;
    }
    return 1;
}

}  // namespace strata::kernels
