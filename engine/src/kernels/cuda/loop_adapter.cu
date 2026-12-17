// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 8;
constexpr float kRmsEps = 1e-6f;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err,
                          std::map<std::string, std::string>* meta = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (meta != nullptr && val.type == JsonVal::kObj)
                for (const auto& [mk, mv] : val.obj)
                    if (mv.type == JsonVal::kStr) (*meta)[mk] = mv.str;
            continue;
        }
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "loop_adapter: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "loop_adapter: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] (already tanh-folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [mixer_rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, mixer_rank]
    std::vector<float*> g_eff;   // per extra pass [hc_dim]
    std::vector<float*> dk_eff;  // per extra pass [hc_dim]
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;     // [kChunkTok, kMaxRank]
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok, kMaxRank] (dedicated for shared-expert stream!)
    float* d_f16_tmp = nullptr;      // [kChunkTok, max_f16_in_dim] (cuBLAS FP16->FP32 staging for prefill)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;       // [kChunkTok, hc]
    float* d_zero = nullptr;         // [hc_dim] zeros (the dual-coda mixer has no delta_kappa term)

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        d_zero = nullptr;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ---- plain PEFT LoRA (--lora NAME=PATH, loop_adapter.hpp) ----
struct PlainSlot {
    size_t a = 0, b = 0;   // float offsets of A [rank, in] and B_eff [out, rank] in the arena
    int in = 0, out = 0;   // 0: no adapter has this (layer, target)
};

struct PlainAdapter {
    std::string name, file, config;
    long long stamp = -1, size = -1;   // the file's write time and size when it was read
    uint64_t key = 0;
    float* image = nullptr;            // pinned host copy of the arena holding this adapter's pairs
};

struct PlainState {
    bool ready = false;
    int device = -1;
    int rank = 0;                      // the arena's: the largest adapter rank
    size_t floats = 0;
    float* arena = nullptr;
    cudaStream_t copy = nullptr;
    std::vector<PlainSlot> slots;      // [n_layers * kCount]
    std::vector<LoopLoraPair> pairs;   // the arena's pairs, same index
    std::vector<PlainAdapter> adapters;
    int active = -1;                   // the adapter in the arena, -1: none (all zero)
    uint64_t active_key = 0;
    int64_t n_layers = 0, qsa_interval = 4, k_heads = 1, v_heads = 1, value_dim = 0, conv_channels = 0;
    int64_t want_in[(int) LoopTarget::kCount] = {}, want_out[(int) LoopTarget::kCount] = {};
};

PlainState g_plain;

const LoopLoraPair* plain_pair(int64_t layer, LoopTarget target) {
    if (!g_plain.ready || layer < 0 || layer >= g_plain.n_layers || current_dev() != g_plain.device) return nullptr;
    const LoopLoraPair& p = g_plain.pairs[(size_t) layer * (size_t) LoopTarget::kCount + (size_t) target];
    return p.valid() ? &p : nullptr;
}

// ================================ CUDA KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// Per-token ratio-preserving LoopCD-Hidden (CUDA-graph safe: reads live omega_per_tok[t] from device memory).
// Tokens with omega == 0.0f exit immediately with R_out bit-identical to m_cur.
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_per_tok_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                              float* __restrict__ R_out, const float* __restrict__ omega_per_tok,
                                              int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    float* yr = R_out + base;
    if (omega == 0.0f) {
        if (yr != cr) {
            for (int i = tid; i < n_embd; i += blockDim.x) yr[i] = cr[i];
        }
        return;
    }
    const float* rr = m_ref + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// strata_dual_coda_loop_v1 mixer, step 1: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * w1[j]
// (one RMS over the whole hc_dim vector, w1 = 1 + mix_norm).  Launch: grid(n_tok), block(256)
__global__ void dual_mix_norm_kernel(const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ w1, float* __restrict__ dn, int hc_dim, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t) t * (size_t) hc_dim;
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        const float d = m[base + k] - x[base + k];
        sum += d * d;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / (float) hc_dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int k = tid; k < hc_dim; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

__global__ void silu_inplace_kernel(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = v[i];
    v[i] = a / (1.0f + expf(-a));
}

// tmp[t, :] *= cd where flag[t] > 0.5 (the coda LoRA's after-</think> attenuation; the LoRA is linear in tmp)
__global__ void scale_rows_flag_kernel(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag,
                                       float cd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * rank) return;
    if (flag[idx / rank] > 0.5f) tmp[idx] *= cd;
}

std::string g_coda_sel = "universal";

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot,
                        LoopLoraPair& dst, std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    dst.a = st.upload_f32(ta.data, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

// Fixed scratch buffers + cuBLAS handle (shared by both adapter formats).
bool finish_store(LoopAdapterStore& st, LoopAdapter& cfg, int total_hooks, int max_in_dim, std::string& err) {
    st.max_f16_in_dim = max_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }
    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

// strata_dual_coda_loop_v1 (03_train_dual_coda_loop.py): mixers.{il}.{norm,mix_a,mix_b,gate}, core_lora.pass_{1,2}.{il}.
// {attn,mlp}_{a,b}, coda_lora.{sel}.{il}.{attn,mlp}_{a,b}, meta.cd_omega. Every LoRA delta is scaled by 0.25.
bool upload_dual_parts(LoopAdapterStore& st, const std::map<std::string, HostTensor>& T, LoopAdapter& cfg,
                       int& total_hooks, int& max_in_dim, std::string& err) {
    constexpr float kLoraScale = 0.25f;
    const int hc_dim = (int) cfg.hc_dim;
    const int core_len = cfg.core_end - cfg.core_start;
    const int extra_p = cfg.num_passes - 1;
    if (extra_p > 2) { err = "loop_adapter: the dual-coda file holds core_lora.pass_1 and pass_2 only (--loop-passes <= 3)"; return false; }
    auto get = [&](const std::string& n) -> const HostTensor* {
        auto it = T.find(n);
        if (it == T.end()) { err = "loop_adapter: missing tensor '" + n + "'"; return nullptr; }
        return &it->second;
    };
    {
        std::vector<float> zeros((size_t) hc_dim, 0.0f);
        st.d_zero = st.upload_f32(zeros, err);
        if (!st.d_zero) return false;
    }
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(cfg.core_start + i) + ".";
        const HostTensor *nw = get(p + "norm.weight"), *ma = get(p + "mix_a.weight"), *mb = get(p + "mix_b.weight"),
                         *gt = get(p + "gate.weight");
        if (!nw || !ma || !mb || !gt) return false;
        if ((int) nw->data.size() != hc_dim || ma->shape.size() != 2 || ma->shape[1] != hc_dim || mb->shape.size() != 2 ||
            mb->shape[0] != hc_dim || mb->shape[1] != ma->shape[0] || (int) gt->data.size() != hc_dim) {
            err = "loop_adapter: dual-coda mixer shape mismatch at layer " + std::to_string(cfg.core_start + i);
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        std::vector<float> w1(nw->data), gs(gt->data);
        for (float& v : w1) v += 1.0f;                       // rms_norm_f32(delta, 1 + mix_norm)
        for (float& v : gs) v = 1.0f / (1.0f + std::exp(-v));  // g = sigmoid(mix_gate)
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(w1, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        float* g = st.upload_f32(gs, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b || !g) return false;
        mx.g_eff.assign((size_t) extra_p, g);
        mx.dk_eff.assign((size_t) extra_p, st.d_zero);
    }
    auto pair = [&](const std::string& an, const std::string& bn, LoopLoraPair& dst) -> bool {
        const HostTensor *ta = get(an), *tb = get(bn);
        if (!ta || !tb) return false;
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != tb->shape[1] || ta->shape[0] > kMaxRank) {
            err = "loop_adapter: invalid LoRA shapes for " + an;
            return false;
        }
        std::vector<float> b_eff(tb->data);
        for (float& v : b_eff) v *= kLoraScale;
        dst.a = st.upload_f32(ta->data, err);
        dst.b_eff = st.upload_f32(b_eff, err);
        if (!dst.a || !dst.b_eff) return false;
        dst.rank = (int) ta->shape[0];
        dst.in_dim = (int) ta->shape[1];
        dst.out_dim = (int) tb->shape[0];
        ++total_hooks;
        max_in_dim = std::max(max_in_dim, dst.in_dim);
        return true;
    };
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const char* kinds[2] = {"attn", "mlp"};
    const LoopTarget tg[2] = {LoopTarget::kAttn, LoopTarget::kMlp};
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    for (int p = 0; p < extra_p; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "core_lora.pass_" + std::to_string(p + 1) + "." + std::to_string(cfg.core_start + i) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight",
                          st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]]))
                    return false;
            }
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j)
        for (int k = 0; k < 2; ++k) {
            const std::string b = "coda_lora." + cfg.coda_sel + "." + std::to_string(cfg.core_end + j) + "." + kinds[k];
            if (!pair(b + "_a.weight", b + "_b.weight", st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]])) return false;
        }
    const HostTensor* cd = get("meta.cd_omega");
    if (!cd) return false;
    cfg.coda_cd = cd->data;
    for (float& v : cfg.coda_cd) v = std::min(1.0f, std::max(0.0f, v));   // .clamp(0, 1)
    if ((int) cfg.coda_cd.size() < cfg.coda_lora_layers) { err = "loop_adapter: meta.cd_omega is shorter than the coda"; return false; }
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;
    if (cfg.dual_coda) {
        int total_hooks = 0, max_in_dim = (int) cfg.n_embd;
        if (!upload_dual_parts(st, tensors, cfg, total_hooks, max_in_dim, err)) { st.reset(); return false; }
        return finish_store(st, cfg, total_hooks, max_in_dim, err);
    }

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, p_idx,
                                        rem_idx, per_pass_cond, max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, -1, -1, false,
                                    max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    return finish_store(st, cfg, total_hooks, max_in_dim, err);
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return pass == 0 ? plain_pair(layer, target) : nullptr;   // --lora: pass 0 is the only pass
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    g_plain.ready = false;
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err, bool cd_thinking,
                       int32_t think_start_id, int32_t think_end_id) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(cd_omega)) {
        err = "loop_adapter: --loop-cd-omega must be finite";
        return false;
    }
    if (cd_thinking && (think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id)) {
        err = "loop_adapter: --loop-cd-think-ids requires two distinct non-negative token IDs";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.cd_thinking = cd_thinking;
    cfg.think_start_id = think_start_id;
    cfg.think_end_id = think_end_id;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                auto get_int = [&](const char* k, int& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
                };
                auto get_flt = [&](const char* k, float& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
                };
                auto get_bool = [&](const char* k, bool& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
                };
                auto get_str = [&](const char* k, std::string& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
                };
                get_int("core_start", cfg.core_start);
                get_int("core_end", cfg.core_end);
                get_int("coda_lora_layers", cfg.coda_lora_layers);
                get_int("t_max", cfg.t_max);
                get_flt("lora_alpha", cfg.lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", cfg.mode);
            }
        }
    }

    std::map<std::string, HostTensor> tensors;
    std::map<std::string, std::string> meta;
    if (!load_safetensors_cpu(safetensors_path, tensors, err, &meta)) return false;

    // The owner's Qwen4-35B-A3B-Loop.safetensors: metadata format = strata_dual_coda_loop_v1.
    if (meta.count("format") != 0 && meta["format"] == "strata_dual_coda_loop_v1") {
        auto range = [&](const char* key, int& lo, int& hi_excl) {
            const auto it = meta.find(key);   // "12..27" (inclusive)
            int a = 0, b = 0;
            if (it == meta.end() || std::sscanf(it->second.c_str(), "%d..%d", &a, &b) != 2) return false;
            lo = a;
            hi_excl = b + 1;
            return true;
        };
        int cs = 0, ce = 0, ds = 0, de = 0;
        if (!range("core_layers", cs, ce) || !range("coda_layers", ds, de) || ds != ce) {
            err = "loop_adapter: dual-coda metadata core_layers / coda_layers missing or not adjacent";
            return false;
        }
        if (g_coda_sel != "universal" && g_coda_sel != "compact") {
            err = "loop_adapter: coda selection must be 'universal' or 'compact' (got '" + g_coda_sel + "')";
            return false;
        }
        if (num_passes > 3) {
            err = "loop_adapter: the dual-coda file supports --loop-passes 2 or 3";
            return false;
        }
        cfg.dual_coda = true;
        cfg.core_start = cs;
        cfg.core_end = ce;
        cfg.coda_lora_layers = de - ds;
        cfg.coda_sel = g_coda_sel;
        cfg.mode = "dual_coda";
        cfg.t_max = 3;
        // LoopCD-Hidden is not part of this format; the per-token flag is "seen </think>" (sticky), see loop_adapter.hpp.
        // (cd_omega stays non-zero so the callers' "LoopCD on" test uploads the per-token flag vector; the cd-hidden kernels are no-ops here)
        cfg.cd_omega = 1.0f;
        cfg.cd_thinking = true;
        cfg.think_start_id = kLoopStickyClose;
        cfg.think_end_id = 248069;
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace" && !cfg.dual_coda) {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }

    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[320];
    if (cfg.cd_thinking) {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f cd_thinking=1(%d,%d)",
                      cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                      cfg.mode.c_str(), cfg.cd_omega, (int) cfg.think_start_id, (int) cfg.think_end_id);
    } else {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f", cfg.num_passes,
                      cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks, cfg.mode.c_str(),
                      cfg.cd_omega);
    }
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;   // (dual_coda, coda_sel, core range and cd table travel in the copy)
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) + rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (la.dual_coda) {   // the trainer restarts every extra pass from the core's entry state (R_entries[12])
        if (R_out != anchor)
            cudaMemcpyAsync(R_out, anchor, (size_t) n_tok * (size_t) la.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        return;
    }
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
        if (use_blas) {
            // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                        st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim, 2 * hc_dim,
                        st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
            // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank, st.d_lora_tmp,
                        rank, &zero, st.d_ws_na, hc_dim);
            workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& mx = st.mixers[(size_t) core_step];
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.mixer_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    if (la.dual_coda) {
        // R_out = x + sigmoid(gate) * mix_b(silu(mix_a(rms(m_prev - x) * (1 + norm))))   (trainer: apply_mixer)
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
            const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
            float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
            dual_mix_norm_kernel<<<(unsigned) nt, 256, 0, cs>>>(x_ptr, mp_ptr, mx.norm_w, st.d_ws_ns, hc_dim, kRmsEps);
            if (use_blas) {
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                            hc_dim, &zero, st.d_lora_tmp, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp,
                            rank, &zero, st.d_ws_na, hc_dim);
                mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            } else {
                lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
                mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                    hc_dim, rank);
            }
        }
        return;
    }

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                        hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp, rank,
                        &zero, st.d_ws_na, hc_dim);
            mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank);
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    // Note: shared_expert in verify decode runs on a side stream (n_tok <= 8); prefill is single-stream.
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr && st.d_f16_tmp != nullptr &&
                           lp->in_dim <= st.max_f16_in_dim);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, st.d_f16_tmp,
                                                                                     lp->in_dim, nt);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                        st.d_f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_adapter_set_coda(const std::string& sel) { g_coda_sel = sel; }

void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    const bool coda = layer >= g_pub.core_end;
    float cd = 1.0f;
    if (coda && flag != nullptr) {
        const size_t j = (size_t) (layer - g_pub.core_end);
        if (j < g_pub.coda_cd.size()) cd = g_pub.coda_cd[j];
    }
    const bool gate = coda && flag != nullptr && cd != 1.0f;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas)
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
        else
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
        if (gate)
            scale_rows_flag_kernel<<<(unsigned) ((nt * lp->rank + 255) / 256), 256, 0, cs>>>(tmp, lp->rank, nt,
                                                                                             flag + t0, cd);
        if (use_blas)
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        else
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega_per_tok == nullptr || n_tok <= 0) return;   // (dual-coda: the flag gates the coda LoRA instead)
    loop_cd_hidden_per_tok_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0,
                                    static_cast<cudaStream_t>(stream)>>>(m_cur, m_ref, R_out, omega_per_tok,
                                                                         (int) la.n_embd, (int) la.hc);
}


// ================================ PLAIN LORA (--lora NAME=PATH) ================================
namespace {

// one LoRA pair as read from a PEFT file, in the engine's row order, B scaled by alpha / r
struct PlainHostPair {
    int rank = 0, in = 0, out = 0;
    std::vector<float> a;   // [rank, in]
    std::vector<float> b;   // [out, rank]
};

// The GGUF's GDN value heads are tiled (head j reads key head j % HK), the HF checkpoint's grouped (j / (HV / HK)):
// the HF value head behind the engine's head j.
int64_t hf_v_head(int64_t j, int64_t hk, int64_t hv) { return (j % hk) * (hv / hk) + j / hk; }

bool plain_target(const std::string& module, LoopTarget& t) {
    // ponytail: the router and the shared expert have hooks too, but nothing checks them against the trainer yet
    static const LoopTarget supported[] = {LoopTarget::kGdnQkv, LoopTarget::kGdnZ, LoopTarget::kGdnOut, LoopTarget::kQsaQ,
                                           LoopTarget::kQsaK, LoopTarget::kQsaV, LoopTarget::kQsaO};
    for (LoopTarget s : supported)
        if (module == target_suffix(s)) { t = s; return true; }
    return false;
}

bool plain_stat(const std::string& file, long long& stamp, long long& size, std::string& err) {
    std::error_code ec;
    const auto wt = std::filesystem::last_write_time(file, ec);
    if (!ec) size = (long long) std::filesystem::file_size(file, ec);
    if (ec) { err = "lora: cannot read " + file + ": " + ec.message(); return false; }
    stamp = (long long) wt.time_since_epoch().count();
    return true;
}

uint64_t plain_key(const PlainAdapter& ad) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        const unsigned char* c = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ull; }
    };
    mix(ad.name.data(), ad.name.size());
    mix(&ad.stamp, sizeof ad.stamp);
    mix(&ad.size, sizeof ad.size);
    return h < 2 ? h + 2 : h;
}

// one PEFT adapter: pairs keyed by layer * kCount + target
bool plain_read(const PlainState& ps, const PlainAdapter& ad, std::map<size_t, PlainHostPair>& out, std::string& err) {
    const std::string who = "lora " + ad.name + ": ";
    std::ifstream cf(ad.config);
    if (!cf) { err = who + "cannot open " + ad.config; return false; }
    const std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    JsonVal cfg;
    if (!parse_json(text, cfg) || cfg.type != JsonVal::kObj) { err = who + ad.config + " is not a JSON object"; return false; }
    auto num = [&](const char* k) {
        const auto it = cfg.obj.find(k);
        return it != cfg.obj.end() && it->second.type == JsonVal::kNum ? it->second.num : 0.0;
    };
    auto flag = [&](const char* k) {
        const auto it = cfg.obj.find(k);
        return it != cfg.obj.end() && it->second.type == JsonVal::kBool && it->second.b;
    };
    auto filled = [&](const char* k) {
        const auto it = cfg.obj.find(k);
        return it != cfg.obj.end() && it->second.type == JsonVal::kObj && !it->second.obj.empty();
    };
    const double r = num("r"), alpha = num("lora_alpha");
    if (r <= 0.0 || alpha == 0.0) { err = who + ad.config + " has no r / lora_alpha"; return false; }
    if (flag("use_dora") || filled("rank_pattern") || filled("alpha_pattern")) {
        err = who + "DoRA, rank_pattern and alpha_pattern are not supported";
        return false;
    }
    const float scale = (float) (flag("use_rslora") ? alpha / std::sqrt(r) : alpha / r);
    std::map<std::string, HostTensor> T;
    if (!load_safetensors_cpu(ad.file, T, err)) return false;
    const std::string sa = ".lora_A.weight", sb = ".lora_B.weight";
    std::map<size_t, const HostTensor*> ta, tb;
    for (const auto& kv : T) {
        const std::string& n = kv.first;
        const size_t at = n.find(".layers.");
        const bool is_a = n.size() > sa.size() && n.compare(n.size() - sa.size(), sa.size(), sa) == 0;
        const bool is_b = n.size() > sb.size() && n.compare(n.size() - sb.size(), sb.size(), sb) == 0;
        if (at == std::string::npos || (!is_a && !is_b)) { err = who + "unsupported tensor " + n; return false; }
        const char* p = n.c_str() + at + 8;
        char* e = nullptr;
        const long layer = std::strtol(p, &e, 10);
        if (e == p || *e != '.') { err = who + "unsupported tensor " + n; return false; }
        const size_t m0 = (size_t) (e + 1 - n.c_str());
        const size_t m1 = n.size() - sa.size();
        const std::string module = m1 > m0 ? n.substr(m0, m1 - m0) : std::string();
        LoopTarget t = LoopTarget::kCount;
        if (!plain_target(module, t)) {
            err = who + "target " + module + " is not supported (in_proj_qkv, in_proj_z, out_proj, q_proj, k_proj, v_proj, o_proj are)";
            return false;
        }
        const bool qsa_layer = layer % ps.qsa_interval == ps.qsa_interval - 1;
        const bool qsa_target = (int) t >= (int) LoopTarget::kQsaQ && (int) t <= (int) LoopTarget::kQsaO;
        if (layer < 0 || layer >= ps.n_layers || qsa_layer != qsa_target) { err = who + n + " names no such layer"; return false; }
        const size_t idx = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t;
        if (is_a) ta[idx] = &kv.second;
        else tb[idx] = &kv.second;
    }
    if (ta.empty() || ta.size() != tb.size()) { err = who + "no LoRA pairs, or an A without its B"; return false; }
    const int64_t hk = ps.k_heads, hv = ps.v_heads, dv = ps.value_dim / ps.v_heads, qk = ps.conv_channels - ps.value_dim;
    for (const auto& kv : ta) {
        const auto itb = tb.find(kv.first);
        if (itb == tb.end()) { err = who + "an A without its B"; return false; }
        const HostTensor& A = *kv.second;
        const HostTensor& B = *itb->second;
        const int t = (int) (kv.first % (size_t) LoopTarget::kCount);
        if (A.shape.size() != 2 || B.shape.size() != 2 || A.shape[0] != B.shape[1] || A.shape[0] < 1 ||
            A.shape[0] > kMaxRank || A.shape[1] != ps.want_in[t] || B.shape[0] != ps.want_out[t]) {
            err = who + "pair " + std::to_string(kv.first / (size_t) LoopTarget::kCount) + "." +
                  target_suffix((LoopTarget) t) + " has the wrong shape for this model";
            return false;
        }
        PlainHostPair& hp = out[kv.first];
        hp.rank = (int) A.shape[0];
        hp.in = (int) A.shape[1];
        hp.out = (int) B.shape[0];
        hp.a.resize((size_t) hp.rank * (size_t) hp.in);
        hp.b.resize((size_t) hp.out * (size_t) hp.rank);
        for (int r = 0; r < hp.rank; ++r)
            for (int c = 0; c < hp.in; ++c) {
                const int64_t src = t == (int) LoopTarget::kGdnOut ? hf_v_head(c / dv, hk, hv) * dv + c % dv : c;
                hp.a[(size_t) r * hp.in + c] = A.data[(size_t) r * hp.in + (size_t) src];
            }
        for (int o = 0; o < hp.out; ++o) {
            int64_t src = o;
            if (t == (int) LoopTarget::kGdnQkv && o >= qk) src = qk + hf_v_head((o - qk) / dv, hk, hv) * dv + (o - qk) % dv;
            if (t == (int) LoopTarget::kGdnZ) src = hf_v_head(o / dv, hk, hv) * dv + o % dv;
            for (int r = 0; r < hp.rank; ++r)
                hp.b[(size_t) o * hp.rank + r] = B.data[(size_t) src * hp.rank + (size_t) r] * scale;
        }
    }
    return true;
}

// `pairs` into `image` in the arena's layout, zero everywhere else.  Checked first: a refusal leaves the image as it was.
bool plain_pack(const PlainState& ps, const std::map<size_t, PlainHostPair>& pairs, float* image, std::string& err) {
    for (const auto& kv : pairs) {
        const PlainSlot& s = ps.slots[kv.first];
        if (s.in == 0 || kv.second.rank > ps.rank) {
            err = "lora: the file now has a target or a rank the engine was not started with (restart it to load them)";
            return false;
        }
    }
    std::memset(image, 0, ps.floats * sizeof(float));
    for (const auto& kv : pairs) {
        const PlainHostPair& hp = kv.second;
        const PlainSlot& s = ps.slots[kv.first];
        std::memcpy(image + s.a, hp.a.data(), hp.a.size() * sizeof(float));   // rows past the adapter's rank stay zero
        for (int o = 0; o < hp.out; ++o)
            std::memcpy(image + s.b + (size_t) o * ps.rank, hp.b.data() + (size_t) o * hp.rank, (size_t) hp.rank * sizeof(float));
    }
    return true;
}

int plain_find(const std::string& name) {
    for (size_t i = 0; i < g_plain.adapters.size(); ++i)
        if (g_plain.adapters[i].name == name) return (int) i;
    return -1;
}

}  // namespace

bool lora_load_all(const std::vector<std::string>& specs, const LoraGeometry& g, std::string& summary, std::string& err) {
    PlainState& ps = g_plain;
    if (ps.ready) { err = "lora: already loaded"; return false; }
    if (g.k_heads <= 0 || g.v_heads % g.k_heads != 0 || g.value_dim % g.v_heads != 0) { err = "lora: unexpected GDN head counts"; return false; }
    ps.n_layers = g.n_layers;
    ps.qsa_interval = g.qsa_interval;
    ps.k_heads = g.k_heads;
    ps.v_heads = g.v_heads;
    ps.value_dim = g.value_dim;
    ps.conv_channels = g.conv_channels;
    const int64_t q_out = 2 * g.n_head * g.head_dim, kv_out = g.n_head_kv * g.head_dim, attn = g.n_head * g.head_dim;
    const struct { LoopTarget t; int64_t in, out; } dims[] = {
        {LoopTarget::kGdnQkv, g.n_embd, g.conv_channels}, {LoopTarget::kGdnZ, g.n_embd, g.value_dim},
        {LoopTarget::kGdnOut, g.value_dim, g.n_embd},     {LoopTarget::kQsaQ, g.n_embd, q_out},
        {LoopTarget::kQsaK, g.n_embd, kv_out},            {LoopTarget::kQsaV, g.n_embd, kv_out},
        {LoopTarget::kQsaO, attn, g.n_embd}};
    for (const auto& d : dims) {
        ps.want_in[(int) d.t] = d.in;
        ps.want_out[(int) d.t] = d.out;
    }
    std::vector<std::map<size_t, PlainHostPair>> read(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        const size_t eq = specs[i].find('=');
        PlainAdapter ad;
        ad.name = eq == std::string::npos ? std::string() : specs[i].substr(0, eq);
        const std::string path = eq == std::string::npos ? std::string() : specs[i].substr(eq + 1);
        bool name_ok = !ad.name.empty() && ad.name.size() <= 64;
        for (char c : ad.name)
            if (!(std::isalnum((unsigned char) c) || c == '.' || c == '_' || c == '-')) name_ok = false;
        if (!name_ok || path.empty() || plain_find(ad.name) >= 0) {
            err = "lora: --lora NAME=PATH, NAME unique and made of A-Z a-z 0-9 . _ - (got '" + specs[i] + "')";
            return false;
        }
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            ad.file = (std::filesystem::path(path) / "adapter_model.safetensors").string();
            ad.config = (std::filesystem::path(path) / "adapter_config.json").string();
        } else {
            ad.file = path;
            ad.config = (std::filesystem::path(path).parent_path() / "adapter_config.json").string();
        }
        if (!plain_stat(ad.file, ad.stamp, ad.size, err) || !plain_read(ps, ad, read[i], err)) return false;
        ad.key = plain_key(ad);
        ps.adapters.push_back(ad);
    }
    // the arena: the union of the adapters' pairs at the largest rank
    ps.slots.assign((size_t) g.n_layers * (size_t) LoopTarget::kCount, PlainSlot{});
    for (const auto& one : read)
        for (const auto& kv : one) {
            ps.slots[kv.first].in = kv.second.in;
            ps.slots[kv.first].out = kv.second.out;
            ps.rank = std::max(ps.rank, kv.second.rank);
        }
    int hooks = 0, max_in = 0;
    for (PlainSlot& s : ps.slots) {
        if (s.in == 0) continue;
        s.a = ps.floats;
        ps.floats += (size_t) ps.rank * (size_t) s.in;
        s.b = ps.floats;
        ps.floats += (size_t) s.out * (size_t) ps.rank;
        max_in = std::max(max_in, s.in);
        ++hooks;
    }
    if (cudaGetDevice(&ps.device) != cudaSuccess) { err = "lora: no CUDA device"; return false; }
    LoopAdapterStore& st = g_stores[current_dev()];
    st.device = ps.device;
    ps.arena = static_cast<float*>(st.alloc_dev(ps.floats * sizeof(float), err));
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in * sizeof(float), err));
    if (!ps.arena || !st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp) return false;
    st.max_f16_in_dim = max_in;
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) st.blas = nullptr;   // the custom kernels then
    if (cudaMemset(ps.arena, 0, ps.floats * sizeof(float)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ps.copy, cudaStreamNonBlocking) != cudaSuccess) {
        err = "lora: the arena could not be set up";
        return false;
    }
    st.ready = true;
    ps.pairs.assign(ps.slots.size(), LoopLoraPair{});
    for (size_t i = 0; i < ps.slots.size(); ++i) {
        const PlainSlot& s = ps.slots[i];
        if (s.in == 0) continue;
        ps.pairs[i].a = ps.arena + s.a;
        ps.pairs[i].b_eff = ps.arena + s.b;
        ps.pairs[i].in_dim = s.in;
        ps.pairs[i].out_dim = s.out;
        ps.pairs[i].rank = ps.rank;
    }
    for (size_t i = 0; i < ps.adapters.size(); ++i) {
        void* p = nullptr;
        if (cudaMallocHost(&p, ps.floats * sizeof(float)) != cudaSuccess) { err = "lora: no pinned memory for the adapters"; return false; }
        ps.adapters[i].image = static_cast<float*>(p);
        if (!plain_pack(ps, read[i], ps.adapters[i].image, err)) return false;
    }
    ps.ready = true;
    summary = std::to_string(ps.adapters.size()) + " (" + lora_names() + "), rank " + std::to_string(ps.rank) + ", " +
              std::to_string(hooks) + " hooks, " + std::to_string((ps.floats * sizeof(float)) >> 20) + " MiB each";
    return true;
}

bool lora_loaded() { return g_plain.ready; }

bool lora_has(const std::string& name) { return g_plain.ready && plain_find(name) >= 0; }

std::string lora_names() {
    std::string s;
    for (const PlainAdapter& ad : g_plain.adapters) s += (s.empty() ? "" : ",") + ad.name;
    return s;
}

bool lora_refresh(const std::string& name, std::string& err) {
    const int i = plain_find(name);
    if (!g_plain.ready || i < 0) { err = "lora: no adapter '" + name + "'"; return false; }
    PlainAdapter& ad = g_plain.adapters[(size_t) i];
    PlainAdapter now = ad;
    if (!plain_stat(now.file, now.stamp, now.size, err)) return false;
    if (now.stamp == ad.stamp && now.size == ad.size) return true;
    std::map<size_t, PlainHostPair> pairs;
    if (!plain_read(g_plain, now, pairs, err) || !plain_pack(g_plain, pairs, ad.image, err)) return false;
    ad.stamp = now.stamp;
    ad.size = now.size;
    ad.key = plain_key(ad);
    std::fprintf(stderr, "strata: lora %s re-read from %s\n", ad.name.c_str(), ad.file.c_str());
    return true;
}

uint64_t lora_cache_key(const std::string& name) {
    const int i = name.empty() ? -1 : plain_find(name);
    return i < 0 ? 0 : g_plain.adapters[(size_t) i].key;
}

bool lora_select(const std::string& name, std::string& err) {
    PlainState& ps = g_plain;
    if (!ps.ready) {
        if (name.empty()) return true;
        err = "lora: no adapters loaded";
        return false;
    }
    const int want = name.empty() ? -1 : plain_find(name);
    if (!name.empty() && want < 0) { err = "lora: no adapter '" + name + "'"; return false; }
    const uint64_t key = want < 0 ? 0 : ps.adapters[(size_t) want].key;
    if (want == ps.active && key == ps.active_key) return true;
    int prev = -1;
    cudaGetDevice(&prev);
    cudaSetDevice(ps.device);
    const size_t bytes = ps.floats * sizeof(float);
    cudaError_t e = want < 0 ? cudaMemsetAsync(ps.arena, 0, bytes, ps.copy)
                             : cudaMemcpyAsync(ps.arena, ps.adapters[(size_t) want].image, bytes, cudaMemcpyHostToDevice, ps.copy);
    if (e == cudaSuccess) e = cudaStreamSynchronize(ps.copy);
    if (prev >= 0) cudaSetDevice(prev);
    if (e != cudaSuccess) { err = std::string("lora: the adapter copy failed: ") + cudaGetErrorString(e); return false; }
    ps.active = want;
    ps.active_key = key;
    return true;
}

}  // namespace strata::kernels
