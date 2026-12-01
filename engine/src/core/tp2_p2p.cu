#include "strata/core/tp2_p2p.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace strata::core {

namespace {

constexpr int kMaxDenseIn = 8192;
constexpr int kMaxDenseOutHalf = 8192;
constexpr int kGdnS = 128;

// Global sharded GDN weight store (allocated before expert_cache auto, freed on shutdown).
struct GdnTp2WeightStore {
    bool ready = false;
    int dev0 = 0;
    int dev1 = -1;
    void* arena0 = nullptr;
    void* arena1 = nullptr;
    std::vector<GdnTp2ShardWeights> w0;
    std::vector<GdnTp2ShardWeights> w1;
};

GdnTp2WeightStore& gdn_store() {
    static GdnTp2WeightStore s;
    return s;
}

struct SharedTp2WeightStore {
    bool ready = false;
    int dev0 = 0;
    int dev1 = -1;
    void* arena1 = nullptr;
    std::vector<SharedTp2Weights> w1;
};

SharedTp2WeightStore& shared_store() {
    static SharedTp2WeightStore s;
    return s;
}

struct QsaTp2WeightStore {
    bool ready = false;
    int dev0 = 0;
    int dev1 = -1;
    void* arena1 = nullptr;
    std::vector<QsaTp2Weights> w1;
};

struct HcTp2WeightStore {
    bool ready = false;
    int dev0 = 0;
    int dev1 = -1;
    void* arena1 = nullptr;
    std::vector<HcTp2Weights> w1;
};

HcTp2WeightStore& hc_store() {
    static HcTp2WeightStore s;
    return s;
}

QsaTp2WeightStore& qsa_store() {
    static QsaTp2WeightStore s;
    return s;
}

static bool is_qsa(const ModelGeometry& g, int64_t l) {
    return g.qsa_interval > 0 && (l % g.qsa_interval) == (g.qsa_interval - 1);
}

static uint64_t align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

// 1-block P2P byte push (uint4 vectorized) + system fence + signal remote flag.
template <bool IncSeq>
__global__ void tp2_push_bytes_signal_kernel(const uint8_t* __restrict__ src,
                                             uint8_t* __restrict__ dst_remote,
                                             size_t nbytes,
                                             uint32_t* __restrict__ local_seq,
                                             volatile uint32_t* __restrict__ remote_flag) {
    const size_t n16 = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst_remote);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        d4[i] = s4[i];
    }
    const size_t rem_off = n16 << 4;
    for (size_t i = rem_off + threadIdx.x; i < nbytes; i += blockDim.x) {
        dst_remote[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t s = *local_seq;
        if constexpr (IncSeq) {
            s += 1u;
            *local_seq = s;
        }
        *remote_flag = s;
    }
}

// 1-block P2P push of BOTH xm (F32) and xq (Q8_1) to GPU1 + single flag signal.
__global__ void tp2_push_xm_xq_signal_kernel(const uint8_t* __restrict__ src_xm,
                                             uint8_t* __restrict__ dst_xm,
                                             size_t xm_bytes,
                                             const uint8_t* __restrict__ src_xq,
                                             uint8_t* __restrict__ dst_xq,
                                             size_t xq_bytes,
                                             uint32_t* __restrict__ local_seq,
                                             volatile uint32_t* __restrict__ remote_flag) {
    {
        const size_t n16 = xm_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src_xm);
        uint4* d4 = reinterpret_cast<uint4*>(dst_xm);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d4[i] = s4[i];
        const size_t rem = n16 << 4;
        for (size_t i = rem + threadIdx.x; i < xm_bytes; i += blockDim.x) dst_xm[i] = src_xm[i];
    }
    {
        const size_t n16 = xq_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src_xq);
        uint4* d4 = reinterpret_cast<uint4*>(dst_xq);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d4[i] = s4[i];
        const size_t rem = n16 << 4;
        for (size_t i = rem + threadIdx.x; i < xq_bytes; i += blockDim.x) dst_xq[i] = src_xq[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t s = *local_seq + 1u;
        *local_seq = s;
        *remote_flag = s;
    }
}

__global__ void tp2_signal_only_kernel(const uint32_t* __restrict__ local_seq,
                                       volatile uint32_t* __restrict__ remote_flag) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *remote_flag = *local_seq;
    }
}

template <bool SelfInc>
__global__ void tp2_wait_flag_kernel(uint32_t* __restrict__ my_seq,
                                     volatile uint32_t* __restrict__ my_flag) {
    if (threadIdx.x != 0) return;
    uint32_t want = *my_seq;
    if constexpr (SelfInc) {
        want += 1u;
        *my_seq = want;
    }
#if defined(__HIP_PLATFORM_AMD__)
    const long long t0 = wall_clock64();
    const long long limit = 500000000LL;
    while (*my_flag < want) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > limit) break;
    }
#else
    while (*my_flag < want) {}
#endif
    __threadfence_system();
}

// Fused wait + uncached->cached copy on GPU1 (1 block, 256 threads).
// Eliminates L1/L2 bypass DRAM storms when hundreds of GEMV workgroups read d1_xq_ / d1_gdn_xm_ / d1_sh_xm_.
__global__ void tp2_wait_copy1_cached_kernel(uint32_t* __restrict__ my_seq,
                                             volatile uint32_t* __restrict__ my_flag,
                                             const uint8_t* __restrict__ src,
                                             uint8_t* __restrict__ dst,
                                             size_t bytes) {
    if (threadIdx.x == 0) {
        const uint32_t want = *my_seq + 1u;
        *my_seq = want;
#if defined(__HIP_PLATFORM_AMD__)
        const long long t0 = wall_clock64();
        const long long limit = 500000000LL;
        while (*my_flag < want) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > limit) break;
        }
#else
        while (*my_flag < want) {}
#endif
        __threadfence_system();
    }
    __syncthreads();
    const size_t n16 = bytes >> 4;
    const uint4* __restrict__ s16 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d16 = reinterpret_cast<uint4*>(dst);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) d16[i] = s16[i];
    const size_t off = n16 << 4;
    for (size_t i = off + threadIdx.x * 4; i + 4 <= bytes; i += blockDim.x * 4) {
        *reinterpret_cast<uint32_t*>(dst + i) = *reinterpret_cast<const uint32_t*>(src + i);
    }
}

__global__ void tp2_wait_copy2_cached_kernel(uint32_t* __restrict__ my_seq,
                                             volatile uint32_t* __restrict__ my_flag,
                                             const uint8_t* __restrict__ src0,
                                             uint8_t* __restrict__ dst0,
                                             size_t bytes0,
                                             const uint8_t* __restrict__ src1,
                                             uint8_t* __restrict__ dst1,
                                             size_t bytes1) {
    if (threadIdx.x == 0) {
        const uint32_t want = *my_seq + 1u;
        *my_seq = want;
#if defined(__HIP_PLATFORM_AMD__)
        const long long t0 = wall_clock64();
        const long long limit = 500000000LL;
        while (*my_flag < want) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > limit) break;
        }
#else
        while (*my_flag < want) {}
#endif
        __threadfence_system();
    }
    __syncthreads();
    const size_t n16_0 = bytes0 >> 4;
    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(src0);
    uint4* __restrict__ d0 = reinterpret_cast<uint4*>(dst0);
    for (size_t i = threadIdx.x; i < n16_0; i += blockDim.x) d0[i] = s0[i];
    for (size_t i = (n16_0 << 4) + threadIdx.x * 4; i + 4 <= bytes0; i += blockDim.x * 4) {
        *reinterpret_cast<uint32_t*>(dst0 + i) = *reinterpret_cast<const uint32_t*>(src0 + i);
    }
    const size_t n16_1 = bytes1 >> 4;
    const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(src1);
    uint4* __restrict__ d1 = reinterpret_cast<uint4*>(dst1);
    for (size_t i = threadIdx.x; i < n16_1; i += blockDim.x) d1[i] = s1[i];
    for (size_t i = (n16_1 << 4) + threadIdx.x * 4; i + 4 <= bytes1; i += blockDim.x * 4) {
        *reinterpret_cast<uint32_t*>(dst1 + i) = *reinterpret_cast<const uint32_t*>(src1 + i);
    }
}

// Fused 1-block wait on GPU0 + bo += part_recv (for row-parallel partial sums).
__global__ void tp2_wait_and_add_f4_kernel(const uint32_t* __restrict__ d0_seq,
                                           volatile uint32_t* __restrict__ d0_flag,
                                           float* __restrict__ bo,
                                           const float* __restrict__ part_recv_uncached,
                                           int n_float4) {
    if (threadIdx.x == 0) {
        const uint32_t want = *d0_seq;
#if defined(__HIP_PLATFORM_AMD__)
        const long long t0 = wall_clock64();
        const long long limit = 500000000LL;
        while (*d0_flag < want) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > limit) break;
        }
#else
        while (*d0_flag < want) {}
#endif
        __threadfence_system();
    }
    __syncthreads();
    float4* b4 = reinterpret_cast<float4*>(bo);
    const float4* p4 = reinterpret_cast<const float4*>(part_recv_uncached);
    for (int i = threadIdx.x; i < n_float4; i += blockDim.x) {
        float4 a = b4[i];
        float4 p = p4[i];
        a.x += p.x;
        a.y += p.y;
        a.z += p.z;
        a.w += p.w;
        b4[i] = a;
    }
}

// Fused 1-block wait on GPU0 + merge [half0, half1] into dst [nrows, n_out0 + n_out1].
__global__ void tp2_wait_and_merge_f4_kernel(const uint32_t* __restrict__ d0_seq,
                                             volatile uint32_t* __restrict__ d0_flag,
                                             const float* __restrict__ half0,
                                             const float* __restrict__ half1_uncached,
                                             float* __restrict__ dst,
                                             int nrows, int n_out0_4, int n_out1_4) {
    if (threadIdx.x == 0) {
        const uint32_t want = *d0_seq;
#if defined(__HIP_PLATFORM_AMD__)
        const long long t0 = wall_clock64();
        const long long limit = 500000000LL;
        while (*d0_flag < want) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > limit) break;
        }
#else
        while (*d0_flag < want) {}
#endif
        __threadfence_system();
    }
    __syncthreads();

    const int stride4 = n_out0_4 + n_out1_4;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* h1 = reinterpret_cast<const float4*>(half1_uncached);

    if (nrows == 1) {
        for (int c = threadIdx.x; c < n_out1_4; c += blockDim.x) {
            d4[n_out0_4 + c] = h1[c];
        }
    } else {
        const float4* h0 = reinterpret_cast<const float4*>(half0);
        const int total = nrows * stride4;
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int r = idx / stride4;
            const int c = idx % stride4;
            if (c < n_out0_4) d4[idx] = h0[r * n_out0_4 + c];
            else              d4[idx] = h1[r * n_out1_4 + (c - n_out0_4)];
        }
    }
}

__global__ void tp2_copy_rows_f4_kernel(const float* __restrict__ src,
                                        float* __restrict__ dst,
                                        int nrows, int cols4, int dst_stride4, int dst_col_off4) {
    const size_t total = (size_t) nrows * (size_t) cols4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / (size_t) cols4);
        const int c = (int) (idx % (size_t) cols4);
        d4[(size_t) r * (size_t) dst_stride4 + (size_t) dst_col_off4 + (size_t) c] = s4[idx];
    }
}

__global__ void tp2_scatter_rows_signal_kernel(const float* __restrict__ src,
                                               float* __restrict__ dst_remote,
                                               int nrows, int cols4, int dst_stride4, int dst_col_off4,
                                               const uint32_t* __restrict__ local_seq,
                                               uint32_t* __restrict__ done_cnt,
                                               volatile uint32_t* __restrict__ remote_flag) {
    const size_t total = (size_t) nrows * (size_t) cols4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst_remote);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / (size_t) cols4);
        const int c = (int) (idx % (size_t) cols4);
        d4[(size_t) r * (size_t) dst_stride4 + (size_t) dst_col_off4 + (size_t) c] = s4[idx];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t prev = atomicAdd(done_cnt, 1u);
        if (prev + 1u == gridDim.x) {
            *done_cnt = 0u;
            __threadfence_system();
            *remote_flag = *local_seq;
        }
    }
}

__global__ void tp2_copy_i32_1_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = *src;
}

// Scatter or gather one GDN layer between full ss.gdn_state and one shard (shard=0 or 1).
// ToShard=true:  full -> shard
// ToShard=false: shard -> full
template <bool ToShard>
__global__ void gdn_state_repack_layer_kernel(float* __restrict__ full_layer,
                                              float* __restrict__ shard_layer,
                                              int hk, int hv, int c_full, int shard) {
    const int hk_h = hk >> 1;
    const int hv_h = hv >> 1;
    const int c_h = c_full >> 1;
    const size_t rec_full = (size_t) kGdnS * (size_t) hv * (size_t) kGdnS;
    const size_t rec_shard = (size_t) kGdnS * (size_t) hv_h * (size_t) kGdnS;

    // 1. Recurrent state: [128, hv_h, 128] float4 vectorized (128 floats = 32 float4 per head-row)
    const size_t n_rec4 = rec_shard >> 2;
    float4* f4 = reinterpret_cast<float4*>(full_layer);
    float4* s4 = reinterpret_cast<float4*>(shard_layer);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_rec4;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int col4 = (int) (idx & 31);
        const size_t hr = idx >> 5;
        const int h_local = (int) (hr % (size_t) hv_h);
        const int row = (int) (hr / (size_t) hv_h);
        const int h_orig = (h_local / hk_h) * hk + shard * hk_h + (h_local % hk_h);
        const size_t f_idx = ((size_t) row * (size_t) hv + (size_t) h_orig) * 32u + (size_t) col4;
        if constexpr (ToShard) s4[idx] = f4[f_idx];
        else                   f4[f_idx] = s4[idx];
    }

    // 2. Conv history: [c_h, 3]
    float* f_conv = full_layer + rec_full;
    float* s_conv = shard_layer + rec_shard;
    const int qk = kGdnS * hk;
    const int qk_h = kGdnS * hk_h;
    for (int c_local = (int) (blockIdx.x * blockDim.x + threadIdx.x);
         c_local < c_h;
         c_local += (int) (gridDim.x * blockDim.x)) {
        int c_orig;
        if (c_local < qk_h) {
            c_orig = shard * qk_h + c_local;
        } else if (c_local < 2 * qk_h) {
            c_orig = qk + shard * qk_h + (c_local - qk_h);
        } else {
            const int vc = c_local - 2 * qk_h;
            const int h_local = vc / kGdnS;
            const int d = vc % kGdnS;
            const int h_orig = (h_local / hk_h) * hk + shard * hk_h + (h_local % hk_h);
            c_orig = 2 * qk + h_orig * kGdnS + d;
        }
        if constexpr (ToShard) {
            s_conv[c_local * 3 + 0] = f_conv[c_orig * 3 + 0];
            s_conv[c_local * 3 + 1] = f_conv[c_orig * 3 + 1];
            s_conv[c_local * 3 + 2] = f_conv[c_orig * 3 + 2];
        } else {
            f_conv[c_orig * 3 + 0] = s_conv[c_local * 3 + 0];
            f_conv[c_orig * 3 + 1] = s_conv[c_local * 3 + 1];
            f_conv[c_orig * 3 + 2] = s_conv[c_local * 3 + 2];
        }
    }
}

}  // namespace

bool Tp2P2p::env_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2");
        if (v == nullptr) return true;
        return std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

bool Tp2P2p::gdn_env_enabled() {
#if defined(STRATA_USE_HIP)
    if (!env_enabled()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_GDN");
        if (v == nullptr) return true;
        return std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

bool Tp2P2p::shared_env_enabled() {
#if defined(STRATA_USE_HIP)
    if (!env_enabled()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_SHARED");
        if (v == nullptr) return true;
        return std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

bool Tp2P2p::gdn_weights_ready() {
    return gdn_store().ready;
}

bool Tp2P2p::mtp_env_enabled() {
#if defined(STRATA_USE_HIP)
    if (!env_enabled()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_MTP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

bool Tp2P2p::qsa_env_enabled() {
#if defined(STRATA_USE_HIP)
    if (!env_enabled()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_QSA");
        if (v == nullptr) return true;
        return std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

bool Tp2P2p::shared_weights_ready() {
    return shared_store().ready;
}

bool Tp2P2p::qsa_weights_ready() {
    return qsa_store().ready;
}

bool Tp2P2p::hc_env_enabled() {
#if defined(STRATA_USE_HIP)
    if (!env_enabled()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_HC");
        return v != nullptr && v[0] == '1';  // opt-in: 96x P2P syncs/win exceed half-up compute gain vs single-GPU sudot4+tsum
    }();
    return on;
#else
    return false;
#endif
}

bool Tp2P2p::hc_weights_ready() {
    return hc_store().ready;
}

void Tp2P2p::release_hc_weights() {
#if defined(STRATA_USE_HIP)
    auto& st = hc_store();
    if (st.arena1) {
        const OnDevice on1(st.dev1);
        (void) hipFree(st.arena1);
        st.arena1 = nullptr;
    }
    st.w1.clear();
    st.ready = false;
#endif
}

bool Tp2P2p::prepare_hc_weights(const ModelGeometry& g, const WeightTable& wt,
                                int dev0, int dev1, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) wt; (void) dev0; (void) dev1;
    err = "tp2_p2p hc: HIP only";
    return false;
#else
    release_hc_weights();
    if (!hc_env_enabled()) return true;
    if (dev0 == dev1 || dev1 < 0) return true;
    if (!g.has_hyper_connections() || g.n_embd != 2560 || g.hc != 4 || g.hc_lr != 320) return true;

    int can01 = 0, can10 = 0;
    (void) hipDeviceCanAccessPeer(&can01, dev0, dev1);
    (void) hipDeviceCanAccessPeer(&can10, dev1, dev0);
    if (!can01 || !can10) return true;

    const int n_layers = (int) g.n_layers;
    const int64_t N = g.n_embd;
    const int64_t N_HALF = N / 2;
    const int64_t HC = g.hc;
    const size_t row_bytes = (size_t) (g.hc_lr / 32) * 34;  // 340 B
    const size_t stream_half_bytes = (size_t) N_HALF * row_bytes;  // 435,200 B
    const size_t per_up_bytes = (size_t) HC * stream_half_bytes;   // 1,740,800 B (~1.66 MiB)
    const size_t stride_stream_bytes = (size_t) N * row_bytes;     // 870,400 B

    std::vector<const uint8_t*> src_ptrs((size_t) n_layers * 2, nullptr);
    const char* pfx[2] = {"hc_attn_up.weight", "hc_ffn_up.weight"};
    for (int l = 0; l < n_layers; ++l) {
        const LayerView v(wt, l);
        for (int h = 0; h < 2; ++h) {
            const WeightRef* wu = wt.find(v.name(pfx[h]));
            if (!wu || wu->hc_q8 == nullptr) {
                return true;  // Q8_0 HC weights not present, skip silently
            }
            src_ptrs[(size_t) l * 2 + (size_t) h] = static_cast<const uint8_t*>(wu->hc_q8);
        }
    }

    const size_t total_bytes = align256(per_up_bytes) * (size_t) (n_layers * 2);
    void* arena1 = nullptr;
    {
        const OnDevice on1(dev1);
        if (hipMalloc(&arena1, total_bytes) != hipSuccess) {
            err = "tp2_p2p hc: GPU1 arena alloc failed";
            return false;
        }
    }

    auto& st = hc_store();
    st.dev0 = dev0;
    st.dev1 = dev1;
    st.arena1 = arena1;
    st.w1.assign((size_t) n_layers, HcTp2Weights{});

    uint8_t* base1 = static_cast<uint8_t*>(arena1);
    size_t off = 0;
    for (int l = 0; l < n_layers; ++l) {
        for (int h = 0; h < 2; ++h) {
            const uint8_t* src0 = src_ptrs[(size_t) l * 2 + (size_t) h];
            uint8_t* dst1 = base1 + off;
            st.w1[(size_t) l].w_up1[h] = dst1;
            for (int64_t c = 0; c < HC; ++c) {
                const uint8_t* s_ptr = src0 + (size_t) c * stride_stream_bytes + stream_half_bytes;
                uint8_t* d_ptr = dst1 + (size_t) c * stream_half_bytes;
                if (hipMemcpyPeer(d_ptr, dev1, s_ptr, dev0, stream_half_bytes) != hipSuccess) {
                    release_hc_weights();
                    err = "tp2_p2p hc: hipMemcpyPeer failed";
                    return false;
                }
            }
            off += align256(per_up_bytes);
        }
    }
    st.ready = true;
    std::fprintf(stderr, "strata tp2_p2p: HC hc_up 50%% mirrored: %d layers x 2 (d=%lld..%lld), %.1f MiB on dev%d (0 MiB on dev%d)\n",
                 n_layers, (long long) N_HALF, (long long) (N - 1), (double) total_bytes / (1024.0 * 1024.0), dev1, dev0);
    return true;
#endif
}

void Tp2P2p::release_qsa_weights() {
#if defined(STRATA_USE_HIP)
    auto& st = qsa_store();
    if (st.arena1 && st.dev1 >= 0) {
        const OnDevice on1(st.dev1);
        (void) hipFree(st.arena1);
        st.arena1 = nullptr;
    }
    st.w1.clear();
    st.ready = false;
#endif
}

bool Tp2P2p::prepare_qsa_weights(const ModelGeometry& g, const WeightTable& wt,
                                 int dev0, int dev1, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) wt; (void) dev0; (void) dev1;
    err = "tp2_p2p qsa: HIP only";
    return false;
#else
    release_qsa_weights();
    if (!qsa_env_enabled() || dev1 < 0 || dev1 == dev0) return true;
    const int q_total = (int) (g.n_head * 2 * g.head_dim);
    // Asymmetric split: 25% on GPU0 (overlapped after KV/indexer), 75% on GPU1
    const int q_out0 = (q_total / 4) & ~63;
    const int q_out1 = q_total - q_out0;
    if (q_out0 <= 0 || q_out1 <= 0 || (q_out0 % 4) != 0 || (q_out1 % 4) != 0) {
        err = "tp2_p2p qsa: invalid q_total split";
        return false;
    }
    const int o_total = (int) g.n_embd;
    const int o_out0 = (o_total / 2) & ~31;
    const int o_out1 = o_total - o_out0;
    const bool mirror_o = [] {
        const char* v = std::getenv("STRATA_TP2_QSA_O");
        return v == nullptr || v[0] != '0';
    }();
    struct LayerSrc {
        const WeightRef* wq;
        uint64_t src_off;
        uint64_t bytes1;
        uint64_t dst_off;
        const WeightRef* wo;
        uint64_t o_src_off;
        uint64_t o_bytes1;
        uint64_t o_dst_off;
    };
    std::vector<LayerSrc> layers;
    uint64_t total = 0;
    uint64_t total_o = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!is_qsa(g, l)) continue;
        const LayerView v(wt, l);
        const WeightRef* wq = wt.find(v.name("attn_q.weight"));
        if (!wq || !wq->native_data || wq->native_bytes == 0) {
            err = "tp2_p2p qsa: missing native attn_q.weight";
            return false;
        }
        const uint64_t row_b = wq->native_bytes / (uint64_t) q_total;
        if (row_b * (uint64_t) q_total != wq->native_bytes) {
            err = "tp2_p2p qsa: unexpected attn_q row stride";
            return false;
        }
        total = align256(total);
        const uint64_t b1 = (uint64_t) q_out1 * row_b;
        LayerSrc ls{wq, (uint64_t) q_out0 * row_b, b1, total, nullptr, 0, 0, 0};
        total += b1;
        if (mirror_o) {
            const WeightRef* wo = wt.find(v.name("attn_output.weight"));
            if (wo && wo->native_data && wo->native_bytes > 0) {
                const uint64_t o_row_b = wo->native_bytes / (uint64_t) o_total;
                if (o_row_b * (uint64_t) o_total == wo->native_bytes && o_out0 > 0 && o_out1 > 0) {
                    total = align256(total);
                    ls.wo = wo;
                    ls.o_src_off = (uint64_t) o_out0 * o_row_b;
                    ls.o_bytes1 = (uint64_t) o_out1 * o_row_b;
                    ls.o_dst_off = total;
                    total += ls.o_bytes1;
                    total_o += ls.o_bytes1;
                }
            }
        }
        layers.push_back(ls);
    }
    if (layers.empty()) return true;
    void* arena1 = nullptr;
    {
        const OnDevice on1(dev1);
        if (hipMalloc(&arena1, total) != hipSuccess) {
            err = "tp2_p2p qsa: GPU1 weight arena alloc failed";
            return false;
        }
    }
    std::vector<uint8_t> staging;
    std::vector<QsaTp2Weights> w1(layers.size());
    uint8_t* b1_base = static_cast<uint8_t*>(arena1);
    for (size_t qi = 0; qi < layers.size(); ++qi) {
        const LayerSrc& ls = layers[qi];
        if (staging.size() < ls.bytes1) staging.resize(ls.bytes1);
        {
            const OnDevice on0(dev0);
            if (hipMemcpy(staging.data(), static_cast<const uint8_t*>(ls.wq->native_data) + ls.src_off,
                          ls.bytes1, hipMemcpyDeviceToHost) != hipSuccess) {
                const OnDevice on1(dev1);
                (void) hipFree(arena1);
                err = "tp2_p2p qsa: D2H copy failed";
                return false;
            }
        }
        {
            const OnDevice on1(dev1);
            if (hipMemcpy(b1_base + ls.dst_off, staging.data(), ls.bytes1, hipMemcpyHostToDevice) != hipSuccess) {
                (void) hipFree(arena1);
                err = "tp2_p2p qsa: H2D copy failed";
                return false;
            }
        }
        w1[qi].q_type  = ls.wq->native_type;
        w1[qi].w_q1    = b1_base + ls.dst_off;
        w1[qi].q_out0  = q_out0;
        w1[qi].q_out1  = q_out1;
        w1[qi].q_total = q_total;
        if (ls.wo != nullptr) {
            if (staging.size() < ls.o_bytes1) staging.resize(ls.o_bytes1);
            {
                const OnDevice on0(dev0);
                if (hipMemcpy(staging.data(), static_cast<const uint8_t*>(ls.wo->native_data) + ls.o_src_off,
                              ls.o_bytes1, hipMemcpyDeviceToHost) != hipSuccess) {
                    const OnDevice on1(dev1);
                    (void) hipFree(arena1);
                    err = "tp2_p2p qsa: attn_o D2H copy failed";
                    return false;
                }
            }
            {
                const OnDevice on1(dev1);
                if (hipMemcpy(b1_base + ls.o_dst_off, staging.data(), ls.o_bytes1, hipMemcpyHostToDevice) != hipSuccess) {
                    (void) hipFree(arena1);
                    err = "tp2_p2p qsa: attn_o H2D copy failed";
                    return false;
                }
            }
            auto* wo_mut = const_cast<WeightRef*>(ls.wo);
            wo_mut->native_peer_data = b1_base + ls.o_dst_off;
            wo_mut->native_peer_n_out0 = o_out0;
            wo_mut->native_peer_n_out1 = o_out1;
        }
    }
    auto& st = qsa_store();
    st.dev0 = dev0;
    st.dev1 = dev1;
    st.arena1 = arena1;
    st.w1 = std::move(w1);
    st.ready = true;
    std::fprintf(stderr, "strata tp2_p2p: QSA attn_q 75%% + attn_o 50%% mirrored: %zu layers (q %d+%d, o %d+%d), %.1f MiB (o %.1f MiB) on dev%d (0 MiB on dev%d)\n",
                 st.w1.size(), q_out0, q_out1, o_out0, o_out1, (double) total / 1048576.0, (double) total_o / 1048576.0, dev1, dev0);
    return true;
#endif
}

void Tp2P2p::release_shared_weights() {
#if defined(STRATA_USE_HIP)
    auto& st = shared_store();
    if (st.arena1 && st.dev1 >= 0) {
        const OnDevice on1(st.dev1);
        (void) hipFree(st.arena1);
        st.arena1 = nullptr;
    }
    st.w1.clear();
    st.ready = false;
#endif
}

bool Tp2P2p::prepare_shared_weights(const ModelGeometry& g, const WeightTable& wt,
                                    int dev0, int dev1, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) wt; (void) dev0; (void) dev1;
    err = "tp2_p2p shared: HIP only";
    return false;
#else
    release_shared_weights();
    if (!shared_env_enabled() || dev1 < 0 || dev1 == dev0) return true;
    const int N = (int) g.n_embd;
    struct LayerSrc {
        const WeightRef *wgi, *wsg, *wsu, *wsd;
        uint64_t off_g, off_u, off_d, off_gi;
    };
    std::vector<LayerSrc> layers;
    uint64_t total = 0;
    auto take = [&](uint64_t bytes) -> uint64_t {
        total = align256(total);
        uint64_t o = total;
        total += bytes;
        return o;
    };
    const uint64_t gi_bytes = (uint64_t) N * sizeof(uint16_t);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const LayerView v(wt, l);
        LayerSrc ls{};
        ls.wgi = wt.find(v.name("ffn_gate_inp_shexp.weight"));
        ls.wsg = wt.find(v.name("ffn_gate_shexp.weight"));
        ls.wsu = wt.find(v.name("ffn_up_shexp.weight"));
        ls.wsd = wt.find(v.name("ffn_down_shexp.weight"));
        if (!ls.wgi || !ls.wsg || !ls.wsu || !ls.wsd ||
            !ls.wsg->native_data || !ls.wsu->native_data || !ls.wsd->native_data ||
            ls.wsg->native_bytes == 0 || ls.wsu->native_bytes == 0 || ls.wsd->native_bytes == 0) {
            err = "tp2_p2p shared: missing native shared expert weight";
            return false;
        }
        ls.off_g  = take(ls.wsg->native_bytes);
        ls.off_u  = take(ls.wsu->native_bytes);
        ls.off_d  = take(ls.wsd->native_bytes);
        ls.off_gi = take(gi_bytes);
        layers.push_back(ls);
    }
    void* arena1 = nullptr;
    {
        const OnDevice on1(dev1);
        if (hipMalloc(&arena1, total) != hipSuccess) {
            err = "tp2_p2p shared: GPU1 weight arena alloc failed";
            return false;
        }
    }
    std::vector<uint8_t> staging;
    auto copy_0_to_1 = [&](const void* src0, uint64_t off1, size_t nbytes) -> bool {
        if (staging.size() < nbytes) staging.resize(nbytes);
        {
            const OnDevice on0(dev0);
            if (hipMemcpy(staging.data(), src0, nbytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
        }
        {
            const OnDevice on1(dev1);
            if (hipMemcpy(static_cast<uint8_t*>(arena1) + off1, staging.data(), nbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        }
        return true;
    };
    std::vector<SharedTp2Weights> w1(layers.size());
    uint8_t* b1 = static_cast<uint8_t*>(arena1);
    for (size_t l = 0; l < layers.size(); ++l) {
        const LayerSrc& ls = layers[l];
        if (!copy_0_to_1(ls.wsg->native_data, ls.off_g, (size_t) ls.wsg->native_bytes) ||
            !copy_0_to_1(ls.wsu->native_data, ls.off_u, (size_t) ls.wsu->native_bytes) ||
            !copy_0_to_1(ls.wsd->native_data, ls.off_d, (size_t) ls.wsd->native_bytes) ||
            !copy_0_to_1(ls.wgi->data,        ls.off_gi, (size_t) gi_bytes)) {
            const OnDevice on1(dev1);
            (void) hipFree(arena1);
            err = "tp2_p2p shared: weight copy to GPU1 failed";
            return false;
        }
        w1[l].gate_type = ls.wsg->native_type;
        w1[l].up_type   = ls.wsu->native_type;
        w1[l].down_type = ls.wsd->native_type;
        w1[l].w_gate    = b1 + ls.off_g;
        w1[l].w_up      = b1 + ls.off_u;
        w1[l].w_down    = b1 + ls.off_d;
        w1[l].w_gate_inp = reinterpret_cast<const uint16_t*>(b1 + ls.off_gi);
    }
    auto& st = shared_store();
    st.dev0 = dev0;
    st.dev1 = dev1;
    st.arena1 = arena1;
    st.w1 = std::move(w1);
    st.ready = true;
    std::fprintf(stderr, "strata tp2_p2p: Shared Expert weights mirrored: %zu layers, %.1f MiB on dev%d (0 MiB on dev%d)\n",
                 st.w1.size(), (double) total / 1048576.0, dev1, dev0);
    return true;
#endif
}

void Tp2P2p::release_gdn_weights() {
#if defined(STRATA_USE_HIP)
    auto& st = gdn_store();
    if (st.arena0) {
        const OnDevice on0(st.dev0);
        (void) hipFree(st.arena0);
        st.arena0 = nullptr;
    }
    if (st.arena1 && st.dev1 >= 0) {
        const OnDevice on1(st.dev1);
        (void) hipFree(st.arena1);
        st.arena1 = nullptr;
    }
    st.w0.clear();
    st.w1.clear();
    st.ready = false;
#endif
}

bool Tp2P2p::prepare_gdn_weights(const ModelGeometry& g, const WeightTable& wt,
                                 int dev0, int dev1, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) wt; (void) dev0; (void) dev1;
    err = "tp2_p2p gdn: HIP only";
    return false;
#else
    release_gdn_weights();
    if (!gdn_env_enabled() || dev1 < 0 || dev1 == dev0) return true;
    if (g.ssm_state_size != kGdnS || (g.ssm_k_heads % 2) != 0 || (g.ssm_v_heads % 2) != 0 ||
        (g.ssm_v_heads % g.ssm_k_heads) != 0) {
        err = "tp2_p2p gdn: unsupported GDN geometry";
        return false;
    }
    const int N = (int) g.n_embd;
    const int HK = (int) g.ssm_k_heads;
    const int HV = (int) g.ssm_v_heads;
    const int HK_h = HK / 2;
    const int HV_h = HV / 2;
    const int C = (int) g.ssm_conv_channels;
    const int C_h = C / 2;
    const int ZV = (int) g.ssm_value_dim;
    const int ZV_h = ZV / 2;
    const int n_grp = HV / HK;
    const int n_chunks_out = 2 * n_grp;

    struct LayerSrc {
        const WeightRef *wqkv, *wg, *wout, *wa, *wb, *wc, *wdt, *wsa, *wnm;
        uint64_t rb_qkv, rb_gate, rb_out;
        bool zc0 = false;
        uint64_t off0_qkv, off0_gate, off0_out, off0_wa, off0_wb, off0_wc, off0_dt, off0_sa, off0_nm;
        uint64_t off1_qkv, off1_gate, off1_out, off1_wa, off1_wb, off1_wc, off1_dt, off1_sa, off1_nm;
    };
    std::vector<LayerSrc> layers;
    uint64_t total_dev0 = 0;
    uint64_t total_dev1 = 0;

    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (is_qsa(g, l)) continue;
        const LayerView v(wt, l);
        auto get = [&](const char* suf) -> const WeightRef* {
            return wt.find(v.name(suf));
        };
        LayerSrc ls{};
        ls.wqkv = get("attn_qkv.weight");
        ls.wg   = get("attn_gate.weight");
        ls.wout = get("ssm_out.weight");
        ls.wa   = get("ssm_alpha.weight");
        ls.wb   = get("ssm_beta.weight");
        ls.wc   = get("ssm_conv1d.weight");
        ls.wdt  = get("ssm_dt.bias");
        ls.wsa  = get("ssm_a");
        ls.wnm  = get("ssm_norm.weight");
        if (!ls.wqkv || !ls.wg || !ls.wout || !ls.wa || !ls.wb || !ls.wc || !ls.wdt || !ls.wsa || !ls.wnm) {
            err = "tp2_p2p gdn: missing GDN weight";
            return false;
        }
        if (!ls.wqkv->native_data || !ls.wg->native_data || !ls.wout->native_data) {
            err = "tp2_p2p gdn: native GDN projection missing";
            return false;
        }
        ls.rb_qkv = ls.wqkv->native_bytes / (uint64_t) C;
        ls.rb_gate = ls.wg->native_bytes / (uint64_t) ZV;
        ls.rb_out = ls.wout->native_bytes / (uint64_t) N;
        if (ls.rb_qkv * (uint64_t) C != ls.wqkv->native_bytes ||
            ls.rb_gate * (uint64_t) ZV != ls.wg->native_bytes ||
            ls.rb_out * (uint64_t) N != ls.wout->native_bytes ||
            (ls.rb_out % (uint64_t) n_chunks_out) != 0) {
            err = "tp2_p2p gdn: unexpected quantized row stride";
            return false;
        }
        ls.zc0 = strata::kernels::native_mmvq_gdn_shard0_supported(ls.wqkv->native_type) &&
                 strata::kernels::native_mmvq_gdn_shard0_supported(ls.wg->native_type) &&
                 strata::kernels::native_mmvq_gdn_shard0_supported(ls.wout->native_type);
        auto take0 = [&](uint64_t bytes) -> uint64_t {
            total_dev0 = align256(total_dev0);
            uint64_t o = total_dev0;
            total_dev0 += bytes;
            return o;
        };
        auto take1 = [&](uint64_t bytes) -> uint64_t {
            total_dev1 = align256(total_dev1);
            uint64_t o = total_dev1;
            total_dev1 += bytes;
            return o;
        };
        if (!ls.zc0) {
            ls.off0_qkv  = take0((uint64_t) C_h * ls.rb_qkv);
            ls.off0_gate = take0((uint64_t) ZV_h * ls.rb_gate);
            ls.off0_out  = take0((uint64_t) N * (ls.rb_out / 2));
        }
        ls.off0_wa = take0((uint64_t) HV_h * (uint64_t) N * sizeof(uint16_t));
        ls.off0_wb = take0((uint64_t) HV_h * (uint64_t) N * sizeof(uint16_t));
        ls.off0_wc = take0((uint64_t) C_h * 4ull * sizeof(float));
        ls.off0_dt = take0((uint64_t) HV_h * sizeof(float));
        ls.off0_sa = take0((uint64_t) HV_h * sizeof(float));
        ls.off0_nm = take0((uint64_t) kGdnS * sizeof(float));

        ls.off1_qkv  = take1((uint64_t) C_h * ls.rb_qkv);
        ls.off1_gate = take1((uint64_t) ZV_h * ls.rb_gate);
        ls.off1_out  = take1((uint64_t) N * (ls.rb_out / 2));
        ls.off1_wa   = take1((uint64_t) HV_h * (uint64_t) N * sizeof(uint16_t));
        ls.off1_wb   = take1((uint64_t) HV_h * (uint64_t) N * sizeof(uint16_t));
        ls.off1_wc   = take1((uint64_t) C_h * 4ull * sizeof(float));
        ls.off1_dt   = take1((uint64_t) HV_h * sizeof(float));
        ls.off1_sa   = take1((uint64_t) HV_h * sizeof(float));
        ls.off1_nm   = take1((uint64_t) kGdnS * sizeof(float));
        layers.push_back(ls);
    }

    if (layers.empty()) return true;

    void* arena0 = nullptr;
    void* arena1 = nullptr;
    {
        const OnDevice on0(dev0);
        if (hipMalloc(&arena0, total_dev0) != hipSuccess) {
            err = "tp2_p2p gdn: GPU0 weight arena alloc failed";
            return false;
        }
    }
    {
        const OnDevice on1(dev1);
        if (hipMalloc(&arena1, total_dev1) != hipSuccess) {
            const OnDevice on0(dev0);
            (void) hipFree(arena0);
            err = "tp2_p2p gdn: GPU1 weight arena alloc failed";
            return false;
        }
    }

    std::vector<uint8_t> h_src;
    std::vector<uint8_t> h_dst0, h_dst1;
    auto copy_d2h = [&](const void* dptr, size_t nbytes) -> bool {
        if (h_src.size() < nbytes) h_src.resize(nbytes);
        const OnDevice on0(dev0);
        return hipMemcpy(h_src.data(), dptr, nbytes, hipMemcpyDeviceToHost) == hipSuccess;
    };
    auto upload_one1 = [&](uint64_t off1, const void* p1, size_t nbytes) -> bool {
        const OnDevice on1(dev1);
        return hipMemcpy(static_cast<uint8_t*>(arena1) + off1, p1, nbytes, hipMemcpyHostToDevice) == hipSuccess;
    };
    auto upload_both = [&](uint64_t off0, uint64_t off1, const void* p0, const void* p1, size_t nbytes) -> bool {
        {
            const OnDevice on0(dev0);
            if (hipMemcpy(static_cast<uint8_t*>(arena0) + off0, p0, nbytes, hipMemcpyHostToDevice) != hipSuccess)
                return false;
        }
        {
            const OnDevice on1(dev1);
            if (hipMemcpy(static_cast<uint8_t*>(arena1) + off1, p1, nbytes, hipMemcpyHostToDevice) != hipSuccess)
                return false;
        }
        return true;
    };

    const int qk_h = HK_h * kGdnS;
    const int qk = HK * kGdnS;

    auto fail = [&](const char* msg) -> bool {
        { const OnDevice on0(dev0); (void) hipFree(arena0); }
        { const OnDevice on1(dev1); (void) hipFree(arena1); }
        err = msg;
        return false;
    };

    std::vector<GdnTp2ShardWeights> w0(layers.size()), w1(layers.size());
    for (size_t gi = 0; gi < layers.size(); ++gi) {
        const LayerSrc& ls = layers[gi];

        // 1. attn_qkv: [C, N] -> [C/2, N] per shard
        {
            const size_t full_b = (size_t) C * ls.rb_qkv;
            const size_t half_b = (size_t) C_h * ls.rb_qkv;
            if (!copy_d2h(ls.wqkv->native_data, full_b)) return fail("tp2_p2p gdn: qkv D2H failed");
            h_dst0.resize(half_b);
            h_dst1.resize(half_b);
            for (int sh = 0; sh < 2; ++sh) {
                uint8_t* dst = (sh == 0) ? h_dst0.data() : h_dst1.data();
                std::memcpy(dst, h_src.data() + (size_t) (sh * qk_h) * ls.rb_qkv, (size_t) qk_h * ls.rb_qkv);
                std::memcpy(dst + (size_t) qk_h * ls.rb_qkv,
                            h_src.data() + (size_t) (qk + sh * qk_h) * ls.rb_qkv, (size_t) qk_h * ls.rb_qkv);
                for (int grp = 0; grp < n_grp; ++grp) {
                    const int src_row = 2 * qk + (grp * HK + sh * HK_h) * kGdnS;
                    const int dst_row = 2 * qk_h + grp * qk_h;
                    std::memcpy(dst + (size_t) dst_row * ls.rb_qkv,
                                h_src.data() + (size_t) src_row * ls.rb_qkv, (size_t) qk_h * ls.rb_qkv);
                }
            }
            if (ls.zc0) {
                if (!upload_one1(ls.off1_qkv, h_dst1.data(), half_b))
                    return fail("tp2_p2p gdn: qkv H2D(1) failed");
            } else {
                if (!upload_both(ls.off0_qkv, ls.off1_qkv, h_dst0.data(), h_dst1.data(), half_b))
                    return fail("tp2_p2p gdn: qkv H2D failed");
            }
        }

        // 2. attn_gate: [ZV, N] -> [ZV/2, N] per shard
        {
            const size_t full_b = (size_t) ZV * ls.rb_gate;
            const size_t half_b = (size_t) ZV_h * ls.rb_gate;
            if (!copy_d2h(ls.wg->native_data, full_b)) return fail("tp2_p2p gdn: gate D2H failed");
            h_dst0.resize(half_b);
            h_dst1.resize(half_b);
            for (int sh = 0; sh < 2; ++sh) {
                uint8_t* dst = (sh == 0) ? h_dst0.data() : h_dst1.data();
                for (int grp = 0; grp < n_grp; ++grp) {
                    const int src_row = (grp * HK + sh * HK_h) * kGdnS;
                    const int dst_row = grp * qk_h;
                    std::memcpy(dst + (size_t) dst_row * ls.rb_gate,
                                h_src.data() + (size_t) src_row * ls.rb_gate, (size_t) qk_h * ls.rb_gate);
                }
            }
            if (ls.zc0) {
                if (!upload_one1(ls.off1_gate, h_dst1.data(), half_b))
                    return fail("tp2_p2p gdn: gate H2D(1) failed");
            } else {
                if (!upload_both(ls.off0_gate, ls.off1_gate, h_dst0.data(), h_dst1.data(), half_b))
                    return fail("tp2_p2p gdn: gate H2D failed");
            }
        }

        // 3. ssm_out: [N, ZV] -> [N, ZV/2] per shard (row-parallel K-split along 1024-elem chunks)
        {
            const size_t full_b = (size_t) N * ls.rb_out;
            const size_t rb_half = (size_t) (ls.rb_out / 2);
            const size_t chunk_b = (size_t) (ls.rb_out / (uint64_t) n_chunks_out);
            const size_t half_b = (size_t) N * rb_half;
            if (!copy_d2h(ls.wout->native_data, full_b)) return fail("tp2_p2p gdn: out D2H failed");
            h_dst0.resize(half_b);
            h_dst1.resize(half_b);
            for (int r = 0; r < N; ++r) {
                const uint8_t* srow = h_src.data() + (size_t) r * ls.rb_out;
                uint8_t* d0 = h_dst0.data() + (size_t) r * rb_half;
                uint8_t* d1 = h_dst1.data() + (size_t) r * rb_half;
                for (int grp = 0; grp < n_grp; ++grp) {
                    std::memcpy(d0 + (size_t) grp * chunk_b, srow + (size_t) (grp * 2 + 0) * chunk_b, chunk_b);
                    std::memcpy(d1 + (size_t) grp * chunk_b, srow + (size_t) (grp * 2 + 1) * chunk_b, chunk_b);
                }
            }
            if (ls.zc0) {
                if (!upload_one1(ls.off1_out, h_dst1.data(), half_b))
                    return fail("tp2_p2p gdn: out H2D(1) failed");
            } else {
                if (!upload_both(ls.off0_out, ls.off1_out, h_dst0.data(), h_dst1.data(), half_b))
                    return fail("tp2_p2p gdn: out H2D failed");
            }
        }

        // 4. ssm_alpha / ssm_beta: [HV, N] BF16 -> [HV/2, N] BF16
        auto pack_ab = [&](const WeightRef* wr, uint64_t off0, uint64_t off1) -> bool {
            const size_t rb = (size_t) N * sizeof(uint16_t);
            const size_t full_b = (size_t) HV * rb;
            const size_t half_b = (size_t) HV_h * rb;
            if (!copy_d2h(wr->data, full_b)) return false;
            h_dst0.resize(half_b);
            h_dst1.resize(half_b);
            for (int sh = 0; sh < 2; ++sh) {
                uint8_t* dst = (sh == 0) ? h_dst0.data() : h_dst1.data();
                for (int grp = 0; grp < n_grp; ++grp) {
                    const int src_h = grp * HK + sh * HK_h;
                    const int dst_h = grp * HK_h;
                    std::memcpy(dst + (size_t) dst_h * rb, h_src.data() + (size_t) src_h * rb, (size_t) HK_h * rb);
                }
            }
            return upload_both(off0, off1, h_dst0.data(), h_dst1.data(), half_b);
        };
        if (!pack_ab(ls.wa, ls.off0_wa, ls.off1_wa) || !pack_ab(ls.wb, ls.off0_wb, ls.off1_wb))
            return fail("tp2_p2p gdn: alpha/beta pack failed");

        // 5. ssm_conv1d: [C, 4] F32 -> [C/2, 4] F32
        {
            const size_t cb = 4 * sizeof(float);
            const size_t full_b = (size_t) C * cb;
            const size_t half_b = (size_t) C_h * cb;
            if (!copy_d2h(ls.wc->data, full_b)) return fail("tp2_p2p gdn: conv D2H failed");
            h_dst0.resize(half_b);
            h_dst1.resize(half_b);
            for (int sh = 0; sh < 2; ++sh) {
                uint8_t* dst = (sh == 0) ? h_dst0.data() : h_dst1.data();
                std::memcpy(dst, h_src.data() + (size_t) (sh * qk_h) * cb, (size_t) qk_h * cb);
                std::memcpy(dst + (size_t) qk_h * cb, h_src.data() + (size_t) (qk + sh * qk_h) * cb, (size_t) qk_h * cb);
                for (int grp = 0; grp < n_grp; ++grp) {
                    const int src_c = 2 * qk + (grp * HK + sh * HK_h) * kGdnS;
                    const int dst_c = 2 * qk_h + grp * qk_h;
                    std::memcpy(dst + (size_t) dst_c * cb, h_src.data() + (size_t) src_c * cb, (size_t) qk_h * cb);
                }
            }
            if (!upload_both(ls.off0_wc, ls.off1_wc, h_dst0.data(), h_dst1.data(), half_b))
                return fail("tp2_p2p gdn: conv H2D failed");
        }

        // 6. ssm_dt / ssm_a: [HV] F32 -> [HV/2] F32
        auto pack_vec = [&](const WeightRef* wr, uint64_t off0, uint64_t off1) -> bool {
            const size_t full_b = (size_t) HV * sizeof(float);
            const size_t half_b = (size_t) HV_h * sizeof(float);
            if (!copy_d2h(wr->data, full_b)) return false;
            h_dst0.resize(half_b);
            h_dst1.resize(half_b);
            for (int sh = 0; sh < 2; ++sh) {
                uint8_t* dst = (sh == 0) ? h_dst0.data() : h_dst1.data();
                for (int grp = 0; grp < n_grp; ++grp) {
                    const int src_h = grp * HK + sh * HK_h;
                    const int dst_h = grp * HK_h;
                    std::memcpy(dst + (size_t) dst_h * sizeof(float),
                                h_src.data() + (size_t) src_h * sizeof(float), (size_t) HK_h * sizeof(float));
                }
            }
            return upload_both(off0, off1, h_dst0.data(), h_dst1.data(), half_b);
        };
        if (!pack_vec(ls.wdt, ls.off0_dt, ls.off1_dt) || !pack_vec(ls.wsa, ls.off0_sa, ls.off1_sa))
            return fail("tp2_p2p gdn: dt/ssm_a pack failed");

        // 7. ssm_norm: [128] F32 (replicated)
        {
            const size_t nb = (size_t) kGdnS * sizeof(float);
            if (!copy_d2h(ls.wnm->data, nb)) return fail("tp2_p2p gdn: norm D2H failed");
            if (!upload_both(ls.off0_nm, ls.off1_nm, h_src.data(), h_src.data(), nb))
                return fail("tp2_p2p gdn: norm H2D failed");
        }

        {
            uint8_t* b0 = static_cast<uint8_t*>(arena0);
            w0[gi].zero_copy = ls.zc0;
            w0[gi].qkv_type  = ls.wqkv->native_type;
            w0[gi].gate_type = ls.wg->native_type;
            w0[gi].out_type  = ls.wout->native_type;
            w0[gi].w_qkv   = ls.zc0 ? ls.wqkv->native_data : (b0 + ls.off0_qkv);
            w0[gi].w_gate  = ls.zc0 ? ls.wg->native_data   : (b0 + ls.off0_gate);
            w0[gi].w_out   = ls.zc0 ? ls.wout->native_data : (b0 + ls.off0_out);
            w0[gi].w_alpha = reinterpret_cast<const uint16_t*>(b0 + ls.off0_wa);
            w0[gi].w_beta  = reinterpret_cast<const uint16_t*>(b0 + ls.off0_wb);
            w0[gi].w_conv  = reinterpret_cast<const float*>(b0 + ls.off0_wc);
            w0[gi].dt      = reinterpret_cast<const float*>(b0 + ls.off0_dt);
            w0[gi].ssm_a   = reinterpret_cast<const float*>(b0 + ls.off0_sa);
            w0[gi].norm    = reinterpret_cast<const float*>(b0 + ls.off0_nm);
        }
        {
            uint8_t* b1 = static_cast<uint8_t*>(arena1);
            w1[gi].zero_copy = false;
            w1[gi].qkv_type  = ls.wqkv->native_type;
            w1[gi].gate_type = ls.wg->native_type;
            w1[gi].out_type  = ls.wout->native_type;
            w1[gi].w_qkv   = b1 + ls.off1_qkv;
            w1[gi].w_gate  = b1 + ls.off1_gate;
            w1[gi].w_out   = b1 + ls.off1_out;
            w1[gi].w_alpha = reinterpret_cast<const uint16_t*>(b1 + ls.off1_wa);
            w1[gi].w_beta  = reinterpret_cast<const uint16_t*>(b1 + ls.off1_wb);
            w1[gi].w_conv  = reinterpret_cast<const float*>(b1 + ls.off1_wc);
            w1[gi].dt      = reinterpret_cast<const float*>(b1 + ls.off1_dt);
            w1[gi].ssm_a   = reinterpret_cast<const float*>(b1 + ls.off1_sa);
            w1[gi].norm    = reinterpret_cast<const float*>(b1 + ls.off1_nm);
        }
    }

    auto& st = gdn_store();
    st.dev0 = dev0;
    st.dev1 = dev1;
    st.arena0 = arena0;
    st.arena1 = arena1;
    st.w0 = std::move(w0);
    st.w1 = std::move(w1);
    st.ready = true;
    std::fprintf(stderr, "strata tp2_p2p: GDN TP=2 weights sharded: %zu layers, %.1f MiB on dev%d (zero-copy) + %.1f MiB on dev%d\n",
                 st.w0.size(), (double) total_dev0 / 1048576.0, dev0, (double) total_dev1 / 1048576.0, dev1);
    return true;
#endif
}

Tp2P2p::~Tp2P2p() {
    close();
}

void Tp2P2p::close() {
    if (!active_) return;
#if defined(STRATA_USE_HIP)
    {
        const OnDevice on1(dev1_);
        if (stream1_) { (void) hipStreamSynchronize(stream1_); (void) hipStreamDestroy(stream1_); stream1_ = nullptr; }
        auto f1 = [](auto*& p) { if (p) { (void) hipFree(p); p = nullptr; } };
        f1(d1_seq_); f1(d1_flag_); f1(d1_done_cnt_); f1(d1_xq_); f1(d1_xq_cached_); f1(d1_head_logits_); f1(d1_mmvq_out_);
        f1(d1_gdn_state_); f1(d1_gdn_xm_); f1(d1_gdn_xm_cached_); f1(d1_gdn_qkv_L_); f1(d1_gdn_h_L_);
        f1(d1_gdn_gate_L_); f1(d1_gdn_beta_L_); f1(d1_gdn_z_); f1(d1_gdn_y_);
        f1(d1_gdn_xq_out_); f1(d1_gdn_bo_); f1(d1_commit_);
        f1(d1_sh_xm_); f1(d1_sh_xm_cached_); f1(d1_sh_gate_); f1(d1_sh_up_); f1(d1_sh_g_);
        f1(d1_sh_out_); f1(d1_sh_xq_); f1(d1_sh_xil_); f1(d1_qsa_q1_);
        f1(d1_hc_lo_q_); f1(d1_hc_lo_d_);
        if (h1_commit_) { (void) hipHostFree(h1_commit_); h1_commit_ = nullptr; m1_commit_ = nullptr; }
    }
    {
        const OnDevice on0(dev0_);
        auto f0 = [](auto*& p) { if (p) { (void) hipFree(p); p = nullptr; } };
        f0(d0_seq_); f0(d0_flag_); f0(d0_head_logits_); f0(d0_head_half0_);
        f0(d0_part_recv_); f0(d0_mmvq_half0_); f0(d0_mmvq_recv_);
        f0(d0_gdn_state_); f0(d0_gdn_xfer_); f0(d0_sh_recv_);
        f0(d0_qfull_); f0(d0_qfull_part0_);
        f0(d0_hc_lo_q_); f0(d0_hc_lo_d_); f0(d0_hc_rs_); f0(d0_hc_sig_);
    }
#endif
    ops_.clear();
    gdn_active_ = false;
    shared_active_ = false;
    qsa_active_ = false;
    hc_active_ = false;
    active_ = false;
}

bool Tp2P2p::init(int dev0, int dev1, int64_t n_embd, int64_t n_vocab, int64_t n_out0, int64_t n_out1, int max_t, std::string& err) {
    close();
#if !defined(STRATA_USE_HIP)
    (void) dev0; (void) dev1; (void) n_embd; (void) n_vocab; (void) n_out0; (void) n_out1; (void) max_t;
    err = "tp2_p2p: HIP only";
    return false;
#else
    if (dev1 < 0 || dev1 == dev0) {
        err = "tp2_p2p: invalid peer device";
        return false;
    }
    int can01 = 0, can10 = 0;
    if (hipDeviceCanAccessPeer(&can01, dev0, dev1) != hipSuccess || !can01 ||
        hipDeviceCanAccessPeer(&can10, dev1, dev0) != hipSuccess || !can10) {
        err = "tp2_p2p: P2P not supported between dev0 and dev1";
        return false;
    }
    {
        const OnDevice on0(dev0);
        hipError_t e = hipDeviceEnablePeerAccess(dev1, 0);
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {
            err = std::string("tp2_p2p: enable peer 0->1: ") + hipGetErrorString(e);
            return false;
        }
        (void) hipGetLastError();
    }
    {
        const OnDevice on1(dev1);
        hipError_t e = hipDeviceEnablePeerAccess(dev0, 0);
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {
            err = std::string("tp2_p2p: enable peer 1->0: ") + hipGetErrorString(e);
            return false;
        }
        (void) hipGetLastError();
    }

    dev0_ = dev0;
    dev1_ = dev1;
    max_t_ = max_t;
    n_embd_ = (int) n_embd;

    const int64_t max_in = std::max<int64_t>(n_embd, kMaxDenseIn);
    const size_t xq_bytes = (size_t) max_t * (size_t) (max_in / 32) * 36;
    const size_t hl_bytes = ((size_t) max_t * (size_t) n_vocab + 4u) * sizeof(float);
    const size_t h0_bytes = ((size_t) max_t * (size_t) n_out0 + 4u) * sizeof(float);
    const size_t h1_bytes = ((size_t) max_t * (size_t) n_out1 + 4u) * sizeof(float);
    const size_t part_bytes = (size_t) max_t * (size_t) n_embd * sizeof(float);
    const size_t mmvq_bytes = (size_t) max_t * (size_t) kMaxDenseOutHalf * sizeof(float);

    {
        const OnDevice on0(dev0_);
        if (hipMalloc((void**) &d0_seq_, 64) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d0_flag_, 64, hipDeviceMallocUncached) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d0_head_logits_, hl_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMalloc((void**) &d0_head_half0_, h0_bytes) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d0_part_recv_, part_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMalloc((void**) &d0_mmvq_half0_, mmvq_bytes) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d0_mmvq_recv_, mmvq_bytes, hipDeviceMallocUncached) != hipSuccess) {
            close();
            err = "tp2_p2p: GPU0 allocation failed";
            return false;
        }
        (void) hipMemset(d0_seq_, 0, 64);
        (void) hipMemset(d0_flag_, 0, 64);
    }
    {
        const OnDevice on1(dev1_);
        if (hipStreamCreateWithFlags(&stream1_, hipStreamNonBlocking) != hipSuccess ||
            hipMalloc((void**) &d1_seq_, 64) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d1_flag_, 64, hipDeviceMallocUncached) != hipSuccess ||
            hipMalloc((void**) &d1_done_cnt_, 64) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d1_xq_, xq_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMalloc((void**) &d1_xq_cached_, xq_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_head_logits_, h1_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_mmvq_out_, mmvq_bytes) != hipSuccess) {
            close();
            err = "tp2_p2p: GPU1 allocation failed";
            return false;
        }
        (void) hipMemset(d1_seq_, 0, 64);
        (void) hipMemset(d1_flag_, 0, 64);
        (void) hipMemset(d1_done_cnt_, 0, 64);
    }

    active_ = true;
    std::fprintf(stderr, "strata tp2_p2p: RDNA4 2GPU P2P TP=2 active (dev%d <-> dev%d, head %lld+%lld)\n",
                 dev0_, dev1_, (long long) n_out0, (long long) n_out1);
    return true;
#endif
}

bool Tp2P2p::init_gdn(const ModelGeometry& g, int max_t, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) max_t; (void) err;
    return false;
#else
    if (!active_ || !gdn_env_enabled() || !gdn_store().ready) return false;
    auto& st = gdn_store();
    if (st.dev0 != dev0_ || st.dev1 != dev1_) return false;
    const int n_gdn = (int) st.w0.size();
    if (n_gdn <= 0) return false;

    gdn_n_layers_ = n_gdn;
    gdn_hk_ = (int) g.ssm_k_heads;
    gdn_hv_ = (int) g.ssm_v_heads;
    gdn_c_ = (int) g.ssm_conv_channels;
    gdn_hk_half_ = gdn_hk_ / 2;
    gdn_hv_half_ = gdn_hv_ / 2;
    gdn_c_half_ = gdn_c_ / 2;
    gdn_zv_half_ = (int) g.ssm_value_dim / 2;
    gdn_floats_full_ = (uint64_t) kGdnS * (uint64_t) gdn_hv_ * (uint64_t) kGdnS +
                       (uint64_t) gdn_c_ * (uint64_t) (g.ssm_d_conv - 1);
    gdn_floats_half_ = (uint64_t) kGdnS * (uint64_t) gdn_hv_half_ * (uint64_t) kGdnS +
                       (uint64_t) gdn_c_half_ * (uint64_t) (g.ssm_d_conv - 1);

    const size_t state_bytes = (size_t) n_gdn * (size_t) gdn_floats_half_ * sizeof(float);
    const size_t xfer_bytes = (size_t) gdn_floats_half_ * sizeof(float);
    const size_t qkv_L_bytes = (size_t) n_gdn * (size_t) max_t * (size_t) gdn_c_half_ * sizeof(float);
    const size_t gb_L_bytes = (size_t) n_gdn * (size_t) max_t * (size_t) gdn_hv_half_ * sizeof(float);
    const size_t z_bytes = (size_t) max_t * (size_t) gdn_zv_half_ * sizeof(float);
    const size_t xq_out_bytes = (size_t) max_t * (size_t) (gdn_zv_half_ / 32) * 36;
    const size_t xm_bytes = (size_t) max_t * (size_t) n_embd_ * sizeof(float);

    {
        const OnDevice on0(dev0_);
        if (hipMalloc((void**) &d0_gdn_state_, state_bytes) != hipSuccess ||
            hipMalloc((void**) &d0_gdn_xfer_, xfer_bytes) != hipSuccess) {
            err = "tp2_p2p gdn: GPU0 state alloc failed";
            return false;
        }
        (void) hipMemset(d0_gdn_state_, 0, state_bytes);
    }
    {
        const OnDevice on1(dev1_);
        if (hipMalloc((void**) &d1_gdn_state_, state_bytes) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d1_gdn_xm_, xm_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_xm_cached_, xm_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_qkv_L_, qkv_L_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_h_L_, qkv_L_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_gate_L_, gb_L_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_beta_L_, gb_L_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_z_, z_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_y_, z_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_xq_out_, xq_out_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_gdn_bo_, xm_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_commit_, 16) != hipSuccess ||
            hipHostMalloc((void**) &h1_commit_, 16, hipHostMallocMapped) != hipSuccess ||
            hipHostGetDevicePointer((void**) &m1_commit_, h1_commit_, 0) != hipSuccess) {
            err = "tp2_p2p gdn: GPU1 buffer alloc failed";
            return false;
        }
        (void) hipMemset(d1_gdn_state_, 0, state_bytes);
        (void) hipMemset(d1_commit_, 0, 16);
        std::memset(h1_commit_, 0, 16);
    }

    gdn_active_ = true;
    std::fprintf(stderr, "strata tp2_p2p: GDN 36-layer whole-layer TP=2 active (HK=%d+%d, HV=%d+%d, state %.1f MiB/GPU)\n",
                 gdn_hk_half_, gdn_hk_half_, gdn_hv_half_, gdn_hv_half_, (double) state_bytes / 1048576.0);
    return true;
#endif
}

bool Tp2P2p::init_shared(const ModelGeometry& g, int max_t, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) max_t;
    err = "tp2_p2p shared: HIP only";
    return false;
#else
    if (!active_ || !shared_env_enabled() || !shared_weights_ready()) return false;
    if (shared_active_) return true;
    sh_n_ff_ = (int) g.n_ff;
    const size_t xm_bytes = (size_t) max_t * (size_t) n_embd_ * sizeof(float);
    const size_t ff_bytes = (size_t) max_t * (size_t) sh_n_ff_ * sizeof(float);
    const size_t xq_bytes = (size_t) max_t * (size_t) (n_embd_ / 32) * 36;
    {
        const OnDevice on0(dev0_);
        if (hipExtMallocWithFlags((void**) &d0_sh_recv_, xm_bytes, hipDeviceMallocUncached) != hipSuccess) {
            err = "tp2_p2p shared: GPU0 d0_sh_recv_ alloc failed";
            return false;
        }
        (void) hipMemset(d0_sh_recv_, 0, xm_bytes);
    }
    {
        const OnDevice on1(dev1_);
        if (hipExtMallocWithFlags((void**) &d1_sh_xm_, xm_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMalloc((void**) &d1_sh_xm_cached_, xm_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_sh_gate_, ff_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_sh_up_, ff_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_sh_g_, (size_t) (max_t + 4) * sizeof(float)) != hipSuccess ||
            hipMalloc((void**) &d1_sh_out_, xm_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_sh_xq_, xq_bytes) != hipSuccess ||
            hipMalloc((void**) &d1_sh_xil_, xq_bytes) != hipSuccess) {
            err = "tp2_p2p shared: GPU1 scratch alloc failed";
            return false;
        }
    }
    shared_active_ = true;
    std::fprintf(stderr, "strata tp2_p2p: Shared Expert 48-layer async GPU1 overlap active\n");
    return true;
#endif
}

void Tp2P2p::record_shared_launch_dev0(int layer, const float* xm_dev0, int n_tok, int lfuse, cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    const size_t xm_bytes = (size_t) n_tok * (size_t) n_embd_ * sizeof(float);
    tp2_push_bytes_signal_kernel<true><<<1, 256, 0, s0>>>(
        reinterpret_cast<const uint8_t*>(xm_dev0), reinterpret_cast<uint8_t*>(d1_sh_xm_),
        xm_bytes, d0_seq_, d1_flag_);
    Op op;
    op.kind = OpKind::SharedExpert;
    op.layer_idx = layer;
    op.ncols = n_tok;
    op.lfuse = lfuse;
    ops_.push_back(op);
#else
    (void) layer; (void) xm_dev0; (void) n_tok; (void) lfuse; (void) s0;
#endif
}

void Tp2P2p::record_shared_wait_dev0(cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    tp2_wait_flag_kernel<false><<<1, 1, 0, s0>>>(d0_seq_, d0_flag_);
#else
    (void) s0;
#endif
}

bool Tp2P2p::init_qsa(const ModelGeometry& g, int max_t, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) max_t;
    err = "tp2_p2p qsa: HIP only";
    return false;
#else
    if (!active_ || !qsa_env_enabled() || !qsa_weights_ready()) return false;
    if (qsa_active_) return true;
    const auto& w0 = qsa_store().w1[0];
    qsa_q_out0_ = w0.q_out0;
    qsa_q_out1_ = w0.q_out1;
    qsa_q_total_ = w0.q_total;
    const size_t full_bytes  = (size_t) max_t * (size_t) qsa_q_total_ * sizeof(float);
    const size_t part0_bytes = (size_t) max_t * (size_t) qsa_q_out0_ * sizeof(float);
    const size_t part1_bytes = (size_t) max_t * (size_t) qsa_q_out1_ * sizeof(float);
    {
        const OnDevice on0(dev0_);
        if (hipExtMallocWithFlags((void**) &d0_qfull_, full_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipMalloc((void**) &d0_qfull_part0_, part0_bytes) != hipSuccess) {
            err = "tp2_p2p qsa: GPU0 qfull alloc failed";
            return false;
        }
        (void) hipMemset(d0_qfull_, 0, full_bytes);
    }
    {
        const OnDevice on1(dev1_);
        if (hipMalloc((void**) &d1_qsa_q1_, part1_bytes) != hipSuccess) {
            err = "tp2_p2p qsa: GPU1 q1 alloc failed";
            return false;
        }
    }
    qsa_active_ = true;
    std::fprintf(stderr, "strata tp2_p2p: QSA 12-layer attn_q asymmetric overlap active (%d on GPU0 + %d on GPU1)\n",
                 qsa_q_out0_, qsa_q_out1_);
    return true;
#endif
}

void Tp2P2p::record_qsa_q_launch_dev0(int qi, const void* xq_dev0, int n_tok, cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    const size_t xq_bytes = (size_t) n_tok * (size_t) (n_embd_ / 32) * 36;
    tp2_push_bytes_signal_kernel<true><<<1, 256, 0, s0>>>(
        static_cast<const uint8_t*>(xq_dev0), d1_xq_, xq_bytes, d0_seq_, d1_flag_);
    Op op;
    op.kind = OpKind::QsaQProj;
    op.layer_idx = qi;
    op.ncols = n_tok;
    ops_.push_back(op);
#else
    (void) qi; (void) xq_dev0; (void) n_tok; (void) s0;
#endif
}

void Tp2P2p::record_qsa_q_finish_dev0(int qi, int q_type, const void* w_q0, const void* xq_dev0, int n_tok, cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    (void) qi;
    if (n_tok == 1) {
        strata::kernels::native_mmvq(q_type, w_q0, xq_dev0, d0_qfull_, n_embd_, qsa_q_out0_, 1, s0);
    } else {
        strata::kernels::native_mmvq(q_type, w_q0, xq_dev0, d0_qfull_part0_, n_embd_, qsa_q_out0_, n_tok, s0);
        tp2_copy_rows_f4_kernel<<<16, 256, 0, s0>>>(
            d0_qfull_part0_, d0_qfull_, n_tok, qsa_q_out0_ / 4, qsa_q_total_ / 4, 0);
    }
    tp2_wait_flag_kernel<false><<<1, 1, 0, s0>>>(d0_seq_, d0_flag_);
#else
    (void) qi; (void) q_type; (void) w_q0; (void) xq_dev0; (void) n_tok; (void) s0;
#endif
}

bool Tp2P2p::init_hc(const ModelGeometry& g, int max_t, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) g; (void) max_t;
    err = "tp2_p2p hc: HIP only";
    return false;
#else
    if (!active_ || !hc_env_enabled() || !hc_weights_ready()) return false;
    if (hc_active_) return true;
    hc_streams_ = (int) g.hc;
    hc_lr_ = (int) g.hc_lr;
    const size_t lo_q_bytes = (size_t) max_t * (size_t) hc_lr_;
    const size_t lo_d_bytes = (size_t) max_t * (size_t) (hc_lr_ / 32) * sizeof(float);
    const size_t rs_bytes   = (size_t) max_t * (size_t) hc_streams_ * sizeof(float);
    const size_t sig_bytes  = (size_t) max_t * (size_t) hc_streams_ * (size_t) (n_embd_ / 2) * sizeof(uint16_t);
    {
        const OnDevice on0(dev0_);
        if (hipMalloc((void**) &d0_hc_lo_q_, lo_q_bytes) != hipSuccess ||
            hipMalloc((void**) &d0_hc_lo_d_, lo_d_bytes) != hipSuccess ||
            hipMalloc((void**) &d0_hc_rs_, rs_bytes) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d0_hc_sig_, sig_bytes, hipDeviceMallocUncached) != hipSuccess) {
            err = "tp2_p2p hc: GPU0 buffer alloc failed";
            return false;
        }
    }
    {
        const OnDevice on1(dev1_);
        if (hipExtMallocWithFlags((void**) &d1_hc_lo_q_, lo_q_bytes, hipDeviceMallocUncached) != hipSuccess ||
            hipExtMallocWithFlags((void**) &d1_hc_lo_d_, lo_d_bytes, hipDeviceMallocUncached) != hipSuccess) {
            err = "tp2_p2p hc: GPU1 buffer alloc failed";
            return false;
        }
    }
    hc_active_ = true;
    std::fprintf(stderr, "strata tp2_p2p: HC 48x2-layer hc_up 50/50 TP=2 active (d=0..%d GPU0 + d=%d..%d GPU1)\n",
                 n_embd_ / 2 - 1, n_embd_ / 2, n_embd_ - 1);
    return true;
#endif
}

bool Tp2P2p::record_hc_dev0(int layer, int half, const void* fa_ptr, int n_tok, float* xn_scratch, cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    const auto* fa = static_cast<const strata::kernels::FusedGrArgs*>(fa_ptr);
    // 1. Down projection on GPU0 (existing fastest kernel)
    strata::kernels::fused_gr_q8_down_only(fa, n_tok, xn_scratch, s0);
    // 2. Single-CTA lo reduction + Q8 quantization + coalesced P2P push to GPU1 + signal
    strata::kernels::fused_gr_q8_reduce_lo_p2p(
        fa, n_tok, xn_scratch,
        d0_hc_lo_q_, d0_hc_lo_d_, d0_hc_rs_,
        d1_hc_lo_q_, d1_hc_lo_d_,
        d0_seq_, d1_flag_, s0);
    Op op;
    op.kind = OpKind::HcUp;
    op.layer_idx = layer;
    op.gdn_idx = half;
    op.ncols = n_tok;
    ops_.push_back(op);
    // 3. GPU0 computes half0 (d=0..N/2-1) in parallel with GPU1 computing half1 (d=N/2..N-1)
    strata::kernels::fused_gr_q8_up_half0(fa, n_tok, d0_hc_lo_q_, d0_hc_lo_d_, d0_hc_rs_, s0);
    // 4. Wait for GPU1 FP16 sigmoid(W_up_half1 @ lo) and apply R_out + mixed + q8_mixed on GPU0
    tp2_wait_flag_kernel<false><<<1, 1, 0, s0>>>(d0_seq_, d0_flag_);
    strata::kernels::fused_gr_q8_up_finish_half1(fa, n_tok, d0_hc_sig_, d0_hc_rs_, s0);
    return fa[0].q8_mixed != nullptr;
#else
    (void) layer; (void) half; (void) fa_ptr; (void) n_tok; (void) xn_scratch; (void) s0;
    return false;
#endif
}

bool Tp2P2p::sync_gdn_from_ss(const float* ss_gdn_state_dev0, cudaStream_t s0, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) ss_gdn_state_dev0; (void) s0; (void) err;
    return true;
#else
    if (!gdn_active_) return true;
    const OnDevice on0(dev0_);
    const size_t layer_bytes = (size_t) gdn_floats_half_ * sizeof(float);
    for (int gi = 0; gi < gdn_n_layers_; ++gi) {
        float* full_l = const_cast<float*>(ss_gdn_state_dev0) + (size_t) gi * gdn_floats_full_;
        float* s0_l = d0_gdn_state_ + (size_t) gi * gdn_floats_half_;
        float* s1_l = d1_gdn_state_ + (size_t) gi * gdn_floats_half_;
        gdn_state_repack_layer_kernel<true><<<128, 256, 0, s0>>>(full_l, s0_l, gdn_hk_, gdn_hv_, gdn_c_, 0);
        gdn_state_repack_layer_kernel<true><<<128, 256, 0, s0>>>(full_l, d0_gdn_xfer_, gdn_hk_, gdn_hv_, gdn_c_, 1);
        const hipError_t pe = hipMemcpyPeerAsync(s1_l, dev1_, d0_gdn_xfer_, dev0_, layer_bytes, s0);
        if (pe != hipSuccess) {
            err = std::string("tp2_p2p gdn: sync_from_ss peer copy: ") + hipGetErrorString(pe);
            return false;
        }
    }
    const hipError_t se = hipStreamSynchronize(s0);
    if (se != hipSuccess) {
        err = std::string("tp2_p2p gdn: sync_from_ss sync: ") + hipGetErrorString(se);
        return false;
    }
    return true;
#endif
}

bool Tp2P2p::sync_gdn_to_ss(float* ss_gdn_state_dev0, cudaStream_t s0, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) ss_gdn_state_dev0; (void) s0; (void) err;
    return true;
#else
    if (!gdn_active_) return true;
    sync_peer();
    const OnDevice on0(dev0_);
    const size_t layer_bytes = (size_t) gdn_floats_half_ * sizeof(float);
    for (int gi = 0; gi < gdn_n_layers_; ++gi) {
        float* full_l = ss_gdn_state_dev0 + (size_t) gi * gdn_floats_full_;
        float* s0_l = d0_gdn_state_ + (size_t) gi * gdn_floats_half_;
        float* s1_l = d1_gdn_state_ + (size_t) gi * gdn_floats_half_;
        gdn_state_repack_layer_kernel<false><<<128, 256, 0, s0>>>(full_l, s0_l, gdn_hk_, gdn_hv_, gdn_c_, 0);
        const hipError_t pe = hipMemcpyPeerAsync(d0_gdn_xfer_, dev0_, s1_l, dev1_, layer_bytes, s0);
        if (pe != hipSuccess) {
            err = std::string("tp2_p2p gdn: sync_to_ss peer copy: ") + hipGetErrorString(pe);
            return false;
        }
        gdn_state_repack_layer_kernel<false><<<128, 256, 0, s0>>>(full_l, d0_gdn_xfer_, gdn_hk_, gdn_hv_, gdn_c_, 1);
    }
    const hipError_t se = hipStreamSynchronize(s0);
    if (se != hipSuccess) {
        err = std::string("tp2_p2p gdn: sync_to_ss sync: ") + hipGetErrorString(se);
        return false;
    }
    return true;
#endif
}

void Tp2P2p::record_gdn_layer_dev0(int gi, const float* xm_dev0, const void* xq_dev0,
                                   float* qkv0, float* h0, float* gate0, float* beta0,
                                   float* z0, float* y0, void* xq_out0, float* bo_dev0,
                                   int n_tok, float eps, bool qfuse_out, cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    const GdnTp2ShardWeights& w = gdn_store().w0[(size_t) gi];
    const size_t xm_bytes = (size_t) n_tok * (size_t) n_embd_ * sizeof(float);
    const size_t xq_bytes = (size_t) n_tok * (size_t) (n_embd_ / 32) * 36;

    // 1. Push xm + xq to GPU1 and wake GPU1
    tp2_push_xm_xq_signal_kernel<<<1, 256, 0, s0>>>(
        reinterpret_cast<const uint8_t*>(xm_dev0), reinterpret_cast<uint8_t*>(d1_gdn_xm_), xm_bytes,
        static_cast<const uint8_t*>(xq_dev0), d1_xq_, xq_bytes, d0_seq_, d1_flag_);

    // 2. GPU0 local GDN half (HK/2, HV/2, C/2, ZV/2)
    float* state0 = d0_gdn_state_ + (size_t) gi * gdn_floats_half_;
    float* conv0 = state0 + (uint64_t) kGdnS * (uint64_t) gdn_hv_half_ * (uint64_t) kGdnS;

    const int qk_chunk = gdn_hk_half_ * kGdnS;
    if (w.zero_copy) {
        strata::kernels::native_mmvq_gdn_row_shard0(w.qkv_type, w.w_qkv, xq_dev0, qkv0, n_embd_, gdn_c_half_, qk_chunk, n_tok, s0);
    } else {
        strata::kernels::native_mmvq(w.qkv_type, w.w_qkv, xq_dev0, qkv0, n_embd_, gdn_c_half_, n_tok, s0);
    }
    strata::kernels::gdn_conv_ab_multi(conv0, qkv0, w.w_conv, h0, gdn_c_half_, 2 * gdn_hk_half_, eps,
                                       n_tok, 0, false, xm_dev0, w.w_alpha, w.w_beta, w.dt, w.ssm_a,
                                       gate0, beta0, n_embd_, gdn_hv_half_, s0);
    if (w.zero_copy) {
        strata::kernels::native_mmvq_gdn_row_shard0(w.gate_type, w.w_gate, xq_dev0, z0, n_embd_, gdn_zv_half_, qk_chunk, n_tok, s0);
    } else {
        strata::kernels::native_mmvq(w.gate_type, w.w_gate, xq_dev0, z0, n_embd_, gdn_zv_half_, n_tok, s0);
    }
    strata::kernels::gdn_step_norm_multi(state0, h0, gdn_c_half_, gate0, beta0, z0, w.norm, eps, y0,
                                         gdn_hk_half_, gdn_hv_half_, n_tok, nullptr, s0, 0,
                                         qfuse_out ? xq_out0 : nullptr);
    if (!qfuse_out) {
        strata::kernels::native_quantize_q8_1(y0, xq_out0, gdn_zv_half_, n_tok, s0);
    }
    if (w.zero_copy) {
        strata::kernels::native_mmvq_gdn_col_shard0(w.out_type, w.w_out, xq_out0, bo_dev0, gdn_zv_half_, n_embd_, qk_chunk, n_tok, s0);
    } else {
        strata::kernels::native_mmvq(w.out_type, w.w_out, xq_out0, bo_dev0, gdn_zv_half_, n_embd_, n_tok, s0);
    }

    // 3. Wait for GPU1 partial bo and add into bo_dev0
    tp2_wait_and_add_f4_kernel<<<1, 256, 0, s0>>>(
        d0_seq_, d0_flag_, bo_dev0, d0_part_recv_, (n_tok * n_embd_) / 4);

    Op op;
    op.kind = OpKind::GdnLayer;
    op.gdn_idx = gi;
    op.ncols = n_tok;
    op.eps = eps;
    op.qfuse_out = qfuse_out;
    ops_.push_back(op);
#else
    (void) gi; (void) xm_dev0; (void) xq_dev0; (void) qkv0; (void) h0; (void) gate0; (void) beta0;
    (void) z0; (void) y0; (void) xq_out0; (void) bo_dev0; (void) n_tok; (void) eps; (void) qfuse_out; (void) s0;
#endif
}

void Tp2P2p::record_head_chunk_dev0(int type, const void* w_dev0, const void* w_peer,
                                    const void* xq_dev0, float* hl_dev0,
                                    int n_in, int n_out0, int n_out1, int n_vocab, int ncols,
                                    cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    const size_t xq_bytes = (size_t) ncols * (size_t) (n_in / 32) * 36;
    tp2_push_bytes_signal_kernel<true><<<1, 256, 0, s0>>>(
        static_cast<const uint8_t*>(xq_dev0), d1_xq_, xq_bytes, d0_seq_, d1_flag_);

    if (ncols == 1) {
        strata::kernels::native_mmvq(type, w_dev0, xq_dev0, hl_dev0, n_in, n_out0, 1, s0);
    } else {
        strata::kernels::native_mmvq(type, w_dev0, xq_dev0, d0_head_half0_, n_in, n_out0, ncols, s0);
        tp2_copy_rows_f4_kernel<<<64, 256, 0, s0>>>(
            d0_head_half0_, hl_dev0, ncols, n_out0 / 4, n_vocab / 4, 0);
    }

    tp2_wait_flag_kernel<false><<<1, 1, 0, s0>>>(d0_seq_, d0_flag_);

    Op op;
    op.kind = OpKind::HeadChunk;
    op.type = type;
    op.w_peer = w_peer;
    op.dst_dev0 = hl_dev0;
    op.n_in = n_in;
    op.n_out1 = n_out1;
    op.dst_stride = n_vocab;
    op.dst_col_off = n_out0;
    op.ncols = ncols;
    ops_.push_back(op);
#else
    (void) type; (void) w_dev0; (void) w_peer; (void) xq_dev0; (void) hl_dev0;
    (void) n_in; (void) n_out0; (void) n_out1; (void) n_vocab; (void) ncols; (void) s0;
#endif
}

void Tp2P2p::record_mmvq_dev0(int type, const void* w_dev0, const void* w_peer,
                              const void* xq_dev0, float* dst_dev0,
                              int n_in, int n_out0, int n_out1, int ncols,
                              cudaStream_t s0) {
#if defined(STRATA_USE_HIP)
    const size_t xq_bytes = (size_t) ncols * (size_t) (n_in / 32) * 36;
    tp2_push_bytes_signal_kernel<true><<<1, 256, 0, s0>>>(
        static_cast<const uint8_t*>(xq_dev0), d1_xq_, xq_bytes, d0_seq_, d1_flag_);

    float* half0_dst = (ncols == 1) ? dst_dev0 : d0_mmvq_half0_;
    strata::kernels::native_mmvq(type, w_dev0, xq_dev0, half0_dst, n_in, n_out0, ncols, s0);

    tp2_wait_and_merge_f4_kernel<<<1, 256, 0, s0>>>(
        d0_seq_, d0_flag_, d0_mmvq_half0_, d0_mmvq_recv_, dst_dev0, ncols, n_out0 / 4, n_out1 / 4);

    Op op;
    op.kind = OpKind::DenseMmvq;
    op.type = type;
    op.w_peer = w_peer;
    op.dst_dev0 = nullptr;
    op.n_in = n_in;
    op.n_out1 = n_out1;
    op.dst_stride = n_out0 + n_out1;
    op.dst_col_off = n_out0;
    op.ncols = ncols;
    ops_.push_back(op);
#else
    (void) type; (void) w_dev0; (void) w_peer; (void) xq_dev0; (void) dst_dev0;
    (void) n_in; (void) n_out0; (void) n_out1; (void) ncols; (void) s0;
#endif
}

bool Tp2P2p::capture_peer_graph(cudaGraphExec_t& out_exec, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) out_exec;
    err = "tp2_p2p: HIP only";
    return false;
#else
    if (!active_ || ops_.empty()) return true;
    const OnDevice on1(dev1_);
    if (hipStreamBeginCapture(stream1_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        err = "tp2_p2p: GPU1 begin capture failed";
        return false;
    }
    try {
        const bool cache_rx = [] {
            const char* v = std::getenv("STRATA_TP2_CACHE_RX");
            return v != nullptr && v[0] == '1';
        }();
        for (const Op& op : ops_) {
            if (op.kind == OpKind::HeadChunk) {
                const uint8_t* xq_in = d1_xq_;
                if (cache_rx) {
                    const size_t xq_bytes = (size_t) op.ncols * (size_t) (op.n_in / 32) * 36;
                    tp2_wait_copy1_cached_kernel<<<1, 256, 0, stream1_>>>(d1_seq_, d1_flag_, d1_xq_, d1_xq_cached_, xq_bytes);
                    xq_in = d1_xq_cached_;
                } else {
                    tp2_wait_flag_kernel<true><<<1, 1, 0, stream1_>>>(d1_seq_, d1_flag_);
                }
                strata::kernels::native_mmvq(op.type, op.w_peer, xq_in, d1_head_logits_,
                                             op.n_in, op.n_out1, op.ncols, stream1_);
                const int cols4 = (op.ncols == 1) ? ((op.n_out1 + 3) / 4) : (op.n_out1 / 4);
                tp2_scatter_rows_signal_kernel<<<64, 256, 0, stream1_>>>(
                    d1_head_logits_, op.dst_dev0, op.ncols, cols4, op.dst_stride / 4, op.dst_col_off / 4,
                    d1_seq_, d1_done_cnt_, d0_flag_);
            } else if (op.kind == OpKind::DenseMmvq) {
                const uint8_t* xq_in = d1_xq_;
                if (cache_rx) {
                    const size_t xq_bytes = (size_t) op.ncols * (size_t) (op.n_in / 32) * 36;
                    tp2_wait_copy1_cached_kernel<<<1, 256, 0, stream1_>>>(d1_seq_, d1_flag_, d1_xq_, d1_xq_cached_, xq_bytes);
                    xq_in = d1_xq_cached_;
                } else {
                    tp2_wait_flag_kernel<true><<<1, 1, 0, stream1_>>>(d1_seq_, d1_flag_);
                }
                strata::kernels::native_mmvq(op.type, op.w_peer, xq_in, d1_mmvq_out_,
                                             op.n_in, op.n_out1, op.ncols, stream1_);
                const size_t out_bytes = (size_t) op.ncols * (size_t) op.n_out1 * sizeof(float);
                tp2_push_bytes_signal_kernel<false><<<1, 256, 0, stream1_>>>(
                    reinterpret_cast<const uint8_t*>(d1_mmvq_out_),
                    reinterpret_cast<uint8_t*>(d0_mmvq_recv_),
                    out_bytes, d1_seq_, d0_flag_);
            } else if (op.kind == OpKind::GdnLayer) {
                const int gi = op.gdn_idx;
                const int n_tok = op.ncols;
                const uint8_t* xq_in = d1_xq_;
                const float* xm_in = d1_gdn_xm_;
                if (cache_rx) {
                    const size_t xq_bytes = (size_t) n_tok * (size_t) (n_embd_ / 32) * 36;
                    const size_t xm_bytes = (size_t) n_tok * (size_t) n_embd_ * sizeof(float);
                    tp2_wait_copy2_cached_kernel<<<1, 256, 0, stream1_>>>(
                        d1_seq_, d1_flag_,
                        d1_xq_, d1_xq_cached_, xq_bytes,
                        reinterpret_cast<const uint8_t*>(d1_gdn_xm_),
                        reinterpret_cast<uint8_t*>(d1_gdn_xm_cached_), xm_bytes);
                    xq_in = d1_xq_cached_;
                    xm_in = d1_gdn_xm_cached_;
                } else {
                    tp2_wait_flag_kernel<true><<<1, 1, 0, stream1_>>>(d1_seq_, d1_flag_);
                }
                const GdnTp2ShardWeights& w = gdn_store().w1[(size_t) gi];
                float* state1 = d1_gdn_state_ + (size_t) gi * gdn_floats_half_;
                float* conv1 = state1 + (uint64_t) kGdnS * (uint64_t) gdn_hv_half_ * (uint64_t) kGdnS;
                float* qkv1 = d1_gdn_qkv_L_ + (size_t) gi * (size_t) max_t_ * (size_t) gdn_c_half_;
                float* h1   = d1_gdn_h_L_   + (size_t) gi * (size_t) max_t_ * (size_t) gdn_c_half_;
                float* g1   = d1_gdn_gate_L_ + (size_t) gi * (size_t) max_t_ * (size_t) gdn_hv_half_;
                float* b1   = d1_gdn_beta_L_ + (size_t) gi * (size_t) max_t_ * (size_t) gdn_hv_half_;

                strata::kernels::native_mmvq(w.qkv_type, w.w_qkv, xq_in, qkv1, n_embd_, gdn_c_half_, n_tok, stream1_);
                strata::kernels::gdn_conv_ab_multi(conv1, qkv1, w.w_conv, h1, gdn_c_half_, 2 * gdn_hk_half_, op.eps,
                                                   n_tok, 0, false, xm_in, w.w_alpha, w.w_beta, w.dt, w.ssm_a,
                                                   g1, b1, n_embd_, gdn_hv_half_, stream1_);
                strata::kernels::native_mmvq(w.gate_type, w.w_gate, xq_in, d1_gdn_z_, n_embd_, gdn_zv_half_, n_tok, stream1_);
                strata::kernels::gdn_step_norm_multi(state1, h1, gdn_c_half_, g1, b1, d1_gdn_z_, w.norm, op.eps,
                                                     d1_gdn_y_, gdn_hk_half_, gdn_hv_half_, n_tok, nullptr, stream1_,
                                                     0, op.qfuse_out ? (void*) d1_gdn_xq_out_ : nullptr);
                if (!op.qfuse_out) {
                    strata::kernels::native_quantize_q8_1(d1_gdn_y_, d1_gdn_xq_out_, gdn_zv_half_, n_tok, stream1_);
                }
                strata::kernels::native_mmvq(w.out_type, w.w_out, d1_gdn_xq_out_, d1_gdn_bo_,
                                             gdn_zv_half_, n_embd_, n_tok, stream1_);
                const size_t bo_bytes = (size_t) n_tok * (size_t) n_embd_ * sizeof(float);
                tp2_push_bytes_signal_kernel<false><<<1, 256, 0, stream1_>>>(
                    reinterpret_cast<const uint8_t*>(d1_gdn_bo_),
                    reinterpret_cast<uint8_t*>(d0_part_recv_),
                    bo_bytes, d1_seq_, d0_flag_);
            } else if (op.kind == OpKind::SharedExpert) {
                const float* xm_in = d1_sh_xm_;
                if (cache_rx) {
                    const size_t xm_bytes = (size_t) op.ncols * (size_t) n_embd_ * sizeof(float);
                    tp2_wait_copy1_cached_kernel<<<1, 256, 0, stream1_>>>(
                        d1_seq_, d1_flag_,
                        reinterpret_cast<const uint8_t*>(d1_sh_xm_),
                        reinterpret_cast<uint8_t*>(d1_sh_xm_cached_), xm_bytes);
                    xm_in = d1_sh_xm_cached_;
                } else {
                    tp2_wait_flag_kernel<true><<<1, 1, 0, stream1_>>>(d1_seq_, d1_flag_);
                }
                const SharedTp2Weights& sw = shared_store().w1[(size_t) op.layer_idx];
                strata::kernels::NativeSharedWeights nsw;
                nsw.gate_type = sw.gate_type; nsw.gate_data = sw.w_gate;
                nsw.up_type   = sw.up_type;   nsw.up_data   = sw.w_up;
                nsw.down_type = sw.down_type; nsw.down_data = sw.w_down;
                nsw.q8_1      = d1_sh_xq_;
                nsw.q8_1_il   = d1_sh_xil_;
                strata::kernels::shared_expert_multi(
                    op.ncols, xm_in, nullptr, nsw, sw.w_gate_inp,
                    d1_sh_gate_, d1_sh_up_, d1_sh_g_, d1_sh_out_,
                    n_embd_, sh_n_ff_, stream1_, nullptr, op.lfuse);
                const size_t out_bytes = (size_t) op.ncols * (size_t) n_embd_ * sizeof(float);
                tp2_push_bytes_signal_kernel<false><<<1, 256, 0, stream1_>>>(
                    reinterpret_cast<const uint8_t*>(d1_sh_out_),
                    reinterpret_cast<uint8_t*>(d0_sh_recv_),
                    out_bytes, d1_seq_, d0_flag_);
            } else if (op.kind == OpKind::HcUp) {
                tp2_wait_flag_kernel<true><<<1, 1, 0, stream1_>>>(d1_seq_, d1_flag_);
                const uint8_t* w_up1 = hc_store().w1[(size_t) op.layer_idx].w_up1[op.gdn_idx];
                strata::kernels::fused_gr_q8_up_peer1(
                    w_up1, op.ncols, d1_hc_lo_q_, d1_hc_lo_d_, d0_hc_sig_, stream1_);
                tp2_signal_only_kernel<<<1, 1, 0, stream1_>>>(d1_seq_, d0_flag_);
            } else if (op.kind == OpKind::QsaQProj) {
                const uint8_t* xq_in = d1_xq_;
                if (cache_rx) {
                    const size_t xq_bytes = (size_t) op.ncols * (size_t) (n_embd_ / 32) * 36;
                    tp2_wait_copy1_cached_kernel<<<1, 256, 0, stream1_>>>(d1_seq_, d1_flag_, d1_xq_, d1_xq_cached_, xq_bytes);
                    xq_in = d1_xq_cached_;
                } else {
                    tp2_wait_flag_kernel<true><<<1, 1, 0, stream1_>>>(d1_seq_, d1_flag_);
                }
                const QsaTp2Weights& qw = qsa_store().w1[(size_t) op.layer_idx];
                strata::kernels::native_mmvq(qw.q_type, qw.w_q1, xq_in, d1_qsa_q1_,
                                             n_embd_, qw.q_out1, op.ncols, stream1_);
                tp2_scatter_rows_signal_kernel<<<16, 256, 0, stream1_>>>(
                    d1_qsa_q1_, d0_qfull_, op.ncols, qw.q_out1 / 4, qw.q_total / 4, qw.q_out0 / 4,
                    d1_seq_, d1_done_cnt_, d0_flag_);
            }
        }
    } catch (const std::exception& e) {
        hipGraph_t g_tmp = nullptr;
        (void) hipStreamEndCapture(stream1_, &g_tmp);
        if (g_tmp) (void) hipGraphDestroy(g_tmp);
        err = std::string("tp2_p2p: peer capture exception: ") + e.what();
        return false;
    }
    hipGraph_t g1 = nullptr;
    const hipError_t ce = hipStreamEndCapture(stream1_, &g1);
    if (ce != hipSuccess) {
        err = std::string("tp2_p2p: GPU1 end capture: ") + hipGetErrorString(ce);
        return false;
    }
    if (out_exec != nullptr) {
        (void) hipGraphExecDestroy(out_exec);
        out_exec = nullptr;
    }
    const hipError_t ie = hipGraphInstantiate(&out_exec, g1, nullptr, nullptr, 0);
    (void) hipGraphDestroy(g1);
    if (ie != hipSuccess) {
        err = std::string("tp2_p2p: GPU1 graph instantiate: ") + hipGetErrorString(ie);
        return false;
    }
    return true;
#endif
}

bool Tp2P2p::launch_peer_graph(cudaGraphExec_t peer_exec, std::string& err) {
#if defined(STRATA_USE_HIP)
    if (!active_ || peer_exec == nullptr) return true;
    const OnDevice on1(dev1_);
    const hipError_t le = hipGraphLaunch(peer_exec, stream1_);
    if (le != hipSuccess) {
        err = std::string("tp2_p2p: GPU1 graph launch: ") + hipGetErrorString(le);
        return false;
    }
    return true;
#else
    (void) peer_exec; (void) err;
    return true;
#endif
}

bool Tp2P2p::capture_commit_peer_graph(cudaGraphExec_t& out_exec, std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) out_exec; (void) err;
    return true;
#else
    if (!gdn_active_) return true;
    if (out_exec != nullptr) return true;
    const OnDevice on1(dev1_);
    if (hipStreamBeginCapture(stream1_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        err = "tp2_p2p gdn: GPU1 commit begin capture failed";
        return false;
    }
    bool ok = true;
    try {
        tp2_copy_i32_1_kernel<<<1, 1, 0, stream1_>>>(d1_commit_, m1_commit_);
        const int64_t conv_off = (int64_t) kGdnS * (int64_t) gdn_hv_half_ * (int64_t) kGdnS;
        const bool batched = strata::kernels::gdn_commit_layers(
            d1_gdn_state_, (int64_t) gdn_floats_half_, conv_off,
            d1_gdn_qkv_L_, (int64_t) max_t_ * (int64_t) gdn_c_half_,
            d1_gdn_h_L_, (int64_t) max_t_ * (int64_t) gdn_c_half_,
            d1_gdn_gate_L_, d1_gdn_beta_L_, (int64_t) max_t_ * (int64_t) gdn_hv_half_,
            gdn_c_half_, gdn_hk_half_, gdn_hv_half_, max_t_, gdn_n_layers_, d1_commit_, stream1_);
        if (!batched) {
            err = "tp2_p2p gdn: gdn_commit_layers returned false on GPU1";
            ok = false;
        }
    } catch (const std::exception& e) {
        err = std::string("tp2_p2p gdn: commit capture exception: ") + e.what();
        ok = false;
    }
    hipGraph_t g1 = nullptr;
    const hipError_t ce = hipStreamEndCapture(stream1_, &g1);
    if (!ok) {
        if (g1) (void) hipGraphDestroy(g1);
        return false;
    }
    if (ce != hipSuccess) {
        if (g1) (void) hipGraphDestroy(g1);
        err = std::string("tp2_p2p gdn: GPU1 commit end capture: ") + hipGetErrorString(ce);
        return false;
    }
    const hipError_t ie = hipGraphInstantiate(&out_exec, g1, nullptr, nullptr, 0);
    (void) hipGraphDestroy(g1);
    if (ie != hipSuccess) {
        err = std::string("tp2_p2p gdn: GPU1 commit instantiate: ") + hipGetErrorString(ie);
        return false;
    }
    return true;
#endif
}

bool Tp2P2p::launch_commit_peer_graph(cudaGraphExec_t commit_exec, int n_keep, std::string& err) {
#if defined(STRATA_USE_HIP)
    if (!gdn_active_ || commit_exec == nullptr) return true;
    h1_commit_[0] = n_keep;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const OnDevice on1(dev1_);
    const hipError_t le = hipGraphLaunch(commit_exec, stream1_);
    if (le != hipSuccess) {
        err = std::string("tp2_p2p gdn: GPU1 commit launch: ") + hipGetErrorString(le);
        return false;
    }
    (void) hipStreamQuery(stream1_);
    return true;
#else
    (void) commit_exec; (void) n_keep; (void) err;
    return true;
#endif
}

void Tp2P2p::sync_peer() {
#if defined(STRATA_USE_HIP)
    if (!active_ || stream1_ == nullptr) return;
    const OnDevice on1(dev1_);
    (void) hipStreamSynchronize(stream1_);
#endif
}

}  // namespace strata::core
