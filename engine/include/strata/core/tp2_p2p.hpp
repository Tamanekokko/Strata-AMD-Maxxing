#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct ModelGeometry;
class WeightTable;

/// Per-layer QSA attn_q second-part weights (75% rows) mirrored on GPU1 for asymmetric overlap.
/// Per-layer Hyper-Connection hc_up second-half weights (d = N/2..N-1) mirrored on GPU1 for TP=2.
struct HcTp2Weights {
    const uint8_t* w_up1[2] = {nullptr, nullptr};  // [half=0: attn, 1: ffn], layout [HC][N/2][LR/32 * 34]
};

struct QsaTp2Weights {
    int q_type = -1;
    const void* w_q1 = nullptr;   // rows [q_out0 .. q_total) on GPU1
    int q_out0 = 0;               // 3072 (25% on GPU0)
    int q_out1 = 0;               // 9216 (75% on GPU1)
    int q_total = 0;              // 12288
};

/// Per-layer Shared Expert weights mirrored on GPU1 for async MoE overlap.
struct SharedTp2Weights {
    int gate_type = -1;
    int up_type = -1;
    int down_type = -1;
    const void* w_gate = nullptr;
    const void* w_up = nullptr;
    const void* w_down = nullptr;
    const uint16_t* w_gate_inp = nullptr;  // [N] BF16
};

/// Per-layer GDN weights sharded for one GPU (HK/2, HV/2, C/2, ZV/2).
struct GdnTp2ShardWeights {
    bool zero_copy = false;
    int qkv_type = -1;
    int gate_type = -1;
    int out_type = -1;
    const void* w_qkv = nullptr;       // [C/2, N]
    const void* w_gate = nullptr;      // [ZV/2, N]
    const void* w_out = nullptr;       // [N, ZV/2]
    const uint16_t* w_alpha = nullptr; // [HV/2, N] BF16
    const uint16_t* w_beta = nullptr;  // [HV/2, N] BF16
    const float* w_conv = nullptr;     // [C/2, 4] F32
    const float* dt = nullptr;         // [HV/2] F32
    const float* ssm_a = nullptr;      // [HV/2] F32
    const float* norm = nullptr;       // [128] F32
};

/// RDNA4 (gfx1200) dual-GPU P2P Tensor-Parallelism runtime for verify windows.
class Tp2P2p {
public:
    enum class OpKind {
        HeadChunk,      // Output head shard: native_mmvq on GPU1 + multi-block strided P2P store to GPU0 head_logits
        DenseMmvq,      // Dense layer GEMV shard: native_mmvq on GPU1 + 1-block P2P store to GPU0 d0_mmvq_recv_
        GdnLayer,       // Whole GDN layer shard: qkv + conv_ab + gate + rec + out-proj on GPU1 + P2P partial sum
        SharedExpert,   // Whole Shared Expert on GPU1 overlapped with GPU0 MoE experts + P2P store to d0_sh_recv_
        QsaQProj,       // QSA attn_q 75% shard on GPU1 overlapped with GPU0 K/V + indexer + 25% attn_q
        HcUp,           // Hyper-Connection hc_up 50% shard on GPU1 overlapped with GPU0 half0
    };

    struct Op {
        OpKind kind = OpKind::HeadChunk;
        int type = 0;
        const void* w_peer = nullptr;
        float* dst_dev0 = nullptr;      // HeadChunk: GPU0 uncached head_logits
        int n_in = 0;
        int n_out1 = 0;                 // rows computed by GPU1
        int dst_stride = 0;             // full row stride on GPU0 (HeadChunk)
        int dst_col_off = 0;            // column offset on GPU0 (HeadChunk)
        int ncols = 0;                  // T / HT
        // GdnLayer / SharedExpert fields
        int gdn_idx = 0;
        int layer_idx = 0;
        int lfuse = 0;
        float eps = 1e-6f;
        bool qfuse_out = false;
    };

    Tp2P2p() = default;
    ~Tp2P2p();
    Tp2P2p(const Tp2P2p&) = delete;
    Tp2P2p& operator=(const Tp2P2p&) = delete;

    static bool env_enabled();
    static bool gdn_env_enabled();
    static bool shared_env_enabled();
    static bool qsa_env_enabled();
    static bool hc_env_enabled();
    static bool mtp_env_enabled();

    /// Prepare sharded GDN weights on GPU0 and GPU1 (call before expert_cache auto sizing).
    static bool prepare_gdn_weights(const ModelGeometry& g, const WeightTable& wt,
                                    int dev0, int dev1, std::string& err);
    static void release_gdn_weights();
    static bool gdn_weights_ready();

    /// Mirror all 48 layers of shared expert weights to GPU1 (GPU0 uses 0 extra VRAM).
    static bool prepare_shared_weights(const ModelGeometry& g, const WeightTable& wt,
                                       int dev0, int dev1, std::string& err);
    static void release_shared_weights();
    static bool shared_weights_ready();

    /// Mirror QSA attn_q 75% rows (12 layers) to GPU1 (GPU0 uses 0 extra VRAM).
    static bool prepare_qsa_weights(const ModelGeometry& g, const WeightTable& wt,
                                    int dev0, int dev1, std::string& err);
    static void release_qsa_weights();
    static bool qsa_weights_ready();

    /// Mirror HC hc_up second-half (d = N/2..N-1, 48x2 layers, ~159 MiB) to GPU1 (0 MiB on GPU0).
    static bool prepare_hc_weights(const ModelGeometry& g, const WeightTable& wt,
                                   int dev0, int dev1, std::string& err);
    static void release_hc_weights();
    static bool hc_weights_ready();

    bool init(int dev0, int dev1, int64_t n_embd, int64_t n_vocab, int64_t n_out0, int64_t n_out1, int max_t, std::string& err);
    bool init_gdn(const ModelGeometry& g, int max_t, std::string& err);
    bool init_shared(const ModelGeometry& g, int max_t, std::string& err);
    bool init_qsa(const ModelGeometry& g, int max_t, std::string& err);
    bool init_hc(const ModelGeometry& g, int max_t, std::string& err);
    void close();

    bool active() const { return active_; }
    bool gdn_active() const { return active_ && gdn_active_; }
    bool shared_active() const { return active_ && shared_active_; }
    bool qsa_active() const { return active_ && qsa_active_; }
    bool hc_active() const { return active_ && hc_active_; }
    int dev0() const { return dev0_; }
    int dev1() const { return dev1_; }

    float* head_logits_dev0() const { return d0_head_logits_; }
    float* head_half0_dev0() const { return d0_head_half0_; }
    float* part_recv_dev0() const { return d0_part_recv_; }
    float* sh_recv_dev0() const { return d0_sh_recv_; }
    float* qfull_dev0() const { return d0_qfull_; }

    float* d0_gdn_state() const { return d0_gdn_state_; }
    uint64_t gdn_floats_half() const { return gdn_floats_half_; }
    int gdn_n_layers() const { return gdn_n_layers_; }
    int gdn_hk_half() const { return gdn_hk_half_; }
    int gdn_hv_half() const { return gdn_hv_half_; }
    int gdn_c_half() const { return gdn_c_half_; }

    void begin_record() { ops_.clear(); }
    bool has_recorded_ops() const { return !ops_.empty(); }

    void record_head_chunk_dev0(int type, const void* w_dev0, const void* w_peer,
                                const void* xq_dev0, float* hl_dev0,
                                int n_in, int n_out0, int n_out1, int n_vocab, int ncols,
                                cudaStream_t s0);

    void record_mmvq_dev0(int type, const void* w_dev0, const void* w_peer,
                          const void* xq_dev0, float* dst_dev0,
                          int n_in, int n_out0, int n_out1, int ncols,
                          cudaStream_t s0);

    void record_gdn_layer_dev0(int gi, const float* xm_dev0, const void* xq_dev0,
                               float* qkv0, float* h0, float* gate0, float* beta0,
                               float* z0, float* y0, void* xq_out0, float* bo_dev0,
                               int n_tok, float eps, bool qfuse_out, cudaStream_t s0);

    void record_shared_launch_dev0(int layer, const float* xm_dev0, int n_tok, int lfuse, cudaStream_t s0);
    void record_shared_wait_dev0(cudaStream_t s0);

    void record_qsa_q_launch_dev0(int qi, const void* xq_dev0, int n_tok, cudaStream_t s0);
    void record_qsa_q_finish_dev0(int qi, int q_type, const void* w_q0, const void* xq_dev0, int n_tok, cudaStream_t s0);

    bool record_hc_dev0(int layer, int half, const void* fa_ptr, int n_tok, float* xn_scratch, cudaStream_t s0);

    bool sync_gdn_from_ss(const float* ss_gdn_state_dev0, cudaStream_t s0, std::string& err);
    bool sync_gdn_to_ss(float* ss_gdn_state_dev0, cudaStream_t s0, std::string& err);

    bool capture_peer_graph(cudaGraphExec_t& out_exec, std::string& err);
    bool launch_peer_graph(cudaGraphExec_t peer_exec, std::string& err);

    bool capture_commit_peer_graph(cudaGraphExec_t& out_exec, std::string& err);
    bool launch_commit_peer_graph(cudaGraphExec_t commit_exec, int n_keep, std::string& err);

    void sync_peer();

private:
    bool active_ = false;
    bool gdn_active_ = false;
    bool shared_active_ = false;
    bool qsa_active_ = false;
    bool hc_active_ = false;
    int hc_streams_ = 0;
    int hc_lr_ = 0;
    int sh_n_ff_ = 0;
    int qsa_q_out0_ = 0;
    int qsa_q_out1_ = 0;
    int qsa_q_total_ = 0;
    int dev0_ = 0;
    int dev1_ = -1;
    int max_t_ = 0;
    int n_embd_ = 0;

    // GDN sharded geometry
    int gdn_n_layers_ = 0;
    int gdn_hk_ = 0;
    int gdn_hv_ = 0;
    int gdn_c_ = 0;
    int gdn_hk_half_ = 0;
    int gdn_hv_half_ = 0;
    int gdn_c_half_ = 0;
    int gdn_zv_half_ = 0;
    uint64_t gdn_floats_full_ = 0;
    uint64_t gdn_floats_half_ = 0;

    cudaStream_t stream1_ = nullptr;

    // GPU0 allocations
    uint32_t* d0_seq_ = nullptr;
    uint32_t* d0_flag_ = nullptr;       // uncached
    float* d0_head_logits_ = nullptr;   // uncached: [max_t, n_vocab]
    float* d0_head_half0_ = nullptr;    // cached:   [max_t, n_out0]
    float* d0_part_recv_ = nullptr;     // uncached: [max_t, n_embd]
    float* d0_mmvq_half0_ = nullptr;    // cached:   [max_t, 8192]
    float* d0_mmvq_recv_ = nullptr;     // uncached: [max_t, 8192]
    float* d0_gdn_state_ = nullptr;     // cached:   [n_gdn, gdn_floats_half]
    float* d0_gdn_xfer_ = nullptr;      // cached:   [gdn_floats_half] (1-layer SDMA staging)
    float* d0_sh_recv_ = nullptr;       // uncached: [max_t, n_embd]
    float* d0_qfull_ = nullptr;         // uncached: [max_t, qsa_q_total]
    float* d0_qfull_part0_ = nullptr;   // cached:   [max_t, qsa_q_out0]
    int8_t* d0_hc_lo_q_ = nullptr;      // cached:   [max_t, hc_lr]
    float* d0_hc_lo_d_ = nullptr;       // cached:   [max_t, hc_lr/32]
    float* d0_hc_rs_ = nullptr;         // cached:   [max_t, hc]
    uint16_t* d0_hc_sig_ = nullptr;     // uncached: [max_t, hc, n_embd/2] FP16

    // GPU1 allocations
    uint32_t* d1_seq_ = nullptr;
    uint32_t* d1_flag_ = nullptr;       // uncached
    uint32_t* d1_done_cnt_ = nullptr;
    uint8_t* d1_xq_ = nullptr;          // uncached: [max_t, (8192/32)*36]
    uint8_t* d1_xq_cached_ = nullptr;   // cached copy for L1/L2 reuse across all GPU1 GEMV blocks
    float* d1_head_logits_ = nullptr;   // cached:   [max_t, n_out1]
    float* d1_mmvq_out_ = nullptr;      // cached:   [max_t, 8192]
    // GPU1 GDN buffers
    float* d1_gdn_state_ = nullptr;     // cached:   [n_gdn, gdn_floats_half]
    float* d1_gdn_xm_ = nullptr;        // uncached: [max_t, n_embd]
    float* d1_gdn_xm_cached_ = nullptr; // cached copy for gdn_conv_ab_multi
    float* d1_gdn_qkv_L_ = nullptr;     // cached:   [n_gdn, max_t, c_half]
    float* d1_gdn_h_L_ = nullptr;       // cached:   [n_gdn, max_t, c_half]
    float* d1_gdn_gate_L_ = nullptr;    // cached:   [n_gdn, max_t, hv_half]
    float* d1_gdn_beta_L_ = nullptr;    // cached:   [n_gdn, max_t, hv_half]
    float* d1_gdn_z_ = nullptr;         // cached:   [max_t, zv_half]
    float* d1_gdn_y_ = nullptr;         // cached:   [max_t, zv_half]
    uint8_t* d1_gdn_xq_out_ = nullptr;  // cached:   [max_t, (zv_half/32)*36]
    float* d1_gdn_bo_ = nullptr;        // cached:   [max_t, n_embd]
    int32_t* d1_commit_ = nullptr;      // cached:   [4]
    int32_t* h1_commit_ = nullptr;      // host pinned mapped: [4]
    int32_t* m1_commit_ = nullptr;      // device alias for h1_commit_ on dev1
    // GPU1 Shared Expert buffers
    float* d1_sh_xm_ = nullptr;         // uncached: [max_t, n_embd]
    float* d1_sh_xm_cached_ = nullptr;  // cached copy for shared_expert_multi
    float* d1_sh_gate_ = nullptr;       // cached:   [max_t, n_ff]
    float* d1_sh_up_ = nullptr;         // cached:   [max_t, n_ff]
    float* d1_sh_g_ = nullptr;          // cached:   [max_t + 4]
    float* d1_sh_out_ = nullptr;        // cached:   [max_t, n_embd]
    uint8_t* d1_sh_xq_ = nullptr;       // cached:   [max_t, (n_embd/32)*36]
    uint8_t* d1_sh_xil_ = nullptr;      // cached:   [max_t, (n_embd/32)*36]
    // GPU1 QSA attn_q buffer
    float* d1_qsa_q1_ = nullptr;        // cached:   [max_t, qsa_q_out1]
    int8_t* d1_hc_lo_q_ = nullptr;      // uncached: [max_t, hc_lr]
    float* d1_hc_lo_d_ = nullptr;       // uncached: [max_t, hc_lr/32]

    std::vector<Op> ops_;
};

}  // namespace strata::core
