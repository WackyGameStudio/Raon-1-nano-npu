#pragma once

#include "raon_q4nx.hpp"
#include "thread_pool.hpp"

#include <cstddef>
#include <cstdint>

namespace raon {

/// Cumulative H2D / NPU ERT / D2H timing breakdown reported by hardware executors.
struct NpuTimingStats {
    uint64_t npu_q4k_calls = 0;
    uint64_t npu_dispatches = 0;
    uint64_t cpu_fallback_q4k_calls = 0;
    double h2d_ms = 0.0;
    double ert_ms = 0.0;
    double d2h_ms = 0.0;
};

struct NpuAsyncHandle {
    uint64_t token = 0;
    bool pending() const noexcept { return token != 0; }
};

struct MlaPrefillWindowDesc {
    const bf16_t* kv_exp_win = nullptr;
    const bf16_t* k_pe_win = nullptr;
    size_t win_start = 0;
    size_t win_len = 0;
};

/// Runtime-neutral linear algebra interface.
/// Phase 2A implements CpuAvx512LinearExecutor; Phase 2B swaps large projections
/// to XrtNpuLinearExecutor / HrxLinearExecutor behind this boundary.
class ILinearExecutor {
public:
    virtual ~ILinearExecutor() = default;

    /// Optional hook to pre-pack / upload Q4_K weight buffers to device memory.
    virtual void prepare_q4k_weight(const Q4KView& /*w*/) {}

    /// Optional hook to pre-pack / upload Q4_K decode-only weights (e.g., MTP shortlist lm_head) without prefill mm buffers.
    virtual void prepare_q4k_decode_only_weight(const Q4KView& /*w*/) {}

    /// Optional hook to pre-pack / upload Q8_NPU weight buffers (e.g., lm_head) to device memory.
    virtual void prepare_q8_npu_weight(const Q8NpuView& /*w*/) {}

    /// True if hardware NPU offload is active on this executor.
    virtual bool is_npu_active() const noexcept { return false; }

    /// True if LM head (`Q8_NPU` GEMV) is hardware-accelerated on NPU.
    virtual bool is_lm_head_npu_active() const noexcept { return false; }

    /// True if custom unified decode GEMV (`Q4_K` M=1 + fused MLP + `Q8_NPU` `lm_head`) is active.
    virtual bool is_decode_gemv_npu_active() const noexcept { return false; }

    /// Optional hook to pre-pack fused decode Gate+Up+Down MLP weights (`M = 1`).
    virtual void prepare_q4k_decode_mlp(const Q4KView& /*gate_up*/, const Q4KView& /*down*/) {}

    /// True if fused M=1 decode MLP (`gate_up + SwiGLU + down`) is active.
    virtual bool supports_fused_decode_mlp() const noexcept { return false; }

    /// True if unified M=2 micro-batch Q4_K decode GEMV (`mode 4 / 5`) is active.
    virtual bool supports_m2_decode_gemv() const noexcept { return false; }

    /// Fused M=1 decode MLP: `y = down @ (silu(gate) * up)`.
    virtual void linear_q4k_decode_mlp(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y);

    /// Fused M=2 decode MLP: `y[2, N] = down @ (silu(gate) * up)` for contiguous 2-token batch.
    virtual void linear_q4k_decode_mlp_m2(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y);

    /// Async-start variants for CPU<->NPU overlap (`M = 1, 2` decode). If `handle.pending()` is true,
    /// caller MUST call `wait_async(handle)` before reading `y`. Default falls back to synchronous call.
    virtual NpuAsyncHandle start_linear_q4k(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) {
        linear_q4k(x, w, y, m_tokens);
        return {};
    }

    virtual NpuAsyncHandle start_linear_q4k_decode_mlp(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
        linear_q4k_decode_mlp(x, gate_up, down, y);
        return {};
    }

    virtual NpuAsyncHandle start_linear_q4k_decode_mlp_m2(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
        linear_q4k_decode_mlp_m2(x, gate_up, down, y);
        return {};
    }

    virtual void wait_async(NpuAsyncHandle /*handle*/) {}

    /// True if custom NPU MLA prefill attention kernel is active.
    virtual bool is_mla_prefill_npu_active() const noexcept { return false; }

    /// True if fused NPU Absorbed MLA decode (`mode == 3` in `raon_decode_gemv.xclbin`) is active.
    virtual bool is_mla_decode_npu_active() const noexcept { return false; }

    /// True if single-context control-packet switching is active for prefill (`mm <-> mla`).
    virtual bool is_prefill_switch_active() const noexcept { return false; }

    /// True if Split-ELF control-packet switching is active for decode (`dec_q4k <-> dec_mla`).
    virtual bool is_decode_split_switch_active() const noexcept { return false; }

    /// Minimum `kv_len` to offload Absorbed MLA decode to NPU (`0` = disabled).
    virtual size_t mla_decode_min_kv() const noexcept { return 0; }

    /// Sync dirty range `[dirty_begin, dirty_end)` of layer `mla_layer_idx`'s latent KV cache to NPU BO.
    virtual void sync_mla_decode_kv(
        size_t /*mla_layer_idx*/,
        const bf16_t* /*cache_base*/,
        size_t /*latent_width*/,
        size_t /*dirty_begin*/,
        size_t /*dirty_end*/) {}

    /// Invalidate cached device KV state across all MLA layers.
    virtual void invalidate_mla_decode_kv() {}

    /// Absorbed MLA decode attention on NPU (`kv_len >= mla_decode_min_kv()`).
    /// `q_full_32x576` holds concatenated `[q_abs (512), q_pe (64)]` in BF16 for all 32 heads.
    /// Writes `attn_lat_32x512_out` in FP32. Returns false to fall back to CPU Shared-KV.
    virtual bool mla_decode_attention(
        size_t /*mla_layer_idx*/,
        const bf16_t* /*q_full_32x576*/,
        const bf16_t* /*cache_base*/,
        size_t /*kv_len*/,
        float /*softmax_scale*/,
        float* /*attn_lat_32x512_out*/) {
        return false;
    }

    /// Single-dispatch M=2 shared-KV Absorbed MLA decode attention on NPU.
    virtual bool mla_decode_attention_m2(
        size_t mla_layer_idx,
        const bf16_t* q_full_0_32x576,
        const bf16_t* q_full_1_32x576,
        const bf16_t* cache_base,
        size_t kv_len0,
        size_t kv_len1,
        float softmax_scale,
        float* attn_lat_0_32x512_out,
        float* attn_lat_1_32x512_out) {
        return mla_decode_attention(
                   mla_layer_idx, q_full_0_32x576, cache_base, kv_len0, softmax_scale, attn_lat_0_32x512_out) &&
               mla_decode_attention(
                   mla_layer_idx, q_full_1_32x576, cache_base, kv_len1, softmax_scale, attn_lat_1_32x512_out);
    }

    /// Minimum `Q4_K` matrix size (bytes) offloaded at `M = 1` decode (`0` = all sizes).
    virtual size_t decode_gemv_min_bytes() const noexcept { return 0; }

    /// Maximum KV window supported by a single NPU MLA prefill dispatch (aligned to 128).
    virtual size_t max_mla_kv_window() const noexcept { return 4096; }

    /// Unabsorbed causal MHA/MLA prefill attention on NPU (`n_heads=32, d_qk=192, d_v=128`).
    /// Returns true if executed on NPU, false to fall back to CPU AVX-512.
    virtual bool mla_prefill_attention(
        const bf16_t* /*q_tok_major*/,
        const bf16_t* /*kv_exp_tok_major*/,
        const bf16_t* /*k_pe_cache*/,
        size_t /*latent_width*/,
        size_t /*ctx_start*/,
        size_t /*t_tokens*/,
        float /*softmax_scale*/,
        bf16_t* /*out_tok_major*/,
        const bf16_t* /*gate_in*/ = nullptr,
        size_t /*gate_row_stride*/ = 0,
        size_t /*gate_col_offset*/ = 0) {
        return false;
    }

    /// Split-KV windowed unabsorbed MLA prefill on NPU, accumulating FP32 unnormalized
    /// `(y_acc, m_acc, l_acc)` over `[win_start, win_start + win_len)` (`win_start % 128 == 0`).
    /// Returns true if executed on NPU, false to fall back to CPU AVX-512.
    virtual bool mla_prefill_window(
        const bf16_t* /*q_tok_major*/,
        const bf16_t* /*kv_exp_win*/,
        const bf16_t* /*k_pe_win*/,
        size_t /*latent_width*/,
        size_t /*ctx_start*/,
        size_t /*t_tokens*/,
        size_t /*win_start*/,
        size_t /*win_len*/,
        float /*softmax_scale*/,
        bool /*reuse_packed_q*/,
        float* /*y_acc_tok_major*/,
        float* /*m_acc_tok_major*/,
        float* /*l_acc_tok_major*/) {
        return false;
    }

    /// Pipelined multi-window Split-KV unabsorbed MLA prefill (overlaps H2D/pack & D2H/softmax merge
    /// across windows on double-buffered BOs). Default implementation calls `mla_prefill_window` sequentially.
    virtual bool mla_prefill_windows_pipelined(
        const bf16_t* q_tok_major,
        const MlaPrefillWindowDesc* windows,
        size_t num_windows,
        size_t latent_width,
        size_t ctx_start,
        size_t t_tokens,
        float softmax_scale,
        bool reuse_packed_q_first,
        float* y_acc_tok_major,
        float* m_acc_tok_major,
        float* l_acc_tok_major) {
        for (size_t i = 0; i < num_windows; ++i) {
            const bool reuse_q = (i > 0) || reuse_packed_q_first;
            if (!mla_prefill_window(
                    q_tok_major,
                    windows[i].kv_exp_win,
                    windows[i].k_pe_win,
                    latent_width,
                    ctx_start,
                    t_tokens,
                    windows[i].win_start,
                    windows[i].win_len,
                    softmax_scale,
                    reuse_q,
                    y_acc_tok_major,
                    m_acc_tok_major,
                    l_acc_tok_major)) {
                return false;
            }
        }
        return num_windows > 0;
    }

    /// Total number of NPU kernel dispatches executed so far.
    virtual uint64_t npu_dispatch_count() const noexcept { return 0; }

    /// Cumulative NPU linear offload & PCIe/H2D/D2H timing stats.
    virtual NpuTimingStats npu_timing_stats() const noexcept { return {}; }

    /// Reset cumulative NPU timing counters (does not reset total dispatch count).
    virtual void reset_npu_timing() noexcept {}

    /// y[M, N] = x[M, K] @ W[N, K]^T, rounded to BF16.
    virtual void linear_q4k(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) = 0;

    /// M=2 Q4_K linear writing token 0 to `y0` and token 1 to `y1` directly (avoids contiguous 2*N copy).
    virtual void linear_q4k_m2_split(
        const bf16_t* x, const Q4KView& w, bf16_t* y0, bf16_t* y1);

    /// Optional hook to pre-pack fused Gate+Up SwiGLU Q4_K weights for NPU.
    virtual void prepare_q4k_swiglu_weight(const Q4KView& w) { prepare_q4k_weight(w); }

    /// True if fused Q4_K Gate+Up SwiGLU (`y = silu(gate) * up`) is hardware-accelerated.
    virtual bool supports_fused_swiglu() const noexcept { return false; }

    /// Fused Gate+Up Q4_K projection + SwiGLU:
    /// w holds [gate (rows/2); up (rows/2)], writes y[M, rows/2] in BF16.
    virtual void linear_q4k_swiglu(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens);

    /// True if batched prefill MLP (`gate_up + SwiGLU -> down`) runs back-to-back via runlist on-device.
    virtual bool supports_prefill_fused_mlp() const noexcept { return false; }

    /// Batched prefill MLP: `y[M, N] = down @ (silu(gate) * up)` keeping intermediate `[M, I]` on-device.
    virtual void linear_q4k_prefill_mlp(
        const bf16_t* /*x*/, const Q4KView& /*gate_up*/, const Q4KView& /*down*/, bf16_t* /*y*/, size_t /*m_tokens*/) {}

    /// y[M, N] = x[M, K] @ W[N, K]^T, rounded to BF16.
    virtual void linear_q8_npu(
        const bf16_t* x, const Q8NpuView& w, bf16_t* y, size_t m_tokens) = 0;

    /// y[M, N] = x_f32[M, K] @ W_q8[N, K]^T, written in FP32.
    virtual void linear_q8_rowmajor_f32(
        const float* x, const Q8RowMajorView& w, float* y, size_t m_tokens) = 0;

    /// y[M, N] = x[M, K] @ W_bf16[N, K]^T, written in FP32.
    virtual void linear_bf16_f32(
        const bf16_t* x, const BF16View& w, float* y, size_t m_tokens) = 0;
};

class CpuAvx512LinearExecutor final : public ILinearExecutor {
public:
    explicit CpuAvx512LinearExecutor(FixedThreadPool& pool) : pool_(pool) {}

    void linear_q4k(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) override;

    void linear_q4k_m2_split(
        const bf16_t* x, const Q4KView& w, bf16_t* y0, bf16_t* y1) override;

    void linear_q8_npu(
        const bf16_t* x, const Q8NpuView& w, bf16_t* y, size_t m_tokens) override;

    void linear_q8_rowmajor_f32(
        const float* x, const Q8RowMajorView& w, float* y, size_t m_tokens) override;

    void linear_bf16_f32(
        const bf16_t* x, const BF16View& w, float* y, size_t m_tokens) override;

private:
    FixedThreadPool& pool_;
};

}  // namespace raon
