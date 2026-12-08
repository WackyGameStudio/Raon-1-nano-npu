#pragma once

#include "linear_executor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace raon {

struct XrtExecutorConfig {
    /// Non-owning borrowed `xclDeviceHandle` from host FLM extension context,
    /// or nullptr to open local device(0) directly (standalone test mode).
    void* borrowed_xcl_handle = nullptr;

    /// Path to FastFlowLM `dequant_mm_512x512x512` `mm.xclbin` bitstream.
    std::string mm_xclbin_path;

    /// Optional path to custom Raon `raon_lm_head_q8.xclbin` bitstream (`Q8_NPU`, D=1536).
    std::string lm_head_xclbin_path;

    /// Optional path to unified custom `raon_decode_gemv.xclbin` (`Q4_K` M=1 + fused MLP + `Q8_NPU` `lm_head`).
    std::string decode_gemv_xclbin_path;

    /// Optional path to custom `raon_mla_prefill.xclbin` (`DH_QK=192, DH_V=128` unabsorbed MLA prefill).
    std::string mla_prefill_xclbin_path;

    /// Optional path to `raon_prefill.switches` (`mm <-> mla` control-packet switches).
    /// Auto-discovered next to `mla_prefill_xclbin_path` when empty; disable with `RAON_NO_SWITCH=1`.
    std::string prefill_switch_path;

    /// Optional path to `raon_decode_split.switches` (`dec_q4k <-> dec_mla` Split-ELF switches).
    std::string decode_split_switch_path;

    /// Optional path to `raon_decode_q4k.xclbin` (Split-ELF Q4_K base xclbin).
    std::string decode_q4k_xclbin_path;

    /// Minimum total KV length (`ctx_start + t_tokens`) to offload MLA prefill to NPU
    /// (override at runtime via `RAON_MLA_NPU_MIN_KV`; `0` disables NPU MLA prefill).
    size_t mla_prefill_min_kv = 256;

    /// Minimum `Q4_K` matrix size (bytes) to offload at `M = 1` on `raon_decode_gemv.xclbin`
    /// (override at runtime via `RAON_DECODE_NPU_MIN_MB`).
    size_t decode_gemv_min_bytes = 3 * 1024 * 1024;

    /// Minimum `kv_len` to offload Absorbed MLA decode (`mode == 3`) to `raon_decode_gemv.xclbin`
    /// (override at runtime via `RAON_MLA_DECODE_NPU_MIN_KV`; `0` disables).
    size_t mla_decode_min_kv = 1024;

    /// Minimum token batch M to dispatch on NPU (`m_tokens < npu_min_tokens`
    /// falls back to CpuAvx512LinearExecutor). Can be overridden at runtime via
    /// the `RAON_NPU_MIN_M` environment variable (`0` disables NPU offload).
    size_t npu_min_tokens = 16;

    bool enable_preemption = false;

    /// Enable RTM dynamic row sizing + fused GLU (`mm_rtm2_glu.xclbin`).
    /// Auto-detected when `mm_xclbin_path` contains "mm_rtm2_glu".
    bool enable_rtm_glu = true;
};

#ifdef RAON_HAS_XRT

/// AMD XDNA 2 (`aie2p`) Q4_K GEMM executor backed by FastFlowLM's shipped
/// `dequant_mm_512x512x512` (`mm.xclbin`) XRT kernel, with CPU AVX-512 fallback
/// for single-token decode and non-Q4_K / unaligned projections.
class XrtNpuLinearExecutor final : public ILinearExecutor {
public:
    XrtNpuLinearExecutor(FixedThreadPool& pool, const XrtExecutorConfig& cfg);
    ~XrtNpuLinearExecutor() override;

    XrtNpuLinearExecutor(const XrtNpuLinearExecutor&) = delete;
    XrtNpuLinearExecutor& operator=(const XrtNpuLinearExecutor&) = delete;

    void prepare_q4k_weight(const Q4KView& w) override;
    void prepare_q4k_decode_only_weight(const Q4KView& w) override;
    void prepare_q4k_swiglu_weight(const Q4KView& w) override;
    void prepare_q4k_decode_mlp(const Q4KView& gate_up, const Q4KView& down) override;
    void prepare_q8_npu_weight(const Q8NpuView& w) override;

    bool is_npu_active() const noexcept override;
    bool is_lm_head_npu_active() const noexcept override;
    bool is_decode_gemv_npu_active() const noexcept override;
    bool is_mla_prefill_npu_active() const noexcept override;
    bool is_mla_decode_npu_active() const noexcept override;
    bool is_prefill_switch_active() const noexcept override;
    bool is_decode_split_switch_active() const noexcept override;

    struct SwitchBenchResult {
        double prefill_warm_pair_us = 0.0;
        double prefill_cold_mla_us = 0.0;
        size_t prefill_checked_runs = 0;
        double decode_pm_switch_us = 0.0;
        double decode_warm_switch_us = 0.0;
        double decode_cold_us = 0.0;
        size_t decode_checked_runs = 0;
    };
    bool benchmark_control_packet_switches(SwitchBenchResult& out);
    size_t mla_decode_min_kv() const noexcept override;
    void sync_mla_decode_kv(
        size_t mla_layer_idx,
        const bf16_t* cache_base,
        size_t latent_width,
        size_t dirty_begin,
        size_t dirty_end) override;
    void invalidate_mla_decode_kv() override;
    bool mla_decode_attention(
        size_t mla_layer_idx,
        const bf16_t* q_full_32x576,
        const bf16_t* cache_base,
        size_t kv_len,
        float softmax_scale,
        float* attn_lat_32x512_out) override;
    bool mla_decode_attention_m2(
        size_t mla_layer_idx,
        const bf16_t* q_full_0_32x576,
        const bf16_t* q_full_1_32x576,
        const bf16_t* cache_base,
        size_t kv_len0,
        size_t kv_len1,
        float softmax_scale,
        float* attn_lat_0_32x512_out,
        float* attn_lat_1_32x512_out) override;
    size_t decode_gemv_min_bytes() const noexcept override;
    size_t max_mla_kv_window() const noexcept override;
    bool supports_fused_swiglu() const noexcept override;
    bool supports_fused_decode_mlp() const noexcept override;
    bool supports_prefill_fused_mlp() const noexcept override;
    bool supports_m2_decode_gemv() const noexcept override;
    uint64_t npu_dispatch_count() const noexcept override;
    NpuTimingStats npu_timing_stats() const noexcept override;
    void reset_npu_timing() noexcept override;

    bool mla_prefill_attention(
        const bf16_t* q_tok_major,
        const bf16_t* kv_exp_tok_major,
        const bf16_t* k_pe_cache,
        size_t latent_width,
        size_t ctx_start,
        size_t t_tokens,
        float softmax_scale,
        bf16_t* out_tok_major,
        const bf16_t* gate_in = nullptr,
        size_t gate_row_stride = 0,
        size_t gate_col_offset = 0) override;

    bool mla_prefill_window(
        const bf16_t* q_tok_major,
        const bf16_t* kv_exp_win,
        const bf16_t* k_pe_win,
        size_t latent_width,
        size_t ctx_start,
        size_t t_tokens,
        size_t win_start,
        size_t win_len,
        float softmax_scale,
        bool reuse_packed_q,
        float* y_acc_tok_major,
        float* m_acc_tok_major,
        float* l_acc_tok_major) override;

    bool mla_prefill_windows_pipelined(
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
        float* l_acc_tok_major) override;

    void linear_q4k(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) override;

    void linear_q4k_m2_split(
        const bf16_t* x, const Q4KView& w, bf16_t* y0, bf16_t* y1) override;

    void linear_q4k_swiglu(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) override;

    void linear_q4k_prefill_mlp(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y, size_t m_tokens) override;

    void linear_q4k_decode_mlp(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) override;

    void linear_q4k_decode_mlp_m2(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) override;

    NpuAsyncHandle start_linear_q4k(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) override;

    NpuAsyncHandle start_linear_q4k_decode_mlp(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) override;

    NpuAsyncHandle start_linear_q4k_decode_mlp_m2(
        const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) override;

    void wait_async(NpuAsyncHandle handle) override;

    void linear_q8_npu(
        const bf16_t* x, const Q8NpuView& w, bf16_t* y, size_t m_tokens) override;

    void linear_q8_rowmajor_f32(
        const float* x, const Q8RowMajorView& w, float* y, size_t m_tokens) override;

    void linear_bf16_f32(
        const bf16_t* x, const BF16View& w, float* y, size_t m_tokens) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Runtime-neutral aliases matching FLM_USE_HRX (HRX vs XRT) compilation mode.
using HrxNpuLinearExecutor = XrtNpuLinearExecutor;
#if defined(FLM_USE_HRX)
inline constexpr const char* kNpuRuntimeBackend = "hrx";
#else
inline constexpr const char* kNpuRuntimeBackend = "xrt";
#endif

#endif  // RAON_HAS_XRT

}  // namespace raon
