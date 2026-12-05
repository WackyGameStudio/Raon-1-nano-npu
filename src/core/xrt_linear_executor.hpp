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
    void prepare_q4k_swiglu_weight(const Q4KView& w) override;
    void prepare_q8_npu_weight(const Q8NpuView& w) override;

    bool is_npu_active() const noexcept override;
    bool is_lm_head_npu_active() const noexcept override;
    bool supports_fused_swiglu() const noexcept override;
    uint64_t npu_dispatch_count() const noexcept override;
    NpuTimingStats npu_timing_stats() const noexcept override;
    void reset_npu_timing() noexcept override;

    void linear_q4k(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) override;

    void linear_q4k_swiglu(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) override;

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

#endif  // RAON_HAS_XRT

}  // namespace raon
