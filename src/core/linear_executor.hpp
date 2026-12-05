#pragma once

#include "raon_q4nx.hpp"
#include "thread_pool.hpp"

#include <cstddef>

namespace raon {

/// Runtime-neutral linear algebra interface.
/// Phase 2A implements CpuAvx512LinearExecutor; Phase 2B swaps large projections
/// to XrtNpuLinearExecutor / HrxLinearExecutor behind this boundary.
class ILinearExecutor {
public:
    virtual ~ILinearExecutor() = default;

    /// Optional hook to pre-pack / upload Q4_K weight buffers to device memory.
    virtual void prepare_q4k_weight(const Q4KView& /*w*/) {}

    /// True if hardware NPU offload is active on this executor.
    virtual bool is_npu_active() const noexcept { return false; }

    /// Total number of NPU kernel dispatches executed so far.
    virtual uint64_t npu_dispatch_count() const noexcept { return 0; }

    /// y[M, N] = x[M, K] @ W[N, K]^T, rounded to BF16.
    virtual void linear_q4k(
        const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) = 0;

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
