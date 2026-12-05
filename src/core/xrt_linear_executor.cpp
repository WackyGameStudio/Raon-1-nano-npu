#include "xrt_linear_executor.hpp"

#include <array>
#include "npu_utils/npu_utils.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace raon {

namespace {

constexpr uint32_t kChunkM = 512;          // desired_m (128) * 4 rows
constexpr uint32_t kDesiredM = 128;
constexpr uint32_t kDesiredK = 512;
constexpr uint32_t kDesiredN = 64;
constexpr uint32_t kColumns = 8;
constexpr uint32_t kPadDoutAlign = 512;    // kDesiredN * kColumns

// Shared activation & output BO capacities sized for Raon-1-nano (Din<=6144, Dout_pad<=12288)
constexpr size_t kMaxDin = 6144;
constexpr size_t kMaxDoutPad = 12288;

// RTP addresses from FastFlowLM dequant_mm_512x512x512/host/seq_gen.hpp
constexpr uint32_t kEvenRowKDivKAddr = 54784;
constexpr uint32_t kEvenRowActAddr = 54848;
constexpr uint32_t kOddRowKDivKAddr = 61696;
constexpr uint32_t kOddRowActAddr = 61760;

inline size_t round_up(size_t v, size_t align) noexcept {
    return ((v + align - 1) / align) * align;
}

inline size_t q4k_bytes(size_t rows, size_t cols) noexcept {
    return (rows / kQ4nxRows) * (cols / kQ4nxCols) * kQ4kBlockBytes;
}

void build_dequant_mm_512_seq(npu_sequence* seq, uint32_t din, uint32_t dout_pad) {
    static constexpr npu_tiles kIT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    const uint32_t k_div_k = din / kDesiredK;
    const uint32_t m_div_m = kChunkM / (kDesiredM * 4);  // 1
    const uint32_t n_div_n = dout_pad / kDesiredN / kColumns;

    seq->clear_cmds();

    for (uint32_t row = 2; row < 6; row += 2) {
        for (uint32_t col = 0; col < kColumns; ++col) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, kEvenRowKDivKAddr, static_cast<int>(k_div_k));
            seq->rtp_write(tile, kEvenRowActAddr, 0);
        }
    }
    for (uint32_t row = 3; row < 6; row += 2) {
        for (uint32_t col = 0; col < kColumns; ++col) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, kOddRowKDivKAddr, static_cast<int>(k_div_k));
            seq->rtp_write(tile, kOddRowActAddr, 0);
        }
    }

    for (uint32_t i = 0; i < m_div_m; ++i) {
        for (uint32_t j = 0; j < n_div_n; ++j) {
            const uint32_t round = i * n_div_n + j;
            const int bd_offset = static_cast<int>((round % 2) * 8);
            const uint32_t y_offset = i * kDesiredM * 4 * dout_pad + j * kDesiredN * kColumns;
            const uint32_t x_offset = i * kDesiredM * 4 * din;
            const size_t w_offset = q4k_bytes(static_cast<size_t>(j) * kDesiredN * kColumns, din);

            const npu_bd_id y_bd_0 = static_cast<npu_bd_id>(0 + bd_offset);
            const npu_bd_id y_bd_1 = static_cast<npu_bd_id>(3 + bd_offset);
            const npu_bd_id x_bd = static_cast<npu_bd_id>(1 + bd_offset);
            const npu_bd_id w_bd_0 = static_cast<npu_bd_id>(2 + bd_offset);
            const npu_bd_id w_bd_1 = static_cast<npu_bd_id>(4 + bd_offset);

            const uint32_t slice_w_bytes = static_cast<uint32_t>(q4k_bytes(kDesiredN, din));
            const uint32_t half_w_bytes = static_cast<uint32_t>(q4k_bytes(4 * kDesiredN, din));

            for (uint32_t col = 0; col < 4; ++col) {
                const uint32_t col_w_off = static_cast<uint32_t>(w_offset + q4k_bytes(col * kDesiredN, din));
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,  // Arg_W
                    MM2S,
                    kIT[col],
                    w_bd_0,
                    it_channel_1,
                    {0, 0, 0, col_w_off},
                    {1, 1, 1, slice_w_bytes},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,  // Arg_W
                    MM2S,
                    kIT[col + 4],
                    w_bd_1,
                    it_channel_1,
                    {0, 0, 0, col_w_off + half_w_bytes},
                    {1, 1, 1, slice_w_bytes},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache);

                seq->npu_dma_memcpy_nd(
                    2,
                    0,  // Arg_Y
                    S2MM,
                    kIT[col],
                    y_bd_0,
                    it_channel_0,
                    {0, 0, 0, y_offset + col * kDesiredM * dout_pad},
                    {1, 1, kDesiredM, kDesiredN * 4},
                    {0, 0, dout_pad, 1},
                    -1, 0, true);
                seq->npu_dma_memcpy_nd(
                    2,
                    0,  // Arg_Y
                    S2MM,
                    kIT[col + 4],
                    y_bd_1,
                    it_channel_0,
                    {0, 0, 0, y_offset + col * kDesiredM * dout_pad + 4 * kDesiredN},
                    {1, 1, kDesiredM, kDesiredN * 4},
                    {0, 0, dout_pad, 1},
                    -1, 0, true);

                seq->npu_dma_memcpy_nd(
                    2,
                    1,  // Arg_X
                    MM2S,
                    kIT[2 * col],
                    x_bd,
                    it_channel_0,
                    {0, 0, 0, x_offset + col * kDesiredM * din},
                    {1, k_div_k, kDesiredM, kDesiredK},
                    {0, kDesiredK, din, 1},
                    -1, 0, false);
            }

            if (round > 0) {
                for (int r = 0; r < 4; ++r) {
                    seq->npu_dma_wait(kIT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(kIT[r + 4], S2MM, it_channel_0);
                }
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_wait(kIT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(kIT[r + 4], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

void interleave_q4k_weights_2rows(uint8_t* dst, const Q4KView& w, size_t dout_pad) noexcept {
    const size_t p_valid = w.p_blocks;
    const size_t p_pad = dout_pad / kQ4nxRows;
    const size_t q = w.q_blocks;
    const size_t row_bytes = q * kQ4kBlockBytes;
    const auto* src = reinterpret_cast<const uint8_t*>(w.data);

    std::memset(dst, 0, p_pad * row_bytes);

    uint8_t* out = dst;
    for (size_t r = 0; r < p_pad; r += 2) {
        const uint8_t* row0 = (r < p_valid) ? (src + r * row_bytes) : nullptr;
        const uint8_t* row1 = (r + 1 < p_valid) ? (src + (r + 1) * row_bytes) : nullptr;
        for (size_t c = 0; c < q; ++c) {
            if (row0) {
                std::memcpy(out, row0 + c * kQ4kBlockBytes, kQ4kBlockBytes);
            }
            out += kQ4kBlockBytes;
            if (row1) {
                std::memcpy(out, row1 + c * kQ4kBlockBytes, kQ4kBlockBytes);
            }
            out += kQ4kBlockBytes;
        }
    }
}

}  // namespace

struct XrtNpuLinearExecutor::Impl {
    CpuAvx512LinearExecutor cpu_fallback;
    size_t npu_min_tokens = 16;
    bool enabled = false;
    std::atomic<uint64_t> dispatch_count{0};
    std::atomic<uint64_t> cpu_fallback_calls{0};
    uint64_t timed_npu_calls = 0;
    uint64_t timed_dispatches = 0;
    double h2d_ms = 0.0;
    double ert_ms = 0.0;
    double d2h_ms = 0.0;

    std::mutex mutex;
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<npu_xclbin_manager> xclbin_mgr;
    npu_app_manager* mm_mgr = nullptr;

    buffer<uint16_t> shared_bo_x;
    buffer<uint16_t> shared_bo_y;

    struct ShapeKey {
        uint32_t din;
        uint32_t dout_pad;
        bool operator<(const ShapeKey& o) const noexcept {
            return din != o.din ? din < o.din : dout_pad < o.dout_pad;
        }
    };

    struct PreparedWeight {
        uint32_t din = 0;
        uint32_t dout_valid = 0;
        uint32_t dout_pad = 0;
        buffer<uint8_t> weight_bo;
        xrt::run run;
    };

    std::map<ShapeKey, npu_app> apps;
    std::unordered_map<const int8_t*, PreparedWeight> weights;

    Impl(FixedThreadPool& pool, const XrtExecutorConfig& cfg)
        : cpu_fallback(pool), npu_min_tokens(cfg.npu_min_tokens) {
        if (const char* env_min = std::getenv("RAON_NPU_MIN_M")) {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(env_min, &end, 10);
            if (end != env_min) {
                if (parsed == 0) {
                    // Explicit disable for A/B benchmarking
                    enabled = false;
                    return;
                }
                npu_min_tokens = static_cast<size_t>(parsed);
            }
        }

        if (cfg.mm_xclbin_path.empty()) {
            throw std::invalid_argument("XrtNpuLinearExecutor requires mm_xclbin_path");
        }

        if (cfg.borrowed_xcl_handle != nullptr) {
            device = std::make_unique<xrt::device>(
                reinterpret_cast<xclDeviceHandle>(cfg.borrowed_xcl_handle));
        } else {
            device = std::make_unique<xrt::device>(0u);
        }

        xclbin_mgr = std::make_unique<npu_xclbin_manager>(
            npu_device::device_npu2, device.get(), cfg.enable_preemption);
        mm_mgr = xclbin_mgr->register_xclbin(cfg.mm_xclbin_path);

        shared_bo_x = mm_mgr->create_bo_buffer<uint16_t>(kChunkM * kMaxDin);
        shared_bo_y = mm_mgr->create_bo_buffer<uint16_t>(kChunkM * kMaxDoutPad);
        shared_bo_x.memset(0);
        shared_bo_y.memset(0);
        shared_bo_x.sync_to_device();
        shared_bo_y.sync_to_device();

        enabled = true;
    }

    npu_app& get_or_build_app(uint32_t din, uint32_t dout_pad) {
        const ShapeKey key{din, dout_pad};
        auto it = apps.find(key);
        if (it != apps.end()) {
            return it->second;
        }
        npu_app app = mm_mgr->create_app();
        build_dequant_mm_512_seq(app.seq(), din, dout_pad);
        auto [inserted, _] = apps.emplace(key, std::move(app));
        return inserted->second;
    }

    PreparedWeight* prepare_locked(const Q4KView& w) {
        if (!enabled || !w.data || w.rows == 0 || w.cols == 0) {
            return nullptr;
        }
        if ((w.cols % kDesiredK) != 0 || w.cols > kMaxDin) {
            return nullptr;
        }
        const uint32_t dout_pad = static_cast<uint32_t>(round_up(w.rows, kPadDoutAlign));
        if (dout_pad > kMaxDoutPad) {
            return nullptr;
        }

        auto existing = weights.find(w.data);
        if (existing != weights.end()) {
            return &existing->second;
        }

        const uint32_t din = static_cast<uint32_t>(w.cols);
        const size_t bo_bytes = q4k_bytes(dout_pad, din);

        PreparedWeight pw;
        pw.din = din;
        pw.dout_valid = static_cast<uint32_t>(w.rows);
        pw.dout_pad = dout_pad;
        pw.weight_bo = mm_mgr->create_bo_buffer<uint8_t>(bo_bytes);
        interleave_q4k_weights_2rows(pw.weight_bo.data(), w, dout_pad);
        pw.weight_bo.sync_to_device();

        npu_app& app = get_or_build_app(din, dout_pad);
        // Kernel arg order from dequant_mm_512x512x512/host/seq_gen.hpp: (Arg_Y=0, Arg_X=1, Arg_W=2)
        pw.run = app.create_run(shared_bo_y, shared_bo_x, pw.weight_bo);

        auto [inserted, _] = weights.emplace(w.data, std::move(pw));
        return &inserted->second;
    }
};

XrtNpuLinearExecutor::XrtNpuLinearExecutor(FixedThreadPool& pool, const XrtExecutorConfig& cfg)
    : impl_(std::make_unique<Impl>(pool, cfg)) {}

XrtNpuLinearExecutor::~XrtNpuLinearExecutor() = default;

void XrtNpuLinearExecutor::prepare_q4k_weight(const Q4KView& w) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->prepare_locked(w);
}

bool XrtNpuLinearExecutor::is_npu_active() const noexcept {
    return impl_->enabled;
}

uint64_t XrtNpuLinearExecutor::npu_dispatch_count() const noexcept {
    return impl_->dispatch_count.load(std::memory_order_relaxed);
}

NpuTimingStats XrtNpuLinearExecutor::npu_timing_stats() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    NpuTimingStats stats;
    stats.npu_q4k_calls = impl_->timed_npu_calls;
    stats.npu_dispatches = impl_->timed_dispatches;
    stats.cpu_fallback_q4k_calls = impl_->cpu_fallback_calls.load(std::memory_order_relaxed);
    stats.h2d_ms = impl_->h2d_ms;
    stats.ert_ms = impl_->ert_ms;
    stats.d2h_ms = impl_->d2h_ms;
    return stats;
}

void XrtNpuLinearExecutor::reset_npu_timing() noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->cpu_fallback_calls.store(0, std::memory_order_relaxed);
    impl_->timed_npu_calls = 0;
    impl_->timed_dispatches = 0;
    impl_->h2d_ms = 0.0;
    impl_->ert_ms = 0.0;
    impl_->d2h_ms = 0.0;
}

void XrtNpuLinearExecutor::linear_q4k(
    const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) {
    if (m_tokens == 0) return;

    if (!impl_->enabled || m_tokens < impl_->npu_min_tokens ||
        (w.cols % kDesiredK) != 0 || w.cols > kMaxDin) {
        impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->cpu_fallback.linear_q4k(x, w, y, m_tokens);
        return;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    Impl::PreparedWeight* pw = impl_->prepare_locked(w);
    if (!pw) {
        impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->cpu_fallback.linear_q4k(x, w, y, m_tokens);
        return;
    }

    using clock = std::chrono::steady_clock;
    impl_->timed_npu_calls += 1;

    const size_t din = pw->din;
    const size_t dout_valid = pw->dout_valid;
    const size_t dout_pad = pw->dout_pad;
    auto* bo_x = reinterpret_cast<bf16_t*>(impl_->shared_bo_x.data());
    const auto* bo_y = reinterpret_cast<const bf16_t*>(impl_->shared_bo_y.data());

    for (size_t off = 0; off < m_tokens; off += kChunkM) {
        const auto t0 = clock::now();
        const size_t chunk = std::min<size_t>(kChunkM, m_tokens - off);
        const size_t copy_elems = chunk * din;
        std::memcpy(bo_x, x + off * din, copy_elems * sizeof(bf16_t));
        if (chunk < kChunkM) {
            std::memset(bo_x + copy_elems, 0, (kChunkM * din - copy_elems) * sizeof(bf16_t));
        }

        // Sync active prefix (page-aligned size up to full active X slice)
        const size_t x_sync_bytes = std::min<size_t>(
            impl_->shared_bo_x.bo().size(),
            round_up(kChunkM * din * sizeof(bf16_t), 4096));
        impl_->shared_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
        const auto t1 = clock::now();

        pw->run.start();
        flm::npu::wait_for_completion(pw->run, "raon_dequant_mm_512");
        impl_->dispatch_count.fetch_add(1, std::memory_order_relaxed);
        impl_->timed_dispatches += 1;
        const auto t2 = clock::now();

        const size_t y_sync_bytes = std::min<size_t>(
            impl_->shared_bo_y.bo().size(),
            round_up(chunk * dout_pad * sizeof(bf16_t), 4096));
        impl_->shared_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_sync_bytes, 0);

        if (dout_valid == dout_pad) {
            std::memcpy(y + off * dout_valid, bo_y, chunk * dout_valid * sizeof(bf16_t));
        } else {
            for (size_t r = 0; r < chunk; ++r) {
                std::memcpy(
                    y + (off + r) * dout_valid,
                    bo_y + r * dout_pad,
                    dout_valid * sizeof(bf16_t));
            }
        }
        const auto t3 = clock::now();
        impl_->h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        impl_->ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        impl_->d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }
}

void XrtNpuLinearExecutor::linear_q8_npu(
    const bf16_t* x, const Q8NpuView& w, bf16_t* y, size_t m_tokens) {
    impl_->cpu_fallback.linear_q8_npu(x, w, y, m_tokens);
}

void XrtNpuLinearExecutor::linear_q8_rowmajor_f32(
    const float* x, const Q8RowMajorView& w, float* y, size_t m_tokens) {
    impl_->cpu_fallback.linear_q8_rowmajor_f32(x, w, y, m_tokens);
}

void XrtNpuLinearExecutor::linear_bf16_f32(
    const bf16_t* x, const BF16View& w, float* y, size_t m_tokens) {
    impl_->cpu_fallback.linear_bf16_f32(x, w, y, m_tokens);
}

}  // namespace raon
