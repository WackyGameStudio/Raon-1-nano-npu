#include "xrt_linear_executor.hpp"
#include "avx512_math.hpp"

#include <array>
#include "npu_utils/npu_utils.hpp"
#if !defined(FLM_USE_HRX)
#include "raon_npu_switch.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <immintrin.h>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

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
constexpr size_t kMaxPrefillMlpOutPad = 2048;

#if defined(FLM_USE_HRX)
namespace npu_rt = hrx;
using RaonContextMgr = npu_app_manager;
#else
namespace npu_rt = xrt;
using RaonContextMgr = RaonXclbinContext;
#endif

template <typename BufT>
inline size_t bo_byte_size(const BufT& buf) {
    return buf.size() * sizeof(typename std::remove_reference_t<decltype(*buf.data())>);
}

template <typename BufT>
inline void sync_bo_to_device(BufT& buf, size_t sync_bytes, size_t offset = 0) {
#if defined(FLM_USE_HRX)
    (void)sync_bytes;
    (void)offset;
    buf.sync_to_device();
#else
    buf.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, sync_bytes, offset);
#endif
}

template <typename BufT>
inline void sync_bo_from_device(BufT& buf, size_t sync_bytes, size_t offset = 0) {
#if defined(FLM_USE_HRX)
    (void)sync_bytes;
    (void)offset;
    buf.sync_from_device();
#else
    buf.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, sync_bytes, offset);
#endif
}

inline bool has_run(const npu_rt::run& r) noexcept {
#if defined(FLM_USE_HRX)
    return r.exe_ != nullptr;
#else
    return static_cast<bool>(r);
#endif
}

// RTP addresses from FastFlowLM dequant_mm_512x512x512/host/seq_gen.hpp
constexpr uint32_t kEvenRowKDivKAddr = 54784;
constexpr uint32_t kEvenRowActAddr = 54848;
constexpr uint32_t kOddRowKDivKAddr = 61696;
constexpr uint32_t kOddRowActAddr = 61760;

// Memtile (row 1) register map from dequant_mm_bfp16_rtm2_glu_512x512x512/host/seq_gen.hpp
constexpr uint32_t kMtBdBase = 0xA0000;
constexpr uint32_t kMtBdStride = 0x20;
constexpr uint32_t kMtLockBase = 0xC0000;
constexpr uint32_t kMtLockStride = 0x10;
struct MtChannel { uint32_t ctrl; uint32_t start_bd; };
constexpr MtChannel kMtXCh[] = {{0xA0600, 0}, {0xA0630, 2}};
constexpr MtChannel kMtYCh[] = {{0xA0608, 24}, {0xA0610, 6}, {0xA0618, 26}, {0xA0620, 8}, {0xA0638, 28}};
constexpr uint32_t kMtXS2mm[] = {0, 1};
constexpr uint32_t kMtXMm2s[] = {2, 3, 4, 5};
constexpr uint32_t kMtYS2mm[] = {6, 7, 8, 9, 24, 25, 26, 27};
constexpr uint32_t kMtYMm2s[] = {28, 29};
constexpr uint32_t kMtXLocks[] = {0, 1, 2, 3, 4};
constexpr uint32_t kMtYLocks[] = {5, 6, 7, 8};
constexpr uint32_t kMtLockInit[] = {2, 0, 0, 0, 0};
constexpr uint32_t kMtYLockInit[] = {4, 4, 0, 0};

enum class RtmYMode : uint32_t { Plain = 0, Glu = 1, Restore = 2 };
constexpr uint32_t kMtYS2mmD2Plain = (8u << 17) | 3u;
constexpr uint32_t kMtYS2mmD2Glu = (4u << 17) | 3u;
constexpr uint32_t kMtYMm2sD0Plain = 32u << 17;
constexpr uint32_t kMtYMm2sD0Glu = 16u << 17;

inline size_t round_up(size_t v, size_t align) noexcept {
    return ((v + align - 1) / align) * align;
}

inline size_t q4k_bytes(size_t rows, size_t cols) noexcept {
    return (rows / kQ4nxRows) * (cols / kQ4nxCols) * kQ4kBlockBytes;
}

inline uint32_t rtm_pick_core_m(size_t chunk_rows) noexcept {
    uint32_t m = static_cast<uint32_t>(16 * ((chunk_rows + 63) / 64));
    if (m < 16) m = 16;
    if (m > kDesiredM) m = kDesiredM;
    if (kChunkM - 4 * m < 128) {
        m = kDesiredM;
    }
    return m;
}

void rtm_rearm(npu_sequence* seq, uint32_t m, RtmYMode ymode) {
    auto bd_word = [](uint32_t bd, uint32_t word) noexcept {
        return kMtBdBase + kMtBdStride * bd + 4 * word;
    };
    for (uint32_t col = 0; col < kColumns; ++col) {
        const npu_tiles mt = get_tile(1, col);
        const bool has_x = (col % 2) == 0;
        if (has_x) {
            for (const auto& c : kMtXCh) seq->rtp_write(mt, c.ctrl, 2);
        }
        for (const auto& c : kMtYCh) seq->rtp_write(mt, c.ctrl, 2);

        if (has_x) {
            for (uint32_t i = 0; i < 5; ++i) {
                seq->rtp_write(mt, kMtLockBase + kMtLockStride * kMtXLocks[i], 63);
                seq->rtp_write(mt, kMtLockBase + kMtLockStride * kMtXLocks[i], kMtLockInit[i]);
            }
        }
        for (uint32_t i = 0; i < 4; ++i) {
            seq->rtp_write(mt, kMtLockBase + kMtLockStride * kMtYLocks[i], 63);
            seq->rtp_write(mt, kMtLockBase + kMtLockStride * kMtYLocks[i], kMtYLockInit[i]);
        }

        if (has_x) {
            for (uint32_t bd : kMtXS2mm) seq->rtp_write(mt, bd_word(bd, 0), static_cast<int>(m * 256));
            for (uint32_t bd : kMtXMm2s) seq->rtp_write(mt, bd_word(bd, 0), static_cast<int>(m * 128));
        }

        const bool glu = (ymode == RtmYMode::Glu);
        for (uint32_t bd : kMtYS2mm) {
            seq->rtp_write(mt, bd_word(bd, 0), static_cast<int>(glu ? (m * 16) : (m * 32)));
            if (ymode != RtmYMode::Plain) {
                seq->rtp_write(mt, bd_word(bd, 4), static_cast<int>(glu ? kMtYS2mmD2Glu : kMtYS2mmD2Plain));
            }
        }
        for (uint32_t bd : kMtYMm2s) {
            seq->rtp_write(mt, bd_word(bd, 0), static_cast<int>(glu ? (m * 64) : (m * 128)));
            if (ymode != RtmYMode::Plain) {
                seq->rtp_write(mt, bd_word(bd, 2), static_cast<int>(glu ? kMtYMm2sD0Glu : kMtYMm2sD0Plain));
            }
            seq->rtp_write(mt, bd_word(bd, 4), static_cast<int>((m << 17) | 0x1Fu));
        }

        if (has_x) {
            for (const auto& c : kMtXCh) {
                seq->rtp_write(mt, c.ctrl, 0);
                seq->rtp_write(mt, c.ctrl + 4, static_cast<int>(c.start_bd));
            }
        }
        for (const auto& c : kMtYCh) {
            seq->rtp_write(mt, c.ctrl, 0);
            seq->rtp_write(mt, c.ctrl + 4, static_cast<int>(c.start_bd));
        }
    }
}

void rtm_set_core_rows(npu_sequence* seq, uint32_t m) {
    for (uint32_t row = 2; row < 6; ++row) {
        const uint32_t ctp = (row % 2 == 0) ? kEvenRowKDivKAddr : kOddRowKDivKAddr;
        for (uint32_t col = 0; col < kColumns; ++col) {
            seq->rtp_write(get_tile(row, col), ctp + 4, static_cast<int>(m / 16));
        }
    }
}

void build_dequant_mm_rtm_seq(
    npu_sequence* seq, uint32_t din, uint32_t dout_pad, uint32_t m, bool glu, bool rtm_capable) {
    static constexpr npu_tiles kIT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    const uint32_t k_div_k = din / kDesiredK;
    const uint32_t n_div_n = dout_pad / kDesiredN / kColumns;
    const int rtp_act = glu ? 3 : 0;
    const uint32_t dy = glu ? (dout_pad / 2) : dout_pad;
    const uint32_t pass_cols = glu ? (kDesiredN * kColumns / 2) : (kDesiredN * kColumns);
    const uint32_t half_cols = pass_cols / 2;

    seq->clear_cmds();

    for (uint32_t row = 2; row < 6; row += 2) {
        for (uint32_t col = 0; col < kColumns; ++col) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, kEvenRowKDivKAddr, static_cast<int>(k_div_k));
            seq->rtp_write(tile, kEvenRowActAddr, rtp_act);
        }
    }
    for (uint32_t row = 3; row < 6; row += 2) {
        for (uint32_t col = 0; col < kColumns; ++col) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, kOddRowKDivKAddr, static_cast<int>(k_div_k));
            seq->rtp_write(tile, kOddRowActAddr, rtp_act);
        }
    }
    if (rtm_capable) {
        rtm_set_core_rows(seq, m);
        if (glu) {
            rtm_rearm(seq, m, RtmYMode::Glu);
        } else if (m != kDesiredM) {
            rtm_rearm(seq, m, RtmYMode::Plain);
        }
    }

    for (uint32_t j = 0; j < n_div_n; ++j) {
        const int bd_offset = static_cast<int>((j % 2) * 8);
        const uint32_t y_offset = j * pass_cols;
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
                sizeof(char), 2, MM2S, kIT[col], w_bd_0, it_channel_1,
                {0, 0, 0, col_w_off}, {1, 1, 1, slice_w_bytes}, {0, 0, 0, 1},
                -1, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(
                sizeof(char), 2, MM2S, kIT[col + 4], w_bd_1, it_channel_1,
                {0, 0, 0, col_w_off + half_w_bytes}, {1, 1, 1, slice_w_bytes}, {0, 0, 0, 1},
                -1, 0, false, aggressive_cache);

            seq->npu_dma_memcpy_nd(
                2, 0, S2MM, kIT[col], y_bd_0, it_channel_0,
                {0, 0, 0, y_offset + col * m * dy},
                {1, 1, m, half_cols}, {0, 0, dy, 1},
                -1, 0, true);
            seq->npu_dma_memcpy_nd(
                2, 0, S2MM, kIT[col + 4], y_bd_1, it_channel_0,
                {0, 0, 0, y_offset + col * m * dy + half_cols},
                {1, 1, m, half_cols}, {0, 0, dy, 1},
                -1, 0, true);

            seq->npu_dma_memcpy_nd(
                2, 1, MM2S, kIT[2 * col], x_bd, it_channel_0,
                {0, 0, 0, col * m * din},
                {1, k_div_k, m, kDesiredK}, {0, kDesiredK, din, 1},
                -1, 0, false);
        }

        if (j > 0) {
            for (int r = 0; r < 4; ++r) {
                seq->npu_dma_wait(kIT[r], S2MM, it_channel_0);
                seq->npu_dma_wait(kIT[r + 4], S2MM, it_channel_0);
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_wait(kIT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(kIT[r + 4], S2MM, it_channel_0);
    }

    if (rtm_capable) {
        if (glu) {
            rtm_rearm(seq, kDesiredM, RtmYMode::Restore);
            rtm_set_core_rows(seq, kDesiredM);
        } else if (m != kDesiredM) {
            rtm_rearm(seq, kDesiredM, RtmYMode::Plain);
            rtm_set_core_rows(seq, kDesiredM);
        }
    }
    seq->cmds2seq();
}

constexpr uint32_t kLmHeadDin = 1536;
constexpr uint32_t kLmHeadMPerCol = 128;
constexpr uint32_t kLmHeadMPerRound = kLmHeadMPerCol * kColumns;
constexpr uint32_t kLmHeadVocabPadded = 260096;

void reorder_q8_npu_lm_head(uint8_t* dst, const Q8NpuView& w, size_t dout_pad) noexcept {
    const size_t p_valid = w.p_blocks;
    const size_t p_pad = dout_pad / kQ4nxRows;
    const size_t q = w.q_blocks;
    const auto* src = reinterpret_cast<const uint8_t*>(w.data);
    constexpr size_t block_bytes = kQ8NpuBlockBytes;
    size_t offset = 0;

    for (size_t r = 0; r < p_pad; r += 4) {
        for (size_t half = 0; half < 2; ++half) {
            for (size_t c = 0; c < q; ++c) {
                for (size_t i = 0; i < 2; ++i) {
                    const size_t row = r + half * 2 + i;
                    if (row < p_valid) {
                        const size_t src_idx = (row * q + c) * block_bytes;
                        std::memcpy(dst + offset, src + src_idx, block_bytes);
                    } else {
                        std::memset(dst + offset, 0, block_bytes);
                    }
                    offset += block_bytes;
                }
            }
        }
    }
}

void build_lm_head_q8_seq(npu_sequence* seq, uint32_t din, uint32_t dout_pad) {
    static constexpr npu_tiles kIT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int kXPktId = 0;
    constexpr int kWPktId = 1;
    constexpr uint32_t kBf16PerWBlock = static_cast<uint32_t>(kQ8NpuBlockBytes / 2);

    const uint32_t k_blocks = din / static_cast<uint32_t>(kQ4nxCols);
    const uint32_t rounds = dout_pad / kLmHeadMPerRound;
    const uint32_t w_per_stream = 2 * k_blocks * kBf16PerWBlock;
    const uint32_t w_per_col = 2 * w_per_stream;
    const uint32_t w_per_round = kColumns * w_per_col;

    seq->clear_cmds();

    // Pre-normalized activation broadcast from IT0 MM2S ch 0 (pkt 0).
    seq->npu_dma_memcpy_nd(
        sizeof(uint16_t), 2, MM2S, kIT[0], static_cast<npu_bd_id>(bd_0), it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, din}, {0, 0, 0, 1},
        kXPktId, 0, false, aggressive_cache);

    for (uint32_t r = 0; r < rounds; ++r) {
        const int bd_offset = static_cast<int>((r % 4) * 3);
        const npu_bd_id y_bd = static_cast<npu_bd_id>(bd_1 + bd_offset);
        const npu_bd_id wa_bd = static_cast<npu_bd_id>(bd_2 + bd_offset);
        const npu_bd_id wb_bd = static_cast<npu_bd_id>(bd_3 + bd_offset);

        for (uint32_t col = 0; col < kColumns; ++col) {
            const uint32_t y_offset = r * kLmHeadMPerRound + col * kLmHeadMPerCol;
            const uint32_t w_offset = r * w_per_round + col * w_per_col;

            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 0, S2MM, kIT[col], y_bd, it_channel_0,
                {0, 0, 0, y_offset}, {1, 1, 1, kLmHeadMPerCol}, {0, 0, 0, 1},
                -1, 0, true, aggressive_cache);

            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 1, MM2S, kIT[col], wa_bd, it_channel_1,
                {0, 0, 0, w_offset}, {1, 1, 1, w_per_stream}, {0, 0, 0, 1},
                -1, 0, false, aggressive_cache);

            const int wb_pkt = (col == 0) ? kWPktId : -1;
            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 1, MM2S, kIT[col], wb_bd, it_channel_0,
                {0, 0, 0, w_offset + w_per_stream}, {1, 1, 1, w_per_stream}, {0, 0, 0, 1},
                wb_pkt, 0, false, aggressive_cache);
        }

        if (r > 2) {
            for (uint32_t col = 0; col < kColumns; ++col) {
                seq->npu_dma_wait(kIT[col], S2MM, it_channel_0);
            }
        }
    }

    const uint32_t drain = std::min<uint32_t>(rounds, 3);
    for (uint32_t d = 0; d < drain; ++d) {
        for (uint32_t col = 0; col < kColumns; ++col) {
            seq->npu_dma_wait(kIT[col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}

constexpr size_t kDecodeGemvMaxK = 6144;
constexpr uint32_t kDecodeGemvHeaderBf16 = 32;
constexpr uint32_t kDecodeGemvSlotBf16 = kDecodeGemvHeaderBf16 + 2 * static_cast<uint32_t>(kDecodeGemvMaxK);
constexpr uint32_t kDecodeGemvBf16PerWBlock = static_cast<uint32_t>(kQ4kBlockBytes / 2);

void write_decode_header(
    bf16_t* slot, uint32_t k_blocks, uint32_t rounds, uint32_t mode, uint32_t extra = 0) noexcept {
    auto* hdr = reinterpret_cast<uint32_t*>(slot);
    hdr[0] = k_blocks;
    hdr[1] = rounds;
    hdr[2] = mode;
    hdr[3] = extra;
}

constexpr uint32_t kMlaDecHeadsPerPass = 8;
constexpr uint32_t kMlaDecPassesM1 = 4;  // 32 / 8 heads
constexpr uint32_t kMlaDecMaxPasses = 8;  // Up to M=2 (2 * 4 passes) in 1 dispatch
constexpr uint32_t kMlaDecKvLora = 512;
constexpr uint32_t kMlaDecLatentWidth = 576;
constexpr uint32_t kMlaDecStripeTokens = 128;
constexpr uint32_t kMlaDecMaxChunkStripes = 512;  // 65,536 tokens per NPU dispatch
constexpr uint32_t kMlaDecStripeBf16 = 32 * kDecodeGemvBf16PerWBlock;         // 75,776 BF16
constexpr uint32_t kMlaDecColStreamBf16 = 2 * kDecodeGemvBf16PerWBlock;      // 4,736 BF16
constexpr uint32_t kMlaDecRoundsPerPass = kMlaDecHeadsPerPass * 16 + 1;      // 129
constexpr uint32_t kMlaDecYPerColBf16 = kMlaDecRoundsPerPass * kLmHeadMPerCol;  // 16,512 BF16
constexpr uint32_t kMlaDecYPassBf16 = kColumns * kMlaDecYPerColBf16;          // 132,096 BF16
constexpr uint32_t kMlaDecXSlotBf16 = kDecodeGemvSlotBf16;  // Matches tile memref<12320x1xbf16> S2MM BD length

inline float dot_bf16_576_exec(const bf16_t* a, const bf16_t* b) noexcept {
#if defined(_MSC_VER) || defined(__AVX512BF16__)
    if (zen5_cpu_features().avx512_bf16) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        for (size_t r = 0; r < kMlaDecLatentWidth; r += 96) {
            acc0 = dpbf16_32_v(acc0, a + r + 0, b + r + 0);
            acc1 = dpbf16_32_v(acc1, a + r + 32, b + r + 32);
            acc2 = dpbf16_32_v(acc2, a + r + 64, b + r + 64);
        }
        return hsum_f32_v(_mm512_add_ps(_mm512_add_ps(acc0, acc1), acc2));
    }
#endif
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (size_t r = 0; r < kMlaDecLatentWidth; r += 32) {
        acc0 = _mm512_fmadd_ps(load_bf16_16_as_f32_v(a + r), load_bf16_16_as_f32_v(b + r), acc0);
        acc1 = _mm512_fmadd_ps(load_bf16_16_as_f32_v(a + r + 16), load_bf16_16_as_f32_v(b + r + 16), acc1);
    }
    return hsum_f32_v(_mm512_add_ps(acc0, acc1));
}

inline size_t mla_decode_token_bf16_offset(size_t tok_idx) noexcept {
    const size_t stripe = tok_idx / kMlaDecStripeTokens;
    const size_t within = tok_idx % kMlaDecStripeTokens;
    const size_t col = within / 16;
    const size_t core = (within % 16) / 4;
    const size_t slot = within % 4;
    return stripe * kMlaDecStripeBf16 +
           (col * 4 + core) * kDecodeGemvBf16PerWBlock +
           slot * kMlaDecLatentWidth;
}

void build_mla_decode_seq(
    npu_sequence* seq, uint32_t stripe_start, uint32_t k_blocks, uint32_t num_passes) {
    static constexpr npu_tiles kIT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int kXPktId = 0;
    constexpr int kWPktId = 1;
    // Split 4,736-BF16 column stream into 4 x 1,184 BF16 sub-lines (592 uint32 <= 1024 Shim wrap limit).
    constexpr uint32_t kSubLineBf16 = kMlaDecColStreamBf16 / 4;  // 1,184 BF16

    seq->clear_cmds();
    for (uint32_t pass = 0; pass < num_passes; ++pass) {
        const uint32_t x_off_bf16 = pass * kMlaDecXSlotBf16;
        seq->npu_dma_memcpy_nd(
            sizeof(uint16_t), 2, MM2S, kIT[0], bd_0, it_channel_0,
            {0, 0, 0, x_off_bf16}, {1, 1, 1, kMlaDecXSlotBf16}, {0, 0, 0, 1},
            kXPktId, 0, false, aggressive_cache);

        for (uint32_t col = 0; col < kColumns; ++col) {
            const uint32_t y_off_bf16 = pass * kMlaDecYPassBf16 + col * kMlaDecYPerColBf16;
            const uint32_t wa_off_bf16 = stripe_start * kMlaDecStripeBf16 + col * 4 * kDecodeGemvBf16PerWBlock;
            const uint32_t wb_off_bf16 = wa_off_bf16 + 2 * kDecodeGemvBf16PerWBlock;

            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 0, S2MM, kIT[col], bd_1, it_channel_0,
                {0, 0, 0, y_off_bf16}, {1, 1, 1, kMlaDecYPerColBf16}, {0, 0, 0, 1},
                -1, 0, true, aggressive_cache);

            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 1, MM2S, kIT[col], bd_2, it_channel_1,
                {0, 0, 0, wa_off_bf16},
                {1, k_blocks, 4, kSubLineBf16},
                {0, kMlaDecStripeBf16, kSubLineBf16, 1},
                -1, 0, false, aggressive_cache);

            const int wb_pkt = (col == 0) ? kWPktId : -1;
            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 1, MM2S, kIT[col], bd_3, it_channel_0,
                {0, 0, 0, wb_off_bf16},
                {1, k_blocks, 4, kSubLineBf16},
                {0, kMlaDecStripeBf16, kSubLineBf16, 1},
                wb_pkt, 0, false, aggressive_cache);
        }

        for (uint32_t col = 0; col < kColumns; ++col) {
            seq->npu_dma_wait(kIT[col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}

void reorder_q4k_decode_plain(uint8_t* dst, const Q4KView& w, size_t dout_pad) noexcept {
    const size_t p_valid = w.p_blocks;
    const size_t p_pad = dout_pad / kQ4nxRows;
    const size_t q = w.q_blocks;
    const auto* src = reinterpret_cast<const uint8_t*>(w.data);
    size_t offset = 0;

    for (size_t r = 0; r < p_pad; r += 4) {
        for (size_t half = 0; half < 2; ++half) {
            for (size_t c = 0; c < q; ++c) {
                for (size_t i = 0; i < 2; ++i) {
                    const size_t row = r + half * 2 + i;
                    if (row < p_valid) {
                        std::memcpy(dst + offset, src + (row * q + c) * kQ4kBlockBytes, kQ4kBlockBytes);
                    } else {
                        std::memset(dst + offset, 0, kQ4kBlockBytes);
                    }
                    offset += kQ4kBlockBytes;
                }
            }
        }
    }
}

void reorder_q4k_decode_swiglu(uint8_t* dst, const Q4KView& w) noexcept {
    const size_t half_p = w.p_blocks / 2;
    const size_t q = w.q_blocks;
    const auto* src = reinterpret_cast<const uint8_t*>(w.data);
    size_t offset = 0;

    for (size_t r = 0; r < half_p; r += 4) {
        for (size_t half = 0; half < 2; ++half) {
            // Gate blocks across K
            for (size_t c = 0; c < q; ++c) {
                for (size_t i = 0; i < 2; ++i) {
                    const size_t row = r + half * 2 + i;
                    std::memcpy(dst + offset, src + (row * q + c) * kQ4kBlockBytes, kQ4kBlockBytes);
                    offset += kQ4kBlockBytes;
                }
            }
            // Matching Up blocks across K
            for (size_t c = 0; c < q; ++c) {
                for (size_t i = 0; i < 2; ++i) {
                    const size_t row = half_p + r + half * 2 + i;
                    std::memcpy(dst + offset, src + (row * q + c) * kQ4kBlockBytes, kQ4kBlockBytes);
                    offset += kQ4kBlockBytes;
                }
            }
        }
    }
}

// Legacy 2-slot Q8_NPU decode reorder removed in M10B (Q8_NPU falls back lazily to raon_lm_head_q8.xclbin).

void append_decode_gemv_seq(
    npu_sequence* seq,
    uint32_t w_per_stream_bf16,
    uint32_t rounds,
    npu_bd_id x_bd,
    uint32_t x_offset_bf16,
    int y_arg_id,
    uint32_t y_base_bf16,
    uint32_t w_base_bf16,
    uint32_t m_tokens = 1,
    uint32_t y_tok_stride_bf16 = 0) {
    static constexpr npu_tiles kIT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int kXPktId = 0;
    constexpr int kWPktId = 1;

    const uint32_t w_per_col = 2 * w_per_stream_bf16;
    const uint32_t w_per_round = kColumns * w_per_col;

    seq->npu_dma_memcpy_nd(
        sizeof(uint16_t), 2, MM2S, kIT[0], x_bd, it_channel_0,
        {0, 0, 0, x_offset_bf16}, {1, 1, 1, kDecodeGemvSlotBf16}, {0, 0, 0, 1},
        kXPktId, 0, false, aggressive_cache);

    for (uint32_t r = 0; r < rounds; ++r) {
        const int bd_offset = static_cast<int>((r % 4) * 3);
        const npu_bd_id y_bd = static_cast<npu_bd_id>(bd_1 + bd_offset);
        const npu_bd_id wa_bd = static_cast<npu_bd_id>(bd_2 + bd_offset);
        const npu_bd_id wb_bd = static_cast<npu_bd_id>(bd_3 + bd_offset);

        for (uint32_t col = 0; col < kColumns; ++col) {
            const uint32_t y_offset = y_base_bf16 + r * kLmHeadMPerRound + col * kLmHeadMPerCol;
            const uint32_t w_offset = w_base_bf16 + r * w_per_round + col * w_per_col;

            if (m_tokens > 1) {
                seq->npu_dma_memcpy_nd(
                    sizeof(uint16_t), y_arg_id, S2MM, kIT[col], y_bd, it_channel_0,
                    {0, 0, 0, y_offset}, {1, 1, m_tokens, kLmHeadMPerCol}, {0, 0, y_tok_stride_bf16, 1},
                    -1, 0, true, normal_cache);
            } else {
                seq->npu_dma_memcpy_nd(
                    sizeof(uint16_t), y_arg_id, S2MM, kIT[col], y_bd, it_channel_0,
                    {0, 0, 0, y_offset}, {1, 1, 1, kLmHeadMPerCol}, {0, 0, 0, 1},
                    -1, 0, true, normal_cache);
            }

            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 1, MM2S, kIT[col], wa_bd, it_channel_1,
                {0, 0, 0, w_offset}, {1, 1, 1, w_per_stream_bf16}, {0, 0, 0, 1},
                -1, 0, false, aggressive_cache);

            const int wb_pkt = (col == 0) ? kWPktId : -1;
            seq->npu_dma_memcpy_nd(
                sizeof(uint16_t), 1, MM2S, kIT[col], wb_bd, it_channel_0,
                {0, 0, 0, w_offset + w_per_stream_bf16}, {1, 1, 1, w_per_stream_bf16}, {0, 0, 0, 1},
                wb_pkt, 0, false, aggressive_cache);
        }

        if (r > 2) {
            for (uint32_t col = 0; col < kColumns; ++col) {
                seq->npu_dma_wait(kIT[col], S2MM, it_channel_0);
            }
        }
    }

    const uint32_t drain = std::min<uint32_t>(rounds, 3);
    for (uint32_t d = 0; d < drain; ++d) {
        for (uint32_t col = 0; col < kColumns; ++col) {
            seq->npu_dma_wait(kIT[col], S2MM, it_channel_0);
        }
    }
}

void build_decode_gemv_seq(
    npu_sequence* seq,
    uint32_t w_per_stream_bf16,
    uint32_t rounds,
    uint32_t m_tokens = 1,
    uint32_t y_tok_stride_bf16 = 0) {
    seq->clear_cmds();
    append_decode_gemv_seq(seq, w_per_stream_bf16, rounds, bd_0, 0, 0, 0, 0, m_tokens, y_tok_stride_bf16);
    seq->cmds2seq();
}

void build_decode_fused_mlp_seq(
    npu_sequence* seq, uint32_t din, uint32_t inter_dim, uint32_t out_pad, uint32_t m_tokens = 1) {
    const uint32_t k1_blocks = din / static_cast<uint32_t>(kQ4nxCols);
    const uint32_t rounds1 = inter_dim / kLmHeadMPerRound;
    const uint32_t w1_per_stream = 4 * k1_blocks * kDecodeGemvBf16PerWBlock;
    const uint32_t gate_up_bf16 = rounds1 * kColumns * 2 * w1_per_stream;

    const uint32_t k2_blocks = inter_dim / static_cast<uint32_t>(kQ4nxCols);
    const uint32_t rounds2 = out_pad / kLmHeadMPerRound;
    const uint32_t w2_per_stream = 2 * k2_blocks * kDecodeGemvBf16PerWBlock;

    seq->clear_cmds();
    // Pass 1: gate_up fused SwiGLU (arg 2 slot 0 -> arg 2 slot 1 activation).
    append_decode_gemv_seq(
        seq, w1_per_stream, rounds1, bd_0, 0,
        2, kDecodeGemvSlotBf16 + kDecodeGemvHeaderBf16, 0,
        m_tokens, (m_tokens > 1) ? inter_dim : 0u);
    // Pass 2: down projection (arg 2 slot 1 -> arg 0 decode_bo_y).
    append_decode_gemv_seq(
        seq, w2_per_stream, rounds2, bd_13, kDecodeGemvSlotBf16,
        0, 0, gate_up_bf16,
        m_tokens, (m_tokens > 1) ? out_pad : 0u);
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

void interleave_q4k_weights_glu(uint8_t* dst, const Q4KView& w) noexcept {
    // Source w holds [gate (0..p_half-1); up (p_half..2*p_half-1)] in 32-row Q4NX blocks.
    // Core pair P owns n-slice0 = up[P], n-slice1 = gate[P], emitting contiguous silu(gate)*up channels.
    const size_t p_half = w.p_blocks / 2;
    const size_t q = w.q_blocks;
    const size_t row_bytes = q * kQ4kBlockBytes;
    const auto* src = reinterpret_cast<const uint8_t*>(w.data);

    uint8_t* out = dst;
    for (size_t P = 0; P < p_half; ++P) {
        const uint8_t* up_row = src + (p_half + P) * row_bytes;
        const uint8_t* gate_row = src + P * row_bytes;
        for (size_t c = 0; c < q; ++c) {
            std::memcpy(out, up_row + c * kQ4kBlockBytes, kQ4kBlockBytes);
            out += kQ4kBlockBytes;
            std::memcpy(out, gate_row + c * kQ4kBlockBytes, kQ4kBlockBytes);
            out += kQ4kBlockBytes;
        }
    }
}

constexpr uint32_t kMlaHeads = 32;
constexpr uint32_t kMlaCUs = 4;
constexpr uint32_t kMlaHeadGroups = kMlaHeads / kMlaCUs;  // 8
constexpr uint32_t kMlaDQk = 192;
constexpr uint32_t kMlaDV = 128;
constexpr uint32_t kMlaDVOut = kMlaDV + 8;  // 128 output channels + 8 bf16 metadata slots (FP32 m_w, l_w)
constexpr uint32_t kMlaQStride = 128;
constexpr uint32_t kMlaKvBlock = 64;
constexpr uint32_t kMlaRtpAddr = 26624;  // rtp_core_{row}_{col} in input_with_addresses.mlir
constexpr size_t kMlaDefaultKvWindow = 4096;

inline void scale_bf16_row_avx512(
    const bf16_t* src, bf16_t* dst, size_t count, float scale) noexcept {
    const __m512 scale_v = _mm512_set1_ps(scale);
    const __m512i rne_bias = _mm512_set1_epi32(0x7FFFu);
    const __m512i one_i = _mm512_set1_epi32(1);
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        const __m512 scaled = _mm512_mul_ps(f, scale_v);
        const __m512i u = _mm512_castps_si512(scaled);
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one_i);
        const __m512i rounded = _mm512_add_epi32(_mm512_add_epi32(u, rne_bias), lsb);
        const __m256i out16 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), out16);
    }
    for (; i < count; ++i) {
        dst[i] = f32_to_bf16_rne(bf16_to_f32(src[i]) * scale);
    }
}

void build_mla_prefill_seq(
    npu_sequence* seq,
    uint32_t active_l_begin,
    uint32_t active_q_chunks,
    uint32_t round_skip,
    uint32_t kv_win_start,
    uint32_t kv_win_blocks,
    uint32_t t_pad,
    uint32_t kv_pad) {
    static constexpr npu_tiles kIT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    seq->clear_cmds();

    for (uint32_t row = 2; row < 6; ++row) {
        for (uint32_t col = 0; col < kColumns; ++col) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, kMlaRtpAddr + 0, static_cast<int>(active_l_begin));
            seq->rtp_write(tile, kMlaRtpAddr + 4, static_cast<int>(active_q_chunks));
            seq->rtp_write(tile, kMlaRtpAddr + 8, static_cast<int>(kv_win_blocks));
            seq->rtp_write(tile, kMlaRtpAddr + 12, static_cast<int>(kv_win_start));
        }
    }

    const uint32_t kv_head_elems = kv_pad * (kMlaDQk + kMlaDV);
    const uint32_t k_head_elems = kv_pad * kMlaDQk;

    for (uint32_t hg = 0; hg < kMlaHeadGroups; ++hg) {
        for (uint32_t round = 0; round < active_q_chunks; ++round) {
            const uint32_t lq_cur = active_l_begin + round * kMlaQStride;
            const uint32_t kv_blocks = std::min<uint32_t>(
                kv_win_blocks,
                (lq_cur + kMlaQStride - kv_win_start + (kMlaKvBlock - 1)) / kMlaKvBlock);
            const uint32_t q_round = round_skip + round;
            const int bd_offset = static_cast<int>((round % 2) * 8);

            for (uint32_t cu = 0; cu < kMlaCUs; ++cu) {
                const uint32_t h = hg * kMlaCUs + cu;
                const uint32_t q_base = h * t_pad * kMlaDQk + q_round * kMlaQStride * kMlaDQk;
                const uint32_t o_base = h * t_pad * kMlaDVOut + q_round * kMlaQStride * kMlaDVOut;
                const uint32_t kv_base = h * kv_head_elems;
                const uint32_t even_col = 2 * cu;
                const uint32_t odd_col = 2 * cu + 1;

                // Receive O (+ FP32 m_w, l_w metadata): rows 0..63 on IT[even_col], rows 64..127 on IT[odd_col]
                seq->npu_dma_memcpy_nd(
                    2, 0, S2MM, kIT[even_col], static_cast<npu_bd_id>(bd_offset + 0), it_channel_0,
                    {0, 0, 0, o_base},
                    {1, 1, 64, kMlaDVOut}, {0, 0, kMlaDVOut, 1},
                    -1, 0, true);
                seq->npu_dma_memcpy_nd(
                    2, 0, S2MM, kIT[odd_col], static_cast<npu_bd_id>(bd_offset + 0), it_channel_0,
                    {0, 0, 0, o_base + 64u * kMlaDVOut},
                    {1, 1, 64, kMlaDVOut}, {0, 0, kMlaDVOut, 1},
                    -1, 0, true);

                // Send Q: rows 0..63 on IT[even_col] ch0, rows 64..127 on IT[even_col] ch1
                seq->npu_dma_memcpy_nd(
                    2, 1, MM2S, kIT[even_col], static_cast<npu_bd_id>(bd_offset + 1), it_channel_0,
                    {0, 0, 0, q_base},
                    {1, 1, 64, kMlaDQk}, {0, 0, kMlaDQk, 1},
                    -1, 0, false);
                seq->npu_dma_memcpy_nd(
                    2, 1, MM2S, kIT[even_col], static_cast<npu_bd_id>(bd_offset + 2), it_channel_1,
                    {0, 0, 0, q_base + 64u * kMlaDQk},
                    {1, 1, 64, kMlaDQk}, {0, 0, kMlaDQk, 1},
                    -1, 0, false);

                // Send K (ch0) and V (ch1) from IT[odd_col]
                seq->npu_dma_memcpy_nd(
                    2, 2, MM2S, kIT[odd_col], static_cast<npu_bd_id>(bd_offset + 3), it_channel_0,
                    {0, 0, 0, kv_base},
                    {1, kv_blocks, kMlaKvBlock, kMlaDQk}, {0, kMlaKvBlock * kMlaDQk, kMlaDQk, 1},
                    -1, 0, false);
                seq->npu_dma_memcpy_nd(
                    2, 2, MM2S, kIT[odd_col], static_cast<npu_bd_id>(bd_offset + 4), it_channel_1,
                    {0, 0, 0, kv_base + k_head_elems},
                    {1, kv_blocks, kMlaKvBlock, kMlaDV}, {0, kMlaKvBlock * kMlaDV, kMlaDV, 1},
                    -1, 0, false);
            }

            if (round > 0) {
                for (uint32_t col = 0; col < kColumns; ++col) {
                    seq->npu_dma_wait(kIT[col], S2MM, it_channel_0);
                }
            }
        }
        for (uint32_t col = 0; col < kColumns; ++col) {
            seq->npu_dma_wait(kIT[col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}

std::string discover_sibling_file(
    const std::string& explicit_path,
    const std::string& anchor_a,
    const std::string& anchor_b,
    const char* filename) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!explicit_path.empty() && fs::exists(explicit_path, ec)) {
        return explicit_path;
    }
    for (const std::string& anchor : {anchor_a, anchor_b}) {
        if (anchor.empty()) continue;
        const fs::path cand = fs::path(anchor).parent_path() / filename;
        if (fs::exists(cand, ec)) {
            return cand.string();
        }
    }
    return {};
}

double cosine_bf16_local(const bf16_t* a, const bf16_t* b, size_t n) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(bf16_to_f32(a[i]));
        const double vb = static_cast<double>(bf16_to_f32(b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void fill_synthetic_q4nx_blocks(std::vector<int8_t>& buf, size_t num_blocks) {
    buf.assign(num_blocks * kQ4kBlockBytes, 0);
    auto* base = reinterpret_cast<uint8_t*>(buf.data());
    for (size_t b = 0; b < num_blocks; ++b) {
        uint8_t* blk = base + b * kQ4kBlockBytes;
        for (size_t j = 0; j < 256; ++j) {
            blk[j] = static_cast<uint8_t>(1u + ((b + j) % 4u));
            blk[256 + j] = static_cast<uint8_t>(1u + ((b + j) % 3u));
        }
        for (size_t j = 0; j < 4096; ++j) {
            const uint8_t lo = static_cast<uint8_t>((j * 13u + b + 5u) & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>((j * 7u + b + 3u) & 0x0Fu);
            blk[512 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
        auto* s_ptr = reinterpret_cast<bf16_t*>(blk + 4608);
        auto* m_ptr = reinterpret_cast<bf16_t*>(blk + 4672);
        for (size_t j = 0; j < 32; ++j) {
            s_ptr[j] = f32_to_bf16_rne(0.05f + 0.01f * static_cast<float>((b + j) % 5u));
            m_ptr[j] = f32_to_bf16_rne(-0.02f - 0.005f * static_cast<float>((b + j) % 4u));
        }
    }
}

}  // namespace

struct XrtNpuLinearExecutor::Impl {
    FixedThreadPool& pool;
    CpuAvx512LinearExecutor cpu_fallback;
    size_t npu_min_tokens = 16;
    bool enabled = false;
    bool has_rtm_glu = false;
    bool prefill_mlp_runlist_enabled = false;
    std::atomic<uint64_t> dispatch_count{0};
    std::atomic<uint64_t> cpu_fallback_calls{0};
    uint64_t timed_npu_calls = 0;
    uint64_t timed_dispatches = 0;
    double h2d_ms = 0.0;
    double ert_ms = 0.0;
    double d2h_ms = 0.0;

    std::mutex mutex;
    std::unique_ptr<npu_rt::device> device;
    std::unique_ptr<RaonContextMgr> mm_ctx;
    std::unique_ptr<RaonContextMgr> lm_head_ctx;
    std::unique_ptr<RaonContextMgr> decode_ctx;
    std::unique_ptr<RaonContextMgr> mla_prefill_ctx;
    RaonContextMgr* mla_host_ctx = nullptr;
#if !defined(FLM_USE_HRX)
    RaonSwitchSet prefill_switches;
    RaonSwitchSet decode_switches;
#endif
    bool prefill_switch_active = false;
    bool decode_split_switch_active = false;
    bool mla_dirty_in_mm_ctx = false;
    bool mla_dirty_in_dec_ctx = false;
    enum class NpuArrayOwner { kNone, kMm, kDecQ4k, kOther };
    NpuArrayOwner last_npu_ctx = NpuArrayOwner::kNone;
    std::chrono::steady_clock::time_point last_mm_finish_tp{};
    std::chrono::steady_clock::time_point last_dec_finish_tp{};
    std::string mm_xclbin_path;
    std::string decode_gemv_xclbin_path;
    std::string mla_prefill_xclbin_path;
    std::string decode_q4k_xclbin_path;
    std::string decode_split_switch_path;
    bool lm_head_enabled = false;
    bool lm_head_ready = false;
    bool decode_gemv_enabled = false;
    bool mla_prefill_enabled = false;
    bool mla_decode_enabled = false;
    bool async_overlap_enabled = true;
    size_t decode_gemv_min_bytes = 3 * 1024 * 1024;
    size_t m2_decode_gemv_min_bytes = 1536 * 1024;
    size_t mla_prefill_min_kv = 256;
    size_t mla_decode_min_kv = 1024;
    size_t mla_kv_window = kMlaDefaultKvWindow;
    uint32_t lm_head_din = 0;
    uint32_t lm_head_vocab_valid = 0;
    uint32_t lm_head_vocab_pad = 0;
    const int8_t* lm_head_w_ptr = nullptr;

    buffer<uint16_t> shared_bo_x;
    buffer<uint16_t> shared_bo_y;
    buffer<uint16_t> shared_bo_mlp_out;

    struct ShapeKey {
        uint32_t din;
        uint32_t dout_pad;
        uint32_t m_core;
        bool glu;
        bool operator<(const ShapeKey& o) const noexcept {
            if (din != o.din) return din < o.din;
            if (dout_pad != o.dout_pad) return dout_pad < o.dout_pad;
            if (m_core != o.m_core) return m_core < o.m_core;
            return glu < o.glu;
        }
    };

    struct PreparedWeight {
        uint32_t din = 0;
        uint32_t dout_valid = 0;
        uint32_t dout_pad = 0;
        bool glu = false;
        buffer<uint8_t> weight_bo;
        std::map<uint32_t, npu_rt::run> runs_by_m;
    };

    std::map<ShapeKey, npu_app> apps;
    std::unordered_map<const int8_t*, PreparedWeight> weights;
    std::unordered_map<const int8_t*, PreparedWeight> glu_weights;

    std::string lm_head_xclbin_path;
    npu_app lm_head_app;
    buffer<uint16_t> lm_head_bo_x;
    buffer<uint16_t> lm_head_bo_y;
    buffer<uint8_t> lm_head_bo_w;
    npu_rt::run lm_head_run;

    struct DecodeShapeKey {
        uint32_t w_per_stream_bf16;
        uint32_t rounds;
        uint32_t m_tokens = 1;
        uint32_t y_tok_stride_bf16 = 0;
        bool operator<(const DecodeShapeKey& o) const noexcept {
            return std::tie(w_per_stream_bf16, rounds, m_tokens, y_tok_stride_bf16) <
                   std::tie(o.w_per_stream_bf16, o.rounds, o.m_tokens, o.y_tok_stride_bf16);
        }
    };

    struct PreparedDecodeWeight {
        uint32_t din = 0;
        uint32_t dout_valid = 0;
        uint32_t dout_pad = 0;
        uint32_t k_blocks = 0;
        uint32_t rounds = 0;
        uint32_t w_per_stream_bf16 = 0;
        buffer<uint8_t> weight_bo;
        npu_rt::run run;
        npu_rt::run run_m2;
    };

    struct PreparedDecodeMlp {
        uint32_t din = 0;
        uint32_t inter_dim = 0;
        uint32_t out_valid = 0;
        uint32_t out_pad = 0;
        uint32_t k_in_blocks = 0;
        uint32_t rounds1 = 0;
        buffer<uint8_t> weight_bo;
        npu_app app;
        npu_rt::run run;
        npu_app app_m2;
        npu_rt::run run_m2;
    };

    buffer<uint16_t> decode_bo_x;
    buffer<uint16_t> decode_bo_y;
    struct Slot1HdrCache {
        bool valid = false;
        uint32_t k_blocks = 0;
        uint32_t rounds = 0;
        uint32_t mode = 0;
    } decode_slot1_hdr_;
    std::map<DecodeShapeKey, npu_app> decode_apps;
    std::unordered_map<const int8_t*, PreparedDecodeWeight> decode_weights;
    std::unordered_map<const int8_t*, PreparedDecodeMlp> decode_mlps;

    struct MlaDecodeKey {
        uint32_t stripe_start;
        uint32_t k_blocks;
        uint32_t num_passes;
        bool operator<(const MlaDecodeKey& o) const noexcept {
            return std::tie(stripe_start, k_blocks, num_passes) <
                   std::tie(o.stripe_start, o.k_blocks, o.num_passes);
        }
    };
    struct MlaDecodeKvLayer {
        buffer<uint16_t> bo;
        size_t cap_stripes = 0;
        size_t bo_generation = 0;
        std::map<MlaDecodeKey, npu_rt::run> runs;
    };
    buffer<uint16_t> mla_decode_bo_y;
    std::map<MlaDecodeKey, npu_app> mla_decode_apps;
    std::array<MlaDecodeKvLayer, 7> mla_decode_kv_layers;

    struct MlaShapeKey {
        uint32_t active_l_begin;
        uint32_t active_q_chunks;
        uint32_t round_skip;
        uint32_t kv_win_start;
        uint32_t kv_win_blocks;
        uint32_t t_pad;
        uint32_t kv_pad;
        bool operator<(const MlaShapeKey& o) const noexcept {
            return std::tie(active_l_begin, active_q_chunks, round_skip,
                            kv_win_start, kv_win_blocks, t_pad, kv_pad) <
                   std::tie(o.active_l_begin, o.active_q_chunks, o.round_skip,
                            o.kv_win_start, o.kv_win_blocks, o.t_pad, o.kv_pad);
        }
    };
    struct PendingDecodeAsync {
        uint64_t token = 0;
        npu_rt::run* run = nullptr;
        const char* tag = nullptr;
        bf16_t* dst0 = nullptr;
        bf16_t* dst1 = nullptr;
        size_t valid_elems = 0;
        size_t y_tok_stride_bf16 = 0;
        bool is_m2 = false;
    };
    PendingDecodeAsync pending_async;
    uint64_t next_async_token = 1;

    struct MlaAppRun {
        npu_app app;
        std::array<npu_rt::run, 2> runs;
    };
    size_t mla_cap_t_pad = 0;
    size_t mla_cap_kv_pad = 0;
    size_t mla_slot1_t_pad = 0;
    size_t mla_slot1_kv_pad = 0;
    buffer<uint16_t> mla_bo_q;
    std::array<buffer<uint16_t>, 2> mla_bo_kv;
    std::array<buffer<uint16_t>, 2> mla_bo_o;
    std::map<MlaShapeKey, MlaAppRun> mla_apps;

    Impl(FixedThreadPool& pool_in, const XrtExecutorConfig& cfg)
        : pool(pool_in),
          cpu_fallback(pool_in),
          npu_min_tokens(cfg.npu_min_tokens),
          decode_gemv_min_bytes(cfg.decode_gemv_min_bytes),
          mla_prefill_min_kv(cfg.mla_prefill_min_kv),
          mla_decode_min_kv(cfg.mla_decode_min_kv),
          mm_xclbin_path(cfg.mm_xclbin_path),
          decode_gemv_xclbin_path(cfg.decode_gemv_xclbin_path),
          mla_prefill_xclbin_path(cfg.mla_prefill_xclbin_path),
          lm_head_xclbin_path(cfg.lm_head_xclbin_path) {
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
        if (pool.game_mode() || parse_env_truthy(std::getenv("RAON_GAME_MODE"))) {
            // Game-coexistence mode: offload all Q4_K M=1/M=2 decode GEMVs to NPU to avoid CPU wakeups,
            // and offload MLA decode (>=1024) where M=2 8-head NPU beats E-core CPU Shared-KV.
            decode_gemv_min_bytes = 0;
            m2_decode_gemv_min_bytes = 0;
            mla_decode_min_kv = std::min<size_t>(mla_decode_min_kv, 1024);
        }
        if (const char* env_mla_dec = std::getenv("RAON_MLA_DECODE_NPU_MIN_KV")) {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(env_mla_dec, &end, 10);
            if (end != env_mla_dec) {
                mla_decode_min_kv = static_cast<size_t>(parsed);
            }
        }
        m2_decode_gemv_min_bytes = std::min<size_t>(decode_gemv_min_bytes, 1536 * 1024);
        if (const char* env_dmb = std::getenv("RAON_DECODE_NPU_MIN_MB")) {
            char* end = nullptr;
            const double parsed_mb = std::strtod(env_dmb, &end);
            if (end != env_dmb && parsed_mb >= 0.0) {
                decode_gemv_min_bytes = static_cast<size_t>(parsed_mb * 1024.0 * 1024.0);
                m2_decode_gemv_min_bytes = decode_gemv_min_bytes;
            }
        }
        if (const char* env_m2_dmb = std::getenv("RAON_M2_DECODE_NPU_MIN_MB")) {
            char* end = nullptr;
            const double parsed_mb = std::strtod(env_m2_dmb, &end);
            if (end != env_m2_dmb && parsed_mb >= 0.0) {
                m2_decode_gemv_min_bytes = static_cast<size_t>(parsed_mb * 1024.0 * 1024.0);
            }
        }
        bool disable_mla_env = false;
        if (const char* env_mla = std::getenv("RAON_MLA_NPU_MIN_KV")) {
            char* end = nullptr;
            const unsigned long parsed_mla = std::strtoul(env_mla, &end, 10);
            if (end != env_mla) {
                if (parsed_mla == 0) {
                    disable_mla_env = true;
                } else {
                    mla_prefill_min_kv = static_cast<size_t>(parsed_mla);
                }
            }
        }
        if (const char* env_win = std::getenv("RAON_MLA_KV_WIN")) {
            char* end = nullptr;
            const unsigned long parsed_win = std::strtoul(env_win, &end, 10);
            if (end != env_win && parsed_win >= 128) {
                const size_t rounded = round_up(static_cast<size_t>(parsed_win), kMlaQStride);
                mla_kv_window = std::clamp<size_t>(rounded, 128, 32768);
            }
        }

        if (cfg.mm_xclbin_path.empty()) {
            throw std::invalid_argument("XrtNpuLinearExecutor requires mm_xclbin_path");
        }
        has_rtm_glu = cfg.enable_rtm_glu &&
            (cfg.mm_xclbin_path.find("mm_rtm2_glu") != std::string::npos);
        prefill_mlp_runlist_enabled =
            has_rtm_glu && !cfg.enable_preemption &&
            !parse_env_truthy(std::getenv("RAON_NO_PREFILL_MLP_RUNLIST"));

#if defined(FLM_USE_HRX)
        (void)cfg.borrowed_xcl_handle;
        device = std::make_unique<npu_rt::device>(0u);
#else
        if (cfg.borrowed_xcl_handle != nullptr) {
            device = std::make_unique<npu_rt::device>(
                reinterpret_cast<xclDeviceHandle>(cfg.borrowed_xcl_handle));
        } else {
            device = std::make_unique<npu_rt::device>(0u);
        }
#endif

        mm_ctx = std::make_unique<RaonContextMgr>(
            npu_device::device_npu2, device.get(), cfg.mm_xclbin_path, cfg.enable_preemption);

        shared_bo_x = mm_ctx->create_bo_buffer<uint16_t>(kChunkM * kMaxDin);
        shared_bo_y = mm_ctx->create_bo_buffer<uint16_t>(kChunkM * kMaxDoutPad);
        shared_bo_mlp_out = mm_ctx->create_bo_buffer<uint16_t>(kChunkM * kMaxPrefillMlpOutPad);
        shared_bo_x.memset(0);
        shared_bo_y.memset(0);
        shared_bo_mlp_out.memset(0);
        shared_bo_x.sync_to_device();
        shared_bo_y.sync_to_device();
        shared_bo_mlp_out.sync_to_device();

        const bool no_switch_env = parse_env_truthy(std::getenv("RAON_NO_SWITCH"));
        decode_q4k_xclbin_path = discover_sibling_file(
            cfg.decode_q4k_xclbin_path,
            cfg.decode_gemv_xclbin_path,
            cfg.mla_prefill_xclbin_path,
            "raon_decode_q4k.xclbin");
        decode_split_switch_path = discover_sibling_file(
            cfg.decode_split_switch_path,
            cfg.decode_gemv_xclbin_path,
            cfg.mla_prefill_xclbin_path,
            "raon_decode_split.switches");

        if (!cfg.decode_gemv_xclbin_path.empty()) {
#if !defined(FLM_USE_HRX)
            const bool want_decode_split =
                parse_env_truthy(std::getenv("RAON_DECODE_SPLIT_SWITCH")) &&
                !no_switch_env && !cfg.enable_preemption &&
                !decode_q4k_xclbin_path.empty() && !decode_split_switch_path.empty();
            const std::string dec_xclbin_to_open =
                want_decode_split ? decode_q4k_xclbin_path : cfg.decode_gemv_xclbin_path;
            decode_ctx = std::make_unique<RaonContextMgr>(
                npu_device::device_npu2, device.get(), dec_xclbin_to_open, cfg.enable_preemption);
            if (want_decode_split) {
                decode_switches.load_file(decode_split_switch_path, *decode_ctx);
                decode_split_switch_active =
                    decode_switches.has("cold_dec_q4k") &&
                    decode_switches.has("cold_dec_mla") &&
                    decode_switches.has("dec_q4k_then_dec_mla") &&
                    decode_switches.has("dec_mla_then_dec_q4k") &&
                    decode_switches.has("dec_q4k_then_dec_mla_pm") &&
                    decode_switches.has("dec_mla_then_dec_q4k_pm");
            }
#else
            (void)no_switch_env;
            decode_ctx = std::make_unique<RaonContextMgr>(
                npu_device::device_npu2, device.get(), cfg.decode_gemv_xclbin_path, cfg.enable_preemption);
#endif
            const size_t dec_x_bf16 = std::max<size_t>(
                2u * static_cast<size_t>(kDecodeGemvSlotBf16),
                static_cast<size_t>(kMlaDecMaxPasses) * kMlaDecXSlotBf16);
            decode_bo_x = decode_ctx->create_bo_buffer<uint16_t>(dec_x_bf16);
            decode_bo_y = decode_ctx->create_bo_buffer<uint16_t>(2u * kLmHeadVocabPadded);
            mla_decode_bo_y = decode_ctx->create_bo_buffer<uint16_t>(
                static_cast<size_t>(kMlaDecMaxPasses) * kMlaDecYPassBf16);
            decode_bo_x.memset(0);
            decode_bo_y.memset(0);
            mla_decode_bo_y.memset(0);
            decode_bo_x.sync_to_device();
            decode_bo_y.sync_to_device();
            mla_decode_bo_y.sync_to_device();
            decode_gemv_enabled = true;
            mla_decode_enabled = (mla_decode_min_kv > 0);
        }
        if (!lm_head_xclbin_path.empty()) {
            lm_head_enabled = true;
        }
        if (!disable_mla_env && !cfg.mla_prefill_xclbin_path.empty()) {
#if !defined(FLM_USE_HRX)
            const std::string prefill_sw_path = discover_sibling_file(
                cfg.prefill_switch_path,
                cfg.mla_prefill_xclbin_path,
                cfg.mm_xclbin_path,
                "raon_prefill.switches");
            if (!no_switch_env && has_rtm_glu && !cfg.enable_preemption && !prefill_sw_path.empty()) {
                prefill_switches.load_file(prefill_sw_path, *mm_ctx);
                if (prefill_switches.has("cold_mm") &&
                    prefill_switches.has("cold_mla") &&
                    prefill_switches.has("mm_then_mla") &&
                    prefill_switches.has("mla_then_mm")) {
                    prefill_switch_active = true;
                    mla_host_ctx = mm_ctx.get();
                } else {
                    prefill_switches.reset();
                }
            }
#endif
            if (!prefill_switch_active) {
                mla_prefill_ctx = std::make_unique<RaonContextMgr>(
                    npu_device::device_npu2, device.get(), cfg.mla_prefill_xclbin_path, cfg.enable_preemption);
                mla_host_ctx = mla_prefill_ctx.get();
            }
            mla_prefill_enabled = true;
        }
        if (parse_env_truthy(std::getenv("RAON_DISABLE_ASYNC_OVERLAP"))) {
            async_overlap_enabled = false;
        }

        enabled = true;
    }

    ~Impl() {
        std::lock_guard<std::mutex> lock(mutex);
        drain_pending_async_locked();
    }

    npu_app& get_or_build_app(uint32_t din, uint32_t dout_pad, uint32_t m_core, bool glu) {
        const ShapeKey key{din, dout_pad, m_core, glu};
        auto it = apps.find(key);
        if (it != apps.end()) {
            return it->second;
        }
        npu_app app = mm_ctx->create_app();
        build_dequant_mm_rtm_seq(app.seq(), din, dout_pad, m_core, glu, has_rtm_glu);
        auto [inserted, _] = apps.emplace(key, std::move(app));
        return inserted->second;
    }

    npu_rt::run& get_or_build_run(PreparedWeight& pw, uint32_t m_core) {
        auto it = pw.runs_by_m.find(m_core);
        if (it != pw.runs_by_m.end()) {
            return it->second;
        }
        npu_app& app = get_or_build_app(pw.din, pw.dout_pad, m_core, pw.glu);
        auto [inserted, _] = pw.runs_by_m.emplace(
            m_core, app.create_run(shared_bo_y, shared_bo_x, pw.weight_bo));
        return inserted->second;
    }

    PreparedWeight* prepare_locked(const Q4KView& w, bool glu) {
        if (!enabled || !w.data || w.rows == 0 || w.cols == 0) {
            return nullptr;
        }
        if ((w.cols % kDesiredK) != 0 || w.cols > kMaxDin) {
            return nullptr;
        }
        if (glu && (!has_rtm_glu || (w.rows % 1024) != 0)) {
            return nullptr;
        }
        const uint32_t dout_pad = static_cast<uint32_t>(round_up(w.rows, kPadDoutAlign));
        if (dout_pad > kMaxDoutPad) {
            return nullptr;
        }

        auto& table = glu ? glu_weights : weights;
        auto existing = table.find(w.data);
        if (existing != table.end()) {
            return &existing->second;
        }

        const uint32_t din = static_cast<uint32_t>(w.cols);
        const size_t bo_bytes = q4k_bytes(dout_pad, din);

        PreparedWeight pw;
        pw.din = din;
        pw.dout_valid = static_cast<uint32_t>(w.rows);
        pw.dout_pad = dout_pad;
        pw.glu = glu;
        pw.weight_bo = mm_ctx->create_bo_buffer<uint8_t>(bo_bytes);
        if (glu) {
            interleave_q4k_weights_glu(pw.weight_bo.data(), w);
        } else {
            interleave_q4k_weights_2rows(pw.weight_bo.data(), w, dout_pad);
        }
        pw.weight_bo.sync_to_device();

        auto [inserted, _] = table.emplace(w.data, std::move(pw));
        get_or_build_run(inserted->second, kDesiredM);
        return &inserted->second;
    }

    npu_app& get_or_build_decode_app(
        uint32_t w_per_stream_bf16,
        uint32_t rounds,
        uint32_t m_tokens = 1,
        uint32_t y_tok_stride_bf16 = 0) {
        const DecodeShapeKey key{w_per_stream_bf16, rounds, m_tokens, y_tok_stride_bf16};
        auto it = decode_apps.find(key);
        if (it != decode_apps.end()) {
            return it->second;
        }
        npu_app app = decode_ctx->create_app();
        build_decode_gemv_seq(app.seq(), w_per_stream_bf16, rounds, m_tokens, y_tok_stride_bf16);
        auto [inserted, _] = decode_apps.emplace(key, std::move(app));
        return inserted->second;
    }

    PreparedDecodeWeight* prepare_decode_gemv_locked(const Q4KView& w, size_t min_bytes) {
        if (!decode_gemv_enabled || !w.data || w.rows == 0 || w.cols == 0) {
            return nullptr;
        }
        if ((w.cols % kQ4nxCols) != 0 || w.cols > kDecodeGemvMaxK ||
            (w.rows % kQ4nxRows) != 0) {
            return nullptr;
        }
        if (q4k_bytes(w.rows, w.cols) < min_bytes) {
            return nullptr;
        }
        auto existing = decode_weights.find(w.data);
        if (existing != decode_weights.end()) {
            return &existing->second;
        }

        const uint32_t din = static_cast<uint32_t>(w.cols);
        const uint32_t k_blocks = din / static_cast<uint32_t>(kQ4nxCols);
        const uint32_t dout_pad = static_cast<uint32_t>(round_up(w.rows, kLmHeadMPerRound));
        const uint32_t rounds = dout_pad / kLmHeadMPerRound;
        const uint32_t w_per_stream = 2 * k_blocks * kDecodeGemvBf16PerWBlock;
        const size_t bo_bytes = (dout_pad / kQ4nxRows) * w.q_blocks * kQ4kBlockBytes;

        PreparedDecodeWeight dw;
        dw.din = din;
        dw.dout_valid = static_cast<uint32_t>(w.rows);
        dw.dout_pad = dout_pad;
        dw.k_blocks = k_blocks;
        dw.rounds = rounds;
        dw.w_per_stream_bf16 = w_per_stream;
        dw.weight_bo = decode_ctx->create_bo_buffer<uint8_t>(bo_bytes);
        reorder_q4k_decode_plain(dw.weight_bo.data(), w, dout_pad);
        dw.weight_bo.sync_to_device();

        npu_app& app = get_or_build_decode_app(w_per_stream, rounds);
        dw.run = app.create_run(decode_bo_y, dw.weight_bo, decode_bo_x);

        auto [inserted, _] = decode_weights.emplace(w.data, std::move(dw));
        return &inserted->second;
    }

    PreparedDecodeMlp* prepare_decode_mlp_locked(const Q4KView& gate_up, const Q4KView& down) {
        if (!decode_gemv_enabled || !gate_up.data || !down.data) {
            return nullptr;
        }
        const size_t inter_dim = gate_up.rows / 2;
        if (gate_up.cols > kDecodeGemvMaxK || (gate_up.cols % kQ4nxCols) != 0 ||
            inter_dim == 0 || (inter_dim % kLmHeadMPerRound) != 0 ||
            inter_dim > kDecodeGemvMaxK || down.cols != inter_dim ||
            (down.rows % kQ4nxRows) != 0) {
            return nullptr;
        }
        auto existing = decode_mlps.find(gate_up.data);
        if (existing != decode_mlps.end()) {
            return &existing->second;
        }

        const uint32_t din = static_cast<uint32_t>(gate_up.cols);
        const uint32_t inter = static_cast<uint32_t>(inter_dim);
        const uint32_t out_valid = static_cast<uint32_t>(down.rows);
        const uint32_t out_pad = static_cast<uint32_t>(round_up(out_valid, kLmHeadMPerRound));
        const size_t gu_bytes = q4k_bytes(gate_up.rows, din);
        const size_t down_bytes = q4k_bytes(out_pad, inter);

        PreparedDecodeMlp pm;
        pm.din = din;
        pm.inter_dim = inter;
        pm.out_valid = out_valid;
        pm.out_pad = out_pad;
        pm.k_in_blocks = din / static_cast<uint32_t>(kQ4nxCols);
        pm.rounds1 = inter / kLmHeadMPerRound;
        pm.weight_bo = decode_ctx->create_bo_buffer<uint8_t>(gu_bytes + down_bytes);
        reorder_q4k_decode_swiglu(pm.weight_bo.data(), gate_up);
        reorder_q4k_decode_plain(pm.weight_bo.data() + gu_bytes, down, out_pad);
        pm.weight_bo.sync_to_device();

        pm.app = decode_ctx->create_app();
        build_decode_fused_mlp_seq(pm.app.seq(), din, inter, out_pad, 1);
        pm.run = pm.app.create_run(decode_bo_y, pm.weight_bo, decode_bo_x);

        auto [inserted, _] = decode_mlps.emplace(gate_up.data, std::move(pm));
        return &inserted->second;
    }

    void sync_decode_y(bf16_t* dst, size_t valid_elems) {
        // Windows XRT FROM_DEVICE sync on <=4 KiB ranges intermittently leaves a stale
        // cache line on 1536-row outputs; enforce a >=16 KiB floor matching normal NPU outputs.
        constexpr size_t kMinFromDeviceSyncBytes = 16384;
        const size_t y_sync_bytes = std::min<size_t>(
            bo_byte_size(decode_bo_y),
            std::max<size_t>(kMinFromDeviceSyncBytes, round_up(valid_elems * sizeof(bf16_t), 4096)));
        sync_bo_from_device(decode_bo_y, y_sync_bytes, 0);
        const auto* bo_y = reinterpret_cast<const bf16_t*>(decode_bo_y.data());
        std::memcpy(dst, bo_y, valid_elems * sizeof(bf16_t));
    }

    void sync_decode_y_m2(bf16_t* dst0, bf16_t* dst1, size_t valid_elems, size_t y_tok_stride_bf16) {
        constexpr size_t kMinFromDeviceSyncBytes = 16384;
        const size_t total_span = y_tok_stride_bf16 + valid_elems;
        const size_t y_sync_bytes = std::min<size_t>(
            bo_byte_size(decode_bo_y),
            std::max<size_t>(kMinFromDeviceSyncBytes, round_up(total_span * sizeof(bf16_t), 4096)));
        sync_bo_from_device(decode_bo_y, y_sync_bytes, 0);
        const auto* bo_y = reinterpret_cast<const bf16_t*>(decode_bo_y.data());
        std::memcpy(dst0, bo_y, valid_elems * sizeof(bf16_t));
        std::memcpy(dst1, bo_y + y_tok_stride_bf16, valid_elems * sizeof(bf16_t));
    }

    void sync_decode_mlp_x_locked(
        const bf16_t* x,
        size_t x_elems,
        uint32_t k1,
        uint32_t r1,
        uint32_t m1,
        uint32_t k2,
        uint32_t r2,
        uint32_t m2) {
        auto* slot0 = reinterpret_cast<bf16_t*>(decode_bo_x.data());
        write_decode_header(slot0, k1, r1, m1);
        std::memcpy(slot0 + kDecodeGemvHeaderBf16, x, x_elems * sizeof(bf16_t));
        const size_t x0_sync_bytes = std::min<size_t>(
            bo_byte_size(decode_bo_x),
            round_up((kDecodeGemvHeaderBf16 + x_elems) * sizeof(bf16_t), 4096));
        sync_bo_to_device(decode_bo_x, x0_sync_bytes, 0);

        if (!decode_slot1_hdr_.valid ||
            decode_slot1_hdr_.k_blocks != k2 ||
            decode_slot1_hdr_.rounds != r2 ||
            decode_slot1_hdr_.mode != m2) {
            write_decode_header(slot0 + kDecodeGemvSlotBf16, k2, r2, m2);
            constexpr size_t kSlot1ByteOff = static_cast<size_t>(kDecodeGemvSlotBf16) * sizeof(bf16_t);
            constexpr size_t kSlot1PageOff = kSlot1ByteOff & ~size_t(4095);
            constexpr size_t kSlot1SyncLen =
                (((kSlot1ByteOff - kSlot1PageOff) + static_cast<size_t>(kDecodeGemvHeaderBf16) * sizeof(bf16_t) + 4095) / 4096) * 4096;
            const size_t clamped_len = std::min<size_t>(bo_byte_size(decode_bo_x) - kSlot1PageOff, kSlot1SyncLen);
            sync_bo_to_device(decode_bo_x, clamped_len, kSlot1PageOff);
            decode_slot1_hdr_ = {true, k2, r2, m2};
        }
    }

    void finish_pending_async_locked(uint64_t expected_token) {
        if (pending_async.token == 0 ||
            (expected_token != 0 && pending_async.token != expected_token)) {
            return;
        }
        using clock = std::chrono::steady_clock;
        const auto t1 = clock::now();
        flm::npu::wait_for_completion(*pending_async.run, pending_async.tag);
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        if (pending_async.is_m2) {
            sync_decode_y_m2(
                pending_async.dst0,
                pending_async.dst1,
                pending_async.valid_elems,
                pending_async.y_tok_stride_bf16);
        } else {
            sync_decode_y(pending_async.dst0, pending_async.valid_elems);
        }
        const auto t3 = clock::now();

        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        pending_async = PendingDecodeAsync{};
        last_npu_ctx = decode_split_switch_active ? NpuArrayOwner::kDecQ4k : NpuArrayOwner::kOther;
        last_dec_finish_tp = clock::now();
    }

    void ensure_dec_q4k_clean_locked() {
#if !defined(FLM_USE_HRX)
        if (!decode_split_switch_active || !mla_dirty_in_dec_ctx) {
            return;
        }
        RaonArrayLock lock(true);
        npu_rt::run r = decode_switches.make_run("cold_dec_q4k");
        r.start();
        flm::npu::wait_for_completion(r, "raon_dec_q4k_recover");
        mla_dirty_in_dec_ctx = false;
        last_npu_ctx = NpuArrayOwner::kDecQ4k;
        last_dec_finish_tp = std::chrono::steady_clock::now();
#endif
    }

    void ensure_mm_clean_locked() {
#if !defined(FLM_USE_HRX)
        if (!prefill_switch_active || !mla_dirty_in_mm_ctx) {
            return;
        }
        RaonArrayLock lock(true);
        npu_rt::run r = prefill_switches.make_run("cold_mm");
        r.start();
        flm::npu::wait_for_completion(r, "raon_mm_recover");
        mla_dirty_in_mm_ctx = false;
        last_npu_ctx = NpuArrayOwner::kMm;
        last_mm_finish_tp = std::chrono::steady_clock::now();
#endif
    }

    std::string pick_enter_mla_switch_locked() const {
        if (last_npu_ctx == NpuArrayOwner::kMm) {
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - last_mm_finish_tp).count();
            if (elapsed_us <= 800) {
                return "mm_then_mla";
            }
        }
        return "cold_mla";
    }

    std::string pick_enter_dec_mla_switch_locked() const {
        if (last_npu_ctx == NpuArrayOwner::kDecQ4k) {
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - last_dec_finish_tp).count();
            if (elapsed_us <= 800) {
                return "dec_q4k_then_dec_mla";
            }
        }
        return "cold_dec_mla";
    }

    void drain_pending_async_locked() {
        if (pending_async.token != 0) {
            finish_pending_async_locked(0);
        }
    }

    uint64_t next_async_id_locked() noexcept {
        uint64_t tok = next_async_token++;
        if (tok == 0) {
            tok = next_async_token++;
        }
        return tok;
    }

    uint64_t start_decode_gemv_locked(PreparedDecodeWeight& dw, const bf16_t* x, bf16_t* y) {
        drain_pending_async_locked();
        ensure_dec_q4k_clean_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const auto t0 = clock::now();
        auto* slot = reinterpret_cast<bf16_t*>(decode_bo_x.data());
        write_decode_header(slot, dw.k_blocks, dw.rounds, 0);
        std::memcpy(slot + kDecodeGemvHeaderBf16, x, static_cast<size_t>(dw.din) * sizeof(bf16_t));
        const size_t x_sync_bytes = std::min<size_t>(
            bo_byte_size(decode_bo_x),
            round_up((kDecodeGemvHeaderBf16 + static_cast<size_t>(dw.din)) * sizeof(bf16_t), 4096));
        sync_bo_to_device(decode_bo_x, x_sync_bytes, 0);
        const auto t1 = clock::now();
        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        dw.run.start();
        const uint64_t tok = next_async_id_locked();
        pending_async = PendingDecodeAsync{
            tok, &dw.run, "raon_decode_gemv", y, nullptr, static_cast<size_t>(dw.dout_valid), 0, false};
        return tok;
    }

    uint64_t start_decode_gemv_m2_locked(PreparedDecodeWeight& dw, const bf16_t* x, bf16_t* y0, bf16_t* y1) {
        drain_pending_async_locked();
        ensure_dec_q4k_clean_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        if (!has_run(dw.run_m2)) {
            npu_app& app = get_or_build_decode_app(dw.w_per_stream_bf16, dw.rounds, 2, dw.dout_pad);
            dw.run_m2 = app.create_run(decode_bo_y, dw.weight_bo, decode_bo_x);
        }

        const auto t0 = clock::now();
        auto* slot = reinterpret_cast<bf16_t*>(decode_bo_x.data());
        write_decode_header(slot, dw.k_blocks, dw.rounds, 4);
        std::memcpy(slot + kDecodeGemvHeaderBf16, x, 2u * static_cast<size_t>(dw.din) * sizeof(bf16_t));
        const size_t x_sync_bytes = std::min<size_t>(
            bo_byte_size(decode_bo_x),
            round_up((kDecodeGemvHeaderBf16 + 2u * static_cast<size_t>(dw.din)) * sizeof(bf16_t), 4096));
        sync_bo_to_device(decode_bo_x, x_sync_bytes, 0);
        const auto t1 = clock::now();
        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        dw.run_m2.start();
        const uint64_t tok = next_async_id_locked();
        pending_async = PendingDecodeAsync{
            tok,
            &dw.run_m2,
            "raon_decode_gemv_m2",
            y0,
            y1,
            static_cast<size_t>(dw.dout_valid),
            static_cast<size_t>(dw.dout_pad),
            true};
        return tok;
    }

    uint64_t start_decode_mlp_locked(PreparedDecodeMlp& pm, const bf16_t* x, bf16_t* y) {
        drain_pending_async_locked();
        ensure_dec_q4k_clean_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const auto t0 = clock::now();
        sync_decode_mlp_x_locked(
            x,
            static_cast<size_t>(pm.din),
            pm.k_in_blocks,
            pm.rounds1,
            1u,
            pm.inter_dim / static_cast<uint32_t>(kQ4nxCols),
            pm.out_pad / kLmHeadMPerRound,
            0u);
        const auto t1 = clock::now();
        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        pm.run.start();
        const uint64_t tok = next_async_id_locked();
        pending_async = PendingDecodeAsync{
            tok, &pm.run, "raon_decode_mlp", y, nullptr, static_cast<size_t>(pm.out_valid), 0, false};
        return tok;
    }

    uint64_t start_decode_mlp_m2_locked(PreparedDecodeMlp& pm, const bf16_t* x, bf16_t* y) {
        drain_pending_async_locked();
        ensure_dec_q4k_clean_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        if (!has_run(pm.run_m2)) {
            pm.app_m2 = decode_ctx->create_app();
            build_decode_fused_mlp_seq(pm.app_m2.seq(), pm.din, pm.inter_dim, pm.out_pad, 2);
            pm.run_m2 = pm.app_m2.create_run(decode_bo_y, pm.weight_bo, decode_bo_x);
        }

        const auto t0 = clock::now();
        sync_decode_mlp_x_locked(
            x,
            2u * static_cast<size_t>(pm.din),
            pm.k_in_blocks,
            pm.rounds1,
            5u,
            pm.inter_dim / static_cast<uint32_t>(kQ4nxCols),
            pm.out_pad / kLmHeadMPerRound,
            4u);
        const auto t1 = clock::now();
        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        pm.run_m2.start();
        const uint64_t tok = next_async_id_locked();
        pending_async = PendingDecodeAsync{
            tok,
            &pm.run_m2,
            "raon_decode_mlp_m2",
            y,
            y + pm.out_valid,
            static_cast<size_t>(pm.out_valid),
            static_cast<size_t>(pm.out_pad),
            true};
        return tok;
    }

    void execute_decode_gemv_locked(PreparedDecodeWeight& dw, const bf16_t* x, bf16_t* y) {
        const uint64_t tok = start_decode_gemv_locked(dw, x, y);
        finish_pending_async_locked(tok);
    }

    void execute_decode_gemv_m2_locked(PreparedDecodeWeight& dw, const bf16_t* x, bf16_t* y0, bf16_t* y1) {
        const uint64_t tok = start_decode_gemv_m2_locked(dw, x, y0, y1);
        finish_pending_async_locked(tok);
    }

    void execute_decode_mlp_locked(PreparedDecodeMlp& pm, const bf16_t* x, bf16_t* y) {
        const uint64_t tok = start_decode_mlp_locked(pm, x, y);
        finish_pending_async_locked(tok);
    }

    void execute_decode_mlp_m2_locked(PreparedDecodeMlp& pm, const bf16_t* x, bf16_t* y) {
        const uint64_t tok = start_decode_mlp_m2_locked(pm, x, y);
        finish_pending_async_locked(tok);
    }

    bool prepare_lm_head_locked(const Q8NpuView& w) {
        if (lm_head_xclbin_path.empty() || !w.data || w.cols != kLmHeadDin || w.rows == 0 ||
            (w.rows % kQ4nxRows) != 0) {
            return false;
        }
        const uint32_t vocab_pad = static_cast<uint32_t>(round_up(w.rows, kLmHeadMPerRound));
        if (vocab_pad > kLmHeadVocabPadded) {
            return false;
        }
        if (lm_head_ready && lm_head_w_ptr == w.data &&
            lm_head_vocab_valid == w.rows && lm_head_vocab_pad == vocab_pad) {
            return true;
        }
        if (!lm_head_ctx) {
            lm_head_ctx = std::make_unique<RaonContextMgr>(
                npu_device::device_npu2, device.get(), lm_head_xclbin_path, false);
            lm_head_bo_x = lm_head_ctx->create_bo_buffer<uint16_t>(kLmHeadDin);
            lm_head_bo_y = lm_head_ctx->create_bo_buffer<uint16_t>(kLmHeadVocabPadded);
            lm_head_bo_x.memset(0);
            lm_head_bo_y.memset(0);
            lm_head_bo_x.sync_to_device();
            lm_head_bo_y.sync_to_device();
            lm_head_enabled = true;
        }

        const size_t p_pad = vocab_pad / kQ4nxRows;
        const size_t bo_bytes = p_pad * w.q_blocks * kQ8NpuBlockBytes;
        lm_head_bo_w = lm_head_ctx->create_bo_buffer<uint8_t>(bo_bytes);
        reorder_q8_npu_lm_head(lm_head_bo_w.data(), w, vocab_pad);
        lm_head_bo_w.sync_to_device();

        lm_head_app = lm_head_ctx->create_app();
        build_lm_head_q8_seq(lm_head_app.seq(), static_cast<uint32_t>(w.cols), vocab_pad);
        lm_head_run = lm_head_app.create_run(lm_head_bo_y, lm_head_bo_w, lm_head_bo_x);

        lm_head_din = static_cast<uint32_t>(w.cols);
        lm_head_vocab_valid = static_cast<uint32_t>(w.rows);
        lm_head_vocab_pad = vocab_pad;
        lm_head_w_ptr = w.data;
        lm_head_ready = true;
        return true;
    }

    void execute_lm_head_decode(const bf16_t* x, bf16_t* y) {
        drain_pending_async_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const auto t0 = clock::now();
        auto* bo_x = reinterpret_cast<bf16_t*>(lm_head_bo_x.data());
        std::memcpy(bo_x, x, static_cast<size_t>(lm_head_din) * sizeof(bf16_t));
        const size_t x_sync_bytes = std::min<size_t>(
            bo_byte_size(lm_head_bo_x),
            round_up(static_cast<size_t>(lm_head_din) * sizeof(bf16_t), 4096));
        sync_bo_to_device(lm_head_bo_x, x_sync_bytes, 0);
        const auto t1 = clock::now();

        lm_head_run.start();
        flm::npu::wait_for_completion(lm_head_run, "raon_lm_head_q8");
        last_npu_ctx = NpuArrayOwner::kOther;
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        const size_t y_sync_bytes = std::min<size_t>(
            bo_byte_size(lm_head_bo_y),
            round_up(static_cast<size_t>(lm_head_vocab_valid) * sizeof(bf16_t), 4096));
        sync_bo_from_device(lm_head_bo_y, y_sync_bytes, 0);
        const auto* bo_y = reinterpret_cast<const bf16_t*>(lm_head_bo_y.data());
        std::memcpy(y, bo_y, static_cast<size_t>(lm_head_vocab_valid) * sizeof(bf16_t));
        const auto t3 = clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    void execute_prepared(PreparedWeight& pw, const bf16_t* x, bf16_t* y, size_t m_tokens) {
        drain_pending_async_locked();
        ensure_mm_clean_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const size_t din = pw.din;
        const size_t dout_valid = pw.glu ? (pw.dout_valid / 2) : pw.dout_valid;
        const size_t dout_pad = pw.glu ? (pw.dout_pad / 2) : pw.dout_pad;
        auto* bo_x = reinterpret_cast<bf16_t*>(shared_bo_x.data());
        const auto* bo_y = reinterpret_cast<const bf16_t*>(shared_bo_y.data());

        for (size_t off = 0; off < m_tokens; off += kChunkM) {
            const auto t0 = clock::now();
            const size_t chunk = std::min<size_t>(kChunkM, m_tokens - off);
            const uint32_t m_core = has_rtm_glu ? rtm_pick_core_m(chunk) : kDesiredM;
            const size_t covered = static_cast<size_t>(m_core) * 4;
            const size_t copy_elems = chunk * din;
            std::memcpy(bo_x, x + off * din, copy_elems * sizeof(bf16_t));
            if (chunk < covered) {
                std::memset(bo_x + copy_elems, 0, (covered * din - copy_elems) * sizeof(bf16_t));
            }

            const size_t x_sync_bytes = std::min<size_t>(
                bo_byte_size(shared_bo_x),
                round_up(covered * din * sizeof(bf16_t), 4096));
            sync_bo_to_device(shared_bo_x, x_sync_bytes, 0);
            const auto t1 = clock::now();

            npu_rt::run& run = get_or_build_run(pw, m_core);
            run.start();
            flm::npu::wait_for_completion(run, pw.glu ? "raon_dequant_mm_rtm_glu" : "raon_dequant_mm_rtm");
            last_npu_ctx = NpuArrayOwner::kMm;
            last_mm_finish_tp = clock::now();
            dispatch_count.fetch_add(1, std::memory_order_relaxed);
            timed_dispatches += 1;
            const auto t2 = clock::now();

            const size_t y_sync_bytes = std::min<size_t>(
                bo_byte_size(shared_bo_y),
                round_up(chunk * dout_pad * sizeof(bf16_t), 4096));
            sync_bo_from_device(shared_bo_y, y_sync_bytes, 0);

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
            h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }
    }

    void execute_prefill_fused_mlp(
        PreparedWeight& pw_gu,
        PreparedWeight& pw_down,
        const bf16_t* x,
        bf16_t* y,
        size_t m_tokens) {
        drain_pending_async_locked();
        ensure_mm_clean_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const size_t din = pw_gu.din;
        const size_t dout_valid = pw_down.dout_valid;
        const size_t dout_pad = pw_down.dout_pad;
        auto* bo_x = reinterpret_cast<bf16_t*>(shared_bo_x.data());
        const auto* bo_out = reinterpret_cast<const bf16_t*>(shared_bo_mlp_out.data());

        npu_app* app_gu_ptr = nullptr;
        npu_app* app_down_ptr = nullptr;
        uint32_t cached_m_core = 0;

        for (size_t off = 0; off < m_tokens; off += kChunkM) {
            const auto t0 = clock::now();
            const size_t chunk = std::min<size_t>(kChunkM, m_tokens - off);
            const uint32_t m_core = rtm_pick_core_m(chunk);
            const size_t covered = static_cast<size_t>(m_core) * 4;
            const size_t copy_elems = chunk * din;
            std::memcpy(bo_x, x + off * din, copy_elems * sizeof(bf16_t));
            if (chunk < covered) {
                std::memset(bo_x + copy_elems, 0, (covered * din - copy_elems) * sizeof(bf16_t));
            }
            const size_t x_sync_bytes = std::min<size_t>(
                bo_byte_size(shared_bo_x),
                round_up(covered * din * sizeof(bf16_t), 4096));
            sync_bo_to_device(shared_bo_x, x_sync_bytes, 0);
            const auto t1 = clock::now();

            if (m_core != cached_m_core || !app_gu_ptr || !app_down_ptr) {
                app_gu_ptr = &get_or_build_app(pw_gu.din, pw_gu.dout_pad, m_core, true);
                app_down_ptr = &get_or_build_app(pw_down.din, pw_down.dout_pad, m_core, false);
                cached_m_core = m_core;
            }
            npu_rt::runlist rl = mm_ctx->create_runlist();
            npu_rt::run r_gu = app_gu_ptr->create_run(shared_bo_y, shared_bo_x, pw_gu.weight_bo);
            npu_rt::run r_down = app_down_ptr->create_run(shared_bo_mlp_out, shared_bo_y, pw_down.weight_bo);
            rl.add(r_gu);
            rl.add(r_down);
            rl.execute();
            flm::npu::wait_for_completion(rl, "raon_prefill_mlp_runlist");
            last_npu_ctx = NpuArrayOwner::kMm;
            last_mm_finish_tp = clock::now();
            dispatch_count.fetch_add(2, std::memory_order_relaxed);
            timed_dispatches += 2;
            const auto t2 = clock::now();

            const size_t y_sync_bytes = std::min<size_t>(
                bo_byte_size(shared_bo_mlp_out),
                round_up(chunk * dout_pad * sizeof(bf16_t), 4096));
            sync_bo_from_device(shared_bo_mlp_out, y_sync_bytes, 0);
            if (dout_valid == dout_pad) {
                std::memcpy(y + off * dout_valid, bo_out, chunk * dout_valid * sizeof(bf16_t));
            } else {
                for (size_t r = 0; r < chunk; ++r) {
                    std::memcpy(
                        y + (off + r) * dout_valid,
                        bo_out + r * dout_pad,
                        dout_valid * sizeof(bf16_t));
                }
            }
            const auto t3 = clock::now();
            h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }
    }

    bool ensure_mla_buffers_locked(size_t t_pad, size_t kv_pad, bool need_double_buf) {
        bool q_realloc = false;
        const bool realloc_t0 = (t_pad > mla_cap_t_pad);
        const bool realloc_kv0 = (kv_pad > mla_cap_kv_pad);
        const size_t target_t_pad = realloc_t0 ? std::max<size_t>(t_pad, 512) : mla_cap_t_pad;
        const size_t target_kv_pad = realloc_kv0 ? std::max<size_t>(kv_pad, 512) : mla_cap_kv_pad;
        const bool realloc_t1 = need_double_buf && (target_t_pad > mla_slot1_t_pad);
        const bool realloc_kv1 = need_double_buf && (target_kv_pad > mla_slot1_kv_pad);
        if (!realloc_t0 && !realloc_kv0 && !realloc_t1 && !realloc_kv1) {
            return false;
        }
        mla_apps.clear();
        if (realloc_t0) {
            mla_cap_t_pad = target_t_pad;
            mla_bo_q = mla_host_ctx->create_bo_buffer<uint16_t>(
                static_cast<size_t>(kMlaHeads) * mla_cap_t_pad * kMlaDQk);
            mla_bo_o[0] = mla_host_ctx->create_bo_buffer<uint16_t>(
                static_cast<size_t>(kMlaHeads) * mla_cap_t_pad * kMlaDVOut);
            q_realloc = true;
        }
        if (realloc_kv0) {
            mla_cap_kv_pad = target_kv_pad;
            mla_bo_kv[0] = mla_host_ctx->create_bo_buffer<uint16_t>(
                static_cast<size_t>(kMlaHeads) * mla_cap_kv_pad * (kMlaDQk + kMlaDV));
        }
        if (realloc_t1) {
            mla_bo_o[1] = mla_host_ctx->create_bo_buffer<uint16_t>(
                static_cast<size_t>(kMlaHeads) * mla_cap_t_pad * kMlaDVOut);
            mla_slot1_t_pad = mla_cap_t_pad;
        }
        if (realloc_kv1) {
            mla_bo_kv[1] = mla_host_ctx->create_bo_buffer<uint16_t>(
                static_cast<size_t>(kMlaHeads) * mla_cap_kv_pad * (kMlaDQk + kMlaDV));
            mla_slot1_kv_pad = mla_cap_kv_pad;
        }
        return q_realloc;
    }

    void pack_and_sync_mla_q_locked(
        const bf16_t* q_tok_major,
        size_t q_pad_front,
        size_t t_tokens,
        size_t t_pad,
        float softmax_scale) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        auto* bo_q = reinterpret_cast<bf16_t*>(mla_bo_q.data());
        constexpr size_t q_tok_stride = kMlaHeads * kMlaDQk;
        pool.parallel_for(kMlaHeads, 1, [&](size_t hb, size_t he) {
            for (size_t h = hb; h < he; ++h) {
                bf16_t* q_dst_h = bo_q + h * t_pad * kMlaDQk;
                if (q_pad_front > 0) {
                    std::memset(q_dst_h, 0, q_pad_front * kMlaDQk * sizeof(bf16_t));
                }
                for (size_t t = 0; t < t_tokens; ++t) {
                    const bf16_t* q_src = q_tok_major + t * q_tok_stride + h * kMlaDQk;
                    bf16_t* q_dst = q_dst_h + (q_pad_front + t) * kMlaDQk;
                    scale_bf16_row_avx512(q_src, q_dst, kMlaDQk, softmax_scale);
                }
                const size_t q_used = q_pad_front + t_tokens;
                if (q_used < t_pad) {
                    std::memset(
                        q_dst_h + q_used * kMlaDQk,
                        0,
                        (t_pad - q_used) * kMlaDQk * sizeof(bf16_t));
                }
            }
        });
        const size_t q_sync_bytes = std::min<size_t>(
            bo_byte_size(mla_bo_q),
            round_up(static_cast<size_t>(kMlaHeads) * t_pad * kMlaDQk * sizeof(bf16_t), 4096));
        sync_bo_to_device(mla_bo_q, q_sync_bytes, 0);
        h2d_ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }

    void pack_and_sync_mla_kv_slot_locked(
        size_t slot,
        const bf16_t* kv_exp_win,
        const bf16_t* k_pe_win,
        size_t latent_width,
        size_t win_len,
        size_t kv_pad) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        auto* bo_kv = reinterpret_cast<bf16_t*>(mla_bo_kv[slot].data());
        constexpr size_t kv_exp_stride = kMlaHeads * (128u + kMlaDV);
        const size_t pe_offset = latent_width - 64u;
        const size_t kv_head_elems = kv_pad * (kMlaDQk + kMlaDV);
        const size_t k_head_elems = kv_pad * kMlaDQk;

        pool.parallel_for(kMlaHeads, 1, [&](size_t hb, size_t he) {
            for (size_t h = hb; h < he; ++h) {
                bf16_t* k_dst_h = bo_kv + h * kv_head_elems;
                bf16_t* v_dst_h = k_dst_h + k_head_elems;
                for (size_t s = 0; s < win_len; ++s) {
                    const bf16_t* src_kv = kv_exp_win + s * kv_exp_stride + h * 256u;
                    const bf16_t* src_pe = k_pe_win + s * latent_width + pe_offset;
                    bf16_t* k_dst = k_dst_h + s * kMlaDQk;
                    std::memcpy(k_dst, src_kv, 128u * sizeof(bf16_t));
                    std::memcpy(k_dst + 128u, src_pe, 64u * sizeof(bf16_t));
                    std::memcpy(v_dst_h + s * kMlaDV, src_kv + 128u, kMlaDV * sizeof(bf16_t));
                }
                if (win_len < kv_pad) {
                    const size_t kv_tail = kv_pad - win_len;
                    std::memset(k_dst_h + win_len * kMlaDQk, 0, kv_tail * kMlaDQk * sizeof(bf16_t));
                    std::memset(v_dst_h + win_len * kMlaDV, 0, kv_tail * kMlaDV * sizeof(bf16_t));
                }
            }
        });
        const size_t kv_sync_bytes = std::min<size_t>(
            bo_byte_size(mla_bo_kv[slot]),
            round_up(static_cast<size_t>(kMlaHeads) * kv_head_elems * sizeof(bf16_t), 4096));
        sync_bo_to_device(mla_bo_kv[slot], kv_sync_bytes, 0);
        h2d_ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }

    npu_rt::run* get_or_create_mla_run_locked(const MlaShapeKey& key, size_t slot, bool allow_evict) {
        constexpr size_t kMaxMlaAppCache = 128;
        auto it = mla_apps.find(key);
        if (it == mla_apps.end()) {
            if (allow_evict && mla_apps.size() >= kMaxMlaAppCache) {
                mla_apps.clear();
            }
            MlaAppRun entry{mla_host_ctx->create_app(), {}};
            build_mla_prefill_seq(
                entry.app.seq(),
                key.active_l_begin,
                key.active_q_chunks,
                key.round_skip,
                key.kv_win_start,
                key.kv_win_blocks,
                key.t_pad,
                key.kv_pad);
            it = mla_apps.emplace(key, std::move(entry)).first;
        }
        if (!has_run(it->second.runs[slot])) {
            it->second.runs[slot] = it->second.app.create_run(mla_bo_o[slot], mla_bo_q, mla_bo_kv[slot]);
        }
        return &it->second.runs[slot];
    }

    npu_rt::run create_fresh_mla_run_locked(const MlaShapeKey& key, size_t slot, bool allow_evict) {
        constexpr size_t kMaxMlaAppCache = 128;
        auto it = mla_apps.find(key);
        if (it == mla_apps.end()) {
            if (allow_evict && mla_apps.size() >= kMaxMlaAppCache) {
                mla_apps.clear();
            }
            MlaAppRun entry{mla_host_ctx->create_app(), {}};
            build_mla_prefill_seq(
                entry.app.seq(),
                key.active_l_begin,
                key.active_q_chunks,
                key.round_skip,
                key.kv_win_start,
                key.kv_win_blocks,
                key.t_pad,
                key.kv_pad);
            it = mla_apps.emplace(key, std::move(entry)).first;
        }
        return it->second.app.create_run(mla_bo_o[slot], mla_bo_q, mla_bo_kv[slot]);
    }

    void sync_and_merge_mla_o_slot_locked(
        size_t slot,
        size_t ctx_start,
        size_t t_tokens,
        size_t q_pad_front,
        size_t t_pad,
        size_t active_l_begin,
        float* y_acc_tok_major,
        float* m_acc_tok_major,
        float* l_acc_tok_major) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        const size_t o_sync_bytes = std::min<size_t>(
            bo_byte_size(mla_bo_o[slot]),
            round_up(static_cast<size_t>(kMlaHeads) * t_pad * kMlaDVOut * sizeof(bf16_t), 4096));
        sync_bo_from_device(mla_bo_o[slot], o_sync_bytes, 0);

        const auto* bo_o = reinterpret_cast<const bf16_t*>(mla_bo_o[slot].data());
        constexpr size_t acc_tok_stride = kMlaHeads * kMlaDV;
        const size_t t_grain = std::max<size_t>(1, t_tokens / (pool.num_threads() * 2));
        pool.parallel_for(t_tokens, t_grain, [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                if (ctx_start + t < active_l_begin) {
                    continue;
                }
                for (size_t h = 0; h < kMlaHeads; ++h) {
                    const bf16_t* o_src = bo_o + (h * t_pad + q_pad_front + t) * kMlaDVOut;
                    float m_w = 0.0f;
                    float l_w = 0.0f;
                    std::memcpy(&m_w, o_src + kMlaDV, sizeof(float));
                    std::memcpy(&l_w, o_src + kMlaDV + 2, sizeof(float));
                    if (!(l_w > 0.0f)) {
                        continue;
                    }
                    float& m_acc = m_acc_tok_major[t * kMlaHeads + h];
                    float& l_acc = l_acc_tok_major[t * kMlaHeads + h];
                    float* y_dst = y_acc_tok_major + t * acc_tok_stride + h * kMlaDV;
                    const float m_new = std::max(m_acc, m_w);
                    const float alpha_old = (l_acc > 0.0f) ? std::exp(m_acc - m_new) : 0.0f;
                    const float alpha_new = std::exp(m_w - m_new);
                    const float w_new = l_w * alpha_new;
                    const __m512 va_old = _mm512_set1_ps(alpha_old);
                    const __m512 vw_new = _mm512_set1_ps(w_new);
                    for (size_t d = 0; d < kMlaDV; d += 16) {
                        const __m512 yo = _mm512_loadu_ps(y_dst + d);
                        const __m512 ow = load_bf16_16_as_f32_v(o_src + d);
                        _mm512_storeu_ps(y_dst + d, _mm512_fmadd_ps(vw_new, ow, _mm512_mul_ps(va_old, yo)));
                    }
                    l_acc = l_acc * alpha_old + w_new;
                    m_acc = m_new;
                }
            }
        });
        d2h_ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }

    void execute_mla_prefill_locked(
        const bf16_t* q_tok_major,
        const bf16_t* kv_exp_tok_major,
        const bf16_t* k_pe_cache,
        size_t latent_width,
        size_t ctx_start,
        size_t t_tokens,
        float softmax_scale,
        bf16_t* out_tok_major,
        const bf16_t* gate_in,
        size_t gate_row_stride,
        size_t gate_col_offset) {
        drain_pending_async_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const size_t max_kv = ctx_start + t_tokens;
        const size_t l_begin = (ctx_start / kMlaQStride) * kMlaQStride;
        const size_t q_pad_front = ctx_start - l_begin;
        const size_t t_pad = round_up(q_pad_front + t_tokens, kMlaQStride);
        const uint32_t q_chunks = static_cast<uint32_t>(t_pad / kMlaQStride);
        const size_t kv_pad = round_up(max_kv, kMlaKvBlock);
        const uint32_t max_kv_blocks = static_cast<uint32_t>(kv_pad / kMlaKvBlock);

        ensure_mla_buffers_locked(t_pad, kv_pad, /*need_double_buf=*/false);
        pack_and_sync_mla_q_locked(q_tok_major, q_pad_front, t_tokens, t_pad, softmax_scale);
        pack_and_sync_mla_kv_slot_locked(0, kv_exp_tok_major, k_pe_cache, latent_width, max_kv, kv_pad);

        const MlaShapeKey key{
            static_cast<uint32_t>(l_begin),
            q_chunks,
            0u,
            0u,
            max_kv_blocks,
            static_cast<uint32_t>(t_pad),
            static_cast<uint32_t>(kv_pad),
        };
        const auto t1 = clock::now();
#if !defined(FLM_USE_HRX)
        if (prefill_switch_active) {
            RaonArrayLock sw_lock(true);
            npu_rt::runlist rl = mm_ctx->create_runlist();
            npu_rt::run enter_run = prefill_switches.make_run(pick_enter_mla_switch_locked());
            npu_rt::run mla_run = create_fresh_mla_run_locked(key, 0, true);
            npu_rt::run exit_run = prefill_switches.make_run("mla_then_mm");
            rl.add(enter_run);
            rl.add(mla_run);
            rl.add(exit_run);
            mla_dirty_in_mm_ctx = true;
            rl.execute();
            flm::npu::wait_for_completion(rl, "raon_mla_prefill_sw");
            mla_dirty_in_mm_ctx = false;
            last_npu_ctx = NpuArrayOwner::kMm;
            last_mm_finish_tp = clock::now();
        } else
#endif
        {
            npu_rt::run* run = get_or_create_mla_run_locked(key, 0, true);
            run->start();
            flm::npu::wait_for_completion(*run, "raon_mla_prefill");
            last_npu_ctx = NpuArrayOwner::kOther;
        }
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        const size_t o_sync_bytes = std::min<size_t>(
            bo_byte_size(mla_bo_o[0]),
            round_up(static_cast<size_t>(kMlaHeads) * t_pad * kMlaDVOut * sizeof(bf16_t), 4096));
        sync_bo_from_device(mla_bo_o[0], o_sync_bytes, 0);

        const auto* bo_o = reinterpret_cast<const bf16_t*>(mla_bo_o[0].data());
        constexpr size_t out_tok_stride = kMlaHeads * kMlaDV;  // 4096
        const size_t t_grain = std::max<size_t>(1, t_tokens / (pool.num_threads() * 2));
        pool.parallel_for(t_tokens, t_grain, [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                for (size_t h = 0; h < kMlaHeads; ++h) {
                    const bf16_t* src_o = bo_o + (h * t_pad + q_pad_front + t) * kMlaDVOut;
                    bf16_t* dst = out_tok_major + t * out_tok_stride + h * kMlaDV;
                    if (gate_in != nullptr) {
                        const bf16_t* gh = gate_in + t * gate_row_stride + gate_col_offset + h * kMlaDV;
                        for (size_t d = 0; d < kMlaDV; d += 16) {
                            const __m512 ov = load_bf16_16_as_f32_v(src_o + d);
                            const __m512 gv = round_f32_16_bf16_v(
                                sigmoid_f32_avx512(load_bf16_16_as_f32_v(gh + d)));
                            _mm256_storeu_si256(
                                reinterpret_cast<__m256i*>(dst + d),
                                pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(ov, gv)));
                        }
                    } else {
                        std::memcpy(dst, src_o, kMlaDV * sizeof(bf16_t));
                    }
                }
            }
        });
        const auto t3 = clock::now();

        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    void execute_mla_prefill_window_locked(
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
        float* l_acc_tok_major) {
        drain_pending_async_locked();
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const size_t l_begin = (ctx_start / kMlaQStride) * kMlaQStride;
        const size_t q_pad_front = ctx_start - l_begin;
        const size_t t_pad = round_up(q_pad_front + t_tokens, kMlaQStride);
        const size_t active_l_begin = std::max<size_t>(l_begin, win_start);
        if (active_l_begin >= l_begin + t_pad) {
            return;
        }
        const uint32_t round_skip = static_cast<uint32_t>((active_l_begin - l_begin) / kMlaQStride);
        const uint32_t active_q_chunks = static_cast<uint32_t>((l_begin + t_pad - active_l_begin) / kMlaQStride);
        const size_t kv_pad = round_up(win_len, kMlaKvBlock);
        const uint32_t kv_win_blocks = static_cast<uint32_t>(kv_pad / kMlaKvBlock);

        const bool q_reallocated = ensure_mla_buffers_locked(t_pad, kv_pad, /*need_double_buf=*/false);
        if (!reuse_packed_q || q_reallocated) {
            pack_and_sync_mla_q_locked(q_tok_major, q_pad_front, t_tokens, t_pad, softmax_scale);
        }
        pack_and_sync_mla_kv_slot_locked(0, kv_exp_win, k_pe_win, latent_width, win_len, kv_pad);

        const MlaShapeKey key{
            static_cast<uint32_t>(active_l_begin),
            active_q_chunks,
            round_skip,
            static_cast<uint32_t>(win_start),
            kv_win_blocks,
            static_cast<uint32_t>(t_pad),
            static_cast<uint32_t>(kv_pad),
        };
        const auto t1 = clock::now();
#if !defined(FLM_USE_HRX)
        if (prefill_switch_active) {
            RaonArrayLock sw_lock(true);
            npu_rt::runlist rl = mm_ctx->create_runlist();
            npu_rt::run enter_run = prefill_switches.make_run(pick_enter_mla_switch_locked());
            npu_rt::run mla_run = create_fresh_mla_run_locked(key, 0, true);
            npu_rt::run exit_run = prefill_switches.make_run("mla_then_mm");
            rl.add(enter_run);
            rl.add(mla_run);
            rl.add(exit_run);
            mla_dirty_in_mm_ctx = true;
            rl.execute();
            flm::npu::wait_for_completion(rl, "raon_mla_prefill_win_sw");
            mla_dirty_in_mm_ctx = false;
            last_npu_ctx = NpuArrayOwner::kMm;
            last_mm_finish_tp = clock::now();
        } else
#endif
        {
            npu_rt::run* run = get_or_create_mla_run_locked(key, 0, true);
            run->start();
            flm::npu::wait_for_completion(*run, "raon_mla_prefill_win");
            last_npu_ctx = NpuArrayOwner::kOther;
        }
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        ert_ms += std::chrono::duration<double, std::milli>(clock::now() - t1).count();

        sync_and_merge_mla_o_slot_locked(
            0, ctx_start, t_tokens, q_pad_front, t_pad, active_l_begin,
            y_acc_tok_major, m_acc_tok_major, l_acc_tok_major);
    }

    void execute_mla_prefill_windows_pipelined_locked(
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
        drain_pending_async_locked();
        if (num_windows == 0) {
            return;
        }
        if (num_windows == 1 || !async_overlap_enabled) {
            for (size_t i = 0; i < num_windows; ++i) {
                execute_mla_prefill_window_locked(
                    q_tok_major,
                    windows[i].kv_exp_win,
                    windows[i].k_pe_win,
                    latent_width,
                    ctx_start,
                    t_tokens,
                    windows[i].win_start,
                    windows[i].win_len,
                    softmax_scale,
                    (i > 0) || reuse_packed_q_first,
                    y_acc_tok_major,
                    m_acc_tok_major,
                    l_acc_tok_major);
            }
            return;
        }

        const size_t l_begin = (ctx_start / kMlaQStride) * kMlaQStride;
        const size_t q_pad_front = ctx_start - l_begin;
        const size_t t_pad = round_up(q_pad_front + t_tokens, kMlaQStride);

        struct ActiveWin {
            const MlaPrefillWindowDesc* desc;
            size_t active_l_begin;
            size_t kv_pad;
            MlaShapeKey key;
            npu_rt::run* run;
        };
        std::vector<ActiveWin> active;
        active.reserve(num_windows);
        size_t max_kv_pad = 0;
        for (size_t i = 0; i < num_windows; ++i) {
            const auto& wd = windows[i];
            const size_t active_l_begin = std::max<size_t>(l_begin, wd.win_start);
            if (active_l_begin >= l_begin + t_pad) {
                continue;
            }
            const size_t kv_pad = round_up(wd.win_len, kMlaKvBlock);
            max_kv_pad = std::max(max_kv_pad, kv_pad);
            const uint32_t round_skip = static_cast<uint32_t>((active_l_begin - l_begin) / kMlaQStride);
            const uint32_t active_q_chunks = static_cast<uint32_t>((l_begin + t_pad - active_l_begin) / kMlaQStride);
            const uint32_t kv_win_blocks = static_cast<uint32_t>(kv_pad / kMlaKvBlock);
            active.push_back(ActiveWin{
                &wd,
                active_l_begin,
                kv_pad,
                MlaShapeKey{
                    static_cast<uint32_t>(active_l_begin),
                    active_q_chunks,
                    round_skip,
                    static_cast<uint32_t>(wd.win_start),
                    kv_win_blocks,
                    static_cast<uint32_t>(t_pad),
                    static_cast<uint32_t>(kv_pad),
                },
                nullptr});
        }
        if (active.empty()) {
            return;
        }
        if (active.size() == 1) {
            execute_mla_prefill_window_locked(
                q_tok_major,
                active[0].desc->kv_exp_win,
                active[0].desc->k_pe_win,
                latent_width,
                ctx_start,
                t_tokens,
                active[0].desc->win_start,
                active[0].desc->win_len,
                softmax_scale,
                reuse_packed_q_first,
                y_acc_tok_major,
                m_acc_tok_major,
                l_acc_tok_major);
            return;
        }

        const bool q_reallocated = ensure_mla_buffers_locked(t_pad, max_kv_pad, /*need_double_buf=*/true);
        if (!reuse_packed_q_first || q_reallocated) {
            pack_and_sync_mla_q_locked(q_tok_major, q_pad_front, t_tokens, t_pad, softmax_scale);
        }

        // Pre-resolve all xrt::run handles before launching so mla_apps never rehashes/clears mid-flight.
        constexpr size_t kMaxMlaAppCache = 128;
        if (mla_apps.size() + active.size() > kMaxMlaAppCache) {
            mla_apps.clear();
        }
        for (size_t w = 0; w < active.size(); ++w) {
            if (prefill_switch_active && (w == 0 || w + 1 == active.size())) {
                create_fresh_mla_run_locked(active[w].key, w & 1u, false);
            } else {
                active[w].run = get_or_create_mla_run_locked(active[w].key, w & 1u, false);
            }
        }

        // Prologue: pack & sync window 0 into slot 0 and launch asynchronously.
        pack_and_sync_mla_kv_slot_locked(
            0, active[0].desc->kv_exp_win, active[0].desc->k_pe_win,
            latent_width, active[0].desc->win_len, active[0].kv_pad);

        using clock = std::chrono::steady_clock;
#if !defined(FLM_USE_HRX)
        std::unique_ptr<RaonArrayLock> sw_lock;
#endif
        std::optional<npu_rt::runlist> active_rl;
        std::optional<npu_rt::run> sw_keepalive_a;
        std::optional<npu_rt::run> sw_keepalive_b;
        std::optional<npu_rt::run> sw_keepalive_c;
#if !defined(FLM_USE_HRX)
        if (prefill_switch_active) {
            sw_lock = std::make_unique<RaonArrayLock>(true);
            active_rl.emplace(mm_ctx->create_runlist());
            sw_keepalive_a.emplace(prefill_switches.make_run(pick_enter_mla_switch_locked()));
            sw_keepalive_b.emplace(create_fresh_mla_run_locked(active[0].key, 0, false));
            active_rl->add(*sw_keepalive_a);
            active_rl->add(*sw_keepalive_b);
            mla_dirty_in_mm_ctx = true;
            timed_npu_calls += 1;
            active_rl->execute();
        } else
#endif
        {
            timed_npu_calls += 1;
            active[0].run->start();
        }

        for (size_t w = 0; w < active.size(); ++w) {
            const size_t cur = w & 1u;
            const size_t nxt = (w + 1) & 1u;

            // 1. Overlap next window KV pack + H2D sync while window w executes on NPU.
            if (w + 1 < active.size()) {
                pack_and_sync_mla_kv_slot_locked(
                    nxt, active[w + 1].desc->kv_exp_win, active[w + 1].desc->k_pe_win,
                    latent_width, active[w + 1].desc->win_len, active[w + 1].kv_pad);
            }

            // 2. Wait for window w completion.
            const auto tw0 = clock::now();
            const bool waited_rl = prefill_switch_active && (w == 0 || w + 1 == active.size());
            if (waited_rl) {
                flm::npu::wait_for_completion(*active_rl, "raon_mla_prefill_win_sw");
                active_rl.reset();
                sw_keepalive_a.reset();
                sw_keepalive_b.reset();
                sw_keepalive_c.reset();
                if (w + 1 == active.size()) {
                    mla_dirty_in_mm_ctx = false;
                    last_npu_ctx = NpuArrayOwner::kMm;
                    last_mm_finish_tp = clock::now();
                }
            } else {
                flm::npu::wait_for_completion(*active[w].run, "raon_mla_prefill_win");
                if (!prefill_switch_active) {
                    last_npu_ctx = NpuArrayOwner::kOther;
                }
            }
            dispatch_count.fetch_add(1, std::memory_order_relaxed);
            timed_dispatches += 1;
            ert_ms += std::chrono::duration<double, std::milli>(clock::now() - tw0).count();

            // 3. Immediately launch window w+1 so NPU runs while CPU merges window w output!
            if (w + 1 < active.size()) {
                timed_npu_calls += 1;
#if !defined(FLM_USE_HRX)
                if (prefill_switch_active && (w + 1 == active.size() - 1)) {
                    active_rl.emplace(mm_ctx->create_runlist());
                    sw_keepalive_b.emplace(create_fresh_mla_run_locked(active[w + 1].key, nxt, false));
                    sw_keepalive_c.emplace(prefill_switches.make_run("mla_then_mm"));
                    active_rl->add(*sw_keepalive_b);
                    active_rl->add(*sw_keepalive_c);
                    active_rl->execute();
                } else
#endif
                {
                    active[w + 1].run->start();
                }
            }

            // 4. Sync window w D2H output and merge FP32 online softmax in parallel with window w+1 on NPU.
            sync_and_merge_mla_o_slot_locked(
                cur, ctx_start, t_tokens, q_pad_front, t_pad, active[w].active_l_begin,
                y_acc_tok_major, m_acc_tok_major, l_acc_tok_major);
        }
    }

    npu_app& get_or_build_mla_decode_app(uint32_t stripe_start, uint32_t k_blocks, uint32_t num_passes) {
        const MlaDecodeKey key{stripe_start, k_blocks, num_passes};
        auto it = mla_decode_apps.find(key);
        if (it != mla_decode_apps.end()) {
            return it->second;
        }
        npu_app app = decode_ctx->create_app();
        build_mla_decode_seq(app.seq(), stripe_start, k_blocks, num_passes);
        auto [inserted, _] = mla_decode_apps.emplace(key, std::move(app));
        return inserted->second;
    }

    void sync_mla_decode_kv_locked(
        size_t mla_layer_idx,
        const bf16_t* cache_base,
        size_t latent_width,
        size_t dirty_begin,
        size_t dirty_end) {
        if (!mla_decode_enabled || mla_layer_idx >= mla_decode_kv_layers.size() ||
            dirty_end <= dirty_begin || latent_width != kMlaDecLatentWidth) {
            return;
        }
        auto& layer = mla_decode_kv_layers[mla_layer_idx];
        const size_t need_stripes = (dirty_end + kMlaDecStripeTokens - 1) / kMlaDecStripeTokens;
        bool full_repack = false;
        if (need_stripes > layer.cap_stripes) {
            const size_t grown = std::max<size_t>(64, std::max(need_stripes, layer.cap_stripes * 2));
            layer.bo = decode_ctx->create_bo_buffer<uint16_t>(grown * kMlaDecStripeBf16);
            layer.bo.memset(0);
            layer.cap_stripes = grown;
            layer.runs.clear();
            dirty_begin = 0;
            full_repack = true;
        }

        uint16_t* dst = layer.bo.data();
        const size_t n_tok = dirty_end - dirty_begin;
        if (n_tok >= 256) {
            const size_t grain = std::max<size_t>(16, n_tok / (pool.num_threads() * 2));
            pool.parallel_for(n_tok, grain, [&](size_t tb, size_t te) {
                for (size_t i = tb; i < te; ++i) {
                    const size_t t = dirty_begin + i;
                    const bf16_t* src = cache_base + t * kMlaDecLatentWidth;
                    std::memcpy(
                        dst + mla_decode_token_bf16_offset(t),
                        src,
                        kMlaDecLatentWidth * sizeof(bf16_t));
                }
            });
        } else {
            for (size_t t = dirty_begin; t < dirty_end; ++t) {
                const bf16_t* src = cache_base + t * kMlaDecLatentWidth;
                std::memcpy(
                    dst + mla_decode_token_bf16_offset(t),
                    src,
                    kMlaDecLatentWidth * sizeof(bf16_t));
            }
        }

        if (full_repack || n_tok >= kMlaDecStripeTokens) {
            const size_t start_stripe = dirty_begin / kMlaDecStripeTokens;
            const size_t byte_off = (start_stripe * kMlaDecStripeBf16 * sizeof(uint16_t)) & ~size_t(4095);
            const size_t end_bytes = need_stripes * kMlaDecStripeBf16 * sizeof(uint16_t);
            const size_t sync_len = std::min<size_t>(
                bo_byte_size(layer.bo) - byte_off,
                round_up(end_bytes - byte_off, 4096));
            if (sync_len > 0) {
                sync_bo_to_device(layer.bo, sync_len, byte_off);
            }
        } else {
            size_t min_byte = SIZE_MAX;
            size_t max_byte = 0;
            for (size_t t = dirty_begin; t < dirty_end; ++t) {
                const size_t b0 = mla_decode_token_bf16_offset(t) * sizeof(uint16_t);
                const size_t b1 = b0 + kMlaDecLatentWidth * sizeof(uint16_t);
                min_byte = std::min(min_byte, b0);
                max_byte = std::max(max_byte, b1);
            }
            if (min_byte < max_byte) {
                const size_t page_off = min_byte & ~size_t(4095);
                const size_t sync_len = std::min<size_t>(
                    bo_byte_size(layer.bo) - page_off,
                    round_up(max_byte - page_off, 4096));
                if (sync_len > 0) {
                    sync_bo_to_device(layer.bo, sync_len, page_off);
                }
            }
        }
    }

    bool execute_mla_decode_batch_locked(
        size_t mla_layer_idx,
        const bf16_t* const* q_ptrs,
        const size_t* kv_lens,
        size_t n_tok,
        const bf16_t* cache_base,
        float softmax_scale,
        float* const* out_ptrs) {
        if (!mla_decode_enabled || mla_layer_idx >= mla_decode_kv_layers.size() ||
            n_tok == 0 || n_tok > 2) {
            return false;
        }
        size_t min_kv = kv_lens[0];
        for (size_t i = 1; i < n_tok; ++i) {
            min_kv = std::min(min_kv, kv_lens[i]);
        }
        auto& layer = mla_decode_kv_layers[mla_layer_idx];
        const size_t shared_stripes = min_kv / kMlaDecStripeTokens;
        if (shared_stripes > layer.cap_stripes || shared_stripes == 0) {
            return false;
        }

        using clock = std::chrono::steady_clock;
        constexpr size_t kNHeads = 32;
        std::array<std::array<float, kNHeads>, 2> m_tot{};
        std::array<std::array<float, kNHeads>, 2> l_tot{};
        for (size_t ti = 0; ti < n_tok; ++ti) {
            m_tot[ti].fill(-INFINITY);
            l_tot[ti].fill(0.0f);
            std::memset(out_ptrs[ti], 0, kNHeads * kMlaDecKvLora * sizeof(float));
        }

        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &softmax_scale, sizeof(uint32_t));
        const uint32_t num_passes = static_cast<uint32_t>(n_tok * kMlaDecPassesM1);

        for (size_t stripe_start = 0; stripe_start < shared_stripes; stripe_start += kMlaDecMaxChunkStripes) {
            const uint32_t chunk_stripes = static_cast<uint32_t>(
                std::min<size_t>(kMlaDecMaxChunkStripes, shared_stripes - stripe_start));
            timed_npu_calls += 1;

            const auto t0 = clock::now();
            auto* bo_x_base = reinterpret_cast<bf16_t*>(decode_bo_x.data());
            for (size_t ti = 0; ti < n_tok; ++ti) {
                const bf16_t* q_tok = q_ptrs[ti];
                for (uint32_t p = 0; p < kMlaDecPassesM1; ++p) {
                    const uint32_t pass_idx = static_cast<uint32_t>(ti) * kMlaDecPassesM1 + p;
                    bf16_t* slot = bo_x_base + pass_idx * kMlaDecXSlotBf16;
                    write_decode_header(slot, chunk_stripes, kMlaDecHeadsPerPass, 3, scale_bits);
                    std::memcpy(
                        slot + kDecodeGemvHeaderBf16,
                        q_tok + p * kMlaDecHeadsPerPass * kMlaDecLatentWidth,
                        static_cast<size_t>(kMlaDecHeadsPerPass) * kMlaDecLatentWidth * sizeof(bf16_t));
                }
            }
            const size_t x_sync_bytes = std::min<size_t>(
                bo_byte_size(decode_bo_x),
                round_up(static_cast<size_t>(num_passes) * kMlaDecXSlotBf16 * sizeof(bf16_t), 4096));
            sync_bo_to_device(decode_bo_x, x_sync_bytes, 0);
            decode_slot1_hdr_.valid = false;
            const auto t1 = clock::now();

            const MlaDecodeKey key{static_cast<uint32_t>(stripe_start), chunk_stripes, num_passes};
#if !defined(FLM_USE_HRX)
            const bool first_chunk = (stripe_start == 0);
            const bool last_chunk = (stripe_start + chunk_stripes >= shared_stripes);
            if (decode_split_switch_active && (first_chunk || last_chunk)) {
                RaonArrayLock sw_lock(true);
                npu_app& app = get_or_build_mla_decode_app(key.stripe_start, key.k_blocks, key.num_passes);
                npu_rt::runlist rl = decode_ctx->create_runlist();
                std::optional<npu_rt::run> sw_enter;
                std::optional<npu_rt::run> sw_exit;
                npu_rt::run mla_run = app.create_run(mla_decode_bo_y, layer.bo, decode_bo_x);
                if (first_chunk) {
                    sw_enter.emplace(decode_switches.make_run(pick_enter_dec_mla_switch_locked()));
                    rl.add(*sw_enter);
                    mla_dirty_in_dec_ctx = true;
                }
                rl.add(mla_run);
                if (last_chunk) {
                    sw_exit.emplace(decode_switches.make_run("dec_mla_then_dec_q4k"));
                    rl.add(*sw_exit);
                }
                rl.execute();
                flm::npu::wait_for_completion(rl, "raon_mla_decode_sw");
                if (last_chunk) {
                    mla_dirty_in_dec_ctx = false;
                    last_npu_ctx = NpuArrayOwner::kDecQ4k;
                    last_dec_finish_tp = clock::now();
                }
            } else
#endif
            {
                auto run_it = layer.runs.find(key);
                if (run_it == layer.runs.end()) {
                    npu_app& app = get_or_build_mla_decode_app(key.stripe_start, key.k_blocks, key.num_passes);
                    run_it = layer.runs.emplace(key, app.create_run(mla_decode_bo_y, layer.bo, decode_bo_x)).first;
                }
                run_it->second.start();
                flm::npu::wait_for_completion(run_it->second, "raon_mla_decode");
                if (!decode_split_switch_active) {
                    last_npu_ctx = NpuArrayOwner::kOther;
                }
            }
            dispatch_count.fetch_add(1, std::memory_order_relaxed);
            timed_dispatches += 1;
            const auto t2 = clock::now();

            const size_t y_sync_bytes = std::min<size_t>(
                bo_byte_size(mla_decode_bo_y),
                round_up(static_cast<size_t>(num_passes) * kMlaDecYPassBf16 * sizeof(bf16_t), 4096));
            sync_bo_from_device(mla_decode_bo_y, y_sync_bytes, 0);

            const auto* bo_y = reinterpret_cast<const bf16_t*>(mla_decode_bo_y.data());
            const size_t total_head_tasks = n_tok * kNHeads;
            pool.parallel_for(total_head_tasks, 4, [&](size_t tb, size_t te) {
                for (size_t idx = tb; idx < te; ++idx) {
                    const size_t ti = idx / kNHeads;
                    const size_t h = idx % kNHeads;
                    const size_t pass_idx = ti * kMlaDecPassesM1 + (h / kMlaDecHeadsPerPass);
                    const size_t lh = h % kMlaDecHeadsPerPass;
                    const bf16_t* pass_y = bo_y + pass_idx * kMlaDecYPassBf16;
                    float* y_dst = out_ptrs[ti] + h * kMlaDecKvLora;
                    float m_cur = m_tot[ti][h];
                    float l_cur = l_tot[ti][h];

                    for (uint32_t col = 0; col < kColumns; ++col) {
                        const bf16_t* col_y = pass_y + col * kMlaDecYPerColBf16;
                        const bf16_t* meta_base = col_y + (kMlaDecHeadsPerPass * 16u) * kLmHeadMPerCol;
                        for (uint32_t row = 0; row < 4; ++row) {
                            const float* meta = reinterpret_cast<const float*>(meta_base + row * 32u);
                            const float m_c = meta[lh];
                            const float l_c = meta[kMlaDecHeadsPerPass + lh];
                            if (!(l_c > 0.0f)) continue;

                            const float m_new = std::max(m_cur, m_c);
                            const float alpha_old = (l_cur > 0.0f) ? std::exp(m_cur - m_new) : 0.0f;
                            const float w_new = l_c * std::exp(m_c - m_new);
                            const __m512 va_old = _mm512_set1_ps(alpha_old);
                            const __m512 vw_new = _mm512_set1_ps(w_new);

                            for (uint32_t c = 0; c < 16; ++c) {
                                const bf16_t* o_src = col_y + (lh * 16 + c) * kLmHeadMPerCol + row * 32u;
                                float* yd = y_dst + c * 32u;
                                _mm512_storeu_ps(
                                    yd,
                                    _mm512_fmadd_ps(
                                        vw_new, load_bf16_16_as_f32_v(o_src),
                                        _mm512_mul_ps(va_old, _mm512_loadu_ps(yd))));
                                _mm512_storeu_ps(
                                    yd + 16,
                                    _mm512_fmadd_ps(
                                        vw_new, load_bf16_16_as_f32_v(o_src + 16),
                                        _mm512_mul_ps(va_old, _mm512_loadu_ps(yd + 16))));
                            }
                            l_cur = l_cur * alpha_old + w_new;
                            m_cur = m_new;
                        }
                    }
                    m_tot[ti][h] = m_cur;
                    l_tot[ti][h] = l_cur;
                }
            });
            const auto t3 = clock::now();

            h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }

        // Exact tail tokens [shared_stripes * 128 .. kv_len[ti]) + 1/l normalization in 1 parallel_for.
        const size_t tail_begin = shared_stripes * kMlaDecStripeTokens;
        const size_t total_head_tasks = n_tok * kNHeads;
        pool.parallel_for(total_head_tasks, 4, [&](size_t tb, size_t te) {
            alignas(64) float tail_scores[kMlaDecStripeTokens];
            for (size_t idx = tb; idx < te; ++idx) {
                const size_t ti = idx / kNHeads;
                const size_t h = idx % kNHeads;
                const size_t kv_len_t = kv_lens[ti];
                float m_cur = m_tot[ti][h];
                float l_cur = l_tot[ti][h];
                float* y_dst = out_ptrs[ti] + h * kMlaDecKvLora;

                if (tail_begin < kv_len_t && cache_base != nullptr) {
                    const size_t tail_len = kv_len_t - tail_begin;
                    const bf16_t* qh = q_ptrs[ti] + h * kMlaDecLatentWidth;
                    float m_t = -INFINITY;
                    for (size_t s = 0; s < tail_len; ++s) {
                        const bf16_t* kv = cache_base + (tail_begin + s) * kMlaDecLatentWidth;
                        const float sv = dot_bf16_576_exec(qh, kv) * softmax_scale;
                        tail_scores[s] = sv;
                        if (sv > m_t) m_t = sv;
                    }
                    const float m_new = std::max(m_cur, m_t);
                    const float alpha_old = (l_cur > 0.0f) ? std::exp(m_cur - m_new) : 0.0f;
                    const __m512 va_old = _mm512_set1_ps(alpha_old);
                    for (size_t r = 0; r < kMlaDecKvLora; r += 16) {
                        _mm512_storeu_ps(y_dst + r, _mm512_mul_ps(va_old, _mm512_loadu_ps(y_dst + r)));
                    }
                    double l_tail = 0.0;
                    for (size_t s = 0; s < tail_len; ++s) {
                        const float w = std::exp(tail_scores[s] - m_new);
                        l_tail += static_cast<double>(w);
                        const __m512 vw = _mm512_set1_ps(w);
                        const bf16_t* kv = cache_base + (tail_begin + s) * kMlaDecLatentWidth;
                        for (size_t r = 0; r < kMlaDecKvLora; r += 32) {
                            _mm512_storeu_ps(
                                y_dst + r,
                                _mm512_fmadd_ps(vw, load_bf16_16_as_f32_v(kv + r), _mm512_loadu_ps(y_dst + r)));
                            _mm512_storeu_ps(
                                y_dst + r + 16,
                                _mm512_fmadd_ps(vw, load_bf16_16_as_f32_v(kv + r + 16), _mm512_loadu_ps(y_dst + r + 16)));
                        }
                    }
                    l_cur = l_cur * alpha_old + static_cast<float>(l_tail);
                }

                const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
                const __m512 vinv = _mm512_set1_ps(inv_l);
                for (size_t r = 0; r < kMlaDecKvLora; r += 16) {
                    _mm512_storeu_ps(y_dst + r, _mm512_mul_ps(_mm512_loadu_ps(y_dst + r), vinv));
                }
            }
        });
        return true;
    }
};

XrtNpuLinearExecutor::XrtNpuLinearExecutor(FixedThreadPool& pool, const XrtExecutorConfig& cfg)
    : impl_(std::make_unique<Impl>(pool, cfg)) {}

XrtNpuLinearExecutor::~XrtNpuLinearExecutor() = default;

void XrtNpuLinearExecutor::prepare_q4k_weight(const Q4KView& w) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->prepare_locked(w, false);
    impl_->prepare_decode_gemv_locked(w, std::min(impl_->decode_gemv_min_bytes, impl_->m2_decode_gemv_min_bytes));
}

void XrtNpuLinearExecutor::prepare_q4k_decode_only_weight(const Q4KView& w) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->prepare_decode_gemv_locked(w, 0);
}

void XrtNpuLinearExecutor::prepare_q4k_swiglu_weight(const Q4KView& w) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->prepare_locked(w, true)) {
        impl_->prepare_locked(w, false);
    }
}

void XrtNpuLinearExecutor::prepare_q4k_decode_mlp(const Q4KView& gate_up, const Q4KView& down) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->prepare_decode_mlp_locked(gate_up, down);
}

void XrtNpuLinearExecutor::prepare_q8_npu_weight(const Q8NpuView& w) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->prepare_lm_head_locked(w);
}

bool XrtNpuLinearExecutor::is_npu_active() const noexcept {
    return impl_->enabled;
}

bool XrtNpuLinearExecutor::supports_fused_swiglu() const noexcept {
    return impl_->enabled && impl_->has_rtm_glu;
}

bool XrtNpuLinearExecutor::supports_fused_decode_mlp() const noexcept {
    return impl_->enabled && impl_->decode_gemv_enabled;
}

bool XrtNpuLinearExecutor::supports_prefill_fused_mlp() const noexcept {
    return impl_->enabled && impl_->prefill_mlp_runlist_enabled;
}

bool XrtNpuLinearExecutor::supports_m2_decode_gemv() const noexcept {
    return impl_->enabled && impl_->decode_gemv_enabled;
}

bool XrtNpuLinearExecutor::is_lm_head_npu_active() const noexcept {
    return impl_->enabled && (impl_->decode_gemv_enabled || impl_->lm_head_enabled);
}

bool XrtNpuLinearExecutor::is_decode_gemv_npu_active() const noexcept {
    return impl_->enabled && impl_->decode_gemv_enabled;
}

bool XrtNpuLinearExecutor::is_mla_prefill_npu_active() const noexcept {
    return impl_->enabled && impl_->mla_prefill_enabled;
}

bool XrtNpuLinearExecutor::is_mla_decode_npu_active() const noexcept {
    return impl_->enabled && impl_->mla_decode_enabled;
}

bool XrtNpuLinearExecutor::is_prefill_switch_active() const noexcept {
    return impl_->enabled && impl_->prefill_switch_active;
}

bool XrtNpuLinearExecutor::is_decode_split_switch_active() const noexcept {
    return impl_->enabled && impl_->decode_split_switch_active;
}

bool XrtNpuLinearExecutor::benchmark_control_packet_switches(SwitchBenchResult& out) {
    out = SwitchBenchResult{};
#if defined(FLM_USE_HRX)
    return false;
#else
    if (!impl_->enabled) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->drain_pending_async_locked();
    using clock = std::chrono::steady_clock;

    constexpr size_t kStressCycles = 512;  // 512 cycles * 2 alternating runs = 1,024 checked runs

    // 1. Prefill single-context mm <-> mla control-packet benchmark + 1,024 checked alternating runlists.
    if (impl_->prefill_switch_active) {
        impl_->ensure_mm_clean_locked();

        constexpr uint32_t kMM_M = 64;
        constexpr uint32_t kMM_MCore = 16;
        constexpr uint32_t kMM_K = 512;
        constexpr uint32_t kMM_N = 512;
        const size_t mm_blocks = (kMM_N / kQ4nxRows) * (kMM_K / kQ4nxCols);
        const size_t raw_q4_bytes = mm_blocks * kQ4kBlockBytes;
        std::vector<int8_t> raw_w;
        fill_synthetic_q4nx_blocks(raw_w, mm_blocks);
        Q4KView tiny_wv{};
        tiny_wv.data = raw_w.data();
        tiny_wv.rows = kMM_N;
        tiny_wv.cols = kMM_K;
        tiny_wv.p_blocks = kMM_N / kQ4nxRows;
        tiny_wv.q_blocks = kMM_K / kQ4nxCols;

        std::vector<bf16_t> x_mm(kMM_M * kMM_K);
        for (size_t i = 0; i < x_mm.size(); ++i) {
            x_mm[i] = f32_to_bf16_rne(0.25f + 0.05f * static_cast<float>(i % 7u));
        }
        std::vector<bf16_t> y_mm_cpu(kMM_M * kMM_N);
        impl_->cpu_fallback.linear_q4k(x_mm.data(), tiny_wv, y_mm_cpu.data(), kMM_M);

        auto tmp_w_bo = impl_->mm_ctx->create_bo_buffer<uint8_t>(raw_q4_bytes);
        interleave_q4k_weights_2rows(tmp_w_bo.data(), tiny_wv, kMM_N);
        tmp_w_bo.sync_to_device();

        std::memcpy(impl_->shared_bo_x.data(), x_mm.data(), x_mm.size() * sizeof(bf16_t));
        impl_->shared_bo_x.bo().sync(
            XCL_BO_SYNC_BO_TO_DEVICE, round_up(x_mm.size() * sizeof(bf16_t), 4096), 0);

        npu_app tiny_mm_app = impl_->mm_ctx->create_app();
        build_dequant_mm_rtm_seq(tiny_mm_app.seq(), kMM_K, kMM_N, kMM_MCore, false, impl_->has_rtm_glu);

        // Prepare tiny isolated MLA prefill buffers inside mm_ctx.
        constexpr size_t kMlaT = kMlaQStride;  // 128 tokens = 1 Q chunk across 4 AIE rows
        constexpr size_t kMlaKv = 128;
        auto tmp_mla_q = impl_->mm_ctx->create_bo_buffer<uint16_t>(
            static_cast<size_t>(kMlaHeads) * kMlaT * kMlaDQk);
        auto tmp_mla_kv = impl_->mm_ctx->create_bo_buffer<uint16_t>(
            static_cast<size_t>(kMlaHeads) * kMlaKv * (kMlaDQk + kMlaDV));
        auto tmp_mla_o = impl_->mm_ctx->create_bo_buffer<uint16_t>(
            static_cast<size_t>(kMlaHeads) * kMlaT * kMlaDVOut);
        {
            auto* q_dst = reinterpret_cast<bf16_t*>(tmp_mla_q.data());
            auto* kv_dst = reinterpret_cast<bf16_t*>(tmp_mla_kv.data());
            for (size_t i = 0; i < static_cast<size_t>(kMlaHeads) * kMlaT * kMlaDQk; ++i) {
                q_dst[i] = f32_to_bf16_rne(0.15f + 0.02f * static_cast<float>(i % 5u));
            }
            for (size_t i = 0; i < static_cast<size_t>(kMlaHeads) * kMlaKv * (kMlaDQk + kMlaDV); ++i) {
                kv_dst[i] = f32_to_bf16_rne(0.10f + 0.03f * static_cast<float>(i % 7u));
            }
            tmp_mla_q.sync_to_device();
            tmp_mla_kv.sync_to_device();
            tmp_mla_o.memset(0);
            tmp_mla_o.sync_to_device();
        }
        npu_app tiny_mla_app = impl_->mm_ctx->create_app();
        build_mla_prefill_seq(
            tiny_mla_app.seq(), 0u, 1u, 0u, 0u, static_cast<uint32_t>(kMlaKv / kMlaKvBlock),
            static_cast<uint32_t>(kMlaT), static_cast<uint32_t>(kMlaKv));

        RaonArrayLock sw_lock(true);

        // Warmup & baseline reference capture for mm and mla.
        const size_t mm_out_elems = kMM_M * kMM_N;
        const size_t mm_sync_bytes = round_up(mm_out_elems * sizeof(bf16_t), 4096);
        const size_t mla_out_elems = static_cast<size_t>(kMlaHeads) * kMlaT * kMlaDVOut;
        const size_t mla_sync_bytes = round_up(mla_out_elems * sizeof(bf16_t), 4096);
        std::vector<bf16_t> mla_ref(mla_out_elems);
        {
            xrt::runlist rl = impl_->mm_ctx->create_runlist();
            xrt::run sw_cold = impl_->prefill_switches.make_run("cold_mm");
            xrt::run r_mm = tiny_mm_app.create_run(impl_->shared_bo_y, impl_->shared_bo_x, tmp_w_bo);
            xrt::run sw_in = impl_->prefill_switches.make_run("mm_then_mla");
            xrt::run r_mla = tiny_mla_app.create_run(tmp_mla_o, tmp_mla_q, tmp_mla_kv);
            xrt::run sw_out = impl_->prefill_switches.make_run("mla_then_mm");
            rl.add(sw_cold);
            rl.add(r_mm);
            rl.add(sw_in);
            rl.add(r_mla);
            rl.add(sw_out);
            rl.execute();
            flm::npu::wait_for_completion(rl, "raon_switch_bench_pre_warmup");
            impl_->shared_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mm_sync_bytes, 0);
            tmp_mla_o.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mla_sync_bytes, 0);
            const auto* bo_y = reinterpret_cast<const bf16_t*>(impl_->shared_bo_y.data());
            const auto* bo_o = reinterpret_cast<const bf16_t*>(tmp_mla_o.data());
            if (cosine_bf16_local(bo_y, y_mm_cpu.data(), mm_out_elems) < 0.999) {
                std::fprintf(stderr, "[switch_bench] prefill warmup tiny_mm cos < 0.999 (cos=%.6f)\n",
                             cosine_bf16_local(bo_y, y_mm_cpu.data(), mm_out_elems));
                return false;
            }
            std::memcpy(mla_ref.data(), bo_o, mla_out_elems * sizeof(bf16_t));
            double mla_norm = 0.0;
            for (size_t i = 0; i < mla_out_elems; ++i) {
                const float v = bf16_to_f32(mla_ref[i]);
                if (!std::isfinite(v)) {
                    std::fprintf(stderr, "[switch_bench] prefill warmup mla non-finite at %zu\n", i);
                    return false;
                }
                mla_norm += static_cast<double>(v) * v;
            }
            if (!(mla_norm > 0.0)) {
                std::fprintf(stderr, "[switch_bench] prefill warmup mla zero norm\n");
                return false;
            }
        }

        // Measure cold_mla latency after > 2 ms idle gap.
        {
            constexpr size_t kColdTrials = 8;
            double cold_sum_us = 0.0;
            for (size_t t = 0; t < kColdTrials; ++t) {
                std::this_thread::sleep_for(std::chrono::microseconds(2500));
                xrt::runlist rl_cold = impl_->mm_ctx->create_runlist();
                xrt::run sw_c = impl_->prefill_switches.make_run("cold_mla");
                rl_cold.add(sw_c);
                const auto t0 = clock::now();
                rl_cold.execute();
                flm::npu::wait_for_completion(rl_cold, "raon_bench_cold_mla");
                cold_sum_us += std::chrono::duration<double, std::micro>(clock::now() - t0).count();

                xrt::runlist rl_back = impl_->mm_ctx->create_runlist();
                xrt::run sw_b = impl_->prefill_switches.make_run("mla_then_mm");
                rl_back.add(sw_b);
                rl_back.execute();
                flm::npu::wait_for_completion(rl_back, "raon_bench_restore_mm");
            }
            out.prefill_cold_mla_us = cold_sum_us / static_cast<double>(kColdTrials);
        }

        // Measure pure warm switch pair latency (mm_then_mla + mla_then_mm).
        {
            xrt::runlist rl_p = impl_->mm_ctx->create_runlist();
            xrt::run r_prime = tiny_mm_app.create_run(impl_->shared_bo_y, impl_->shared_bo_x, tmp_w_bo);
            rl_p.add(r_prime);
            rl_p.execute();
            flm::npu::wait_for_completion(rl_p, "raon_bench_prime_mm");

            constexpr size_t kWarmTrials = 64;
            double warm_sum_us = 0.0;
            for (size_t t = 0; t < kWarmTrials; ++t) {
                xrt::runlist rl_w = impl_->mm_ctx->create_runlist();
                xrt::run sw_1 = impl_->prefill_switches.make_run("mm_then_mla");
                xrt::run sw_2 = impl_->prefill_switches.make_run("mla_then_mm");
                rl_w.add(sw_1);
                rl_w.add(sw_2);
                const auto t0 = clock::now();
                rl_w.execute();
                flm::npu::wait_for_completion(rl_w, "raon_bench_warm_pair");
                warm_sum_us += std::chrono::duration<double, std::micro>(clock::now() - t0).count();
            }
            out.prefill_warm_pair_us = warm_sum_us / static_cast<double>(kWarmTrials);
        }

        // 512 alternating checked cycles = 1,024 checked kernel runs + 1,024 switches.
        xrt::run sw_cold_mm = impl_->prefill_switches.make_run("cold_mm");
        xrt::run r_mm = tiny_mm_app.create_run(impl_->shared_bo_y, impl_->shared_bo_x, tmp_w_bo);
        xrt::run sw_in = impl_->prefill_switches.make_run("mm_then_mla");
        xrt::run r_mla = tiny_mla_app.create_run(tmp_mla_o, tmp_mla_q, tmp_mla_kv);
        xrt::run sw_out = impl_->prefill_switches.make_run("mla_then_mm");
        auto last_pre_tp = clock::now();
        for (size_t cyc = 0; cyc < kStressCycles; ++cyc) {
            xrt::runlist rl = impl_->mm_ctx->create_runlist();
            if (std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - last_pre_tp).count() > 600) {
                rl.add(sw_cold_mm);
            }
            rl.add(r_mm);
            rl.add(sw_in);
            rl.add(r_mla);
            rl.add(sw_out);
            rl.execute();
            flm::npu::wait_for_completion(rl, "raon_switch_stress_pre");
            last_pre_tp = clock::now();

            impl_->shared_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mm_sync_bytes, 0);
            tmp_mla_o.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mla_sync_bytes, 0);
            const auto* bo_y = reinterpret_cast<const bf16_t*>(impl_->shared_bo_y.data());
            const auto* bo_o = reinterpret_cast<const bf16_t*>(tmp_mla_o.data());
            if (cosine_bf16_local(bo_y, y_mm_cpu.data(), mm_out_elems) < 0.999) {
                std::fprintf(stderr, "[switch_bench] prefill stress cyc=%zu mm cos=%.6f < 0.999\n",
                             cyc, cosine_bf16_local(bo_y, y_mm_cpu.data(), mm_out_elems));
                return false;
            }
            if (cosine_bf16_local(bo_o, mla_ref.data(), mla_out_elems) < 0.9999) {
                std::fprintf(stderr, "[switch_bench] prefill stress cyc=%zu mla cos=%.6f < 0.9999\n",
                             cyc, cosine_bf16_local(bo_o, mla_ref.data(), mla_out_elems));
                return false;
            }
            out.prefill_checked_runs += 2;
        }
        impl_->mla_dirty_in_mm_ctx = false;
        impl_->last_npu_ctx = Impl::NpuArrayOwner::kNone;
    }

    // 2. Decode Split-ELF dec_q4k <-> dec_mla (_pm program_only + warm) 1,024 checked runlist test.
    if (!impl_->decode_q4k_xclbin_path.empty() && !impl_->decode_split_switch_path.empty()) {
        std::unique_ptr<RaonXclbinContext> scoped_dec_ctx;
        RaonSwitchSet scoped_dec_sw;
        RaonXclbinContext* dctx = nullptr;
        RaonSwitchSet* dsw = nullptr;
        if (impl_->decode_split_switch_active) {
            impl_->ensure_dec_q4k_clean_locked();
            dctx = impl_->decode_ctx.get();
            dsw = &impl_->decode_switches;
        } else {
            scoped_dec_ctx = std::make_unique<RaonXclbinContext>(
                npu_device::device_npu2, impl_->device.get(), impl_->decode_q4k_xclbin_path, false);
            scoped_dec_sw.load_file(impl_->decode_split_switch_path, *scoped_dec_ctx);
            dctx = scoped_dec_ctx.get();
            dsw = &scoped_dec_sw;
        }

        constexpr uint32_t kDecDin = 1024;
        constexpr uint32_t kDecDout = 2048;
        constexpr uint32_t kDecKBlocks = kDecDin / static_cast<uint32_t>(kQ4nxCols);   // 2 (even)
        constexpr uint32_t kDecRounds = kDecDout / kLmHeadMPerRound;                    // 2 (even)
        constexpr uint32_t kDecWStreamBf16 = 2u * kDecKBlocks * kDecodeGemvBf16PerWBlock;
        const size_t dec_blocks = (kDecDout / kQ4nxRows) * kDecKBlocks;
        const size_t dec_w_bytes = dec_blocks * kQ4kBlockBytes;

        std::vector<int8_t> raw_dw;
        fill_synthetic_q4nx_blocks(raw_dw, dec_blocks);
        Q4KView dec_wv{};
        dec_wv.data = raw_dw.data();
        dec_wv.rows = kDecDout;
        dec_wv.cols = kDecDin;
        dec_wv.p_blocks = kDecDout / kQ4nxRows;
        dec_wv.q_blocks = kDecKBlocks;

        std::vector<bf16_t> dec_x(kDecDin);
        for (size_t i = 0; i < dec_x.size(); ++i) {
            dec_x[i] = f32_to_bf16_rne(0.20f + 0.04f * static_cast<float>(i % 9u));
        }
        std::vector<bf16_t> dec_y_cpu(kDecDout);
        impl_->cpu_fallback.linear_q4k(dec_x.data(), dec_wv, dec_y_cpu.data(), 1);

        auto tmp_dx_q4k = dctx->create_bo_buffer<uint16_t>(kDecodeGemvSlotBf16);
        auto tmp_dx_mla = dctx->create_bo_buffer<uint16_t>(
            static_cast<size_t>(kMlaDecPassesM1) * kMlaDecXSlotBf16);
        auto tmp_dw = dctx->create_bo_buffer<uint8_t>(dec_w_bytes);
        auto tmp_dy = dctx->create_bo_buffer<uint16_t>(std::max<size_t>(8192u, kDecDout));
        reorder_q4k_decode_plain(tmp_dw.data(), dec_wv, kDecDout);
        tmp_dw.sync_to_device();

        {
            auto* p = reinterpret_cast<bf16_t*>(tmp_dx_q4k.data());
            write_decode_header(p, kDecKBlocks, kDecRounds, 0u);
            std::memcpy(p + kDecodeGemvHeaderBf16, dec_x.data(), kDecDin * sizeof(bf16_t));
            tmp_dx_q4k.bo().sync(
                XCL_BO_SYNC_BO_TO_DEVICE,
                round_up((kDecodeGemvHeaderBf16 + kDecDin) * sizeof(bf16_t), 4096), 0);
        }

        // Tiny dec_mla buffers (2 stripes = 256 tokens, EVEN k_blocks = 2, 4 passes = 32 heads).
        constexpr uint32_t kMlaDecBenchStripes = 2;
        auto tmp_mk_kv = dctx->create_bo_buffer<uint16_t>(
            static_cast<size_t>(kMlaDecBenchStripes) * kMlaDecStripeBf16);
        auto tmp_mk_y = dctx->create_bo_buffer<uint16_t>(
            static_cast<size_t>(kMlaDecPassesM1) * kMlaDecYPassBf16);
        {
            auto* kv_p = reinterpret_cast<bf16_t*>(tmp_mk_kv.data());
            for (size_t i = 0; i < static_cast<size_t>(kMlaDecBenchStripes) * kMlaDecStripeBf16; ++i) {
                kv_p[i] = f32_to_bf16_rne(0.10f + 0.02f * static_cast<float>(i % 7u));
            }
            tmp_mk_kv.sync_to_device();
            tmp_mk_y.memset(0);
            tmp_mk_y.sync_to_device();
        }
        {
            const float scale = 0.0833333f;
            uint32_t scale_bits = 0;
            std::memcpy(&scale_bits, &scale, sizeof(uint32_t));
            auto* base = reinterpret_cast<bf16_t*>(tmp_dx_mla.data());
            for (uint32_t p = 0; p < kMlaDecPassesM1; ++p) {
                bf16_t* slot = base + p * kMlaDecXSlotBf16;
                write_decode_header(slot, kMlaDecBenchStripes, kMlaDecHeadsPerPass, 3u, scale_bits);
                for (size_t d = 0; d < static_cast<size_t>(kMlaDecHeadsPerPass) * kMlaDecLatentWidth; ++d) {
                    slot[kDecodeGemvHeaderBf16 + d] = f32_to_bf16_rne(0.12f + 0.01f * static_cast<float>(d % 5u));
                }
            }
            tmp_dx_mla.bo().sync(
                XCL_BO_SYNC_BO_TO_DEVICE,
                round_up(static_cast<size_t>(kMlaDecPassesM1) * kMlaDecXSlotBf16 * sizeof(bf16_t), 4096), 0);
        }

        npu_app tiny_dq4_app = dctx->create_app();
        build_decode_gemv_seq(tiny_dq4_app.seq(), kDecWStreamBf16, kDecRounds, 1u, 0u);
        npu_app tiny_dmla_app = dctx->create_app();
        build_mla_decode_seq(tiny_dmla_app.seq(), 0u, kMlaDecBenchStripes, kMlaDecPassesM1);

        RaonArrayLock sw_lock(true);

        const size_t dq4_sync_bytes = std::max<size_t>(16384u, round_up(kDecDout * sizeof(bf16_t), 4096));
        const size_t dmla_out_elems = static_cast<size_t>(kMlaDecPassesM1) * kMlaDecYPassBf16;
        const size_t dmla_sync_bytes = round_up(dmla_out_elems * sizeof(bf16_t), 4096);
        std::vector<bf16_t> dmla_ref(dmla_out_elems);

        // Warmup + capture dec_mla baseline cleanly using atomic runlist.
        {
            xrt::runlist rl = dctx->create_runlist();
            xrt::run sw_c = dsw->make_run("cold_dec_q4k");
            xrt::run r_q = tiny_dq4_app.create_run(tmp_dy, tmp_dw, tmp_dx_q4k);
            xrt::run sw_in = dsw->make_run("dec_q4k_then_dec_mla");
            xrt::run r_m = tiny_dmla_app.create_run(tmp_mk_y, tmp_mk_kv, tmp_dx_mla);
            xrt::run sw_out = dsw->make_run("dec_mla_then_dec_q4k");
            rl.add(sw_c);
            rl.add(r_q);
            rl.add(sw_in);
            rl.add(r_m);
            rl.add(sw_out);
            rl.execute();
            flm::npu::wait_for_completion(rl, "raon_dec_bench_warmup");
            tmp_dy.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, dq4_sync_bytes, 0);
            tmp_mk_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, dmla_sync_bytes, 0);
            if (cosine_bf16_local(
                    reinterpret_cast<const bf16_t*>(tmp_dy.data()), dec_y_cpu.data(), kDecDout) < 0.999) {
                std::fprintf(stderr, "[switch_bench] decode warmup q4k cos=%.6f < 0.999\n",
                             cosine_bf16_local(reinterpret_cast<const bf16_t*>(tmp_dy.data()), dec_y_cpu.data(), kDecDout));
                return false;
            }
            std::memcpy(dmla_ref.data(), tmp_mk_y.data(), dmla_out_elems * sizeof(bf16_t));
            double mnorm = 0.0;
            for (size_t i = 0; i < 4096 && i < dmla_out_elems; ++i) {
                const float v = bf16_to_f32(dmla_ref[i]);
                if (std::isfinite(v)) mnorm += static_cast<double>(v) * v;
            }
            if (!(mnorm > 0.0)) {
                std::fprintf(stderr, "[switch_bench] decode warmup mla zero norm\n");
                return false;
            }
        }

        // Measure cold_dec_mla after > 2 ms idle gap.
        {
            constexpr size_t kColdTrials = 8;
            double cold_sum_us = 0.0;
            for (size_t t = 0; t < kColdTrials; ++t) {
                std::this_thread::sleep_for(std::chrono::microseconds(2500));
                xrt::runlist rl_c = dctx->create_runlist();
                xrt::run sw_c = dsw->make_run("cold_dec_mla");
                rl_c.add(sw_c);
                const auto t0 = clock::now();
                rl_c.execute();
                flm::npu::wait_for_completion(rl_c, "raon_bench_cold_dec_mla");
                cold_sum_us += std::chrono::duration<double, std::micro>(clock::now() - t0).count();

                xrt::runlist rl_b = dctx->create_runlist();
                xrt::run sw_b = dsw->make_run("dec_mla_then_dec_q4k");
                rl_b.add(sw_b);
                rl_b.execute();
                flm::npu::wait_for_completion(rl_b, "raon_bench_restore_dec_q4k");
            }
            out.decode_cold_us = cold_sum_us / static_cast<double>(kColdTrials);
        }

        // Measure full warm switch (single-switch avg) & program_only (_pm) switch (single-switch avg).
        auto measure_dec_switch = [&](const char* sw_ab, const char* sw_ba) -> double {
            xrt::runlist rl_p = dctx->create_runlist();
            xrt::run r_p = tiny_dq4_app.create_run(tmp_dy, tmp_dw, tmp_dx_q4k);
            rl_p.add(r_p);
            rl_p.execute();
            flm::npu::wait_for_completion(rl_p, "raon_dec_prime");

            constexpr size_t kWarmTrials = 64;
            double sum_us = 0.0;
            for (size_t t = 0; t < kWarmTrials; ++t) {
                xrt::runlist rl_w = dctx->create_runlist();
                xrt::run s1 = dsw->make_run(sw_ab);
                xrt::run s2 = dsw->make_run(sw_ba);
                rl_w.add(s1);
                rl_w.add(s2);
                const auto t0 = clock::now();
                rl_w.execute();
                flm::npu::wait_for_completion(rl_w, "raon_dec_pair");
                sum_us += std::chrono::duration<double, std::micro>(clock::now() - t0).count();
            }
            return (sum_us / static_cast<double>(kWarmTrials)) * 0.5;
        };
        out.decode_warm_switch_us = measure_dec_switch("dec_q4k_then_dec_mla", "dec_mla_then_dec_q4k");
        out.decode_pm_switch_us = measure_dec_switch("dec_q4k_then_dec_mla_pm", "dec_mla_then_dec_q4k_pm");

        // 512 atomic cycles = 1,024 checked alternating dec_q4k <-> dec_mla dispatches using _pm!
        xrt::run sw_cold_dq = dsw->make_run("cold_dec_q4k");
        xrt::run r_q = tiny_dq4_app.create_run(tmp_dy, tmp_dw, tmp_dx_q4k);
        xrt::run sw_ab = dsw->make_run("dec_q4k_then_dec_mla_pm");
        xrt::run r_m = tiny_dmla_app.create_run(tmp_mk_y, tmp_mk_kv, tmp_dx_mla);
        xrt::run sw_ba = dsw->make_run("dec_mla_then_dec_q4k_pm");
        auto last_dec_tp = clock::now();
        for (size_t cyc = 0; cyc < kStressCycles; ++cyc) {
            xrt::runlist rl = dctx->create_runlist();
            if (std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - last_dec_tp).count() > 600) {
                rl.add(sw_cold_dq);
            }
            rl.add(r_q);
            rl.add(sw_ab);
            rl.add(r_m);
            rl.add(sw_ba);
            rl.execute();
            flm::npu::wait_for_completion(rl, "raon_dec_stress_pm");
            last_dec_tp = clock::now();

            tmp_dy.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, dq4_sync_bytes, 0);
            tmp_mk_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, dmla_sync_bytes, 0);
            if (cosine_bf16_local(
                    reinterpret_cast<const bf16_t*>(tmp_dy.data()), dec_y_cpu.data(), kDecDout) < 0.999) {
                std::fprintf(stderr, "[switch_bench] decode stress cyc=%zu q4k cos=%.6f < 0.999\n",
                             cyc, cosine_bf16_local(reinterpret_cast<const bf16_t*>(tmp_dy.data()), dec_y_cpu.data(), kDecDout));
                return false;
            }
            if (cosine_bf16_local(
                    reinterpret_cast<const bf16_t*>(tmp_mk_y.data()), dmla_ref.data(), 16384u) < 0.9999) {
                std::fprintf(stderr, "[switch_bench] decode stress cyc=%zu mla cos=%.6f < 0.9999\n",
                             cyc, cosine_bf16_local(reinterpret_cast<const bf16_t*>(tmp_mk_y.data()), dmla_ref.data(), 16384u));
                return false;
            }
            out.decode_checked_runs += 2;
        }
        impl_->mla_dirty_in_dec_ctx = false;
        impl_->last_npu_ctx = Impl::NpuArrayOwner::kNone;
    }

    return true;
#endif  // FLM_USE_HRX
}

size_t XrtNpuLinearExecutor::mla_decode_min_kv() const noexcept {
    return impl_->mla_decode_min_kv;
}

void XrtNpuLinearExecutor::sync_mla_decode_kv(
    size_t mla_layer_idx,
    const bf16_t* cache_base,
    size_t latent_width,
    size_t dirty_begin,
    size_t dirty_end) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->sync_mla_decode_kv_locked(mla_layer_idx, cache_base, latent_width, dirty_begin, dirty_end);
}

void XrtNpuLinearExecutor::invalidate_mla_decode_kv() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->drain_pending_async_locked();
    for (auto& layer : impl_->mla_decode_kv_layers) {
        layer.runs.clear();
    }
}

bool XrtNpuLinearExecutor::mla_decode_attention(
    size_t mla_layer_idx,
    const bf16_t* q_full_32x576,
    const bf16_t* cache_base,
    size_t kv_len,
    float softmax_scale,
    float* attn_lat_32x512_out) {
    if (!impl_->enabled || !impl_->mla_decode_enabled || kv_len < impl_->mla_decode_min_kv ||
        !q_full_32x576 || !attn_lat_32x512_out) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->drain_pending_async_locked();
    const bf16_t* q_ptrs[1] = {q_full_32x576};
    const size_t kv_lens[1] = {kv_len};
    float* out_ptrs[1] = {attn_lat_32x512_out};
    return impl_->execute_mla_decode_batch_locked(
        mla_layer_idx, q_ptrs, kv_lens, 1, cache_base, softmax_scale, out_ptrs);
}

bool XrtNpuLinearExecutor::mla_decode_attention_m2(
    size_t mla_layer_idx,
    const bf16_t* q_full_0_32x576,
    const bf16_t* q_full_1_32x576,
    const bf16_t* cache_base,
    size_t kv_len0,
    size_t kv_len1,
    float softmax_scale,
    float* attn_lat_0_32x512_out,
    float* attn_lat_1_32x512_out) {
    if (!impl_->enabled || !impl_->mla_decode_enabled ||
        std::min(kv_len0, kv_len1) < impl_->mla_decode_min_kv ||
        !q_full_0_32x576 || !q_full_1_32x576 ||
        !attn_lat_0_32x512_out || !attn_lat_1_32x512_out) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->drain_pending_async_locked();
    const bf16_t* q_ptrs[2] = {q_full_0_32x576, q_full_1_32x576};
    const size_t kv_lens[2] = {kv_len0, kv_len1};
    float* out_ptrs[2] = {attn_lat_0_32x512_out, attn_lat_1_32x512_out};
    return impl_->execute_mla_decode_batch_locked(
        mla_layer_idx, q_ptrs, kv_lens, 2, cache_base, softmax_scale, out_ptrs);
}

size_t XrtNpuLinearExecutor::decode_gemv_min_bytes() const noexcept {
    return impl_->decode_gemv_min_bytes;
}

size_t XrtNpuLinearExecutor::max_mla_kv_window() const noexcept {
    return impl_->mla_kv_window;
}

bool XrtNpuLinearExecutor::mla_prefill_attention(
    const bf16_t* q_tok_major,
    const bf16_t* kv_exp_tok_major,
    const bf16_t* k_pe_cache,
    size_t latent_width,
    size_t ctx_start,
    size_t t_tokens,
    float softmax_scale,
    bf16_t* out_tok_major,
    const bf16_t* gate_in,
    size_t gate_row_stride,
    size_t gate_col_offset) {
    if (!impl_->enabled || !impl_->mla_prefill_enabled || t_tokens < 16 ||
        (ctx_start + t_tokens) < impl_->mla_prefill_min_kv ||
        (ctx_start + t_tokens) > 65536u ||
        latent_width < 64u) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->execute_mla_prefill_locked(
        q_tok_major, kv_exp_tok_major, k_pe_cache, latent_width,
        ctx_start, t_tokens, softmax_scale, out_tok_major,
        gate_in, gate_row_stride, gate_col_offset);
    return true;
}

bool XrtNpuLinearExecutor::mla_prefill_window(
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
    float* l_acc_tok_major) {
    if (!impl_->enabled || !impl_->mla_prefill_enabled || t_tokens < 16 ||
        (ctx_start + t_tokens) < impl_->mla_prefill_min_kv ||
        win_len == 0 || win_len > 65536u || (win_start % kMlaQStride) != 0 ||
        latent_width < 64u || !y_acc_tok_major || !m_acc_tok_major || !l_acc_tok_major) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->execute_mla_prefill_window_locked(
        q_tok_major, kv_exp_win, k_pe_win, latent_width,
        ctx_start, t_tokens, win_start, win_len, softmax_scale, reuse_packed_q,
        y_acc_tok_major, m_acc_tok_major, l_acc_tok_major);
    return true;
}

bool XrtNpuLinearExecutor::mla_prefill_windows_pipelined(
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
    if (!impl_->enabled || !impl_->mla_prefill_enabled || t_tokens < 16 ||
        (ctx_start + t_tokens) < impl_->mla_prefill_min_kv ||
        num_windows == 0 || !windows || latent_width < 64u ||
        !y_acc_tok_major || !m_acc_tok_major || !l_acc_tok_major) {
        return false;
    }
    for (size_t i = 0; i < num_windows; ++i) {
        if (windows[i].win_len == 0 || windows[i].win_len > 65536u ||
            (windows[i].win_start % kMlaQStride) != 0) {
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->execute_mla_prefill_windows_pipelined_locked(
        q_tok_major,
        windows,
        num_windows,
        latent_width,
        ctx_start,
        t_tokens,
        softmax_scale,
        reuse_packed_q_first,
        y_acc_tok_major,
        m_acc_tok_major,
        l_acc_tok_major);
    return true;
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

    if ((m_tokens == 1 || m_tokens == 2) && impl_->enabled && impl_->decode_gemv_enabled) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        const size_t min_bytes = (m_tokens == 2)
            ? impl_->m2_decode_gemv_min_bytes
            : impl_->decode_gemv_min_bytes;
        if (Impl::PreparedDecodeWeight* dw = impl_->prepare_decode_gemv_locked(w, min_bytes)) {
            if (m_tokens == 1) {
                impl_->execute_decode_gemv_locked(*dw, x, y);
            } else {
                impl_->execute_decode_gemv_m2_locked(*dw, x, y, y + dw->dout_valid);
            }
            return;
        }
    }

    if (!impl_->enabled || m_tokens < impl_->npu_min_tokens ||
        (w.cols % kDesiredK) != 0 || w.cols > kMaxDin) {
        impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->cpu_fallback.linear_q4k(x, w, y, m_tokens);
        return;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    Impl::PreparedWeight* pw = impl_->prepare_locked(w, false);
    if (!pw) {
        impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->cpu_fallback.linear_q4k(x, w, y, m_tokens);
        return;
    }
    impl_->execute_prepared(*pw, x, y, m_tokens);
}

void XrtNpuLinearExecutor::linear_q4k_m2_split(
    const bf16_t* x, const Q4KView& w, bf16_t* y0, bf16_t* y1) {
    if (impl_->enabled && impl_->decode_gemv_enabled) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (Impl::PreparedDecodeWeight* dw =
                impl_->prepare_decode_gemv_locked(w, impl_->m2_decode_gemv_min_bytes)) {
            impl_->execute_decode_gemv_m2_locked(*dw, x, y0, y1);
            return;
        }
    }
    impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->cpu_fallback.linear_q4k_m2_split(x, w, y0, y1);
}

void XrtNpuLinearExecutor::linear_q4k_decode_mlp(
    const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
    if (impl_->enabled && impl_->decode_gemv_enabled) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (Impl::PreparedDecodeMlp* pm = impl_->prepare_decode_mlp_locked(gate_up, down)) {
            impl_->execute_decode_mlp_locked(*pm, x, y);
            return;
        }
    }
    impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->cpu_fallback.linear_q4k_decode_mlp(x, gate_up, down, y);
}

void XrtNpuLinearExecutor::linear_q4k_decode_mlp_m2(
    const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
    if (impl_->enabled && impl_->decode_gemv_enabled) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (Impl::PreparedDecodeMlp* pm = impl_->prepare_decode_mlp_locked(gate_up, down)) {
            impl_->execute_decode_mlp_m2_locked(*pm, x, y);
            return;
        }
    }
    impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->cpu_fallback.linear_q4k_decode_mlp_m2(x, gate_up, down, y);
}

NpuAsyncHandle XrtNpuLinearExecutor::start_linear_q4k(
    const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) {
    if (m_tokens == 0) return {};
    if (impl_->async_overlap_enabled && (m_tokens == 1 || m_tokens == 2) &&
        impl_->enabled && impl_->decode_gemv_enabled) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        const size_t min_bytes = (m_tokens == 2)
            ? impl_->m2_decode_gemv_min_bytes
            : impl_->decode_gemv_min_bytes;
        if (Impl::PreparedDecodeWeight* dw = impl_->prepare_decode_gemv_locked(w, min_bytes)) {
            const uint64_t tok = (m_tokens == 1)
                ? impl_->start_decode_gemv_locked(*dw, x, y)
                : impl_->start_decode_gemv_m2_locked(*dw, x, y, y + dw->dout_valid);
            return NpuAsyncHandle{tok};
        }
    }
    linear_q4k(x, w, y, m_tokens);
    return {};
}

NpuAsyncHandle XrtNpuLinearExecutor::start_linear_q4k_decode_mlp(
    const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
    if (impl_->async_overlap_enabled && impl_->enabled && impl_->decode_gemv_enabled) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (Impl::PreparedDecodeMlp* pm = impl_->prepare_decode_mlp_locked(gate_up, down)) {
            return NpuAsyncHandle{impl_->start_decode_mlp_locked(*pm, x, y)};
        }
    }
    linear_q4k_decode_mlp(x, gate_up, down, y);
    return {};
}

NpuAsyncHandle XrtNpuLinearExecutor::start_linear_q4k_decode_mlp_m2(
    const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y) {
    if (impl_->async_overlap_enabled && impl_->enabled && impl_->decode_gemv_enabled) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (Impl::PreparedDecodeMlp* pm = impl_->prepare_decode_mlp_locked(gate_up, down)) {
            return NpuAsyncHandle{impl_->start_decode_mlp_m2_locked(*pm, x, y)};
        }
    }
    linear_q4k_decode_mlp_m2(x, gate_up, down, y);
    return {};
}

void XrtNpuLinearExecutor::wait_async(NpuAsyncHandle handle) {
    if (!handle.pending()) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->finish_pending_async_locked(handle.token);
}

void XrtNpuLinearExecutor::linear_q4k_swiglu(
    const bf16_t* x, const Q4KView& w, bf16_t* y, size_t m_tokens) {
    if (m_tokens == 0) return;

    if (!impl_->enabled || !impl_->has_rtm_glu || m_tokens < impl_->npu_min_tokens ||
        (w.cols % kDesiredK) != 0 || w.cols > kMaxDin || (w.rows % 1024) != 0) {
        impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->cpu_fallback.linear_q4k_swiglu(x, w, y, m_tokens);
        return;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    Impl::PreparedWeight* pw = impl_->prepare_locked(w, true);
    if (!pw) {
        impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->cpu_fallback.linear_q4k_swiglu(x, w, y, m_tokens);
        return;
    }
    impl_->execute_prepared(*pw, x, y, m_tokens);
}

void XrtNpuLinearExecutor::linear_q4k_prefill_mlp(
    const bf16_t* x, const Q4KView& gate_up, const Q4KView& down, bf16_t* y, size_t m_tokens) {
    if (m_tokens == 0) return;

    const size_t inter_dim = gate_up.rows / 2;
    const size_t down_out_pad = round_up(down.rows, kPadDoutAlign);
    if (!impl_->enabled || !impl_->prefill_mlp_runlist_enabled || m_tokens < impl_->npu_min_tokens ||
        (gate_up.cols % kDesiredK) != 0 || gate_up.cols > kMaxDin || (gate_up.rows % 1024) != 0 ||
        inter_dim != down.cols || (down.cols % kDesiredK) != 0 || down.cols > kMaxDin ||
        down_out_pad > kMaxPrefillMlpOutPad) {
        std::vector<bf16_t> act_tmp(m_tokens * inter_dim);
        linear_q4k_swiglu(x, gate_up, act_tmp.data(), m_tokens);
        linear_q4k(act_tmp.data(), down, y, m_tokens);
        return;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    Impl::PreparedWeight* pw_gu = impl_->prepare_locked(gate_up, true);
    Impl::PreparedWeight* pw_down = impl_->prepare_locked(down, false);
    if (!pw_gu || !pw_down || (pw_gu->dout_pad / 2) != pw_down->din) {
        std::vector<bf16_t> act_tmp(m_tokens * inter_dim);
        if (pw_gu) {
            impl_->execute_prepared(*pw_gu, x, act_tmp.data(), m_tokens);
        } else {
            impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
            impl_->cpu_fallback.linear_q4k_swiglu(x, gate_up, act_tmp.data(), m_tokens);
        }
        if (pw_down) {
            impl_->execute_prepared(*pw_down, act_tmp.data(), y, m_tokens);
        } else {
            impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
            impl_->cpu_fallback.linear_q4k(act_tmp.data(), down, y, m_tokens);
        }
        return;
    }
    impl_->execute_prefill_fused_mlp(*pw_gu, *pw_down, x, y, m_tokens);
}

void XrtNpuLinearExecutor::linear_q8_npu(
    const bf16_t* x, const Q8NpuView& w, bf16_t* y, size_t m_tokens) {
    if (impl_->lm_head_enabled && m_tokens == 1 && w.cols == kLmHeadDin &&
        w.rows <= kLmHeadVocabPadded) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->prepare_lm_head_locked(w)) {
            impl_->execute_lm_head_decode(x, y);
            return;
        }
    }
    impl_->cpu_fallback_calls.fetch_add(1, std::memory_order_relaxed);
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
