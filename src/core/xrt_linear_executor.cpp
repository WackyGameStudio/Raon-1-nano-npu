#include "xrt_linear_executor.hpp"
#include "avx512_math.hpp"

#include <array>
#include "npu_utils/npu_utils.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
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

constexpr uint32_t kMlaDecPasses = 8;
constexpr uint32_t kMlaDecHeadsPerPass = 4;
constexpr uint32_t kMlaDecKvLora = 512;
constexpr uint32_t kMlaDecLatentWidth = 576;
constexpr uint32_t kMlaDecStripeTokens = 128;
constexpr uint32_t kMlaDecMaxChunkStripes = 512;  // 65,536 tokens per NPU dispatch
constexpr uint32_t kMlaDecStripeBf16 = 32 * kDecodeGemvBf16PerWBlock;         // 75,776 BF16
constexpr uint32_t kMlaDecColStreamBf16 = 2 * kDecodeGemvBf16PerWBlock;      // 4,736 BF16
constexpr uint32_t kMlaDecRoundsPerPass = kMlaDecHeadsPerPass * 16 + 1;      // 65
constexpr uint32_t kMlaDecYPerColBf16 = kMlaDecRoundsPerPass * kLmHeadMPerCol;  // 8,320 BF16
constexpr uint32_t kMlaDecYPassBf16 = kColumns * kMlaDecYPerColBf16;          // 66,560 BF16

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

void build_mla_decode_seq(npu_sequence* seq, uint32_t stripe_start, uint32_t k_blocks) {
    static constexpr npu_tiles kIT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int kXPktId = 0;
    constexpr int kWPktId = 1;
    // Split 4,736-BF16 column stream into 4 x 1,184 BF16 sub-lines (592 uint32 <= 1024 Shim wrap limit).
    constexpr uint32_t kSubLineBf16 = kMlaDecColStreamBf16 / 4;  // 1,184 BF16

    seq->clear_cmds();
    for (uint32_t pass = 0; pass < kMlaDecPasses; ++pass) {
        const uint32_t x_off_bf16 = pass * kDecodeGemvSlotBf16;
        seq->npu_dma_memcpy_nd(
            sizeof(uint16_t), 2, MM2S, kIT[0], bd_0, it_channel_0,
            {0, 0, 0, x_off_bf16}, {1, 1, 1, kDecodeGemvSlotBf16}, {0, 0, 0, 1},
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

void reorder_q8_npu_decode_2slot(uint8_t* dst, const Q8NpuView& w, size_t dout_pad) noexcept {
    const size_t p_valid = w.p_blocks;
    const size_t p_pad = dout_pad / kQ4nxRows;
    const size_t q = w.q_blocks;
    const auto* src = reinterpret_cast<const uint8_t*>(w.data);
    size_t offset = 0;

    for (size_t r = 0; r < p_pad; r += 4) {
        for (size_t half = 0; half < 2; ++half) {
            for (size_t c = 0; c < q; ++c) {
                // Slot A: 512 B scales + 4096 B qs_lo + 128 B zero = 4736 B
                for (size_t i = 0; i < 2; ++i) {
                    const size_t row = r + half * 2 + i;
                    if (row < p_valid) {
                        const uint8_t* blk = src + (row * q + c) * kQ8NpuBlockBytes;
                        std::memcpy(dst + offset, blk, 4608);
                        std::memset(dst + offset + 4608, 0, kQ4kBlockBytes - 4608);
                    } else {
                        std::memset(dst + offset, 0, kQ4kBlockBytes);
                    }
                    offset += kQ4kBlockBytes;
                }
                // Slot B: 4096 B qs_hi + 640 B zero = 4736 B
                for (size_t i = 0; i < 2; ++i) {
                    const size_t row = r + half * 2 + i;
                    if (row < p_valid) {
                        const uint8_t* blk = src + (row * q + c) * kQ8NpuBlockBytes;
                        std::memcpy(dst + offset, blk + 4608, 4096);
                        std::memset(dst + offset + 4096, 0, kQ4kBlockBytes - 4096);
                    } else {
                        std::memset(dst + offset, 0, kQ4kBlockBytes);
                    }
                    offset += kQ4kBlockBytes;
                }
            }
        }
    }
}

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

}  // namespace

struct XrtNpuLinearExecutor::Impl {
    FixedThreadPool& pool;
    CpuAvx512LinearExecutor cpu_fallback;
    size_t npu_min_tokens = 16;
    bool enabled = false;
    bool has_rtm_glu = false;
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
    npu_app_manager* lm_head_mgr = nullptr;
    npu_app_manager* decode_gemv_mgr = nullptr;
    npu_app_manager* mla_prefill_mgr = nullptr;
    bool lm_head_enabled = false;
    bool lm_head_ready = false;
    bool decode_gemv_enabled = false;
    bool mla_prefill_enabled = false;
    bool mla_decode_enabled = false;
    size_t decode_gemv_min_bytes = 3 * 1024 * 1024;
    size_t m2_decode_gemv_min_bytes = 1536 * 1024;
    size_t mla_prefill_min_kv = 256;
    size_t mla_decode_min_kv = 32768;
    size_t mla_kv_window = kMlaDefaultKvWindow;
    uint32_t lm_head_din = 0;
    uint32_t lm_head_vocab_valid = 0;
    uint32_t lm_head_vocab_pad = 0;
    const int8_t* lm_head_w_ptr = nullptr;

    buffer<uint16_t> shared_bo_x;
    buffer<uint16_t> shared_bo_y;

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
        std::map<uint32_t, xrt::run> runs_by_m;
    };

    std::map<ShapeKey, npu_app> apps;
    std::unordered_map<const int8_t*, PreparedWeight> weights;
    std::unordered_map<const int8_t*, PreparedWeight> glu_weights;

    npu_app lm_head_app;
    buffer<uint16_t> lm_head_bo_x;
    buffer<uint16_t> lm_head_bo_y;
    buffer<uint8_t> lm_head_bo_w;
    xrt::run lm_head_run;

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
        xrt::run run;
        xrt::run run_m2;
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
        xrt::run run;
        npu_app app_m2;
        xrt::run run_m2;
    };

    buffer<uint16_t> decode_bo_x;
    buffer<uint16_t> decode_bo_y;
    std::map<DecodeShapeKey, npu_app> decode_apps;
    std::unordered_map<const int8_t*, PreparedDecodeWeight> decode_weights;
    std::unordered_map<const int8_t*, PreparedDecodeMlp> decode_mlps;
    buffer<uint8_t> lm_head_2slot_bo_w;
    xrt::run lm_head_2slot_run;

    struct MlaDecodeKey {
        uint32_t stripe_start;
        uint32_t k_blocks;
        bool operator<(const MlaDecodeKey& o) const noexcept {
            return std::tie(stripe_start, k_blocks) < std::tie(o.stripe_start, o.k_blocks);
        }
    };
    struct MlaDecodeKvLayer {
        buffer<uint16_t> bo;
        size_t cap_stripes = 0;
        size_t bo_generation = 0;
        std::map<MlaDecodeKey, xrt::run> runs;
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
    struct MlaAppRun {
        npu_app app;
        xrt::run run;
    };
    size_t mla_cap_t_pad = 0;
    size_t mla_cap_kv_pad = 0;
    buffer<uint16_t> mla_bo_q;
    buffer<uint16_t> mla_bo_kv;
    buffer<uint16_t> mla_bo_o;
    std::map<MlaShapeKey, MlaAppRun> mla_apps;

    Impl(FixedThreadPool& pool_in, const XrtExecutorConfig& cfg)
        : pool(pool_in),
          cpu_fallback(pool_in),
          npu_min_tokens(cfg.npu_min_tokens),
          decode_gemv_min_bytes(cfg.decode_gemv_min_bytes),
          mla_prefill_min_kv(cfg.mla_prefill_min_kv),
          mla_decode_min_kv(cfg.mla_decode_min_kv) {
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
            // and offload MLA decode (>=2048) where NPU beats E-core CPU Shared-KV (+9-11% measured).
            decode_gemv_min_bytes = 0;
            m2_decode_gemv_min_bytes = 0;
            mla_decode_min_kv = std::min<size_t>(mla_decode_min_kv, 2048);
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

        if (!cfg.decode_gemv_xclbin_path.empty()) {
            decode_gemv_mgr = xclbin_mgr->register_xclbin(cfg.decode_gemv_xclbin_path);
            decode_bo_x = decode_gemv_mgr->create_bo_buffer<uint16_t>(kMlaDecPasses * kDecodeGemvSlotBf16);
            decode_bo_y = decode_gemv_mgr->create_bo_buffer<uint16_t>(2u * kLmHeadVocabPadded);
            mla_decode_bo_y = decode_gemv_mgr->create_bo_buffer<uint16_t>(kMlaDecPasses * kMlaDecYPassBf16);
            decode_bo_x.memset(0);
            decode_bo_y.memset(0);
            mla_decode_bo_y.memset(0);
            decode_bo_x.sync_to_device();
            decode_bo_y.sync_to_device();
            mla_decode_bo_y.sync_to_device();
            decode_gemv_enabled = true;
            lm_head_enabled = true;
            mla_decode_enabled = (mla_decode_min_kv > 0);
        } else if (!cfg.lm_head_xclbin_path.empty()) {
            lm_head_mgr = xclbin_mgr->register_xclbin(cfg.lm_head_xclbin_path);
            lm_head_bo_x = lm_head_mgr->create_bo_buffer<uint16_t>(kLmHeadDin);
            lm_head_bo_y = lm_head_mgr->create_bo_buffer<uint16_t>(kLmHeadVocabPadded);
            lm_head_bo_x.memset(0);
            lm_head_bo_y.memset(0);
            lm_head_bo_x.sync_to_device();
            lm_head_bo_y.sync_to_device();
            lm_head_enabled = true;
        }
        if (!disable_mla_env && !cfg.mla_prefill_xclbin_path.empty()) {
            mla_prefill_mgr = xclbin_mgr->register_xclbin(cfg.mla_prefill_xclbin_path);
            mla_prefill_enabled = true;
        }

        enabled = true;
    }

    npu_app& get_or_build_app(uint32_t din, uint32_t dout_pad, uint32_t m_core, bool glu) {
        const ShapeKey key{din, dout_pad, m_core, glu};
        auto it = apps.find(key);
        if (it != apps.end()) {
            return it->second;
        }
        npu_app app = mm_mgr->create_app();
        build_dequant_mm_rtm_seq(app.seq(), din, dout_pad, m_core, glu, has_rtm_glu);
        auto [inserted, _] = apps.emplace(key, std::move(app));
        return inserted->second;
    }

    xrt::run& get_or_build_run(PreparedWeight& pw, uint32_t m_core) {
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
        pw.weight_bo = mm_mgr->create_bo_buffer<uint8_t>(bo_bytes);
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
        npu_app app = decode_gemv_mgr->create_app();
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
        dw.weight_bo = decode_gemv_mgr->create_bo_buffer<uint8_t>(bo_bytes);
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
        pm.weight_bo = decode_gemv_mgr->create_bo_buffer<uint8_t>(gu_bytes + down_bytes);
        reorder_q4k_decode_swiglu(pm.weight_bo.data(), gate_up);
        reorder_q4k_decode_plain(pm.weight_bo.data() + gu_bytes, down, out_pad);
        pm.weight_bo.sync_to_device();

        pm.app = decode_gemv_mgr->create_app();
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
            decode_bo_y.bo().size(),
            std::max<size_t>(kMinFromDeviceSyncBytes, round_up(valid_elems * sizeof(bf16_t), 4096)));
        decode_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_sync_bytes, 0);
        const auto* bo_y = reinterpret_cast<const bf16_t*>(decode_bo_y.data());
        std::memcpy(dst, bo_y, valid_elems * sizeof(bf16_t));
    }

    void sync_decode_y_m2(bf16_t* dst, size_t valid_elems, size_t y_tok_stride_bf16) {
        constexpr size_t kMinFromDeviceSyncBytes = 16384;
        const size_t total_span = y_tok_stride_bf16 + valid_elems;
        const size_t y_sync_bytes = std::min<size_t>(
            decode_bo_y.bo().size(),
            std::max<size_t>(kMinFromDeviceSyncBytes, round_up(total_span * sizeof(bf16_t), 4096)));
        decode_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_sync_bytes, 0);
        const auto* bo_y = reinterpret_cast<const bf16_t*>(decode_bo_y.data());
        std::memcpy(dst, bo_y, valid_elems * sizeof(bf16_t));
        std::memcpy(dst + valid_elems, bo_y + y_tok_stride_bf16, valid_elems * sizeof(bf16_t));
    }

    void execute_decode_gemv_locked(PreparedDecodeWeight& dw, const bf16_t* x, bf16_t* y) {
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const auto t0 = clock::now();
        auto* slot = reinterpret_cast<bf16_t*>(decode_bo_x.data());
        write_decode_header(slot, dw.k_blocks, dw.rounds, 0);
        std::memcpy(slot + kDecodeGemvHeaderBf16, x, static_cast<size_t>(dw.din) * sizeof(bf16_t));
        const size_t x_sync_bytes = std::min<size_t>(
            decode_bo_x.bo().size(),
            round_up((kDecodeGemvHeaderBf16 + static_cast<size_t>(dw.din)) * sizeof(bf16_t), 4096));
        decode_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
        const auto t1 = clock::now();

        dw.run.start();
        flm::npu::wait_for_completion(dw.run, "raon_decode_gemv");
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        sync_decode_y(y, static_cast<size_t>(dw.dout_valid));
        const auto t3 = clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    void execute_decode_gemv_m2_locked(PreparedDecodeWeight& dw, const bf16_t* x, bf16_t* y) {
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        if (!dw.run_m2) {
            npu_app& app = get_or_build_decode_app(dw.w_per_stream_bf16, dw.rounds, 2, dw.dout_pad);
            dw.run_m2 = app.create_run(decode_bo_y, dw.weight_bo, decode_bo_x);
        }

        const auto t0 = clock::now();
        auto* slot = reinterpret_cast<bf16_t*>(decode_bo_x.data());
        write_decode_header(slot, dw.k_blocks, dw.rounds, 4);
        std::memcpy(slot + kDecodeGemvHeaderBf16, x, 2u * static_cast<size_t>(dw.din) * sizeof(bf16_t));
        const size_t x_sync_bytes = std::min<size_t>(
            decode_bo_x.bo().size(),
            round_up((kDecodeGemvHeaderBf16 + 2u * static_cast<size_t>(dw.din)) * sizeof(bf16_t), 4096));
        decode_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
        const auto t1 = clock::now();

        dw.run_m2.start();
        flm::npu::wait_for_completion(dw.run_m2, "raon_decode_gemv_m2");
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        sync_decode_y_m2(y, static_cast<size_t>(dw.dout_valid), static_cast<size_t>(dw.dout_pad));
        const auto t3 = clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    void execute_decode_mlp_locked(PreparedDecodeMlp& pm, const bf16_t* x, bf16_t* y) {
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const auto t0 = clock::now();
        auto* slot0 = reinterpret_cast<bf16_t*>(decode_bo_x.data());
        auto* slot1 = slot0 + kDecodeGemvSlotBf16;
        write_decode_header(slot0, pm.k_in_blocks, pm.rounds1, 1);
        std::memcpy(slot0 + kDecodeGemvHeaderBf16, x, static_cast<size_t>(pm.din) * sizeof(bf16_t));
        // Slot 1 carries the Pass 2 down-projection header; Pass 1 writes activations after it.
        write_decode_header(
            slot1,
            pm.inter_dim / static_cast<uint32_t>(kQ4nxCols),
            pm.out_pad / kLmHeadMPerRound,
            0);
        // Sync up through slot1's 32-BF16 header (12320 * 2 + 64 = 24704 B).
        const size_t x_sync_bytes = std::min<size_t>(
            decode_bo_x.bo().size(),
            round_up((kDecodeGemvSlotBf16 + kDecodeGemvHeaderBf16) * sizeof(bf16_t), 4096));
        decode_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
        const auto t1 = clock::now();

        pm.run.start();
        flm::npu::wait_for_completion(pm.run, "raon_decode_mlp");
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        sync_decode_y(y, static_cast<size_t>(pm.out_valid));
        const auto t3 = clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    void execute_decode_mlp_m2_locked(PreparedDecodeMlp& pm, const bf16_t* x, bf16_t* y) {
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        if (!pm.run_m2) {
            pm.app_m2 = decode_gemv_mgr->create_app();
            build_decode_fused_mlp_seq(pm.app_m2.seq(), pm.din, pm.inter_dim, pm.out_pad, 2);
            pm.run_m2 = pm.app_m2.create_run(decode_bo_y, pm.weight_bo, decode_bo_x);
        }

        const auto t0 = clock::now();
        auto* slot0 = reinterpret_cast<bf16_t*>(decode_bo_x.data());
        auto* slot1 = slot0 + kDecodeGemvSlotBf16;
        write_decode_header(slot0, pm.k_in_blocks, pm.rounds1, 5);
        std::memcpy(slot0 + kDecodeGemvHeaderBf16, x, 2u * static_cast<size_t>(pm.din) * sizeof(bf16_t));
        write_decode_header(
            slot1,
            pm.inter_dim / static_cast<uint32_t>(kQ4nxCols),
            pm.out_pad / kLmHeadMPerRound,
            4);
        const size_t x_sync_bytes = std::min<size_t>(
            decode_bo_x.bo().size(),
            round_up((kDecodeGemvSlotBf16 + kDecodeGemvHeaderBf16) * sizeof(bf16_t), 4096));
        decode_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
        const auto t1 = clock::now();

        pm.run_m2.start();
        flm::npu::wait_for_completion(pm.run_m2, "raon_decode_mlp_m2");
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        sync_decode_y_m2(y, static_cast<size_t>(pm.out_valid), static_cast<size_t>(pm.out_pad));
        const auto t3 = clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    bool prepare_lm_head_locked(const Q8NpuView& w) {
        if (!lm_head_enabled || !w.data || w.cols != kLmHeadDin || w.rows == 0 ||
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

        const size_t p_pad = vocab_pad / kQ4nxRows;
        if (decode_gemv_enabled) {
            const uint32_t k_blocks = static_cast<uint32_t>(w.q_blocks);
            const uint32_t rounds = vocab_pad / kLmHeadMPerRound;
            const uint32_t w_per_stream = 4 * k_blocks * kDecodeGemvBf16PerWBlock;
            const size_t bo_bytes = p_pad * w.q_blocks * 2 * kQ4kBlockBytes;
            lm_head_2slot_bo_w = decode_gemv_mgr->create_bo_buffer<uint8_t>(bo_bytes);
            reorder_q8_npu_decode_2slot(lm_head_2slot_bo_w.data(), w, vocab_pad);
            lm_head_2slot_bo_w.sync_to_device();

            npu_app& app = get_or_build_decode_app(w_per_stream, rounds);
            lm_head_2slot_run = app.create_run(decode_bo_y, lm_head_2slot_bo_w, decode_bo_x);
        } else {
            const size_t bo_bytes = p_pad * w.q_blocks * kQ8NpuBlockBytes;
            lm_head_bo_w = lm_head_mgr->create_bo_buffer<uint8_t>(bo_bytes);
            reorder_q8_npu_lm_head(lm_head_bo_w.data(), w, vocab_pad);
            lm_head_bo_w.sync_to_device();

            lm_head_app = lm_head_mgr->create_app();
            build_lm_head_q8_seq(lm_head_app.seq(), static_cast<uint32_t>(w.cols), vocab_pad);
            lm_head_run = lm_head_app.create_run(lm_head_bo_y, lm_head_bo_w, lm_head_bo_x);
        }

        lm_head_din = static_cast<uint32_t>(w.cols);
        lm_head_vocab_valid = static_cast<uint32_t>(w.rows);
        lm_head_vocab_pad = vocab_pad;
        lm_head_w_ptr = w.data;
        lm_head_ready = true;
        return true;
    }

    void execute_lm_head_decode(const bf16_t* x, bf16_t* y) {
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        if (decode_gemv_enabled) {
            const auto t0 = clock::now();
            auto* slot = reinterpret_cast<bf16_t*>(decode_bo_x.data());
            const uint32_t k_blocks = lm_head_din / static_cast<uint32_t>(kQ4nxCols);
            const uint32_t rounds = lm_head_vocab_pad / kLmHeadMPerRound;
            write_decode_header(slot, k_blocks, rounds, 2);
            std::memcpy(slot + kDecodeGemvHeaderBf16, x, static_cast<size_t>(lm_head_din) * sizeof(bf16_t));
            const size_t x_sync_bytes = std::min<size_t>(
                decode_bo_x.bo().size(),
                round_up((kDecodeGemvHeaderBf16 + static_cast<size_t>(lm_head_din)) * sizeof(bf16_t), 4096));
            decode_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
            const auto t1 = clock::now();

            lm_head_2slot_run.start();
            flm::npu::wait_for_completion(lm_head_2slot_run, "raon_decode_gemv_lm_head");
            dispatch_count.fetch_add(1, std::memory_order_relaxed);
            timed_dispatches += 1;
            const auto t2 = clock::now();

            const size_t y_sync_bytes = std::min<size_t>(
                decode_bo_y.bo().size(),
                round_up(static_cast<size_t>(lm_head_vocab_valid) * sizeof(bf16_t), 4096));
            decode_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_sync_bytes, 0);
            const auto* bo_y = reinterpret_cast<const bf16_t*>(decode_bo_y.data());
            std::memcpy(y, bo_y, static_cast<size_t>(lm_head_vocab_valid) * sizeof(bf16_t));
            const auto t3 = clock::now();

            h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
            return;
        }

        const auto t0 = clock::now();
        auto* bo_x = reinterpret_cast<bf16_t*>(lm_head_bo_x.data());
        std::memcpy(bo_x, x, static_cast<size_t>(lm_head_din) * sizeof(bf16_t));
        const size_t x_sync_bytes = std::min<size_t>(
            lm_head_bo_x.bo().size(),
            round_up(static_cast<size_t>(lm_head_din) * sizeof(bf16_t), 4096));
        lm_head_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
        const auto t1 = clock::now();

        lm_head_run.start();
        flm::npu::wait_for_completion(lm_head_run, "raon_lm_head_q8");
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        const size_t y_sync_bytes = std::min<size_t>(
            lm_head_bo_y.bo().size(),
            round_up(static_cast<size_t>(lm_head_vocab_valid) * sizeof(bf16_t), 4096));
        lm_head_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_sync_bytes, 0);
        const auto* bo_y = reinterpret_cast<const bf16_t*>(lm_head_bo_y.data());
        std::memcpy(y, bo_y, static_cast<size_t>(lm_head_vocab_valid) * sizeof(bf16_t));
        const auto t3 = clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    void execute_prepared(PreparedWeight& pw, const bf16_t* x, bf16_t* y, size_t m_tokens) {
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
                shared_bo_x.bo().size(),
                round_up(covered * din * sizeof(bf16_t), 4096));
            shared_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
            const auto t1 = clock::now();

            xrt::run& run = get_or_build_run(pw, m_core);
            run.start();
            flm::npu::wait_for_completion(run, pw.glu ? "raon_dequant_mm_rtm_glu" : "raon_dequant_mm_rtm");
            dispatch_count.fetch_add(1, std::memory_order_relaxed);
            timed_dispatches += 1;
            const auto t2 = clock::now();

            const size_t y_sync_bytes = std::min<size_t>(
                shared_bo_y.bo().size(),
                round_up(chunk * dout_pad * sizeof(bf16_t), 4096));
            shared_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_sync_bytes, 0);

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
        using clock = std::chrono::steady_clock;
        timed_npu_calls += 1;

        const size_t max_kv = ctx_start + t_tokens;
        const size_t l_begin = (ctx_start / kMlaQStride) * kMlaQStride;
        const size_t q_pad_front = ctx_start - l_begin;
        const size_t t_pad = round_up(q_pad_front + t_tokens, kMlaQStride);
        const uint32_t q_chunks = static_cast<uint32_t>(t_pad / kMlaQStride);
        const size_t kv_pad = round_up(max_kv, kMlaKvBlock);
        const uint32_t max_kv_blocks = static_cast<uint32_t>(kv_pad / kMlaKvBlock);

        if (t_pad > mla_cap_t_pad || kv_pad > mla_cap_kv_pad) {
            mla_apps.clear();
            if (t_pad > mla_cap_t_pad) {
                mla_cap_t_pad = std::max<size_t>(t_pad, 512);
                mla_bo_q = mla_prefill_mgr->create_bo_buffer<uint16_t>(
                    static_cast<size_t>(kMlaHeads) * mla_cap_t_pad * kMlaDQk);
                mla_bo_o = mla_prefill_mgr->create_bo_buffer<uint16_t>(
                    static_cast<size_t>(kMlaHeads) * mla_cap_t_pad * kMlaDVOut);
            }
            if (kv_pad > mla_cap_kv_pad) {
                mla_cap_kv_pad = std::max<size_t>(kv_pad, 512);
                mla_bo_kv = mla_prefill_mgr->create_bo_buffer<uint16_t>(
                    static_cast<size_t>(kMlaHeads) * mla_cap_kv_pad * (kMlaDQk + kMlaDV));
            }
        }

        const auto t0 = clock::now();
        auto* bo_q = reinterpret_cast<bf16_t*>(mla_bo_q.data());
        auto* bo_kv = reinterpret_cast<bf16_t*>(mla_bo_kv.data());
        constexpr size_t q_tok_stride = kMlaHeads * kMlaDQk;         // 6144
        constexpr size_t kv_exp_stride = kMlaHeads * (128u + kMlaDV); // 8192
        const size_t pe_offset = latent_width - 64u;                 // 512
        const size_t kv_head_elems = kv_pad * (kMlaDQk + kMlaDV);
        const size_t k_head_elems = kv_pad * kMlaDQk;

        // Pack Q [kMlaHeads, t_pad, 192] (pre-scaled by softmax_scale) & KV [kMlaHeads, kv_pad*(192+128)].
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

                bf16_t* k_dst_h = bo_kv + h * kv_head_elems;
                bf16_t* v_dst_h = k_dst_h + k_head_elems;
                for (size_t s = 0; s < max_kv; ++s) {
                    const bf16_t* src_kv = kv_exp_tok_major + s * kv_exp_stride + h * 256u;
                    const bf16_t* src_pe = k_pe_cache + s * latent_width + pe_offset;
                    bf16_t* k_dst = k_dst_h + s * kMlaDQk;
                    std::memcpy(k_dst, src_kv, 128u * sizeof(bf16_t));
                    std::memcpy(k_dst + 128u, src_pe, 64u * sizeof(bf16_t));
                    std::memcpy(v_dst_h + s * kMlaDV, src_kv + 128u, kMlaDV * sizeof(bf16_t));
                }
                if (max_kv < kv_pad) {
                    const size_t kv_tail = kv_pad - max_kv;
                    std::memset(k_dst_h + max_kv * kMlaDQk, 0, kv_tail * kMlaDQk * sizeof(bf16_t));
                    std::memset(v_dst_h + max_kv * kMlaDV, 0, kv_tail * kMlaDV * sizeof(bf16_t));
                }
            }
        });

        const size_t q_sync_bytes = std::min<size_t>(
            mla_bo_q.bo().size(),
            round_up(static_cast<size_t>(kMlaHeads) * t_pad * kMlaDQk * sizeof(bf16_t), 4096));
        const size_t kv_sync_bytes = std::min<size_t>(
            mla_bo_kv.bo().size(),
            round_up(static_cast<size_t>(kMlaHeads) * kv_head_elems * sizeof(bf16_t), 4096));
        mla_bo_q.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, q_sync_bytes, 0);
        mla_bo_kv.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, kv_sync_bytes, 0);
        const auto t1 = clock::now();

        const MlaShapeKey key{
            static_cast<uint32_t>(l_begin),
            q_chunks,
            0u,
            0u,
            max_kv_blocks,
            static_cast<uint32_t>(t_pad),
            static_cast<uint32_t>(kv_pad),
        };
        auto it = mla_apps.find(key);
        if (it == mla_apps.end()) {
            if (mla_apps.size() >= 32) {
                mla_apps.clear();
            }
            MlaAppRun entry{mla_prefill_mgr->create_app(), {}};
            build_mla_prefill_seq(
                entry.app.seq(),
                static_cast<uint32_t>(l_begin),
                q_chunks,
                0u,
                0u,
                max_kv_blocks,
                static_cast<uint32_t>(t_pad),
                static_cast<uint32_t>(kv_pad));
            entry.run = entry.app.create_run(mla_bo_o, mla_bo_q, mla_bo_kv);
            it = mla_apps.emplace(key, std::move(entry)).first;
        }
        it->second.run.start();
        flm::npu::wait_for_completion(it->second.run, "raon_mla_prefill");
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        const size_t o_sync_bytes = std::min<size_t>(
            mla_bo_o.bo().size(),
            round_up(static_cast<size_t>(kMlaHeads) * t_pad * kMlaDVOut * sizeof(bf16_t), 4096));
        mla_bo_o.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, o_sync_bytes, 0);

        const auto* bo_o = reinterpret_cast<const bf16_t*>(mla_bo_o.data());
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

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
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

        const bool need_pack_q = !reuse_packed_q || (t_pad > mla_cap_t_pad);
        if (t_pad > mla_cap_t_pad || kv_pad > mla_cap_kv_pad) {
            mla_apps.clear();
            if (t_pad > mla_cap_t_pad) {
                mla_cap_t_pad = std::max<size_t>(t_pad, 512);
                mla_bo_q = mla_prefill_mgr->create_bo_buffer<uint16_t>(
                    static_cast<size_t>(kMlaHeads) * mla_cap_t_pad * kMlaDQk);
                mla_bo_o = mla_prefill_mgr->create_bo_buffer<uint16_t>(
                    static_cast<size_t>(kMlaHeads) * mla_cap_t_pad * kMlaDVOut);
            }
            if (kv_pad > mla_cap_kv_pad) {
                mla_cap_kv_pad = std::max<size_t>(kv_pad, 512);
                mla_bo_kv = mla_prefill_mgr->create_bo_buffer<uint16_t>(
                    static_cast<size_t>(kMlaHeads) * mla_cap_kv_pad * (kMlaDQk + kMlaDV));
            }
        }

        const auto t0 = clock::now();
        auto* bo_q = reinterpret_cast<bf16_t*>(mla_bo_q.data());
        auto* bo_kv = reinterpret_cast<bf16_t*>(mla_bo_kv.data());
        constexpr size_t q_tok_stride = kMlaHeads * kMlaDQk;          // 6144
        constexpr size_t kv_exp_stride = kMlaHeads * (128u + kMlaDV); // 8192
        const size_t pe_offset = latent_width - 64u;                  // 512
        const size_t kv_head_elems = kv_pad * (kMlaDQk + kMlaDV);
        const size_t k_head_elems = kv_pad * kMlaDQk;

        pool.parallel_for(kMlaHeads, 1, [&](size_t hb, size_t he) {
            for (size_t h = hb; h < he; ++h) {
                if (need_pack_q) {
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

        if (need_pack_q) {
            const size_t q_sync_bytes = std::min<size_t>(
                mla_bo_q.bo().size(),
                round_up(static_cast<size_t>(kMlaHeads) * t_pad * kMlaDQk * sizeof(bf16_t), 4096));
            mla_bo_q.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, q_sync_bytes, 0);
        }
        const size_t kv_sync_bytes = std::min<size_t>(
            mla_bo_kv.bo().size(),
            round_up(static_cast<size_t>(kMlaHeads) * kv_head_elems * sizeof(bf16_t), 4096));
        mla_bo_kv.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, kv_sync_bytes, 0);
        const auto t1 = clock::now();

        const MlaShapeKey key{
            static_cast<uint32_t>(active_l_begin),
            active_q_chunks,
            round_skip,
            static_cast<uint32_t>(win_start),
            kv_win_blocks,
            static_cast<uint32_t>(t_pad),
            static_cast<uint32_t>(kv_pad),
        };
        auto it = mla_apps.find(key);
        if (it == mla_apps.end()) {
            if (mla_apps.size() >= 32) {
                mla_apps.clear();
            }
            MlaAppRun entry{mla_prefill_mgr->create_app(), {}};
            build_mla_prefill_seq(
                entry.app.seq(),
                static_cast<uint32_t>(active_l_begin),
                active_q_chunks,
                round_skip,
                static_cast<uint32_t>(win_start),
                kv_win_blocks,
                static_cast<uint32_t>(t_pad),
                static_cast<uint32_t>(kv_pad));
            entry.run = entry.app.create_run(mla_bo_o, mla_bo_q, mla_bo_kv);
            it = mla_apps.emplace(key, std::move(entry)).first;
        }
        it->second.run.start();
        flm::npu::wait_for_completion(it->second.run, "raon_mla_prefill_win");
        dispatch_count.fetch_add(1, std::memory_order_relaxed);
        timed_dispatches += 1;
        const auto t2 = clock::now();

        const size_t o_sync_bytes = std::min<size_t>(
            mla_bo_o.bo().size(),
            round_up(static_cast<size_t>(kMlaHeads) * t_pad * kMlaDVOut * sizeof(bf16_t), 4096));
        mla_bo_o.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, o_sync_bytes, 0);

        const auto* bo_o = reinterpret_cast<const bf16_t*>(mla_bo_o.data());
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
        const auto t3 = clock::now();

        h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    npu_app& get_or_build_mla_decode_app(uint32_t stripe_start, uint32_t k_blocks) {
        const MlaDecodeKey key{stripe_start, k_blocks};
        auto it = mla_decode_apps.find(key);
        if (it != mla_decode_apps.end()) {
            return it->second;
        }
        npu_app app = decode_gemv_mgr->create_app();
        build_mla_decode_seq(app.seq(), stripe_start, k_blocks);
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
            layer.bo = decode_gemv_mgr->create_bo_buffer<uint16_t>(grown * kMlaDecStripeBf16);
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
                layer.bo.bo().size() - byte_off,
                round_up(end_bytes - byte_off, 4096));
            if (sync_len > 0) {
                layer.bo.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, sync_len, byte_off);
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
                    layer.bo.bo().size() - page_off,
                    round_up(max_byte - page_off, 4096));
                if (sync_len > 0) {
                    layer.bo.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, sync_len, page_off);
                }
            }
        }
    }

    bool execute_mla_decode_locked(
        size_t mla_layer_idx,
        const bf16_t* q_full_32x576,
        const bf16_t* cache_base,
        size_t kv_len,
        float softmax_scale,
        float* attn_lat_32x512_out) {
        if (!mla_decode_enabled || mla_layer_idx >= mla_decode_kv_layers.size() ||
            kv_len < kMlaDecStripeTokens) {
            return false;
        }
        auto& layer = mla_decode_kv_layers[mla_layer_idx];
        const size_t total_stripes = kv_len / kMlaDecStripeTokens;
        if (total_stripes > layer.cap_stripes || total_stripes == 0) {
            return false;
        }

        using clock = std::chrono::steady_clock;
        constexpr size_t kNHeads = 32;
        std::array<float, kNHeads> m_tot{};
        std::array<float, kNHeads> l_tot{};
        m_tot.fill(-INFINITY);
        l_tot.fill(0.0f);
        std::memset(attn_lat_32x512_out, 0, kNHeads * kMlaDecKvLora * sizeof(float));

        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &softmax_scale, sizeof(uint32_t));

        for (size_t stripe_start = 0; stripe_start < total_stripes; stripe_start += kMlaDecMaxChunkStripes) {
            const uint32_t chunk_stripes = static_cast<uint32_t>(
                std::min<size_t>(kMlaDecMaxChunkStripes, total_stripes - stripe_start));
            timed_npu_calls += 1;

            const auto t0 = clock::now();
            auto* bo_x_base = reinterpret_cast<bf16_t*>(decode_bo_x.data());
            for (uint32_t p = 0; p < kMlaDecPasses; ++p) {
                bf16_t* slot = bo_x_base + p * kDecodeGemvSlotBf16;
                write_decode_header(slot, chunk_stripes, kMlaDecHeadsPerPass, 3, scale_bits);
                std::memcpy(
                    slot + kDecodeGemvHeaderBf16,
                    q_full_32x576 + p * kMlaDecHeadsPerPass * kMlaDecLatentWidth,
                    static_cast<size_t>(kMlaDecHeadsPerPass) * kMlaDecLatentWidth * sizeof(bf16_t));
            }
            const size_t x_sync_bytes = std::min<size_t>(
                decode_bo_x.bo().size(),
                round_up(static_cast<size_t>(kMlaDecPasses) * kDecodeGemvSlotBf16 * sizeof(bf16_t), 4096));
            decode_bo_x.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, x_sync_bytes, 0);
            const auto t1 = clock::now();

            const MlaDecodeKey key{static_cast<uint32_t>(stripe_start), chunk_stripes};
            auto run_it = layer.runs.find(key);
            if (run_it == layer.runs.end()) {
                npu_app& app = get_or_build_mla_decode_app(key.stripe_start, key.k_blocks);
                run_it = layer.runs.emplace(key, app.create_run(mla_decode_bo_y, layer.bo, decode_bo_x)).first;
            }
            run_it->second.start();
            flm::npu::wait_for_completion(run_it->second, "raon_mla_decode");
            dispatch_count.fetch_add(1, std::memory_order_relaxed);
            timed_dispatches += 1;
            const auto t2 = clock::now();

            const size_t y_sync_bytes = std::min<size_t>(
                mla_decode_bo_y.bo().size(),
                round_up(static_cast<size_t>(kMlaDecPasses) * kMlaDecYPassBf16 * sizeof(bf16_t), 4096));
            mla_decode_bo_y.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_sync_bytes, 0);

            const auto* bo_y = reinterpret_cast<const bf16_t*>(mla_decode_bo_y.data());
            for (uint32_t p = 0; p < kMlaDecPasses; ++p) {
                const bf16_t* pass_y = bo_y + p * kMlaDecYPassBf16;
                for (uint32_t col = 0; col < kColumns; ++col) {
                    const bf16_t* col_y = pass_y + col * kMlaDecYPerColBf16;
                    const bf16_t* meta_base = col_y + 64 * kLmHeadMPerCol;
                    for (uint32_t row = 0; row < 4; ++row) {
                        const float* meta = reinterpret_cast<const float*>(meta_base + row * 32);
                        for (uint32_t lh = 0; lh < kMlaDecHeadsPerPass; ++lh) {
                            const float m_c = meta[lh];
                            const float l_c = meta[kMlaDecHeadsPerPass + lh];
                            if (!(l_c > 0.0f)) continue;

                            const size_t h = p * kMlaDecHeadsPerPass + lh;
                            const float m_new = std::max(m_tot[h], m_c);
                            const float alpha_old = (l_tot[h] > 0.0f) ? std::exp(m_tot[h] - m_new) : 0.0f;
                            const float w_new = l_c * std::exp(m_c - m_new);
                            const __m512 va_old = _mm512_set1_ps(alpha_old);
                            const __m512 vw_new = _mm512_set1_ps(w_new);
                            float* y_dst = attn_lat_32x512_out + h * kMlaDecKvLora;

                            for (uint32_t c = 0; c < 16; ++c) {
                                const bf16_t* o_src = col_y + (lh * 16 + c) * kLmHeadMPerCol + row * 32;
                                float* yd = y_dst + c * 32;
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
                            l_tot[h] = l_tot[h] * alpha_old + w_new;
                            m_tot[h] = m_new;
                        }
                    }
                }
            }
            const auto t3 = clock::now();

            h2d_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ert_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            d2h_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }

        // Exact tail tokens [total_stripes * 128 .. kv_len) on CPU (< 128 tokens)
        const size_t tail_begin = total_stripes * kMlaDecStripeTokens;
        if (tail_begin < kv_len && cache_base != nullptr) {
            const size_t tail_len = kv_len - tail_begin;
            alignas(64) float q_f32[kMlaDecLatentWidth];
            alignas(64) float tail_scores[kMlaDecStripeTokens];
            for (size_t h = 0; h < kNHeads; ++h) {
                const bf16_t* qh = q_full_32x576 + h * kMlaDecLatentWidth;
                for (size_t r = 0; r < kMlaDecLatentWidth; r += 16) {
                    _mm512_storeu_ps(q_f32 + r, load_bf16_16_as_f32_v(qh + r));
                }
                float m_t = -INFINITY;
                for (size_t s = 0; s < tail_len; ++s) {
                    const bf16_t* kv = cache_base + (tail_begin + s) * kMlaDecLatentWidth;
                    __m512 acc0 = _mm512_setzero_ps();
                    __m512 acc1 = _mm512_setzero_ps();
                    for (size_t r = 0; r < kMlaDecLatentWidth; r += 32) {
                        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_f32 + r), load_bf16_16_as_f32_v(kv + r), acc0);
                        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_f32 + r + 16), load_bf16_16_as_f32_v(kv + r + 16), acc1);
                    }
                    const float sv = hsum_f32_v(_mm512_add_ps(acc0, acc1)) * softmax_scale;
                    tail_scores[s] = sv;
                    if (sv > m_t) m_t = sv;
                }
                const float m_new = std::max(m_tot[h], m_t);
                const float alpha_old = (l_tot[h] > 0.0f) ? std::exp(m_tot[h] - m_new) : 0.0f;
                float* y_dst = attn_lat_32x512_out + h * kMlaDecKvLora;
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
                l_tot[h] = l_tot[h] * alpha_old + static_cast<float>(l_tail);
                m_tot[h] = m_new;
            }
        }

        // Normalize all 32 heads by 1 / l_tot[h]
        for (size_t h = 0; h < kNHeads; ++h) {
            const float inv_l = (l_tot[h] > 0.0f) ? (1.0f / l_tot[h]) : 0.0f;
            const __m512 vinv = _mm512_set1_ps(inv_l);
            float* y_dst = attn_lat_32x512_out + h * kMlaDecKvLora;
            for (size_t r = 0; r < kMlaDecKvLora; r += 16) {
                _mm512_storeu_ps(y_dst + r, _mm512_mul_ps(_mm512_loadu_ps(y_dst + r), vinv));
            }
        }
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

bool XrtNpuLinearExecutor::supports_m2_decode_gemv() const noexcept {
    return impl_->enabled && impl_->decode_gemv_enabled;
}

bool XrtNpuLinearExecutor::is_lm_head_npu_active() const noexcept {
    return impl_->enabled && impl_->lm_head_enabled;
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
    return impl_->execute_mla_decode_locked(
        mla_layer_idx, q_full_32x576, cache_base, kv_len, softmax_scale, attn_lat_32x512_out);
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
                impl_->execute_decode_gemv_m2_locked(*dw, x, y);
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
