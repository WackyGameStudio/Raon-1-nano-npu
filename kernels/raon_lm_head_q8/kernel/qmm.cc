// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Derived from FastFlowLM Qwen3_5/lm_head_npu_bin (Apache-2.0 WITH LLVM-exception),
// adapted for Raon-1-nano (MODEL_DIM=1536, VOCAB_SIZE=259840, pre-normalized BF16 input).

#include <aie_api/aie.hpp>
#include "common.h"
#include "aie_kernel_utils.h"
#include "q8_core.h"

constexpr int VOCAB_SIZE        = 259840;
constexpr int MODEL_DIM         = 1536;
constexpr int NUM_CTS           = 32;
constexpr int M_PER_ROUND       = 32 * 32;
constexpr int VOCAB_SIZE_PADDED = (VOCAB_SIZE + M_PER_ROUND - 1) / M_PER_ROUND * M_PER_ROUND;  // 260096
constexpr int MODEL_DIM_PADDED  = (MODEL_DIM + QXNX_COL_BLOCK_SIZE - 1) / QXNX_COL_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE;  // 1536

constexpr int ROUNDS   = VOCAB_SIZE_PADDED / M_PER_ROUND;       // 254
constexpr int K_BLOCKS = MODEL_DIM_PADDED / QXNX_COL_BLOCK_SIZE; // 6

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

template <int m>
void copy_y(bf16* y, const float* y_acc) {
    for (int i = 0; i < m / 16; ++i) {
        aie::vector<float, 16> y_vec = aie::load_v<16>(y_acc + i * 16);
        aie::accum<accfloat, 16> acc;
        acc.from_vector(y_vec);
        aie::store_v(y + i * 16, acc.template to_vector<bf16>());
    }
}

extern "C" {
void qmm(
    bf16* y_ping, bf16* y_pong,
    q80_block_t* w_ping, q80_block_t* w_pong,
    bf16* x
) {
    // Peano's CDO loader does not zero .bss; keep persistent ping/pong toggles in .data.
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_y_ping = false;
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_w_ping = false;

    alignas(aie::vector_decl_align) float y_acc[QXNX_ROW_BLOCK_SIZE];

    _lock_acquire(x_cons_lock);

    for (int r = 0; r < ROUNDS; ++r) {
        zero_vectorized<float, QXNX_ROW_BLOCK_SIZE>(y_acc);

        for (int k = 0; k < K_BLOCKS; ++k) {
            bf16* x_using = x + k * QXNX_COL_BLOCK_SIZE;

            _lock_acquire(w_cons_lock);
            is_w_ping = !is_w_ping;
            q80_block_t* w_using = is_w_ping ? w_ping : w_pong;

            _Q80_x_bf16(y_acc, x_using, w_using);

            _lock_release(w_prod_lock);
        }

        _lock_acquire(y_prod_lock);

        is_y_ping = !is_y_ping;
        bf16* y_using = is_y_ping ? y_ping : y_pong;
        copy_y<QXNX_ROW_BLOCK_SIZE>(y_using, y_acc);

        _lock_release(y_cons_lock);
    }

    _lock_release(x_prod_lock);
}
}
