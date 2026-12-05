// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Derived from FastFlowLM Qwen3_5/lm_head_npu_bin and dequant_mm_bfp16_rtm2_glu (Apache-2.0 WITH LLVM-exception),
// adapted for Raon-1-nano unified decode GEMV (Q4_K plain, Q4_K fused SwiGLU, 2-slot Q8_NPU).

#include <aie_api/aie.hpp>
#include <stdint.h>
#include "common.h"
#include "aie_kernel_utils.h"
#include "q8_core.h"
#include "q4k_core.h"

constexpr int MAX_K_DIM = 6144;
constexpr int HEADER_BF16 = 32;

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

template <unsigned N>
__attribute__((always_inline)) aie::vector<bfloat16, N> getSiluBf16_nonLUT(aie::vector<bfloat16, N> x) {
    const bfloat16 half = 0.5f;
    const bfloat16 one = 1.0f;
    aie::vector<bfloat16, N> v_half = aie::broadcast<bfloat16, N>(half);
    aie::vector<bfloat16, N> v_one = aie::broadcast<bfloat16, N>(one);
    aie::accum<accfloat, N> x_mul_half = aie::mul(x, v_half);
    aie::vector<bfloat16, N> tanh_x_half = aie::tanh<bfloat16>(x_mul_half.template to_vector<float>());
    aie::vector<bfloat16, N> tanh_x_half_plus_one = aie::add(tanh_x_half, v_one);
    aie::vector<bfloat16, N> tanh_x_half_plus_one_div_2 = aie::mul(tanh_x_half_plus_one, v_half).template to_vector<bfloat16>();
    aie::vector<bfloat16, N> res = aie::mul(x, tanh_x_half_plus_one_div_2).template to_vector<bfloat16>();
    return res;
}

template <int m>
static inline __attribute__((always_inline)) void copy_y(bf16* y, const float* y_acc) {
    for (int i = 0; i < m / 16; ++i) {
        aie::vector<float, 16> y_vec = aie::load_v<16>(y_acc + i * 16);
        aie::accum<accfloat, 16> acc;
        acc.from_vector(y_vec);
        aie::store_v(y + i * 16, acc.template to_vector<bf16>());
    }
}

static inline __attribute__((always_inline)) void _Q80_4groups_x_bf16(
    float* c,
    const bf16* x,
    const bf16* scales,
    const int8_t* qs
) {
    constexpr int num_groups = 4;
    const int8_t* it_q = qs;
    const bf16* it_scale = scales;
    const bf16* it_x = x;

    aie::accum<accfloat, PARALLEL_ROWS> c_accum;
    c_accum.from_vector(aie::load_v<PARALLEL_ROWS>(c));

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(num_groups, num_groups)
    for (int group = 0; group < num_groups; ++group) {
        aie::vector<bf16, PARALLEL_ROWS> a_scales = aie::load_v<PARALLEL_ROWS>(it_scale);
        aie::vector<bf16, GGML_GROUP_SIZE> vec_col = aie::load_v<GGML_GROUP_SIZE>(it_x);
        aie::accum<accfloat, PARALLEL_ROWS> temp_acc;
        temp_acc.from_vector(aie::broadcast<bf16, PARALLEL_ROWS>(bf16(0.0f)));

        static constexpr int T_UNROLL = 4;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(GGML_GROUP_SIZE, GGML_GROUP_SIZE)
        AIE_LOOP_UNROLL(T_UNROLL)
        for (int t = 0; t < GGML_GROUP_SIZE; ++t) {
            aie::vector<int8, PARALLEL_ROWS> a_cc_0 = aie::load_v<PARALLEL_ROWS>(it_q);
            it_q += PARALLEL_ROWS;
            aie::vector<float, PARALLEL_ROWS> a_col_float = aie::to_float(a_cc_0, 0);
            aie::accum<accfloat, PARALLEL_ROWS> a_col_accum;
            a_col_accum.from_vector(a_col_float);
            aie::vector<bfloat16, PARALLEL_ROWS> a_col_bf16 = a_col_accum.template to_vector<bfloat16>();
            temp_acc = aie::mac(temp_acc, a_col_bf16, vec_col.get(t));
        }

        c_accum = bf16_limb::mac_f32_bf16_low(
            c_accum, temp_acc.template to_vector<float>(), a_scales);
        it_x += GGML_GROUP_SIZE;
        it_scale += PARALLEL_ROWS;
    }

    aie::vector<float, PARALLEL_ROWS> c_accum_f32 = c_accum.template to_vector<float>();
    aie::store_v(c, c_accum_f32);
}

extern "C" {
void qmm(
    bf16* y_ping, bf16* y_pong,
    q4k_block_t* w_ping, q4k_block_t* w_pong,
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
    alignas(aie::vector_decl_align) float gate_acc[QXNX_ROW_BLOCK_SIZE];

    _lock_acquire(x_cons_lock);

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(x);
    const int k_blocks = static_cast<int>(hdr[0]);
    const int rounds = static_cast<int>(hdr[1]);
    const int mode = static_cast<int>(hdr[2]);
    bf16* x_data = x + HEADER_BF16;

    if (mode == 0 || mode == 1) {
        constexpr int MAX_GROUPS = MAX_K_DIM / GGML_GROUP_SIZE;
        alignas(aie::vector_decl_align) bf16 b_col_reduce_add[REDUCE_LIMBS * MAX_GROUPS];
        const int num_groups = k_blocks * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE);

        for (int l = 0; l < num_groups; ++l) {
            aie::accum<accfloat, GGML_GROUP_SIZE> x_acc;
            x_acc.from_vector(aie::load_v<GGML_GROUP_SIZE>(x_data + GGML_GROUP_SIZE * l));
            const float sum = aie::reduce_add(x_acc.template to_vector<float>());
            const bf16 l0 = bf16(sum);
            b_col_reduce_add[REDUCE_LIMBS * l] = l0;
#if defined(__chess__)
            b_col_reduce_add[REDUCE_LIMBS * l + 1] = bf16(sum - float(l0));
#else
            b_col_reduce_add[REDUCE_LIMBS * l + 1] = bf16(AIE_FSUB(sum, float(l0)));
#endif
        }

        if (mode == 0) {
            for (int r = 0; r < rounds; ++r) {
                q4k_accum_t c_accum_s, c_accum_m, c_accum_b;
                _Q4K_zero(c_accum_s, c_accum_m, c_accum_b);

                for (int k = 0; k < k_blocks; ++k) {
                    bf16* x_using = x_data + k * QXNX_COL_BLOCK_SIZE;
                    _lock_acquire(w_cons_lock);
                    is_w_ping = !is_w_ping;
                    q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;
                    _Q4K_x_bf16(
                        c_accum_s, c_accum_m, c_accum_b, x_using, w_using,
                        b_col_reduce_add + REDUCE_LIMBS * k * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE));
                    _lock_release(w_prod_lock);
                }

                _Q4K_finalize(y_acc, c_accum_s, c_accum_m, c_accum_b);
                _lock_acquire(y_prod_lock);
                is_y_ping = !is_y_ping;
                bf16* y_using = is_y_ping ? y_ping : y_pong;
                copy_y<QXNX_ROW_BLOCK_SIZE>(y_using, y_acc);
                _lock_release(y_cons_lock);
            }
        } else {
            // mode == 1: Fused SwiGLU. Host sends all gate K-blocks then all up K-blocks per round.
            for (int r = 0; r < rounds; ++r) {
                q4k_accum_t gs, gm, gb;
                _Q4K_zero(gs, gm, gb);
                for (int k = 0; k < k_blocks; ++k) {
                    bf16* x_using = x_data + k * QXNX_COL_BLOCK_SIZE;
                    _lock_acquire(w_cons_lock);
                    is_w_ping = !is_w_ping;
                    q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;
                    _Q4K_x_bf16(
                        gs, gm, gb, x_using, w_using,
                        b_col_reduce_add + REDUCE_LIMBS * k * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE));
                    _lock_release(w_prod_lock);
                }
                _Q4K_finalize(gate_acc, gs, gm, gb);

                q4k_accum_t us, um, ub;
                _Q4K_zero(us, um, ub);
                for (int k = 0; k < k_blocks; ++k) {
                    bf16* x_using = x_data + k * QXNX_COL_BLOCK_SIZE;
                    _lock_acquire(w_cons_lock);
                    is_w_ping = !is_w_ping;
                    q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;
                    _Q4K_x_bf16(
                        us, um, ub, x_using, w_using,
                        b_col_reduce_add + REDUCE_LIMBS * k * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE));
                    _lock_release(w_prod_lock);
                }
                _Q4K_finalize(y_acc, us, um, ub);

                _lock_acquire(y_prod_lock);
                is_y_ping = !is_y_ping;
                bf16* y_using = is_y_ping ? y_ping : y_pong;
                for (int i = 0; i < QXNX_ROW_BLOCK_SIZE; i += 16) {
                    aie::accum<accfloat, 16> ag, au;
                    ag.from_vector(aie::load_v<16>(gate_acc + i));
                    au.from_vector(aie::load_v<16>(y_acc + i));
                    aie::vector<bf16, 16> vg = ag.template to_vector<bf16>();
                    aie::vector<bf16, 16> vu = au.template to_vector<bf16>();
                    aie::vector<bf16, 16> sg = getSiluBf16_nonLUT<16>(vg);
                    aie::accum<accfloat, 16> prod = aie::mul(vu, sg);
                    aie::store_v(y_using + i, prod.template to_vector<bf16>());
                }
                _lock_release(y_cons_lock);
            }
        }
    } else {
        // mode == 2: Q8_NPU packed into 2 x 4736 B slots per 32x256 block.
        alignas(aie::vector_decl_align) bf16 scales_hi[128];

        for (int r = 0; r < rounds; ++r) {
            zero_vectorized<float, QXNX_ROW_BLOCK_SIZE>(y_acc);

            for (int k = 0; k < k_blocks; ++k) {
                const bf16* x_blk = x_data + k * QXNX_COL_BLOCK_SIZE;

                _lock_acquire(w_cons_lock);
                is_w_ping = !is_w_ping;
                const uint8_t* sa = reinterpret_cast<const uint8_t*>(is_w_ping ? w_ping : w_pong);
                const bf16* sa_scales = reinterpret_cast<const bf16*>(sa);
                for (int s = 0; s < 4; ++s) {
                    aie::store_v(scales_hi + s * 32, aie::load_v<32>(sa_scales + 128 + s * 32));
                }
                _Q80_4groups_x_bf16(
                    y_acc, x_blk, sa_scales, reinterpret_cast<const int8_t*>(sa + 512));
                _lock_release(w_prod_lock);

                _lock_acquire(w_cons_lock);
                is_w_ping = !is_w_ping;
                const uint8_t* sb = reinterpret_cast<const uint8_t*>(is_w_ping ? w_ping : w_pong);
                _Q80_4groups_x_bf16(
                    y_acc, x_blk + 128, scales_hi, reinterpret_cast<const int8_t*>(sb));
                _lock_release(w_prod_lock);
            }

            _lock_acquire(y_prod_lock);
            is_y_ping = !is_y_ping;
            bf16* y_using = is_y_ping ? y_ping : y_pong;
            copy_y<QXNX_ROW_BLOCK_SIZE>(y_using, y_acc);
            _lock_release(y_cons_lock);
        }
    }

    _lock_release(x_prod_lock);
}
}
