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

__attribute__((noinline)) static void emit_y_block(
    bf16* y_ping, bf16* y_pong, bool& is_y_ping, const float* y_acc
) {
    _lock_acquire(y_prod_lock);
    is_y_ping = !is_y_ping;
    copy_y<QXNX_ROW_BLOCK_SIZE>(is_y_ping ? y_ping : y_pong, y_acc);
    _lock_release(y_cons_lock);
}

__attribute__((noinline)) static void emit_swiglu_block(
    bf16* y_ping, bf16* y_pong, bool& is_y_ping, const float* gate_acc, const float* up_acc
) {
    _lock_acquire(y_prod_lock);
    is_y_ping = !is_y_ping;
    bf16* y_using = is_y_ping ? y_ping : y_pong;
    for (int i = 0; i < QXNX_ROW_BLOCK_SIZE; i += 16) {
        aie::accum<accfloat, 16> ag, au;
        ag.from_vector(aie::load_v<16>(gate_acc + i));
        au.from_vector(aie::load_v<16>(up_acc + i));
        aie::vector<bf16, 16> vg = ag.template to_vector<bf16>();
        aie::vector<bf16, 16> vu = au.template to_vector<bf16>();
        aie::vector<bf16, 16> sg = getSiluBf16_nonLUT<16>(vg);
        aie::accum<accfloat, 16> prod = aie::mul(vu, sg);
        aie::store_v(y_using + i, prod.template to_vector<bf16>());
    }
    _lock_release(y_cons_lock);
}

__attribute__((noinline)) static void reduce_x_groups(
    int num_groups, bf16* x_data, bf16* b_col_reduce_add
) {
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
}

__attribute__((noinline)) static void run_q4k_row_block(
    float* out_acc, int k_blocks, bf16* x_data, bf16* b_col_reduce_add,
    bool& is_w_ping, q4k_block_t* w_ping, q4k_block_t* w_pong
) {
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
    _Q4K_finalize(out_acc, c_accum_s, c_accum_m, c_accum_b);
}

__attribute__((noinline)) static void run_q4k_row_block_m2(
    float* out_acc0, float* out_acc1, int k_blocks,
    bf16* x0, bf16* x1, bf16* b_col_reduce0, bf16* b_col_reduce1,
    bool& is_w_ping, q4k_block_t* w_ping, q4k_block_t* w_pong
) {
    q4k_accum_t c0_s, c0_m, c0_b;
    q4k_accum_t c1_s, c1_m, c1_b;
    _Q4K_zero(c0_s, c0_m, c0_b);
    _Q4K_zero(c1_s, c1_m, c1_b);
    for (int k = 0; k < k_blocks; ++k) {
        const int col_off = k * QXNX_COL_BLOCK_SIZE;
        const int red_off = REDUCE_LIMBS * k * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE);
        _lock_acquire(w_cons_lock);
        is_w_ping = !is_w_ping;
        q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;
        _Q4K_x_bf16_m2(
            c0_s, c0_m, c0_b, c1_s, c1_m, c1_b,
            x0 + col_off, x1 + col_off, w_using,
            b_col_reduce0 + red_off, b_col_reduce1 + red_off);
        _lock_release(w_prod_lock);
    }
    _Q4K_finalize(out_acc0, c0_s, c0_m, c0_b);
    _Q4K_finalize(out_acc1, c1_s, c1_m, c1_b);
}

static __attribute__((noinline)) void _Q80_4groups_x_bf16(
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

__attribute__((noinline)) static void run_q8_decode_mode(
    int k_blocks, int rounds, bf16* x_data,
    bf16* y_ping, bf16* y_pong, q4k_block_t* w_ping, q4k_block_t* w_pong,
    bool& is_y_ping, bool& is_w_ping
) {
    alignas(aie::vector_decl_align) float y_acc[QXNX_ROW_BLOCK_SIZE];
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

        emit_y_block(y_ping, y_pong, is_y_ping, y_acc);
    }
    aie::set_rounding(aie::rounding_mode::floor);
}

__attribute__((noinline)) static void run_mla_decode_mode(
    int k_blocks, uint32_t scale_bits, bf16* x_data,
    bf16* y_ping, bf16* y_pong, q4k_block_t* w_ping, q4k_block_t* w_pong,
    float* mla_o_acc, bool& is_y_ping, bool& is_w_ping
) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr int kMlaHeadsPerPass = 4;
    constexpr int kMlaKvLora = 512;
    constexpr int kMlaLatentWidth = 576;
    constexpr float kLog2E = 1.4426950408889634f;

    float softmax_scale = 0.0f;
    __builtin_memcpy(&softmax_scale, &scale_bits, sizeof(float));

    alignas(aie::vector_decl_align) float m_acc[kMlaHeadsPerPass];
    alignas(aie::vector_decl_align) float l_acc[kMlaHeadsPerPass];
    alignas(aie::vector_decl_align) float exp_in[32];
    alignas(aie::vector_decl_align) bf16 exp_out[32];
    alignas(aie::vector_decl_align) float m_new_arr[kMlaHeadsPerPass];

    for (int h = 0; h < kMlaHeadsPerPass; ++h) {
        m_acc[h] = -1.0e30f;
        l_acc[h] = 0.0f;
        zero_vectorized<float, kMlaKvLora>(mla_o_acc + h * kMlaKvLora);
    }
    zero_vectorized<float, 32>(exp_in);

    for (int k = 0; k < k_blocks; ++k) {
        _lock_acquire(w_cons_lock);
        is_w_ping = !is_w_ping;
        const bf16* kv_blk = reinterpret_cast<const bf16*>(is_w_ping ? w_ping : w_pong);
        const bf16* k0 = kv_blk + 0 * kMlaLatentWidth;
        const bf16* k1 = kv_blk + 1 * kMlaLatentWidth;
        const bf16* k2 = kv_blk + 2 * kMlaLatentWidth;
        const bf16* k3 = kv_blk + 3 * kMlaLatentWidth;

        for (int h = 0; h < kMlaHeadsPerPass; ++h) {
            const bf16* q_h = x_data + h * kMlaLatentWidth;
            aie::accum<accfloat, 32> acc0, acc1, acc2, acc3;
            acc0.from_vector(aie::zeros<float, 32>());
            acc1.from_vector(aie::zeros<float, 32>());
            acc2.from_vector(aie::zeros<float, 32>());
            acc3.from_vector(aie::zeros<float, 32>());
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(18, 18)
            for (int r = 0; r < kMlaLatentWidth; r += 32) {
                const aie::vector<bf16, 32> qv = aie::load_v<32>(q_h + r);
                acc0 = aie::mac(acc0, qv, aie::load_v<32>(k0 + r));
                acc1 = aie::mac(acc1, qv, aie::load_v<32>(k1 + r));
                acc2 = aie::mac(acc2, qv, aie::load_v<32>(k2 + r));
                acc3 = aie::mac(acc3, qv, aie::load_v<32>(k3 + r));
            }
            const float s0 = aie::reduce_add(acc0.template to_vector<float>()) * softmax_scale;
            const float s1 = aie::reduce_add(acc1.template to_vector<float>()) * softmax_scale;
            const float s2 = aie::reduce_add(acc2.template to_vector<float>()) * softmax_scale;
            const float s3 = aie::reduce_add(acc3.template to_vector<float>()) * softmax_scale;

            float m_tile = s0 > s1 ? s0 : s1;
            const float m23 = s2 > s3 ? s2 : s3;
            if (m23 > m_tile) m_tile = m23;
            const float m_new = (k == 0 || m_tile > m_acc[h]) ? m_tile : m_acc[h];
            m_new_arr[h] = m_new;
            exp_in[h] = (k == 0) ? 0.0f : ((m_acc[h] - m_new) * kLog2E);
            exp_in[4 + h * 4 + 0] = (s0 - m_new) * kLog2E;
            exp_in[4 + h * 4 + 1] = (s1 - m_new) * kLog2E;
            exp_in[4 + h * 4 + 2] = (s2 - m_new) * kLog2E;
            exp_in[4 + h * 4 + 3] = (s3 - m_new) * kLog2E;
        }

        for (int blk = 0; blk < 32; blk += 16) {
            const aie::vector<float, 16> ev = aie::load_v<16>(exp_in + blk);
            aie::store_v(exp_out + blk, aie::exp2<bf16>(ev));
        }

        for (int h = 0; h < kMlaHeadsPerPass; ++h) {
            const float m_new = m_new_arr[h];
            float alpha = 0.0f;
            if (k > 0) {
                alpha = (m_acc[h] == m_new) ? 1.0f : static_cast<float>(exp_out[h]);
            }

            const bf16 p0 = exp_out[4 + h * 4 + 0];
            const bf16 p1 = exp_out[4 + h * 4 + 1];
            const bf16 p2 = exp_out[4 + h * 4 + 2];
            const bf16 p3 = exp_out[4 + h * 4 + 3];
            const float sum_p = static_cast<float>(p0) + static_cast<float>(p1) +
                                static_cast<float>(p2) + static_cast<float>(p3);
            l_acc[h] = l_acc[h] * alpha + sum_p;
            m_acc[h] = m_new;

            float* o_ptr = mla_o_acc + h * kMlaKvLora;
            const aie::vector<bf16, 32> vp0 = aie::broadcast<bf16, 32>(p0);
            const aie::vector<bf16, 32> vp1 = aie::broadcast<bf16, 32>(p1);
            const aie::vector<bf16, 32> vp2 = aie::broadcast<bf16, 32>(p2);
            const aie::vector<bf16, 32> vp3 = aie::broadcast<bf16, 32>(p3);
            const aie::vector<float, 32> valpha = aie::broadcast<float, 32>(alpha);

            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(16, 16)
            for (int r = 0; r < kMlaKvLora; r += 32) {
                const aie::vector<float, 32> o_cur = aie::load_v<32>(o_ptr + r);
                aie::accum<accfloat, 32> acc = aie::mul(o_cur, valpha);
                acc = aie::mac(acc, vp0, aie::load_v<32>(k0 + r));
                acc = aie::mac(acc, vp1, aie::load_v<32>(k1 + r));
                acc = aie::mac(acc, vp2, aie::load_v<32>(k2 + r));
                acc = aie::mac(acc, vp3, aie::load_v<32>(k3 + r));
                aie::store_v(o_ptr + r, acc.template to_vector<float>());
            }
        }

        _lock_release(w_prod_lock);
    }

    for (int h = 0; h < kMlaHeadsPerPass; ++h) {
        const float inv_l = (l_acc[h] > 0.0f) ? (1.0f / l_acc[h]) : 0.0f;
        const aie::vector<float, 32> vinv = aie::broadcast<float, 32>(inv_l);
        float* o_ptr = mla_o_acc + h * kMlaKvLora;
        for (int r = 0; r < kMlaKvLora; r += 32) {
            aie::accum<accfloat, 32> norm_acc = aie::mul(aie::load_v<32>(o_ptr + r), vinv);
            aie::store_v(o_ptr + r, norm_acc.template to_vector<float>());
        }
        for (int c = 0; c < kMlaKvLora / QXNX_ROW_BLOCK_SIZE; ++c) {
            emit_y_block(y_ping, y_pong, is_y_ping, o_ptr + c * QXNX_ROW_BLOCK_SIZE);
        }
    }

    {
        _lock_acquire(y_prod_lock);
        is_y_ping = !is_y_ping;
        bf16* y_using = is_y_ping ? y_ping : y_pong;
        float* meta = reinterpret_cast<float*>(y_using);
        for (int h = 0; h < kMlaHeadsPerPass; ++h) {
            meta[h] = m_acc[h];
            meta[kMlaHeadsPerPass + h] = l_acc[h];
        }
        _lock_release(y_cons_lock);
    }
    aie::set_rounding(aie::rounding_mode::floor);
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
#if !defined(__chess__)
    __attribute__((section(".bss")))
#endif
    alignas(aie::vector_decl_align) static float mla_o_acc[4 * 512];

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
        reduce_x_groups(num_groups, x_data, b_col_reduce_add);

        for (int r = 0; r < rounds; ++r) {
            if (mode == 0) {
                run_q4k_row_block(y_acc, k_blocks, x_data, b_col_reduce_add, is_w_ping, w_ping, w_pong);
                emit_y_block(y_ping, y_pong, is_y_ping, y_acc);
            } else {
                run_q4k_row_block(gate_acc, k_blocks, x_data, b_col_reduce_add, is_w_ping, w_ping, w_pong);
                run_q4k_row_block(y_acc, k_blocks, x_data, b_col_reduce_add, is_w_ping, w_ping, w_pong);
                emit_swiglu_block(y_ping, y_pong, is_y_ping, gate_acc, y_acc);
            }
        }
    } else if (mode == 2) {
        run_q8_decode_mode(k_blocks, rounds, x_data, y_ping, y_pong, w_ping, w_pong, is_y_ping, is_w_ping);
    } else if (mode == 3) {
        run_mla_decode_mode(k_blocks, hdr[3], x_data, y_ping, y_pong, w_ping, w_pong, mla_o_acc, is_y_ping, is_w_ping);
    } else if (mode == 4 || mode == 5) {
        // mode == 4: Q4_K M=2 plain GEMV; mode == 5: Q4_K M=2 fused SwiGLU.
        constexpr int MAX_GROUPS = MAX_K_DIM / GGML_GROUP_SIZE;
        alignas(aie::vector_decl_align) bf16 b_col_reduce0[REDUCE_LIMBS * MAX_GROUPS];
        alignas(aie::vector_decl_align) bf16 b_col_reduce1[REDUCE_LIMBS * MAX_GROUPS];
        alignas(aie::vector_decl_align) float y_acc1[QXNX_ROW_BLOCK_SIZE];
        alignas(aie::vector_decl_align) float gate_acc1[QXNX_ROW_BLOCK_SIZE];

        const int k_elems = k_blocks * QXNX_COL_BLOCK_SIZE;
        bf16* x0 = x_data;
        bf16* x1 = x_data + k_elems;
        const int num_groups = k_blocks * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE);
        reduce_x_groups(num_groups, x0, b_col_reduce0);
        reduce_x_groups(num_groups, x1, b_col_reduce1);

        for (int r = 0; r < rounds; ++r) {
            if (mode == 4) {
                run_q4k_row_block_m2(
                    y_acc, y_acc1, k_blocks, x0, x1, b_col_reduce0, b_col_reduce1, is_w_ping, w_ping, w_pong);
                emit_y_block(y_ping, y_pong, is_y_ping, y_acc);
                emit_y_block(y_ping, y_pong, is_y_ping, y_acc1);
            } else {
                run_q4k_row_block_m2(
                    gate_acc, gate_acc1, k_blocks, x0, x1, b_col_reduce0, b_col_reduce1, is_w_ping, w_ping, w_pong);
                run_q4k_row_block_m2(
                    y_acc, y_acc1, k_blocks, x0, x1, b_col_reduce0, b_col_reduce1, is_w_ping, w_ping, w_pong);
                emit_swiglu_block(y_ping, y_pong, is_y_ping, gate_acc, y_acc);
                emit_swiglu_block(y_ping, y_pong, is_y_ping, gate_acc1, y_acc1);
            }
        }
    }

    _lock_release(x_prod_lock);
}
}
