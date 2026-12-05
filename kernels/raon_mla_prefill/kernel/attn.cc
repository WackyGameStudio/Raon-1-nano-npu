// Copyright (C) Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <aie_api/aie.hpp>
#include <math.h>
#include "common.h"
#include "attn_kernel.h"

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int in_prod_lock = 2;
constexpr int in_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;

extern "C" {
void attn(
    bf16* __restrict o_ping,
    bf16* __restrict o_pong,
    bf16* __restrict q,
    bf16* __restrict in_ping,
    bf16* __restrict in_pong,
    bf16* s,
    bf16* m,
    float* y,
    const volatile int* rtp_buffer,
    const int row,
    const int col) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    AIE_PERSIST_ZERO static bool is_in_ping = false;
    AIE_PERSIST_ZERO static bool is_o_ping = false;

    alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
    alignas(aie::vector_decl_align) bf16 new_m_local[lq];
    alignas(aie::vector_decl_align) float c[lq];
    alignas(aie::vector_decl_align) float l[lq];
    alignas(aie::vector_decl_align) bf16 l_bf16[lq];

    AIE_TRANSIENT const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-1.0e10f);
    AIE_TRANSIENT const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);

    AIE_LOCK_LOOP_CTR i = 0;
    int q_chunks = 0;
    do {
        aie::store_v(prev_m_local, neg_inf);
        aie::store_v(new_m_local, neg_inf);
        aie::store_v(c, one);
        zero_vectorized<float, lq>(l);
        zero_vectorized<float, lq * d_v>(y);

        _lock_acquire(q_cons_lock);
        const int l_begin = rtp_buffer[0];
        q_chunks = rtp_buffer[1];
        const int max_kv_blocks = rtp_buffer[2];
        const int kv_win_start = rtp_buffer[3];

        const int pointer_block_q = l_begin + i * 128;
        const int pointer_block_inner_q = pointer_block_q + col * 16 + row * 32;

        // Every round consumes up to k_end = pointer_block_q + 128 tokens within [kv_win_start, ...).
        int kv_blocks = (pointer_block_q + 128 - kv_win_start + (lk_mt - 1)) >> 6;
        if (kv_blocks < 0) {
            kv_blocks = 0;
        }
        if (kv_blocks > max_kv_blocks) {
            kv_blocks = max_kv_blocks;
        }

        for (int block_idx = 0; block_idx < kv_blocks; block_idx++) {
            for (int j = 0; j < lq; j++) {
                aie::vector<bf16, lk> m_vec = aie::broadcast<bf16, lk>(*(prev_m_local + j));
                aie::store_v(m + j * lk, m_vec);
            }
            for (int j = 0; j < n_kv_sub; j++) {
                const int block_location = block_idx * n_kv_sub + j;
                const int pointer_block_inner_k_current = kv_win_start + block_location * lk;
                _lock_acquire(in_cons_lock);
                is_in_ping = !is_in_ping;
                bf16* k = is_in_ping ? in_ping : in_pong;
                _attn_qk<bf16, bf16, lq / 8, d_qk / 8, lk / 8, 8, 8, 8>(
                    s + j * lq * lk, q + col * lq * d_qk, k);
                _lock_release(in_prod_lock);
                apply_causal_mask_and_get_max(
                    s + j * lq * lk, m, pointer_block_inner_q, pointer_block_inner_k_current);
            }
            for (int j = 0; j < lq; j++) {
                aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m + j * lk);
                *(new_m_local + j) = (bf16)aie::reduce_max(m_vec);
            }
            apply_softmax(s, new_m_local);
            if (block_idx > 0) {
                calculate_c(c, prev_m_local, new_m_local);
                calculate_y(y, c);
            } else {
                zero_vectorized<float, lq>(c);
            }
            reorder_s(s);
            calculate_l(l, c, s);
            for (int j = 0; j < n_kv_sub; j++) {
                _lock_acquire(in_cons_lock);
                is_in_ping = !is_in_ping;
                bf16* v = is_in_ping ? in_ping : in_pong;
                _attn_fv<bf16, float, lq / 8, lk / 8, d_v / 8, 8, 8, 8>(
                    y, s + j * lq * lk, v);
                _lock_release(in_prod_lock);
            }
            aie::vector<bf16, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
            aie::store_v(prev_m_local, prev_m_local_vec);
        }
        _lock_release(q_prod_lock);

        aie::vector<float, lq> l_vec = aie::inv(aie::load_v<lq>(l));
        aie::accum<accfloat, lq> l_acc;
        l_acc.from_vector(l_vec);
        aie::store_v(l_bf16, l_acc.template to_vector<bf16>());

        for (int o_row = 0; o_row < lq / 8; o_row++) {
            for (int o_col = 0; o_col < d_v / 8; o_col++) {
                _lock_acquire(o_prod_lock);
                is_o_ping = !is_o_ping;
                bf16* o = is_o_ping ? o_ping : o_pong;
                scale_div_aie(o, l_bf16 + o_row * 8, y + o_row * 8 * d_v + o_col * 64);
                _lock_release(o_cons_lock);
            }
            // 17th 8x8 block: FP32 (m_w, l_w) metadata for Split-KV online softmax merge.
            _lock_acquire(o_prod_lock);
            is_o_ping = !is_o_ping;
            bf16* o = is_o_ping ? o_ping : o_pong;
            for (int r = 0; r < 8; r++) {
                const int q_idx = o_row * 8 + r;
                float* o_f32 = reinterpret_cast<float*>(o + r * 8);
                o_f32[0] = (float)prev_m_local[q_idx];
                o_f32[1] = l[q_idx];
                o_f32[2] = 0.0f;
                o_f32[3] = 0.0f;
            }
            _lock_release(o_cons_lock);
        }
        i++;
    } while (i < q_chunks);
}
}
