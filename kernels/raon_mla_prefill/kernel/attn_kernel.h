// Copyright (C) Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H

#include <aie_api/aie.hpp>
#include <math.h>
#include "common.h"

inline void apply_softmax(
    bf16* __restrict pS,
    bf16* __restrict new_m_local) {
    for (int b = 0; b < n_kv_sub; b++) {
        for (int q = 0; q < lq; q++) {
            aie::vector<bf16, 16> s_vec = aie::load_v<16>(pS);
            aie::vector<bf16, 16> diff = aie::sub(s_vec, *(new_m_local + q));
            aie::accum<accfloat, 16> scaled = aie::mul(diff, exp_scale);
            aie::vector<bf16, 16> prob = aie::exp2<bf16>(scaled.template to_vector<float>());
            aie::store_v(pS, prob);
            pS += 16;
        }
    }
}

#if defined(__chess__)
alignas(aie::vector_decl_align) int idx_array[16] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
#endif

inline void apply_causal_mask_and_get_max(
    bf16* __restrict pS,
    bf16* __restrict m,
    int pointer_block_inner_q,
    int pointer_block_inner_k_current) {
#ifndef __chess__
    alignas(aie::vector_decl_align) int idx_buf[16];
    for (int z = 0; z < 16; z++) {
        idx_buf[z] = 15 - z;
    }
    aie::vector<int, 16> idx_vec = aie::load_v<16>(idx_buf);
#else
    aie::vector<int, 16> idx_vec = aie::load_v<16>(idx_array);
#endif
    aie::vector<int, lk> r_vec = aie::broadcast<int, lk>(pointer_block_inner_q);
    r_vec = aie::add(r_vec, idx_vec);

    for (int i = 0; i < lq; i++) {
        int current_idx = pointer_block_inner_k_current + 15 - i;
        aie::mask<lk> mask_r = aie::le(current_idx, r_vec);
        aie::vector<bf16, lk> in_vec = aie::load_v<lk>(pS);
        aie::vector<bf16, lk> s_vec = aie::select(bf16(-1.0e10f), in_vec, mask_r);

        aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m);
        aie::vector<bf16, lk> m_vec_new = aie::max(m_vec, s_vec);
        aie::store_v(pS, s_vec);
        aie::store_v(m, m_vec_new);
        pS += lk;
        m += lk;
    }
}

inline void calculate_c(float* c, bf16* prev_m_local, bf16* new_m_local) {
    for (int i = 0; i < lq; i++) {
        const bf16 pm = *(prev_m_local + i);
        const bf16 nm = *(new_m_local + i);
        if (pm == nm) {
            *(c + i) = 1.0f;
            continue;
        }
        bf16 inner_correct = aie::sub(pm, nm);
        inner_correct = aie::mul(inner_correct, exp_scale);
        aie::vector<bf16, lk> correct_vec = aie::broadcast<bf16, lk>(inner_correct);
        aie::accum<accfloat, lk> correct_acc;
        correct_acc.from_vector(correct_vec);
        correct_vec = aie::exp2<bf16>(correct_acc.template to_vector<float>());
        *(c + i) = (float)correct_vec.get(0);
    }
}

inline void reorder_s(bf16* __restrict pS) {
    for (int b = 0; b < n_kv_sub; b++) {
        bf16* pS1 = pS + b * 256;
        aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
        aie::vector<bf16, 32> S00 = aie::filter_even(S0, 8);
        aie::vector<bf16, 32> S01 = aie::filter_odd(S0, 8);
        aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
        aie::vector<bf16, 32> S10 = aie::filter_even(S1, 8);
        aie::vector<bf16, 32> S11 = aie::filter_odd(S1, 8);
        aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
        aie::vector<bf16, 32> S20 = aie::filter_even(S2, 8);
        aie::vector<bf16, 32> S21 = aie::filter_odd(S2, 8);
        aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);
        aie::vector<bf16, 32> S30 = aie::filter_even(S3, 8);
        aie::vector<bf16, 32> S31 = aie::filter_odd(S3, 8);

        S0 = aie::concat(S00, S10);
        S1 = aie::concat(S01, S11);
        S2 = aie::concat(S20, S30);
        S3 = aie::concat(S21, S31);

        aie::store_v(pS1, S0);
        aie::store_v(pS1 + 64, S1);
        aie::store_v(pS1 + 128, S2);
        aie::store_v(pS1 + 192, S3);
    }
}

inline void calculate_l(float* l, float* __restrict c, bf16* __restrict pS) {
    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accauto>;

    aie::vector<bf16, 64> Ones = aie::broadcast<bf16, 64>(1.0f);
    aie::vector<bf16, MMUL::size_C> acc_C0 = aie::zeros<bf16, MMUL::size_C>();
    aie::vector<bf16, MMUL::size_C> acc_C1 = aie::zeros<bf16, MMUL::size_C>();
    MMUL C0(acc_C0);
    MMUL C1(acc_C1);

    for (int b = 0; b < n_kv_sub; b++) {
        bf16* pS1 = pS + b * 256;
        aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
        aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
        aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
        aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);

        C0.mac(S0, Ones);
        C1.mac(S2, Ones);
        C0.mac(S1, Ones);
        C1.mac(S3, Ones);
    }

    auto sum0 = aie::filter_even(C0.template to_vector<float>(), 4);
    auto sum00 = aie::filter_even(sum0, 2);
    auto sum01 = aie::filter_even(sum00, 1);
    auto sum1 = aie::filter_even(C1.template to_vector<float>(), 4);
    auto sum10 = aie::filter_even(sum1, 2);
    auto sum11 = aie::filter_even(sum10, 1);
    auto sum2 = aie::concat(sum01, sum11);
    aie::accum<accfloat, 16> sum;
    sum.from_vector(sum2);

    aie::vector<float, 16> c_float32 = aie::load_v<16>(c);
    aie::vector<float, 16> l_float32 = aie::load_v<16>(l);

    aie::accum<accfloat, 16> l_out = mac_elem_16_accuracy_safe(l_float32, c_float32, sum, 0, 0, 0);
    aie::store_v(l, l_out.template to_vector<float>());
}

inline void calculate_y(float* y, float* c) {
    for (int i = 0; i < lq / 8; i++)
    chess_prepare_for_pipelining chess_loop_range(2, ) {
        aie::vector<float, 8> c0 = aie::broadcast<float, 8>(c[i * 8]);
        aie::vector<float, 8> c1 = aie::broadcast<float, 8>(c[i * 8 + 1]);
        aie::vector<float, 8> c2 = aie::broadcast<float, 8>(c[i * 8 + 2]);
        aie::vector<float, 8> c3 = aie::broadcast<float, 8>(c[i * 8 + 3]);
        aie::vector<float, 8> c4 = aie::broadcast<float, 8>(c[i * 8 + 4]);
        aie::vector<float, 8> c5 = aie::broadcast<float, 8>(c[i * 8 + 5]);
        aie::vector<float, 8> c6 = aie::broadcast<float, 8>(c[i * 8 + 6]);
        aie::vector<float, 8> c7 = aie::broadcast<float, 8>(c[i * 8 + 7]);
        aie::vector<float, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

        float* pY = y + i * 8 * d_v;
        for (unsigned j = 0; j < d_v / 8; j += 1) {
            aie::vector<float, 64> Y = aie::load_v<64>(pY);
            aie::accum<accfloat, 64> ACC_Y = aie::mul(CORRECT, Y);
            aie::store_v(pY, ACC_Y.template to_vector<float>());
            pY += 64;
        }
    }
}

inline aie::block_vector<bfp16ebs8, 64> to_bfp16_tile(aie::vector<bf16, 64> v) {
    aie::accum<accfloat, 64> acc;
    acc.from_vector(v);
    return acc.template to_vector<bfp16ebs8>();
}

template <typename T_in, typename T_out, unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
void _attn_fv(T_out* __restrict pY, T_in* __restrict pS, T_in* __restrict pV) {
#if !defined(__chess__)
    using MMULB = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8, accauto>;
    const aie::block_vector<bfp16ebs8, 64> Sb0 = to_bfp16_tile(aie::load_v<64>(pS));
    const aie::block_vector<bfp16ebs8, 64> Sb1 = to_bfp16_tile(aie::load_v<64>(pS + 64));
    const aie::block_vector<bfp16ebs8, 64> Sb2 = to_bfp16_tile(aie::load_v<64>(pS + 128));
    const aie::block_vector<bfp16ebs8, 64> Sb3 = to_bfp16_tile(aie::load_v<64>(pS + 192));

    T_out* __restrict pYb1 = pY;
    T_out* __restrict pYb2 = pY + colB * MMULB::size_C;

    for (unsigned j = 0; j < colB; j += 2) {
        T_in* __restrict pV1 = pV + j * MMULB::size_B * colA;
        T_in* __restrict pV2 = pV + (j + 1) * MMULB::size_B * colA;

        const auto V0a = to_bfp16_tile(aie::transpose(aie::load_v<64>(pV1), 8, 8));
        const auto V0b = to_bfp16_tile(aie::transpose(aie::load_v<64>(pV1 + MMULB::size_B), 8, 8));
        const auto V1a = to_bfp16_tile(aie::transpose(aie::load_v<64>(pV2), 8, 8));
        const auto V1b = to_bfp16_tile(aie::transpose(aie::load_v<64>(pV2 + MMULB::size_B), 8, 8));

        MMULB Y00(aie::load_v<MMULB::size_C>(pYb1));
        MMULB Y01(aie::load_v<MMULB::size_C>(pYb1 + MMULB::size_C));
        MMULB Y10(aie::load_v<MMULB::size_C>(pYb2));
        MMULB Y11(aie::load_v<MMULB::size_C>(pYb2 + MMULB::size_C));

        Y00.mac(Sb0, aie::op_transpose(V0a));
        Y01.mac(Sb0, aie::op_transpose(V1a));
        Y10.mac(Sb2, aie::op_transpose(V0a));
        Y11.mac(Sb2, aie::op_transpose(V1a));

        Y00.mac(Sb1, aie::op_transpose(V0b));
        Y01.mac(Sb1, aie::op_transpose(V1b));
        Y10.mac(Sb3, aie::op_transpose(V0b));
        Y11.mac(Sb3, aie::op_transpose(V1b));

        aie::store_v(pYb1, Y00.template to_vector<T_out>());
        pYb1 += MMULB::size_C;
        aie::store_v(pYb1, Y01.template to_vector<T_out>());
        pYb1 += MMULB::size_C;
        aie::store_v(pYb2, Y10.template to_vector<T_out>());
        pYb2 += MMULB::size_C;
        aie::store_v(pYb2, Y11.template to_vector<T_out>());
        pYb2 += MMULB::size_C;
    }
    return;
#endif
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    aie::vector<T_in, 64> S0 = aie::load_v<64>(pS);
    aie::vector<T_in, 64> S1 = aie::load_v<64>(pS + 64);
    aie::vector<T_in, 64> S2 = aie::load_v<64>(pS + 128);
    aie::vector<T_in, 64> S3 = aie::load_v<64>(pS + 192);

    T_out* __restrict pY1 = pY;
    T_out* __restrict pY2 = pY + colB * MMUL::size_C;

    for (unsigned j = 0; j < colB; j += 2) {
        T_in* __restrict pV1 = pV + j * MMUL::size_B * colA;
        T_in* __restrict pV2 = pV + (j + 1) * MMUL::size_B * colA;

        aie::vector<T_in, MMUL::size_B> V0 = aie::load_v<MMUL::size_B>(pV1);
        pV1 += MMUL::size_B;
        aie::vector<T_in, MMUL::size_B> V1 = aie::load_v<MMUL::size_B>(pV2);
        pV2 += MMUL::size_B;

        aie::vector<T_out, MMUL::size_C> acc_Y00 = aie::load_v<MMUL::size_C>(pY1);
        aie::vector<T_out, MMUL::size_C> acc_Y01 = aie::load_v<MMUL::size_C>(pY1 + MMUL::size_C);
        aie::vector<T_out, MMUL::size_C> acc_Y10 = aie::load_v<MMUL::size_C>(pY2);
        aie::vector<T_out, MMUL::size_C> acc_Y11 = aie::load_v<MMUL::size_C>(pY2 + MMUL::size_C);

        MMUL Y00(acc_Y00);
        MMUL Y01(acc_Y01);
        MMUL Y10(acc_Y10);
        MMUL Y11(acc_Y11);

        Y00.mac(S0, V0);
        Y01.mac(S0, V1);
        Y10.mac(S2, V0);
        Y11.mac(S2, V1);

        V0 = aie::load_v<MMUL::size_B>(pV1);
        pV1 += MMUL::size_B;
        V1 = aie::load_v<MMUL::size_B>(pV2);
        pV2 += MMUL::size_B;

        Y00.mac(S1, V0);
        Y01.mac(S1, V1);
        Y10.mac(S3, V0);
        Y11.mac(S3, V1);

        aie::store_v(pY1, Y00.template to_vector<T_out>());
        pY1 += MMUL::size_C;
        aie::store_v(pY1, Y01.template to_vector<T_out>());
        pY1 += MMUL::size_C;
        aie::store_v(pY2, Y10.template to_vector<T_out>());
        pY2 += MMUL::size_C;
        aie::store_v(pY2, Y11.template to_vector<T_out>());
        pY2 += MMUL::size_C;
    }
}

template <typename T_in, typename T_out, unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
void _attn_qk(T_out* __restrict pS, T_in* __restrict pQ, T_in* __restrict pK) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    for (unsigned z = 0; z < rowA; z += 2) {
        T_out* __restrict pS1 = pS + (z * colB + 0) * MMUL::size_C;
        T_out* __restrict pS2 = pS + ((z + 1) * colB + 0) * MMUL::size_C;

        for (unsigned j = 0; j < colB; j += 2) {
            const T_in* __restrict pQ1 = pQ + (z * colA + 0) * MMUL::size_A;
            const T_in* __restrict pQ2 = pQ + ((z + 1) * colA + 0) * MMUL::size_A;
            const T_in* __restrict pK1 = pK + (0 * colB + j) * MMUL::size_B;
            const T_in* __restrict pK2 = pK + (0 * colB + (j + 1)) * MMUL::size_B;

#if defined(__chess__)
            aie::vector<T_in, MMUL::size_A> Q0 = aie::load_v<MMUL::size_A>(pQ1);
            pQ1 += MMUL::size_A;
            aie::vector<T_in, MMUL::size_A> Q1 = aie::load_v<MMUL::size_A>(pQ2);
            pQ2 += MMUL::size_A;
            aie::vector<T_in, MMUL::size_B> K0 = aie::transpose(aie::load_v<MMUL::size_B>(pK1), 8, 8);
            pK1 += MMUL::size_B * colB;
            aie::vector<T_in, MMUL::size_B> K1 = aie::transpose(aie::load_v<MMUL::size_B>(pK2), 8, 8);
            pK2 += MMUL::size_B * colB;

            aie::vector<T_out, MMUL::size_C> zc = aie::zeros<T_out, MMUL::size_C>();
            MMUL C00(zc); MMUL C01(zc); MMUL C10(zc); MMUL C11(zc);
            C00.mac(Q0, K0);
            C01.mac(Q0, K1);
            C10.mac(Q1, K0);
            C11.mac(Q1, K1);

            for (unsigned i = 1; i < colA; ++i) {
                Q0 = aie::load_v<MMUL::size_A>(pQ1);
                pQ1 += MMUL::size_A;
                Q1 = aie::load_v<MMUL::size_A>(pQ2);
                pQ2 += MMUL::size_A;
                K0 = aie::transpose(aie::load_v<MMUL::size_B>(pK1), 8, 8);
                pK1 += MMUL::size_B * colB;
                K1 = aie::transpose(aie::load_v<MMUL::size_B>(pK2), 8, 8);
                pK2 += MMUL::size_B * colB;

                C00.mac(Q0, K0);
                C01.mac(Q0, K1);
                C10.mac(Q1, K0);
                C11.mac(Q1, K1);
            }
#else
            using MMULB = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8, accauto>;
            aie::vector<T_out, MMULB::size_C> zc = aie::zeros<T_out, MMULB::size_C>();
            MMULB C00(zc); MMULB C01(zc); MMULB C10(zc); MMULB C11(zc);
            for (unsigned i = 0; i < colA; ++i) {
                const auto A0 = to_bfp16_tile(aie::load_v<64>(pQ1 + i * MMULB::size_A));
                const auto A1 = to_bfp16_tile(aie::load_v<64>(pQ2 + i * MMULB::size_A));
                const auto B0 = to_bfp16_tile(aie::load_v<64>(pK1 + i * MMULB::size_B * colB));
                const auto B1 = to_bfp16_tile(aie::load_v<64>(pK2 + i * MMULB::size_B * colB));
                C00.mac(A0, aie::op_transpose(B0));
                C01.mac(A0, aie::op_transpose(B1));
                C10.mac(A1, aie::op_transpose(B0));
                C11.mac(A1, aie::op_transpose(B1));
            }
            // Host pre-scales Q by softmax_scale (1/sqrt(192)), so store Q*K^T directly.
            auto mout0 = aie::interleave_zip(C00.template to_vector<T_out>(), C01.template to_vector<T_out>(), 8);
            auto mout1 = aie::interleave_zip(C10.template to_vector<T_out>(), C11.template to_vector<T_out>(), 8);
#endif
#if defined(__chess__)
            // Host pre-scales Q by softmax_scale (1/sqrt(192)), so store Q*K^T directly.
            auto mout0 = aie::interleave_zip(C00.template to_vector<T_out>(), C01.template to_vector<T_out>(), 8);
            auto mout1 = aie::interleave_zip(C10.template to_vector<T_out>(), C11.template to_vector<T_out>(), 8);
#endif

            aie::store_v(pS1, mout0.first);
            pS1 += MMUL::size_C;
            aie::store_v(pS1, mout0.second);
            pS1 += MMUL::size_C;
            aie::store_v(pS2, mout1.first);
            pS2 += MMUL::size_C;
            aie::store_v(pS2, mout1.second);
            pS2 += MMUL::size_C;
        }
    }
}

inline void scale_div_aie(bf16* o, bf16* l, float* y) {
    constexpr int vec_factor = 64;

    aie::vector<bf16, 8> L0 = aie::broadcast<bf16, 8>(l[0]);
    aie::vector<bf16, 8> L1 = aie::broadcast<bf16, 8>(l[1]);
    aie::vector<bf16, 8> L2 = aie::broadcast<bf16, 8>(l[2]);
    aie::vector<bf16, 8> L3 = aie::broadcast<bf16, 8>(l[3]);
    aie::vector<bf16, 8> L4 = aie::broadcast<bf16, 8>(l[4]);
    aie::vector<bf16, 8> L5 = aie::broadcast<bf16, 8>(l[5]);
    aie::vector<bf16, 8> L6 = aie::broadcast<bf16, 8>(l[6]);
    aie::vector<bf16, 8> L7 = aie::broadcast<bf16, 8>(l[7]);

    auto LL00 = aie::concat(L0, L1, L2, L3, L4, L5, L6, L7);

    aie::vector<float, vec_factor> Y00 = aie::load_v<vec_factor>(y);
    aie::accum<accfloat, vec_factor> Y00_acc;
    Y00_acc.from_vector(Y00);
    aie::accum<accfloat, vec_factor> AL00 = aie::mul(Y00_acc.template to_vector<bf16>(), LL00);
    aie::store_v(o, AL00.template to_vector<bf16>());
}

#endif
