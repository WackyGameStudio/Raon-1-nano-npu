// Copyright (C) Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef COMMON_H
#define COMMON_H

#include <aie_api/aie.hpp>
typedef bfloat16 bf16;

#if defined(__chess__)
#define AIE_PERSIST_ZERO
#define AIE_TRANSIENT static
#define AIE_LOCK_LOOP_CTR int
#else
#define AIE_PERSIST_ZERO __attribute__((section(".data")))
#define AIE_TRANSIENT
#define AIE_LOCK_LOOP_CTR volatile int
#define chess_prepare_for_pipelining
#define chess_loop_range(...)
#define chess_flatten_loop
#endif

inline void _lock_acquire(int lock_id) {
    acquire_greater_equal(lock_id + 48, 1);
}

inline void _lock_release(int lock_id) {
    release(lock_id + 48, 1);
}

template <typename T, int M>
void zero_vectorized(T* __restrict c) {
    constexpr int r = 16;
    static_assert((M) % r == 0);
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    const T* __restrict c_end = c + M;
    for (; c < c_end; c += r) {
        aie::store_v(c, zeros);
    }
}

constexpr int lq = 16;
constexpr int lk = 16;
constexpr int lk_mt = 64;
constexpr int n_kv_sub = lk_mt / lk;  // 4
constexpr int d_qk = 192;
constexpr int d_v = 128;

constexpr bf16 exp_scale = (bf16)1.4426950408889634f;

#endif
