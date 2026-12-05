# Copyright (C) Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import numpy as np
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.extras import types as T
from aie.extras.context import mlir_mod_ctx

from attn_tile import attn_cttile, attn_memtile_even, attn_memtile_odd
from utils import connect_dma, generate_tile_map, mlir_context


def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d_qk = 192
    d_v = 128
    d_v_out = d_v + 8  # 128 output channels + 8 bf16 slots (FP32 m_w, l_w) per row
    lq = 16
    lk = 16
    lk_mt = 64
    lq_mt = 64
    lq_ct = 32

    bf16_dtype = np.dtype[bfloat16]
    f32_dtype = np.dtype[np.float32]
    i32_dtype = np.dtype[np.int32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            q_ty = mctx.data_ty("q_ty", (lq_ct, d_qk), bf16_dtype)
            in_ty = mctx.data_ty("in_ty", (lk, d_qk), bf16_dtype)
            q_mem_ty = mctx.data_ty("q_mem_ty", (lq_mt * 2, d_qk), bf16_dtype)
            k_mem_ty = mctx.data_ty("k_mem_ty", (lk_mt, d_qk), bf16_dtype)
            v_mem_ty = mctx.data_ty("v_mem_ty", (lk_mt, d_v), bf16_dtype)

            o_ty = mctx.data_ty("o_ty", (64,), bf16_dtype)
            o_mem_ty = mctx.data_ty("o_mem_ty", (lq * 4, d_v_out), bf16_dtype)
            s_ty = mctx.data_ty("s_ty", (lq, lk_mt), bf16_dtype)
            m_ty = mctx.data_ty("m_ty", (lq, lk), bf16_dtype)
            y_ty = mctx.data_ty("y_ty", (lq, d_v), f32_dtype)
            rtp_ty = mctx.data_ty("rtp_ty", (8,), i32_dtype)

            mctx.parameter("lq", lq)
            mctx.parameter("lk", lk)
            mctx.parameter("lk_mt", lk_mt)
            mctx.parameter("lq_mt", lq_mt)
            mctx.parameter("lq_ct", lq_ct)
            mctx.parameter("d_qk", d_qk)
            mctx.parameter("d_v", d_v)
            mctx.parameter("d_v_out", d_v_out)

            mctx.func(
                "attn",
                [o_ty, o_ty, q_ty, in_ty, in_ty, s_ty, m_ty, y_ty, rtp_ty, T.i32(), T.i32()],
            )

            attn_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]

            for i in range(total_rows):
                for j in range(total_cols):
                    mctx.buffer(
                        f"rtp_core_{attn_core[i][j].row}_{attn_core[i][j].col}",
                        attn_core[i][j],
                        rtp_ty,
                        use_write_rtp=True,
                    )

            for j in range(total_cols):
                for i in range(total_rows):
                    attn_cttile(attn_core[i][j], mctx)

            for j in range(total_cols):
                if (j & 0x1) == 0:
                    attn_memtile_even(MT[j], mctx)
                else:
                    attn_memtile_odd(MT[j], mctx)

            # 4 independent CUs, each covering 1 full MHA head across 2 columns (2*cu, 2*cu+1).
            for cu in range(4):
                even_col = 2 * cu
                odd_col = 2 * cu + 1

                # Q_in: IT[even_col] -> MT[even_col] -> 4 row pairs
                connect_dma(IT[even_col], MT[even_col], 0, 0)
                connect_dma(IT[even_col], MT[even_col], 1, 1)
                for i in range(total_rows):
                    connect_dma(MT[even_col], attn_core[i][even_col], i, 0)
                    connect_dma(MT[even_col], attn_core[i][odd_col], i, 0)

                # K_in (ch0) & V_in (ch1): IT[odd_col] -> MT[odd_col] -> broadcast to all 8 CTs of this CU
                connect_dma(IT[odd_col], MT[odd_col], 0, 0)
                connect_dma(IT[odd_col], MT[odd_col], 1, 1)
                for i in range(total_rows):
                    connect_dma(MT[odd_col], attn_core[i][even_col], 0, 1)
                    connect_dma(MT[odd_col], attn_core[i][odd_col], 0, 1)

                # O_out: CT rows 0..1 -> MT[even_col] -> IT[even_col], rows 2..3 -> MT[odd_col] -> IT[odd_col]
                connect_dma(attn_core[0][even_col], MT[even_col], 0, 2)
                connect_dma(attn_core[0][odd_col], MT[even_col], 0, 3)
                connect_dma(attn_core[1][even_col], MT[even_col], 0, 4)
                connect_dma(attn_core[1][odd_col], MT[even_col], 0, 5)

                connect_dma(attn_core[2][even_col], MT[odd_col], 0, 2)
                connect_dma(attn_core[2][odd_col], MT[odd_col], 0, 3)
                connect_dma(attn_core[3][even_col], MT[odd_col], 0, 4)
                connect_dma(attn_core[3][odd_col], MT[odd_col], 0, 5)

            for j in range(total_cols):
                connect_dma(MT[j], IT[j], 5, 0)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch()
