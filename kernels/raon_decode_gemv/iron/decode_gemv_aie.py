# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Derived from FastFlowLM Qwen3_5/lm_head_npu_bin (Apache-2.0 WITH LLVM-exception),
# adapted for Raon-1-nano unified decode GEMV (Q4_K GEMV + fused SwiGLU + 2-slot Q8_NPU lm_head).

import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import generate_tile_map, mlir_context
from q4k_mm import lm_head_column, W_PKT_ID


def decode_gemv_top():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    Q4NX_ROW_BLOCK_SIZE = 32
    Q4NX_COL_BLOCK_SIZE = 256
    MAX_K_DIM = 6144
    HEADER_BF16 = 32
    X_BUF_SIZE = HEADER_BF16 + 2 * MAX_K_DIM  # 12320 bf16 units (24640 B, holds M=1 or M=2 x)

    # One 32x256 Q4_K block = 4736 bytes = 2368 bf16 units.
    W_BLOCK_SIZE = 4736 // 2

    w_dtype = np.dtype[bfloat16]
    x_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            mctx.data_ty('x_ty', (X_BUF_SIZE, 1), x_dtype)
            mctx.data_ty('w_ty', (W_BLOCK_SIZE, 1), w_dtype)
            mctx.data_ty('y_ty', (Q4NX_ROW_BLOCK_SIZE, 1), y_dtype)
            mctx.data_ty('w_mem_ty', (W_BLOCK_SIZE * 2, 1), w_dtype)
            mctx.data_ty('y_mem_ty', (Q4NX_ROW_BLOCK_SIZE * total_rows, 1), y_dtype)

            mctx.parameter('W_BLOCK_SIZE', W_BLOCK_SIZE)
            mctx.parameter('Q4NX_ROW_BLOCK_SIZE', Q4NX_ROW_BLOCK_SIZE)

            mctx.func("qmm", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty])

            for col in range(total_cols):
                col_cores = [CT[r][col] for r in range(total_rows)]
                if col == 0:
                    lm_head_column(col_cores, MT[col], IT[col], IT[0], mctx, w_pkt_id=W_PKT_ID)
                else:
                    lm_head_column(col_cores, MT[col], IT[col], IT[0], mctx)

        print(ctx.module)


if __name__ == '__main__':
    decode_gemv_top()
