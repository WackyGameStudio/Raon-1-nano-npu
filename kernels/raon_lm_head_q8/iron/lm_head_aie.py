# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Derived from FastFlowLM Qwen3_5/lm_head_npu_bin (Apache-2.0 WITH LLVM-exception),
# adapted for Raon-1-nano (MODEL_DIM=1536, Q8_NPU 8.5 bits/weight, pre-normalized x).

import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import generate_tile_map, mlir_context
from q4k_mm import lm_head_column, W_PKT_ID


def lm_head_top():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    Q4NX_ROW_BLOCK_SIZE = 32
    Q4NX_COL_BLOCK_SIZE = 256
    MODEL_DIM = 1536

    # One 32x256 Q8_NPU block = 8704 bytes = 4352 bf16 units.
    BITS_PER_WEIGHT = 8.5
    W_BLOCK_SIZE = int(Q4NX_COL_BLOCK_SIZE * Q4NX_ROW_BLOCK_SIZE * BITS_PER_WEIGHT // 8 // 2)

    w_dtype = np.dtype[bfloat16]
    x_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            mctx.data_ty('x_ty', (MODEL_DIM, 1), x_dtype)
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
    lm_head_top()
