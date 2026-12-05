# Copyright (C) Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from typing import Any, List, Tuple
import numpy as np
from aie.dialects import aie


class tile_with_location:
    def __init__(self, tile_obj: Any, row: int, col: int):
        self.tile = tile_obj
        self.row = row
        self.col = col


class mlir_context:
    def __init__(self):
        self.data_tys = {}
        self.funcs = {}
        self.buffers = {}
        self.parameters = {}

    def data_ty(self, name: str, shape: Tuple[int, ...], dtype: Any):
        d_ty = np.ndarray[shape, dtype]
        self.data_tys[name] = d_ty
        if not hasattr(self, name):
            setattr(self, name, d_ty)
        else:
            raise ValueError(f"Data type {name} already exists")
        return d_ty

    def buffer(self, name: str, tile: tile_with_location, dtype: Any, use_write_rtp: bool = False):
        new_buffer = aie.buffer(tile.tile, dtype, name=name, use_write_rtp=use_write_rtp)
        self.buffers[name] = new_buffer
        if not hasattr(self, name):
            setattr(self, name, new_buffer)
        else:
            raise ValueError(f"Buffer {name} already exists")
        return new_buffer

    def func(self, name: str, inputs: List[Any]):
        this_func = aie.external_func(name, inputs)
        self.funcs[name] = this_func
        if not hasattr(self, name):
            setattr(self, name, this_func)
        else:
            raise ValueError(f"Function {name} already exists")
        return this_func

    def parameter(self, name: str, value: Any):
        self.parameters[name] = value
        if not hasattr(self, name):
            setattr(self, name, value)
        else:
            raise ValueError(f"Parameter {name} already exists")
        return value


def generate_tile_map(
    total_rows: int, total_cols: int
) -> Tuple[List[tile_with_location], List[tile_with_location], List[List[tile_with_location]]]:
    shim_tiles = []
    mem_tiles = []
    cores = []
    for col in range(total_cols):
        shim_tiles.append(tile_with_location(aie.tile(col, 0), 0, col))
        mem_tiles.append(tile_with_location(aie.tile(col, 1), 1, col))
    for row in range(total_rows - 2):
        row_cores = []
        for col in range(total_cols):
            row_cores.append(tile_with_location(aie.tile(col, row + 2), row + 2, col))
        cores.append(row_cores)
    return shim_tiles, mem_tiles, cores


def connect_dma(src: tile_with_location, dst: tile_with_location, src_ch: int, dst_ch: int):
    aie.flow(
        source=src.tile,
        source_bundle=aie.WireBundle.DMA,
        source_channel=src_ch,
        dest=dst.tile,
        dest_bundle=aie.WireBundle.DMA,
        dest_channel=dst_ch,
    )


def lock_acquire(lock: Any, value: int):
    aie.use_lock(lock, aie.LockAction.AcquireGreaterEqual, value=value)


def lock_release(lock: Any, value: int):
    aie.use_lock(lock, aie.LockAction.Release, value=value)
