# Copyright (C) Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from aie.dialects import aie
from aie.helpers.dialects.ext.scf import _for as range_

from utils import lock_acquire, lock_release, mlir_context, tile_with_location


def attn_cttile(tile: tile_with_location, mctx: mlir_context):
    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    attn = mctx.attn
    o_ty = mctx.o_ty
    q_ty = mctx.q_ty
    in_ty = mctx.in_ty
    s_ty = mctx.s_ty
    m_ty = mctx.m_ty
    y_ty = mctx.y_ty
    rtp_buffer = mctx.buffers[f"rtp_core_{ct_row}_{ct_col}"]

    lq = mctx.lq
    lk = mctx.lk
    d_qk = mctx.d_qk
    d_v = mctx.d_v
    n_kv_sub = mctx.lk_mt // lk

    q_buffer = aie.buffer(tile=ct, datatype=q_ty, name=f"q_{ct_row}_{ct_col}")
    in_buffer_0 = aie.buffer(tile=ct, datatype=in_ty, name=f"in_0_{ct_row}_{ct_col}")
    in_buffer_1 = aie.buffer(tile=ct, datatype=in_ty, name=f"in_1_{ct_row}_{ct_col}")
    o_buffer_0 = aie.buffer(tile=ct, datatype=o_ty, name=f"o_0_{ct_row}_{ct_col}")
    o_buffer_1 = aie.buffer(tile=ct, datatype=o_ty, name=f"o_1_{ct_row}_{ct_col}")
    s_buffer = aie.buffer(tile=ct, datatype=s_ty, name=f"s_{ct_row}_{ct_col}")
    m_buffer = aie.buffer(tile=ct, datatype=m_ty, name=f"m_{ct_row}_{ct_col}")
    y_buffer = aie.buffer(tile=ct, datatype=y_ty, name=f"y_{ct_row}_{ct_col}")

    q_prod_lock = aie.lock(ct, lock_id=0, init=1)
    q_cons_lock = aie.lock(ct, lock_id=1, init=0)
    in_prod_lock = aie.lock(ct, lock_id=2, init=2)
    in_cons_lock = aie.lock(ct, lock_id=3, init=0)
    o_prod_lock = aie.lock(ct, lock_id=4, init=2)
    o_cons_lock = aie.lock(ct, lock_id=5, init=0)

    @aie.core(ct, link_with="attn.o", stack_size=1024 * 3)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            attn(
                o_buffer_0,
                o_buffer_1,
                q_buffer,
                in_buffer_0,
                in_buffer_1,
                s_buffer,
                m_buffer,
                y_buffer,
                rtp_buffer,
                ct_row - 2,
                ct_col & 0x1,
            )

    @aie.mem(ct)
    def mem_body(block):
        # 11 BDs total: 1 (Q) + 8 (K0..K3, V0..V3) + 2 (O0, O1)
        aie.dma_start(
            channel_dir=aie.DMAChannelDir.S2MM,
            channel_index=0,
            dest=block[1],
            chain=block[2],
        )

        with block[1]:
            lock_acquire(q_prod_lock, 1)
            aie.dma_bd(q_buffer)
            lock_release(q_cons_lock, 1)
            aie.next_bd(block[1])

        with block[2]:
            aie.dma_start(
                channel_dir=aie.DMAChannelDir.S2MM,
                channel_index=1,
                dest=block[3],
                chain=block[11],
            )

        # K sub-blocks (4 x 16*192 bf16) -> V sub-blocks (4 x 16*128 bf16)
        k_len = lk * d_qk
        v_len = lk * d_v
        for idx in range(n_kv_sub):
            blk = block[3 + idx]
            buf = in_buffer_0 if (idx % 2 == 0) else in_buffer_1
            with blk:
                lock_acquire(in_prod_lock, 1)
                aie.dma_bd(buf, offset=0, len=k_len)
                lock_release(in_cons_lock, 1)
                aie.next_bd(block[4 + idx])

        for idx in range(n_kv_sub):
            blk = block[3 + n_kv_sub + idx]
            buf = in_buffer_0 if ((n_kv_sub + idx) % 2 == 0) else in_buffer_1
            nxt = block[3 + n_kv_sub + idx + 1] if (idx + 1 < n_kv_sub) else block[3]
            with blk:
                lock_acquire(in_prod_lock, 1)
                aie.dma_bd(buf, offset=0, len=v_len)
                lock_release(in_cons_lock, 1)
                aie.next_bd(nxt)

        with block[11]:
            aie.dma_start(
                channel_dir=aie.DMAChannelDir.MM2S,
                channel_index=0,
                dest=block[12],
                chain=block[14],
            )

        with block[12]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_0)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[13])

        with block[13]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_1)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[12])

        with block[14]:
            aie.EndOp()


def attn_memtile_even(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    q_mem_ty = mctx.q_mem_ty
    o_mem_ty = mctx.o_mem_ty

    lq_mt = mctx.lq_mt
    lq_ct = mctx.lq_ct
    lq = mctx.lq
    d_qk = mctx.d_qk
    d_v = mctx.d_v
    d_v_out = mctx.d_v_out

    q_buffer_0 = aie.buffer(tile=mt, datatype=q_mem_ty, name=f"q_0_{mt_row}_{mt_col}")
    q_buffer_1 = aie.buffer(tile=mt, datatype=q_mem_ty, name=f"q_1_{mt_row}_{mt_col}")
    o_buffer_0 = aie.buffer(tile=mt, datatype=o_mem_ty, name=f"o_0_{mt_row}_{mt_col}")
    o_buffer_1 = aie.buffer(tile=mt, datatype=o_mem_ty, name=f"o_1_{mt_row}_{mt_col}")

    q_prod_lock_0 = aie.lock(mt, lock_id=0, init=2)
    q_cons_lock_0 = aie.lock(mt, lock_id=1, init=0)
    q_cons_lock_1 = aie.lock(mt, lock_id=3, init=0)
    q_prod_lock_1 = aie.lock(mt, lock_id=4, init=2)
    q_cons_lock_2 = aie.lock(mt, lock_id=5, init=0)
    q_cons_lock_3 = aie.lock(mt, lock_id=6, init=0)
    o_prod_lock_0 = aie.lock(mt, lock_id=7, init=2)
    o_prod_lock_1 = aie.lock(mt, lock_id=8, init=0)
    o_prod_lock_2 = aie.lock(mt, lock_id=9, init=0)
    o_prod_lock_3 = aie.lock(mt, lock_id=10, init=0)
    o_cons_lock = aie.lock(mt, lock_id=11, init=0)

    q_dims = [(lq_ct // 8, 8 * d_qk), (d_qk // 8, 8), (8, d_qk), (8, 1)]
    o_dims = [(lq // 8, 8 * d_v_out), (d_v_out // 8, 8), (8, d_v_out), (8, 1)]

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(q_prod_lock_0, 1)
            aie.dma_bd(q_buffer_0, offset=0, len=lq_mt * d_qk)
            lock_release(q_cons_lock_0, 1)
            aie.next_bd(block[2])

        with block[2]:
            lock_acquire(q_prod_lock_0, 1)
            aie.dma_bd(q_buffer_1, offset=0, len=lq_mt * d_qk)
            lock_release(q_cons_lock_0, 1)
            aie.next_bd(block[1])

        with block[3]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])

        with block[4]:
            lock_acquire(q_prod_lock_1, 1)
            aie.dma_bd(q_buffer_0, offset=lq_mt * d_qk, len=lq_mt * d_qk)
            lock_release(q_cons_lock_2, 1)
            aie.next_bd(block[5])

        with block[5]:
            lock_acquire(q_prod_lock_1, 1)
            aie.dma_bd(q_buffer_1, offset=lq_mt * d_qk, len=lq_mt * d_qk)
            lock_release(q_cons_lock_2, 1)
            aie.next_bd(block[4])

        # MM2S ch0..3: Q slices packed into 8x8 blocks
        with block[6]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[7], chain=block[9])

        with block[7]:
            lock_acquire(q_cons_lock_0, 1)
            aie.dma_bd(q_buffer_0, offset=0, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_cons_lock_1, 1)
            aie.next_bd(block[8])

        with block[8]:
            lock_acquire(q_cons_lock_0, 1)
            aie.dma_bd(q_buffer_1, offset=0, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_cons_lock_1, 1)
            aie.next_bd(block[7])

        with block[9]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=1, dest=block[10], chain=block[12])

        with block[10]:
            lock_acquire(q_cons_lock_1, 1)
            aie.dma_bd(q_buffer_0, offset=lq_ct * d_qk, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_prod_lock_0, 1)
            aie.next_bd(block[11])

        with block[11]:
            lock_acquire(q_cons_lock_1, 1)
            aie.dma_bd(q_buffer_1, offset=lq_ct * d_qk, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_prod_lock_0, 1)
            aie.next_bd(block[10])

        with block[12]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=2, dest=block[13], chain=block[15])

        with block[13]:
            lock_acquire(q_cons_lock_2, 1)
            aie.dma_bd(q_buffer_0, offset=2 * lq_ct * d_qk, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_cons_lock_3, 1)
            aie.next_bd(block[14])

        with block[14]:
            lock_acquire(q_cons_lock_2, 1)
            aie.dma_bd(q_buffer_1, offset=2 * lq_ct * d_qk, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_cons_lock_3, 1)
            aie.next_bd(block[13])

        with block[15]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=3, dest=block[16], chain=block[18])

        with block[16]:
            lock_acquire(q_cons_lock_3, 1)
            aie.dma_bd(q_buffer_0, offset=3 * lq_ct * d_qk, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_prod_lock_1, 1)
            aie.next_bd(block[17])

        with block[17]:
            lock_acquire(q_cons_lock_3, 1)
            aie.dma_bd(q_buffer_1, offset=3 * lq_ct * d_qk, len=lq_ct * d_qk, dimensions=q_dims)
            lock_release(q_prod_lock_1, 1)
            aie.next_bd(block[16])

        # S2MM ch2..5: O slices unpacked from 8x8 blocks into row-major
        with block[18]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=2, dest=block[19], chain=block[21])

        with block[19]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_0, offset=0, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[20])

        with block[20]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_1, offset=0, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[19])

        with block[21]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=3, dest=block[22], chain=block[24])

        with block[22]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_0, offset=lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[23])

        with block[23]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_1, offset=lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[22])

        with block[24]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=4, dest=block[25], chain=block[27])

        with block[25]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_0, offset=2 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[26])

        with block[26]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_1, offset=2 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[25])

        with block[27]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=5, dest=block[28], chain=block[30])

        with block[28]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_0, offset=3 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[29])

        with block[29]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_1, offset=3 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[28])

        with block[30]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=5, dest=block[31], chain=block[33])

        with block[31]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_0)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[32])

        with block[32]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_1)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[31])

        with block[33]:
            aie.EndOp()


def attn_memtile_odd(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    k_mem_ty = mctx.k_mem_ty
    v_mem_ty = mctx.v_mem_ty
    o_mem_ty = mctx.o_mem_ty

    lk_mt = mctx.lk_mt
    lk = mctx.lk
    lq = mctx.lq
    d_qk = mctx.d_qk
    d_v = mctx.d_v
    d_v_out = mctx.d_v_out

    k_buffer_0 = aie.buffer(tile=mt, datatype=k_mem_ty, name=f"k_0_{mt_row}_{mt_col}")
    k_buffer_1 = aie.buffer(tile=mt, datatype=k_mem_ty, name=f"k_1_{mt_row}_{mt_col}")
    v_buffer_0 = aie.buffer(tile=mt, datatype=v_mem_ty, name=f"v_0_{mt_row}_{mt_col}")
    v_buffer_1 = aie.buffer(tile=mt, datatype=v_mem_ty, name=f"v_1_{mt_row}_{mt_col}")
    o_buffer_0 = aie.buffer(tile=mt, datatype=o_mem_ty, name=f"o_0_{mt_row}_{mt_col}")
    o_buffer_1 = aie.buffer(tile=mt, datatype=o_mem_ty, name=f"o_1_{mt_row}_{mt_col}")

    # Dedicated K & V locks prevent arrival-order races when d_qk != d_v.
    k_prod_lock = aie.lock(mt, lock_id=0, init=2)
    k_cons_lock = aie.lock(mt, lock_id=1, init=0)
    v_prod_lock = aie.lock(mt, lock_id=2, init=2)
    v_cons_lock = aie.lock(mt, lock_id=3, init=0)

    o_prod_lock_0 = aie.lock(mt, lock_id=4, init=2)
    o_prod_lock_1 = aie.lock(mt, lock_id=5, init=0)
    o_prod_lock_2 = aie.lock(mt, lock_id=6, init=0)
    o_prod_lock_3 = aie.lock(mt, lock_id=7, init=0)
    o_cons_lock = aie.lock(mt, lock_id=8, init=0)

    k_s2mm_dims = [(lk_mt // lk, lk * d_qk), (lk, 8), (d_qk // 8, lk * 8), (8, 1)]
    v_s2mm_dims = [(lk_mt // lk, lk * d_v), (lk, 8), (d_v // 8, lk * 8), (8, 1)]
    k_mm2s_dims = [(lk_mt // lk, lk * d_qk), (lk, d_qk), (d_qk, 1)]
    v_mm2s_dims = [(lk_mt // lk, lk * d_v), (lk, d_v), (d_v, 1)]
    o_dims = [(lq // 8, 8 * d_v_out), (d_v_out // 8, 8), (8, d_v_out), (8, 1)]

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        # S2MM ch0: K stream
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(k_prod_lock, 1)
            aie.dma_bd(k_buffer_0, offset=0, len=lk_mt * d_qk, dimensions=k_s2mm_dims)
            lock_release(k_cons_lock, 1)
            aie.next_bd(block[2])

        with block[2]:
            lock_acquire(k_prod_lock, 1)
            aie.dma_bd(k_buffer_1, offset=0, len=lk_mt * d_qk, dimensions=k_s2mm_dims)
            lock_release(k_cons_lock, 1)
            aie.next_bd(block[1])

        # S2MM ch1: V stream
        with block[3]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])

        with block[4]:
            lock_acquire(v_prod_lock, 1)
            aie.dma_bd(v_buffer_0, offset=0, len=lk_mt * d_v, dimensions=v_s2mm_dims)
            lock_release(v_cons_lock, 1)
            aie.next_bd(block[5])

        with block[5]:
            lock_acquire(v_prod_lock, 1)
            aie.dma_bd(v_buffer_1, offset=0, len=lk_mt * d_v, dimensions=v_s2mm_dims)
            lock_release(v_cons_lock, 1)
            aie.next_bd(block[4])

        # MM2S ch0: strictly ordered k0 -> v0 -> k1 -> v1 broadcast to all 8 CTs of the CU
        with block[6]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[7], chain=block[11])

        with block[7]:
            lock_acquire(k_cons_lock, 1)
            aie.dma_bd(k_buffer_0, offset=0, len=lk_mt * d_qk, dimensions=k_mm2s_dims)
            lock_release(k_prod_lock, 1)
            aie.next_bd(block[8])

        with block[8]:
            lock_acquire(v_cons_lock, 1)
            aie.dma_bd(v_buffer_0, offset=0, len=lk_mt * d_v, dimensions=v_mm2s_dims)
            lock_release(v_prod_lock, 1)
            aie.next_bd(block[9])

        with block[9]:
            lock_acquire(k_cons_lock, 1)
            aie.dma_bd(k_buffer_1, offset=0, len=lk_mt * d_qk, dimensions=k_mm2s_dims)
            lock_release(k_prod_lock, 1)
            aie.next_bd(block[10])

        with block[10]:
            lock_acquire(v_cons_lock, 1)
            aie.dma_bd(v_buffer_1, offset=0, len=lk_mt * d_v, dimensions=v_mm2s_dims)
            lock_release(v_prod_lock, 1)
            aie.next_bd(block[7])

        # S2MM ch2..5: O slices from CT rows 2..3
        with block[11]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=2, dest=block[12], chain=block[14])

        with block[12]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_0, offset=0, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[13])

        with block[13]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_1, offset=0, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[12])

        with block[14]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=3, dest=block[15], chain=block[17])

        with block[15]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_0, offset=lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[16])

        with block[16]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_1, offset=lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[15])

        with block[17]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=4, dest=block[18], chain=block[20])

        with block[18]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_0, offset=2 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[19])

        with block[19]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_1, offset=2 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[18])

        with block[20]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=5, dest=block[21], chain=block[23])

        with block[21]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_0, offset=3 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[22])

        with block[22]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_1, offset=3 * lq * d_v_out, len=lq * d_v_out, dimensions=o_dims)
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[21])

        with block[23]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=5, dest=block[24], chain=block[26])

        with block[24]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_0)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[25])

        with block[25]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_1)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[24])

        with block[26]:
            aie.EndOp()
