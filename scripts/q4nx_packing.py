"""FastFlowLM Q4NX (Q4_K / Q8_0 NPU tiled & row-major) quantizers, packers, and independent decoders."""

from __future__ import annotations

import numpy as np
import torch

ROWS = 32
COLS = 256
GROUP = 32
GROUPS = COLS // GROUP  # 8
Q4K_BLOCK_BYTES = ROWS * GROUPS * 2 + (ROWS * COLS) // 2 + ROWS * 2 * 2  # 4736
Q8_BLOCK_BYTES = ROWS * GROUPS * 2 + ROWS * COLS  # 8704


def _to_bf16_up_torch(x: torch.Tensor) -> torch.Tensor:
    """Round non-negative float32 magnitude UP to a BF16-representable float32."""
    u = x.contiguous().to(torch.float32).view(torch.int32)
    r = torch.where((u & 0xFFFF) != 0, 0x10000, 0)
    return ((u + r) & -0x10000).to(torch.int32).view(torch.float32)


def _bf16_next_up_torch(x: torch.Tensor, step: int) -> torch.Tensor:
    """Return the `step`-th BF16 value above a BF16-representable non-negative `x`."""
    if step == 0:
        return x
    u = x.contiguous().to(torch.float32).view(torch.int32)
    return (u + step * 0x10000).view(torch.float32)


def _refit_one_side_torch(
    t: torch.Tensor, search: int = 3, cap: float = 255.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit per-group non-negative FP32 values (..., 8) to (BF16 P', uint8 p'_j) per FLM quant.md."""
    t = t.contiguous().to(torch.float32)
    assert (t >= 0).all(), "Expected non-negative per-group scale/min magnitudes"
    tmax = t.amax(dim=-1)
    live = tmax > 0
    base = _to_bf16_up_torch(tmax / cap)

    best_P = torch.zeros_like(base)
    best_p = torch.zeros_like(t)
    best_e = torch.full_like(base, float("inf"), dtype=torch.float64)

    for c in range(search + 1):
        Pc = torch.where(live, _bf16_next_up_torch(base, c), 0.0)
        safe_Pc = torch.where(live, Pc, 1.0)
        inv = torch.where(live, 1.0 / safe_Pc, 0.0)
        pc = torch.clamp(torch.round(t * inv.unsqueeze(-1)), 0.0, cap)
        err = ((Pc.unsqueeze(-1) * pc - t).to(torch.float64) ** 2).sum(dim=-1)
        take = err < best_e
        best_e = torch.where(take, err, best_e)
        best_P = torch.where(take, Pc, best_P)
        best_p = torch.where(take.unsqueeze(-1), pc, best_p)

    return best_P, best_p


def _quantize_q4k_chunk(
    w_chunk: torch.Tensor, search: int = 3, refine: int = 3
) -> torch.Tensor:
    """Quantize and pack `[N_chunk, K]` float tensor into `[N_chunk//32, K//256, 4736]` int8."""
    N, K = w_chunk.shape
    assert N % ROWS == 0 and K % COLS == 0, f"Shape {(N, K)} must be divisible by (32, 256)"

    x = w_chunk.to(torch.float32).reshape(N, K // GROUP, GROUP)
    # Enforce d >= 0 and u = -m >= 0 so super-block refit signs are uniform.
    lo = torch.clamp(x.amin(dim=-1), max=0.0)
    hi = torch.clamp(x.amax(dim=-1), min=0.0)
    d = (hi - lo) / 15.0
    m = lo

    def _codes(cur_d: torch.Tensor, cur_m: torch.Tensor) -> torch.Tensor:
        inv = torch.where(cur_d > 0, 1.0 / torch.clamp(cur_d, min=1e-30), 0.0)
        return torch.clamp(torch.round((x - cur_m.unsqueeze(-1)) * inv.unsqueeze(-1)), 0.0, 15.0)

    q = _codes(d, m)
    err = ((q * d.unsqueeze(-1) + m.unsqueeze(-1) - x) ** 2).sum(dim=-1)
    for _ in range(refine):
        qm = q.mean(dim=-1, keepdim=True)
        xm = x.mean(dim=-1, keepdim=True)
        var = ((q - qm) ** 2).sum(dim=-1)
        cov = ((q - qm) * (x - xm)).sum(dim=-1)
        d2 = torch.clamp(torch.where(var > 0, cov / torch.clamp(var, min=1e-30), d), min=0.0)
        m2 = torch.clamp(xm[..., 0] - d2 * qm[..., 0], max=0.0)
        q2 = _codes(d2, m2)
        e2 = ((q2 * d2.unsqueeze(-1) + m2.unsqueeze(-1) - x) ** 2).sum(dim=-1)
        better = e2 < err
        d = torch.where(better, d2, d)
        m = torch.where(better, m2, m)
        q = torch.where(better.unsqueeze(-1), q2, q)
        err = torch.where(better, e2, err)

    # Super-block refit: [N, K//256, 8] -> S', s8 and M', m8
    t_sb = d.reshape(N, K // COLS, GROUPS)
    u_sb = (-m).reshape(N, K // COLS, GROUPS)
    S, s8 = _refit_one_side_torch(t_sb, search=search, cap=255.0)
    M, m8 = _refit_one_side_torch(u_sb, search=search, cap=255.0)

    # Recompute final 4-bit codes against the exact refitted effective scale/min.
    eff_d = (S.unsqueeze(-1) * s8).reshape(N, K // GROUP)
    eff_m = (-M.unsqueeze(-1) * m8).reshape(N, K // GROUP)
    inv_eff = torch.where(eff_d > 0, 1.0 / torch.clamp(eff_d, min=1e-30), 0.0)
    q = torch.clamp(torch.round((x - eff_m.unsqueeze(-1)) * inv_eff.unsqueeze(-1)), 0.0, 15.0).to(torch.uint8)
    q = q.reshape(N, K)

    P, Q = N // ROWS, K // COLS
    s8_u8 = s8.to(torch.uint8).reshape(P, ROWS, Q, GROUPS).permute(0, 2, 3, 1).contiguous().reshape(P, Q, -1)
    m8_u8 = m8.to(torch.uint8).reshape(P, ROWS, Q, GROUPS).permute(0, 2, 3, 1).contiguous().reshape(P, Q, -1)

    qq = q.reshape(P, ROWS, Q, COLS).permute(0, 2, 3, 1).contiguous().reshape(P, Q, COLS, ROWS // 2, 2)
    qb = ((qq[..., 0] & 0x0F) | ((qq[..., 1] & 0x0F) << 4)).reshape(P, Q, -1)

    S_b = S.reshape(P, ROWS, Q).permute(0, 2, 1).contiguous().to(torch.bfloat16).view(torch.uint8).reshape(P, Q, -1)
    Mneg_b = (-M).reshape(P, ROWS, Q).permute(0, 2, 1).contiguous().to(torch.bfloat16).view(torch.uint8).reshape(P, Q, -1)

    packed = torch.cat([s8_u8, m8_u8, qb, S_b, Mneg_b], dim=-1).contiguous().view(torch.int8)
    assert packed.shape == (P, Q, Q4K_BLOCK_BYTES)
    return packed


def quantize_and_pack_q4k_npu(
    weight_2d: torch.Tensor,
    search: int = 3,
    refine: int = 3,
    chunk_rows: int = 4096,
    device: str = "cpu",
) -> torch.Tensor:
    """Quantize `[N, K]` tensor to FastFlowLM Q4_K NPU tiled layout `[N//32, K//256, 4736]` int8."""
    assert weight_2d.ndim == 2
    N, K = weight_2d.shape
    assert N % ROWS == 0 and K % COLS == 0, f"Shape {(N, K)} must be divisible by (32, 256)"
    assert chunk_rows % ROWS == 0

    parts = []
    with torch.no_grad():
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            w_sub = weight_2d[start:end].to(device=device)
            parts.append(_quantize_q4k_chunk(w_sub, search=search, refine=refine).cpu())
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def quantize_and_pack_q8_npu(
    weight_2d: torch.Tensor,
    chunk_rows: int = 4096,
    device: str = "cpu",
) -> torch.Tensor:
    """Quantize `[N, K]` tensor to FastFlowLM Q8_0 NPU tiled layout `[N//32, K//256, 8704]` int8."""
    assert weight_2d.ndim == 2
    N, K = weight_2d.shape
    assert N % ROWS == 0 and K % COLS == 0, f"Shape {(N, K)} must be divisible by (32, 256)"
    assert chunk_rows % ROWS == 0

    parts = []
    with torch.no_grad():
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            n_sub = end - start
            x = weight_2d[start:end].to(device=device, dtype=torch.float32).reshape(n_sub, K // GROUP, GROUP)
            d_raw = x.abs().amax(dim=-1) / 127.0
            d_bf16 = d_raw.to(torch.bfloat16)
            d_eff = d_bf16.to(torch.float32)
            inv = torch.where(d_eff > 0, 1.0 / torch.clamp(d_eff, min=1e-30), 0.0)
            q = torch.clamp(torch.round(x * inv.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).reshape(n_sub, K)

            P, Q = n_sub // ROWS, K // COLS
            d_u8 = (
                d_bf16.reshape(P, ROWS, Q, GROUPS)
                .permute(0, 2, 3, 1)
                .contiguous()
                .view(torch.uint8)
                .reshape(P, Q, -1)
            )
            q_u8 = (
                q.reshape(P, ROWS, Q, COLS)
                .permute(0, 2, 3, 1)
                .contiguous()
                .view(torch.uint8)
                .reshape(P, Q, -1)
            )
            packed = torch.cat([d_u8, q_u8], dim=-1).contiguous().view(torch.int8)
            assert packed.shape == (P, Q, Q8_BLOCK_BYTES)
            parts.append(packed.cpu())
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def quantize_q8_rowmajor(
    weight: torch.Tensor,
    scale_factor: float = 1.0,
    chunk_rows: int = 8192,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., K]` tensor to row-major Q8_0 (`int8 [..., K]`, `float32 [..., K//32]`)."""
    orig_shape = tuple(weight.shape)
    K = orig_shape[-1]
    assert K % GROUP == 0, f"Last dim {K} must be divisible by {GROUP}"
    flat = weight.reshape(-1, K)
    total_rows = flat.shape[0]

    q_parts = []
    s_parts = []
    with torch.no_grad():
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            x = flat[start:end].to(device=device, dtype=torch.float32).reshape(-1, K // GROUP, GROUP)
            d = x.abs().amax(dim=-1) / 127.0
            inv = torch.where(d > 0, 1.0 / torch.clamp(d, min=1e-30), 0.0)
            q = torch.clamp(torch.round(x * inv.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).reshape(-1, K)
            s = (d * float(scale_factor)).to(torch.float32)
            q_parts.append(q.cpu())
            s_parts.append(s.cpu())

    q_all = torch.cat(q_parts, dim=0) if len(q_parts) > 1 else q_parts[0]
    s_all = torch.cat(s_parts, dim=0) if len(s_parts) > 1 else s_parts[0]
    return q_all.reshape(orig_shape), s_all.reshape(*orig_shape[:-1], K // GROUP)


def quantize_q4_rowmajor(
    weight: torch.Tensor,
    scale_factor: float = 1.0,
    chunk_rows: int = 8192,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., K]` tensor to row-major symmetric Q4_0 (`uint8 [..., K//2]`, `bfloat16 [..., K//32]`).

    Uses split-half nibble packing per 32-element group (bytes 0..15 hold elements 0..15 in low nibble
    and elements 16..31 in high nibble, biased by +8 so nibble value 8 represents 0).
    """
    orig_shape = tuple(weight.shape)
    K = orig_shape[-1]
    assert K % GROUP == 0, f"Last dim {K} must be divisible by {GROUP}"
    flat = weight.reshape(-1, K)
    total_rows = flat.shape[0]
    half_g = GROUP // 2
    sf = float(scale_factor)

    q_parts = []
    s_parts = []
    with torch.no_grad():
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            n_sub = end - start
            x = flat[start:end].to(device=device, dtype=torch.float32).reshape(n_sub, K // GROUP, GROUP)
            d = x.abs().amax(dim=-1) / 7.0
            inv = torch.where(d > 0, 1.0 / torch.clamp(d, min=1e-30), 0.0)
            q = torch.clamp(torch.round(x * inv.unsqueeze(-1)), -7.0, 7.0)
            err = ((q * d.unsqueeze(-1) - x) ** 2).sum(dim=-1)

            for _ in range(2):
                qq = (q * q).sum(dim=-1)
                qx = (q * x).sum(dim=-1)
                d2 = torch.where(qq > 0, torch.abs(qx) / torch.clamp(qq, min=1e-30), d)
                inv2 = torch.where(d2 > 0, 1.0 / torch.clamp(d2, min=1e-30), 0.0)
                q2 = torch.clamp(torch.round(x * inv2.unsqueeze(-1)), -7.0, 7.0)
                e2 = ((q2 * d2.unsqueeze(-1) - x) ** 2).sum(dim=-1)
                better = e2 < err
                d = torch.where(better, d2, d)
                q = torch.where(better.unsqueeze(-1), q2, q)
                err = torch.where(better, e2, err)

            s_bf16 = (d * sf).to(torch.bfloat16)
            d_eff = s_bf16.to(torch.float32) / sf
            inv_eff = torch.where(d_eff > 0, 1.0 / torch.clamp(d_eff, min=1e-30), 0.0)
            q_final = torch.clamp(torch.round(x * inv_eff.unsqueeze(-1)), -7.0, 7.0)
            q_u8 = (q_final + 8.0).to(torch.uint8).reshape(n_sub, K // GROUP, 2, half_g)
            packed = (q_u8[..., 0, :] | (q_u8[..., 1, :] << 4)).reshape(n_sub, K // 2)
            q_parts.append(packed.cpu())
            s_parts.append(s_bf16.cpu())

    q_all = torch.cat(q_parts, dim=0) if len(q_parts) > 1 else q_parts[0]
    s_all = torch.cat(s_parts, dim=0) if len(s_parts) > 1 else s_parts[0]
    return q_all.reshape(*orig_shape[:-1], K // 2), s_all.reshape(*orig_shape[:-1], K // GROUP)


# ---------------------------------------------------------------------------
# Independent NumPy Decoders (for verification & simulated execution)
# ---------------------------------------------------------------------------
def _bf16_bytes_to_f32(raw: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(raw).view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _blocks_to_matrix(x: np.ndarray, P: int, Q: int) -> np.ndarray:
    return x.reshape(P, Q, ROWS, COLS).transpose(0, 2, 1, 3).reshape(P * ROWS, Q * COLS)


def decode_q4k_npu(blob: np.ndarray) -> np.ndarray:
    """Decode `[P, Q, 4736]` int8 Q4_K NPU blocks to FP32 `[P*32, Q*256]`."""
    P, Q, block_bytes = blob.shape
    assert block_bytes == Q4K_BLOCK_BYTES
    b = blob.reshape(P * Q, Q4K_BLOCK_BYTES).view(np.uint8)

    off = 0
    s8 = b[:, off : off + GROUPS * ROWS].reshape(-1, GROUPS, ROWS).astype(np.float32)
    off += GROUPS * ROWS
    m8 = b[:, off : off + GROUPS * ROWS].reshape(-1, GROUPS, ROWS).astype(np.float32)
    off += GROUPS * ROWS
    qb = b[:, off : off + (COLS * ROWS) // 2].reshape(-1, COLS, ROWS // 2)
    off += (COLS * ROWS) // 2
    S = _bf16_bytes_to_f32(b[:, off : off + ROWS * 2])
    off += ROWS * 2
    Mneg = _bf16_bytes_to_f32(b[:, off : off + ROWS * 2])
    off += ROWS * 2
    assert off == Q4K_BLOCK_BYTES

    q = np.stack([qb & 0x0F, qb >> 4], axis=-1).reshape(-1, COLS, ROWS).transpose(0, 2, 1)
    scale = np.repeat((S[:, None, :] * s8).transpose(0, 2, 1), GROUP, axis=2)
    minv = np.repeat((Mneg[:, None, :] * m8).transpose(0, 2, 1), GROUP, axis=2)
    w = scale * q.astype(np.float32) + minv
    return _blocks_to_matrix(w, P, Q)


def decode_q8_npu(blob: np.ndarray) -> np.ndarray:
    """Decode `[P, Q, 8704]` int8 Q8_0 NPU blocks to FP32 `[P*32, Q*256]`."""
    P, Q, block_bytes = blob.shape
    assert block_bytes == Q8_BLOCK_BYTES
    b = blob.reshape(P * Q, Q8_BLOCK_BYTES)

    d_bytes = GROUPS * ROWS * 2
    d = _bf16_bytes_to_f32(b[:, :d_bytes].view(np.uint8)).reshape(-1, GROUPS, ROWS)
    q = b[:, d_bytes:].view(np.int8).reshape(-1, COLS, ROWS).transpose(0, 2, 1)
    scale = np.repeat(d.transpose(0, 2, 1), GROUP, axis=2)
    w = scale * q.astype(np.float32)
    return _blocks_to_matrix(w, P, Q)


def decode_q8_rowmajor(q: np.ndarray, scale: np.ndarray, scale_factor: float = 1.0) -> np.ndarray:
    """Decode row-major Q8_0 `(int8 [..., K], fp32 [..., K//32])` to FP32 `[..., K]`."""
    K = q.shape[-1]
    q_grp = q.reshape(*q.shape[:-1], K // GROUP, GROUP).astype(np.float32)
    s = (scale.astype(np.float32) / np.float32(scale_factor))[..., None]
    return (q_grp * s).reshape(q.shape)


def decode_q4_rowmajor(q: np.ndarray, scale_bf16: np.ndarray, scale_factor: float = 1.0) -> np.ndarray:
    """Decode row-major Q4_0 `(uint8 [..., K//2], bf16 [..., K//32])` to FP32 `[..., K]`."""
    K = q.shape[-1] * 2
    half_g = GROUP // 2
    b = q.reshape(*q.shape[:-1], K // GROUP, half_g)
    lo = (b & 0x0F).astype(np.float32) - 8.0
    hi = (b >> 4).astype(np.float32) - 8.0
    q_grp = np.concatenate([lo, hi], axis=-1)
    if scale_bf16.dtype == np.uint16 or scale_bf16.dtype.name == "bfloat16":
        raw_u16 = scale_bf16.view(np.uint16)
        s_f32 = (raw_u16.astype(np.uint32) << 16).view(np.float32)
    else:
        s_f32 = scale_bf16.astype(np.float32)
    s = (s_f32 / np.float32(scale_factor))[..., None]
    return (q_grp * s).reshape(*q.shape[:-1], K)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float((a64 @ b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def main() -> int:
    torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for shape in [(64, 512), (128, 1536)]:
        w = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w_np = w.float().numpy()

        b_q4k = quantize_and_pack_q4k_npu(w, device=dev)
        dec_q4k = decode_q4k_npu(b_q4k.numpy())
        cos_q4k = _cosine(dec_q4k, w_np)
        assert b_q4k.shape[-1] == Q4K_BLOCK_BYTES and cos_q4k >= 0.995, (shape, cos_q4k)

        b_q8 = quantize_and_pack_q8_npu(w, device=dev)
        dec_q8 = decode_q8_npu(b_q8.numpy())
        cos_q8 = _cosine(dec_q8, w_np)
        assert b_q8.shape[-1] == Q8_BLOCK_BYTES and cos_q8 >= 0.9999, (shape, cos_q8)

        q_rm, s_rm = quantize_q8_rowmajor(w, scale_factor=16.0, device=dev)
        dec_rm = decode_q8_rowmajor(q_rm.numpy(), s_rm.numpy(), scale_factor=16.0)
        cos_rm = _cosine(dec_rm, w_np)
        assert cos_rm >= 0.9999, (shape, cos_rm)

        q4_rm, s4_rm = quantize_q4_rowmajor(w, scale_factor=16.0, device=dev)
        dec_q4 = decode_q4_rowmajor(q4_rm.numpy(), s4_rm.view(torch.uint16).numpy(), scale_factor=16.0)
        cos_q4 = _cosine(dec_q4, w_np)
        assert q4_rm.shape == (shape[0], shape[1] // 2) and s4_rm.shape == (shape[0], shape[1] // GROUP)
        assert cos_q4 >= 0.995, (shape, cos_q4)

        print(
            f"[PASS] shape={shape} device={dev} | "
            f"Q4_K cos={cos_q4k:.6f} | Q8_NPU cos={cos_q8:.6f} | Q8_RM(x16) cos={cos_rm:.6f} | Q4_RM(x16) cos={cos_q4:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
