"""Direct BF16 Safetensors -> FastFlowLM Q4NX converter for KRAFTON/Raon-1-nano."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from q4nx_packing import (
    COLS,
    GROUP,
    Q4K_BLOCK_BYTES,
    Q8_BLOCK_BYTES,
    ROWS,
    quantize_and_pack_q4k_npu,
    quantize_and_pack_q8_npu,
    quantize_q4_rowmajor,
    quantize_q8_rowmajor,
)

MODEL_FILES_TO_COPY = [
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
]


class ShardLoader:
    """Lazy shard-backed tensor reader to avoid holding the entire BF16 checkpoint in RAM."""

    def __init__(self, model_dir: Path, weight_map: dict[str, str]) -> None:
        self.model_dir = model_dir
        self.weight_map = weight_map
        self._handles: dict[str, safe_open] = {}

    def _get_handle(self, shard_name: str):
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(
                str(self.model_dir / shard_name), framework="pt", device="cpu"
            )
        return self._handles[shard_name]

    def get(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        return self._get_handle(shard_name).get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def _group_name(key: str) -> str:
    if key.startswith("model.layers.24."):
        return "mtp"
    if key == "lm_head.weight":
        return "lm_head"
    if key.startswith("model.embed_tokens."):
        return "embed_tokens"
    if key.startswith("model.per_layer_inputs.table"):
        return "ple_table"
    if key.startswith("model.per_layer_inputs."):
        return "ple_proj_norm"
    if ".mlp." in key:
        return "mlp"
    if ".per_layer_input_gate." in key:
        return "ple_gate"
    if "_raon_mhc." in key:
        return "raon_mhc"
    if ".self_attn." in key:
        return "attention"
    return "other_norms"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/Raon-1-nano"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/Raon-1-nano-NPU2"))
    parser.add_argument("--lm-head-quant", choices=["q8_0", "q4_k"], default="q8_0")
    parser.add_argument(
        "--ple-quant",
        choices=["q8_0", "q4_0"],
        default="q8_0",
        help="Quantization format for model.per_layer_inputs.table (q4_0 saves ~900 MB).",
    )
    parser.add_argument("--include-mtp", action="store_true", help="Pack model.layers.24.* MTP weights into Q4NX.")
    parser.add_argument("--mtp-weights", type=Path, default=None, help="Path to mtp/model.safetensors.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model_dir = args.model_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    print(f"Converting {model_dir} -> {out_dir} (lm_head={args.lm_head_quant}, ple={args.ple_quant}, device={device})")

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]

    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    qk_nope = int(cfg["qk_nope_head_dim"])
    v_dim = int(cfg["v_head_dim"])
    kv_lora = int(cfg["kv_lora_rank"])
    rda_layers = {int(x) - 1 for x in cfg["rda_config"]["rda_layers"]}
    mla_layers = {int(x) - 1 for x in cfg["rda_config"]["mla_layers"]}
    ple_dim = int(cfg["per_layer_embedding_dim"])
    ple_factor = float(ple_dim**0.5)  # 16.0

    loader = ShardLoader(model_dir, weight_map)
    q4nx: dict[str, torch.Tensor] = {}

    def put(name: str, tensor: torch.Tensor) -> None:
        q4nx[name] = tensor.contiguous().cpu()

    try:
        def convert_mhc_site(get_fn, prefix_in: str, prefix_out: str) -> None:
            phi = torch.cat(
                [
                    get_fn(prefix_in + "phi_pre"),
                    get_fn(prefix_in + "phi_post"),
                    get_fn(prefix_in + "res.phi_z"),
                ],
                dim=0,
            )
            phi_q, phi_s = quantize_q8_rowmajor(phi, device=device)
            put(prefix_out + "phi", phi_q)
            put(prefix_out + "phi.scale", phi_s)
            for scalar_key in ("alpha_pre", "alpha_post", "b_pre", "b_post", "res.alpha_z", "res.b_z", "res.eta"):
                put(prefix_out + scalar_key, get_fn(prefix_in + scalar_key).to(torch.float32))

        def convert_mla_block(get_fn, sa_in: str, sa_out: str) -> None:
            qkv_a_g_raw = torch.cat(
                [
                    get_fn(sa_in + "q_a_proj.weight"),
                    get_fn(sa_in + "kv_a_proj_with_mqa.weight"),
                    get_fn(sa_in + "g_proj.weight"),
                ],
                dim=0,
            )
            # Pad 5184 -> 5248 rows (64 zero rows) for 128-row tile alignment.
            qkv_a_g = torch.nn.functional.pad(qkv_a_g_raw, (0, 0, 0, 64), value=0.0)
            put(sa_out + "qkv_a_g_proj.weight", quantize_and_pack_q4k_npu(qkv_a_g, device=device))
            put(sa_out + "q_b_proj.weight", quantize_and_pack_q4k_npu(get_fn(sa_in + "q_b_proj.weight"), device=device))

            kv_b_w = get_fn(sa_in + "kv_b_proj.weight")
            put(sa_out + "kv_b_proj.weight", quantize_and_pack_q4k_npu(kv_b_w, device=device))

            kv_b_heads = kv_b_w.reshape(num_heads, qk_nope + v_dim, kv_lora)
            w_uk = kv_b_heads[:, :qk_nope, :].contiguous()
            w_uv = kv_b_heads[:, qk_nope:, :].contiguous()
            w_uk_q, w_uk_s = quantize_q8_rowmajor(w_uk, device=device)
            w_uv_q, w_uv_s = quantize_q8_rowmajor(w_uv, device=device)
            put(sa_out + "w_uk", w_uk_q)
            put(sa_out + "w_uk.scale", w_uk_s)
            put(sa_out + "w_uv", w_uv_q)
            put(sa_out + "w_uv.scale", w_uv_s)

            put(sa_out + "o_proj.weight", quantize_and_pack_q4k_npu(get_fn(sa_in + "o_proj.weight"), device=device))
            put(sa_out + "q_a_layernorm.weight", get_fn(sa_in + "q_a_layernorm.weight").to(torch.bfloat16))
            put(sa_out + "kv_a_layernorm.weight", get_fn(sa_in + "kv_a_layernorm.weight").to(torch.bfloat16))

        # 1. Model-level tensors (derive lm_head directly from model.embed_tokens.weight)
        print("[1/4] Converting model-level embeddings, lm_head, and PLE table...")
        embed_w = loader.get("model.embed_tokens.weight")
        emb_q, emb_s = quantize_q8_rowmajor(embed_w, scale_factor=1.0, device=device)
        put("model.embed_tokens.weight", emb_q)
        put("model.embed_tokens.weight.scale", emb_s)

        if args.lm_head_quant == "q8_0":
            put("lm_head.weight", quantize_and_pack_q8_npu(embed_w, device=device))
        else:
            put("lm_head.weight", quantize_and_pack_q4k_npu(embed_w, device=device))
        del embed_w

        ple_table = loader.get("model.per_layer_inputs.table")
        if args.ple_quant == "q4_0":
            ple_q, ple_s = quantize_q4_rowmajor(ple_table, scale_factor=ple_factor, device=device)
        else:
            ple_q, ple_s = quantize_q8_rowmajor(ple_table, scale_factor=ple_factor, device=device)
        put("model.per_layer_inputs.table", ple_q)
        put("model.per_layer_inputs.table.scale", ple_s)
        del ple_table

        ple_proj = loader.get("model.per_layer_inputs.embedding_projection")
        put("model.per_layer_inputs.embedding_projection", quantize_and_pack_q4k_npu(ple_proj, device=device))
        put(
            "model.per_layer_inputs.projection_norm.weight",
            loader.get("model.per_layer_inputs.projection_norm.weight").to(torch.bfloat16),
        )
        put("model.norm.weight", loader.get("model.norm.weight").to(torch.bfloat16))

        # 2. Decoder layers (0..23)
        print(f"[2/4] Converting {num_layers} decoder layers (18 RDA + 6 MLA)...")
        for L in range(num_layers):
            p = f"model.layers.{L}."
            put(p + "input_layernorm.weight", loader.get(p + "input_layernorm.weight").to(torch.bfloat16))
            put(
                p + "post_attention_layernorm.weight",
                loader.get(p + "post_attention_layernorm.weight").to(torch.bfloat16),
            )

            # MLP fused [gate_proj; up_proj] + down_proj
            gate_w = loader.get(p + "mlp.gate_proj.weight")
            up_w = loader.get(p + "mlp.up_proj.weight")
            gate_up_w = torch.cat([gate_w, up_w], dim=0)
            put(p + "mlp.gate_up_proj.weight", quantize_and_pack_q4k_npu(gate_up_w, device=device))
            put(p + "mlp.down_proj.weight", quantize_and_pack_q4k_npu(loader.get(p + "mlp.down_proj.weight"), device=device))

            # Per-layer input gate (CPU AVX-512 Q8_0 + BF16 norm)
            pg_q, pg_s = quantize_q8_rowmajor(loader.get(p + "per_layer_input_gate.gate"), device=device)
            put(p + "per_layer_input_gate.gate", pg_q)
            put(p + "per_layer_input_gate.gate.scale", pg_s)

            pp_q, pp_s = quantize_q8_rowmajor(loader.get(p + "per_layer_input_gate.projection"), device=device)
            put(p + "per_layer_input_gate.projection", pp_q)
            put(p + "per_layer_input_gate.projection.scale", pp_s)

            put(
                p + "per_layer_input_gate.output_norm.weight",
                loader.get(p + "per_layer_input_gate.output_norm.weight").to(torch.bfloat16),
            )

            # Raon-mHC (2 sites per layer): fuse phi [17, 6144] -> Q8_0 row-major, keep scalars FP32
            for site in ("self_attn_raon_mhc", "mlp_raon_mhc"):
                convert_mhc_site(loader.get, f"{p}{site}.", f"{p}{site}.")

            if L in rda_layers:
                sa = p + "self_attn."
                qkvgf_a = torch.cat(
                    [
                        loader.get(sa + "q_proj.weight"),
                        loader.get(sa + "k_proj.weight"),
                        loader.get(sa + "v_proj.weight"),
                        loader.get(sa + "g_proj.weight"),
                        loader.get(sa + "f_a_proj.weight"),
                    ],
                    dim=0,
                )
                put(sa + "qkvgf_a_proj.weight", quantize_and_pack_q4k_npu(qkvgf_a, device=device))
                put(sa + "o_proj.weight", quantize_and_pack_q4k_npu(loader.get(sa + "o_proj.weight"), device=device))

                fb_q, fb_s = quantize_q8_rowmajor(loader.get(sa + "f_b_proj.weight"), device=device)
                put(sa + "f_b_proj.weight", fb_q)
                put(sa + "f_b_proj.weight.scale", fb_s)

                bw = torch.cat([loader.get(sa + "b_proj.weight"), loader.get(sa + "rda_w_proj.weight")], dim=0)
                put(sa + "b_w_proj.weight", bw.to(torch.bfloat16))

                for ck in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                    put(sa + ck, loader.get(sa + ck).to(torch.bfloat16))

                put(sa + "A_log", loader.get(sa + "A_log").to(torch.float32))
                put(sa + "dt_bias", loader.get(sa + "dt_bias").to(torch.float32))
                put(sa + "o_norm.weight", loader.get(sa + "o_norm.weight").to(torch.bfloat16))

            elif L in mla_layers:
                convert_mla_block(loader.get, p + "self_attn.", p + "self_attn.")
            else:
                raise RuntimeError(f"Layer {L} is neither RDA nor MLA in config.json")

        if args.include_mtp:
            mtp_path = (args.mtp_weights or (model_dir / "mtp" / "model.safetensors")).resolve()
            if not mtp_path.is_file():
                raise FileNotFoundError(f"MTP weights not found: {mtp_path}")
            print(f"[2b/4] Packing Raon1NanoMTP (model.layers.24) from {mtp_path}...")
            with safe_open(str(mtp_path), framework="pt", device="cpu") as mtp_f:
                def mtp_get(k: str) -> torch.Tensor:
                    return mtp_f.get_tensor(k)

                mp = f"model.layers.{num_layers}."
                put(mp + "enorm.weight", mtp_get(mp + "enorm.weight").to(torch.bfloat16))
                put(mp + "hnorm.weight", mtp_get(mp + "hnorm.weight").to(torch.bfloat16))
                put(mp + "eh_proj.weight", quantize_and_pack_q4k_npu(mtp_get(mp + "eh_proj.weight"), device=device))
                put(mp + "shared_head.norm.weight", mtp_get(mp + "shared_head.norm.weight").to(torch.bfloat16))
                put(mp + "input_layernorm.weight", mtp_get(mp + "input_layernorm.weight").to(torch.bfloat16))
                put(
                    mp + "post_attention_layernorm.weight",
                    mtp_get(mp + "post_attention_layernorm.weight").to(torch.bfloat16),
                )
                for site in ("self_attn_raon_mhc", "mlp_raon_mhc"):
                    convert_mhc_site(mtp_get, f"{mp}{site}.", f"{mp}{site}.")
                convert_mla_block(mtp_get, mp + "self_attn.", mp + "self_attn.")
                mtp_gu = torch.cat(
                    [mtp_get(mp + "mlp.gate_proj.weight"), mtp_get(mp + "mlp.up_proj.weight")], dim=0
                )
                put(mp + "mlp.gate_up_proj.weight", quantize_and_pack_q4k_npu(mtp_gu, device=device))
                put(
                    mp + "mlp.down_proj.weight",
                    quantize_and_pack_q4k_npu(mtp_get(mp + "mlp.down_proj.weight"), device=device),
                )
    finally:
        loader.close()

    metadata = {
        "format": "flm_q4nx",
        "format_version": "1",
        "architecture": "raon1_nano",
        "row_block_size": str(ROWS),
        "col_block_size": str(COLS),
        "parallel_size": str(ROWS),
        "group_size": str(GROUP),
        "q4k_block_bytes": str(Q4K_BLOCK_BYTES),
        "q8_block_bytes": str(Q8_BLOCK_BYTES),
        "lm_head_quant": args.lm_head_quant,
        "ple_quant": args.ple_quant,
        "has_mtp": "1" if args.include_mtp else "0",
        "ple_table_scale_factor": str(ple_factor),
        "mla_in_pad_rows": "64",
    }

    out_q4nx = out_dir / "model.q4nx"
    print(f"[3/4] Writing {len(q4nx)} tensors to {out_q4nx}...")
    save_file(q4nx, str(out_q4nx), metadata=metadata)

    print("[4/4] Writing config.json & copying tokenizer artifacts and summarizing sizes...")
    out_cfg = dict(cfg)
    out_cfg.setdefault("flm_version", "1.0.14")
    (out_dir / "config.json").write_text(
        json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for fname in MODEL_FILES_TO_COPY:
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    group_bytes: dict[str, int] = defaultdict(int)
    for k, v in q4nx.items():
        group_bytes[_group_name(k)] += v.numel() * v.element_size()

    total_tensor_bytes = sum(group_bytes.values())
    file_bytes = out_q4nx.stat().st_size
    print("Size breakdown:")
    for gname, b in sorted(group_bytes.items(), key=lambda x: -x[1]):
        print(f"  {gname:<16} : {b / 1e6:8.2f} MB")
    print(f"  TOTAL tensors    : {total_tensor_bytes / 1e6:8.2f} MB ({total_tensor_bytes / (1024**3):.3f} GiB)")
    print(f"  model.q4nx file  : {file_bytes / 1e6:8.2f} MB ({file_bytes / (1024**3):.3f} GiB)")
    print(f"Done in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
