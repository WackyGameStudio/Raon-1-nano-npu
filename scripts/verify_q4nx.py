"""Verify Q4NX container integrity, tensor fidelity, and optional end-to-end oracle parity."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from q4nx_packing import (
    Q4K_BLOCK_BYTES,
    Q8_BLOCK_BYTES,
    ROWS,
    COLS,
    decode_q4k_npu,
    decode_q8_npu,
    decode_q8_rowmajor,
)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float((a64 @ b64) / denom) if denom > 0 else 0.0


def kl_divergence(oracle_logits: np.ndarray, test_logits: np.ndarray) -> float:
    p = torch.softmax(torch.from_numpy(oracle_logits).float(), dim=-1)
    log_p = torch.log_softmax(torch.from_numpy(oracle_logits).float(), dim=-1)
    log_q = torch.log_softmax(torch.from_numpy(test_logits).float(), dim=-1)
    return float(torch.sum(p * (log_p - log_q)).item())


def check_container(q4nx_path: Path) -> tuple[dict, list[str]]:
    errors: list[str] = []
    file_size = q4nx_path.stat().st_size
    with q4nx_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))

    meta = header.get("__metadata__", {})
    for req in ("format", "architecture", "lm_head_quant", "ple_table_scale_factor"):
        if req not in meta:
            errors.append(f"Missing metadata key: {req}")

    data_base = 8 + header_len
    spans = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        if begin < 0 or end < begin or data_base + end > file_size:
            errors.append(f"Out-of-bounds offsets for {name}: [{begin}, {end}]")
        spans.append((begin, end, name))

    spans.sort()
    prev_end = 0
    for begin, end, name in spans:
        if begin < prev_end:
            errors.append(f"Overlapping data offset at {name}: {begin} < {prev_end}")
        prev_end = max(prev_end, end)
    if data_base + prev_end != file_size:
        errors.append(f"File size mismatch: data_base+prev_end={data_base+prev_end} vs file_size={file_size}")
    return header, errors


def build_expected_inventory(cfg: dict, lm_head_quant: str) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    V = int(cfg["vocab_size"])
    H = int(cfg["hidden_size"])
    I = int(cfg["intermediate_size"])
    ple = int(cfg["per_layer_embedding_dim"])
    L_tot = int(cfg["num_hidden_layers"])
    rda_layers = {int(x) - 1 for x in cfg["rda_config"]["rda_layers"]}
    mla_layers = {int(x) - 1 for x in cfg["rda_config"]["mla_layers"]}

    def q4k_shape(n: int, k: int) -> tuple[torch.dtype, tuple[int, ...]]:
        return (torch.int8, (n // ROWS, k // COLS, Q4K_BLOCK_BYTES))

    def q8_npu_shape(n: int, k: int) -> tuple[torch.dtype, tuple[int, ...]]:
        return (torch.int8, (n // ROWS, k // COLS, Q8_BLOCK_BYTES))

    inv: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
        "model.embed_tokens.weight": (torch.int8, (V, H)),
        "model.embed_tokens.weight.scale": (torch.float32, (V, H // 32)),
        "lm_head.weight": q8_npu_shape(V, H) if lm_head_quant == "q8_0" else q4k_shape(V, H),
        "model.per_layer_inputs.table": (torch.int8, (V, L_tot * ple)),
        "model.per_layer_inputs.table.scale": (torch.float32, (V, (L_tot * ple) // 32)),
        "model.per_layer_inputs.embedding_projection": q4k_shape(L_tot * ple, H),
        "model.per_layer_inputs.projection_norm.weight": (torch.bfloat16, (ple,)),
        "model.norm.weight": (torch.bfloat16, (H,)),
    }

    for L in range(L_tot):
        p = f"model.layers.{L}."
        inv[p + "input_layernorm.weight"] = (torch.bfloat16, (H,))
        inv[p + "post_attention_layernorm.weight"] = (torch.bfloat16, (H,))
        inv[p + "mlp.gate_up_proj.weight"] = q4k_shape(2 * I, H)
        inv[p + "mlp.down_proj.weight"] = q4k_shape(H, I)
        inv[p + "per_layer_input_gate.gate"] = (torch.int8, (ple, H))
        inv[p + "per_layer_input_gate.gate.scale"] = (torch.float32, (ple, H // 32))
        inv[p + "per_layer_input_gate.projection"] = (torch.int8, (H, ple))
        inv[p + "per_layer_input_gate.projection.scale"] = (torch.float32, (H, ple // 32))
        inv[p + "per_layer_input_gate.output_norm.weight"] = (torch.bfloat16, (H,))

        for site in ("self_attn_raon_mhc", "mlp_raon_mhc"):
            sp = f"{p}{site}."
            inv[sp + "phi"] = (torch.int8, (17, 4 * H))
            inv[sp + "phi.scale"] = (torch.float32, (17, (4 * H) // 32))
            inv[sp + "alpha_pre"] = (torch.float32, ())
            inv[sp + "alpha_post"] = (torch.float32, ())
            inv[sp + "b_pre"] = (torch.float32, (4,))
            inv[sp + "b_post"] = (torch.float32, (4,))
            inv[sp + "res.alpha_z"] = (torch.float32, ())
            inv[sp + "res.b_z"] = (torch.float32, (9,))
            inv[sp + "res.eta"] = (torch.float32, ())

        if L in rda_layers:
            sa = p + "self_attn."
            inv[sa + "qkvgf_a_proj.weight"] = q4k_shape(8320, H)
            inv[sa + "o_proj.weight"] = q4k_shape(H, 2048)
            inv[sa + "f_b_proj.weight"] = (torch.int8, (2048, 128))
            inv[sa + "f_b_proj.weight.scale"] = (torch.float32, (2048, 4))
            inv[sa + "b_w_proj.weight"] = (torch.bfloat16, (32, H))
            for ck in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                inv[sa + ck] = (torch.bfloat16, (2048, 4))
            inv[sa + "A_log"] = (torch.float32, (16,))
            inv[sa + "dt_bias"] = (torch.float32, (2048,))
            inv[sa + "o_norm.weight"] = (torch.bfloat16, (128,))
        elif L in mla_layers:
            sa = p + "self_attn."
            inv[sa + "qkv_a_g_proj.weight"] = q4k_shape(5248, H)
            inv[sa + "q_b_proj.weight"] = q4k_shape(6144, 512)
            inv[sa + "kv_b_proj.weight"] = q4k_shape(8192, 512)
            inv[sa + "o_proj.weight"] = q4k_shape(H, 4096)
            inv[sa + "w_uk"] = (torch.int8, (32, 128, 512))
            inv[sa + "w_uk.scale"] = (torch.float32, (32, 128, 16))
            inv[sa + "w_uv"] = (torch.int8, (32, 128, 512))
            inv[sa + "w_uv.scale"] = (torch.float32, (32, 128, 16))
            inv[sa + "q_a_layernorm.weight"] = (torch.bfloat16, (512,))
            inv[sa + "kv_a_layernorm.weight"] = (torch.bfloat16, (512,))
    return inv


class HfReader:
    def __init__(self, model_dir: Path, weight_map: dict[str, str]) -> None:
        self.model_dir = model_dir
        self.weight_map = weight_map
        self._handles: dict[str, safe_open] = {}

    def get(self, key: str) -> torch.Tensor:
        s = self.weight_map[key]
        if s not in self._handles:
            self._handles[s] = safe_open(str(self.model_dir / s), framework="pt", device="cpu")
        return self._handles[s].get_tensor(key)


def run_e2e_oracle_check(
    model_dir: Path, q4nx_path: Path, cfg: dict, oracle_dir: Path, lm_head_quant: str, ple_factor: float
) -> list[str]:
    failures: list[str] = []
    oracle_npz_path = oracle_dir / "oracle_fp32.npz"
    oracle_sum_path = oracle_dir / "summary_fp32.json"
    if not oracle_npz_path.exists() or not oracle_sum_path.exists():
        return [f"Missing oracle files in {oracle_dir}"]

    print("== [4/4] Simulated End-to-End Q4NX Forward Pass vs FP32 Oracle ==")
    oracle_npz = np.load(oracle_npz_path)
    oracle_sum = json.loads(oracle_sum_path.read_text(encoding="utf-8"))

    nx = safe_open(str(q4nx_path), framework="pt", device="cpu")
    sd: dict[str, torch.Tensor] = {}

    def dec_q4k(name: str) -> torch.Tensor:
        return torch.from_numpy(decode_q4k_npu(nx.get_tensor(name).numpy())).to(torch.bfloat16)

    def dec_q8rm(name: str, factor: float = 1.0) -> torch.Tensor:
        q = nx.get_tensor(name).numpy()
        s = nx.get_tensor(name + ".scale").numpy()
        return torch.from_numpy(decode_q8_rowmajor(q, s, scale_factor=factor)).to(torch.bfloat16)

    sd["model.embed_tokens.weight"] = dec_q8rm("model.embed_tokens.weight")
    if lm_head_quant == "q8_0":
        sd["lm_head.weight"] = torch.from_numpy(decode_q8_npu(nx.get_tensor("lm_head.weight").numpy())).to(torch.bfloat16)
    else:
        sd["lm_head.weight"] = dec_q4k("lm_head.weight")

    # Divide back folded sqrt(256) because PyTorch Raon1NanoPerLayerInputs multiplies by sqrt(256).
    sd["model.per_layer_inputs.table"] = dec_q8rm("model.per_layer_inputs.table", factor=ple_factor)
    sd["model.per_layer_inputs.embedding_projection"] = dec_q4k("model.per_layer_inputs.embedding_projection")
    sd["model.per_layer_inputs.projection_norm.weight"] = nx.get_tensor("model.per_layer_inputs.projection_norm.weight")
    sd["model.norm.weight"] = nx.get_tensor("model.norm.weight")

    num_layers = int(cfg["num_hidden_layers"])
    rda_layers = {int(x) - 1 for x in cfg["rda_config"]["rda_layers"]}
    mla_layers = {int(x) - 1 for x in cfg["rda_config"]["mla_layers"]}

    for L in range(num_layers):
        p = f"model.layers.{L}."
        sd[p + "input_layernorm.weight"] = nx.get_tensor(p + "input_layernorm.weight")
        sd[p + "post_attention_layernorm.weight"] = nx.get_tensor(p + "post_attention_layernorm.weight")

        gu = dec_q4k(p + "mlp.gate_up_proj.weight")
        sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"] = torch.split(gu, [6144, 6144], dim=0)
        sd[p + "mlp.down_proj.weight"] = dec_q4k(p + "mlp.down_proj.weight")

        sd[p + "per_layer_input_gate.gate"] = dec_q8rm(p + "per_layer_input_gate.gate")
        sd[p + "per_layer_input_gate.projection"] = dec_q8rm(p + "per_layer_input_gate.projection")
        sd[p + "per_layer_input_gate.output_norm.weight"] = nx.get_tensor(p + "per_layer_input_gate.output_norm.weight")

        for site in ("self_attn_raon_mhc", "mlp_raon_mhc"):
            sp = f"{p}{site}."
            phi = dec_q8rm(sp + "phi")
            sd[sp + "phi_pre"], sd[sp + "phi_post"], sd[sp + "res.phi_z"] = torch.split(phi, [4, 4, 9], dim=0)
            for sk in ("alpha_pre", "alpha_post", "b_pre", "b_post", "res.alpha_z", "res.b_z", "res.eta"):
                sd[sp + sk] = nx.get_tensor(sp + sk)

        if L in rda_layers:
            sa = p + "self_attn."
            qkvgf = dec_q4k(sa + "qkvgf_a_proj.weight")
            (
                sd[sa + "q_proj.weight"],
                sd[sa + "k_proj.weight"],
                sd[sa + "v_proj.weight"],
                sd[sa + "g_proj.weight"],
                sd[sa + "f_a_proj.weight"],
            ) = torch.split(qkvgf, [2048, 2048, 2048, 2048, 128], dim=0)
            sd[sa + "o_proj.weight"] = dec_q4k(sa + "o_proj.weight")
            sd[sa + "f_b_proj.weight"] = dec_q8rm(sa + "f_b_proj.weight")
            bw = nx.get_tensor(sa + "b_w_proj.weight")
            sd[sa + "b_proj.weight"], sd[sa + "rda_w_proj.weight"] = torch.split(bw, [16, 16], dim=0)
            for ck in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                sd[sa + ck] = nx.get_tensor(sa + ck)
            sd[sa + "A_log"] = nx.get_tensor(sa + "A_log")
            sd[sa + "dt_bias"] = nx.get_tensor(sa + "dt_bias")
            sd[sa + "o_norm.weight"] = nx.get_tensor(sa + "o_norm.weight")
        elif L in mla_layers:
            sa = p + "self_attn."
            qkv_ag = dec_q4k(sa + "qkv_a_g_proj.weight")[:5184, :]
            (
                sd[sa + "q_a_proj.weight"],
                sd[sa + "kv_a_proj_with_mqa.weight"],
                sd[sa + "g_proj.weight"],
            ) = torch.split(qkv_ag, [512, 576, 4096], dim=0)
            sd[sa + "q_b_proj.weight"] = dec_q4k(sa + "q_b_proj.weight")
            sd[sa + "kv_b_proj.weight"] = dec_q4k(sa + "kv_b_proj.weight")
            sd[sa + "o_proj.weight"] = dec_q4k(sa + "o_proj.weight")
            sd[sa + "q_a_layernorm.weight"] = nx.get_tensor(sa + "q_a_layernorm.weight")
            sd[sa + "kv_a_layernorm.weight"] = nx.get_tensor(sa + "kv_a_layernorm.weight")

    hf_cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    hf_cfg.dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_config(hf_cfg, trust_remote_code=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        failures.append(f"State dict mismatch: missing={missing}, unexpected={unexpected}")
        return failures
    model.to(torch.bfloat16)
    for m in model.modules():
        if hasattr(m, "A_log"):
            m.A_log.data = m.A_log.data.to(torch.float32)
        if hasattr(m, "dt_bias"):
            m.dt_bias.data = m.dt_bias.data.to(torch.float32)
        if hasattr(m, "eta"):
            m.eta.data = m.eta.data.to(torch.float32)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    input_ids = torch.from_numpy(oracle_npz["input_ids"]).long()
    captured: dict[str, np.ndarray] = {}

    def _hook_fn(name: str):
        def _h(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t.detach().float().cpu().numpy()

        return _h

    hooks = [
        model.model.embed_tokens.register_forward_hook(_hook_fn("embed_tokens")),
        model.model.per_layer_inputs.register_forward_hook(_hook_fn("per_layer_inputs")),
        model.model.layers[0].register_forward_hook(_hook_fn("layer_0_rda")),
        model.model.layers[3].register_forward_hook(_hook_fn("layer_3_mla")),
        model.model.layers[11].register_forward_hook(_hook_fn("layer_11_mla")),
        model.model.layers[23].register_forward_hook(_hook_fn("layer_23_mla")),
        model.model.norm.register_forward_hook(_hook_fn("final_norm")),
    ]
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        for h in hooks:
            h.remove()
        q4nx_logits = out.logits[0, -1].float().cpu().numpy()
        past_kv = out.past_key_values

        layer_cos = {}
        for lname in ("embed_tokens", "per_layer_inputs", "layer_0_rda", "layer_3_mla", "layer_11_mla", "layer_23_mla", "final_norm"):
            lcos = cosine_sim(captured[lname], oracle_npz[lname])
            layer_cos[lname] = lcos
            print(f"  layer {lname:<18} cos={lcos:.6f}")

        oracle_logits = oracle_npz["last_logits"].astype(np.float32)
        cos = cosine_sim(q4nx_logits, oracle_logits)
        kl = kl_divergence(oracle_logits, q4nx_logits)
        top1_oracle = int(np.argmax(oracle_logits))
        top1_q4nx = int(np.argmax(q4nx_logits))

        gen_ids = [top1_q4nx]
        eos_ids = {259202, 259200}
        cur_id = top1_q4nx
        for _ in range(23):
            if cur_id in eos_ids:
                break
            step_out = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long),
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = step_out.past_key_values
            cur_id = int(torch.argmax(step_out.logits[0, -1].float()).item())
            gen_ids.append(cur_id)
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)

    print(f"  last_logits cos vs FP32 oracle : {cos:.6f}")
    print(f"  KL(oracle || q4nx)             : {kl:.6f}")
    print(f"  top-1 token (oracle vs q4nx)   : {top1_oracle} ({tokenizer.decode([top1_oracle])!r}) vs {top1_q4nx} ({tokenizer.decode([top1_q4nx])!r})")
    print(f"  greedy output (24 tok)         : {gen_text!r}")

    if not np.isfinite(q4nx_logits).all():
        failures.append("E2E Q4NX logits contain NaN/Inf")
    if layer_cos["final_norm"] < 0.98:
        failures.append(f"E2E final_norm cosine too low: {layer_cos['final_norm']:.6f} < 0.98")
    if cos < 0.90:
        failures.append(f"E2E logit cosine too low: {cos:.6f} < 0.90")
    if kl > 0.05:
        failures.append(f"E2E KL divergence too high: {kl:.6f} > 0.05")
    if top1_oracle != top1_q4nx:
        failures.append(f"Top-1 mismatch: oracle={top1_oracle} vs q4nx={top1_q4nx}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/Raon-1-nano"))
    parser.add_argument("--q4nx", type=Path, default=Path("artifacts/Raon-1-nano-NPU2/model.q4nx"))
    parser.add_argument("--oracle-dir", type=Path, default=Path("artifacts/oracle"))
    parser.add_argument("--layers", default="0,3,11,23")
    parser.add_argument("--check-e2e", action="store_true")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    q4nx_path = args.q4nx.resolve()
    oracle_dir = args.oracle_dir.resolve()
    layers = [int(x) for x in args.layers.split(",")]

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    hf = HfReader(model_dir, index["weight_map"])

    failures: list[str] = []

    print("== [1/4] Container integrity check ==")
    header, c_errs = check_container(q4nx_path)
    failures.extend(c_errs)
    meta = header.get("__metadata__", {})
    lm_head_quant = meta.get("lm_head_quant", "q8_0")
    ple_factor = float(meta.get("ple_table_scale_factor", "16.0"))
    print(f"  header tensors={len(header) - 1}, lm_head_quant={lm_head_quant}, errors={len(c_errs)}")

    print("== [2/4] Inventory & shape/dtype audit ==")
    nx = safe_open(str(q4nx_path), framework="pt", device="cpu")
    expect = build_expected_inventory(cfg, lm_head_quant)
    have = set(nx.keys())
    want = set(expect.keys())
    for m in sorted(want - have):
        failures.append(f"Missing tensor: {m}")
    for u in sorted(have - want):
        failures.append(f"Unexpected tensor: {u}")
    for k, (exp_dt, exp_sh) in sorted(expect.items()):
        if k not in have:
            continue
        t = nx.get_tensor(k)
        if t.dtype != exp_dt or tuple(t.shape) != exp_sh:
            failures.append(f"Shape/dtype mismatch on {k}: got ({t.dtype}, {tuple(t.shape)}), expected ({exp_dt}, {exp_sh})")
    print(f"  checked {len(want)} expected tensors, inventory errors={len(failures) - len(c_errs)}")

    print("== [3/4] Exactness & quantization fidelity audit ==")
    # Check ALL FP32 & BF16 tensors bit-exactness across all 24 layers
    rda_layers = {int(x) - 1 for x in cfg["rda_config"]["rda_layers"]}
    mla_layers = {int(x) - 1 for x in cfg["rda_config"]["mla_layers"]}

    def check_exact(qname: str, ref: torch.Tensor) -> None:
        got = nx.get_tensor(qname)
        if not torch.equal(got, ref):
            diff = (got.float() - ref.float()).abs().max().item()
            failures.append(f"Non-exact tensor {qname}: maxabs={diff}")

    check_exact("model.norm.weight", hf.get("model.norm.weight").to(torch.bfloat16))
    check_exact(
        "model.per_layer_inputs.projection_norm.weight",
        hf.get("model.per_layer_inputs.projection_norm.weight").to(torch.bfloat16),
    )

    for L in range(int(cfg["num_hidden_layers"])):
        p = f"model.layers.{L}."
        check_exact(p + "input_layernorm.weight", hf.get(p + "input_layernorm.weight").to(torch.bfloat16))
        check_exact(p + "post_attention_layernorm.weight", hf.get(p + "post_attention_layernorm.weight").to(torch.bfloat16))
        check_exact(p + "per_layer_input_gate.output_norm.weight", hf.get(p + "per_layer_input_gate.output_norm.weight").to(torch.bfloat16))
        for site in ("self_attn_raon_mhc", "mlp_raon_mhc"):
            sp = f"{p}{site}."
            for sk in ("alpha_pre", "alpha_post", "b_pre", "b_post", "res.alpha_z", "res.b_z", "res.eta"):
                check_exact(sp + sk, hf.get(sp + sk).to(torch.float32))
        if L in rda_layers:
            sa = p + "self_attn."
            check_exact(sa + "A_log", hf.get(sa + "A_log").to(torch.float32))
            check_exact(sa + "dt_bias", hf.get(sa + "dt_bias").to(torch.float32))
            check_exact(sa + "o_norm.weight", hf.get(sa + "o_norm.weight").to(torch.bfloat16))
            for ck in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                check_exact(sa + ck, hf.get(sa + ck).to(torch.bfloat16))
            bw_ref = torch.cat([hf.get(sa + "b_proj.weight"), hf.get(sa + "rda_w_proj.weight")], dim=0).to(torch.bfloat16)
            check_exact(sa + "b_w_proj.weight", bw_ref)
        else:
            sa = p + "self_attn."
            check_exact(sa + "q_a_layernorm.weight", hf.get(sa + "q_a_layernorm.weight").to(torch.bfloat16))
            check_exact(sa + "kv_a_layernorm.weight", hf.get(sa + "kv_a_layernorm.weight").to(torch.bfloat16))

    # Quantized checks (model-level + selected layers)
    def check_q8rm(qname: str, ref: torch.Tensor, min_cos: float = 0.9999, factor: float = 1.0) -> None:
        dec = decode_q8_rowmajor(nx.get_tensor(qname).numpy(), nx.get_tensor(qname + ".scale").numpy(), scale_factor=factor)
        cos = cosine_sim(dec, ref.float().numpy())
        print(f"  Q8_RM  {qname:<56} cos={cos:.6f}")
        if cos < min_cos:
            failures.append(f"Low Q8_RM cosine for {qname}: {cos:.6f} < {min_cos}")

    def check_q4k(qname: str, ref: torch.Tensor, min_cos: float = 0.995, pad_rows: int = 0) -> None:
        dec = decode_q4k_npu(nx.get_tensor(qname).numpy())
        if pad_rows > 0:
            pad_max = float(np.abs(dec[-pad_rows:, :]).max())
            if pad_max != 0.0:
                failures.append(f"Non-zero padding in {qname}: maxabs={pad_max}")
            dec = dec[:-pad_rows, :]
        cos = cosine_sim(dec, ref.float().numpy())
        print(f"  Q4_K   {qname:<56} cos={cos:.6f}")
        if cos < min_cos:
            failures.append(f"Low Q4_K cosine for {qname}: {cos:.6f} < {min_cos}")

    emb_ref = hf.get("model.embed_tokens.weight")
    check_q8rm("model.embed_tokens.weight", emb_ref)
    if lm_head_quant == "q8_0":
        lm_dec = decode_q8_npu(nx.get_tensor("lm_head.weight").numpy())
        lm_cos = cosine_sim(lm_dec, emb_ref.float().numpy())
        print(f"  Q8_NPU {'lm_head.weight':<56} cos={lm_cos:.6f}")
        if lm_cos < 0.9999:
            failures.append(f"Low Q8_NPU cosine for lm_head.weight: {lm_cos:.6f}")
    else:
        check_q4k("lm_head.weight", emb_ref)

    # Sample first 4096 rows of PLE table to verify fast without allocating 6 GB
    ple_ref_sample = hf.get("model.per_layer_inputs.table")[:4096]
    ple_dec_sample = decode_q8_rowmajor(
        nx.get_tensor("model.per_layer_inputs.table")[:4096].numpy(),
        nx.get_tensor("model.per_layer_inputs.table.scale")[:4096].numpy(),
        scale_factor=ple_factor,
    )
    ple_cos = cosine_sim(ple_dec_sample, ple_ref_sample.float().numpy())
    print(f"  Q8_RM  {'model.per_layer_inputs.table[:4096]':<56} cos={ple_cos:.6f}")
    if ple_cos < 0.9999:
        failures.append(f"Low PLE table sample cosine: {ple_cos:.6f}")

    check_q4k("model.per_layer_inputs.embedding_projection", hf.get("model.per_layer_inputs.embedding_projection"))

    for L in layers:
        p = f"model.layers.{L}."
        check_q4k(
            p + "mlp.gate_up_proj.weight",
            torch.cat([hf.get(p + "mlp.gate_proj.weight"), hf.get(p + "mlp.up_proj.weight")], dim=0),
        )
        check_q4k(p + "mlp.down_proj.weight", hf.get(p + "mlp.down_proj.weight"))
        check_q8rm(p + "per_layer_input_gate.gate", hf.get(p + "per_layer_input_gate.gate"))
        check_q8rm(p + "per_layer_input_gate.projection", hf.get(p + "per_layer_input_gate.projection"))
        for site in ("self_attn_raon_mhc", "mlp_raon_mhc"):
            sp = f"{p}{site}."
            phi_ref = torch.cat([hf.get(sp + "phi_pre"), hf.get(sp + "phi_post"), hf.get(sp + "res.phi_z")], dim=0)
            check_q8rm(sp + "phi", phi_ref)
        if L in rda_layers:
            sa = p + "self_attn."
            qkvgf_ref = torch.cat(
                [
                    hf.get(sa + "q_proj.weight"),
                    hf.get(sa + "k_proj.weight"),
                    hf.get(sa + "v_proj.weight"),
                    hf.get(sa + "g_proj.weight"),
                    hf.get(sa + "f_a_proj.weight"),
                ],
                dim=0,
            )
            check_q4k(sa + "qkvgf_a_proj.weight", qkvgf_ref)
            check_q4k(sa + "o_proj.weight", hf.get(sa + "o_proj.weight"))
            check_q8rm(sa + "f_b_proj.weight", hf.get(sa + "f_b_proj.weight"))
        else:
            sa = p + "self_attn."
            qkv_ag_ref = torch.cat(
                [hf.get(sa + "q_a_proj.weight"), hf.get(sa + "kv_a_proj_with_mqa.weight"), hf.get(sa + "g_proj.weight")],
                dim=0,
            )
            check_q4k(sa + "qkv_a_g_proj.weight", qkv_ag_ref, pad_rows=64)
            check_q4k(sa + "q_b_proj.weight", hf.get(sa + "q_b_proj.weight"))
            kv_b_ref = hf.get(sa + "kv_b_proj.weight")
            check_q4k(sa + "kv_b_proj.weight", kv_b_ref)
            check_q4k(sa + "o_proj.weight", hf.get(sa + "o_proj.weight"))
            kv_b_heads = kv_b_ref.reshape(32, 256, 512)
            check_q8rm(sa + "w_uk", kv_b_heads[:, :128, :])
            check_q8rm(sa + "w_uv", kv_b_heads[:, 128:, :])

    if args.check_e2e:
        failures.extend(run_e2e_oracle_check(model_dir, q4nx_path, cfg, oracle_dir, lm_head_quant, ple_factor))

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nALL Q4NX VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
