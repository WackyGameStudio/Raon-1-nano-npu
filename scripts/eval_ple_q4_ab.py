"""Compare BF16 vs Q8_0 vs Q4_0 PLE table quantization on CLIcK-100 logits & accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from q4nx_packing import (
    GROUP,
    decode_q4_rowmajor,
    decode_q8_rowmajor,
    quantize_q4_rowmajor,
    quantize_q8_rowmajor,
)


def _dequantize_table_q8_inplace(src_cpu: torch.Tensor, dst_param: torch.Tensor, dev: str, scale_factor: float) -> float:
    rows = src_cpu.shape[0]
    dot = 0.0
    na = 0.0
    nb = 0.0
    with torch.no_grad():
        for start in range(0, rows, 8192):
            end = min(start + 8192, rows)
            blk = src_cpu[start:end]
            q, s = quantize_q8_rowmajor(blk, scale_factor=scale_factor, chunk_rows=8192, device=dev)
            dec = torch.from_numpy(decode_q8_rowmajor(q.numpy(), s.numpy(), scale_factor=scale_factor))
            a = blk.float()
            dot += float((a * dec).sum(dtype=torch.float64))
            na += float((a * a).sum(dtype=torch.float64))
            nb += float((dec * dec).sum(dtype=torch.float64))
            dst_param[start:end].copy_(dec.to(dst_param.dtype), non_blocking=False)
    return dot / ((na * nb) ** 0.5) if (na > 0 and nb > 0) else 0.0


def _dequantize_table_q4_inplace(src_cpu: torch.Tensor, dst_param: torch.Tensor, dev: str, scale_factor: float) -> float:
    rows = src_cpu.shape[0]
    dot = 0.0
    na = 0.0
    nb = 0.0
    with torch.no_grad():
        for start in range(0, rows, 8192):
            end = min(start + 8192, rows)
            blk = src_cpu[start:end]
            q, s = quantize_q4_rowmajor(blk, scale_factor=scale_factor, chunk_rows=8192, device=dev)
            dec = torch.from_numpy(
                decode_q4_rowmajor(q.numpy(), s.view(torch.uint16).numpy(), scale_factor=scale_factor)
            )
            a = blk.float()
            dot += float((a * dec).sum(dtype=torch.float64))
            na += float((a * a).sum(dtype=torch.float64))
            nb += float((dec * dec).sum(dtype=torch.float64))
            dst_param[start:end].copy_(dec.to(dst_param.dtype), non_blocking=False)
    return dot / ((na * nb) ** 0.5) if (na > 0 and nb > 0) else 0.0


def _eval_mode(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    dev: str,
    bf16_ref_logits: list[torch.Tensor] | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    letter_ids = {L: tokenizer.encode(L, add_special_tokens=False)[0] for L in "ABCDE"}
    correct = 0
    top1_agree = 0
    choice_agree = 0
    cos_list: list[float] = []
    kl_list: list[float] = []
    captured_logits: list[torch.Tensor] = []

    with torch.inference_mode():
        for idx, it in enumerate(items):
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            ) + "<think>\n</think>\n\n\\boxed{"
            ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            out = model(input_ids=inp, use_cache=False)
            next_logits = out.logits[0, -1].float().cpu()

            valid = str(it.get("valid_letters") or "ABCD")
            scores = {L: float(next_logits[letter_ids[L]].item()) for L in valid}
            pred = max(scores.items(), key=lambda kv: kv[1])[0]
            if pred == it["gold"]:
                correct += 1

            if bf16_ref_logits is None:
                captured_logits.append(next_logits)
            else:
                ref = bf16_ref_logits[idx]
                cos = float(F.cosine_similarity(next_logits.unsqueeze(0), ref.unsqueeze(0)).item())
                cos_list.append(cos)
                p_ref = F.softmax(ref, dim=-1)
                log_q = F.log_softmax(next_logits, dim=-1)
                log_p = F.log_softmax(ref, dim=-1)
                kl = float((p_ref * (log_p - log_q)).sum().item())
                kl_list.append(kl)
                if int(next_logits.argmax().item()) == int(ref.argmax().item()):
                    top1_agree += 1
                ref_scores = {L: float(ref[letter_ids[L]].item()) for L in valid}
                ref_pred = max(ref_scores.items(), key=lambda kv: kv[1])[0]
                if pred == ref_pred:
                    choice_agree += 1

    n = len(items)
    metrics: dict[str, Any] = {
        "items": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 2),
    }
    if bf16_ref_logits is not None:
        metrics.update(
            {
                "mean_logit_cos_vs_bf16": round(float(np.mean(cos_list)), 6),
                "min_logit_cos_vs_bf16": round(float(np.min(cos_list)), 6),
                "mean_kl_vs_bf16": round(float(np.mean(kl_list)), 6),
                "vocab_top1_agree_pct": round(100.0 * top1_agree / n, 2),
                "mcq_choice_agree_pct": round(100.0 * choice_agree / n, 2),
            }
        )
    return metrics, captured_logits


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/Raon-1-nano"))
    parser.add_argument("--click-cache", type=Path, default=Path("artifacts/eval_v202/_cache_click_lim100_seed42.json"))
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/eval_m11c_pleq4/click100_ple_ab.json"))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    t0 = time.perf_counter()
    items = json.loads(args.click_cache.read_text(encoding="utf-8"))[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(dev)
    model.eval()

    ple_param = model.model.per_layer_inputs.table.data
    ple_cpu = ple_param.detach().cpu().clone()
    scale_factor = float(model.config.per_layer_embedding_dim ** 0.5)

    print(f"[1/3] Evaluating BF16 PLE baseline on {len(items)} CLIcK items ({dev})...", flush=True)
    bf16_metrics, ref_logits = _eval_mode(model, tokenizer, items, dev, None)
    print(f"  BF16: acc={bf16_metrics['accuracy_pct']:.2f}% ({bf16_metrics['correct']}/{len(items)})", flush=True)

    print("[2/3] Evaluating Q8_0 row-major PLE...", flush=True)
    q8_tbl_cos = _dequantize_table_q8_inplace(ple_cpu, ple_param, dev, scale_factor)
    q8_metrics, _ = _eval_mode(model, tokenizer, items, dev, ref_logits)
    q8_metrics["ple_table_cos"] = round(q8_tbl_cos, 6)
    print(
        f"  Q8_0: table_cos={q8_tbl_cos:.6f} acc={q8_metrics['accuracy_pct']:.2f}% "
        f"mcq_agree={q8_metrics['mcq_choice_agree_pct']:.2f}% "
        f"logit_cos={q8_metrics['mean_logit_cos_vs_bf16']:.6f}",
        flush=True,
    )

    print("[3/3] Evaluating Q4_0 row-major PLE...", flush=True)
    q4_tbl_cos = _dequantize_table_q4_inplace(ple_cpu, ple_param, dev, scale_factor)
    q4_metrics, _ = _eval_mode(model, tokenizer, items, dev, ref_logits)
    q4_metrics["ple_table_cos"] = round(q4_tbl_cos, 6)
    print(
        f"  Q4_0: table_cos={q4_tbl_cos:.6f} acc={q4_metrics['accuracy_pct']:.2f}% "
        f"mcq_agree={q4_metrics['mcq_choice_agree_pct']:.2f}% "
        f"logit_cos={q4_metrics['mean_logit_cos_vs_bf16']:.6f}",
        flush=True,
    )

    out_payload = {
        "device": dev,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bf16": bf16_metrics,
        "q8_0": q8_metrics,
        "q4_0": q4_metrics,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved {args.out_json} in {out_payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
