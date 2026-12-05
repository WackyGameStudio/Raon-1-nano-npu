"""Offline M7 Gate 1: Measure SFT-trained Raon1NanoMTP k=1 acceptance vs RL target."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch


def load_assistant_samples(
    click_jsonl: Path,
    click_cache: Path,
    npc_jsonl: Path | None,
    limit: int,
) -> list[dict[str, str]]:
    samples: list[dict[str, str]] = []
    if click_jsonl.is_file() and click_cache.is_file():
        items_map = {
            it["item_id"]: it
            for it in json.loads(click_cache.read_text(encoding="utf-8"))
        }
        with click_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                content = str(r.get("content") or "").strip()
                reasoning = str(r.get("reasoning_content") or "").strip()
                if not content or not reasoning or r.get("finish_reason") != "stop":
                    continue
                it = items_map.get(r["id"])
                if not it:
                    continue
                samples.append(
                    {
                        "id": r["id"],
                        "domain": "click_korean",
                        "prompt": it["prompt"],
                        "reasoning": reasoning,
                        "content": content,
                    }
                )
                if len(samples) >= limit:
                    break

    if npc_jsonl is not None and npc_jsonl.is_file():
        with npc_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("mode") != "unconstrained":
                    continue
                content = str(r.get("content") or "").strip()
                reasoning = str(r.get("reasoning_content") or "").strip()
                if not content:
                    continue
                samples.append(
                    {
                        "id": f"npc:{r['turn_id']}",
                        "domain": "rpg_npc_korean",
                        "prompt": r["prompt"],
                        "reasoning": reasoning,
                        "content": content,
                    }
                )
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure SFT Raon1NanoMTP k=1 acceptance rate on RL target."
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models/Raon-1-nano"))
    parser.add_argument(
        "--mtp-weights", type=Path, default=Path("models/Raon-1-nano/mtp/model.safetensors")
    )
    parser.add_argument("--click-jsonl", type=Path, default=Path("artifacts/eval_v202/click.jsonl"))
    parser.add_argument(
        "--click-cache",
        type=Path,
        default=Path("artifacts/eval_v202/_cache_click_lim100_seed42.json"),
    )
    parser.add_argument("--npc-jsonl", type=Path, default=Path("artifacts/eval_m6c_npc/npc_bench.jsonl"))
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/eval_m7_mtp/acceptance.json"))
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "auto":
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info(0)
            device = "cuda" if free_bytes >= 8 * (1024**3) else "cpu"
        else:
            device = "cpu"
    else:
        device = args.device

    print(f"[mtp-eval] Loading target BF16 model + MTP 54.8M on device={device}...", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    target = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    ).eval()
    mtp = target.load_mtp(str(args.mtp_weights))
    print(f"[mtp-eval] Loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    samples = load_assistant_samples(
        args.click_jsonl,
        args.click_cache,
        args.npc_jsonl if args.npc_jsonl.is_file() else None,
        args.limit,
    )
    if not samples:
        raise RuntimeError("No valid conversation samples found to evaluate MTP acceptance.")

    stats: dict[str, dict[str, int]] = {
        "overall": {"tot": 0, "top1_target": 0, "top3_target": 0, "top1_gt": 0},
        "think": {"tot": 0, "top1_target": 0, "top3_target": 0, "top1_gt": 0},
        "answer": {"tot": 0, "top1_target": 0, "top3_target": 0, "top1_gt": 0},
    }
    per_sample: list[dict[str, Any]] = []

    with torch.no_grad():
        for idx, s in enumerate(samples, 1):
            prompt_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": s["prompt"]}],
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=True,
            )
            if hasattr(prompt_ids, "get"):
                prompt_ids = prompt_ids["input_ids"]
            if prompt_ids and isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]

            think_text = (s["reasoning"] + "\n</think>\n\n") if s["reasoning"] else "</think>\n\n"
            think_ids = tokenizer.encode(think_text, add_special_tokens=False)
            ans_ids = tokenizer.encode(s["content"], add_special_tokens=False)

            full_ids = (prompt_ids + think_ids + ans_ids)[: args.max_seq_len]
            if len(full_ids) <= len(prompt_ids) + 4:
                continue

            asst_start = len(prompt_ids)
            ans_start = min(len(prompt_ids) + len(think_ids), len(full_ids))

            input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            ts = time.perf_counter()
            base_out = target.model(input_ids=input_ids, use_cache=False, return_dict=True)
            h_all = base_out.last_hidden_state  # [1, L, 1536]

            # Positions pred_idx = 2 .. L-1:
            # Target uses h_all[:, 1:-1, :] -> predicts input_ids[:, 2:]
            # MTP pairs h_all[:, :-2, :] (pos i) with embed(input_ids[:, 1:-1]) (pos i+1) -> predicts pos i+2
            target_logits = target.lm_head(h_all[:, 1:-1, :])
            target_top1 = target_logits.argmax(dim=-1)[0]
            target_top3 = target_logits.topk(3, dim=-1).indices[0]

            next_embeds = target.get_input_embeddings()(input_ids[:, 1:-1])
            mtp_hidden = mtp(next_embeds, h_all[:, :-2, :], attention_mask=None)
            mtp_logits = target.lm_head(mtp_hidden)
            mtp_top1 = mtp_logits.argmax(dim=-1)[0]
            gt_tokens = input_ids[0, 2:]

            # Compare only assistant tokens (position k = 2..L-1 corresponds to idx k-2 in sliced arrays)
            s_tot = 0
            s_hit = 0
            s_think_tot = 0
            s_think_hit = 0
            s_ans_tot = 0
            s_ans_hit = 0
            for pos in range(max(2, asst_start), len(full_ids)):
                j = pos - 2
                m1 = int(mtp_top1[j].item())
                t1 = int(target_top1[j].item())
                in_top3 = int(m1 in target_top3[j].tolist())
                gt_match = int(m1 == int(gt_tokens[j].item()))
                hit1 = int(m1 == t1)

                stats["overall"]["tot"] += 1
                stats["overall"]["top1_target"] += hit1
                stats["overall"]["top3_target"] += in_top3
                stats["overall"]["top1_gt"] += gt_match
                s_tot += 1
                s_hit += hit1

                bucket = "think" if pos < ans_start else "answer"
                stats[bucket]["tot"] += 1
                stats[bucket]["top1_target"] += hit1
                stats[bucket]["top3_target"] += in_top3
                stats[bucket]["top1_gt"] += gt_match
                if bucket == "think":
                    s_think_tot += 1
                    s_think_hit += hit1
                else:
                    s_ans_tot += 1
                    s_ans_hit += hit1

            el = time.perf_counter() - ts
            rate = (100.0 * s_hit / s_tot) if s_tot else 0.0
            print(
                f"[{idx}/{len(samples)}] {s['id']} ({s['domain']}) seq={len(full_ids)} "
                f"asst_tok={s_tot} accept_top1={rate:.1f}% "
                f"(think={100.0*s_think_hit/max(s_think_tot,1):.1f}%, "
                f"ans={100.0*s_ans_hit/max(s_ans_tot,1):.1f}%) ({el:.1f}s)",
                flush=True,
            )
            per_sample.append(
                {
                    "id": s["id"],
                    "domain": s["domain"],
                    "seq_len": len(full_ids),
                    "asst_tokens": s_tot,
                    "top1_accept_pct": round(rate, 2),
                    "think_tokens": s_think_tot,
                    "think_accept_pct": round(100.0 * s_think_hit / max(s_think_tot, 1), 2),
                    "ans_tokens": s_ans_tot,
                    "ans_accept_pct": round(100.0 * s_ans_hit / max(s_ans_tot, 1), 2),
                }
            )

    summary: dict[str, Any] = {"device": device, "samples": len(per_sample), "stats": {}}
    for k, d in stats.items():
        tot = max(d["tot"], 1)
        summary["stats"][k] = {
            "tokens": d["tot"],
            "top1_target_accept_pct": round(100.0 * d["top1_target"] / tot, 2),
            "top3_target_hit_pct": round(100.0 * d["top3_target"] / tot, 2),
            "top1_gt_match_pct": round(100.0 * d["top1_gt"] / tot, 2),
        }
    summary["per_sample"] = per_sample

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    ov = summary["stats"]["overall"]
    th = summary["stats"]["think"]
    an = summary["stats"]["answer"]
    print(
        f"=== M7 GATE 1 RESULT: overall_top1={ov['top1_target_accept_pct']:.2f}% (top3={ov['top3_target_hit_pct']:.2f}%, n={ov['tokens']}) | "
        f"think={th['top1_target_accept_pct']:.2f}% (n={th['tokens']}) | "
        f"answer={an['top1_target_accept_pct']:.2f}% (n={an['tokens']}) ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
