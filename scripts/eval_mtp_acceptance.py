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


def load_ifbench_samples(
    ifbench_jsonl: Path,
    ifbench_cache: Path,
    limit: int,
) -> list[dict[str, str]]:
    samples: list[dict[str, str]] = []
    if not (ifbench_jsonl.is_file() and ifbench_cache.is_file()) or limit <= 0:
        return samples
    items_map = {
        it["item_id"]: it
        for it in json.loads(ifbench_cache.read_text(encoding="utf-8"))
    }
    with ifbench_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            content = str(r.get("content") or "").strip()
            reasoning = str(r.get("reasoning_content") or "").strip()
            if not content:
                continue
            it = items_map.get(r["id"])
            if not it:
                continue
            samples.append(
                {
                    "id": r["id"],
                    "domain": "ifbench",
                    "prompt": it["prompt"],
                    "reasoning": reasoning,
                    "content": content,
                }
            )
            if len(samples) >= limit:
                break
    return samples


class _MtpSingleLayerCache:
    """Minimal single-layer KV cache matching Raon1NanoDecoderLayer.self_attn."""

    def __init__(
        self,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
    ) -> None:
        self.key = key
        self.value = value

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del layer_idx, cache_kwargs
        if self.key is None:
            self.key = key_states
            self.value = value_states
        else:
            self.key = torch.cat([self.key, key_states], dim=2)
            self.value = torch.cat([self.value, value_states], dim=2)
        return self.key, self.value


def _run_mtp_with_cache(
    mtp: Any,
    embed_in: torch.Tensor,
    hidden_in: torch.Tensor,
    cache: _MtpSingleLayerCache,
) -> torch.Tensor:
    hidden = mtp.eh_proj(torch.cat((mtp.enorm(embed_in), mtp.hnorm(hidden_in)), dim=-1))
    stream = hidden.unsqueeze(2).expand(-1, -1, mtp.streams, -1).contiguous()
    stream = mtp.block(
        stream, attention_mask=None, token_mask=None, cache=cache, per_layer_input=None
    )
    return mtp.shared_head.norm(stream.float().mean(2).to(hidden.dtype))


def _find_pl_draft(
    prefix: list[int],
    extra_suffix: list[int],
    ngram_n: int,
    max_drafts: int,
) -> list[int]:
    if max_drafts <= 0 or len(prefix) + len(extra_suffix) < ngram_n:
        return []
    combined_tail = (prefix + extra_suffix)[-ngram_n:]
    n = len(prefix)
    # Must start at or before n - ngram_n - 1 so at least 1 token precedes the current suffix.
    for i in range(n - ngram_n - 1, -1, -1):
        match = True
        for k in range(ngram_n):
            if prefix[i + k] != combined_tail[k]:
                match = False
                break
        if match:
            start = i + ngram_n
            end = min(n, start + max_drafts)
            if start < end:
                return prefix[start:end]
    return []


def _simulate_sample_strategies(
    full_ids: list[int],
    asst_start: int,
    target_top1_list: list[int],
    gt_list: list[int],
    d1_list: list[int],
    d2_list: list[int],
    d3_list: list[int],
    p1_list: list[float],
    d1_sl_list: list[int],
    d2_sl_list: list[int],
    d3_sl_list: list[int],
    strat_acc: dict[str, dict[str, Any]],
    domain: str,
) -> None:
    del gt_list
    start_pos = max(2, asst_start)
    end_pos = len(full_ids)
    if end_pos - start_pos <= 2:
        return

    def run_one(name: str, mode: str, thresh: float = 0.0) -> None:
        pos = start_pos
        cycles = 0
        committed = 0
        accepted_drafts = 0
        mtp_steps = 0
        pl_hits = 0
        pl_accepted = 0
        m3_dispatches = 0
        m4_dispatches = 0
        while pos < end_pos:
            j = pos - 2
            drafts: list[int] = []
            used_pl = False
            prefix = full_ids[:pos]
            if mode == "mtp_k1":
                drafts = [d1_list[j]]
                mtp_steps += 1
            elif mode == "mtp_k2":
                drafts = [d1_list[j], d2_list[j]]
                mtp_steps += 2
            elif mode == "mtp_k3":
                drafts = [d1_list[j], d2_list[j], d3_list[j]]
                mtp_steps += 3
            elif mode == "mtp_k2_sl96k":
                drafts = [d1_sl_list[j], d2_sl_list[j]]
                mtp_steps += 2
            elif mode == "mtp_k3_sl96k":
                drafts = [d1_sl_list[j], d2_sl_list[j], d3_sl_list[j]]
                mtp_steps += 3
            elif mode == "mtp_k2_gated":
                if p1_list[j] >= thresh:
                    drafts = [d1_list[j], d2_list[j]]
                    mtp_steps += 2
                else:
                    drafts = [d1_list[j]]
                    mtp_steps += 1
            elif mode == "pl_n3_k3":
                drafts = _find_pl_draft(prefix, [], 3, 3)
                if drafts:
                    used_pl = True
            elif mode == "pl_n4_k3":
                drafts = _find_pl_draft(prefix, [], 4, 3)
                if drafts:
                    used_pl = True
            elif mode == "hybrid_pl_n3_else_mtp_k1":
                drafts = _find_pl_draft(prefix, [], 3, 3)
                if drafts:
                    used_pl = True
                else:
                    drafts = [d1_list[j]]
                    mtp_steps += 1
            elif mode == "hybrid_pl_n4_else_mtp_k1":
                drafts = _find_pl_draft(prefix, [], 4, 3)
                if drafts:
                    used_pl = True
                else:
                    drafts = [d1_list[j]]
                    mtp_steps += 1
            elif mode == "hybrid_pl_n3_else_mtp_k2":
                drafts = _find_pl_draft(prefix, [], 3, 3)
                if drafts:
                    used_pl = True
                else:
                    drafts = [d1_list[j], d2_list[j]]
                    mtp_steps += 2
            elif mode == "hybrid_pl_n3_else_mtp_k2_gated":
                drafts = _find_pl_draft(prefix, [], 3, 3)
                if drafts:
                    used_pl = True
                elif p1_list[j] >= thresh:
                    drafts = [d1_list[j], d2_list[j]]
                    mtp_steps += 2
                else:
                    drafts = [d1_list[j]]
                    mtp_steps += 1
            elif mode == "hybrid_pl_n4_else_mtp_k2_gated":
                drafts = _find_pl_draft(prefix, [], 4, 3)
                if drafts:
                    used_pl = True
                elif p1_list[j] >= thresh:
                    drafts = [d1_list[j], d2_list[j]]
                    mtp_steps += 2
                else:
                    drafts = [d1_list[j]]
                    mtp_steps += 1
            elif mode == "hybrid_mtp_k1_plus_pl_ext":
                d1 = d1_list[j]
                mtp_steps += 1
                ext = _find_pl_draft(prefix, [d1], 3, 2)
                if ext:
                    used_pl = True
                drafts = [d1] + ext

            if len(drafts) == 2:
                m3_dispatches += 1
            elif len(drafts) >= 3:
                m4_dispatches += 1

            # draft[idx_d] predicts full_ids[pos + idx_d] == target_top1_list[j + idx_d].
            acc = 0
            for idx_d, dt in enumerate(drafts):
                chk_j = j + idx_d
                if pos + idx_d >= end_pos or chk_j >= len(target_top1_list):
                    break
                if dt == target_top1_list[chk_j]:
                    acc += 1
                else:
                    break
            step_tok = min(1 + acc, end_pos - pos)
            cycles += 1
            committed += step_tok
            accepted_drafts += acc
            if used_pl:
                pl_hits += 1
                pl_accepted += acc
            pos += step_tok

        for bucket_name in ("overall", domain):
            b = strat_acc.setdefault(name, {}).setdefault(
                bucket_name,
                {
                    "cycles": 0,
                    "committed": 0,
                    "accepted_drafts": 0,
                    "mtp_steps": 0,
                    "pl_hits": 0,
                    "pl_accepted": 0,
                    "m3_dispatches": 0,
                    "m4_dispatches": 0,
                },
            )
            b["cycles"] += cycles
            b["committed"] += committed
            b["accepted_drafts"] += accepted_drafts
            b["mtp_steps"] += mtp_steps
            b["pl_hits"] += pl_hits
            b["pl_accepted"] += pl_accepted
            b["m3_dispatches"] += m3_dispatches
            b["m4_dispatches"] += m4_dispatches

    run_one("mtp_k1", "mtp_k1")
    run_one("mtp_k2", "mtp_k2")
    run_one("mtp_k3", "mtp_k3")
    run_one("mtp_k2_sl96k_ctx", "mtp_k2_sl96k")
    run_one("mtp_k3_sl96k_ctx", "mtp_k3_sl96k")
    for th in (0.5, 0.7, 0.8, 0.85, 0.90):
        run_one(f"mtp_k2_gated_p{int(round(th * 100))}", "mtp_k2_gated", thresh=th)
    run_one("pl_only_n3_k3", "pl_n3_k3")
    run_one("pl_only_n4_k3", "pl_n4_k3")
    run_one("hybrid_pl_n3_k3_else_mtp_k1", "hybrid_pl_n3_else_mtp_k1")
    run_one("hybrid_pl_n4_k3_else_mtp_k1", "hybrid_pl_n4_else_mtp_k1")
    run_one("hybrid_pl_n3_k3_else_mtp_k2", "hybrid_pl_n3_else_mtp_k2")
    run_one("hybrid_pl_n3_k3_else_mtp_k2_p70", "hybrid_pl_n3_else_mtp_k2_gated", thresh=0.70)
    run_one("hybrid_pl_n3_k3_else_mtp_k2_p85", "hybrid_pl_n3_else_mtp_k2_gated", thresh=0.85)
    run_one("hybrid_pl_n4_k3_else_mtp_k2_p85", "hybrid_pl_n4_else_mtp_k2_gated", thresh=0.85)
    run_one("hybrid_mtp_k1_plus_pl_ext", "hybrid_mtp_k1_plus_pl_ext")


def build_superbpe_shortlist_mask(vocab_size: int, shortlist_k: int, device: torch.device) -> torch.Tensor:
    """Build deterministic 3-band Super-BPE shortlist mask aligned to 32-row Q4NX blocks."""
    k_aligned = (shortlist_k // 1024) * 1024
    if k_aligned < 4096 or k_aligned >= vocab_size:
        return torch.ones(vocab_size, dtype=torch.bool, device=device)

    s0 = 166272  # 5196 * 32: Super-BPE Stage-2 multi-word boundary
    sp0, sp1 = 259200, min(vocab_size, 259232)  # block 8100: special/control tokens
    band_sp = max(0, sp1 - sp0)
    if k_aligned >= 98304:
        band2 = 16384
    elif k_aligned >= 81920:
        band2 = 12288
    elif k_aligned >= 49152:
        band2 = 8192
    else:
        band2 = 4096
    band2 = min(band2, max(0, sp0 - s0))
    band1 = max(0, k_aligned - band2 - band_sp)

    mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    mask[:band1] = True
    if band2 > 0:
        mask[s0 : s0 + band2] = True
    if band_sp > 0:
        mask[sp0:sp1] = True
    return mask


def eval_shortlist_variants(
    mtp_logits: torch.Tensor,
    target_top1: torch.Tensor,
    gt_tokens: torch.Tensor,
    full_ids: list[int],
    asst_start: int,
    masks: dict[int, torch.Tensor],
    variant_stats: dict[str, dict[str, int]],
) -> None:
    """Accumulate static and causal-context-overlay acceptance stats for candidate shortlists."""
    pos_list = list(range(max(2, asst_start), len(full_ids)))
    if not pos_list:
        return
    j_idx = torch.tensor([p - 2 for p in pos_list], device=mtp_logits.device)
    t1_sub = target_top1[j_idx]
    gt_sub = gt_tokens[j_idx]
    ml_sub = mtp_logits[0, j_idx, :]

    for k, m in masks.items():
        masked = ml_sub.masked_fill(~m.unsqueeze(0), -1e9)
        s_m1 = masked.argmax(dim=-1)
        s_val = masked.max(dim=-1).values

        st_key = f"k{k}_static"
        cx_key = f"k{k}_ctx_overlay"
        variant_stats[st_key]["tot"] += len(pos_list)
        variant_stats[st_key]["top1_target"] += int((s_m1 == t1_sub).sum().item())
        variant_stats[st_key]["top1_gt"] += int((s_m1 == gt_sub).sum().item())

        seen = [t for t in dict.fromkeys(full_ids[: pos_list[0]]) if not m[t].item()]
        seen_set = set(seen)
        cx_hits = 0
        cx_gt = 0
        for idx, pos in enumerate(pos_list):
            best_id = int(s_m1[idx].item())
            best_v = float(s_val[idx].item())
            if seen:
                ext_vals = ml_sub[idx, seen]
                mv, mi = ext_vals.max(dim=0)
                if float(mv.item()) > best_v:
                    best_id = seen[int(mi.item())]
            if best_id == int(t1_sub[idx].item()):
                cx_hits += 1
            if best_id == int(gt_sub[idx].item()):
                cx_gt += 1
            tok_p = full_ids[pos]
            if not m[tok_p].item() and tok_p not in seen_set:
                seen_set.add(tok_p)
                seen.append(tok_p)
        variant_stats[cx_key]["tot"] += len(pos_list)
        variant_stats[cx_key]["top1_target"] += cx_hits
        variant_stats[cx_key]["top1_gt"] += cx_gt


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
    parser.add_argument("--shortlist-k", type=int, default=0, help="Evaluate specific shortlist K (0=full vocab)")
    parser.add_argument("--sweep-shortlist", action="store_true", help="Run M9A Gate 1 shortlist sweep (32K..96K)")
    parser.add_argument("--eval-m11b-gate1", action="store_true", help="Run M11B Gate 1 (recursive k=2/3 + Prompt-Lookup)")
    parser.add_argument("--ifbench-jsonl", type=Path, default=None)
    parser.add_argument("--ifbench-cache", type=Path, default=None)
    parser.add_argument("--ifbench-limit", type=int, default=4)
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
    if args.ifbench_jsonl is not None and args.ifbench_cache is not None:
        samples.extend(
            load_ifbench_samples(args.ifbench_jsonl, args.ifbench_cache, args.ifbench_limit)
        )
    if not samples:
        raise RuntimeError("No valid conversation samples found to evaluate MTP acceptance.")

    stats: dict[str, dict[str, int]] = {
        "overall": {"tot": 0, "top1_target": 0, "top3_target": 0, "top1_gt": 0},
        "think": {"tot": 0, "top1_target": 0, "top3_target": 0, "top1_gt": 0},
        "answer": {"tot": 0, "top1_target": 0, "top3_target": 0, "top1_gt": 0},
    }
    per_sample: list[dict[str, Any]] = []
    vocab_size = int(target.lm_head.weight.shape[0])
    sweep_ks = [32768, 49152, 65536, 81920, 98304] if args.sweep_shortlist else (
        [args.shortlist_k] if args.shortlist_k > 0 else []
    )
    sl_masks = {k: build_superbpe_shortlist_mask(vocab_size, k, torch.device(device)) for k in sweep_ks}
    sl_stats: dict[str, dict[str, int]] = {}
    for k in sweep_ks:
        sl_stats[f"k{k}_static"] = {"tot": 0, "top1_target": 0, "top1_gt": 0}
        sl_stats[f"k{k}_ctx_overlay"] = {"tot": 0, "top1_target": 0, "top1_gt": 0}

    m11b_cond: dict[str, int] = {
        "positions": 0,
        "hit1": 0,
        "hit2": 0,
        "hit2_given_hit1": 0,
        "hit3_given_hit12": 0,
        "hit1_sl96k": 0,
        "hit2_sl96k_given_hit1": 0,
        "p85_pos": 0,
        "p85_hit1": 0,
        "p85_hit2_given_hit1": 0,
        "pl_n3_hits": 0,
        "pl_n3_ok1": 0,
        "pl_n3_ok2": 0,
        "pl_n3_ok3": 0,
    }
    m11b_strats: dict[str, dict[str, Any]] = {}
    mask_96k = (
        build_superbpe_shortlist_mask(vocab_size, 98304, torch.device(device))
        if args.eval_m11b_gate1
        else None
    )
    embed_weight = target.get_input_embeddings().weight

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
            if args.eval_m11b_gate1:
                mtp_cache = _MtpSingleLayerCache()
                mtp_hidden = _run_mtp_with_cache(
                    mtp, next_embeds, h_all[:, :-2, :], mtp_cache
                )
                base_k, base_v = mtp_cache.key, mtp_cache.value
            else:
                mtp_hidden = mtp(next_embeds, h_all[:, :-2, :], attention_mask=None)
                base_k = base_v = None
            mtp_logits = target.lm_head(mtp_hidden)
            mtp_top1 = mtp_logits.argmax(dim=-1)[0]
            gt_tokens = input_ids[0, 2:]
            if sl_masks:
                eval_shortlist_variants(
                    mtp_logits,
                    target_top1,
                    gt_tokens,
                    full_ids,
                    asst_start,
                    sl_masks,
                    sl_stats,
                )

            if args.eval_m11b_gate1 and base_k is not None and base_v is not None:
                pos_start_m11 = max(2, asst_start)
                seq_m2 = len(full_ids) - 2
                target_top1_cpu = target_top1.tolist()
                gt_cpu = gt_tokens.tolist()
                d1_all = mtp_top1.tolist()
                probs1 = torch.softmax(mtp_logits[0].float(), dim=-1)
                p1_all = probs1.max(dim=-1).values.tolist()

                d2_all = list(d1_all)
                d3_all = list(d1_all)
                d1_sl_all = list(d1_all)
                d2_sl_all = list(d1_all)
                d3_sl_all = list(d1_all)

                assert mask_96k is not None
                inv_mask_96k = ~mask_96k
                seen_ctx: list[int] = [
                    t for t in dict.fromkeys(full_ids[:pos_start_m11]) if not mask_96k[t].item()
                ]
                seen_ctx_set = set(seen_ctx)

                def _sl_pick(logits_vec: torch.Tensor, seen_ids: list[int]) -> int:
                    m_vec = logits_vec.masked_fill(inv_mask_96k, -1e9)
                    bv, bi = m_vec.max(dim=0)
                    best_tok = int(bi.item())
                    if seen_ids:
                        ev = logits_vec[seen_ids]
                        ev_m, ev_i = ev.max(dim=0)
                        if float(ev_m.item()) > float(bv.item()):
                            best_tok = seen_ids[int(ev_i.item())]
                    return best_tok

                for pos_m in range(pos_start_m11, len(full_ids)):
                    j = pos_m - 2
                    d1 = d1_all[j]
                    tmp_cache = _MtpSingleLayerCache(
                        key=base_k[:, :, : j + 1, :], value=base_v[:, :, : j + 1, :]
                    )
                    h2 = _run_mtp_with_cache(
                        mtp,
                        embed_weight[d1].view(1, 1, -1),
                        mtp_hidden[:, j : j + 1, :],
                        tmp_cache,
                    )
                    logits2 = target.lm_head(h2)[0, 0]
                    d2 = int(logits2.argmax().item())
                    d2_all[j] = d2

                    h3 = _run_mtp_with_cache(
                        mtp,
                        embed_weight[d2].view(1, 1, -1),
                        h2,
                        tmp_cache,
                    )
                    logits3 = target.lm_head(h3)[0, 0]
                    d3 = int(logits3.argmax().item())
                    d3_all[j] = d3

                    d1_sl = _sl_pick(mtp_logits[0, j], seen_ctx)
                    d2_sl = _sl_pick(logits2, seen_ctx)
                    d3_sl = _sl_pick(logits3, seen_ctx)
                    d1_sl_all[j] = d1_sl
                    d2_sl_all[j] = d2_sl
                    d3_sl_all[j] = d3_sl

                    tok_cur = full_ids[pos_m]
                    if not mask_96k[tok_cur].item() and tok_cur not in seen_ctx_set:
                        seen_ctx_set.add(tok_cur)
                        seen_ctx.append(tok_cur)

                    if pos_m + 2 < len(full_ids) and j + 2 < seq_m2:
                        t1 = target_top1_cpu[j]
                        t2 = target_top1_cpu[j + 1]
                        t3 = target_top1_cpu[j + 2]
                        h1_ok = d1 == t1
                        h2_ok = d2 == t2
                        h3_ok = d3 == t3
                        m11b_cond["positions"] += 1
                        m11b_cond["hit1"] += int(h1_ok)
                        m11b_cond["hit2"] += int(h2_ok)
                        if h1_ok:
                            m11b_cond["hit2_given_hit1"] += int(h2_ok)
                            if h2_ok:
                                m11b_cond["hit3_given_hit12"] += int(h3_ok)
                        if d1_sl == t1:
                            m11b_cond["hit1_sl96k"] += 1
                            if d2_sl == t2:
                                m11b_cond["hit2_sl96k_given_hit1"] += 1
                        if p1_all[j] >= 0.85:
                            m11b_cond["p85_pos"] += 1
                            if h1_ok:
                                m11b_cond["p85_hit1"] += 1
                                if h2_ok:
                                    m11b_cond["p85_hit2_given_hit1"] += 1
                        pl3 = _find_pl_draft(full_ids[:pos_m], [], 3, 3)
                        if pl3:
                            m11b_cond["pl_n3_hits"] += 1
                            if pl3[0] == t1:
                                m11b_cond["pl_n3_ok1"] += 1
                                if len(pl3) >= 2 and pl3[1] == t2:
                                    m11b_cond["pl_n3_ok2"] += 1
                                    if len(pl3) >= 3 and pl3[2] == t3:
                                        m11b_cond["pl_n3_ok3"] += 1

                _simulate_sample_strategies(
                    full_ids,
                    asst_start,
                    target_top1_cpu,
                    gt_cpu,
                    d1_all,
                    d2_all,
                    d3_all,
                    p1_all,
                    d1_sl_all,
                    d2_sl_all,
                    d3_sl_all,
                    m11b_strats,
                    s["domain"],
                )
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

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
    if sl_stats:
        base_rate = summary["stats"]["overall"]["top1_target_accept_pct"]
        summary["shortlist_gate1"] = {}
        for name, d in sl_stats.items():
            tot = max(d["tot"], 1)
            pct = round(100.0 * d["top1_target"] / tot, 2)
            summary["shortlist_gate1"][name] = {
                "tokens": d["tot"],
                "top1_target_accept_pct": pct,
                "delta_pp": round(pct - base_rate, 2),
                "top1_gt_match_pct": round(100.0 * d["top1_gt"] / tot, 2),
            }
    if args.eval_m11b_gate1:
        pos_n = max(m11b_cond["positions"], 1)
        h1_n = max(m11b_cond["hit1"], 1)
        h12_n = max(m11b_cond["hit2_given_hit1"], 1)
        h1_sl_n = max(m11b_cond["hit1_sl96k"], 1)
        m11b_out: dict[str, Any] = {
            "conditional": {
                "positions": m11b_cond["positions"],
                "P_hit1_pct": round(100.0 * m11b_cond["hit1"] / pos_n, 2),
                "P_hit2_uncond_pct": round(100.0 * m11b_cond["hit2"] / pos_n, 2),
                "P_hit2_given_hit1_pct": round(100.0 * m11b_cond["hit2_given_hit1"] / h1_n, 2),
                "P_hit3_given_hit12_pct": round(100.0 * m11b_cond["hit3_given_hit12"] / h12_n, 2),
                "P_hit1_sl96k_pct": round(100.0 * m11b_cond["hit1_sl96k"] / pos_n, 2),
                "P_hit2_sl96k_given_hit1_pct": round(100.0 * m11b_cond["hit2_sl96k_given_hit1"] / h1_sl_n, 2),
                "P_p85_hit1_pct": round(100.0 * m11b_cond["p85_hit1"] / max(m11b_cond["p85_pos"], 1), 2),
                "P_p85_hit2_given_hit1_pct": round(100.0 * m11b_cond["p85_hit2_given_hit1"] / max(m11b_cond["p85_hit1"], 1), 2),
                "pl_n3_rate_pct": round(100.0 * m11b_cond["pl_n3_hits"] / pos_n, 2),
                "pl_n3_ok1_pct": round(100.0 * m11b_cond["pl_n3_ok1"] / max(m11b_cond["pl_n3_hits"], 1), 2),
                "pl_n3_ok2_pct": round(100.0 * m11b_cond["pl_n3_ok2"] / max(m11b_cond["pl_n3_hits"], 1), 2),
                "pl_n3_ok3_pct": round(100.0 * m11b_cond["pl_n3_ok3"] / max(m11b_cond["pl_n3_hits"], 1), 2),
            },
            "strategies": {},
        }
        base_cyc_tps = None
        for s_name, buckets in m11b_strats.items():
            m11b_out["strategies"][s_name] = {}
            for b_name, st in buckets.items():
                cyc = max(st["cycles"], 1)
                e_tok = st["committed"] / cyc
                mtp_c = st["mtp_steps"] / cyc
                r_m3 = st["m3_dispatches"] / cyc
                r_m4 = st["m4_dispatches"] / cyc
                # Hardware decode cost estimate (ms/cycle @ Default ~52 tok/s baseline)
                cyc_ms = 33.35 + mtp_c * 3.25 + r_m3 * 9.5 + r_m4 * 16.5
                est_tps = (e_tok * 1000.0) / cyc_ms
                if s_name == "mtp_k1" and b_name == "overall":
                    base_cyc_tps = est_tps
                m11b_out["strategies"][s_name][b_name] = {
                    "cycles": st["cycles"],
                    "committed_tokens": st["committed"],
                    "E_tokens_per_cycle": round(e_tok, 4),
                    "avg_mtp_steps_per_cycle": round(mtp_c, 4),
                    "pl_trigger_pct": round(100.0 * st["pl_hits"] / cyc, 2),
                    "pl_accepted_per_hit": round(st["pl_accepted"] / max(st["pl_hits"], 1), 3),
                    "est_cyc_ms": round(cyc_ms, 2),
                    "est_tps": round(est_tps, 2),
                }
        if base_cyc_tps:
            for s_name, buckets in m11b_out["strategies"].items():
                if "overall" in buckets:
                    buckets["overall"]["est_speedup_vs_k1"] = round(
                        buckets["overall"]["est_tps"] / base_cyc_tps, 3
                    )
        summary["m11b_gate1"] = m11b_out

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
    if "shortlist_gate1" in summary:
        print("=== M9A SHORTLIST GATE 1 ===", flush=True)
        for name, info in summary["shortlist_gate1"].items():
            print(
                f"  {name:18s}: accept={info['top1_target_accept_pct']:.2f}% "
                f"(delta={info['delta_pp']:+.2f} pp, gt={info['top1_gt_match_pct']:.2f}%)",
                flush=True,
            )
    if "m11b_gate1" in summary:
        c = summary["m11b_gate1"]["conditional"]
        print("=== M11B GATE 1 CONDITIONAL ACCEPTANCE ===", flush=True)
        print(
            f"  pos={c['positions']} | P(hit1)={c['P_hit1_pct']:.2f}% | "
            f"P(hit2|hit1)={c['P_hit2_given_hit1_pct']:.2f}% | "
            f"P(hit3|hit1,2)={c['P_hit3_given_hit12_pct']:.2f}% | "
            f"p>=0.85 hit1={c['P_p85_hit1_pct']:.2f}% hit2|1={c['P_p85_hit2_given_hit1_pct']:.2f}%",
            flush=True,
        )
        print(
            f"  sl96k: hit1={c['P_hit1_sl96k_pct']:.2f}% hit2|1={c['P_hit2_sl96k_given_hit1_pct']:.2f}% | "
            f"PL(n=3): trig={c['pl_n3_rate_pct']:.2f}% ok1={c['pl_n3_ok1_pct']:.2f}% "
            f"ok2={c['pl_n3_ok2_pct']:.2f}% ok3={c['pl_n3_ok3_pct']:.2f}%",
            flush=True,
        )
        print("=== M11B GATE 1 STRATEGY MATRIX (E[tok/cycle] & est_tok/s) ===", flush=True)
        for s_name, buckets in summary["m11b_gate1"]["strategies"].items():
            ov_s = buckets.get("overall", {})
            clk_s = buckets.get("click_korean", {})
            npc_s = buckets.get("rpg_npc_korean", {})
            ifb_s = buckets.get("ifbench", {})
            print(
                f"  {s_name:32s}: E={ov_s.get('E_tokens_per_cycle', 0):.4f} "
                f"(mtp={ov_s.get('avg_mtp_steps_per_cycle', 0):.2f}, pl={ov_s.get('pl_trigger_pct', 0):.1f}%, "
                f"est={ov_s.get('est_tps', 0):.2f}tok/s x{ov_s.get('est_speedup_vs_k1', 1.0):.3f}) | "
                f"clk={clk_s.get('E_tokens_per_cycle', 0):.3f} "
                f"npc={npc_s.get('E_tokens_per_cycle', 0):.3f} "
                f"ifb={ifb_s.get('E_tokens_per_cycle', 0):.3f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
