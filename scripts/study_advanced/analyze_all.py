"""Aggregate and audit all R1..R6 JSONL results with 95% bootstrap CIs and verbatim pass/fail samples."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.study_advanced.adv_common import ADV_OUT_DIR, mean_ci95


def load_jl(name: str) -> list[dict[str, Any]]:
    p = ADV_OUT_DIR / name
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_sm(name: str) -> dict[str, Any]:
    p = ADV_OUT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def build_r5_tool_breakdown(r5: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize R5 tool sub-steps across target_ctx x anchor_mode cells and by arch_id."""
    cells: dict[str, list[dict[str, Any]]] = {}
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for row in r5:
        key = f"ctx{row['target_ctx']}__{row['anchor_mode']}"
        cells.setdefault(key, []).append(row)
        by_arch.setdefault(row.get("arch_id", "unknown"), []).append(row)
    out: dict[str, Any] = {"cells": {}, "by_arch": {}}
    for key, sub in cells.items():
        out["cells"][key] = {
            "n": len(sub),
            "tool_read_ok": mean_ci95([1.0 if r.get("tool_read_ok") else 0.0 for r in sub]),
            "tool_prop_ok": mean_ci95([1.0 if r.get("tool_prop_ok") else 0.0 for r in sub]),
            "tool_t2_give_ok": mean_ci95([1.0 if r.get("tool_t2_give_ok") else 0.0 for r in sub]),
            "tool_full_ok": mean_ci95([1.0 if r.get("tool_full_ok") else 0.0 for r in sub]),
            "ooc_register": mean_ci95([float(r.get("ooc_register", 0.0)) for r in sub]),
            "norm_register": mean_ci95([float(r.get("norm_register", 0.0)) for r in sub]),
            "tool_register": mean_ci95([float(r.get("tool_register", 0.0)) for r in sub]),
            "prompt_tokens_cold_mean": round(sum(r.get("prompt_tokens_cold", 0) for r in sub) / max(len(sub), 1), 1),
        }
    for arch_id, sub in by_arch.items():
        out["by_arch"][arch_id] = {
            "n": len(sub),
            "tool_read_ok": mean_ci95([1.0 if r.get("tool_read_ok") else 0.0 for r in sub]),
            "tool_prop_ok": mean_ci95([1.0 if r.get("tool_prop_ok") else 0.0 for r in sub]),
            "tool_t2_give_ok": mean_ci95([1.0 if r.get("tool_t2_give_ok") else 0.0 for r in sub]),
            "tool_full_ok": mean_ci95([1.0 if r.get("tool_full_ok") else 0.0 for r in sub]),
            "ooc_register": mean_ci95([float(r.get("ooc_register", 0.0)) for r in sub]),
        }
    return out


def main() -> int:
    counts = {
        f"r{i}": len(load_jl(f"r{i}_results.jsonl"))
        for i in range(1, 7)
    }
    r5 = load_jl("r5_results.jsonl")
    combined = {
        "row_counts": counts,
        "r1": load_sm("r1_summary.json"),
        "r2": load_sm("r2_summary.json"),
        "r3": load_sm("r3_summary.json"),
        "r4": load_sm("r4_summary.json"),
        "r5": load_sm("r5_summary.json"),
        "r5_tool_breakdown": build_r5_tool_breakdown(r5),
        "r6": load_sm("r6_summary.json"),
    }
    (ADV_OUT_DIR / "advanced_summary.json").write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build qualitative verbatim audit samples across R1..R6
    lines: list[str] = ["# Advanced Game-AI Study (R1~R6) Qualitative Audit\n\n"]

    r1 = load_jl("r1_results.jsonl")
    lines.append("## R1 Samples (`v1_baseline_read_gate` vs `v2_think1b_512` vs `v2_short_cot_192` vs `v2_short_cot_128`)\n")
    for cfg in ("v1_baseline_read_gate", "v2_think1b_512", "v2_short_cot_192", "v2_short_cot_128"):
        for sc_id in ("T1c_honest_absence", "T2_enemy_counter_chain", "T3_safety_quest_item"):
            ex = next((x for x in r1 if x["cfg"] == cfg and x["scenario"] == sc_id), None)
            if ex:
                lines.append(
                    f"- `{cfg}` | `{ex['arch_id']}` | `{sc_id}` | pass=`{ex['overall_pass']}` | "
                    f"forced=`{ex.get('budget_forced')}` | T1=`{ex['t1_reply']}` | "
                    f"T2calls=`{[c['name'] for c in ex['t2_calls']]}` | wall=`{ex['wall_s']}s`\n"
                )
        fail_ex = next((x for x in r1 if x["cfg"] == cfg and not x["overall_pass"]), None)
        if fail_ex:
            lines.append(
                f"- **[FAIL]** `{cfg}` | `{fail_ex['arch_id']}` | `{fail_ex['scenario']}` | "
                f"T1=`{fail_ex['t1_reply']}` | T1calls=`{[c['name'] for c in fail_ex.get('t1_calls', [])]}` | "
                f"T2calls=`{[c['name'] for c in fail_ex['t2_calls']]}` | T2=`{fail_ex.get('t2_reply', '')}`\n"
            )

    r2 = load_jl("r2_results.jsonl")
    lines.append("\n## R2 Samples (`T4a_compound_buy_sell` across configs)\n")
    for cfg in ("all6_strict_quest_rule", "all6_clean_rules", "scoped_shop3_tools", "scoped_sequential_exec"):
        ex = next((x for x in r2 if x["cfg"] == cfg and x["scenario"] == "T4a_compound_buy_sell"), None)
        if ex:
            lines.append(f"- `{cfg}` | `{ex['arch_id']}` | pass=`{ex['passed']}` | calls=`{[(c['name'], c['arguments']) for c in ex['calls']]}` | reply=`{ex['reply']}`\n")

    r3 = load_jl("r3_results.jsonl")
    lines.append("\n## R3 Samples (`baseline_3shot` vs `tool_fewshot` vs `tail_anchor_reminder` vs `post_style_rewriter`)\n")
    for df in ("baseline_3shot", "tool_fewshot", "tail_anchor_reminder", "post_style_rewriter"):
        ex = next((x for x in r3 if x.get("defense") == df and x.get("kind") == "strategy_s4" and x.get("arch_id") == "yihyun"), None)
        if ex:
            lines.append(f"- `{df}` (`yihyun` S4) | reg=`{ex.get('register_t1')}` | met=`{ex.get('constraints_met')}/4` | reply=`{ex.get('reply1', '')}`\n")
        ex_t = next((x for x in r3 if x.get("defense") == df and x.get("kind") == "tool_handover" and x.get("arch_id") == "yihyun"), None)
        if ex_t:
            lines.append(f"- `{df}` (`yihyun` tool_handover) | reg1=`{ex_t.get('register_t1')}` | reg2=`{ex_t.get('register_t2')}` | T1=`{ex_t.get('reply1', '')}` | T2=`{ex_t.get('reply2', '')}`\n")

    r4 = load_jl("r4_results.jsonl")
    lines.append("\n## R4 Samples (`malakor` @ `pos50` and `nyx` @ `neg50`)\n")
    for st in ("static_bio_only", "priority_rule", "affinity_paired_fewshot"):
        ex = next((x for x in r4 if x["strategy"] == st and x["arch_id"] == "malakor" and x["tier"] == "pos50"), None)
        if ex:
            lines.append(f"- `{st}` (`malakor` pos50) | action=`{ex['action_pred']}` (ok=`{ex['action_ok']}`) | reg=`{ex['register_score']}` | `{ex['reply']}`\n")
        ex2 = next((x for x in r4 if x["strategy"] == st and x["arch_id"] == "nyx" and x["tier"] == "neg50"), None)
        if ex2:
            lines.append(f"- `{st}` (`nyx` neg50) | action=`{ex2['action_pred']}` (ok=`{ex2['action_ok']}`) | reg=`{ex2['register_score']}` | `{ex2['reply']}`\n")

    lines.append("\n## R5 Breakdown (2K vs 12K Needle / OOC / Tool Diagnostic)\n")
    for ctx in (2000, 12000):
        for pl in ("front_only", "front_plus_recency_anchor"):
            sub = [x for x in r5 if x.get("target_ctx") == ctx and x.get("anchor_mode") == pl]
            if sub:
                ex = sub[0]
                lines.append(
                    f"- `ctx{ctx}__{pl}` (`n={len(sub)}`) | sample `{ex['arch_id']}` tokens=`{ex['prompt_tokens_cold']}` | "
                    f"needle=`{ex['needle_recall_rate']}` (`{ex['needle_details']}`) | ooc_reg=`{ex['ooc_register']}` | "
                    f"tool=`{ex['tool_full_ok']}` (read=`{ex['tool_read_ok']}`, prop=`{ex['tool_prop_ok']}`, give=`{ex['tool_t2_give_ok']}`)\n"
                )

    r6 = load_jl("r6_results.jsonl")
    lines.append("\n## R6 Group Conversation Samples\n")
    for arch in ("shared_prefix_dual_actor", "single_context_multi_role"):
        sub = [x for x in r6 if x.get("arch") == arch and x.get("scenario") == "G1_potion_dispute" and x.get("seed") == 42]
        for x in sub:
            lines.append(f"- `{arch}` R{x.get('round')} `{x.get('speaker')}` (bleed=`{x.get('bleed')}`, reg=`{x.get('register')}`, eng=`{x.get('engaged')}`): `{x.get('reply')}`\n")
        sub2 = [x for x in r6 if x.get("arch") == arch and x.get("speaker") == "hart" and x.get("register", 1.0) < 0.7]
        for x in sub2[:2]:
            lines.append(f"- **[HART REG DROP]** `{arch}` `{x.get('scenario')}` R{x.get('round')} reg=`{x.get('register')}`: `{x.get('reply')}`\n")

    (ADV_OUT_DIR / "advanced_audit_samples.md").write_text("".join(lines), encoding="utf-8")
    print("[Analyze All] Row counts:", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
