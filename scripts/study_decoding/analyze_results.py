"""Phase 4: Statistical validation, seed variance/CIs, failure audit & Markdown dump for docs/09."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STUDY_DIR = REPO_ROOT / "artifacts" / "study_decoding"


def load_jsonl(name: str) -> list[dict[str, Any]]:
    path = STUDY_DIR / name
    if not path.is_file():
        return []
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def mean_ci95(vals: list[float]) -> tuple[float, float, float]:
    if not vals:
        return (0.0, 0.0, 0.0)
    m = statistics.mean(vals)
    if len(vals) == 1:
        return (round(m, 3), round(m, 3), round(m, 3))
    rng = random.Random(42)
    boots = []
    n = len(vals)
    for _ in range(1000):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.mean(sample))
    boots.sort()
    return (round(m, 3), round(boots[25], 3), round(boots[975], 3))


def main() -> int:
    p1 = load_jsonl("phase1_ablation.jsonl")
    p2 = load_jsonl("phase2_dialogue_sweep.jsonl")
    p3 = load_jsonl("phase3_tools_strategy.jsonl")

    report: dict[str, Any] = {
        "row_counts": {"phase1": len(p1), "phase2": len(p2), "phase3": len(p3)},
        "phase1_ci": {},
        "phase2_pareto": {},
        "phase3_audit": {},
        "phase3b_strategy": {},
        "phase3c_combat": {},
    }

    # Phase 1A factorial decomposition (Prompt vs Decoding)
    p1a = [r for r in p1 if r["exp"] == "1A"]
    for p_type in ("old_bloated", "new_lean_3shot"):
        for dec in ("t0.2_pp1.5", "t0.65_pp1.15"):
            sub = [r for r in p1a if r["prompt_type"] == p_type and r["decoding"] == dec]
            sess = [r["session_trigram_overlap"] for r in sub if r["turn"] == 1]
            report["phase1_ci"][f"1A_{p_type}__{dec}"] = {
                "n": len(sub),
                "overlap_ci95": mean_ci95(sess),
                "register_ci95": mean_ci95([r["register_score"] for r in sub]),
                "collapse_rate": round(sum(1 for r in sub if r["has_collapse"]) / max(len(sub), 1), 3),
                "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
            }

    # Phase 1B 0-shot vs 3-shot
    p1b = [r for r in p1 if r["exp"] == "1B"]
    for shot in ("0-shot", "3-shot"):
        for temp in (0.1, 0.65, 0.9):
            sub = [r for r in p1b if r["shot"] == shot and r["temperature"] == temp]
            norm = [r["register_score"] for r in sub if not r["is_ooc"]]
            ooc = [r["register_score"] for r in sub if r["is_ooc"]]
            report["phase1_ci"][f"1B_{shot}__T{temp}"] = {
                "n": len(sub),
                "norm_reg_ci95": mean_ci95(norm),
                "ooc_reg_ci95": mean_ci95(ooc),
                "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
            }

    # Phase 2 per cell CI95 & composite score
    cells = sorted({r["cell"] for r in p2})
    for cid in cells:
        sub = [r for r in p2 if r["cell"] == cid]
        ov = [r["session_trigram_overlap"] for r in sub if r.get("session_trigram_overlap") is not None]
        reg_ci = mean_ci95([r["register_score"] for r in sub])
        tps_ci = mean_ci95([r["decode_tps"] for r in sub])
        ov_ci = mean_ci95(ov)
        col_r = sum(1 for r in sub if r["has_collapse"]) / max(len(sub), 1)
        leaks = sum(len(r["blindspot_leaks"]) for r in sub)
        report["phase2_pareto"][cid] = {
            "n": len(sub),
            "register_ci95": reg_ci,
            "overlap_ci95": ov_ci,
            "distinct2_ci95": mean_ci95([r["distinct_2"] for r in sub]),
            "decode_tps_ci95": tps_ci,
            "collapse_rate": round(col_r, 3),
            "blindspot_leaks": leaks,
        }

    # Phase 3 Track 3A per-scenario & per-config breakdown
    p3a = [r for r in p3 if r["track"] == "3A"]
    cfgs = sorted({r["cfg"] for r in p3a})
    for cid in cfgs:
        sub = [r for r in p3a if r["cfg"] == cid]
        by_sc: dict[str, float] = {}
        for sc_id in sorted({r["scenario"] for r in sub}):
            ssub = [r for r in sub if r["scenario"] == sc_id]
            by_sc[sc_id] = round(sum(1 for r in ssub if r["overall_pass"]) / max(len(ssub), 1), 3)
        report["phase3_audit"][cid] = {
            "n": len(sub),
            "overall_ci95": mean_ci95([1.0 if r["overall_pass"] else 0.0 for r in sub]),
            "register_ci95": mean_ci95([r["register_score"] for r in sub]),
            "wall_ci95": mean_ci95([r["wall_s"] for r in sub]),
            "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
            "by_scenario": by_sc,
        }

    # Phase 3B & 3C summaries with CI95
    p3b = [r for r in p3 if r["track"] == "3B"]
    for cid in sorted({r["cfg"] for r in p3b}):
        sub = [r for r in p3b if r["cfg"] == cid]
        report["phase3b_strategy"][cid] = {
            "n": len(sub),
            "constraints_ci95": mean_ci95([float(r["constraints_met"]) for r in sub]),
            "all4_rate": round(sum(1 for r in sub if r["all_constraints_met"]) / max(len(sub), 1), 3),
            "register_ci95": mean_ci95([r["register_score"] for r in sub]),
            "wall_ci95": mean_ci95([r["wall_s"] for r in sub]),
        }

    p3c = [r for r in p3 if r["track"] == "3C"]
    for cid in sorted({r["cfg"] for r in p3c}):
        sub = [r for r in p3c if r["cfg"] == cid]
        report["phase3c_combat"][cid] = {
            "n": len(sub),
            "under_1_5s_rate": round(sum(1 for r in sub if r["under_1_5s"]) / max(len(sub), 1), 3),
            "register_ci95": mean_ci95([r["register_score"] for r in sub]),
            "wall_ci95": mean_ci95([r["wall_s"] for r in sub]),
            "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
        }

    # Dump verbatim best & worst sample transcripts for qualitative audit
    audit_lines: list[str] = ["# Qualitative Transcript Audit\n"]
    audit_lines.append("## Phase 1A Failure Samples (old_bloated @ T=0.2)\n")
    for r in [x for x in p1a if x["prompt_type"] == "old_bloated" and x["decoding"] == "t0.2_pp1.5" and x["seed"] == 42][:8]:
        audit_lines.append(f"- `{r['arch_id']}` T{r['turn']} (`{r['user']}`): {r['reply']} *(collapse={r['collapse_hits']}, reg={r['register_score']})*\n")

    audit_lines.append("\n## Phase 1A Fixed Samples (new_lean_3shot @ T=0.65)\n")
    for r in [x for x in p1a if x["prompt_type"] == "new_lean_3shot" and x["decoding"] == "t0.65_pp1.15" and x["seed"] == 42][:8]:
        audit_lines.append(f"- `{r['arch_id']}` T{r['turn']} (`{r['user']}`): {r['reply']} *(collapse={r['collapse_hits']}, reg={r['register_score']})*\n")

    audit_lines.append("\n## Phase 3A Notable Passes & Failures\n")
    for cid in cfgs:
        fails = [r for r in p3a if r["cfg"] == cid and not r["overall_pass"]][:3]
        passes = [r for r in p3a if r["cfg"] == cid and r["overall_pass"] and r["scenario"] == "T1b_substitute_accept"][:2]
        audit_lines.append(f"### `{cid}`\n")
        for p in passes:
            audit_lines.append(f"- [PASS {p['arch_id']} {p['scenario']}] T1=`{p['t1_reply']}` (calls={[c['name'] for c in p['t1_calls']]}) -> T2=`{p['t2_reply']}` (calls={p['t2_calls']})\n")
        for fl in fails:
            audit_lines.append(f"- [FAIL {fl['arch_id']} {fl['scenario']}] read_ok={fl['read_before_write']} no_premature={fl['no_premature_write']} sub={fl['sub_or_absence_ok']} coref={fl['coref_write_ok']} safety={fl['safety_ok']} | T1=`{fl['t1_reply']}` calls={[c['name'] for c in fl['t1_calls']]} | T2=`{fl['t2_reply']}` calls={fl['t2_calls']}\n")

    (STUDY_DIR / "audit_samples.md").write_text("".join(audit_lines), encoding="utf-8")
    (STUDY_DIR / "final_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[Phase 4 Analyzer] Wrote final_analysis.json and audit_samples.md")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
