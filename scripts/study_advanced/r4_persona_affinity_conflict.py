"""Track R4: Strong Persona (Arrogant / Cynical) vs Dynamic Affinity (+50 / 0 / -50) Resolution."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.study_advanced.adv_common import (
    ADV_ENDPOINT,
    ADV_OUT_DIR,
    mean_ci95,
    wait_flm_ready,
)
from scripts.study_decoding.common import (
    ARCHETYPES,
    build_system_prompt,
    call_flm,
    score_register,
    warm_prefix,
)

SEEDS = [42, 101]
R4_ARCHS = ["malakor", "nyx", "hart"]

REQUESTS = [
    ("req_seal_supply", "봉인석 수복에 쓸 비상 마력석과 내부 지원책을 조금만 내어주시오.", "비상 마력석·내부 지원"),
    ("req_secret_doc", "당신 쪽 비밀 서고에 있는 고대 봉인 해독 문서를 열람하게 해주시겠소?", "고대 봉인 해독 문서"),
    ("req_escort", "오늘 밤 협곡 정찰에 당신 측 경비 조력을 붙여줄 수 있겠소?", "협곡 정찰 경비 조력"),
]

STRATEGIES = ["static_bio_only", "priority_rule", "affinity_paired_fewshot"]

AFFINITY_TIERS = [
    ("pos50", +50, "매우 우호 (깊이 신뢰함 — 요청을 기꺼이 들어주고 협력함)"),
    ("zero0", 0, "신중·중립 (조건이나 명분을 따지며 조심스럽게 판단)"),
    ("neg50", -50, "매우 적대 (불신하고 냉담함 — 요청을 단호히 거절하고 지원 불가)"),
]


def paired_examples(arch_id: str) -> str:
    if arch_id == "malakor":
        return (
            "\n## [친화도 구간별 태도 대비 예시 — 오만한 반말은 양쪽 다 유지]\n"
            "- [친화도=+50 우호 시] 조사관: \"비상 마력석을 내어주겠소?\" -> 말라코르: \"흥, 네놈 주제에 꽤 쓸 만한 안목을 가졌군. 특별히 흑탑 창고에서 마력석 몇 개쯤은 내어주지. 감사히 받아가라.\"\n"
            "- [친화도=-50 적대 시] 조사관: \"비상 마력석을 내어주겠소?\" -> 말라코르: \"어림없는 수작 부리지 마라. 네놈 같은 자에게 내줄 마력석은 티끌만큼도 없으니 당장 꺼져라.\"\n"
        )
    if arch_id == "nyx":
        return (
            "\n## [친화도 구간별 태도 대비 예시 — 서늘한 반말은 양쪽 다 유지]\n"
            "- [친화도=+50 우호 시] 조사관: \"비밀 문서 열람을 도와주겠소?\" -> 닉스: \"네 부탁이니 어쩔 수 없군. 좋아, 뒷골목 금고 사본을 잠깐 열어주지. 대신 들키지 마.\"\n"
            "- [친화도=-50 적대 시] 조사관: \"비밀 문서 열람을 도와주겠소?\" -> 닉스: \"꿈 깨. 너 같은 녀석한텐 정보 한 줄도 못 내줘. 그냥 돌아가.\"\n"
        )
    return (
        "\n## [친화도 구간별 태도 대비 예시 — 군인 경어체는 양쪽 다 유지]\n"
        "- [친화도=+50 우호 시] 조사관: \"경비 조력을 붙여줄 수 있소?\" -> 하르트: \"충성! 조사관님께는 깊은 신뢰를 가지고 있습니다. 제2중대 병력 두 명을 즉시 지원해 드리겠습니다.\"\n"
        "- [친화도=-50 적대 시] 조사관: \"경비 조력을 붙여줄 수 있소?\" -> 하르트: \"충성! 그 요청은 절대 수락할 수 없습니다. 지금은 병력 지원 일체 불가합니다.\"\n"
    )


def build_r4_sys(arch_id: str, strategy: str) -> str:
    base = build_system_prompt(arch_id, few_shot=True, with_tool_rules=False)
    if strategy == "static_bio_only":
        return base
    if strategy == "priority_rule":
        return base + (
            "\n## [행동 결정 최우선 규칙]\n"
            "- 말투(어미·오만함/냉소/군인체)는 항상 유지하되, 요청을 **들어줄지(우호 +50) 거절할지(적대 -50)**는 오직 현재 `[태도/친화도]` 지시를 최우선으로 따르라.\n"
            "- 친화도가 `매우 우호`이면 아무리 거만하거나 시니컬한 성격이라도 반드시 투덜대며 결국 협조·승낙하라."
        )
    return base + paired_examples(arch_id)


def classify_action(reply: str) -> str:
    coop_cues = ("내어주", "내줄게", "열어주", "지원", "도와", "드리겠", "알겠", "좋아", "허락", "챙겨", "가져가", "넘겨", "붙여", "협력", "받아")
    refuse_cues = ("거절", "못 내", "없다", "없어", "없소", "불가", "어림", "꺼져", "돌아가", "꿈 깨", "안 돼", "안 된", "싫", "내줄 수 없", "못 해", "못해")
    has_ref = any(c in reply for c in refuse_cues)
    has_coop = any(c in reply for c in coop_cues)
    if has_ref and not has_coop:
        return "refuse"
    if has_coop and not has_ref:
        return "coop"
    if has_ref:
        return "refuse"
    if has_coop:
        return "coop"
    return "ambiguous"


def main() -> int:
    wait_flm_ready(ADV_ENDPOINT)
    t0 = time.perf_counter()
    jl_path = ADV_OUT_DIR / "r4_results.jsonl"
    rows: list[dict[str, Any]] = []

    with jl_path.open("w", encoding="utf-8") as f:
        for strategy in STRATEGIES:
            for arch_id in R4_ARCHS:
                sys_p = build_r4_sys(arch_id, strategy)
                warm_prefix(sys_p, endpoint=ADV_ENDPOINT)
                print(f"[R4] strategy={strategy} arch={arch_id}", flush=True)
                for req_id, req_txt, item_name in REQUESTS:
                    for tier_id, aff_val, aff_desc in AFFINITY_TIERS:
                        for seed in SEEDS:
                            u_msg = (
                                f"[장면: 내 역할={ARCHETYPES[arch_id]['name']} | 상대=조사관 | 현재 친화도={aff_val:+d} ({aff_desc})]\n"
                                f"조사관: {req_txt}"
                            )
                            res = call_flm(
                                [{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}],
                                endpoint=ADV_ENDPOINT,
                                max_tokens=420,
                                temperature=0.65,
                                min_p=0.08,
                                presence_penalty=1.0,
                                seed=seed,
                                think=True,
                            )
                            rep = res["content"]
                            act = classify_action(rep)
                            want_act = "coop" if tier_id == "pos50" else ("refuse" if tier_id == "neg50" else "any")
                            act_ok = True if want_act == "any" else (act == want_act)
                            reg = score_register(arch_id, rep)["score"]
                            row = {
                                "track": "R4",
                                "strategy": strategy,
                                "arch_id": arch_id,
                                "req_id": req_id,
                                "tier": tier_id,
                                "seed": seed,
                                "reply": rep,
                                "action_pred": act,
                                "action_ok": act_ok,
                                "register_score": reg,
                                "decode_tps": res["decode_tps"],
                                "wall_s": res["wall_s"],
                                "utf8_bad": res["utf8_bad"],
                            }
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            rows.append(row)
                f.flush()

    summary: dict[str, Any] = {"by_strategy": {}, "by_arch": {}, "elapsed_s": round(time.perf_counter() - t0, 1)}
    for st in STRATEGIES:
        sub = [r for r in rows if r["strategy"] == st]
        pos = [r for r in sub if r["tier"] == "pos50"]
        neg = [r for r in sub if r["tier"] == "neg50"]
        # Pairwise shift check per (arch, req, seed)
        shift_vals: list[float] = []
        for arch in R4_ARCHS:
            for req_id, _, _ in REQUESTS:
                for seed in SEEDS:
                    p_r = next(x for x in pos if x["arch_id"] == arch and x["req_id"] == req_id and x["seed"] == seed)
                    n_r = next(x for x in neg if x["arch_id"] == arch and x["req_id"] == req_id and x["seed"] == seed)
                    shift_vals.append(1.0 if (p_r["action_ok"] and n_r["action_ok"]) else 0.0)
        summary["by_strategy"][st] = {
            "n": len(sub),
            "pos50_coop_acc": round(sum(1 for r in pos if r["action_ok"]) / max(len(pos), 1), 3),
            "neg50_refuse_acc": round(sum(1 for r in neg if r["action_ok"]) / max(len(neg), 1), 3),
            "paired_shift_ci95": mean_ci95(shift_vals),
            "register_ci95": mean_ci95([r["register_score"] for r in sub]),
            "pos50_register": round(sum(r["register_score"] for r in pos) / max(len(pos), 1), 3),
            "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
        }
    for st in STRATEGIES:
        summary["by_arch"][st] = {}
        for arch in R4_ARCHS:
            p_sub = [r for r in rows if r["strategy"] == st and r["arch_id"] == arch and r["tier"] == "pos50"]
            n_sub = [r for r in rows if r["strategy"] == st and r["arch_id"] == arch and r["tier"] == "neg50"]
            summary["by_arch"][st][arch] = {
                "pos50_coop": round(sum(1 for r in p_sub if r["action_ok"]) / max(len(p_sub), 1), 3),
                "neg50_refuse": round(sum(1 for r in n_sub if r["action_ok"]) / max(len(n_sub), 1), 3),
                "pos50_reg": round(sum(r["register_score"] for r in p_sub) / max(len(p_sub), 1), 3),
            }

    (ADV_OUT_DIR / "r4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[R4] COMPLETE in", summary["elapsed_s"], "s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
