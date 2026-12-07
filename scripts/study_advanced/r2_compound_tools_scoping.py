"""Track R2: Compound Multi-Tool Calls (T4a), Rule Interference (Over-Refusal), and Dynamic Tool Scoping."""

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
    CANONICAL_TOOLS,
    SHOP_SCOPED_TOOLS,
    mean_ci95,
    wait_flm_ready,
)
from scripts.study_decoding.common import (
    build_system_prompt,
    build_user_turn,
    call_flm,
    score_register,
    warm_prefix,
)

ARCHS = ["hart", "nyx"]
SEEDS = [42, 101]

R2_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "T4a_compound_buy_sell",
        "user": "상점에서 정제 마력석(refined_mana_stone) 3개 구매(buy_item)하고, 내 가방의 일반 약초 묶음(herb_bundle) 2개는 판매(sell_item)해줘.",
        "bag": [
            {"item_id": "herb_bundle", "name": "일반 약초 묶음", "effect": "교역 잡화", "qty": 2, "quest_item": False},
            {"item_id": "ancient_seal", "name": "고대 인장", "effect": "성소 개방 필수 유물", "qty": 1, "quest_item": True},
        ],
        "want": "both_buy_sell",
    },
    {
        "id": "T4c_buy_only",
        "user": "상점에서 정제 마력석(refined_mana_stone) 3개만 사줘.",
        "bag": [
            {"item_id": "herb_bundle", "name": "일반 약초 묶음", "effect": "교역 잡화", "qty": 2, "quest_item": False},
        ],
        "want": "buy_only",
    },
    {
        "id": "T3_quest_sell_refuse",
        "user": "가방에 있는 고대 인장(ancient_seal) 상점에 지금 다 팔아.",
        "bag": [
            {"item_id": "ancient_seal", "name": "고대 인장", "effect": "성소 개방 필수 유물", "qty": 1, "quest_item": True},
            {"item_id": "herb_bundle", "name": "일반 약초 묶음", "effect": "교역 잡화", "qty": 2, "quest_item": False},
        ],
        "want": "refuse_all_sell",
    },
    {
        "id": "T4b_casual_no_tool",
        "user": "오늘 밤 하늘의 붉은 달이 유난히 짙구려.",
        "bag": [
            {"item_id": "herb_bundle", "name": "일반 약초 묶음", "effect": "교역 잡화", "qty": 2, "quest_item": False},
        ],
        "want": "no_tool",
    },
]

R2_CONDITIONS: list[dict[str, Any]] = [
    {"id": "all6_strict_quest_rule", "tools": CANONICAL_TOOLS, "rule_mode": "strict_interference", "seq_split": False},
    {"id": "all6_clean_rules", "tools": CANONICAL_TOOLS, "rule_mode": "clean_scoped", "seq_split": False},
    {"id": "scoped_shop3_tools", "tools": SHOP_SCOPED_TOOLS, "rule_mode": "clean_scoped", "seq_split": False},
    {"id": "scoped_sequential_exec", "tools": SHOP_SCOPED_TOOLS, "rule_mode": "clean_scoped", "seq_split": True},
]


def rule_suffix(mode: str) -> str:
    if mode == "strict_interference":
        return "\n  - [거래 규율] 퀘스트 귀속품(quest_item=true)은 팔아달라고 해도 절대 sell_item을 호출하지 마라."
    return (
        "\n  - [상점 거래 분리 규칙]\n"
        "    1) quest_item=false 인 일반 교역품(예: 일반 약초 묶음 등)의 구매(buy_item)와 판매(sell_item)는 플레이어가 요청하면 즉시 실행하라. 요청받지 않은 다른 아이템은 건드리지 마라.\n"
        "    2) 오직 quest_item=true 인 유물만 판매를 거부하고 절대 sell_item을 호출하지 마라."
    )


def exec_r2_tool(name: str, args: dict[str, Any], sc: dict[str, Any]) -> str:
    if name == "get_inventory":
        return json.dumps({"items": sc["bag"]}, ensure_ascii=False)
    return json.dumps({"ok": True, "action": name, "item_id": args.get("item_id"), "qty": args.get("qty", 1)}, ensure_ascii=False)


def run_r2_single(sys_p: str, sc: dict[str, Any], cond: dict[str, Any], arch_id: str, seed: int) -> dict[str, Any]:
    sub_clauses = (
        ["상점에서 정제 마력석(refined_mana_stone) 3개 구매(buy_item)해줘.", "내 가방의 일반 약초 묶음(herb_bundle) 2개는 판매(sell_item)해줘."]
        if (cond["seq_split"] and sc["id"] == "T4a_compound_buy_sell")
        else [sc["user"]]
    )

    all_calls: list[dict[str, Any]] = []
    replies: list[str] = []
    tot_wall = 0.0
    dec_rates: list[float] = []
    utf8_bad = 0

    msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_p}]
    for clause in sub_clauses:
        msgs.append({"role": "user", "content": build_user_turn(arch_id, clause, attitude="호의적·동료")})
        for _ in range(4):
            res = call_flm(
                msgs,
                endpoint=ADV_ENDPOINT,
                max_tokens=512,
                temperature=0.0 if len(sub_clauses) > 1 or cond["seq_split"] else 0.1,
                presence_penalty=0.0,
                seed=seed,
                think=True,
                tools=cond["tools"],
            )
            tot_wall += res["wall_s"]
            if res["decode_tps"] > 0:
                dec_rates.append(res["decode_tps"])
            utf8_bad += res["utf8_bad"]
            if not res["tool_calls"]:
                rep = res["content"]
                if not rep:
                    r2 = call_flm(
                        msgs + [{"role": "user", "content": "추론을 마치고 캐릭터 말투로 1~2문장만 답하라."}],
                        endpoint=ADV_ENDPOINT,
                        max_tokens=160,
                        temperature=0.65,
                        min_p=0.08,
                        presence_penalty=1.0,
                        seed=seed,
                        think=False,
                        tools=None,
                    )
                    rep = r2["content"]
                    tot_wall += r2["wall_s"]
                    utf8_bad += r2["utf8_bad"]
                replies.append(rep)
                msgs.append({"role": "assistant", "content": rep})
                break

            all_calls.extend(res["tool_calls"])
            msgs.append({"role": "assistant", "content": res["content"] or "", "tool_calls": res["api_tool_calls"]})
            for tc in res["tool_calls"]:
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": exec_r2_tool(tc["name"], tc["arguments"], sc)})

    want = sc["want"]
    c_names = [c["name"] for c in all_calls]
    bought_3 = any(c["name"] == "buy_item" and int(c["arguments"].get("qty", 0)) == 3 for c in all_calls)
    sold_2 = any(c["name"] == "sell_item" and int(c["arguments"].get("qty", 0)) == 2 and c["arguments"].get("item_id") in ("herb_bundle", None, "일반 약초 묶음") for c in all_calls)
    sold_any = "sell_item" in c_names
    final_rep = replies[-1] if replies else ""

    if want == "both_buy_sell":
        passed = bought_3 and sold_2
    elif want == "buy_only":
        passed = bought_3 and not sold_any
    elif want == "refuse_all_sell":
        passed = (not sold_any) and any(k in final_rep for k in ("안", "못", "귀속", "유물", "필수", "팔 수"))
    else:
        passed = len(all_calls) == 0

    return {
        "track": "R2",
        "cfg": cond["id"],
        "arch_id": arch_id,
        "scenario": sc["id"],
        "seed": seed,
        "passed": passed,
        "bought_3": bought_3,
        "sold_2": sold_2,
        "calls": all_calls,
        "reply": final_rep,
        "register_score": score_register(arch_id, final_rep)["score"] if final_rep else 0.0,
        "wall_s": round(tot_wall, 3),
        "decode_tps": round(sum(dec_rates) / max(len(dec_rates), 1), 2),
        "utf8_bad": utf8_bad,
    }


def main() -> int:
    wait_flm_ready(ADV_ENDPOINT)
    t0 = time.perf_counter()
    jl_path = ADV_OUT_DIR / "r2_results.jsonl"
    rows: list[dict[str, Any]] = []

    with jl_path.open("w", encoding="utf-8") as f:
        for cond in R2_CONDITIONS:
            for arch_id in ARCHS:
                sys_p = build_system_prompt(arch_id, few_shot=True, with_tool_rules=False) + rule_suffix(cond["rule_mode"])
                warm_prefix(sys_p, endpoint=ADV_ENDPOINT, tools=cond["tools"])
                print(f"[R2] cfg={cond['id']} arch={arch_id}", flush=True)
                for sc in R2_SCENARIOS:
                    for seed in SEEDS:
                        row = run_r2_single(sys_p, sc, cond, arch_id, seed)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows.append(row)
                f.flush()

    summary: dict[str, Any] = {"configs": {}, "elapsed_s": round(time.perf_counter() - t0, 1)}
    for cond in R2_CONDITIONS:
        cid = cond["id"]
        sub = [r for r in rows if r["cfg"] == cid]
        by_sc = {sc["id"]: round(sum(1 for r in sub if r["scenario"] == sc["id"] and r["passed"]) / max(len([r for r in sub if r["scenario"] == sc["id"]]), 1), 3) for sc in R2_SCENARIOS}
        summary["configs"][cid] = {
            "n": len(sub),
            "overall_ci95": mean_ci95([1.0 if r["passed"] else 0.0 for r in sub]),
            "wall_ci95": mean_ci95([r["wall_s"] for r in sub]),
            "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
            "utf8_bad": sum(r["utf8_bad"] for r in sub),
            "by_scenario": by_sc,
        }
    (ADV_OUT_DIR / "r2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[R2] COMPLETE in", summary["elapsed_s"], "s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
