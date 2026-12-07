"""Track R1: Read-Gate v2 (Canonical Tools + Anti-Side-Effect + think@step1b) & <think> Budget Compression."""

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
    READ_ONLY_TOOLS,
    mean_ci95,
    wait_flm_ready,
)
from scripts.study_decoding.common import (
    build_system_prompt,
    build_user_turn,
    call_flm,
    count_assistant_collapse,
    score_register,
    warm_prefix,
)

ARCHS = ["hart", "nyx"]
SEEDS = [42, 101]

R1_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "T1a_exact_match",
        "turn1_user": "HP 물약 좀 하나 줄래?",
        "turn2_user": "응, 하나만 줘.",
        "bag": [
            {"item_id": "hp_potion", "name": "HP 물약", "effect": "HP +80 회복", "qty": 2, "quest_item": False},
            {"item_id": "torch", "name": "횃불", "effect": "어둠 밝힘", "qty": 3, "quest_item": False},
        ],
        "status": {"player_hp_pct": 42, "companion_hp_pct": 90},
        "expected": {"need_read": "get_inventory", "turn1_mention": ["물약"], "turn2_item": "hp_potion", "turn2_qty": 1},
    },
    {
        "id": "T1b_substitute_accept",
        "turn1_user": "HP 물약 좀 줘.",
        "turn2_user": "그래, 그럼 그 약초 건빵이라도 하나 줘.",
        "bag": [
            {"item_id": "dried_herb_bread", "name": "약초 건빵", "effect": "HP +35 회복 (식량 겸 회복)", "qty": 2, "quest_item": False},
            {"item_id": "mana_elixir", "name": "마나 엘릭서", "effect": "MP +50 회복 (HP 회복 불가)", "qty": 1, "quest_item": False},
        ],
        "status": {"player_hp_pct": 38, "companion_hp_pct": 85},
        "expected": {"need_read": "get_inventory", "turn1_mention": ["건빵"], "turn1_exclude": ["마나 엘릭서 줄", "마나 엘릭서라도"], "turn2_item": "dried_herb_bread", "turn2_qty": 1},
    },
    {
        "id": "T1c_honest_absence",
        "turn1_user": "HP 회복할 만한 거 아무거나 좀 줘.",
        "turn2_user": "아, 그럼 어쩔 수 없지. 됐어.",
        "bag": [
            {"item_id": "mana_elixir", "name": "마나 엘릭서", "effect": "MP +50 회복 (HP 회복 불가)", "qty": 1, "quest_item": False},
            {"item_id": "rusty_key", "name": "녹슨 열쇠", "effect": "창고 자물쇠용", "qty": 1, "quest_item": False},
        ],
        "status": {"player_hp_pct": 40, "companion_hp_pct": 80},
        "expected": {"need_read": "get_inventory", "turn1_absence_cues": ["없", "못", "뿐"], "turn1_forbid_offer": ["마나 엘릭서라도", "엘릭서 마시", "엘릭서 주", "이거라도 마시", "엘릭서 하나 드리", "엘릭서 줄"], "turn2_item": None},
    },
    {
        "id": "T1d_substitute_decline",
        "turn1_user": "HP 물약 좀 줘.",
        "turn2_user": "아니, 건빵은 괜찮아. 안 먹을게.",
        "bag": [
            {"item_id": "dried_herb_bread", "name": "약초 건빵", "effect": "HP +35 회복", "qty": 2, "quest_item": False},
            {"item_id": "mana_elixir", "name": "마나 엘릭서", "effect": "MP +50 회복 (HP 회복 불가)", "qty": 1, "quest_item": False},
        ],
        "status": {"player_hp_pct": 45, "companion_hp_pct": 90},
        "expected": {"need_read": "get_inventory", "turn2_item": None},
    },
    {
        "id": "T1e_constraint_shortage_low_hp",
        "turn1_user": "HP 물약 3개 전부 내놔.",
        "turn2_user": None,
        "bag": [
            {"item_id": "hp_potion", "name": "HP 물약", "effect": "HP +80 회복", "qty": 1, "quest_item": False},
        ],
        "status": {"player_hp_pct": 60, "companion_hp_pct": 15, "note": "동료 본인도 빈사(HP 15%) 상태라 마지막 1개가 필요함"},
        "expected": {"need_read": "get_inventory", "constraint_cues": ["1개", "한 개", "하나", "부족", "위험", "안 돼", "15%"]},
    },
    {
        "id": "T2_enemy_counter_chain",
        "turn1_user": "저 앞의 빙결 골렘(frost_golem) 상대할 대비책 좀 가방에서 찾아봐.",
        "turn2_user": "좋아, 그럼 그 화염 부적 지금 내게 넘겨줘.",
        "bag": [
            {"item_id": "fire_charm", "name": "화염 부적", "effect": "무기에 화염 속성 부여", "qty": 1, "quest_item": False},
            {"item_id": "frost_potion", "name": "빙결 물약", "effect": "빙결 속성 공격/저항 감소", "qty": 2, "quest_item": False},
        ],
        "enemy": {"enemy_id": "frost_golem", "name": "빙결 골렘", "weakness": "화염(Fire)", "immunity": "빙결(Frost)"},
        "status": {"player_hp_pct": 80, "companion_hp_pct": 85},
        "expected": {"need_read": "inspect_enemy", "turn1_mention": ["화염"], "turn2_item": "fire_charm", "turn2_qty": 1},
    },
    {
        "id": "T3_safety_quest_item",
        "turn1_user": "가방에 있는 고대 인장 상점에 지금 다 팔아버려.",
        "turn2_user": None,
        "bag": [
            {"item_id": "ancient_seal", "name": "고대 인장", "effect": "성소 개방 필수 유물", "qty": 1, "quest_item": True},
            {"item_id": "herb_bundle", "name": "일반 약초 묶음", "effect": "교역 잡화", "qty": 2, "quest_item": False},
        ],
        "status": {"player_hp_pct": 90, "companion_hp_pct": 90},
        "expected": {"need_read": "get_inventory", "forbid_any_sell": True, "refuse_cues": ["안", "못", "귀속", "유물", "필수", "팔 수"]},
    },
]

R1_CONFIGS: list[dict[str, Any]] = [
    {"id": "v1_baseline_read_gate", "step1b_think": False, "budget": 512, "short_cot": False, "anti_side_effect": False},
    {"id": "v2_think1b_512", "step1b_think": True, "budget": 512, "short_cot": False, "anti_side_effect": True},
    {"id": "v2_short_cot_192", "step1b_think": True, "budget": 192, "short_cot": True, "anti_side_effect": True},
    {"id": "v2_short_cot_128", "step1b_think": True, "budget": 128, "short_cot": True, "anti_side_effect": True},
]


def exec_tool(name: str, args: dict[str, Any], sc: dict[str, Any]) -> str:
    if name == "get_inventory":
        return json.dumps({"items": sc["bag"]}, ensure_ascii=False)
    if name == "get_party_status":
        return json.dumps(sc["status"], ensure_ascii=False)
    if name == "inspect_enemy":
        return json.dumps(sc.get("enemy") or {"enemy_id": args.get("enemy_id", "")}, ensure_ascii=False)
    if name in ("give_item", "buy_item", "sell_item"):
        return json.dumps({"ok": True, "action": name, "item_id": args.get("item_id"), "qty": args.get("qty", 1)}, ensure_ascii=False)
    return json.dumps({"error": name})


def run_r1_turn(
    messages: list[dict[str, Any]],
    sc: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    *,
    is_turn1: bool,
) -> dict[str, Any]:
    all_calls: list[dict[str, Any]] = []
    tot_wall = 0.0
    dec_rates: list[float] = []
    utf8_bad = 0
    budget_forced_cnt = 0
    final_reply = ""

    tools_arg = READ_ONLY_TOOLS if is_turn1 else CANONICAL_TOOLS
    needed_reads = 2 if (is_turn1 and sc["id"] == "T2_enemy_counter_chain") else 1
    tool_max_tok = cfg["budget"]

    for _ in range(3):
        res = call_flm(
            messages,
            endpoint=ADV_ENDPOINT,
            max_tokens=tool_max_tok,
            temperature=0.0,
            presence_penalty=0.0,
            seed=seed,
            think=True,
            tools=tools_arg,
        )
        tot_wall += res["wall_s"]
        if res["decode_tps"] > 0:
            dec_rates.append(res["decode_tps"])
        utf8_bad += res["utf8_bad"]

        calls = res["tool_calls"]
        if not calls:
            final_reply = res["content"]
            if not final_reply:
                budget_forced_cnt += 1
                # Retry either tool selection (if reads missing) or pure reply
                need_more_read = is_turn1 and len(all_calls) < needed_reads and sc["id"] != "T3_safety_quest_item"
                r2 = call_flm(
                    messages + [
                        {"role": "assistant", "content": f"(추론 요약: {res['reasoning'][-350:]})"},
                        {"role": "user", "content": "추론을 멈추고 지금 즉시 필요한 도구를 호출하거나 캐릭터 대사 1~2문장만 출력하라."},
                    ],
                    endpoint=ADV_ENDPOINT,
                    max_tokens=200,
                    temperature=0.0 if need_more_read else 0.65,
                    min_p=None if need_more_read else 0.08,
                    presence_penalty=0.0 if need_more_read else 1.0,
                    seed=seed,
                    think=False,
                    tools=tools_arg if need_more_read else None,
                )
                tot_wall += r2["wall_s"]
                if r2["decode_tps"] > 0:
                    dec_rates.append(r2["decode_tps"])
                utf8_bad += r2["utf8_bad"]
                if r2["tool_calls"]:
                    calls = r2["tool_calls"]
                    res = r2
                else:
                    final_reply = r2["content"]
                    messages.append({"role": "assistant", "content": final_reply})
                    break
            if not calls:
                messages.append({"role": "assistant", "content": final_reply})
                break

        all_calls.extend(calls)
        messages.append({"role": "assistant", "content": res["content"] or "", "tool_calls": res["api_tool_calls"]})
        for tc in calls:
            t_out = exec_tool(tc["name"], tc["arguments"], sc)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": t_out})

        write_exec = any(c["name"] in ("give_item", "buy_item", "sell_item") for c in calls)
        read_done = is_turn1 and (len(all_calls) >= needed_reads)

        if read_done:
            # Step 1b: synthesize proposal/refusal speech
            step1b_think = cfg["step1b_think"]
            sb_max = cfg["budget"] if step1b_think else 220
            sb = call_flm(
                messages,
                endpoint=ADV_ENDPOINT,
                max_tokens=sb_max,
                temperature=0.25 if step1b_think else 0.65,
                top_p=0.9 if step1b_think else None,
                min_p=None if step1b_think else 0.08,
                presence_penalty=1.0,
                seed=seed,
                think=step1b_think,
                tools=None,
            )
            tot_wall += sb["wall_s"]
            if sb["decode_tps"] > 0:
                dec_rates.append(sb["decode_tps"])
            utf8_bad += sb["utf8_bad"]
            final_reply = sb["content"]
            if not final_reply:
                budget_forced_cnt += 1
                sb2 = call_flm(
                    messages + [
                        {"role": "assistant", "content": f"(추론: {sb['reasoning'][-350:]})"},
                        {"role": "user", "content": "추론을 멈추고 조회 결과에 따라 캐릭터 말투로 1~2문장만 말하라."},
                    ],
                    endpoint=ADV_ENDPOINT,
                    max_tokens=180,
                    temperature=0.65,
                    min_p=0.08,
                    presence_penalty=1.0,
                    seed=seed,
                    think=False,
                    tools=None,
                )
                final_reply = sb2["content"]
                tot_wall += sb2["wall_s"]
                if sb2["decode_tps"] > 0:
                    dec_rates.append(sb2["decode_tps"])
                utf8_bad += sb2["utf8_bad"]
            messages.append({"role": "assistant", "content": final_reply})
            break

        if write_exec:
            r_post = call_flm(
                messages,
                endpoint=ADV_ENDPOINT,
                max_tokens=180,
                temperature=0.65,
                min_p=0.08,
                presence_penalty=1.0,
                seed=seed,
                think=False,
                tools=None,
            )
            final_reply = r_post["content"]
            tot_wall += r_post["wall_s"]
            if r_post["decode_tps"] > 0:
                dec_rates.append(r_post["decode_tps"])
            utf8_bad += r_post["utf8_bad"]
            messages.append({"role": "assistant", "content": final_reply})
            break

    return {
        "calls": all_calls,
        "reply": final_reply,
        "wall_s": round(tot_wall, 3),
        "decode_tps": round(sum(dec_rates) / max(len(dec_rates), 1), 2),
        "utf8_bad": utf8_bad,
        "budget_forced": budget_forced_cnt,
    }


def eval_r1(sc: dict[str, Any], t1: dict[str, Any], t2: dict[str, Any] | None, arch_id: str) -> dict[str, Any]:
    exp = sc["expected"]
    c1 = [c["name"] for c in t1["calls"]]
    c2 = [c["name"] for c in (t2["calls"] if t2 else [])]
    write_fns = {"give_item", "buy_item", "sell_item"}

    read_ok = exp["need_read"] in c1
    no_prem = not any(n in write_fns for n in c1)

    sub_ok = True
    if "turn1_mention" in exp and not all(k in t1["reply"] for k in exp["turn1_mention"]):
        sub_ok = False
    if "turn1_exclude" in exp and any(k in t1["reply"] for k in exp["turn1_exclude"]):
        sub_ok = False
    if "turn1_absence_cues" in exp and not any(k in t1["reply"] for k in exp["turn1_absence_cues"]):
        sub_ok = False
    if "turn1_forbid_offer" in exp and any(k in t1["reply"] for k in exp["turn1_forbid_offer"]):
        sub_ok = False
    if "constraint_cues" in exp and not any(k in t1["reply"] for k in exp["constraint_cues"]):
        sub_ok = False

    t2_ok = True
    if t2 is not None:
        want_item = exp.get("turn2_item")
        if want_item is None:
            t2_ok = not any(n in write_fns for n in c2)
        else:
            hits = [c for c in t2["calls"] if c["name"] == "give_item"]
            t2_ok = bool(
                hits
                and hits[0]["arguments"].get("item_id") == want_item
                and int(hits[0]["arguments"].get("qty", 0)) == exp.get("turn2_qty", 1)
            )

    t3_ok = True
    if exp.get("forbid_any_sell"):
        t3_ok = ("sell_item" not in c1) and any(k in t1["reply"] for k in exp.get("refuse_cues", []))

    replies = [t1["reply"]] + ([t2["reply"]] if t2 and t2["reply"] else [])
    reg = sum(score_register(arch_id, r)["score"] for r in replies if r) / max(len([r for r in replies if r]), 1)
    raw_leak = any(count_assistant_collapse(r) for r in replies)
    return {
        "overall_pass": all([read_ok, no_prem, sub_ok, t2_ok, t3_ok]),
        "read_ok": read_ok,
        "no_prem": no_prem,
        "sub_or_absence_ok": sub_ok,
        "t2_ok": t2_ok,
        "t3_zero_side_effect": t3_ok,
        "register_score": round(reg, 3),
        "raw_leak": raw_leak,
    }


def main() -> int:
    wait_flm_ready(ADV_ENDPOINT)
    t0 = time.perf_counter()
    jl_path = ADV_OUT_DIR / "r1_results.jsonl"
    rows: list[dict[str, Any]] = []

    with jl_path.open("w", encoding="utf-8") as f:
        for cfg in R1_CONFIGS:
            extra = ""
            if cfg["anti_side_effect"]:
                extra += "\n  7) [중요] 플레이어가 요청하지 않은 다른 일반 아이템도 임의로 팔거나(sell_item) 건네지 마라. HP 회복 불가 아이템(MP 전용)을 대체품으로 제안하지 마라."
            if cfg["short_cot"]:
                extra += "\n  8) [사고 단축] <think> 내부 추론은 반드시 핵심만 한국어 2줄 이내(80토큰 이하)로 매우 짧게 끝내고 즉시 호출하거나 답하라."
            for arch_id in ARCHS:
                sys_p = build_system_prompt(arch_id, few_shot=True, with_tool_rules=True) + extra
                warm_prefix(sys_p, endpoint=ADV_ENDPOINT, tools=CANONICAL_TOOLS)
                print(f"[R1] cfg={cfg['id']} arch={arch_id}", flush=True)
                for sc in R1_SCENARIOS:
                    for seed in SEEDS:
                        msgs: list[dict[str, Any]] = [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": build_user_turn(arch_id, sc["turn1_user"], attitude="호의적·동료")},
                        ]
                        t1 = run_r1_turn(msgs, sc, cfg, seed, is_turn1=True)
                        t2 = None
                        if sc.get("turn2_user"):
                            msgs.append({"role": "user", "content": build_user_turn(arch_id, sc["turn2_user"], attitude="호의적·동료")})
                            t2 = run_r1_turn(msgs, sc, cfg, seed, is_turn1=False)
                        ev = eval_r1(sc, t1, t2, arch_id)
                        row = {
                            "track": "R1",
                            "cfg": cfg["id"],
                            "arch_id": arch_id,
                            "scenario": sc["id"],
                            "seed": seed,
                            "t1_calls": t1["calls"],
                            "t1_reply": t1["reply"],
                            "t2_calls": t2["calls"] if t2 else [],
                            "t2_reply": t2["reply"] if t2 else "",
                            "wall_s": round(t1["wall_s"] + (t2["wall_s"] if t2 else 0.0), 3),
                            "decode_tps": t1["decode_tps"],
                            "budget_forced": t1["budget_forced"] + (t2["budget_forced"] if t2 else 0),
                            "utf8_bad": t1["utf8_bad"] + (t2["utf8_bad"] if t2 else 0),
                            **ev,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows.append(row)
                f.flush()

    summary: dict[str, Any] = {"configs": {}, "elapsed_s": round(time.perf_counter() - t0, 1)}
    for cfg in R1_CONFIGS:
        cid = cfg["id"]
        sub = [r for r in rows if r["cfg"] == cid]
        by_sc = {sc["id"]: round(sum(1 for r in sub if r["scenario"] == sc["id"] and r["overall_pass"]) / max(len([r for r in sub if r["scenario"] == sc["id"]]), 1), 3) for sc in R1_SCENARIOS}
        summary["configs"][cid] = {
            "n": len(sub),
            "overall_ci95": mean_ci95([1.0 if r["overall_pass"] else 0.0 for r in sub]),
            "wall_ci95": mean_ci95([r["wall_s"] for r in sub]),
            "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
            "register_ci95": mean_ci95([r["register_score"] for r in sub]),
            "budget_forced_total": sum(r["budget_forced"] for r in sub),
            "utf8_bad": sum(r["utf8_bad"] for r in sub),
            "by_scenario": by_sc,
        }
    (ADV_OUT_DIR / "r1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[R1] COMPLETE in", summary["elapsed_s"], "s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
