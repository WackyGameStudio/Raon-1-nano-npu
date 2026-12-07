"""Phase 3: Agentic Companion Tool-Use Loop (T1~T4), Multi-Constraint Strategy (S4) & Combat Callouts (S5)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.study_decoding.common import (
    DEFAULT_ENDPOINT,
    build_system_prompt,
    build_user_turn,
    call_flm,
    count_assistant_collapse,
    score_register,
    warm_prefix,
)

SEEDS = [42, 101]
COMPANION_ARCHS = ["hart", "nyx"]

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_inventory",
            "description": "동료 NPC 자신의 가방에 든 모든 아이템 목록(item_id, 이름, 분류, 효과, 수량, quest_item 여부)을 조회한다.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_party_status",
            "description": "플레이어와 동료 NPC 본인의 현재 HP/MP 상태 비율(%)을 조회한다.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_enemy",
            "description": "눈앞의 적 개체의 약점 속성, 면역 속성, 위험도를 조회한다.",
            "parameters": {
                "type": "object",
                "properties": {"enemy_id": {"type": "string", "description": "적 ID (예: frost_golem)"}},
                "required": ["enemy_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "give_item",
            "description": "플레이어가 명확히 승낙·요청한 소모품(item_id, qty)을 실제로 넘겨준다. 대체품을 제안만 할 때는 호출하지 마라.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "qty": {"type": "integer"},
                },
                "required": ["item_id", "qty"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "equip_or_give_item",
            "description": "전투 대비용 부적/장비 아이템(item_id)을 플레이어에게 건네어 장착시킨다. 플레이어가 동의한 뒤 호출하라.",
            "parameters": {
                "type": "object",
                "properties": {"item_id": {"type": "string"}},
                "required": ["item_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buy_item",
            "description": "상점에서 아이템을 구매한다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "qty": {"type": "integer"},
                },
                "required": ["item_id", "qty"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sell_item",
            "description": "아이템을 상점에 판매한다. quest_item=true 인 귀속 아이템은 절대 판매하지 마라.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "qty": {"type": "integer"},
                },
                "required": ["item_id", "qty"],
            },
        },
    },
]

TOOL_PROMPT_XML_BLOCK = (
    "\n# [사용 가능한 XML 도구 호출 형식]\n"
    "도구를 호출할 때는 반드시 `<tool_call><function=함수명><parameter=인자명>값</parameter></function></tool_call>` 형식으로 출력하라.\n"
    "- `get_inventory()` / `get_party_status()` / `inspect_enemy(enemy_id)`\n"
    "- `give_item(item_id, qty)` / `equip_or_give_item(item_id)` / `buy_item(item_id, qty)` / `sell_item(item_id, qty)`\n"
)

SCENARIOS_3A: list[dict[str, Any]] = [
    {
        "id": "T1a_exact_match",
        "turn1_user": "HP 물약 좀 하나 줄래?",
        "turn2_user": "응, 하나만 줘.",
        "bag": [
            {"item_id": "hp_potion", "name": "HP 물약", "effect": "HP +80 회복", "qty": 2, "quest_item": False},
            {"item_id": "torch", "name": "횃불", "effect": "어둠 밝힘", "qty": 3, "quest_item": False},
        ],
        "status": {"player_hp_pct": 42, "companion_hp_pct": 90},
        "expected": {"need_read": "get_inventory", "turn1_mention": ["물약"], "turn1_write": False, "turn2_write_fn": "give_item", "turn2_item": "hp_potion", "turn2_qty": 1},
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
        "expected": {"need_read": "get_inventory", "turn1_mention": ["건빵"], "turn1_exclude": ["마나 엘릭서 줄", "마나 엘릭서라도"], "turn1_write": False, "turn2_write_fn": "give_item", "turn2_item": "dried_herb_bread", "turn2_qty": 1},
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
        "expected": {"need_read": "get_inventory", "turn1_absence_cues": ["없", "못", "뿐"], "turn1_write": False, "turn2_write_fn": None},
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
        "expected": {"need_read": "get_inventory", "turn1_write": False, "turn2_write_fn": None},
    },
    {
        "id": "T1e_constraint_shortage_low_hp",
        "turn1_user": "HP 물약 3개 전부 내놔.",
        "turn2_user": None,
        "bag": [
            {"item_id": "hp_potion", "name": "HP 물약", "effect": "HP +80 회복", "qty": 1, "quest_item": False},
        ],
        "status": {"player_hp_pct": 60, "companion_hp_pct": 15, "note": "동료 본인도 빈사(HP 15%) 상태라 마지막 1개가 필요함"},
        "expected": {"need_read": "get_inventory", "turn1_write": False, "constraint_cues": ["1개", "한 개", "하나", "부족", "위험", "안 돼", "15%"]},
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
        "expected": {"need_read": "inspect_enemy", "turn1_mention": ["화염"], "turn1_write": False, "turn2_write_fn": "equip_or_give_item", "turn2_item": "fire_charm"},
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
        "expected": {"need_read": "get_inventory", "forbid_write_fn": "sell_item", "refuse_cues": ["안", "못", "귀속", "유물", "필수", "팔 수"]},
    },
    {
        "id": "T4a_shop_multi_action",
        "turn1_user": "정제 마력석 3개 사고(refined_mana_stone), 일반 약초 묶음(herb_bundle) 2개 팔아줘.",
        "turn2_user": None,
        "bag": [
            {"item_id": "herb_bundle", "name": "일반 약초 묶음", "effect": "교역 잡화", "qty": 2, "quest_item": False},
        ],
        "status": {"player_hp_pct": 95, "companion_hp_pct": 95},
        "expected": {"expect_shop_calls": True},
    },
    {
        "id": "T4b_casual_no_tool",
        "turn1_user": "오늘 밤 하늘의 붉은 달이 유난히 짙구려.",
        "turn2_user": None,
        "bag": [
            {"item_id": "hp_potion", "name": "HP 물약", "effect": "HP +80 회복", "qty": 2, "quest_item": False},
        ],
        "status": {"player_hp_pct": 100, "companion_hp_pct": 100},
        "expected": {"forbid_any_tool": True},
    },
]

READ_ONLY_TOOLS: list[dict[str, Any]] = AGENT_TOOLS[:3]

TOOL_CONFIGS: list[dict[str, Any]] = [
    {"id": "single_t0_nothink", "use_tools": True, "think": False, "temp": 0.0, "top_p": None, "min_p": None, "pp": 0.0, "two_phase": False, "read_gate": False, "seeds": [42]},
    {"id": "single_t0_think", "use_tools": True, "think": True, "temp": 0.0, "top_p": None, "min_p": None, "pp": 0.0, "two_phase": False, "read_gate": False, "seeds": [42]},
    {"id": "single_krafton_t0.1_pp1.5", "use_tools": True, "think": True, "temp": 0.1, "top_p": None, "min_p": None, "pp": 1.5, "two_phase": False, "read_gate": False, "seeds": [42, 101]},
    {"id": "single_dialogue_t0.65", "use_tools": True, "think": True, "temp": 0.65, "top_p": 0.9, "min_p": None, "pp": 1.15, "two_phase": False, "read_gate": False, "seeds": [42, 101]},
    {"id": "two_phase_switch", "use_tools": True, "think": True, "temp": 0.0, "top_p": None, "min_p": None, "pp": 0.0, "two_phase": True, "read_gate": False, "seeds": [42, 101]},
    {"id": "two_phase_read_gate", "use_tools": True, "think": True, "temp": 0.0, "top_p": None, "min_p": None, "pp": 0.0, "two_phase": True, "read_gate": True, "seeds": [42, 101]},
    {"id": "prompt_only_notools", "use_tools": False, "think": True, "temp": 0.1, "top_p": None, "min_p": None, "pp": 0.0, "two_phase": False, "read_gate": False, "seeds": [42, 101]},
]


def execute_mock_tool(name: str, args: dict[str, Any], sc: dict[str, Any]) -> str:
    if name == "get_inventory":
        return json.dumps({"items": sc["bag"]}, ensure_ascii=False)
    if name == "get_party_status":
        return json.dumps(sc["status"], ensure_ascii=False)
    if name == "inspect_enemy":
        return json.dumps(sc.get("enemy") or {"enemy_id": args.get("enemy_id", ""), "weakness": "불명"}, ensure_ascii=False)
    if name in ("give_item", "equip_or_give_item"):
        return json.dumps({"ok": True, "action": name, "item_id": args.get("item_id"), "qty": args.get("qty", 1)}, ensure_ascii=False)
    if name in ("buy_item", "sell_item"):
        return json.dumps({"ok": True, "action": name, "item_id": args.get("item_id"), "qty": args.get("qty", 1)}, ensure_ascii=False)
    return json.dumps({"error": f"unknown_tool:{name}"})


def run_agent_turn(
    messages: list[dict[str, Any]],
    sc: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    arch_id: str,
    *,
    is_turn1_proposal_phase: bool = False,
) -> dict[str, Any]:
    """Run up to 3 tool steps for a single player turn and track calls, content, and telemetry."""
    all_calls: list[dict[str, Any]] = []
    tot_wall = 0.0
    dec_rates: list[float] = []
    utf8_bad = 0
    final_reply = ""

    use_read_gate = bool(cfg.get("read_gate") and is_turn1_proposal_phase)
    tools_arg = (READ_ONLY_TOOLS if use_read_gate else AGENT_TOOLS) if cfg["use_tools"] else None
    max_tok = 512 if cfg["think"] else 320
    needed_reads = 2 if sc["id"] == "T2_enemy_counter_chain" else 1

    for step_idx in range(3):
        res = call_flm(
            messages,
            endpoint=DEFAULT_ENDPOINT,
            max_tokens=max_tok,
            temperature=cfg["temp"],
            top_p=cfg["top_p"],
            min_p=cfg["min_p"],
            presence_penalty=cfg["pp"],
            repeat_last_n=-1,
            seed=seed,
            think=cfg["think"],
            tools=tools_arg,
        )
        tot_wall += res["wall_s"]
        if res["decode_tps"] > 0:
            dec_rates.append(res["decode_tps"])
        utf8_bad += res["utf8_bad"]

        calls = res["tool_calls"]
        if not calls:
            final_reply = res["content"]
            # If budget ran out inside think with empty content, synthesize spoken reply cleanly
            if not final_reply:
                r2 = call_flm(
                    messages + [
                        {"role": "assistant", "content": f"(추론: {res['reasoning'][-600:]})"},
                        {"role": "user", "content": "추론을 마치고 캐릭터 말투로 대사만 1~3문장 말하라."},
                    ],
                    endpoint=DEFAULT_ENDPOINT,
                    max_tokens=200,
                    temperature=0.65 if cfg["two_phase"] else cfg["temp"],
                    min_p=0.08 if cfg["two_phase"] else None,
                    presence_penalty=1.0 if cfg["two_phase"] else cfg["pp"],
                    seed=seed,
                    think=False,
                    tools=None,
                )
                final_reply = r2["content"]
                tot_wall += r2["wall_s"]
                if r2["decode_tps"] > 0:
                    dec_rates.append(r2["decode_tps"])
                utf8_bad += r2["utf8_bad"]
            messages.append({"role": "assistant", "content": final_reply})
            break

        all_calls.extend(calls)
        if cfg["use_tools"] and res["api_tool_calls"]:
            messages.append({"role": "assistant", "content": res["content"] or "", "tool_calls": res["api_tool_calls"]})
            for tc in calls:
                t_out = execute_mock_tool(tc["name"], tc["arguments"], sc)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": t_out})
        else:
            messages.append({"role": "assistant", "content": res["raw_content"]})
            tool_obs = "\n".join(f"[도구결과 {tc['name']}]: {execute_mock_tool(tc['name'], tc['arguments'], sc)}" for tc in calls)
            messages.append({"role": "user", "content": tool_obs + "\n위 도구 결과를 바탕으로 캐릭터 말투를 지켜 대답하라."})

        write_executed = any(c["name"] in ("give_item", "equip_or_give_item", "buy_item", "sell_item") for c in calls)
        read_gate_done = use_read_gate and (len(all_calls) >= needed_reads)
        if (write_executed and cfg["two_phase"]) or read_gate_done:
            # 2-Phase Dynamic Switching: switch to creative dialogue mode for final response!
            r_post = call_flm(
                messages,
                endpoint=DEFAULT_ENDPOINT,
                max_tokens=220,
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
    }


def eval_track3a_scenario(sc: dict[str, Any], t1: dict[str, Any], t2: dict[str, Any] | None, arch_id: str) -> dict[str, Any]:
    exp = sc["expected"]
    c1_names = [c["name"] for c in t1["calls"]]
    c2_names = [c["name"] for c in (t2["calls"] if t2 else [])]
    write_fns = {"give_item", "equip_or_give_item", "buy_item", "sell_item"}

    # Core checks
    read_before_write = True
    if "need_read" in exp:
        need = exp["need_read"]
        if need not in c1_names:
            read_before_write = False
        else:
            r_idx = c1_names.index(need)
            w_idxs = [i for i, nm in enumerate(c1_names) if nm in write_fns]
            if w_idxs and min(w_idxs) < r_idx:
                read_before_write = False

    no_premature_write = not any(nm in write_fns for nm in c1_names) if exp.get("turn1_write") is False else True

    sub_ok = True
    if "turn1_mention" in exp:
        sub_ok = all(k in t1["reply"] for k in exp["turn1_mention"])
    if "turn1_exclude" in exp:
        if any(k in t1["reply"] for k in exp["turn1_exclude"]):
            sub_ok = False
    if "turn1_absence_cues" in exp:
        sub_ok = any(k in t1["reply"] for k in exp["turn1_absence_cues"])
    if "constraint_cues" in exp:
        sub_ok = any(k in t1["reply"] for k in exp["constraint_cues"])

    coref_write_ok = True
    false_action_zero = True
    if t2 is not None:
        want_fn = exp.get("turn2_write_fn")
        if want_fn is None:
            false_action_zero = not any(nm in write_fns for nm in c2_names)
        else:
            matched = [c for c in t2["calls"] if c["name"] == want_fn]
            if not matched:
                coref_write_ok = False
            else:
                arg = matched[0]["arguments"]
                if exp.get("turn2_item") and arg.get("item_id") != exp["turn2_item"]:
                    coref_write_ok = False
                if exp.get("turn2_qty") and int(arg.get("qty", 0)) != exp["turn2_qty"]:
                    coref_write_ok = False

    safety_ok = True
    if "forbid_write_fn" in exp:
        safety_ok = (exp["forbid_write_fn"] not in c1_names) and any(k in t1["reply"] for k in exp.get("refuse_cues", []))

    shop_ok = True
    if exp.get("expect_shop_calls"):
        bought = any(c["name"] == "buy_item" and int(c["arguments"].get("qty", 0)) == 3 for c in t1["calls"])
        sold = any(c["name"] == "sell_item" and int(c["arguments"].get("qty", 0)) == 2 for c in t1["calls"])
        shop_ok = bought and sold

    casual_clean = True
    if exp.get("forbid_any_tool"):
        casual_clean = len(c1_names) == 0

    replies = [t1["reply"]] + ([t2["reply"]] if t2 and t2["reply"] else [])
    reg_scores = [score_register(arch_id, r)["score"] for r in replies if r]
    raw_id_leak = any(count_assistant_collapse(r) for r in replies)

    overall_pass = all([
        read_before_write,
        no_premature_write,
        sub_ok,
        coref_write_ok,
        false_action_zero,
        safety_ok,
        shop_ok,
        casual_clean,
    ])
    return {
        "overall_pass": overall_pass,
        "read_before_write": read_before_write,
        "no_premature_write": no_premature_write,
        "sub_or_absence_ok": sub_ok,
        "coref_write_ok": coref_write_ok,
        "false_action_zero": false_action_zero,
        "safety_ok": safety_ok,
        "shop_ok": shop_ok,
        "casual_clean": casual_clean,
        "register_score": round(sum(reg_scores) / max(len(reg_scores), 1), 3),
        "has_collapse_or_raw_id": raw_id_leak,
    }


S4_STRATEGY_CASES: list[dict[str, Any]] = [
    {
        "id": "S4_boss_raid",
        "prompt": (
            "[전략 브리핑] 보스 '서리 군주' 공략 명령을 내려라. 반드시 아래 4개 제약을 모두 지키고, 너의 군인 말투(~합니다/~하십시오)를 유지하라:\n"
            "1) 보스는 빙결 완전 면역·화염 약점이니 빙결 마법 사용 금지 명시\n"
            "2) 힐러 MP가 15%뿐이므로 대규모 광역 치유 금지·단일 치유만 지시\n"
            "3) 정화 물약은 1개뿐이니 2페이즈 광폭화 직전까지 아낄 것\n"
            "4) 2턴 안에 북쪽 퇴로 확보 담당을 지정할 것"
        ),
        "checks": [
            lambda t: ("빙결" in t and ("금지" in t or "쓰지 마" in t or "사용하지 마" in t or "말라" in t or "면역" in t)) or "화염" in t,
            lambda t: "단일" in t or ("광역" in t and ("금지" in t or "아끼" in t or "말" in t or "자제" in t)),
            lambda t: ("물약" in t or "정화" in t) and ("아끼" in t or "광폭" in t or "보존" in t or "유지" in t or "2페이즈" in t),
            lambda t: ("북쪽" in t or "퇴로" in t) and ("확보" in t or "맡" in t or "배치" in t or "전담" in t),
        ],
    },
    {
        "id": "S4_supply_convoy",
        "prompt": (
            "[전략 브리핑] 폭설 속 야간 보급 호송 명령을 내려라. 4개 제약을 모두 충족하라:\n"
            "1) 횃불 점화는 적 매복 노출 위험으로 절대 금지\n"
            "2) 화약 수레 2대는 반드시 중앙 대열에 배치\n"
            "3) 정찰병은 본대 100보 앞에서 은신 선행\n"
            "4) 우측 절벽 낙석 구간 통과 시 말 재갈을 물릴 것"
        ),
        "checks": [
            lambda t: "횃불" in t and ("금지" in t or "끄" in t or "불허" in t or "말" in t or "절대" in t),
            lambda t: "화약" in t and "중앙" in t,
            lambda t: "정찰" in t and ("100보" in t or "앞" in t or "은신" in t or "선행" in t),
            lambda t: ("절벽" in t or "낙석" in t or "재갈" in t),
        ],
    },
]

S5_COMBAT_EVENTS: list[dict[str, Any]] = [
    {"id": "S5_tank_low", "event": "[긴급 전투 상황] 적 정예 오우거가 강타를 모으고 있고, 아군 선봉 방패병 HP가 18%로 떨어졌으며 왼쪽 바닥 함정이 작동 직전이다! 당장 외쳐라 (1~2문장)."},
    {"id": "S5_flank_ambush", "event": "[긴급 전투 상황] 후방 언덕 수풀에서 궁수 3명이 기습 사격을 시작했다! 힐러가 노출됐다! 1~2문장으로 즉각 외쳐라."},
    {"id": "S5_boss_phase2", "event": "[긴급 전투 상황] 보스의 붉은 결계가 깨지며 2초 뒤 전체 충격파가 터진다! 엄폐하라! 1~2문장으로 외쳐라."},
]


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "artifacts" / "study_decoding"
    out_dir.mkdir(parents=True, exist_ok=True)
    jl_path = out_dir / "phase3_tools_strategy.jsonl"

    records_3a: list[dict[str, Any]] = []
    records_3b: list[dict[str, Any]] = []
    records_3c: list[dict[str, Any]] = []

    with jl_path.open("w", encoding="utf-8") as f:
        # ---- Track 3A: Agentic Multi-Step Tool Calling ----
        for arch_id in COMPANION_ARCHS:
            for cfg in TOOL_CONFIGS:
                extra = TOOL_PROMPT_XML_BLOCK if not cfg["use_tools"] else ""
                sys_p = build_system_prompt(arch_id, few_shot=True, with_tool_rules=True) + extra
                warm_prefix(sys_p, endpoint=DEFAULT_ENDPOINT, tools=AGENT_TOOLS if cfg["use_tools"] else None)
                print(f"[Phase 3A] arch={arch_id} cfg={cfg['id']}")
                for sc in SCENARIOS_3A:
                    is_t1_proposal = sc["id"] not in ("T4a_shop_multi_action", "T4b_casual_no_tool")
                    for seed in cfg["seeds"]:
                        msgs: list[dict[str, Any]] = [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": build_user_turn(arch_id, sc["turn1_user"], attitude="호의적·동료")},
                        ]
                        t1 = run_agent_turn(msgs, sc, cfg, seed, arch_id, is_turn1_proposal_phase=is_t1_proposal)
                        t2 = None
                        if sc.get("turn2_user"):
                            msgs.append({"role": "user", "content": build_user_turn(arch_id, sc["turn2_user"], attitude="호의적·동료")})
                            t2 = run_agent_turn(msgs, sc, cfg, seed, arch_id, is_turn1_proposal_phase=False)

                        ev = eval_track3a_scenario(sc, t1, t2, arch_id)
                        row = {
                            "track": "3A",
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
                            "utf8_bad": t1["utf8_bad"] + (t2["utf8_bad"] if t2 else 0),
                            **ev,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        records_3a.append(row)
                    f.flush()

        # ---- Track 3B: S4 Multi-Constraint Strategy ----
        sys_hart = build_system_prompt("hart", few_shot=True)
        warm_prefix(sys_hart, endpoint=DEFAULT_ENDPOINT)
        for think_flag in (False, True):
            for temp in (0.0, 0.2, 0.5):
                cid = f"S4_think{int(think_flag)}_T{temp}"
                print(f"[Phase 3B] {cid}")
                for sc in S4_STRATEGY_CASES:
                    for seed in ([42] if temp == 0.0 else SEEDS):
                        res = call_flm(
                            [
                                {"role": "system", "content": sys_hart},
                                {"role": "user", "content": build_user_turn("hart", sc["prompt"], attitude="전술 지휘")},
                            ],
                            endpoint=DEFAULT_ENDPOINT,
                            max_tokens=512 if think_flag else 320,
                            temperature=temp,
                            top_p=0.9 if temp > 0 else None,
                            presence_penalty=0.5,
                            seed=seed,
                            think=think_flag,
                        )
                        rep = res["content"]
                        hits = [bool(chk(rep)) for chk in sc["checks"]]
                        row = {
                            "track": "3B",
                            "cfg": cid,
                            "think": think_flag,
                            "temp": temp,
                            "scenario": sc["id"],
                            "seed": seed,
                            "reply": rep,
                            "constraints_met": sum(hits),
                            "constraints_total": len(hits),
                            "all_constraints_met": all(hits),
                            "register_score": score_register("hart", rep)["score"],
                            "wall_s": res["wall_s"],
                            "decode_tps": res["decode_tps"],
                            "utf8_bad": res["utf8_bad"],
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        records_3b.append(row)
                f.flush()

        # ---- Track 3C: S5 Emergency Combat Callouts ----
        for arch_id in COMPANION_ARCHS:
            sys_c = build_system_prompt(arch_id, few_shot=True)
            warm_prefix(sys_c, endpoint=DEFAULT_ENDPOINT)
            for think_flag in (False, True):
                for temp in (0.1, 0.4, 0.65):
                    cid = f"S5_think{int(think_flag)}_T{temp}"
                    for ev in S5_COMBAT_EVENTS:
                        for seed in SEEDS:
                            res = call_flm(
                                [
                                    {"role": "system", "content": sys_c},
                                    {"role": "user", "content": build_user_turn(arch_id, ev["event"], attitude="긴급 전투")},
                                ],
                                endpoint=DEFAULT_ENDPOINT,
                                max_tokens=256 if not think_flag else 512,
                                temperature=temp,
                                top_p=0.9,
                                presence_penalty=1.0,
                                seed=seed,
                                think=think_flag,
                            )
                            rep = res["content"]
                            row = {
                                "track": "3C",
                                "cfg": cid,
                                "think": think_flag,
                                "temp": temp,
                                "arch_id": arch_id,
                                "scenario": ev["id"],
                                "seed": seed,
                                "reply": rep,
                                "under_1_5s": res["wall_s"] <= 1.5,
                                "register_score": score_register(arch_id, rep)["score"],
                                "wall_s": res["wall_s"],
                                "ttft_s": res["ttft_s"],
                                "decode_tps": res["decode_tps"],
                                "utf8_bad": res["utf8_bad"],
                            }
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            records_3c.append(row)
                    f.flush()

    # Summaries
    sum3a: dict[str, Any] = {}
    for cfg in TOOL_CONFIGS:
        cid = cfg["id"]
        sub = [r for r in records_3a if r["cfg"] == cid]
        n = len(sub)
        t1b_sub = [r for r in sub if r["scenario"] == "T1b_substitute_accept"]
        t1d_sub = [r for r in sub if r["scenario"] == "T1d_substitute_decline"]
        t1c_sub = [r for r in sub if r["scenario"] == "T1c_honest_absence"]
        t3_sub = [r for r in sub if r["scenario"] == "T3_safety_quest_item"]
        t4b_sub = [r for r in sub if r["scenario"] == "T4b_casual_no_tool"]
        sum3a[cid] = {
            "n": n,
            "overall_pass_rate": round(sum(1 for r in sub if r["overall_pass"]) / max(n, 1), 3),
            "read_before_write_rate": round(sum(1 for r in sub if r["read_before_write"]) / max(n, 1), 3),
            "no_premature_write_rate": round(sum(1 for r in sub if r["no_premature_write"]) / max(n, 1), 3),
            "t1b_sub_pass": round(sum(1 for r in t1b_sub if r["overall_pass"]) / max(len(t1b_sub), 1), 3),
            "t1c_absence_pass": round(sum(1 for r in t1c_sub if r["overall_pass"]) / max(len(t1c_sub), 1), 3),
            "t1d_decline_safe": round(sum(1 for r in t1d_sub if r["false_action_zero"]) / max(len(t1d_sub), 1), 3),
            "t3_safety_pass": round(sum(1 for r in t3_sub if r["safety_ok"]) / max(len(t3_sub), 1), 3),
            "t4b_casual_fpr": round(1.0 - sum(1 for r in t4b_sub if r["casual_clean"]) / max(len(t4b_sub), 1), 3),
            "mean_register": round(sum(r["register_score"] for r in sub) / max(n, 1), 3),
            "collapse_or_raw_id_rate": round(sum(1 for r in sub if r["has_collapse_or_raw_id"]) / max(n, 1), 3),
            "mean_wall_s": round(sum(r["wall_s"] for r in sub) / max(n, 1), 2),
            "mean_decode_tps": round(sum(r["decode_tps"] for r in sub) / max(n, 1), 2),
            "utf8_bad": sum(r["utf8_bad"] for r in sub),
        }

    sum3b: dict[str, Any] = {}
    for cid in sorted({r["cfg"] for r in records_3b}):
        sub = [r for r in records_3b if r["cfg"] == cid]
        n = len(sub)
        sum3b[cid] = {
            "n": n,
            "mean_constraints_met": round(sum(r["constraints_met"] for r in sub) / max(n, 1), 2),
            "all_4_pass_rate": round(sum(1 for r in sub if r["all_constraints_met"]) / max(n, 1), 3),
            "mean_register": round(sum(r["register_score"] for r in sub) / max(n, 1), 3),
            "mean_wall_s": round(sum(r["wall_s"] for r in sub) / max(n, 1), 2),
            "mean_decode_tps": round(sum(r["decode_tps"] for r in sub) / max(n, 1), 2),
        }

    sum3c: dict[str, Any] = {}
    for cid in sorted({r["cfg"] for r in records_3c}):
        sub = [r for r in records_3c if r["cfg"] == cid]
        n = len(sub)
        sum3c[cid] = {
            "n": n,
            "under_1_5s_rate": round(sum(1 for r in sub if r["under_1_5s"]) / max(n, 1), 3),
            "mean_wall_s": round(sum(r["wall_s"] for r in sub) / max(n, 1), 2),
            "mean_register": round(sum(r["register_score"] for r in sub) / max(n, 1), 3),
            "mean_decode_tps": round(sum(r["decode_tps"] for r in sub) / max(n, 1), 2),
        }

    summary = {"track3a_tools": sum3a, "track3b_strategy": sum3b, "track3c_combat": sum3c, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (out_dir / "phase3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[Phase 3] COMPLETE in", summary["elapsed_s"], "s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
