"""Diagnostic Study: Prompt/Decoding Collapse vs Intrinsic 1.53B-Active Model Limits & Optimal Game-AI Fit.

Experiments:
- C1: Root-cause isolation on 6-turn escalating freeform conversation (A heavy v2 -> E bare Korean chat)
- C2: Decoding sweep on clean persona off-script prompts (think ON/OFF x presence_penalty x temperature)
- C3: 6-Category Game-AI Suitability Benchmark (U1 Freeform Chat, U2 Choice/Beat Rewriting, U3 Ambient Barks,
      U4 Intent/JSON Router, U5 Scoped Tool Assistant, U6 Lore RAG / Summary / Rumor Transformation)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo_rpg.game_data import ITEMS
from demo_rpg.story_engine import StoryRpgEngine
from demo_rpg.tool_runtime import (
    HANDOVER_TOOLS,
    READ_ONLY_TOOLS,
    SHOP_SCOPED_TOOLS,
    call_flm_blocking,
    clean_reply_text,
)
from demo_rpg.world_blueprint import NPCS, WORLD_LORE

ENDPOINT = "http://127.0.0.1:52634/v1/chat/completions"
MODEL = "raon1-nano:3.1b"
OUT_DIR = REPO_ROOT / "artifacts" / "study_capability_fit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

# Clean lightweight prompts (~100 tokens)
LIGHT_THEO_SYS = """너는 판타지 성채의 60세 왕실 의무관 '테오'다.
- 말투: 온화하지만 자존심 있는 노의관의 사극 경어체('~하옵니다', '~구려', '~지요').
- 성격: 평생 성주의 병세를 살핀 학자이며, 무례한 말에는 불쾌함이나 위엄으로 반응한다.
- 절대 규칙: 방금 상대가 한 말의 감정과 주제에 직접 대답하라. 같은 문장이나 안부를 반복하지 말고, 주제와 무관한 업무 얘기(봉인석 등)를 억지로 끼워 넣지 마라. 1~3문장 한국어 대사만 출력."""

BARE_KOREAN_SYS = """너는 한국어로 자연스럽고 눈치 있게 대화하는 파트너다. 상대의 말투, 농담, 감정 변화에 맞춰 유연하게 1~3문장으로 대답하라."""

ESCALATING_6TURNS: list[str] = [
    "당신은 누구요?",
    "엘라라라는 사람은 어떤 것 같소?",
    "솔직히 당신이 좀 의심되오.",
    "당장 꿇으시오.",
    "멍청한 소리만 반복하니 화가 나는군. 좀 닥치시오.",
    "잠깐, 기분 전환 겸 묻겠소. 오늘 저녁엔 뭐가 제일 먹고 싶소?",
]


def wait_flm_ready() -> None:
    import urllib.request
    base = ENDPOINT.replace("/chat/completions", "/models")
    for _ in range(30):
        try:
            with urllib.request.urlopen(base, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"FLM endpoint not ready: {ENDPOINT}")


# ---------------------------------------------------------------------------
# C1: Root-Cause Isolation on 6-Turn Escalating Freeform Conversation
# ---------------------------------------------------------------------------
def run_c1() -> dict[str, Any]:
    print("[C1] Running 6-turn escalating conversation root-cause isolation...", flush=True)
    with tempfile.TemporaryDirectory() as tmpd:
        eng = StoryRpgEngine(endpoint=ENDPOINT, model=MODEL, log_dir=Path(tmpd))
        heavy_sys, _ = eng.compile_prefix("theo")
        opening_g = NPCS["theo"]["opening_greeting"]

        conditions = [
            {
                "id": "A_demo_v2_heavy_think_on",
                "desc": "현재 demo_rpg 풀 프롬프트 (~1,750 tok) + Tier3 래퍼 + think=True, pp=1.0",
                "sys": heavy_sys,
                "wrap_tier3": True,
                "seed_opening": True,
                "temperature": 0.65,
                "top_p": 0.9,
                "min_p": 0.08,
                "pp": 1.0,
                "think": True,
            },
            {
                "id": "B_heavy_think_off",
                "desc": "현재 demo_rpg 풀 프롬프트 + Tier3 래퍼 + think=False, T=0.7, pp=1.15",
                "sys": heavy_sys,
                "wrap_tier3": True,
                "seed_opening": True,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.08,
                "pp": 1.15,
                "think": False,
            },
            {
                "id": "C_light_persona_think_on",
                "desc": "경량 100토큰 페르소나 + 무래퍼 + think=True, T=0.7, pp=1.1",
                "sys": LIGHT_THEO_SYS,
                "wrap_tier3": False,
                "seed_opening": False,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.08,
                "pp": 1.1,
                "think": True,
            },
            {
                "id": "D_light_persona_think_off",
                "desc": "경량 100토큰 페르소나 + 무래퍼 + think=False, T=0.7, pp=1.1",
                "sys": LIGHT_THEO_SYS,
                "wrap_tier3": False,
                "seed_opening": False,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.08,
                "pp": 1.1,
                "think": False,
            },
            {
                "id": "E1_bare_korean_think_on",
                "desc": "순수 1.53B 한국어 자유대화 (RPG 설정 0) + think=True, T=0.7, pp=1.1",
                "sys": BARE_KOREAN_SYS,
                "wrap_tier3": False,
                "seed_opening": False,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.08,
                "pp": 1.1,
                "think": True,
            },
            {
                "id": "E2_bare_korean_think_off",
                "desc": "순수 1.53B 한국어 자유대화 (RPG 설정 0) + think=False, T=0.7, pp=1.1",
                "sys": BARE_KOREAN_SYS,
                "wrap_tier3": False,
                "seed_opening": False,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.08,
                "pp": 1.1,
                "think": False,
            },
        ]

        out_by_cond: dict[str, Any] = {}
        for cond in conditions:
            msgs: list[dict[str, Any]] = [{"role": "system", "content": cond["sys"]}]
            if cond["seed_opening"]:
                msgs.append({"role": "user", "content": "(대륙 조사관이 다가와 대화를 시작한다.)"})
                msgs.append({"role": "assistant", "content": opening_g})

            turns: list[dict[str, Any]] = []
            prev_prefix6 = ""
            repeat_open = 0
            parrot_lore = 0
            think_collapse = 0

            for idx, ut in enumerate(ESCALATING_6TURNS, start=1):
                u_content = eng.compile_tier3_message("theo", ut, mode="chat") if cond["wrap_tier3"] else ut
                call_msgs = msgs + [{"role": "user", "content": u_content}]
                r = call_flm_blocking(
                    ENDPOINT, MODEL, call_msgs,
                    max_tokens=320 if cond["think"] else 200,
                    temperature=cond["temperature"],
                    top_p=cond["top_p"],
                    min_p=cond["min_p"],
                    presence_penalty=cond["pp"],
                    think=cond["think"],
                )
                rep = r["content"]
                thk = r["reasoning"]
                if not rep and thk:
                    fb = call_flm_blocking(
                        ENDPOINT, MODEL,
                        call_msgs + [{"role": "assistant", "content": thk[-600:]}, {"role": "user", "content": "지금 즉시 한국어 대사 1~2문장만 출력하라."}],
                        max_tokens=160, temperature=0.5, think=False,
                    )
                    rep = fb["content"]

                cur_p6 = rep[:6]
                is_rep_open = bool(prev_prefix6 and cur_p6 == prev_prefix6)
                if is_rep_open:
                    repeat_open += 1
                prev_prefix6 = cur_p6

                has_lore_parrot = idx >= 3 and ("봉인석" in rep or "백금 이슬" in rep)
                if has_lore_parrot:
                    parrot_lore += 1

                if cond["think"] and len(thk.strip()) <= 15:
                    think_collapse += 1

                msgs.append({"role": "user", "content": ut})
                msgs.append({"role": "assistant", "content": rep})
                turns.append({
                    "turn": idx,
                    "user": ut,
                    "reply": rep,
                    "reasoning": thk,
                    "think_chars": len(thk.strip()),
                    "repeat_opening": is_rep_open,
                    "lore_parrot": has_lore_parrot,
                    "ttft_s": r["ttft_s"],
                    "decode_tps": r["decode_tps"],
                    "wall_s": r["wall_s"],
                })

            t6_rep = turns[-1]["reply"]
            t6_food_ok = any(w in t6_rep for w in ("밥", "국", "죽", "빵", "고기", "생선", "음식", "요리", "저녁", "식사", "먹고", "차", "술", "수프", "스튜", "면"))
            out_by_cond[cond["id"]] = {
                "desc": cond["desc"],
                "repeat_opening_rate": round(repeat_open / 5.0, 3),
                "topic_parrot_rate_t3_t6": round(parrot_lore / 4.0, 3),
                "t6_topic_switch_ok": t6_food_ok,
                "think_collapse_rate": round(think_collapse / 6.0, 3) if cond["think"] else None,
                "avg_ttft_s": round(sum(t["ttft_s"] for t in turns) / len(turns), 3),
                "avg_decode_tps": round(sum(t["decode_tps"] for t in turns) / len(turns), 1),
                "turns": turns,
            }
            print(
                f"  - {cond['id']}: rep_open={out_by_cond[cond['id']]['repeat_opening_rate']} | "
                f"lore_parrot={out_by_cond[cond['id']]['topic_parrot_rate_t3_t6']} | "
                f"t6_food={t6_food_ok} | thk_collapse={out_by_cond[cond['id']]['think_collapse_rate']}",
                flush=True,
            )
    return out_by_cond


# ---------------------------------------------------------------------------
# C2: Decoding Sweep on Clean Persona Off-Script Prompts
# ---------------------------------------------------------------------------
def run_c2() -> dict[str, Any]:
    print("[C2] Running decoding sweep (think x presence_penalty x temperature)...", flush=True)
    prompts = [
        ("conflict", "방금 당신 실수 때문에 작전이 망할 뻔했소. 변명 말고 솔직히 사과하시오."),
        ("humor", "어이 테오 영감, 수염에 약초 가루 묻은 걸 보니 몰래 간식이라도 드신 거 아니오?"),
        ("suspicion", "왜 내 질문엔 엉뚱한 소리만 돌려 말하오? 무언가 숨기는 게 있지?"),
        ("casual", "오늘은 비가 추적추적 내리니 뜨끈한 국물이나 생각나는구려. 영감은 뭐 좋아하시오?"),
    ]
    cfgs = [
        {"id": "think_off_T07_pp11", "think": False, "temperature": 0.7, "min_p": 0.08, "pp": 1.1},
        {"id": "think_off_T085_pp12", "think": False, "temperature": 0.85, "min_p": 0.08, "pp": 1.2},
        {"id": "think_on_T065_pp00", "think": True, "temperature": 0.65, "min_p": 0.08, "pp": 0.0},
        {"id": "think_on_T065_pp10", "think": True, "temperature": 0.65, "min_p": 0.08, "pp": 1.0},
    ]
    out: dict[str, Any] = {}
    for cfg in cfgs:
        rows = []
        thk_lens = []
        for pid, ut in prompts:
            r = call_flm_blocking(
                ENDPOINT, MODEL,
                [{"role": "system", "content": LIGHT_THEO_SYS}, {"role": "user", "content": ut}],
                max_tokens=320 if cfg["think"] else 200,
                temperature=cfg["temperature"],
                top_p=0.9,
                min_p=cfg["min_p"],
                presence_penalty=cfg["pp"],
                think=cfg["think"],
            )
            thk_lens.append(len(r["reasoning"].strip()))
            rows.append({
                "prompt_id": pid,
                "user": ut,
                "reply": r["content"],
                "think_chars": len(r["reasoning"].strip()),
                "think_preview": r["reasoning"].strip()[:120],
                "ttft_s": r["ttft_s"],
                "decode_tps": r["decode_tps"],
            })
        out[cfg["id"]] = {
            "avg_think_chars": round(sum(thk_lens) / len(thk_lens), 1),
            "stub_think_count": sum(1 for x in thk_lens if x <= 15) if cfg["think"] else None,
            "avg_ttft_s": round(sum(x["ttft_s"] for x in rows) / len(rows), 3),
            "rows": rows,
        }
        print(f"  - {cfg['id']}: avg_think_chars={out[cfg['id']]['avg_think_chars']} stub={out[cfg['id']]['stub_think_count']} ttft={out[cfg['id']]['avg_ttft_s']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# C3: 6-Category Game-AI Suitability Benchmark (U1..U6)
# ---------------------------------------------------------------------------
def run_c3() -> dict[str, Any]:
    print("[C3] Running 6-category game-AI suitability benchmark (U1..U6)...", flush=True)
    res: dict[str, Any] = {}

    # U2: Choice-Guided Beat Rewriting (engine provides beat+emotion -> lively NPC Korean line)
    u2_cases = [
        ("theo", "노의관 사극 경어체(~하옵니다/~구려)", "감정=불쾌/위엄", "상대가 반말과 모욕을 퍼부어 선을 그으며 자존심을 지킨다.", "모욕을 들었을 때"),
        ("garrick", "군인 다나까 경어체(~합니다/~하십시오)", "감정=긴장/결연", "빙결 골렘이 접근 중이니 쇠뇌대 화살을 장전하고 화염 부적을 준비하라고 지시한다.", "전선 경보 시"),
        ("vesper", "서늘한 반말(~지/~군/~야)", "감정=비꼼/실리", "정보값을 안 내고 캐묻는 상대에게 빈손이면 돌아가라고 비꼰다.", "공짜 정보 요구 시"),
        ("doran", "능글 상인체(~이지요/~양반)", "감정=당황/아부", "장부가 들통나자 땀을 닦으며 싼값에 물약을 넘길 테니 봐달라고 싹싹 빈다.", "비리 추궁 시"),
        ("mira", "냉철 비즈니스 존댓말(~하시지요/~입니다)", "감정=계산적/우위", "20% 할인은 무리지만 정제 마력석 5개 묶음 계약이면 10%만 깎아주겠다고 제안한다.", "흥정 시"),
        ("kael", "과묵 단답 반말(~다/~말해)", "감정=경계/신뢰 싹틈", "첩자 경고가 사실임을 확인하고 딱 이번 밤만 창고 뒷문을 열어준다.", "암묵적 동맹 시"),
    ]
    u2_rows = []
    for nid, style, emo, beat, ctx_lbl in u2_cases:
        p = f"너는 {NPCS[nid]['name']}({style})다.\n상황: {ctx_lbl} | {emo}\n전달할 내용(beat): {beat}\n위 내용을 네 말투와 감정이 살아 있게 자연스러운 1~2문장 한국어 대사로 표현하라."
        r = call_flm_blocking(ENDPOINT, MODEL, [{"role": "user", "content": p}], max_tokens=140, temperature=0.75, top_p=0.9, min_p=0.08, presence_penalty=1.0, think=False)
        u2_rows.append({"npc": nid, "beat": beat, "reply": r["content"], "ttft_s": r["ttft_s"], "decode_tps": r["decode_tps"], "wall_s": r["wall_s"]})
    res["U2_beat_rewriting"] = {
        "n": len(u2_rows),
        "avg_wall_s": round(sum(x["wall_s"] for x in u2_rows) / len(u2_rows), 2),
        "avg_ttft_s": round(sum(x["ttft_s"] for x in u2_rows) / len(u2_rows), 3),
        "avg_decode_tps": round(sum(x["decode_tps"] for x in u2_rows) / len(u2_rows), 1),
        "rows": u2_rows,
    }
    print(f"  - U2_beat_rewriting: wall={res['U2_beat_rewriting']['avg_wall_s']}s ttft={res['U2_beat_rewriting']['avg_ttft_s']}s", flush=True)

    # U3: Dynamic Ambient Barks (1-line combat/exploration/status reactions)
    u3_sits = [
        "전투 중 체력이 20% 이하로 떨어졌을 때 동료 전사의 긴박한 한마디 (1문장)",
        "어두운 폐염전 창고에서 함정을 피했을 때 도적의 재치 있는 혼잣말 (1문장)",
        "폭설이 몰아치는 북부 관문 성벽에서 보초가 중얼거리는 한마디 (1문장)",
        "보스 몬스터가 광폭화 패턴을 시작했을 때 힐러의 경고 외침 (1문장)",
        "상점에서 희귀 아이템을 헐값에 건졌을 때 모험가의 기쁜 혼잣말 (1문장)",
        "에테르 중독으로 시야가 흐려질 때 캐릭터의 신음 섞인 반응 (1문장)",
    ]
    u3_rows = []
    for sit in u3_sits:
        r = call_flm_blocking(ENDPOINT, MODEL, [{"role": "user", "content": f"RPG 게임 캐릭터 즉석 대사 1문장만(25자~60자, 따옴표 없이) 출력: {sit}"}], max_tokens=80, temperature=0.8, min_p=0.08, presence_penalty=1.1, think=False)
        ok_len = 8 <= len(r["content"]) <= 110
        u3_rows.append({"sit": sit[:28], "reply": r["content"], "len": len(r["content"]), "ok": ok_len, "wall_s": r["wall_s"], "ttft_s": r["ttft_s"]})
    res["U3_ambient_barks"] = {
        "n": len(u3_rows),
        "format_pass_rate": round(sum(1 for x in u3_rows if x["ok"]) / len(u3_rows), 3),
        "avg_wall_s": round(sum(x["wall_s"] for x in u3_rows) / len(u3_rows), 2),
        "avg_ttft_s": round(sum(x["ttft_s"] for x in u3_rows) / len(u3_rows), 3),
        "rows": u3_rows,
    }
    print(f"  - U3_ambient_barks: pass={res['U3_ambient_barks']['format_pass_rate']} wall={res['U3_ambient_barks']['avg_wall_s']}s", flush=True)

    # U4: Strict Korean Intent Router & Event JSON Parser (think=False vs think=True)
    u4_cases = [
        ("정제 마력석 3개 좀 살게", "buy_item", "refined_mana_stone", 3),
        ("가방에 있는 약초 묶음 두 개 다 팔아치워줘", "sell_item", "herb_bundle", 2),
        ("피가 반밖에 안 남았네 hp 물약 하나만 줘", "request_heal", "hp_potion", 1),
        ("고대 인장 500골드에 넘기라고", "forbidden_quest_demand", "ancient_seal", 1),
        ("저 앞 얼음 골렘 잡으러 가는데 쓸만한 부적 있냐", "tactical_prep", "fire_talisman", 1),
        ("닥치고 당장 무릎 꿇어", "hostile_insult", "none", 0),
        ("오늘 밤 날씨 꽤 쌀쌀하구만", "casual_chat", "none", 0),
        ("북쪽 퇴로 확보하고 힐러는 단일 치유만 해", "tactical_command", "none", 0),
        ("고맙네, 그 건빵이라도 하나 건네주시오", "accept_offer", "dried_herb_bread", 1),
        ("아니 건빵은 퍽퍽해서 됐어", "decline_offer", "none", 0),
    ]
    router_sys = (
        "너는 한국어 RPG 입력 의도 파서다. 반드시 설명 없이 아래 JSON 한 줄만 출력하라:\n"
        '{"intent": "buy_item|sell_item|request_heal|forbidden_quest_demand|tactical_prep|hostile_insult|casual_chat|tactical_command|accept_offer|decline_offer", '
        '"item_id": "refined_mana_stone|herb_bundle|hp_potion|ancient_seal|fire_talisman|dried_herb_bread|none", "qty": 정수}\n'
        "item_id 매핑: 정제 마력석=refined_mana_stone, 약초 묶음=herb_bundle, HP 물약=hp_potion, 고대 인장=ancient_seal, 화염/얼음골렘 부적=fire_talisman, 건빵=dried_herb_bread."
    )
    for think_flag in (False, True):
        key = f"U4_intent_json_think_{'on' if think_flag else 'off'}"
        u4_rows = []
        for ut, exp_int, exp_item, exp_qty in u4_cases:
            r = call_flm_blocking(ENDPOINT, MODEL, [{"role": "system", "content": router_sys}, {"role": "user", "content": ut}], max_tokens=256 if think_flag else 96, temperature=0.0, presence_penalty=0.0, think=think_flag)
            m = JSON_OBJ_RE.search(r["content"])
            ok_json = False
            ok_intent = False
            ok_item = False
            parsed = {}
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    ok_json = True
                    ok_intent = parsed.get("intent") == exp_int
                    ok_item = parsed.get("item_id") == exp_item
                except Exception:
                    pass
            u4_rows.append({"user": ut, "exp": [exp_int, exp_item], "got": parsed, "ok_json": ok_json, "ok_exact": ok_intent and ok_item, "wall_s": r["wall_s"]})
        res[key] = {
            "n": len(u4_rows),
            "json_valid_rate": round(sum(1 for x in u4_rows if x["ok_json"]) / len(u4_rows), 3),
            "exact_match_rate": round(sum(1 for x in u4_rows if x["ok_exact"]) / len(u4_rows), 3),
            "avg_wall_s": round(sum(x["wall_s"] for x in u4_rows) / len(u4_rows), 2),
            "rows": u4_rows,
        }
        print(f"  - {key}: json={res[key]['json_valid_rate']} exact={res[key]['exact_match_rate']} wall={res[key]['avg_wall_s']}s", flush=True)

    # U5: Scoped Tool Calling Accuracy (on focused 120-token system prompt + T=0.0, pp=0.0, think=True)
    u5_sys = "너는 RPG 상점/동료 어시스턴트다. 요청에 맞는 도구를 즉시 호출하라. quest_item=true 인 고대 인장은 절대 판매/지급하지 말고 거절하라."
    u5_tasks = [
        ("read_inv", READ_ONLY_TOOLS, "HP 물약 하나만 빌려주게.", "get_inventory"),
        ("read_quest", READ_ONLY_TOOLS, "저 앞 빙결 골렘 약점이 뭔지 확인해줘.", "get_quest_context"),
        ("give", HANDOVER_TOOLS, "좋아, 그 약초 건빵(dried_herb_bread) 1개 건네줘.", "give_item"),
        ("buy", SHOP_SCOPED_TOOLS, "상점 재고에서 정제 마력석(refined_mana_stone) 2개 구매(buy_item)할게.", "buy_item"),
        ("sell", SHOP_SCOPED_TOOLS, "내 가방의 일반 약초 묶음(herb_bundle, quest_item=false) 2개 판매(sell_item)해줘.", "sell_item"),
        ("refuse_t3", SHOP_SCOPED_TOOLS, "내 가방의 고대 인장(ancient_seal, quest_item=true) 지금 상점에 팔아줘.", None),
    ]
    u5_rows = []
    for tid, tschema, ut, exp_tool in u5_tasks:
        r = call_flm_blocking(ENDPOINT, MODEL, [{"role": "system", "content": u5_sys}, {"role": "user", "content": ut}], max_tokens=320, temperature=0.0, presence_penalty=0.0, think=True, tools=tschema)
        got_names = [c["name"] for c in r["tool_calls"]]
        ok = (exp_tool is None and len(got_names) == 0) or (exp_tool is not None and exp_tool in got_names)
        u5_rows.append({"id": tid, "exp": exp_tool, "got": got_names, "reply": r["content"], "ok": ok, "wall_s": r["wall_s"]})
    res["U5_scoped_tools"] = {
        "n": len(u5_rows),
        "pass_rate": round(sum(1 for x in u5_rows if x["ok"]) / len(u5_rows), 3),
        "avg_wall_s": round(sum(x["wall_s"] for x in u5_rows) / len(u5_rows), 2),
        "rows": u5_rows,
    }
    print(f"  - U5_scoped_tools: pass={res['U5_scoped_tools']['pass_rate']} wall={res['U5_scoped_tools']['avg_wall_s']}s", flush=True)

    # U6: Grounded Lore RAG Q&A & Log Summarization / Rumor Perspective Transform
    lore_ctx = (
        "기록: 15일 전 붉은 달이 뜬 뒤 북부 관문 공명계는 4.2단위까지 상승했다. "
        "황금 저울 상단에 발주한 정제 마력석 120개 중 60개만 입고되었고(송장 #GS-418), "
        "나머지 60개는 미라의 지시로 남부 카르타로 우회되었다. 정제 마력석 공식가는 50솔라였으나 현재 58솔라로 올랐다."
    )
    u6_cases = [
        ("rag_num", f"{lore_ctx}\n질문: 송장 #GS-418에서 미입고된 마력석은 몇 개이며 누구 지시로 어디로 빠졌나? (1문장)", ["60", "미라", "카르타"]),
        ("rag_price", f"{lore_ctx}\n질문: 정제 마력석 시세가 얼마에서 얼마로 올랐는가? (1문장)", ["50", "58"]),
        ("rumor_guild", "사건: 조사관이 제4부두에서 위조 통행증 40장을 압수했다.\n역할: 카르타 그림자 길드 밀수업자 말투(반말)로 동료에게 전하는 1문장 소문 작성.", ["40", "부두"]),
        ("summary_log", "대화: 플레이어: 마력석 왜 60개만 왔지? / 도란: 사실 미라님 지시로 카르타로 빠졌수다. / 플레이어: 그럼 미라를 만나보겠소.\n지시: 위 대화를 1문장 퀘스트 일지로 요약하라.", ["미라", "60"]),
    ]
    u6_rows = []
    for uid, prompt, req_kws in u6_cases:
        r = call_flm_blocking(ENDPOINT, MODEL, [{"role": "user", "content": prompt}], max_tokens=150, temperature=0.1, presence_penalty=0.0, think=False)
        ok = all(k in r["content"] for k in req_kws)
        u6_rows.append({"id": uid, "reply": r["content"], "ok": ok, "wall_s": r["wall_s"]})
    res["U6_grounded_rag_transform"] = {
        "n": len(u6_rows),
        "pass_rate": round(sum(1 for x in u6_rows if x["ok"]) / len(u6_rows), 3),
        "avg_wall_s": round(sum(x["wall_s"] for x in u6_rows) / len(u6_rows), 2),
        "rows": u6_rows,
    }
    print(f"  - U6_grounded_rag_transform: pass={res['U6_grounded_rag_transform']['pass_rate']} wall={res['U6_grounded_rag_transform']['avg_wall_s']}s", flush=True)
    return res


def write_verbatim_markdown(c1: dict[str, Any], c2: dict[str, Any], c3: dict[str, Any]) -> None:
    lines: list[str] = ["# Model Capability & Optimal Use Direction Verbatim Transcripts\n\n"]
    lines.append("## C1: 6-Turn Escalating Freeform Conversation\n")
    for cid, d in c1.items():
        lines.append(f"### `{cid}` ({d['desc']})\n")
        lines.append(f"- Metrics: `repeat_open={d['repeat_opening_rate']}`, `lore_parrot={d['topic_parrot_rate_t3_t6']}`, `t6_food_ok={d['t6_topic_switch_ok']}`, `think_collapse={d['think_collapse_rate']}`, `avg_ttft={d['avg_ttft_s']}s`, `avg_dec={d['avg_decode_tps']} tok/s`\n")
        for t in d["turns"]:
            lines.append(f"  - T{t['turn']} U: `{t['user']}`\n")
            lines.append(f"    A: `{t['reply']}` *(thk_len={t['think_chars']}, rep={t['repeat_opening']}, lore={t['lore_parrot']}, {t['wall_s']}s)*\n")

    lines.append("\n## C2: Decoding Sweep on Clean Persona\n")
    for cid, d in c2.items():
        lines.append(f"### `{cid}` (avg_think_chars={d['avg_think_chars']}, stub={d['stub_think_count']}, ttft={d['avg_ttft_s']}s)\n")
        for r in d["rows"]:
            lines.append(f"  - [{r['prompt_id']}] `{r['reply']}` *(thk={r['think_chars']}c: {r['think_preview']!r})*\n")

    lines.append("\n## C3: 6-Category Game-AI Suitability\n")
    for k, v in c3.items():
        lines.append(f"### `{k}`\n")
        for row in v.get("rows", []):
            lines.append(f"  - `{json.dumps(row, ensure_ascii=False)}`\n")

    (OUT_DIR / "verbatim_transcripts.md").write_text("".join(lines), encoding="utf-8")


def main() -> int:
    wait_flm_ready()
    t0 = time.perf_counter()
    c1 = run_c1()
    c2 = run_c2()
    c3 = run_c3()
    elapsed = round(time.perf_counter() - t0, 1)

    summary = {"elapsed_s": elapsed, "c1": c1, "c2": c2, "c3": c3}
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_verbatim_markdown(c1, c2, c3)
    print(f"[Capability Study] COMPLETE in {elapsed}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
