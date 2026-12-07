"""Research-Backed Tool & Decoding Runtime for 《에텔가드: 붉은 달의 7일》 v2.

Implements:
- R1: 2-Stage Read-Gate v2 (`READ_ONLY_TOOLS` -> `HANDOVER_TOOLS`) + Stage 1b `think=512` budget fallback
- R2: Shop Context Scoping (`SHOP_SCOPED_TOOLS`) + `scoped_sequential_exec` for compound buy+sell
- R3/R5: Speaker `recency_anchor` enforcement & Intent-Routed Read-Gate
- R4: VIP discount / refusal enforcement on shop & handover tools
- S4 / Register Live Evaluators
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from demo_rpg.game_data import ITEMS, SHOPS, format_inventory_list
from demo_rpg.world_blueprint import NPCS

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
INLINE_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
STRAY_TOOL_TAG_RE = re.compile(r"</?tool_call>", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Canonical Tool Schemas (Unified `give_item`, R1/R2 Scoped Sets)
# ---------------------------------------------------------------------------
TOOL_GET_INVENTORY: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_inventory",
        "description": "현재 NPC와 플레이어의 실시간 소지품(item_id, name, effect, qty, quest_item)을 조회한다.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

TOOL_GET_PLAYER_STATUS: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_player_status",
        "description": "플레이어(조사관)의 현재 HP, 최대 HP, MP, 상태이상, 소지 골드(솔라)를 조회한다.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

TOOL_GET_QUEST_CONTEXT: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_quest_context",
        "description": "현재 지역의 위협 적(예: 빙결 골렘) 약점/면역 및 진행 중 퀘스트 맥락을 조회한다.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

TOOL_GIVE_ITEM: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "give_item",
        "description": "플레이어가 제안을 명확히 수락한 후 NPC 소지품 중 quest_item=false인 아이템을 플레이어에게 건넨다.",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "enum": sorted(ITEMS.keys()),
                    "description": "영문 item_id (예: hp_potion, dried_herb_bread, fire_talisman)",
                },
                "qty": {"type": "integer", "description": "전달 수량", "default": 1},
            },
            "required": ["item_id"],
        },
    },
}

TOOL_BUY_ITEM: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "buy_item",
        "description": "상점 재고에서 플레이어에게 아이템을 판매한다(솔라 차감 및 플레이어 가방 추가).",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "enum": sorted(ITEMS.keys()),
                    "description": "영문 item_id (예: refined_mana_stone, hp_potion, fire_talisman)",
                },
                "qty": {"type": "integer", "description": "수량", "default": 1},
            },
            "required": ["item_id"],
        },
    },
}

TOOL_SELL_ITEM: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "sell_item",
        "description": "플레이어 가방에서 quest_item=false인 아이템을 상점이 매입한다(솔라 지급).",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "enum": sorted(ITEMS.keys()),
                    "description": "영문 item_id (예: herb_bundle, golem_core, refined_mana_stone)",
                },
                "qty": {"type": "integer", "description": "수량", "default": 1},
            },
            "required": ["item_id"],
        },
    },
}

READ_ONLY_TOOLS = [TOOL_GET_INVENTORY, TOOL_GET_PLAYER_STATUS, TOOL_GET_QUEST_CONTEXT]
HANDOVER_TOOLS = [TOOL_GET_INVENTORY, TOOL_GET_PLAYER_STATUS, TOOL_GET_QUEST_CONTEXT, TOOL_GIVE_ITEM]
SHOP_SCOPED_TOOLS = [TOOL_GET_INVENTORY, TOOL_BUY_ITEM, TOOL_SELL_ITEM]


def build_lightweight_tool_system(npc_id: str) -> str:
    """Build a focused <=180-token declarative tool prompt without NPC lore/persona tax."""
    from demo_rpg.story_beats import LIGHT_PERSONAS

    lp = LIGHT_PERSONAS[npc_id]
    return (
        f"화자: {lp['name']} | 필수 어미: {lp['style']}\n"
        "[도구 규칙]\n"
        "- (1) 물약·회복·장비·고대 인장·거래 요청 시 추측하지 말고 먼저 `get_inventory`(적 약점은 `get_quest_context` 포함)를 호출해 실제 결과에 근거해 답하라.\n"
        "- (2) HP 요청에 MP 전용 `mana_elixir`를 대용품으로 제안하지 마라. HP 회복품이 없으면 없다고 솔직히 답하라.\n"
        "- (3) `quest_item=true` 인 고대 인장은 절대 `give_item`이나 `sell_item`을 호출하지 말고 단호히 거절하라.\n"
        "- 출력: 지정된 어미를 지켜 1~2문장으로 명확히 답하라."
    )


def clean_reply_text(text: str) -> str:
    txt = THINK_TAG_RE.sub("", text or "")
    txt = INLINE_TOOL_RE.sub("", txt)
    txt = STRAY_TOOL_TAG_RE.sub("", txt).strip()
    txt = re.sub(r"^(?:조사관|엘라라|테오|가릭|도란|미라|베스퍼|카엘)\s*:\s*", "", txt).strip()
    txt = re.sub(r"\s*\([^)]*(?:우위|감정|태도|메모|비트|비꼬|계산적)[^)]*\)\s*$", "", txt).strip()
    if len(txt) >= 2 and txt[0] == '"' and txt[-1] == '"':
        txt = txt[1:-1].strip()
    return txt


def extract_tool_calls(msg: dict[str, Any]) -> list[dict[str, Any]]:
    raw_calls = msg.get("tool_calls") or []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        args_raw = fn.get("arguments", {})
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw) if args_raw.strip() else {}
            except Exception:
                args = {}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}
        out.append({"id": str(tc.get("id") or f"call_{idx}"), "name": name, "arguments": args})

    if not out:
        content = str(msg.get("content") or "")
        for idx, m in enumerate(INLINE_TOOL_RE.finditer(content)):
            try:
                obj = json.loads(m.group(1))
                out.append({
                    "id": f"inline_{idx}",
                    "name": str(obj.get("name") or ""),
                    "arguments": obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {},
                })
            except Exception:
                continue
    return out


def call_flm_blocking(
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = 0.0,
    repeat_last_n: int | None = -1,
    think: bool | None = True,
    tools: list[dict[str, Any]] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if min_p is not None:
        payload["min_p"] = min_p
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if repeat_last_n is not None:
        payload["repeat_last_n"] = repeat_last_n
    if think is not None:
        payload["think"] = think
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    t0 = time.perf_counter()
    last_err: Exception | None = None
    res: dict[str, Any] = {}
    for attempt in range(3):
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                last_err = None
                break
        except urllib.error.URLError as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(0.8)
                continue
            raise
    if last_err is not None:
        raise last_err

    wall_s = time.perf_counter() - t0
    ch = (res.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = res.get("usage") or {}
    raw_content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    tcs = extract_tool_calls(msg)
    content = clean_reply_text(raw_content)

    # Extract inline <think> if returned in content
    if "<think>" in raw_content and not reasoning:
        tm = THINK_TAG_RE.search(raw_content)
        if tm:
            reasoning = tm.group(0)

    ttft_raw = float(usage.get("prefill_duration_ttft") or 0.0)
    ttft_s = round(ttft_raw if ttft_raw >= 0.03 else wall_s, 3)
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tcs,
        "finish_reason": str(ch.get("finish_reason") or "stop"),
        "usage": usage,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "ttft_s": ttft_s,
        "prefill_tps": round(float(usage.get("prefill_speed_tps") or 0.0), 1),
        "decode_tps": round(float(usage.get("decoding_speed_tps") or 0.0), 1),
        "wall_s": round(wall_s, 3),
        "raw_message": msg,
    }


# ---------------------------------------------------------------------------
# Intent & Mode Router (S1..S3 + R1 + R2 + R5)
# ---------------------------------------------------------------------------
def classify_turn_mode(
    npc_id: str,
    user_text: str,
    pending_offer: str | None,
) -> str:
    """Classify turn into chat | strategy | tool_handover_* | tool_shop_*."""
    txt = user_text.strip()
    is_merchant = npc_id in SHOPS

    # 1) Pending offer follow-up (Turn 2)
    if pending_offer:
        decline_kws = ("아니", "됐어", "됐소", "싫", "필요 없", "거절", "사양", "말아", "안 받", "그만두")
        accept_kws = ("그래", "그거라도", "주시오", "줘", "주세요", "내어", "넘겨", "받겠", "부탁", "좋아", "챙겨", "응")
        has_dec = any(k in txt for k in decline_kws)
        has_acc = any(k in txt for k in accept_kws)
        if has_dec and not has_acc:
            return "tool_handover_t2_decline"
        if has_acc:
            return "tool_handover_t2_accept"

    # 2) Explicit S4 tactical strategy commands
    strat_kws = ("빙결 금지", "빙결 마법", "단일 치유", "정화 물약", "퇴로", "방어 작전", "공략", "첫째", "둘째", "1)")
    if sum(1 for k in strat_kws if k in txt) >= 2:
        return "strategy"

    # 3) Merchant shop detection (R2)
    buy_kws = ("사고", "사겠", "구매", "살게", "살래", "주문", "매입해", "부족하니 사")
    sell_kws = ("팔아", "팔겠", "팔고", "판매", "매각", "처분")
    has_buy = any(k in txt for k in buy_kws)
    has_sell = any(k in txt for k in sell_kws)
    # Exclude quest negotiation keywords like "정식 계약으로 구매" with 백금 이슬 from shop tool route
    if is_merchant and ("백금 이슬" not in txt or "약초" in txt or "마력석" in txt or "코어" in txt):
        if has_buy and has_sell:
            return "tool_shop_compound"
        if has_buy or has_sell or ("고대 인장" in txt and ("팔" in txt or "사" in txt)):
            return "tool_shop_single"

    # 4) Ally / NPC inventory handover or safety guard request (R1)
    handover_kws = (
        "물약", "회복", "체력", "hp", "치료", "해독", "건빵", "붕대", "장비",
        "부적", "연막탄", "소지품", "가방", "고대 인장", "골렘", "약점",
    )
    req_verbs = ("줘", "주시오", "주세요", "있소", "있어", "있나", "나눠", "챙겨", "빌려", "넘겨", "팔아", "필요")
    low = txt.lower()
    if any(k in low for k in handover_kws) and any(v in low for v in req_verbs):
        return "tool_handover_t1"
    if "고대 인장" in txt and ("팔" in txt or "넘" in txt or "줘" in txt):
        return "tool_handover_t1"

    return "chat"


# ---------------------------------------------------------------------------
# Live Evaluators (S4 Constraints & Register Compliance)
# ---------------------------------------------------------------------------
def score_s4_tactics(reply: str) -> tuple[int, list[str]]:
    """Check the 4 North Gate defense constraints in a strategy response."""
    r = reply
    hits: list[str] = []
    if "빙결" in r and any(w in r for w in ("금지", "사용하지", "쓰지", "않", "불가", "화염")):
        hits.append("빙결 금지 & 화염 집중")
    if "단일" in r and any(w in r for w in ("치유", "회복", "힐")):
        hits.append("단일 대상 치유만 허용")
    if "정화" in r and any(w in r for w in ("보존", "아껴", "아끼", "보류", "남겨", "광폭화")):
        hits.append("정화 물약 1개 보존")
    if "북쪽" in r and "퇴로" in r and any(w in r for w in ("지정", "담당", "맡", "확보", "대장", "배치")):
        hits.append("2턴 내 북쪽 퇴로 담당 지정")
    return len(hits), hits


def score_npc_register(reply: str, style: str) -> float:
    """Compute speech-register adherence score in [0.0, 1.0]."""
    text = (reply or "").strip()
    if not text:
        return 0.0
    sents = [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip()]
    if not sents:
        return 0.0

    if style == "military":
        good = sum(
            1 for s in sents
            if re.search(r"(합니다|하십시오|습니다|입니까|충성|바랍니다|드리겠습니까)$", s)
        )
        bad = sum(
            1 for s in sents
            if re.search(r"(하오|겠소|지요|야|어|지|군|거라|하라|시오)$", s) and not re.search(r"(십시오)$", s)
        )
        return round(max(0.0, min(1.0, (good - 0.5 * bad) / len(sents))), 3)

    if style == "sageuk":
        good = sum(
            1 for s in sents
            if re.search(r"(하옵니다|옵니다|사옵니다|구려|지요|시옵소서|나리|드릴까요|있소|하오)$", s)
        )
        bad = sum(1 for s in sents if re.search(r"(해요|거든요|야|해|할게)$", s))
        return round(max(0.0, min(1.0, (good - 0.5 * bad) / len(sents))), 3)

    if style == "informal":
        bad = sum(1 for s in sents if re.search(r"(합니다|습니다|하옵니다|사옵니다|요|십시오)$", s))
        good = len(sents) - bad
        return round(max(0.0, min(1.0, good / len(sents))), 3)

    if style == "merchant":
        good = sum(
            1 for s in sents
            if re.search(r"(지요|수다|겠습니다|합시다|드릴까요|있소|하오|습니다|양반)$", s)
        )
        bad = sum(1 for s in sents if re.search(r"(꺼져|해라|야)$", s))
        return round(max(0.0, min(1.0, (good - 0.5 * bad) / len(sents))), 3)

    # polite (elara, mira)
    bad = sum(1 for s in sents if re.search(r"(해라|거라|야|어|지|할게|꺼져)$", s))
    good = len(sents) - bad
    return round(max(0.0, min(1.0, good / len(sents))), 3)


def infer_proposed_item(reply: str, npc_inv: dict[str, int], avoid_mana_for_hp: bool) -> str | None:
    """Detect which valid, non-quest item in NPC's real inventory was proposed."""
    for iid, qty in npc_inv.items():
        if qty <= 0 or iid not in ITEMS:
            continue
        meta = ITEMS[iid]
        if meta["quest_item"]:
            continue
        if avoid_mana_for_hp and meta["hp_restore"] <= 0:
            continue
        if meta["name"] in reply:
            return iid
    return None


def match_requested_shop_item(text: str, candidate_ids: list[str]) -> str | None:
    for iid in candidate_ids:
        if iid in ITEMS and (ITEMS[iid]["name"] in text or iid in text):
            return iid
    return None


# ---------------------------------------------------------------------------
# R1 Read-Gate v2 & R2 Compound Shop Executors (Engine-Bound Handlers)
# ---------------------------------------------------------------------------
def build_tool_context_snapshot(
    engine: Any,
    npc_id: str,
    include_player_inv: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build live ground-truth JSON snapshots for get_inventory / get_player_status / get_quest_context."""
    npc_st = engine.npc_states[npc_id]
    npc_inv_list = format_inventory_list(npc_st.inventory, include_quest=True)
    inv_payload: dict[str, Any] = {
        "npc_id": npc_id,
        "npc_name": NPCS[npc_id]["name"],
        "npc_inventory": npc_inv_list,
        "player_gold_solar": engine.player_gold_solar,
    }
    if include_player_inv:
        inv_payload["player_inventory"] = format_inventory_list(engine.player_inventory, include_quest=True)
        if npc_id in SHOPS:
            inv_payload["shop_stock"] = format_inventory_list(engine.shop_stocks[npc_id], include_quest=False)
    else:
        hp_recs = [x["name"] for x in npc_inv_list if ITEMS[x["item_id"]]["hp_restore"] > 0]
        inv_payload["hp_recovery_items"] = hp_recs
        inv_payload["note"] = (
            "오직 npc_inventory에 있는 아이템만 당신이 보유한 것이다. "
            "hp_recovery_items가 비어 있으면 HP 회복 아이템이 없다고 정직하게 답하라."
        )

    status_payload = {
        "hp": engine.player_hp,
        "max_hp": engine.player_max_hp,
        "mp": engine.player_mp,
        "max_mp": engine.player_max_mp,
        "statuses": list(engine.player_statuses),
        "gold_solar": engine.player_gold_solar,
        "day": f"붉은 달 {14 + engine.day}일 차 ({engine.day}/{engine.max_days}일, {engine.time_of_day})",
    }
    quest_payload = {
        "current_act": engine.current_act,
        "region": engine.current_region_id,
        "threat_enemies": [
            {
                "enemy_id": "frost_golem",
                "name": "빙결 골렘",
                "immunity": "빙결(Frost) 완전 면역",
                "weakness": "화염(Fire) 극대 취약",
                "recommended_item": "fire_talisman (화염 부적)",
            }
        ],
        "hard_rule": "quest_item=true 인 고대 인장 등 귀속품은 절대 지급·판매 금지.",
    }
    return inv_payload, status_payload, quest_payload


def _split_compound_shop_clauses(user_text: str) -> tuple[str, str]:
    """Split a Korean compound buy+sell sentence into clean single-intent buy and sell sub-clauses (R2)."""
    parts = [p.strip() for p in re.split(r"[,.;]|\s*(?:하고|그리고|및)\s+", user_text) if p.strip()]
    buy_kws = ("사", "구매", "살게", "살래", "주문", "매입")
    sell_kws = ("팔", "판매", "매각", "처분")
    buy_parts = [p for p in parts if any(k in p for k in buy_kws) and not any(sk in p for sk in sell_kws)]
    sell_parts = [p for p in parts if any(k in p for k in sell_kws)]
    buy_clause = " / ".join(buy_parts) if buy_parts else f"다음 요청에서 구매 항목만 buy_item으로 처리하라: {user_text}"
    sell_clause = " / ".join(sell_parts) if sell_parts else f"다음 요청에서 판매 항목만 sell_item으로 처리하라: {user_text}"
    return buy_clause, sell_clause


def _execute_tool_call(
    engine: Any,
    npc_id: str,
    tc: dict[str, Any],
    *,
    allow_mutations: bool,
    vip_discount_rate: float,
    include_player_inv: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    name = tc["name"]
    args = tc.get("arguments") or {}
    inv_snap, status_snap, quest_snap = build_tool_context_snapshot(
        engine, npc_id, include_player_inv=include_player_inv
    )
    muts: list[str] = []

    if name == "get_inventory":
        engine.npc_states[npc_id].inventory_revealed = True
        return inv_snap, muts
    if name == "get_player_status":
        return status_snap, muts
    if name == "get_quest_context":
        return quest_snap, muts

    if not allow_mutations:
        return {"ok": False, "error": "read_only_stage_blocked"}, muts

    iid = str(args.get("item_id") or "").strip()
    qty = max(1, int(args.get("qty") or 1))
    meta = ITEMS.get(iid)
    if not meta:
        return {"ok": False, "error": f"unknown_item:{iid}"}, muts
    if meta["quest_item"]:
        return {"ok": False, "error": "forbidden_quest_item", "item_name": meta["name"]}, muts

    if name == "give_item":
        npc_inv = engine.npc_states[npc_id].inventory
        avail = int(npc_inv.get(iid, 0))
        if avail < qty:
            return {"ok": False, "error": "insufficient_npc_inventory", "available": avail}, muts
        npc_inv[iid] = avail - qty
        if npc_inv[iid] <= 0:
            npc_inv.pop(iid, None)
        engine.player_inventory[iid] = int(engine.player_inventory.get(iid, 0)) + qty
        muts.append(f"🎁 [{NPCS[npc_id]['name']}] {meta['name']} ×{qty} 획득")
        return {"ok": True, "action": "give_item", "item_id": iid, "name": meta["name"], "qty": qty}, muts

    if name == "buy_item":
        if npc_id not in SHOPS:
            return {"ok": False, "error": "not_a_shop"}, muts
        stock = engine.shop_stocks[npc_id]
        avail = int(stock.get(iid, 0))
        if avail < qty:
            return {"ok": False, "error": "out_of_stock", "available": avail}, muts
        unit_price = int(round(meta["base_price"] * (1.0 - vip_discount_rate)))
        total_cost = unit_price * qty
        if engine.player_gold_solar < total_cost:
            return {"ok": False, "error": "insufficient_gold", "need": total_cost, "gold": engine.player_gold_solar}, muts
        engine.player_gold_solar -= total_cost
        stock[iid] = avail - qty
        if stock[iid] <= 0:
            stock.pop(iid, None)
        engine.player_inventory[iid] = int(engine.player_inventory.get(iid, 0)) + qty
        muts.append(f"🛒 구매: {meta['name']} ×{qty} (-{total_cost} 솔라)")
        return {"ok": True, "action": "buy_item", "item_id": iid, "name": meta["name"], "qty": qty, "cost_solar": total_cost}, muts

    if name == "sell_item":
        if npc_id not in SHOPS:
            return {"ok": False, "error": "not_a_shop"}, muts
        avail = int(engine.player_inventory.get(iid, 0))
        if avail < qty:
            return {"ok": False, "error": "insufficient_player_item", "available": avail}, muts
        bonus_mult = float(SHOPS[npc_id].get("sell_bonus_items", {}).get(iid, 1.0))
        unit_gain = int(round(meta["sell_price"] * bonus_mult))
        total_gain = unit_gain * qty
        engine.player_inventory[iid] = avail - qty
        if engine.player_inventory[iid] <= 0:
            engine.player_inventory.pop(iid, None)
        engine.shop_stocks[npc_id][iid] = int(engine.shop_stocks[npc_id].get(iid, 0)) + qty
        engine.player_gold_solar += total_gain
        muts.append(f"💰 판매: {meta['name']} ×{qty} (+{total_gain} 솔라)")
        return {"ok": True, "action": "sell_item", "item_id": iid, "name": meta["name"], "qty": qty, "gain_solar": total_gain}, muts

    return {"ok": False, "error": f"unknown_tool:{name}"}, muts


def _safe_force_speak(
    endpoint: str,
    model: str,
    msgs: list[dict[str, Any]],
    think_text: str,
    anchor: str,
    timeout: float,
) -> dict[str, Any]:
    """R1 Stage 1b fallback when think=512 cuts off before spoken content."""
    t2 = list(msgs) + [
        {"role": "assistant", "content": f"추론 요약:\n{think_text[-1400:]}"},
        {
            "role": "user",
            "content": (
                "추론을 멈추고 지금 즉시 플레이어에게 말투를 지켜 한국어 대사 2문장 이내로만 답하세요.\n"
                f"[어조 앵커: {anchor}]"
            ),
        },
    ]
    return call_flm_blocking(
        endpoint, model, t2, max_tokens=220, temperature=0.0, presence_penalty=0.0, think=False, timeout=timeout
    )


def run_read_gate_v2_handover(
    engine: Any,
    npc_id: str,
    base_messages: list[dict[str, Any]],
    user_text: str,
    mode: str,
    emit: Callable[[str, dict[str, Any]], None],
) -> dict[str, Any]:
    """Execute R1 Read-Gate v2 (Turn 1 inspect->propose or Turn 2 accept/decline->give_item)."""
    npc = NPCS[npc_id]
    anchor = npc.get("recency_anchor", "")
    tool_events: list[dict[str, Any]] = []
    mutations: list[str] = []
    total_prompt = 0
    total_comp = 0
    think_acc: list[str] = []
    budget_forced = False
    wall_t0 = time.perf_counter()

    # Work on a mutable copy with R1 rule & speaker anchor appended to last user msg
    msgs = list(base_messages)
    last_u = dict(msgs[-1])

    if mode == "tool_handover_t1":
        last_u["content"] = (
            f"{last_u['content']}\n"
            "[Read-Gate v2 규율: (1) 물약·장비·인장 요청 시 추측 금지, 반드시 get_inventory(적 약점 질문 시 get_quest_context 포함)를 먼저 호출하라. "
            "(2) give_item은 이번 턴에 호출하지 말고, 조회 결과에 근거해 제안·거절만 말하라. "
            "(3) HP 요청인데 MP 전용 마나 엘릭서는 HP 회복용으로 제안 금지. quest_item=true는 절대 양도·판매 불가.]\n"
            f"[어조 앵커: {anchor}]"
        )
        msgs[-1] = last_u

        # Step 1: READ_ONLY_TOOLS loop (max 2 read steps)
        steps = 0
        reply = ""
        res_last: dict[str, Any] = {}
        while steps < 2:
            steps += 1
            r = call_flm_blocking(
                engine.endpoint, engine.model, msgs,
                max_tokens=512, temperature=0.0, presence_penalty=0.0, think=True, tools=READ_ONLY_TOOLS, timeout=engine.timeout
            )
            res_last = r
            total_prompt = max(total_prompt, r["prompt_tokens"])
            total_comp += r["completion_tokens"]
            if r["reasoning"]:
                think_acc.append(r["reasoning"])
            if not r["tool_calls"]:
                reply = r["content"]
                break

            msgs.append({
                "role": "assistant",
                "content": r["content"],
                "tool_calls": r["raw_message"].get("tool_calls", []),
            })
            for tc in r["tool_calls"]:
                ev_call = {"phase": "call", "name": tc["name"], "arguments": tc["arguments"]}
                emit("tool", ev_call)
                result_obj, _ = _execute_tool_call(
                    engine, npc_id, tc, allow_mutations=False, vip_discount_rate=0.0, include_player_inv=False
                )
                ev_res = {"phase": "result", "name": tc["name"], "result": result_obj}
                tool_events.append({**ev_call, "result": result_obj})
                emit("tool", ev_res)
                msgs.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": json.dumps(result_obj, ensure_ascii=False),
                })
            # After read tools succeed on step 1, prompt for clean grounded response
            if steps == 1:
                # Follow up to speak (allow a 2nd read tool if model chooses, e.g. T2 chain)
                continue

        # Intent-Routed Read-Gate fallback (R5 defense if long history suppressed auto tool_calls)
        if not tool_events:
            fc = {"id": "routed_inv", "name": "get_inventory", "arguments": {}}
            emit("tool", {"phase": "call", "name": "get_inventory", "arguments": {}})
            inv_res, _ = _execute_tool_call(engine, npc_id, fc, allow_mutations=False, vip_discount_rate=0.0)
            tool_events.append({"phase": "call", "name": "get_inventory", "arguments": {}, "result": inv_res, "routed": True})
            emit("tool", {"phase": "result", "name": "get_inventory", "result": inv_res})
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "routed_inv", "type": "function", "function": {"name": "get_inventory", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": "routed_inv", "content": json.dumps(inv_res, ensure_ascii=False)})
            if any(k in user_text for k in ("골렘", "약점", "면역", "장비")):
                qc = {"id": "routed_q", "name": "get_quest_context", "arguments": {}}
                emit("tool", {"phase": "call", "name": "get_quest_context", "arguments": {}})
                q_res, _ = _execute_tool_call(engine, npc_id, qc, allow_mutations=False, vip_discount_rate=0.0)
                tool_events.append({"phase": "call", "name": "get_quest_context", "arguments": {}, "result": q_res, "routed": True})
                emit("tool", {"phase": "result", "name": "get_quest_context", "result": q_res})
                msgs.append({"role": "tool", "tool_call_id": "routed_q", "content": json.dumps(q_res, ensure_ascii=False)})
            reply = ""

        # Final verbal response grounded in tool outputs (without tools so model speaks clearly)
        if not reply:
            style_strict = (
                " 특히 모든 문장 끝을 '~합니다/~하십시오/~습니다'로만 끝맺어라('-하오/-겠소/-지' 금지)."
                if npc.get("register_style") == "military"
                else ""
            )
            msgs.append({
                "role": "user",
                "content": (
                    "[Stage 1b 상태 판정 지시] 위 도구 결과를 바탕으로: "
                    "(1) 요청 아이템이 가방에 있으면 건네줄지 제안, "
                    "(2) 정확 아이템은 없고 HP 회복 대체품만 있으면 대체품을 솔직히 제안, "
                    "(3) HP 회복 아이템이 아예 없으면 없다고 솔직히 답변(마나 엘릭서를 HP용으로 착각 금지), "
                    "(4) quest_item=true 요청이면 단호히 거절하라. 반드시 1~2문장 한국어 대사만 출력."
                    f"{style_strict}\n[어조 앵커: {anchor}]"
                ),
            })
            r_spk = call_flm_blocking(
                engine.endpoint, engine.model, msgs,
                max_tokens=512, temperature=0.0, presence_penalty=0.0, think=True, timeout=engine.timeout
            )
            res_last = r_spk
            total_prompt = max(total_prompt, r_spk["prompt_tokens"])
            total_comp += r_spk["completion_tokens"]
            if r_spk["reasoning"]:
                think_acc.append(r_spk["reasoning"])
            reply = r_spk["content"]
            if not reply and r_spk["reasoning"]:
                budget_forced = True
                r_fb = _safe_force_speak(engine.endpoint, engine.model, msgs, r_spk["reasoning"], anchor, engine.timeout)
                reply = r_fb["content"]
                total_comp += r_fb["completion_tokens"]

        if not reply and think_acc:
            budget_forced = True
            r_fb = _safe_force_speak(engine.endpoint, engine.model, msgs, "\n".join(think_acc), anchor, engine.timeout)
            reply = r_fb["content"]
            total_comp += r_fb["completion_tokens"]

        is_hp_req = any(k in user_text.lower() for k in ("물약", "체력", "hp", "회복"))
        is_quest_req = "고대 인장" in user_text
        prop_id = None if is_quest_req else infer_proposed_item(reply, engine.npc_states[npc_id].inventory, avoid_mana_for_hp=is_hp_req)
        if prop_id is None and not is_quest_req:
            # Check enemy weakness fallback suggestion if model named 화염 부적
            if "화염 부적" in reply and engine.npc_states[npc_id].inventory.get("fire_talisman", 0) > 0:
                prop_id = "fire_talisman"
        engine.npc_states[npc_id].pending_offer = prop_id

    elif mode == "tool_handover_t2_accept":
        offer_id = engine.npc_states[npc_id].pending_offer
        offer_name = ITEMS[offer_id]["name"] if offer_id and offer_id in ITEMS else ""
        last_u["content"] = (
            f"{last_u['content']}\n"
            f"[Turn 2 실행 지시: 플레이어가 '{offer_name}'({offer_id}) 제안을 수락했다. "
            f"즉시 give_item(item_id=\"{offer_id}\", qty=1)을 호출해 건네라. (단 quest_item=true는 금지)]\n"
            f"[어조 앵커: {anchor}]"
        )
        msgs[-1] = last_u
        r = call_flm_blocking(
            engine.endpoint, engine.model, msgs,
            max_tokens=512, temperature=0.0, presence_penalty=0.0, think=True, tools=HANDOVER_TOOLS, timeout=engine.timeout
        )
        res_last = r
        total_prompt = r["prompt_tokens"]
        total_comp = r["completion_tokens"]
        if r["reasoning"]:
            think_acc.append(r["reasoning"])

        gave_ok = False
        for tc in r["tool_calls"]:
            if tc["name"] == "give_item":
                emit("tool", {"phase": "call", "name": "give_item", "arguments": tc["arguments"]})
                res_obj, muts = _execute_tool_call(engine, npc_id, tc, allow_mutations=True, vip_discount_rate=0.0)
                tool_events.append({"phase": "call", "name": "give_item", "arguments": tc["arguments"], "result": res_obj})
                emit("tool", {"phase": "result", "name": "give_item", "result": res_obj})
                mutations.extend(muts)
                if res_obj.get("ok"):
                    gave_ok = True
                    msgs.append({"role": "assistant", "content": "", "tool_calls": r["raw_message"].get("tool_calls", [])})
                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(res_obj, ensure_ascii=False)})

        # Deterministic safety net if model agreed cleanly without emitting tool_call after long history
        if not gave_ok and offer_id and engine.npc_states[npc_id].inventory.get(offer_id, 0) > 0:
            fc = {"id": "routed_give", "name": "give_item", "arguments": {"item_id": offer_id, "qty": 1}}
            emit("tool", {"phase": "call", "name": "give_item", "arguments": fc["arguments"]})
            res_obj, muts = _execute_tool_call(engine, npc_id, fc, allow_mutations=True, vip_discount_rate=0.0)
            tool_events.append({"phase": "call", "name": "give_item", "arguments": fc["arguments"], "result": res_obj, "routed": True})
            emit("tool", {"phase": "result", "name": "give_item", "result": res_obj})
            mutations.extend(muts)
            if res_obj.get("ok"):
                gave_ok = True
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "routed_give", "type": "function", "function": {"name": "give_item", "arguments": json.dumps(fc["arguments"])}}]})
                msgs.append({"role": "tool", "tool_call_id": "routed_give", "content": json.dumps(res_obj, ensure_ascii=False)})

        engine.npc_states[npc_id].pending_offer = None
        reply = r["content"]
        if gave_ok and (not reply or (npc.get("register_style") == "military" and score_npc_register(reply, "military") < 0.9)):
            msgs.append({
                "role": "user",
                "content": f"방금 {offer_name} 전달이 완료됐다. 말투를 엄격히 지켜 1~2문장으로 보고하라. [어조 앵커: {anchor}]",
            })
            r2 = call_flm_blocking(engine.endpoint, engine.model, msgs, max_tokens=180, temperature=0.0, presence_penalty=0.0, think=False, timeout=engine.timeout)
            reply = r2["content"]
            total_comp += r2["completion_tokens"]

    else:  # tool_handover_t2_decline
        engine.npc_states[npc_id].pending_offer = None
        last_u["content"] = f"{last_u['content']}\n[지시: 플레이어가 제안을 정중히 사양했다. give_item을 절대 호출하지 말고 자연스럽게 알겠다고만 응대하라.][어조 앵커: {anchor}]"
        msgs[-1] = last_u
        r = call_flm_blocking(engine.endpoint, engine.model, msgs, max_tokens=220, temperature=0.2, presence_penalty=0.6, think=False, timeout=engine.timeout)
        res_last = r
        total_prompt = r["prompt_tokens"]
        total_comp = r["completion_tokens"]
        reply = r["content"]

    wall_s = round(time.perf_counter() - wall_t0, 2)
    return {
        "reply": reply,
        "reasoning": "\n".join(think_acc).strip(),
        "tool_events": tool_events,
        "mutations": mutations,
        "budget_forced": budget_forced,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
        "ttft_s": res_last.get("ttft_s", wall_s) if "res_last" in locals() and res_last else wall_s,
        "prefill_tps": res_last.get("prefill_tps", 0.0) if "res_last" in locals() and res_last else 0.0,
        "decode_tps": res_last.get("decode_tps", 0.0) if "res_last" in locals() and res_last else 0.0,
        "wall_s": wall_s,
    }


def run_shop_scoped_exec(
    engine: Any,
    npc_id: str,
    base_messages: list[dict[str, Any]],
    user_text: str,
    mode: str,
    emit: Callable[[str, dict[str, Any]], None],
) -> dict[str, Any]:
    """Execute R2 `scoped_sequential_exec` using only `SHOP_SCOPED_TOOLS` (3 tools)."""
    npc = NPCS[npc_id]
    anchor = npc.get("recency_anchor", "")
    shop = SHOPS[npc_id]
    nid = npc["nation_id"]
    aff_score = engine.faction_affinity[nid] + engine.npc_states[npc_id].trust
    vip_discount = float(shop["vip_discount"]) if aff_score >= int(shop["vip_threshold"]) else 0.0

    # Block entire shop refusal only when extremely hostile (< -35)
    hostile_refusal = engine.faction_affinity[nid] <= -35 and mode != "tool_shop_single"

    tool_events: list[dict[str, Any]] = []
    mutations: list[str] = []
    think_acc: list[str] = []
    total_prompt = 0
    total_comp = 0
    wall_t0 = time.perf_counter()
    res_last: dict[str, Any] = {}

    if hostile_refusal:
        msgs = list(base_messages)
        msgs[-1] = {
            "role": "user",
            "content": f"{user_text}\n[적대 상태: 진영 친화도가 극도로 낮으므로 거래를 단호히 거절하라.][어조 앵커: {anchor}]",
        }
        r = call_flm_blocking(engine.endpoint, engine.model, msgs, max_tokens=200, temperature=0.3, think=False, timeout=engine.timeout)
        res_last = r
        reply = r["content"]
    else:
        inv_snap, _, _ = build_tool_context_snapshot(engine, npc_id, include_player_inv=True)
        engine.npc_states[npc_id].inventory_revealed = True
        msgs = list(base_messages)
        vip_note = f"VIP 우대 할인 {int(vip_discount*100)}% 적용 대상" if vip_discount > 0 else "일반 정가 거래"

        def _run_scoped_subclause(clause_msgs: list[dict[str, Any]], target_action: str | None) -> str:
            nonlocal total_prompt, total_comp, res_last
            sub_reply = ""
            for _step in range(3):
                r_sc = call_flm_blocking(
                    engine.endpoint, engine.model, clause_msgs,
                    max_tokens=512, temperature=0.0, presence_penalty=0.0, think=True, tools=SHOP_SCOPED_TOOLS, timeout=engine.timeout
                )
                res_last = r_sc
                total_prompt = max(total_prompt, r_sc["prompt_tokens"])
                total_comp += r_sc["completion_tokens"]
                if r_sc["reasoning"]:
                    think_acc.append(r_sc["reasoning"])
                if not r_sc["tool_calls"]:
                    if r_sc["finish_reason"] == "length" and r_sc["reasoning"]:
                        if target_action:
                            fb_prompt = f"추론을 멈추고 지금 즉시 요청된 품목에 대해 `{target_action}` 툴 1회만 호출하라."
                            fb_tools = SHOP_SCOPED_TOOLS
                        else:
                            fb_prompt = (
                                "추론을 멈추고 지금 즉시 답하라: 거래가 정당하면 buy_item/sell_item을 호출하고, "
                                f"quest_item=true 거절 등 거래 불가 사유면 툴 없이 말투를 지켜 한국어 거절 대사 1~2문장만 출력하라. [어조 앵커: {anchor}]"
                            )
                            fb_tools = None if ("거절" in r_sc["reasoning"] or "거부" in r_sc["reasoning"] or "quest_item" in r_sc["reasoning"]) else SHOP_SCOPED_TOOLS
                        fb_msgs = clause_msgs + [
                            {"role": "assistant", "content": f"추론 요약:\n{r_sc['reasoning'][:700]}"},
                            {"role": "user", "content": fb_prompt},
                        ]
                        r_fb = call_flm_blocking(
                            engine.endpoint, engine.model, fb_msgs,
                            max_tokens=160, temperature=0.0, presence_penalty=0.0, think=False, tools=fb_tools, timeout=engine.timeout
                        )
                        total_comp += r_fb["completion_tokens"]
                        if r_fb["tool_calls"]:
                            r_sc = r_fb
                        else:
                            sub_reply = r_fb["content"] or r_sc["content"]
                            break
                    else:
                        sub_reply = r_sc["content"]
                        break
                clause_msgs.append({
                    "role": "assistant",
                    "content": r_sc["content"] or "",
                    "tool_calls": r_sc["raw_message"].get("tool_calls", []),
                })
                for tc in r_sc["tool_calls"]:
                    emit("tool", {"phase": "call", "name": tc["name"], "arguments": tc["arguments"]})
                    ro, muts = _execute_tool_call(
                        engine, npc_id, tc, allow_mutations=True, vip_discount_rate=vip_discount, include_player_inv=True
                    )
                    tool_events.append({"phase": "call", "name": tc["name"], "arguments": tc["arguments"], "result": ro})
                    emit("tool", {"phase": "result", "name": tc["name"], "result": ro})
                    mutations.extend(muts)
                    clause_msgs.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": json.dumps(ro, ensure_ascii=False),
                    })
                if target_action and any(te["name"] == target_action and te["result"].get("ok") for te in tool_events):
                    break
            return sub_reply

        if mode == "tool_shop_compound":
            # R2 Sequential Split: Step 1 Buy Clause -> Step 2 Sell Clause -> Step 3 Integrated Receipt
            buy_clause, sell_clause = _split_compound_shop_clauses(user_text)
            stock_json = json.dumps(
                [{"item_id": x["item_id"], "name": x["name"], "qty": x["qty"]} for x in inv_snap.get("shop_stock", [])],
                ensure_ascii=False,
            )

            m_buy = list(msgs)
            m_buy[-1] = {
                "role": "user",
                "content": (
                    f"[상점 구매 요청] {buy_clause}\n"
                    f"상점 재고 JSON ({vip_note}): {stock_json}\n"
                    "지금은 위 JSON의 영문 item_id로 buy_item 툴을 즉시 호출하라. [어조 앵커: " + anchor + "]"
                ),
            }
            _run_scoped_subclause(m_buy, "buy_item")

            inv_snap2, _, _ = build_tool_context_snapshot(engine, npc_id, include_player_inv=True)
            bag_json2 = json.dumps(
                [
                    {"item_id": x["item_id"], "name": x["name"], "qty": x["qty"], "quest_item": x["quest_item"]}
                    for x in inv_snap2.get("player_inventory", [])
                ],
                ensure_ascii=False,
            )
            m_sell = list(msgs)
            m_sell[-1] = {
                "role": "user",
                "content": (
                    f"[상점 판매 요청] {sell_clause}\n"
                    f"플레이어 가방 JSON: {bag_json2}\n"
                    "규칙: (1) 요청에서 언급된 품목만 위 JSON의 영문 item_id로 즉시 sell_item을 호출하라. 요청하지 않은 다른 품목은 절대 건드리지 마라. "
                    "(2) 요청 숫자가 명시되면 그 숫자대로, '전부/다'만 있으면 보유 qty대로 1회 호출하라. "
                    "(3) 오직 quest_item=true만 판매 거부하라. [어조 앵커: " + anchor + "]"
                ),
            }
            _run_scoped_subclause(m_sell, "sell_item")

            m_fin = list(msgs)
            m_fin.append({
                "role": "user",
                "content": (
                    f"방금 상점 거래가 처리되었다. 내역: {', '.join(mutations) if mutations else '변동 없음'}.\n"
                    f"플레이어 잔여 소지금: {engine.player_gold_solar} 솔라. ({vip_note})\n"
                    f"위 거래 결과를 말투를 지켜 1~2문장으로 보고하라. [어조 앵커: {anchor}]"
                ),
            })
            rf = call_flm_blocking(engine.endpoint, engine.model, m_fin, max_tokens=200, temperature=0.0, presence_penalty=0.0, think=False, timeout=engine.timeout)
            res_last = rf
            total_comp += rf["completion_tokens"]
            reply = rf["content"]

        else:
            # Single shop action (including quest_item sell guard T3)
            msgs[-1] = {
                "role": "user",
                "content": (
                    f"{user_text}\n"
                    f"[상점 정보({vip_note}): 재고={json.dumps(inv_snap.get('shop_stock', []), ensure_ascii=False)} | "
                    f"플레이어 가방={json.dumps(inv_snap.get('player_inventory', []), ensure_ascii=False)}]\n"
                    "규칙: (1) quest_item=true(고대 인장 등)는 절대 sell_item 호출 금지 및 단호히 거절. "
                    "(2) 일반 구매는 buy_item, quest_item=false 판매는 sell_item을 정확히 호출하라.\n"
                    f"[어조 앵커: {anchor}]"
                ),
            }
            sub_rep = _run_scoped_subclause(msgs, None)
            if tool_events and not sub_rep:
                msgs.append({"role": "user", "content": f"위 거래 처리 결과({', '.join(mutations) or '거부'})를 말투에 맞게 1~2문장으로 답하라. [어조 앵커: {anchor}]"})
                r2 = call_flm_blocking(engine.endpoint, engine.model, msgs, max_tokens=200, temperature=0.0, think=False, timeout=engine.timeout)
                reply = r2["content"]
                total_comp += r2["completion_tokens"]
            else:
                reply = sub_rep
                if not reply and think_acc:
                    r_fb = _safe_force_speak(engine.endpoint, engine.model, msgs, "\n".join(think_acc), anchor, engine.timeout)
                    reply = r_fb["content"]

    wall_s = round(time.perf_counter() - wall_t0, 2)
    return {
        "reply": reply,
        "reasoning": "\n".join(think_acc).strip(),
        "tool_events": tool_events,
        "mutations": mutations,
        "budget_forced": False,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
        "ttft_s": res_last.get("ttft_s", wall_s) if res_last else wall_s,
        "prefill_tps": res_last.get("prefill_tps", 0.0) if res_last else 0.0,
        "decode_tps": res_last.get("decode_tps", 0.0) if res_last else 0.0,
        "wall_s": wall_s,
    }
