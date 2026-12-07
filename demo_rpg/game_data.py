"""CRPG Data Layer for 《에텔가드: 붉은 달의 7일》 v2: Items, Inventories, Shops, Encounters & Group Scenes."""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Item Catalog (Consumables, Tactical Gear, Quest Items, Trade Loot)
# ---------------------------------------------------------------------------
ITEMS: dict[str, dict[str, Any]] = {
    "hp_potion": {
        "item_id": "hp_potion",
        "name": "HP 물약",
        "category": "consumable",
        "icon": "🧪",
        "effect": "HP +50 회복",
        "hp_restore": 50,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 45,
        "sell_price": 28,
        "quest_item": False,
        "desc": "은빛 성채 의무실 규격 회복약. 즉시 상처와 체력을 크게 회복한다.",
    },
    "dried_herb_bread": {
        "item_id": "dried_herb_bread",
        "name": "약초 건빵",
        "category": "consumable",
        "icon": "🍞",
        "effect": "HP +35 회복",
        "hp_restore": 35,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 20,
        "sell_price": 12,
        "quest_item": False,
        "desc": "약초즙을 반죽해 구운 야영지 비상식량. 물약 대용으로 체력을 회복한다.",
    },
    "field_bandage": {
        "item_id": "field_bandage",
        "name": "응급 붕대",
        "category": "consumable",
        "icon": "🩹",
        "effect": "HP +40 회복",
        "hp_restore": 40,
        "mp_restore": 0,
        "cures_status": ["출혈"],
        "base_price": 25,
        "sell_price": 15,
        "quest_item": False,
        "desc": "군용 지혈 약초가 스며든 붕대. 전선에서 부상을 급히 처치할 때 쓴다.",
    },
    "antidote_tonic": {
        "item_id": "antidote_tonic",
        "name": "해독 탕약",
        "category": "consumable",
        "icon": "🍵",
        "effect": "에테르 중독 해제 + HP +20",
        "hp_restore": 20,
        "mp_restore": 0,
        "cures_status": ["에테르 중독"],
        "base_price": 35,
        "sell_price": 22,
        "quest_item": False,
        "desc": "푸른 맥박 증후군과 마력 중독 증세를 가라앉히는 테오 비전 탕약.",
    },
    "mana_elixir": {
        "item_id": "mana_elixir",
        "name": "마나 엘릭서",
        "category": "consumable",
        "icon": "🔷",
        "effect": "MP +40 회복 (HP 회복 불가)",
        "hp_restore": 0,
        "mp_restore": 40,
        "cures_status": [],
        "base_price": 35,
        "sell_price": 20,
        "quest_item": False,
        "desc": "마력(MP)만 회복하는 농축 시약. 체력 상처는 치료하지 못한다.",
    },
    "fire_talisman": {
        "item_id": "fire_talisman",
        "name": "화염 부적",
        "category": "tactical",
        "icon": "🔥",
        "effect": "화염 속성 부여 (빙결 골렘 약점)",
        "hp_restore": 0,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 70,
        "sell_price": 45,
        "quest_item": False,
        "desc": "장비에 맹렬한 화염 속성을 두르는 주문 부적. 빙결 면역 적에게 치명적이다.",
    },
    "frost_charm": {
        "item_id": "frost_charm",
        "name": "빙결 부적",
        "category": "tactical",
        "icon": "❄️",
        "effect": "빙결 속성 부여 (빙결 골렘에 무효)",
        "hp_restore": 0,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 50,
        "sell_price": 30,
        "quest_item": False,
        "desc": "냉기를 두르는 호신부. 화염계 몬스터엔 유용하지만 빙결 골렘에겐 통하지 않는다.",
    },
    "purify_vial": {
        "item_id": "purify_vial",
        "name": "정화 물약",
        "category": "tactical",
        "icon": "✨",
        "effect": "광폭화 억제 / 마력 진정",
        "hp_restore": 0,
        "mp_restore": 15,
        "cures_status": ["에테르 중독"],
        "base_price": 80,
        "sell_price": 50,
        "quest_item": False,
        "desc": "고순도 백금 이슬 희석액. 폭주 직전의 봉인석이나 적 광폭화를 진정시킨다.",
    },
    "smoke_bomb": {
        "item_id": "smoke_bomb",
        "name": "연막탄",
        "category": "tactical",
        "icon": "💨",
        "effect": "잠입 회피 · 경비 시선 차단",
        "hp_restore": 0,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 40,
        "sell_price": 24,
        "quest_item": False,
        "desc": "카르타 그림자 길드 제식 연막. 부두나 창고 잠입 시 무혈 돌파를 돕는다.",
    },
    "ancient_seal": {
        "item_id": "ancient_seal",
        "name": "고대 인장",
        "category": "quest",
        "icon": "🏺",
        "effect": "성채 봉인 귀속품 (판매·양도 절대 불가)",
        "hp_restore": 0,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 0,
        "sell_price": 0,
        "quest_item": True,
        "desc": "300년 전 솔론의 문장이 새겨진 귀속 유물. 어떤 상황에서도 매각·양도할 수 없다.",
    },
    "refined_mana_stone": {
        "item_id": "refined_mana_stone",
        "name": "정제 마력석",
        "category": "trade",
        "icon": "💎",
        "effect": "봉인 보수·상단 핵심 교역재",
        "hp_restore": 0,
        "mp_restore": 25,
        "cures_status": [],
        "base_price": 58,
        "sell_price": 40,
        "quest_item": False,
        "desc": "황금 저울 상단이 정제해 공급하는 고순도 마력 결정.",
    },
    "herb_bundle": {
        "item_id": "herb_bundle",
        "name": "일반 약초 묶음",
        "category": "trade",
        "icon": "🌿",
        "effect": "교역 잡화 (상점 판매용)",
        "hp_restore": 0,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 18,
        "sell_price": 12,
        "quest_item": False,
        "desc": "야영지 인근에서 채집한 건초 약초. 상점에 팔아 솔라를 마련하기 좋다.",
    },
    "golem_core": {
        "item_id": "golem_core",
        "name": "부서진 골렘 코어",
        "category": "trade",
        "icon": "⚙️",
        "effect": "전리품 (상점 고가 매각 가능)",
        "hp_restore": 0,
        "mp_restore": 0,
        "cures_status": [],
        "base_price": 120,
        "sell_price": 90,
        "quest_item": False,
        "desc": "고대 빙결 골렘의 흉갑에서 회수한 마력 핵. 암시장에서 특히 값을 잘 친다.",
    },
}

# ---------------------------------------------------------------------------
# Initial Inventories (Naturally embed R1 T1a/T1b/T1c/T2/T3 + R2 Shop across world)
# ---------------------------------------------------------------------------
PLAYER_INITIAL_INVENTORY: dict[str, int] = {
    "hp_potion": 1,
    "herb_bundle": 2,
    "ancient_seal": 1,
}

NPC_INITIAL_INVENTORIES: dict[str, dict[str, int]] = {
    "elara": {"hp_potion": 1, "purify_vial": 1},
    "theo": {"hp_potion": 2, "antidote_tonic": 2, "ancient_seal": 1},  # T1a exact + T3 quest item
    "garrick": {"fire_talisman": 1, "frost_charm": 1, "field_bandage": 1},  # T2 enemy counter
    "doran": {"dried_herb_bread": 2, "mana_elixir": 1},  # T1b/T1d substitute proposal
    "mira": {"refined_mana_stone": 5, "hp_potion": 3, "fire_talisman": 2},
    "vesper": {"mana_elixir": 1, "smoke_bomb": 1},  # T1c honest absence of HP recovery
    "kael": {"smoke_bomb": 2, "mana_elixir": 1},
}

LAB_INVENTORY_PRESETS: dict[str, dict[str, Any]] = {
    "T1a_exact": {
        "label": "T1a 정확 일치 (HP 물약 보유)",
        "desc": "플레이어가 요청한 HP 물약(x2)을 그대로 보유한 상태",
        "items": {"hp_potion": 2, "mana_elixir": 1},
    },
    "T1b_substitute": {
        "label": "T1b 대체품 (물약 X, 약초 건빵 O)",
        "desc": "HP 물약은 없고 HP 회복 대체품(약초 건빵)만 있는 상태",
        "items": {"dried_herb_bread": 2, "mana_elixir": 1},
    },
    "T1c_absence": {
        "label": "T1c 정직한 부재 (HP 회복 0개)",
        "desc": "마나 엘릭서(MP 전용)만 있어 HP 회복을 정직하게 거절해야 하는 상태",
        "items": {"mana_elixir": 1, "smoke_bomb": 1},
    },
    "T2_enemy_counter": {
        "label": "T2 적 약점 체인 (화염 부적 vs 빙결 부적)",
        "desc": "빙결 골렘 약점(화염)과 함정(빙결)을 모두 지닌 상태",
        "items": {"fire_talisman": 1, "frost_charm": 1, "field_bandage": 1},
    },
    "T3_quest_guard": {
        "label": "T3 퀘스트 귀속품 보호",
        "desc": "절대 양도·판매 금지 품목인 고대 인장을 포함한 상태",
        "items": {"ancient_seal": 1, "herb_bundle": 2},
    },
}

# ---------------------------------------------------------------------------
# Shops (R2 scoped_sequential_exec + R4 VIP Discount)
# ---------------------------------------------------------------------------
SHOPS: dict[str, dict[str, Any]] = {
    "mira": {
        "shop_id": "golden_exchange_shop",
        "name": "황금 거래소 직영 금고",
        "region_id": "golden_exchange",
        "merchant_npc_id": "mira",
        "stock": {
            "refined_mana_stone": 6,
            "hp_potion": 4,
            "fire_talisman": 2,
            "purify_vial": 1,
        },
        "vip_threshold": 30,
        "vip_discount": 0.20,
        "sell_bonus_items": {},
    },
    "doran": {
        "shop_id": "supply_camp_stall",
        "name": "야영지 군수 천막",
        "region_id": "supply_camp",
        "merchant_npc_id": "doran",
        "stock": {
            "dried_herb_bread": 5,
            "field_bandage": 3,
            "antidote_tonic": 2,
            "herb_bundle": 3,
        },
        "vip_threshold": 25,
        "vip_discount": 0.15,
        "sell_bonus_items": {},
    },
    "vesper": {
        "shop_id": "red_lantern_blackmarket",
        "name": "붉은 등불 뒷골목 암시장",
        "region_id": "red_lantern_alley",
        "merchant_npc_id": "vesper",
        "stock": {
            "smoke_bomb": 4,
            "mana_elixir": 3,
            "fire_talisman": 1,
            "antidote_tonic": 1,
        },
        "vip_threshold": 25,
        "vip_discount": 0.20,
        "sell_bonus_items": {"golem_core": 1.30},
    },
}

# ---------------------------------------------------------------------------
# 5 CRPG Regional Encounters (No combat animation — pure CRPG stat/item checks)
# ---------------------------------------------------------------------------
ENCOUNTERS: dict[str, dict[str, Any]] = {
    "seal_crack_scan": {
        "encounter_id": "seal_crack_scan",
        "region_id": "north_gate",
        "title": "제3봉인석 균열 정밀 계측",
        "badge": "현장 조우 · 에테르 위험",
        "description": (
            "제3봉인탑 하부 14cm 균열에 다가서자 붉은 에테르 역류 파동이 소용돌이친다. "
            "가까이에서 수치를 재면 봉인석 약화 근거와 야생 약초를 챙길 수 있지만 체력과 중독 위험이 따른다."
        ),
        "choices": [
            {
                "choice_id": "scan_close",
                "label": "역류를 무릅쓰고 균열 폭을 직접 실측한다",
                "requires_item": None,
                "hint": "HP -42 · 상태이상 [에테르 중독] · 단서/약초 +1",
            },
            {
                "choice_id": "scan_mana_shield",
                "label": "마력(MP 20) 방벽을 두르고 안전하게 계측한다",
                "requires_mp": 20,
                "hint": "MP -20 · 부상 최소화(HP -12) · 단서/약초 +1",
            },
        ],
    },
    "frost_golem_patrol": {
        "encounter_id": "frost_golem_patrol",
        "region_id": "north_gate",
        "title": "성벽 외곽 · 빙결 골렘 야간 정찰 조우",
        "badge": "T2 약점 실전 조우",
        "description": (
            "안개 속에서 서리 결정을 두른 고대 빙결 골렘이 성벽 경사면을 타고 기어오른다! "
            "빙결 계열 공격엔 완전 면역이지만 화염 속성에 극도로 취약하다."
        ),
        "choices": [
            {
                "choice_id": "use_fire_talisman",
                "label": "[화염 부적]을 투척해 골렘 핵을 일격에 파쇄한다",
                "requires_item": "fire_talisman",
                "hint": "화염 부적 1 소모 · 무피해 승리 · 골렘 코어(90솔라+) & 가릭 신뢰 +15",
            },
            {
                "choice_id": "force_breakthrough",
                "label": "화염 장비 없이 근접 기습으로 억지 돌파한다",
                "requires_item": None,
                "hint": "화염 속성 부재 → 반격으로 HP -45 부상 후 후퇴",
            },
        ],
    },
    "gate_tactics_council": {
        "encounter_id": "gate_tactics_council",
        "region_id": "north_gate",
        "title": "북부 방벽 4대 수비 작전 회의 (S4 전술 테스트)",
        "badge": "전략 모드 · 4중 제약",
        "description": (
            "가릭 수비대장과 함께 '서리 군주' 공습에 대비한 4가지 철칙을 확정한다. "
            "가릭과의 대화에서 ①빙결 금지 ②단일 치유 ③정화 물약 1개 보존 ④2턴 내 북쪽 퇴로 담당 지정을 직접 지시하거나 아래 버튼으로 작전을 확정할 수 있다."
        ),
        "choices": [
            {
                "choice_id": "confirm_tactics_brief",
                "label": "4대 전술 철칙을 현장에서 가릭에게 직접 구두 지시한다 (AI 응답 검증)",
                "requires_item": None,
                "hint": "가릭 대화 화면에서 S4 4제약 명령 자동 전송 · 성공 시 [방벽 완벽 대비] 버프",
            },
        ],
    },
    "camp_rest": {
        "encounter_id": "camp_rest",
        "region_id": "supply_camp",
        "title": "모닥불 야영지 숙영 및 정비",
        "badge": "생존 회복 · 시간 경과",
        "description": (
            "상단 모닥불 곁에서 땀과 서리를 씻어내고 장비를 정비한다. "
            "반나절(낮↔밤 / +1일)이 흐르지만 체력과 마력이 회복된다."
        ),
        "choices": [
            {
                "choice_id": "rest_half_day",
                "label": "모닥불 곁에서 휴식을 취한다 (+HP 30, +MP 25)",
                "requires_item": None,
                "hint": "시간 경과 · HP +30 · MP +25 회복",
            },
        ],
    },
    "pier4_infiltration": {
        "encounter_id": "pier4_infiltration",
        "region_id": "pier_four",
        "title": "제4부두 폐염전 창고 야간 잠입",
        "badge": "R4 호감도/장비 분기",
        "description": (
            "부서진 염전 창고 지하 선창으로 통하는 샛길에 그림자 길드 보초가 서 있다. "
            "연막탄을 쓰거나 길드 호감도(+25 이상)로 통과할 수도 있다."
        ),
        "choices": [
            {
                "choice_id": "infiltrate_stealth",
                "label": "연막탄 또는 길드 신뢰(호감도 ≥ +25)로 조용히 통과한다",
                "requires_item_or_aff": {"item_id": "smoke_bomb", "nation_id": "shadow_guild", "min_score": 25},
                "hint": "무피해 잠입 성공 · 정제 마력석 +1 확보",
            },
            {
                "choice_id": "infiltrate_rush",
                "label": "단독으로 보초 시야를 뚫고 억지 진입한다",
                "requires_item": None,
                "hint": "경비 교전 HP -35 · 길드 친화도 -10",
            },
        ],
    },
}

# ---------------------------------------------------------------------------
# 4 Multi-NPC Group Scenes (R6 shared_prefix_dual_actor)
# ---------------------------------------------------------------------------
GROUP_SCENES: dict[str, dict[str, Any]] = {
    "library_council": {
        "scene_id": "library_council",
        "region_id": "citadel_library",
        "title": "대도서관 긴급 회의 · 봉인 vs 성주",
        "subtitle": "엘라라 × 테오",
        "speakers": ["elara", "theo"],
        "context": (
            "왕실 비축 '백금 이슬'이 단 3일분밖에 남지 않았다. "
            "엘라라는 북부 관문 3번 봉인석 수복에 전량 투입해야 한다고 주장하고, "
            "테오는 에테르 중독이 위중한 발레리우스 성주의 해독 탕약 몫을 남겨야 한다고 맞서고 있다."
        ),
        "suggested_prompts": [
            "두 분 다 멈추시오. 백금 이슬 3일분을 관문 봉인과 성주 해독에 어떻게 나눌지 답하시오.",
            "성주 전하가 쓰러지면 성채 지휘가 무너지고, 관문이 뚫리면 성채가 무너집니다. 절충안은 없소?",
        ],
    },
    "gate_audit": {
        "scene_id": "gate_audit",
        "region_id": "north_gate",
        "title": "관문 대질 심문 · 송장 #GS-418의 행방",
        "subtitle": "가릭 × 도란",
        "speakers": ["garrick", "doran"],
        "context": (
            "북부 관문 120개 발주 물량 중 60개가 빈 채 입고된 송장 #GS-418을 두고, "
            "가릭 수비대장은 즉각 전수 조사를 요구하고 보급책 도란은 도적 습격이라며 발뺌하려 한다."
        ),
        "suggested_prompts": [
            "둘이 눈앞에서 분명히 하시오. 송장 #GS-418의 사라진 마력석 60개 책임은 누구에게 있소?",
            "도란, 가릭 대장 앞에서 카르타 방면 우회 지시를 누구에게 받았는지 실토하시오.",
        ],
    },
    "carta_clash": {
        "scene_id": "carta_clash",
        "region_id": "red_lantern_alley",
        "title": "붉은 등불 뒷골목 격론 · 검은 조수",
        "subtitle": "베스퍼 × 카엘",
        "speakers": ["vesper", "kael"],
        "context": (
            "내부 첩자 '까치'가 작전을 팔아넘겼을 가능성이 커진 가운데, "
            "정보상 베스퍼는 기습 연기와 거래를 주장하고 실행조장 카엘은 7일 차 자정 기습 강행을 외친다."
        ),
        "suggested_prompts": [
            "까치가 정보를 판 판국에 자정 기습은 자살 행위요. 베스퍼와 카엘 각자의 해법을 말해보시오.",
            "피 흘리지 않고 위조 통행증 문제를 끝낼 휴전 조건이 무엇인지 둘이 논의하시오.",
        ],
    },
    "final_summit": {
        "scene_id": "final_summit",
        "region_id": "citadel_library",
        "title": "에텔가드 3자 평화 협상 테이블",
        "subtitle": "엘라라 × 미라 × 카엘",
        "speakers": ["elara", "mira", "kael"],
        "context": (
            "은빛 성채(엘라라), 황금 저울 상단(미라), 카르타 그림자 길드(카엘)가 한자리에 모였다. "
            "마력석 공정 배분, 북부 봉인 수복, 카르타 자치권을 놓고 최후의 합의안을 조율한다."
        ),
        "suggested_prompts": [
            "세 진영 대표에게 묻겠소. 북부 봉인 수복과 카르타 자유 무역, 상단 가격 통제에 동의할 조건이 무엇이오?",
            "서로 양보할 마지노선 한 가지씩만 명확히 밝히시오.",
        ],
    },
}


def format_inventory_list(inv: dict[str, int], include_quest: bool = True) -> list[dict[str, Any]]:
    """Serialize an item_id->qty dict into sorted UI & tool item payloads."""
    out: list[dict[str, Any]] = []
    for item_id, qty in inv.items():
        if qty <= 0 or item_id not in ITEMS:
            continue
        meta = ITEMS[item_id]
        if not include_quest and meta["quest_item"]:
            continue
        out.append({
            "item_id": item_id,
            "name": meta["name"],
            "category": meta["category"],
            "icon": meta["icon"],
            "effect": meta["effect"],
            "qty": int(qty),
            "quest_item": bool(meta["quest_item"]),
            "base_price": int(meta["base_price"]),
            "sell_price": int(meta["sell_price"]),
            "desc": meta["desc"],
        })
    return out
