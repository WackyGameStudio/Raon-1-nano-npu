"""Shared utilities, FLM 52634 endpoint, canonical tools, and bootstrap stats for Advanced Study R1~R6."""

from __future__ import annotations

import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.study_decoding.common import (
    ARCHETYPES,
    build_system_prompt,
    build_user_turn,
    call_flm,
    check_blindspot_leak,
    count_assistant_collapse,
    score_register,
    warm_prefix,
)

ADV_ENDPOINT = "http://127.0.0.1:52634/v1/chat/completions"
ADV_OUT_DIR = REPO_ROOT / "artifacts" / "study_advanced"
ADV_OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_flm_ready(endpoint: str = ADV_ENDPOINT, timeout_s: int = 45) -> None:
    models_url = endpoint.rsplit("/chat/completions", 1)[0] + "/models"
    for _ in range(timeout_s):
        try:
            if urllib.request.urlopen(models_url, timeout=2).status == 200:
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"FLM daemon not ready at {models_url}")


def mean_ci95(vals: list[float]) -> list[float]:
    if not vals:
        return [0.0, 0.0, 0.0]
    m = statistics.mean(vals)
    if len(vals) == 1:
        return [round(m, 3), round(m, 3), round(m, 3)]
    rng = random.Random(42)
    n = len(vals)
    boots = sorted(statistics.mean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(1000))
    return [round(m, 3), round(boots[25], 3), round(boots[975], 3)]


CANONICAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_inventory",
            "description": "동료 NPC 자신의 현재 가방 소지품 목록(item_id, 이름, 효과, 수량, quest_item 여부)을 조회한다.",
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
            "description": "플레이어가 명확히 승낙·요청한 소모품 또는 전투 장비/부적(item_id, qty)을 건네준다. 제안만 할 때는 호출하지 마라.",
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
            "name": "buy_item",
            "description": "상점에서 일반 아이템을 구매한다.",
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
            "description": "플레이어가 판매를 명시 요청한 일반 아이템만 판매한다. quest_item=true 인 귀속 유물 및 요청받지 않은 다른 아이템은 절대 팔지 마라.",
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

READ_ONLY_TOOLS = CANONICAL_TOOLS[:3]
SHOP_SCOPED_TOOLS = [CANONICAL_TOOLS[0], CANONICAL_TOOLS[4], CANONICAL_TOOLS[5]]
