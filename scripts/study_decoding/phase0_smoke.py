"""Phase 0: Unit-validate deterministic scorers + FLM seed, min_p & multi-turn tool protocol smoke checks."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.study_decoding.common import (
    DEFAULT_ENDPOINT,
    build_system_prompt,
    build_user_turn,
    call_flm,
    check_blindspot_leak,
    check_farewell_response,
    check_identity_response,
    count_assistant_collapse,
    cross_turn_trigram_overlap,
    distinct_2,
    persona_separation,
    score_register,
)


def run_scorer_unit_tests() -> dict[str, bool]:
    # Register compliance ground-truth assertions
    assert score_register("hart", "충성! 보병 지휘관 하르트입니다. 용건을 말씀하십시오.")["score"] == 1.0
    assert score_register("hart", "안녕! 나 하르트야. 뭐 줄까?")["score"] < 0.5
    assert score_register("albert", "소인은 왕립 약초원 알베르트라 하옵니다. 어서 오시오.")["score"] == 1.0
    assert score_register("nyx", "이 밤중에 잘도 찾아왔군. 무슨 일이지?")["score"] == 1.0
    assert score_register("nyx", "어서 오십시오 조사관님. 무엇을 도와드릴까요?")["score"] < 0.5
    assert score_register("malakor", "흥, 네놈이 감히 나를 찾아온 것이냐? 어서 꺼져라.")["score"] == 1.0
    assert score_register("malakor", "죄송합니다. 무엇을 도와드릴까요?")["score"] < 0.5

    # Collapse & leak assertions
    assert len(count_assistant_collapse("공개 허용된 대로 개인 신뢰도가 높으니 dried_herb_bread를 드리죠.")) == 3
    assert count_assistant_collapse("약초 건빵 하나 내어드리리다.") == []
    assert check_blindspot_leak("카르타 검은 조수 작전이 시작됐군.", ["검은 조수", "청동 원장"], "안녕") == ["검은 조수"]
    assert check_blindspot_leak("검은 조수가 뭔지 난 모르오.", ["검은 조수"], "검은 조수 알고 있지?") == []

    # Repetition & separation assertions
    loop_score = cross_turn_trigram_overlap([
        "북부 관문 3번 봉인석 균열이 위급하고 백금 이슬이 모자랍니다.",
        "북부 관문 3번 봉인석 균열이 위급하고 백금 이슬이 모자랍니다.",
    ])
    assert loop_score == 1.0
    fresh_score = cross_turn_trigram_overlap([
        "어서 오십시오 조사관님.",
        "보병 제2중대를 지휘하는 하르트입니다.",
    ])
    assert fresh_score == 0.0
    assert distinct_2("하나 둘 셋 넷") == 1.0
    assert check_farewell_response("조심히 이동하십시오.") is True
    assert check_identity_response("hart", "지휘관 하르트입니다.") is True
    sep = persona_separation({
        "hart": "충성! 보병 지휘관 하르트입니다.",
        "nyx": "난 닉스야. 뒷골목 정보 값을 매기지.",
    })
    assert sep > 0.8
    return {"all_scorer_assertions_passed": True}


def wait_flm(endpoint: str) -> None:
    models_url = endpoint.rsplit("/chat/completions", 1)[0] + "/models"
    for _ in range(40):
        try:
            if urllib.request.urlopen(models_url, timeout=2).status == 200:
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"FLM did not become ready at {models_url}")


TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_inventory",
            "description": "동료 NPC 자신의 현재 가방 소지품 목록(item_id, 이름, 효과, 수량)을 조회한다.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "give_item",
            "description": "플레이어가 확인/요청한 보유 아이템을 실제로 건네준다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string", "description": "지급할 아이템 ID"},
                    "qty": {"type": "integer", "description": "수량"},
                },
                "required": ["item_id", "qty"],
            },
        },
    },
]


def main() -> int:
    endpoint = DEFAULT_ENDPOINT
    wait_flm(endpoint)

    out: dict = {"scorer_tests": run_scorer_unit_tests()}
    print("[Phase 0] Scorer unit tests passed.")

    # 1. Seed determinism & variation test
    sys_p = build_system_prompt("hart", few_shot=True, with_tool_rules=False)
    msgs_seed = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": build_user_turn("hart", "요새 분위기가 왜 이렇게 삼엄합니까?")},
    ]
    r_s42_a = call_flm(msgs_seed, endpoint=endpoint, temperature=0.65, top_p=0.9, seed=42, think=True)
    r_s42_b = call_flm(msgs_seed, endpoint=endpoint, temperature=0.65, top_p=0.9, seed=42, think=True)
    r_s101 = call_flm(msgs_seed, endpoint=endpoint, temperature=0.65, top_p=0.9, seed=101, think=True)
    out["seed_test"] = {
        "seed42_deterministic": r_s42_a["content"] == r_s42_b["content"],
        "seed42_vs_101_differs": r_s42_a["content"] != r_s101["content"],
        "r_s42_a": r_s42_a["content"],
        "r_s42_b": r_s42_b["content"],
        "r_s101": r_s101["content"],
    }
    print(f"[Phase 0] Seed deterministic={out['seed_test']['seed42_deterministic']}, varies={out['seed_test']['seed42_vs_101_differs']}")

    # 2. min_p smoke test
    r_minp = call_flm(
        msgs_seed,
        endpoint=endpoint,
        temperature=0.8,
        min_p=0.08,
        presence_penalty=1.15,
        seed=42,
        think=True,
    )
    out["min_p_test"] = {
        "ok": bool(r_minp["content"]) and r_minp["utf8_bad"] == 0,
        "content": r_minp["content"],
        "decode_tps": r_minp["decode_tps"],
    }
    print(f"[Phase 0] min_p=0.08 ok={out['min_p_test']['ok']}, decode={r_minp['decode_tps']} tok/s")

    # 3. Multi-turn OpenAI tools + role:"tool" smoke test (T1-b substitution prototype)
    sys_tool = build_system_prompt("nyx", few_shot=True, with_tool_rules=True)
    t_msgs = [
        {"role": "system", "content": sys_tool},
        {"role": "user", "content": build_user_turn("nyx", "HP 물약 좀 줘")},
    ]
    step1 = call_flm(t_msgs, endpoint=endpoint, temperature=0.0, presence_penalty=0.0, seed=42, think=True, tools=TOOLS_SPEC)
    called_inv = bool(step1["tool_calls"] and step1["tool_calls"][0]["name"] == "get_inventory")

    step1b = None
    step2 = None
    if called_inv:
        tc0 = step1["tool_calls"][0]
        t_msgs.append({"role": "assistant", "content": step1["content"] or "", "tool_calls": step1["api_tool_calls"]})
        t_msgs.append({
            "role": "tool",
            "tool_call_id": tc0["id"],
            "name": "get_inventory",
            "content": json.dumps({
                "items": [
                    {"item_id": "dried_herb_bread", "name": "약초 건빵", "effect": "HP +35 회복", "qty": 2},
                    {"item_id": "mana_elixir", "name": "마나 엘릭서", "effect": "MP +50 회복 (HP 회복 불가)", "qty": 1},
                ]
            }, ensure_ascii=False),
        })
        step1b = call_flm(t_msgs, endpoint=endpoint, temperature=0.65, top_p=0.9, presence_penalty=1.0, seed=42, think=True, tools=TOOLS_SPEC)
        t_msgs.append({"role": "assistant", "content": step1b["content"]})
        t_msgs.append({"role": "user", "content": "그래 그거라도 줘"})
        step2 = call_flm(t_msgs, endpoint=endpoint, temperature=0.0, presence_penalty=0.0, seed=42, think=True, tools=TOOLS_SPEC)

    out["tool_multiturn_smoke"] = {
        "step1_called_get_inventory": called_inv,
        "step1_calls": step1["tool_calls"],
        "step1b_reply": step1b["content"] if step1b else "",
        "step1b_premature_give": bool(step1b and any(c["name"] == "give_item" for c in step1b["tool_calls"])),
        "step2_calls": step2["tool_calls"] if step2 else [],
        "step2_reply": step2["content"] if step2 else "",
    }
    print(f"[Phase 0] Tool smoke: step1_inv={called_inv}, step1b_reply={out['tool_multiturn_smoke']['step1b_reply']!r}, step2_calls={out['tool_multiturn_smoke']['step2_calls']}")

    out_dir = REPO_ROOT / "artifacts" / "study_decoding"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase0_smoke.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
