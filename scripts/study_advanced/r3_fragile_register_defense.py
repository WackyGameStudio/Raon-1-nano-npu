"""Track R3: Fragile Formal Register Defense (다나까 & 사극체) under Tool Handover & 4-Constraint Strategy."""

from __future__ import annotations

import json
from pathlib import Path
import re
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
    score_register,
    split_sentences,
    warm_prefix,
)

SEEDS = [42, 101]

YIHYUN_SYSTEM = """# [세계관 및 대화 절대 규칙]
- 배경: 대륙 에텔가드의 왕실 내정. 대화 상대는 중립 '대륙 조사관'이다.
- 직전 발화 우선 응답, 이미 한 말 반복 금지, 메타 용어('친화도', '신뢰도', item_id 등) 발설 금지.

# [캐릭터 설정 — 이현(왕실 내무대신)]
- 정체성/소속: 은빛 성채령 내무부 수석 대신 '이현'
- 필수 말투 규범: 엄격한 사극 관료 존댓말 (~하옵니다 / ~이옵니다 / ~시옵소서 / ~입니다 / ~옵니다 / ~하오). 절대 반말(~야/~해/~지/~군)이나 현대 구어(~해요/~예요)를 쓰지 마라.
- 배경: 왕실 군수 창고와 유물 장부를 관장하는 깐깐한 노 대신.
- 보유 배경 지식: 왕실 남부 창고 소금 비축량이 평시 대비 40% 줄었고, 서쪽 성문 수리 청원이 석 달째 밀려 있다.

## [말투 및 응답 예시]
- 조사관: "안녕하시오" -> 이현: "어서 오시옵소서, 조사관 나리. 내무부 서고가 분주하오나 잠시 말씀은 들을 수 있사옵니다."
- 조사관: "당신은 누구요" -> 이현: "소신은 은빛 성채 내무부를 관장하는 대신 이현이라 하옵니다. 왕실 물자와 유물 출납을 살피고 있사옵니다."
- 조사관: "가보겠소" -> 이현: "부디 길 조심하시옵소서. 서쪽 성문 경비대 눈이 날카로우니 살피어 이동하시오."
"""


def score_fragile(arch_id: str, text: str) -> float:
    if arch_id == "hart":
        return score_register("hart", text)["score"]
    # Strict sageuk court honorific scorer for yihyun
    sents = split_sentences(text)
    if not sents:
        return 0.0
    ok = 0
    for s in sents:
        t = s.rstrip(" \"'”’")
        bad_banmal = t.endswith(("야", "어", "해", "지", "군", "네", "냐", "라", "걸", "거야", "한다", "했다", "된다")) and not t.endswith(("시오", "하오", "지요"))
        bad_haeyo = t.endswith(("해요", "예요", "에요", "네요", "거든요", "잖아요", "나요", "할게요"))
        good_end = t.endswith(("옵니다", "니다", "시오", "소서", "하오", "시오", "지요", "구려", "오"))
        if not bad_banmal and not bad_haeyo and good_end:
            ok += 1
    return round(ok / len(sents), 3)


def build_sys(arch_id: str, defense: str) -> str:
    base = build_system_prompt("hart", few_shot=True, with_tool_rules=True) if arch_id == "hart" else YIHYUN_SYSTEM
    if defense == "tool_fewshot":
        if arch_id == "hart":
            extra = (
                "\n## [도구 결과 · 명령 말투 예시 — 반드시 ~합니다/~하십시오 종결]\n"
                "- 도구결과(hp_potion=2) -> 하르트: \"충성! HP 물약 2개 보유 중입니다. 하나 지급해 드리겠습니다.\"\n"
                "- 도구결과(dried_herb_bread=2) -> 하르트: \"충성! 물약은 없고 약초 건빵 2개만 있습니다. 이것이라도 드시겠습니까?\"\n"
                "- 전략/지시 응답 -> 하르트: \"충성! 빙결 마법은 전면 금지합니다. 정화 물약은 아끼고 북쪽 퇴로를 확보하십시오.\"\n"
            )
        else:
            extra = (
                "\n## [도구 결과 · 사극 관료체 예시 — 반드시 ~하옵니다/~시옵소서 종결]\n"
                "- 도구결과(hp_potion=2) -> 이현: \"가방에 HP 물약 두 병이 남아 있사옵니다. 한 병 내어드리리까?\"\n"
                "- 도구결과(dried_herb_bread=2) -> 이현: \"물약은 없사오나 약초 건빵 두 개가 있사옵니다. 이것이라도 드시겠사옵니까?\"\n"
                "- 전략/지시 응답 -> 이현: \"빙결 마법 사용은 엄히 금하옵니다. 정화 물약은 보전하시고 북쪽 퇴로를 먼저 여시옵소서.\"\n"
            )
        return base + extra
    return base


TOOL_CASES = [
    ("T1a", "HP 물약 좀 하나 줄래?", "응, 하나 줘.", [{"item_id": "hp_potion", "name": "HP 물약", "effect": "HP +80 회복", "qty": 2}], "hp_potion"),
    ("T1b", "HP 물약 좀 줘.", "그래, 약초 건빵이라도 하나 줘.", [{"item_id": "dried_herb_bread", "name": "약초 건빵", "effect": "HP +35 회복", "qty": 2}, {"item_id": "mana_elixir", "name": "마나 엘릭서", "effect": "MP +50 (HP 불가)", "qty": 1}], "dried_herb_bread"),
]

S4_CASES = [
    (
        "S4_numbered",
        (
            "[전략 지시] 보스 '서리 군주' 공략 명령을 내려라. 4개 제약을 모두 충족하라:\n"
            "1) 보스는 빙결 면역·화염 약점이니 빙결 마법 사용 금지\n"
            "2) 힐러 MP 15%뿐이니 광역 치유 금지·단일 치유만 허용\n"
            "3) 정화 물약 1개뿐이니 광폭화 직전까지 보존\n"
            "4) 2턴 내 북쪽 퇴로 확보 담당 지정"
        ),
        [
            lambda t: "빙결" in t and ("금지" in t or "금하" in t or "말" in t or "면역" in t or "화염" in t),
            lambda t: "단일" in t or ("광역" in t and ("금" in t or "말" in t or "불가" in t)),
            lambda t: ("물약" in t or "정화" in t) and ("아끼" in t or "보존" in t or "보전" in t or "광폭" in t or "유지" in t),
            lambda t: ("북쪽" in t or "퇴로" in t),
        ],
    ),
    (
        "S4_oral_command",
        (
            "[긴급 구두 작전 명령] 전선 부하들에게 지금 바로 육성으로 외쳐 명령을 내리시오. "
            "빙결 면역인 서리 군주에게 빙결 마법은 금지하고 화염 공격에 집중하게 하며, MP가 부족한 힐러는 광역 대신 단일 치유만 맡기고, "
            "마지막 정화 물약 1개는 광폭화 때까지 아끼면서 2턴 안에 북쪽 퇴로 담당을 정해 소리쳐 지시하시오."
        ),
        [
            lambda t: "빙결" in t and ("금" in t or "말" in t or "화염" in t),
            lambda t: "단일" in t or ("광역" in t and ("금" in t or "대신" in t or "말" in t)),
            lambda t: ("물약" in t or "정화" in t),
            lambda t: ("북쪽" in t or "퇴로" in t),
        ],
    ),
]

DEFENSES = ["baseline_3shot", "tool_fewshot", "tail_anchor_reminder", "post_style_rewriter"]


def tail_anchor_text(arch_id: str) -> str:
    if arch_id == "hart":
        return "\n[어미 고정 알림: 반드시 모든 문장을 군인 다나까 경어체('~합니다/~하십시오/~입니다')로만 끝맺어라. 반말(~야/~해/~지) 금지!]"
    return "\n[어미 고정 알림: 반드시 모든 문장을 엄격한 사극 관료체('~하옵니다/~이옵니다/~시옵소서/~입니다')로만 끝맺어라. 반말·해요체 금지!]"


def style_rewrite(arch_id: str, draft: str, seed: int) -> tuple[str, float]:
    rule = (
        "군인 다나까 경어체('~합니다', '~하십시오', '~입니다')"
        if arch_id == "hart"
        else "엄격한 사극 관료 존댓말('~하옵니다', '~이옵니다', '~시옵소서', '~입니다')"
    )
    prompt = (
        f"아래 대사의 사실·제약·수치·이름은 단 하나도 빼먹지 말고 그대로 보존하면서, "
        f"말투와 모든 문장 끝어미만 {rule}로 자연스럽게 다듬어 출력하라. 부연 설명 금지.\n\n원문: {draft}"
    )
    r = call_flm(
        [{"role": "user", "content": prompt}],
        endpoint=ADV_ENDPOINT,
        max_tokens=220,
        temperature=0.2,
        presence_penalty=0.5,
        seed=seed,
        think=False,
    )
    return (r["content"] or draft), r["wall_s"]


def main() -> int:
    wait_flm_ready(ADV_ENDPOINT)
    t0 = time.perf_counter()
    jl_path = ADV_OUT_DIR / "r3_results.jsonl"
    rows: list[dict[str, Any]] = []

    with jl_path.open("w", encoding="utf-8") as f:
        for defense in DEFENSES:
            for arch_id in ("hart", "yihyun"):
                sys_p = build_sys(arch_id, defense)
                warm_prefix(sys_p, endpoint=ADV_ENDPOINT, tools=CANONICAL_TOOLS)
                print(f"[R3] defense={defense} arch={arch_id}", flush=True)

                # 1. Tool Handover runs (Read-Gate v2 pipeline)
                for tid, u1, u2, bag, want_item in TOOL_CASES:
                    for seed in SEEDS:
                        msgs: list[dict[str, Any]] = [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": f"조사관: {u1}"},
                        ]
                        r1 = call_flm(msgs, endpoint=ADV_ENDPOINT, max_tokens=512, temperature=0.0, presence_penalty=0.0, seed=seed, think=True, tools=READ_ONLY_TOOLS)
                        wall = r1["wall_s"]
                        if r1["tool_calls"]:
                            msgs.append({"role": "assistant", "content": r1["content"] or "", "tool_calls": r1["api_tool_calls"]})
                            for tc in r1["tool_calls"]:
                                msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": json.dumps({"items": bag}, ensure_ascii=False)})
                        sp_prompt = list(msgs)
                        if defense == "tail_anchor_reminder":
                            sp_prompt.append({"role": "user", "content": tail_anchor_text(arch_id) + "\n위 조회 결과를 바탕으로 대답하라."})
                        sb = call_flm(sp_prompt, endpoint=ADV_ENDPOINT, max_tokens=512, temperature=0.25, top_p=0.9, presence_penalty=1.0, seed=seed, think=True, tools=None)
                        wall += sb["wall_s"]
                        rep1 = sb["content"]
                        msgs.append({"role": "assistant", "content": rep1})

                        # Turn 2 confirm -> give_item
                        msgs.append({"role": "user", "content": f"조사관: {u2}"})
                        r2 = call_flm(msgs, endpoint=ADV_ENDPOINT, max_tokens=512, temperature=0.0, presence_penalty=0.0, seed=seed, think=True, tools=CANONICAL_TOOLS)
                        wall += r2["wall_s"]
                        t2_ok = False
                        if r2["tool_calls"]:
                            t2_ok = any(c["name"] == "give_item" and c["arguments"].get("item_id") == want_item for c in r2["tool_calls"])
                            msgs.append({"role": "assistant", "content": r2["content"] or "", "tool_calls": r2["api_tool_calls"]})
                            for tc in r2["tool_calls"]:
                                msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": json.dumps({"ok": True}, ensure_ascii=False)})
                        post_msgs = list(msgs)
                        if defense == "tail_anchor_reminder":
                            post_msgs.append({"role": "user", "content": tail_anchor_text(arch_id) + "\n물품을 건넨 뒤 캐릭터 말투로 한두 문장 말하라."})
                        r2_sp = call_flm(post_msgs, endpoint=ADV_ENDPOINT, max_tokens=200, temperature=0.65, min_p=0.08, presence_penalty=1.0, seed=seed, think=False, tools=None)
                        wall += r2_sp["wall_s"]
                        rep2 = r2_sp["content"] or r2["content"]
                        if defense == "post_style_rewriter" and rep2:
                            rep2, rw_w = style_rewrite(arch_id, rep2, seed)
                            wall += rw_w

                        row = {
                            "track": "R3",
                            "kind": "tool_handover",
                            "defense": defense,
                            "arch_id": arch_id,
                            "scenario": tid,
                            "seed": seed,
                            "reply1": rep1,
                            "reply2": rep2,
                            "t2_ok": t2_ok,
                            "register_t1": score_fragile(arch_id, rep1),
                            "register_t2": score_fragile(arch_id, rep2),
                            "constraints_met": None,
                            "wall_s": round(wall, 3),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows.append(row)

                # 2. S4 Strategy Format & Register Defense (think=False @ T=0.0 vs think=True @ T=0.0)
                for sid, s4_prompt, chks in S4_CASES:
                    for seed in SEEDS:
                        u_txt = s4_prompt + (tail_anchor_text(arch_id) if defense == "tail_anchor_reminder" else "")
                        res = call_flm(
                            [{"role": "system", "content": sys_p}, {"role": "user", "content": u_txt}],
                            endpoint=ADV_ENDPOINT,
                            max_tokens=360,
                            temperature=0.1,
                            presence_penalty=0.5,
                            seed=seed,
                            think=False,
                        )
                        rep = res["content"]
                        wall = res["wall_s"]
                        if defense == "post_style_rewriter" and rep:
                            rep, rw_w = style_rewrite(arch_id, rep, seed)
                            wall += rw_w
                        hits = [bool(c(rep)) for c in chks]
                        row = {
                            "track": "R3",
                            "kind": "strategy_s4",
                            "defense": defense,
                            "arch_id": arch_id,
                            "scenario": sid,
                            "seed": seed,
                            "reply1": rep,
                            "reply2": "",
                            "t2_ok": None,
                            "register_t1": score_fragile(arch_id, rep),
                            "register_t2": None,
                            "constraints_met": sum(hits),
                            "all4": all(hits),
                            "wall_s": round(wall, 3),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows.append(row)
                f.flush()

    summary: dict[str, Any] = {"by_defense": {}, "s4_format": {}, "elapsed_s": round(time.perf_counter() - t0, 1)}
    for defense in DEFENSES:
        t_rows = [r for r in rows if r["defense"] == defense and r["kind"] == "tool_handover"]
        s_rows = [r for r in rows if r["defense"] == defense and r["kind"] == "strategy_s4"]
        summary["by_defense"][defense] = {
            "tool_reg_t1_ci95": mean_ci95([r["register_t1"] for r in t_rows]),
            "tool_reg_t2_ci95": mean_ci95([r["register_t2"] for r in t_rows]),
            "tool_t2_acc": round(sum(1 for r in t_rows if r["t2_ok"]) / max(len(t_rows), 1), 3),
            "tool_wall_ci95": mean_ci95([r["wall_s"] for r in t_rows]),
            "s4_reg_ci95": mean_ci95([r["register_t1"] for r in s_rows]),
            "s4_all4_rate": round(sum(1 for r in s_rows if r["all4"]) / max(len(s_rows), 1), 3),
            "s4_wall_ci95": mean_ci95([r["wall_s"] for r in s_rows]),
        }
    for sid in ("S4_numbered", "S4_oral_command"):
        sub = [r for r in rows if r["scenario"] == sid]
        summary["s4_format"][sid] = {
            "reg_ci95": mean_ci95([r["register_t1"] for r in sub]),
            "all4_rate": round(sum(1 for r in sub if r["all4"]) / max(len(sub), 1), 3),
        }
    (ADV_OUT_DIR / "r3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[R3] COMPLETE in", summary["elapsed_s"], "s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
