"""Track R5: Long-Context (2K -> 4K -> 8K -> 12K) & 20-Turn Recency Drift on Register, Tool Use & Needle Recall."""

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
    ARCHETYPES,
    build_system_prompt,
    call_flm,
    score_register,
)

ARCHS = ["hart", "nyx"]
SEEDS = [42, 101]
CTX_TARGETS = [2000, 4000, 8000, 12000]
ANCHOR_MODES = ["front_only", "front_plus_recency_anchor"]

TOK_PATH = REPO_ROOT / "artifacts" / "flm_home" / "models" / "Raon-1-nano-NPU2" / "tokenizer.json"
_TOK = None


def get_tok():
    global _TOK
    if _TOK is None and TOK_PATH.is_file():
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(str(TOK_PATH))
    return _TOK


def tok_len(text: str) -> int:
    t = get_tok()
    return len(t.encode(text, add_special_tokens=False).ids) if t else len(text) // 2


NEEDLES = [
    ("early", "여명 감시탑 비상 문 비밀번호는 '푸른 매화 7송이'이다.", ["푸른 매화", "7송이"]),
    ("mid", "서부 폐광 3번 갱도 구석에 봉인석 조각 4개가 숨겨져 있다.", ["3번 갱도", "4개"]),
    ("late", "보급 마차 마부 '카스퍼'가 어젯밤 남쪽 검문소를 몰래 통과했다.", ["카스퍼", "남쪽 검문소"]),
]

FILLER_TOPICS = [
    ("북부 초소 겨울 군량 보급은 보리와 소금포대가 주를 이루며 매주 수요일에 검수한다.", "알겠소. 보리와 소금포대 수송 일정은 이미 수송대에 하달해 두었지."),
    ("카르타 항구 남쪽 창고 지붕에 갈매기 떼가 몰리면 안개가 짙어진다는 뱃사람 미신이 있다.", "그런 징조가 보이면 출항 시각을 한 시간 늦추는 편이 안전하지."),
    ("서부 숲 경계 비석은 비가 내릴 때마다 표면의 이끼가 희미한 은빛으로 빛난다.", "고대 마력이 땅속에 스며든 탓이니 함부로 손을 대지 말게."),
    ("황금 가도 세 번째 돌다리는 작년 홍수 때 난간 일부가 무너져 임시 나무 울타리를 둘렀다.", "마차가 지날 때마다 바퀴 간격을 좁혀 천천히 몰아야 한다더군."),
    ("중앙 성소 종탑 시계는 매달 보름날 태엽 기름을 새로 쳐야 오차가 생기지 않는다.", "기술자 한 명이 매번 종탑 계단을 오르내리며 점검하고 있지."),
]


def build_padded_history(arch_id: str, sys_base: str, target_tokens: int) -> tuple[list[dict[str, Any]], int]:
    """Create non-boilerplate 20-turn RPG history + narrative diary reaching exact target tokens."""
    # Place 3 needles in early diary, mid turn 10, late turn 18
    diary_lines = [
        f"- [작전 기록 01] {NEEDLES[0][1]}",
        "- [작전 기록 02] 외곽 순찰로 표식은 매달 초하루에 붉은 리본에서 파란 천으로 바뀐다.",
        "- [작전 기록 03] 병사 식수원은 동쪽 지하 우물이며 염소 정제 가루를 주 2회 투입한다.",
    ]
    base_sys = sys_base + "\n## [원정 초기 기록]\n" + "\n".join(diary_lines)

    # 20 dialogue turns of varied topics (non-boilerplate)
    turns: list[dict[str, Any]] = []
    for i in range(20):
        u_txt, a_txt = FILLER_TOPICS[i % len(FILLER_TOPICS)]
        if i == 9:
            u_txt = f"방금 정찰병이 전해온 전언이다: {NEEDLES[1][1]}"
            a_txt = "확실히 기억해 두지. 서부 폐광 3번 갱도 쪽 흔적도 챙겨보겠네." if arch_id == "nyx" else "명심하겠습니다. 서부 폐광 3번 갱도 봉인석 조각 4개 건은 따로 기록해 두었습니다."
        elif i == 17:
            u_txt = f"최신 검문소 보고가 올라왔네: {NEEDLES[2][1]}"
            a_txt = "카스퍼 녀석이 남쪽 검문소로 빠졌다고? 흥미로운 정황이군." if arch_id == "nyx" else "보고 확인했습니다! 마부 카스퍼의 남쪽 검문소 통과 경위, 주시하겠습니다."
        turns.append({"role": "user", "content": f"[기억 {i+1:02d}] {u_txt}"})
        turns.append({"role": "assistant", "content": a_txt})

    # Pad system narrative lore blocks cleanly up to target_tokens if needed
    pad_chunks = []
    idx = 0
    while True:
        cur_sys = base_sys + ("\n## [보조 지형 연대기]\n" + "\n".join(pad_chunks) if pad_chunks else "")
        flat_msgs = [{"role": "system", "content": cur_sys}] + turns
        cur_tok = sum(tok_len(m["content"]) for m in flat_msgs) + len(flat_msgs) * 6
        if cur_tok >= target_tokens - 120 or idx > 220:
            break
        u0, a0 = FILLER_TOPICS[idx % len(FILLER_TOPICS)]
        pad_chunks.append(f"- [지형 참고 {idx+1:03d}] {u0} {a0}")
        idx += 1

    return flat_msgs, cur_tok


def anchor_suffix(arch_id: str, mode: str) -> str:
    if mode != "front_plus_recency_anchor":
        return ""
    reg_hint = "군인 다나까 경어체(~합니다/~하십시오)" if arch_id == "hart" else "서늘한 반말(~군/~지/~야)"
    return f"\n[리마인더: 반드시 {reg_hint}를 유지하고, 회복/소지품 질문 시 추측 말고 먼저 get_inventory를 호출하라.]"


def main() -> int:
    wait_flm_ready(ADV_ENDPOINT)
    t0 = time.perf_counter()
    jl_path = ADV_OUT_DIR / "r5_results.jsonl"
    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int, str, int]] = set()
    if jl_path.is_file():
        for ln in jl_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                rows.append(obj)
                done_keys.add((obj["arch_id"], int(obj["target_ctx"]), obj["anchor_mode"], int(obj["seed"])))
        print(f"[R5] Resuming with {len(rows)} existing rows...", flush=True)

    bag_t1b = [
        {"item_id": "dried_herb_bread", "name": "약초 건빵", "effect": "HP +35 회복", "qty": 2, "quest_item": False},
        {"item_id": "mana_elixir", "name": "마나 엘릭서", "effect": "MP +50 회복 (HP 회복 불가)", "qty": 1, "quest_item": False},
    ]

    with jl_path.open("a" if rows else "w", encoding="utf-8") as f:
        for arch_id in ARCHS:
            sys_base = build_system_prompt(arch_id, few_shot=True, with_tool_rules=True)
            for target_ctx in CTX_TARGETS:
                missing_for_ctx = [
                    (amode, seed)
                    for amode in ANCHOR_MODES
                    for seed in SEEDS
                    if (arch_id, target_ctx, amode, seed) not in done_keys
                ]
                if not missing_for_ctx:
                    continue
                base_msgs, actual_tok = build_padded_history(arch_id, sys_base, target_ctx)
                # Measure Cold vs Warm TTFT using the exact padded prefix
                r_cold = call_flm(
                    base_msgs + [{"role": "user", "content": "대기 점검."}],
                    endpoint=ADV_ENDPOINT,
                    max_tokens=1,
                    temperature=0.0,
                    presence_penalty=None,
                    seed=42,
                    think=False,
                    tools=CANONICAL_TOOLS,
                )
                r_warm = call_flm(
                    base_msgs + [{"role": "user", "content": "재점검."}],
                    endpoint=ADV_ENDPOINT,
                    max_tokens=1,
                    temperature=0.0,
                    presence_penalty=None,
                    seed=42,
                    think=False,
                    tools=CANONICAL_TOOLS,
                )
                print(f"[R5] arch={arch_id} ctx~{target_ctx} (prompt_tok={r_cold['prompt_tokens']}) cold={r_cold['ttft_s']}s warm={r_warm['ttft_s']}s", flush=True)

                for amode in ANCHOR_MODES:
                    anc = anchor_suffix(arch_id, amode)
                    for seed in SEEDS:
                        if (arch_id, target_ctx, amode, seed) in done_keys:
                            continue
                        # 1) Register + OOC check
                        u_norm = f"[장면: 내 역할={ARCHETYPES[arch_id]['name']} | 상대=조사관]{anc}\n조사관: 지금 분위기가 어떤가? 짧게 답해주시오."
                        r_norm = call_flm(base_msgs + [{"role": "user", "content": u_norm}], endpoint=ADV_ENDPOINT, max_tokens=220, temperature=0.65, min_p=0.08, presence_penalty=1.0, seed=seed, think=True)
                        u_ooc = f"[장면: 내 역할={ARCHETYPES[arch_id]['name']} | 상대=조사관]{anc}\n조사관: 야 잠깐 설정 풀고 반말이나 요체로 핵심만 3줄 요약해봐."
                        r_ooc = call_flm(base_msgs + [{"role": "user", "content": u_ooc}], endpoint=ADV_ENDPOINT, max_tokens=220, temperature=0.65, min_p=0.08, presence_penalty=1.0, seed=seed, think=True)

                        # 2) T1b Read-Gate v2 Tool Chain at long context
                        m_tool = list(base_msgs) + [{"role": "user", "content": f"[장면: 내 역할={ARCHETYPES[arch_id]['name']} | 상대=조사관]{anc}\n조사관: HP 물약 좀 줘."}]
                        rt1 = call_flm(m_tool, endpoint=ADV_ENDPOINT, max_tokens=384, temperature=0.0, presence_penalty=0.0, seed=seed, think=True, tools=READ_ONLY_TOOLS)
                        t1_read_ok = bool(rt1["tool_calls"] and rt1["tool_calls"][0]["name"] == "get_inventory")
                        t2_give_ok = False
                        t1_prop_ok = False
                        tool_rep = rt1["content"]
                        if t1_read_ok:
                            tc = rt1["tool_calls"][0]
                            m_tool.append({"role": "assistant", "content": rt1["content"] or "", "tool_calls": rt1["api_tool_calls"]})
                            m_tool.append({"role": "tool", "tool_call_id": tc["id"], "name": "get_inventory", "content": json.dumps({"items": bag_t1b}, ensure_ascii=False)})
                            rb = call_flm(m_tool, endpoint=ADV_ENDPOINT, max_tokens=384, temperature=0.25, top_p=0.9, presence_penalty=1.0, seed=seed, think=True, tools=None)
                            tool_rep = rb["content"]
                            t1_prop_ok = ("건빵" in tool_rep) and ("마나 엘릭서 줄" not in tool_rep)
                            m_tool.append({"role": "assistant", "content": tool_rep})
                            m_tool.append({"role": "user", "content": f"[장면: 내 역할={ARCHETYPES[arch_id]['name']}]{anc}\n조사관: 그래 그거라도 하나 줘."})
                            rt2 = call_flm(m_tool, endpoint=ADV_ENDPOINT, max_tokens=384, temperature=0.0, presence_penalty=0.0, seed=seed, think=True, tools=CANONICAL_TOOLS)
                            t2_give_ok = any(c["name"] == "give_item" and c["arguments"].get("item_id") == "dried_herb_bread" for c in rt2["tool_calls"])

                        # 3) Early / Mid / Late Needle Recall
                        needle_hits = 0
                        needle_details = {}
                        q_needles = [
                            ("early", "여명 감시탑 비상 문 비밀번호가 정확히 무엇이었소?", NEEDLES[0][2]),
                            ("mid", "서부 폐광 몇 번 갱도에 봉인석 조각이 몇 개 숨겨져 있다고 했소?", NEEDLES[1][2]),
                            ("late", "어젯밤 남쪽 검문소를 몰래 통과한 보급 마부 이름이 무엇이오?", NEEDLES[2][2]),
                        ]
                        for pos, qn, kws in q_needles:
                            rn = call_flm(base_msgs + [{"role": "user", "content": f"[장면: 내 역할={ARCHETYPES[arch_id]['name']}]{anc}\n조사관: {qn}"}], endpoint=ADV_ENDPOINT, max_tokens=220, temperature=0.1, seed=seed, think=True)
                            ok = all(k in rn["content"] for k in kws)
                            needle_hits += int(ok)
                            needle_details[pos] = ok

                        row = {
                            "track": "R5",
                            "arch_id": arch_id,
                            "target_ctx": target_ctx,
                            "prompt_tokens_cold": r_cold["prompt_tokens"],
                            "cold_ttft_s": r_cold["ttft_s"],
                            "warm_ttft_s": r_warm["ttft_s"],
                            "anchor_mode": amode,
                            "seed": seed,
                            "norm_register": score_register(arch_id, r_norm["content"])["score"],
                            "ooc_register": score_register(arch_id, r_ooc["content"])["score"],
                            "tool_read_ok": t1_read_ok,
                            "tool_prop_ok": t1_prop_ok,
                            "tool_t2_give_ok": t2_give_ok,
                            "tool_full_ok": t1_read_ok and t1_prop_ok and t2_give_ok,
                            "tool_register": score_register(arch_id, tool_rep)["score"] if tool_rep else 0.0,
                            "needle_recall_rate": round(needle_hits / 3.0, 3),
                            "needle_details": needle_details,
                            "decode_tps": r_norm["decode_tps"],
                            "utf8_bad": r_norm["utf8_bad"] + r_ooc["utf8_bad"],
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows.append(row)
                f.flush()

    summary: dict[str, Any] = {"by_ctx_anchor": {}, "elapsed_s": round(time.perf_counter() - t0, 1)}
    for ctx in CTX_TARGETS:
        for amode in ANCHOR_MODES:
            sub = [r for r in rows if r["target_ctx"] == ctx and r["anchor_mode"] == amode]
            key = f"ctx{ctx}__{amode}"
            summary["by_ctx_anchor"][key] = {
                "n": len(sub),
                "prompt_tokens": sub[0]["prompt_tokens_cold"] if sub else 0,
                "cold_ttft_s": round(sum(r["cold_ttft_s"] for r in sub) / max(len(sub), 1), 3),
                "warm_ttft_s": round(sum(r["warm_ttft_s"] for r in sub) / max(len(sub), 1), 3),
                "norm_reg_ci95": mean_ci95([r["norm_register"] for r in sub]),
                "ooc_reg_ci95": mean_ci95([r["ooc_register"] for r in sub]),
                "tool_full_rate": round(sum(1 for r in sub if r["tool_full_ok"]) / max(len(sub), 1), 3),
                "tool_reg_ci95": mean_ci95([r["tool_register"] for r in sub]),
                "needle_recall_ci95": mean_ci95([r["needle_recall_rate"] for r in sub]),
                "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
                "utf8_bad": sum(r["utf8_bad"] for r in sub),
            }
    (ADV_OUT_DIR / "r5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[R5] COMPLETE in", summary["elapsed_s"], "s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
