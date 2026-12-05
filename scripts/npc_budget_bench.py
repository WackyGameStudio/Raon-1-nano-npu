"""M6C Benchmark: Korean RPG NPC Latency & Quality under <think> Token Budgets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

SHARED_SYSTEM_PROMPT = (
    "당신은 중세 판타지 RPG '에텔가드 연대기'의 핵심 NPC '엘라라(은빛 성채 수석 서기관)'입니다.\n"
    "[세계관 설정]\n"
    "1. 대륙의 마력원 '에테르 심장'은 300년 전 대균열 때 4개의 파편으로 갈라져 각 진영에 보관되어 있다.\n"
    "2. 은빛 성채(질서파)는 북부 파편을 수호하며, 그림자 길드(자유파)는 남부 항구 도시 카르타에서 고대 유물을 암거래한다.\n"
    "3. 최근 붉은 달이 떠오른 뒤 북부 관문의 봉인이 약화되어, 마력 폭주 현상과 고대 골렘의 이상 행동이 보고되고 있다.\n"
    "4. 엘라라는 차분하고 격식 있는 존댓말을 사용하되, 위급한 전투 상황에서는 짧고 단호하게 핵심 행동 지침만 전달한다.\n"
    "5. 모든 수치·인명·지역명은 설정과 일치해야 하며, 불필요한 장광설 없이 플레이어가 바로 행동할 수 있게 답해야 한다.\n"
    "[사용 가능 도구]\n"
    "- give_quest(quest_id: str, urgency: str)\n"
    "- open_gate(gate_name: str, clearance: int)\n"
)

NPC_TURNS: list[dict[str, str]] = [
    {
        "turn_id": "lore_qa",
        "prompt": "서기관님, 최근 북부 관문에서 이상 현상이 일어난 이유가 정확히 무엇입니까? 두 문장으로 요약해 주세요.",
    },
    {
        "turn_id": "faction_secret",
        "prompt": "그림자 길드가 남부 카르타에서 노리고 있는 것이 에테르 심장의 파편과 관련이 있나요?",
    },
    {
        "turn_id": "tool_quest",
        "prompt": '북부 관문 정찰을 지금 즉시 맡겠습니다. 공식 퀘스트를 발령할 때만 <tool_call>{"name": "give_quest", "arguments": {"quest_id": "north_gate_recon", "urgency": "high"}}</tool_call> 형식으로 응답해 주세요.',
    },
    {
        "turn_id": "emotion_continuity",
        "prompt": "방금 전 그 퀘스트가 실패하면 은빛 성채의 주민들은 어떻게 되는지, 당신의 솔직한 심정을 들려주세요.",
    },
    {
        "turn_id": "combat_callout",
        "prompt": "[긴급 전투] 고대 골렘 3기가 성문을 부수고 돌진 중입니다! 지금 당장 취해야 할 한 가지 행동을 20자 이내로 외쳐주세요!",
    },
]


def post_chat(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    presence_penalty: float | None,
    repeat_last_n: int | None,
    think: bool | None,
    timeout: float,
) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if repeat_last_n is not None:
        payload["repeat_last_n"] = repeat_last_n
    if think is not None:
        payload["think"] = think

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data, time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark NPC <think> budget forcing latency.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:52632/v1/chat/completions")
    parser.add_argument("--model", default="raon1-nano:3.1b")
    parser.add_argument("--budgets", nargs="+", type=int, default=[128, 256, 512, 2048])
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/eval_m6c_npc"))
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "npc_bench.jsonl"

    rows: list[dict[str, Any]] = []
    # Warmup Prefix Cache with shared system prompt
    post_chat(
        args.endpoint,
        args.model,
        [{"role": "system", "content": SHARED_SYSTEM_PROMPT}, {"role": "user", "content": "준비 확인."}],
        max_tokens=16,
        temperature=0.0,
        presence_penalty=None,
        repeat_last_n=None,
        think=False,
        timeout=args.timeout,
    )

    with out_jsonl.open("w", encoding="utf-8") as f:
        for budget in args.budgets:
            mode_name = "unconstrained" if budget >= 2048 else f"budget_{budget}"
            latencies: list[float] = []
            for turn in NPC_TURNS:
                msgs = [
                    {"role": "system", "content": SHARED_SYSTEM_PROMPT},
                    {"role": "user", "content": turn["prompt"]},
                ]
                r1, el1 = post_chat(
                    args.endpoint,
                    args.model,
                    msgs,
                    max_tokens=budget,
                    temperature=0.1,
                    presence_penalty=1.5,
                    repeat_last_n=-1,
                    think=None,
                    timeout=args.timeout,
                )
                ch1 = r1["choices"][0]
                u1 = r1.get("usage", {})
                c1 = str(ch1["message"].get("content") or "")
                rs1 = str(ch1["message"].get("reasoning_content") or "")
                fr1 = str(ch1.get("finish_reason") or "")

                budget_forced = False
                el2 = 0.0
                final_content = c1
                t2_tok = 0
                if fr1 == "length" and not c1.strip():
                    budget_forced = True
                    t2_msgs = [
                        {"role": "system", "content": SHARED_SYSTEM_PROMPT},
                        {"role": "user", "content": turn["prompt"]},
                        {"role": "assistant", "content": f"추론 요약:\n{rs1[-2000:]}"},
                        {
                            "role": "user",
                            "content": "추론을 마치고 지금 즉시 플레이어에게 할 최종 응답만 출력하세요.",
                        },
                    ]
                    r2, el2 = post_chat(
                        args.endpoint,
                        args.model,
                        t2_msgs,
                        max_tokens=256,
                        temperature=0.1,
                        presence_penalty=1.5,
                        repeat_last_n=-1,
                        think=False,
                        timeout=args.timeout,
                    )
                    u2 = r2.get("usage", {})
                    final_content = str(r2["choices"][0]["message"].get("content") or "")
                    t2_tok = int(u2.get("completion_tokens", 0))

                tot_el = el1 + el2
                latencies.append(tot_el)
                row = {
                    "mode": mode_name,
                    "budget": budget,
                    "turn_id": turn["turn_id"],
                    "prompt": turn["prompt"],
                    "prompt_tokens": int(u1.get("prompt_tokens", 0)),
                    "prefill_tps": float(u1.get("prefill_speed_tps", 0.0)),
                    "decode_tps": float(u1.get("decoding_speed_tps", 0.0)),
                    "turn1_tokens": int(u1.get("completion_tokens", 0)),
                    "turn1_finish": fr1,
                    "budget_forced": budget_forced,
                    "turn2_tokens": t2_tok,
                    "total_s": round(tot_el, 3),
                    "reasoning_content": rs1,
                    "content": final_content,
                }
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(
                    f"[{mode_name:13s}] {turn['turn_id']:18s} | total={tot_el:5.2f}s "
                    f"t1_tok={row['turn1_tokens']:4d} bf={int(budget_forced)} "
                    f"dec={row['decode_tps']:5.1f} tok/s | ans={final_content[:70]!r}",
                    flush=True,
                )
            avg_el = sum(latencies) / len(latencies)
            p95 = max(latencies)
            print(
                f"=== {mode_name}: mean={avg_el:.2f}s max={p95:.2f}s "
                f"bf={sum(1 for r in rows if r['mode']==mode_name and r['budget_forced'])}/{len(NPC_TURNS)} ===",
                flush=True,
            )

    (args.out_dir / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
