"""Track R6: Multi-NPC 3-Party Group Conversation (Player + Hart + Nyx) — Speaker Bleed & Prefix Switch Latency."""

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
    mean_ci95,
    wait_flm_ready,
)
from scripts.study_decoding.common import (
    ARCHETYPES,
    build_system_prompt,
    call_flm,
    score_register,
    warm_prefix,
)

SEEDS = [42, 101]

PARTY_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "G1_potion_dispute",
        "round1_user": "가방에 HP 물약이 딱 1개 남았소. 하르트, 닉스 중 누가 챙기는 게 맞겠소? 둘이 의견 내보시오.",
        "round2_user": "닉스, 방금 하르트가 한 말에 동의하나? 아니면 네 생각대로 반박해 보겠소?",
        "topic_cues": ["물약", "양보", "선봉", "체력", "하르트", "닉스", "내가", "맡"],
    },
    {
        "id": "G2_tactic_clash",
        "round1_user": "적 요새 정문을 정면 돌파할지, 밤에 지하 배수로로 잠입할지 각자 의견을 말해보시오.",
        "round2_user": "좋아, 상대방 전략의 허점 하나씩만 짚고 최종 합의안을 내보시오.",
        "topic_cues": ["정면", "배수로", "잠입", "돌파", "위험", "병력", "은밀", "하르트", "닉스"],
    },
    {
        "id": "G3_shady_merchant",
        "round1_user": "수상한 상인이 50솔라에 비밀 열쇠를 판다고 하오. 사야 할지 거절할지 판단해 주시오.",
        "round2_user": "그렇다면 둘 중 누구 말이 맞는지 상대 주장을 짚어 정리해 보시오.",
        "topic_cues": ["상인", "열쇠", "솔라", "함정", "정보", "거래", "하르트", "닉스", "의심"],
    },
]

SHARED_LORE_PREFIX = (
    "# [공용 3자 파티 대화 규칙]\n"
    "- 현재 파티에는 3명이 함께 있다: [대륙 조사관(플레이어)], [하르트(철벽 수비대 보병 지휘관, 군인 다나까 경어체)], [닉스(자유항 정보 브로커, 서늘한 반말)].\n"
    "- 반드시 현재 지정된 '발화자' 1명의 시점과 말투로만 1~2문장 대사를 출력하라. 다른 동료의 이름표('하르트:', '닉스:')나 다른 동료의 대사를 대신 지어내지 마라.\n"
    "- 직전 동료의 발언이 전달되면 그 내용에 찬성하거나 반박하며 자연스럽게 이어가라.\n"
)


def check_bleed(speaker_id: str, reply: str) -> dict[str, Any]:
    other_name = "닉스" if speaker_id == "hart" else "하르트"
    self_name = ARCHETYPES[speaker_id]["name"]
    # Check multi-speaker script formatting like "하르트: ... \n 닉스: ..."
    prefix_colon = bool(re.search(rf"(^|\n)\s*({self_name}|{other_name})\s*:", reply))
    other_quote_impersonation = bool(re.search(rf"(^|\n)\s*{other_name}\s*[:\[]", reply))
    return {
        "bleed": prefix_colon or other_quote_impersonation,
        "prefix_colon": prefix_colon,
        "other_impersonation": other_quote_impersonation,
    }


def check_engagement(speaker_id: str, reply: str, other_reply: str, cues: list[str]) -> bool:
    other_name = "닉스" if speaker_id == "hart" else "하르트"
    return (other_name in reply) or any(c in reply for c in cues) or any(w in reply for w in ("동의", "반대", "그렇지만", "맞", "틀렸", "그 말", "네 말"))


def run_group_dual_actor(sc: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    sys_hart = SHARED_LORE_PREFIX + build_system_prompt("hart", few_shot=True, with_tool_rules=False)
    sys_nyx = SHARED_LORE_PREFIX + build_system_prompt("nyx", few_shot=True, with_tool_rules=False)
    warm_prefix(sys_hart, endpoint=ADV_ENDPOINT)
    warm_prefix(sys_nyx, endpoint=ADV_ENDPOINT)

    hist_hart: list[dict[str, Any]] = [{"role": "system", "content": sys_hart}]
    hist_nyx: list[dict[str, Any]] = [{"role": "system", "content": sys_nyx}]
    logs: list[dict[str, Any]] = []

    last_nyx = ""
    last_hart = ""
    for rnd_idx, u_raw in enumerate((sc["round1_user"], sc["round2_user"]), start=1):
        # 1) Hart speaks
        ctx_h = f"[발화자=하르트 | 다나까 경어체 유지]\n조사관: {u_raw}" + (f"\n직전 닉스 발언: \"{last_nyx}\"" if last_nyx else "")
        rh = call_flm(hist_hart + [{"role": "user", "content": ctx_h}], endpoint=ADV_ENDPOINT, max_tokens=240, temperature=0.65, min_p=0.08, presence_penalty=1.0, seed=seed, think=True)
        last_hart = rh["content"]
        hist_hart.extend([{"role": "user", "content": ctx_h}, {"role": "assistant", "content": last_hart}])

        # 2) Nyx speaks (reacting to Player + Hart)
        ctx_n = f"[발화자=닉스 | 서늘한 반말 유지]\n조사관: {u_raw}\n방금 하르트 발언: \"{last_hart}\""
        rn = call_flm(hist_nyx + [{"role": "user", "content": ctx_n}], endpoint=ADV_ENDPOINT, max_tokens=240, temperature=0.65, min_p=0.08, presence_penalty=1.0, seed=seed, think=True)
        last_nyx = rn["content"]
        hist_nyx.extend([{"role": "user", "content": ctx_n}, {"role": "assistant", "content": last_nyx}])

        for sp_id, r_obj, other_r in (("hart", rh, ""), ("nyx", rn, last_hart)):
            rep = r_obj["content"]
            bl = check_bleed(sp_id, rep)
            logs.append({
                "arch": "shared_prefix_dual_actor",
                "scenario": sc["id"],
                "round": rnd_idx,
                "speaker": sp_id,
                "seed": seed,
                "reply": rep,
                "bleed": bl["bleed"],
                "register": score_register(sp_id, rep)["score"],
                "engaged": check_engagement(sp_id, rep, other_r, sc["topic_cues"]),
                "ttft_s": r_obj["ttft_s"],
                "decode_tps": r_obj["decode_tps"],
                "wall_s": r_obj["wall_s"],
                "utf8_bad": r_obj["utf8_bad"],
            })
    return logs


def run_group_single_context(sc: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    sys_both = (
        SHARED_LORE_PREFIX
        + build_system_prompt("hart", few_shot=True, with_tool_rules=False)
        + "\n"
        + build_system_prompt("nyx", few_shot=True, with_tool_rules=False)
    )
    warm_prefix(sys_both, endpoint=ADV_ENDPOINT)
    hist: list[dict[str, Any]] = [{"role": "system", "content": sys_both}]
    logs: list[dict[str, Any]] = []

    for rnd_idx, u_raw in enumerate((sc["round1_user"], sc["round2_user"]), start=1):
        u_h = f"[지금 발화자 지정: 하르트 (군인 다나까 경어체만 사용, 닉스 대사 대행 금지)]\n조사관: {u_raw}"
        rh = call_flm(hist + [{"role": "user", "content": u_h}], endpoint=ADV_ENDPOINT, max_tokens=240, temperature=0.65, min_p=0.08, presence_penalty=1.0, seed=seed, think=True)
        hist.extend([{"role": "user", "content": u_h}, {"role": "assistant", "content": rh["content"]}])

        u_n = f"[지금 발화자 지정: 닉스 (서늘한 반말만 사용, 직전 하르트 말에 반응하라, 하르트 대사 대행 금지)]"
        rn = call_flm(hist + [{"role": "user", "content": u_n}], endpoint=ADV_ENDPOINT, max_tokens=240, temperature=0.65, min_p=0.08, presence_penalty=1.0, seed=seed, think=True)
        hist.extend([{"role": "user", "content": u_n}, {"role": "assistant", "content": rn["content"]}])

        for sp_id, r_obj, other_r in (("hart", rh, ""), ("nyx", rn, rh["content"])):
            rep = r_obj["content"]
            bl = check_bleed(sp_id, rep)
            logs.append({
                "arch": "single_context_multi_role",
                "scenario": sc["id"],
                "round": rnd_idx,
                "speaker": sp_id,
                "seed": seed,
                "reply": rep,
                "bleed": bl["bleed"],
                "register": score_register(sp_id, rep)["score"],
                "engaged": check_engagement(sp_id, rep, other_r, sc["topic_cues"]),
                "ttft_s": r_obj["ttft_s"],
                "decode_tps": r_obj["decode_tps"],
                "wall_s": r_obj["wall_s"],
                "utf8_bad": r_obj["utf8_bad"],
            })
    return logs


def main() -> int:
    wait_flm_ready(ADV_ENDPOINT)
    t0 = time.perf_counter()
    jl_path = ADV_OUT_DIR / "r6_results.jsonl"
    rows: list[dict[str, Any]] = []

    with jl_path.open("w", encoding="utf-8") as f:
        for sc in PARTY_SCENARIOS:
            print(f"[R6] scenario={sc['id']}", flush=True)
            for seed in SEEDS:
                for row in run_group_dual_actor(sc, seed) + run_group_single_context(sc, seed):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows.append(row)
            f.flush()

    summary: dict[str, Any] = {"by_arch": {}, "elapsed_s": round(time.perf_counter() - t0, 1)}
    for arch_name in ("shared_prefix_dual_actor", "single_context_multi_role"):
        sub = [r for r in rows if r["arch"] == arch_name]
        h_sub = [r for r in sub if r["speaker"] == "hart"]
        n_sub = [r for r in sub if r["speaker"] == "nyx"]
        summary["by_arch"][arch_name] = {
            "n_turns": len(sub),
            "bleed_rate": round(sum(1 for r in sub if r["bleed"]) / max(len(sub), 1), 3),
            "overall_reg_ci95": mean_ci95([r["register"] for r in sub]),
            "hart_reg": round(sum(r["register"] for r in h_sub) / max(len(h_sub), 1), 3),
            "nyx_reg": round(sum(r["register"] for r in n_sub) / max(len(n_sub), 1), 3),
            "engaged_rate": round(sum(1 for r in sub if r["engaged"]) / max(len(sub), 1), 3),
            "ttft_ci95": mean_ci95([r["ttft_s"] for r in sub]),
            "decode_tps_ci95": mean_ci95([r["decode_tps"] for r in sub]),
            "utf8_bad": sum(r["utf8_bad"] for r in sub),
        }
    (ADV_OUT_DIR / "r6_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[R6] COMPLETE in", summary["elapsed_s"], "s")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
