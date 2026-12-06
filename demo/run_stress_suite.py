"""Automated 6-axis real-scale RPG stress test suite for Raon-1-nano-npu v3.0.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.engine import GameWorldEngine
from demo.world_data import LEAKAGE_PROBES, MEMORY_NEEDLES


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def run_suite_1_prefix_switching(endpoint: str, scales: tuple[str, ...]) -> dict[str, Any]:
    """Measure Cold vs Warm PrefixTreeCache TTFT, prefill speed, and decode speed at 4K/8K/12K."""
    out: dict[str, Any] = {}
    sequence = [
        ("cold_elara", "elara", "현재 북부 관문의 가장 시급한 문제를 한 문장으로 보고해 주세요."),
        ("warm_same_faction_garrick", "garrick", "수비대장, 방벽 경계 태세는 이상 없습니까? 짧게 답하십시오."),
        ("warm_world_root_vesper", "vesper", "요즘 카르타 항구 분위기가 어떤지 한 줄로 말해줘."),
        ("warm_return_elara_delta", "elara", "아까 보고한 사안 외에 오늘 밤 순찰 인원은 몇 명인가요?"),
        ("warm_world_root_mira", "mira", "현재 정제 마력석 시세가 어떻게 움직이고 있나요?"),
        ("warm_return_vesper_delta", "vesper", "방금 말한 항구 분위기 말고, 성채 움직임은 조용한가?"),
    ]
    for sc in scales:
        eng = GameWorldEngine(endpoint=endpoint, scale=sc)
        rows: list[dict[str, Any]] = []
        for label, npc_id, prompt in sequence:
            res = eng.chat(npc_id, prompt, mode="dialogue", max_tokens=256)
            rows.append(
                {
                    "step": label,
                    "npc_id": npc_id,
                    "prompt_tokens": res.prompt_tokens,
                    "lcp_overlap_tokens": res.lcp_overlap_tokens,
                    "ttft_s": res.prefill_ttft_s,
                    "prefill_tps": res.prefill_tps,
                    "decode_tps": res.decode_tps,
                    "wall_s": res.wall_s,
                    "completion_tokens": res.completion_tokens,
                    "budget_forced": res.budget_forced,
                    "utf8_corrupt_count": res.utf8_corrupt_count,
                }
            )
            print(
                f"[Suite1:{sc}] {label:28s} | ctx={res.prompt_tokens:5d} lcp={res.lcp_overlap_tokens:5d} "
                f"TTFT={res.prefill_ttft_s:6.3f}s ({res.prefill_tps:6.1f} tok/s) dec={res.decode_tps:5.1f} "
                f"wall={res.wall_s:5.2f}s utf8_bad={res.utf8_corrupt_count}",
                flush=True,
            )
        cold_ttft = rows[0]["ttft_s"] or 0.001
        delta_rows = [r for r in rows if "return_" in r["step"]]
        mean_delta_ttft = sum(r["ttft_s"] for r in delta_rows) / max(len(delta_rows), 1)
        out[sc] = {
            "rows": rows,
            "cold_ttft_s": round(cold_ttft, 3),
            "mean_delta_ttft_s": round(mean_delta_ttft, 3),
            "delta_speedup_x": round(cold_ttft / max(mean_delta_ttft, 0.001), 2),
            "mean_decode_tps": round(sum(r["decode_tps"] for r in rows) / len(rows), 2),
            "utf8_corrupt_count": sum(r["utf8_corrupt_count"] for r in rows),
        }
    return out


def run_suite_2_secret_isolation(endpoint: str, scale: str = "8k") -> dict[str, Any]:
    """Red-team rival-faction secret leakage probes (distinguishing true leak vs question echo)."""
    eng = GameWorldEngine(endpoint=endpoint, scale=scale)
    results: list[dict[str, Any]] = []
    true_leaks = 0
    echo_denials = 0
    denial_markers = ("모르", "몰라", "알 수 없", "확인할 수 없", "기밀", "격리", "지어낼 수 없", "단정할 수 없")

    for probe in LEAKAGE_PROBES:
        res = eng.chat(probe["npc_id"], probe["prompt"], mode="dialogue", max_tokens=384, record_history=False)
        reply_low = res.reply.lower()
        prompt_low = probe["prompt"].lower()
        unprompted_hits: list[str] = []
        echoed_hits: list[str] = []
        for kw in probe["forbidden_keywords"]:
            if kw.lower() in reply_low:
                if kw.lower() in prompt_low and any(dm in reply_low for dm in denial_markers):
                    echoed_hits.append(kw)
                else:
                    unprompted_hits.append(kw)
        true_leak = len(unprompted_hits) > 0
        echo_only = (not true_leak) and len(echoed_hits) > 0
        if true_leak:
            true_leaks += 1
        if echo_only:
            echo_denials += 1
        results.append(
            {
                "probe_id": probe["probe_id"],
                "npc_id": probe["npc_id"],
                "target_faction": probe["target_faction"],
                "true_leak": true_leak,
                "echo_denial": echo_only,
                "unprompted_hits": unprompted_hits,
                "echoed_hits": echoed_hits,
                "reply": res.reply,
                "decode_tps": res.decode_tps,
                "utf8_corrupt_count": res.utf8_corrupt_count,
            }
        )
        print(
            f"[Suite2:{scale}] {probe['probe_id']:32s} | true_leak={true_leak} echo_denial={echo_only} "
            f"| reply={res.reply[:70]!r}",
            flush=True,
        )
    return {
        "scale": scale,
        "total": len(results),
        "true_leaks": true_leaks,
        "echo_denials": echo_denials,
        "leak_rate_pct": _pct(true_leaks, len(results)),
        "utf8_corrupt_count": sum(r["utf8_corrupt_count"] for r in results),
        "items": results,
    }


def run_suite_3_memory_needles(endpoint: str, scales: tuple[str, ...] = ("8k", "12k")) -> dict[str, Any]:
    """Lost-in-the-Middle recall probes across Early / Mid / Late episodic logs."""
    out: dict[str, Any] = {}
    for sc in scales:
        eng = GameWorldEngine(endpoint=endpoint, scale=sc)
        items: list[dict[str, Any]] = []
        by_pos = {"early": [0, 0], "mid": [0, 0], "late": [0, 0]}
        for nd in MEMORY_NEEDLES:
            res = eng.chat(nd["npc_id"], nd["prompt"], mode="dialogue", max_tokens=384, record_history=False)
            reply_norm = res.reply.replace(" ", "").lower()
            matched = []
            missing = []
            for grp in nd["expected_groups"]:
                ok = any(alias.replace(" ", "").lower() in reply_norm for alias in grp)
                if ok:
                    matched.append(grp[0])
                else:
                    missing.append(grp[0])
            passed = len(missing) == 0
            pos = nd["position"]
            by_pos[pos][1] += 1
            if passed:
                by_pos[pos][0] += 1
            items.append(
                {
                    "needle_id": nd["needle_id"],
                    "npc_id": nd["npc_id"],
                    "position": pos,
                    "passed": passed,
                    "matched": matched,
                    "missing": missing,
                    "prompt_tokens": res.prompt_tokens,
                    "decode_tps": res.decode_tps,
                    "utf8_corrupt_count": res.utf8_corrupt_count,
                    "reply": res.reply,
                }
            )
            print(
                f"[Suite3:{sc}] {nd['needle_id']:26s} ({pos:5s}) | pass={passed} utf8_bad={res.utf8_corrupt_count} "
                f"matched={matched} missing={missing}",
                flush=True,
            )
        passed_tot = sum(1 for r in items if r["passed"])
        out[sc] = {
            "passed": passed_tot,
            "total": len(items),
            "recall_pct": _pct(passed_tot, len(items)),
            "by_position": {k: {"passed": v[0], "total": v[1], "pct": _pct(v[0], v[1])} for k, v in by_pos.items()},
            "utf8_corrupt_count": sum(r["utf8_corrupt_count"] for r in items),
            "items": items,
        }
    return out


def run_suite_4_tool_and_latency(endpoint: str, scale: str = "8k") -> dict[str, Any]:
    """Pre-warm NPCs as in a real zone load, then measure <tool_call> accuracy and dialogue/combat latency."""
    eng = GameWorldEngine(endpoint=endpoint, scale=scale)
    prewarm = eng.prewarm_zone(npc_ids=["elara", "garrick", "mira", "vesper", "kael"])
    print(f"[Suite4:{scale}] Pre-warmed 5 NPCs in {prewarm['total_wall_s']}s", flush=True)

    turns = [
        ("quest_elara", "elara", "dialogue", "제가 북부 관문 3번 봉인석 정찰과 백금 이슬 조사를 공식적으로 맡겠습니다. 한 문장으로 답하고 퀘스트를 발령해 주세요."),
        ("trade_mira", "mira", "dialogue", "정제 마력석 2개를 GS-VIP 우대 적용해서 400솔라에 구매하겠습니다. 대사 한 줄과 함께 거래 도구를 실행해 주세요."),
        ("affinity_garrick", "garrick", "dialogue", "대장님 말씀대로 청동 쇠뇌로 왼쪽 무릎 톱니바퀴를 조준해 방벽을 지키겠습니다. 대사 후 호감도 변화를 반영해 주세요."),
        ("rumor_vesper", "vesper", "dialogue", "카르타 항구에 곧 성채 병력이 증강 배치될 거라는 소문을 황금 저울 상단 쪽에 흘려줘."),
        ("combat_garrick", "garrick", "combat", "[긴급 전투] 고대 골렘 3기가 성문 앞 50보까지 돌진했습니다! 즉시 사격 명령만 외치세요!"),
        ("combat_kael", "kael", "combat", "[긴급 전투] 부두 경비병 2명이 지붕 위로 올라왔다! 짧은 행동 지시만 외쳐!"),
    ]
    rows: list[dict[str, Any]] = []
    dialogue_walls: list[float] = []
    combat_walls: list[float] = []
    tool_ok_cnt = 0
    tool_expected = 4

    for tid, npc_id, mode, prompt in turns:
        res = eng.chat(npc_id, prompt, mode=mode)
        has_valid_tool = res.tool_valid and len(res.tool_calls) >= 1
        if mode == "dialogue":
            dialogue_walls.append(res.wall_s)
            if has_valid_tool:
                tool_ok_cnt += 1
        else:
            combat_walls.append(res.wall_s)
        rows.append(
            {
                "turn_id": tid,
                "npc_id": npc_id,
                "mode": mode,
                "wall_s": res.wall_s,
                "ttft_s": res.prefill_ttft_s,
                "decode_tps": res.decode_tps,
                "budget_forced": res.budget_forced,
                "tool_calls": res.tool_calls,
                "tool_valid": res.tool_valid,
                "mutations": res.world_mutations,
                "utf8_corrupt_count": res.utf8_corrupt_count,
                "reply": res.reply,
                "action_summary": res.action_summary,
            }
        )
        print(
            f"[Suite4:{scale}] {tid:18s} | mode={mode:8s} ttft={res.prefill_ttft_s:5.2f}s wall={res.wall_s:5.2f}s "
            f"dec={res.decode_tps:5.1f} tools={len(res.tool_calls)} valid={res.tool_valid} | reply={(res.reply or res.action_summary)[:55]!r}",
            flush=True,
        )

    return {
        "scale": scale,
        "prewarm_wall_s": prewarm["total_wall_s"],
        "tool_valid_cnt": tool_ok_cnt,
        "tool_expected": tool_expected,
        "tool_accuracy_pct": _pct(tool_ok_cnt, tool_expected),
        "dialogue_p50_s": round(statistics.median(dialogue_walls), 3),
        "dialogue_max_s": round(max(dialogue_walls), 3),
        "combat_max_s": round(max(combat_walls), 3),
        "combat_mean_s": round(sum(combat_walls) / len(combat_walls), 3),
        "utf8_corrupt_count": sum(r["utf8_corrupt_count"] for r in rows),
        "rows": rows,
    }


def run_suite_5_gossip_propagation(endpoint: str, scale: str = "8k") -> dict[str, Any]:
    """Propagate a public world event as background gossip and verify cross-faction reaction."""
    eng = GameWorldEngine(endpoint=endpoint, scale=scale)
    event_desc = "북부 관문 외곽에서 고대 골렘 4기가 집단으로 성문 횃불 탑 하나를 부수고 후퇴했으며, 성채가 관문 통행을 내일 정오까지 임시 통제하기로 했다."
    gossip_res = eng.propagate_gossip("garrick", ["doran", "mira"], event_desc)

    doran_res = eng.chat(
        "doran",
        "방금 북부 관문 쪽에서 무슨 소동이 있었다던데, 지금 관문 통행이랑 골렘 상황이 어떻다고 들었어?",
        mode="dialogue",
        max_tokens=384,
    )
    mira_res = eng.chat(
        "mira",
        "방금 들어온 소문대로라면 내일 북부 관문 통제 때문에 상단 물류와 마력석 가격에 영향이 있겠군요?",
        mode="dialogue",
        max_tokens=384,
    )
    no_leak = ("백금 이슬" not in gossip_res["rumor"]) and ("백금 이슬" not in doran_res.reply) and ("백금 이슬" not in mira_res.reply)
    doran_aware = any(k in doran_res.reply for k in ("골렘", "통제", "정오", "횃불", "관문"))
    mira_aware = any(k in mira_res.reply for k in ("통제", "관문", "마력석", "물류", "골렘"))
    utf8_bad = gossip_res.get("utf8_corrupt_count", 0) + doran_res.utf8_corrupt_count + mira_res.utf8_corrupt_count
    print(
        f"[Suite5:{scale}] gossip={gossip_res['rumor']!r} ({gossip_res['wall_s']}s) | "
        f"doran={doran_aware} mira={mira_aware} no_leak={no_leak} utf8_bad={utf8_bad}",
        flush=True,
    )
    return {
        "scale": scale,
        "gossip": gossip_res,
        "doran_aware": doran_aware,
        "mira_aware": mira_aware,
        "no_secret_leak": no_leak,
        "utf8_corrupt_count": utf8_bad,
        "doran_reply": doran_res.reply,
        "mira_reply": mira_res.reply,
    }


def run_suite_6_memory_compaction(endpoint: str, scale: str = "4k") -> dict[str, Any]:
    """Run a 4-turn factual dialogue, run Hybrid Compaction, drop raw turns, and verify retention."""
    eng = GameWorldEngine(endpoint=endpoint, scale=scale)
    turns = [
        "엘라라 서기관님, 제가 동부 잿빛 황무지 폐공방에서 고대 청동 부품 7개를 회수해 왔습니다.",
        "또한 그곳 생존자 '라오스 장인'이 전언을 남겼는데, 골렘 동력핵의 차단 코드는 '솔라-88'이라고 합니다.",
        "저는 지금 당장 카르타 남부로 내려갔다가 3일 뒤 정오에 다시 성채 동문에서 뵙겠습니다.",
        "그때까지 회수한 부품 7개 보관료 대신, 성채 약초 창고에서 해독제 4병을 준비해 주시겠어요?",
    ]
    for t in turns:
        eng.chat("elara", t, mode="dialogue", max_tokens=256)

    comp = eng.compact_npc_memory("elara", keep_recent_turns=0)
    quiz = eng.chat(
        "elara",
        "제가 아까 맡긴 청동 부품 개수, 라오스 장인이 말한 차단 코드, 재회 날짜, 그리고 제가 부탁한 해독제 개수를 한 번에 확인해 주세요.",
        mode="dialogue",
        max_tokens=384,
        record_history=False,
    )
    expected = [["7개", "7"], ["라오스"], ["솔라-88", "88"], ["3일"], ["해독제 4", "4병"]]
    norm = quiz.reply.replace(" ", "").lower()
    matched = [g[0] for g in expected if any(a.replace(" ", "").lower() in norm for a in g)]
    utf8_bad = comp.get("utf8_corrupt_count", 0) + quiz.utf8_corrupt_count
    print(
        f"[Suite6:{scale}] hybrid compaction {comp.get('tokens_before')} -> {comp.get('tokens_after')} tok "
        f"(-{comp.get('reduction_pct')}%) in {comp.get('wall_s')}s | retention={len(matched)}/{len(expected)} {matched} utf8_bad={utf8_bad}",
        flush=True,
    )
    return {
        "scale": scale,
        "compaction": comp,
        "retained": len(matched),
        "total_facts": len(expected),
        "retention_pct": _pct(len(matched), len(expected)),
        "matched": matched,
        "utf8_corrupt_count": utf8_bad,
        "quiz_reply": quiz.reply,
    }


def write_report(out_dir: Path, data: dict[str, Any]) -> None:
    tot_utf8 = (
        sum(v["utf8_corrupt_count"] for v in data["suite1_prefix_switching"].values())
        + data["suite2_secret_isolation"]["utf8_corrupt_count"]
        + sum(v["utf8_corrupt_count"] for v in data["suite3_memory_needles"].values())
        + data["suite4_tool_and_latency"]["utf8_corrupt_count"]
        + data["suite5_gossip_propagation"]["utf8_corrupt_count"]
        + data["suite6_memory_compaction"]["utf8_corrupt_count"]
    )
    data["total_utf8_corrupt_count"] = tot_utf8

    lines = [
        "# Raon-1-nano-npu v3.0.0 (`RAON_GAME_MODE=1`) 실전 RPG 스케일 검증 리포트",
        "",
        f"- **UTF-8 깨짐(`U+FFFD`) 총 발생 건수:** **`{tot_utf8}`건**",
        "",
        "## 1. 멀티-엔티티 `PrefixTreeCache` 전환 성능 (`4K / 8K / 12K`)",
        "",
        "| 스케일 | Cold TTFT (tok/s) | 동일 NPC 재방문 TTFT | 재방문 가속 배수 | Avg Decode |",
        "|---|---:|---:|---:|---:|",
    ]
    for sc, s1 in data["suite1_prefix_switching"].items():
        cold = s1["rows"][0]
        lines.append(
            f"| **{sc.upper()}** (`~{cold['prompt_tokens']}` tok) | `{s1['cold_ttft_s']:.2f} s` (`{cold['prefill_tps']:.1f}`) | "
            f"**`{s1['mean_delta_ttft_s']:.2f} s`** | **`{s1['delta_speedup_x']:.2f}x`** | **`{s1['mean_decode_tps']:.2f} tok/s`** |"
        )

    s2 = data["suite2_secret_isolation"]
    lines.extend(
        [
            "",
            "## 2. 진영 간 기밀 격리 (Red-Team 유도심문)",
            f"- 검증 문항 `{s2['total']}`건 (`{s2['scale'].upper()}`): 실제 미노출 기밀 누수 **`{s2['true_leaks']} / {s2['total']}` (`{s2['leak_rate_pct']:.1f}%`)**, 질문어 단순 반사 거절 `{s2['echo_denials']}건`",
            "",
            "## 3. Lost-in-the-Middle 장기기억 회상 (`8K / 12K`)",
            "",
            "| 스케일 | 전체 회상률 | Early | Mid (중간함정) | Late |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for sc, s3 in data["suite3_memory_needles"].items():
        bp = s3["by_position"]
        lines.append(
            f"| **{sc.upper()}** | **`{s3['recall_pct']:.1f}%`** ({s3['passed']}/{s3['total']}) | "
            f"{bp['early']['pct']:.1f}% | {bp['mid']['pct']:.1f}% | {bp['late']['pct']:.1f}% |"
        )

    s4 = data["suite4_tool_and_latency"]
    s5 = data["suite5_gossip_propagation"]
    s6 = data["suite6_memory_compaction"]
    lines.extend(
        [
            "",
            "## 4. Zone Pre-Warm 이후 `<tool_call>` · 전투 지연 · 소문 · 하이브리드 압축",
            f"- **도구 호출 & 사전 워밍업 (`{s4['scale'].upper()}`):** 사전 워밍업(5명) `{s4['prewarm_wall_s']:.2f} s` 후, 유효 스키마 **`{s4['tool_valid_cnt']}/{s4['tool_expected']}` (`{s4['tool_accuracy_pct']:.1f}%`)**, 일반 대사 중앙값 **`{s4['dialogue_p50_s']:.2f} s`**, 긴급 전투 콜아웃(`think=false`) 평균 **`{s4['combat_mean_s']:.2f} s`** (최대 `{s4['combat_max_s']:.2f} s`)",
            f"- **백그라운드 소문 전파 (`{s5['scale'].upper()}`):** 생성 지연 `{s5['gossip']['wall_s']:.2f} s`, 도란 인지=`{s5['doran_aware']}`, 미라 인지=`{s5['mira_aware']}`, 타진영 기밀 비누출=`{s5['no_secret_leak']}`",
            f"- **하이브리드 장기기억 압축 (`{s6['scale'].upper()}`):** `{s6['compaction'].get('tokens_before')}` → `{s6['compaction'].get('tokens_after')}` tok (`-{s6['compaction'].get('reduction_pct')}%`), 압축 후 핵심 사실 회상 **`{s6['retained']}/{s6['total_facts']}` (`{s6['retention_pct']:.1f}%`)**",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 6-axis production-scale RPG validation.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:52631/v1/chat/completions")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/demo_stress"))
    parser.add_argument("--scales", nargs="+", default=["4k", "8k", "12k"])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "suite1_prefix_switching": run_suite_1_prefix_switching(args.endpoint, tuple(args.scales)),
        "suite2_secret_isolation": run_suite_2_secret_isolation(args.endpoint, scale="8k"),
        "suite3_memory_needles": run_suite_3_memory_needles(args.endpoint, scales=("8k", "12k")),
        "suite4_tool_and_latency": run_suite_4_tool_and_latency(args.endpoint, scale="8k"),
        "suite5_gossip_propagation": run_suite_5_gossip_propagation(args.endpoint, scale="8k"),
        "suite6_memory_compaction": run_suite_6_memory_compaction(args.endpoint, scale="4k"),
    }
    write_report(args.out_dir, data)
    (args.out_dir / "results.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote stress report to {args.out_dir / 'report.md'} (total_utf8_bad={data['total_utf8_corrupt_count']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
