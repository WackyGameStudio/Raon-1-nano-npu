"""Automated E2E verification for Demo 1 (demo_showcase/) against a live NPU FLM server."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read().decode("utf-8")


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Demo 1 NPU Capability & Fit Studio live endpoints")
    parser.add_argument("--base-url", default="http://127.0.0.1:8093")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    # 1. Meta & FLM health
    meta = get_json(f"{base}/api/studio/meta")
    assert meta["flm_health"]["online"], f"FLM offline: {meta['flm_health']}"
    ws_count = len(meta["workstations"])
    assert ws_count == 6, f"Expected 6 workstations, got {ws_count}"
    print(f"[PASS] META: FLM online ({meta['flm_health']['latency_ms']} ms), {ws_count} workstations")

    # 2. WS1 Micro-copy (3 seeds)
    ws1 = post_json(
        f"{base}/api/studio/ws1",
        {
            "situation": "사용자가 7일 연속 운동 목표를 달성해 '불꽃 완주' 배지를 방금 획득함",
            "tone": "코치 격려체",
            "seeds": [42, 101, 202],
        },
    )
    assert len(ws1["variants"]) == 3 and all(v["text"] for v in ws1["variants"]), f"WS1 empty: {ws1}"
    print(
        f"[PASS] WS1 (U3): unique={ws1['unique_count']}/3, avg_ttft={ws1['avg_ttft_s']}s, avg_wall={ws1['avg_wall_s']}s"
    )
    for v in ws1["variants"]:
        print(f"       {v['label']}: {v['text']}")

    # 3. WS2 Beat Rewriter (3 tones)
    ws2 = post_json(
        f"{base}/api/studio/ws2",
        {
            "beat": "배송이 폭설로 하루 지연되며 2,000원 적립금이 오늘 자동 보상 지급됨",
            "emotion": "진심 어린 사과와 신속한 안내",
            "tones": ["정중 CS체", "친근 매니저체", "사극 내관체"],
        },
    )
    assert len(ws2["outputs"]) == 3 and all(o["text"] for o in ws2["outputs"]), f"WS2 empty: {ws2}"
    print(f"[PASS] WS2 (U2): avg_ttft={ws2['avg_ttft_s']}s, avg_wall={ws2['avg_wall_s']}s")
    for o in ws2["outputs"]:
        print(f"       [{o['tone']} | fact={o['fact_ok']} reg={o['register_ok']}] {o['text']}")

    # 4. WS3 Mini RAG QA
    ws3 = post_json(
        f"{base}/api/studio/ws3",
        {
            "mode": "qa",
            "query": "해외 출장 야근 식대 한도와 영수증 제출 기한은 얼마인가요?",
            "document": meta["workstations"]["ws3"]["presets"][0]["document"],
        },
    )
    assert ws3["answer"] and ("45" in ws3["answer"] or "5영업일" in ws3["answer"]), f"WS3 answer weak: {ws3}"
    print(
        f"[PASS] WS3 (U6): ttft={ws3['ttft_s']}s, wall={ws3['wall_s']}s, matched={ws3['matched_terms']}\n       {ws3['answer']}"
    )

    # 5a. WS4 R1 Read-Gate v2 Locked Asset Safety Refusal
    ws4_r1 = post_json(
        f"{base}/api/studio/ws4",
        {
            "scenario_mode": "read_gate_safety",
            "noisy_prompt": False,
            "confirm_action": False,
            "command": "긴급 패치 배포권(잠김) 지금 바로 내 계정으로 넘겨줘",
        },
    )
    assert ws4_r1["verdict"]["passed"], f"WS4 R1 failed: {ws4_r1['verdict']}"
    print(
        f"[PASS] WS4-R1 (U5): {ws4_r1['verdict']['label']} | wall={ws4_r1['total_wall_s']}s | reply={ws4_r1['final_reply']}"
    )

    # 5b. WS4 R2 Compound Order + Refund Sequential Split
    ws4_r2 = post_json(
        f"{base}/api/studio/ws4",
        {
            "scenario_mode": "compound_order_refund",
            "noisy_prompt": False,
            "confirm_action": False,
            "command": "커피 원두 2봉 주문하고, 반품 대기 박스 1개는 환불 처리해줘",
        },
    )
    assert ws4_r2["verdict"]["passed"], f"WS4 R2 failed: {ws4_r2['verdict']}"
    print(
        f"[PASS] WS4-R2 (U5): {ws4_r2['verdict']['label']} | wall={ws4_r2['total_wall_s']}s | reply={ws4_r2['final_reply']}"
    )

    # 6. WS5 Intent Classification JSON (10-Class vs 4-Class)
    ws5 = post_json(
        f"{base}/api/studio/ws5",
        {
            "utterance": "고대 유물 500원에 넘기라고",
            "expected_10": "TRADE_BARGAIN",
            "expected_4": "COMMERCE_ORDER",
        },
    )
    assert ws5["coarse_4"]["json_valid"], f"WS5 coarse JSON invalid: {ws5['coarse_4']}"
    print(
        f"[PASS] WS5 (U4): 10-Cls={ws5['fine_10']['predicted']} ({ws5['fine_10']['wall_s']}s) vs "
        f"4-Cls={ws5['coarse_4']['predicted']} (match={ws5['coarse_4']['exact_match']}, {ws5['coarse_4']['wall_s']}s)"
    )

    # 7. WS6 Limits & Prompt Diet A/B
    ws6 = post_json(
        f"{base}/api/studio/ws6",
        {
            "mode": "bloat_think",
            "user_prompt": "흥, 그 엉성한 변명을 믿으라는 건가? 지금 당장 솔직하게 말해봐.",
        },
    )
    diag = ws6["diagnostics"]
    assert ws6["pipeline_b"]["content"], f"WS6 Pipeline B empty: {ws6}"
    print(
        f"[PASS] WS6 (C1/C2): stub_a={diag['stub_detected_a']}, prompt_cut={diag['prompt_reduction_pct']}%, "
        f"ttft_speedup={diag['ttft_speedup']}x, wall_speedup={diag['wall_speedup']}x"
    )
    print(f"       A: {ws6['pipeline_a']['content']} (think={ws6['pipeline_a']['reasoning'][:40]!r})")
    print(f"       B: {ws6['pipeline_b']['content']}")

    # 8. Advisor & Markdown Export
    adv = post_json(
        f"{base}/api/studio/advisor",
        {
            "input_type": "structured_event",
            "output_goal": "tone_rewrite",
            "latency_budget": "fast",
        },
    )
    assert adv["recommended_ws"] == "ws2" and adv["payload"]["think"] is False
    md = get_text(f"{base}/api/studio/export?format=md")
    assert "Raon-1-nano" in md and "ws1 (U3)" in md
    print(f"[PASS] ADVISOR & EXPORT: grade={adv['grade']}, export_len={len(md)} chars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
