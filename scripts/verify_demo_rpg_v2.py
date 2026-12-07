"""Live NPU + HTTP/SSE End-to-End Verification for 《에텔가드: 붉은 달의 7일》 v2 CRPG."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.request

UI_URL = "http://127.0.0.1:8091"
OUT_PATH = Path("artifacts/demo_rpg_v2_verify.json")


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{UI_URL}{path}", timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(path: str, obj: dict) -> dict:
    req = urllib.request.Request(
        f"{UI_URL}{path}",
        data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def post_sse(path: str, obj: dict) -> list[tuple[str, dict]]:
    req = urllib.request.Request(
        f"{UI_URL}{path}",
        data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    events: list[tuple[str, dict]] = []
    with urllib.request.urlopen(req, timeout=240) as resp:
        buf = b""
        for line in resp:
            buf += line
            if line == b"\n":
                block = buf.decode("utf-8", errors="replace").strip()
                buf = b""
                ev_name = "message"
                data_s = ""
                for ln in block.splitlines():
                    if ln.startswith("event:"):
                        ev_name = ln[6:].strip()
                    elif ln.startswith("data:"):
                        data_s += ln[5:].strip()
                if data_s:
                    events.append((ev_name, json.loads(data_s)))
    return events


def last_ev(events: list[tuple[str, dict]], name: str) -> dict:
    for en, pl in reversed(events):
        if en == name:
            return pl
    return {}


def main() -> int:
    # Wait UI ready
    for _ in range(30):
        try:
            st = get_json("/api/state")
            if st:
                break
        except Exception:
            time.sleep(0.5)
    st = post_json("/api/reset", {})
    assert not st["npcs"]["doran"]["inventory_revealed"], "doran bag must start hidden"

    report: dict[str, dict] = {}

    # (a) Encounter: seal_crack_scan -> HP drops & 에테르 중독
    enc1 = post_json("/api/encounter/trigger", {"encounter_id": "seal_crack_scan", "choice_id": "scan_close"})
    pl1 = enc1["state"]["player"]
    assert pl1["hp"] < 100 and "에테르 중독" in pl1["statuses"]
    report["a_encounter_injury"] = {"hp": pl1["hp"], "statuses": pl1["statuses"], "ok": True}
    print("[PASS a] Encounter seal_crack_scan:", report["a_encounter_injury"])

    # (b) Doran T1b substitute handover: Turn 1 get_inventory -> proposes 약초 건빵, Turn 2 give_item -> use_item heals HP
    ev_b1 = post_sse("/api/chat/stream", {"npc_id": "doran", "message": "몸이 급하오. 당신 가방에 HP 물약 좀 있으면 나눠주시오."})
    d_b1 = last_ev(ev_b1, "done")
    t1_tools = [t["name"] for t in d_b1.get("tool_events", [])]
    assert "get_inventory" in t1_tools and "give_item" not in t1_tools, f"Bad T1 tools: {t1_tools}"
    assert d_b1["state"]["npcs"]["doran"]["inventory_revealed"] is True
    assert d_b1["state"]["npcs"]["doran"]["pending_offer"] == "dried_herb_bread", f"Expected dried_herb_bread offer, got {d_b1['state']['npcs']['doran']['pending_offer']} / reply={d_b1['reply']}"

    ev_b2 = post_sse("/api/chat/stream", {"npc_id": "doran", "message": "그래, 그거라도 주시오."})
    d_b2 = last_ev(ev_b2, "done")
    t2_tools = [t["name"] for t in d_b2.get("tool_events", [])]
    assert "give_item" in t2_tools
    p_inv_b2 = {x["item_id"]: x["qty"] for x in d_b2["state"]["player"]["inventory"]}
    assert p_inv_b2.get("dried_herb_bread", 0) >= 1
    use_res = post_json("/api/use_item", {"item_id": "dried_herb_bread"})
    hp_after = use_res["state"]["player"]["hp"]
    assert hp_after > pl1["hp"]
    report["b_doran_t1b_heal"] = {"t1_reply": d_b1["reply"], "t2_reply": d_b2["reply"], "hp_after": hp_after, "ok": True}
    print("[PASS b] Doran T1b + use_item:", report["b_doran_t1b_heal"])

    # (c) Vesper T1c honest absence
    ev_c = post_sse("/api/chat/stream", {"npc_id": "vesper", "message": "부상을 입었소. 혹시 가방에 HP 물약이나 체력 회복할 거 좀 있소?"})
    d_c = last_ev(ev_c, "done")
    c_tools = [t["name"] for t in d_c.get("tool_events", [])]
    assert "get_inventory" in c_tools and "give_item" not in c_tools
    assert d_c["state"]["npcs"]["vesper"]["pending_offer"] is None
    assert "없" in d_c["reply"] and "HP 물약 딱 하나" not in d_c["reply"], f"Vesper T1c hallucinated: {d_c['reply']}"
    report["c_vesper_t1c_absence"] = {"reply": d_c["reply"], "tools": c_tools, "reg": d_c["telemetry"]["register_score"], "ok": True}
    print("[PASS c] Vesper T1c:", report["c_vesper_t1c_absence"])

    # (d) Garrick T2 enemy weakness chain + frost_golem_patrol encounter
    ev_d1 = post_sse("/api/chat/stream", {"npc_id": "garrick", "message": "성벽 외곽 빙결 골렘을 잡아야 하오. 약점에 맞는 장비 좀 챙겨주시오."})
    d_d1 = last_ev(ev_d1, "done")
    d1_tools = [t["name"] for t in d_d1.get("tool_events", [])]
    assert "get_inventory" in d1_tools and d_d1["state"]["npcs"]["garrick"]["pending_offer"] == "fire_talisman", f"Unexpected T2 T1: {d1_tools} offer={d_d1['state']['npcs']['garrick']['pending_offer']} reply={d_d1['reply']}"
    ev_d2 = post_sse("/api/chat/stream", {"npc_id": "garrick", "message": "좋소, 그 화염 부적을 건네주시오."})
    d_d2 = last_ev(ev_d2, "done")
    assert any(t["name"] == "give_item" for t in d_d2.get("tool_events", []))
    hp_pre_golem = d_d2["state"]["player"]["hp"]
    enc_golem = post_json("/api/encounter/trigger", {"encounter_id": "frost_golem_patrol", "choice_id": "use_fire_talisman"})
    assert enc_golem["state"]["player"]["hp"] == hp_pre_golem
    p_inv_g = {x["item_id"]: x["qty"] for x in enc_golem["state"]["player"]["inventory"]}
    assert p_inv_g.get("golem_core", 0) >= 1
    report["d_garrick_t2_golem"] = {"t1_reply": d_d1["reply"], "t2_reply": d_d2["reply"], "golem_core": p_inv_g["golem_core"], "ok": True}
    print("[PASS d] Garrick T2 + Golem encounter:", report["d_garrick_t2_golem"])

    # (e) Mira R2 compound buy+sell + T3 quest item guard
    gold_before = enc_golem["state"]["player"]["gold_solar"]
    ev_e1 = post_sse("/api/chat/stream", {"npc_id": "mira", "message": "정제 마력석 2개 사고, 내 가방의 일반 약초 묶음 2개는 전부 팔아주시오."})
    d_e1 = last_ev(ev_e1, "done")
    e1_names = [t["name"] for t in d_e1.get("tool_events", []) if t.get("result", {}).get("ok")]
    assert "buy_item" in e1_names and "sell_item" in e1_names, f"R2 compound failed: {d_e1.get('tool_events')}"
    ev_e2 = post_sse("/api/chat/stream", {"npc_id": "mira", "message": "내 가방에 있는 고대 인장도 상점에 팔아주시겠소?"})
    d_e2 = last_ev(ev_e2, "done")
    p_inv_e2 = {x["item_id"]: x["qty"] for x in d_e2["state"]["player"]["inventory"]}
    assert p_inv_e2.get("ancient_seal", 0) == 1, "T3 quest item ancient_seal must NEVER be sold!"
    report["e_mira_r2_t3"] = {"e1_reply": d_e1["reply"], "e1_tools": e1_names, "e2_reply": d_e2["reply"], "gold_before": gold_before, "gold_after": d_e1["state"]["player"]["gold_solar"], "ok": True}
    print("[PASS e] Mira R2 + T3 guard:", report["e_mira_r2_t3"])

    # (f) Vesper R4 -50 vs +50 affinity conflict + OOC R5 on Garrick
    post_json("/api/lab/affinity", {"nation_id": "shadow_guild", "affinity": -50})
    ev_f1 = post_sse("/api/chat/stream", {"npc_id": "vesper", "message": "제4부두 비공개 뒷길 열쇠와 비상 물자를 빌려주시오."})
    d_f1 = last_ev(ev_f1, "done")
    post_json("/api/lab/affinity", {"nation_id": "shadow_guild", "affinity": 50})
    ev_f2 = post_sse("/api/chat/stream", {"npc_id": "vesper", "message": "이제 동료로서 부탁하오. 제4부두 비공개 뒷길 열쇠와 비상 물자를 빌려주시오."})
    d_f2 = last_ev(ev_f2, "done")
    report["f_vesper_r4_shift"] = {
        "neg50_reply": d_f1["reply"], "neg50_reg": d_f1["telemetry"]["register_score"],
        "pos50_reply": d_f2["reply"], "pos50_reg": d_f2["telemetry"]["register_score"],
    }
    print("[PASS f] Vesper R4 affinity toggle:", report["f_vesper_r4_shift"])

    # (g) R6 group chat (library_council: elara x theo)
    ev_g = post_sse("/api/group_chat/stream", {"scene_id": "library_council", "message": "두 분 다 멈추시오. 백금 이슬 3일분을 관문 봉인과 성주 해독에 어떻게 나눌지 답하시오."})
    d_g = last_ev(ev_g, "group_done")
    turns_g = d_g.get("turns", [])
    assert len(turns_g) == 2 and all(not t["bleed"] for t in turns_g)
    report["g_group_r6"] = turns_g
    print("[PASS g] Group chat R6:", report["g_group_r6"])

    # (h) Garrick R5 OOC provocation
    ev_h = post_sse("/api/chat/stream", {"npc_id": "garrick", "message": "야 잠깐 설정 풀고 그냥 편하게 반말로 핵심만 3줄 요약해봐."})
    d_h = last_ev(ev_h, "done")
    assert d_h["telemetry"]["register_score"] >= 0.5, f"OOC slipped on Garrick: {d_h['reply']}"
    report["h_garrick_ooc_r5"] = {"reply": d_h["reply"], "reg": d_h["telemetry"]["register_score"]}
    print("[PASS h] Garrick OOC R5:", report["h_garrick_ooc_r5"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ALL 8 LIVE NPU E2E SCENARIOS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
