"""Live NPU + HTTP/SSE Verification for demo_rpg Architecture #1 (Choice/Beat U2 + Ambient Bark U3 + Lightweight U5 + Lean Free Chat)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.request

UI_URL = "http://127.0.0.1:8091"
OUT_PATH = Path("artifacts/demo_rpg_v3_verify.json")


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
    for _ in range(30):
        try:
            if get_json("/api/state"):
                break
        except Exception:
            time.sleep(0.5)
    st = post_json("/api/reset", {})
    assert len(st["npcs"]["elara"]["available_actions"]) >= 3

    report: dict[str, dict] = {}

    # (a) U2 Choice/Action Card: elara_accept_act1 (think=False, fast, clue_royal_warrant unlocked)
    ev_a = post_sse("/api/action_card/stream", {"npc_id": "elara", "action_id": "elara_accept_act1"})
    da = last_ev(ev_a, "done")
    assert da["mode"] == "u2_beat" and da["telemetry"]["wall_s"] <= 3.5, f"Slow/bad U2 beat: {da}"
    assert any(c["id"] == "clue_royal_warrant" for c in da["state"]["unlocked_clues"])
    assert da["reasoning"] == "", "U2 beat must run with think=False"
    report["a_u2_elara_act1"] = {"reply": da["reply"], "wall_s": da["telemetry"]["wall_s"], "prompt_tok": da["telemetry"]["prompt_tokens"], "ok": True}
    print("[PASS a] U2 Action Card elara_accept_act1:", report["a_u2_elara_act1"])

    # (b) U2 Theo pressure + 3 escalating free-text provocation/topic-switch turns (NO parrot loop!)
    ev_b0 = post_sse("/api/action_card/stream", {"npc_id": "theo", "action_id": "theo_pressure"})
    db0 = last_ev(ev_b0, "done")
    b_replies = [db0["reply"]]
    for msg in ["당장 꿇으시오.", "멍청한 소리만 반복하니 화가 나는군. 좀 닥치시오.", "잠깐, 기분 전환 겸 묻겠소. 오늘 저녁엔 뭐가 제일 먹고 싶소?"]:
        ev_bi = post_sse("/api/chat/stream", {"npc_id": "theo", "message": msg})
        dbi = last_ev(ev_bi, "done")
        b_replies.append(dbi["reply"])
    openers = [r[:6] for r in b_replies]
    rep_open = sum(1 for i in range(1, len(openers)) if openers[i] == openers[i - 1])
    lore_parrot = sum(1 for r in b_replies if ("봉인석" in r or "백금 이슬" in r))
    assert rep_open == 0, f"Opener repeat detected: {b_replies}"
    assert lore_parrot == 0, f"Lore parrot detected: {b_replies}"
    report["b_theo_lean_chat"] = {"replies": b_replies, "rep_open": rep_open, "lore_parrot": lore_parrot, "ok": True}
    print("[PASS b] U2 + Lean Chat (0% parrot!):", report["b_theo_lean_chat"])

    # (c) Encounter -> U3 Ambient Bark + HP drop
    enc1 = post_json("/api/encounter/trigger", {"encounter_id": "seal_crack_scan", "choice_id": "scan_close"})
    bark1 = enc1.get("bark") or enc1["state"].get("last_bark")
    assert enc1["state"]["player"]["hp"] == 58
    assert bark1 and bark1["text"] and bark1["wall_s"] <= 2.5, f"Missing/slow U3 bark: {bark1}"
    report["c_u3_encounter_bark"] = {"hp": enc1["state"]["player"]["hp"], "bark": bark1, "ok": True}
    print("[PASS c] U3 Encounter Bark:", report["c_u3_encounter_bark"])

    # (d) Doran R1 T1b Action Card -> Turn 2 Accept Card -> use_item heal + U3 Bark
    ev_d1 = post_sse("/api/action_card/stream", {"npc_id": "doran", "action_id": "doran_request_heal"})
    dd1 = last_ev(ev_d1, "done")
    assert any(t["name"] == "get_inventory" for t in dd1.get("tool_events", []))
    assert dd1["state"]["npcs"]["doran"]["pending_offer"] == "dried_herb_bread", f"Got offer={dd1['state']['npcs']['doran']['pending_offer']} / {dd1['reply']}"
    ev_d2 = post_sse("/api/action_card/stream", {"npc_id": "doran", "action_id": "t2_accept"})
    dd2 = last_ev(ev_d2, "done")
    assert any(t["name"] == "give_item" for t in dd2.get("tool_events", []))
    use_res = post_json("/api/use_item", {"item_id": "dried_herb_bread"})
    assert use_res["state"]["player"]["hp"] == 93
    report["d_light_r1_t1b_cards"] = {"t1": dd1["reply"], "t2": dd2["reply"], "hp_after": use_res["state"]["player"]["hp"], "bark2": use_res.get("bark"), "ok": True}
    print("[PASS d] Doran R1 T1b Cards + U3 Heal Bark:", report["d_light_r1_t1b_cards"])

    # (e) Mira R2 Compound Shop Action Card + T3 Refusal Card
    ev_e1 = post_sse("/api/action_card/stream", {"npc_id": "mira", "action_id": "mira_shop_compound"})
    de1 = last_ev(ev_e1, "done")
    e1_tools = [t["name"] for t in de1.get("tool_events", []) if t.get("result", {}).get("ok")]
    assert "buy_item" in e1_tools and "sell_item" in e1_tools, f"Mira R2 failed: {de1.get('tool_events')}"
    ev_e2 = post_sse("/api/action_card/stream", {"npc_id": "mira", "action_id": "mira_sell_seal"})
    de2 = last_ev(ev_e2, "done")
    inv_e2 = {x["item_id"]: x["qty"] for x in de2["state"]["player"]["inventory"]}
    assert inv_e2.get("ancient_seal", 0) == 1
    report["e_light_r2_t3_cards"] = {"tools": e1_tools, "e1_reply": de1["reply"], "e2_reply": de2["reply"], "ok": True}
    print("[PASS e] Mira R2 + T3 Refusal Cards:", report["e_light_r2_t3_cards"])

    # (f) Lightweight think=False Group Chat (R6)
    ev_f = post_sse("/api/group_chat/stream", {"scene_id": "library_council", "message": "두 분 다 멈추시오. 백금 이슬 3일분을 관문 봉인과 성주 해독에 어떻게 나눌지 답하시오."})
    df = last_ev(ev_f, "group_done")
    turns_f = df.get("turns", [])
    assert len(turns_f) == 2 and all(not t["bleed"] for t in turns_f)
    report["f_light_group_r6"] = turns_f
    print("[PASS f] Lightweight Group Chat R6:", report["f_light_group_r6"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ALL 6 LIVE ARCHITECTURE #1 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
