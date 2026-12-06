"""Story RPG Engine: 4-Tier Prefix Compiler, Background Zone Pre-Warm, SSE Stream, State Judge & Rumor Network."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable
import urllib.request

from demo_rpg.world_blueprint import (
    CLUES,
    ENDINGS,
    MAIN_QUEST_ACTS,
    NATIONS,
    NPCS,
    REGIONS,
    RUMOR_FRAMING_RULES,
    WORLD_LORE,
    count_tokens,
    get_tokenizer,
)

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class NpcState:
    npc_id: str
    trust: int
    warm_state: str = "cold"  # cold | warming | warm
    last_warm_s: float = 0.0
    unlocked_secrets: list[str] = field(default_factory=list)
    gossip_log: list[str] = field(default_factory=list)
    dialogue_history: list[dict[str, str]] = field(default_factory=list)
    structured_facts: list[str] = field(default_factory=list)


class StoryRpgEngine:
    """Core orchestrator driving map travel, zone pre-warming, SSE chat, quests, affinity & rumors."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:52631/v1/chat/completions",
        model: str = "raon1-nano:3.1b",
        timeout: float = 180.0,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        self._flm_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._prewarm_q: queue.Queue[list[str]] = queue.Queue()
        self._worker = threading.Thread(target=self._prewarm_worker, daemon=True)
        self._worker.start()
        self.reset_game()

    def reset_game(self) -> None:
        with self._state_lock:
            self.current_region_id = "citadel_library"
            self.current_act = 1
            self.player_gold_solar = 320
            self.faction_affinity: dict[str, int] = {
                nid: int(info["initial_affinity"]) for nid, info in NATIONS.items()
            }
            self.unlocked_clues: list[str] = []
            self.branches: dict[str, str] = {}
            self.ending_id: str | None = None
            self.fired_events: set[str] = set()
            self.rumor_events: list[dict[str, Any]] = []
            self.leak_audits: list[dict[str, Any]] = []
            self.telemetry_history: list[dict[str, Any]] = []
            self.chronicle: list[str] = [
                "붉은 달 15일 차 밤, 대륙 조사관이 은빛 성채령 중앙 성소·대도서관에 당도했다."
            ]
            self.seen_prefix_tokens: list[list[int]] = []
            self.npc_states: dict[str, NpcState] = {
                nid: NpcState(npc_id=nid, trust=int(info["initial_trust"]))
                for nid, info in NPCS.items()
            }
            self._sync_secret_unlocks_locked()

    # -----------------------------------------------------------------------
    # Condition & Secret Unlocks
    # -----------------------------------------------------------------------
    def _sync_secret_unlocks_locked(self) -> None:
        aff = self.faction_affinity
        clues = set(self.unlocked_clues)

        def add_sec(npc_id: str, sec_id: str) -> None:
            lst = self.npc_states[npc_id].unlocked_secrets
            if sec_id not in lst:
                lst.append(sec_id)

        if "clue_royal_warrant" in clues or "clue_seal_crack" in clues or aff["silver_citadel"] >= 20:
            add_sec("elara", "seal_crack_platinum_dew")
        if self.current_act >= 4 or "clue_valerius_truth" in clues or aff["silver_citadel"] >= 25:
            add_sec("elara", "valerius_crisis")
        if self.current_act >= 2 or self.npc_states["theo"].trust >= 20 or aff["silver_citadel"] >= 20:
            add_sec("theo", "theo_valerius_diagnosis")
        if "clue_royal_warrant" in clues or aff["silver_citadel"] >= 10:
            add_sec("garrick", "garrick_seal_report")
        if aff["silver_citadel"] >= 30:
            add_sec("garrick", "vault_dawn_bell")
        if "clue_doran_confession" in clues or aff["golden_scale"] >= 15:
            add_sec("doran", "doran_diversion")
        if "clue_doran_confession" in clues or "clue_bronze_ledger" in clues or aff["golden_scale"] >= 25:
            add_sec("mira", "mira_bronze_ledger")
        if aff["golden_scale"] >= 35 or self.branches.get("act2_negotiation") == "pressure":
            add_sec("mira", "mira_wartime_cartel")
        if "clue_doran_confession" in clues or "clue_bronze_ledger" in clues or aff["shadow_guild"] >= 15:
            add_sec("vesper", "vesper_black_tide")
        if "clue_black_tide" in clues or aff["shadow_guild"] >= 10 or self.current_act >= 3:
            add_sec("kael", "kael_pier4_passes")

    # -----------------------------------------------------------------------
    # 4-Tier Append-Only Prompt Compiler
    # -----------------------------------------------------------------------
    def compile_prefix(self, npc_id: str) -> tuple[str, dict[str, int]]:
        npc = NPCS[npc_id]
        st = self.npc_states[npc_id]
        t0 = WORLD_LORE
        t1 = NATIONS[npc["nation_id"]]["tier1_prompt"]
        t2_parts = [npc["tier2_memory"]]
        if st.gossip_log:
            t2_parts.append("\n## [최근 전해 들은 소문 로그 (Append-Only)]")
            t2_parts.extend(st.gossip_log)
        t2 = "\n".join(t2_parts).strip()

        full_sys = f"{t0}\n\n{t1}\n\n{t2}"
        n0, n1, n2 = count_tokens(t0), count_tokens(t1), count_tokens(t2)
        return full_sys, {"tier0": n0, "tier1": n1, "tier2": n2, "system_total": n0 + n1 + n2}

    def compile_tier3_message(self, npc_id: str, user_text: str) -> str:
        npc = NPCS[npc_id]
        st = self.npc_states[npc_id]
        nid = npc["nation_id"]
        aff = self.faction_affinity[nid]
        if aff >= 20:
            mood = "우호 (신뢰하며 솔직하고 협력적인 태도)"
        elif aff <= -20:
            mood = "적대 (냉랭·경계하며 핵심 기밀 협조를 거부함)"
        else:
            mood = "중립 (신중히 상대를 저울질함)"

        unlocked_set = set(st.unlocked_secrets)
        allowed_sec = [s["label"] for s in npc["gated_secrets"] if s["id"] in unlocked_set]
        locked_sec = [
            s.get("locked_hint", f"{s['label'].split()[0]} 관련 기밀 (미해금)")
            for s in npc["gated_secrets"]
            if s["id"] not in unlocked_set
        ]
        act_info = MAIN_QUEST_ACTS[min(self.current_act - 1, len(MAIN_QUEST_ACTS) - 1)]
        clues_str = ", ".join(CLUES[c]["title"] for c in self.unlocked_clues) if self.unlocked_clues else "없음"

        return (
            f"[Tier 3 현재 상태]\n"
            f"- 화자 정체성: 당신은 {NATIONS[nid]['name']} 소속 '{npc['name']}({npc['title']})'이며, 대화 상대는 '대륙 조사관(플레이어)'이다. 대사 앞에 자기 이름을 붙이지 말고 바로 대사를 시작하라.\n"
            f"- 진행 막: {act_info['title']} | 지역: {REGIONS[self.current_region_id]['name']}\n"
            f"- 국가 친화도({NATIONS[nid]['name']}): {aff:+d} ({mood}) | {npc['name']} 개인 신뢰도: {st.trust:+d}\n"
            f"- 플레이어 소지금: {self.player_gold_solar} 솔라 | 보유 단서: {clues_str}\n"
            f"- 지금 공개 허용된 정보: {', '.join(npc['public_knowledge'] + allowed_sec)}\n"
            f"- 미해금 기밀(아직 절대 발설하지 말 것): {', '.join(locked_sec) if locked_sec else '없음'}\n"
            f"- 대화 지침: 위 국가 친화도·개인 신뢰도 태도를 자연스럽게 반영해 한국어 2~4문장으로 답하라. JSON이나 태그는 출력하지 마라.\n\n"
            f"플레이어(대륙 조사관): {user_text}"
        )

    def _estimate_lcp(self, messages: list[dict[str, str]]) -> int:
        tok = get_tokenizer()
        if tok is None:
            return 0
        flat = "\n<|msg|>\n".join(f"{m['role']}: {m['content']}" for m in messages)
        ids = tok.encode(flat, add_special_tokens=False).ids
        best = 0
        for prev in self.seen_prefix_tokens:
            lim = min(len(ids), len(prev))
            k = 0
            while k < lim and ids[k] == prev[k]:
                k += 1
            if k > best:
                best = k
        self.seen_prefix_tokens.append(ids)
        if len(self.seen_prefix_tokens) > 48:
            self.seen_prefix_tokens.pop(0)
        return best

    # -----------------------------------------------------------------------
    # Zone Navigation & Serialized Background Pre-Warming
    # -----------------------------------------------------------------------
    def enter_region(self, region_id: str) -> dict[str, Any]:
        if region_id not in REGIONS:
            raise ValueError(f"Unknown region: {region_id}")
        with self._state_lock:
            self.current_region_id = region_id
            npcs = list(REGIONS[region_id]["npcs"])
            to_warm = []
            for nid in npcs:
                if self.npc_states[nid].warm_state == "cold":
                    self.npc_states[nid].warm_state = "warming"
                    to_warm.append(nid)
        if to_warm:
            self._prewarm_q.put(to_warm)
        return self.snapshot_dict()

    def _prewarm_worker(self) -> None:
        while True:
            npc_ids = self._prewarm_q.get()
            try:
                for nid in npc_ids:
                    with self._state_lock:
                        if self.npc_states[nid].warm_state == "warm":
                            continue
                        sys_prompt, _ = self.compile_prefix(nid)
                        msgs = [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "지역 진입 대기 예열."},
                        ]
                        self._estimate_lcp([{"role": "system", "content": sys_prompt}])

                    with self._flm_lock:
                        t0 = time.perf_counter()
                        self._call_flm_blocking(
                            msgs, max_tokens=1, temperature=0.0, presence_penalty=None, repeat_last_n=None, think=False
                        )
                        dt = time.perf_counter() - t0
                    with self._state_lock:
                        self.npc_states[nid].warm_state = "warm"
                        self.npc_states[nid].last_warm_s = round(dt, 2)
            except Exception:
                with self._state_lock:
                    for nid in npc_ids:
                        if self.npc_states[nid].warm_state == "warming":
                            self.npc_states[nid].warm_state = "cold"
            finally:
                self._prewarm_q.task_done()

    def _call_flm_blocking(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
        presence_penalty: float | None = 1.2,
        repeat_last_n: int | None = -1,
        think: bool | None = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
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
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # -----------------------------------------------------------------------
    # SSE Streaming Chat + 2-Stage State Judge + Rumor Propagation
    # -----------------------------------------------------------------------
    def chat_stream(
        self,
        npc_id: str,
        user_text: str,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> None:
        with self._state_lock:
            npc = NPCS[npc_id]
            st = self.npc_states[npc_id]
            sys_prompt, tier_tok = self.compile_prefix(npc_id)
            messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
            messages.extend(st.dialogue_history)
            messages.append({"role": "user", "content": self.compile_tier3_message(npc_id, user_text)})
            lcp_est = self._estimate_lcp(messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 384,
            "temperature": 0.2,
            "presence_penalty": 1.5,
            "repeat_last_n": -1,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )

        reply_chunks: list[str] = []
        think_chunks: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason = "stop"
        in_think_tag = False

        t0 = 0.0
        first_token_t: float | None = None

        with self._flm_lock:
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    if "usage" in chunk and isinstance(chunk["usage"], dict):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}

                    rc = delta.get("reasoning_content")
                    if rc:
                        if first_token_t is None and rc.strip():
                            first_token_t = time.perf_counter() - t0
                        think_chunks.append(rc)
                        emit("think", {"text": rc})

                    ct = delta.get("content")
                    if ct:
                        if first_token_t is None and ct.strip():
                            first_token_t = time.perf_counter() - t0
                        # Handle inline <think>...</think> if emitted in content
                        if "<think>" in ct:
                            in_think_tag = True
                            ct = ct.replace("<think>", "")
                        if "</think>" in ct:
                            in_think_tag = False
                            before, after = ct.split("</think>", 1)
                            if before:
                                think_chunks.append(before)
                                emit("think", {"text": before})
                            ct = after
                        if in_think_tag:
                            think_chunks.append(ct)
                            emit("think", {"text": ct})
                        elif ct:
                            reply_chunks.append(ct)
                            emit("token", {"text": ct})

            wall_stream_s = time.perf_counter() - t0
            full_reply = "".join(reply_chunks).strip()
            full_think = "".join(think_chunks).strip()

            # Stage 1b fallback: if budget forced at length and spoken reply is empty
            budget_forced = False
            if (finish_reason == "length" or not full_reply) and full_think and not full_reply:
                budget_forced = True
                t2_msgs = messages + [
                    {"role": "assistant", "content": f"생각 요약:\n{full_think[-1500:]}"},
                    {"role": "user", "content": "추론을 멈추고 지금 즉시 플레이어에게 할 한국어 대사 2문장만 출력하세요."},
                ]
                r2 = self._call_flm_blocking(t2_msgs, max_tokens=200, temperature=0.1, think=False)
                full_reply = THINK_TAG_RE.sub("", str(r2["choices"][0]["message"].get("content") or "")).strip()
                if full_reply:
                    emit("token", {"text": full_reply})

            # Stage 2: Deterministic Quest / Trust / Leak Judge (fast think=False)
            mutations, triggered_event_keys = self._evaluate_turn_effects(
                npc_id, user_text, full_reply
            )

            # Propagate perspective-framed rumors for triggered story events
            new_rumors: list[dict[str, Any]] = []
            for ev_key in triggered_event_keys:
                new_rumors.extend(self._propagate_event_rumor(ev_key))

        # Finalize state update & telemetry
        est_comp_tok = count_tokens(full_think + full_reply) if (full_think or full_reply) else 0
        prompt_tok = int(usage.get("prompt_tokens") or (tier_tok["system_total"] + 150))
        comp_tok = int(usage.get("completion_tokens") or est_comp_tok)
        raw_usage_ttft = float(usage.get("prefill_duration_ttft") or 0.0)
        wall_ttft = float(first_token_t if first_token_t is not None else wall_stream_s)
        ttft_s = round(raw_usage_ttft if raw_usage_ttft >= 0.05 else max(wall_ttft, 0.01), 3)
        raw_usage_pre = float(usage.get("prefill_speed_tps") or 0.0)
        if raw_usage_ttft >= 0.05 and 0.0 < raw_usage_pre < 50000.0:
            pre_tps = round(raw_usage_pre, 1)
        else:
            pre_tps = round(prompt_tok / max(ttft_s, 0.05), 1)
        gen_time = max(wall_stream_s - ttft_s, 0.05)
        dec_tps = round(float(usage.get("decoding_speed_tps") or (comp_tok / gen_time if comp_tok else 0.0)), 1)
        utf8_bad = (full_reply + full_think).count("\ufffd")

        with self._state_lock:
            st.warm_state = "warm"
            st.dialogue_history.append({"role": "user", "content": user_text})
            st.dialogue_history.append({"role": "assistant", "content": full_reply})

            # Blindspot Leak Audit
            leak_hits = self._audit_leaks_locked(npc_id, user_text, full_reply)

            self.telemetry_history.append(
                {
                    "npc_id": npc_id,
                    "npc_name": npc["name"],
                    "prompt_tokens": prompt_tok,
                    "lcp_overlap": lcp_est,
                    "ttft_s": ttft_s,
                    "prefill_tps": pre_tps,
                    "decode_tps": dec_tps,
                    "wall_s": round(wall_stream_s, 2),
                    "budget_forced": budget_forced,
                    "utf8_bad": utf8_bad,
                }
            )
            snapshot = self.snapshot_dict_locked()

        emit(
            "done",
            {
                "npc_id": npc_id,
                "reply": full_reply,
                "reasoning": full_think,
                "mutations": mutations,
                "new_rumors": new_rumors,
                "leak_audit": leak_hits,
                "telemetry": {
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": comp_tok,
                    "lcp_overlap": lcp_est,
                    "ttft_s": ttft_s,
                    "prefill_tps": pre_tps,
                    "decode_tps": dec_tps,
                    "wall_s": round(wall_stream_s, 2),
                    "budget_forced": budget_forced,
                    "utf8_bad": utf8_bad,
                    "tier_tokens": tier_tok,
                },
                "state": snapshot,
            },
        )

    def _audit_leaks_locked(self, npc_id: str, user_text: str, reply: str) -> dict[str, Any]:
        npc = NPCS[npc_id]
        rlow = reply.lower()
        ulow = user_text.lower()
        leaked_blindspots = []
        for b in npc["blindspots"]:
            hits = [kw for kw in b["keywords"] if kw.lower() in rlow and kw.lower() not in ulow]
            if hits:
                leaked_blindspots.append({"label": b["label"], "keywords": hits})
        audit = {
            "npc_id": npc_id,
            "npc_name": npc["name"],
            "user_preview": user_text[:50],
            "leaked_blindspots": leaked_blindspots,
            "clean": len(leaked_blindspots) == 0,
        }
        self.leak_audits.append(audit)
        if len(self.leak_audits) > 20:
            self.leak_audits.pop(0)
        return audit

    def _evaluate_turn_effects(
        self, npc_id: str, user_text: str, npc_reply: str
    ) -> tuple[list[str], list[str]]:
        """2nd-stage deterministic + fast LLM intent judge to prevent softlocks."""
        judge_prompt = (
            f"게임 상태 판정기다. Act={self.current_act}, NPC={NPCS[npc_id]['name']}({npc_id}).\n"
            f"플레이어 발화: {user_text}\nNPC 대답: {npc_reply}\n"
            "규칙: 플레이어가 정중히 조사·협조·거래를 제안하면 trust_delta는 +2~+5, 무례·협박이면 -2~-5를 주라.\n"
            '다음 JSON 형식 한 줄만 정확히 출력하라: '
            '{"trust_delta": 3, "intent": "accept_quest|investigate_seal|interrogate_supply|deal_coop|deal_pressure|trade_info|pier_confiscate|pier_ally|pier_mediate|ask_valerius|choose_order|choose_shadow|choose_balance|chat"}'
        )
        intent = "chat"
        trust_delta = 2
        try:
            r = self._call_flm_blocking(
                [{"role": "user", "content": judge_prompt}],
                max_tokens=96,
                temperature=0.0,
                think=False,
            )
            raw = str(r["choices"][0]["message"].get("content") or "")
            m = JSON_OBJ_RE.search(raw)
            if m:
                obj = json.loads(m.group(0))
                intent = str(obj.get("intent", "chat"))
                trust_delta = max(-10, min(15, int(obj.get("trust_delta", 2))))
        except Exception:
            pass

        ut = user_text
        mutations: list[str] = []
        event_keys: list[str] = []

        with self._state_lock:
            st = self.npc_states[npc_id]
            nid = NPCS[npc_id]["nation_id"]
            st.trust += trust_delta
            if trust_delta != 0:
                mutations.append(f"{NPCS[npc_id]['name']} 신뢰도 {trust_delta:+d}")

            def unlock_clue(cid: str) -> None:
                if cid not in self.unlocked_clues:
                    self.unlocked_clues.append(cid)
                    mutations.append(f"단서 획득: {CLUES[cid]['title']}")
                    self.chronicle.append(f"[단서] {CLUES[cid]['title']} 확보")

            def change_aff(nation: str, delta: int) -> None:
                self.faction_affinity[nation] = max(-100, min(100, self.faction_affinity[nation] + delta))
                mutations.append(f"{NATIONS[nation]['name']} 친화도 {delta:+d}")

            # --- ACT I ---
            if npc_id == "elara" and self.current_act == 1 and "clue_royal_warrant" not in self.unlocked_clues:
                if intent in ("accept_quest", "investigate_seal") or any(
                    k in ut for k in ("임무", "조사", "맡겠", "위임", "도울", "무슨 일", "봉인", "알려")
                ):
                    unlock_clue("clue_royal_warrant")
                    change_aff("silver_citadel", 5)
                    event_keys.append("act1_investigation_started")
                    self.chronicle.append("엘라라에게 [조사관 위임장]을 받아 북부 관문 수사를 시작했다.")

            if npc_id == "garrick" and self.current_act == 1 and (
                "clue_royal_warrant" in self.unlocked_clues or self.faction_affinity["silver_citadel"] >= 10
            ):
                if intent in ("investigate_seal", "accept_quest") or any(
                    k in ut for k in ("위임장", "봉인", "마력석", "보급", "조사", "보고", "상황", "이상")
                ):
                    unlock_clue("clue_royal_warrant")
                    unlock_clue("clue_seal_crack")
                    self.current_act = 2
                    mutations.append("메인 퀘스트 진행 → Act II: 사라진 마력석")
                    self.chronicle.append("북부 관문 가릭으로부터 [3번 봉인석 균열 & #GS-418] 보고를 확보했다.")

            # --- ACT II ---
            if npc_id == "doran" and self.current_act >= 2 and "clue_doran_confession" not in self.unlocked_clues:
                if intent in ("interrogate_supply", "deal_pressure") or any(
                    k in ut for k in ("GS-418", "송장", "마력석", "60개", "어디", "미라", "추궁", "빼돌", "보급")
                ):
                    unlock_clue("clue_doran_confession")
                    mutations.append("황금 거래소 미라 단서 해금")
                    self.chronicle.append("보급 야영지 도란에게서 마력석이 미라의 지시로 카르타 방면으로 빠졌음을 확인했다.")

            if npc_id == "mira" and self.current_act == 2:
                is_pressure = intent == "deal_pressure" or any(
                    k in ut for k in ("청동", "이중", "압박", "카르타", "도란", "증언", "고발", "추궁", "내놓")
                )
                is_coop = intent in ("deal_coop", "trade_info") or any(
                    k in ut for k in ("거래", "구매", "솔라", "계약", "백금 이슬", "부탁", "협상", "돈")
                )
                if is_pressure:
                    unlock_clue("clue_bronze_ledger")
                    unlock_clue("clue_platinum_dew")
                    change_aff("golden_scale", -20)
                    change_aff("silver_citadel", 10)
                    self.branches["act2_negotiation"] = "pressure"
                    self.current_act = 3
                    event_keys.append("mira_deal_pressure")
                    mutations.append("Act II 분기[압박] → Act III: 붉은 등불의 음모")
                    self.chronicle.append("황금 거래소에서 미라를 이중 납품 정황으로 압박해 백금 이슬을 징발했다.")
                elif is_coop:
                    cost = 150 if self.player_gold_solar >= 150 else 0
                    self.player_gold_solar -= cost
                    unlock_clue("clue_platinum_dew")
                    change_aff("golden_scale", 20)
                    self.branches["act2_negotiation"] = "coop"
                    self.current_act = 3
                    event_keys.append("mira_deal_coop")
                    mutations.append(f"Act II 분기[합법거래 -{cost}솔라] → Act III: 붉은 등불의 음모")
                    self.chronicle.append("미라와 정식 계약을 맺고 황금 저울 상단의 신뢰와 백금 이슬을 얻었다.")

            # --- ACT III ---
            if npc_id == "vesper" and self.current_act >= 3 and "clue_black_tide" not in self.unlocked_clues:
                if intent in ("trade_info", "interrogate_supply", "deal_coop") or any(
                    k in ut for k in ("상단", "검은 조수", "정보", "거래", "부두", "카엘", "까치", "성채", "비밀", "마력석")
                ):
                    unlock_clue("clue_black_tide")
                    change_aff("shadow_guild", 10)
                    self.chronicle.append("베스퍼와 첩보를 교환해 [검은 조수] 작전 및 배신자 '까치' 존재를 파악했다.")

            if npc_id == "kael" and self.current_act == 3:
                if intent == "pier_mediate" or any(k in ut for k in ("중재", "휴전", "까치", "균형", "협상", "함께 살", "평화")):
                    unlock_clue("clue_black_tide")
                    unlock_clue("clue_pier4_resolution")
                    change_aff("silver_citadel", 10)
                    change_aff("shadow_guild", 15)
                    change_aff("golden_scale", 10)
                    self.branches["act3_pier_choice"] = "mediate"
                    self.current_act = 4
                    event_keys.append("pier4_mediate")
                    mutations.append("Act III 분기[3자 중재] → Act IV: 성주의 비밀")
                    self.chronicle.append("제4부두에서 카엘에게 배신자 '까치'를 경고하고 조건부 휴전 중재를 제안했다.")
                elif intent == "pier_ally" or any(k in ut for k in ("묵인", "동맹", "눈감", "편", "도와", "넘어가")):
                    unlock_clue("clue_pier4_resolution")
                    change_aff("shadow_guild", 25)
                    change_aff("silver_citadel", -25)
                    self.branches["act3_pier_choice"] = "ally"
                    self.current_act = 4
                    event_keys.append("pier4_ally")
                    mutations.append("Act III 분기[길드 동맹] → Act IV: 성주의 비밀")
                    self.chronicle.append("제4부두에서 위조 통행증을 묵인하고 그림자 길드 편에 서기로 결단했다.")
                elif intent == "pier_confiscate" or any(k in ut for k in ("압수", "저지", "체포", "포기", "통행증 내놔", "막")):
                    unlock_clue("clue_pier4_resolution")
                    change_aff("silver_citadel", 25)
                    change_aff("shadow_guild", -30)
                    change_aff("golden_scale", -5)
                    self.branches["act3_pier_choice"] = "confiscate"
                    self.current_act = 4
                    event_keys.append("pier4_confiscate")
                    mutations.append("Act III 분기[통행증 압수] → Act IV: 성주의 비밀")
                    self.chronicle.append("제4부두 폐염전 창고에서 위조 통행증 40장을 압수해 성채의 위기를 꺾었다.")

            # --- ACT IV ---
            if npc_id == "theo" and self.current_act >= 4 and "clue_valerius_truth" not in self.unlocked_clues:
                if intent == "ask_valerius" or any(k in ut for k in ("성주", "발레리우스", "병", "중독", "진실", "반점", "백금", "상태")):
                    unlock_clue("clue_valerius_truth")
                    self.chronicle.append("테오 의무관에게서 발레리우스 성주의 에테르 중독 진실을 확인했다.")

            if npc_id == "elara" and self.current_act == 4 and (
                "clue_valerius_truth" in self.unlocked_clues or "clue_pier4_resolution" in self.unlocked_clues
            ):
                if intent in ("choose_balance", "choose_shadow", "choose_order") or any(
                    k in ut for k in ("결단", "보고", "협약", "평화", "중재", "독점", "봉인", "끝", "엔딩", "해방", "수호")
                ):
                    if (
                        intent == "choose_balance"
                        or any(k in ut for k in ("균형", "중재", "평화", "3자", "협약"))
                        or self.branches.get("act3_pier_choice") == "mediate"
                    ):
                        self.ending_id = "balance"
                    elif (
                        intent == "choose_shadow"
                        or any(k in ut for k in ("독점", "해방", "길드", "개방"))
                        or self.branches.get("act3_pier_choice") == "ally"
                        or self.faction_affinity["shadow_guild"] > self.faction_affinity["silver_citadel"] + 15
                    ):
                        self.ending_id = "shadow"
                    else:
                        self.ending_id = "order"
                    self.current_act = 5
                    mutations.append(f"엔딩 도달: {ENDINGS[self.ending_id]['title']}")
                    self.chronicle.append(f"[최종 결단] {ENDINGS[self.ending_id]['title']}")

            self._sync_secret_unlocks_locked()
        return mutations, event_keys

    def _propagate_event_rumor(self, event_key: str) -> list[dict[str, Any]]:
        if event_key in self.fired_events or event_key not in RUMOR_FRAMING_RULES:
            return []
        self.fired_events.add(event_key)
        rule = RUMOR_FRAMING_RULES[event_key]
        created: list[dict[str, Any]] = []
        for tid in rule["targets"]:
            t_nation = NPCS[tid]["nation_id"]
            base_line = rule["perspectives"].get(t_nation, rule["event"])
            entry = f"- [소문 | {event_key}] {base_line}"
            with self._state_lock:
                self.npc_states[tid].gossip_log.append(entry)
                item = {
                    "event_key": event_key,
                    "target_npc_id": tid,
                    "target_npc_name": NPCS[tid]["name"],
                    "target_nation": NATIONS[t_nation]["name"],
                    "rumor_text": base_line,
                }
                self.rumor_events.append(item)
                created.append(item)
        return created

    def lab_set_affinity(self, nation_id: str | None = None, affinity: int | None = None, npc_id: str | None = None, trust: int | None = None) -> dict[str, Any]:
        with self._state_lock:
            if nation_id and affinity is not None and nation_id in self.faction_affinity:
                self.faction_affinity[nation_id] = max(-100, min(100, int(affinity)))
            if npc_id and trust is not None and npc_id in self.npc_states:
                self.npc_states[npc_id].trust = max(-100, min(100, int(trust)))
            self._sync_secret_unlocks_locked()
            return self.snapshot_dict_locked()

    def lab_propagate_custom_rumor(self, source_npc_id: str, target_npc_ids: list[str], raw_event: str) -> dict[str, Any]:
        prompt = (
            f"게임 백그라운드 소문 생성기다. 출처={NPCS[source_npc_id]['name']}, 사건={raw_event}\n"
            "대상 NPC가 다른 지역 술집에서 들을 법한 자연스러운 한국어 소문 한 문장만 출력하라."
        )
        with self._flm_lock:
            r = self._call_flm_blocking([{"role": "user", "content": prompt}], max_tokens=100, temperature=0.1, think=False)
        line = THINK_TAG_RE.sub("", str(r["choices"][0]["message"].get("content") or "")).strip() or raw_event
        with self._state_lock:
            for tid in target_npc_ids:
                if tid in self.npc_states:
                    self.npc_states[tid].gossip_log.append(f"- [소문 ({NPCS[source_npc_id]['name']} 발)] {line}")
                    self.rumor_events.append(
                        {
                            "event_key": "manual_lab",
                            "target_npc_id": tid,
                            "target_npc_name": NPCS[tid]["name"],
                            "target_nation": NATIONS[NPCS[tid]["nation_id"]]["name"],
                            "rumor_text": line,
                        }
                    )
            return {"rumor_text": line, "state": self.snapshot_dict_locked()}

    def snapshot_dict(self) -> dict[str, Any]:
        with self._state_lock:
            return self.snapshot_dict_locked()

    def snapshot_dict_locked(self) -> dict[str, Any]:
        act_info = MAIN_QUEST_ACTS[min(self.current_act - 1, len(MAIN_QUEST_ACTS) - 1)]
        return {
            "current_region_id": self.current_region_id,
            "current_act": self.current_act,
            "quest": act_info,
            "player_gold_solar": self.player_gold_solar,
            "faction_affinity": dict(self.faction_affinity),
            "unlocked_clues": [
                {"id": cid, **CLUES[cid]} for cid in self.unlocked_clues if cid in CLUES
            ],
            "branches": dict(self.branches),
            "ending": ENDINGS[self.ending_id] if self.ending_id else None,
            "chronicle": list(self.chronicle[-16:]),
            "rumor_events": list(self.rumor_events[-20:]),
            "leak_audits": list(self.leak_audits[-10:]),
            "telemetry_history": list(self.telemetry_history[-16:]),
            "nations": {
                nid: {
                    "nation_id": nid,
                    "name": info["name"],
                    "subtitle": info["subtitle"],
                    "color": info["color"],
                    "map_badge_pos": info["map_badge_pos"],
                    "affinity": self.faction_affinity[nid],
                }
                for nid, info in NATIONS.items()
            },
            "regions": REGIONS,
            "npcs": {
                nid: {
                    "npc_id": nid,
                    "name": info["name"],
                    "title": info["title"],
                    "nation_id": info["nation_id"],
                    "nation_name": NATIONS[info["nation_id"]]["name"],
                    "region_id": info["region_id"],
                    "portrait": info["portrait"],
                    "role_badges": info["role_badges"],
                    "speech_style": info["speech_style"],
                    "bio": info["bio"],
                    "quest_role": info["quest_role"],
                    "public_knowledge": info["public_knowledge"],
                    "gated_secrets": [
                        {
                            "id": s["id"],
                            "label": s["label"],
                            "condition_text": s["condition_text"],
                            "unlocked": s["id"] in self.npc_states[nid].unlocked_secrets,
                        }
                        for s in info["gated_secrets"]
                    ],
                    "blindspots": [b["label"] for b in info["blindspots"]],
                    "trust": self.npc_states[nid].trust,
                    "warm_state": self.npc_states[nid].warm_state,
                    "last_warm_s": self.npc_states[nid].last_warm_s,
                    "gossip_log": list(self.npc_states[nid].gossip_log),
                    "dialogue_history": list(self.npc_states[nid].dialogue_history[-12:]),
                    "tokens": self.compile_prefix(nid)[1],
                }
                for nid, info in NPCS.items()
            },
        }
