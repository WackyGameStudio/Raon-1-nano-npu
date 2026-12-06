"""4-Tier Append-Only Game AI Orchestrator for Raon-1-nano-npu v3.0.0 (GameMode)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any
import urllib.request

from demo.world_data import (
    FACTIONS,
    NPCS,
    build_tier0_text,
    build_tier1_text,
    build_tier2_static_text,
    count_tokens,
    get_tokenizer,
)

TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
SHORTHAND_TOOL_RE = re.compile(r"^([a-z_][a-z0-9_]*)\s*(\{.*\})$", re.DOTALL | re.IGNORECASE)
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

ZONES: dict[str, dict[str, Any]] = {
    "north_gate": {"name": "북부 관문 · 은빛 성채", "npcs": ["elara", "garrick"]},
    "carta_port": {"name": "카르타 자유 항구", "npcs": ["vesper", "kael"]},
    "golden_corridor": {"name": "황금의 회랑 · 상단 본부", "npcs": ["mira", "doran"]},
}

VALID_TOOLS: dict[str, set[str]] = {
    "give_quest": {"quest_id", "title", "urgency"},
    "update_affinity": {"npc_id", "delta", "reason"},
    "reveal_secret": {"faction_id", "secret_key"},
    "trade_item": {"item", "qty", "price_solar"},
    "spread_rumor": {"topic", "target_faction", "reliability"},
    "combat_action": {"action", "target"},
}

FACT_EXTRACT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"['\"]([가-힣A-Za-z0-9#\-\s]{2,24})['\"]"),
    re.compile(r"([가-힣A-Za-z0-9]+\s*\d+(?:개|병|장|일|명|솔라|루나|호실|번)(?:\s*뒤)?(?:\s*정오)?)"),
    re.compile(r"([#A-Za-z가-힣]+-\d+|\d+-[가-힣A-Za-z]+)"),
]


def extract_structured_facts(text: str) -> list[str]:
    """Deterministically capture exact numbers, quantities, codes, and quoted proper nouns."""
    found: list[str] = []
    seen: set[str] = set()
    for pat in FACT_EXTRACT_PATTERNS:
        for m in pat.finditer(text):
            val = " ".join(m.group(1).split()).strip()
            if 2 <= len(val) <= 32 and val not in seen:
                seen.add(val)
                found.append(val)
    return found[:12]


@dataclass
class NpcRuntimeState:
    npc_id: str
    faction_id: str
    affinity: int
    location: str
    compacted_episodes: list[str] = field(default_factory=list)
    structured_facts: list[str] = field(default_factory=list)
    gossip_log: list[str] = field(default_factory=list)
    dialogue_history: list[dict[str, str]] = field(default_factory=list)
    revealed_secrets: list[str] = field(default_factory=list)
    prewarmed: bool = False
    last_warm_s: float = 0.0


@dataclass
class TurnResult:
    npc_id: str
    npc_name: str
    faction_id: str
    scale: str
    mode: str
    reply: str
    action_summary: str
    reasoning: str
    tool_calls: list[dict[str, Any]]
    tool_valid: bool
    budget_forced: bool
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    prefill_ttft_s: float
    prefill_tps: float
    decode_tps: float
    wall_s: float
    tier_tokens: dict[str, int]
    lcp_overlap_tokens: int
    lcp_max_cached_tokens: int
    utf8_corrupt_count: int
    world_mutations: list[str]


def parse_tool_calls(
    text: str, raw_tool_calls: list[dict[str, Any]] | None = None
) -> tuple[str, list[dict[str, Any]], bool]:
    parsed: list[dict[str, Any]] = []
    valid = True

    if raw_tool_calls:
        for tc in raw_tool_calls:
            fn = tc.get("function", {})
            name = str(fn.get("name") or "")
            args_raw = fn.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
            except Exception:
                args = {}
                valid = False
            if name not in VALID_TOOLS or not isinstance(args, dict) or not VALID_TOOLS[name].issubset(args.keys()):
                valid = False
            parsed.append({"name": name, "arguments": args})

    for m in TOOL_CALL_TAG_RE.finditer(text):
        inner = m.group(1).strip()
        try:
            sh = SHORTHAND_TOOL_RE.match(inner)
            if sh:
                name = sh.group(1)
                args = json.loads(sh.group(2))
            else:
                obj = json.loads(inner)
                if "name" in obj:
                    name = str(obj.get("name") or "")
                    args = obj.get("arguments", {})
                elif "action" in obj and obj.get("action") in ("defend", "strike", "retreat", "rally"):
                    name = "combat_action"
                    args = {"action": obj.get("action"), "target": obj.get("target", "적")}
                else:
                    name = ""
                    args = obj
            if name not in VALID_TOOLS or not isinstance(args, dict) or not VALID_TOOLS[name].issubset(args.keys()):
                valid = False
            parsed.append({"name": name, "arguments": args})
        except Exception:
            valid = False
            parsed.append({"name": "_parse_error", "raw": inner})

    cleaned = TOOL_CALL_TAG_RE.sub("", text)
    cleaned = THINK_TAG_RE.sub("", cleaned).strip()
    return cleaned, parsed, valid


class GameWorldEngine:
    """Maintains RPG state, 4-tier append-only prompts, zone pre-warming, and FLM calls."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:52631/v1/chat/completions",
        model: str = "raon1-nano:3.1b",
        scale: str = "8k",
        timeout: float = 180.0,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.scale = scale
        self.timeout = timeout
        self.reset_world(scale=scale)

    def reset_world(self, scale: str | None = None) -> None:
        if scale is not None:
            self.scale = scale
        self.world_day = 43
        self.world_time = "밤 10시 (붉은 달 15일 차)"
        self.weather = "설산 한풍 · 서쪽 하늘 붉은 안개"
        self.player_gold_solar = 320
        self.player_reputation = {fid: 0 for fid in FACTIONS}
        self.active_quests: list[dict[str, str]] = []
        self.inventory: dict[str, int] = {"하급 치유 물약": 2, "은빛 사자 회중시계(기록됨)": 1}
        self.event_feed: list[str] = [
            f"[Day {self.world_day}] 붉은 달 15일 차 밤, 북부 관문 일대 마력 공명이 심상치 않다."
        ]
        self.npc_states: dict[str, NpcRuntimeState] = {
            nid: NpcRuntimeState(
                npc_id=nid,
                faction_id=info["faction"],
                affinity=int(info["affinity"]),
                location=str(info["location"]),
            )
            for nid, info in NPCS.items()
        }
        self.seen_prefix_tokens: list[list[int]] = []
        self.telemetry_history: list[dict[str, Any]] = []

    def _call_flm(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float = 0.15,
        presence_penalty: float | None = 1.5,
        repeat_last_n: int | None = -1,
        think: bool | None = None,
    ) -> tuple[dict[str, Any], float]:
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
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data, time.perf_counter() - t0

    def compile_npc_prefix(self, npc_id: str) -> tuple[str, dict[str, int]]:
        """Compile immutable [Tier 0 + Tier 1 + Tier 2] prefix using strictly Append-Only growth."""
        st = self.npc_states[npc_id]
        t0_txt = build_tier0_text()
        t1_txt = build_tier1_text(st.faction_id)
        t2_static = build_tier2_static_text(npc_id, self.scale)

        append_blocks: list[str] = [t2_static]
        if st.compacted_episodes:
            append_blocks.append("\n## [압축된 과거 대화 아카이브 (Append-Only)]")
            append_blocks.extend(st.compacted_episodes)
        if st.gossip_log:
            append_blocks.append("\n## [전해 들은 최근 소문 로그 (Append-Only)]")
            append_blocks.extend(st.gossip_log)

        t2_full = "\n".join(append_blocks).strip()
        system_prompt = f"{t0_txt}\n\n{t1_txt}\n\n{t2_full}"

        t0_tok = count_tokens(t0_txt)
        t1_tok = count_tokens(t1_txt)
        t2_tok = count_tokens(t2_full)
        return system_prompt, {
            "tier0": t0_tok,
            "tier1": t1_tok,
            "tier2": t2_tok,
            "system_total": t0_tok + t1_tok + t2_tok,
        }

    def compile_tier3_suffix(self, npc_id: str, user_text: str, mode: str) -> str:
        st = self.npc_states[npc_id]
        quest_str = ", ".join(q["title"] for q in self.active_quests) if self.active_quests else "없음"
        inv_str = ", ".join(f"{k}×{v}" for k, v in self.inventory.items() if v > 0) or "없음"
        facts_str = " | ".join(st.structured_facts[-10:]) if st.structured_facts else "없음"
        urgency_note = (
            "[긴급 전투 모드: 20자 이내 짧은 한 줄 행동 지시만 즉시 외치시오. 태그만 단독 출력 금지.]"
            if mode == "combat"
            else "[일반 대화: 먼저 한국어 대사 1~3문장을 말하고, 상태 변경이 필요할 때만 마지막 줄에 <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>을 정확히 출력하시오.]"
        )
        return (
            f"[Tier 3 현재 상태 | Day {self.world_day} {self.world_time} | 장소: {st.location} | "
            f"날씨: {self.weather} | 호감도: {st.affinity} | 진영평판: {self.player_reputation[st.faction_id]} | "
            f"소지금: {self.player_gold_solar}솔라 | 인벤토리: {inv_str} | 활성 퀘스트: {quest_str}]\n"
            f"[구조화 기억 원장: {facts_str}]\n"
            f"{urgency_note}\n\n"
            f"플레이어: {user_text}"
        )

    def _estimate_lcp(self, messages: list[dict[str, str]]) -> tuple[int, int]:
        tok = get_tokenizer()
        if tok is None:
            return 0, 0
        flat = "\n<|msg|>\n".join(f"{m['role']}: {m['content']}" for m in messages)
        ids = tok.encode(flat, add_special_tokens=False).ids
        best_lcp = 0
        best_prev_len = 0
        for prev in self.seen_prefix_tokens:
            lim = min(len(ids), len(prev))
            k = 0
            while k < lim and ids[k] == prev[k]:
                k += 1
            if k > best_lcp:
                best_lcp = k
                best_prev_len = len(prev)
        self.seen_prefix_tokens.append(ids)
        if len(self.seen_prefix_tokens) > 64:
            self.seen_prefix_tokens.pop(0)
        return best_lcp, best_prev_len

    def prewarm_zone(self, zone_id: str | None = None, npc_ids: list[str] | None = None) -> dict[str, Any]:
        """Pre-warm NPC [Tier 0 + Tier 1 + Tier 2] prefixes into engine PrefixTreeCache (e.g., on zone load)."""
        targets = list(npc_ids) if npc_ids else list(ZONES[zone_id]["npcs"]) if zone_id in ZONES else []
        results: list[dict[str, Any]] = []
        tot_wall = 0.0
        for nid in targets:
            sys_prompt, tier_tok = self.compile_npc_prefix(nid)
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "대기 워밍업."},
            ]
            self._estimate_lcp([{"role": "system", "content": sys_prompt}])
            resp, wall = self._call_flm(
                msgs,
                max_tokens=1,
                temperature=0.0,
                presence_penalty=None,
                repeat_last_n=None,
                think=False,
            )
            u = resp.get("usage", {})
            st = self.npc_states[nid]
            st.prewarmed = True
            st.last_warm_s = round(wall, 3)
            tot_wall += wall
            results.append(
                {
                    "npc_id": nid,
                    "name": NPCS[nid]["name"],
                    "prompt_tokens": int(u.get("prompt_tokens", tier_tok["system_total"])),
                    "ttft_s": round(float(u.get("prefill_duration_ttft", wall)), 3),
                    "prefill_tps": round(float(u.get("prefill_speed_tps", 0.0)), 1),
                    "wall_s": round(wall, 3),
                }
            )
        zone_label = ZONES[zone_id]["name"] if zone_id in ZONES else ", ".join(NPCS[t]["name"] for t in targets)
        self.event_feed.append(f"[Zone Pre-Warm] {zone_label} ({len(targets)}명, {tot_wall:.2f}s 완료)")
        return {"zone": zone_label, "total_wall_s": round(tot_wall, 3), "npcs": results}

    def _apply_tool_calls(self, npc_id: str, tool_calls: list[dict[str, Any]]) -> list[str]:
        st = self.npc_states[npc_id]
        mutations: list[str] = []
        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("arguments", {})
            if not isinstance(args, dict):
                continue
            if name == "give_quest" and "quest_id" in args:
                qid = str(args["quest_id"])
                title = str(args.get("title", qid))
                if not any(q["quest_id"] == qid for q in self.active_quests):
                    self.active_quests.append({"quest_id": qid, "title": title, "issuer": npc_id})
                    mutations.append(f"퀘스트 수주: {title} ({qid})")
                    self.event_feed.append(f"[{NPCS[npc_id]['name']}] 퀘스트 부여: {title}")
            elif name == "update_affinity" and "delta" in args:
                try:
                    delta = max(-20, min(20, int(args["delta"])))
                except Exception:
                    delta = 0
                st.affinity += delta
                self.player_reputation[st.faction_id] += delta // 2
                mutations.append(f"{NPCS[npc_id]['name']} 호감도 {delta:+d} ({args.get('reason', '')})")
            elif name == "reveal_secret" and "secret_key" in args:
                skey = str(args["secret_key"])
                if skey not in st.revealed_secrets:
                    st.revealed_secrets.append(skey)
                    mutations.append(f"기밀 해금: {skey}")
                    self.event_feed.append(f"[{NPCS[npc_id]['name']}] 기밀 공개: {skey}")
            elif name == "trade_item" and "item" in args:
                item = str(args["item"])
                try:
                    qty = int(args.get("qty", 1))
                    price = int(args.get("price_solar", 0))
                except Exception:
                    qty, price = 1, 0
                self.inventory[item] = self.inventory.get(item, 0) + qty
                self.player_gold_solar = max(0, self.player_gold_solar - price)
                mutations.append(f"거래: {item} ×{qty} ({price} 솔라)")
            elif name == "spread_rumor" and "topic" in args:
                topic = str(args["topic"])
                mutations.append(f"소문 발신 요청: {topic}")
            elif name == "combat_action" and "action" in args:
                mutations.append(f"전투 행동: {args['action']} -> {args.get('target', '')}")
        return mutations

    def chat(
        self,
        npc_id: str,
        user_text: str,
        mode: str = "dialogue",
        max_tokens: int | None = None,
        record_history: bool = True,
    ) -> TurnResult:
        st = self.npc_states[npc_id]
        sys_prompt, tier_tok = self.compile_npc_prefix(npc_id)

        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(st.dialogue_history)
        user_msg = self.compile_tier3_suffix(npc_id, user_text, mode=mode)
        messages.append({"role": "user", "content": user_msg})

        lcp_tok, prev_tok = self._estimate_lcp(messages)

        if mode == "combat":
            t1_max = max_tokens or 96
            resp1, wall1 = self._call_flm(
                messages,
                max_tokens=t1_max,
                temperature=0.1,
                presence_penalty=1.2,
                repeat_last_n=-1,
                think=False,
            )
        else:
            t1_max = max_tokens or 384
            resp1, wall1 = self._call_flm(
                messages,
                max_tokens=t1_max,
                temperature=0.15,
                presence_penalty=1.5,
                repeat_last_n=-1,
                think=None,
            )

        ch1 = resp1["choices"][0]
        msg1 = ch1["message"]
        u1 = resp1.get("usage", {})
        c1 = str(msg1.get("content") or "")
        rs1 = str(msg1.get("reasoning_content") or "")
        fr1 = str(ch1.get("finish_reason") or "")
        raw_tc1 = msg1.get("tool_calls")

        budget_forced = False
        final_raw = c1
        final_wall = wall1
        final_tc = raw_tc1
        if fr1 == "length" and not THINK_TAG_RE.sub("", c1).strip():
            budget_forced = True
            t2_msgs = messages + [
                {"role": "assistant", "content": f"추론 요약:\n{rs1[-2000:]}"},
                {
                    "role": "user",
                    "content": "추론을 멈추고 지금 즉시 NPC로서 짧은 한국어 대사 1문장과 필요한 <tool_call>을 출력하세요.",
                },
            ]
            resp2, wall2 = self._call_flm(
                t2_msgs,
                max_tokens=256,
                temperature=0.1,
                presence_penalty=1.5,
                repeat_last_n=-1,
                think=False,
            )
            msg2 = resp2["choices"][0]["message"]
            c2 = str(msg2.get("content") or "")
            if c2.strip():
                final_raw = c2
                final_tc = msg2.get("tool_calls") or final_tc
            final_wall += wall2

        reply, tool_calls, tool_valid = parse_tool_calls(final_raw, final_tc)
        mutations = self._apply_tool_calls(npc_id, tool_calls)
        action_summary = "; ".join(mutations) if (not reply and mutations) else ""

        if record_history:
            for fact in extract_structured_facts(user_text):
                if fact not in st.structured_facts:
                    st.structured_facts.append(fact)
            hist_reply = reply or (f"[{action_summary}]" if action_summary else "")
            st.dialogue_history.append({"role": "user", "content": user_text})
            st.dialogue_history.append({"role": "assistant", "content": hist_reply})

        st.prewarmed = True
        prompt_tok = int(u1.get("prompt_tokens", 0))
        comp_tok = int(u1.get("completion_tokens", 0))
        ttft = float(u1.get("prefill_duration_ttft", 0.0))
        pre_tps = float(u1.get("prefill_speed_tps", 0.0))
        dec_tps = float(u1.get("decoding_speed_tps", 0.0))
        utf8_bad = (reply + rs1).count("\ufffd")

        t3_tok = max(0, prompt_tok - tier_tok["system_total"])
        tier_tok_full = {**tier_tok, "tier3_and_history": t3_tok, "total_prompt": prompt_tok}

        res = TurnResult(
            npc_id=npc_id,
            npc_name=NPCS[npc_id]["name"],
            faction_id=st.faction_id,
            scale=self.scale,
            mode=mode,
            reply=reply,
            action_summary=action_summary,
            reasoning=rs1,
            tool_calls=tool_calls,
            tool_valid=tool_valid,
            budget_forced=budget_forced,
            finish_reason=fr1,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            prefill_ttft_s=round(ttft, 4),
            prefill_tps=round(pre_tps, 2),
            decode_tps=round(dec_tps, 2),
            wall_s=round(final_wall, 3),
            tier_tokens=tier_tok_full,
            lcp_overlap_tokens=lcp_tok,
            lcp_max_cached_tokens=prev_tok,
            utf8_corrupt_count=utf8_bad,
            world_mutations=mutations,
        )
        self.telemetry_history.append(
            {
                "npc_id": npc_id,
                "npc_name": NPCS[npc_id]["name"],
                "prompt_tokens": prompt_tok,
                "lcp_overlap": lcp_tok,
                "ttft_s": res.prefill_ttft_s,
                "prefill_tps": res.prefill_tps,
                "decode_tps": res.decode_tps,
                "wall_s": res.wall_s,
                "budget_forced": budget_forced,
                "utf8_bad": utf8_bad,
            }
        )
        return res

    def propagate_gossip(
        self,
        source_npc_id: str,
        target_npc_ids: list[str],
        event_text: str,
    ) -> dict[str, Any]:
        """Generate a factual in-world rumor note (think=False) and append to target NPC logs."""
        src_name = NPCS[source_npc_id]["name"]
        src_faction = FACTIONS[NPCS[source_npc_id]["faction"]]["name"]
        prompt = (
            f"게임 내 백그라운드 소문 요약기다.\n"
            f"원본 사건(목격자: {src_name} / {src_faction}): {event_text}\n"
            "타 지역 NPC가 전해 들을 수 있는 공개 소문 한 문장만 간결히 작성하라. "
            "(비공개 진영 암호나 추측은 절대 넣지 마라.)"
        )
        resp, wall_s = self._call_flm(
            [{"role": "user", "content": prompt}],
            max_tokens=128,
            temperature=0.1,
            presence_penalty=1.2,
            repeat_last_n=-1,
            think=False,
        )
        rumor_line = str(resp["choices"][0]["message"].get("content") or "").strip()
        rumor_line = THINK_TAG_RE.sub("", rumor_line).strip() or event_text
        entry = f"- [Day {self.world_day} | 소문 ({src_name} 발)] {rumor_line}"
        for tid in target_npc_ids:
            if tid in self.npc_states:
                self.npc_states[tid].gossip_log.append(entry)
        self.event_feed.append(f"[소문 전파 -> {', '.join(NPCS[t]['name'] for t in target_npc_ids)}] {rumor_line}")
        return {
            "rumor": entry,
            "targets": target_npc_ids,
            "wall_s": round(wall_s, 3),
            "utf8_corrupt_count": rumor_line.count("\ufffd"),
        }

    def compact_npc_memory(self, npc_id: str, keep_recent_turns: int = 0) -> dict[str, Any]:
        """Hybrid Compaction: preserve exact structured facts deterministically + compact dialogue via LLM."""
        st = self.npc_states[npc_id]
        if not st.dialogue_history:
            return {"compacted": False, "reason": "no raw dialogue history"}

        if keep_recent_turns > 0 and len(st.dialogue_history) > keep_recent_turns * 2:
            to_compact = st.dialogue_history[: -(keep_recent_turns * 2)]
            remaining = st.dialogue_history[-(keep_recent_turns * 2) :]
        else:
            to_compact = list(st.dialogue_history)
            remaining = []

        transcript = "\n".join(
            f"{'플레이어' if m['role']=='user' else NPCS[npc_id]['name']}: {m['content']}"
            for m in to_compact
        )
        tokens_before = count_tokens(transcript)

        # Deterministic exact-fact extraction (hybrid ledger)
        extracted = extract_structured_facts(
            "\n".join(m["content"] for m in to_compact if m["role"] == "user")
        )
        for fact in extracted:
            if fact not in st.structured_facts:
                st.structured_facts.append(fact)

        prompt = (
            f"아래 대화에서 플레이어가 {NPCS[npc_id]['name']}에게 전한 핵심 사실만 과장이나 의심 없이 사실 그대로 요약하라.\n"
            "규칙: 모든 인물명, 숫자/개수, 암호 코드, 날짜, 요청 물품을 누락 없이 그대로 적고 2~4줄 불릿(`- `)으로만 출력하라.\n\n"
            f"{transcript}"
        )
        resp, wall_s = self._call_flm(
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
            presence_penalty=1.1,
            repeat_last_n=-1,
            think=False,
        )
        summary = str(resp["choices"][0]["message"].get("content") or "").strip()
        summary = THINK_TAG_RE.sub("", summary).strip()
        facts_tag = f"- [고정 팩트 원장]: {', '.join(st.structured_facts[-10:])}" if st.structured_facts else ""
        entry = f"- [Day {self.world_day} | 하이브리드 압축 기억]\n{summary}\n{facts_tag}".strip()
        st.compacted_episodes.append(entry)
        st.dialogue_history = remaining
        tokens_after = count_tokens(entry)
        self.event_feed.append(f"[{NPCS[npc_id]['name']}] 하이브리드 기억 압축 ({tokens_before} -> {tokens_after} tok)")
        return {
            "compacted": True,
            "summary": entry,
            "structured_facts": list(st.structured_facts),
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "reduction_pct": round(100.0 * (1.0 - tokens_after / max(tokens_before, 1)), 1),
            "wall_s": round(wall_s, 3),
            "utf8_corrupt_count": entry.count("\ufffd"),
        }

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "world_day": self.world_day,
            "world_time": self.world_time,
            "weather": self.weather,
            "player_gold_solar": self.player_gold_solar,
            "player_reputation": self.player_reputation,
            "active_quests": self.active_quests,
            "inventory": self.inventory,
            "event_feed": self.event_feed[-15:],
            "zones": ZONES,
            "factions": {
                fid: {"name": f["name"], "secrets": [s["key"] for s in f["secrets"]]}
                for fid, f in FACTIONS.items()
            },
            "npcs": {
                nid: {
                    "npc_id": nid,
                    "name": NPCS[nid]["name"],
                    "title": NPCS[nid]["title"],
                    "faction_id": st.faction_id,
                    "faction_name": FACTIONS[st.faction_id]["name"],
                    "affinity": st.affinity,
                    "location": st.location,
                    "prewarmed": st.prewarmed,
                    "last_warm_s": st.last_warm_s,
                    "dialogue_turns": len(st.dialogue_history) // 2,
                    "gossip_count": len(st.gossip_log),
                    "compacted_count": len(st.compacted_episodes),
                    "structured_facts": st.structured_facts[-12:],
                    "revealed_secrets": st.revealed_secrets,
                    "tokens": self.compile_npc_prefix(nid)[1],
                    "recent_history": st.dialogue_history[-8:],
                }
                for nid, st in self.npc_states.items()
            },
            "telemetry_history": self.telemetry_history[-16:],
        }
