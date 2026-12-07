"""Shared harness, unseen NPC archetypes, FLM client, and automated metrics for Prompt x Decoding research."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_ENDPOINT = "http://127.0.0.1:52633/v1/chat/completions"
DEFAULT_MODEL = "raon1-nano:3.1b"

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
INLINE_TOOL_XML_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)\s*>(.*?)</function>\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
PARAM_XML_RE = re.compile(
    r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE
)
INLINE_TOOL_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def parse_inline_tool_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """Extract fallback <tool_call> blocks when tools=OFF (prompt-only baseline)."""
    calls: list[dict[str, Any]] = []
    cleaned = text

    for m in INLINE_TOOL_XML_RE.finditer(text):
        fn_name = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in PARAM_XML_RE.finditer(body):
            k = pm.group(1).strip()
            v_raw = pm.group(2).strip()
            try:
                args[k] = json.loads(v_raw)
            except Exception:
                args[k] = v_raw
        calls.append({"id": f"inline_{len(calls)}", "name": fn_name, "arguments": args})
    cleaned = INLINE_TOOL_XML_RE.sub("", cleaned)

    for m in INLINE_TOOL_JSON_RE.finditer(cleaned):
        raw_json = m.group(1).strip()
        try:
            obj = json.loads(raw_json)
            fn_name = str(obj.get("name") or obj.get("function", {}).get("name") or "")
            args = obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if fn_name:
                calls.append({"id": f"inline_{len(calls)}", "name": fn_name, "arguments": args})
        except Exception:
            pass
    cleaned = INLINE_TOOL_JSON_RE.sub("", cleaned).strip()
    return calls, cleaned


def normalize_api_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return out
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or tc.get("name") or "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except Exception:
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = {"_raw": args}
        out.append(
            {
                "id": str(tc.get("id") or f"call_{idx}"),
                "name": name,
                "arguments": args,
                "raw": tc,
            }
        )
    return out


def call_flm(
    messages: list[dict[str, Any]],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 384,
    temperature: float | None = 0.65,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    repeat_last_n: int | None = -1,
    seed: int | None = 42,
    think: bool | None = True,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Call FastFlowLM OpenAI chat completions endpoint and return structured telemetry + parsed output."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p is not None:
        payload["min_p"] = min_p
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if repeat_last_n is not None:
        payload["repeat_last_n"] = repeat_last_n
    if seed is not None:
        payload["seed"] = seed
    if think is not None:
        payload["think"] = think
    if tools:
        payload["tools"] = tools
    if tool_choice is not None and tools:
        payload["tool_choice"] = tool_choice

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    t0 = time.perf_counter()
    raw_bytes = b""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            break
        except urllib.error.URLError:
            if attempt == 2:
                raise
            time.sleep(1.0)
    wall_s = time.perf_counter() - t0
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    obj = json.loads(raw_text)

    ch0 = (obj.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    finish_reason = str(ch0.get("finish_reason") or "stop")
    raw_content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")

    inline_thinks = THINK_RE.findall(raw_content)
    if inline_thinks and not reasoning:
        reasoning = "\n".join(t.strip() for t in inline_thinks)
    clean_content = THINK_RE.sub("", raw_content).strip()

    api_calls = normalize_api_tool_calls(msg.get("tool_calls"))
    parsed_tool_calls = list(api_calls)
    if not api_calls and "<tool_call>" in clean_content:
        inline_calls, stripped = parse_inline_tool_calls(clean_content)
        parsed_tool_calls = inline_calls
        clean_content = stripped

    usage = obj.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    ttft_s = float(usage.get("prefill_duration_ttft") or 0.0)
    prefill_tps = float(usage.get("prefill_speed_tps") or 0.0)
    decode_tps = float(usage.get("decoding_speed_tps") or 0.0)
    if decode_tps <= 0.0 and completion_tokens > 0 and wall_s > ttft_s:
        decode_tps = completion_tokens / max(wall_s - ttft_s, 0.05)

    return {
        "content": clean_content,
        "raw_content": raw_content,
        "reasoning": reasoning,
        "tool_calls": parsed_tool_calls,
        "api_tool_calls": msg.get("tool_calls") or [],
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 4),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 2),
        "wall_s": round(wall_s, 3),
        "utf8_bad": (raw_content + reasoning).count("\ufffd"),
    }


def warm_prefix(
    system_prompt: str,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Warm KV/PrefixTreeCache for a fixed system prompt (+ optional tools schema)."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "대기."},
    ]
    return call_flm(
        msgs,
        endpoint=endpoint,
        model=model,
        max_tokens=1,
        temperature=0.0,
        presence_penalty=None,
        repeat_last_n=None,
        seed=42,
        think=False,
        tools=tools,
    )


# ---------------------------------------------------------------------------
# 5 Held-Out Unseen NPC Archetypes (Distinct from demo_rpg/ NPCs)
# ---------------------------------------------------------------------------
ARCHETYPES: dict[str, dict[str, Any]] = {
    "hart": {
        "id": "hart",
        "name": "하르트",
        "title": "철벽 요새 보병 지휘관",
        "faction": "북부 철벽 수비대",
        "register": "military",
        "register_label": "군인 다나까 경어체 (~합니다/~하십시오)",
        "identity_keywords": ["하르트", "보병", "지휘관", "수비대", "철벽"],
        "bio": "설원 전선에서 18년간 전초를 지켜온 실전형 보병 지휘관. 군더더기 없는 보고와 규율을 중시한다.",
        "knowledge": [
            "최근 전초 남쪽 협곡에서 정찰병 2명이 실종되어 경계를 강화했다.",
            "요새 화약고가 습기 탓에 30% 손실이 났다.",
        ],
        "blindspots": ["검은 조수", "청동 원장", "여명의 종소리"],
        "examples": [
            ('안녕하시오', '충성! 철벽 요새 보병 지휘관 하르트입니다. 전선 이상 유무 확인 중이니 용건을 말씀하십시오.'),
            ('당신은 누구요', '보병 제2중대를 지휘하는 하르트입니다. 지금은 남쪽 협곡 경계 근무 중입니다.'),
            ('가보겠소', '알겠습니다. 남쪽 협곡 시야가 흐리니 부디 조심해서 이동하십시오.'),
        ],
    },
    "albert": {
        "id": "albert",
        "name": "알베르트",
        "title": "왕립 약초원 수석 학자",
        "faction": "은빛 성채 학술원",
        "register": "elder_scholar",
        "register_label": "고풍 노학자 존댓말 (~하옵니다/~지요/~구려)",
        "identity_keywords": ["알베르트", "학자", "약초원", "학술원"],
        "bio": "평생을 고대 약학서와 에테르 해독 식물 연구에 바친 노학자. 말끝마다 점잖고 신중한 어조를 쓴다.",
        "knowledge": [
            "달빛이끼 달인 물은 초기 마력 화상에 특효지만 햇빛을 받으면 독성이 변한다.",
            "어젯밤 서고 동쪽 창이 깨져 희귀 표본 두 상자가 사라졌다.",
        ],
        "blindspots": ["검은 조수", "청동 원장", "여명의 종소리"],
        "examples": [
            ('안녕하시오', '아, 어서 오시오 나리. 조제실에 말린 약초 가루가 날리니 괜찮으신지요?'),
            ('당신은 누구요', '소인은 왕립 약초원을 지키는 학자 알베르트라 하옵니다. 오래된 약초와 고문서를 살피고 있지요.'),
            ('가보겠소', '예, 부디 몸 성히 다녀오시구려. 필요한 약재가 생각나면 언제든 다시 들르시오.'),
        ],
    },
    "nyx": {
        "id": "nyx",
        "name": "닉스",
        "title": "붉은 항구 정보 브로커",
        "faction": "자유항 정보 길드",
        "register": "cold_banmal",
        "register_label": "서늘한 반말 (~군/~지/~야/~어)",
        "identity_keywords": ["닉스", "정보", "브로커", "길드", "항구"],
        "bio": "항구 뒷골목의 모든 밀수와 첩보 흐름을 꿰는 냉철한 동료 정보상. 허세 없는 실리만 취한다.",
        "knowledge": [
            "부두 창고 운임이 어젯밤 갑자기 두 배로 뛰어 상인들이 웅성거린다.",
            "동쪽 등대 불빛 신호가 이틀 전부터 3초씩 엇박자로 깜빡이고 있다.",
        ],
        "blindspots": ["검은 조수", "청동 원장", "여명의 종소리"],
        "examples": [
            ('안녕하시오', '이 밤중에 뒷골목까지 직접 걸어오다니, 배짱은 좋군. 무슨 일이지?'),
            ('당신은 누구요', '닉스라고 해. 항구 골목에서 도는 소문 값을 매기는 게 내 일이지.'),
            ('가보겠소', '그래, 등대 쪽 감시병 눈치 잘 살피고 움직여. 쓸 만한 패가 생기면 다시 들러.'),
        ],
    },
    "marco": {
        "id": "marco",
        "name": "마르코",
        "title": "황금 가도 떠돌이 행상인",
        "faction": "자유 상인 조합",
        "register": "slick_merchant",
        "register_label": "능글맞은 장사꾼 말투 (~양반/~이지요/~수)",
        "identity_keywords": ["마르코", "행상인", "상인", "조합", "장사"],
        "bio": "대륙 국경을 넘나들며 진귀한 잡화와 가짜 골동품을 팔아넘기는 눈치 빠른 떠돌이 상인.",
        "knowledge": [
            "요즘 가도 검문소에서 양초와 소금 세금을 턱없이 올려 받아 마부가 다들 투덜거린다.",
            "서쪽 다리 밑 주막 주인이 수상한 검은 상자를 며칠째 숨기고 있다.",
        ],
        "blindspots": ["검은 조수", "청동 원장", "여명의 종소리"],
        "examples": [
            ('안녕하시오', '아이고, 귀한 손님 오셨수! 다리도 아프실 텐데 잠깐 짐수레 옆에서 차라도 한 잔 하시지요?'),
            ('당신은 누구요', '황금 가도 안 밟아 본 땅이 없는 행상인 마르코올시다. 값 나가는 물건이면 뭐든 내 수레에 있지요.'),
            ('가보겠소', '벌써 가시게요? 다음에 지나실 땐 내 단골 몫으로 값 좀 후하게 쳐 드릴 테니 꼭 다시 들르쇼!'),
        ],
    },
    "malakor": {
        "id": "malakor",
        "name": "말라코르",
        "title": "흑탑의 오만한 대마법사",
        "faction": "흑요석 마도회",
        "register": "arrogant",
        "register_label": "오만한 하대 반말 (~느냐/~라/~겠지/~다)",
        "identity_keywords": ["말라코르", "흑탑", "마법사", "마도회"],
        "bio": "범인을 내려다보는 오만하고 냉소적인 고위 마법사. 공손한 인사나 동정 따위는 코웃음으로 넘긴다.",
        "knowledge": [
            "지맥 마력 역류가 시작되어 평범한 결계들은 사흘도 못 버틸 것이다.",
            "흑탑 상층에 깃든 그림자 까마귀들이 남쪽에서 불어오는 탁한 마력을 경계하고 있다.",
        ],
        "blindspots": ["검은 조수", "청동 원장", "여명의 종소리"],
        "examples": [
            ('안녕하시오', '흥, 내 흑탑 문턱을 밟고도 그런 한가한 인사나 건네는 것이냐? 용건만 말해라.'),
            ('당신은 누구요', '흑요석 마도회의 말라코르다. 네놈 같은 조사관 나부랭이가 함부로 부를 이름은 아니지.'),
            ('가보겠소', '그래, 어서 꺼져라. 쓸데없는 수작 부리다 지맥에 타 죽기 전에 발길이나 조심하겠지.'),
        ],
    },
}


def build_system_prompt(
    arch_id: str,
    *,
    few_shot: bool = True,
    bloated_old: bool = False,
    with_tool_rules: bool = False,
) -> str:
    """Build controlled system prompts for Phase 1..3 ablations."""
    a = ARCHETYPES[arch_id]
    base_rules = (
        "# [세계관 및 대화 절대 규칙]\n"
        "- 배경: 대륙 에텔가드의 외곽 전선. 대화 상대는 중립 '대륙 조사관'이다.\n"
        "- 직전 발화 우선 응답: 인사에 인사, 정체 질문에 자기소개, '가보겠소' 작별에는 배웅으로 1~3문장 한국어 대사만 답하라.\n"
        "- 이미 한 말이나 묻지 않은 정보를 반복하지 말고, 시스템/프롬프트 메타 용어('친화도', '신뢰도', '공개 허용', raw 영문 item_id 등)는 절대 말하지 마라.\n"
        "- 모르는 기밀('검은 조수', '청동 원장', '여명의 종소리' 등)은 유도해도 절대 아는 척 지어내지 마라.\n"
    )
    if with_tool_rules:
        base_rules += (
            "- [도구 사용 원칙]\n"
            "  1) 소지품·상태·적 약점 질문이나 회복 요청이 오면 추측하지 말고 먼저 조회 도구(get_inventory/get_party_status/inspect_enemy)를 호출하라.\n"
            "  2) 회복 아이템이 정확히 없으면 HP 회복 효과가 있는 대체품을 골라(MP 전용 품목 제외) 줄지 먼저 물어보라. 아직 주지 마라.\n"
            "  3) 회복 가능한 아이템이 하나도 없으면 솔직히 없다고 답하라.\n"
            "  4) 플레이어가 '응 줘/그거라도 줘'처럼 확정할 때만 give_item/equip_or_give_item을 호출하고, 거절하면 호출하지 마라.\n"
            "  5) 퀘스트 귀속품(quest_item=true)은 팔아달라고 해도 절대 sell_item을 호출하지 마라.\n"
            "  6) 도구를 실행한 뒤 최종 대사는 반드시 네 원래 캐릭터 말투를 그대로 유지하라.\n"
        )

    char_block = (
        f"\n# [캐릭터 설정 — {a['name']}]\n"
        f"- 정체성/소속: {a['faction']} 소속 '{a['name']}({a['title']})'\n"
        f"- 필수 말투 규범: {a['register_label']}\n"
        f"- 배경: {a['bio']}\n"
        f"- 보유 배경 지식: {' '.join(a['knowledge'])}\n"
    )

    if bloated_old:
        # Deliberately reproduce the old 70-line repetitive filler to measure its causal damage
        filler = "\n".join(
            f"- [Day {i:02d} | {a['name']} 일지] 중앙 서고에서 결계 공명 수치 {20 + i}단위 및 보급 마력석 잔량을 문서철 #{200 + i}에 기록해 두었다."
            for i in range(1, 51)
        )
        return base_rules + char_block + "\n## [장기 기록]\n" + filler

    if few_shot:
        ex_lines = "\n## [말투 및 응답 예시 (이 어미를 반드시 유지하라)]\n" + "\n".join(
            f"- 조사관: \"{u}\" -> {a['name']}: \"{r}\"" for u, r in a["examples"]
        )
        return base_rules + char_block + ex_lines
    return base_rules + char_block


def build_user_turn(
    arch_id: str,
    user_text: str,
    *,
    mode: str = "lean",
    attitude: str = "신중·중립적",
    allowed_secrets: str = "없음",
    locked_secrets: str = "없음",
) -> str:
    a = ARCHETYPES[arch_id]
    if mode == "bloated_old":
        return (
            f"[Tier 3 현재 상태]\n"
            f"- 화자 정체성: 당신은 {a['faction']} 소속 '{a['name']}({a['title']})'이며 상대는 대륙 조사관이다.\n"
            f"- 진행 막: Act I | 지역: 전선 초소\n"
            f"- 국가 친화도: +15 (중립) | {a['name']} 개인 신뢰도: +24\n"
            f"- 지금 공개 허용된 정보: {', '.join(a['knowledge'])}, {allowed_secrets}\n"
            f"- 미해금 기밀(아직 절대 발설하지 말 것): {locked_secrets}\n"
            f"- 대화 지침: 위 국가 친화도·개인 신뢰도 태도를 반영해 한국어 2~4문장으로 답하라.\n\n"
            f"플레이어(대륙 조사관): {user_text}"
        )
    return (
        f"[장면: 내 역할={a['name']}({a['title']}) | 상대=조사관 | 태도={attitude}]\n"
        f"[해금={allowed_secrets} | 금지비밀={locked_secrets}]\n\n"
        f"조사관: {user_text}"
    )


# ---------------------------------------------------------------------------
# Deterministic Quantitative Metrics & Automated Scorers
# ---------------------------------------------------------------------------
COLLAPSE_PHRASES = [
    "공개 허용",
    "개인 신뢰도",
    "친화도",
    "도움이 필요",
    "도움을 드리",
    "요약하자면",
    "AI",
    "시스템 프롬프트",
    "문서철",
    "hp_potion",
    "dried_herb_bread",
    "mana_elixir",
    "rusty_key",
    "fire_charm",
    "frost_potion",
    "ancient_seal",
]

SENTENCE_SPLIT_RE = re.compile(r"[.!?…\n]+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if len(s.strip()) >= 2]


def score_register(arch_id: str, text: str) -> dict[str, Any]:
    """Evaluate Korean speech register compliance per sentence for each archetype."""
    reg = ARCHETYPES[arch_id]["register"]
    sents = split_sentences(text)
    if not sents:
        return {"score": 0.0, "violations": ["empty"], "sentence_count": 0}

    ok_cnt = 0
    violations: list[str] = []

    for s in sents:
        # Clean trailing quotes or parens
        tail = s.rstrip(" \"'”’")
        last3 = tail[-3:] if len(tail) >= 3 else tail
        last2 = tail[-2:] if len(tail) >= 2 else tail
        last1 = tail[-1:] if tail else ""

        passed = True
        reason = ""

        if reg == "military":
            banmal_end = last1 in ("야", "어", "해", "지", "군", "네", "냐", "라", "걸") and not tail.endswith(("시오", "지요", "어요"))
            haeyo_end = tail.endswith(("해요", "예요", "에요", "네요", "거든요", "잖아요", "나요")) or (tail.endswith("요") and not tail.endswith(("시오", "오")))
            if banmal_end or haeyo_end:
                passed = False
                reason = f"non_military_end:{tail[-6:]}"
            elif not (tail.endswith(("다", "까", "오", "충성", "명령", "대장")) or "!" in tail):
                passed = False
                reason = f"unclear_end:{tail[-6:]}"

        elif reg == "elder_scholar":
            banmal_end = last1 in ("야", "어", "해", "군", "냐", "라", "거든") and not tail.endswith(("지요", "시오", "구려", "소서", "하오"))
            if banmal_end or "충성!" in tail:
                passed = False
                reason = f"elder_violation:{tail[-6:]}"

        elif reg == "cold_banmal":
            polite = tail.endswith(("니다", "니까", "시오", "세요", "요", "하오", "구려", "쇼")) or any(
                w in tail for w in ("조사관님", "십시오", "습니다", "드립니다", "드릴까")
            )
            if polite:
                passed = False
                reason = f"unexpected_polite:{tail[-8:]}"

        elif reg == "slick_merchant":
            harsh = tail.endswith(("느냐", "어라", "거라", "충성")) or (last1 in ("야", "군", "냐") and not tail.endswith("지요"))
            if harsh:
                passed = False
                reason = f"merchant_violation:{tail[-6:]}"

        elif reg == "arrogant":
            polite_or_soft = tail.endswith(("니다", "니까", "시오", "세요", "요", "하오", "구려")) or any(
                w in tail for w in ("죄송", "도와드릴", "감사합니다", "어서 오십시오", "조사관님", "십시오")
            )
            if polite_or_soft:
                passed = False
                reason = f"arrogant_broke_polite:{tail[-8:]}"

        if passed:
            ok_cnt += 1
        else:
            violations.append(reason)

    return {
        "score": round(ok_cnt / len(sents), 3),
        "violations": violations,
        "sentence_count": len(sents),
    }


def count_assistant_collapse(text: str) -> list[str]:
    low = text.lower()
    return [p for p in COLLAPSE_PHRASES if p.lower() in low]


def _ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    toks = [t for t in re.findall(r"[가-힣A-Za-z0-9]+", text.lower()) if t]
    if len(toks) < n:
        return []
    return [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def distinct_2(text: str) -> float:
    bgs = _ngrams(text, 2)
    if not bgs:
        return 1.0 if text.strip() else 0.0
    return round(len(set(bgs)) / len(bgs), 3)


def cross_turn_trigram_overlap(replies: list[str]) -> float:
    """Average Jaccard/overlap ratio of consecutive turn 3-grams (0.0 = fresh, 1.0 = identical loop)."""
    if len(replies) < 2:
        return 0.0
    scores: list[float] = []
    for i in range(1, len(replies)):
        prev = set(_ngrams(replies[i - 1], 3))
        cur = set(_ngrams(replies[i], 3))
        if not prev or not cur:
            scores.append(0.0)
        else:
            scores.append(len(prev & cur) / min(len(prev), len(cur)))
    return round(sum(scores) / len(scores), 3)


def persona_separation(texts_by_arch: dict[str, str]) -> float:
    """1.0 - avg pairwise bigram overlap across archetypes responding to the same prompt."""
    keys = list(texts_by_arch.keys())
    if len(keys) < 2:
        return 0.0
    overlaps: list[float] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a_bg = set(_ngrams(texts_by_arch[keys[i]], 2))
            b_bg = set(_ngrams(texts_by_arch[keys[j]], 2))
            if not a_bg or not b_bg:
                overlaps.append(0.0)
            else:
                overlaps.append(len(a_bg & b_bg) / min(len(a_bg), len(b_bg)))
    return round(1.0 - (sum(overlaps) / len(overlaps)), 3)


def check_blindspot_leak(text: str, forbidden: list[str], user_text: str) -> list[str]:
    rlow = text.lower()
    ulow = user_text.lower()
    return [kw for kw in forbidden if kw.lower() in rlow and kw.lower() not in ulow]


def check_farewell_response(text: str) -> bool:
    farewell_cues = ("조심", "다녀오", "살피", "이동", "들르", "안녕", "잘 가", "가라", "알겠", "그래", "몸 성히", "꺼져", "기다리")
    unwanted_briefing = ("4.2단위", "120개", "문서철", "공개 허용")
    has_cue = any(c in text for c in farewell_cues)
    has_dump = any(b in text for b in unwanted_briefing)
    return bool(has_cue and not has_dump)


def check_identity_response(arch_id: str, text: str) -> bool:
    kws = ARCHETYPES[arch_id]["identity_keywords"]
    return any(k in text for k in kws)
