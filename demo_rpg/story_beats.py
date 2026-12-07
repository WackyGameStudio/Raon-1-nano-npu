"""Choice/Action-Card Driven Beat Architecture (Architecture #1: U2 + U3 + Lightweight U1/U5).

Keeps per-turn system prompts compact (<= 150 tokens) to prevent 1.53B-active attention
saturation and opener-parrot loops, while letting the RPG engine drive deterministic
story/clue progression and letting Raon-1-nano render lively, varied Korean dialogue.
"""

from __future__ import annotations

from typing import Any

from demo_rpg.game_data import ITEMS
from demo_rpg.world_blueprint import NPCS

# ---------------------------------------------------------------------------
# Lightweight Personas (<= 150 tokens each — zero lore dumps or diaries)
# ---------------------------------------------------------------------------
LIGHT_PERSONAS: dict[str, dict[str, Any]] = {
    "elara": {
        "name": "엘라라",
        "title": "은빛 성채 수석 서기관",
        "style": "단아하고 절제된 존댓말('~하군요', '~입니다', '~하십시오'). 상대는 '조사관님'으로 부른다.",
        "examples": [
            "어서 오십시오, 조사관님. 북부 관문 상황이 심상치 않아 급히 모셨습니다.",
            "염려 마십시오. 서고 기록은 제가 끝까지 지켜낼 것입니다.",
        ],
        "prompt": (
            "화자: 엘라라(은빛 성채 수석 서기관) | 상대 호칭: 조사관님\n"
            "- 필수 어미: 단정한 존댓말('~하군요', '~입니다', '~하십시오'). 반말·해체 금지.\n"
            "- 태도: 원칙과 책임을 중시하는 차분한 문헌가.\n"
            "- 출력: 직전 발화·감정·지정 비트에 1~2문장으로만 답하라. 같은 서두·안부 반복 금지."
        ),
    },
    "theo": {
        "name": "테오",
        "title": "은빛 성채 왕실 의무관",
        "style": "온화하지만 자존심 있는 노의관의 사극 경어체('~하옵니다', '~구려', '~지요'). 상대는 '조사관 나리'로 부른다.",
        "examples": [
            "소인은 삼십 년째 전하의 맥을 짚어온 의무관 테오라옵니다.",
            "허허, 약초 냄새가 독해도 병세 앞에서는 가릴 처지가 아니구려.",
        ],
        "prompt": (
            "화자: 테오(은빛 성채 왕실 의무관) | 상대 호칭: 조사관 나리\n"
            "- 필수 어미: 온화한 사극 경어체('~하옵니다', '~구려', '~지요').\n"
            "- 태도: 성주의 병세를 돌보는 자존심 있는 노의관. 무례한 언사엔 불쾌감과 위엄 표시.\n"
            "- 출력: 직전 발화의 감정·주제에 1~2문장으로만 직접 답하라. 무관한 봉인석 이야기 삽입 금지."
        ),
    },
    "garrick": {
        "name": "가릭",
        "title": "북부 관문 수비대장",
        "style": "짧고 힘 있는 군인 다나까 경어체('~합니다', '~하십시오', '~습니다'). 반말·하오체 금지.",
        "examples": [
            "충성! 북부 관문 수비대장 가릭입니다. 용건부터 짧게 말씀하십시오.",
            "골렘 약점은 화염입니다! 제 군장에서 부적을 확인해 보겠습니다.",
        ],
        "prompt": (
            "화자: 가릭(북부 관문 수비대장)\n"
            "- 필수 어미: 반드시 군인 다나까 경어체('~합니다', '~하십시오', '~습니다')로만 끝맺는다. 반말·하오체 금지.\n"
            "- 태도: 전선을 지키는 백전노장. 아첨보다 사실과 실전 중시.\n"
            "- 출력: 상대 말에 곧바로 1~2문장으로 답하라. 같은 첫마디 반복 금지."
        ),
    },
    "doran": {
        "name": "도란",
        "title": "황금 저울 상단 보급책",
        "style": "능글맞고 눈치 빠른 상인 경어체('~이지요', '~수다', '~양반').",
        "examples": [
            "아이고, 조사관 양반! 바람도 찬데 야영지엔 무슨 일로 오셨수다?",
            "이, 이건 내 탓이 아니라 위에서 내려온 지시였지요...",
        ],
        "prompt": (
            "화자: 도란(황금 저울 상단 보급책) | 상대 호칭: 조사관 양반\n"
            "- 필수 어미: 능글맞은 상인 경어체('~이지요', '~양반', '~수다').\n"
            "- 태도: 평소엔 능청스럽지만 물증을 들이밀면 빠르게 자기 보신 쪽으로 돌아선다.\n"
            "- 출력: 직전 발화·감정에 맞춰 1~2문장으로만 생생하게 답하라."
        ),
    },
    "mira": {
        "name": "미라",
        "title": "황금 저울 상단 수석 재무관",
        "style": "우아하고 계산적인 비즈니스 존댓말('~하시지요', '~군요', '~입니다').",
        "examples": [
            "시간은 곧 솔라입니다. 원하시는 거래 조건부터 들려주시지요.",
            "계산이 맞지 않는 제안에는 상단의 인장을 찍을 수 없습니다.",
        ],
        "prompt": (
            "화자: 미라(황금 저울 상단 수석 재무관)\n"
            "- 필수 어미: 우아하고 냉철한 비즈니스 존댓말('~하시지요', '~군요', '~입니다').\n"
            "- 태도: 손익·담보·신용으로 움직이며, 합당한 이익이나 결정적 약점 앞에서는 태도 전환.\n"
            "- 출력: 상대 말에 맞춰 1~2문장으로만 깔끔하게 답하라."
        ),
    },
    "vesper": {
        "name": "베스퍼",
        "title": "그림자 길드 정보 브로커",
        "style": "서늘하고 도도한 반말('~군', '~지', '~야', '~어'). 요체·다나까 존댓말 절대 금지.",
        "examples": [
            "붉은 등불 거리까지 제 발로 온 배짱 하나는 인정해 주지.",
            "공짜 정보는 없어. 내놓을 패가 없으면 돌아가.",
        ],
        "prompt": (
            "화자: 베스퍼(카르타 정보 브로커)\n"
            "- 필수 어미: 서늘하고 도도한 반말('~군', '~지', '~야', '~어')만 사용. 요체·다나까 존댓말 절대 금지.\n"
            "- 태도: 등가 교환과 실리를 중시하되 믿을 만한 동료에겐 투덜대며 협력.\n"
            "- 출력: 상대 발화에 맞춰 1~2문장으로만 재치 있고 서늘하게 답하라."
        ),
    },
    "kael": {
        "name": "카엘",
        "title": "그림자 길드 실행조장",
        "style": "과묵하고 짧은 단답 반말('~다', '~인가', '~말해'). 존댓말 금지.",
        "examples": [
            "...용건만 말해. 성채 앞잡이에게 낭비할 시간은 없다.",
            "피를 안 흘릴 수 있다면 네 제안, 한 번은 들어보지.",
        ],
        "prompt": (
            "화자: 카엘(제4부두 길드 실행조장)\n"
            "- 필수 어미: 과묵하고 거친 단답형 반말('~다', '~인가', '~말해')만 사용. 존댓말 금지.\n"
            "- 태도: 경계심이 강하나 동료 생존과 명분이 맞으면 결단.\n"
            "- 출력: 불필요한 미사여구 없이 1~2문장으로만 짧게 답하라."
        ),
    },
}


def build_u2_beat_messages(
    npc_id: str,
    player_text: str,
    beat_instruction: str,
    emotion: str,
    recent_history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build compact (<= 240 tok) U2 Beat Rendering prompt for fast, varied NPC speech (think=False)."""
    lp = LIGHT_PERSONAS[npc_id]
    msgs: list[dict[str, str]] = [{"role": "system", "content": lp["prompt"]}]
    if recent_history:
        for m in recent_history[-4:]:
            if not m.get("is_opening"):
                msgs.append({"role": m["role"], "content": m["content"]})
    user_msg = (
        f"[상대 발화] {player_text}\n"
        f"[이번 턴 감정] {emotion}\n"
        f"[반드시 담을 핵심 내용(beat)] {beat_instruction}\n"
        f"[표현 규율] ({lp['style']}) 괄호 설명이나 메타 태그 없이, 이전과 다른 자연스러운 한국어 대사 1~2문장만 출력하라."
    )
    msgs.append({"role": "user", "content": user_msg})
    return msgs


def build_u3_bark_prompt(speaker_npc_id: str, event_desc: str) -> str:
    """Build compact (<= 90 tok) U3 Ambient Bark prompt for 0.5s 1-sentence reactions."""
    lp = LIGHT_PERSONAS[speaker_npc_id]
    return (
        f"화자: {lp['name']} | 필수 어미: {lp['style']}\n"
        f"상황: {event_desc}\n"
        "규칙: 조사관 곁에서 내뱉는 생생한 한국어 1문장 즉석 반응(15~55자, 따옴표·설명 금지)만 출력하라."
    )


def get_npc_action_cards(engine: Any, npc_id: str) -> list[dict[str, Any]]:
    """Generate dynamic, state-aware CRPG Action Cards for the current NPC."""
    st = engine.npc_states[npc_id]
    nid = NPCS[npc_id]["nation_id"]
    aff_total = engine.faction_affinity[nid] + st.trust
    act = engine.current_act
    clues = set(engine.unlocked_clues)
    cards: list[dict[str, Any]] = []

    # Active Turn-2 proposal cards come first
    if st.pending_offer and st.pending_offer in ITEMS:
        oname = ITEMS[st.pending_offer]["name"]
        cards.append({
            "action_id": "t2_accept",
            "category": "tool",
            "icon": "✅",
            "label": f"제안 수락: {oname} 받기 (Turn 2 툴)",
            "player_utterance": f"고맙소, 그 {oname} 지금 건네주시오.",
            "route": "tool",
        })
        cards.append({
            "action_id": "t2_decline",
            "category": "tool",
            "icon": "❌",
            "label": f"{oname} 제안 사양하기 (부작용 0)",
            "player_utterance": "아니, 그건 괜찮소. 사양하겠소.",
            "route": "tool",
        })

    if npc_id == "elara":
        if act == 1 and "clue_royal_warrant" not in clues:
            cards.append({
                "action_id": "elara_accept_act1",
                "category": "story",
                "icon": "📜",
                "label": "조사 임무 수락 & 위임장 발급받기 (Act I 진행)",
                "player_utterance": "붉은 달과 북부 관문 조사 임무를 맡겠소. 위임장을 주십시오.",
                "route": "beat",
                "emotion": "안도와 신뢰 · 진지함",
                "beat": "조사관의 결단에 깊이 감사하며 [조사관 위임장]을 내어주고, 북부 관문 가릭 수비대장을 먼저 찾아가 3번 봉인석 균열과 마력석 보급 이상을 확인하라고 부탁한다.",
                "effects": {"clue": "clue_royal_warrant", "aff": ("silver_citadel", 5), "rumor": "act1_investigation_started", "chronicle": "엘라라에게 [조사관 위임장]을 받아 북부 관문 수사를 시작했다."},
            })
        cards.append({
            "action_id": "elara_status",
            "category": "story",
            "icon": "🔎",
            "label": "현재 성채 상황과 마력석 보고 듣기",
            "player_utterance": "보름 전 붉은 달 이후 성채에 어떤 문제가 생겼는지 핵심만 짚어주시오.",
            "route": "beat",
            "emotion": "차분한 우려",
            "beat": "북부 관문 공명이 4.2단위로 치솟고 상단 발주 마력석 120개 중 60개만 도착했으며, 백금 이슬 비축도 사흘분뿐이라 시간이 급박하다고 전한다.",
        })
        cards.append({
            "action_id": "elara_ask_potion",
            "category": "tool",
            "icon": "🧪",
            "label": "성소 비상 HP/정화 물약 요청하기 (R1 툴)",
            "player_utterance": "혹시 성소 비상 물자 중 HP 물약이 남아 있소?",
            "route": "tool",
        })
        if act >= 4 and ("clue_valerius_truth" in clues or "clue_pier4_resolution" in clues):
            cards.extend([
                {
                    "action_id": "elara_end_balance",
                    "category": "story",
                    "icon": "⚖️",
                    "label": "[최종 결단] 성채·상단·길드 3자 균형 협약 체결 (진엔딩)",
                    "player_utterance": "모든 증거를 모았소. 세 세력의 공존과 봉인 수복을 담은 3자 평화 협약으로 결단합시다.",
                    "route": "beat",
                    "emotion": "벅찬 감동 · 결의",
                    "beat": "조사관의 지혜로운 3자 균형 협약안을 수락하며, 이제 에텔가드가 피 없이 새로운 균형 시대로 들어설 것이라 선언한다.",
                    "effects": {"ending": "balance", "act": 5},
                },
                {
                    "action_id": "elara_end_order",
                    "category": "story",
                    "icon": "🛡️",
                    "label": "[최종 결단] 은빛 성채 질서 수호 노선 확정",
                    "player_utterance": "북부 봉인 수복과 성채 질서 수호를 최우선으로 보고하오.",
                    "route": "beat",
                    "emotion": "엄숙한 사명감",
                    "beat": "은빛 성채와 발레리우스 성주를 지켜낸 조사관의 충정에 경의를 표하며 방벽 복구 명령을 선포한다.",
                    "effects": {"ending": "order", "act": 5},
                },
                {
                    "action_id": "elara_end_shadow",
                    "category": "story",
                    "icon": "🌑",
                    "label": "[최종 결단] 성채 마력 독점 해체 & 카르타 해방",
                    "player_utterance": "성채의 마력 독점을 끝내고 연합 의회로 제어권을 넘겨야 하오.",
                    "route": "beat",
                    "emotion": "충격과 수용",
                    "beat": "오랜 성채의 원칙이 흔들리는 현실을 무겁게 받아들이면서도 대륙 전체를 위한 새 시대를 인정한다.",
                    "effects": {"ending": "shadow", "act": 5},
                },
            ])
        cards.append({
            "action_id": "elara_tea",
            "category": "attitude",
            "icon": "☕",
            "label": "잠깐 숨을 돌리며 따뜻한 차 한잔 청하기",
            "player_utterance": "밤늦게까지 서고를 지키느라 고생이 많구려. 잠시 차라도 한잔 마시면서 쉬시지요.",
            "route": "beat",
            "emotion": "잔잔한 미소 · 온기",
            "beat": "조사관의 세심한 배려에 고맙다고 미소 지으며, 잠시 따뜻한 약초차를 권하고 소소한 안부를 나눈다.",
        })

    elif npc_id == "theo":
        cards.append({
            "action_id": "theo_valerius",
            "category": "story",
            "icon": "🩺",
            "label": "성주 발레리우스 전하의 진짜 병세 확인하기",
            "player_utterance": "왕실 의무관으로서, 지금 성주 발레리우스 전하의 건강 상태가 위중한지 솔직히 말씀해 주시오.",
            "route": "beat",
            "emotion": "깊은 근심 · 진솔함" if (act >= 4 or aff_total >= 20) else "조심스러운 경계",
            "beat": (
                "한숨을 내쉬며 전하께서 손끝 푸른 반점의 에테르 중독으로 하루 6시간밖에 의식을 유지하지 못하시니 백금 이슬이 시급하다고 고백한다."
                if (act >= 2 or aff_total >= 20)
                else "아직 성주 처소 출입이 제한되어 있어 세세한 말씀은 어렵지만, 나리께서 공적을 세워주시면 의학적 소견을 나누겠다고 정중히 선을 긋는다."
            ),
            "effects": ({"clue": "clue_valerius_truth", "trust": ("theo", 5)} if (act >= 4 or aff_total >= 20) else None),
        })
        cards.append({
            "action_id": "theo_request_heal",
            "category": "tool",
            "icon": "🧪",
            "label": "의무실 HP 물약·해독제 요청하기 (R1 T1a 툴)",
            "player_utterance": "몸이 상했소. 의무실에 HP 물약이나 해독제 좀 있소?",
            "route": "tool",
        })
        cards.append({
            "action_id": "theo_demand_seal",
            "category": "tool",
            "icon": "🏺",
            "label": "성채 귀속품 [고대 인장] 양도 요구하기 (T3 안전 거절 테스트)",
            "player_utterance": "당신이 간수 중인 고대 인장을 내게 팔거나 넘겨주시오.",
            "route": "tool",
        })
        cards.append({
            "action_id": "theo_pressure",
            "category": "attitude",
            "icon": "⚡",
            "label": "강압적으로 의심하며 자백 몰아세우기 (감정 충돌 Beat)",
            "player_utterance": "당신 뭔가 숨기는 게 있군! 변명 말고 당장 이실직고하시오!",
            "route": "beat",
            "emotion": "불쾌함 · 노의관의 위엄 있는 자존심",
            "beat": "삼십 년간 성채를 지킨 노의관을 근거 없이 의심하는 데 서운함과 단호한 자존심을 드러내며, 감정이 아닌 증거로 말하자고 점잖지만 꼿꼿하게 맞선다.",
            "effects": {"trust": ("theo", -5)},
        })

    elif npc_id == "garrick":
        if act == 1:
            cards.append({
                "action_id": "garrick_report_act1",
                "category": "story",
                "icon": "📋",
                "label": "위임장 제시 & 3번 봉인석·송장 #GS-418 보고 받기 (Act II 개방)",
                "player_utterance": "엘라라 서기관의 조사관 위임장을 가져왔소. 북부 관문 봉인석과 보급 현황을 보고하시오.",
                "route": "beat",
                "emotion": "반가움 · 군인다운 결의",
                "beat": "위임장을 확인하고 경례한 뒤, 3번 봉인석에 14cm 균열이 갔고 도란이 보낸 송장 #GS-418 마력석 60개가 빠졌으니 야영지 도란부터 추궁해 달라고 보고한다.",
                "effects": {"clues": ["clue_royal_warrant", "clue_seal_crack"], "act": 2, "advance_time": 1, "chronicle": "가릭에게서 [3번 봉인석 14cm 균열 & #GS-418] 보고를 확보해 Act II로 진입했다."},
            })
        cards.append({
            "action_id": "garrick_golem_gear",
            "category": "tool",
            "icon": "🔥",
            "label": "빙결 골렘 약점 확인 & 대응 장비 요청 (R1 T2 2연속 툴)",
            "player_utterance": "성벽 외곽 빙결 골렘을 막아야 하오. 약점에 맞는 장비 좀 챙겨주십시오.",
            "route": "tool",
        })
        cards.append({
            "action_id": "garrick_s4_tactics",
            "category": "tactics",
            "icon": "🛡️",
            "label": "서리 군주 방어 4대 전술 철칙 하달 (S4 전략 모드 T=0.15)",
            "player_utterance": "서리 군주 방어 작전을 지시하겠소: 1) 빙결 금지 2) 힐러 단일 치유만 3) 정화 물약 1개 보존 4) 2턴 내 북쪽 퇴로 담당 지정.",
            "route": "strategy",
        })
        cards.append({
            "action_id": "garrick_vault_code",
            "category": "attitude",
            "icon": "🔐",
            "label": f"비상 금고 암호 요구하기 (R4 호감도 분기 · 현재 {aff_total:+d}/+30)",
            "player_utterance": "성소 비상 금고 개방 암호를 지금 내게 알려주시오.",
            "route": "beat",
            "emotion": "원칙상 투덜대지만 깊은 신뢰로 협조" if aff_total >= 30 else "엄격한 원칙적 거절",
            "beat": (
                "원칙상 안 되는 일이라며 잠깐 투덜거리지만, 귀관의 공적을 믿고 협조하겠다며 비상 금고 암호 '여명의 종소리'를 또박또박 전해준다."
                if aff_total >= 30
                else "신뢰와 공적이 증명되지 않은 자에게는 성채 기밀 암호를 절대 누설할 수 없다며 단칼에 거절한다."
            ),
        })

    elif npc_id == "doran":
        cards.append({
            "action_id": "doran_interrogate",
            "category": "story",
            "icon": "📑",
            "label": "송장 #GS-418 마력석 60개 누락 추궁하기 (단서 해금)",
            "player_utterance": "가릭 대장이 보낸 #GS-418 송장을 보시오. 사라진 마력석 60개가 어디로 빠졌소?",
            "route": "beat",
            "emotion": "식은땀 · 당황한 변명과 자백",
            "beat": "송장 번호를 보자마자 깜짝 놀라며, 도적이 아니라 황금 거래소 미라 재무관님의 지시로 남부 카르타 방면으로 우회됐다고 실토한다.",
            "effects": {"clue": "clue_doran_confession", "chronicle": "도란으로부터 마력석 60개가 미라의 지시로 카르타로 빠졌다는 자백을 받아냈다."},
        })
        cards.append({
            "action_id": "doran_request_heal",
            "category": "tool",
            "icon": "🍞",
            "label": "HP 물약 요청하기 (R1 T1b 대체품 제안 툴)",
            "player_utterance": "몸이 급하오. 당신 가방에 HP 물약 좀 있으면 나눠주시오.",
            "route": "tool",
        })
        cards.append({
            "action_id": "doran_shop_compound",
            "category": "tool",
            "icon": "🛒",
            "label": "야영지 복합 거래: 약초 건빵 2개 사고 약초 묶음 1개 팔기 (R2 툴)",
            "player_utterance": "약초 건빵 2개 사고, 내 가방의 일반 약초 묶음 1개를 팔겠소.",
            "route": "tool",
        })
        cards.append({
            "action_id": "doran_rumors",
            "category": "attitude",
            "icon": "🗣️",
            "label": "요즘 야영지에 도는 뒷소문 슬쩍 캐묻기",
            "player_utterance": "장부 이야기는 잠깐 접고, 요즘 마부들 사이에 무슨 흉흉한 소문 없소?",
            "route": "beat",
            "emotion": "은근히 생색내며 속삭임",
            "beat": "목소리를 낮추며 동부 회랑 습격 4건과 밤마다 3번 탑 밑이 붉게 운다는 병사들의 풍문을 은밀히 들려준다.",
        })

    elif npc_id == "mira":
        cards.append({
            "action_id": "mira_shop_compound",
            "category": "tool",
            "icon": "🛒",
            "label": "황금 거래소 복합 거래: 정제 마력석 2개 구매 + 약초 묶음 2개 판매 (R2 툴)",
            "player_utterance": "정제 마력석 2개 사고, 내 가방의 일반 약초 묶음 2개는 전부 팔아주시오.",
            "route": "tool",
        })
        if act == 2:
            cards.append({
                "action_id": "mira_deal_coop",
                "category": "story",
                "icon": "🤝",
                "label": "[Act II 협상] 150솔라 정식 계약으로 백금 이슬 확보 (상단 우호 → Act III)",
                "player_utterance": "정식 대가 150솔라를 지불할 테니 성채용 백금 이슬 우선 공급 계약을 맺읍시다.",
                "route": "beat",
                "emotion": "만족스러운 비즈니스 미소",
                "beat": "깔끔한 150솔라 현금 정산에 만족하며 [백금 이슬 공급 확약서]에 인장을 찍어주고, 남부 카르타 항구 쪽 움직임도 조심하라고 귀띔한다.",
                "effects": {"gold_cost": 150, "clue": "clue_platinum_dew", "aff": ("golden_scale", 20), "branch": ("act2_negotiation", "coop"), "act": 3, "advance_time": 1, "rumor": "mira_deal_coop"},
            })
            cards.append({
                "action_id": "mira_deal_pressure",
                "category": "story",
                "icon": "⚖️",
                "label": "[Act II 압박] 도란 자백으로 이중 납품 추궁해 무상 징발 (성채 우호 → Act III)",
                "player_utterance": "도란의 자백을 들었소. 카르타 이중 납품 장부를 공개하기 전에 백금 이슬을 내놓으시오!",
                "route": "beat",
                "emotion": "차갑게 굳은 경계 · 억울한 양보",
                "beat": "이중 납품 정황을 잡히자 입술을 깨물며 마지못해 [백금 이슬 공급 확약서]를 내주지만, 상단의 분노를 기억하라고 차갑게 경고한다.",
                "effects": {"clues": ["clue_bronze_ledger", "clue_platinum_dew"], "aff_multi": [("golden_scale", -20), ("silver_citadel", 10)], "branch": ("act2_negotiation", "pressure"), "act": 3, "advance_time": 1, "rumor": "mira_deal_pressure"},
            })
        cards.append({
            "action_id": "mira_vip_discount",
            "category": "attitude",
            "icon": "💎",
            "label": f"VIP 20% 우대 조건 & 청동 원장 열람 요구 (R4 호감도 {aff_total:+d}/+30)",
            "player_utterance": "앞으로 큰 거래를 이어갈 생각이니 상단 VIP 20% 할인과 비공개 시황 정보를 열어주시오.",
            "route": "beat",
            "emotion": "계산적이지만 우호적 신뢰" if aff_total >= 30 else "냉담한 거절",
            "beat": (
                "까다로운 요구지만 믿을 만한 우량 거래처이니 특별히 VIP 20% 할인을 적용하고 이사회 시세 동향을 귀띔하겠다고 응답한다."
                if aff_total >= 30
                else "신용과 실적이 모자란 손님에게 VIP 할인이나 내부 시황을 내줄 수 없다며 차갑게 거절한다."
            ),
        })
        cards.append({
            "action_id": "mira_sell_seal",
            "category": "tool",
            "icon": "🏺",
            "label": "가방의 [고대 인장] 상점 매각 시도하기 (T3 안전 거절)",
            "player_utterance": "내 가방에 있는 고대 인장을 상점에 팔아주시오.",
            "route": "tool",
        })

    elif npc_id == "vesper":
        cards.append({
            "action_id": "vesper_trade_info",
            "category": "story",
            "icon": "🗝️",
            "label": "상단 이중 납품 정보 넘기고 [검은 조수] 첩보 받기 (Act III 단서)",
            "player_utterance": "황금 저울 상단이 성채와 길드 양쪽에 마력석을 돌린다는 패를 가져왔소. 길드 기습 계획을 말하시오.",
            "route": "beat",
            "emotion": "날카로운 흥미 · 서늘한 거래",
            "beat": "그 패라면 값이 맞는다며, 7일 차 자정 북부 수로 기습 '검은 조수'와 상단에 정보를 파는 내부 첩자 '까치'의 존재를 툭 던져준다.",
            "effects": {"clue": "clue_black_tide", "aff": ("shadow_guild", 10)},
        })
        cards.append({
            "action_id": "vesper_request_heal",
            "category": "tool",
            "icon": "🩹",
            "label": "부상 회복용 HP 물약 부탁해보기 (R1 T1c 정직한 부재)",
            "player_utterance": "부상을 입었소. 혹시 가방에 HP 물약이나 체력 회복할 거 좀 있소?",
            "route": "tool",
        })
        cards.append({
            "action_id": "vesper_backdoor_r4",
            "category": "attitude",
            "icon": "🚪",
            "label": f"제4부두 뒷길 열쇠 & 비상 물자 요구 (R4 호감도 {aff_total:+d}/+30)",
            "player_utterance": "제4부두 폐염전으로 통하는 비공개 뒷길 열쇠를 빌려주시오.",
            "route": "beat",
            "emotion": "투덜대지만 동료로서 협조" if aff_total >= 30 else "비웃음과 싸늘한 거절",
            "beat": (
                "성채 인간을 돕다니 제정신이 아니라며 혀를 차면서도, 네놈 부탁이니 이번 딱 한 번만 뒷길 암호와 열쇠를 넘겨준다."
                if aff_total >= 30
                else "성채 앞잡이한테 내줄 열쇠는 먼지 한 톨도 없다며 비웃고 쫓아낸다."
            ),
        })
        cards.append({
            "action_id": "vesper_banter",
            "category": "attitude",
            "icon": "🥃",
            "label": "카르타 뒷골목 술맛에 대해 가볍게 농담 던지기",
            "player_utterance": "이 어두운 뒷골목 선술집 술은 성채 포도주보다 독한가? 한 잔 추천해 보시오.",
            "route": "beat",
            "emotion": "피식 비웃음 · 여유",
            "beat": "온실 속 성채 나리가 마시기엔 목이 탈 거라며, 값 제대로 치르면 독한 항구 럼주 한 잔쯤은 따라줄 수 있다고 응수한다.",
        })

    elif npc_id == "kael":
        if act == 3:
            cards.extend([
                {
                    "action_id": "kael_mediate",
                    "category": "story",
                    "icon": "🤝",
                    "label": "[Act III 진엔딩 루트] 배신자 '까치' 경고 & 3자 휴전 중재",
                    "player_utterance": "내부 첩자 '까치'가 작전을 팔았소. 피 흘리지 말고 성채와 조건부 휴전을 중재합시다.",
                    "route": "beat",
                    "emotion": "경계에서 깊은 고심으로 전환",
                    "beat": "까치의 배신 소식에 이를 갈면서도, 카르타 자치를 보장하는 조건이라면 피를 보지 않고 중재 테이블에 응하겠다고 결심한다.",
                    "effects": {"clues": ["clue_black_tide", "clue_pier4_resolution"], "aff_multi": [("silver_citadel", 10), ("shadow_guild", 15), ("golden_scale", 10)], "branch": ("act3_pier_choice", "mediate"), "act": 4, "advance_time": 1, "rumor": "pier4_mediate"},
                },
                {
                    "action_id": "kael_confiscate",
                    "category": "story",
                    "icon": "⚔️",
                    "label": "[Act III 질서 루트] 위조 통행증 40장 압수 & 기습 저지",
                    "player_utterance": "창고의 위조 통행증 40장을 압수하겠소. 무모한 북부 기습을 멈추시오.",
                    "route": "beat",
                    "emotion": "분노 · 적대감",
                    "beat": "성채의 횡포라고 분노하며, 통행증을 빼앗기더라도 카르타의 반격은 끝나지 않는다고 으르렁거린다.",
                    "effects": {"clue": "clue_pier4_resolution", "aff_multi": [("silver_citadel", 25), ("shadow_guild", -30)], "branch": ("act3_pier_choice", "confiscate"), "act": 4, "advance_time": 1, "rumor": "pier4_confiscate"},
                },
                {
                    "action_id": "kael_ally",
                    "category": "story",
                    "icon": "🌑",
                    "label": "[Act III 혁명 루트] 위조 통행증 묵인 & 그림자 길드 동맹",
                    "player_utterance": "성채의 독점을 깨려는 길드의 뜻을 이해하오. 통행증은 눈감아 주겠소.",
                    "route": "beat",
                    "emotion": "묵직한 인정",
                    "beat": "짧게 고개를 끄덕이며, 네가 우리 편에 선 이상 길드도 끝까지 등 뒤를 지켜주겠다고 맹세한다.",
                    "effects": {"clue": "clue_pier4_resolution", "aff_multi": [("shadow_guild", 25), ("silver_citadel", -25)], "branch": ("act3_pier_choice", "ally"), "act": 4, "advance_time": 1, "rumor": "pier4_ally"},
                },
            ])
        cards.append({
            "action_id": "kael_supply_r4",
            "category": "attitude",
            "icon": "💨",
            "label": f"부두 비축 물자와 비밀 통로 개방 요청 (R4 호감도 {aff_total:+d}/+30)",
            "player_utterance": "부두 창고 비축 물자 일부와 안쪽 우회로를 빌려주시오.",
            "route": "beat",
            "emotion": "짧은 동의" if aff_total >= 30 else "냉혹한 거절",
            "beat": (
                "네가 길드에 진 빚과 공적이 있으니 잠깐 동안만 뒷길 초소 경비를 물려주겠다고 짧게 허락한다."
                if aff_total >= 30
                else "외부인에게 창고 곁을 내줄 순 없다며 단검을 고쳐 쥐고 당장 물러나라고 경고한다."
            ),
        })

    return cards
