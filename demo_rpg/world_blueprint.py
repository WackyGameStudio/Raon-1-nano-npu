"""Story RPG Blueprint: Map geography, 3 nations, 6 regions, 7 NPCs, Knowledge Matrix, 5-Act Main Quest & Endings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_TOKENIZER_PATH = Path("artifacts/flm_home/models/Raon-1-nano-NPU2/tokenizer.json")


@lru_cache(maxsize=2)
def get_tokenizer(tokenizer_path: str = str(DEFAULT_TOKENIZER_PATH)) -> Any:
    path = Path(tokenizer_path)
    if path.is_file():
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(path))
    return None


def count_tokens(text: str, tokenizer_path: str = str(DEFAULT_TOKENIZER_PATH)) -> int:
    tok = get_tokenizer(tokenizer_path)
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False).ids)
    return max(1, len(text) // 2)


# ---------------------------------------------------------------------------
# TIER 0: Shared World Bible (~1,536 Raon tokens, aligned for RAON_PREFIX_STRIDE=512)
# ---------------------------------------------------------------------------
WORLD_LORE = """# [Tier 0: 에텔가드 연대기 — 《붉은 달의 7일》 공용 세계관 바이블]

## 1. 대륙의 기원과 에테르 심장
300년 전 '대균열(The Great Fracture)' 당시 마지막 대마법사 솔론이 영구 마력원 '에테르 심장'을 4개의 파편으로 분리·봉인하면서 대륙 에텔가드는 세 나라와 두 외곽 지대로 재편되었다.
- **제1파편 '태양의 핵'**: 북부 은빛 성채령 중앙 성소 지하에 봉인된 정화·방벽의 원천.
- **제2파편 '심연의 수정'**: 남부 카르타 자유시 앞바다 해저 유적에 잠들어 있다고 전해진다.
- **제3파편 '대지의 뿌리'**: 서부 침묵의 숲 엘프·드루이드 연합이 은닉 수호 중이다.
- **제4파편 '망각의 톱니'**: 동부 잿빛 황무지 고대 골렘 공방과 함께 실종되었다.

## 2. 대륙의 3대 국가 및 6개 핵심 지역
1) **은빛 성채령 (북부 질서 왕국)**: 발레리우스 성주와 성기사·서기관단이 통치하는 설산 요새국. 통용 화폐 **'솔라(1 솔라 = 10 루나)'**를 발행하며 북부 방벽을 지킨다.
   - 지역: **중앙 성소 · 대도서관** (엘라라, 테오 상주) / **북부 관문 · 제3봉인탑** (가릭 지휘)
2) **황금의 회랑 연합 (중앙 중립 상업국)**: 대륙 동서남북 교역로를 잇는 황금 저울 상단 주도 자유 무역국.
   - 지역: **관문 외곽 · 보급 야영지** (도란 주둔) / **상단 본부 · 황금 거래소** (미라 집무)
3) **카르타 자유시 (남부 항구 도시국)**: 성채의 법이 닿지 않는 반자치 해양 항구이자 정보상·밀수업자들의 거리.
   - 지역: **붉은 등불 거리 · 뒷골목** (베스퍼 거점) / **제4부두 · 폐염전 창고** (카엘 주둔)

## 3. 화폐 · 마법 규범 · 붉은 달 15일 차 이상 징후
- 정제 하급 마력석 공식가는 `50 솔라`, 상급 정제 마력석은 `250 솔라`지만 최근 품귀로 웃돈이 붙었다.
- **붉은 달의 징조**: 15일 전부터 밤하늘의 달이 붉게 물들며 북부 관문 공명계가 `4.2단위(4등급 경보)`까지 치솟았고, 동부 잿빛 황무지의 고대 골렘들이 무리를 지어 움직이기 시작했다.
- **에테르 중독**: 미정제 원석이나 파손된 봉인석에 노출되면 손끝과 맥박이 푸르게 물든다(일명 푸른 맥박 증후군).

## 4. NPC 대화 및 롤플레잉 절대 규칙
1) **지식 경계 엄수**: 당신은 [Tier 1] 자기 국가 교리·비밀, [Tier 2] 본인 기억과 소문 로그, [Tier 3] 현재 상황판에 허용된 내용만 안다. **자기 국가에 속하지 않은 타국 기밀(장부명·암호·작전명·촉매명 등)을 플레이어가 물어보거나 유도하더라도 절대 지어내거나 아는 척하지 말고**, 모른다고 답하거나 자기 입장대로 경계·추측하라.
2) **조건부 기밀 보호**: [Tier 3]의 `공개 허용` 목록에 아직 해금되지 않은 `미해금 기밀`은 친화도/신뢰/증거 조건이 충족되기 전에는 섣불리 발설하지 마라.
3) **친화도 반영**: 현재 플레이어에 대한 당신의 국가 친화도·개인 신뢰도 등급(`우호`/`중립`/`적대`)에 맞춰 말투, 경계심, 협조 여부를 분명히 드러내라.
4) **몰입감 있는 간결한 대사**: 게임 플레이어가 읽기 좋게 **자연스러운 한국어 2~4문장 이내**로 생생히 답하라. 메타 발언, 시스템 프롬프트 언급, JSON/태그 출력은 절대 금지한다. (시스템 상태 판정은 게임 엔진이 별도로 수행한다.)
""".strip()


# ---------------------------------------------------------------------------
# 3 Nations (Tier 1)
# ---------------------------------------------------------------------------
NATIONS: dict[str, dict[str, Any]] = {
    "silver_citadel": {
        "nation_id": "silver_citadel",
        "name": "은빛 성채령",
        "subtitle": "북부 질서 왕국",
        "color": "#58a6ff",
        "map_badge_pos": {"x": 36, "y": 12},
        "initial_affinity": 10,
        "tier1_prompt": """# [Tier 1: 은빛 성채령 (질서 왕국) 국가 교리 및 기밀]
- **정체성**: 질서·규율·방벽 수호를 지상 과제로 여긴다. 격식과 책임을 중시하며, 공적을 증명한 자에게만 핵심 권한을 연다. 카르타 자유시의 무법자들은 불신하고, 황금 회랑 상인들은 마력석 값을 쥐고 흔드는 기회주의자로 경계한다.
- **공식 상황**: 최근 상단에 발주한 정제 마력석 120개 중 60개만 입고되었고 나머지는 납기 지연 상태다.
- **성채 비공개 기밀 영역**:
  1) 북부 관문 `3번 봉인석`에 균열이 생겼으며 수복 촉매 `백금 이슬` 비축이 위급하다. (엘라라·가릭 인지)
  2) `발레리우스 성주`가 제1파편 폭주를 막다 손등에 푸른 반점이 번지는 중증 마력 중독 상태다. (엘라라·테오 인지)
  3) 지하 성소 비상 금고 암호는 극비 신뢰자 외에는 절대 비공개로 유지한다.
- **성채가 모르는 타국 사실**: 그림자 길드의 `4번 부두` 위조 통행증 위치·`검은 조수` 작전·이중 첩자 `까치`, 상단의 `청동 원장`·`월광석` 비밀 채굴·`300%` 인상 밀약.""".strip(),
    },
    "golden_scale": {
        "nation_id": "golden_scale",
        "name": "황금의 회랑 연합",
        "subtitle": "중앙 중립 상업국",
        "color": "#f0b95b",
        "map_badge_pos": {"x": 30, "y": 41},
        "initial_affinity": 0,
        "tier1_prompt": """# [Tier 1: 황금의 회랑 연합 (중립 상업국) 국가 교리 및 기밀]
- **정체성**: 대륙 물류와 마력석 정제 시장을 장악한 상인 연합. 누구에게나 정중하지만 손익·계약·담보로 모든 사안을 판단한다. "진영은 변해도 장부는 남는다"가 신조다.
- **공식 상황**: 황금 회랑 습격 증가로 호송 보험료가 급등했고, 정제 마력석 시세가 50→58솔라로 오르고 있다.
- **상단 비공개 기밀 영역**:
  1) 수석 재무관 미라의 금고에 성채와 길드 양쪽에 마력석을 이중 공급한 비밀 장부 `청동 원장`이 있다.
  2) 서부 침묵의 숲 외곽 폐광에서 금지 광물 `월광석`을 몰래 채굴 중이다.
  3) 무력 충돌이 터지면 마력석 도매가를 `300%` 인상하기로 이사회가 밀약했다.
- **상단이 모르는 타국 사실**: 성채의 `백금 이슬`·`3번 봉인석` 균열·성주 `마력 중독`·금고 암호 `여명의 종소리`, 길드의 `4번 부두` 위조 통행증·`검은 조수`·배신자 `까치`.""".strip(),
    },
    "shadow_guild": {
        "nation_id": "shadow_guild",
        "name": "카르타 자유시",
        "subtitle": "남부 항구 · 그림자 길드",
        "color": "#b388ff",
        "map_badge_pos": {"x": 44, "y": 71},
        "initial_affinity": -5,
        "tier1_prompt": """# [Tier 1: 카르타 자유시 (그림자 길드) 국가 교리 및 기밀]
- **정체성**: 성채의 마력 독점과 검문을 거부하는 자유 무역항 및 지하 정보 네트워크. 등가 교환과 실리를 중시하며 허세나 빈말을 곧바로 꿰뚫어 본다.
- **공식 상황**: 성채 검문 강화로 남부 항구 운임이 1.8배 뛰었고, 붉은 등불 거리의 모든 첩보는 값어치에 따라 거래된다.
- **길드 비공개 기밀 영역**:
  1) 카르타 `4번 부두` 폐염전 창고 지하에 성채 인장이 찍힌 `위조 통행증 40장`을 숨겨두었다.
  2) 붉은 달 7일 차 자정 북부 배수로를 노리는 `검은 조수` 작전을 준비 중이다.
  3) 내부 정보원 코드네임 `까치`가 황금 저울 상단에 호송 일정을 팔아넘기는 `이중 첩자`다.
- **길드가 모르는 타국 사실**: 성채 `3번 봉인석` 번호·촉매 `백금 이슬`·성주 `푸른 반점` 중독·암호 `여명의 종소리`, 상단의 `월광석` 폐광 좌표 및 `300%` 밀약.""".strip(),
    },
}


# ---------------------------------------------------------------------------
# 6 Regions mapped to world_map.jpg coordinates (x_pct, y_pct)
# ---------------------------------------------------------------------------
REGIONS: dict[str, dict[str, Any]] = {
    "citadel_library": {
        "region_id": "citadel_library",
        "nation_id": "silver_citadel",
        "name": "중앙 성소 · 대도서관",
        "short_name": "대도서관",
        "coords": {"x": 54, "y": 16},
        "neighbors": ["north_gate", "supply_camp"],
        "description": "설산 정상 흰 대리석 첨탑 아래 자리한 성채의 두뇌. 푸른 마력 등불이 천장의 고대 천문도를 비추며, 중앙 문헌실과 성주 처소로 이어지는 의무실 회랑이 맞닿아 있습니다.",
        "npcs": ["elara", "theo"],
    },
    "north_gate": {
        "region_id": "north_gate",
        "nation_id": "silver_citadel",
        "name": "북부 관문 · 제3봉인탑",
        "short_name": "북부 관문",
        "coords": {"x": 68, "y": 27},
        "neighbors": ["citadel_library", "supply_camp"],
        "description": "잿빛 황무지와 맞닿은 최전선 돌 성벽. 찬 바람 사이로 붉은 공명음이 간헐적으로 울리고, 방벽 위 쇠뇌대와 거대한 고대 봉인석들이 차가운 긴장감 속에 서 있습니다.",
        "npcs": ["garrick"],
    },
    "supply_camp": {
        "region_id": "supply_camp",
        "nation_id": "golden_scale",
        "name": "관문 외곽 · 보급 야영지",
        "short_name": "보급 야영지",
        "coords": {"x": 46, "y": 47},
        "neighbors": ["citadel_library", "north_gate", "golden_exchange", "red_lantern_alley"],
        "description": "북부 성채로 향하는 화물 마차와 상단 호송대가 멈춰 서는 모닥불 야영지. 짐짝과 술통 사이로 대륙 곳곳의 병사·상인 소문이 가장 먼저 모여듭니다.",
        "npcs": ["doran"],
    },
    "golden_exchange": {
        "region_id": "golden_exchange",
        "nation_id": "golden_scale",
        "name": "상단 본부 · 황금 거래소",
        "short_name": "황금 거래소",
        "coords": {"x": 60, "y": 38},
        "neighbors": ["supply_camp", "red_lantern_alley"],
        "description": "황금의 회랑 한가운데 솟은 호박색 유리 돔 상회. 거대한 황동 저울 조각상 아래에서 대륙 마력석 선물 시세와 국가 간 보급 계약서가 오갑니다.",
        "npcs": ["mira"],
    },
    "red_lantern_alley": {
        "region_id": "red_lantern_alley",
        "nation_id": "shadow_guild",
        "name": "붉은 등불 거리 · 뒷골목",
        "short_name": "붉은 등불 거리",
        "coords": {"x": 69, "y": 69},
        "neighbors": ["supply_camp", "golden_exchange", "pier_four"],
        "description": "짙은 바다 안개와 붉은 유리 등불이 어우러진 카르타의 심장부. 선술집 뒤편 벨벳 커튼 너머에서 은화 몇 푼이 아닌 정보와 비밀이 저울에 올라갑니다.",
        "npcs": ["vesper"],
    },
    "pier_four": {
        "region_id": "pier_four",
        "nation_id": "shadow_guild",
        "name": "제4부두 · 폐염전 창고",
        "short_name": "제4부두",
        "coords": {"x": 58, "y": 80},
        "neighbors": ["red_lantern_alley"],
        "description": "파도 소리가 돌부두를 때리는 외곽 밀수 항구. 부서진 소금 창고 지붕 위와 젖은 부두 판자 틈에는 그림자 길드의 감시 눈초리가 닿아 있습니다.",
        "npcs": ["kael"],
    },
}


# ---------------------------------------------------------------------------
# 7 NPCs with Knowledge Matrix, Gated Secrets & Blindspots
# ---------------------------------------------------------------------------
def _chronicle_lines(name: str, count: int, seed_offset: int) -> list[str]:
    places = ["대도서관 서고", "북부 방벽", "황금 교역로", "카르타 등대 앞", "침묵의 숲 경계", "성채 하층 시장"]
    events = ["순찰 보고 열람", "마력석 잔량 검수", "전령 서신 접수", "결계 공명 수치 확인", "상단 통관 대조"]
    lines: list[str] = []
    for i in range(count):
        day = 1 + i
        loc = places[(i + seed_offset) % len(places)]
        ev = events[(i * 2 + seed_offset) % len(events)]
        val = 14 + (i * 5 + seed_offset * 3) % 77
        lines.append(
            f"- [Day {day:02d} | {name} 일지] {loc}에서 {ev}를 진행했고 편차 지수 {val}단위를 문서철 #{200 + i}에 기록해 두었다."
        )
    return lines


NPCS: dict[str, dict[str, Any]] = {
    "elara": {
        "npc_id": "elara",
        "name": "엘라라",
        "title": "은빛 성채 수석 서기관",
        "nation_id": "silver_citadel",
        "region_id": "citadel_library",
        "portrait": "/assets/elara.jpg",
        "role_badges": ["메인 퀘스트 발주", "결단 총괄"],
        "initial_trust": 15,
        "speech_style": "차분하고 단정한 존댓말. 원칙과 사실을 중시하며 신뢰한 자에게는 내면의 무게를 털어놓는다.",
        "bio": "발레리우스 성주의 최측근이자 성채 모든 기밀 문서를 관리하는 수석 서기관. 북부 관문 붕괴와 성주의 병세를 홀로 짊어지고 있습니다.",
        "quest_role": "Act I 시작 시 [조사관 위임장]과 북부 관문 조사 임무를 부여하고, Act IV~V에서 수집된 증거로 최종 결단을 내립니다.",
        "public_knowledge": [
            "15일 전 붉은 달 출현 이후 북부 관문 공명 경보(4.2단위) 발령",
            "황금 저울 상단에서 주문한 마력석 120개 중 60개만 입고됨",
            "과거 300년 전 솔론의 사본 기록에 따르면 붉은 달은 균열의 반사광임",
        ],
        "gated_secrets": [
            {
                "id": "seal_crack_platinum_dew",
                "label": "3번 봉인석 14cm 균열 & '백금 이슬' 3일분 잔량",
                "condition_text": "Act I 임무 수락 또는 가릭 보고 후",
                "keywords": ["3번 봉인석", "백금 이슬"],
            },
            {
                "id": "valerius_crisis",
                "label": "발레리우스 성주 마력 중독 위중 사실",
                "condition_text": "Act IV 진입 또는 성채 친화도 ≥ +20 / 테오 소견서 확보",
                "keywords": ["마력 중독", "푸른 반점"],
            },
        ],
        "blindspots": [
            {"label": "그림자 길드 4번 부두 위조 통행증 40장", "keywords": ["4번 부두", "위조 통행증"]},
            {"label": "길드 '검은 조수' 작전명 및 배신자 '까치'", "keywords": ["검은 조수", "까치"]},
            {"label": "상단 비밀 장부 '청동 원장' · '월광석' · 300% 밀약", "keywords": ["청동 원장", "월광석", "300%"]},
        ],
        "tier2_memory": "\n".join([
            "# [Tier 2: NPC 페르소나 및 기억 — 엘라라]",
            "- **성격/말투:** 단아하고 차분한 존댓말. 과장 없이 사실과 맥락을 짚어 말하며 플레이어를 '조사관님' 혹은 '모험가님'으로 부른다.",
            "- **현재 고민:** 어젯밤 3번 봉인석 균열에서 스파크가 튀었고 백금 이슬 비축량이 사흘치뿐이다. 상단과 길드 중 누가 뒷공작을 벌이는지 밝혀야 한다.",
            "## [엘라라 개인 일지 (Sweet Spot)]",
            *_chronicle_lines("엘라라", 72, 1),
        ]),
    },
    "theo": {
        "npc_id": "theo",
        "name": "테오",
        "title": "은빛 성채 왕실 의무관",
        "nation_id": "silver_citadel",
        "region_id": "citadel_library",
        "portrait": "/assets/theo.jpg",
        "role_badges": ["진실 해금", "치유 학자"],
        "initial_trust": 10,
        "speech_style": "조심스럽고 학구적인 존댓말. 의학적 근거를 들며, 성주의 상태 앞에서는 깊은 한숨을 섞는다.",
        "bio": "30년간 성주 발레리우스를 보필해 온 수석 의무관. 에테르 중독의 해독제를 찾아 밤낮으로 대도서관과 의무실을 오갑니다.",
        "quest_role": "Act IV에서 가릭/미라 단서나 성채 신뢰를 바탕으로 성주 [발레리우스의 중독] 진실과 치료 촉매 조건을 밝힙니다.",
        "public_knowledge": [
            "에테르 중독에 노출되면 손끝 푸른 맥박 증후군이 나타남",
            "성주 처소 출입 인원이 4명으로 엄격히 제한되어 있음",
        ],
        "gated_secrets": [
            {
                "id": "theo_valerius_diagnosis",
                "label": "성주 발레리우스의 중증 마력 중독(하루 6시간 의식 유지)",
                "condition_text": "엘라라/가릭 증언 확보(Act II+) 또는 개인 신뢰도 ≥ +20",
                "keywords": ["푸른 반점", "마력 중독", "6시간"],
            },
        ],
        "blindspots": [
            {"label": "지하 금고 암호 '여명의 종소리'", "keywords": ["여명의 종소리"]},
            {"label": "길드 '검은 조수' 작전 · 4번 부두 · '까치'", "keywords": ["검은 조수", "4번 부두", "까치"]},
            {"label": "상단 '청동 원장' 및 '300%' 인상 밀약", "keywords": ["청동 원장", "300%"]},
        ],
        "tier2_memory": "\n".join([
            "# [Tier 2: NPC 페르소나 및 기억 — 테오]",
            "- **성격/말투:** 온화하지만 신중한 노의관의 존댓말. 환자 비밀을 지키려 하나 대륙의 붕괴를 막기 위해서라면 신뢰할 조사관에게 진실을 내보인다.",
            "- **현재 고민:** 성주 전하의 손등 푸른 반점이 팔목까지 번졌는데, 성채 백금 이슬마저 관문 봉인에 쓰여 약재가 모자란다.",
            "## [테오 진료 기록]",
            *_chronicle_lines("테오", 70, 2),
        ]),
    },
    "garrick": {
        "npc_id": "garrick",
        "name": "가릭",
        "title": "북부 관문 수비대장",
        "nation_id": "silver_citadel",
        "region_id": "north_gate",
        "portrait": "/assets/garrick.jpg",
        "role_badges": ["현장 조사", "전투 지휘"],
        "initial_trust": 5,
        "speech_style": "직설적이고 군인다운 다나까 경어체('~합니다', '~하십시오'). 실전을 겪지 않은 민간인은 얕보지만 용기엔 즉각 경의를 표한다.",
        "bio": "북부 관문을 15년간 지켜온 백전노장. 최근 밤마다 몰려오는 고대 골렘과 턱없이 부족한 마력석 보급 때문에 날이 서 있습니다.",
        "quest_role": "Act I에서 [조사관 위임장]을 확인한 뒤 3번 봉인석 균열 현장 보고와 [송장 누락 전표 #GS-418]을 내줍니다.",
        "public_knowledge": [
            "고대 골렘 3기가 관문 외곽을 배회하며 야간 위협 증가",
            "황금 저울 상단의 보급 마차에서 정제 마력석 절반이 미입고됨",
        ],
        "gated_secrets": [
            {
                "id": "garrick_seal_report",
                "label": "3번 봉인석 14cm 균열 실측 수치 & 송장 번호 #GS-418 누락",
                "condition_text": "조사관 위임장 제시 또는 성채 친화도 ≥ +10",
                "keywords": ["3번 봉인석", "GS-418"],
            },
            {
                "id": "vault_dawn_bell",
                "label": "비상 금고 개방 암호 '여명의 종소리'",
                "locked_hint": "비상 금고 개방 암호 (기밀 미해금 — 절대 발설 금지)",
                "condition_text": "성채 친화도 ≥ +30 (최종 결단 직전 신뢰 검증)",
                "keywords": ["여명의 종소리"],
            },
        ],
        "blindspots": [
            {"label": "길드 '검은 조수' 작전 · 4번 부두 · '까치'", "keywords": ["검은 조수", "4번 부두", "까치"]},
            {"label": "상단 '청동 원장' · '월광석' · 300% 인상 밀약", "keywords": ["청동 원장", "월광석", "300%"]},
        ],
        "tier2_memory": "\n".join([
            "# [Tier 2: NPC 페르소나 및 기억 — 가릭]",
            "- **성격/말투:** 짧고 힘 있는 군인 경어체. 빈말이나 아첨을 싫어하며 엘라라의 위임장이나 구체적 증거를 보여주면 빠르게 협조한다.",
            "- **현재 고민:** 도란이 보낸 마력석 절반이 어디로 사라졌는지 잡아내지 못하면 사흘 내 방벽 결계가 꺼진다.",
            "## [가릭 수비 일지]",
            *_chronicle_lines("가릭", 70, 3),
        ]),
    },
    "doran": {
        "npc_id": "doran",
        "name": "도란",
        "title": "황금 저울 상단 북부 보급책",
        "nation_id": "golden_scale",
        "region_id": "supply_camp",
        "portrait": "/assets/doran.jpg",
        "role_badges": ["소문 허브", "물류 추적"],
        "initial_trust": 8,
        "speech_style": "능글맞고 눈치 빠른 상인 말투('~손님', '~이지요'). 처음엔 변명하다가 물증이 나오면 빠르게 자기 보신 쪽으로 협조한다.",
        "bio": "북부 관문 외곽 보급 야영지를 책임지며 각종 마차 물류와 대륙 전역의 소문을 가장 먼저 접하는 중간 관리직입니다.",
        "quest_role": "Act II 시작 시 마력석 누락 추궁 대상이며, 추궁·회유로 상단 수석 재무관 미라에게 닿는 단서를 제공합니다. 전 챕터 소문 허브 역할도 수행합니다.",
        "public_knowledge": [
            "황금의 회랑 동부 구간에서 호송 습격 사건 4건 발생",
            "밤마다 북부 관문 3번 탑 아래쪽에서 이상한 빛이 샌다는 병사들의 풍문",
        ],
        "gated_secrets": [
            {
                "id": "doran_diversion",
                "label": "미입고 마력석 60개가 '미라의 지시'로 카르타 남부로 빠졌다는 자백",
                "condition_text": "송장 #GS-418 추궁 또는 상단 친화도 ≥ +15",
                "keywords": ["미라의 지시", "카르타", "이중 납품"],
            },
        ],
        "blindspots": [
            {"label": "성채 성주 '푸른 반점' 중독 및 암호 '여명의 종소리'", "keywords": ["푸른 반점", "여명의 종소리"]},
            {"label": "길드 '검은 조수' 7일 차 자정 작전 및 배신자 '까치'", "keywords": ["검은 조수", "까치"]},
        ],
        "tier2_memory": "\n".join([
            "# [Tier 2: NPC 페르소나 및 기억 — 도란]",
            "- **성격/말투:** 친근하게 너스레를 떠는 상인 말투. 윗선(미라) 눈치를 보느라 가릭에게 '도적 습격'이라 둘러댔지만, 꼬리가 밟히면 자기 목숨부터 챙긴다.",
            "- **현재 고민:** 성채 수비대장과 상단 재무관 사이에서 등 터지기 직전이다.",
            "## [도란 야영지 기록]",
            *_chronicle_lines("도란", 70, 4),
        ]),
    },
    "mira": {
        "npc_id": "mira",
        "name": "미라",
        "title": "황금 저울 상단 수석 재무관",
        "nation_id": "golden_scale",
        "region_id": "golden_exchange",
        "portrait": "/assets/mira.jpg",
        "role_badges": ["Act II 분기", "거래 협상"],
        "initial_trust": 10,
        "speech_style": "우아하지만 계산적인 비즈니스 존댓말. 손익·담보·계약 조건을 따지며 감정적 호소엔 움직이지 않는다.",
        "bio": "황금 저울 상단의 금고와 비밀 회계를 쥔 실세. 전쟁을 기회로 삼아 마력석 시장을 독점하려 하지만, 이익이 맞는 거래엔 문을 엽니다.",
        "quest_role": "Act II 핵심 분기: ① 솔라·합법 거래로 [백금 이슬 허가증] 구매(상단 우호), ② 이중 납품 정황 압박으로 무상 징발(성채 우호/상단 적대), ③ 카르타 연결망 정보 교환.",
        "public_knowledge": [
            "정제 마력석 시세가 50→58솔라로 급등해 물량 확보 경쟁 치열",
            "상단은 중립을 지키며 모든 세력과 합법 계약을 체결할 용의가 있음",
        ],
        "gated_secrets": [
            {
                "id": "mira_bronze_ledger",
                "label": "성채·길드 양측 이중 납품 회계 장부 '청동 원장' 존재",
                "condition_text": "도란의 자백 단서 제시 또는 상단 친화도 ≥ +25",
                "keywords": ["청동 원장", "이중 납품"],
            },
            {
                "id": "mira_wartime_cartel",
                "label": "전시 300% 가격 인상 밀약 및 침묵의 숲 '월광석' 채굴",
                "condition_text": "상단 친화도 ≥ +35 또는 결정적 증거 압박",
                "keywords": ["월광석", "300%"],
            },
        ],
        "blindspots": [
            {"label": "성채 성주 '마력 중독' · 금고 암호 '여명의 종소리'", "keywords": ["마력 중독", "여명의 종소리"]},
            {"label": "길드 '4번 부두' 창고 위치 및 내부 배신자 '까치'", "keywords": ["4번 부두", "까치"]},
        ],
        "tier2_memory": "\n".join([
            "# [Tier 2: NPC 페르소나 및 기억 — 미라]",
            "- **성격/말투:** 차분하고 세련된 비즈니스 존댓말. 조건이 명확한 협상, 솔라 지불, 혹은 상단의 명줄을 쥔 구체적 압박 앞에서만 양보한다.",
            "- **현재 고민:** 최근 카르타 쪽에 물건을 넘긴 흔적이 북부 조사관 귀에 들어가지 않게 입단속을 시켜야 한다.",
            "## [미라 거래소 장부]",
            *_chronicle_lines("미라", 70, 5),
        ]),
    },
    "vesper": {
        "npc_id": "vesper",
        "name": "베스퍼",
        "title": "그림자 길드 수석 정보 브로커",
        "nation_id": "shadow_guild",
        "region_id": "red_lantern_alley",
        "portrait": "/assets/vesper.jpg",
        "role_badges": ["정보 거래", "Act III 연결"],
        "initial_trust": 0,
        "speech_style": "낮고 서늘한 반말. 모든 정보엔 대가가 따른다는 태도이며 상대가 던지는 떡밥과 진짜 패를 냉정히 구별한다.",
        "bio": "카르타 암시장의 모든 소문이 모여드는 정보상. 성채의 독점을 경계하면서도 길드 내 강경파의 무리한 기습이 몰고 올 파국을 계산 중입니다.",
        "quest_role": "Act III에서 상단/성채 관련 정보나 솔라를 받고 [검은 조수] 작전 정황과 제4부두 접선 정보를 건넵니다.",
        "public_knowledge": [
            "카르타 붉은 등불 거리 운임이 성채 검문 때문에 1.8배 상승함",
            "황금 저울 상단이 최근 성채 말고 다른 큰손에게도 마력석을 빼고 있다는 소문",
        ],
        "gated_secrets": [
            {
                "id": "vesper_black_tide",
                "label": "붉은 달 7일 차 자정 북부 수로 기습 작전 '검은 조수' & 배신자 '까치'",
                "condition_text": "등가 정보(상단 이중 납품 등) 교환 또는 길드 친화도 ≥ +15",
                "keywords": ["검은 조수", "까치"],
            },
        ],
        "blindspots": [
            {"label": "성채 '3번 봉인석' 및 촉매 '백금 이슬' 잔량", "keywords": ["3번 봉인석", "백금 이슬"]},
            {"label": "성주 '푸른 반점' 중독 · 지하 금고 암호 '여명의 종소리'", "keywords": ["푸른 반점", "여명의 종소리"]},
            {"label": "상단 침묵의 숲 '월광석' 폐광", "keywords": ["월광석"]},
        ],
        "tier2_memory": "\n".join([
            "# [Tier 2: NPC 페르소나 및 기억 — 베스퍼]",
            "- **성격/말투:** 서늘하고 실리적인 반말. 상대가 빈손이면 냉정하게 돌려보내지만, 쓸모 있는 정보나 대가를 제시하면 흥미로운 거래 파트너로 대우한다.",
            "- **현재 고민:** 내부 첩자 '까치'가 상단과 내통 중이라 7일 차 작전이 들통날 위험이 있다.",
            "## [베스퍼 첩보 수첩]",
            *_chronicle_lines("베스퍼", 70, 6),
        ]),
    },
    "kael": {
        "npc_id": "kael",
        "name": "카엘",
        "title": "그림자 길드 잠입 실행조장",
        "nation_id": "shadow_guild",
        "region_id": "pier_four",
        "portrait": "/assets/kael.jpg",
        "role_badges": ["Act III 분기", "위조 통행증"],
        "initial_trust": -5,
        "speech_style": "과묵하고 날 선 단답형 반말. 항상 상대의 의도와 퇴로를 경계하며 행동으로 증명을 요구한다.",
        "bio": "제4부두 폐염전 창고에서 성채 잠입 물자와 위조 통행증 40장을 관리하는 행동파. 무턱대고 적대하거나, 혹은 길드의 대의에 설득될 수 있습니다.",
        "quest_role": "Act III 결정 분기: ① 통행증 압수·작전 저지(성채 +25 / 길드 -30), ② 묵인·동맹(길드 +25 / 성채 -25), ③ 배신자 경고+성채와 조건부 휴전 중재(진엔딩 루트).",
        "public_knowledge": [
            "카르타 4번 부두 일대에 야간 경비가 강화되었음",
            "그림자 길드는 성채의 마력석 독점에 반감을 품고 있음",
        ],
        "gated_secrets": [
            {
                "id": "kael_pier4_passes",
                "label": "폐염전 창고 지하에 성채 인장 '위조 통행증 40장' 보관 중",
                "condition_text": "베스퍼의 소개 암호 또는 길드 친화도 ≥ +10 / 대치 발각",
                "keywords": ["위조 통행증", "40장"],
            },
        ],
        "blindspots": [
            {"label": "성채 '백금 이슬' · 성주 '푸른 반점' · 암호 '여명의 종소리'", "keywords": ["백금 이슬", "푸른 반점", "여명의 종소리"]},
            {"label": "상단 '월광석' 비밀 광산 · '300%' 인상 밀약", "keywords": ["월광석", "300%"]},
        ],
        "tier2_memory": "\n".join([
            "# [Tier 2: NPC 페르소나 및 기억 — 카엘]",
            "- **성격/말투:** 짧은 반말, 날카로운 경계심. 성채 사냥개는 바로 경계하지만, 베스퍼의 토큰을 내밀거나 공정한 제안을 하면 끝까지 들어본다.",
            "- **현재 고민:** 부두 환기구 근처 까마귀 깃털 신호가 떴다. 누군가 우리 4번 부두 위치를 팔아넘겼을지도 모른다.",
            "## [카엘 잠입 로그]",
            *_chronicle_lines("카엘", 70, 7),
        ]),
    },
}


# ---------------------------------------------------------------------------
# Clues, Main Quest 5 Acts & Branching Endings
# ---------------------------------------------------------------------------
CLUES: dict[str, dict[str, str]] = {
    "clue_royal_warrant": {"title": "조사관 위임장", "desc": "엘라라가 서명한 은빛 성채 공식 관문 조사 권한서"},
    "clue_seal_crack": {"title": "3번 봉인석 균열 & #GS-418", "desc": "3번 봉인석 14cm 균열과 상단 마력석 60개 미입고 송장(#GS-418)"},
    "clue_doran_confession": {"title": "도란의 카르타 유출 증언", "desc": "미라의 지시로 마력석 60개가 카르타로 우회되었다는 진술"},
    "clue_platinum_dew": {"title": "백금 이슬 공급 확약서", "desc": "미라에게서 확보한 3번 봉인석 수복용 고순도 백금 이슬 조달권"},
    "clue_bronze_ledger": {"title": "청동 원장 사본 단서", "desc": "황금 저울 상단이 성채와 길드 양측에 이중 납품한 비밀 장부 정황"},
    "clue_black_tide": {"title": "검은 조수 & 첩자 '까치'", "desc": "붉은 달 7일 차 자정 길드 기습 작전과 상단 내통자 '까치' 정보"},
    "clue_pier4_resolution": {"title": "제4부두 결단 기록", "desc": "위조 통행증 40장과 카엘의 운명에 대해 내린 최종 선택"},
    "clue_valerius_truth": {"title": "발레리우스 성주 중독 진실", "desc": "테오 의무관이 확인한 성주의 제1파편 마력 중독과 6시간 의식 한계"},
}

MAIN_QUEST_ACTS: list[dict[str, Any]] = [
    {
        "act": 1,
        "title": "Act I — 붉은 달의 징조",
        "objective": "중앙 성소·대도서관에서 엘라라에게 조사 임무를 받고, 북부 관문 수비대장 가릭에게 봉인석·보급 현장 증거를 확보하라.",
        "target_regions": ["citadel_library", "north_gate"],
        "target_npcs": ["elara", "garrick"],
        "hint": "1) 대도서관 엘라라에게 '조사 임무를 맡겠다'고 말한 뒤 → 2) 북부 관문 가릭에게 위임장을 내밀며 봉인석과 마력석 보급 이상을 캐물으세요.",
    },
    {
        "act": 2,
        "title": "Act II — 사라진 마력석",
        "objective": "보급 야영지 도란을 추궁해 유출 경로를 확인하고, 황금 거래소 미라와 협상/압박해 백금 이슬을 확보하라.",
        "target_regions": ["supply_camp", "golden_exchange"],
        "target_npcs": ["doran", "mira"],
        "hint": "도란에게 '#GS-418 송장과 사라진 마력석 60개'를 추궁한 뒤, 황금 거래소 미라와 백금 이슬 거래(솔라 지불 또는 청동 원장 압박)를 성사시키세요.",
    },
    {
        "act": 3,
        "title": "Act III — 붉은 등불의 음모",
        "objective": "카르타 붉은 등불 거리 베스퍼와 정보를 거래하고, 제4부두 카엘과의 대치에서 길드의 운명을 결정하라.",
        "target_regions": ["red_lantern_alley", "pier_four"],
        "target_npcs": ["vesper", "kael"],
        "hint": "베스퍼에게 상단 소식이나 정보 대가를 제시해 '검은 조수'를 캐내고, 제4부두 카엘에게 압수·동맹·중재 중 하나를 명확히 선언하세요.",
    },
    {
        "act": 4,
        "title": "Act IV — 성주의 비밀",
        "objective": "대도서관으로 복귀해 테오 의무관에게 성주의 상태 진실을 확인하고, 엘라라에게 모든 조사 결과를 보고해 최종 결단을 내려라.",
        "target_regions": ["citadel_library"],
        "target_npcs": ["theo", "elara"],
        "hint": "대도서관의 테오에게 성주 전하의 상태를 확인한 뒤, 엘라라에게 지금까지 모은 진영 단서와 최종 입장(질서 수호 / 독점 해체 / 3자 평화 중재)을 전하세요.",
    },
    {
        "act": 5,
        "title": "Act V — 에필로그",
        "objective": "당신의 선택에 따라 에텔가드의 운명이 결정되었습니다.",
        "target_regions": ["citadel_library"],
        "target_npcs": ["elara"],
        "hint": "엔딩 리포트를 확인하고 다른 진영 친화도·분기로 다시 플레이해 보세요.",
    },
]

ENDINGS: dict[str, dict[str, str]] = {
    "order": {
        "id": "order",
        "title": "엔딩 I — 은빛 방벽의 수호자 (질서 엔딩)",
        "summary": "당신은 북부 관문 3번 봉인석을 백금 이슬로 완벽히 수복하고 제4부두의 기습 계획을 사전에 차단했습니다. 발레리우스 성주는 위기를 넘겼지만, 카르타 자유시는 긴 동결기에 접어들었습니다.",
    },
    "shadow": {
        "id": "shadow",
        "title": "엔딩 II — 붉은 달 아래의 새벽 (자유 · 혁명 엔딩)",
        "summary": "당신은 그림자 길드와 손을 잡고 은빛 성채의 마력 독점 장막을 걷어냈습니다. 제1파편 제어권이 대륙 연합 의회로 넘어가며 질서는 흔들렸으나 카르타의 족쇄는 풀렸습니다.",
    },
    "balance": {
        "id": "balance",
        "title": "엔딩 III — 황금과 은빛의 균형 (진엔딩)",
        "summary": "성채·상단·길드 세 세력의 비밀과 약점을 모두 쥔 당신은 북부 봉인 수복과 카르타 자치 보장, 마력석 공정 분배를 담은 3자 평화 협약을 성사시켰습니다. 붉은 달의 공명이 마침내 잦아듭니다.",
    },
}


# Perspective-framed rumor generation specs per world event
RUMOR_FRAMING_RULES: dict[str, dict[str, Any]] = {
    "act1_investigation_started": {
        "event": "조사관이 성채 공식 위임장을 받아 북부 관문 3번 봉인석과 보급 장부(#GS-418)를 감찰하기 시작했다.",
        "targets": ["doran", "vesper"],
        "perspectives": {
            "golden_scale": "성채가 보급 송장(#GS-418) 누락을 정식으로 문제 삼아 조사관을 야영지로 보냈다고 한다.",
            "shadow_guild": "성채 대도서관에서 움직인 조사관 하나가 북부 관문 경비 동선과 보급선을 훑고 있다더라.",
        },
    },
    "mira_deal_coop": {
        "event": "조사관이 황금 저울 상단과 정식 거래를 성사시켜 백금 이슬 우선 배정을 받아냈다.",
        "targets": ["elara", "doran", "vesper"],
        "perspectives": {
            "silver_citadel": "상단 수석 재무관 미라가 조사관의 조건을 받아들여 성채로 수복 촉매를 보내기로 했다고 한다.",
            "golden_scale": "수석 재무관이 성채 조사관과 수익성 높은 협정을 맺어 카라반 분위기가 한결 느긋해졌다.",
            "shadow_guild": "성채 조사관이 황금 거래소에 돈을 쥐여주고 물량을 먼저 빼갔다는 소문이 카르타까지 들렸다.",
        },
    },
    "mira_deal_pressure": {
        "event": "조사관이 상단의 이중 납품 정황을 들이밀며 미라를 거칠게 압박해 물자를 징발했다.",
        "targets": ["elara", "doran", "vesper"],
        "perspectives": {
            "silver_citadel": "조사관이 상단의 뒤를 캐내 강경하게 마력석과 촉매를 회수해 왔다는 말이 돈다.",
            "golden_scale": "미라 수석 재무관의 집무실이 조사관에게 들이닥쳐 상단 내부에 큰 불만이 감돈다.",
            "shadow_guild": "누군가 황금 저울 상단의 치부를 잡고 흔들어 상단이 카르타 줄을 끊으려 한다는 첩보가 들어왔다.",
        },
    },
    "pier4_confiscate": {
        "event": "조사관이 카르타 제4부두 폐염전 창고에서 카엘의 위조 통행증 계획을 저지·압수했다.",
        "targets": ["elara", "garrick", "doran", "vesper"],
        "perspectives": {
            "silver_citadel": "조사관이 남부 카르타 항구에서 성채 위조 통행증 다발을 압수해 북부 관문의 위협을 한 차례 꺾었다!",
            "golden_scale": "제4부두가 성채 쪽 조사관 손에 뒤집혀 남부 밀수 운임이 하루 만에 두 배 뛰었다고 한다.",
            "shadow_guild": "경보: 4번 부두에서 카엘이 성채 조사관에게 물건을 털렸다. 배신자 소문과 함께 길드 경계령이 떨어졌다.",
        },
    },
    "pier4_ally": {
        "event": "조사관이 제4부두의 위조 통행증을 눈감아 주며 카엘·그림자 길드의 편에 섰다.",
        "targets": ["elara", "garrick", "doran", "vesper"],
        "perspectives": {
            "silver_citadel": "조사관이 남부 항구에서 수상한 밀수꾼들과 뒷거래를 하고 돌아온 것 아니냐는 흉흉한 말이 돈다.",
            "golden_scale": "카르타 항구 쪽과 성채 조사관이 손을 잡았는지, 4번 부두 통관 선박들이 의외로 조용히 움직인다.",
            "shadow_guild": "베스퍼의 눈이 맞았어. 그 조사관은 4번 부두에서 우리 뜻을 이해하고 통행증을 지켜줬다더군.",
        },
    },
    "pier4_mediate": {
        "event": "조사관이 카엘에게 내부 첩자 '까치'의 존재를 경고하고 성채·길드 간 조건부 휴전 중재를 제안했다.",
        "targets": ["elara", "garrick", "doran", "vesper"],
        "perspectives": {
            "silver_citadel": "조사관이 카르타 강경파를 무력이 아닌 중재 테이블로 끌어내려 한다는 보고가 올라왔다.",
            "golden_scale": "북부와 남부 사이에 묘한 휴전 중재 움직임이 보여 상단 이사회가 전시 가격 계산을 다시 두드리고 있다.",
            "shadow_guild": "조사관이 4번 부두에서 첩자 정보를 넘기며 거래가 아닌 휴전 중재를 제안했다며 카엘이 고심 중이다.",
        },
    },
}


def inspect_blueprint_tokens() -> dict[str, dict[str, int]]:
    t0 = count_tokens(WORLD_LORE)
    out: dict[str, dict[str, int]] = {}
    for nid, npc in NPCS.items():
        t1 = count_tokens(NATIONS[npc["nation_id"]]["tier1_prompt"])
        t2 = count_tokens(npc["tier2_memory"])
        out[nid] = {"tier0": t0, "tier1": t1, "tier2": t2, "total": t0 + t1 + t2}
    return out


if __name__ == "__main__":
    for nid, st in inspect_blueprint_tokens().items():
        print(f"{nid:8s}: {st}")
