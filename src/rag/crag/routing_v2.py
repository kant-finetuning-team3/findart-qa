"""발행사 카탈로그 검증, 오타·약칭 보정, 멀티턴 슬롯 상속 및 이중 모드 라우팅 모듈."""

from __future__ import annotations

import re
from typing import Any

from src.rag.crag.structure_db import (
    ACRONYM_RE,
    VERIFIED_ALIASES,
    StructureCatalog,
)
from src.rag.parsing import detect_filter_company

_FOLLOWUP_RE = re.compile(
    r"^(?:그럼|그러면|거기|그\s*회사|이\s*회사|전기[는도]|전년[은도]|같은\s*(?:기준|사업부문|공시)|제\d+기)"
)
_HISTORY_REF_RE = re.compile(
    r"(?:아까|앞서|이전\s*턴|\d+\s*턴|처음\s*(?:질문|답|봤던)|방금\s*전\s*것과|비교해서)"
)
_REDISPLAY_RE = re.compile(
    r"^(?:방금|이전|직전|그|같은|답변?|내용|결과|을|를|만|다시|표로|목록으로|요약해서|정리해|보여|줘|주세요|해줘|[\s.!?])+$"
)
_CONFIRM_TAIL_RE = re.compile(
    r"^(?:응|네|그래|맞아|맞아요|맞습니다|그\s*회사|말한\s*게|을|를|이|가|야|요|예요|이에요|로|으로|[, .!?])*$"
)
_PURE_CONFIRM_RE = re.compile(r"^(?:응|네|그래|맞아|맞아요|맞습니다|[, .!])+$")
_STRICT_SCOPE_RE = re.compile(r"(?:에서만|공시만|정확히|한정)")
_RESET_SCOPE_RE = re.compile(r"(?:전체\s*공시|모든\s*공시|전체에서|전체\s*문서)")
_CORRECTION_PREFIX_RE = re.compile(r"^(?:아니|아냐|그게\s*아니라)[, ]*")
# 보류 문맥(pending_*) 중 부정·정정·제외 표현이 포함된 질의가 Layer 1에서 오확정되지 않도록 감지한다.
_PENDING_CORRECTION_OR_NEGATION_RE = re.compile(
    r"(?:^|[\s,!?.])(?:아니(?=$|[\s,!?.])|아니(?:야|요|에요|예요|라|고|면)|"
    r"아닌(?:데|데요|가|가요)?|아냐|아뇨|말고|제외(?:하고|해)?|빼고|"
    r"다른\s*(?:회사|기업|발행사|종목|곳|거|걸))"
    r"|(?:말고|제외(?:하고)?|빼고|아니야|아니요|아니에요|아니예요|"
    r"아닌데|아닌데요|아니라|아니고|아냐|아뇨)(?:[\s,!?.]|$)"
)
_PENDING_SELECTION_TAIL_RE = re.compile(
    r"^(?:응|네|예|어|그래|맞아|맞아요|맞습니다|그\s*회사|말한\s*게|걸로|거로|것으로|"
    r"해줘|해주세요|할게|할게요|알려줘|알려주세요|보여줘|보여주세요|조회해줘|조회해주세요|"
    r"찾아줘|찾아주세요|부탁해|부탁해요|부탁합니다|"
    r"을|를|이|가|야|요|예요|이에요|로|으로|[, .!?~])*$"
)
# 직전 대화 문맥이 있을 때 짧은 회사 전환 발화("SK하이닉스는?", "그럼 SK하이닉스도?")를 판별하는 허용 토큰 집합
_SHORT_SWITCH_SPLIT_RE = re.compile(r"[\s,.!?~·•]+")
_SHORT_SWITCH_BEFORE_TOKENS: frozenset[str] = frozenset(
    {
        "그럼",
        "그러면",
        "그렇다면",
        "그리고",
        "그다음",
        "그",
        "다음",
        "다음은",
        "다음으로",
        "혹시",
        "대신",
        "반면",
        "반면에",
        "이번엔",
        "이번에는",
        "이번에",
        "또",
        "또한",
        "이제",
        "자",
        "그럼요",
    }
)
_SHORT_SWITCH_POST_PARTICLE_RE = re.compile(
    r"^(?:에서는|에서의|으로는|쪽은|쪽도|쪽이|에서|으로|까지|부터|이에요|예요|이요|이야|"
    r"은|는|도|의|이|가|을|를|에|로|요|야)(?=$|[\s,.!?~·•])"
)
_SHORT_SWITCH_AFTER_TOKENS: frozenset[str] = frozenset(
    {
        "쪽",
        "쪽은",
        "쪽도",
        "쪽이",
        "경우",
        "경우는",
        "경우도",
        "기준",
        "기준은",
        "기준으로",
        "것은",
        "것도",
        "거는",
        "거도",
        "어때",
        "어때요",
        "어떨까",
        "어떨까요",
        "어떠니",
        "어떠세요",
        "어떻습니까",
        "어떤가",
        "어떤가요",
        "어떻지",
        "어떻죠",
        "어떤지",
        "어땠어",
        "어땠나요",
        "어떻게",
        "돼",
        "돼요",
        "되나요",
        "되니",
        "되죠",
        "됐어",
        "됐나요",
        "나와",
        "나오나요",
        "궁금해",
        "궁금해요",
        "궁금합니다",
        "알려줘",
        "알려주세요",
        "알려줄래",
        "알려줄래요",
        "보여줘",
        "보여주세요",
        "조회해줘",
        "조회해주세요",
        "찾아줘",
        "찾아주세요",
        "봐줘",
        "봐주세요",
        "확인해줘",
        "확인해주세요",
        "해줘",
        "해주세요",
        "부탁해",
        "부탁해요",
        "부탁합니다",
        "좀",
        "같이",
        "함께",
        "말이야",
        "요",
        "이요",
        "예요",
        "이에요",
        "야",
        "이야",
        "은",
        "는",
        "도",
    }
)
_COMPANY_PART_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def _is_short_company_switch_query(question: str, span: tuple[int, int]) -> bool:
    """단일 회사명·종목코드·약칭 스팬 외에 접속사·조사·짧은 후속 어미만 남는지 판별한다."""
    before = question[: span[0]].strip()
    after = question[span[1] :].strip()

    if before:
        before_tokens = [tok for tok in _SHORT_SWITCH_SPLIT_RE.split(before) if tok]
        if any(tok not in _SHORT_SWITCH_BEFORE_TOKENS for tok in before_tokens):
            return False

    if after:
        # 회사명 바로 뒤에 공백 없이 붙은 조사·어미 1회는 단어 경계가 지켜질 때만 제거한다.
        m_particle = _SHORT_SWITCH_POST_PARTICLE_RE.match(after)
        if m_particle is not None:
            after = after[m_particle.end() :].strip()
        after_tokens = [tok for tok in _SHORT_SWITCH_SPLIT_RE.split(after) if tok]
        if any(tok not in _SHORT_SWITCH_AFTER_TOKENS for tok in after_tokens):
            return False

    return True


def _find_company_match(question: str, company: str) -> re.Match[str] | None:
    """공백·ASCII 대소문자 변형을 포함해 질문 문자열 내 정식 발행사명 매치를 찾는다."""
    comp = company.strip()
    if not comp or not question:
        return None

    # 1단계: 원문 정식명 일치(ASCII 대소문자 무시 및 영숫자 경계 보호)
    prefix = r"(?<![A-Za-z0-9])" if comp[0].isascii() and comp[0].isalnum() else ""
    suffix = r"(?![A-Za-z0-9])" if comp[-1].isascii() and comp[-1].isalnum() else ""
    direct = re.search(prefix + re.escape(comp) + suffix, question, re.IGNORECASE)
    if direct is not None:
        return direct

    # 2단계: 공백 변형 일치(예: "SK 하이닉스" -> "SK하이닉스", "삼성 전자" -> "삼성전자")
    # 순수 ASCII 무공백 약어("HMM")나 2글자 순수 한글("기아")은 오매칭 방지를 위해 공백 분할을 허용하지 않는다.
    compact = re.sub(r"\s+", "", comp)
    has_original_space = any(ch.isspace() for ch in comp)
    if not has_original_space and (compact.isascii() or len(compact) <= 2):
        return None

    parts = _COMPANY_PART_RE.findall(comp)
    if len(parts) < 2:
        return None

    flex_prefix = (
        r"(?<![A-Za-z0-9])"
        if parts[0][0].isascii() and parts[0][0].isalnum()
        else r"(?<![A-Za-z0-9가-힣])"
    )
    flex_suffix = r"(?![A-Za-z0-9])" if parts[-1][-1].isascii() and parts[-1][-1].isalnum() else ""
    body = r"\s*".join(re.escape(part) for part in parts)
    return re.search(flex_prefix + body + flex_suffix, question, re.IGNORECASE)


def _named_in_query(question: str, company: str) -> bool:
    """질문 문자열에 발행사명이 공백·대소문자 변형을 포함해 경계를 지켜 등장하는지 판별한다."""
    return _find_company_match(question, company) is not None


def _find_exact_company_matches(
    question: str,
    companies: list[str] | tuple[str, ...],
) -> list[tuple[str, str, tuple[int, int]]]:
    """긴 발행사명 우선으로 겹치지 않는 정식 회사명 매치 목록을 반환한다."""
    ordered = sorted(
        {c.strip() for c in companies if isinstance(c, str) and c.strip()},
        key=lambda name: (-len(name), name),
    )
    occupied: list[tuple[int, int]] = []
    matched: list[tuple[str, str, tuple[int, int]]] = []
    for comp in ordered:
        m = _find_company_match(question, comp)
        if m is None:
            continue
        start, end = m.span()
        if any(start < prev_end and prev_start < end for prev_start, prev_end in occupied):
            continue
        occupied.append((start, end))
        matched.append((comp, m.group(0), (start, end)))
    return matched


def _replace_span(text: str, span: tuple[int, int], replacement: str) -> str:
    """문자열의 지정 스팬만 정식 발행사명으로 최소 치환한다."""
    return text[: span[0]] + replacement + text[span[1] :]


def _combine_company_and_pending_question(company: str, pending_question: str) -> str:
    """확정된 발행사명과 보류된 질문을 최소 결합한다."""
    pq = pending_question.strip()
    if not pq:
        return company
    if _named_in_query(pq, company):
        return pq
    return f"{company} {pq}"


_KNOWN_DOC_TYPE_PATTERNS = (
    "사업보고서",
    "반기보고서",
    "분기보고서",
    "투자설명서",
    "감사보고서",
    "주주총회소집공고",
    "기업지배구조보고서공시",
)

# 일반 발화 단락 시 도메인(재무·공시) 질의가 오분류되지 않도록 막는 보수적 가드 패턴
_PENDING_REPLY_RE = re.compile(
    r"^(?:응|네|예|그래|맞아|맞아요|맞습니다|아니|아뇨|아니요|아니에요|[, .!?~])+$"
)
_SIX_DIGIT_CODE_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")
_FINANCE_DISCLOSURE_GUARD_RE = re.compile(
    r"(?:"
    r"매출|영업이익|영업손실|순이익|순손실|당기순이익|자산|부채|자본|현금흐름|"
    r"배당|주가|시가총액|지분|주주|최대주주|임원|이사|감사인|감사의견|계열사|"
    r"종속회사|관계기업|합병|분할|유상증자|무상증자|전환사채|신주인수권|사채|"
    r"차입금|담보|보증|소송|우발부채|충당부채|수주|계약|생산능력|가동률|원재료|"
    r"연구개발|투자|설비|실적|손익|재무제표|재무상태표|손익계산서|현금흐름표|"
    r"포괄손익|자본변동표|주석|연결|별도|종목코드|법인코드|비중|비율|증감|"
    r"전년|전기|당기|분기|반기|제\d+기|20\d{2}\s*년|사업부문|부문별|매출액|"
    r"영업활동|투자활동|재무활동|유동자산|비유동|단기차입|장기차입|매출채권|"
    r"재고자산|유형자산|무형자산|이익잉여금|자본금|발행주식|보통주|우선주"
    r")"
)
_TRAILING_PUNCT_RE = re.compile(r"[\s!?.,~ㅋㅎ^]+$")
_GREETING_RE = re.compile(
    r"^(?:"
    r"안녕(?:하세요|하십니까|하신가요|하세용|히)?|"
    r"하이(?:요|루)?|하이하이|헬로(?:우)?|"
    r"반가워(?:요)?|반갑습니다|"
    r"좋은\s*(?:아침|오후|저녁|하루)(?:이에요|예요|입니다|되세요)?|"
    r"hi|hello|hey|good\s*(?:morning|afternoon|evening)"
    r")"
    r"(?:[\s,!.~]*(?:핀다트|findart|챗봇|봇|도우미|님|야|아|반가워요?|반갑습니다))*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(?:(?:아|오|네|응|예|정말|진짜|너무|많이|매우|잘\s*알겠(?:어요|습니다)|알겠(?:어요|습니다))[\s,!.~]*)*"
    r"(?:"
    r"고마워(?:요)?|고맙(?:습니다|다|네|네요)|"
    r"감사(?:해요|합니다|드립니다|해|요)?|"
    r"땡큐|thank\s*you|thanks|thx|"
    r"수고(?:했어|했어요|하셨어요|하셨습니다|하세요|해)|"
    r"도움(?:이)?\s*(?:됐어|됐어요|되었습니다|많이\s*됐어요|많이\s*되었습니다)"
    r")"
    r"(?:[\s,!.~]*(?:정말|진짜|너무|많이|핀다트|findart|봇|도우미))*$",
    re.IGNORECASE,
)
_FAREWELL_RE = re.compile(
    r"^(?:"
    r"잘\s*가(?:요)?|바이(?:바이)?|안녕히\s*(?:계세요|가세요)|"
    r"bye|goodbye|see\s*you"
    r")$",
    re.IGNORECASE,
)
_HELP_RE = re.compile(
    r"^(?:"
    r"(?:도움|도움말|help)(?:\s*(?:줘|주세요|알려줘|알려주세요|부탁해|부탁해요))?|"
    r"도와(?:줘|주세요)|"
    r"(?:핀다트|findart)?\s*(?:사용법|사용\s*방법|이용\s*방법|이용법|질문\s*방법|질문\s*예시)"
    r"(?:\s*(?:알려줘|알려주세요|설명해줘|설명해주세요|좀|뭐야|뭔가요|인가요))?|"
    r"(?:어떻게|어케)\s*(?:써|써요|쓰나요|쓰면\s*돼|쓰면\s*되나요|사용해|사용해요|사용하나요|"
    r"질문해|질문해요|질문하나요|물어봐|물어봐요|이용해|이용해요)(?:\s*(?:요|되나요|돼요))?|"
    r"(?:너|넌|당신|핀다트|findart)?\s*(?:뭐|무엇|뭘|무슨\s*일|어떤\s*일|어떤\s*질문|무슨\s*질문|"
    r"어떤\s*공시|무슨\s*공시)(?:을|를|이|가)?\s*(?:할\s*수\s*있|알려줄\s*수\s*있|답해줄\s*수\s*있|"
    r"답변할\s*수\s*있|조회할\s*수\s*있|찾아줄\s*수\s*있|볼\s*수\s*있|지원해|지원하|도와줄\s*수\s*있).*|"
    r"(?:어떤|무슨)\s*기능(?:이|을|를)?\s*(?:있|지원|제공|알려|설명).*|"
    r"(?:기능|역할)\s*(?:알려줘|알려주세요|설명해줘|설명해주세요|소개해줘|소개해주세요)|"
    r"(?:너|넌|당신|여기)(?:는|은)?\s*(?:누구|뭐|무슨\s*(?:봇|서비스|도구|ai))(?:야|예요|이에요|세요|인가요|니)?|"
    r"(?:자기소개|소개(?:해줘|해주세요|좀))|"
    r"(?:핀다트|findart)(?:가|는|은)?\s*(?:뭐|무엇|무슨\s*(?:서비스|도구|봇|ai))(?:야|예요|이에요|인가요)?"
    r")$",
    re.IGNORECASE,
)

# 평가 데이터셋 문항을 절대 포함하지 않는 일반화된 공시 도우미 안내 문구
_GENERAL_REPLIES: dict[str, str] = {
    "greeting": (
        "안녕하세요! 한국 기업공시(DART) 분석 도우미 FinDart입니다. "
        "확인하고 싶은 기업명과 공시 항목(예: 매출액, 영업이익, 배당 현황 등)을 알려주시면 "
        "공시 원문을 찾아 근거와 함께 답변해 드립니다."
    ),
    "thanks": (
        "도움이 되었다니 다행입니다! 추가로 확인하고 싶은 기업 공시나 재무 항목이 있으면 "
        "언제든 질문해 주세요."
    ),
    "farewell": ("감사합니다. 기업 공시 확인이 필요하실 때 언제든 다시 찾아주세요!"),
    "help": (
        "FinDart는 한국 전자공시(DART) 사업보고서·반기보고서·분기보고서·투자설명서 등을 "
        "기반으로 답변하는 공시 분석 도우미입니다. 기업명, 공시 유형, 확인하려는 항목과 기간을 "
        "함께 입력해 주시면 원문 근거와 함께 안내해 드립니다."
    ),
}


def classify_general_utterance(
    question: str,
    catalog: StructureCatalog,
    *,
    has_pending_confirmation: bool = False,
) -> tuple[str, str] | None:
    """서비스 모드 전용으로 순수 인사·감사·작별·도움말 발화를 분류한다.

    발행사명, 검증 약칭, 6자리 종목코드, 공시유형 명칭, 재무·공시 핵심 키워드가
    포함되어 있거나 직전 후보 확인 응답(pending_confirmation)인 경우에는
    절대 단락하지 않고 ``None``을 반환한다.
    """
    q = (question or "").strip()
    if not q or len(q) > 80:
        return None

    # 직전 발행사 확인 대기 상태의 짧은 응답("네", "맞아요" 등)은 확인 경로를 우선한다.
    if has_pending_confirmation and _PENDING_REPLY_RE.fullmatch(q):
        return None

    # 발행사명·검증 약칭·6자리 종목코드·공시유형·재무 핵심 키워드가 있으면 정상 검색으로 통과시킨다.
    if any(_named_in_query(q, company) for company in catalog.companies):
        return None
    if any(alias in q for alias in VERIFIED_ALIASES):
        return None
    if _SIX_DIGIT_CODE_RE.search(q):
        return None
    candidate_types = set(catalog.doc_types) | set(_KNOWN_DOC_TYPE_PATTERNS)
    if any(doc_type in q for doc_type in candidate_types):
        return None
    if _FINANCE_DISCLOSURE_GUARD_RE.search(q):
        return None

    normalized = _TRAILING_PUNCT_RE.sub("", q).strip()
    if not normalized:
        return None

    if _GREETING_RE.fullmatch(normalized):
        return ("greeting", _GENERAL_REPLIES["greeting"])
    if _THANKS_RE.fullmatch(normalized):
        return ("thanks", _GENERAL_REPLIES["thanks"])
    if _FAREWELL_RE.fullmatch(normalized):
        return ("farewell", _GENERAL_REPLIES["farewell"])
    if _HELP_RE.fullmatch(normalized):
        return ("help", _GENERAL_REPLIES["help"])
    return None


def _detect_explicit_doc_type(
    question: str,
    catalog: StructureCatalog,
    previous_doc_type: str | None,
) -> str | None:
    """사용자가 '...에서만' 형태로 명시한 공시유형 제한만 추출·상속한다."""
    if _RESET_SCOPE_RE.search(question):
        return None

    candidate_types = set(catalog.doc_types) | set(_KNOWN_DOC_TYPE_PATTERNS)
    matched_types = [dt for dt in candidate_types if dt in question]
    if matched_types and (_STRICT_SCOPE_RE.search(question) or "제출한" in question):
        # 가장 긴 공시유형 명칭 우선
        return max(matched_types, key=len)

    if "같은 공시 유형" in question or "같은 유형" in question:
        return previous_doc_type

    if previous_doc_type and _FOLLOWUP_RE.search(question.strip()):
        return previous_doc_type

    return None


def _make_plan(
    action: str,
    *,
    company: str | None = None,
    raw: str | None = None,
    origin: str | None = None,
    doc_type: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """라우팅 결과 표준 딕셔너리를 생성한다."""
    return {
        "action": action,
        "company": company,
        "raw": raw,
        "origin": origin,
        "doc_type": doc_type,
        "user_confirmed": origin in {"explicit", "code", "confirmed", "alias"},
        **extra,
    }


def route_query(
    question: str,
    state: dict[str, Any],
    catalog: StructureCatalog,
    cfg: dict[str, Any],
    *,
    mode: str = "batch_eval",
    defer_unresolved: bool = False,
) -> dict[str, Any]:
    """질문과 스레드 상태를 바탕으로 검색 범위, 오타 추정, 재표시, 이력 확장, 되묻기를 결정한다."""
    q = (question or "").strip()
    res_cfg = cfg.get("resolution", {})
    min_sim = float(res_cfg.get("min_similarity", 0.65))
    min_margin = float(res_cfg.get("min_margin", 0.15))
    adj_cost = float(res_cfg.get("adjacent_key_cost", 0.45))

    is_gatekeeper_defer = bool(defer_unresolved and mode == "service")
    prev_plan = state.get("plan") or {}
    active_company = prev_plan.get("company")
    prev_doc_type = prev_plan.get("doc_type")
    pending = state.get("pending_confirmation")
    pending_question = (state.get("pending_question") or "").strip() or None
    last_clarify_message = (state.get("last_clarify_message") or "").strip() or None
    has_pending_context = bool(pending or pending_question or last_clarify_message)
    awaiting_metric_only = bool(
        state.get("awaiting_metric")
        and not state.get("last_contexts")
        and not state.get("last_retrieved_ids")
    )
    has_prior_context = bool(
        not awaiting_metric_only
        and (
            active_company
            or state.get("last_contexts")
            or state.get("last_retrieved_ids")
            or (state.get("last_query") and not has_pending_context)
        )
    )
    needs_history_check = bool(_HISTORY_REF_RE.search(q))

    # 1. 직전 추정 회사 확인 및 pending_question 기반 확인 재개 처리
    #    - defer_unresolved=True(service): 정식 회사명 단독 입력(remainder=="", UI 칩 클릭 포함)만 0ms 재개하고
    #      자연어 확인·어미 포함 응답은 전단 Gatekeeper로 위임한다.
    #    - defer_unresolved=False(batch_eval·비-Luna·폴백): 기존 규칙 확인 경로를 100% 유지한다.
    exact_match_infos = _find_exact_company_matches(q, catalog.companies)
    exact_matches = [item[0] for item in exact_match_infos]
    if not is_gatekeeper_defer:
        if pending and _PURE_CONFIRM_RE.fullmatch(q) and q.strip(" ,.!"):
            if pending_question:
                combined = _combine_company_and_pending_question(pending, pending_question)
                return _make_plan(
                    "search",
                    company=pending,
                    raw=q,
                    origin="confirmed",
                    doc_type=_detect_explicit_doc_type(combined, catalog, None),
                    normalized_query=combined,
                    resumed_from_pending=True,
                    pending_question=pending_question,
                    needs_history_check=needs_history_check,
                    reason=f"보류된 질문에 '{pending}'를 적용해 조회합니다.",
                )
            return _make_plan("confirm", company=pending, raw=pending, origin="confirmed")
        if len(exact_match_infos) == 1:
            comp, matched_text, span = exact_match_infos[0]
            remainder = (q[: span[0]] + q[span[1] :]).strip()
            if _CONFIRM_TAIL_RE.fullmatch(remainder):
                if pending_question:
                    combined = _combine_company_and_pending_question(comp, pending_question)
                    return _make_plan(
                        "search",
                        company=comp,
                        raw=matched_text,
                        origin="confirmed",
                        doc_type=_detect_explicit_doc_type(combined, catalog, None),
                        normalized_query=combined,
                        resumed_from_pending=True,
                        pending_question=pending_question,
                        needs_history_check=needs_history_check,
                        reason=f"보류된 질문에 '{comp}'를 적용해 조회합니다.",
                    )
                if pending or remainder:
                    return _make_plan(
                        "confirm",
                        company=comp,
                        raw=matched_text,
                        origin="confirmed",
                    )
    elif len(exact_match_infos) == 1:
        comp, matched_text, span = exact_match_infos[0]
        remainder = (q[: span[0]] + q[span[1] :]).strip()
        if pending_question and remainder == "":
            combined = _combine_company_and_pending_question(comp, pending_question)
            return _make_plan(
                "search",
                company=comp,
                raw=matched_text,
                origin="confirmed",
                doc_type=_detect_explicit_doc_type(combined, catalog, None),
                normalized_query=combined,
                resumed_from_pending=True,
                pending_question=pending_question,
                needs_history_check=needs_history_check,
                reason=f"보류된 질문에 '{comp}'를 적용해 조회합니다.",
            )
        if remainder and (
            _CONFIRM_TAIL_RE.fullmatch(remainder)
            or (has_pending_context and _PENDING_SELECTION_TAIL_RE.fullmatch(remainder))
        ):
            return _make_plan(
                "needs_gatekeeper",
                doc_type=_detect_explicit_doc_type(
                    q, catalog, prev_doc_type if active_company else None
                ),
                needs_history_check=needs_history_check,
                reason="자연어 확인·선택 응답을 전단 Gatekeeper로 위임합니다.",
            )

    # 1-b. 서비스 모드 전용 순수 일상 발화(인사·감사·작별·도움말) 1차 단락
    if mode == "service":
        general = classify_general_utterance(
            q,
            catalog,
            has_pending_confirmation=has_pending_context,
        )
        if general is not None:
            general_intent, reply_message = general
            return _make_plan(
                "general",
                general_intent=general_intent,
                reason=reply_message,
            )

    # 2. 단순 재표시("방금 답을 표로 다시 보여줘") 처리
    if _REDISPLAY_RE.fullmatch(q) and any(
        kw in q for kw in ("표로", "목록으로", "다시", "요약해서")
    ):
        if state.get("last_contexts"):
            return {
                **prev_plan,
                "action": "redisplay",
                "needs_history_check": False,
            }
        return _make_plan("clarify", reason="이 대화에 재표시할 이전 공시 답변이 없습니다.")

    # 2-b. 보류 문맥 중 부정·정정·제외 표현("아니 삼성전자 말고 하이닉스로", "삼성전자 아니야")은
    #      Layer 1 단일/복수 회사 매칭에서 오확정하지 않고 전단 Gatekeeper로 위임한다.
    if is_gatekeeper_defer and has_pending_context and _PENDING_CORRECTION_OR_NEGATION_RE.search(q):
        return _make_plan(
            "needs_gatekeeper",
            doc_type=_detect_explicit_doc_type(
                q, catalog, prev_doc_type if active_company else None
            ),
            needs_history_check=needs_history_check,
            reason="보류 문맥에서 부정·정정·제외 표현이 감지되어 전단 Gatekeeper로 위임합니다.",
        )

    # 3. 명시적 종목코드·회사명 충돌 검사
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", q)
    explicit_codes = re.findall(r"(?:종목|기업|회사|법인)\s*코드\s*[:：]?\s*(\d{6})(?!\d)", q)
    known_from_codes = {comp for code in codes for comp in catalog.codes.get(code, ())}
    if explicit_codes and any(len(catalog.codes.get(c, ())) != 1 for c in explicit_codes):
        return _make_plan(
            "clarify", reason="명시한 종목코드를 카탈로그에서 유일하게 확인할 수 없습니다."
        )
    if exact_matches and known_from_codes and not known_from_codes.issubset(exact_matches):
        return _make_plan(
            "clarify",
            candidates=sorted(known_from_codes | set(exact_matches)),
            reason="질문의 회사명과 종목코드가 서로 다른 발행사를 가리킵니다.",
        )

    # 4. 복수 회사 비교·언급 시 단일 발행사 필터 비활성화
    if len(exact_matches) > 1:
        doc_type = _detect_explicit_doc_type(q, catalog, None)
        return _make_plan(
            "search",
            doc_type=doc_type,
            needs_history_check=needs_history_check,
            reason="복수 발행사가 언급되어 단일 회사 필터를 해제합니다.",
        )

    # 5. 단일 정식 회사명 일치 (공백·대소문자 정규화 및 거래상대방·공장명 예외 적용)
    if len(exact_match_infos) == 1:
        comp, matched_text, span = exact_match_infos[0]
        canonical_q = _replace_span(q, span, comp) if matched_text != comp else q
        filtered = detect_filter_company(canonical_q, [comp])
        is_correction = bool(_CORRECTION_PREFIX_RE.match(q))
        doc_type = _detect_explicit_doc_type(
            q, catalog, None if (is_correction or comp != active_company) else prev_doc_type
        )
        if filtered is None:
            return _make_plan(
                "search",
                mentioned_company=comp,
                doc_type=doc_type,
                needs_history_check=needs_history_check,
                reason="거래상대방·지분대상 등 본문 검색 대상입니다.",
            )
        # 직전 대화 문맥이 존재할 때 짧은 회사 전환 발화("SK하이닉스는?", "그럼 SK하이닉스도?", "SK하이닉스")는
        # Layer 1 조기 검색·clarify_metric 대신 전단 Gatekeeper로 위임해 직전 주제를 상속한다.
        if is_gatekeeper_defer and has_prior_context and _is_short_company_switch_query(q, span):
            return _make_plan(
                "needs_gatekeeper",
                doc_type=_detect_explicit_doc_type(
                    q,
                    catalog,
                    prev_doc_type if (active_company and comp == active_company) else None,
                ),
                needs_history_check=needs_history_check,
                reason="직전 대화 문맥의 짧은 회사 전환 발화를 전단 Gatekeeper로 위임합니다.",
            )
        if doc_type and catalog.count_scope(comp, doc_type) == 0:
            return _make_plan(
                "zero_catalog",
                company=comp,
                doc_type=doc_type,
                reason=f"현재 색인에 {comp} {doc_type} 문서는 0건입니다.",
            )
        # 처음부터 회사명 단독 입력 검사("HMM", "삼성전자", "SK 하이닉스")
        if canonical_q.strip() == comp:
            return _make_plan(
                "clarify_metric",
                company=comp,
                raw=matched_text,
                origin="explicit",
                reason="조회할 지표나 기간을 알려주세요.",
            )
        extra_fields: dict[str, Any] = {}
        if canonical_q != q:
            extra_fields["normalized_query"] = canonical_q
        return _make_plan(
            "search",
            company=comp,
            raw=matched_text,
            origin="explicit",
            doc_type=doc_type,
            switched_company=(active_company is not None and active_company != comp),
            needs_history_check=needs_history_check,
            **extra_fields,
        )

    # 6. 등록 종목코드 단일 일치
    if len(known_from_codes) == 1:
        comp = next(iter(known_from_codes))
        matched_code = next(c for c in codes if c in catalog.codes)
        remainder = q.replace(matched_code, "", 1).strip()
        if is_gatekeeper_defer:
            if pending_question and remainder == "":
                combined = _combine_company_and_pending_question(comp, pending_question)
                return _make_plan(
                    "search",
                    company=comp,
                    raw=matched_code,
                    origin="confirmed",
                    doc_type=_detect_explicit_doc_type(combined, catalog, None),
                    normalized_query=combined,
                    resumed_from_pending=True,
                    pending_question=pending_question,
                    needs_history_check=needs_history_check,
                    reason=f"보류된 질문에 '{comp}'를 적용해 조회합니다.",
                )
            if remainder and (
                _CONFIRM_TAIL_RE.fullmatch(remainder)
                or (has_pending_context and _PENDING_SELECTION_TAIL_RE.fullmatch(remainder))
            ):
                return _make_plan(
                    "needs_gatekeeper",
                    doc_type=_detect_explicit_doc_type(
                        q, catalog, prev_doc_type if active_company else None
                    ),
                    needs_history_check=needs_history_check,
                    reason="종목코드 기반 자연어 확인·선택 응답을 전단 Gatekeeper로 위임합니다.",
                )
            code_match = re.search(r"(?<!\d)" + re.escape(matched_code) + r"(?!\d)", q)
            if (
                has_prior_context
                and code_match is not None
                and _is_short_company_switch_query(q, code_match.span())
            ):
                return _make_plan(
                    "needs_gatekeeper",
                    doc_type=_detect_explicit_doc_type(
                        q,
                        catalog,
                        prev_doc_type if (active_company and comp == active_company) else None,
                    ),
                    needs_history_check=needs_history_check,
                    reason="직전 대화 문맥의 종목코드 기반 짧은 회사 전환 발화를 전단 Gatekeeper로 위임합니다.",
                )
        elif pending_question and _CONFIRM_TAIL_RE.fullmatch(remainder):
            combined = _combine_company_and_pending_question(comp, pending_question)
            return _make_plan(
                "search",
                company=comp,
                raw=matched_code,
                origin="confirmed",
                doc_type=_detect_explicit_doc_type(combined, catalog, None),
                normalized_query=combined,
                resumed_from_pending=True,
                pending_question=pending_question,
                needs_history_check=needs_history_check,
                reason=f"보류된 질문에 '{comp}'를 적용해 조회합니다.",
            )
        doc_type = _detect_explicit_doc_type(
            q, catalog, None if comp != active_company else prev_doc_type
        )
        return _make_plan(
            "search",
            company=comp,
            raw=matched_code,
            origin="code",
            doc_type=doc_type,
            needs_history_check=needs_history_check,
        )

    # 7. 검증된 한국어 약칭("한전" -> "한국전력") 확인
    for alias, mapped in VERIFIED_ALIASES.items():
        if alias in q and mapped in catalog.companies:
            remainder = q.replace(alias, "", 1).strip()
            if is_gatekeeper_defer:
                if pending_question and remainder == "":
                    combined = _combine_company_and_pending_question(mapped, pending_question)
                    return _make_plan(
                        "search",
                        company=mapped,
                        raw=alias,
                        origin="confirmed",
                        doc_type=_detect_explicit_doc_type(combined, catalog, None),
                        normalized_query=combined,
                        resumed_from_pending=True,
                        pending_question=pending_question,
                        needs_history_check=needs_history_check,
                        reason=f"보류된 질문에 '{mapped}'를 적용해 조회합니다.",
                    )
                if remainder and (
                    _CONFIRM_TAIL_RE.fullmatch(remainder)
                    or (has_pending_context and _PENDING_SELECTION_TAIL_RE.fullmatch(remainder))
                ):
                    return _make_plan(
                        "needs_gatekeeper",
                        doc_type=_detect_explicit_doc_type(
                            q, catalog, prev_doc_type if active_company else None
                        ),
                        needs_history_check=needs_history_check,
                        reason="약칭 기반 자연어 확인·선택 응답을 전단 Gatekeeper로 위임합니다.",
                    )
                alias_idx = q.find(alias)
                if (
                    has_prior_context
                    and alias_idx != -1
                    and _is_short_company_switch_query(q, (alias_idx, alias_idx + len(alias)))
                ):
                    return _make_plan(
                        "needs_gatekeeper",
                        doc_type=_detect_explicit_doc_type(
                            q,
                            catalog,
                            prev_doc_type
                            if (active_company and mapped == active_company)
                            else None,
                        ),
                        needs_history_check=needs_history_check,
                        reason="직전 대화 문맥의 약칭 기반 짧은 회사 전환 발화를 전단 Gatekeeper로 위임합니다.",
                    )
            elif pending_question and _CONFIRM_TAIL_RE.fullmatch(remainder):
                combined = _combine_company_and_pending_question(mapped, pending_question)
                return _make_plan(
                    "search",
                    company=mapped,
                    raw=alias,
                    origin="confirmed",
                    doc_type=_detect_explicit_doc_type(combined, catalog, None),
                    normalized_query=combined,
                    resumed_from_pending=True,
                    pending_question=pending_question,
                    needs_history_check=needs_history_check,
                    reason=f"보류된 질문에 '{mapped}'를 적용해 조회합니다.",
                )
            doc_type = _detect_explicit_doc_type(
                q, catalog, None if mapped != active_company else prev_doc_type
            )
            return _make_plan(
                "search",
                company=mapped,
                raw=alias,
                origin="alias",
                doc_type=doc_type,
                needs_history_check=needs_history_check,
                reason=f"검증된 약칭 '{alias}'를 '{mapped}'로 연결했습니다.",
            )

    # Layer 2 위임 모드(service + adaptive_crag): 8~9번 규칙 조기 차단을 건너뛰고 전단 Gatekeeper로 위임한다.
    if defer_unresolved and mode == "service":
        return _make_plan(
            "needs_gatekeeper",
            doc_type=_detect_explicit_doc_type(
                q, catalog, prev_doc_type if active_company else None
            ),
            needs_history_check=needs_history_check,
            reason="Layer 1 Fast-Path에서 발행사가 확정되지 않아 전단 Gatekeeper로 위임합니다.",
        )

    # 8. 접두어 경합 약칭("SK") 및 본문 약어("HMMA", "HMGMA") 판별
    acronyms = ACRONYM_RE.findall(q)
    for tok in acronyms:
        prefix_matches = [c for c in catalog.companies if c.startswith(tok)]
        if len(prefix_matches) > 1:
            if mode == "batch_eval":
                return _make_plan(
                    "search",
                    raw=tok,
                    needs_history_check=needs_history_check,
                    reason="배치 모드: 모호한 접두어지만 전체 코퍼스로 폴백 검색합니다.",
                )
            return _make_plan(
                "clarify",
                raw=tok,
                candidates=prefix_matches,
                reason="동일 접두어를 공유하는 발행사가 여럿입니다.",
            )

    subject_m = re.search(
        r"(?<![A-Za-z0-9가-힣])([A-Za-z가-힣]+?)(?:의|이\s*낸|가\s*낸|은|는|이|가|\s|$)",
        q,
    )
    raw_cand = subject_m.group(1) if subject_m else (acronyms[0] if acronyms else None)
    # 일반 금융·기간 어휘는 오타 발행사 추정 대상에서 제외한다.
    non_company_terms = {
        "당기",
        "전기",
        "전년",
        "최근",
        "연결",
        "별도",
        "영업",
        "매출",
        "비중",
        "그럼",
        "그러면",
        "방금",
        "아까",
        "주주총회소집공고",
        "사업보고서",
        "투자설명서",
        "주요",
        "기타",
        "생산",
        "당사",
        "동사",
        "회사",
        "이번",
        "지난해",
        "올해",
        "국내",
        "해외",
        "전체",
        "모든",
        "같은",
    }
    if raw_cand and (len(raw_cand) < 2 or raw_cand in non_company_terms):
        raw_cand = None

    if (
        acronyms
        and any(t in catalog.body_terms for t in acronyms)
        and (not raw_cand or raw_cand.upper() in catalog.body_terms)
    ):
        return _make_plan(
            "search",
            needs_history_check=needs_history_check,
            reason="공시 본문에 존재하는 약어이므로 발행사 제한 없이 검색합니다.",
        )

    # 회사명/오타 단독 입력("HNN") 처리
    if re.fullmatch(r"[A-Za-z0-9가-힣]{2,15}", q) and q not in non_company_terms:
        ranks, clear = catalog.lookup_company(
            q,
            min_similarity=min_sim,
            min_margin=min_margin,
            adjacent_key_cost=adj_cost,
        )
        if clear:
            cand = ranks[0]["company"]
            return _make_plan(
                "clarify_metric",
                company=cand,
                raw=q,
                origin="catalog",
                candidates=ranks,
                reason="발행사 후보를 확인했습니다. 조회할 지표나 기간을 알려주세요.",
            )

    # 9. 오타·근접 표기("HNN", "삼성젼자") 추정
    typo_token = raw_cand or (acronyms[0] if acronyms else None)
    if typo_token:
        ranks, clear = catalog.lookup_company(
            typo_token,
            min_similarity=min_sim,
            min_margin=min_margin,
            adjacent_key_cost=adj_cost,
        )
        cand = ranks[0]["company"] if ranks else None
        is_unknown_ascii = typo_token.isascii() and typo_token.upper() == typo_token
        if clear or is_unknown_ascii:
            strict = bool(_STRICT_SCOPE_RE.search(q))
            if clear and not strict:
                origin = "history" if cand == active_company else "catalog"
                doc_type = _detect_explicit_doc_type(
                    q, catalog, prev_doc_type if cand == active_company else None
                )
                return _make_plan(
                    "search",
                    company=cand,
                    raw=typo_token,
                    origin=origin,
                    doc_type=doc_type,
                    candidates=ranks,
                    needs_history_check=needs_history_check,
                    reason=(
                        "직전 대화의 발행사와 표기가 가깝습니다."
                        if origin == "history"
                        else "발행사 카탈로그의 단독 근접 후보입니다."
                    ),
                )
            if mode == "service":
                return _make_plan(
                    "clarify",
                    raw=typo_token,
                    candidates=ranks if clear else [],
                    suggestion=cand if clear else None,
                    reason="요청한 발행사 표기가 카탈로그와 일치하지 않아 확인이 필요합니다.",
                )

    # 10. 후속 지시어·이력 참조·회사 미지정 질의 처리
    if _FOLLOWUP_RE.search(q) or needs_history_check:
        if active_company:
            doc_type = _detect_explicit_doc_type(q, catalog, prev_doc_type)
            return {
                **prev_plan,
                "action": "history_expand" if needs_history_check else "search",
                "doc_type": doc_type,
                "followup": True,
                "needs_history_check": needs_history_check,
            }
        if mode == "service" and not state.get("last_contexts"):
            return _make_plan("clarify", reason="이어갈 회사 또는 지표를 먼저 알려주세요.")

    if active_company and state.get("awaiting_metric"):
        return {
            **prev_plan,
            "action": "search",
            "followup": True,
            "needs_history_check": needs_history_check,
        }

    return _make_plan(
        "search",
        doc_type=_detect_explicit_doc_type(q, catalog, None),
        needs_history_check=needs_history_check,
    )
