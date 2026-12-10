"""OpenAI Responses API(gpt-6-luna) 기반 서비스 모드 전단 질의 가드레일(Query Gatekeeper) 모듈."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.evaluation import is_loopback_url

GatekeeperDecisionType = Literal[
    "resume_pending",
    "resolve",
    "inherit_active",
    "search_all",
    "clarify",
    "unsupported_company",
    "out_of_scope",
]
GatekeeperConfidenceType = Literal["high", "medium", "low"]

_VALID_RESPONSES_EFFORTS: frozenset[str] = frozenset({"none", "low", "medium", "high"})
logger = logging.getLogger(__name__)
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*")
_ORDINAL_CHOICE_RE = re.compile(r"(?<!\d)\d+\s*번(?:째)?")
_STOCK_CODE_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")
_TOKEN_SPLIT_RE = re.compile(r"[\s,.:;·•\-~?!()\"']+")
_ORDINAL_TOKEN_RE = re.compile(r"^(?:\d+번(?:째)?|(?:첫|두|세|네|다섯|여섯)번째|[ㅇㅋㅎ]+)$")
_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "응",
        "네",
        "예",
        "어",
        "그래",
        "맞아",
        "맞아요",
        "맞습니다",
        "좋아",
        "좋아요",
        "오케이",
        "ok",
        "yes",
        "아니",
        "아니야",
        "아니요",
        "아니에요",
        "아니예요",
        "아니라",
        "아니고",
        "아니면",
        "아닌데",
        "아닌데요",
        "아닌가",
        "아닌가요",
        "아냐",
        "아뇨",
        "말고",
        "제외",
        "제외하고",
        "제외해",
        "빼고",
        "첫",
        "두",
        "세",
        "다섯",
        "번째",
        "번",
        "마지막",
        "앞",
        "앞에",
        "뒤",
        "뒤에",
        "그",
        "그게",
        "그걸",
        "그거",
        "그걸로",
        "걸",
        "걸로",
        "거",
        "거로",
        "것",
        "것으로",
        "회사",
        "기업",
        "발행사",
        "종목",
        "쪽",
        "해줘",
        "해주세요",
        "할게",
        "할게요",
        "알려줘",
        "알려주세요",
        "보여줘",
        "보여주세요",
        "조회해줘",
        "조회해주세요",
        "찾아줘",
        "찾아주세요",
        "부탁해",
        "부탁해요",
        "부탁합니다",
        "말한",
        "게",
        "으로",
        "로",
        "이요",
        "예요",
        "이에요",
        "이야",
        "야",
        "요",
        "은",
        "는",
        "이",
        "가",
        "을",
        "를",
        "도",
        "그럼",
        "그러면",
        "그렇다면",
        "그리고",
        "그다음",
        "혹시",
        "대신",
        "반면",
        "반면에",
        "이번엔",
        "이번에",
        "이번에는",
        "또",
        "또한",
        "경우",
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
        "어떻게",
        "궁금해",
        "궁금해요",
        "궁금합니다",
        "좀",
        "같이",
        "함께",
    }
)
_NON_SEARCH_TURN_ACTIONS: frozenset[str] = frozenset(
    {"general", "clarify", "clarify_metric", "unsupported_company", "confirm"}
)
_TRAILING_FILLER_PARTICLES = (
    "으로는",
    "에서는",
    "으로",
    "에서",
    "이요",
    "이에요",
    "예요",
    "이야",
    "로",
    "요",
    "야",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "도",
    "에",
)
_POST_COMPANY_PARTICLES = (
    "에서는",
    "에서의",
    "으로는",
    "에서",
    "으로",
    "에게",
    "까지",
    "부터",
    "에는",
    "의",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "에",
    "와",
    "과",
    "로",
    "도",
)
_LEADING_JUNK_RE = re.compile(r"^[\s,.:;·•\-~?!]+")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")


class GatekeeperDecision(BaseModel):
    """전단 Luna Gatekeeper의 7종 구조화 판정 스키마(OpenAI strict JSON Schema 호환)."""

    decision: GatekeeperDecisionType = Field(
        description=(
            "질의 가드레일 판정: resume_pending(보류·되묻기 문맥에서 긍정 확인·순번 선택·대상 정정으로 보류 질문 재개), "
            "resolve(명백한 오타·별칭 자동 교정), "
            "inherit_active(직전 대화 문맥 기반 동일 회사 주제·시점 복원, 타사 전환 주제 상속, 또는 새 지표 회사명 상속), "
            "search_all(고유 키워드 전체 코퍼스 검색), "
            "clarify(회사 누락·복수 경합·애매한 오타·부정 재확인 되묻기), "
            "unsupported_company(카탈로그 미보유 실존 기업 안내), "
            "out_of_scope(기업 공시·재무와 무관한 일반 잡담 또는 명시적 질의 취소)"
        )
    )
    confidence: GatekeeperConfidenceType = Field(
        description="판정 확신도(high/medium/low). resume_pending과 resolve는 명백할 때만 high로 지정"
    )
    company: str | None = Field(
        default=None,
        description=(
            "resume_pending·resolve·inherit_active 시 available_companies 중 정확히 일치하는 정식 회사명"
            "(inherit_active의 타사 전환 시 전환된 새 정식 회사명)"
        ),
    )
    candidates: list[str] = Field(
        default_factory=list,
        description="clarify 시 사용자에게 제안할 available_companies 부분집합 후보 목록",
    )
    matched_span: str | None = Field(
        default=None,
        description="원문 질문에서 오타·약칭·미보유 기업명에 해당하는 원문 부분 문자열",
    )
    unsupported_company_name: str | None = Field(
        default=None,
        description="unsupported_company일 때 사용자가 언급한 미보유 실존 기업명",
    )
    normalized_query: str | None = Field(
        default=None,
        description=(
            "resume_pending·resolve·inherit_active 시 검색·H5·14B에 전달할 독립 질의문. "
            "보류 질문이나 원문의 연도·기수·숫자·지표를 절대 생략·의역하지 말 것"
            "(inherit_active에서는 직전 대화에서 생략된 핵심 주제·확인된 기준 연도를 보강 가능)"
        ),
    )
    pending_question: str | None = Field(
        default=None,
        description=(
            "clarify·unsupported_company 시 다음 턴에서 회사 선택 후 자동 재개할 보류 질문. "
            "연쇄 clarify 시 기존 pending_question을 유지하고, unsupported_company에서는 미보유 기업명과 직후 조사를 제거한 정제 질의를 작성"
        ),
    )
    user_message: str | None = Field(
        default=None,
        description="clarify·unsupported_company·out_of_scope 시 사용자에게 보여줄 간결한 한국어 안내 문구",
    )
    reason: str = Field(description="판정 근거 한 줄 한국어 요약")


_GATEKEEPER_INSTRUCTIONS = (
    "당신은 한국 기업공시(DART) QA 서비스 FinDart의 전단 질의 가드레일(Query Gatekeeper)입니다.\n"
    "입력 JSON의 question, available_companies(현재 보유 공시 발행사 정식명 목록), active_company(직전 대화 활성 회사), "
    "recent_turn_summaries, 그리고 직전 되묻기 보류 문맥 4종(pending_confirmation, pending_candidates, pending_question, last_clarify_message)을 읽고 "
    "반드시 지정된 JSON 스키마로 7종 판정 중 하나를 반환하세요.\n\n"
    "[절대 규칙]\n"
    "1. company와 candidates에는 반드시 입력 available_companies에 존재하는 정식 회사명만 그대로 넣으세요.\n"
    "2. 별개의 실존 기업(예: 네이버, 삼성SDI, LG화학, 현대모비스, 카카오뱅크, 애플, 테슬라 등이 available_companies에 없을 때)은 "
    "절대 비슷한 이름의 카탈로그 기업으로 오교정하지 말고 반드시 decision='unsupported_company'로 판정하세요.\n"
    "3. 보류 문맥(pending_confirmation·pending_candidates·pending_question·last_clarify_message) 처리 기준:\n"
    "   - 긍정 확인('응', '네', '어 맞아', 'ㅇㅇ', '맞아요', '그걸로 해줘' 등): pending_confirmation(또는 단일 후보 pending_candidates[0])과 "
    "조회할 보류 질문(pending_question 또는 last_clarify_message의 구체 대상)이 있으면 decision='resume_pending', confidence='high', "
    "company=해당 정식 회사명, normalized_query='{company} {pending_question}' 형태로 보류 질문의 모든 연도·기수·숫자·지표를 100% 보존하세요.\n"
    "   - 순번·지시 선택('첫 번째 걸로', '2번', '두 번째 회사', '앞에 거' 등): pending_candidates의 1-based 순번에 해당하는 정식 회사명을 선택해 "
    "decision='resume_pending', confidence='high'로 반환하세요. 순번이 후보 범위를 벗어나거나 애매하면 clarify.\n"
    "   - 대상 정정·제외('아니 LG전자로', '아니 삼성전자 말고 하이닉스로', '삼성전자 빼고 기아로' 등): 부정·제외된 회사는 절대 선택하지 말고 "
    "사용자가 지정한 새 회사가 available_companies에 있으면 decision='resume_pending', confidence='high', company=새 정식 회사명으로 보류 질문을 재개하세요. "
    "현재 턴에서 기간·수치·지표를 함께 정정한 경우(예: '아니 2023년으로', '아니 영업이익으로') 정정된 기간·지표를 normalized_query에 우선 반영하세요. "
    "새로 지정한 기업이 available_companies에 없는 실존 기업이면 unsupported_company로 판정하고 기존 pending_question을 유지하세요.\n"
    "   - 부정만 있고 대안이 없을 때('아니야', '삼성전자 아니야', '그 회사 아닌데' 등): decision='clarify'로 재확인하며 "
    "기존 pending_question을 그대로 유지하고 부정된 회사는 candidates에서 제외하세요.\n"
    "   - 주제 전환: 보류 문맥이 있더라도 사용자가 완전히 새로운 기업·주제 질문을 하면 보류 질문을 버리고 새 질문 기준으로 판정하세요.\n"
    "   - 취소·중단('취소', '됐어', '안 물어볼래', '그만' 등): 검색하지 않고 decision='out_of_scope'로 친절히 안내하세요.\n"
    "4. 7종 decision 기준:\n"
    "   - resume_pending: 보류·되묻기 문맥에서 긍정 확인·순번 선택·대상/지표 정정으로 확정된 카탈로그 기업과 보류 질문을 결합해 즉시 검색 재개할 때. "
    "확실할 때만 confidence='high'.\n"
    "   - resolve: 질문에 available_companies 중 특정 1개 기업의 명백한 오타·띄어쓰기/음절 변형·비정식 표기"
    "(예: 'SK 히히닉스'->'SK하이닉스', '심숭전자'->'삼성전자', '작년 삼성젼자 매출'->'삼성전자')가 있을 때. "
    "확실할 때만 confidence='high', 애매하면 confidence='medium' 또는 decision='clarify'. "
    "matched_span에 원문의 오타 기업명을 그대로 기재하고, normalized_query는 오타 기업명만 정식 회사명으로 최소 치환해 "
    "모든 연도·기수·숫자·지표·조건을 100% 보존하세요.\n"
    "   - inherit_active: 직전 대화 문맥(active_company 또는 recent_turn_summaries의 직전 검색 이력)이 존재하는 후속 질의일 때 아래 3가지를 엄격히 구분해 재작성하세요.\n"
    "     (a) 동일 회사 + 지표 생략 후속('전년도는?', '그 전 해는?', '2023년은?', '부문별로는?' 등): "
    "company=active_company로 유지하고, recent_turn_summaries의 직전 standalone_query·question·answer_preview를 참고해 "
    "생략된 핵심 주제·지표와 확인된 기준 연도까지 복원한 완전한 독립 질의를 normalized_query에 작성하세요"
    "(예: 직전 standalone_query='삼성전자 매출은?', answer_preview='삼성전자 2024년 매출은 300조...' -> normalized_query='삼성전자 전년도(2023년) 매출은?'). "
    "단, recent_turn_summaries에서 확인되지 않은 연도·수치는 추측하지 말고 원문의 숫자·연도·기수 토큰은 100% 보존하세요.\n"
    "     (b) 타사 전환 + 지표 생략 후속('그럼 SK하이닉스는?', 'SK하이닉스도?', 'SK하이닉스', '000660은?', '현대차는?' 등): "
    "현재 발화가 available_companies 내 다른 기업(또는 그 종목코드·약칭)과 짧은 전환 어미만으로 구성되고 직전 대화에 이어갈 주제가 있으면, "
    "company를 전환된 새 정식 회사명으로 지정하고 직전 주제를 결합한 독립 질의를 normalized_query에 작성하세요(예: company='SK하이닉스', normalized_query='SK하이닉스 매출은?'). "
    "전환 대상이 available_companies에 없는 실존 기업(예: '그럼 네이버는?')이면 반드시 decision='unsupported_company'로 판정하고, "
    "직전 대화에 상속할 구체 주제가 없으면 decision='clarify'로 판정하세요.\n"
    "     (c) 동일 회사 + 새 지표 명시 후속('영업이익은?', '배당 정책은?', '부채비율은?' 등): "
    "사용자가 새 구체 지표·항목을 명시한 경우 company=active_company로 회사명만 상속하고 직전 턴의 지표(예: '매출')를 절대 혼합·덮어쓰지 마세요"
    "(예: normalized_query='삼성전자 영업이익은?').\n"
    "   - search_all: 기업명은 없지만 특정 고유 제품·기술·브랜드·사건(예: 'HBM3E', '업비트', '해운 운임', 'LPDDR5X') 등 "
    "전체 코퍼스 검색으로 답을 찾을 수 있는 구체적 공시 질의일 때.\n"
    "   - clarify: (a) active_company가 없는 첫 턴의 회사 누락 광범위 재무·공시 질의('매출 알려줘', '영업이익은?'), "
    "(b) 복수 카탈로그 기업이 경합하는 모호한 접두어/약칭('SK 매출' -> candidates=['SK하이닉스','SK텔레콤']), "
    "(c) 확신이 낮은 애매한 오타 또는 대안 없는 부정 응답일 때. pending_question에 회사 선택 후 바로 검색할 질문(연쇄 clarify 시 기존 pending_question 유지)을 담으세요.\n"
    "   - unsupported_company: available_companies에 없는 별개 실존 기업에 대한 질문일 때. "
    "unsupported_company_name과 matched_span에 해당 미보유 기업명을 기재하고, "
    "pending_question에는 질문에서 미보유 기업명과 직후 조사만 제거한 정제 질의(예: '네이버 매출 알려줘'->'매출 알려줘')를 넣으세요.\n"
    "   - out_of_scope: 기업 공시·재무·경영·지배구조와 무관한 일상 잡담·날씨·요리·번역·일반 코딩 요청 또는 명시적 취소/중단 발화일 때."
)


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _dedupe_companies(companies: Sequence[str]) -> list[str]:
    """공백 제거 후 순서를 보존해 중복 없는 발행사 목록을 반환한다."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in companies:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def _replace_span_once(question: str, span: str | None, replacement: str) -> str | None:
    """원문 질문에서 matched_span 첫 번째 일치 구간만 정식 회사명으로 최소 치환한다."""
    if not span:
        return None
    target = span.strip()
    if not target:
        return None
    idx = question.find(target)
    if idx != -1:
        return question[:idx] + replacement + question[idx + len(target) :]
    match = re.search(re.escape(target), question, re.IGNORECASE)
    if match is not None:
        return question[: match.start()] + replacement + question[match.end() :]
    return None


def _extract_meaningful_numbers(text: str) -> Counter[str]:
    """순번 선택('1번', '2번째')과 6자리 종목코드를 제외한 의미 있는 숫자·연도·기수 토큰을 추출한다."""
    cleaned = _ORDINAL_CHOICE_RE.sub(" ", text)
    cleaned = _STOCK_CODE_RE.sub(" ", cleaned)
    return Counter(_NUMBER_TOKEN_RE.findall(cleaned))


def _has_concrete_query_content(text: str | None, company: str | None = None) -> bool:
    """문자열에 단순 확인·순번 선택·부정·회사명 외 조회할 구체 질의 내용이 있는지 판별한다."""
    raw = (text or "").strip()
    if not raw:
        return False
    working = raw
    if company and company.strip():
        working = re.sub(re.escape(company.strip()), " ", working, flags=re.IGNORECASE)
    for token in _TOKEN_SPLIT_RE.split(working):
        tok = token.strip()
        if not tok:
            continue
        lower = tok.lower()
        if lower in _FILLER_TOKENS or _ORDINAL_TOKEN_RE.fullmatch(lower):
            continue
        stem = lower
        for particle in _TRAILING_FILLER_PARTICLES:
            if len(stem) > len(particle) and stem.endswith(particle):
                stem = stem[: -len(particle)]
                break
        if stem in _FILLER_TOKENS or _ORDINAL_TOKEN_RE.fullmatch(stem):
            continue
        if re.search(r"[A-Za-z0-9가-힣]", stem):
            return True
    return False


def _has_prior_search_turns(recent_turn_summaries: Sequence[dict[str, Any]] | None) -> bool:
    """recent_turn_summaries에 일상/되묻기 외 직전 검색 이력이 있는지 판별한다."""
    if not recent_turn_summaries:
        return False
    for item in recent_turn_summaries:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "").strip()
        if action in _NON_SEARCH_TURN_ACTIONS:
            continue
        topic = str(item.get("standalone_query") or item.get("question") or "").strip()
        if topic:
            return True
    return False


def _max_prior_topic_len(recent_turn_summaries: Sequence[dict[str, Any]] | None) -> int:
    """직전 검색 턴 요약의 standalone_query/question 최대 길이(상한 120자)를 반환한다."""
    if not recent_turn_summaries:
        return 0
    best = 0
    for item in recent_turn_summaries:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "").strip()
        if action in _NON_SEARCH_TURN_ACTIONS:
            continue
        for key in ("standalone_query", "question"):
            val = str(item.get(key) or "").strip()
            if len(val) > best:
                best = len(val)
    return min(best, 120)


def _build_safe_normalized_query(
    *,
    decision_type: Literal["resume_pending", "resolve", "inherit_active"],
    question: str,
    company: str,
    candidate_query: str | None,
    matched_span: str | None,
    pending_question: str | None = None,
    active_company: str | None = None,
    prev_topic_len: int = 0,
) -> str:
    """숫자·연도·기수 토큰 유실 및 과도한 의역을 막고 안전한 normalized_query를 산출한다."""
    q = question.strip()
    if decision_type == "resume_pending":
        pq = (pending_question or "").strip()
        has_pq = bool(pq and _has_concrete_query_content(pq, company))
        base_ref = (
            (pq if company in pq else f"{company} {pq}")
            if has_pq
            else (q if company in q else f"{company} {q}")
        )
        current_nums = _extract_meaningful_numbers(q)
        expected_nums = current_nums if current_nums else _extract_meaningful_numbers(base_ref)
        if has_pq:
            if current_nums:
                fallback = (
                    (q if company in q else f"{company} {q}")
                    if _has_concrete_query_content(q, company)
                    else f"{base_ref} {q}"
                )
            else:
                fallback = base_ref
        else:
            fallback = base_ref

        cand = (candidate_query or "").strip()
        if not cand or company not in cand:
            return fallback

        actual_nums = Counter(_NUMBER_TOKEN_RE.findall(cand))
        for num_tok, count in expected_nums.items():
            if actual_nums.get(num_tok, 0) < count:
                return fallback

        # 보류 질문 기준 길이를 사용해 짧은 확인 응답("어 맞아")에서도 긴 보류 질문이 오폴백되지 않게 보장한다.
        ref_core_len = len(pq) if has_pq else len(q)
        min_len = max(len(company) + 2, int(ref_core_len * 0.5))
        max_len = max(len(base_ref), len(fallback)) + len(company) + len(q) + 30
        if len(cand) < min_len or len(cand) > max_len:
            return fallback
        return cand

    if decision_type == "inherit_active":
        fallback = q if company in q else f"{company} {q}"
        cand = (candidate_query or "").strip()
        if not cand or company not in cand or "\n" in cand or "\r" in cand:
            return fallback
        # 회사명만 단독 반환하거나 조회할 구체 내용이 없으면 폴백한다.
        if not _has_concrete_query_content(cand, company):
            return fallback
        # 타사 전환 시 원문에 없던 직전 활성 회사명이 환각으로 잔존하면 폴백한다.
        if (
            active_company
            and active_company != company
            and active_company not in q
            and active_company in cand
        ):
            return fallback

        # 6자리 종목코드·순번 선택을 제외한 원문의 의미 있는 숫자·연도·기수 토큰은 100% 보존한다.
        expected_nums = _extract_meaningful_numbers(q)
        actual_nums = Counter(_NUMBER_TOKEN_RE.findall(cand))
        for num_tok, count in expected_nums.items():
            if actual_nums.get(num_tok, 0) < count:
                return fallback

        # 짧은 전환 발화는 새 회사명+상속 주제의 간결한 재작성을 허용하고,
        # 구체 지표·기간이 있는 원문은 과도한 축약을 차단한다.
        if _has_concrete_query_content(q, company):
            min_len = max(len(company) + 2, int(len(fallback) * 0.55))
        else:
            min_len = len(company) + 2

        # 직전 주제·기준 연도 복원에 필요한 문맥 확장을 허용하되 과도한 장문·환각은 차단한다.
        bounded_prev = min(max(int(prev_topic_len), 0), 120)
        raw_max = max(len(fallback) + len(company) + 60, len(fallback) + bounded_prev + 30)
        max_len = min(raw_max, max(160, len(fallback) + 60))
        if len(cand) < min_len or len(cand) > max_len:
            return fallback
        return cand

    fallback = _replace_span_once(q, matched_span, company) or f"{company} {q}"

    cand = (candidate_query or "").strip()
    if not cand:
        return fallback
    if company not in cand:
        return fallback

    # 기준 문자열(최소 치환 결과)의 모든 숫자·연도·기수 토큰이 cand에 빠짐없이 보존되어야 한다.
    expected_nums = Counter(_NUMBER_TOKEN_RE.findall(fallback))
    actual_nums = Counter(_NUMBER_TOKEN_RE.findall(cand))
    for num_tok, count in expected_nums.items():
        if actual_nums.get(num_tok, 0) < count:
            return fallback

    # 과도한 축약 또는 장황한 의역을 감지하면 결정론적 최소 치환 폴백으로 대체한다.
    min_len = max(len(company), int(len(fallback) * 0.55))
    max_len = len(fallback) + len(company) + 30
    if len(cand) < min_len or len(cand) > max_len:
        return fallback

    return cand


def _strip_company_for_pending(question: str, target_name: str | None) -> str | None:
    """미보유 기업명과 직후 한국어 조사를 제거해 다음 턴 재개용 보류 질의를 정제한다."""
    q = question.strip()
    if not q:
        return None
    if not target_name or not target_name.strip():
        return q

    name = target_name.strip()
    particle_alt = "|".join(re.escape(p) for p in _POST_COMPANY_PARTICLES)
    # 기업명(+ 선택적 (주))과 바로 뒤따르는 한국어 조사까지 한 번에 제거한다.
    pattern = re.compile(
        re.escape(name) + r"(?:\s*\(주\))?(?:(?:" + particle_alt + r")(?=\s|$|[?!.,]))?",
        re.IGNORECASE,
    )
    cleaned = pattern.sub(" ", q, count=1)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = _LEADING_JUNK_RE.sub("", cleaned).strip()
    # 기업명만 단독 입력해 질문 내용이 남지 않았으면 빈 보류 질의를 만들지 않는다.
    if not cleaned or not re.search(r"[A-Za-z0-9가-힣]", cleaned):
        return None
    return cleaned


def enforce_gatekeeper_guardrails(
    raw_decision: GatekeeperDecision,
    *,
    question: str,
    available_companies: Sequence[str],
    active_company: str | None = None,
    pending_question: str | None = None,
    pending_candidates: Sequence[str] | None = None,
    recent_turn_summaries: Sequence[dict[str, Any]] | None = None,
) -> GatekeeperDecision:
    """Gatekeeper LLM 출력에 화이트리스트·확신도·숫자 보존·보류 질의 정제 안전장치를 강제한다."""
    q = (question or "").strip()
    allowed = _dedupe_companies(available_companies)
    allowed_set = set(allowed)
    valid_candidates = [c for c in _dedupe_companies(raw_decision.candidates) if c in allowed_set]
    valid_pending_cands = [
        c for c in _dedupe_companies(pending_candidates or ()) if c in allowed_set
    ]
    existing_pending_q = (pending_question or "").strip() or None
    decision = raw_decision.decision

    # 0) resume_pending: 카탈로그 화이트리스트 + high 확신도 + 구체 질의 존재 + 보류 질문 숫자/길이 보존 필수
    if decision == "resume_pending":
        comp = (raw_decision.company or "").strip() or None
        preserved_pq = (raw_decision.pending_question or "").strip() or existing_pending_q or None
        if comp is None or comp not in allowed_set:
            return GatekeeperDecision(
                decision="clarify",
                confidence="low",
                company=None,
                candidates=_dedupe_companies([*valid_candidates, *valid_pending_cands]),
                matched_span=raw_decision.matched_span,
                unsupported_company_name=None,
                normalized_query=None,
                pending_question=preserved_pq or q or None,
                user_message=(
                    (raw_decision.user_message or "").strip()
                    or "정확한 발행사를 확인할 수 없습니다. 조회할 기업을 선택해 주세요."
                ),
                reason=f"resume_pending 화이트리스트 외 회사({comp})를 clarify로 강등했습니다.",
            )
        if raw_decision.confidence != "high":
            demoted_candidates = _dedupe_companies([comp, *valid_candidates, *valid_pending_cands])
            return GatekeeperDecision(
                decision="clarify",
                confidence=raw_decision.confidence,
                company=None,
                candidates=demoted_candidates,
                matched_span=raw_decision.matched_span,
                unsupported_company_name=None,
                normalized_query=None,
                pending_question=preserved_pq or q or None,
                user_message=(
                    (raw_decision.user_message or "").strip()
                    or f"'{comp}' 공시를 말씀하신 건가요? 조회할 기업을 선택해 주세요."
                ),
                reason=(
                    f"resume_pending 확신도({raw_decision.confidence})가 high 미만이어서 clarify로 강등했습니다."
                ),
            )
        if not _has_concrete_query_content(
            existing_pending_q, comp
        ) and not _has_concrete_query_content(q, comp):
            demoted_candidates = _dedupe_companies([comp, *valid_candidates, *valid_pending_cands])
            return GatekeeperDecision(
                decision="clarify",
                confidence="medium",
                company=None,
                candidates=demoted_candidates,
                matched_span=raw_decision.matched_span,
                unsupported_company_name=None,
                normalized_query=None,
                pending_question=preserved_pq,
                user_message=(
                    (raw_decision.user_message or "").strip()
                    or f"'{comp}' 공시에서 조회할 지표나 기간을 알려주세요."
                ),
                reason="보류 질문과 현재 턴 모두에 조회할 구체 질의 내용이 없어 clarify로 강등했습니다.",
            )
        safe_query = _build_safe_normalized_query(
            decision_type="resume_pending",
            question=q,
            company=comp,
            candidate_query=raw_decision.normalized_query,
            matched_span=raw_decision.matched_span,
            pending_question=existing_pending_q,
        )
        return raw_decision.model_copy(
            update={
                "company": comp,
                "candidates": _dedupe_companies([comp, *valid_candidates]),
                "normalized_query": safe_query,
                "unsupported_company_name": None,
                "pending_question": existing_pending_q,
            }
        )

    # 1) resolve: 카탈로그 화이트리스트 + high 확신도 필수, 미달 시 clarify 강등
    if decision == "resolve":
        comp = (raw_decision.company or "").strip() or None
        if comp is None or comp not in allowed_set:
            return GatekeeperDecision(
                decision="clarify",
                confidence="low",
                company=None,
                candidates=valid_candidates,
                matched_span=raw_decision.matched_span,
                unsupported_company_name=None,
                normalized_query=None,
                pending_question=(
                    (raw_decision.pending_question or "").strip() or existing_pending_q or q or None
                ),
                user_message=(
                    raw_decision.user_message
                    or "정확한 발행사를 확인할 수 없습니다. 조회할 기업을 선택해 주세요."
                ),
                reason=f"카탈로그 화이트리스트 외 회사({comp})를 clarify로 강등했습니다.",
            )
        if raw_decision.confidence != "high":
            demoted_candidates = _dedupe_companies([comp, *valid_candidates])
            return GatekeeperDecision(
                decision="clarify",
                confidence=raw_decision.confidence,
                company=None,
                candidates=demoted_candidates,
                matched_span=raw_decision.matched_span,
                unsupported_company_name=None,
                normalized_query=None,
                pending_question=(
                    (raw_decision.pending_question or "").strip() or existing_pending_q or q or None
                ),
                user_message=(
                    raw_decision.user_message
                    or f"'{comp}' 공시를 말씀하신 건가요? 조회할 기업을 선택해 주세요."
                ),
                reason=(
                    f"resolve 확신도({raw_decision.confidence})가 high 미만이어서 clarify로 강등했습니다."
                ),
            )
        safe_query = _build_safe_normalized_query(
            decision_type="resolve",
            question=q,
            company=comp,
            candidate_query=raw_decision.normalized_query,
            matched_span=raw_decision.matched_span,
        )
        return raw_decision.model_copy(
            update={
                "company": comp,
                "candidates": _dedupe_companies([comp, *valid_candidates]),
                "normalized_query": safe_query,
                "unsupported_company_name": None,
                "pending_question": None,
            }
        )

    # 2) inherit_active: 직전 대화 문맥(활성 회사 또는 직전 검색 이력) 및 화이트리스트 검증, 미달 시 clarify 강등
    if decision == "inherit_active":
        active_clean = (active_company or "").strip() or None
        target = (raw_decision.company or active_clean or "").strip() or None
        has_valid_active = bool(active_clean and active_clean in allowed_set)
        has_prior_turns = _has_prior_search_turns(recent_turn_summaries)
        if not (has_valid_active or has_prior_turns) or target is None or target not in allowed_set:
            return GatekeeperDecision(
                decision="clarify",
                confidence="low",
                company=None,
                candidates=valid_candidates,
                matched_span=None,
                unsupported_company_name=None,
                normalized_query=None,
                pending_question=(
                    (raw_decision.pending_question or "").strip() or existing_pending_q or q or None
                ),
                user_message=(
                    raw_decision.user_message or "어느 기업의 공시를 조회할지 먼저 선택해 주세요."
                ),
                reason="상속할 직전 대화 문맥 또는 카탈로그 발행사가 없어 clarify로 강등했습니다.",
            )
        safe_query = _build_safe_normalized_query(
            decision_type="inherit_active",
            question=q,
            company=target,
            candidate_query=raw_decision.normalized_query,
            matched_span=None,
            active_company=active_clean,
            prev_topic_len=_max_prior_topic_len(recent_turn_summaries),
        )
        return raw_decision.model_copy(
            update={
                "company": target,
                "candidates": valid_candidates,
                "normalized_query": safe_query,
                "unsupported_company_name": None,
                "pending_question": None,
            }
        )

    # 3) unsupported_company: 미보유 기업명을 제거한 정제 pending_question 보장(부재 시 기존 보류 질문 보존)
    if decision == "unsupported_company":
        unsupported_name = (
            raw_decision.unsupported_company_name or raw_decision.matched_span or ""
        ).strip() or None
        raw_pending = (raw_decision.pending_question or "").strip()
        if (
            raw_pending
            and (unsupported_name is None or unsupported_name.lower() not in raw_pending.lower())
            and re.search(r"[A-Za-z0-9가-힣]", raw_pending)
        ):
            cleaned_pending: str | None = raw_pending
        else:
            stripped = _strip_company_for_pending(q, unsupported_name)
            if stripped and _has_concrete_query_content(stripped):
                cleaned_pending = stripped
            else:
                cleaned_pending = existing_pending_q or stripped

        default_msg = (
            f"현재 FinDart에는 '{unsupported_name}'의 공시 문서가 등록되어 있지 않습니다. "
            "아래 조회 가능한 기업 중 선택하시면 동일한 질문을 이어서 조회해 드립니다."
            if unsupported_name
            else "요청하신 기업의 공시 문서가 현재 등록되어 있지 않습니다. 아래 조회 가능한 기업을 선택해 주세요."
        )
        return raw_decision.model_copy(
            update={
                "company": None,
                "candidates": valid_candidates,
                "unsupported_company_name": unsupported_name,
                "normalized_query": None,
                "pending_question": cleaned_pending,
                "user_message": (raw_decision.user_message or "").strip() or default_msg,
            }
        )

    # 4) clarify: 화이트리스트 후보 필터링 및 기존 보류 질문 연쇄 보존
    if decision == "clarify":
        pending_q = (raw_decision.pending_question or "").strip() or existing_pending_q or q or None
        default_clarify = (
            "어느 기업의 공시를 조회할까요? 아래 기업 중 선택하거나 기업명을 알려주세요."
        )
        return raw_decision.model_copy(
            update={
                "company": None,
                "candidates": valid_candidates,
                "normalized_query": None,
                "unsupported_company_name": None,
                "pending_question": pending_q,
                "user_message": (raw_decision.user_message or "").strip() or default_clarify,
            }
        )

    # 5) search_all / out_of_scope
    if decision == "out_of_scope":
        default_oos = (
            "저는 한국 기업공시(DART) 분석 도우미 FinDart입니다. "
            "기업의 매출·영업이익·배당·사업보고서 등 공시 관련 질문을 입력해 주세요."
        )
        return raw_decision.model_copy(
            update={
                "company": None,
                "candidates": [],
                "normalized_query": None,
                "unsupported_company_name": None,
                "pending_question": None,
                "user_message": (raw_decision.user_message or "").strip() or default_oos,
            }
        )

    return raw_decision.model_copy(
        update={
            "company": None,
            "candidates": [],
            "normalized_query": None,
            "unsupported_company_name": None,
            "pending_question": None,
        }
    )


class QueryGatekeeperClient:
    """OpenAI Responses API(gpt-6-luna) 기반 전단 Query Gatekeeper 클라이언트."""

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        cache_dir: Path | None = None,
        max_output_tokens: int = 600,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 20.0,
        transport: Any | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_output_tokens = int(max_output_tokens)
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        self._timeout_sec = float(timeout_sec)
        self._client: Any | None = None
        self._client_lock = threading.Lock()
        self._transport = transport

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                import httpx
                from openai import OpenAI

                key = self._api_key or os.environ.get("OPENAI_API_KEY")
                if not key:
                    raise RuntimeError(
                        "OPENAI_API_KEY가 설정되지 않아 전단 Query Gatekeeper를 호출할 수 없습니다."
                    )
                client_kwargs: dict[str, Any] = {
                    "api_key": key,
                    "timeout": self._timeout_sec,
                }
                resolved_base_url = self._base_url
                if resolved_base_url:
                    resolved_base_url_str = str(resolved_base_url)
                    client_kwargs["base_url"] = resolved_base_url_str
                    if is_loopback_url(resolved_base_url_str):
                        # 로컬 루프백 서버 호출은 시스템 프록시 영향을 받지 않도록 trust_env=False를 적용한다.
                        client_kwargs["http_client"] = httpx.Client(
                            trust_env=False,
                            timeout=self._timeout_sec,
                        )
                self._client = OpenAI(**client_kwargs)
            return self._client

    def _cache_path(self, key_payload: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(_compact_json(key_payload).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    @staticmethod
    def _enforce_strict_schema(node: Any) -> None:
        """Pydantic 생성 JSON 스키마를 OpenAI strict mode 요구사항에 맞게 재귀 보정한다."""
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                props = node.get("properties") or {}
                node["required"] = list(props.keys())
            for val in node.values():
                QueryGatekeeperClient._enforce_strict_schema(val)
        elif isinstance(node, list):
            for item in node:
                QueryGatekeeperClient._enforce_strict_schema(item)

    @staticmethod
    def _build_strict_schema() -> dict[str, Any]:
        try:
            from openai.lib._pydantic import to_strict_json_schema

            return to_strict_json_schema(GatekeeperDecision)
        except Exception:
            schema_dict = GatekeeperDecision.model_json_schema()
            QueryGatekeeperClient._enforce_strict_schema(schema_dict)
            return schema_dict

    @staticmethod
    def _normalize_effort(reasoning_effort: str) -> str:
        eff = (reasoning_effort or "none").strip().lower()
        if eff in _VALID_RESPONSES_EFFORTS:
            return eff
        logger.warning(
            "지원하지 않는 Query Gatekeeper reasoning_effort(%r)를 'none'으로 대체합니다.",
            reasoning_effort,
        )
        return "none"

    def evaluate(
        self,
        *,
        question: str,
        available_companies: Sequence[str],
        active_company: str | None = None,
        recent_turn_summaries: Sequence[dict[str, Any]] | None = None,
        pending_confirmation: str | None = None,
        pending_candidates: Sequence[str] | None = None,
        pending_question: str | None = None,
        last_clarify_message: str | None = None,
        corpus_rev: int = 0,
        reasoning_effort: str = "none",
        use_cache: bool = True,
    ) -> tuple[GatekeeperDecision, dict[str, Any]]:
        """전단 Luna Gatekeeper로 미확정 질의를 7종 판정하고 결정론적 안전장치를 적용해 반환한다."""
        q = (question or "").strip()
        companies_sorted = sorted(_dedupe_companies(available_companies))
        companies_hash = hashlib.sha256(_compact_json(companies_sorted).encode("utf-8")).hexdigest()
        effort = self._normalize_effort(reasoning_effort)
        compact_summaries = [dict(item) for item in (recent_turn_summaries or ())][-6:]
        clean_active = (active_company or "").strip() or None
        clean_pending_confirmation = (pending_confirmation or "").strip() or None
        clean_pending_candidates = _dedupe_companies(pending_candidates or ())
        clean_pending_question = (pending_question or "").strip() or None
        clean_last_clarify = (last_clarify_message or "").strip() or None
        if clean_last_clarify and len(clean_last_clarify) > 300:
            clean_last_clarify = clean_last_clarify[:300]

        payload = {
            "question": q,
            "available_companies": companies_sorted,
            "active_company": clean_active,
            "recent_turn_summaries": compact_summaries,
            "pending_confirmation": clean_pending_confirmation,
            "pending_candidates": clean_pending_candidates,
            "pending_question": clean_pending_question,
            "last_clarify_message": clean_last_clarify,
        }
        schema_dict = self._build_strict_schema()
        cache_key_payload = {
            "stage": "query_gatekeeper_v2",
            "model": self.model,
            "reasoning_effort": effort,
            "corpus_rev": int(corpus_rev),
            "companies_hash": companies_hash,
            "instructions": _GATEKEEPER_INSTRUCTIONS,
            "payload": payload,
            "schema": schema_dict,
            "max_output_tokens": self.max_output_tokens,
        }
        cache_file = self._cache_path(cache_key_payload) if use_cache else None
        if cache_file is not None and cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            raw_parsed = GatekeeperDecision.model_validate(cached["parsed"])
            guarded = enforce_gatekeeper_guardrails(
                raw_parsed,
                question=q,
                available_companies=companies_sorted,
                active_company=clean_active,
                pending_question=clean_pending_question,
                pending_candidates=clean_pending_candidates,
                recent_turn_summaries=compact_summaries,
            )
            meta = {
                **cached["meta"],
                "cache_hit": True,
                "corpus_rev": int(corpus_rev),
                "companies_hash": companies_hash[:16],
            }
            return guarded, meta

        input_text = json.dumps(payload, ensure_ascii=False)
        t0 = time.perf_counter()
        if self._transport is not None:
            raw_json, usage = self._transport(
                model=self.model,
                reasoning_effort=effort,
                instructions=_GATEKEEPER_INSTRUCTIONS,
                input_text=input_text,
                schema_name=GatekeeperDecision.__name__,
                schema=schema_dict,
            )
        else:
            client = self._get_client()
            token_limit = (
                max(self.max_output_tokens, 1400)
                if effort in {"medium", "high"}
                else self.max_output_tokens
            )
            kwargs: dict[str, Any] = {
                "model": self.model,
                "instructions": _GATEKEEPER_INSTRUCTIONS,
                "input": input_text,
                "store": False,
                "max_output_tokens": token_limit,
                "prompt_cache_key": "findart-query-gatekeeper-v2",
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": GatekeeperDecision.__name__,
                        "strict": True,
                        "schema": schema_dict,
                    }
                },
            }
            if effort:
                kwargs["reasoning"] = {"effort": effort}
            resp = client.responses.create(**kwargs)
            raw_json = resp.output_text
            # 추론 토큰 과다로 JSON이 잘린 경우 추론 강도를 낮춰 1회 재시도한다.
            if (getattr(resp, "status", "completed") != "completed" or not raw_json) and effort in {
                "medium",
                "high",
            }:
                kwargs["reasoning"] = {"effort": "none"}
                kwargs["max_output_tokens"] = max(token_limit, 1400)
                resp = client.responses.create(**kwargs)
                raw_json = resp.output_text
            usage_obj = getattr(resp, "usage", None)
            usage = {
                "input_tokens": getattr(usage_obj, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage_obj, "output_tokens", 0) or 0,
                "reasoning_tokens": getattr(
                    getattr(usage_obj, "output_tokens_details", None),
                    "reasoning_tokens",
                    0,
                )
                or 0,
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        try:
            raw_parsed = GatekeeperDecision.model_validate_json(
                raw_json if isinstance(raw_json, str) else json.dumps(raw_json)
            )
        except Exception:
            if self._transport is None and effort != "none":
                return self.evaluate(
                    question=q,
                    available_companies=companies_sorted,
                    active_company=clean_active,
                    recent_turn_summaries=compact_summaries,
                    pending_confirmation=clean_pending_confirmation,
                    pending_candidates=clean_pending_candidates,
                    pending_question=clean_pending_question,
                    last_clarify_message=clean_last_clarify,
                    corpus_rev=corpus_rev,
                    reasoning_effort="none",
                    use_cache=use_cache,
                )
            raise

        guarded = enforce_gatekeeper_guardrails(
            raw_parsed,
            question=q,
            available_companies=companies_sorted,
            active_company=clean_active,
            pending_question=clean_pending_question,
            pending_candidates=clean_pending_candidates,
            recent_turn_summaries=compact_summaries,
        )
        meta = {
            "model": self.model,
            "reasoning_effort": effort,
            "latency_ms": elapsed_ms,
            "cache_hit": False,
            "corpus_rev": int(corpus_rev),
            "companies_hash": companies_hash[:16],
            **usage,
        }
        if cache_file is not None:
            with TemporaryDirectory(dir=cache_file.parent, prefix=".gk-") as tmp:
                tmp_file = Path(tmp) / cache_file.name
                tmp_file.write_text(
                    json.dumps(
                        {"parsed": guarded.model_dump(), "meta": meta},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                tmp_file.replace(cache_file)
        return guarded, meta


__all__ = [
    "GatekeeperConfidenceType",
    "GatekeeperDecision",
    "GatekeeperDecisionType",
    "QueryGatekeeperClient",
    "enforce_gatekeeper_guardrails",
]
