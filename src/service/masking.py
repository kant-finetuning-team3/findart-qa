"""한국어 조사 결합에 안전한 개인정보(PII) 탐지·마스킹 유틸리티."""

from __future__ import annotations

import re
from typing import Any

# 이메일: 한국어 조사(으로/에서 등)가 뒤에 붙어도 이메일 본문만 치환한다.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)

# 카드번호: 4-4-4-4(하이픈/공백/무구분) 및 4-6-5 형식, 숫자 경계 lookaround 사용
_CARD_RE = re.compile(
    r"(?<!\d)(?:\d{4}(?:[-\s]?\d{4}){3}|\d{4}[-\s]\d{6}[-\s]\d{5})(?!\d)"
)

# 주민등록번호/외국인등록번호: YYMMDD + [1-8] + 6자리, 조사 결합(900101-1234567로) 안전 처리
_RRN_RE = re.compile(
    r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[-\s]?[1-8]\d{6}(?!\d)"
)

# 전화번호: 휴대폰(01x), 지역번호(02/03x~06x), 인터넷전화(070/050x), 국제번호(+82)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+82[-\s]?(?:10|2|[3-6]\d)|01[016789]|02|0[3-6]\d|070|050\d)[-\s]?\d{3,4}[-\s]?\d{4}(?!\d)"
)

# 계좌번호: 3~4개 하이픈 분절 숫자 그룹 중 총 숫자 길이가 10~16자리인 패턴(ISO 날짜 YYYY-MM-DD 제외)
_HYPHEN_ACCOUNT_RE = re.compile(
    r"(?<!\d)\d{2,6}-\d{2,6}-\d{2,7}(?:-\d{1,4})?(?!\d)"
)

# 계좌 키워드 직후의 하이픈 없는 연속 숫자 계좌번호(10~14자리)
_CONTEXT_ACCOUNT_RE = re.compile(
    r"(계좌(?:번호)?\s*[:：]?\s*)(?<!\d)(\d{10,14})(?!\d)"
)


def _replace_hyphen_account(match: re.Match[str]) -> str:
    """하이픈 분절 숫자가 계좌번호 길이 범위(10~16자리)일 때만 마스킹한다."""
    token = match.group(0)
    digits_only = re.sub(r"\D", "", token)
    if 10 <= len(digits_only) <= 16:
        return "[ACCOUNT]"
    return token


def mask_pii(text: str) -> str:
    """문자열에서 주민번호·전화번호·이메일·카드번호·계좌번호를 한국어 조사를 보존해 마스킹한다."""
    if not text:
        return text
    masked = _EMAIL_RE.sub("[EMAIL]", text)
    masked = _CARD_RE.sub("[CARD]", masked)
    masked = _RRN_RE.sub("[RRN]", masked)
    masked = _PHONE_RE.sub("[PHONE]", masked)
    masked = _HYPHEN_ACCOUNT_RE.sub(_replace_hyphen_account, masked)
    masked = _CONTEXT_ACCOUNT_RE.sub(r"\1[ACCOUNT]", masked)
    return masked


def contains_pii(text: str) -> bool:
    """문자열에 마스킹 대상 개인정보가 포함되어 있는지 여부를 반환한다."""
    if not text:
        return False
    return mask_pii(text) != text


def mask_pii_payload(obj: Any) -> Any:
    """중첩 딕셔너리·리스트·튜플 내부의 모든 문자열에서 PII를 재귀적으로 마스킹한다."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {key: mask_pii_payload(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [mask_pii_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(mask_pii_payload(item) for item in obj)
    return obj
