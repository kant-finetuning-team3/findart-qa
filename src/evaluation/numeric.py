"""금융 수치, 단위, 화폐 배수 환산 및 반올림 규칙의 결정론적 검증."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import re
from typing import Any

from .constants import ALIASES, AMOUNT, MONEY, UNIT_PATTERN, UNITS
from .io import decimal

_PRECEDING_SCALE_RE = re.compile(r"\d\s*[조억만천]\s*$")
_FOLLOWING_AMOUNT_RE = re.compile(r"\s*\d[\d,]*\s*(?:천|만|억|조|원)")
_UNIT_SCAN_RE = re.compile(UNIT_PATTERN, re.IGNORECASE)


@dataclass(frozen=True)
class ParsedAmount:
    """인용된 수치 표현의 구조화된 파싱 결과."""

    literal: str
    value_text: str
    raw_unit: str

    @property
    def has_unit(self) -> bool:
        return bool(self.raw_unit)

    def to_decimal(self) -> Decimal:
        normalized = self.value_text.replace(",", "").replace("−", "-")
        return decimal(normalized)


def normalize_unit(text: str) -> str:
    """단위 문자열의 공백·대소문자 및 한글/ISO 별칭을 정규화한다."""
    compact = "".join(text.lower().split())
    return ALIASES.get(compact, compact)


def parse_amount(literal: Any) -> ParsedAmount | None:
    """인용된 수치 표현(예: '1,000원', '-75.3%p')을 값과 단위로 파싱한다."""
    if not isinstance(literal, str) or not literal.strip():
        return None
    stripped = literal.strip()
    match = AMOUNT.fullmatch(stripped)
    if not match:
        return None
    return ParsedAmount(
        literal=stripped,
        value_text=match.group("value"),
        raw_unit=match.group("unit") or "",
    )


def find_verified_literal_spans(
    parsed: ParsedAmount,
    answer_quote: str,
    answer_text: str,
) -> list[re.Match[str]]:
    """부호·자릿수·단위 경계 가드를 적용해 answer_quote 내부의 리터럴 위치를 찾는다.

    Judge가 음수의 부호 일부만 인용하거나, 뒤따르는 단위(예: '1000원' 중 '1000')를
    누락하거나, '%p'를 '%'로 잘라 인용하는 오류를 차단한다.
    """
    next_unit = rf"(?:\s*(?:{UNIT_PATTERN}))"
    if parsed.has_unit:
        after_guard = r"(?![\d%％pP]|[.,]\d)"
    else:
        after_guard = rf"(?![\d%％pP]|[.,]\d|{next_unit})"

    pattern = r"(?<![\d.,+−-])" + re.escape(parsed.literal) + after_guard
    literal_matches = list(re.finditer(pattern, answer_text, re.IGNORECASE))
    quote_starts = [
        m.start() for m in re.finditer(re.escape(answer_quote), answer_text)
    ]
    quote_len = len(answer_quote)

    return [
        match
        for match in literal_matches
        if any(
            start <= match.start() and match.end() <= start + quote_len
            for start in quote_starts
        )
    ]


def has_ambiguous_surrounding_notation(
    answer_text: str,
    span: re.Match[str],
    value_text: str,
) -> bool:
    """주변 문맥이 괄호 음수 표기나 복합 한글 수사 표기를 시사하면 True를 반환한다."""
    before = answer_text[: span.start()]
    after = answer_text[span.end() :]

    parenthesized_unsigned = (
        before.endswith("(")
        and after.startswith(")")
        and not value_text.startswith(("+", "-", "−"))
    )
    return bool(
        parenthesized_unsigned
        or _PRECEDING_SCALE_RE.search(before)
        or _FOLLOWING_AMOUNT_RE.match(after)
    )


def _resolve_inherited_unit(check: dict[str, Any], task: dict[str, Any]) -> str | None:
    """답변 표 머리글이나 질문의 출력 단위에서 상속된 단위를 검증한다.

    '백만원'이나 '억원' 표기에서 짧은 단위 '원'만 잘못 추출하는 오류를 막는다.
    """
    basis = check["unit_basis"]
    evidence = check.get("unit_quote", "")
    container = task[basis]
    raw_unit = check.get("unit", "")
    normalized = normalize_unit(raw_unit) if isinstance(raw_unit, str) else ""

    if (
        not isinstance(evidence, str)
        or not evidence.strip()
        or evidence not in container
        or not isinstance(raw_unit, str)
        or not raw_unit.strip()
        or raw_unit not in evidence
        or normalized not in UNITS
    ):
        return None

    unit_spans = list(_UNIT_SCAN_RE.finditer(container))
    evidence_starts = [m.start() for m in re.finditer(re.escape(evidence), container)]
    evidence_len = len(evidence)

    for start in evidence_starts:
        overlapping_units = {
            normalize_unit(span.group())
            for span in unit_spans
            if span.start() < start + evidence_len and start < span.end()
        }
        if overlapping_units == {normalized}:
            return normalized
    return None


def _matches_expected_value(actual: Decimal, expected: dict[str, Any]) -> bool:
    """실제 수치가 허용 오차 및 허용 반올림 자릿수 기준에 부합하는지 비교한다."""
    target_value = decimal(expected["value"])
    tolerance = decimal(expected.get("tolerance", "0"))
    if abs(actual - target_value) <= tolerance:
        return True
    for places in expected.get("round_places", []):
        rounded = target_value.quantize(
            Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP
        )
        if actual == rounded:
            return True
    return False


def number_verdict(
    check: dict[str, Any],
    expected: dict[str, Any],
    quote: str,
    task: dict[str, Any],
) -> str:
    """Judge의 수치 사실 판정을 기대 값·단위 기준으로 결정론적으로 재검증한다.

    반환값: 'pass', 'unit_missing', 'wrong', 'wrong_unit', 'review' 중 하나.
    """
    parsed = parse_amount(check.get("number_quote", ""))
    if parsed is None:
        return "review"

    answer_text = task["answer"]
    spans = find_verified_literal_spans(parsed, quote, answer_text)
    if not spans:
        return "review"
    if any(
        has_ambiguous_surrounding_notation(answer_text, span, parsed.value_text)
        for span in spans
    ):
        return "review"

    unit = normalize_unit(parsed.raw_unit)
    if not unit and check.get("unit_basis") in {"answer", "question"}:
        inherited = _resolve_inherited_unit(check, task)
        if inherited is None:
            return "review"
        unit = inherited

    if unit and unit not in UNITS:
        return "review"

    actual = parsed.to_decimal()
    target_unit = expected["unit"]
    if unit in MONEY and target_unit in MONEY:
        actual = actual * MONEY[unit] / MONEY[target_unit]
    elif unit and unit != target_unit:
        return "wrong_unit"

    unit_known = bool(unit) or expected.get("allow_unit_omission", False)
    if not _matches_expected_value(actual, expected):
        return "wrong" if unit_known else "review"
    return "pass" if unit_known else "unit_missing"
