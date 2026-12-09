"""근거 인용 검증 및 LLM Judge 판정 기반의 결정론적 루브릭 채점."""

from __future__ import annotations

from typing import Any

from .constants import (
    COVERAGE_STATES,
    EXTRA_ERROR_STATES,
    FAIL,
    FULL,
    GRADES,
    GROUNDING_STATES,
    PARTIAL,
    PASS_STATES,
    UNIT_ERROR_TAG,
    get_config_dir,
    load_policy,
)
from .io import require, unique
from .numeric import number_verdict

_STATED_VERDICTS = frozenset({"pass", "wrong", "unit_missing"})


def _validate_errors(raw_errors: Any) -> list[str]:
    """허용된 오류 태그 목록 및 중복 여부를 검증한다."""
    allowed_errors = load_policy(get_config_dir())["errors"]
    require(
        isinstance(raw_errors, list)
        and all(tag in allowed_errors for tag in raw_errors)
        and len(raw_errors) == len(set(raw_errors)),
        "Invalid error tags",
    )
    return list(raw_errors)


def check_evidence(ev: dict[str, Any] | None, contexts: list[dict[str, str]]) -> None:
    """Judge가 인용한 근거 조각이 실제 모델 입력 문맥에 그대로 존재하는지 검증한다."""
    if ev is None:
        return
    index = ev["index"]
    require(
        type(index) is int
        and 0 <= index < len(contexts)
        and bool(ev["quote"].strip())
        and ev["quote"] in contexts[index]["text"],
        "Evidence is absent from actual model input",
    )


def _validate_decision_schema(
    result: dict[str, Any],
    facts: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], str, str, str, list[str]]:
    observed = unique(result["facts"], "id")
    require(
        facts.keys() == observed.keys(),
        "Judge must assess every required fact exactly once",
    )

    coverage = result["coverage"]
    grounding = result["grounding"]
    extra_error = result["extra_error"]
    require(
        coverage in COVERAGE_STATES
        and grounding in GROUNDING_STATES
        and extra_error in EXTRA_ERROR_STATES
        and bool(result["reason"].strip()),
        "Invalid judge decision",
    )

    return (
        observed,
        coverage,
        grounding,
        extra_error,
        _validate_errors(result["errors"]),
    )


def _evaluate_fact(
    fact: dict[str, Any],
    check: dict[str, Any],
    task: dict[str, Any],
    grounding: str,
    errors: list[str],
) -> str:
    """단일 필수 사실에 대한 답변 인용, 지문 근거, 수치·단위 규칙을 검증한다."""
    verdict = check["verdict"]
    require(verdict in PASS_STATES, "Unknown fact verdict")

    quote = check["answer_quote"]
    evidence = check["evidence"]
    require(isinstance(quote, str) and quote in task["answer"], "Answer quote missing")
    if verdict in _STATED_VERDICTS:
        require(bool(quote.strip()), "A stated claim needs an answer quote")
    check_evidence(evidence, task["contexts"])

    if "number" in fact and verdict in _STATED_VERDICTS:
        # Judge는 해당 수치가 지표 설명과 맞는지 판단하고, 수치/단위 검산은 코드가 강등 판단을 맡는다.
        numeric = number_verdict(check, fact["number"], quote, task)
        if verdict != "wrong":
            verdict = numeric
        if numeric in {"wrong_unit", "unit_missing"} and UNIT_ERROR_TAG not in errors:
            errors.append(UNIT_ERROR_TAG)

    if (
        verdict in {"pass", "unit_missing"}
        and evidence is None
        and fact.get("kind") != "limit"
        and grounding != "unsupported_core"
    ):
        verdict = "review"

    if verdict == "unit_missing" and UNIT_ERROR_TAG not in errors:
        errors.append(UNIT_ERROR_TAG)
    return verdict


def _resolve_grade_label(
    verdicts: dict[str, str],
    coverage: str,
    grounding: str,
    extra_error: str,
) -> str | None:
    """필수 사실 판정과 coverage·grounding으로 최종 등급(완전/부분/미흡 또는 보류)을 산출한다."""
    states = set(verdicts.values())
    if "review" in states or "review" in (coverage, grounding, extra_error):
        return None
    if (
        states & {"wrong", "wrong_unit"}
        or not (states & {"pass", "unit_missing"})
        or grounding == "unsupported_core"
        or extra_error == "core"
    ):
        return FAIL
    if (
        coverage != "sufficient"
        and states == {"pass"}
        and grounding == "grounded"
        and extra_error == "none"
    ):
        return None
    if (
        states & {"missing", "unit_missing"}
        or coverage != "sufficient"
        or extra_error == "minor"
        or grounding == "unsupported_minor"
    ):
        return PARTIAL
    return FULL


def _clear_permitted_unit_omission_tag(
    label: str | None,
    facts: dict[str, dict[str, Any]],
    observed: dict[str, dict[str, Any]],
    errors: list[str],
) -> None:
    """단위 생략이 허용된 완전 충족 답변에서 불필요한 '단위·환산 오류' 태그를 제거한다."""
    if label != FULL or UNIT_ERROR_TAG not in errors:
        return
    for fact_id, fact in facts.items():
        if (
            fact.get("number", {}).get("allow_unit_omission")
            and observed[fact_id]["verdict"] == "unit_missing"
        ):
            errors.remove(UNIT_ERROR_TAG)
            break


def grade(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """실제 답변·문맥과 대조해 LLM Judge 판정을 검증하고 최종 등급을 계산한다."""
    task = case["task"]
    facts = unique(task["key"]["facts"], "id")
    observed, coverage, grounding, extra_error, errors = _validate_decision_schema(result, facts)

    verdicts = {
        fact_id: _evaluate_fact(fact, observed[fact_id], task, grounding, errors)
        for fact_id, fact in facts.items()
    }
    label = _resolve_grade_label(verdicts, coverage, grounding, extra_error)
    _clear_permitted_unit_omission_tag(label, facts, observed, errors)

    return {
        "grade": label,
        "fact_verdicts": verdicts,
        "coverage": coverage,
        "grounding": grounding,
        "errors": errors,
        "detail": result,
    }


def _extract_pure_fact_verdicts(
    result: dict[str, Any],
    expected_fact_ids: set[str],
) -> dict[str, str]:
    raw_verdicts = result.get("fact_verdicts")
    if isinstance(raw_verdicts, dict):
        verdicts: dict[str, str] = {}
        for fact_id, verdict in raw_verdicts.items():
            require(fact_id in expected_fact_ids, f"Unknown fact id: {fact_id}")
            require(verdict in PASS_STATES, f"Unknown fact verdict: {verdict}")
            verdicts[fact_id] = verdict
        return verdicts

    raw_facts = result.get("facts")
    if isinstance(raw_facts, list):
        observed = unique(raw_facts, "id")
        verdicts = {}
        for fact_id, item in observed.items():
            require(fact_id in expected_fact_ids, f"Unknown fact id: {fact_id}")
            verdict = item.get("verdict")
            require(verdict in PASS_STATES, f"Unknown fact verdict: {verdict}")
            verdicts[fact_id] = verdict
        return verdicts

    return {}


def grade_pure_llm(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """정규식 수치 덮어쓰기 없이 순수 LLM Judge의 직접 등급과 판정 스키마를 검증한다."""
    require(isinstance(result, dict), "Pure judge decision must be a JSON object")

    raw_grade = result.get("grade")
    require(raw_grade in GRADES or raw_grade is None, "Invalid judge grade")

    coverage = result.get("coverage", "sufficient")
    grounding = result.get("grounding", "grounded")
    reason = result.get("reason", "")
    require(
        coverage in COVERAGE_STATES
        and grounding in GROUNDING_STATES
        and isinstance(reason, str)
        and bool(reason.strip()),
        "Invalid pure judge coverage, grounding, or reason",
    )

    errors = _validate_errors(result.get("errors", []))
    expected_fact_ids = {fact["id"] for fact in case["task"]["key"]["facts"]}
    fact_verdicts = _extract_pure_fact_verdicts(result, expected_fact_ids)

    extra_error = result.get("extra_error")
    if extra_error is not None:
        require(extra_error in EXTRA_ERROR_STATES, "Invalid extra_error state")

    final_grade = raw_grade
    if (
        coverage == "review"
        or grounding == "review"
        or extra_error == "review"
        or "review" in fact_verdicts.values()
    ):
        final_grade = None

    return {
        "grade": final_grade,
        "fact_verdicts": fact_verdicts,
        "coverage": coverage,
        "grounding": grounding,
        "errors": errors,
        "detail": result,
    }
