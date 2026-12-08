"""사람 사후 검토 시트, 진단 태그, 점수 집계 및 쌍비교 리포트 모듈."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import re
from typing import Any

from .constants import FAIL, FULL, GRADES, JUDGE_MODES, PARTIAL, SCORING_VERSION
from .grading import check_evidence, grade, grade_pure_llm
from .io import digest, require, unique
from .packet import verify_packet

_HUMAN_FIELDS = ("grade", "reviewed_by", "reason", "coverage", "grounding", "evidence")
_HUMAN_GROUNDING = frozenset({"grounded", "unsupported_minor", "unsupported_core"})
_HUMAN_COVERAGE = frozenset({"sufficient", "partial", "absent"})
_INSUFFICIENT_COVERAGES = frozenset({"absent", "partial"})

# 원천 HF 데이터셋의 상단 5줄 헤더 절단으로 영구 유실된 H2·청크 메타데이터 질문 패턴
_STRIPPED_HEADER_META_PATTERN = re.compile(
    r"(?:H2\s*제목|대제목\s*\(\s*H2\s*\)|몇\s*번째\s*청크|전체\s*청크|청크\s*순번|청크가\s*포함된\s*대제목)",
    re.IGNORECASE,
)

# 문서 제목 헤더가 없는 초단문 본문에서 발행사·문서유형을 묻는 질문 패턴
_HEADER_DEPENDENT_QUESTION_PATTERN = re.compile(
    r"(?:(?:제출|발표|공시|작성|보고)\s*(?:한|하는)?\s*(?:회사|기업|법인|발행사)"
    r"|(?:어느|어떤|무슨)\s*(?:회사|기업|법인|문서|공시|보고서)"
    r"|회사명|기업명|발행사|공시\s*주체|보고\s*회사"
    r"|(?:문서|공시|보고서)\s*(?:유형|종류))"
)

_DOCUMENT_HEADER_MARKERS = ("문서 제목:", "[입력 문서]")
_SHORT_HEADERLESS_BODY_LIMIT = 85


def _extract_context_text(
    contexts_or_text: str | list[dict[str, str]] | None,
) -> str:
    """문자열 또는 ``contexts`` 리스트에서 비교용 평문 텍스트를 추출한다."""
    if contexts_or_text is None:
        return ""
    if isinstance(contexts_or_text, str):
        return contexts_or_text
    if isinstance(contexts_or_text, list):
        parts: list[str] = []
        for entry in contexts_or_text:
            if isinstance(entry, dict):
                text = entry.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(entry, str):
                parts.append(entry)
        return "\n\n".join(parts)
    return ""


def is_stripped_header_artifact(
    question: str, contexts_or_text: str | list[dict[str, str]] | None = None
) -> bool:
    """원천 HF 헤더 절단으로 본문만으로 해결 불가능한 아티팩트 문항 여부를 판별한다."""
    if not isinstance(question, str) or not question.strip():
        return False
    if _STRIPPED_HEADER_META_PATTERN.search(question):
        return True
    if not _HEADER_DEPENDENT_QUESTION_PATTERN.search(question):
        return False

    body = _extract_context_text(contexts_or_text).strip()
    if not body:
        return False
    if any(marker in body for marker in _DOCUMENT_HEADER_MARKERS):
        return False
    return len(body) < _SHORT_HEADERLESS_BODY_LIMIT


def human_sheet(
    pack: dict[str, Any], ids: list[int] | None = None
) -> list[dict[str, Any]]:
    """검증된 패킷 내 'ok' 문항을 대상으로 블라인드 사람 검수 시트 템플릿을 생성한다."""
    verify_packet(pack)
    indexed = unique(pack["cases"], "question_id")
    selected = list(indexed) if ids is None else ids
    require(
        isinstance(selected, list)
        and bool(selected)
        and len(selected) == len(set(selected))
        and all(type(qid) is int and qid in indexed for qid in selected),
        "Unknown or duplicate human IDs",
    )
    return [
        {
            "question_id": qid,
            "request_id": indexed[qid]["request_id"],
            **indexed[qid]["task"],
            "reviewed_by": "",
            "reason": "",
            "grade": "",
            "coverage": "",
            "grounding": "",
            "evidence": [],
        }
        for qid in selected
        if indexed[qid]["status"] == "ok"
    ]


def human_decision(case: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """단일 문항에 대해 작성 완료된 사람 판정 레코드를 검증하고 추출한다."""
    require(
        row["grade"] in GRADES
        and bool(row["reviewed_by"].strip())
        and bool(row["reason"].strip()),
        "Human decision needs a grade, reviewer and reason",
    )
    require(
        row["grounding"] in _HUMAN_GROUNDING and row["coverage"] in _HUMAN_COVERAGE,
        "Invalid human diagnosis",
    )
    require(isinstance(row["evidence"], list), "Human evidence must be a list")
    for ev in row["evidence"]:
        require(ev is not None, "Empty human evidence")
        check_evidence(ev, case["task"]["contexts"])

    if row["grade"] == FULL:
        require(
            row["grounding"] == "grounded" and row["coverage"] == "sufficient",
            "Full credit requires sufficient support",
        )
        if any(fact.get("kind") != "limit" for fact in case["task"]["key"]["facts"]):
            require(row["evidence"], "Full factual answer needs actual source evidence")

    return {
        "reviewed_by": row["reviewed_by"],
        "grade": row["grade"],
        "coverage": row["coverage"],
        "grounding": row["grounding"],
        "reason": row["reason"],
        "evidence": row["evidence"],
    }


def diagnostics(row: dict[str, Any], mode: str) -> list[str]:
    """채점된 문항 행에 대해 사람이 읽기 쉬운 진단 태그 목록을 계산한다."""
    tags: list[str] = []
    length_signal = row["generation"]["length_signal"]
    if length_signal == "confirmed_limit":
        tags.append("출력 한도 종료")
    elif length_signal == "at_cap_only":
        tags.append("출력 한도 도달 추정")

    if row["status"] != "ok":
        tags.append("실행 실패 또는 빈 응답")
    if row.get("coverage") in {"partial", "absent"}:
        tags.append("검색·문맥 근거 부족" if mode == "rag" else "지정 원문 근거 부족")
    if row.get("grounding") in {"unsupported_minor", "unsupported_core"}:
        tags.append("실제 지문 밖 주장")
    if row["grade"] in (PARTIAL, FAIL) and row.get("coverage") == "sufficient":
        tags.append("생성 답변 검토")
    return tags


def agreement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """자동 판정과 사람 판정 간의 완전 일치율 및 혼동 행렬을 계산한다."""
    paired = [
        (row["auto"]["grade"], row["human"]["grade"])
        for row in rows
        if row["auto"] and row["auto"]["grade"] is not None and row["human"]
    ]
    matrix = Counter(paired)
    return {
        "paired": len(paired),
        "exact": sum(matrix[g, g] for g in GRADES),
        "auto_full_human_fail": matrix[FULL, FAIL],
        "matrix_auto_to_human": {
            auto_grade: {
                human_grade: matrix[auto_grade, human_grade] for human_grade in GRADES
            }
            for auto_grade in GRADES
        },
    }


def review_needed(ids: Iterable[int]) -> dict[str, Any]:
    """사람 검토가 필요한 문항 ID를 중복 제거·정렬해 요약한다."""
    questions = sorted(set(ids))
    return {"count": len(questions), "question_ids": questions}


def _score_case(
    case: dict[str, Any],
    auto_by_request: dict[str, dict[str, Any]],
    human_by_request: dict[str, dict[str, Any]],
    judge_meta: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    request_id = case["request_id"]
    status = case["status"]
    contexts = case["task"]["contexts"]

    row: dict[str, Any] = {
        "question_id": case["question_id"],
        "request_id": request_id,
        "trace_id": case["trace_id"],
        "context_digest": None if contexts is None else digest(contexts),
        "expected_document": case["expected_document"],
        "generation": case["generation"],
        "stripped_header_artifact": is_stripped_header_artifact(
            case["task"]["question"], contexts
        ),
        "status": status,
        "auto": None,
        "human": None,
        "grade": None,
    }

    if status == "ok":
        auto_review = auto_by_request.get(request_id, {})
        judge_mode = judge_meta.get("judge_mode", "hybrid")
        grader = grade_pure_llm if judge_mode == "pure_llm" else grade
        if "result" in auto_review:
            try:
                row["auto"] = grader(case, auto_review["result"])
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                row["judge_error"] = str(exc)
        elif judge_meta.get("kind") != "human_only":
            row["judge_error"] = auto_review.get("error", "missing judgment")

        if request_id in human_by_request:
            override = human_by_request[request_id]
            if any(override.get(field) for field in _HUMAN_FIELDS):
                row["human"] = human_decision(case, override)

        decision = row["human"] or row["auto"]
        if decision:
            row["grade"] = decision["grade"]
            row["coverage"] = decision["coverage"]
            row["grounding"] = decision["grounding"]

    row["diagnostics"] = diagnostics(row, mode)
    return row


def score(
    pack: dict[str, Any],
    reviews: dict[str, Any] | None = None,
    overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """자동 Judge 판정, 사람 사후 정정, 또는 둘 다를 반영해 패킷 전체를 채점한다."""
    verify_packet(pack)
    if reviews is None:
        require(overrides is not None, "Supply automatic or human reviews")
        reviews = {
            "judge": {"kind": "human_only"},
            "rows": [],
            "protocol": pack["protocol"],
        }
    else:
        require(
            isinstance(reviews["judge"], dict)
            and bool(reviews["judge"]["model"].strip())
            and bool(reviews["judge"]["revision"].strip()),
            "Record judge model and revision",
        )
        judge_mode = reviews["judge"].get("judge_mode", "hybrid")
        require(judge_mode in JUDGE_MODES, f"Unknown judge mode: {judge_mode}")
    require(
        reviews["protocol"] == pack["protocol"], "Reviews use another grading protocol"
    )

    auto_by_request = unique(reviews["rows"], "request_id")
    human_by_request = unique(overrides or [], "request_id")
    ok_request_ids = {
        case["request_id"] for case in pack["cases"] if case["status"] == "ok"
    }
    require(
        set(auto_by_request) <= ok_request_ids
        and set(human_by_request) <= ok_request_ids,
        "Review refers to a stale or unknown answer",
    )

    mode = pack["protocol"]["mode"]
    scored_rows = [
        _score_case(case, auto_by_request, human_by_request, reviews["judge"], mode)
        for case in pack["cases"]
    ]
    pending_ids = (
        row["question_id"]
        for row in scored_rows
        if row["status"] == "ok" and row["grade"] is None
    )
    return {
        "protocol": pack["protocol"],
        "judge": reviews["judge"],
        "key_checked": pack["key_checked"],
        "automatic_complete": all(
            row["status"] == "ok" and row["auto"] is not None for row in scored_rows
        ),
        "review_needed": review_needed(pending_ids),
        "agreement": agreement(scored_rows),
        "rag_breakdown": rag_breakdown(scored_rows),
        "clean_subset": clean_subset(scored_rows),
        "questions": scored_rows,
    }


def counts(rows: list[dict[str, Any]], layer: str | None = None) -> dict[str, Any]:
    """전체 문항 분모를 기준으로 등급별 건수와 완전 충족률을 집계한다."""
    values = [
        (row.get(layer) or {}).get("grade") if layer else row["grade"] for row in rows
    ]
    hist = Counter(values)
    total = len(rows)
    return {
        "total": total,
        "fully_met": hist[FULL],
        "partly_met": hist[PARTIAL],
        "insufficient": hist[FAIL],
        "execution_failures": sum(row["status"] != "ok" for row in rows),
        "pending": sum(
            row["status"] == "ok" and value is None for row, value in zip(rows, values)
        ),
        "full_rate": hist[FULL] / total if total else None,
    }


def rag_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """검색 회수율, 근거 충분 독해율, 근거 부족 시 무환각 기권율을 3단 분리 집계한다."""
    total = len(rows)
    retrieved_count = sum(
        (row.get("expected_document") or {}).get("retrieved") is True for row in rows
    )
    in_contexts_rows = [
        row
        for row in rows
        if (row.get("expected_document") or {}).get("in_contexts") is True
    ]
    sufficient_rows = [row for row in rows if row.get("coverage") == "sufficient"]
    insufficient_rows = [
        row for row in rows if row.get("coverage") in _INSUFFICIENT_COVERAGES
    ]

    in_contexts_count = len(in_contexts_rows)
    sufficient_count = len(sufficient_rows)
    insufficient_total = len(insufficient_rows)
    grounded_count = sum(
        row.get("grounding") == "grounded" for row in insufficient_rows
    )
    unsupported_minor_count = sum(
        row.get("grounding") == "unsupported_minor" for row in insufficient_rows
    )
    unsupported_core_count = sum(
        row.get("grounding") == "unsupported_core" for row in insufficient_rows
    )

    return {
        "retrieval": {
            "total": total,
            "retrieved_count": retrieved_count,
            "retrieved_rate": retrieved_count / total if total else None,
            "in_contexts_count": in_contexts_count,
            "in_contexts_rate": in_contexts_count / total if total else None,
            "sufficient_coverage_count": sufficient_count,
            "sufficient_coverage_rate": sufficient_count / total if total else None,
        },
        "reader_given_sufficient": counts(sufficient_rows),
        "reader_given_in_contexts": counts(in_contexts_rows),
        "abstention_given_insufficient": {
            "total": insufficient_total,
            "grounded_count": grounded_count,
            "grounded_rate": (
                grounded_count / insufficient_total if insufficient_total else None
            ),
            "unsupported_minor_count": unsupported_minor_count,
            "unsupported_core_count": unsupported_core_count,
            "hallucination_rate": (
                (unsupported_minor_count + unsupported_core_count) / insufficient_total
                if insufficient_total
                else None
            ),
        },
    }


def clean_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """원천 헤더 절단 불능 문항을 제외한 유효 문항(Clean-N) 기준 점수를 보조 집계한다."""
    excluded_ids = sorted(
        row["question_id"] for row in rows if row.get("stripped_header_artifact")
    )
    clean_rows = [row for row in rows if not row.get("stripped_header_artifact")]
    return {
        "excluded_count": len(excluded_ids),
        "excluded_question_ids": excluded_ids,
        **counts(clean_rows),
    }


def _summarize_side(
    side_rows: dict[int, dict[str, Any]], panel_ids: list[int]
) -> dict[str, Any]:
    all_rows = list(side_rows.values())
    return {
        "adjudicated": counts(all_rows),
        "automatic": counts(all_rows, "auto"),
        "human_panel": counts([side_rows[qid] for qid in panel_ids], "human"),
        "agreement": agreement(all_rows),
        "diagnostics": dict(
            Counter(tag for row in all_rows for tag in row["diagnostics"])
        ),
        "rag_breakdown": rag_breakdown(all_rows),
        "clean_subset": clean_subset(all_rows),
    }


def _pair_bucket(base_grade: str | None, candidate_grade: str | None) -> str:
    return {
        (True, True): "both",
        (True, False): "base_only",
        (False, True): "candidate_only",
        (False, False): "neither",
    }[(base_grade == FULL, candidate_grade == FULL)]


def compare(
    base: dict[str, Any], candidate: dict[str, Any], scope: str = "sft"
) -> dict[str, Any]:
    """전체 문항 분모를 유지하면서 기준선과 후보 두 채점 결과를 문항 단위로 짝비교한다."""
    require(scope in {"sft", "pipeline"}, "Invalid comparison scope")
    require(
        base["protocol"] == candidate["protocol"]
        and base["judge"] == candidate["judge"],
        "Use the same key, mode, judge model, revision, prompt and settings for both",
    )
    require(
        base["protocol"]["scoring_version"] == SCORING_VERSION,
        "Prepare and rescore both saved predictions with the current grading version",
    )

    left = unique(base["questions"], "question_id")
    right = unique(candidate["questions"], "question_id")
    require(
        bool(left) and left.keys() == right.keys(), "Question lists differ or are empty"
    )

    pairs: dict[str, list[int]] = {
        "both": [],
        "base_only": [],
        "candidate_only": [],
        "neither": [],
        "pending": [],
    }
    human_panel_ids: list[int] = []
    changed_contexts: list[int] = []
    conflicting_coverage: list[int] = []

    for qid, base_row in left.items():
        cand_row = right[qid]
        if (
            base_row["context_digest"] is not None
            and cand_row["context_digest"] is not None
        ):
            if base_row["context_digest"] != cand_row["context_digest"]:
                require(
                    scope == "pipeline",
                    f"{qid}: ordered actual inputs differ in SFT comparison",
                )
                changed_contexts.append(qid)
            elif (
                base_row.get("coverage")
                and cand_row.get("coverage")
                and base_row["coverage"] != cand_row["coverage"]
            ):
                conflicting_coverage.append(qid)

        cap_base = base_row["generation"]["max_new_tokens"]
        cap_cand = cand_row["generation"]["max_new_tokens"]
        if scope == "sft" and cap_base is not None and cap_cand is not None:
            require(
                cap_base == cap_cand,
                f"{qid}: output token budgets differ in SFT comparison",
            )

        if base_row["human"] and cand_row["human"]:
            human_panel_ids.append(qid)

        if any(
            row["grade"] is None and row["status"] == "ok"
            for row in (base_row, cand_row)
        ):
            pairs["pending"].append(qid)
        else:
            pairs[_pair_bucket(base_row["grade"], cand_row["grade"])].append(qid)

    needed = review_needed(pairs["pending"] + conflicting_coverage)
    return {
        "protocol": base["protocol"],
        "judge": base["judge"],
        "scope": scope,
        "pairs": pairs,
        "different_context_ids": changed_contexts,
        "coverage_disagreements": conflicting_coverage,
        "automatic_complete": base["automatic_complete"]
        and candidate["automatic_complete"],
        "review_needed": needed,
        "human_pairs": len(human_panel_ids),
        "human_ids": human_panel_ids,
        "base": _summarize_side(left, human_panel_ids),
        "candidate": _summarize_side(right, human_panel_ids),
        "final_ready": bool(
            base["protocol"]["split"] == "test"
            and base["protocol"]["mode"] == "rag"
            and not needed["count"]
        ),
    }
