"""순수 LLM Judge 보정 패널 관리, 앵커 선정 및 게이트 일치율 검증 모듈."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path
import random
from typing import Any

from .constants import (
    FAIL,
    FULL,
    GRADES,
    get_config_dir,
    load_policy,
    load_pure_judge_prompt,
)
from .io import load, require, rows, unique

DEFAULT_CALIBRATION_THRESHOLDS: dict[str, float | int] = {
    "min_exact_accuracy": 0.85,
    "min_cohens_kappa": 0.75,
    "min_weighted_kappa": 0.80,
    "max_critical_false_passes": 0,
    "max_review_rate": 0.15,
}

_HUMAN_COVERAGE = frozenset({"sufficient", "partial", "absent"})
_HUMAN_GROUNDING = frozenset({"grounded", "unsupported_minor", "unsupported_core"})


def render_calibrated_prompt(
    base_prompt: str | None = None,
    anchors: Iterable[dict[str, Any]] | None = None,
) -> str:
    """순수 LLM Judge 시스템 프롬프트에 보정 앵커 예시를 결합한다."""
    prompt_text = (
        load_pure_judge_prompt(get_config_dir())
        if base_prompt is None
        else base_prompt
    ).strip()
    anchor_list = list(anchors or [])
    if not anchor_list:
        return prompt_text

    sections = [prompt_text, "\n\n## 사람 보정 기준 예시 (Calibration Anchors)"]
    for idx, item in enumerate(anchor_list, 1):
        human = item.get("human") or item
        example_payload = {
            "question_id": item.get("question_id"),
            "question": item.get("question", ""),
            "expected_facts": (item.get("key") or {}).get("facts", []),
            "answer": item.get("answer", ""),
            "human_judgment": {
                "grade": human["grade"],
                "coverage": human.get("coverage", "sufficient"),
                "grounding": human.get("grounding", "grounded"),
                "errors": human.get("errors", []),
                "reason": human["reason"],
            },
        }
        sections.append(
            f"\n### 예시 {idx}\n```json\n"
            + json.dumps(example_payload, ensure_ascii=False, indent=2)
            + "\n```"
        )
    return "".join(sections)


def normalize_calibration_row(record: dict[str, Any]) -> dict[str, Any]:
    """단일 보정 예시 레코드의 필수 필드·등급·오류 태그를 검증하고 정규화한다."""
    require(isinstance(record, dict), "Calibration row must be a JSON object")
    qid = record.get("question_id")
    require(type(qid) is int, "Calibration row requires integer question_id")

    human = record.get("human")
    if human is None:
        human = {
            "grade": record.get("grade"),
            "coverage": record.get("coverage"),
            "grounding": record.get("grounding"),
            "errors": record.get("errors", []),
            "reason": record.get("reason", ""),
            "reviewed_by": record.get("reviewed_by", ""),
        }
    require(isinstance(human, dict), f"{qid}: human judgment must be an object")

    grade_val = human.get("grade")
    require(grade_val in GRADES, f"{qid}: human calibration grade must be in {GRADES}")
    reason = human.get("reason", "")
    reviewed_by = human.get("reviewed_by", "")
    require(
        isinstance(reason, str)
        and bool(reason.strip())
        and isinstance(reviewed_by, str)
        and bool(reviewed_by.strip()),
        f"{qid}: calibration row requires reviewed_by and reason",
    )

    coverage = human.get("coverage", "sufficient")
    grounding = human.get("grounding", "grounded")
    require(
        coverage in _HUMAN_COVERAGE and grounding in _HUMAN_GROUNDING,
        f"{qid}: invalid human coverage or grounding",
    )

    allowed_errors = load_policy(get_config_dir())["errors"]
    errors = human.get("errors", [])
    require(
        isinstance(errors, list) and all(tag in allowed_errors for tag in errors),
        f"{qid}: invalid calibration error tags",
    )

    normalized: dict[str, Any] = {
        "question_id": qid,
        "question": record.get("question", ""),
        "answer": record.get("answer", ""),
        "key": record.get("key"),
        "contexts": record.get("contexts"),
        "anchor": bool(record.get("anchor", False)),
        "human": {
            "grade": grade_val,
            "coverage": coverage,
            "grounding": grounding,
            "errors": list(errors),
            "reason": reason.strip(),
            "reviewed_by": reviewed_by.strip(),
        },
    }
    if "request_id" in record and record["request_id"] is not None:
        normalized["request_id"] = record["request_id"]
    if "status" in record:
        normalized["status"] = record["status"]
    return normalized


def load_calibration_panel(path: str | Path) -> list[dict[str, Any]]:
    """JSON 또는 JSONL 파일에서 보정 기준 패널을 읽어 정규화·중복 검사한다."""
    target = Path(path)
    if target.suffix.lower() == ".jsonl":
        raw_rows = list(rows(target))
    else:
        payload = load(target)
        if isinstance(payload, dict) and "rows" in payload:
            raw_rows = payload["rows"]
        elif isinstance(payload, dict) and "questions" in payload:
            raw_rows = payload["questions"]
        else:
            raw_rows = payload
    require(
        isinstance(raw_rows, list) and bool(raw_rows),
        "Calibration panel must be non-empty",
    )

    normalized = [normalize_calibration_row(row) for row in raw_rows]
    unique(normalized, "question_id")
    return normalized


def select_calibration_anchors(
    panel: Iterable[dict[str, Any]],
    *,
    limit: int = 6,
    max_per_grade: int = 2,
) -> list[dict[str, Any]]:
    """Few-shot Judge 프롬프트에 삽입할 등급별 균형 앵커 예시를 선정한다."""
    require(limit >= 0 and max_per_grade >= 1, "Invalid anchor selection bounds")
    if limit == 0:
        return []

    rows_list = [normalize_calibration_row(row) for row in panel]
    prioritized = sorted(
        rows_list,
        key=lambda row: (
            not row["anchor"],
            not bool(row["human"]["errors"]),
            row["question_id"],
        ),
    )

    selected: list[dict[str, Any]] = []
    counts_by_grade: Counter[str] = Counter()
    for row in prioritized:
        grade_val = row["human"]["grade"]
        if counts_by_grade[grade_val] >= max_per_grade:
            continue
        selected.append(
            {
                "question_id": row["question_id"],
                "question": row["question"],
                "answer": row["answer"],
                "key": row["key"],
                "human": row["human"],
            }
        )
        counts_by_grade[grade_val] += 1
        if len(selected) >= limit:
            break
    return selected


def split_anchors_and_eval_panel(
    panel: Iterable[dict[str, Any]],
    *,
    limit: int = 6,
    max_per_grade: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """보정 패널을 서로 겹치지 않는 앵커 세트와 Hold-out 검증 패널로 분리한다."""
    normalized = [normalize_calibration_row(row) for row in panel]
    anchors = select_calibration_anchors(
        normalized, limit=limit, max_per_grade=max_per_grade
    )
    anchor_ids = {row["question_id"] for row in anchors}
    holdout = [row for row in normalized if row["question_id"] not in anchor_ids]
    return anchors, holdout


def select_calibration_subset(
    catalog: dict[str, Any],
    ids: Iterable[int],
    *,
    size: int = 30,
    seed: int = 42,
) -> list[int]:
    """수치·한계·다중 사실 문항을 우선 포함해 보정용 문항 부분집합을 층화 추출한다."""
    pool = sorted(set(ids))
    require(
        size >= 1 and bool(pool),
        "Calibration subset size must be >= 1 and pool non-empty",
    )
    if size >= len(pool):
        return pool

    indexed = unique(catalog["items"], "question_id")
    require(set(pool) <= indexed.keys(), "Calibration IDs missing from catalog")

    priority_ids: list[int] = []
    multi_ids: list[int] = []
    standard_ids: list[int] = []

    for qid in pool:
        facts = indexed[qid]["facts"]
        has_limit = any(fact.get("kind") == "limit" for fact in facts)
        has_number = any("number" in fact for fact in facts)
        if has_limit or has_number:
            priority_ids.append(qid)
        elif len(facts) >= 4:
            multi_ids.append(qid)
        else:
            standard_ids.append(qid)

    rng = random.Random(seed)
    chosen: list[int] = []
    for bucket in (priority_ids, multi_ids, standard_ids):
        remaining = size - len(chosen)
        if remaining <= 0:
            break
        if len(bucket) <= remaining:
            chosen.extend(bucket)
        else:
            chosen.extend(rng.sample(bucket, remaining))
    return sorted(chosen)


def cohens_kappa(
    y_true: list[str],
    y_pred: list[str],
    *,
    labels: tuple[str, ...] = GRADES,
    quadratic_weighted: bool = False,
) -> float | None:
    """두 라벨 목록의 비가중 또는 2차 가중 Cohen's kappa를 계산한다."""
    require(len(y_true) == len(y_pred), "Paired label lists must have identical length")
    total = len(y_true)
    if total == 0:
        return None

    hist_true = Counter(y_true)
    hist_pred = Counter(y_pred)

    if not quadratic_weighted:
        observed = sum(a == b for a, b in zip(y_true, y_pred)) / total
        expected = sum(
            (hist_true[label] / total) * (hist_pred[label] / total) for label in labels
        )
        if expected >= 1.0:
            return 1.0 if observed == 1.0 else None
        return (observed - expected) / (1.0 - expected)

    span = len(labels) - 1
    require(span > 0, "Weighted kappa requires at least two labels")
    matrix = Counter(zip(y_true, y_pred))

    num = 0.0
    den = 0.0
    for i, label_i in enumerate(labels):
        for j, label_j in enumerate(labels):
            weight = ((i - j) / span) ** 2
            observed_p = matrix[(label_i, label_j)] / total
            expected_p = (hist_true[label_i] / total) * (hist_pred[label_j] / total)
            num += weight * observed_p
            den += weight * expected_p

    if den == 0.0:
        return 1.0 if num == 0.0 else None
    return 1.0 - (num / den)


def _per_class_metrics(
    y_true: list[str], y_pred: list[str]
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for label in GRADES:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else (0.0 if precision is not None and recall is not None else None)
        )
        metrics[label] = {
            "support": tp + fn,
            "predicted": tp + fp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return metrics


def _evaluate_gate(
    *,
    accuracy: float | None,
    kappa: float | None,
    weighted_kappa: float | None,
    critical_false_passes: int,
    review_rate: float | None,
    thresholds: dict[str, float | int],
) -> dict[str, Any]:
    failures: list[str] = []
    if accuracy is None or accuracy < thresholds["min_exact_accuracy"]:
        failures.append(
            f"exact_accuracy {accuracy} < {thresholds['min_exact_accuracy']}"
        )
    if kappa is None or kappa < thresholds["min_cohens_kappa"]:
        failures.append(f"cohens_kappa {kappa} < {thresholds['min_cohens_kappa']}")
    if weighted_kappa is None or weighted_kappa < thresholds["min_weighted_kappa"]:
        failures.append(
            f"weighted_kappa {weighted_kappa} < {thresholds['min_weighted_kappa']}"
        )
    if critical_false_passes > thresholds["max_critical_false_passes"]:
        failures.append(
            f"critical_false_passes {critical_false_passes} > {thresholds['max_critical_false_passes']}"
        )
    if review_rate is None or review_rate > thresholds["max_review_rate"]:
        failures.append(f"review_rate {review_rate} > {thresholds['max_review_rate']}")
    return {"passed": not failures, "thresholds": thresholds, "failures": failures}


def evaluate_calibration(
    panel: Iterable[dict[str, Any]],
    auto_results: Iterable[dict[str, Any]],
    *,
    thresholds: dict[str, float | int] | None = None,
) -> dict[str, Any]:
    """기준 패널 대비 자동 Judge 결과의 일치율·카파·치명적 오판 및 게이트 통과 여부를 산출한다."""
    human_by_qid = unique(
        (normalize_calibration_row(row) for row in panel), "question_id"
    )
    require(bool(human_by_qid), "Calibration panel cannot be empty")
    auto_by_qid = unique(auto_results, "question_id")
    require(
        set(human_by_qid) <= set(auto_by_qid),
        "Judge results missing calibration question IDs",
    )

    y_true_eval: list[str] = []
    y_pred_eval: list[str] = []
    confusion: dict[str, dict[str, int]] = {h: {a: 0 for a in GRADES} for h in GRADES}
    disagreements: list[dict[str, Any]] = []
    pending_review_ids: list[int] = []

    for qid in sorted(human_by_qid):
        h_info = human_by_qid[qid]["human"]
        a_row = auto_by_qid[qid]
        auto_grade = a_row.get("grade")
        if auto_grade is None and isinstance(a_row.get("auto"), dict):
            auto_grade = a_row["auto"].get("grade")
        auto_reason = (a_row.get("detail") or {}).get("reason") or (
            (a_row.get("auto") or {}).get("detail") or {}
        ).get("reason", "")

        if auto_grade is None:
            pending_review_ids.append(qid)
            disagreements.append(
                {
                    "question_id": qid,
                    "human_grade": h_info["grade"],
                    "auto_grade": None,
                    "is_critical": False,
                    "human_reason": h_info["reason"],
                    "auto_reason": auto_reason,
                }
            )
            continue

        require(auto_grade in GRADES, f"{qid}: unexpected judge grade {auto_grade!r}")
        y_true_eval.append(h_info["grade"])
        y_pred_eval.append(auto_grade)
        confusion[h_info["grade"]][auto_grade] += 1

        if auto_grade != h_info["grade"]:
            disagreements.append(
                {
                    "question_id": qid,
                    "human_grade": h_info["grade"],
                    "auto_grade": auto_grade,
                    "is_critical": auto_grade == FULL and h_info["grade"] == FAIL,
                    "human_reason": h_info["reason"],
                    "auto_reason": auto_reason,
                }
            )

    total = len(human_by_qid)
    evaluated = len(y_true_eval)
    exact_matches = sum(a == b for a, b in zip(y_true_eval, y_pred_eval))
    critical_false_passes = sum(
        t == FAIL and p == FULL for t, p in zip(y_true_eval, y_pred_eval)
    )

    acc_eval = exact_matches / evaluated if evaluated else None
    acc_overall = exact_matches / total if total else None
    kappa = cohens_kappa(y_true_eval, y_pred_eval, quadratic_weighted=False)
    w_kappa = cohens_kappa(y_true_eval, y_pred_eval, quadratic_weighted=True)
    review_rate = len(pending_review_ids) / total if total else None

    merged_thresholds = dict(DEFAULT_CALIBRATION_THRESHOLDS)
    if thresholds:
        merged_thresholds.update(thresholds)
    gate = _evaluate_gate(
        accuracy=acc_eval,
        kappa=kappa,
        weighted_kappa=w_kappa,
        critical_false_passes=critical_false_passes,
        review_rate=review_rate,
        thresholds=merged_thresholds,
    )

    return {
        "total": total,
        "evaluated": evaluated,
        "pending_review": len(pending_review_ids),
        "pending_review_ids": pending_review_ids,
        "review_rate": review_rate,
        "exact_matches": exact_matches,
        "exact_accuracy_evaluated": acc_eval,
        "exact_accuracy_overall": acc_overall,
        "cohens_kappa": kappa,
        "weighted_kappa": w_kappa,
        "critical_false_passes": critical_false_passes,
        "critical_false_pass_rate": critical_false_passes / evaluated
        if evaluated
        else None,
        "confusion_matrix_human_to_auto": confusion,
        "per_class": _per_class_metrics(y_true_eval, y_pred_eval),
        "disagreements": disagreements,
        "gate": gate,
    }


def _metric_delta(
    candidate: float | int | None, baseline: float | int | None
) -> float | None:
    if candidate is None or baseline is None:
        return None
    return float(candidate) - float(baseline)


def compare_calibration_reports(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
) -> dict[str, Any]:
    """기준 판정기(hybrid 등)와 후보 판정기(pure_llm)의 보정 리포트를 비교한다."""
    return {
        "baseline": baseline_report,
        "candidate": candidate_report,
        "delta": {
            "exact_accuracy_evaluated": _metric_delta(
                candidate_report["exact_accuracy_evaluated"],
                baseline_report["exact_accuracy_evaluated"],
            ),
            "exact_accuracy_overall": _metric_delta(
                candidate_report["exact_accuracy_overall"],
                baseline_report["exact_accuracy_overall"],
            ),
            "cohens_kappa": _metric_delta(
                candidate_report["cohens_kappa"],
                baseline_report["cohens_kappa"],
            ),
            "weighted_kappa": _metric_delta(
                candidate_report["weighted_kappa"],
                baseline_report["weighted_kappa"],
            ),
            "critical_false_passes": (
                candidate_report["critical_false_passes"]
                - baseline_report["critical_false_passes"]
            ),
            "review_rate": _metric_delta(
                candidate_report["review_rate"],
                baseline_report["review_rate"],
            ),
        },
        "candidate_gate_passed": candidate_report["gate"]["passed"],
    }
