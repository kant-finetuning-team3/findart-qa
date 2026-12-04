"""코퍼스 로딩, 분할 ID 해석 및 공통 채점표 카탈로그 검증."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .constants import ID_FILES, UNITS, get_config_dir
from .io import decimal, digest, load, require, rows, text_hash, unique


def candidate_questions(prepared: str | Path, split: str) -> dict[int, dict[str, Any]]:
    """선택한 분할('dev', 'calibration', 'test')의 문항 풀을 읽어 반환한다."""
    require(split in ID_FILES, "Unknown split")
    filename = (
        "qa_test_candidates.jsonl"
        if split == "test"
        else "qa_train_dev_candidates.jsonl"
    )
    return unique(rows(Path(prepared) / filename), "question_id")


def corpus(
    prepared: str | Path, split: str
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """분할 문항과 SHA-256 해시 검증을 거친 공시 지문 사전(qa, docs)을 반환한다."""
    prepared_dir = Path(prepared)
    questions = candidate_questions(prepared_dir, split)
    documents = unique(rows(prepared_dir / "rag_documents.jsonl"), "document_id")
    for doc_id, doc in documents.items():
        require(
            text_hash(doc["text"]) == doc_id, f"Document text/hash mismatch: {doc_id}"
        )
    return questions, documents


def checked_ids(values: Any) -> list[int]:
    """비어 있지 않고 중복 없는 정수 문항 ID 배열인지 검증한다 (bool 제외)."""
    require(
        isinstance(values, list)
        and bool(values)
        and all(type(qid) is int for qid in values)
        and len(set(values)) == len(values),
        "IDs must be a nonempty array of unique integers",
    )
    return values


def default_ids(split: str) -> list[int]:
    """활성 설정 디렉터리에서 해당 분할의 공식 문항 ID 목록을 읽어온다."""
    return checked_ids(load(get_config_dir() / "sets" / ID_FILES[split]))


def _validate_numeric_spec(fact: dict[str, Any]) -> None:
    number_spec = fact["number"]
    require(
        fact.get("kind") != "limit" and number_spec["unit"] in UNITS,
        "Invalid expected unit",
    )
    require(
        type(number_spec.get("allow_unit_omission", False)) is bool,
        "Invalid unit omission rule",
    )
    decimal(number_spec["value"])
    require(decimal(number_spec.get("tolerance", "0")) >= 0, "Negative tolerance")
    places = number_spec.get("round_places", [])
    require(
        isinstance(places, list)
        and all(type(place) is int and 0 <= place <= 12 for place in places)
        and len(places) == len(set(places)),
        "Invalid rounding precision",
    )


def validate_item(item: dict[str, Any], source: str) -> None:
    """채점표 한 문항의 필수 사실, 수치 규칙 및 1부터 시작하는 근거 행 번호를 검증한다."""
    require(
        isinstance(item["facts"], list) and bool(item["facts"]), "No required facts"
    )
    facts = unique(item["facts"], "id")
    for fact_id, fact in facts.items():
        require(
            isinstance(fact_id, str) and fact_id.strip() and fact["expect"].strip(),
            "Empty fact",
        )
        require(fact.get("kind", "fact") in {"fact", "limit"}, "Unknown fact kind")
        if "number" in fact:
            _validate_numeric_spec(fact)

    lines = item["evidence_lines"]
    source_lines = source.splitlines()
    require(
        isinstance(lines, list)
        and bool(lines)
        and len(lines) == len(set(lines))
        and all(
            type(line_no) is int
            and 1 <= line_no <= len(source_lines)
            and bool(source_lines[line_no - 1].strip())
            for line_no in lines
        ),
        "Provide valid 1-based gold evidence line numbers",
    )


def check_key(
    key: dict[str, Any],
    qa: dict[int, dict[str, Any]],
    docs: dict[str, dict[str, Any]],
    require_reviewed: bool = False,
) -> dict[str, Any]:
    """채점표가 문항 풀과 공시 지문에 정확히 대응하는지 검증하고 요약을 반환한다."""
    require(
        isinstance(key["version"], str) and key["version"].strip(),
        "Empty answer key version",
    )
    items = unique(key["items"], "question_id")
    require(items, "Empty evaluation set")

    for doc_id, lines in key.get("source_lines", {}).items():
        require(
            doc_id in docs and lines == docs[doc_id]["text"].splitlines(),
            "Authoring excerpts differ from corpus",
        )

    human_reviewed = 0
    for qid, item in items.items():
        require(
            type(qid) is int
            and qid in qa
            and qa[qid]["expected_document_ids"] == [item["document_id"]],
            f"{qid}: question pool or source mismatch",
        )
        require(
            item.get("question", qa[qid]["question"]) == qa[qid]["question"],
            f"{qid}: key question differs from source",
        )
        try:
            validate_item(item, docs[item["document_id"]]["text"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{qid}: {exc}") from exc

        reviewer = item.get("reviewed_by")
        if isinstance(reviewer, str) and reviewer.strip():
            human_reviewed += 1

    require(
        not require_reviewed or human_reviewed == len(items),
        "Some answer keys await human review",
    )
    return {
        "split": key.get("split", "all"),
        "questions": len(items),
        "human_reviewed": human_reviewed,
        "key_hash": digest(key),
    }


def select_key(
    catalog: dict[str, Any],
    prepared: str | Path,
    split: str,
    ids: list[int] | None = None,
) -> dict[str, Any]:
    """공통 채점표에서 지정한 분할·ID에 해당하는 기준만 정렬해 동결한다."""
    members = default_ids(split)
    if split == "test" and ids is None:
        ids = load(get_config_dir() / "sets/test-200.json")
    selected = members if ids is None else checked_ids(ids)
    require(set(selected) <= set(members), f"IDs outside the {split} set")

    indexed = unique(catalog["items"], "question_id")
    require(
        set(selected) <= indexed.keys(),
        "Selected IDs are missing from the common answer key",
    )
    frozen_key = {
        "version": catalog["version"],
        "split": split,
        "items": [indexed[qid] for qid in sorted(selected)],
    }
    check_key(frozen_key, *corpus(prepared, split))
    return frozen_key


def check_catalog(
    catalog: dict[str, Any],
    prepared: str | Path,
    require_reviewed: bool = False,
) -> dict[str, Any]:
    """Dev/Test 전체 카탈로그 범위와 문항·지문 중복(누수) 0건을 검증한다."""
    dev_qa, docs = corpus(prepared, "dev")
    test_qa = candidate_questions(prepared, "test")

    require(dev_qa.keys().isdisjoint(test_qa), "Dev and Test question IDs overlap")
    dev_docs = {
        doc_id for row in dev_qa.values() for doc_id in row["expected_document_ids"]
    }
    require(
        all(
            dev_docs.isdisjoint(row["expected_document_ids"])
            for row in test_qa.values()
        ),
        "Dev and Test document IDs overlap",
    )

    calibration_ids = default_ids("calibration")
    require(
        set(default_ids("dev")) == dev_qa.keys()
        and set(default_ids("test")) == test_qa.keys()
        and set(calibration_ids) <= dev_qa.keys(),
        "ID lists differ from the prepared pools",
    )
    require(
        len(catalog["items"]) == len(dev_qa) + len(test_qa),
        "Common answer key must cover both pools",
    )

    summary = check_key(catalog, dev_qa | test_qa, docs, require_reviewed)
    return {
        **summary,
        "sets": {
            "dev": len(dev_qa),
            "test": len(test_qa),
            "calibration": len(calibration_ids),
        },
    }
