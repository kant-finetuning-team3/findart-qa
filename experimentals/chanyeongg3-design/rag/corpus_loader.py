"""FinDart 공시 코퍼스(905문서) 로딩 및 Train/Dev 문항 풀 안전 로더."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import PREPARED_DIR, DocumentRecord
from src.corpus import IsolatedCorpus, load_train_dev_corpus
from src.evaluation.catalog import default_ids
from src.evaluation.io import require, text_hash


def load_rag_corpus(
    prepared_dir: Path = PREPARED_DIR, verify_hash: bool = True
) -> dict[str, DocumentRecord]:
    """전체 공시 원문 rag_documents.jsonl을 읽어 정규화된 사전으로 반환한다."""
    doc_path = Path(prepared_dir) / "rag_documents.jsonl"
    docs: dict[str, DocumentRecord] = {}
    with doc_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            doc_id = raw["document_id"]
            text = raw["text"]
            if verify_hash:
                require(
                    text_hash(text) == doc_id,
                    f"공시 문서 해시 불일치: {doc_id}",
                )
            refs = tuple(raw.get("source_references", []))
            companies = []
            dtypes = []
            src_ids = []
            for ref in refs:
                comp = ref.get("company", "").strip()
                dt = ref.get("doc_type", "").strip()
                sid = ref.get("source_doc_id")
                if comp and comp not in companies:
                    companies.append(comp)
                if dt and dt not in dtypes:
                    dtypes.append(dt)
                if sid is not None:
                    src_ids.append(int(sid))
            require(
                len(companies) == 1,
                f"단일 기업 매핑 실패 ({doc_id}): {companies}",
            )
            docs[doc_id] = DocumentRecord(
                document_id=doc_id,
                text=text,
                company=companies[0],
                doc_type=" / ".join(dtypes) if dtypes else "공시",
                doc_types=tuple(dtypes),
                source_doc_ids=tuple(src_ids),
                source_references=refs,
            )
    return docs


def load_isolated_train_dev(
    prepared_dir: Path = PREPARED_DIR, include_calibration: bool = True
) -> tuple[IsolatedCorpus, list[int]]:
    """보정·테스트 풀을 격리한 Train/Dev 코퍼스와 사용 가능 문항 ID 목록을 반환한다."""
    isolated = load_train_dev_corpus(
        prepared=prepared_dir, include_calibration=include_calibration
    )
    train_dev_ids = set(default_ids("dev"))
    eligible = [qid for qid in isolated.eligible_ids() if qid in train_dev_ids]
    return isolated, eligible


def load_train_dev_rows(
    question_ids: list[int] | None = None,
    prepared_dir: Path = PREPARED_DIR,
) -> dict[int, dict[str, Any]]:
    """Train/Dev 문항 풀에서만 지정한 문항을 읽어 반환한다 (Test 풀 비접근)."""
    allowed = set(default_ids("dev"))
    if question_ids is not None:
        req = set(question_ids)
        require(req <= allowed, "요청 문항 ID 중 Train/Dev 풀 밖의 ID가 존재합니다")
        allowed = req

    out: dict[int, dict[str, Any]] = {}
    qa_path = Path(prepared_dir) / "qa_train_dev_candidates.jsonl"
    with qa_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = int(row["question_id"])
            if qid in allowed:
                out[qid] = row
    return out
