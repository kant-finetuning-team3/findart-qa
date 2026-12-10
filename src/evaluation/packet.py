"""생성 메타데이터 정규화, 입력 문맥 출처 검증 및 위변조 방지 채점 패킷."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .catalog import check_key, corpus
from .constants import (
    ID_FILES,
    ROOT,
    SCORING_VERSION,
    get_config_dir,
    load_judge_prompt,
    load_policy,
    load_pure_judge_prompt,
)
from .io import build_run_metadata, digest, require, rows, text_hash, unique

_LIMIT_FINISH_REASONS = frozenset({"length", "max_new_tokens", "max_tokens"})
_SCOPE_FIELDS = ("company", "doc_type", "source_doc_id")


def generation_meta(pred: dict[str, Any]) -> dict[str, Any]:
    """모델별 상이한 생성 메타데이터 필드를 표준 length_signal로 정규화한다."""
    settings = pred.get("generation") or {}
    usage = pred.get("usage") or {}

    limit = pred.get("max_new_tokens", pred.get("max_tokens", pred.get("budget")))
    if limit is None:
        limit = settings.get("max_new_tokens", settings.get("max_tokens"))

    tokens = pred.get("generated_tokens", usage.get("completion_tokens"))
    for count in (tokens, limit):
        require(
            count is None or (type(count) is int and count >= 0),
            "Token counts must be nonnegative integers",
        )

    finish_reason = pred.get("finish_reason")
    require(finish_reason is None or isinstance(finish_reason, str), "Invalid finish_reason")

    if finish_reason in _LIMIT_FINISH_REASONS:
        signal = "confirmed_limit"
    elif finish_reason:
        signal = "other_reason"
    elif pred.get("at_limit") is True or (
        tokens is not None and limit is not None and tokens >= limit
    ):
        signal = "at_cap_only"
    else:
        signal = "unknown"

    return {
        "finish_reason": finish_reason,
        "generated_tokens": tokens,
        "max_new_tokens": limit,
        "length_signal": signal,
    }


def input_contexts(
    pred: dict[str, Any],
    mode: str,
    item: dict[str, Any],
    docs: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    """모델에 실제로 전달된 순서 그대로의 입력 문맥 목록을 검증·정규화한다."""
    supplied = pred.get("contexts")
    if supplied is None:
        require(mode == "oracle", "RAG needs the exact ordered contexts sent, including []")
        doc_ids = pred.get("document_ids")
        require(
            doc_ids == [item["document_id"]],
            "Oracle prediction lacks the designated document",
        )
        doc_text = docs[doc_ids[0]]["text"]
        require(
            pred.get("context_sha256") == text_hash(doc_text),
            "Oracle context hash mismatch",
        )
        return [{"document_id": doc_ids[0], "text": doc_text}]

    require(isinstance(supplied, list), "contexts must be an ordered list")
    contexts: list[dict[str, str]] = []
    for entry in supplied:
        require(
            isinstance(entry["document_id"], str)
            and bool(entry["document_id"].strip())
            and isinstance(entry["text"], str)
            and bool(entry["text"].strip()),
            "Invalid actual context",
        )
        contexts.append({"document_id": entry["document_id"], "text": entry["text"]})

    if pred.get("context_sha256"):
        joined_hash = text_hash("\n\n".join(ctx["text"] for ctx in contexts))
        require(
            pred["context_sha256"] == joined_hash,
            "Saved text hash differs from the supplied contexts",
        )

    if mode == "oracle":
        expected_doc_id = item["document_id"]
        require(
            contexts == [{"document_id": expected_doc_id, "text": docs[expected_doc_id]["text"]}],
            "Wrong oracle input",
        )
    return contexts


def _case_request_id(
    protocol: dict[str, Any],
    question_id: int,
    status: str,
    task: dict[str, Any],
    generation: dict[str, Any],
    expected_document: dict[str, Any],
) -> str:
    """프로토콜, 입력 문맥, 응답을 하나로 묶는 위변조 방지용 request_id를 계산한다."""
    return digest([protocol, question_id, status, task, generation, expected_document])


def _expected_document_flags(
    pred: dict[str, Any],
    item: dict[str, Any],
    contexts: list[dict[str, str]] | None,
) -> dict[str, bool | None]:
    in_contexts = (
        None
        if contexts is None
        else any(ctx["document_id"] == item["document_id"] for ctx in contexts)
    )
    retrieved: bool | None = None
    if "retrieved_document_ids" in pred:
        retrieved_ids = pred["retrieved_document_ids"]
        require(
            isinstance(retrieved_ids, list)
            and all(isinstance(doc_id, str) and bool(doc_id.strip()) for doc_id in retrieved_ids),
            "Invalid retrieved document ID list",
        )
        retrieved = item["document_id"] in retrieved_ids
    return {"in_contexts": in_contexts, "retrieved": retrieved}


def packet(
    key: dict[str, Any],
    prepared: str | Path,
    predictions: str | Path,
    mode: str,
    run: str | None = None,
    *,
    run_id: str | None = None,
    code_commit: str | None = None,
    model_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """고정된 채점표·코퍼스에 저장된 모델 예측을 결합해 채점 패킷을 생성한다."""
    require(mode in {"oracle", "rag"}, "Invalid mode")
    require(
        key.get("split") in ID_FILES,
        "Run select-key to freeze the evaluation IDs before prepare",
    )

    items = unique(key["items"], "question_id")
    qa, docs = corpus(prepared, key["split"])
    summary = check_key(key, qa, docs)

    matching_predictions = (
        row
        for row in rows(predictions)
        if row["question_id"] in items and (run is None or row.get("run") == run)
    )
    preds = unique(matching_predictions, "question_id")
    require(
        preds,
        "No matching prediction IDs/run (use explicit error rows for a failed run)",
    )

    key_checked = summary["human_reviewed"] == len(items)
    cfg_dir = get_config_dir()
    protocol: dict[str, Any] = {
        "key": summary["key_hash"],
        "policy": digest(load_policy(cfg_dir)),
        "judge_prompt": text_hash(load_judge_prompt(cfg_dir)),
        "scoring_version": SCORING_VERSION,
        "mode": mode,
        "split": key["split"],
        "key_checked": key_checked,
    }
    # pure_llm 채점 프롬프트가 존재하는 설정 디렉터리에서는 프롬프트 해시도 프로토콜에 고정한다.
    if (cfg_dir / "pure_judge.md").is_file():
        protocol["pure_judge_prompt"] = text_hash(load_pure_judge_prompt(cfg_dir))

    cases: list[dict[str, Any]] = []
    for qid, item in items.items():
        source_text = docs[item["document_id"]]["text"]
        question = qa[qid]["question"]
        pred = preds.get(qid, {"status": "missing"})
        require(pred.get("question", question) == question, f"{qid}: question changed")

        answer = pred.get("answer", "")
        if answer is None and pred.get("status") != "ok":
            answer = ""
        require(isinstance(answer, str), f"{qid}: answer must be text")

        status = pred["status"]
        require(
            isinstance(status, str) and bool(status.strip()),
            "Missing generation status",
        )
        if status == "ok" and not answer.strip():
            status = "empty"

        if pred.get("answer_sha256"):
            require(
                pred["answer_sha256"] == text_hash(answer),
                f"{qid}: answer hash mismatch",
            )

        contexts = (
            input_contexts(pred, mode, item, docs) if status == "ok" or "contexts" in pred else None
        )

        source_lines = source_text.splitlines()
        source_scope = {field: qa[qid][field] for field in _SCOPE_FIELDS if field in qa[qid]}
        context_sources = [
            docs.get(ctx["document_id"], {}).get("source_references", [])
            for ctx in (contexts or [])
        ]
        task = {
            "question": question,
            "source_scope": source_scope,
            "context_sources": context_sources,
            "key": {"facts": item["facts"], "notes": item.get("notes", "")},
            "gold_evidence": [source_lines[line_no - 1] for line_no in item["evidence_lines"]],
            "contexts": contexts,
            "answer": answer,
        }
        expected_doc = _expected_document_flags(pred, item, contexts)
        gen = generation_meta(pred)
        request_id = _case_request_id(protocol, qid, status, task, gen, expected_doc)

        cases.append(
            {
                "question_id": qid,
                "request_id": request_id,
                "status": status,
                "generation": gen,
                "expected_document": expected_doc,
                "trace_id": pred.get("trace_id"),
                "task": task,
            }
        )

    run_metadata = build_run_metadata(
        run_id=run_id if run_id is not None else run,
        split=key["split"],
        ids=sorted(items),
        code_commit=code_commit,
        git_root=ROOT,
        model_meta=model_meta,
    )
    return {
        "protocol": protocol,
        "key_version": key["version"],
        "key_checked": key_checked,
        "run_metadata": run_metadata,
        "cases": cases,
    }


def verify_packet(pack: dict[str, Any]) -> None:
    """패킷의 프로토콜 해시와 문항별 request_id가 현재 채점 규칙과 일치하는지 검증한다."""
    protocol = pack["protocol"]
    cfg_dir = get_config_dir()
    pure_prompt_ok = "pure_judge_prompt" not in protocol or (
        (cfg_dir / "pure_judge.md").is_file()
        and protocol["pure_judge_prompt"] == text_hash(load_pure_judge_prompt(cfg_dir))
    )
    require(
        protocol["policy"] == digest(load_policy(cfg_dir))
        and protocol["judge_prompt"] == text_hash(load_judge_prompt(cfg_dir))
        and pure_prompt_ok
        and protocol["scoring_version"] == SCORING_VERSION
        and pack["key_checked"] == protocol["key_checked"],
        "Regenerate packet for current grading version",
    )
    require(pack["cases"], "Empty packet")
    unique(pack["cases"], "question_id")
    for case in pack["cases"]:
        expected_id = _case_request_id(
            protocol,
            case["question_id"],
            case["status"],
            case["task"],
            case["generation"],
            case["expected_document"],
        )
        require(
            expected_id == case["request_id"],
            "Changed answer, evidence or packet protocol",
        )
