"""SFT·Oracle 기준선 설정 로더, 메시지 빌더 및 산출물 스키마 검증 모듈."""

from pathlib import Path

from src.evaluation.constants import ROOT
from src.evaluation.io import load, require

BASELINE_PATH = ROOT / "configs/sft-baseline/v1.json"

_REQUIRED_MANIFEST_KEYS = {
    "run_id",
    "base_model",
    "revision",
    "adapter_path",
    "prompt_id",
    "generation",
    "train_ids",
    "dev_ids",
    "leakage_checked",
}

_REQUIRED_PAIR_KEYS = {
    "pair_id",
    "question_id",
    "document_id",
    "split",
    "target_error",
    "prompt",
    "chosen",
    "rejected",
}


def load_baseline(path=BASELINE_PATH):
    """고정된 SFT·Oracle 기준선 설정 JSON을 읽어 반환한다."""
    return load(Path(path))


def build_oracle_messages(qa_row, docs, baseline=None, *, question=None):
    """QA 행과 지정 공시 지문으로 표준 system/user 채팅 메시지를 구성한다."""
    cfg = load_baseline() if baseline is None else baseline
    doc_ids = qa_row["expected_document_ids"]
    require(
        bool(doc_ids),
        f"Missing expected_document_ids for question {qa_row.get('question_id')}",
    )

    chunks = []
    for doc_id in doc_ids:
        require(doc_id in docs, f"Document {doc_id} missing from corpus")
        chunks.append(docs[doc_id]["text"])

    user_content = cfg["prompt"]["user_template"].format(
        company=qa_row["company"],
        doc_type=qa_row["doc_type"],
        context="\n\n".join(chunks),
        question=qa_row["question"] if question is None else question,
    )
    return [
        {"role": "system", "content": cfg["prompt"]["system_prompt"]},
        {"role": "user", "content": user_content},
    ]


def validate_run_manifest(manifest):
    """docs/architecture.md가 요구하는 최소 SFT 어댑터 매니페스트 필드를 검증한다."""
    require(isinstance(manifest, dict), "run_manifest must be a JSON object")
    missing = _REQUIRED_MANIFEST_KEYS - manifest.keys()
    require(not missing, f"run_manifest missing required keys: {sorted(missing)}")
    require(
        isinstance(manifest["run_id"], str) and bool(manifest["run_id"].strip()),
        "Empty run_id",
    )
    require(
        isinstance(manifest["adapter_path"], str)
        and bool(manifest["adapter_path"].strip()),
        "Empty adapter_path",
    )
    require(isinstance(manifest["generation"], dict), "generation must be an object")
    require(
        isinstance(manifest["train_ids"], list)
        and all(type(q) is int for q in manifest["train_ids"]),
        "train_ids must be a list of integers",
    )
    require(
        isinstance(manifest["dev_ids"], list)
        and all(type(q) is int for q in manifest["dev_ids"]),
        "dev_ids must be a list of integers",
    )
    require(
        manifest["leakage_checked"] is True,
        "leakage_checked must be true before publishing manifest",
    )


def validate_preference_pair(pair, *, forbidden_doc_ids=None):
    """docs/architecture.md 최소 스키마 기준으로 선호쌍(preference pair) 레코드를 검증한다."""
    require(isinstance(pair, dict), "Preference pair must be a JSON object")
    missing = _REQUIRED_PAIR_KEYS - pair.keys()
    require(not missing, f"Preference pair missing required keys: {sorted(missing)}")
    require(
        pair["split"] == "train",
        "Preference pairs must come strictly from split='train'",
    )
    require(type(pair["question_id"]) is int, "question_id must be an integer")
    for text_field in (
        "pair_id",
        "document_id",
        "target_error",
        "prompt",
        "chosen",
        "rejected",
    ):
        require(
            isinstance(pair[text_field], str) and bool(pair[text_field].strip()),
            f"{text_field} must be a non-empty string",
        )
    if forbidden_doc_ids is not None:
        require(
            pair["document_id"] not in forbidden_doc_ids,
            "Preference pair uses a forbidden Test document",
        )
