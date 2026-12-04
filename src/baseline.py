"""Shared baseline config loader, Oracle message builder, and SFT artifact validators."""

from pathlib import Path

from src.evaluation import ROOT, load, require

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
    """Load the pinned SFT/Oracle baseline configuration JSON."""
    return load(Path(path))


def build_oracle_messages(qa_row, docs, baseline=None, *, question=None):
    """Format standard system/user chat messages from a QA row and its expected documents."""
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
    """Validate minimal SFT adapter manifest fields required by docs/architecture.md."""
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
    """Validate a preference pair record against docs/architecture.md minimal schema."""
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
