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


def validate_run_manifest(
    manifest,
    *,
    forbidden_question_ids=None,
    enforce_baseline_lock=False,
    baseline_cfg=None,
):
    """docs/architecture.md가 요구하는 최소 SFT 어댑터 매니페스트와 선택적 격리·기준선 Lock을 검증한다."""
    require(isinstance(manifest, dict), "run_manifest must be a JSON object")
    missing = _REQUIRED_MANIFEST_KEYS - manifest.keys()
    require(not missing, f"run_manifest missing required keys: {sorted(missing)}")
    require(
        isinstance(manifest["run_id"], str) and bool(manifest["run_id"].strip()),
        "Empty run_id",
    )
    require(
        isinstance(manifest["adapter_path"], str) and bool(manifest["adapter_path"].strip()),
        "Empty adapter_path",
    )
    require(isinstance(manifest["generation"], dict), "generation must be an object")
    require(
        isinstance(manifest["train_ids"], list)
        and all(type(q) is int for q in manifest["train_ids"]),
        "train_ids must be a list of integers",
    )
    require(
        isinstance(manifest["dev_ids"], list) and all(type(q) is int for q in manifest["dev_ids"]),
        "dev_ids must be a list of integers",
    )
    train_set = set(manifest["train_ids"])
    dev_set = set(manifest["dev_ids"])
    overlap = sorted(train_set & dev_set)
    require(
        not overlap,
        f"train_ids and dev_ids must not overlap: {overlap[:5]}",
    )
    require(
        manifest["leakage_checked"] is True,
        "leakage_checked must be true before publishing manifest",
    )
    if forbidden_question_ids is not None:
        forbidden = set(forbidden_question_ids)
        leaked = sorted((train_set | dev_set) & forbidden)
        require(
            not leaked,
            f"run_manifest contains forbidden question IDs: {leaked[:5]}",
        )
    if enforce_baseline_lock:
        cfg = load_baseline() if baseline_cfg is None else baseline_cfg
        require(
            manifest["base_model"] == cfg["model"],
            "base_model does not match SFT baseline lock",
        )
        require(
            manifest["revision"] == cfg["revision"],
            "revision does not match SFT baseline lock",
        )
        require(
            manifest["prompt_id"] == cfg["prompt_id"],
            "prompt_id does not match SFT baseline lock",
        )
        gen = manifest["generation"]
        expected_gen = cfg["generation"]
        require(
            gen.get("thinking") is expected_gen["thinking"],
            "generation.thinking does not match SFT baseline lock",
        )
        require(
            gen.get("do_sample") is expected_gen["do_sample"],
            "generation.do_sample does not match SFT baseline lock",
        )
        temp = gen.get("temperature")
        require(
            type(temp) is not bool and temp == expected_gen["temperature"],
            "generation.temperature does not match SFT baseline lock",
        )
        # SFT 기준선 Lock의 LoRA 랭크(r <= 16) 및 배치 크기(per_device_train_batch_size == 1)를 검증한다.
        lora_section = manifest.get("lora") if isinstance(manifest.get("lora"), dict) else {}
        adapter_section = (
            manifest.get("adapter") if isinstance(manifest.get("adapter"), dict) else {}
        )
        training_section = (
            manifest.get("training") if isinstance(manifest.get("training"), dict) else {}
        )
        runtime_section = (
            manifest.get("runtime") if isinstance(manifest.get("runtime"), dict) else {}
        )
        for rank_value in (
            manifest.get("r"),
            manifest.get("lora_r"),
            lora_section.get("r"),
            adapter_section.get("r"),
            training_section.get("lora_r"),
        ):
            if rank_value is not None:
                require(
                    type(rank_value) is int and 1 <= rank_value <= 16,
                    "LoRA rank r must be an integer in [1, 16] per SFT baseline lock",
                )
        expected_batch = cfg.get("runtime", {}).get("batch_size", 1)
        for batch_value in (
            manifest.get("per_device_train_batch_size"),
            manifest.get("batch_size"),
            training_section.get("per_device_train_batch_size"),
            training_section.get("batch_size"),
            runtime_section.get("batch_size"),
        ):
            if batch_value is not None:
                require(
                    type(batch_value) is int and batch_value == expected_batch,
                    f"per_device_train_batch_size must equal {expected_batch} per SFT baseline lock",
                )


def validate_preference_pair(pair, *, forbidden_doc_ids=None, forbidden_question_ids=None):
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
    if forbidden_question_ids is not None:
        require(
            pair["question_id"] not in forbidden_question_ids,
            "Preference pair uses a forbidden Test question",
        )
