"""Split the pinned FinDartBench release using the course evaluation list."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "findart"
RAW_SHA256 = "107e52639e31b50cd52b4be8f386b89e19287e75dc7e9ea33bc78474a6bb9ab0"
OUTPUT_NAMES = (
    "train_dev_candidates.jsonl",
    "final_eval_candidates.jsonl",
    "context_overlap.json",
)


def prepare() -> None:
    raw_path = DATA_DIR / "data.jsonl"
    with raw_path.open("rb") as raw_data:
        raw_hash = sha256()
        for chunk in iter(lambda: raw_data.read(1024 * 1024), b""):
            raw_hash.update(chunk)
    if raw_hash.hexdigest() != RAW_SHA256:
        raise SystemExit(f"Unexpected SHA-256 for {raw_path}. Use the pinned release in README.md.")

    doc_ids = json.loads((DATA_DIR / "FinDart_test_doc_ids.json").read_text(encoding="utf-8"))
    if not isinstance(doc_ids, list) or any(type(value) is not int for value in doc_ids):
        raise SystemExit("Use the course JSON array of numeric doc_id values.")
    eval_docs = set(doc_ids)
    if len(doc_ids) != 129 or len(eval_docs) != 129:
        raise SystemExit("Expected exactly 129 distinct evaluation doc_id values.")

    train_contexts = defaultdict(list)
    eval_contexts = defaultdict(list)
    seen_docs = set()
    seen_questions = set()
    eval_rows = 0

    with TemporaryDirectory(prefix=".prepare-", dir=DATA_DIR) as scratch:
        staging = Path(scratch)
        with (
            raw_path.open(encoding="utf-8") as source,
            (staging / OUTPUT_NAMES[0]).open("w", encoding="utf-8") as train_out,
            (staging / OUTPUT_NAMES[1]).open("w", encoding="utf-8") as eval_out,
        ):
            for line in source:
                row = json.loads(line)
                doc_id = row["doc_id"]
                question_id = row["id"]
                if question_id in seen_questions:
                    raise SystemExit(f"Duplicate question id: {question_id}")
                seen_questions.add(question_id)
                seen_docs.add(doc_id)
                context_hash = sha256(row["context"].encode("utf-8")).hexdigest()
                if doc_id in eval_docs:
                    eval_out.write(line.rstrip("\n") + "\n")
                    eval_contexts[context_hash].append(question_id)
                    eval_rows += 1
                else:
                    train_out.write(line.rstrip("\n") + "\n")
                    train_contexts[context_hash].append(question_id)

        if not eval_docs <= seen_docs or (len(seen_questions), len(seen_docs), eval_rows) != (
            14_444,
            1_291,
            1_299,
        ):
            raise SystemExit("The public release and evaluation list do not match the course counts.")

        matched_contexts = train_contexts.keys() & eval_contexts.keys()
        overlap = {
            "matching_context_count": len(matched_contexts),
            "train_dev_question_ids": sorted(
                question_id for context in matched_contexts for question_id in train_contexts[context]
            ),
            "final_eval_question_ids": sorted(
                question_id for context in matched_contexts for question_id in eval_contexts[context]
            ),
        }
        (staging / OUTPUT_NAMES[2]).write_text(
            json.dumps(overlap, indent=2) + "\n", encoding="utf-8"
        )
        for filename in OUTPUT_NAMES:
            (staging / filename).replace(DATA_DIR / filename)

    print(f"Train/dev candidates: {len(seen_questions) - eval_rows:,} questions")
    print(f"Final evaluation candidates: {eval_rows:,} questions from {len(eval_docs)} doc_id values")
    print(f"Identical contexts across candidates: {len(matched_contexts)}")


if __name__ == "__main__":
    prepare()
