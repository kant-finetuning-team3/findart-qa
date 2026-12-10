"""고정된 FinDartBench 릴리스를 내려받아 RAG·QA 평가용 데이터를 준비한다."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_URL = (
    "https://huggingface.co/datasets/davidkim205/FinDartBench/resolve/"
    "a96f39dfa204efbbee692118e7e874203b7f0019/data.jsonl"
)
RAW_SHA256 = "107e52639e31b50cd52b4be8f386b89e19287e75dc7e9ea33bc78474a6bb9ab0"
COURSE_TEST_IDS_SHA256 = "cce0c26733b4d95f3028cff92dc3d96d6f82b0fe6805802ae2d18a081c2e92f3"
RAG_DOCUMENTS = "rag_documents.jsonl"
TRAIN_DEV_QA = "qa_train_dev_candidates.jsonl"
TEST_QA = "qa_test_candidates.jsonl"
COMMON_TEST_QA = "qa_test_200.jsonl"
COMMON_TEST_IDS_SHA256 = "2da09ef4112f5fc1b593041d1baa1378c089a6fe6ec49ef669a82ba084951247"


def verify_raw_data(path: Path) -> None:
    """다운로드한 FinDartBench 원본 파일의 SHA-256 해시가 고정 릴리스와 일치하는지 검증한다."""
    checksum = sha256()
    with path.open("rb") as raw_data:
        for chunk in iter(lambda: raw_data.read(1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != RAW_SHA256:
        raise SystemExit(f"Unexpected SHA-256 for {path}. Use the pinned FinDartBench release.")


def prepare_raw_data(path: Path) -> None:
    """원본 data.jsonl이 없으면 고정 릴리스를 내려받고 무결성 검증 후 지정 경로에 배치한다."""
    if path.is_file():
        verify_raw_data(path)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the pinned FinDartBench release...", flush=True)
    with TemporaryDirectory(prefix=".download-", dir=path.parent) as scratch:
        downloaded = Path(scratch) / path.name
        try:
            with (
                urlopen(RAW_URL, timeout=60) as response,
                downloaded.open("wb") as output,
            ):
                copyfileobj(response, output, length=1024 * 1024)
        except (URLError, TimeoutError) as error:
            raise SystemExit(
                f"Could not download FinDartBench. Check access to Hugging Face and retry. {error}"
            ) from error
        verify_raw_data(downloaded)
        downloaded.replace(path)


def course_test_ids(source_doc_ids: set[int]) -> set[int]:
    """수업 평가 규약(Random(0) 10% 분할)으로 129개 Test 공시 문서 ID를 결정론적으로 추출한다."""
    shuffled_ids = sorted(source_doc_ids)
    Random(0).shuffle(shuffled_ids)
    test_ids = sorted(shuffled_ids[: len(shuffled_ids) // 10])
    canonical_ids = json.dumps(test_ids, separators=(",", ":")).encode("ascii")
    if len(test_ids) != 129 or sha256(canonical_ids).hexdigest() != COURSE_TEST_IDS_SHA256:
        raise SystemExit("The generated evaluation ID list does not match the FinDart course list.")
    return set(test_ids)


def common_test_question_ids(question_ids):
    """Colab에서 저장소 전체 체크아웃 없이도 고정된 evaluation/v1/sets/test-200.json을 재현한다."""
    selected = sorted(Random(42).sample(sorted(question_ids), 200))
    encoded = json.dumps(selected, separators=(",", ":")).encode("ascii")
    if sha256(encoded).hexdigest() != COMMON_TEST_IDS_SHA256:
        raise ValueError("Common Test IDs differ from configs/evaluation/v1/sets/test-200.json.")
    return selected


def write_jsonl(path, records):
    """레코드 이터러블을 UTF-8 JSONL 형식으로 지정 경로에 기록한다."""
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare() -> None:
    """원본 FinDartBench를 중복 지문 격리된 RAG 문서 및 Train/Dev·Test QA JSONL로 분할 저장한다."""
    raw_path = DATA_DIR / "raw" / "data.jsonl"
    prepare_raw_data(raw_path)

    document_texts = {}
    document_sources = defaultdict(set)
    candidates = []
    seen_docs = set()
    seen_questions = set()

    with raw_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            source_doc_id = row["doc_id"]
            question_id = row["id"]
            if question_id in seen_questions:
                raise SystemExit(f"Duplicate question id: {question_id}")
            seen_questions.add(question_id)
            seen_docs.add(source_doc_id)

            text = row["context"]
            document_id = sha256(text.encode("utf-8")).hexdigest()
            company = row["company"]
            doc_type = row["doc_type"]
            document_texts.setdefault(document_id, text)
            document_sources[document_id].add((source_doc_id, company, doc_type))

            candidates.append(
                {
                    "question_id": question_id,
                    "question": row["question"],
                    "reference_answers": row["answers"],
                    "expected_document_ids": [document_id],
                    "source_doc_id": source_doc_id,
                    "company": company,
                    "doc_type": doc_type,
                }
            )

    test_source_ids = course_test_ids(seen_docs)
    test_candidates = [
        candidate for candidate in candidates if candidate["source_doc_id"] in test_source_ids
    ]
    test_document_ids = {candidate["expected_document_ids"][0] for candidate in test_candidates}
    if (len(candidates), len(seen_docs), len(test_candidates)) != (
        14_444,
        1_291,
        1_299,
    ):
        raise SystemExit("The public release and evaluation list do not match the course counts.")

    train_dev_candidates = []
    train_dev_document_ids = set()
    matched_document_ids = set()
    excluded_questions = 0
    for candidate in candidates:
        if candidate["source_doc_id"] in test_source_ids:
            continue
        document_id = candidate["expected_document_ids"][0]
        if document_id in test_document_ids:
            matched_document_ids.add(document_id)
            excluded_questions += 1
            continue
        train_dev_candidates.append(candidate)
        train_dev_document_ids.add(document_id)

    remaining_overlap = train_dev_document_ids & test_document_ids
    if remaining_overlap:
        raise SystemExit("The prepared train/dev and test candidates share document IDs.")

    documents = (
        {
            "document_id": document_id,
            "text": document_texts[document_id],
            "source_references": [
                {
                    "source_doc_id": source_doc_id,
                    "company": company,
                    "doc_type": doc_type,
                }
                for source_doc_id, company, doc_type in sorted(document_sources[document_id])
            ],
        }
        for document_id in sorted(document_texts)
    )
    test_by_id = {row["question_id"]: row for row in test_candidates}
    common_ids = common_test_question_ids(test_by_id)
    prepared_dir = DATA_DIR / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=prepared_dir) as scratch:
        staging = Path(scratch)
        write_jsonl(staging / RAG_DOCUMENTS, documents)
        write_jsonl(staging / TRAIN_DEV_QA, train_dev_candidates)
        write_jsonl(staging / TEST_QA, test_candidates)
        write_jsonl(staging / COMMON_TEST_QA, (test_by_id[qid] for qid in common_ids))
        for filename in (RAG_DOCUMENTS, TRAIN_DEV_QA, TEST_QA, COMMON_TEST_QA):
            (staging / filename).replace(prepared_dir / filename)

    print(f"RAG documents: {len(document_texts):,} unique texts")
    print(f"Train/dev candidates: {len(train_dev_candidates):,} questions")
    print(
        f"Test candidates: {len(test_candidates):,} questions from {len(test_source_ids)} course doc_id values"
    )
    print(f"Common Test: {len(common_ids)} questions")
    print(
        f"Excluded train/dev questions: {excluded_questions:,} from {len(matched_document_ids):,} identical texts"
    )
    print(f"Shared texts after exclusion: {len(remaining_overlap)}")


if __name__ == "__main__":
    prepare()
