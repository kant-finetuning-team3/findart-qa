"""src.corpus와 src.baseline 위에서 누수 검증과 그룹 상한이 적용된 SFT train/dev JSONL을 생성한다."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import digest, load, require, rows, save_new, text_hash  # noqa: E402


def sample_by_group_cap(question_ids, corpus, *, limit, max_per_group=2, seed=42):
    """공시 그룹별 최대 개수 상한을 지키면서 문항 ID를 결정론적으로 샘플링한다."""
    require(
        limit >= 0 and max_per_group > 0,
        "limit must be non-negative and max_per_group positive",
    )
    if limit == 0:
        return []
    pool = sorted(set(question_ids))
    random.Random(seed).shuffle(pool)
    counts = Counter()
    selected = []
    for qid in pool:
        group_id = corpus.group(qid)
        if counts[group_id] >= max_per_group:
            continue
        counts[group_id] += 1
        selected.append(qid)
        if len(selected) >= limit:
            break
    return selected


def load_teacher_map(path):
    """JSONL 파일에서 question_id별로 정제된 모범답안 맵을 읽는다."""
    teachers = {}
    for row in rows(path):
        qid = row["question_id"]
        require(type(qid) is int, f"Expected integer question_id, got {qid!r}")
        require(qid not in teachers, f"Duplicate teacher row for question_id={qid}")
        answer = row.get("answer") or row.get("teacher_answer") or ""
        require(
            isinstance(answer, str) and bool(answer.strip()),
            f"Empty answer for question_id={qid}",
        )
        teachers[qid] = {
            "answer": answer.strip(),
            "target_error": row.get("target_error", "기타"),
            "source_kind": row.get("source_kind", "curated"),
        }
    return teachers


def assemble_sft_records(
    normal_teachers,
    error_teachers,
    dev_ids,
    corpus,
    baseline,
    *,
    max_per_group=2,
    seed=42,
    target_normal=None,
    target_error=None,
):
    """정상·오류 교정 학습 레코드를 균형 조립하고 Test·Dev 대상 누수 0건을 검증한다."""
    dev_set = set(dev_ids)
    dev_groups = {corpus.group(qid) for qid in dev_set}
    normal_pool = [
        q
        for q in normal_teachers
        if q not in dev_set and corpus.group(q) not in dev_groups
    ]
    error_pool = [
        q
        for q in error_teachers
        if q not in dev_set
        and q not in normal_teachers
        and corpus.group(q) not in dev_groups
    ]

    n_limit = (
        len(normal_pool)
        if target_normal is None
        else min(target_normal, len(normal_pool))
    )
    e_limit = (
        len(error_pool) if target_error is None else min(target_error, len(error_pool))
    )
    train_normal = sample_by_group_cap(
        normal_pool, corpus, limit=n_limit, max_per_group=max_per_group, seed=seed
    )
    train_error = sample_by_group_cap(
        error_pool, corpus, limit=e_limit, max_per_group=max_per_group, seed=seed + 1
    )
    train_ids = train_normal + train_error

    corpus.assert_no_leakage(train_ids, dev_ids)

    records = []
    for qid in train_ids:
        info = normal_teachers[qid] if qid in normal_teachers else error_teachers[qid]
        qa_row = corpus.qa[qid]
        records.append(
            {
                "question_id": qid,
                "group_id": corpus.group(qid),
                "document_id": qa_row["expected_document_ids"][0],
                "source_kind": info["source_kind"],
                "target_error": info["target_error"],
                "messages": build_oracle_messages(
                    qa_row, corpus.docs, baseline=baseline
                ),
                "teacher_answer": info["answer"],
            }
        )
    random.Random(seed).shuffle(records)

    dev_records = []
    for qid in sorted(dev_set):
        qa_row = corpus.qa[qid]
        doc_id = qa_row["expected_document_ids"][0]
        dev_records.append(
            {
                "question_id": qid,
                "group_id": corpus.group(qid),
                "document_id": doc_id,
                "context_sha256": text_hash(corpus.docs[doc_id]["text"]),
                "messages": build_oracle_messages(
                    qa_row, corpus.docs, baseline=baseline
                ),
            }
        )
    return records, dev_records


def _write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--normal",
        type=Path,
        required=True,
        help="JSONL of verified P0-passing normal examples",
    )
    parser.add_argument(
        "--corrected",
        type=Path,
        required=True,
        help="JSONL of verified error-correction examples",
    )
    parser.add_argument(
        "--dev-ids",
        type=Path,
        required=True,
        help="JSON array of frozen Dev question IDs",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = load(args.config)
    baseline = load_baseline()
    corpus = load_train_dev_corpus()
    normal_teachers = load_teacher_map(args.normal)
    error_teachers = load_teacher_map(args.corrected)
    dev_ids = load(args.dev_ids)

    train_records, dev_records = assemble_sft_records(
        normal_teachers,
        error_teachers,
        dev_ids,
        corpus,
        baseline,
        max_per_group=cfg["data"]["max_per_group"],
        seed=cfg["seed"],
        target_normal=cfg["data"]["target_normal"],
        target_error=cfg["data"]["target_error"],
    )
    _write_jsonl(args.out / "train.jsonl", train_records)
    _write_jsonl(args.out / "dev.jsonl", dev_records)
    save_new(
        args.out / "dataset_manifest.json",
        {
            "run_id": cfg["run_id"],
            "train_count": len(train_records),
            "dev_count": len(dev_records),
            "train_ids": [r["question_id"] for r in train_records],
            "dev_ids": [r["question_id"] for r in dev_records],
            "train_sha256": digest(train_records),
            "dev_sha256": digest(dev_records),
            "leakage_checked": True,
        },
    )
    print(
        f"Built {len(train_records)} train and {len(dev_records)} dev records in {args.out}"
    )


if __name__ == "__main__":
    main()
