"""기존 Train 210 / Dev 90 격리 검증을 유지한 채 추가 500건 오답 채굴 풀(weak_omission 중심)을 구축한다."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset import classify_bucket, read_jsonl, write_json, write_jsonl  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import CATALOG, load, select_key  # noqa: E402


def main() -> None:
    """Dev 90 및 Test/보정 그룹을 제외한 가용 풀에서 추가 500건 학습 후보를 선별한다."""
    parser = argparse.ArgumentParser(description="추가 500건 Train 오답 채굴 풀 선별")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=REPO_ROOT / "data/experiments/chanyeongg3-design/sft_3way_20261204",
    )
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-context-chars", type=int, default=20000)
    parser.add_argument("--max-per-group", type=int, default=4)
    args = parser.parse_args()

    ds_dir = args.exp_dir / "dataset"
    prev_train_ids = [int(x) for x in load(ds_dir / "train_ids.json")]
    dev_ids = [int(x) for x in load(ds_dir / "dev_ids.json")]
    prev_train_set = set(prev_train_ids)

    iso = load_train_dev_corpus(include_calibration=True)
    dev_groups = {iso.group(q) for q in dev_ids}
    # Dev 그룹 및 Test/calibration 보호 그룹은 절대 제외
    eligible_qids = iso.eligible_ids(excluded_groups=dev_groups)

    catalog = load(CATALOG)
    key_by_qid = {int(it["question_id"]): it for it in catalog["items"]}

    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qid in eligible_qids:
        if qid in prev_train_set:
            continue
        qa_row = iso.qa[qid]
        doc_ids = qa_row.get("expected_document_ids") or []
        if len(doc_ids) != 1 or doc_ids[0] not in iso.docs:
            continue
        ctx_text = iso.docs[doc_ids[0]]["text"]
        if len(ctx_text) > args.max_context_chars:
            continue
        key_item = key_by_qid.get(qid)
        if not key_item or not key_item.get("facts"):
            continue
        bucket = classify_bucket(qa_row, key_item, len(ctx_text))
        pools[bucket].append(
            {
                "question_id": qid,
                "group_id": iso.group(qid),
                "document_id": doc_ids[0],
                "company": qa_row["company"],
                "doc_type": qa_row["doc_type"],
                "question": qa_row["question"],
                "bucket": bucket,
                "facts": key_item["facts"],
                "key_notes": key_item.get("notes", ""),
                "evidence_lines": key_item.get("evidence_lines", []),
                "source_doc_id": qa_row["source_doc_id"],
            }
        )

    print("추가 가용 풀 크기:", {k: len(v) for k, v in sorted(pools.items())}, flush=True)

    quotas = {
        "weak_calc_unit": 90,
        "weak_omission": 200,
        "weak_grounding": 110,
        "weak_event_period": 50,
        "normal": 50,
    }
    rng = random.Random(args.seed)
    group_counts: Counter[int] = Counter(iso.group(q) for q in prev_train_ids)
    selected: list[dict[str, Any]] = []
    used_qids: set[int] = set(prev_train_ids) | set(dev_ids)

    for bucket, target_n in quotas.items():
        cands = list(pools[bucket])
        rng.shuffle(cands)
        taken = 0
        for cap in (1, 2, args.max_per_group):
            if taken >= target_n:
                break
            for item in cands:
                qid = int(item["question_id"])
                gid = int(item["group_id"])
                if qid in used_qids or group_counts[gid] >= cap:
                    continue
                used_qids.add(qid)
                group_counts[gid] += 1
                selected.append(item)
                taken += 1
                if taken == target_n:
                    break
        if taken < target_n:
            raise RuntimeError(f"버킷 '{bucket}' 가용 문항 부족: {taken} < {target_n}")

    add_ids = [int(r["question_id"]) for r in selected]
    all_train_ids = sorted(set(prev_train_ids) | set(add_ids))
    iso.assert_no_leakage(all_train_ids, dev_ids)

    eval_rows = [
        {
            "question_id": int(r["question_id"]),
            "question": r["question"],
            "expected_document_ids": [r["document_id"]],
            "source_doc_id": r["source_doc_id"],
            "company": r["company"],
            "doc_type": r["doc_type"],
            "bucket": r["bucket"],
            "group_id": r["group_id"],
        }
        for r in selected
    ]
    write_jsonl(ds_dir / "train_500_add_raw.jsonl", selected)
    write_jsonl(ds_dir / "train_500_add_eval.jsonl", eval_rows)
    write_json(ds_dir / "train_500_add_ids.json", add_ids)
    write_json(ds_dir / "train_710_all_ids.json", all_train_ids)

    key_500 = select_key(catalog, REPO_ROOT / "data/prepared", "dev", add_ids)
    write_json(ds_dir / "train_500_add_key.json", key_500)
    print(
        f"[DONE] 추가 500건 선별 및 누수 검증 PASS (기존 210 + 신규 {len(add_ids)} = 총 {len(all_train_ids)}, 버킷={dict(Counter(r['bucket'] for r in selected))})",
        flush=True,
    )


if __name__ == "__main__":
    main()
