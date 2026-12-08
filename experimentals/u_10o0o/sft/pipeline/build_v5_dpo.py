"""기준선 P0 실측 오답 대비 원문 교정 선호쌍(DPO)과 P0 통과 정상 앵커 데이터셋을 구축한다."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for p in (str(ROOT), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_dataset import sample_by_group_cap  # noqa: E402
from src.baseline import (  # noqa: E402
    build_oracle_messages,
    load_baseline,
    validate_preference_pair,
)
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import (  # noqa: E402
    CATALOG,
    DEFAULT_CONFIG_DIR,
    digest,
    load,
    load_policy,
    require,
    save_new,
    text_hash,
)


def _load_safe_p0_predictions(exp_root: Path, is_safe: Any) -> dict[int, str]:
    """보호 집합과 Dev를 제외한 학습 영역의 실제 P0 응답을 문항 ID별로 색인한다."""
    files = (
        exp_root / "sft_original_v2/train_probe_predictions.jsonl",
        exp_root / "sft_original_v2/holdout_predictions.jsonl",
        exp_root / "sft_original_v2/extra_original_predictions.jsonl",
        exp_root / "sft_original_v4_probe/predictions.jsonl",
        exp_root
        / "sft_p0_v2/colab-results/10e08ae6931dc021c3345a0a134b2105946cdcaad2f7d169f4ec45995a981b7e/prediction.jsonl",
        exp_root
        / "sft_p0_v2/colab-results/5be2cddd40035ce84cd7f3680a82fe0cb12245168e993662619544f9b20903af/prediction.jsonl",
    )
    preds: dict[int, str] = {}
    for fp in files:
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = int(row["question_id"])
            ans = str(row.get("answer", "")).strip()
            if not is_safe(qid) or not ans:
                continue
            if "stage" in row and row["stage"] not in ("p0", "base", "baseline"):
                continue
            preds.setdefault(qid, ans)
    return preds


def _load_extra_curated_fixes(curated_dir: Path) -> dict[int, dict[str, str]]:
    """병렬 검수로 생성한 P0 오류 교정(fixed_*.json) 맵을 읽는다."""
    fixes: dict[int, dict[str, str]] = {}
    if not curated_dir.exists():
        return fixes
    for fp in sorted(curated_dir.glob("fixed_*.json")):
        rows_list = load(fp)
        for row in rows_list:
            qid = int(row["question_id"])
            chosen = str(row["chosen"]).strip()
            require(bool(chosen), f"Empty chosen in {fp} for qid={qid}")
            fixes[qid] = {
                "chosen": chosen,
                "target_error": str(row.get("target_error") or "기타").strip(),
            }
    return fixes


def _map_to_policy_tag(raw_tag: str, allowed_errors: set[str]) -> str:
    if raw_tag in allowed_errors:
        return raw_tag
    mapping = {
        "요청 항목 누락": "요구 항목 누락",
        "표·명단 집계": "대상 행 누락",
        "행·기간·대상": "사건·기간 혼동",
        "단위·증감 계산": "단위·환산 오류",
        "근거 없는 부연": "지문 밖 주장",
        "답변 가능 범위": "근거 한계 처리 오류",
        "회계·규정 범위": "대상·계정 혼동",
        "답변 내 모순": "기타",
    }
    for key, val in mapping.items():
        if key in raw_tag:
            return val
    return "기타"


def build_v5_dpo_dataset(
    *,
    cfg: dict[str, Any],
    dev_ids: list[int],
    curated_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """누수 없는 DPO 선호쌍(dpo_pairs.jsonl)과 P0 통과 정상 앵커(normal_anchors.jsonl)를 조립한다."""
    corpus = load_train_dev_corpus()
    baseline = load_baseline()
    allowed_errors = set(load_policy(DEFAULT_CONFIG_DIR)["errors"])
    exp_root = ROOT / "data/experiments"

    dev_set = set(dev_ids)
    dev_groups = {corpus.group(q) for q in dev_set}

    def is_safe(qid: int) -> bool:
        return (
            isinstance(qid, int)
            and qid in corpus.qa
            and qid not in dev_set
            and corpus.group(qid) not in dev_groups
            and corpus.group(qid) not in corpus.protected_groups
        )

    p0_preds = _load_safe_p0_predictions(exp_root, is_safe)

    with zipfile.ZipFile(exp_root / "sft_p0_v2/inputs-v2.zip") as zf:
        v2_teachers = {
            int(k): v.strip()
            for k, v in json.loads(zf.read("teachers.json")).items()
            if k.isdigit()
        }
    for row in csv.DictReader(
        (exp_root / "sft_p0_v3_teacher11/inputs/next-teacher-edits.tsv").open(
            encoding="utf-8"
        ),
        delimiter="\t",
    ):
        v2_teachers[int(row["question_id"])] = row["answer"].strip()

    add_obs = {
        int(r["question_id"]): r
        for r in csv.DictReader(
            (
                ROOT / "experimentals/u_10o0o/archive/sft_v2/additional-p0-review.tsv"
            ).open(encoding="utf-8"),
            delimiter="\t",
        )
    }
    probe_obs = {
        int(r["question_id"]): r
        for r in csv.DictReader(
            (ROOT / "experimentals/u_10o0o/archive/sft_v2/probe-review.tsv").open(
                encoding="utf-8"
            ),
            delimiter="\t",
        )
    }

    raw_pairs: dict[int, dict[str, str]] = {}
    for qid, chosen in sorted(v2_teachers.items()):
        if not is_safe(qid) or qid not in p0_preds:
            continue
        is_err = (qid in add_obs and add_obs[qid]["observed"] != "정상 대조") or (
            qid in probe_obs
            and not (
                probe_obs[qid]["질문 기준"] == "완전 충족"
                and not probe_obs[qid]["관찰 오류"].strip()
            )
        )
        rejected = p0_preds[qid]
        if is_err and chosen and rejected and chosen != rejected:
            raw_tag = (
                add_obs[qid]["selection"]
                if qid in add_obs
                else probe_obs[qid]["관찰 오류"].strip()
            )
            raw_pairs[qid] = {
                "chosen": chosen,
                "rejected": rejected,
                "target_error": _map_to_policy_tag(raw_tag, allowed_errors),
                "source_kind": "v2_curated_pair",
            }

    extra_fixes = _load_extra_curated_fixes(curated_dir)
    for qid, info in sorted(extra_fixes.items()):
        if not is_safe(qid) or qid in raw_pairs or qid not in p0_preds:
            continue
        rejected = p0_preds[qid]
        chosen = info["chosen"]
        if chosen and rejected and chosen != rejected:
            raw_pairs[qid] = {
                "chosen": chosen,
                "rejected": rejected,
                "target_error": _map_to_policy_tag(
                    info["target_error"], allowed_errors
                ),
                "source_kind": "v5_p0_error_fix",
            }

    # P0가 이미 완전 충족한 안전 문항만 정상 분포 보존용 KL 앵커로 사용한다.
    raw_anchors: dict[int, dict[str, str]] = {}
    for line in (
        (exp_root / "sft_original_v2/assessments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = int(row["question_id"])
        if (
            row.get("grade") == "완전 충족"
            and is_safe(qid)
            and qid not in raw_pairs
            and qid in p0_preds
        ):
            raw_anchors[qid] = {
                "answer": p0_preds[qid],
                "source_kind": "orig_v2_p0_pass",
            }

    max_per_group = cfg["data"]["max_per_group"]
    seed = cfg["seed"]
    selected_pair_ids = sample_by_group_cap(
        list(raw_pairs.keys()),
        corpus,
        limit=len(raw_pairs),
        max_per_group=max_per_group,
        seed=seed,
    )
    selected_anchor_ids = sample_by_group_cap(
        list(raw_anchors.keys()),
        corpus,
        limit=len(raw_anchors),
        max_per_group=max_per_group,
        seed=seed + 1,
    )

    train_ids = selected_pair_ids + selected_anchor_ids
    corpus.assert_no_leakage(train_ids, dev_ids)

    forbidden_docs = {corpus.qa[q]["expected_document_ids"][0] for q in dev_set}
    for item in load(CATALOG)["items"]:
        if item["question_id"] in corpus.test_ids:
            forbidden_docs.add(item["document_id"])

    dpo_records: list[dict[str, Any]] = []
    official_prefs: list[dict[str, Any]] = []
    for idx, qid in enumerate(selected_pair_ids, start=1):
        qa_row = corpus.qa[qid]
        doc_id = qa_row["expected_document_ids"][0]
        messages = build_oracle_messages(qa_row, corpus.docs, baseline=baseline)
        info = raw_pairs[qid]
        pair_id = f"p{idx:03d}"
        pref_check = {
            "pair_id": pair_id,
            "question_id": qid,
            "document_id": doc_id,
            "split": "train",
            "target_error": info["target_error"],
            "prompt": messages[-1]["content"],
            "chosen": info["chosen"],
            "rejected": info["rejected"],
        }
        validate_preference_pair(pref_check, forbidden_doc_ids=forbidden_docs)
        official_prefs.append(pref_check)
        dpo_records.append(
            {
                **pref_check,
                "group_id": corpus.group(qid),
                "source_kind": info["source_kind"],
                "messages": messages,
            }
        )
    random.Random(seed).shuffle(dpo_records)

    anchor_records: list[dict[str, Any]] = []
    for qid in selected_anchor_ids:
        qa_row = corpus.qa[qid]
        anchor_records.append(
            {
                "question_id": qid,
                "group_id": corpus.group(qid),
                "document_id": qa_row["expected_document_ids"][0],
                "source_kind": raw_anchors[qid]["source_kind"],
                "messages": build_oracle_messages(
                    qa_row, corpus.docs, baseline=baseline
                ),
                "answer": raw_anchors[qid]["answer"],
            }
        )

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

    def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for it in items:
                stream.write(json.dumps(it, ensure_ascii=False) + "\n")

    ds_dir = out_dir / "dataset"
    _write_jsonl(ds_dir / "dpo_pairs.jsonl", dpo_records)
    _write_jsonl(ds_dir / "normal_anchors.jsonl", anchor_records)
    _write_jsonl(ds_dir / "dev.jsonl", dev_records)
    _write_jsonl(out_dir / "preference_pairs.jsonl", official_prefs)

    summary = {
        "run_id": cfg["run_id"],
        "dpo_pair_count": len(dpo_records),
        "normal_anchor_count": len(anchor_records),
        "dev_count": len(dev_records),
        "error_tag_counts": dict(Counter(r["target_error"] for r in dpo_records)),
        "source_counts": dict(Counter(r["source_kind"] for r in dpo_records)),
        "train_ids": train_ids,
        "dev_ids": [r["question_id"] for r in dev_records],
        "dpo_sha256": digest(dpo_records),
        "dev_sha256": digest(dev_records),
        "leakage_checked": True,
    }
    save_new(ds_dir / "dataset_manifest.json", summary)
    save_new(out_dir / "curation_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PIPELINE_DIR / "configs/v5_dpo.json",
    )
    parser.add_argument(
        "--dev-ids",
        type=Path,
        default=PIPELINE_DIR / "configs/dev_ids.json",
    )
    parser.add_argument(
        "--curated-dir",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_dpo/curate_chunks",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_dpo",
    )
    args = parser.parse_args()
    summary = build_v5_dpo_dataset(
        cfg=load(args.config),
        dev_ids=load(args.dev_ids),
        curated_dir=args.curated_dir,
        out_dir=args.out,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
