"""공통 자연어 교사 풀(v5_clean)을 조립하고 다중 SFT 설정별 누수 검증 데이터셋을 생성한다."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for p in (str(ROOT), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_dataset import assemble_sft_records, load_teacher_map  # noqa: E402
from build_v5_dpo import _load_safe_p0_predictions, _map_to_policy_tag  # noqa: E402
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
)


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def _load_batch_outputs(batch_dir: Path, prefix: str) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for fp in sorted(batch_dir.glob(f"out_{prefix}_*.json")):
        rows_out.extend(load(fp))
    return rows_out


def collect_v5_clean_pools(
    *,
    dev_ids: list[int],
    curate_v5_clean_dir: Path,
    curate_v5_dpo_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """자연스러운 공시 문장 교사 풀(normal/error)과 선호쌍을 통합 생성·저장한다."""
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

    normal_map: dict[int, dict[str, Any]] = {}
    error_map: dict[int, dict[str, Any]] = {}

    # 1) 오류 교정 풀: v5_p0_error_fix(52) + 자연어 재작성 v2_err(61) + 약점 보강(32)
    for fp in sorted(curate_v5_dpo_dir.glob("fixed_*.json")):
        for row in load(fp):
            qid = int(row["question_id"])
            if not is_safe(qid) or qid in error_map:
                continue
            error_map[qid] = {
                "question_id": qid,
                "answer": str(row["chosen"]).strip(),
                "target_error": _map_to_policy_tag(
                    str(row.get("target_error") or "기타"), allowed_errors
                ),
                "source_kind": "v5_p0_error_fix",
            }

    for row in _load_batch_outputs(curate_v5_clean_dir, "v2err"):
        qid = int(row["question_id"])
        if not is_safe(qid) or qid in error_map:
            continue
        error_map[qid] = {
            "question_id": qid,
            "answer": str(row["answer"]).strip(),
            "target_error": _map_to_policy_tag(
                str(row.get("target_error") or "기타"), allowed_errors
            ),
            "source_kind": "v5_natural_v2err",
        }

    for row in _load_batch_outputs(curate_v5_clean_dir, "weak"):
        qid = int(row["question_id"])
        if not is_safe(qid) or qid in error_map:
            continue
        error_map[qid] = {
            "question_id": qid,
            "answer": str(row["answer"]).strip(),
            "target_error": _map_to_policy_tag(
                str(row.get("target_error") or "기타"), allowed_errors
            ),
            "source_kind": "v5_natural_weakness",
        }

    # 2) 정상 대조 풀: 다듬은 자연어 P0 문장(normplus) → P0 검증 통과 원답(v2_norm/orig_v2) → 재작성 v2norm
    for row in _load_batch_outputs(curate_v5_clean_dir, "normplus"):
        qid = int(row["question_id"])
        if not is_safe(qid) or qid in error_map or qid in normal_map:
            continue
        normal_map[qid] = {
            "question_id": qid,
            "answer": str(row["answer"]).strip(),
            "target_error": "정상 대조",
            "source_kind": str(row.get("source_kind") or "v5_natural_normplus"),
        }

    for row in _load_batch_outputs(curate_v5_clean_dir, "v2norm"):
        qid = int(row["question_id"])
        if not is_safe(qid) or qid in error_map or qid in normal_map:
            continue
        normal_map[qid] = {
            "question_id": qid,
            "answer": str(row["answer"]).strip(),
            "target_error": "정상 대조",
            "source_kind": "v5_natural_v2norm",
        }

    for qid in sorted(v2_teachers):
        if not is_safe(qid) or qid in error_map or qid in normal_map:
            continue
        verified_p0_ok = (
            qid in add_obs and add_obs[qid]["observed"] == "정상 대조"
        ) or (
            qid in probe_obs
            and probe_obs[qid]["질문 기준"] == "완전 충족"
            and not probe_obs[qid]["관찰 오류"].strip()
        )
        if verified_p0_ok and qid in p0_preds and "<think>" not in p0_preds[qid]:
            normal_map[qid] = {
                "question_id": qid,
                "answer": p0_preds[qid],
                "target_error": "정상 대조",
                "source_kind": "v5_onpolicy_v2_p0_pass",
            }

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
            and qid not in error_map
            and qid not in normal_map
            and qid in p0_preds
        ):
            normal_map[qid] = {
                "question_id": qid,
                "answer": p0_preds[qid],
                "target_error": "정상 대조",
                "source_kind": "v5_onpolicy_orig_p0_pass",
            }

    normal_rows = [normal_map[q] for q in sorted(normal_map)]
    error_rows = [error_map[q] for q in sorted(error_map)]

    forbidden_docs = {corpus.qa[q]["expected_document_ids"][0] for q in dev_set}
    for item in load(CATALOG)["items"]:
        if item["question_id"] in corpus.test_ids:
            forbidden_docs.add(item["document_id"])

    pref_pairs: list[dict[str, Any]] = []
    pair_idx = 0
    for r in error_rows:
        qid = r["question_id"]
        rejected = p0_preds.get(qid, "")
        if not rejected or rejected == r["answer"]:
            continue
        pair_idx += 1
        qa_row = corpus.qa[qid]
        doc_id = qa_row["expected_document_ids"][0]
        messages = build_oracle_messages(qa_row, corpus.docs, baseline=baseline)
        pair = {
            "pair_id": f"p{pair_idx:03d}",
            "question_id": qid,
            "document_id": doc_id,
            "split": "train",
            "target_error": r["target_error"],
            "prompt": messages[-1]["content"],
            "chosen": r["answer"],
            "rejected": rejected,
        }
        validate_preference_pair(pair, forbidden_doc_ids=forbidden_docs)
        pref_pairs.append(pair)

    _write_jsonl(out_dir / "normal_teachers.jsonl", normal_rows)
    _write_jsonl(out_dir / "error_teachers.jsonl", error_rows)
    _write_jsonl(out_dir / "preference_pairs.jsonl", pref_pairs)

    return {
        "normal_count": len(normal_rows),
        "error_count": len(error_rows),
        "preference_pairs_count": len(pref_pairs),
        "normal_sources": dict(Counter(r["source_kind"] for r in normal_rows)),
        "error_sources": dict(Counter(r["source_kind"] for r in error_rows)),
        "error_targets": dict(Counter(r["target_error"] for r in error_rows)),
    }


def build_sweep_datasets(
    *,
    config_paths: list[Path],
    dev_ids_path: Path,
    curate_v5_clean_dir: Path,
    curate_v5_dpo_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """공통 자연어 교사 풀로부터 여러 실험 설정별 SFT 데이터셋을 일괄 생성한다."""
    dev_ids = load(dev_ids_path)
    pool_summary = collect_v5_clean_pools(
        dev_ids=dev_ids,
        curate_v5_clean_dir=curate_v5_clean_dir,
        curate_v5_dpo_dir=curate_v5_dpo_dir,
        out_dir=out_dir,
    )
    corpus = load_train_dev_corpus()
    baseline = load_baseline()
    normal_map = load_teacher_map(out_dir / "normal_teachers.jsonl")
    error_map = load_teacher_map(out_dir / "error_teachers.jsonl")

    configs_summary: list[dict[str, Any]] = []
    for cfg_path in config_paths:
        cfg = load(cfg_path)
        run_id = cfg["run_id"]
        train_records, dev_records = assemble_sft_records(
            normal_map,
            error_map,
            dev_ids,
            corpus,
            baseline,
            max_per_group=cfg["data"]["max_per_group"],
            seed=cfg["seed"],
            target_normal=cfg["data"]["target_normal"],
            target_error=cfg["data"]["target_error"],
        )
        ds_dir = out_dir / "datasets" / run_id
        _write_jsonl(ds_dir / "train.jsonl", train_records)
        _write_jsonl(ds_dir / "dev.jsonl", dev_records)
        manifest = {
            "run_id": run_id,
            "train_count": len(train_records),
            "dev_count": len(dev_records),
            "train_ids": [r["question_id"] for r in train_records],
            "dev_ids": [r["question_id"] for r in dev_records],
            "train_sha256": digest(train_records),
            "dev_sha256": digest(dev_records),
            "leakage_checked": True,
        }
        save_new(ds_dir / "dataset_manifest.json", manifest)
        configs_summary.append(
            {
                "run_id": run_id,
                "train_count": len(train_records),
                "normal_count": sum(
                    1 for r in train_records if r["target_error"] == "정상 대조"
                ),
                "error_count": sum(
                    1 for r in train_records if r["target_error"] != "정상 대조"
                ),
                "dev_count": len(dev_records),
            }
        )

    summary = {"pool": pool_summary, "configs": configs_summary}
    save_new(out_dir / "curation_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=sorted((PIPELINE_DIR / "configs").glob("v5_sft_c*.json")),
    )
    parser.add_argument(
        "--dev-ids",
        type=Path,
        default=PIPELINE_DIR / "configs/dev_ids.json",
    )
    parser.add_argument(
        "--curate-v5-clean-dir",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean/curate_batches",
    )
    parser.add_argument(
        "--curate-v5-dpo-dir",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_dpo/curate_chunks",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean",
    )
    args = parser.parse_args()
    summary = build_sweep_datasets(
        config_paths=args.configs,
        dev_ids_path=args.dev_ids,
        curate_v5_clean_dir=args.curate_v5_clean_dir,
        curate_v5_dpo_dir=args.curate_v5_dpo_dir,
        out_dir=args.out,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
