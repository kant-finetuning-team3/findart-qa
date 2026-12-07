"""E의 오답 교정본(403건)을 전부 유지하면서 Self-distill 리플레이(295건)를 합친 Model G(698건) 학습셋을 구축한다."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from build_minedit_dataset import read_jsonl, write_jsonl  # noqa: E402
from build_replay_v4 import load_base_correct_500  # noqa: E402
from src.baseline import load_baseline  # noqa: E402


def build_model_g_rows(exp_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Model E의 교정 샘플 403건과 검증된 Self-distill 295건을 중복 없이 결합한다."""
    ds_dir = exp_dir / "dataset"
    baseline_cfg = load_baseline(REPO_ROOT / "configs/sft-baseline/v1.json")

    v3_rows = read_jsonl(ds_dir / "train_minedit_v3_550.jsonl")
    v2_rows = read_jsonl(ds_dir / "train_minedit_v2.jsonl")

    # E의 오답 최소 수정 403건 전량 보존
    edit_rows = [r for r in v3_rows if r.get("source_type") == "minimal_edit_error"]

    # Self-distill 정답군(v2 103건 + 500_add 완전충족 192건) 통합
    self_by_qid: dict[int, dict[str, Any]] = {}
    for row in v2_rows:
        if row.get("source_type") == "self_distill_correct":
            self_by_qid[int(row["question_id"])] = row
    for row in load_base_correct_500(exp_dir, baseline_cfg):
        self_by_qid[int(row["question_id"])] = row

    # 교정 샘플과 문항 ID가 겹치지 않도록 보장
    edit_qids = {int(r["question_id"]) for r in edit_rows}
    self_rows = [row for qid, row in sorted(self_by_qid.items()) if qid not in edit_qids]

    combined = edit_rows + self_rows
    rng = random.Random(seed)
    rng.shuffle(combined)
    return combined


def main() -> None:
    """Model G 학습셋(train_minedit_g_698.jsonl)을 생성하고 구성 요약을 출력한다."""
    parser = argparse.ArgumentParser(description="Model G (E 교정 403 + Self-distill 295) 학습셋 구축")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=REPO_ROOT / "data/experiments/chanyeongg3-design/sft_3way_20261204",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = build_model_g_rows(args.exp_dir, seed=args.seed)
    out_path = args.exp_dir / "dataset/train_minedit_g_698.jsonl"
    write_jsonl(out_path, rows)

    source_counts = Counter(r.get("source_type") for r in rows)
    bucket_counts = Counter(r.get("bucket") for r in rows)
    summary = {
        "total": len(rows),
        "source_counts": dict(source_counts),
        "bucket_counts": dict(bucket_counts),
        "out_path": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
