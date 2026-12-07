"""기존 검증 완료 풀에서 Self-distill 비율을 ~53%로 높여 normal 회귀를 억제하는 Model F 학습셋을 구축한다."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from build_minedit_dataset import read_jsonl, write_jsonl  # noqa: E402
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import corpus as eval_corpus  # noqa: E402


def load_base_correct_500(exp_dir: Path, baseline_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """추가 500건 중 pure_llm 기준 완전 충족 문항을 Self-distill 샘플로 복원한다."""
    ds_dir = exp_dir / "dataset"
    score_path = exp_dir / "judged_pure_llm/baseline_train500_add/score.json"
    if not score_path.is_file():
        raise FileNotFoundError(f"500건 채점 결과 없음: {score_path}")

    score_obj = json.loads(score_path.read_text(encoding="utf-8"))
    correct_qids = {
        int(q["question_id"])
        for q in score_obj.get("questions", [])
        if q.get("grade") == "완전 충족"
    }

    raw_rows = {int(r["question_id"]): r for r in read_jsonl(ds_dir / "train_500_add_raw.jsonl")}
    base_preds = {
        int(r["question_id"]): r
        for r in read_jsonl(exp_dir / "evals/baseline_train500_add/predictions.jsonl")
    }
    qa_map, docs = eval_corpus(REPO_ROOT / "data/prepared", "dev")

    rows: list[dict[str, Any]] = []
    for qid in sorted(correct_qids):
        raw = raw_rows[qid]
        ans = str(base_preds[qid]["answer"]).strip()
        msgs = build_oracle_messages(qa_map[qid], docs, baseline_cfg)
        rows.append(
            {
                "question_id": qid,
                "document_id": raw["document_id"],
                "bucket": raw.get("bucket", "unknown"),
                "source_type": "self_distill_correct",
                "base_grade": "완전 충족",
                "base_errors": [],
                "gold_answer": ans,
                "messages": msgs + [{"role": "assistant", "content": ans}],
            }
        )
    return rows


def main() -> None:
    """Self-distill ~53% + 핵심 Minimal-Edit ~47% 비율의 560건 Model F 학습셋을 생성한다."""
    parser = argparse.ArgumentParser(description="Model F 리플레이 강화 데이터셋 구축")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=REPO_ROOT / "data/experiments/chanyeongg3-design/sft_3way_20261204",
    )
    parser.add_argument("--target-total", type=int, default=560)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds_dir = args.exp_dir / "dataset"
    baseline_cfg = load_baseline(REPO_ROOT / "configs/sft-baseline/v1.json")

    v3_rows = read_jsonl(ds_dir / "train_minedit_v3_550.jsonl")
    v2_rows = read_jsonl(ds_dir / "train_minedit_v2.jsonl")

    # 기존 Self-distill (v2 103건 + 500_add 전체 완전충족 ~192건) 통합
    self_by_qid: dict[int, dict[str, Any]] = {}
    for row in v2_rows:
        if row.get("source_type") == "self_distill_correct":
            self_by_qid[int(row["question_id"])] = row
    for row in load_base_correct_500(args.exp_dir, baseline_cfg):
        self_by_qid[int(row["question_id"])] = row

    self_rows = list(self_by_qid.values())
    edit_rows = [r for r in v3_rows if r.get("source_type") == "minimal_edit_error"]

    # 오답 교정본은 normal · calc_unit · grounding · event_period 우선 보존 후 짧은 omission 순으로 선별
    need_edits = max(0, args.target_total - len(self_rows))
    priority_buckets = {"normal", "weak_calc_unit", "weak_grounding", "weak_event_period"}
    prio_edits = [r for r in edit_rows if r.get("bucket") in priority_buckets]
    other_edits = sorted(
        [r for r in edit_rows if r.get("bucket") not in priority_buckets],
        key=lambda r: len(str(r.get("gold_answer", ""))),
    )

    if len(prio_edits) >= need_edits:
        rng = random.Random(args.seed)
        chosen_edits = rng.sample(prio_edits, need_edits)
    else:
        chosen_edits = prio_edits + other_edits[: need_edits - len(prio_edits)]

    merged = self_rows + chosen_edits
    rng = random.Random(args.seed)
    rng.shuffle(merged)

    # 격리 누수 검증
    dev_ids = [int(x) for x in json.loads((ds_dir / "dev_ids.json").read_text(encoding="utf-8"))]
    merged_ids = [int(r["question_id"]) for r in merged]
    assert len(merged_ids) == len(set(merged_ids)), "중복 question_id 발견!"
    iso = load_train_dev_corpus(include_calibration=True)
    iso.assert_no_leakage(merged_ids, dev_ids)

    out_jsonl = ds_dir / "train_replay_v4.jsonl"
    write_jsonl(out_jsonl, merged)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(merged),
        "source_types": dict(Counter(r["source_type"] for r in merged)),
        "buckets": dict(Counter(r["bucket"] for r in merged)),
        "avg_gold_chars": round(sum(len(r["gold_answer"]) for r in merged) / len(merged), 1),
        "leakage_checked": True,
    }
    out_summary = ds_dir / "train_replay_v4_summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
