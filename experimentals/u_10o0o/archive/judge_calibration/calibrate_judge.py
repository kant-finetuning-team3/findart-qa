"""공용 ``src.evaluation.calibration``을 재사용하는 Judge Calibration 실험 CLI 래퍼."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

TRACK_DIR = Path(__file__).resolve().parent
ROOT = TRACK_DIR.parents[2]
for p in (str(ROOT), str(TRACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pure_judge import DEFAULT_PROMPT_PATH, run_pure_judge, save_json, score_pure_judge  # noqa: E402
from src.evaluation.calibration import (  # noqa: E402
    DEFAULT_CALIBRATION_THRESHOLDS,
    cohens_kappa,
    compare_calibration_reports,
    evaluate_calibration,
    load_calibration_panel,
    normalize_calibration_row,
    select_calibration_anchors,
    split_anchors_and_eval_panel,
)
from src.evaluation.io import load, require  # noqa: E402

DEFAULT_CONFIG_PATH = TRACK_DIR / "configs/calibration_v1.json"

__all__ = [
    "DEFAULT_CALIBRATION_THRESHOLDS",
    "DEFAULT_CONFIG_PATH",
    "cohens_kappa",
    "compare_calibration_reports",
    "evaluate_calibration",
    "load_calibration_panel",
    "main",
    "normalize_calibration_row",
    "select_calibration_anchors",
    "split_anchors_and_eval_panel",
]


def main(argv: list[str] | None = None) -> None:
    """실험 산출물 덮어쓰기를 허용하는 Calibration 보조 CLI를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)

    split_cmd = cmds.add_parser(
        "split-anchors", help="Split human panel into disjoint anchors & eval set"
    )
    split_cmd.add_argument("--panel", type=Path, required=True)
    split_cmd.add_argument("--anchors-out", type=Path, required=True)
    split_cmd.add_argument("--eval-out", type=Path, required=True)
    split_cmd.add_argument("--limit", type=int, default=6)
    split_cmd.add_argument("--max-per-grade", type=int, default=2)

    run_cmd = cmds.add_parser(
        "judge-and-score", help="Run pure_llm judge on a packet and score"
    )
    run_cmd.add_argument("--packet", type=Path, required=True)
    run_cmd.add_argument("--endpoint", required=True)
    run_cmd.add_argument("--model", required=True)
    run_cmd.add_argument("--revision", required=True)
    run_cmd.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    run_cmd.add_argument("--anchors", type=Path)
    run_cmd.add_argument("--cache", type=Path, default=ROOT / "data/evaluation/cache")
    run_cmd.add_argument("--judge-out", type=Path, required=True)
    run_cmd.add_argument("--score-out", type=Path, required=True)

    eval_cmd = cmds.add_parser(
        "evaluate", help="Evaluate scored judge output against human panel"
    )
    eval_cmd.add_argument("--panel", type=Path, required=True)
    eval_cmd.add_argument("--score", type=Path, required=True)
    eval_cmd.add_argument("--baseline-score", type=Path)
    eval_cmd.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    eval_cmd.add_argument("--out", type=Path, required=True)
    eval_cmd.add_argument("--strict-gate", action="store_true")

    args = parser.parse_args(argv)
    if args.action == "split-anchors":
        panel = load_calibration_panel(args.panel)
        anchors, holdout = split_anchors_and_eval_panel(
            panel, limit=args.limit, max_per_grade=args.max_per_grade
        )
        save_json(args.anchors_out, anchors, overwrite=True)
        save_json(args.eval_out, holdout, overwrite=True)
        print(json.dumps({"anchors": len(anchors), "eval_panel": len(holdout)}))
        return

    if args.action == "judge-and-score":
        pack = load(args.packet)
        anchors = load_calibration_panel(args.anchors) if args.anchors else None
        reviews = run_pure_judge(
            pack,
            endpoint=args.endpoint,
            model=args.model,
            revision=args.revision,
            cache_dir=args.cache,
            prompt_path=args.prompt,
            anchors=anchors,
        )
        save_json(args.judge_out, reviews, overwrite=True)
        scored = score_pure_judge(pack, reviews)
        save_json(args.score_out, scored, overwrite=True)
        print(args.score_out)
        return

    panel = load_calibration_panel(args.panel)
    scored = load(args.score)
    thresholds = load(args.config).get("thresholds") if args.config.exists() else None
    report = evaluate_calibration(panel, scored["questions"], thresholds=thresholds)
    if args.baseline_score is not None:
        base_scored = load(args.baseline_score)
        base_report = evaluate_calibration(
            panel, base_scored["questions"], thresholds=thresholds
        )
        report = compare_calibration_reports(base_report, report)
    save_json(args.out, report, overwrite=True)
    print(args.out)
    if args.strict_gate:
        passed = report.get(
            "candidate_gate_passed", report.get("gate", {}).get("passed")
        )
        require(bool(passed), "Calibration gate failed")


if __name__ == "__main__":
    main()
