"""Colab L4용 Model H (길이 압축 560건, 표준 LoRA r=16, alpha=32, lr=5e-5, 1에폭 평가) 실행기."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path("/content/drive/MyDrive/PROJECT 4/07-SFT-3Way-20261204")
RAG_PATH = Path("/content/drive/MyDrive/PROJECT 4/artifacts/test_common_200/rag_documents.jsonl")


def main() -> None:
    """Model E와 동일한 하이퍼파라미터에서 길이 압축 데이터셋으로 2에폭 학습 후 1에폭을 Dev 90에서 평가한다."""
    out_dir = ROOT / "runs/model_h_compact"
    summary_path = out_dir / "training_summary.json"
    cmd_train = [
        sys.executable, str(ROOT / "scripts/train_sft.py"),
        "--mode", "single",
        "--baseline-config", str(ROOT / "scripts/v1.json"),
        "--train-jsonl", str(ROOT / "dataset/train_minedit_h_compact.jsonl"),
        "--output-dir", str(out_dir),
        "--epochs", "2",
        "--lora-r", "16",
        "--lora-alpha", "32",
        "--no-use-rslora",
        "--learning-rate", "5e-5",
        "--batch-size", "1",
        "--grad-accum", "8",
        "--warmup-ratio", "0.1",
        "--weight-decay", "0.01",
        "--logging-steps", "5",
        "--seed", "42",
    ]
    if not summary_path.is_file():
        if out_dir.exists() and any(out_dir.iterdir()):
            raise RuntimeError(f"완료 기록이 없는 학습 폴더를 확인하세요: {out_dir}")
        subprocess.check_call(cmd_train)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hyperparameters = summary["hyperparameters"]
    if (
        summary["train_rows"] != 560
        or hyperparameters["r"] != 16
        or hyperparameters["alpha"] != 32
        or hyperparameters["lr"] != 5e-5
    ):
        raise ValueError("학습 설정이 Model H (560건, r=16, alpha=32, lr=5e-5)와 일치하지 않습니다.")

    checkpoints = [
        Path(entry["path"])
        for entry in summary["checkpoints"]
        if entry["epoch_index"] == 1 and entry["epoch_logged"] == 1.0
    ]
    if len(checkpoints) != 1 or not checkpoints[0].is_dir():
        raise ValueError("학습 결과에서 1에폭 체크포인트를 확인할 수 없습니다.")

    checkpoint = checkpoints[0]
    print(f"DEV 90 평가 체크포인트: {checkpoint}", flush=True)
    cmd_eval = [
        sys.executable, str(ROOT / "scripts/eval_p0.py"),
        "--baseline-config", str(ROOT / "scripts/v1.json"),
        "--questions", str(ROOT / "dataset/dev_90.jsonl"),
        "--rag-docs", str(RAG_PATH),
        "--adapter-dir", str(checkpoint),
        "--output-dir", str(ROOT / "evals/model_h_compact_ep1_dev90"),
        "--run-name", "model_h_compact_ep1_dev90",
    ]
    subprocess.check_call(cmd_eval)


if __name__ == "__main__":
    main()
