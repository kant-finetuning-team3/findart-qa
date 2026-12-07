"""Colab L4용 Model G rsQLoRA (698건, r=8, alpha=16, use_rslora, lr=2e-5, 1에폭 평가) 실행기."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path("/content/drive/MyDrive/PROJECT 4/07-SFT-3Way-20261204")
RAG_PATH = Path("/content/drive/MyDrive/PROJECT 4/artifacts/test_common_200/rag_documents.jsonl")


def main() -> None:
    """r=8, alpha=16 rsQLoRA 학습을 수행하고 1에폭 체크포인트로 Dev 90을 평가한다."""
    out_dir = ROOT / "runs/model_g_rslora_r8"
    summary_path = out_dir / "training_summary.json"
    cmd_train = [
        sys.executable, str(ROOT / "scripts/train_sft.py"),
        "--mode", "single",
        "--baseline-config", str(ROOT / "scripts/v1.json"),
        "--train-jsonl", str(ROOT / "dataset/train_minedit_g_698.jsonl"),
        "--output-dir", str(out_dir),
        "--epochs", "2",
        "--lora-r", "8",
        "--lora-alpha", "16",
        "--use-rslora",
        "--learning-rate", "2e-5",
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
        summary["train_rows"] != 698
        or hyperparameters["r"] != 8
        or hyperparameters["alpha"] != 16
        or not hyperparameters["use_rslora"]
    ):
        raise ValueError("학습 설정이 Model G rsQLoRA (698건, r=8, alpha=16, use_rslora=True)와 일치하지 않습니다.")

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
        "--output-dir", str(ROOT / "evals/model_g_rslora_r8_ep1_dev90"),
        "--run-name", "model_g_rslora_r8_ep1_dev90",
    ]
    subprocess.check_call(cmd_eval)


if __name__ == "__main__":
    main()
