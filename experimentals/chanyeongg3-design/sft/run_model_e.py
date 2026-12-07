"""Colab L4용 Model E (~550건 확장 Minimal-Edit, 표준 LoRA α=32 lr=5e-5 2ep) 일괄 실행기."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path("/content/drive/MyDrive/PROJECT 4/07-SFT-3Way-20261204")
RAG_PATH = Path("/content/drive/MyDrive/PROJECT 4/artifacts/test_common_200/rag_documents.jsonl")
OUT_DIR = ROOT / "runs/model_e_minedit550"

cmd_train = [
    sys.executable, str(ROOT / "scripts/train_sft.py"),
    "--mode", "single",
    "--baseline-config", str(ROOT / "scripts/v1.json"),
    "--train-jsonl", str(ROOT / "dataset/train_minedit_v3_550.jsonl"),
    "--output-dir", str(OUT_DIR),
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
print("RUN MODEL E TRAIN:", " ".join(cmd_train), flush=True)
subprocess.check_call(cmd_train)
summary = json.loads((OUT_DIR / "training_summary.json").read_text(encoding="utf-8"))
print("MODEL_E_SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

cmd_eval = [
    sys.executable, str(ROOT / "scripts/eval_p0.py"),
    "--baseline-config", str(ROOT / "scripts/v1.json"),
    "--questions", str(ROOT / "dataset/dev_90.jsonl"),
    "--rag-docs", str(RAG_PATH),
    "--adapter-dir", str(OUT_DIR / "adapter_final"),
    "--output-dir", str(ROOT / "evals/model_e_minedit550_ep2_dev90"),
    "--run-name", "model_e_minedit550_ep2_dev90",
]
print("RUN MODEL E EVAL:", " ".join(cmd_eval), flush=True)
subprocess.check_call(cmd_eval)
print("ALL_MODEL_E_DONE", flush=True)
