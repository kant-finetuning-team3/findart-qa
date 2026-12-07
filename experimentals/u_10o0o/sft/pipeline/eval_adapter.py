"""저장된 단일 LoRA 어댑터를 L4에서 로드해 Dev-2(60) 등 지정 데이터셋 greedy 추론을 실행한다."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.baseline import load_baseline  # noqa: E402
from src.evaluation import load, require, rows, save_new  # noqa: E402
from train_eval import generate_greedy_predictions  # noqa: E402


def resolve_adapter_path(
    raw_path: str | Path,
    *,
    drive_root: Path | None = None,
) -> Path:
    """어댑터 경로를 로컬 또는 Google Drive 미러 경로에서 탐색한다."""
    path = Path(raw_path)
    candidates = [path if path.is_absolute() else (ROOT / path)]
    if not path.is_absolute() and drive_root is not None:
        candidates.append(drive_root / "findart-qa" / path)
        parts = path.parts
        if "experiments" in parts:
            idx = parts.index("experiments")
            # 예: data/experiments/u_10o0o/... -> MyDrive/u_10o0o_sft_v5_clean/...
            rel_after_user = Path(*parts[idx + 2 :]) if idx + 2 < len(parts) else path
            candidates.append(drive_root / rel_after_user)
    for cand in candidates:
        if (cand / "adapter_config.json").is_file() and (
            cand / "adapter_model.safetensors"
        ).is_file():
            return cand
    raise FileNotFoundError(
        f"어댑터를 찾을 수 없습니다: {raw_path} (탐색: {[str(c) for c in candidates]})"
    )


def eval_saved_adapter(
    *,
    adapter_dir: Path,
    dev_jsonl: Path,
    out_dir: Path,
    run_id: str,
    max_seq_length: int = 8192,
    drive_backup_dir: Path | None = None,
) -> dict[str, Any]:
    """단일 저장 어댑터를 Unsloth-safe 방식으로 적재해 greedy 추론과 Drive 백업을 수행한다."""
    from unsloth import FastLanguageModel
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    baseline = load_baseline()
    adapter_cfg = load(adapter_dir / "adapter_config.json")
    dev_rows = list(rows(dev_jsonl))
    require(bool(dev_rows), f"추론 대상이 비어 있습니다: {dev_jsonl}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(adapter_cfg["r"]),
        lora_alpha=int(adapter_cfg["lora_alpha"]),
        lora_dropout=float(adapter_cfg.get("lora_dropout", 0.0)),
        target_modules=list(adapter_cfg["target_modules"]),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, weights)
    lora_missing = [k for k in res.missing_keys if "lora_" in k]
    require(
        not res.unexpected_keys and not lora_missing,
        f"어댑터 가중치 적재 오류: unexpected={res.unexpected_keys[:5]}, missing_lora={lora_missing[:5]}",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"
    count = generate_greedy_predictions(
        model=model,
        tokenizer=tokenizer,
        dev_rows=dev_rows,
        baseline=baseline,
        run_label=run_id,
        preds_path=preds_path,
    )
    manifest = {
        "run_id": run_id,
        "adapter_dir": str(adapter_dir),
        "dev_jsonl": str(dev_jsonl),
        "eval_count": count,
        "prompt_id": baseline["prompt_id"],
        "generation": baseline["generation"],
    }
    manifest_path = out_dir / "eval_manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()
    save_new(manifest_path, manifest)

    if drive_backup_dir is not None and Path("/content/drive/MyDrive").exists():
        drive_backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_dir, drive_backup_dir, dirs_exist_ok=True)
        print(f"Backed up {run_id} eval -> {drive_backup_dir}")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument(
        "--drive-root", type=Path, default=Path("/content/drive/MyDrive")
    )
    parser.add_argument("--drive-backup-dir", type=Path, default=None)
    args = parser.parse_args()

    resolved = resolve_adapter_path(args.adapter, drive_root=args.drive_root)
    info = eval_saved_adapter(
        adapter_dir=resolved,
        dev_jsonl=args.dev_jsonl,
        out_dir=args.out,
        run_id=args.run_id,
        max_seq_length=args.max_seq_length,
        drive_backup_dir=args.drive_backup_dir,
    )
    print(info)


if __name__ == "__main__":
    main()
