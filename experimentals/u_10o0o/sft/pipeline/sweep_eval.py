"""여러 SFT 설정을 L4 순차 또는 GPU 여유 슬롯 기반 병렬로 실행·백업하는 스위프 런처."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import load_baseline  # noqa: E402
from src.evaluation import load  # noqa: E402


def compute_gpu_worker_slots(
    gpu_memories_gb: list[float],
    *,
    vram_per_slot_gb: float = 22.0,
    max_workers: int | None = None,
) -> list[int]:
    """각 GPU의 가용 VRAM을 기준으로 안전하게 동시 실행할 수 있는 GPU 슬롯 목록을 계산한다."""
    if not gpu_memories_gb:
        return [0]
    slots: list[int] = []
    # 라운드로빈으로 여러 GPU에 균등 분산한 뒤 남는 대형 VRAM에만 추가 슬롯을 배정한다.
    per_gpu_cap = [max(1, int(mem // vram_per_slot_gb)) for mem in gpu_memories_gb]
    max_depth = max(per_gpu_cap)
    for depth in range(max_depth):
        for gpu_idx, cap in enumerate(per_gpu_cap):
            if depth < cap:
                slots.append(gpu_idx)
    if max_workers is not None and max_workers > 0:
        slots = slots[:max_workers]
    return slots or [0]


def _detect_gpu_memories_gb() -> list[float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        return [
            torch.cuda.get_device_properties(i).total_memory / (1024**3)
            for i in range(torch.cuda.device_count())
        ]
    except Exception:
        return []


def _warmup_hf_cache() -> None:
    """병렬 워커 기동 전 HuggingFace 기반 모델 스냅샷 캐시를 1회 사전 확보한다."""
    from huggingface_hub import snapshot_download

    baseline = load_baseline()
    print(f"Warming up HF cache for {baseline['model']}@{baseline['revision']}...")
    snapshot_download(repo_id=baseline["model"], revision=baseline["revision"])


def _run_single_config(
    *,
    cfg_path: Path,
    dataset_root: Path,
    out_root: Path,
    drive_backup_root: Path | None,
    gpu_idx: int,
    stagger_sec: float = 0.0,
) -> dict[str, Any]:
    if stagger_sec > 0:
        time.sleep(stagger_sec)

    cfg = load(cfg_path)
    run_id = cfg["run_id"]
    dataset_dir = dataset_root / run_id
    out_dir = out_root / run_id
    drive_dir = None if drive_backup_root is None else drive_backup_root / run_id

    if (out_dir / "run_manifest.json").is_file():
        print(f"[SKIP] {run_id}: already completed at {out_dir}")
        return {"run_id": run_id, "status": "skipped", "gpu": gpu_idx}

    if drive_dir is not None and (drive_dir / "run_manifest.json").is_file():
        print(f"[SKIP] {run_id}: already backed up at {drive_dir}")
        return {"run_id": run_id, "status": "skipped_drive", "gpu": gpu_idx}

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "train_eval.py"),
        "--config",
        str(cfg_path),
        "--dataset",
        str(dataset_dir),
        "--out",
        str(out_dir),
    ]
    if drive_dir is not None:
        cmd.extend(["--drive-backup-dir", str(drive_dir)])
    init_adapter_raw = cfg.get("training", {}).get("init_adapter")
    if init_adapter_raw:
        init_path = Path(init_adapter_raw)
        if not init_path.is_absolute():
            init_path = ROOT / init_path
        # 로컬 번들에 없으면 Google Drive 기존 실행 경로에서 탐색한다.
        if not (init_path / "adapter_model.safetensors").is_file():
            for drive_fallback in (
                Path(
                    "/content/drive/MyDrive/findart-qa/data/experiments/u_10o0o/u_10o0o_sft_v5_clean/runs/v5_sft_c5_core150_a16_acc4/adapter"
                ),
                Path(
                    "/content/drive/MyDrive/u_10o0o_sft_v5_clean/runs/v5_sft_c5_core150_a16_acc4/adapter"
                ),
            ):
                if (drive_fallback / "adapter_model.safetensors").is_file():
                    init_path = drive_fallback
                    break
        cmd.extend(["--init-adapter", str(init_path)])

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    env["PYTHONUNBUFFERED"] = "1"

    t0 = time.time()
    print(f"[START] {run_id} on GPU {gpu_idx} -> {out_dir}")
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-25:])
        raise RuntimeError(
            f"{run_id} failed on GPU {gpu_idx} (code={proc.returncode}):\n{tail}"
        )

    bundle_zip = shutil.make_archive(str(out_dir) + "_bundle", "zip", root_dir=out_dir)
    if drive_backup_root is not None and Path("/content/drive/MyDrive").exists():
        drive_backup_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle_zip, drive_backup_root / Path(bundle_zip).name)
        shutil.copy2(log_path, drive_dir / "train.log")

    manifest = load(out_dir / "run_manifest.json")
    logs = manifest.get("step_logs", [])
    print(
        f"[DONE] {run_id} in {elapsed / 60:.1f}m | steps={len(logs)} | "
        f"loss={logs[0]['loss']:.4f}->{logs[-1]['loss']:.4f}"
    )
    return {
        "run_id": run_id,
        "status": "ok",
        "gpu": gpu_idx,
        "elapsed_min": round(elapsed / 60, 2),
        "steps": len(logs),
        "final_loss": round(logs[-1]["loss"], 4) if logs else None,
    }


def run_sweep(
    *,
    config_paths: list[Path],
    dataset_root: Path,
    out_root: Path,
    drive_backup_root: Path | None,
    workers: str = "1",
    vram_per_slot_gb: float = 22.0,
) -> list[dict[str, Any]]:
    """여러 SFT 설정을 L4 순차 또는 GPU 슬롯 수에 맞춰 병렬 실행하고 결과를 요약한다."""
    gpu_mems = _detect_gpu_memories_gb()
    if workers == "auto":
        slots = compute_gpu_worker_slots(gpu_mems, vram_per_slot_gb=vram_per_slot_gb)
    else:
        n_req = max(1, int(workers))
        slots = compute_gpu_worker_slots(
            gpu_mems, vram_per_slot_gb=vram_per_slot_gb, max_workers=n_req
        )
        # GPU 1장에서 사용자가 명시적으로 병렬 워커 수를 준 경우에도 요청 수를 존중한다.
        if len(slots) < n_req:
            base = gpu_mems and len(gpu_mems) or 1
            slots = [i % base for i in range(n_req)]

    print(f"Detected GPUs (GiB): {gpu_mems} | Active worker slots: {slots}")
    if len(slots) > 1:
        _warmup_hf_cache()

    results: list[dict[str, Any]] = []
    if len(slots) == 1:
        for cfg_path in config_paths:
            results.append(
                _run_single_config(
                    cfg_path=cfg_path,
                    dataset_root=dataset_root,
                    out_root=out_root,
                    drive_backup_root=drive_backup_root,
                    gpu_idx=slots[0],
                )
            )
    else:
        # 슬롯 큐 방식으로 먼저 끝나는 GPU 슬롯이 다음 설정을 이어서 실행한다.
        import queue

        slot_queue: queue.Queue[int] = queue.Queue()
        for s in slots:
            slot_queue.put(s)

        def _worker_task(cfg_path: Path, idx: int) -> dict[str, Any]:
            gpu_idx = slot_queue.get()
            try:
                return _run_single_config(
                    cfg_path=cfg_path,
                    dataset_root=dataset_root,
                    out_root=out_root,
                    drive_backup_root=drive_backup_root,
                    gpu_idx=gpu_idx,
                    stagger_sec=3.0 * min(idx, len(slots) - 1),
                )
            finally:
                slot_queue.put(gpu_idx)

        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futs = [
                pool.submit(_worker_task, cfg_path, i)
                for i, cfg_path in enumerate(config_paths)
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

    print("=== Sweep Summary ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=sorted((PIPELINE_DIR / "configs").glob("v5_sft_c*.json")),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean/datasets",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean/runs",
    )
    parser.add_argument("--drive-backup-root", type=Path, default=None)
    parser.add_argument("--workers", default="1", help="'1', integer, or 'auto'")
    parser.add_argument("--vram-per-slot-gb", type=float, default=22.0)
    args = parser.parse_args()
    run_sweep(
        config_paths=args.configs,
        dataset_root=args.dataset_root,
        out_root=args.out_root,
        drive_backup_root=args.drive_backup_root,
        workers=args.workers,
        vram_per_slot_gb=args.vram_per_slot_gb,
    )


if __name__ == "__main__":
    main()
