"""v10 하이브리드 <think> · 대칭 반례 · 근거-선행 순수 SFT 3-arm 순차 학습 및 예산제어 추론 실행기."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_v9_breakthrough import (  # noqa: E402
    generate_v9_arm_predictions,
    summarize_v9_runs,
)
from src.baseline import load_baseline, validate_run_manifest  # noqa: E402
from src.evaluation import load, require, rows, save_new  # noqa: E402
from train_eval import (  # noqa: E402
    aggregate_token_mean_metrics,
    compute_completion_ce_and_kl_sums,
    encode_example,
    extract_completion_span,
    forward_completion_logits,
    probe_logits_strategy,
)


def _save_overwrite(path: Path, payload: Any) -> None:
    """기존 JSON 파일이 있으면 교체해 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    save_new(path, payload)


def _sync_to_drive(local_dir: Path, drive_dir: Path | None) -> None:
    """Google Drive 마운트 시 산출물을 즉시 백업한다."""
    if drive_dir is not None and Path("/content/drive/MyDrive").exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True)


def run_single_v10_arm(
    *,
    cfg: dict[str, Any],
    dataset_dir: Path,
    out_dir: Path,
    drive_backup_dir: Path | None = None,
) -> dict[str, Any]:
    """단일 v10 설정을 L4에서 학습하고 2단계 예산 제어(또는 비사고) Dev-1 추론까지 완료한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import get_cosine_schedule_with_warmup, set_seed

    run_id = cfg["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 이미 Drive에 완료본 또는 학습된 어댑터가 있으면 로컬로 복원한다.
    if drive_backup_dir is not None and drive_backup_dir.is_dir():
        has_drive_done = (drive_backup_dir / "predictions.jsonl").is_file() and (
            drive_backup_dir / "run_manifest.json"
        ).is_file()
        has_drive_adapter = (
            drive_backup_dir / "adapter" / "adapter_config.json"
        ).is_file() and (drive_backup_dir / "train_metrics.json").is_file()
        if has_drive_done and not (out_dir / "predictions.jsonl").is_file():
            shutil.copytree(drive_backup_dir, out_dir, dirs_exist_ok=True)
        elif (
            has_drive_adapter
            and not (out_dir / "adapter" / "adapter_config.json").is_file()
        ):
            shutil.copytree(drive_backup_dir, out_dir, dirs_exist_ok=True)

    if (out_dir / "predictions.jsonl").is_file() and (
        out_dir / "run_manifest.json"
    ).is_file():
        print(f"[SKIP] {run_id}: 이미 학습 및 추론이 완료되어 있습니다.")
        return {"run_id": run_id, "skipped": True}

    baseline = load_baseline()
    seed = int(cfg["seed"])
    set_seed(seed)

    train_rows = list(rows(dataset_dir / "train.jsonl"))
    dev_rows = list(rows(dataset_dir / "dev.jsonl"))
    manifest = load(dataset_dir / "dataset_manifest.json")
    require(
        manifest.get("leakage_checked") is True,
        "데이터셋 매니페스트의 leakage_checked가 참이어야 합니다.",
    )

    tr = cfg["training"]
    ev = cfg["eval"]
    require(
        int(tr["per_device_train_batch_size"]) == 1,
        "팀 L4 Lock은 per_device_train_batch_size=1을 강제합니다.",
    )
    train_thinking = bool(tr.get("train_thinking", False))
    loss_reduction = str(tr.get("loss_reduction", "token_mean"))
    kl_beta = float(tr.get("kl_beta", 0.0))
    kl_direction = str(tr.get("kl_direction", "forward"))

    t_start = time.perf_counter()
    load_seq_len = max(
        int(cfg["data"]["max_seq_length"]), int(ev.get("max_seq_length", 8192))
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=load_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )
    lora_cfg = cfg["lora"]
    adapter_dir = out_dir / "adapter"
    resumed_adapter = (adapter_dir / "adapter_config.json").is_file() and (
        out_dir / "train_metrics.json"
    ).is_file()
    optimizer = None
    scheduler = None

    if resumed_adapter:
        from peft import PeftModel

        print(
            f"[RESUME] {run_id}: 저장된 학습 어댑터를 복원하고 추론 단계만 이어갑니다."
        )
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        train_metrics = load(out_dir / "train_metrics.json")
        step_logs = list(train_metrics.get("step_logs") or [])
        train_min = float(train_metrics.get("train_minutes") or 0.0)
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["lora_alpha"]),
            lora_dropout=float(lora_cfg["lora_dropout"]),
            target_modules=list(lora_cfg["target_modules"]),
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=seed,
        )

        accum = int(tr["gradient_accumulation_steps"])
        epochs = int(tr["num_train_epochs"])
        steps_per_epoch = math.ceil(len(train_rows) / accum)
        total_steps = steps_per_epoch * epochs
        warmup_steps = int(total_steps * float(tr["warmup_ratio"]))

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=float(tr["learning_rate"]),
            weight_decay=float(tr["weight_decay"]),
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        encoded = [
            encode_example(
                tokenizer,
                r["messages"],
                r["teacher_answer"],
                max_seq_length=int(cfg["data"]["max_seq_length"]),
                thinking=train_thinking,
            )
            for r in train_rows
        ]
        spans = [extract_completion_span(labels) for _, labels in encoded]

        FastLanguageModel.for_training(model)
        model.train()
        logits_strategy = probe_logits_strategy(
            model, params, device=torch.device("cuda")
        )
        print(
            f"[{run_id}] train_thinking={train_thinking}, samples={len(encoded)}, "
            f"steps={total_steps}, kl_beta={kl_beta}, logits_strategy={logits_strategy}"
        )

        rng = random.Random(seed)
        step_logs: list[dict[str, Any]] = []
        global_step = 0

        for epoch in range(1, epochs + 1):
            order = list(range(len(encoded)))
            rng.shuffle(order)

            for start in range(0, len(order), accum):
                batch_idx = order[start : start + accum]
                optimizer.zero_grad(set_to_none=True)
                total_comp_tokens = sum(len(spans[idx][1]) for idx in batch_idx)

                ce_vals: list[float] = []
                kl_vals: list[float] = []
                comp_lens_batch: list[int] = []

                for idx in batch_idx:
                    ids, _ = encoded[idx]
                    prompt_len, comp_targets = spans[idx]
                    comp_len = len(comp_targets)
                    x = torch.tensor([ids], device="cuda", dtype=torch.long)
                    attn = torch.ones_like(x)
                    target_tensor = torch.tensor(
                        comp_targets, device="cuda", dtype=torch.long
                    )

                    ref_comp_logits = None
                    if kl_beta > 0.0:
                        disable_ctx = (
                            model.disable_adapter()
                            if hasattr(model, "disable_adapter")
                            else contextlib.nullcontext()
                        )
                        with (
                            torch.no_grad(),
                            disable_ctx,
                            torch.autocast("cuda", dtype=torch.bfloat16),
                        ):
                            ref_comp_logits = forward_completion_logits(
                                model,
                                x,
                                attn,
                                prompt_len,
                                comp_len,
                                strategy=logits_strategy,
                            ).detach()

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pi_comp_logits = forward_completion_logits(
                            model,
                            x,
                            attn,
                            prompt_len,
                            comp_len,
                            strategy=logits_strategy,
                        )
                    ce_sum, kl_sum = compute_completion_ce_and_kl_sums(
                        pi_comp_logits,
                        target_tensor,
                        ref_comp_logits=ref_comp_logits,
                        kl_direction=kl_direction,
                    )

                    if loss_reduction == "token_mean":
                        micro_loss = (ce_sum + kl_beta * kl_sum) / total_comp_tokens
                    else:
                        micro_loss = (
                            (ce_sum / comp_len) + kl_beta * (kl_sum / comp_len)
                        ) / len(batch_idx)
                    micro_loss.backward()

                    ce_vals.append(float(ce_sum.detach().item()))
                    kl_vals.append(float(kl_sum.detach().item()))
                    comp_lens_batch.append(comp_len)
                    del ref_comp_logits, pi_comp_logits, ce_sum, kl_sum, micro_loss

                agg = aggregate_token_mean_metrics(
                    ce_vals, kl_vals, comp_lens_batch, kl_beta=kl_beta
                )
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                global_step += 1

                log_row = {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": float(agg["total_loss"]),
                    "ce_loss": float(agg["ce_loss"]),
                    "kl_loss": float(agg["kl_loss"]),
                    "completion_tokens": int(agg["completion_tokens"]),
                    "mean_completion_tokens": round(
                        float(agg["mean_completion_tokens"]), 2
                    ),
                    "lr": scheduler.get_last_lr()[0],
                }
                step_logs.append(log_row)
                if (
                    global_step % 5 == 0
                    or global_step == 1
                    or global_step == total_steps
                ):
                    print(
                        f"[{run_id}] step={global_step}/{total_steps} "
                        f"ce={log_row['ce_loss']:.4f} kl={log_row['kl_loss']:.4f} "
                        f"tok={log_row['completion_tokens']}"
                    )

        train_min = round((time.perf_counter() - t_start) / 60.0, 2)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

        train_metrics = {
            "run_id": run_id,
            "train_thinking": train_thinking,
            "steps": len(step_logs),
            "train_minutes": train_min,
            "mean_ce_loss": round(
                sum(s["ce_loss"] for s in step_logs) / max(len(step_logs), 1), 4
            ),
            "initial_ce_loss": step_logs[0]["ce_loss"] if step_logs else None,
            "final_ce_loss": step_logs[-1]["ce_loss"] if step_logs else None,
            "final_kl_loss": step_logs[-1]["kl_loss"] if step_logs else None,
            "step_logs": step_logs,
        }
        _save_overwrite(out_dir / "train_metrics.json", train_metrics)
        # 학습 완료 직후 어댑터를 Drive에 우선 백업해 추론 중 세션 종료 시 재학습을 방지한다.
        _sync_to_drive(out_dir, drive_backup_dir)

    # 학습 직후 동일 모델 인스턴스로 Dev-1 추론(2단계 예산 제어 또는 비사고)을 즉시 수행한다.
    arm_eval_cfg = dict(ev)
    arm_eval_cfg["run_id"] = run_id
    arm_eval_cfg["description"] = cfg.get("description", "")
    generate_v9_arm_predictions(
        model=model,
        tokenizer=tokenizer,
        dev_rows=dev_rows,
        arm_cfg=arm_eval_cfg,
        baseline=baseline,
        out_dir=out_dir,
        seed_base=seed,
        drive_backup_dir=drive_backup_dir,
    )

    eval_gen = dict(baseline["generation"])
    eval_gen["thinking"] = bool(ev.get("thinking", False))
    run_manifest = {
        "run_id": run_id,
        "base_model": baseline["model"],
        "revision": baseline["revision"],
        "adapter_path": "adapter/",
        "prompt_id": baseline["prompt_id"],
        "generation": eval_gen,
        "train_ids": manifest["train_ids"],
        "dev_ids": manifest["dev_ids"],
        "leakage_checked": True,
        "training": tr,
        "eval": ev,
        "lora": lora_cfg,
        "step_logs": step_logs,
    }
    validate_run_manifest(run_manifest)
    _save_overwrite(out_dir / "run_manifest.json", run_manifest)
    _sync_to_drive(out_dir, drive_backup_dir)

    del model, tokenizer, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    total_min = round((time.perf_counter() - t_start) / 60.0, 2)
    print(f"[DONE] {run_id} 완료 (학습 {train_min}분 / 전체 {total_min}분)")
    return {"run_id": run_id, "train_minutes": train_min, "total_minutes": total_min}


def run_v10_sweep(
    *,
    config_paths: list[Path],
    dataset_root: Path,
    out_root: Path,
    drive_backup_root: Path | None = None,
) -> dict[str, Any]:
    """v10 3-arm 설정을 단일 GPU 세션에서 순차 학습·추론하고 종합 리포트를 생성한다."""
    results: list[dict[str, Any]] = []
    for cfg_p in config_paths:
        cfg = load(cfg_p)
        rid = cfg["run_id"]
        bdir = None if drive_backup_root is None else (drive_backup_root / rid)
        res = run_single_v10_arm(
            cfg=cfg,
            dataset_dir=dataset_root / rid,
            out_dir=out_root / rid,
            drive_backup_dir=bdir,
        )
        results.append(res)

    rep = summarize_v9_runs(out_root, baseline_run="v10_a3_nothink_evfirst_cf260")

    # 하이브리드 모델이 스스로 빈 <think> 직답을 선택한 비율을 추가 집계한다.
    for entry in rep["runs"]:
        pf = out_root / entry["run_id"] / "predictions.jsonl"
        recs = list(rows(pf))
        empty_think = sum(1 for r in recs if int(r.get("think_tokens") or 0) <= 6)
        entry["self_fast_direct_count"] = empty_think
        entry["self_fast_direct_rate"] = round(empty_think / max(len(recs), 1), 4)

    _save_overwrite(
        out_root / "v10_sweep_summary.json", {"arms": results, "latency": rep}
    )
    (out_root / "v10_latency_summary.md").write_text(rep["markdown"], encoding="utf-8")
    if drive_backup_root is not None and Path("/content/drive/MyDrive").exists():
        drive_backup_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            out_root / "v10_sweep_summary.json",
            drive_backup_root / "v10_sweep_summary.json",
        )
        shutil.copy2(
            out_root / "v10_latency_summary.md",
            drive_backup_root / "v10_latency_summary.md",
        )
    print("\n" + rep["markdown"])
    return rep


def main() -> None:
    """명령줄 진입점: 지정된 v10 설정 목록을 순차 학습·추론한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--drive-backup-root", type=Path, default=None)
    args = parser.parse_args()
    run_v10_sweep(
        config_paths=args.configs,
        dataset_root=args.dataset_root,
        out_root=args.out_root,
        drive_backup_root=args.drive_backup_root,
    )


if __name__ == "__main__":
    main()
