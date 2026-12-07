"""docs/architecture 규약을 따르는 단일 진입 QLoRA 학습(토큰 평균·KL-Anchor 지원) 및 greedy Dev 평가 실행기."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import load_baseline, validate_run_manifest  # noqa: E402
from src.evaluation import load, require, rows, save_new  # noqa: E402


def encode_example(tokenizer, messages, answer, *, max_seq_length, thinking=False):
    """질문·지문 프롬프트와 모범답안을 완성부 전용(-100 마스킹) 학습 토큰으로 인코딩한다."""
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    prompt_ids = tokenizer(prompt_text)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [
        tokenizer.eos_token_id
    ]
    input_ids = prompt_ids + answer_ids
    require(
        len(input_ids) <= max_seq_length,
        f"Example exceeds max_seq_length={max_seq_length}: {len(input_ids)}",
    )
    labels = [-100] * len(prompt_ids) + answer_ids
    return input_ids, labels


def extract_completion_span(labels: list[int]) -> tuple[int, list[int]]:
    """레이블([-100]*prompt_len + answer_ids)에서 프롬프트 길이와 응답 정답 토큰을 분리·검증한다."""
    first_valid = next((i for i, val in enumerate(labels) if val != -100), None)
    require(
        first_valid is not None and first_valid >= 1,
        "유효한 프롬프트/응답 경계(-100 접두사 이후 정답 토큰)가 필요합니다.",
    )
    comp_targets = labels[first_valid:]
    require(
        all(val != -100 for val in comp_targets),
        "응답 구간 중간에 -100 마스킹이 있으면 슬라이스 손실을 계산할 수 없습니다.",
    )
    return first_valid, comp_targets


def completion_logit_slice_bounds(prompt_len: int, comp_len: int) -> tuple[int, int]:
    """시프트된 다음 토큰 로짓([prompt_len - 1 : prompt_len - 1 + comp_len]) 경계를 반환한다."""
    require(
        prompt_len >= 1 and comp_len >= 1, "프롬프트와 응답 길이는 1 이상이어야 합니다."
    )
    start = prompt_len - 1
    return start, start + comp_len


def aggregate_token_mean_metrics(
    ce_sums: list[float],
    kl_sums: list[float],
    comp_lens: list[int],
    *,
    kl_beta: float = 0.0,
) -> dict[str, float | int]:
    """누적 배치 전체의 유효 응답 토큰 수 기준으로 CE·KL·총 손실을 정확히 집계한다."""
    require(
        len(ce_sums) == len(kl_sums) == len(comp_lens) and len(comp_lens) > 0,
        "손실 집계 입력 길이가 일치하지 않거나 비어 있습니다.",
    )
    total_tokens = sum(comp_lens)
    require(total_tokens > 0, "유효 응답 토큰 합계가 0보다 커야 합니다.")
    ce_mean = sum(ce_sums) / total_tokens
    kl_mean = sum(kl_sums) / total_tokens
    total_loss = ce_mean + kl_beta * kl_mean
    return {
        "ce_loss": float(ce_mean),
        "kl_loss": float(kl_mean),
        "total_loss": float(total_loss),
        "completion_tokens": int(total_tokens),
        "mean_completion_tokens": float(total_tokens / len(comp_lens)),
    }


def _resolve_backbone_and_head(model: Any) -> tuple[Any, Any] | None:
    """PEFT/Unsloth 래퍼 아래의 트랜스포머 백본과 lm_head를 안전하게 탐색한다."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = getattr(base, "config", None)
    if cfg is not None and getattr(cfg, "final_logit_softcapping", None):
        return None
    backbone = getattr(base, "model", None)
    lm_head = (
        model.get_output_embeddings()
        if hasattr(model, "get_output_embeddings")
        else getattr(base, "lm_head", None)
    )
    if backbone is None or lm_head is None:
        return None
    return backbone, lm_head


def forward_completion_logits(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    prompt_len: int,
    comp_len: int,
    *,
    strategy: str = "full_slice",
) -> Any:
    """전체 어휘 로짓([1, 8192, V]) 복제를 피하면서 응답 구간 로짓([1, comp_len, V])만 반환한다."""
    seq_len = int(input_ids.shape[1])
    start, end = completion_logit_slice_bounds(prompt_len, comp_len)

    if strategy == "logits_to_keep":
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=comp_len + 1,
        )
        logits = out.logits
        if int(logits.shape[1]) == comp_len + 1:
            return logits[:, :-1, :]
        if int(logits.shape[1]) == seq_len:
            return logits[:, start:end, :]
        raise ValueError(
            f"logits_to_keep 길이 불일치: got={logits.shape[1]}, expected={comp_len + 1}"
        )

    if strategy == "backbone_slice":
        resolved = _resolve_backbone_and_head(model)
        require(
            resolved is not None, "backbone_slice에 필요한 백본/lm_head가 없습니다."
        )
        backbone, lm_head = resolved
        backbone_out = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = (
            backbone_out.last_hidden_state
            if hasattr(backbone_out, "last_hidden_state")
            else backbone_out[0]
        )
        return lm_head(hidden[:, start:end, :])

    if strategy == "full_slice":
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return out.logits[:, start:end, :]

    raise ValueError(f"알 수 없는 logits 전략입니다: {strategy}")


def compute_completion_ce_and_kl_sums(
    pi_comp_logits: Any,
    target_ids: Any,
    *,
    ref_comp_logits: Any = None,
    kl_direction: str = "forward",
    chunk_size: int = 64,
) -> tuple[Any, Any]:
    """응답 구간 로짓에서 float32 기반 CE 토큰 합계와 선택적 KL 발산 합계를 청크 단위로 계산한다."""
    import torch
    import torch.nn.functional as F

    require(
        kl_direction in ("forward", "reverse"),
        f"지원하지 않는 kl_direction입니다: {kl_direction}",
    )
    comp_len = int(target_ids.shape[0])
    require(
        int(pi_comp_logits.shape[1]) == comp_len,
        f"응답 로짓 길이({pi_comp_logits.shape[1]})와 타깃 길이({comp_len})가 다릅니다.",
    )

    ce_total = pi_comp_logits.new_zeros((), dtype=torch.float32)
    kl_total = pi_comp_logits.new_zeros((), dtype=torch.float32)

    for c0 in range(0, comp_len, chunk_size):
        c1 = min(c0 + chunk_size, comp_len)
        pi_chunk = pi_comp_logits[:, c0:c1, :].squeeze(0).float()
        log_p_pi = F.log_softmax(pi_chunk, dim=-1)
        ce_chunk = F.nll_loss(log_p_pi, target_ids[c0:c1], reduction="sum")
        ce_total = ce_total + ce_chunk

        if ref_comp_logits is not None:
            ref_chunk = ref_comp_logits[:, c0:c1, :].squeeze(0).float()
            log_p_ref = F.log_softmax(ref_chunk, dim=-1)
            if kl_direction == "forward":
                # KL(pi_ref || pi_theta): 기준선 P0가 높게 보는 정답·수치 토큰 분포 이탈을 직접 억제한다.
                kl_chunk = F.kl_div(
                    log_p_pi, log_p_ref, reduction="sum", log_target=True
                )
            else:
                kl_chunk = F.kl_div(
                    log_p_ref, log_p_pi, reduction="sum", log_target=True
                )
            kl_total = kl_total + kl_chunk

    return ce_total, kl_total


def probe_logits_strategy(model: Any, params: list[Any], *, device: Any) -> str:
    """실제 모델에서 수치 일치와 그래디언트 전파를 검증해 가장 메모리 효율적인 슬라이스 전략을 선택한다."""
    import torch

    x = torch.tensor([[1, 2, 3, 4, 5, 6]], device=device, dtype=torch.long)
    attn = torch.ones_like(x)
    prompt_len, comp_len = 4, 2
    start, end = completion_logit_slice_bounds(prompt_len, comp_len)
    use_amp = device.type == "cuda"
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else contextlib.nullcontext()
    )

    with torch.no_grad(), amp_ctx:
        ref_out = model(input_ids=x, attention_mask=attn, use_cache=False)
        ref_slice = ref_out.logits[:, start:end, :].float().detach()
        del ref_out

    for cand in ("logits_to_keep", "backbone_slice", "full_slice"):
        try:
            with torch.no_grad(), amp_ctx:
                test_logits = forward_completion_logits(
                    model, x, attn, prompt_len, comp_len, strategy=cand
                )
            if tuple(test_logits.shape[:2]) != (1, comp_len):
                continue
            if not torch.allclose(test_logits.float(), ref_slice, atol=2e-2, rtol=1e-2):
                continue
            # 학습 파라미터(초기·최종 레이어)로 실제 역전파 그래프가 이어지는지 1회 확인한다.
            if cand != "full_slice" and params:
                sample_params = params[:2] + (params[-2:] if len(params) > 2 else [])
                with amp_ctx:
                    grad_logits = forward_completion_logits(
                        model, x, attn, prompt_len, comp_len, strategy=cand
                    )
                    probe_loss = grad_logits.float().sum()
                grads = torch.autograd.grad(
                    probe_loss, sample_params, allow_unused=True
                )
                if not any(g is not None for g in grads):
                    continue
            return cand
        except Exception:
            continue
    return "full_slice"


def generate_greedy_predictions(
    *,
    model: Any,
    tokenizer: Any,
    dev_rows: list[dict[str, Any]],
    baseline: dict[str, Any],
    run_label: str,
    preds_path: Path,
) -> int:
    """P0 + greedyLock 설정으로 Dev/Holdout 행을 추론하고 predictions.jsonl로 저장한다."""
    from unsloth import FastLanguageModel
    import torch

    gen = baseline["generation"]
    FastLanguageModel.for_inference(model)
    model.eval()
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with torch.inference_mode(), preds_path.open("w", encoding="utf-8") as stream:
        for r in dev_rows:
            prompt_text = tokenizer.apply_chat_template(
                r["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=gen["thinking"],
            )
            inp = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            out_ids = model.generate(
                **inp,
                max_new_tokens=gen["max_new_tokens"],
                do_sample=gen["do_sample"],
                repetition_penalty=gen["repetition_penalty"],
                pad_token_id=tokenizer.eos_token_id,
            )[0, inp["input_ids"].shape[1] :].tolist()
            answer = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            finish = (
                "length"
                if len(out_ids) == gen["max_new_tokens"]
                and out_ids[-1] != tokenizer.eos_token_id
                else "stop"
            )
            pred = {
                "question_id": r["question_id"],
                "status": "ok",
                "run": run_label,
                "answer": answer,
                "document_ids": [r["document_id"]],
                "context_sha256": r["context_sha256"],
                "generated_tokens": len(out_ids),
                "max_new_tokens": gen["max_new_tokens"],
                "finish_reason": finish,
            }
            stream.write(json.dumps(pred, ensure_ascii=False) + "\n")
            count += 1
    return count


def _save_and_eval_epoch(
    *,
    model,
    tokenizer,
    cfg,
    baseline,
    manifest,
    dev_rows,
    step_logs,
    train_metrics,
    target_dir,
    run_label,
    drive_backup_dir=None,
    init_adapter=None,
):
    """어댑터·Dev 추론 결과·학습 메트릭·run_manifest를 저장하고 지정 시 Google Drive에 백업한다."""
    gen = baseline["generation"]
    target_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = target_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    preds_path = target_dir / "predictions.jsonl"
    generate_greedy_predictions(
        model=model,
        tokenizer=tokenizer,
        dev_rows=dev_rows,
        baseline=baseline,
        run_label=run_label,
        preds_path=preds_path,
    )

    run_manifest = {
        "run_id": run_label,
        "base_model": baseline["model"],
        "revision": baseline["revision"],
        "adapter_path": "adapter/",
        "prompt_id": baseline["prompt_id"],
        "generation": gen,
        "train_ids": manifest["train_ids"],
        "dev_ids": manifest["dev_ids"],
        "leakage_checked": True,
        "training": cfg["training"],
        "lora": cfg["lora"],
        "step_logs": list(step_logs),
    }
    if init_adapter is not None:
        run_manifest["init_adapter"] = str(init_adapter)
    validate_run_manifest(run_manifest)
    save_new(target_dir / "run_manifest.json", run_manifest)
    save_new(target_dir / "train_metrics.json", train_metrics)

    if drive_backup_dir is not None and Path("/content/drive/MyDrive").exists():
        drive_backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(target_dir, drive_backup_dir, dirs_exist_ok=True)
        print(f"Backed up {run_label} -> {drive_backup_dir}")


def resolve_init_adapter_path(cfg, init_adapter=None):
    """설정의 init_adapter 경로 또는 명시 인자를 절대 경로로 해석한다."""
    raw = (
        init_adapter
        if init_adapter is not None
        else cfg.get("training", {}).get("init_adapter")
    )
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else (ROOT / path)


def run_train_and_eval(
    cfg, dataset_dir, out_dir, *, drive_backup_dir=None, init_adapter=None
):
    """L4에서 코사인 학습률·토큰 손실·KL-Anchor로 QLoRA를 학습하고 greedy Dev 예측을 생성한다."""
    from unsloth import FastLanguageModel
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import get_cosine_schedule_with_warmup, set_seed

    baseline = load_baseline()
    gen = baseline["generation"]
    seed = cfg["seed"]
    set_seed(seed)

    train_rows = list(rows(dataset_dir / "train.jsonl"))
    dev_rows = list(rows(dataset_dir / "dev.jsonl"))
    manifest = load(dataset_dir / "dataset_manifest.json")
    require(
        manifest.get("leakage_checked") is True,
        "Dataset manifest lacks leakage_checked=true",
    )

    tr = cfg["training"]
    require(
        tr["per_device_train_batch_size"] == 1,
        "Team lock requires per_device_train_batch_size=1 on L4",
    )
    loss_reduction = tr.get("loss_reduction", "sample_mean")
    kl_beta = float(tr.get("kl_beta", 0.0))
    kl_direction = tr.get("kl_direction", "forward")
    require(
        loss_reduction in ("sample_mean", "token_mean"),
        f"지원하지 않는 loss_reduction입니다: {loss_reduction}",
    )
    require(kl_beta >= 0.0, "kl_beta는 0 이상이어야 합니다.")
    require(
        kl_direction in ("forward", "reverse"),
        f"지원하지 않는 kl_direction입니다: {kl_direction}",
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=cfg["data"]["max_seq_length"],
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )
    lora_cfg = cfg["lora"]
    # Unsloth의 L4 메모리 최적화(unsloth 그래디언트 체크포인팅)를 항상 유지한다.
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    resolved_init = resolve_init_adapter_path(cfg, init_adapter)
    if resolved_init is not None:
        require(
            (resolved_init / "adapter_config.json").is_file()
            and (resolved_init / "adapter_model.safetensors").is_file(),
            f"초기 어댑터 파일이 없습니다: {resolved_init}",
        )
        init_cfg = load(resolved_init / "adapter_config.json")
        require(
            int(init_cfg.get("r", 0)) == int(lora_cfg["r"])
            and int(init_cfg.get("lora_alpha", 0)) == int(lora_cfg["lora_alpha"]),
            "초기 어댑터의 LoRA r/lora_alpha가 설정과 일치해야 합니다.",
        )
        # 기존 어댑터 가중치를 Unsloth 패치된 LoRA 레이어에 정확히 적재한다.
        init_weights = load_file(str(resolved_init / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, init_weights)
        lora_missing = [k for k in res.missing_keys if "lora_" in k]
        require(
            not res.unexpected_keys and not lora_missing,
            f"초기 어댑터 키 매핑 오류: unexpected={res.unexpected_keys[:5]}, missing_lora={lora_missing[:5]}",
        )
        print(
            f"Loaded trainable init_adapter ({len(init_weights)} tensors) from {resolved_init}"
        )

    accum = tr["gradient_accumulation_steps"]
    epochs = tr["num_train_epochs"]
    eval_every_epoch = bool(tr.get("eval_every_epoch", False))
    steps_per_epoch = math.ceil(len(train_rows) / accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * tr["warmup_ratio"])

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=tr["learning_rate"], weight_decay=tr["weight_decay"]
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    encoded = [
        encode_example(
            tokenizer,
            r["messages"],
            r["teacher_answer"],
            max_seq_length=cfg["data"]["max_seq_length"],
            thinking=gen["thinking"],
        )
        for r in train_rows
    ]
    spans = [extract_completion_span(labels) for _, labels in encoded]

    use_sliced_objective = (loss_reduction == "token_mean") or (kl_beta > 0.0)
    logits_strategy = "fused_ce"
    if use_sliced_objective:
        FastLanguageModel.for_training(model)
        model.train()
        logits_strategy = probe_logits_strategy(
            model, params, device=torch.device("cuda")
        )
        print(
            f"[{cfg['run_id']}] objective=({loss_reduction}, kl_beta={kl_beta}, "
            f"kl_dir={kl_direction}) | logits_strategy={logits_strategy}"
        )

    rng = random.Random(seed)
    step_logs: list[dict[str, Any]] = []
    global_step = 0

    def _build_metrics_snapshot() -> dict[str, Any]:
        return {
            "run_id": cfg["run_id"],
            "loss_reduction": loss_reduction,
            "kl_beta": kl_beta,
            "kl_direction": kl_direction,
            "logits_strategy": logits_strategy,
            "steps": len(step_logs),
            "initial_ce_loss": step_logs[0]["ce_loss"] if step_logs else None,
            "final_ce_loss": step_logs[-1]["ce_loss"] if step_logs else None,
            "initial_kl_loss": step_logs[0]["kl_loss"] if step_logs else None,
            "final_kl_loss": step_logs[-1]["kl_loss"] if step_logs else None,
            "final_total_loss": step_logs[-1]["total_loss"] if step_logs else None,
            "mean_completion_tokens": (
                round(
                    sum(s["mean_completion_tokens"] for s in step_logs)
                    / len(step_logs),
                    2,
                )
                if step_logs
                else 0.0
            ),
            "step_logs": list(step_logs),
        }

    for epoch in range(1, epochs + 1):
        FastLanguageModel.for_training(model)
        model.train()
        order = list(range(len(encoded)))
        rng.shuffle(order)

        for start in range(0, len(order), accum):
            batch_idx = order[start : start + accum]
            optimizer.zero_grad(set_to_none=True)
            total_comp_tokens = sum(len(spans[idx][1]) for idx in batch_idx)

            if not use_sliced_objective:
                ce_means: list[float] = []
                for idx in batch_idx:
                    ids, labels = encoded[idx]
                    x = torch.tensor([ids], device="cuda")
                    y = torch.tensor([labels], device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(
                            input_ids=x,
                            attention_mask=torch.ones_like(x),
                            labels=y,
                            use_cache=False,
                        ).loss
                    (loss / len(batch_idx)).backward()
                    ce_means.append(float(loss.item()))
                ce_step = sum(ce_means) / len(ce_means)
                kl_step = 0.0
                total_step_loss = ce_step
            else:
                ce_vals: list[float] = []
                kl_vals: list[float] = []
                comp_lens_batch: list[int] = []
                for idx in batch_idx:
                    ids, _ = encoded[idx]
                    prompt_len, comp_targets = spans[idx]
                    comp_len = len(comp_targets)
                    x = torch.tensor([ids], device="cuda")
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

                if loss_reduction == "token_mean":
                    agg = aggregate_token_mean_metrics(
                        ce_vals, kl_vals, comp_lens_batch, kl_beta=kl_beta
                    )
                    ce_step = float(agg["ce_loss"])
                    kl_step = float(agg["kl_loss"])
                    total_step_loss = float(agg["total_loss"])
                else:
                    ce_step = sum(
                        c / n for c, n in zip(ce_vals, comp_lens_batch)
                    ) / len(comp_lens_batch)
                    kl_step = sum(
                        k / n for k, n in zip(kl_vals, comp_lens_batch)
                    ) / len(comp_lens_batch)
                    total_step_loss = ce_step + kl_beta * kl_step

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            log_row = {
                "epoch": epoch,
                "step": global_step,
                "loss": total_step_loss,
                "ce_loss": ce_step,
                "kl_loss": kl_step,
                "total_loss": total_step_loss,
                "completion_tokens": total_comp_tokens,
                "mean_completion_tokens": round(total_comp_tokens / len(batch_idx), 2),
                "lr": scheduler.get_last_lr()[0],
            }
            step_logs.append(log_row)
            print(
                f"[{cfg['run_id']}] epoch={epoch}/{epochs} step={global_step}/{total_steps} "
                f"ce={ce_step:.4f} kl={kl_step:.4f} total={total_step_loss:.4f} tok={total_comp_tokens}"
            )

        if eval_every_epoch and epoch < epochs:
            ep_backup = (
                None
                if drive_backup_dir is None
                else drive_backup_dir / f"epoch_{epoch}"
            )
            _save_and_eval_epoch(
                model=model,
                tokenizer=tokenizer,
                cfg=cfg,
                baseline=baseline,
                manifest=manifest,
                dev_rows=dev_rows,
                step_logs=step_logs,
                train_metrics=_build_metrics_snapshot(),
                target_dir=out_dir / f"epoch_{epoch}",
                run_label=f"{cfg['run_id']}_e{epoch}",
                drive_backup_dir=ep_backup,
                init_adapter=resolved_init,
            )

    _save_and_eval_epoch(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        baseline=baseline,
        manifest=manifest,
        dev_rows=dev_rows,
        step_logs=step_logs,
        train_metrics=_build_metrics_snapshot(),
        target_dir=out_dir,
        run_label=cfg["run_id"],
        drive_backup_dir=drive_backup_dir,
        init_adapter=resolved_init,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drive-backup-dir", type=Path, default=None)
    parser.add_argument("--init-adapter", type=Path, default=None)
    args = parser.parse_args()
    run_train_and_eval(
        load(args.config),
        args.dataset,
        args.out,
        drive_backup_dir=args.drive_backup_dir,
        init_adapter=args.init_adapter,
    )


if __name__ == "__main__":
    main()
