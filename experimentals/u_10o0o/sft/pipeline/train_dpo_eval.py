"""기준선 P0 고정 참조 로그확률 기반 DPO+RPO 학습 및 에폭별 Dev 평가 실행기."""

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import load_baseline, validate_run_manifest  # noqa: E402
from src.evaluation import load, require, rows, save_new  # noqa: E402


def encode_prompt_and_completion(
    tokenizer, messages, completion, *, max_seq_length, thinking=False
):
    """프롬프트와 응답 문자열을 잘림 없이 인코딩해 프롬프트 길이·전체 토큰·응답 토큰을 반환한다."""
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    prompt_ids = tokenizer(prompt_text)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"] + [
        tokenizer.eos_token_id
    ]
    input_ids = prompt_ids + completion_ids
    require(
        len(input_ids) <= max_seq_length,
        f"Example exceeds max_seq_length={max_seq_length}: {len(input_ids)}",
    )
    return len(prompt_ids), input_ids, completion_ids


def completion_logit_slice_bounds(prompt_len, comp_len):
    """프롬프트·응답 길이에 대응하는 시프트 로짓 슬라이스 시작/끝 인덱스를 검증·반환한다."""
    require(comp_len > 0 and prompt_len >= 1, "Empty completion or prompt")
    start = prompt_len - 1
    return start, start + comp_len


def completion_logprob_from_logits(logits, prompt_len, completion_ids):
    """응답 구간 로짓만 슬라이싱해 토큰 로그확률 합계와 평균을 계산한다."""
    import torch
    import torch.nn.functional as F

    comp_len = len(completion_ids)
    start, end = completion_logit_slice_bounds(prompt_len, comp_len)
    # prompt_len - 1 위치가 completion_ids[0]을 예측하며 총 comp_len 길이를 맞춘다.
    sliced = logits[:, start:end, :].float()
    log_probs = F.log_softmax(sliced, dim=-1)
    targets = torch.tensor(completion_ids, device=logits.device, dtype=torch.long).view(
        1, comp_len, 1
    )
    tok_logps = log_probs.gather(-1, targets).squeeze(0).squeeze(-1)
    return tok_logps.sum(), tok_logps.mean()


def compute_dpo_rpo_loss(
    pi_c_sum,
    pi_c_mean,
    pi_r_sum,
    ref_c_sum,
    ref_r_sum,
    *,
    beta=0.1,
    rpo_alpha=0.25,
):
    """선호쌍 DPO 손실과 정답 NLL 앵커 항(RPO) 및 보상 마진을 계산한다."""
    import torch.nn.functional as F

    chosen_rewards = beta * (pi_c_sum - ref_c_sum)
    rejected_rewards = beta * (pi_r_sum - ref_r_sum)
    margin = chosen_rewards - rejected_rewards
    dpo_loss = -F.logsigmoid(margin)
    rpo_loss = -pi_c_mean
    total_loss = dpo_loss + rpo_alpha * rpo_loss
    return total_loss, margin.detach()


def _forward_completion_logp(model, input_ids, prompt_len, completion_ids):
    import torch

    x = torch.tensor([input_ids], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            use_cache=False,
        )
    return completion_logprob_from_logits(out.logits, prompt_len, completion_ids)


def _eval_and_save_checkpoint(
    *,
    model,
    tokenizer,
    cfg,
    baseline,
    manifest,
    dev_rows,
    step_logs,
    epoch_dir,
    run_label,
    drive_backup_dir=None,
):
    """현재 어댑터를 저장하고 Dev 문항 greedy 추론 및 매니페스트 검증·백업을 수행한다."""
    import torch
    from unsloth import FastLanguageModel

    gen = baseline["generation"]
    epoch_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = epoch_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    FastLanguageModel.for_inference(model)
    model.eval()
    preds_path = epoch_dir / "predictions.jsonl"
    with torch.inference_mode(), preds_path.open("w", encoding="utf-8") as stream:
        for row in dev_rows:
            prompt_text = tokenizer.apply_chat_template(
                row["messages"],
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
                "question_id": row["question_id"],
                "status": "ok",
                "run": run_label,
                "answer": answer,
                "document_ids": [row["document_id"]],
                "context_sha256": row["context_sha256"],
                "generated_tokens": len(out_ids),
                "max_new_tokens": gen["max_new_tokens"],
                "finish_reason": finish,
            }
            stream.write(json.dumps(pred, ensure_ascii=False) + "\n")

    run_manifest = {
        "run_id": run_label,
        "method": cfg.get("method", "dpo_rpo"),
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
        "step_logs": step_logs,
    }
    validate_run_manifest(run_manifest)
    save_new(epoch_dir / "run_manifest.json", run_manifest)

    if drive_backup_dir is not None and Path("/content/drive/MyDrive").exists():
        dst = drive_backup_dir / epoch_dir.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(epoch_dir, dst, dirs_exist_ok=True)
        print(f"Backed up {epoch_dir.name} to Drive: {dst}")


def run_dpo_train_and_eval(cfg, dataset_dir, out_dir, drive_backup_dir=None):
    """기반 모델 참조 로그확률을 사전 계산한 뒤 LoRA DPO+RPO 학습과 에폭별 Dev 평가를 실행한다."""
    import torch
    from transformers import get_cosine_schedule_with_warmup, set_seed
    from unsloth import FastLanguageModel

    baseline = load_baseline()
    gen = baseline["generation"]
    seed = cfg["seed"]
    set_seed(seed)

    pair_rows = list(rows(dataset_dir / "dpo_pairs.jsonl"))
    anchor_path = dataset_dir / "normal_anchors.jsonl"
    anchor_rows = list(rows(anchor_path)) if anchor_path.exists() else []
    dev_rows = list(rows(dataset_dir / "dev.jsonl"))
    manifest = load(dataset_dir / "dataset_manifest.json")
    require(
        manifest.get("leakage_checked") is True,
        "Dataset manifest lacks leakage_checked=true",
    )

    max_len = cfg["data"]["max_seq_length"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=max_len,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )

    # 1) LoRA 부착 전 순수 기준선 P0 모델로 참조 로그확률을 1회 사전 계산한다.
    model.eval()
    encoded_pairs = []
    with torch.inference_mode():
        for row in pair_rows:
            p_len_c, ids_c, comp_c = encode_prompt_and_completion(
                tokenizer,
                row["messages"],
                row["chosen"],
                max_seq_length=max_len,
                thinking=gen["thinking"],
            )
            p_len_r, ids_r, comp_r = encode_prompt_and_completion(
                tokenizer,
                row["messages"],
                row["rejected"],
                max_seq_length=max_len,
                thinking=gen["thinking"],
            )
            ref_c_sum, _ = _forward_completion_logp(model, ids_c, p_len_c, comp_c)
            ref_r_sum, _ = _forward_completion_logp(model, ids_r, p_len_r, comp_r)
            encoded_pairs.append(
                {
                    "p_len_c": p_len_c,
                    "ids_c": ids_c,
                    "comp_c": comp_c,
                    "p_len_r": p_len_r,
                    "ids_r": ids_r,
                    "comp_r": comp_r,
                    "ref_c_sum": float(ref_c_sum.item()),
                    "ref_r_sum": float(ref_r_sum.item()),
                }
            )

        encoded_anchors = []
        for row in anchor_rows:
            p_len_a, ids_a, comp_a = encode_prompt_and_completion(
                tokenizer,
                row["messages"],
                row["answer"],
                max_seq_length=max_len,
                thinking=gen["thinking"],
            )
            _, ref_a_mean = _forward_completion_logp(model, ids_a, p_len_a, comp_a)
            encoded_anchors.append(
                {
                    "p_len_a": p_len_a,
                    "ids_a": ids_a,
                    "comp_a": comp_a,
                    "ref_a_mean": float(ref_a_mean.item()),
                }
            )
    print(
        f"Precomputed ref logps: {len(encoded_pairs)} pairs, {len(encoded_anchors)} anchors"
    )

    lora_cfg = cfg["lora"]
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

    tr = cfg["training"]
    require(
        tr["per_device_train_batch_size"] == 1,
        "Team lock requires per_device_train_batch_size=1 on L4",
    )
    accum = tr["gradient_accumulation_steps"]
    epochs = tr["num_train_epochs"]
    beta = tr.get("dpo_beta", 0.1)
    rpo_alpha = tr.get("rpo_alpha", 0.25)
    anchor_weight = tr.get("anchor_weight", 0.25)

    steps_per_epoch = math.ceil(len(encoded_pairs) / accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * tr["warmup_ratio"])

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=tr["learning_rate"], weight_decay=tr["weight_decay"]
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    rng = random.Random(seed)
    step_logs = []
    global_step = 0
    anchor_cursor = 0

    for epoch in range(1, epochs + 1):
        FastLanguageModel.for_training(model)
        model.train()
        order = list(range(len(encoded_pairs)))
        rng.shuffle(order)
        if encoded_anchors:
            anchor_order = list(range(len(encoded_anchors)))
            rng.shuffle(anchor_order)

        for start in range(0, len(order), accum):
            batch_idx = order[start : start + accum]
            optimizer.zero_grad(set_to_none=True)
            step_losses = []
            step_margins = []

            for idx in batch_idx:
                item = encoded_pairs[idx]
                pi_c_sum, pi_c_mean = _forward_completion_logp(
                    model, item["ids_c"], item["p_len_c"], item["comp_c"]
                )
                pi_r_sum, _ = _forward_completion_logp(
                    model, item["ids_r"], item["p_len_r"], item["comp_r"]
                )
                loss, margin = compute_dpo_rpo_loss(
                    pi_c_sum,
                    pi_c_mean,
                    pi_r_sum,
                    item["ref_c_sum"],
                    item["ref_r_sum"],
                    beta=beta,
                    rpo_alpha=rpo_alpha,
                )
                (loss / len(batch_idx)).backward()
                step_losses.append(float(loss.item()))
                step_margins.append(float(margin.item()))

            # 정상 통과 P0 앵커를 스텝당 최대 2건 섞어 기준선 분포 이탈(망각)을 억제한다.
            if encoded_anchors and anchor_weight > 0:
                anchors_per_step = min(2, len(encoded_anchors))
                for _ in range(anchors_per_step):
                    a_item = encoded_anchors[
                        anchor_order[anchor_cursor % len(encoded_anchors)]
                    ]
                    anchor_cursor += 1
                    _, pi_a_mean = _forward_completion_logp(
                        model, a_item["ids_a"], a_item["p_len_a"], a_item["comp_a"]
                    )
                    kl_anchor = (pi_a_mean - a_item["ref_a_mean"]).pow(2)
                    ((anchor_weight / anchors_per_step) * kl_anchor).backward()

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            log_row = {
                "epoch": epoch,
                "step": global_step,
                "loss": sum(step_losses) / len(step_losses),
                "margin": sum(step_margins) / len(step_margins),
                "lr": scheduler.get_last_lr()[0],
            }
            step_logs.append(log_row)
            print(
                f"epoch={epoch} step={global_step}/{total_steps} "
                f"loss={log_row['loss']:.4f} margin={log_row['margin']:.4f}"
            )

        epoch_dir = out_dir / f"epoch_{epoch}"
        _eval_and_save_checkpoint(
            model=model,
            tokenizer=tokenizer,
            cfg=cfg,
            baseline=baseline,
            manifest=manifest,
            dev_rows=dev_rows,
            step_logs=list(step_logs),
            epoch_dir=epoch_dir,
            run_label=f"{cfg['run_id']}_e{epoch}",
            drive_backup_dir=drive_backup_dir,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drive-backup-dir", type=Path, default=None)
    args = parser.parse_args()
    run_dpo_train_and_eval(
        load(args.config),
        args.dataset,
        args.out,
        drive_backup_dir=args.drive_backup_dir,
    )


if __name__ == "__main__":
    main()
