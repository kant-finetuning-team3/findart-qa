"""docs/architecture 규약을 따르는 단일 진입 QLoRA 학습 및 greedy Dev 평가 실행기."""

import argparse
import json
import math
from pathlib import Path
import random
import sys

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


def run_train_and_eval(cfg, dataset_dir, out_dir):
    """L4에서 코사인 학습률 스케줄로 QLoRA 어댑터를 학습하고 greedy Dev 예측을 생성한다."""
    import torch
    from transformers import get_cosine_schedule_with_warmup, set_seed
    from unsloth import FastLanguageModel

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

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=cfg["data"]["max_seq_length"],
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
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
    steps_per_epoch = math.ceil(len(train_rows) / accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * tr["warmup_ratio"])

    FastLanguageModel.for_training(model)
    model.train()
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
    rng = random.Random(seed)
    step_logs = []
    global_step = 0
    for epoch in range(1, epochs + 1):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for start in range(0, len(order), accum):
            batch_idx = order[start : start + accum]
            optimizer.zero_grad(set_to_none=True)
            losses = []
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
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            step_logs.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": sum(losses) / len(losses),
                    "lr": scheduler.get_last_lr()[0],
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    FastLanguageModel.for_inference(model)
    model.eval()
    preds_path = out_dir / "predictions.jsonl"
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
                "run": cfg["run_id"],
                "answer": answer,
                "document_ids": [r["document_id"]],
                "context_sha256": r["context_sha256"],
                "generated_tokens": len(out_ids),
                "max_new_tokens": gen["max_new_tokens"],
                "finish_reason": finish,
            }
            stream.write(json.dumps(pred, ensure_ascii=False) + "\n")

    run_manifest = {
        "run_id": cfg["run_id"],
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
    save_new(out_dir / "run_manifest.json", run_manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_train_and_eval(load(args.config), args.dataset, args.out)


if __name__ == "__main__":
    main()
