"""QLoRA SFT training (Assistant-Only Loss, rsLoRA, BF16 NF4, single or 2-stage continuation) for Colab L4."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import time
from typing import Any

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def encode_sft_example(
    row: dict[str, Any], tokenizer: Any, max_seq_length: int, thinking: bool = False
) -> dict[str, Any]:
    messages = row["messages"]
    if len(messages) != 3 or [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"SFT 메시지 형식 불일치: qid={row.get('question_id')}")

    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=False,
        enable_thinking=thinking,
    )
    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]
    if isinstance(full_ids, dict):
        full_ids = full_ids["input_ids"]

    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"프롬프트/전체 토큰 경계 불일치: qid={row.get('question_id')}")
    if len(full_ids) > max_seq_length:
        raise ValueError(
            f"최대 시퀀스 길이({max_seq_length}) 초과: qid={row.get('question_id')}, len={len(full_ids)}"
        )

    labels = [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids) :])
    trainable_tokens = sum(1 for t in labels if t != -100)
    if trainable_tokens <= 0:
        raise ValueError(f"학습 대상 토큰이 0개입니다: qid={row.get('question_id')}")

    return {
        "input_ids": list(full_ids),
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "prompt_len": len(prompt_ids),
        "trainable_tokens": trainable_tokens,
    }


def verify_nf4_quantization(model: Any) -> dict[str, Any]:
    import bitsandbytes as bnb
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    linear4 = [m for m in base.modules() if isinstance(m, bnb.nn.Linear4bit)]
    quant_types = sorted({getattr(m.weight, "quant_type", "unknown") for m in linear4})
    compute_dtypes = sorted({str(getattr(m, "compute_dtype", "unknown")) for m in linear4})
    if not linear4 or quant_types != ["nf4"]:
        raise RuntimeError(f"NF4 양자화 검증 실패: layers={len(linear4)}, quant_types={quant_types}")
    return {
        "linear4bit_layer_count": len(linear4),
        "quant_types": quant_types,
        "compute_dtypes": compute_dtypes,
        "gpu": torch.cuda.get_device_name(0),
        "vram_allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 1),
    }


def inspect_first_encoded_sample(sample: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    input_ids = sample["input_ids"]
    labels = sample["labels"]
    prompt_len = sample["prompt_len"]
    trainable_ids = [t for t in labels if t != -100]
    return {
        "total_tokens": len(input_ids),
        "prompt_masked_tokens": prompt_len,
        "assistant_trainable_tokens": len(trainable_ids),
        "prompt_tail_decoded": tokenizer.decode(input_ids[max(0, prompt_len - 80) : prompt_len]),
        "assistant_head_decoded": tokenizer.decode(trainable_ids[:120]),
        "assistant_tail_decoded": tokenizer.decode(trainable_ids[-80:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsloth NF4 QLoRA SFT (single or 2-stage continue).")
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["single", "continue"], default="single")
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--use-rslora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "continue" and args.init_adapter is None:
        raise ValueError("--mode continue 에는 --init-adapter 경로가 필요합니다.")

    baseline = json.loads(args.baseline_config.read_text(encoding="utf-8-sig"))
    train_rows = read_jsonl(args.train_jsonl)
    max_seq_len = int(baseline["generation"]["sequence_budget"])
    thinking = bool(baseline["generation"]["thinking"])

    from unsloth import FastLanguageModel
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from transformers import Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16을 지원하는 CUDA GPU가 필요합니다.")

    set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    print(
        f"[1/5] 모델 로딩 ({args.mode}): {baseline['model']} (rev={baseline['revision'][:12]})",
        flush=True,
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=max_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        token=os.getenv("HF_TOKEN") or None,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_report = verify_nf4_quantization(model)
    print(f"[1/5] NF4 검증 PASS: {quant_report}", flush=True)

    print(f"[2/5] Train {len(train_rows)}건 Assistant-Only Loss 토큰화 중...", flush=True)
    encoded_rows = [
        encode_sft_example(r, tokenizer, max_seq_len, thinking=thinking) for r in train_rows
    ]
    sample_check = inspect_first_encoded_sample(encoded_rows[0], tokenizer)
    max_tok_seen = max(len(r["input_ids"]) for r in encoded_rows)
    min_train_tok = min(r["trainable_tokens"] for r in encoded_rows)
    print(
        f"[2/5] 전처리 PASS: rows={len(encoded_rows)}, max_tokens={max_tok_seen}/{max_seq_len}, min_trainable={min_train_tok}",
        flush=True,
    )

    if args.mode == "single":
        print(
            f"[3/5] 새 LoRA 부착 (r={args.lora_r}, alpha={args.lora_alpha}, use_rslora={args.use_rslora}, dropout=0.0)...",
            flush=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=DEFAULT_TARGET_MODULES,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
            use_rslora=args.use_rslora,
        )
    else:
        from peft import PeftModel

        if not (args.init_adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Stage 1 어댑터를 찾을 수 없습니다: {args.init_adapter}")
        print(f"[3/5] Stage 1 어댑터 이어학습 로드 (is_trainable=True): {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        if hasattr(FastLanguageModel, "for_training"):
            try:
                FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
            except TypeError:
                FastLanguageModel.for_training(model)
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                model.gradient_checkpointing_enable()
        else:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.gradient_checkpointing_enable()

    model.config.use_cache = False
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    if trainable_params <= 0:
        raise RuntimeError("학습 가능한 LoRA 파라미터가 0개입니다 (is_trainable 설정 확인 필요).")
    print(
        f"[3/5] LoRA PASS: trainable={trainable_params:,} / total={total_params:,} ({trainable_params/total_params:.4%})",
        flush=True,
    )

    out_dir = args.output_dir
    checkpoints_dir = out_dir / "checkpoints"
    final_adapter_dir = out_dir / "adapter_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        out_dir / "pre_train_sample_check.json",
        {"sample_question_id": train_rows[0]["question_id"], **sample_check},
    )

    class _ListDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            r = self.rows[idx]
            return {
                "input_ids": r["input_ids"],
                "attention_mask": r["attention_mask"],
                "labels": r["labels"],
            }

    pad_id = tokenizer.pad_token_id

    def collate_fn(features: list[dict[str, Any]]) -> dict[str, Any]:
        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        attention_mask = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        return {
            "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=pad_id),
            "attention_mask": pad_sequence(attention_mask, batch_first=True, padding_value=0),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        }

    steps_per_epoch = math.ceil(len(encoded_rows) / (args.batch_size * args.grad_accum))
    total_steps_est = steps_per_epoch * args.epochs
    warmup_steps_val = max(1, int(round(total_steps_est * args.warmup_ratio)))
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwargs = (
        {"warmup_ratio": args.warmup_ratio}
        if "warmup_ratio" in ta_params
        else {"warmup_steps": warmup_steps_val}
    )

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        **warmup_kwargs,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        optim="adamw_8bit",
        bf16=True,
        fp16=False,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy="epoch",
        save_total_limit=args.epochs,
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=_ListDataset(encoded_rows),
        data_collator=collate_fn,
    )

    print(
        f"[4/5] SFT 학습 시작 (mode={args.mode}, epochs={args.epochs}, lr={args.learning_rate}, steps~={total_steps_est})...",
        flush=True,
    )
    t0 = time.perf_counter()
    train_result = trainer.train()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    log_history = list(trainer.state.log_history)
    losses = [float(e["loss"]) for e in log_history if "loss" in e]
    if not losses or any(not math.isfinite(x) for x in losses):
        raise RuntimeError(f"손실값 이상 감지: {losses[-5:]}")

    (out_dir / "training_log.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in log_history),
        encoding="utf-8",
    )

    print(f"[5/5] 최종 어댑터 및 토크나이저 저장: {final_adapter_dir}", flush=True)
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    ckpt_map: list[dict[str, Any]] = []
    ckpt_dirs = sorted(
        (d for d in checkpoints_dir.glob("checkpoint-*") if d.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    for idx, cd in enumerate(ckpt_dirs, start=1):
        tokenizer.save_pretrained(str(cd))
        step_num = int(cd.name.split("-")[-1])
        state_file = cd / "trainer_state.json"
        ep_val = float(idx)
        if state_file.is_file():
            st = json.loads(state_file.read_text(encoding="utf-8"))
            ep_val = round(float(st.get("epoch", idx)), 2)
        ckpt_map.append({"epoch_index": idx, "epoch_logged": ep_val, "step": step_num, "path": str(cd)})

    summary = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "baseline_version": baseline["version"],
        "model": baseline["model"],
        "revision": baseline["revision"],
        "train_rows": len(encoded_rows),
        "max_tokens_seen": max_tok_seen,
        "min_trainable_tokens": min_train_tok,
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": 0.0,
            "use_rslora": bool(args.use_rslora),
            "target_modules": DEFAULT_TARGET_MODULES,
            "trainable_params": trainable_params,
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "lr": args.learning_rate,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "optim": "adamw_8bit",
            "seed": args.seed,
        },
        "training_metrics": {
            "elapsed_seconds": elapsed_sec,
            "elapsed_minutes": round(elapsed_sec / 60.0, 2),
            "global_step": int(trainer.state.global_step),
            "train_loss": float(train_result.training_loss),
            "first_loss": losses[0],
            "last_loss": losses[-1],
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            "steps_per_epoch_est": steps_per_epoch,
        },
        "checkpoints": ckpt_map,
        "final_adapter_dir": str(final_adapter_dir),
    }
    write_json(out_dir / "training_summary.json", summary)
    print(
        f"[DONE SFT {args.mode}] elapsed={elapsed_sec/60:.1f}m | peak_vram={summary['training_metrics']['peak_vram_mib']}MiB | loss={losses[0]:.4f}->{losses[-1]:.4f} | ckpts={len(ckpt_map)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
