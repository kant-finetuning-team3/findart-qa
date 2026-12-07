"""Run P0 + greedy evaluation (Base or PEFT LoRA adapter) strictly matching configs/sft-baseline/v1.json."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import time
from typing import Any, Optional


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def pkg_ver(name: str) -> Optional[str]:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def load_model_and_tokenizer(
    baseline: dict[str, Any], adapter_dir: Optional[Path] = None
) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16을 지원하는 CUDA GPU가 필요합니다.")

    gen_cfg = baseline["generation"]
    torch.manual_seed(int(gen_cfg["seed_base"]))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=int(gen_cfg["sequence_budget"]),
        dtype=torch.bfloat16,
        load_in_4bit=True,
        token=os.getenv("HF_TOKEN") or None,
    )

    if adapter_dir is not None:
        from peft import PeftModel

        if not (adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"LoRA adapter_config.json을 찾을 수 없습니다: {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir))

    FastLanguageModel.for_inference(model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    meta = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 1),
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "versions": {
            pkg: pkg_ver(pkg) for pkg in ("torch", "unsloth", "transformers", "bitsandbytes", "peft")
        },
    }
    return model, tokenizer, meta


def generate_one(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    gen_cfg: dict[str, Any],
) -> dict[str, Any]:
    import torch

    seq_budget = int(gen_cfg["sequence_budget"])
    max_new = int(gen_cfg["max_new_tokens"])
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(gen_cfg["thinking"]),
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_len = int(inputs["input_ids"].shape[-1])
    if input_len > seq_budget - max_new:
        return {
            "answer": "",
            "input_tokens": input_len,
            "generated_tokens": 0,
            "generation_seconds": 0.0,
            "generation_truncated": False,
            "finish_reason": "over_context_budget",
            "generation_error": f"input_tokens({input_len})+max_new({max_new})>{seq_budget}",
        }

    eos_cfg = model.generation_config.eos_token_id
    if isinstance(eos_cfg, int):
        eos_cfg = [eos_cfg]
    eos_ids = sorted(
        set(
            (eos_cfg or [])
            + ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])
        )
    )

    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=bool(gen_cfg["do_sample"]),
            repetition_penalty=float(gen_cfg["repetition_penalty"]),
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = round(time.perf_counter() - t0, 3)
    new_tokens = output_ids[0][input_len:].tolist()
    stopped_eos = bool(new_tokens and new_tokens[-1] in eos_ids)
    at_cap = len(new_tokens) >= max_new and not stopped_eos
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return {
        "answer": answer,
        "input_tokens": input_len,
        "generated_tokens": len(new_tokens),
        "generation_seconds": elapsed,
        "generation_truncated": at_cap,
        "finish_reason": "eos" if stopped_eos else "length" if at_cap else "other_stop",
        "generation_error": None if answer else "empty_decoded_answer",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Base or LoRA adapter using sft_baseline_v1 (P0 + greedy)."
    )
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--rag-docs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    baseline = json.loads(args.baseline_config.read_text(encoding="utf-8-sig"))
    system_prompt = baseline["prompt"]["system_prompt"]
    user_template = baseline["prompt"]["user_template"]
    gen_cfg = baseline["generation"]

    qa_rows = read_jsonl(args.questions)
    if args.limit > 0:
        qa_rows = qa_rows[: args.limit]
    docs = {str(r["document_id"]): str(r["text"]) for r in read_jsonl(args.rag_docs)}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.output_dir / "predictions.jsonl"
    done_qids: set[int] = set()
    if pred_path.is_file():
        done_qids = {int(r["question_id"]) for r in read_jsonl(pred_path)}
        print(f"[RESUME] 이미 완료된 문항 {len(done_qids)}건 건너뜁니다.", flush=True)

    run_label = args.run_name or (
        f"sft_{args.adapter_dir.name}" if args.adapter_dir else "base_p0_greedy"
    )
    run_id = f"{run_label}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    if len(done_qids) >= len(qa_rows):
        print(f"[SKIP {run_label}] 모든 {len(qa_rows)}건이 이미 완료되어 종료합니다.", flush=True)
        return

    model, tokenizer, meta = load_model_and_tokenizer(baseline, args.adapter_dir)
    write_json(
        args.output_dir / "run_settings.json",
        {
            "run": run_id,
            "baseline_version": baseline["version"],
            "model": baseline["model"],
            "revision": baseline["revision"],
            "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
            "prompt": baseline["prompt"],
            "generation": gen_cfg,
            "runtime_meta": meta,
            "question_count": len(qa_rows),
            "question_ids": [int(r["question_id"]) for r in qa_rows],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

    total = len(qa_rows)
    print(
        f"[START {run_label}] total={total} | pending={total - len(done_qids)} | adapter={args.adapter_dir}",
        flush=True,
    )
    t0 = time.perf_counter()

    for idx, row in enumerate(qa_rows, start=1):
        qid = int(row["question_id"])
        if qid in done_qids:
            continue
        doc_ids = list(row["expected_document_ids"])
        if len(doc_ids) != 1 or doc_ids[0] not in docs:
            raise ValueError(f"qid={qid} expected_document_ids 오류: {doc_ids}")
        doc_id = doc_ids[0]
        context_text = docs[doc_id]
        ctx_hash = sha256_text(context_text)
        user_prompt = user_template.format(
            company=row.get("company", ""),
            doc_type=row.get("doc_type", ""),
            context=context_text,
            question=row["question"],
        )

        gen = generate_one(model, tokenizer, system_prompt, user_prompt, gen_cfg)
        record = {
            "run": run_id,
            "question_id": qid,
            "status": "ok" if not gen["generation_error"] else "error",
            "answer": gen["answer"],
            "document_ids": [doc_id],
            "context_sha256": ctx_hash,
            "seed": int(gen_cfg["seed_base"]),
            "input_tokens": gen["input_tokens"],
            "generated_tokens": gen["generated_tokens"],
            "max_new_tokens": int(gen_cfg["max_new_tokens"]),
            "finish_reason": gen["finish_reason"],
            "generation_truncated": gen["generation_truncated"],
            "generation_seconds": gen["generation_seconds"],
            "generation_error": gen["generation_error"],
        }
        append_jsonl(pred_path, record)

        if idx == 1 or idx % 15 == 0 or idx == total:
            print(
                f"  {run_label} [{idx}/{total}] qid={qid} | in={record['input_tokens']} / out={record['generated_tokens']} tok | {record['generation_seconds']:.2f}s | {record['finish_reason']}",
                flush=True,
            )

    print(f"[DONE {run_label}] -> {pred_path} ({(time.perf_counter() - t0)/60:.1f}분 소요)", flush=True)


if __name__ == "__main__":
    main()
