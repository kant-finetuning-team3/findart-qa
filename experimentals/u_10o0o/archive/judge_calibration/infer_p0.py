"""Colab L4 환경에서 보정용 프롬프트에 대한 기준선 P0 greedy Oracle 추론을 실행한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

TRACK_DIR = Path(__file__).resolve().parent
ROOT = TRACK_DIR.parents[2]
for path in (str(ROOT), str(TRACK_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.baseline import load_baseline  # noqa: E402
from src.evaluation.io import require, rows  # noqa: E402

DEFAULT_PROMPTS = (
    ROOT / "data/experiments/u_10o0o/judge_calibration_v1/oracle-prompts.jsonl"
)
DEFAULT_OUT = ROOT / "data/experiments/u_10o0o/judge_calibration_v1/predictions.jsonl"


def format_prediction_row(
    prompt_row: dict[str, Any],
    *,
    answer: str,
    generated_tokens: int,
    max_new_tokens: int,
    finish_reason: str,
    run_id: str,
) -> dict[str, Any]:
    """단일 Oracle 추론 결과를 scripts/evaluate.py predictions.jsonl 스키마로 변환한다."""
    return {
        "question_id": prompt_row["question_id"],
        "status": "ok",
        "run": run_id,
        "answer": answer,
        "document_ids": list(prompt_row["document_ids"]),
        "context_sha256": prompt_row["context_sha256"],
        "generated_tokens": generated_tokens,
        "max_new_tokens": max_new_tokens,
        "finish_reason": finish_reason,
    }


def load_pending_prompts(
    prompts_path: Path,
    out_path: Path,
    *,
    resume: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Oracle 프롬프트를 읽고 resume=True일 때 이미 완료된 문항 ID는 제외한다."""
    all_prompts = list(rows(prompts_path))
    require(bool(all_prompts), f"No prompt rows found in {prompts_path}")

    completed: set[int] = set()
    if resume and out_path.exists():
        for existing in rows(out_path):
            if existing.get("status") == "ok":
                completed.add(existing["question_id"])

    pending = [row for row in all_prompts if row["question_id"] not in completed]
    return pending, completed


def run_inference(
    *,
    prompts_path: Path,
    out_path: Path,
    run_id: str,
    resume: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Colab L4에서 기준선 P0 greedy 예측을 생성한다 (dry_run=True면 스키마·대상만 점검)."""
    baseline = load_baseline()
    gen = baseline["generation"]
    pending, completed = load_pending_prompts(prompts_path, out_path, resume=resume)

    if not pending:
        return {
            "prompts_total": len(completed),
            "skipped": len(completed),
            "generated": 0,
            "out": str(out_path),
            "dry_run": dry_run,
        }

    if dry_run:
        return {
            "prompts_total": len(completed) + len(pending),
            "skipped": len(completed),
            "generated": 0,
            "pending": len(pending),
            "model": baseline["model"],
            "revision": baseline["revision"],
            "generation": gen,
            "out": str(out_path),
            "dry_run": True,
        }

    import torch
    from transformers import set_seed
    from unsloth import FastLanguageModel

    set_seed(gen["seed_base"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=gen["sequence_budget"],
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )
    FastLanguageModel.for_inference(model)
    model.eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and out_path.exists()) else "w"
    generated_count = 0

    with torch.inference_mode(), out_path.open(mode, encoding="utf-8") as stream:
        for idx, row in enumerate(pending, 1):
            prompt_text = tokenizer.apply_chat_template(
                row["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=gen["thinking"],
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            prompt_len = inputs["input_ids"].shape[1]
            require(
                prompt_len < gen["sequence_budget"],
                f"qid={row['question_id']}: prompt length {prompt_len} reaches sequence_budget",
            )
            max_tokens = min(
                gen["max_new_tokens"],
                gen["sequence_budget"] - prompt_len,
            )
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=gen["do_sample"],
                repetition_penalty=gen["repetition_penalty"],
                pad_token_id=tokenizer.eos_token_id,
            )[0, prompt_len:].tolist()

            answer = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
            finish_reason = (
                "length"
                if len(output_ids) == max_tokens
                and (not output_ids or output_ids[-1] != tokenizer.eos_token_id)
                else "stop"
            )
            pred = format_prediction_row(
                row,
                answer=answer,
                generated_tokens=len(output_ids),
                max_new_tokens=max_tokens,
                finish_reason=finish_reason,
                run_id=run_id,
            )
            stream.write(json.dumps(pred, ensure_ascii=False) + "\n")
            stream.flush()
            generated_count += 1
            print(
                f"[{idx}/{len(pending)}] qid={row['question_id']} tokens={len(output_ids)} finish={finish_reason}",
                flush=True,
            )

    return {
        "prompts_total": len(completed) + generated_count,
        "skipped": len(completed),
        "generated": generated_count,
        "out": str(out_path),
        "dry_run": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--run-id", default="calibration_p0_v1")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    summary = run_inference(
        prompts_path=args.prompts,
        out_path=args.out,
        run_id=args.run_id,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
