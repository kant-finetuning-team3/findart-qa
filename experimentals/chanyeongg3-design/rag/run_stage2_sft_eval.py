"""Stage 2 Colab L4 평가 러너: 고정 SFT 어댑터(Exp 2) + Stage 1 고정 검색 문맥 일괄 생성."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_PARENT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(PACKAGE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.config import (  # noqa: E402
    SFT_ADAPTER_REPO,
    SFT_ADAPTER_SHA,
    SFT_BASE_MODEL,
    SFT_BASE_REVISION,
    load_p0_prompt_spec,
)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_exp2_sft_model(
    *,
    base_model: str = SFT_BASE_MODEL,
    revision: str = SFT_BASE_REVISION,
    adapter_repo: str = SFT_ADAPTER_REPO,
    max_seq_length: int = 8192,
) -> tuple[Any, Any]:
    """김경민(kokoball-eval) 최종 SFT 어댑터(Exp 2)를 P0 계약에 맞춰 복원한다."""
    import torch
    from peft import PeftModel
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        revision=revision,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(model, adapter_repo)
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def build_p0_messages(
    row: dict[str, Any], p0_spec: dict[str, Any]
) -> list[dict[str, str]]:
    """Stage 1에서 저장된 검색 문맥을 공식 P0 프롬프트 메시지로 조립한다."""
    prompt_cfg = p0_spec["prompt"]
    sys_prompt = prompt_cfg["system_prompt"]
    user_tmpl = prompt_cfg["user_template"]

    contexts = row.get("contexts") or []
    joined_ctx = "\n\n".join(str(c["text"]) for c in contexts)
    company = str(row.get("retrieved_company") or "공시")
    doc_type = str(row.get("retrieved_doc_type") or "문서")

    rag_run_id = str(row.get("run_id") or "")
    prompt_q = (
        str(row["rewritten_queries"][0])
        if (rag_run_id.startswith(("MT2", "MT3")) and row.get("rewritten_queries"))
        else row["question"]
    )
    user_content = user_tmpl.format(
        company=company,
        doc_type=doc_type,
        context=joined_ctx,
        question=prompt_q,
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def generate_single_answer(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 1024,
    max_seq_length: int = 8192,
    seed: int = 42,
) -> dict[str, Any]:
    """P0 고정 생성 계약(greedy, enable_thinking=False)으로 단일 답변을 생성한다."""
    import torch

    torch.manual_seed(seed)
    random.seed(seed)

    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    dev = next(model.parameters()).device
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_seq_length - max_new_tokens,
    ).to(dev)
    input_len = int(inputs["input_ids"].shape[1])

    t0 = time.perf_counter()
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - t0
    gen_ids = out_ids[0, input_len:]
    gen_tokens = int(gen_ids.shape[0])
    finish_reason = "length" if gen_tokens >= max_new_tokens else "stop"
    answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "answer": answer,
        "generated_tokens": gen_tokens,
        "finish_reason": finish_reason,
        "latency_s": round(elapsed, 4),
    }


def evaluate_retrieved_file(
    retrieved_path: Path,
    out_path: Path,
    *,
    model: Any = None,
    tokenizer: Any = None,
    run_prefix: str = "exp2_kokoball",
    dry_run: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Stage 1 검색 결과 jsonl을 읽어 공식 evaluate.py prepare 호환 predictions.jsonl을 생성한다."""
    p0_spec = load_p0_prompt_spec()
    gen_cfg = p0_spec["generation"]
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 1024))
    max_seq_length = int(gen_cfg.get("sequence_budget", 8192))
    seed_base = int(gen_cfg.get("seed_base", 42))

    rows: list[dict[str, Any]] = []
    with Path(retrieved_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if limit is not None:
        rows = rows[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gen_latencies: list[float] = []
    total_latencies: list[float] = []
    length_limit_cnt = 0
    out_rows: list[dict[str, Any]] = []

    for row in rows:
        qid = int(row["question_id"])
        rag_run_id = str(row.get("run_id") or retrieved_path.stem.replace("retrieved_", ""))
        run_name = f"{run_prefix}_{rag_run_id}"
        contexts = row.get("contexts") or []
        joined_ctx = "\n\n".join(str(c["text"]) for c in contexts)
        ctx_sha = _text_hash(joined_ctx)
        ret_lat = float(row.get("latency_s", 0.0))

        if dry_run:
            ans = f"[DRY-RUN] qid={qid} ({rag_run_id}) 문맥 {len(contexts)}건 기반 테스트 응답입니다."
            gen_res = {
                "answer": ans,
                "generated_tokens": max(1, len(ans.split())),
                "finish_reason": "stop",
                "latency_s": 0.001,
            }
        else:
            if model is None or tokenizer is None:
                raise RuntimeError("실제 추론에는 로드된 model과 tokenizer가 필요합니다")
            messages = build_p0_messages(row, p0_spec)
            gen_res = generate_single_answer(
                model,
                tokenizer,
                messages,
                max_new_tokens=max_new_tokens,
                max_seq_length=max_seq_length,
                seed=seed_base + qid,
            )

        if gen_res["finish_reason"] == "length":
            length_limit_cnt += 1
        gen_lat = float(gen_res["latency_s"])
        tot_lat = round(ret_lat + gen_lat, 4)
        gen_latencies.append(gen_lat)
        total_latencies.append(tot_lat)

        pred_row = {
            "question_id": qid,
            "question": row["question"],
            "run": run_name,
            "status": "ok",
            "answer": gen_res["answer"],
            "answer_sha256": _text_hash(gen_res["answer"]),
            "contexts": contexts,
            "context_sha256": ctx_sha,
            "retrieved_document_ids": row.get("retrieved_document_ids", []),
            "finish_reason": gen_res["finish_reason"],
            "generated_tokens": gen_res["generated_tokens"],
            "max_new_tokens": max_new_tokens,
            "retrieval_latency_s": round(ret_lat, 4),
            "generation_latency_s": gen_lat,
            "total_latency_s": tot_lat,
            "clarification_triggered": bool(row.get("clarification_triggered", False)),
            "resolved_company_turn2": str(row.get("resolved_company_turn2", "")),
            "evidence_status": str(row.get("evidence_status", "sufficient")),
            "model_info": {
                "base_model": SFT_BASE_MODEL,
                "base_revision": SFT_BASE_REVISION,
                "adapter_repo": SFT_ADAPTER_REPO,
                "adapter_sha": SFT_ADAPTER_SHA,
                "prompt_id": "P0",
            },
        }
        out_rows.append(pred_row)

    with out_path.open("w", encoding="utf-8") as handle:
        for pred_row in out_rows:
            handle.write(json.dumps(pred_row, ensure_ascii=False) + "\n")

    sorted_tot = sorted(total_latencies)
    p95_idx = min(len(sorted_tot) - 1, int(0.95 * (len(sorted_tot) - 1))) if sorted_tot else 0
    return {
        "retrieved_path": str(retrieved_path),
        "predictions_path": str(out_path),
        "num_questions": len(out_rows),
        "dry_run": dry_run,
        "length_limit_count": length_limit_cnt,
        "avg_generation_latency_s": round(sum(gen_latencies) / max(1, len(gen_latencies)), 3),
        "avg_total_latency_s": round(sum(total_latencies) / max(1, len(total_latencies)), 3),
        "p95_total_latency_s": round(sorted_tot[p95_idx], 3) if sorted_tot else 0.0,
    }


def main() -> None:
    """Stage 2 Colab L4 SFT 평가 CLI 진입점."""
    parser = argparse.ArgumentParser(
        description="고정 SFT 모델(Exp 2) + Stage 1 고정 검색 문맥 일괄 평가기"
    )
    parser.add_argument(
        "--input-retrieved",
        type=Path,
        nargs="+",
        required=True,
        help="Stage 1에서 생성된 retrieved_*.jsonl 경로 목록",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="predictions_*.jsonl 저장 디렉터리",
    )
    parser.add_argument(
        "--run-prefix",
        type=str,
        default="exp2_kokoball",
        help="predictions.jsonl run 필드 접두사",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="앞에서부터 일부 문항만 실행 (테스트/드라이런용)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="GPU/모델 로딩 없이 출력 스키마 및 해시 검증용 더미 답변 생성",
    )
    args = parser.parse_args()

    model = None
    tokenizer = None
    if not args.dry_run:
        print(f"[Stage 2] 모델 복원 중: {SFT_BASE_MODEL} + {SFT_ADAPTER_REPO}")
        model, tokenizer = load_exp2_sft_model()
        print("[Stage 2] 모델 복원 완료")

    summaries = []
    for ret_path in args.input_retrieved:
        stem = ret_path.stem.replace("retrieved_", "")
        out_path = args.out_dir / f"predictions_{stem}.jsonl"
        summary = evaluate_retrieved_file(
            ret_path,
            out_path,
            model=model,
            tokenizer=tokenizer,
            run_prefix=args.run_prefix,
            dry_run=args.dry_run,
            limit=args.limit,
        )
        summaries.append(summary)
        print(f"[Stage 2] 완료: {summary}")

    summary_file = args.out_dir / "stage2_generation_summary.json"
    summary_file.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
