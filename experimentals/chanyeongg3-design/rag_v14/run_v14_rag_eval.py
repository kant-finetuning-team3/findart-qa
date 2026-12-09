"""STEP 5 RAG 평가 실행기: 고정 입력(inputs.jsonl) 위 Base(p0lock) vs v14_a1(b512g) 추론."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.postthink import (  # noqa: E402
    MODE_P0_LOCK,
    MODE_POSTTHINK_B512G,
    generate_postthink_answer,
    load_postthink_config,
)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_v14_model_and_tokenizer(cfg: dict[str, Any], max_seq_length: int = 12288):
    """팀 합의 Base(4bit) + v14_a1_postthink_dual(aicampusLLM/team03) 어댑터를 복원한다."""
    import torch
    from peft import PeftModel
    from unsloth import FastLanguageModel

    adapter_cfg = cfg["adapter"]
    max_seq = max(max_seq_length, int(cfg["training"].get("max_seq_length", 9216)))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"],
        revision=cfg["revision"],
        max_seq_length=max_seq,
        dtype=torch.bfloat16,
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(
        model,
        adapter_cfg["hf_repo_id"],
        revision=adapter_cfg.get("hf_revision"),
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def run_arm(
    inputs_path: Path,
    out_path: Path,
    *,
    arm_name: str,
    use_adapter: bool,
    mode: str,
    cfg: dict[str, Any],
    model: Any = None,
    tokenizer: Any = None,
    dry_run: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """동일 고정 입력에 대해 지정한 모델(Base/SFT)·모드(p0lock/b512g)로 predictions.jsonl을 생성한다."""
    rows = [
        json.loads(line)
        for line in Path(inputs_path).open("r", encoding="utf-8")
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    latencies: list[float] = []
    tokens_list: list[int] = []
    trunc_cnt = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows, start=1):
            qid = int(row["question_id"])
            contexts = row["contexts"]
            joined_ctx = "\n\n".join(str(c["text"]) for c in contexts)
            ctx_sha = _text_hash(joined_ctx)
            if row.get("context_sha256"):
                assert row["context_sha256"] == ctx_sha, f"{qid}: context_sha256 불일치"

            if dry_run:
                ans = f"[DRY-RUN] {arm_name} qid={qid} ({mode}) 테스트 응답"
                gen_res = {
                    "mode": mode,
                    "answer": ans,
                    "think": "",
                    "generated_tokens": 12,
                    "finish_reason": "stop",
                    "think_tag_leak": False,
                }
                elapsed = 0.001
            else:
                import torch

                torch.manual_seed(42 + qid)
                random.seed(42 + qid)
                dev = next(model.parameters()).device
                ctx_mgr = (
                    model.disable_adapter()
                    if (not use_adapter and hasattr(model, "disable_adapter"))
                    else nullcontext()
                )
                t0 = time.perf_counter()
                with ctx_mgr:
                    gen_res = generate_postthink_answer(
                        model,
                        tokenizer,
                        row["messages"],
                        mode=mode,
                        config=cfg,
                        device=dev,
                    )
                elapsed = round(time.perf_counter() - t0, 4)

            if gen_res["finish_reason"] == "length":
                trunc_cnt += 1
            latencies.append(elapsed)
            tokens_list.append(int(gen_res["generated_tokens"]))

            pred = {
                "question_id": qid,
                "question": row["question"],
                "run": arm_name,
                "status": "ok",
                "answer": gen_res["answer"],
                "answer_sha256": _text_hash(gen_res["answer"]),
                "contexts": contexts,
                "context_sha256": ctx_sha,
                "retrieved_document_ids": row.get("retrieved_document_ids", []),
                "finish_reason": gen_res["finish_reason"],
                "generated_tokens": int(gen_res["generated_tokens"]),
                "max_new_tokens": int(
                    cfg["inference"]["modes"][mode].get(
                        "max_new_tokens",
                        cfg["inference"]["modes"][mode].get("max_answer_tokens", 1024),
                    )
                ),
                "mode": mode,
                "use_adapter": use_adapter,
                "think_tag_leak": bool(gen_res.get("think_tag_leak", False)),
                "think": gen_res.get("think", ""),
                "latency_s": elapsed,
            }
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")
            fh.flush()
            if idx % 20 == 0 or idx == len(rows):
                print(
                    f"[{arm_name}] {idx}/{len(rows)} ({elapsed:.2f}s, tok={gen_res['generated_tokens']})"
                )

    return {
        "arm": arm_name,
        "count": len(rows),
        "avg_tokens": round(sum(tokens_list) / max(1, len(tokens_list)), 1),
        "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 2),
        "truncated": trunc_cnt,
        "out_path": str(out_path),
    }


def main() -> None:
    """STEP 5 Base(p0lock) vs v14(p0lock) vs v14(b512g) 평가 CLI 진입점."""
    parser = argparse.ArgumentParser(description="Base vs v14(p0lock) vs v14(b512g) RAG 비교 실행")
    parser.add_argument("--inputs", type=Path, required=True, help="build-inputs가 만든 *.inputs.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="predictions 출력 디렉터리")
    parser.add_argument(
        "--arm",
        choices=("both", "all3", "v14", "v14_p0lock", "base"),
        default="both",
    )
    parser.add_argument("--tag", type=str, default="top3")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_postthink_config()
    model = None
    tokenizer = None
    if not args.dry_run:
        model, tokenizer = load_v14_model_and_tokenizer(cfg)

    summaries: list[dict[str, Any]] = []
    if args.arm in ("both", "all3", "base"):
        summaries.append(
            run_arm(
                args.inputs,
                args.out_dir / f"predictions_base_{args.tag}_p0lock.jsonl",
                arm_name=f"base_{args.tag}_p0lock",
                use_adapter=False,
                mode=MODE_P0_LOCK,
                cfg=cfg,
                model=model,
                tokenizer=tokenizer,
                dry_run=args.dry_run,
                limit=args.limit,
            )
        )
    if args.arm in ("all3", "v14_p0lock"):
        summaries.append(
            run_arm(
                args.inputs,
                args.out_dir / f"predictions_v14_{args.tag}_p0lock.jsonl",
                arm_name=f"v14_{args.tag}_p0lock",
                use_adapter=True,
                mode=MODE_P0_LOCK,
                cfg=cfg,
                model=model,
                tokenizer=tokenizer,
                dry_run=args.dry_run,
                limit=args.limit,
            )
        )
    if args.arm in ("both", "all3", "v14"):
        summaries.append(
            run_arm(
                args.inputs,
                args.out_dir / f"predictions_v14_{args.tag}_b512g.jsonl",
                arm_name=f"v14_{args.tag}_b512g",
                use_adapter=True,
                mode=MODE_POSTTHINK_B512G,
                cfg=cfg,
                model=model,
                tokenizer=tokenizer,
                dry_run=args.dry_run,
                limit=args.limit,
            )
        )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
