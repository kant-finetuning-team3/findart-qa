"""v14 다중 후보 기업 판별 RAG + Post-Think RunPod 단일/멀티 GPU 실행기."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
from experimentals.u_10o0o.sft.pipeline.build_v11_final import encode_post_think_example
from experimentals.u_10o0o.sft.pipeline.build_v13_final import has_ungrounded_company_prefix
from experimentals.u_10o0o.sft.pipeline.build_v14_rag_postthink import V14_DEFAULT_OUT_DIR, V14_DEFAULT_SUITE
from experimentals.u_10o0o.sft.pipeline.merge_eval import merge_lora_adapters_on_disk
from experimentals.u_10o0o.sft.pipeline.run_v9_breakthrough import (
    _resolve_think_end_token_id,
    parse_thinking_response,
)
from experimentals.u_10o0o.sft.pipeline.run_v11_final_overnight import (
    _attach_saved_lora_adapter,
    _load_base_4bit_model,
    _score_single_fact_proxy,
)
from experimentals.u_10o0o.sft.pipeline.run_v13_runpod import (
    detect_repetition_loop,
    summarize_predictions_telemetry,
)
from src.baseline import load_baseline
from src.evaluation import load, require, rows, save_new, text_hash
from experimentals.u_10o0o.sft.pipeline.train_eval import (
    aggregate_token_mean_metrics,
    compute_completion_ce_and_kl_sums,
    extract_completion_span,
    forward_completion_logits,
    probe_logits_strategy,
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """UTF-8 JSONL 파일을 임시 파일 경유로 원자적으로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _save_overwrite(path: Path, payload: Any) -> None:
    """기존 JSON 파일이 존재하면 안전하게 교체해 기록한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    save_new(path, payload)


def _dynamic_infer_batch_size(max_prompt_tokens: int) -> int:
    """프롬프트 최대 길이와 현재 GPU VRAM 용량에 맞춰 안전한 고속 추론 배치 크기를 반환한다."""
    cap = 14
    try:
        import torch

        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_gb < 60:
                cap = 6
    except Exception:
        pass
    if max_prompt_tokens <= 2600:
        return min(14, cap)
    if max_prompt_tokens <= 4800:
        return min(10, cap)
    if max_prompt_tokens <= 7200:
        return min(6, cap)
    return min(3, cap)


def rollout_think_shard(
    *,
    dataset_root: Path,
    out_root: Path,
    shard_idx: int,
    num_shards: int,
    max_seq_length: int = 9216,
    seed_base: int = 42,
) -> Path:
    """학습 풀의 지정된 샤드에 대해 길이 정렬 좌측 패딩 배치 추론으로 Stage-1 <think>를 고속 추출한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    baseline = load_baseline()
    pool = list(rows(dataset_root / "train_pool_dual.jsonl"))
    shard_rows = [
        rec for idx, rec in enumerate(pool) if idx % max(1, num_shards) == shard_idx
    ]
    rollout_dir = out_root / "rollouts"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    final_path = rollout_dir / f"think_shard_{shard_idx}_of_{num_shards}.jsonl"
    partial_path = rollout_dir / f"think_shard_{shard_idx}_of_{num_shards}.partial.jsonl"

    if final_path.is_file():
        done = list(rows(final_path))
        if len(done) == len(shard_rows):
            print(
                f"[SKIP] 샤드 {shard_idx}/{num_shards}: Stage-1 <think> {len(done)}건 완료본 재사용",
                flush=True,
            )
            return final_path

    done_map: dict[int, dict[str, Any]] = {}
    if partial_path.is_file():
        for r in rows(partial_path):
            done_map[int(r["question_id"])] = r
        print(
            f"[RESUME] 샤드 {shard_idx}/{num_shards}: 기존 {len(done_map)}/{len(shard_rows)}건 복원",
            flush=True,
        )

    model, tokenizer = _load_base_4bit_model(baseline, max_seq_length)
    FastLanguageModel.for_inference(model)
    model.eval()
    eos_id = int(tokenizer.eos_token_id)
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_id

    think_end_id = _resolve_think_end_token_id(tokenizer)
    stage1_eos = (
        [eos_id, think_end_id]
        if (think_end_id is not None and think_end_id != eos_id)
        else [eos_id]
    )

    todo_items: list[tuple[int, dict[str, Any], str]] = []
    for rec in shard_rows:
        qid = int(rec["question_id"])
        if qid in done_map:
            continue
        ptxt = tokenizer.apply_chat_template(
            rec["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        todo_items.append((len(ptxt), rec, ptxt))
    # 패딩 낭비를 최소화하기 위해 동일 think_budget 및 프롬프트 길이 순으로 묶는다.
    todo_items.sort(key=lambda x: (int(x[1].get("think_budget", 448)), x[0]))

    with torch.inference_mode(), partial_path.open("a", encoding="utf-8") as stream:
        cursor = 0
        while cursor < len(todo_items):
            approx_toks = max(1, todo_items[cursor][0] // 2)
            bsz = _dynamic_infer_batch_size(approx_toks)
            cur_budget = int(todo_items[cursor][1].get("think_budget", 448))
            batch_slice = []
            while (
                cursor + len(batch_slice) < len(todo_items)
                and len(batch_slice) < bsz
                and int(todo_items[cursor + len(batch_slice)][1].get("think_budget", 448))
                == cur_budget
            ):
                batch_slice.append(todo_items[cursor + len(batch_slice)])
            cursor += len(batch_slice)

            prompts = [x[2] for x in batch_slice]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
            padded_in_len = int(enc["input_ids"].shape[1])
            set_seed(seed_base + int(batch_slice[0][1]["question_id"]))
            t0 = time.perf_counter()
            seqs = model.generate(
                **enc,
                max_new_tokens=cur_budget,
                do_sample=False,
                pad_token_id=int(tokenizer.pad_token_id),
                eos_token_id=stage1_eos,
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            per_sec = elapsed / max(len(batch_slice), 1)

            for b_i, (_, rec, _) in enumerate(batch_slice):
                qid = int(rec["question_id"])
                raw_gen = seqs[b_i, padded_in_len:].tolist()
                # 첫 종료 토큰(</think> 또는 <|im_end|>) 이후의 우측 패딩 토큰을 잘라낸다.
                s1_ids: list[int] = []
                ended_close = False
                for tid in raw_gen:
                    s1_ids.append(tid)
                    if think_end_id is not None and tid == think_end_id:
                        ended_close = True
                        break
                    if tid == eos_id:
                        break
                raw_dec = tokenizer.decode(s1_ids, skip_special_tokens=True)
                if not ended_close and "</think>" not in raw_dec:
                    raw_dec = raw_dec + "\n</think>\n\n"
                think_clean, _, _ = parse_thinking_response(raw_dec)

                out_rec = {
                    "question_id": qid,
                    "mode": rec.get("mode", "oracle"),
                    "think_text": think_clean,
                    "think_tokens": len(s1_ids),
                    "natural_close": bool(ended_close),
                    "elapsed_sec": round(per_sec, 3),
                }
                done_map[qid] = out_rec
                stream.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"[Rollout 샤드 {shard_idx}] {len(done_map)}/{len(shard_rows)} "
                f"(batch={len(batch_slice)}, {elapsed:.1f}s -> {per_sec:.2f}s/건)",
                flush=True,
            )

    tokenizer.padding_side = orig_pad_side
    tokenizer.pad_token_id = orig_pad_id
    ordered = [done_map[int(r["question_id"])] for r in shard_rows]
    _write_jsonl(final_path, ordered)
    del model, tokenizer
    gc.collect()
    return final_path


def merge_think_rollouts(
    *, dataset_root: Path, out_root: Path, num_shards: int
) -> Path:
    """샤드별 Stage-1 <think> 결과 파일을 단일 매핑 JSONL로 병합·검증한다."""
    pool = list(rows(dataset_root / "train_pool_dual.jsonl"))
    rollout_dir = out_root / "rollouts"
    merged_map: dict[int, dict[str, Any]] = {}
    for sh in range(max(1, num_shards)):
        sh_path = rollout_dir / f"think_shard_{sh}_of_{num_shards}.jsonl"
        require(sh_path.is_file(), f"롤아웃 샤드 파일 누락: {sh_path}")
        for r in rows(sh_path):
            merged_map[int(r["question_id"])] = r

    expected_qids = {int(r["question_id"]) for r in pool}
    missing = sorted(expected_qids - set(merged_map))
    require(not missing, f"Stage-1 <think> 누락 문항 발생: {missing[:10]}")

    ordered = [merged_map[int(r["question_id"])] for r in pool]
    merged_path = rollout_dir / "train_stage1_thinks.jsonl"
    _write_jsonl(merged_path, ordered)
    print(f"[Rollout 병합 완료] 총 {len(ordered)}건 -> {merged_path}", flush=True)
    return merged_path


def ensure_base_eval_thinks(
    *,
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    cache_dir: Path,
    think_budget: int,
    baseline: dict[str, Any],
    seed_base: int = 42,
    seed_pred_paths: list[Path] | None = None,
) -> dict[int, dict[str, Any]]:
    """베이스 모델로 평가 문항의 Stage-1 <think>를 배치 추출·캐싱하여 Post-Think Stage-2가 즉시 재사용하게 한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    cache_dir.mkdir(parents=True, exist_ok=True)
    final_path = cache_dir / "stage1_thinks.jsonl"
    partial_path = cache_dir / "stage1_thinks.partial.jsonl"

    if final_path.is_file():
        done = list(rows(final_path))
        if len(done) == len(eval_rows):
            print(f"[SKIP] 평가 Stage-1 <think> 캐시 {len(done)}건 재사용: {final_path}", flush=True)
            return {int(r["question_id"]): r for r in done}

    done_map: dict[int, dict[str, Any]] = {}
    if partial_path.is_file():
        for r in rows(partial_path):
            if "think_text" in r:
                done_map[int(r["question_id"])] = r
    for sp in seed_pred_paths or []:
        if sp.is_file():
            for r in rows(sp):
                qid = int(r["question_id"])
                if qid not in done_map and str(r.get("think_text") or "").strip():
                    done_map[qid] = {
                        "question_id": qid,
                        "think_text": str(r["think_text"]),
                        "think_tokens": int(r.get("think_tokens", 0)),
                        "budget_forced": bool(r.get("budget_forced", False)),
                    }
    if done_map:
        print(f"[RESUME] 평가 Stage-1 <think> 기존 {len(done_map)}/{len(eval_rows)}건 복원", flush=True)

    FastLanguageModel.for_inference(model)
    model.eval()
    eos_id = int(tokenizer.eos_token_id)
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_id
    pad_id = int(tokenizer.pad_token_id)
    think_end_id = _resolve_think_end_token_id(tokenizer)
    rep_pen = float(baseline["generation"].get("repetition_penalty", 1.0))
    stage1_eos = (
        [eos_id, think_end_id]
        if (think_end_id is not None and think_end_id != eos_id)
        else [eos_id]
    )

    todo_items: list[tuple[int, dict[str, Any], str]] = []
    for r in eval_rows:
        qid = int(r["question_id"])
        if qid in done_map:
            continue
        ptxt = tokenizer.apply_chat_template(
            r["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        todo_items.append((len(ptxt), r, ptxt))
    todo_items.sort(key=lambda x: x[0])

    with torch.inference_mode(), partial_path.open("a", encoding="utf-8") as stream:
        cursor = 0
        while cursor < len(todo_items):
            approx_toks = max(1, todo_items[cursor][0] // 2)
            bsz = _dynamic_infer_batch_size(approx_toks)
            batch_slice = todo_items[cursor : cursor + bsz]
            cursor += len(batch_slice)

            prompts = [x[2] for x in batch_slice]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
            padded_in_len = int(enc["input_ids"].shape[1])
            set_seed(seed_base + int(batch_slice[0][1]["question_id"]))
            t0 = time.perf_counter()
            seqs = model.generate(
                **enc,
                max_new_tokens=think_budget,
                do_sample=False,
                repetition_penalty=rep_pen,
                pad_token_id=pad_id,
                eos_token_id=stage1_eos,
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            per_sec = elapsed / max(len(batch_slice), 1)

            for b_i, (_, r, _) in enumerate(batch_slice):
                qid = int(r["question_id"])
                raw_gen = seqs[b_i, padded_in_len:].tolist()
                s1_ids: list[int] = []
                ended_close = False
                for tid in raw_gen:
                    s1_ids.append(tid)
                    if think_end_id is not None and tid == think_end_id:
                        ended_close = True
                        break
                    if tid == eos_id:
                        break
                raw_dec = tokenizer.decode(s1_ids, skip_special_tokens=True)
                if not ended_close and "</think>" not in raw_dec:
                    raw_dec = raw_dec + "\n</think>\n\n"
                think_clean, _, _ = parse_thinking_response(raw_dec)
                rec_out = {
                    "question_id": qid,
                    "think_text": think_clean,
                    "think_tokens": len(s1_ids),
                    "budget_forced": not ended_close,
                    "elapsed_sec": round(per_sec, 3),
                }
                done_map[qid] = rec_out
                stream.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"[EvalThink {cache_dir.name}] {len(done_map)}/{len(eval_rows)} "
                f"(batch={len(batch_slice)}, {elapsed:.1f}s -> {per_sec:.2f}s/건)",
                flush=True,
            )

    tokenizer.padding_side = orig_pad_side
    tokenizer.pad_token_id = orig_pad_id
    ordered = [done_map[int(r["question_id"])] for r in eval_rows]
    _write_jsonl(final_path, ordered)
    return done_map


def generate_v14_predictions(
    *,
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    run_id: str,
    thinking: bool,
    think_budget: int,
    answer_budget: int,
    nothink_max_new_tokens: int,
    baseline: dict[str, Any],
    out_dir: Path,
    seed_base: int = 42,
    precomputed_think_map: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """길이 정렬 좌측 패딩 배치 추론(또는 사전 추출된 Base <think> 주입 Stage-2)으로 평가 예측을 고속 생성한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "predictions.jsonl"
    partial_path = out_dir / "predictions.partial.jsonl"

    if final_path.is_file():
        existing = list(rows(final_path))
        if len(existing) == len(eval_rows):
            print(f"[SKIP] {run_id}: {len(existing)}문항 추론 완료본 재사용", flush=True)
            return existing

    done_by_qid: dict[int, dict[str, Any]] = {}
    if partial_path.is_file():
        for r in rows(partial_path):
            done_by_qid[int(r["question_id"])] = r
        print(
            f"[RESUME] {run_id}: 기존 {len(done_by_qid)}/{len(eval_rows)}건 복원",
            flush=True,
        )

    FastLanguageModel.for_inference(model)
    model.eval()
    eos_id = int(tokenizer.eos_token_id)
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_id
    pad_id = int(tokenizer.pad_token_id)

    think_end_id = _resolve_think_end_token_id(tokenizer)
    rep_pen = float(baseline["generation"].get("repetition_penalty", 1.0))

    with torch.inference_mode():
        warm = tokenizer("워밍업", return_tensors="pt").to("cuda")
        _ = model.generate(**warm, max_new_tokens=2, do_sample=False, pad_token_id=pad_id)
        torch.cuda.synchronize()

    todo_items: list[tuple[int, dict[str, Any], str]] = []
    for r in eval_rows:
        qid = int(r["question_id"])
        if qid in done_by_qid:
            continue
        ptxt = tokenizer.apply_chat_template(
            r["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        todo_items.append((len(ptxt), r, ptxt))
    todo_items.sort(key=lambda x: x[0])

    open_tok_ids = list(tokenizer("<think>\n", add_special_tokens=False)["input_ids"])
    close_tok_ids = list(tokenizer("\n</think>\n\n", add_special_tokens=False)["input_ids"])
    after_close_ids = list(tokenizer("\n\n", add_special_tokens=False)["input_ids"])

    with torch.inference_mode(), partial_path.open("a", encoding="utf-8") as stream:
        cursor = 0
        while cursor < len(todo_items):
            approx_toks = max(1, todo_items[cursor][0] // 2)
            bsz = _dynamic_infer_batch_size(approx_toks)
            batch_slice = todo_items[cursor : cursor + bsz]
            cursor += len(batch_slice)

            prompts = [x[2] for x in batch_slice]
            set_seed(seed_base + int(batch_slice[0][1]["question_id"]))
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            if not thinking:
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
                prompt_padded_len = int(enc["input_ids"].shape[1])
                seqs = model.generate(
                    **enc,
                    max_new_tokens=nothink_max_new_tokens,
                    do_sample=False,
                    repetition_penalty=rep_pen,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                per_sec = elapsed / max(len(batch_slice), 1)

                for b_i, (_, r, _) in enumerate(batch_slice):
                    qid = int(r["question_id"])
                    raw_gen = seqs[b_i, prompt_padded_len:].tolist()
                    out_ids: list[int] = []
                    for tid in raw_gen:
                        out_ids.append(tid)
                        if tid == eos_id:
                            break
                    answer = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                    finish = (
                        "length"
                        if len(out_ids) >= nothink_max_new_tokens
                        and (not out_ids or out_ids[-1] != eos_id)
                        else "stop"
                    )
                    pred: dict[str, Any] = {
                        "question_id": qid,
                        "question": r["question"],
                        "status": "ok",
                        "run": run_id,
                        "answer": answer,
                        "answer_sha256": text_hash(answer),
                        "context_sha256": r["context_sha256"],
                        "generated_tokens": len(out_ids),
                        "think_tokens": 0,
                        "answer_tokens": len(out_ids),
                        "max_new_tokens": nothink_max_new_tokens,
                        "finish_reason": finish,
                        "elapsed_sec": round(per_sec, 4),
                        "budget_forced": False,
                    }
                    if r.get("mode") == "rag":
                        pred["contexts"] = r["contexts"]
                        pred["document_ids"] = [c["document_id"] for c in r["contexts"]]
                    else:
                        pred["document_ids"] = r["document_ids"]
                    done_by_qid[qid] = pred
                    stream.write(json.dumps(pred, ensure_ascii=False) + "\n")
                stream.flush()
            elif precomputed_think_map is not None:
                # encode_post_think_example 학습 입력과 100% 동일한 토큰 경계(<think>\n + clean_think + \n</think>\n\n)로 Stage-2만 수행한다.
                s2_prefix_seqs: list[list[int]] = []
                th_metas: list[dict[str, Any]] = []
                for _, r, ptxt in batch_slice:
                    qid = int(r["question_id"])
                    th_rec = precomputed_think_map[qid]
                    th_metas.append(th_rec)
                    clean_th = str(th_rec.get("think_text") or "").strip()
                    base_ids = list(tokenizer(ptxt, add_special_tokens=True)["input_ids"])
                    th_ids = list(tokenizer(clean_th, add_special_tokens=False)["input_ids"])
                    s2_prefix_seqs.append(base_ids + open_tok_ids + th_ids + close_tok_ids)

                max_p2 = max(len(seq) for seq in s2_prefix_seqs)
                padded_p2 = [[pad_id] * (max_p2 - len(seq)) + seq for seq in s2_prefix_seqs]
                mask_p2 = [[0] * (max_p2 - len(seq)) + [1] * len(seq) for seq in s2_prefix_seqs]
                p2_t = torch.tensor(padded_p2, device="cuda", dtype=torch.long)
                m2_t = torch.tensor(mask_p2, device="cuda", dtype=torch.long)
                s2_seqs = model.generate(
                    input_ids=p2_t,
                    attention_mask=m2_t,
                    max_new_tokens=answer_budget,
                    do_sample=False,
                    repetition_penalty=rep_pen,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                per_sec = elapsed / max(len(batch_slice), 1)

                for b_i, (_, r, _) in enumerate(batch_slice):
                    qid = int(r["question_id"])
                    th_rec = th_metas[b_i]
                    raw_ans = s2_seqs[b_i, max_p2:].tolist()
                    ans_ids: list[int] = []
                    for tid in raw_ans:
                        ans_ids.append(tid)
                        if tid == eos_id:
                            break
                    answer = tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
                    th_tok_n = int(th_rec.get("think_tokens", 0))
                    finish = (
                        "length"
                        if len(ans_ids) >= answer_budget
                        and (not ans_ids or ans_ids[-1] != eos_id)
                        else "stop"
                    )
                    pred = {
                        "question_id": qid,
                        "question": r["question"],
                        "status": "ok",
                        "run": run_id,
                        "answer": answer,
                        "answer_sha256": text_hash(answer),
                        "context_sha256": r["context_sha256"],
                        "generated_tokens": th_tok_n + len(ans_ids),
                        "think_tokens": th_tok_n,
                        "answer_tokens": len(ans_ids),
                        "max_new_tokens": think_budget + answer_budget,
                        "finish_reason": finish,
                        "elapsed_sec": round(per_sec, 4),
                        "budget_forced": bool(th_rec.get("budget_forced", False)),
                    }
                    if r.get("mode") == "rag":
                        pred["contexts"] = r["contexts"]
                        pred["document_ids"] = [c["document_id"] for c in r["contexts"]]
                    else:
                        pred["document_ids"] = r["document_ids"]
                    done_by_qid[qid] = pred
                    stream.write(json.dumps(pred, ensure_ascii=False) + "\n")
                stream.flush()
            else:
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
                prompt_padded_len = int(enc["input_ids"].shape[1])
                stage1_eos = (
                    [eos_id, think_end_id]
                    if (think_end_id is not None and think_end_id != eos_id)
                    else [eos_id]
                )
                s1_seqs = model.generate(
                    **enc,
                    max_new_tokens=think_budget,
                    do_sample=False,
                    repetition_penalty=rep_pen,
                    pad_token_id=pad_id,
                    eos_token_id=stage1_eos,
                )

                # 각 샘플별 실제(비패딩) 프롬프트 + Stage-1 사고 토큰 + 필수 줄바꿈(\n\n)을 복원해 Stage-2 입력을 구성한다.
                s1_clean_list: list[list[int]] = []
                forced_flags: list[bool] = []
                need_s2_indices: list[int] = []
                s2_prefix_seqs = []

                for b_i in range(len(batch_slice)):
                    valid_prompt_ids = [
                        int(t)
                        for m, t in zip(
                            enc["attention_mask"][b_i].tolist(),
                            enc["input_ids"][b_i].tolist(),
                        )
                        if m == 1
                    ]
                    raw_s1 = s1_seqs[b_i, prompt_padded_len:].tolist()
                    s1_ids: list[int] = []
                    ended_im = False
                    ended_close = False
                    for tid in raw_s1:
                        s1_ids.append(tid)
                        if think_end_id is not None and tid == think_end_id:
                            ended_close = True
                            break
                        if tid == eos_id:
                            ended_im = True
                            break
                    s1_clean_list.append(s1_ids)
                    if ended_im:
                        forced_flags.append(False)
                    else:
                        if ended_close:
                            forced_flags.append(False)
                            s2_prefix_seqs.append(valid_prompt_ids + s1_ids + after_close_ids)
                        else:
                            forced_flags.append(True)
                            s2_prefix_seqs.append(
                                valid_prompt_ids + s1_ids + close_tok_ids
                            )
                        need_s2_indices.append(b_i)

                ans_by_bi: dict[int, list[int]] = {
                    b_i: [] for b_i in range(len(batch_slice))
                }
                if s2_prefix_seqs:
                    max_p2 = max(len(seq) for seq in s2_prefix_seqs)
                    padded_p2 = [
                        [pad_id] * (max_p2 - len(seq)) + seq for seq in s2_prefix_seqs
                    ]
                    mask_p2 = [
                        [0] * (max_p2 - len(seq)) + [1] * len(seq)
                        for seq in s2_prefix_seqs
                    ]
                    p2_t = torch.tensor(padded_p2, device="cuda", dtype=torch.long)
                    m2_t = torch.tensor(mask_p2, device="cuda", dtype=torch.long)
                    s2_seqs = model.generate(
                        input_ids=p2_t,
                        attention_mask=m2_t,
                        max_new_tokens=answer_budget,
                        do_sample=False,
                        repetition_penalty=rep_pen,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                    )
                    for pos_s2, orig_bi in enumerate(need_s2_indices):
                        raw_ans = s2_seqs[pos_s2, max_p2:].tolist()
                        clean_ans_ids: list[int] = []
                        for tid in raw_ans:
                            clean_ans_ids.append(tid)
                            if tid == eos_id:
                                break
                        ans_by_bi[orig_bi] = clean_ans_ids

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                per_sec = elapsed / max(len(batch_slice), 1)

                for b_i, (_, r, _) in enumerate(batch_slice):
                    qid = int(r["question_id"])
                    s1_ids = s1_clean_list[b_i]
                    ans_ids = ans_by_bi[b_i]
                    forced = forced_flags[b_i]
                    extra_close = close_tok_ids if forced else after_close_ids
                    combined = s1_ids + extra_close + ans_ids
                    raw_text = tokenizer.decode(combined, skip_special_tokens=True)
                    think_clean, answer_parsed, _ = parse_thinking_response(raw_text)
                    answer = (
                        answer_parsed.strip()
                        if answer_parsed.strip()
                        else tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
                    )
                    finish = (
                        "length"
                        if len(ans_ids) >= answer_budget
                        and (not ans_ids or ans_ids[-1] != eos_id)
                        else "stop"
                    )
                    pred = {
                        "question_id": qid,
                        "question": r["question"],
                        "status": "ok",
                        "run": run_id,
                        "answer": answer,
                        "think_text": think_clean,
                        "answer_sha256": text_hash(answer),
                        "context_sha256": r["context_sha256"],
                        "generated_tokens": len(combined),
                        "think_tokens": len(s1_ids),
                        "answer_tokens": len(ans_ids),
                        "max_new_tokens": think_budget + answer_budget,
                        "finish_reason": finish,
                        "elapsed_sec": round(per_sec, 4),
                        "budget_forced": forced,
                    }
                    if r.get("mode") == "rag":
                        pred["contexts"] = r["contexts"]
                        pred["document_ids"] = [c["document_id"] for c in r["contexts"]]
                    else:
                        pred["document_ids"] = r["document_ids"]
                    done_by_qid[qid] = pred
                    stream.write(json.dumps(pred, ensure_ascii=False) + "\n")
                stream.flush()

            print(
                f"[Eval {run_id}] {len(done_by_qid)}/{len(eval_rows)} "
                f"(batch={len(batch_slice)}, {elapsed:.1f}s -> {elapsed/max(len(batch_slice),1):.2f}s/건)",
                flush=True,
            )

    tokenizer.padding_side = orig_pad_side
    tokenizer.pad_token_id = orig_pad_id
    ordered = [done_by_qid[int(r["question_id"])] for r in eval_rows]
    _write_jsonl(final_path, ordered)
    _save_overwrite(
        out_dir / "telemetry.json",
        summarize_predictions_telemetry(ordered, run_id),
    )
    return ordered


def score_dev_predictions_guardrailed(
    *,
    pred_rows: list[dict[str, Any]],
    key_facts_map: dict[int, list[dict[str, Any]]],
    oracle_meta_map: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Dev 예측 결과에 대해 필수 사실 일치율과 잘림·반복·비근거 회사 서두 페널티를 합산한다."""
    total_sc = 0.0
    full_hits = 0
    trunc_cnt = 0
    loop_cnt = 0
    ungrounded_prefix_cnt = 0

    for pr in pred_rows:
        qid = int(pr["question_id"])
        ans = str(pr.get("answer") or "").strip()
        if not ans or pr.get("status") != "ok":
            total_sc -= 0.5
            continue
        facts = key_facts_map.get(qid, [])
        q_sc = (
            sum(_score_single_fact_proxy(ans, f) for f in facts) / len(facts)
            if facts
            else 1.0
        )
        if pr.get("finish_reason") == "length":
            trunc_cnt += 1
            q_sc -= 0.25
        if detect_repetition_loop(ans):
            loop_cnt += 1
            q_sc -= 0.35
        if oracle_meta_map is not None:
            meta = oracle_meta_map.get(qid)
            if meta and not meta.get("company_in_context", True):
                if has_ungrounded_company_prefix(
                    ans, company=str(meta.get("company", "")), context=""
                ):
                    ungrounded_prefix_cnt += 1
                    q_sc -= 0.15
        total_sc += q_sc
        if q_sc >= 0.92:
            full_hits += 1

    n = max(len(pred_rows), 1)
    return {
        "count": len(pred_rows),
        "mean_proxy": round(total_sc / n, 5),
        "sum_proxy": round(total_sc, 3),
        "full_hits": full_hits,
        "trunc_count": trunc_cnt,
        "loop_count": loop_cnt,
        "ungrounded_prefix_count": ungrounded_prefix_cnt,
    }


def train_and_eval_arm(
    *,
    suite: dict[str, Any],
    dataset_root: Path,
    out_root: Path,
    run_id: str,
) -> dict[str, Any]:
    """단일 v14 후보 Arm을 학습하고 Dev-180 RAG 및 Dev-120 Oracle 검증 추론을 완료한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import get_cosine_schedule_with_warmup, set_seed

    cand_map = {c["run_id"]: c for c in suite["sft_candidates"]}
    require(run_id in cand_map, f"정의되지 않은 v14 후보 ID: {run_id}")
    cand = cand_map[run_id]
    tr = cand["training"]
    require(
        int(tr["per_device_train_batch_size"]) == 1 and int(tr["r"]) <= 16,
        "팀 Lock 위반: batch_size=1 및 r<=16 이어야 합니다.",
    )

    baseline = load_baseline()
    arm_dir = out_root / "arms" / run_id
    adapter_dir = arm_dir / "adapter"
    arm_dir.mkdir(parents=True, exist_ok=True)

    train_pool = list(rows(dataset_root / "train_pool_dual.jsonl"))
    rollout_path = out_root / "rollouts/train_stage1_thinks.jsonl"
    require(rollout_path.is_file(), f"병합된 Stage-1 <think> 파일이 없습니다: {rollout_path}")
    rollout_map = {int(r["question_id"]): r for r in rows(rollout_path)}

    seed = int(tr.get("seed", 42))
    set_seed(seed)
    max_seq = int(tr.get("max_seq_length", 9216))
    model, tokenizer = _load_base_4bit_model(baseline, max_seq + 1536)

    if (adapter_dir / "adapter_model.safetensors").is_file() and (
        arm_dir / "train_metrics.json"
    ).is_file():
        print(f"[RESUME] {run_id}: 기존 학습 완료 어댑터 적재", flush=True)
        model = _attach_saved_lora_adapter(model, adapter_dir, seed=seed)
    else:
        t0 = time.perf_counter()
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(tr["r"]),
            lora_alpha=int(tr["lora_alpha"]),
            lora_dropout=float(tr["lora_dropout"]),
            target_modules=list(tr["target_modules"]),
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=seed,
        )

        nothink_ratio = float(cand.get("direct_nothink_ratio", 0.0))
        mode_rng = random.Random(seed + 777)
        encoded: list[tuple[list[int], list[int]]] = []
        skipped_long = 0
        nothink_cnt = 0

        for rec in train_pool:
            qid = int(rec["question_id"])
            use_direct = nothink_ratio > 0.0 and (mode_rng.random() < nothink_ratio)
            th_txt = (
                ""
                if use_direct
                else str(rollout_map.get(qid, {}).get("think_text") or "")
            )
            try:
                ids, labels = encode_post_think_example(
                    tokenizer,
                    rec["messages"],
                    think_prefix=th_txt,
                    answer=rec["teacher_answer"],
                    max_seq_length=max_seq,
                )
                encoded.append((ids, labels))
                if use_direct:
                    nothink_cnt += 1
            except Exception as exc:
                skipped_long += 1
                print(f"  [경고] qid={qid} 시퀀스 초과 스킵: {exc}", flush=True)

        require(bool(encoded), f"{run_id}: 유효 인코딩 샘플이 0건입니다.")
        spans = [extract_completion_span(lbl) for _, lbl in encoded]

        accum = int(tr["gradient_accumulation_steps"])
        epochs = float(tr["epochs"])
        full_epochs = int(math.ceil(epochs))
        total_passes = int(round(len(encoded) * epochs))
        total_steps = math.ceil(total_passes / accum)
        warmup_steps = int(total_steps * float(tr["warmup_ratio"]))
        loss_mode = str(tr.get("loss_mode", "sample_mean"))

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=float(tr["learning_rate"]),
            weight_decay=float(tr["weight_decay"]),
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        FastLanguageModel.for_training(model)
        model.train()
        logits_strategy = probe_logits_strategy(
            model, params, device=torch.device("cuda")
        )
        print(
            f"[v14 학습 시작] {run_id} | samples={len(encoded)} (direct_nothink={nothink_cnt}, skipped={skipped_long}) "
            f"| steps={total_steps} | lr={tr['learning_rate']} | strategy={logits_strategy}",
            flush=True,
        )

        rng = random.Random(seed)
        step_logs: list[dict[str, Any]] = []
        seen_passes = 0
        global_step = 0

        for ep in range(1, full_epochs + 1):
            order = list(range(len(encoded)))
            rng.shuffle(order)
            for start in range(0, len(order), accum):
                if seen_passes >= total_passes:
                    break
                batch_idx = order[start : min(start + accum, start + (total_passes - seen_passes))]
                optimizer.zero_grad(set_to_none=True)
                tot_toks = sum(len(spans[i][1]) for i in batch_idx)
                ce_vals: list[float] = []
                kl_vals: list[float] = []
                comp_lens: list[int] = []

                for idx in batch_idx:
                    ids, _ = encoded[idx]
                    p_len, comp_targets = spans[idx]
                    c_len = len(comp_targets)
                    x = torch.tensor([ids], device="cuda", dtype=torch.long)
                    attn = torch.ones_like(x)
                    tgt = torch.tensor(comp_targets, device="cuda", dtype=torch.long)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pi_logits = forward_completion_logits(
                            model, x, attn, p_len, c_len, strategy=logits_strategy
                        )
                    ce_sum, kl_sum = compute_completion_ce_and_kl_sums(
                        pi_logits, tgt, ref_comp_logits=None
                    )
                    m_loss = (
                        (ce_sum / tot_toks)
                        if loss_mode == "token_mean"
                        else ((ce_sum / c_len) / len(batch_idx))
                    )
                    m_loss.backward()
                    ce_vals.append(float(ce_sum.detach().item()))
                    kl_vals.append(0.0)
                    comp_lens.append(c_len)
                    del pi_logits, ce_sum, kl_sum, m_loss

                agg = aggregate_token_mean_metrics(ce_vals, kl_vals, comp_lens, kl_beta=0.0)
                torch.nn.utils.clip_grad_norm_(params, float(tr.get("max_grad_norm", 1.0)))
                optimizer.step()
                scheduler.step()
                seen_passes += len(batch_idx)
                global_step += 1

                rec_log = {
                    "epoch": ep,
                    "step": global_step,
                    "ce_loss": round(float(agg["ce_loss"]), 5),
                    "lr": scheduler.get_last_lr()[0],
                }
                step_logs.append(rec_log)
                if global_step == 1 or global_step % 10 == 0 or global_step == total_steps:
                    print(
                        f"  [{run_id}] step={global_step}/{total_steps} ce={rec_log['ce_loss']:.4f} lr={rec_log['lr']:.2e}",
                        flush=True,
                    )

        train_min = round((time.perf_counter() - t0) / 60.0, 2)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        _save_overwrite(
            arm_dir / "train_metrics.json",
            {
                "run_id": run_id,
                "samples": len(encoded),
                "direct_nothink_samples": nothink_cnt,
                "skipped_long": skipped_long,
                "steps": global_step,
                "train_minutes": train_min,
                "initial_ce_loss": step_logs[0]["ce_loss"] if step_logs else None,
                "final_ce_loss": step_logs[-1]["ce_loss"] if step_logs else None,
                "step_logs": step_logs,
            },
        )
        del optimizer, scheduler

    ev_cfg = suite["evaluation"]
    dev_rag_rows = list(rows(dataset_root / "dev180_rag/prompts.jsonl"))
    dev_ora_rows = list(rows(dataset_root / "dev120_oracle/prompts.jsonl"))

    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=dev_rag_rows,
        run_id=f"{run_id}_dev180_rag",
        thinking=True,
        think_budget=int(ev_cfg["think_budget"]),
        answer_budget=int(ev_cfg["max_answer_tokens"]),
        nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
        baseline=baseline,
        out_dir=arm_dir / "dev180_rag",
        seed_base=int(ev_cfg["seed_base"]),
    )
    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=dev_ora_rows,
        run_id=f"{run_id}_dev120_oracle",
        thinking=True,
        think_budget=int(ev_cfg["think_budget"]),
        answer_budget=int(ev_cfg["max_answer_tokens"]),
        nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
        baseline=baseline,
        out_dir=arm_dir / "dev120_oracle",
        seed_base=int(ev_cfg["seed_base"]),
    )

    del model, tokenizer
    gc.collect()
    return {"run_id": run_id, "status": "done"}


def run_base_rag_test200(
    *, suite: dict[str, Any], dataset_root: Path, out_root: Path
) -> None:
    """통제된 STEP 5 RAG 비교(--scope sft)를 위해 동일 Top-3 검색 문맥에서 베이스 모델을 추론한다."""
    baseline = load_baseline()
    ev_cfg = suite["evaluation"]
    sealed_rag = list(rows(dataset_root / "sealed_test200_rag/prompts.jsonl"))
    model, tokenizer = _load_base_4bit_model(baseline, 10752)
    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=sealed_rag,
        run_id="base_qwen3_14b_rag_test200_b512g",
        thinking=True,
        think_budget=int(ev_cfg["think_budget"]),
        answer_budget=int(ev_cfg["max_answer_tokens"]),
        nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
        baseline=baseline,
        out_dir=out_root / "sealed_eval/base_qwen3_14b_rag_test200_b512g",
        seed_base=int(ev_cfg["seed_base"]),
    )
    del model, tokenizer
    gc.collect()


def finalize_soup_and_sealed_eval(
    *,
    suite: dict[str, Any],
    dataset_root: Path,
    out_root: Path,
    skip_base_rag: bool = False,
) -> dict[str, Any]:
    """QR-SVD Soup 병합·Dev 검증 후 단일 우승 어댑터를 동결하고 봉인된 Test-200(RAG·Oracle)을 추론한다."""
    baseline = load_baseline()
    ev_cfg = suite["evaluation"]
    dev_rag_rows = list(rows(dataset_root / "dev180_rag/prompts.jsonl"))
    dev_ora_rows = list(rows(dataset_root / "dev120_oracle/prompts.jsonl"))
    ora_meta_map = {int(r["question_id"]): r for r in dev_ora_rows}
    raw_key_facts = load(dataset_root / "dev180_key_facts.json")
    key_facts_map = {int(k): v for k, v in raw_key_facts.items()}

    candidate_ids = [c["run_id"] for c in suite["sft_candidates"]]

    # 1) QR-SVD LoRA Soup 병합 및 Dev 평가
    soup_cfg = suite.get("soup") or {}
    if soup_cfg.get("enabled") and len(candidate_ids) >= 2:
        soup_id = str(soup_cfg["run_id"])
        soup_dir = out_root / "arms" / soup_id
        soup_adapter = soup_dir / "adapter"
        soup_dir.mkdir(parents=True, exist_ok=True)
        weights = list(soup_cfg.get("weights") or [0.5, 0.5])
        sources = [
            {
                "name": cid,
                "weight": float(w),
                "path": str((out_root / "arms" / cid / "adapter").resolve()),
            }
            for cid, w in zip(candidate_ids[:2], weights)
        ]
        if not (soup_adapter / "adapter_model.safetensors").is_file():
            merge_info = merge_lora_adapters_on_disk(
                {
                    "merge": {
                        "method": "svd_delta",
                        "target_r": int(soup_cfg.get("rank", 16)),
                        "target_alpha": int(soup_cfg.get("lora_alpha", 32)),
                        "sources": sources,
                    }
                },
                soup_adapter,
            )
            _save_overwrite(soup_dir / "merge_metrics.json", merge_info)

        model, tokenizer = _load_base_4bit_model(baseline, 10752)
        model = _attach_saved_lora_adapter(model, soup_adapter, seed=42)
        generate_v14_predictions(
            model=model,
            tokenizer=tokenizer,
            eval_rows=dev_rag_rows,
            run_id=f"{soup_id}_dev180_rag",
            thinking=True,
            think_budget=int(ev_cfg["think_budget"]),
            answer_budget=int(ev_cfg["max_answer_tokens"]),
            nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
            baseline=baseline,
            out_dir=soup_dir / "dev180_rag",
            seed_base=int(ev_cfg["seed_base"]),
        )
        generate_v14_predictions(
            model=model,
            tokenizer=tokenizer,
            eval_rows=dev_ora_rows,
            run_id=f"{soup_id}_dev120_oracle",
            thinking=True,
            think_budget=int(ev_cfg["think_budget"]),
            answer_budget=int(ev_cfg["max_answer_tokens"]),
            nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
            baseline=baseline,
            out_dir=soup_dir / "dev120_oracle",
            seed_base=int(ev_cfg["seed_base"]),
        )
        del model, tokenizer
        gc.collect()
        candidate_ids.append(soup_id)

    # 2) Test 미접촉 상태에서 Dev-180 RAG(60%) + Dev-120 Oracle(40%) 가중 프록시로 단일 우승자 동결
    w_rag = float(ev_cfg.get("dev_rag_weight", 0.6))
    w_ora = float(ev_cfg.get("dev_oracle_weight", 0.4))
    scoreboard: list[dict[str, Any]] = []
    for cid in candidate_ids:
        c_dir = out_root / "arms" / cid
        rag_preds = list(rows(c_dir / "dev180_rag/predictions.jsonl"))
        ora_preds = list(rows(c_dir / "dev120_oracle/predictions.jsonl"))
        rag_sc = score_dev_predictions_guardrailed(
            pred_rows=rag_preds, key_facts_map=key_facts_map
        )
        ora_sc = score_dev_predictions_guardrailed(
            pred_rows=ora_preds,
            key_facts_map=key_facts_map,
            oracle_meta_map=ora_meta_map,
        )
        combined = round(
            w_rag * rag_sc["mean_proxy"] + w_ora * ora_sc["mean_proxy"], 5
        )
        scoreboard.append(
            {
                "run_id": cid,
                "combined_proxy": combined,
                "dev180_rag": rag_sc,
                "dev120_oracle": ora_sc,
            }
        )

    scoreboard.sort(
        key=lambda x: (
            x["combined_proxy"],
            x["dev180_rag"]["full_hits"] + x["dev120_oracle"]["full_hits"],
        ),
        reverse=True,
    )
    winner_id = scoreboard[0]["run_id"]
    selection = {
        "winner_run_id": winner_id,
        "weights": {"dev180_rag": w_rag, "dev120_oracle": w_ora},
        "rankings": scoreboard,
    }
    _save_overwrite(out_root / "v14_winner_selection.json", selection)
    print(f"[v14 우승 어댑터 동결] {winner_id} | 점수표={scoreboard}", flush=True)

    # 3) 단일 베이스 모델 적재 상태에서 Base RAG Test-200 추론 완결 및 RAG·Oracle Stage-1 <think> 캐시 확보
    sealed_rag = list(rows(dataset_root / "sealed_test200_rag/prompts.jsonl"))
    sealed_ora = list(rows(dataset_root / "sealed_sft_test200_oracle/prompts.jsonl"))
    base_rag_dir = out_root / "sealed_eval/base_qwen3_14b_rag_test200_b512g"

    base_model, base_tok = _load_base_4bit_model(baseline, 10752)
    if not skip_base_rag and not (base_rag_dir / "predictions.jsonl").is_file():
        generate_v14_predictions(
            model=base_model,
            tokenizer=base_tok,
            eval_rows=sealed_rag,
            run_id="base_qwen3_14b_rag_test200_b512g",
            thinking=True,
            think_budget=int(ev_cfg["think_budget"]),
            answer_budget=int(ev_cfg["max_answer_tokens"]),
            nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
            baseline=baseline,
            out_dir=base_rag_dir,
            seed_base=int(ev_cfg["seed_base"]),
        )

    rag_think_map = ensure_base_eval_thinks(
        model=base_model,
        tokenizer=base_tok,
        eval_rows=sealed_rag,
        cache_dir=out_root / "sealed_eval/cache_rag_test200_thinks",
        think_budget=int(ev_cfg["think_budget"]),
        baseline=baseline,
        seed_base=int(ev_cfg["seed_base"]),
        seed_pred_paths=[
            base_rag_dir / "predictions.jsonl",
            base_rag_dir / "predictions.partial.jsonl",
        ],
    )
    ora_think_map = ensure_base_eval_thinks(
        model=base_model,
        tokenizer=base_tok,
        eval_rows=sealed_ora,
        cache_dir=out_root / "sealed_eval/cache_oracle_sft_test200_thinks",
        think_budget=int(ev_cfg["think_budget"]),
        baseline=baseline,
        seed_base=int(ev_cfg["seed_base"]),
    )
    del base_model, base_tok
    gc.collect()

    # 4) 동결된 우승 어댑터로 봉인된 RAG Test-200 및 Oracle SFT-Test-200(Post-Think + Strict P0 Lock) 추론
    winner_adapter = out_root / "arms" / winner_id / "adapter"
    model, tokenizer = _load_base_4bit_model(baseline, 10752)
    model = _attach_saved_lora_adapter(model, winner_adapter, seed=42)

    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=sealed_rag,
        run_id=f"{winner_id}_rag_test200_b512g",
        thinking=True,
        think_budget=int(ev_cfg["think_budget"]),
        answer_budget=int(ev_cfg["max_answer_tokens"]),
        nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
        baseline=baseline,
        out_dir=out_root / "sealed_eval/winner_rag_test200_b512g",
        seed_base=int(ev_cfg["seed_base"]),
        precomputed_think_map=rag_think_map,
    )
    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=sealed_ora,
        run_id=f"{winner_id}_oracle_sft_test200_b512g",
        thinking=True,
        think_budget=int(ev_cfg["think_budget"]),
        answer_budget=int(ev_cfg["max_answer_tokens"]),
        nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
        baseline=baseline,
        out_dir=out_root / "sealed_eval/winner_oracle_sft_test200_b512g",
        seed_base=int(ev_cfg["seed_base"]),
        precomputed_think_map=ora_think_map,
    )
    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=sealed_ora,
        run_id=f"{winner_id}_oracle_sft_test200_p0lock",
        thinking=False,
        think_budget=0,
        answer_budget=0,
        nothink_max_new_tokens=int(baseline["generation"]["max_new_tokens"]),
        baseline=baseline,
        out_dir=out_root / "sealed_eval/winner_oracle_sft_test200_p0lock",
        seed_base=int(ev_cfg["seed_base"]),
    )
    del model, tokenizer
    gc.collect()

    # 5) Dual-Mode Arm(v14_a2)에 대한 thinking=false Lock 보너스 검증(약 4분)
    dual_id = "v14_a2_dualmode_dual"
    dual_adapter = out_root / "arms" / dual_id / "adapter"
    if (dual_adapter / "adapter_model.safetensors").is_file():
        model, tokenizer = _load_base_4bit_model(baseline, 10752)
        model = _attach_saved_lora_adapter(model, dual_adapter, seed=42)
        generate_v14_predictions(
            model=model,
            tokenizer=tokenizer,
            eval_rows=sealed_ora,
            run_id=f"{dual_id}_oracle_sft_test200_nothink",
            thinking=False,
            think_budget=0,
            answer_budget=0,
            nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
            baseline=baseline,
            out_dir=out_root / "sealed_eval/dualmode_oracle_sft_test200_nothink",
            seed_base=int(ev_cfg["seed_base"]),
        )
        del model, tokenizer
        gc.collect()

    return selection


def run_sft_test200_finish(
    *, suite: dict[str, Any], dataset_root: Path, out_root: Path
) -> None:
    """이미 학습된 우승 어댑터와 캐시된 Stage-1 <think>로 sft-test-200(Post-Think + Strict P0 Lock) 및 RAG 잔여분을 즉시 완료한다."""
    baseline = load_baseline()
    ev_cfg = suite["evaluation"]
    winner_id = suite["sft_candidates"][0]["run_id"]
    winner_adapter = out_root / "arms" / winner_id / "adapter"
    require(
        (winner_adapter / "adapter_model.safetensors").is_file(),
        f"학습 완료 어댑터가 없습니다: {winner_adapter}",
    )

    sealed_ora = list(rows(dataset_root / "sealed_sft_test200_oracle/prompts.jsonl"))
    sealed_rag = list(rows(dataset_root / "sealed_test200_rag/prompts.jsonl"))

    ora_cache_path = out_root / "sealed_eval/cache_oracle_sft_test200_thinks/stage1_thinks.jsonl"
    rag_cache_path = out_root / "sealed_eval/cache_rag_test200_thinks/stage1_thinks.jsonl"
    require(ora_cache_path.is_file(), f"Oracle Stage-1 <think> 캐시가 없습니다: {ora_cache_path}")
    ora_think_map = {int(r["question_id"]): r for r in rows(ora_cache_path)}

    model, tokenizer = _load_base_4bit_model(baseline, 10752)
    model = _attach_saved_lora_adapter(model, winner_adapter, seed=42)

    # 1순위: sft-test-200 Oracle Post-Think (캐시된 Base <think> 주입 Stage-2)
    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=sealed_ora,
        run_id=f"{winner_id}_oracle_sft_test200_b512g",
        thinking=True,
        think_budget=int(ev_cfg["think_budget"]),
        answer_budget=int(ev_cfg["max_answer_tokens"]),
        nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
        baseline=baseline,
        out_dir=out_root / "sealed_eval/winner_oracle_sft_test200_b512g",
        seed_base=int(ev_cfg["seed_base"]),
        precomputed_think_map=ora_think_map,
    )

    # 2순위: sft-test-200 Oracle Strict P0 Lock (thinking=False, max_new_tokens=512, greedy)
    generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=sealed_ora,
        run_id=f"{winner_id}_oracle_sft_test200_p0lock",
        thinking=False,
        think_budget=0,
        answer_budget=0,
        nothink_max_new_tokens=int(baseline["generation"]["max_new_tokens"]),
        baseline=baseline,
        out_dir=out_root / "sealed_eval/winner_oracle_sft_test200_p0lock",
        seed_base=int(ev_cfg["seed_base"]),
    )

    # 3순위: test-200 RAG 잔여 42문항(158 -> 200) 마무리
    if rag_cache_path.is_file():
        rag_think_map = {int(r["question_id"]): r for r in rows(rag_cache_path)}
        generate_v14_predictions(
            model=model,
            tokenizer=tokenizer,
            eval_rows=sealed_rag,
            run_id=f"{winner_id}_rag_test200_b512g",
            thinking=True,
            think_budget=int(ev_cfg["think_budget"]),
            answer_budget=int(ev_cfg["max_answer_tokens"]),
            nothink_max_new_tokens=int(ev_cfg["nothink_max_new_tokens"]),
            baseline=baseline,
            out_dir=out_root / "sealed_eval/winner_rag_test200_b512g",
            seed_base=int(ev_cfg["seed_base"]),
            precomputed_think_map=rag_think_map,
        )

    del model, tokenizer
    gc.collect()


def main() -> None:
    """CLI 진입점: 샤드 롤아웃, 병합, 개별 Arm 학습·검증, Soup·봉인 평가를 단계별로 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "rollout_think",
            "merge_rollouts",
            "train_and_dev",
            "base_rag_test200",
            "soup_and_finalize",
            "all_single_gpu",
            "sft_test200_finish",
        ],
    )
    parser.add_argument("--suite", type=Path, default=V14_DEFAULT_SUITE)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=V14_DEFAULT_OUT_DIR / "datasets",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=V14_DEFAULT_OUT_DIR / "runs",
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--skip-base-rag", action="store_true")
    args = parser.parse_args()

    suite = load(args.suite)
    if args.stage == "rollout_think":
        rollout_think_shard(
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            seed_base=int(suite["stage1_think_rollout"]["seed_base"]),
        )
    elif args.stage == "merge_rollouts":
        merge_think_rollouts(
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            num_shards=args.num_shards,
        )
    elif args.stage == "train_and_dev":
        require(bool(args.run_id), "--run-id 인자가 필요합니다.")
        train_and_eval_arm(
            suite=suite,
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            run_id=args.run_id,
        )
    elif args.stage == "base_rag_test200":
        run_base_rag_test200(
            suite=suite, dataset_root=args.dataset_root, out_root=args.out_root
        )
    elif args.stage == "soup_and_finalize":
        finalize_soup_and_sealed_eval(
            suite=suite,
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            skip_base_rag=args.skip_base_rag,
        )
    elif args.stage == "all_single_gpu":
        # 단일 GPU 환경에서는 $5 예산 워치독 내 완주를 위해 주력 1+2 통합 모델(v14_a1_postthink_dual)에 집중한다.
        hero_cand = suite["sft_candidates"][0]
        hero_id = hero_cand["run_id"]
        rollout_think_shard(
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            shard_idx=0,
            num_shards=1,
            seed_base=int(suite["stage1_think_rollout"]["seed_base"]),
        )
        merge_think_rollouts(
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            num_shards=1,
        )
        train_and_eval_arm(
            suite=suite,
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            run_id=hero_id,
        )
        single_suite = dict(suite)
        single_suite["sft_candidates"] = [hero_cand]
        single_suite["soup"] = {"enabled": False}
        finalize_soup_and_sealed_eval(
            suite=single_suite,
            dataset_root=args.dataset_root,
            out_root=args.out_root,
        )
    elif args.stage == "sft_test200_finish":
        run_sft_test200_finish(
            suite=suite,
            dataset_root=args.dataset_root,
            out_root=args.out_root,
        )


if __name__ == "__main__":
    main()
