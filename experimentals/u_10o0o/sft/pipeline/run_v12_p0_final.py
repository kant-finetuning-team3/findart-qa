"""v12 P0+greedy+thinking=False 최종 풀 스윕(4개 학습 축 + Top-2 Soup + Dev1/Dev2 퍼널 + Test200 상위 2개) 실행기."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import time
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from merge_eval import merge_lora_adapters_on_disk  # noqa: E402
from run_v11_final_overnight import (  # noqa: E402
    _attach_saved_lora_adapter,
    _load_base_4bit_model,
    _save_overwrite,
    _score_single_fact_proxy,
    _sync_to_drive,
    _write_jsonl,
)
from src.baseline import load_baseline  # noqa: E402
from src.evaluation import load, require, rows, text_hash  # noqa: E402
from train_eval import (  # noqa: E402
    aggregate_token_mean_metrics,
    compute_completion_ce_and_kl_sums,
    encode_example,
    extract_completion_span,
    forward_completion_logits,
    probe_logits_strategy,
)

V12_DEFAULT_SUITE = PIPELINE_DIR / "configs/v12_p0_final_suite.json"
V12_DEFAULT_DATASET_ROOT = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v12_p0_final/datasets"
)
V12_DEFAULT_OUT_ROOT = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v12_p0_final/runs"
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def checkpoint_run_id(
    arm_run_id: str, eval_epoch: float, eval_epochs: list[float]
) -> str:
    """단일 에폭 후보는 원래 run_id를, 다중 에폭 체크포인트 후보는 _epXX 접미 ID를 생성한다."""
    if len(eval_epochs) <= 1:
        return arm_run_id
    ep_code = int(round(eval_epoch * 10))
    return f"{arm_run_id}_ep{ep_code}"


def parent_arm_id(run_id: str) -> str:
    """체크포인트 ID에서 소속 학습 축(arm) ID를 추출한다."""
    return re.sub(r"_ep\d+$", "", str(run_id))


def detect_repetition_loop(text: str) -> bool:
    """출력 답변에 동일 문장/행 3회 이상 반복 루프가 발생했는지 감지한다."""
    if not text:
        return False
    lines = [ln.strip() for ln in str(text).splitlines() if len(ln.strip()) >= 20]
    if lines:
        _, top_cnt = Counter(lines).most_common(1)[0]
        if top_cnt >= 3:
            return True
    chunks = [text[i : i + 30] for i in range(0, max(0, len(text) - 30), 30)]
    if len(chunks) >= 6:
        _, top_cnt = Counter(chunks).most_common(1)[0]
        if top_cnt >= 4:
            return True
    return False


def summarize_predictions_telemetry(
    pred_rows: list[dict[str, Any]], run_id: str
) -> dict[str, Any]:
    """추론 결과 목록에서 지연시간·토큰·잘림·반복·<think> 유출 텔레메트리를 집계한다."""
    n = len(pred_rows)
    if n == 0:
        return {"run_id": run_id, "count": 0}
    elapsed = [float(r.get("elapsed_sec", 0.0)) for r in pred_rows]
    gen_toks = [int(r.get("generated_tokens", 0)) for r in pred_rows]
    elapsed_sorted = sorted(elapsed)
    p95_idx = min(n - 1, int(math.ceil(n * 0.95)) - 1)
    return {
        "run_id": run_id,
        "count": n,
        "mean_elapsed_sec": round(sum(elapsed) / n, 3),
        "median_elapsed_sec": round(float(statistics.median(elapsed)), 3),
        "p95_elapsed_sec": round(elapsed_sorted[p95_idx], 3),
        "total_elapsed_min": round(sum(elapsed) / 60.0, 2),
        "mean_generated_tokens": round(sum(gen_toks) / n, 1),
        "max_generated_tokens": max(gen_toks),
        "length_trunc_count": sum(
            r.get("finish_reason") == "length" for r in pred_rows
        ),
        "empty_count": sum(
            r.get("status") != "ok" or not str(r.get("answer") or "").strip()
            for r in pred_rows
        ),
        "think_leak_count": sum(
            bool(_THINK_TAG_RE.search(str(r.get("answer") or ""))) for r in pred_rows
        ),
        "repeat_loop_count": sum(
            detect_repetition_loop(str(r.get("answer") or "")) for r in pred_rows
        ),
    }


def rank_split_candidates_proxy(
    *,
    runs_root: Path,
    candidate_ids: list[str],
    key_items: list[dict[str, Any]],
    pred_filename: str = "predictions.jsonl",
) -> list[dict[str, Any]]:
    """Dev-1 또는 Dev-2 채점표 사실 일치율·완결성·반복 방지로 후보 순위를 산출한다."""
    key_map = {int(it["question_id"]): it.get("facts", []) for it in key_items}
    rankings: list[dict[str, Any]] = []

    for rid in candidate_ids:
        pred_file = runs_root / rid / pred_filename
        if not pred_file.is_file():
            continue
        pred_rows = list(rows(pred_file))
        if not pred_rows:
            continue
        total_score = 0.0
        full_hits = 0
        empty_cnt = 0
        trunc_cnt = 0
        repeat_cnt = 0
        think_cnt = 0

        for pr in pred_rows:
            qid = int(pr["question_id"])
            ans = str(pr.get("answer") or "").strip()
            if pr.get("status") != "ok" or not ans:
                empty_cnt += 1
                total_score -= 0.5
                continue
            if pr.get("finish_reason") == "length":
                trunc_cnt += 1
                total_score -= 0.25
            if _THINK_TAG_RE.search(ans):
                think_cnt += 1
                total_score -= 0.5
            if detect_repetition_loop(ans):
                repeat_cnt += 1
                total_score -= 1.0

            facts = key_map.get(qid, [])
            if not facts:
                q_sc = 1.0
            else:
                f_scores = [_score_single_fact_proxy(ans, f) for f in facts]
                q_sc = sum(f_scores) / len(f_scores)
            total_score += q_sc
            if q_sc >= 0.92:
                full_hits += 1

        n = len(pred_rows)
        tel = summarize_predictions_telemetry(pred_rows, rid)
        rankings.append(
            {
                "run_id": rid,
                "parent_arm": parent_arm_id(rid),
                "evaluated_count": n,
                "proxy_score": round(total_score, 3),
                "proxy_mean": round(total_score / n, 5),
                "proxy_full_hits": full_hits,
                "empty_count": empty_cnt,
                "length_trunc_count": trunc_cnt,
                "repeat_loop_count": repeat_cnt,
                "think_leak_count": think_cnt,
                "mean_elapsed_sec": tel.get("mean_elapsed_sec", 0.0),
                "p95_elapsed_sec": tel.get("p95_elapsed_sec", 0.0),
            }
        )

    rankings.sort(
        key=lambda x: (
            x["proxy_mean"],
            x["proxy_full_hits"],
            -x["empty_count"],
            -x["repeat_loop_count"],
            -x["think_leak_count"],
            -x["length_trunc_count"],
        ),
        reverse=True,
    )
    return rankings


def select_distinct_top_k(rankings: list[dict[str, Any]], top_k: int) -> list[str]:
    """프록시 순위에서 가급적 서로 다른 학습 축(parent_arm)을 우선해 상위 K개를 고른다."""
    picked: list[str] = []
    seen_arms: set[str] = set()
    for row in rankings:
        arm = str(row.get("parent_arm") or parent_arm_id(row["run_id"]))
        if arm not in seen_arms:
            picked.append(str(row["run_id"]))
            seen_arms.add(arm)
        if len(picked) >= top_k:
            return picked
    for row in rankings:
        rid = str(row["run_id"])
        if rid not in picked:
            picked.append(rid)
        if len(picked) >= top_k:
            break
    return picked


def compute_composite_dev_rankings(
    *,
    dev1_rankings: list[dict[str, Any]],
    dev2_rankings: list[dict[str, Any]],
    dev1_weight: float = 0.5,
    dev2_weight: float = 0.5,
) -> list[dict[str, Any]]:
    """Dev-1(120)과 홀드아웃 Dev-2(60) 평균 프록시 점수를 가중 합산해 최종 우승 순위를 확정한다."""
    d1_map = {r["run_id"]: r for r in dev1_rankings}
    combined: list[dict[str, Any]] = []
    for d2 in dev2_rankings:
        rid = d2["run_id"]
        d1 = d1_map.get(rid)
        if d1 is None:
            continue
        comp = dev1_weight * float(d1["proxy_mean"]) + dev2_weight * float(
            d2["proxy_mean"]
        )
        combined.append(
            {
                "run_id": rid,
                "parent_arm": parent_arm_id(rid),
                "composite_score": round(comp, 5),
                "dev1_proxy_score": d1["proxy_score"],
                "dev1_proxy_mean": d1["proxy_mean"],
                "dev1_full_hits": d1["proxy_full_hits"],
                "dev2_proxy_score": d2["proxy_score"],
                "dev2_proxy_mean": d2["proxy_mean"],
                "dev2_full_hits": d2["proxy_full_hits"],
                "total_empty": int(d1["empty_count"]) + int(d2["empty_count"]),
                "total_trunc": int(d1["length_trunc_count"])
                + int(d2["length_trunc_count"]),
                "total_repeat": int(d1["repeat_loop_count"])
                + int(d2["repeat_loop_count"]),
                "total_think_leak": int(d1["think_leak_count"])
                + int(d2["think_leak_count"]),
            }
        )
    combined.sort(
        key=lambda x: (
            x["composite_score"],
            x["dev2_proxy_mean"],
            x["dev1_proxy_mean"],
            -x["total_empty"],
            -x["total_repeat"],
            -x["total_trunc"],
        ),
        reverse=True,
    )
    return combined


def _format_summary_markdown(
    title: str, rows_data: list[dict[str, Any]], columns: list[tuple[str, str]]
) -> str:
    """집계 딕셔너리 목록을 읽기 쉬운 마크다운 표로 변환한다."""
    lines = [f"# {title}", ""]
    header = "| " + " | ".join(label for label, _ in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines.extend([header, sep])
    for row in rows_data:
        vals = [str(row.get(key, "-")) for _, key in columns]
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


def _restore_if_exists(local_dir: Path, drive_dir: Path | None) -> None:
    """로컬에 결과물이 없고 Drive 백업에 있으면 로컬로 복원해 이어쓰기를 준비한다."""
    if drive_dir is None or not drive_dir.is_dir():
        return
    if not local_dir.exists():
        shutil.copytree(drive_dir, local_dir)
        return
    for sub in drive_dir.rglob("*"):
        if sub.is_file():
            dst = local_dir / sub.relative_to(drive_dir)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sub, dst)


def run_p0_greedy_inference(
    *,
    model: Any,
    tokenizer: Any,
    input_rows: list[dict[str, Any]],
    baseline: dict[str, Any],
    run_label: str,
    out_dir: Path,
    pred_filename: str = "predictions.jsonl",
    drive_dir: Path | None = None,
    flush_every: int = 15,
) -> list[dict[str, Any]]:
    """P0+greedy+thinking=False Lock으로 추론하고 15문항마다 Drive 백업 및 중단 재개를 지원한다."""
    import torch
    from unsloth import FastLanguageModel

    gen = baseline["generation"]
    require(gen["thinking"] is False, "v12 추론 계약 위반: thinking=False여야 합니다.")
    require(
        gen["do_sample"] is False,
        "v12 추론 계약 위반: greedy(do_sample=False)여야 합니다.",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    _restore_if_exists(out_dir, drive_dir)
    final_path = out_dir / pred_filename
    partial_path = out_dir / f"{Path(pred_filename).stem}.partial.jsonl"

    expected_ids = [int(r["question_id"]) for r in input_rows]
    expected_set = set(expected_ids)

    # 이미 완료된 최종 파일이 있으면 그대로 반환한다.
    if final_path.is_file():
        existing = list(rows(final_path))
        if (
            len(existing) == len(input_rows)
            and {int(r["question_id"]) for r in existing} == expected_set
        ):
            print(
                f"[v12] 기존 추론 완료본 재사용: {final_path} ({len(existing)}건)",
                flush=True,
            )
            return existing

    # 부분 파일에서 기완료 문항을 복원한다.
    done_map: dict[int, dict[str, Any]] = {}
    if partial_path.is_file():
        for rec in rows(partial_path):
            qid = int(rec["question_id"])
            if (
                qid in expected_set
                and rec.get("status") == "ok"
                and str(rec.get("answer") or "").strip()
            ):
                done_map[qid] = rec

    FastLanguageModel.for_inference(model)
    model.eval()
    print(
        f"[v12] 추론 시작: {run_label} -> {pred_filename} "
        f"(기완료 {len(done_map)}/{len(input_rows)}건)",
        flush=True,
    )

    processed_since_sync = 0
    with torch.inference_mode():
        for idx, rec in enumerate(input_rows, start=1):
            qid = int(rec["question_id"])
            if qid in done_map:
                continue
            prompt_text = tokenizer.apply_chat_template(
                rec["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inp = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            in_len = int(inp["input_ids"].shape[1])

            t0 = time.perf_counter()
            out_ids = model.generate(
                **inp,
                max_new_tokens=int(gen["max_new_tokens"]),
                do_sample=False,
                repetition_penalty=float(gen["repetition_penalty"]),
                pad_token_id=tokenizer.eos_token_id,
            )[0, in_len:].tolist()
            elapsed = time.perf_counter() - t0

            answer = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            finish = (
                "length"
                if len(out_ids) >= int(gen["max_new_tokens"])
                and (not out_ids or out_ids[-1] != tokenizer.eos_token_id)
                else "stop"
            )
            pred = {
                "question_id": qid,
                "status": "ok" if answer else "empty",
                "run": run_label,
                "prompt_id": baseline["prompt_id"],
                "answer": answer,
                "answer_sha256": text_hash(answer),
                "document_ids": [rec["document_id"]],
                "context_sha256": rec["context_sha256"],
                "input_tokens": in_len,
                "generated_tokens": len(out_ids),
                "max_new_tokens": int(gen["max_new_tokens"]),
                "finish_reason": finish,
                "elapsed_sec": round(elapsed, 3),
                "has_think_tag": bool(_THINK_TAG_RE.search(answer)),
            }
            done_map[qid] = pred
            with partial_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(pred, ensure_ascii=False) + "\n")

            processed_since_sync += 1
            if processed_since_sync >= flush_every:
                processed_since_sync = 0
                torch.cuda.empty_cache()
                _sync_to_drive(out_dir, drive_dir)
                print(
                    f"  [v12] {run_label} 진행 {len(done_map)}/{len(input_rows)} "
                    f"(최근 {elapsed:.1f}s, tok={len(out_ids)})",
                    flush=True,
                )

    ordered = [done_map[qid] for qid in expected_ids]
    _write_jsonl(final_path, ordered)
    tel = summarize_predictions_telemetry(ordered, run_label)
    _save_overwrite(out_dir / f"{Path(pred_filename).stem}_telemetry.json", tel)
    _sync_to_drive(out_dir, drive_dir)
    print(
        f"[v12] 추론 완료: {run_label} ({pred_filename}) | "
        f"평균 {tel['mean_elapsed_sec']}s (P95 {tel['p95_elapsed_sec']}s) | "
        f"잘림 {tel['length_trunc_count']} | 반복 {tel['repeat_loop_count']} | "
        f"think유출 {tel['think_leak_count']}",
        flush=True,
    )
    return ordered


def _train_v12_arm(
    *,
    cand_cfg: dict[str, Any],
    baseline: dict[str, Any],
    train_rows: list[dict[str, Any]],
    dev1_rows: list[dict[str, Any]],
    dev1_runs_root: Path,
    drive_dev1_root: Path | None,
    seed: int,
) -> list[str]:
    """단일 v12 학습 축을 QLoRA로 학습하고 지정된 모든 에폭 체크포인트를 저장·Dev-1 평가한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import get_cosine_schedule_with_warmup

    arm_id = str(cand_cfg["run_id"])
    tcfg = cand_cfg["training"]
    lcfg = cand_cfg["lora"]
    max_seq = int(
        cand_cfg.get("max_seq_length", baseline["generation"]["sequence_budget"])
    )
    eval_epochs = [
        float(x) for x in tcfg.get("eval_epochs", [float(tcfg["num_train_epochs"])])
    ]
    num_epochs = float(tcfg["num_train_epochs"])
    require(
        int(tcfg["per_device_train_batch_size"]) == 1, "팀 Lock 위반: batch_size=1 고정"
    )
    require(int(lcfg["r"]) <= 16, "팀 Lock 위반: LoRA r<=16 고정")

    ckpt_ids = [checkpoint_run_id(arm_id, ep, eval_epochs) for ep in eval_epochs]

    # 모든 대상 체크포인트 어댑터가 이미 존재하면 학습을 건너뛰고 미완료 Dev-1 추론만 재개한다.
    all_adapters_done = True
    for cid in ckpt_ids:
        cdir = dev1_runs_root / cid
        ddir = (drive_dev1_root / cid) if drive_dev1_root else None
        _restore_if_exists(cdir, ddir)
        if not (
            (cdir / "adapter/adapter_config.json").is_file()
            and (cdir / "adapter/adapter_model.safetensors").is_file()
        ):
            all_adapters_done = False
    if all_adapters_done:
        print(
            f"[v12] {arm_id} 어댑터 기완료 → 학습 건너뛰고 Dev-1 추론 검증/재개: {ckpt_ids}",
            flush=True,
        )
        for cid in ckpt_ids:
            cdir = dev1_runs_root / cid
            ddir = (drive_dev1_root / cid) if drive_dev1_root else None
            _eval_saved_adapter_on_split(
                baseline=baseline,
                max_seq_length=max_seq,
                adapter_dir=cdir / "adapter",
                input_rows=dev1_rows,
                run_label=cid,
                out_dir=cdir,
                pred_filename="predictions.jsonl",
                drive_dir=ddir,
                seed=seed,
            )
        return ckpt_ids

    torch.manual_seed(seed)
    random.seed(seed)

    model, tokenizer = _load_base_4bit_model(baseline, max_seq)
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["lora_alpha"]),
        lora_dropout=float(lcfg.get("lora_dropout", 0.0)),
        target_modules=list(lcfg["target_modules"]),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    encoded: list[tuple[list[int], list[int], int]] = []
    for rec in train_rows:
        in_ids, labels = encode_example(
            tokenizer,
            rec["messages"],
            rec["teacher_answer"],
            max_seq_length=max_seq,
            thinking=False,
        )
        encoded.append((in_ids, labels, int(rec["question_id"])))

    n_samples = len(encoded)
    total_examples = int(round(n_samples * num_epochs))
    grad_accum = int(tcfg["gradient_accumulation_steps"])
    total_steps = max(1, math.ceil(total_examples / grad_accum))
    warmup_steps = max(
        1, int(round(total_steps * float(tcfg.get("warmup_ratio", 0.05))))
    )
    kl_beta = float(tcfg.get("kl_beta", 0.0))
    kl_dir = str(tcfg.get("kl_direction", "forward"))
    loss_reduction = str(tcfg.get("loss_reduction", "sample_mean"))

    # 에폭별 결정론적 셔플 시퀀스를 구성해 분수 에폭(예: 2.5 epoch)까지 정확히 순회한다.
    schedule_examples: list[tuple[list[int], list[int], int]] = []
    full_epochs = int(math.ceil(num_epochs))
    for ep_idx in range(full_epochs):
        order = list(range(n_samples))
        random.Random(seed + ep_idx).shuffle(order)
        for idx in order:
            schedule_examples.append(encoded[idx])
            if len(schedule_examples) >= total_examples:
                break
        if len(schedule_examples) >= total_examples:
            break

    milestones: dict[int, tuple[float, str]] = {}
    for ep in eval_epochs:
        ex_idx = min(total_examples, max(1, int(round(n_samples * ep))))
        milestones[ex_idx] = (ep, checkpoint_run_id(arm_id, ep, eval_epochs))

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            params,
            lr=float(tcfg["learning_rate"]),
            weight_decay=float(tcfg.get("weight_decay", 0.01)),
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            params,
            lr=float(tcfg["learning_rate"]),
            weight_decay=float(tcfg.get("weight_decay", 0.01)),
        )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    logits_strategy = (
        probe_logits_strategy(model, params, device=torch.device("cuda"))
        if kl_beta > 0.0
        else None
    )
    print(
        f"[v12] 학습 시작: {arm_id} | dataset={cand_cfg['dataset_name']}({n_samples}건) | "
        f"epochs={num_epochs} ({total_examples} passes, {total_steps} steps) | "
        f"r={lcfg['r']}/α={lcfg['lora_alpha']} | lr={tcfg['learning_rate']} | "
        f"kl={kl_beta} ({loss_reduction}) | milestones={milestones}",
        flush=True,
    )

    t_train_start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    step_logs: list[dict[str, Any]] = []
    global_step = 0
    buf_items: list[tuple[list[int], list[int]]] = []
    saved_ckpts: list[str] = []

    def _run_optimizer_step(
        batch_items: list[tuple[list[int], list[int]]], seen_count: int
    ) -> None:
        nonlocal global_step
        if not batch_items:
            return
        if kl_beta <= 0.0 and loss_reduction == "sample_mean":
            # 표준 응답 전용 CE (Unsloth fused 커널 경로 활용, 최대 속도·메모리 효율)
            ce_vals: list[float] = []
            denom = float(len(batch_items))
            for in_ids, labels in batch_items:
                input_t = torch.tensor([in_ids], dtype=torch.long, device="cuda")
                attn_t = torch.ones_like(input_t)
                label_t = torch.tensor([labels], dtype=torch.long, device="cuda")
                out = model(input_ids=input_t, attention_mask=attn_t, labels=label_t)
                loss = out.loss / denom
                loss.backward()
                ce_vals.append(float(out.loss.detach().cpu()))
                del input_t, attn_t, label_t, out, loss
            step_loss = sum(ce_vals) / len(ce_vals)
            step_kl = 0.0
        else:
            # token_mean + 경량 KL-Anchor 경로 (v7/v8/v11 검증 수식 재사용)
            spans = [extract_completion_span(lb) for _, lb in batch_items]
            total_comp_tok = max(1, sum(len(t) for _, t in spans))
            ce_sums: list[float] = []
            kl_sums: list[float] = []
            comp_lens: list[int] = []
            for (in_ids, _), (prompt_len, comp_targets) in zip(batch_items, spans):
                input_t = torch.tensor([in_ids], dtype=torch.long, device="cuda")
                attn_t = torch.ones_like(input_t)
                target_t = torch.tensor(comp_targets, dtype=torch.long, device="cuda")
                comp_len = len(comp_targets)
                ref_logits = None
                if kl_beta > 0.0:
                    with (
                        torch.no_grad(),
                        model.disable_adapter(),
                        torch.autocast("cuda", dtype=torch.bfloat16),
                    ):
                        ref_logits = forward_completion_logits(
                            model,
                            input_t,
                            attn_t,
                            prompt_len,
                            comp_len,
                            strategy=logits_strategy,
                        ).detach()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pi_logits = forward_completion_logits(
                        model,
                        input_t,
                        attn_t,
                        prompt_len,
                        comp_len,
                        strategy=logits_strategy,
                    )
                ce_sum, kl_sum = compute_completion_ce_and_kl_sums(
                    pi_logits, target_t, ref_comp_logits=ref_logits, kl_direction=kl_dir
                )
                obj = (ce_sum + kl_beta * kl_sum) / float(total_comp_tok)
                obj.backward()
                ce_sums.append(float(ce_sum.detach().cpu()))
                kl_sums.append(float(kl_sum.detach().cpu()))
                comp_lens.append(comp_len)
                del (
                    input_t,
                    attn_t,
                    target_t,
                    ref_logits,
                    pi_logits,
                    ce_sum,
                    kl_sum,
                    obj,
                )
            agg = aggregate_token_mean_metrics(
                ce_sums, kl_sums, comp_lens, kl_beta=kl_beta
            )
            step_loss = float(agg["ce_loss"])
            step_kl = float(agg["kl_loss"])

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        if (
            global_step % 5 == 0
            or global_step == total_steps
            or seen_count in milestones
        ):
            cur_lr = float(scheduler.get_last_lr()[0])
            rec_log = {
                "step": global_step,
                "epoch": round(seen_count / n_samples, 3),
                "loss": round(step_loss, 5),
                "kl": round(step_kl, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": cur_lr,
            }
            step_logs.append(rec_log)
            print(
                f"  [v12] {arm_id} step={global_step}/{total_steps} ep={rec_log['epoch']:.2f} "
                f"loss={step_loss:.4f} kl={step_kl:.4f} gnorm={grad_norm:.3f} lr={cur_lr:.2e}",
                flush=True,
            )

    for ex_idx, (in_ids, labels, _) in enumerate(schedule_examples, start=1):
        buf_items.append((in_ids, labels))
        hit_milestone = ex_idx in milestones
        if len(buf_items) >= grad_accum or ex_idx == total_examples or hit_milestone:
            _run_optimizer_step(buf_items, ex_idx)
            buf_items.clear()

        if hit_milestone:
            ep_val, ckpt_id = milestones[ex_idx]
            cdir = dev1_runs_root / ckpt_id
            ddir = (drive_dev1_root / ckpt_id) if drive_dev1_root else None
            adapter_dir = cdir / "adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            train_elapsed = round(time.perf_counter() - t_train_start, 2)
            _save_overwrite(
                cdir / "train_summary.json",
                {
                    "run_id": ckpt_id,
                    "parent_arm": arm_id,
                    "dataset_name": cand_cfg["dataset_name"],
                    "num_examples": n_samples,
                    "saved_at_epoch": ep_val,
                    "global_step": global_step,
                    "train_elapsed_sec": train_elapsed,
                    "lora": lcfg,
                    "training": tcfg,
                    "log_history": step_logs,
                },
            )
            _sync_to_drive(cdir, ddir)
            print(
                f"[v12] 체크포인트 저장 완료: {ckpt_id} (ep={ep_val}, {train_elapsed / 60:.1f}분)",
                flush=True,
            )
            saved_ckpts.append(ckpt_id)

    # 학습 객체 정리 후 저장된 체크포인트들을 Dev-1(120)에 순차 추론한다.
    del optimizer, scheduler, model
    gc.collect()
    torch.cuda.empty_cache()

    for ckpt_id in saved_ckpts:
        cdir = dev1_runs_root / ckpt_id
        ddir = (drive_dev1_root / ckpt_id) if drive_dev1_root else None
        _eval_saved_adapter_on_split(
            baseline=baseline,
            max_seq_length=max_seq,
            adapter_dir=cdir / "adapter",
            input_rows=dev1_rows,
            run_label=ckpt_id,
            out_dir=cdir,
            pred_filename="predictions.jsonl",
            drive_dir=ddir,
            seed=seed,
        )

    return saved_ckpts


def _eval_saved_adapter_on_split(
    *,
    baseline: dict[str, Any],
    max_seq_length: int,
    adapter_dir: Path,
    input_rows: list[dict[str, Any]],
    run_label: str,
    out_dir: Path,
    pred_filename: str,
    drive_dir: Path | None,
    seed: int,
) -> list[dict[str, Any]]:
    """저장된 LoRA 어댑터를 로드해 지정 스플릿(Dev-1/Dev-2/Test-200)을 추론하고 VRAM을 해제한다."""
    import torch

    _restore_if_exists(out_dir, drive_dir)
    final_path = out_dir / pred_filename
    expected_set = {int(r["question_id"]) for r in input_rows}
    if final_path.is_file():
        existing = list(rows(final_path))
        if (
            len(existing) == len(input_rows)
            and {int(r["question_id"]) for r in existing} == expected_set
        ):
            print(
                f"[v12] 기존 추론 완료본 재사용: {run_label}/{pred_filename}",
                flush=True,
            )
            return existing

    model, tokenizer = _load_base_4bit_model(baseline, max_seq_length)
    model = _attach_saved_lora_adapter(model, adapter_dir, seed)
    try:
        return run_p0_greedy_inference(
            model=model,
            tokenizer=tokenizer,
            input_rows=input_rows,
            baseline=baseline,
            run_label=run_label,
            out_dir=out_dir,
            pred_filename=pred_filename,
            drive_dir=drive_dir,
        )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_v12_p0_final_pipeline(
    *,
    suite_config_path: Path = V12_DEFAULT_SUITE,
    dataset_root: Path = V12_DEFAULT_DATASET_ROOT,
    out_root: Path = V12_DEFAULT_OUT_ROOT,
    drive_backup_root: Path | None = None,
    skip_test200: bool = False,
    only_arm: str | None = None,
) -> dict[str, Any]:
    """v12 전체 파이프라인(또는 단일 학습 축 워커)을 실행한다."""
    t_all = time.perf_counter()
    suite_cfg = load(suite_config_path)
    baseline = load_baseline()
    seed = int(suite_cfg.get("seed", 42))
    max_seq = int(suite_cfg["baseline_lock"]["max_seq_length"])

    dev1_rows = list(rows(dataset_root / "dev1_eval/dev.jsonl"))
    dev2_rows = list(rows(dataset_root / "dev2_eval/dev.jsonl"))
    dev1_key = load(dataset_root / suite_cfg["dev_funnel"]["dev1_key_file"])
    dev2_key = load(dataset_root / suite_cfg["dev_funnel"]["dev2_key_file"])
    test200_rows = list(
        rows(dataset_root / "test200_eval/questions_with_messages.jsonl")
    )

    dev1_runs_root = out_root / "dev1_runs"
    dev2_runs_root = out_root / "dev2_runs"
    test200_runs_root = out_root / "test200_runs"
    drive_dev1 = (drive_backup_root / "dev1_runs") if drive_backup_root else None
    drive_dev2 = (drive_backup_root / "dev2_runs") if drive_backup_root else None
    drive_t200 = (drive_backup_root / "test200_runs") if drive_backup_root else None

    # 병렬 워커 모드(--only-arm)에서는 지정된 단일 축만 학습 + Dev-1 평가 후 종료한다.
    if only_arm:
        matched = [c for c in suite_cfg["sft_candidates"] if c["run_id"] == only_arm]
        require(bool(matched), f"알 수 없는 --only-arm ID: {only_arm}")
        cand = matched[0]
        train_rows = list(rows(dataset_root / cand["dataset_name"] / "train.jsonl"))
        saved = _train_v12_arm(
            cand_cfg=cand,
            baseline=baseline,
            train_rows=train_rows,
            dev1_rows=dev1_rows,
            dev1_runs_root=dev1_runs_root,
            drive_dev1_root=drive_dev1,
            seed=seed,
        )
        return {
            "suite_id": suite_cfg["suite_id"],
            "only_arm": only_arm,
            "saved_ckpts": saved,
            "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        }

    # Stage 1: 4개 핵심 축 순차 학습(또는 기완료 병렬 결과 재사용) 및 Dev-1(120) 추론.
    all_ckpt_ids: list[str] = []
    for cand in suite_cfg["sft_candidates"]:
        ds_path = dataset_root / cand["dataset_name"] / "train.jsonl"
        train_rows = list(rows(ds_path))
        saved = _train_v12_arm(
            cand_cfg=cand,
            baseline=baseline,
            train_rows=train_rows,
            dev1_rows=dev1_rows,
            dev1_runs_root=dev1_runs_root,
            drive_dev1_root=drive_dev1,
            seed=seed,
        )
        all_ckpt_ids.extend(saved)

    dev1_pre_soup = rank_split_candidates_proxy(
        runs_root=dev1_runs_root,
        candidate_ids=all_ckpt_ids,
        key_items=dev1_key,
    )
    _save_overwrite(out_root / "dev1_pre_soup_rankings.json", dev1_pre_soup)

    # Stage 2: Dev-1 상위 2개(서로 다른 축 우선) 자동 QR-SVD Soup 병합 + Dev-1(120) 평가.
    merge_cfg = suite_cfg.get("merge_candidate")
    if merge_cfg and len(dev1_pre_soup) >= 2:
        soup_id = str(merge_cfg["run_id"])
        soup_parents = select_distinct_top_k(dev1_pre_soup, 2)
        soup_dir = dev1_runs_root / soup_id
        soup_drive = (drive_dev1 / soup_id) if drive_dev1 else None
        _restore_if_exists(soup_dir, soup_drive)
        soup_adapter = soup_dir / "adapter"
        if not (soup_adapter / "adapter_config.json").is_file():
            w0, w1 = [float(w) for w in merge_cfg.get("weights", [0.5, 0.5])]
            merge_spec = {
                "merge": {
                    "target_r": int(merge_cfg.get("target_r", 16)),
                    "target_alpha": int(merge_cfg.get("target_alpha", 32)),
                    "sources": [
                        {
                            "name": soup_parents[0],
                            "path": str(dev1_runs_root / soup_parents[0] / "adapter"),
                            "weight": w0,
                        },
                        {
                            "name": soup_parents[1],
                            "path": str(dev1_runs_root / soup_parents[1] / "adapter"),
                            "weight": w1,
                        },
                    ],
                }
            }
            merge_meta = merge_lora_adapters_on_disk(merge_spec, soup_adapter)
            _save_overwrite(
                soup_dir / "merge_summary.json",
                {
                    "run_id": soup_id,
                    "parents": soup_parents,
                    "weights": [w0, w1],
                    "merge_meta": merge_meta,
                },
            )
            _sync_to_drive(soup_dir, soup_drive)
            print(
                f"[v12] QR-SVD Soup 병합 완료: {soup_id} <- {soup_parents}", flush=True
            )

        _eval_saved_adapter_on_split(
            baseline=baseline,
            max_seq_length=max_seq,
            adapter_dir=soup_adapter,
            input_rows=dev1_rows,
            run_label=soup_id,
            out_dir=soup_dir,
            pred_filename="predictions.jsonl",
            drive_dir=soup_drive,
            seed=seed,
        )
        all_ckpt_ids.append(soup_id)

    dev1_rankings = rank_split_candidates_proxy(
        runs_root=dev1_runs_root,
        candidate_ids=all_ckpt_ids,
        key_items=dev1_key,
    )
    _save_overwrite(out_root / "dev1_proxy_rankings.json", dev1_rankings)
    dev1_md = _format_summary_markdown(
        "v12 P0-Lock Dev-1 (120) 결정론적 프록시 순위",
        dev1_rankings,
        [
            ("Run ID", "run_id"),
            ("Proxy 총점", "proxy_score"),
            ("문항 평균", "proxy_mean"),
            ("완전근접(>=0.92)", "proxy_full_hits"),
            ("평균지연(s)", "mean_elapsed_sec"),
            ("P95(s)", "p95_elapsed_sec"),
            ("잘림", "length_trunc_count"),
            ("반복", "repeat_loop_count"),
            ("think유출", "think_leak_count"),
        ],
    )
    (out_root / "v12_dev1_summary.md").write_text(dev1_md, encoding="utf-8")

    # Stage 3: Dev-1 상위 3개 후보를 미개봉 Dev-2(60)에 평가해 과적합 검증 후 상위 2개 확정.
    dev2_top_k = int(suite_cfg["dev_funnel"].get("dev2_top_k", 3))
    dev2_candidates = [r["run_id"] for r in dev1_rankings[:dev2_top_k]]
    for rid in dev2_candidates:
        _eval_saved_adapter_on_split(
            baseline=baseline,
            max_seq_length=max_seq,
            adapter_dir=dev1_runs_root / rid / "adapter",
            input_rows=dev2_rows,
            run_label=rid,
            out_dir=dev2_runs_root / rid,
            pred_filename="predictions.jsonl",
            drive_dir=(drive_dev2 / rid) if drive_dev2 else None,
            seed=seed,
        )

    dev2_rankings = rank_split_candidates_proxy(
        runs_root=dev2_runs_root,
        candidate_ids=dev2_candidates,
        key_items=dev2_key,
    )
    _save_overwrite(out_root / "dev2_proxy_rankings.json", dev2_rankings)

    cw = suite_cfg["dev_funnel"]["composite_weights"]
    composite_rankings = compute_composite_dev_rankings(
        dev1_rankings=dev1_rankings,
        dev2_rankings=dev2_rankings,
        dev1_weight=float(cw.get("dev1_mean", 0.5)),
        dev2_weight=float(cw.get("dev2_mean", 0.5)),
    )
    test200_top_k = int(suite_cfg["dev_funnel"].get("test200_top_k", 2))
    winners = [r["run_id"] for r in composite_rankings[:test200_top_k]]
    winner_lock = {
        "suite_id": suite_cfg["suite_id"],
        "selection_source": "dev1_dev2_composite_proxy",
        "dev2_evaluated": dev2_candidates,
        "winners": winners,
        "composite_rankings": composite_rankings,
    }
    _save_overwrite(out_root / "v12_winner_lock.json", winner_lock)

    dev2_md = _format_summary_markdown(
        "v12 P0-Lock Dev-1 + Dev-2 종합 순위 (Test-200 진출 상위 2개 확정)",
        composite_rankings,
        [
            ("Run ID", "run_id"),
            ("종합점수", "composite_score"),
            ("Dev-1 총점", "dev1_proxy_score"),
            ("Dev-1 평균", "dev1_proxy_mean"),
            ("Dev-2 총점", "dev2_proxy_score"),
            ("Dev-2 평균", "dev2_proxy_mean"),
            ("총 잘림", "total_trunc"),
            ("총 반복", "total_repeat"),
        ],
    )
    (out_root / "v12_dev2_summary.md").write_text(dev2_md, encoding="utf-8")

    # Stage 4: 확정된 상위 2개 우승 후보에 대해 sft-test-200(200) 1회 추론 (P0+greedy+thinking=False).
    t200_telemetries: list[dict[str, Any]] = []
    if not skip_test200:
        for rank_idx, rid in enumerate(winners, start=1):
            t200_label = f"test200_top{rank_idx}_{rid}"
            preds = _eval_saved_adapter_on_split(
                baseline=baseline,
                max_seq_length=max_seq,
                adapter_dir=dev1_runs_root / rid / "adapter",
                input_rows=test200_rows,
                run_label=t200_label,
                out_dir=test200_runs_root / t200_label,
                pred_filename="predictions.jsonl",
                drive_dir=(drive_t200 / t200_label) if drive_t200 else None,
                seed=seed,
            )
            t200_telemetries.append(summarize_predictions_telemetry(preds, t200_label))

    t200_md = _format_summary_markdown(
        "v12 P0-Lock sft-test-200 (200) 추론 실용성 텔레메트리",
        t200_telemetries,
        [
            ("Run ID", "run_id"),
            ("문항수", "count"),
            ("평균지연(s)", "mean_elapsed_sec"),
            ("중앙값(s)", "median_elapsed_sec"),
            ("P95(s)", "p95_elapsed_sec"),
            ("총소요(분)", "total_elapsed_min"),
            ("평균토큰", "mean_generated_tokens"),
            ("잘림", "length_trunc_count"),
            ("반복", "repeat_loop_count"),
            ("think유출", "think_leak_count"),
        ],
    )
    (out_root / "v12_test200_summary.md").write_text(t200_md, encoding="utf-8")

    summary = {
        "suite_id": suite_cfg["suite_id"],
        "total_hours": round((time.perf_counter() - t_all) / 3600.0, 2),
        "dev1_rankings": dev1_rankings,
        "dev2_rankings": dev2_rankings,
        "winner_lock": winner_lock,
        "test200_telemetry": t200_telemetries,
    }
    _save_overwrite(out_root / "v12_p0_final_summary.json", summary)
    _sync_to_drive(out_root, drive_backup_root)
    print(
        f"[v12] 전체 파이프라인 완주 완료 ({summary['total_hours']}시간) | 우승={winners}",
        flush=True,
    )
    return summary


def main() -> None:
    """CLI 인자를 파싱해 v12 P0 고정 최종 스윕 파이프라인을 실행한다."""
    parser = argparse.ArgumentParser(
        description="v12 P0+greedy+thinking=False 최종 스윕 실행기"
    )
    parser.add_argument("--suite-config", type=Path, default=V12_DEFAULT_SUITE)
    parser.add_argument("--dataset-root", type=Path, default=V12_DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-root", type=Path, default=V12_DEFAULT_OUT_ROOT)
    parser.add_argument("--drive-backup-root", type=Path, default=None)
    parser.add_argument("--skip-test200", action="store_true")
    parser.add_argument("--only-arm", type=str, default=None)
    args = parser.parse_args()

    run_v12_p0_final_pipeline(
        suite_config_path=args.suite_config,
        dataset_root=args.dataset_root,
        out_root=args.out_root,
        drive_backup_root=args.drive_backup_root,
        skip_test200=args.skip_test200,
        only_arm=args.only_arm,
    )


if __name__ == "__main__":
    main()
