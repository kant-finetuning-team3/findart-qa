"""v11 최종 야간 통합 실행기: P0 기준선·온폴리시 <think> 추출·순수 SFT 4종·Dual-Track Test-200 자동 완결."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v10_hybrid_cot import format_hybrid_target  # noqa: E402
from build_v11_final import (  # noqa: E402
    V11_DEFAULT_OUT,
    encode_post_think_example,
)
from eval_adapter import resolve_adapter_path  # noqa: E402
from merge_eval import merge_lora_adapters_on_disk  # noqa: E402
from run_v9_breakthrough import (  # noqa: E402
    _resolve_think_end_token_id,
    generate_v9_arm_predictions,
    parse_thinking_response,
    summarize_v9_runs,
    synthesize_routed_predictions,
)
from src.baseline import load_baseline, validate_run_manifest  # noqa: E402
from src.evaluation import load, require, rows, save_new  # noqa: E402
from train_eval import (  # noqa: E402
    aggregate_token_mean_metrics,
    compute_completion_ce_and_kl_sums,
    encode_example,
    extract_completion_span,
    forward_completion_logits,
    probe_logits_strategy,
)

_LIMIT_CUE_RE = re.compile(
    r"(?:기재되어\s*있지|명시되어\s*있지|알\s*수\s*없|확인할\s*수\s*없|산출할\s*수\s*없|제시되어\s*있지|확증하는\s*것은\s*아|파악할\s*수\s*없|나타나\s*있지)"
)
_KOR_TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9%]+")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """UTF-8 JSONL 파일을 임시 파일 교체로 안전하게 기록한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _save_overwrite(path: Path, payload: Any) -> None:
    """기존 JSON 파일이 있으면 교체해 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    save_new(path, payload)


def _sync_to_drive(local_dir: Path, drive_dir: Path | None) -> None:
    """Google Drive가 마운트되어 있으면 지정 디렉터리를 동기화한다."""
    if drive_dir is not None and Path("/content/drive/MyDrive").exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True)


def _load_base_4bit_model(
    baseline: dict[str, Any], max_seq_length: int
) -> tuple[Any, Any]:
    """공통 4-bit NF4 Qwen3-14B 베이스 모델과 토크나이저를 적재한다."""
    from unsloth import FastLanguageModel
    import torch

    return FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=int(max_seq_length),
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )


def _attach_saved_lora_adapter(model: Any, adapter_dir: Path, seed: int = 42) -> Any:
    """저장된 LoRA 어댑터 가중치를 Unsloth 호환 방식으로 안전하게 적재한다."""
    from unsloth import FastLanguageModel
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    ad_cfg = load(adapter_dir / "adapter_config.json")
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(ad_cfg["r"]),
        lora_alpha=int(ad_cfg["lora_alpha"]),
        lora_dropout=float(ad_cfg.get("lora_dropout", 0.0)),
        target_modules=list(ad_cfg["target_modules"]),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, weights)
    lora_missing = [k for k in res.missing_keys if "lora_" in k]
    require(
        not res.unexpected_keys and not lora_missing,
        f"어댑터 적재 불일치: unexpected={res.unexpected_keys[:5]}, missing={lora_missing[:5]}",
    )
    return model


def rollout_train_stage1_thinks(
    *,
    model: Any,
    tokenizer: Any,
    train_pool: list[dict[str, Any]],
    think_budget: int,
    out_dir: Path,
    seed_base: int = 42,
    drive_backup_dir: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """학습 풀 중 사고 문맥 추출 대상 문항들에 대해 P0 Stage-1 <think>를 추출하고 체크포인트를 남긴다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "train_stage1_thinks.jsonl"
    partial_path = out_dir / "train_stage1_thinks.partial.jsonl"

    targets = [r for r in train_pool if r.get("needs_think_rollout")]
    if (
        drive_backup_dir is not None
        and (drive_backup_dir / final_path.name).is_file()
        and not final_path.is_file()
    ):
        shutil.copytree(drive_backup_dir, out_dir, dirs_exist_ok=True)

    if final_path.is_file():
        existing = list(rows(final_path))
        if len(existing) >= len(targets):
            print(
                f"[SKIP] Stage-1 <think> 추출 완료본 복원 ({len(existing)}/{len(targets)}건)"
            )
            return {int(r["question_id"]): r for r in existing}

    done_map: dict[int, dict[str, Any]] = {}
    if (
        drive_backup_dir is not None
        and (drive_backup_dir / partial_path.name).is_file()
        and not partial_path.is_file()
    ):
        shutil.copy2(drive_backup_dir / partial_path.name, partial_path)
    if partial_path.is_file():
        for r in rows(partial_path):
            done_map[int(r["question_id"])] = r
        print(
            f"[RESUME] Stage-1 <think> 부분 완료분 복원: {len(done_map)}/{len(targets)}건"
        )

    FastLanguageModel.for_inference(model)
    model.eval()
    eos_id = int(tokenizer.eos_token_id)
    think_end_id = _resolve_think_end_token_id(tokenizer)
    stage1_eos = (
        [eos_id, think_end_id]
        if (think_end_id is not None and think_end_id != eos_id)
        else [eos_id]
    )

    with torch.inference_mode(), partial_path.open("a", encoding="utf-8") as stream:
        for idx, rec in enumerate(targets, start=1):
            qid = int(rec["question_id"])
            if qid in done_map:
                continue
            prompt_text = tokenizer.apply_chat_template(
                rec["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            inp = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            p_len = int(inp["input_ids"].shape[1])
            set_seed(seed_base + qid)
            t0 = time.perf_counter()
            s1_seq = model.generate(
                **inp,
                max_new_tokens=int(think_budget),
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=stage1_eos,
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            s1_ids = s1_seq[0, p_len:].tolist()
            ended_im = bool(s1_ids) and s1_ids[-1] == eos_id
            ended_close = (
                think_end_id is not None and bool(s1_ids) and s1_ids[-1] == think_end_id
            )
            raw_dec = tokenizer.decode(s1_ids, skip_special_tokens=True)
            if not ended_close and "</think>" not in raw_dec:
                raw_dec = raw_dec + "\n</think>\n\n"
            think_clean, _, _ = parse_thinking_response(raw_dec)

            out_rec = {
                "question_id": qid,
                "think_text": think_clean,
                "think_tokens": len(s1_ids),
                "natural_close": bool(ended_close),
                "ended_with_im_end": bool(ended_im),
                "elapsed_sec": round(elapsed, 3),
            }
            done_map[qid] = out_rec
            stream.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            stream.flush()

            if idx % 15 == 0 or idx == len(targets):
                print(
                    f"[Rollout] {idx}/{len(targets)} tok={len(s1_ids)} "
                    f"natural={ended_close} sec={elapsed:.1f}s"
                )
                _sync_to_drive(out_dir, drive_backup_dir)

    ordered = [done_map[int(r["question_id"])] for r in targets]
    _write_jsonl(final_path, ordered)
    _sync_to_drive(out_dir, drive_backup_dir)
    return done_map


def _score_single_fact_proxy(answer: str, fact: dict[str, Any]) -> float:
    """단일 채점표 사실(수치·단위·한계·핵심어)에 대한 경량 결정론적 일치 점수(0~1)를 계산한다."""
    ans = str(answer or "").strip()
    if not ans:
        return 0.0
    kind = str(fact.get("kind") or "fact")
    if kind == "limit":
        return 1.0 if _LIMIT_CUE_RE.search(ans) else 0.25

    num_spec = fact.get("number")
    ans_compact = ans.replace(",", "").replace(" ", "")
    if isinstance(num_spec, dict) and num_spec.get("value") is not None:
        raw_val = str(num_spec["value"]).replace(",", "").strip()
        unit = str(num_spec.get("unit") or "").strip()
        allow_omit = bool(num_spec.get("allow_unit_omission", False))
        try:
            fval = float(raw_val)
            cand_strs = {raw_val, raw_val.lstrip("+")}
            if abs(fval - round(fval)) < 1e-9:
                cand_strs.add(str(int(round(fval))))
            # 원 <-> 백만원 <-> 억원 표준 배수 표기도 함께 허용한다.
            if unit == "백만원" and abs(fval) >= 1:
                cand_strs.add(str(int(round(fval * 1_000_000))))
            elif unit == "원" and abs(fval) >= 1_000_000:
                cand_strs.add(f"{fval / 1_000_000:g}")
        except ValueError:
            cand_strs = {raw_val}

        val_hit = any(cs and cs in ans_compact for cs in cand_strs)
        if not val_hit:
            return 0.0
        if not unit or allow_omit or unit in ans:
            return 1.0
        if unit == "%p" and ("퍼센트포인트" in ans or "%포인트" in ans):
            return 1.0
        return 0.55

    expect = str(fact.get("expect") or "")
    toks = [
        t
        for t in _KOR_TOKEN_RE.findall(expect)
        if len(t) >= 2 and t not in {"기준", "여부", "설명", "내역", "해당", "관련"}
    ]
    if not toks:
        return 0.5
    hits = sum(1 for t in toks if t in ans)
    return min(1.0, hits / max(len(toks) * 0.65, 1.0))


def rank_dev1_candidates_proxy(
    *,
    runs_root: Path,
    candidate_ids: list[str],
    key_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """공식 블라인드 Lock이 아직 없을 때 Dev-1 채점표 사실 일치율·완결성으로 후보 순위를 매긴다."""
    key_map = {int(it["question_id"]): it.get("facts", []) for it in key_items}
    rankings: list[dict[str, Any]] = []

    for rid in candidate_ids:
        pred_file = runs_root / rid / "predictions.jsonl"
        if not pred_file.is_file():
            continue
        pred_rows = list(rows(pred_file))
        total_q_score = 0.0
        full_hit_count = 0
        empty_count = 0
        trunc_count = 0
        forced_count = 0

        for pr in pred_rows:
            qid = int(pr["question_id"])
            ans = str(pr.get("answer") or "").strip()
            if pr.get("status") != "ok" or not ans:
                empty_count += 1
                total_q_score -= 0.5
                continue
            if pr.get("finish_reason") == "length":
                trunc_count += 1
                total_q_score -= 0.25
            if pr.get("budget_forced") is True:
                forced_count += 1

            facts = key_map.get(qid, [])
            if not facts:
                q_sc = 1.0
            else:
                f_scores = [_score_single_fact_proxy(ans, f) for f in facts]
                q_sc = sum(f_scores) / len(f_scores)
            total_q_score += q_sc
            if q_sc >= 0.92:
                full_hit_count += 1

        rankings.append(
            {
                "run_id": rid,
                "proxy_score": round(total_q_score, 3),
                "proxy_full_hits": full_hit_count,
                "empty_count": empty_count,
                "length_trunc_count": trunc_count,
                "budget_forced_count": forced_count,
                "evaluated_count": len(pred_rows),
            }
        )

    rankings.sort(
        key=lambda x: (
            x["proxy_score"],
            x["proxy_full_hits"],
            -x["empty_count"],
            -x["length_trunc_count"],
            -x["budget_forced_count"],
        ),
        reverse=True,
    )
    return rankings


def select_dev1_winners(
    *,
    runs_root: Path,
    candidate_ids: list[str],
    key_items: list[dict[str, Any]],
    winner_lock_paths: list[Path] | None = None,
    max_auto_finalists: int = 1,
    close_margin_threshold: float = 1.0,
    allow_second_finalist: bool = False,
) -> dict[str, Any]:
    """공식 pure_llm Lock 파일이 있으면 최우선 채택하고, 없으면 로컬 프록시 1위(근접 시 2위)를 선정한다."""
    ranked = rank_dev1_candidates_proxy(
        runs_root=runs_root,
        candidate_ids=candidate_ids,
        key_items=key_items,
    )
    valid_set = {r["run_id"] for r in ranked} | set(candidate_ids)

    for lpath in winner_lock_paths or []:
        if lpath is not None and lpath.is_file():
            lock_data = load(lpath)
            locked_id = str(lock_data.get("winner_run_id") or "").strip()
            if locked_id and locked_id in valid_set:
                return {
                    "winners": [locked_id],
                    "selection_source": "winner_lock_file",
                    "lock_path": str(lpath),
                    "lock_payload": lock_data,
                    "proxy_rankings": ranked,
                }

    require(bool(ranked), "선정 가능한 완료 SFT 후보 예측 파일이 없습니다.")
    winners = [ranked[0]["run_id"]]
    if (
        allow_second_finalist
        and max_auto_finalists >= 2
        and len(ranked) >= 2
        and (ranked[0]["proxy_score"] - ranked[1]["proxy_score"])
        <= close_margin_threshold
    ):
        winners.append(ranked[1]["run_id"])

    return {
        "winners": winners[: max(1, max_auto_finalists)],
        "selection_source": "dev1_key_proxy",
        "proxy_rankings": ranked,
    }


def _train_and_eval_v11_candidate(
    *,
    cand_cfg: dict[str, Any],
    eval_common: dict[str, Any],
    train_pool: list[dict[str, Any]],
    rollout_map: dict[int, dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    dataset_manifest: dict[str, Any],
    out_root: Path,
    c5_dev1_nothink_path: Path,
    dev1_jsonl_path: Path,
    seed: int = 42,
    drive_backup_root: Path | None = None,
) -> dict[str, Any]:
    """단일 v11 순수 SFT 후보(마스킹·단문CoT·QR-SVD 병합)를 생성·학습하고 Dev-1 추론을 완료한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import get_cosine_schedule_with_warmup, set_seed

    run_id = cand_cfg["run_id"]
    kind = cand_cfg["kind"]
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    bdir = None if drive_backup_root is None else (drive_backup_root / run_id)

    if bdir is not None and bdir.is_dir():
        if (bdir / "predictions.jsonl").is_file() and not (
            out_dir / "predictions.jsonl"
        ).is_file():
            shutil.copytree(bdir, out_dir, dirs_exist_ok=True)
        elif (bdir / "adapter" / "adapter_config.json").is_file() and not (
            out_dir / "adapter" / "adapter_config.json"
        ).is_file():
            shutil.copytree(bdir, out_dir, dirs_exist_ok=True)

    baseline = load_baseline()
    adapter_dir = out_dir / "adapter"

    if (out_dir / "predictions.jsonl").is_file() and (
        out_dir / "run_manifest.json"
    ).is_file():
        print(f"[SKIP] {run_id}: 이미 학습 및 Dev-1 추론이 완료되어 있습니다.")
    else:
        t_start = time.perf_counter()
        set_seed(seed)
        load_seq_len = max(
            int(cand_cfg.get("max_seq_length", 9216)),
            int(eval_common.get("max_seq_length", 11264)),
        )

        if kind == "merge":
            src_specs = []
            for s in cand_cfg["merge"]["sources"]:
                sname = s["name"]
                src_specs.append(
                    {
                        "name": sname,
                        "weight": float(s["weight"]),
                        "path": str((out_root / sname / "adapter").resolve()),
                    }
                )
            merge_payload = {
                "merge": {
                    "method": cand_cfg["merge"].get("method", "svd_delta"),
                    "target_r": int(cand_cfg["merge"]["target_r"]),
                    "target_alpha": int(cand_cfg["merge"]["target_alpha"]),
                    "sources": src_specs,
                }
            }
            if not (adapter_dir / "adapter_model.safetensors").is_file():
                merge_info = merge_lora_adapters_on_disk(merge_payload, adapter_dir)
                _save_overwrite(out_dir / "merge_metrics.json", merge_info)
                _sync_to_drive(out_dir, bdir)
            model, tokenizer = _load_base_4bit_model(baseline, load_seq_len)
            model = _attach_saved_lora_adapter(model, adapter_dir, seed=seed)
            step_logs: list[dict[str, Any]] = []
            used_train_ids = list(dataset_manifest["train_ids"])
            lora_meta = {
                "r": int(cand_cfg["merge"]["target_r"]),
                "lora_alpha": int(cand_cfg["merge"]["target_alpha"]),
            }
            tr_meta: dict[str, Any] = {"kind": "merge"}
            train_min = round((time.perf_counter() - t_start) / 60.0, 2)
        else:
            model, tokenizer = _load_base_4bit_model(baseline, load_seq_len)
            lora_cfg = cand_cfg["lora"]
            tr = cand_cfg["training"]
            lora_meta = lora_cfg
            tr_meta = tr
            require(
                int(tr["per_device_train_batch_size"]) == 1,
                "팀 L4 Lock은 per_device_train_batch_size=1을 강제합니다.",
            )

            if (adapter_dir / "adapter_config.json").is_file() and (
                out_dir / "train_metrics.json"
            ).is_file():
                print(
                    f"[RESUME] {run_id}: 저장된 학습 어댑터를 복원하고 Dev-1 추론만 이어갑니다."
                )
                model = _attach_saved_lora_adapter(model, adapter_dir, seed=seed)
                tm = load(out_dir / "train_metrics.json")
                step_logs = list(tm.get("step_logs") or [])
                used_train_ids = list(
                    tm.get("used_train_ids") or dataset_manifest["train_ids"]
                )
                train_min = float(tm.get("train_minutes") or 0.0)
            else:
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=int(lora_cfg["r"]),
                    lora_alpha=int(lora_cfg["lora_alpha"]),
                    lora_dropout=float(lora_cfg["lora_dropout"]),
                    target_modules=list(lora_cfg["target_modules"]),
                    bias="none",
                    use_gradient_checkpointing="unsloth",
                    random_state=seed,
                )
                max_seq = int(cand_cfg.get("max_seq_length", 9216))
                encoded: list[tuple[list[int], list[int]]] = []
                used_train_ids = []

                if kind == "post_think_masked":
                    pfilter = cand_cfg.get("pool_filter", "all_210")
                    sub_pool = (
                        [r for r in train_pool if r.get("pool_source") == "c5_core"]
                        if pfilter == "c5_only"
                        else list(train_pool)
                    )
                    for r in sub_pool:
                        qid = int(r["question_id"])
                        th_txt = ""
                        if r.get("needs_think_rollout") and qid in rollout_map:
                            th_txt = str(rollout_map[qid].get("think_text") or "")
                        ids, labels = encode_post_think_example(
                            tokenizer,
                            r["messages"],
                            think_prefix=th_txt,
                            answer=r["teacher_answer"],
                            max_seq_length=max_seq,
                        )
                        encoded.append((ids, labels))
                        used_train_ids.append(qid)
                elif kind == "onpolicy_short_cot":
                    cap_tok = int(cand_cfg.get("short_cot_max_tokens", 380))
                    short_rows = []
                    for r in train_pool:
                        qid = int(r["question_id"])
                        ro = rollout_map.get(qid)
                        if (
                            ro
                            and ro.get("natural_close") is True
                            and 8 <= int(ro.get("think_tokens") or 0) <= cap_tok
                            and str(ro.get("think_text") or "").strip()
                        ):
                            short_rows.append((r, str(ro["think_text"]).strip()))
                    # 극소형 테스트 환경 등에서 자연 종료 건수가 부족하면 롤아웃 상위 단문 순으로 안전 보충한다.
                    if len(short_rows) < 16:
                        avail = [
                            (
                                r,
                                str(
                                    rollout_map[int(r["question_id"])]["think_text"]
                                ).strip(),
                            )
                            for r in train_pool
                            if int(r["question_id"]) in rollout_map
                            and str(
                                rollout_map[int(r["question_id"])].get("think_text")
                                or ""
                            ).strip()
                        ]
                        avail.sort(key=lambda x: len(x[1]))
                        short_rows = avail[: max(16, len(short_rows))]

                    for r, th_txt in short_rows:
                        target_str = format_hybrid_target(th_txt, r["teacher_answer"])
                        try:
                            ids, labels = encode_example(
                                tokenizer,
                                r["messages"],
                                target_str,
                                max_seq_length=max_seq,
                                thinking=True,
                            )
                            encoded.append((ids, labels))
                            used_train_ids.append(int(r["question_id"]))
                        except Exception:
                            continue
                else:
                    raise ValueError(f"지원하지 않는 후보 kind입니다: {kind}")

                require(bool(encoded), f"{run_id}: 인코딩된 학습 샘플이 없습니다.")
                spans = [extract_completion_span(lbl) for _, lbl in encoded]

                accum = int(tr["gradient_accumulation_steps"])
                epochs = int(tr["num_train_epochs"])
                total_steps = math.ceil(len(encoded) / accum) * epochs
                warmup_steps = int(total_steps * float(tr["warmup_ratio"]))
                loss_reduction = str(tr.get("loss_reduction", "token_mean"))
                kl_beta = float(tr.get("kl_beta", 0.0))
                kl_direction = str(tr.get("kl_direction", "forward"))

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
                    f"[{run_id}] kind={kind} samples={len(encoded)} steps={total_steps} "
                    f"kl={kl_beta} strategy={logits_strategy}"
                )

                rng = random.Random(seed)
                step_logs = []
                global_step = 0

                for epoch in range(1, epochs + 1):
                    order = list(range(len(encoded)))
                    rng.shuffle(order)
                    for start in range(0, len(order), accum):
                        batch_idx = order[start : start + accum]
                        optimizer.zero_grad(set_to_none=True)
                        total_comp_tokens = sum(len(spans[i][1]) for i in batch_idx)
                        ce_vals: list[float] = []
                        kl_vals: list[float] = []
                        comp_lens: list[int] = []

                        for idx in batch_idx:
                            ids, _ = encoded[idx]
                            p_len, comp_targets = spans[idx]
                            c_len = len(comp_targets)
                            x = torch.tensor([ids], device="cuda", dtype=torch.long)
                            attn = torch.ones_like(x)
                            tgt = torch.tensor(
                                comp_targets, device="cuda", dtype=torch.long
                            )

                            ref_logits = None
                            if kl_beta > 0.0:
                                dis_ctx = (
                                    model.disable_adapter()
                                    if hasattr(model, "disable_adapter")
                                    else contextlib.nullcontext()
                                )
                                with (
                                    torch.no_grad(),
                                    dis_ctx,
                                    torch.autocast("cuda", dtype=torch.bfloat16),
                                ):
                                    ref_logits = forward_completion_logits(
                                        model,
                                        x,
                                        attn,
                                        p_len,
                                        c_len,
                                        strategy=logits_strategy,
                                    ).detach()

                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                pi_logits = forward_completion_logits(
                                    model,
                                    x,
                                    attn,
                                    p_len,
                                    c_len,
                                    strategy=logits_strategy,
                                )
                            ce_sum, kl_sum = compute_completion_ce_and_kl_sums(
                                pi_logits,
                                tgt,
                                ref_comp_logits=ref_logits,
                                kl_direction=kl_direction,
                            )
                            if loss_reduction == "token_mean":
                                m_loss = (ce_sum + kl_beta * kl_sum) / total_comp_tokens
                            else:
                                m_loss = (
                                    (ce_sum / c_len) + kl_beta * (kl_sum / c_len)
                                ) / len(batch_idx)
                            m_loss.backward()

                            ce_vals.append(float(ce_sum.detach().item()))
                            kl_vals.append(float(kl_sum.detach().item()))
                            comp_lens.append(c_len)
                            del ref_logits, pi_logits, ce_sum, kl_sum, m_loss

                        agg = aggregate_token_mean_metrics(
                            ce_vals, kl_vals, comp_lens, kl_beta=kl_beta
                        )
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        optimizer.step()
                        scheduler.step()
                        global_step += 1

                        row_log = {
                            "epoch": epoch,
                            "step": global_step,
                            "loss": float(agg["total_loss"]),
                            "ce_loss": float(agg["ce_loss"]),
                            "kl_loss": float(agg["kl_loss"]),
                            "completion_tokens": int(agg["completion_tokens"]),
                            "lr": scheduler.get_last_lr()[0],
                        }
                        step_logs.append(row_log)
                        if (
                            global_step % 5 == 0
                            or global_step == 1
                            or global_step == total_steps
                        ):
                            print(
                                f"[{run_id}] step={global_step}/{total_steps} "
                                f"ce={row_log['ce_loss']:.4f} kl={row_log['kl_loss']:.4f}"
                            )

                train_min = round((time.perf_counter() - t_start) / 60.0, 2)
                model.save_pretrained(adapter_dir)
                tokenizer.save_pretrained(adapter_dir)
                _save_overwrite(
                    out_dir / "train_metrics.json",
                    {
                        "run_id": run_id,
                        "kind": kind,
                        "samples": len(encoded),
                        "used_train_ids": used_train_ids,
                        "steps": len(step_logs),
                        "train_minutes": train_min,
                        "initial_ce_loss": (
                            step_logs[0]["ce_loss"] if step_logs else None
                        ),
                        "final_ce_loss": (
                            step_logs[-1]["ce_loss"] if step_logs else None
                        ),
                        "final_kl_loss": (
                            step_logs[-1]["kl_loss"] if step_logs else None
                        ),
                        "step_logs": step_logs,
                    },
                )
                _sync_to_drive(out_dir, bdir)
                del optimizer, scheduler

        arm_eval = dict(eval_common)
        arm_eval["run_id"] = run_id
        arm_eval["description"] = cand_cfg.get("description", "")
        generate_v9_arm_predictions(
            model=model,
            tokenizer=tokenizer,
            dev_rows=dev_rows,
            arm_cfg=arm_eval,
            baseline=baseline,
            out_dir=out_dir,
            seed_base=seed,
            drive_backup_dir=bdir,
        )

        gen_meta = dict(baseline["generation"])
        gen_meta["thinking"] = bool(eval_common.get("thinking", True))
        run_manifest = {
            "run_id": run_id,
            "base_model": baseline["model"],
            "revision": baseline["revision"],
            "adapter_path": "adapter/",
            "prompt_id": baseline["prompt_id"],
            "generation": gen_meta,
            "train_ids": used_train_ids,
            "dev_ids": dataset_manifest["dev_ids"],
            "leakage_checked": True,
            "training": tr_meta,
            "eval": eval_common,
            "lora": lora_meta,
            "step_logs": step_logs,
        }
        validate_run_manifest(run_manifest)
        _save_overwrite(out_dir / "run_manifest.json", run_manifest)
        _sync_to_drive(out_dir, bdir)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    # 추가 비용 0분으로 조건부 라우팅 Dev-1 합성본도 함께 생성·백업한다.
    if c5_dev1_nothink_path.is_file() and (out_dir / "predictions.jsonl").is_file():
        routed_id = f"{run_id}_routed"
        routed_dir = out_root / routed_id
        synthesize_routed_predictions(
            dev_jsonl=dev1_jsonl_path,
            fast_preds_path=c5_dev1_nothink_path,
            think_preds_path=out_dir / "predictions.jsonl",
            out_preds_path=routed_dir / "predictions.jsonl",
            run_label=routed_id,
        )
        if drive_backup_root is not None:
            _sync_to_drive(routed_dir, drive_backup_root / routed_id)

    return {"run_id": run_id, "kind": kind}


def _run_test200_arm(
    *,
    run_id: str,
    description: str,
    adapter_dir: Path | None,
    arm_eval_cfg: dict[str, Any],
    test200_rows: list[dict[str, Any]],
    out_dir: Path,
    seed: int = 42,
    drive_backup_dir: Path | None = None,
) -> dict[str, Any]:
    """단일 모델(무튜닝 P0 또는 지정 LoRA 어댑터)로 sft-test-200 200문항 추론을 수행한다."""
    import torch

    if (
        drive_backup_dir is not None
        and (drive_backup_dir / "predictions.jsonl").is_file()
        and not (out_dir / "predictions.jsonl").is_file()
    ):
        shutil.copytree(drive_backup_dir, out_dir, dirs_exist_ok=True)

    if (out_dir / "predictions.jsonl").is_file():
        done_n = sum(1 for _ in rows(out_dir / "predictions.jsonl"))
        if done_n == len(test200_rows):
            print(
                f"[SKIP] {run_id}: 이미 sft-test-200 {done_n}문항 추론이 완료되어 있습니다."
            )
            return {"run_id": run_id, "count": done_n, "skipped": True}

    baseline = load_baseline()
    max_seq = int(arm_eval_cfg.get("max_seq_length", 11264))
    model, tokenizer = _load_base_4bit_model(baseline, max_seq)
    if adapter_dir is not None:
        model = _attach_saved_lora_adapter(model, adapter_dir, seed=seed)

    cfg_copy = dict(arm_eval_cfg)
    cfg_copy["run_id"] = run_id
    cfg_copy["description"] = description
    res = generate_v9_arm_predictions(
        model=model,
        tokenizer=tokenizer,
        dev_rows=test200_rows,
        arm_cfg=cfg_copy,
        baseline=baseline,
        out_dir=out_dir,
        seed_base=seed,
        drive_backup_dir=drive_backup_dir,
    )
    _save_overwrite(
        out_dir / "test200_run_settings.json",
        {
            "run_id": run_id,
            "description": description,
            "base_model": baseline["model"],
            "revision": baseline["revision"],
            "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "eval_config": cfg_copy,
            "question_count": len(test200_rows),
        },
    )
    _sync_to_drive(out_dir, drive_backup_dir)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_v11_overnight_pipeline(
    *,
    suite_config_path: Path,
    dataset_root: Path,
    out_root: Path,
    drive_backup_root: Path | None = None,
    drive_root: Path = Path("/content/drive/MyDrive"),
    skip_test200: bool = False,
) -> dict[str, Any]:
    """Stage 1(P0+롤아웃) -> Stage 2(순수 SFT 4종) -> 우승 선정 -> Stage 3(Dual-Track Test-200)을 일괄 실행한다."""
    import torch

    t_global = time.perf_counter()
    suite_cfg = load(suite_config_path)
    baseline = load_baseline()
    seed = int(suite_cfg.get("seed", 42))
    eval_common = suite_cfg["eval_common"]

    train_pool = list(rows(dataset_root / "train_pool_210.jsonl"))
    dataset_manifest = load(dataset_root / "dataset_manifest.json")
    require(
        dataset_manifest.get("leakage_checked") is True,
        "dataset_manifest의 leakage_checked가 참이어야 합니다.",
    )
    dev1_jsonl = dataset_root / "dev1_eval/dev.jsonl"
    dev_rows = list(rows(dev1_jsonl))
    dev_key_facts = load(dataset_root / "dev1_eval/dev_key_facts.json")
    p0_dev1_nothink = dataset_root / "baselines/p0_dev1_nothink.predictions.jsonl"
    c5_dev1_nothink = dataset_root / "baselines/c5_dev1_nothink.predictions.jsonl"
    p0_test200_nothink = dataset_root / "baselines/p0_test200_nothink.predictions.jsonl"
    test200_jsonl = dataset_root / "test200_eval/questions_with_messages.jsonl"
    test200_rows = list(rows(test200_jsonl))

    dev1_runs_root = out_root / "dev1_runs"
    test200_runs_root = out_root / "test200_runs"
    rollout_dir = out_root / "rollouts"
    b_dev1 = None if drive_backup_root is None else (drive_backup_root / "dev1_runs")
    b_test200 = (
        None if drive_backup_root is None else (drive_backup_root / "test200_runs")
    )
    b_roll = None if drive_backup_root is None else (drive_backup_root / "rollouts")

    # =========================================================================
    # Stage 1A + 1B: 무튜닝 P0 단일 적재로 Dev-1 기준선 및 학습용 Stage-1 <think> 추출
    # =========================================================================
    p0_dev1_id = "v11_base_p0_b512g"
    p0_dev1_dir = dev1_runs_root / p0_dev1_id
    need_p0_dev1 = not (
        (p0_dev1_dir / "predictions.jsonl").is_file()
        or (
            b_dev1 is not None and (b_dev1 / p0_dev1_id / "predictions.jsonl").is_file()
        )
    )
    rollout_targets_n = sum(1 for r in train_pool if r.get("needs_think_rollout"))
    need_rollout = not (
        (rollout_dir / "train_stage1_thinks.jsonl").is_file()
        or (b_roll is not None and (b_roll / "train_stage1_thinks.jsonl").is_file())
    )

    if need_p0_dev1 or need_rollout:
        print(
            "\n=== [Stage 1] 베이스 P0 적재: Dev-1(120) 기준선 + 학습용 <think> 추출 ==="
        )
        p0_model, p0_tok = _load_base_4bit_model(
            baseline, int(eval_common.get("max_seq_length", 11264))
        )
        p0_cfg = dict(eval_common)
        p0_cfg["run_id"] = p0_dev1_id
        p0_cfg["description"] = "무튜닝 P0 + think_budget=512 + answer=1024 + greedy"
        generate_v9_arm_predictions(
            model=p0_model,
            tokenizer=p0_tok,
            dev_rows=dev_rows,
            arm_cfg=p0_cfg,
            baseline=baseline,
            out_dir=p0_dev1_dir,
            seed_base=seed,
            drive_backup_dir=None if b_dev1 is None else (b_dev1 / p0_dev1_id),
        )
        rollout_map = rollout_train_stage1_thinks(
            model=p0_model,
            tokenizer=p0_tok,
            train_pool=train_pool,
            think_budget=int(suite_cfg["rollout_stage1"]["think_budget"]),
            out_dir=rollout_dir,
            seed_base=seed,
            drive_backup_dir=b_roll,
        )
        del p0_model, p0_tok
        gc.collect()
        torch.cuda.empty_cache()
    else:
        if b_dev1 is not None and not (p0_dev1_dir / "predictions.jsonl").is_file():
            shutil.copytree(b_dev1 / p0_dev1_id, p0_dev1_dir, dirs_exist_ok=True)
        rollout_map = rollout_train_stage1_thinks(
            model=None,
            tokenizer=None,
            train_pool=train_pool,
            think_budget=int(suite_cfg["rollout_stage1"]["think_budget"]),
            out_dir=rollout_dir,
            seed_base=seed,
            drive_backup_dir=b_roll,
        )
        print(
            f"[SKIP] Stage 1 완료본 복원 완료 (rollouts={len(rollout_map)}/{rollout_targets_n})"
        )

    if p0_dev1_nothink.is_file() and (p0_dev1_dir / "predictions.jsonl").is_file():
        p0_routed_id = "v11_base_p0_routed"
        synthesize_routed_predictions(
            dev_jsonl=dev1_jsonl,
            fast_preds_path=p0_dev1_nothink,
            think_preds_path=p0_dev1_dir / "predictions.jsonl",
            out_preds_path=dev1_runs_root / p0_routed_id / "predictions.jsonl",
            run_label=p0_routed_id,
        )
        if b_dev1 is not None:
            _sync_to_drive(dev1_runs_root / p0_routed_id, b_dev1 / p0_routed_id)

    # =========================================================================
    # Stage 2: 순수 SFT 4종(sft1, sft2, sft3, m1_soup) 순차 학습 및 Dev-1 추론
    # =========================================================================
    print("\n=== [Stage 2] 순수 SFT 4종 학습 및 Dev-1(120) 추론 ===")
    cand_ids: list[str] = []
    for cand_cfg in suite_cfg["sft_candidates"]:
        cand_ids.append(cand_cfg["run_id"])
        _train_and_eval_v11_candidate(
            cand_cfg=cand_cfg,
            eval_common=eval_common,
            train_pool=train_pool,
            rollout_map=rollout_map,
            dev_rows=dev_rows,
            dataset_manifest=dataset_manifest,
            out_root=dev1_runs_root,
            c5_dev1_nothink_path=c5_dev1_nothink,
            dev1_jsonl_path=dev1_jsonl,
            seed=seed,
            drive_backup_root=b_dev1,
        )

    dev1_latency = summarize_v9_runs(dev1_runs_root, baseline_run=p0_dev1_id)
    _save_overwrite(out_root / "v11_dev1_latency.json", dev1_latency)
    (out_root / "v11_dev1_latency.md").write_text(
        dev1_latency["markdown"], encoding="utf-8"
    )
    if drive_backup_root is not None and Path("/content/drive/MyDrive").exists():
        drive_backup_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            out_root / "v11_dev1_latency.json",
            drive_backup_root / "v11_dev1_latency.json",
        )
        shutil.copy2(
            out_root / "v11_dev1_latency.md",
            drive_backup_root / "v11_dev1_latency.md",
        )

    if skip_test200:
        return {"dev1_latency": dev1_latency, "test200_skipped": True}

    # =========================================================================
    # Stage 3: Dual-Track sft-test-200 추론 (3A 구Lock c5 -> 3B 우승 SFT -> 3C P0 기준선)
    # =========================================================================
    print("\n=== [Stage 3] Dual-Track sft-test-200 (200문항) 최종 추론 ===")
    t200_cfg = suite_cfg["test200_stage"]

    # 3A) 구 Lock 보험용: 기존 c5 어댑터 (thinking=false, greedy, max_new_tokens=1024)
    c5_t200_id = "test200_c5_nothink_greedy"
    c5_t200_dir = test200_runs_root / c5_t200_id
    if t200_cfg.get("run_c5_nothink", True):
        try:
            c5_adapter_dir = resolve_adapter_path(
                suite_cfg["incumbent_adapter"], drive_root=drive_root
            )
            _run_test200_arm(
                run_id=c5_t200_id,
                description="구 Lock 대비: 현행 c5 어댑터 + thinking=false + greedy (sft-test-200)",
                adapter_dir=c5_adapter_dir,
                arm_eval_cfg={
                    "thinking": False,
                    "do_sample": False,
                    "temperature": 0.0,
                    "max_new_tokens": 1024,
                    "max_seq_length": 8192,
                },
                test200_rows=test200_rows,
                out_dir=c5_t200_dir,
                seed=seed,
                drive_backup_dir=None
                if b_test200 is None
                else (b_test200 / c5_t200_id),
            )
        except FileNotFoundError as exc:
            print(
                f"[경고] Drive에서 c5 어댑터를 찾지 못해 Stage 3A를 건너뜁니다: {exc}"
            )

    # 3A 종료 시점에 다시 한 번 Drive의 공식 v11_winner_lock.json 도착 여부를 확인한다.
    lock_candidates = [out_root / "v11_winner_lock.json"]
    if drive_backup_root is not None:
        lock_candidates.insert(0, drive_backup_root / "v11_winner_lock.json")
        lock_candidates.insert(0, drive_backup_root.parent / "v11_winner_lock.json")

    elapsed_hours = (time.perf_counter() - t_global) / 3600.0
    allow_second = elapsed_hours < float(
        t200_cfg.get("max_elapsed_hours_for_second_finalist", 5.2)
    )
    winner_info = select_dev1_winners(
        runs_root=dev1_runs_root,
        candidate_ids=cand_ids,
        key_items=dev_key_facts,
        winner_lock_paths=lock_candidates,
        max_auto_finalists=int(t200_cfg.get("max_auto_finalists", 1)),
        close_margin_threshold=float(t200_cfg.get("close_margin_threshold", 1.0)),
        allow_second_finalist=allow_second,
    )
    _save_overwrite(out_root / "dev1_winner_selection.json", winner_info)
    if drive_backup_root is not None and Path("/content/drive/MyDrive").exists():
        shutil.copy2(
            out_root / "dev1_winner_selection.json",
            drive_backup_root / "dev1_winner_selection.json",
        )
    print(
        f"[Winner Selected] winners={winner_info['winners']} "
        f"(source={winner_info['selection_source']})"
    )

    # 3B) 신규 주력: 선정된 우승 SFT 어댑터 + b512 + greedy (+ 라우팅 합성)
    if t200_cfg.get("run_winner_b512g", True):
        for win_id in winner_info["winners"]:
            win_t200_id = f"test200_{win_id}_b512g"
            win_t200_dir = test200_runs_root / win_t200_id
            _run_test200_arm(
                run_id=win_t200_id,
                description=f"신규 설정 주력 SFT ({win_id}) + b512 + greedy (sft-test-200)",
                adapter_dir=dev1_runs_root / win_id / "adapter",
                arm_eval_cfg=eval_common,
                test200_rows=test200_rows,
                out_dir=win_t200_dir,
                seed=seed,
                drive_backup_dir=(
                    None if b_test200 is None else (b_test200 / win_t200_id)
                ),
            )
            if (c5_t200_dir / "predictions.jsonl").is_file() and (
                win_t200_dir / "predictions.jsonl"
            ).is_file():
                r_label = f"test200_{win_id}_routed"
                r_dir = test200_runs_root / r_label
                synthesize_routed_predictions(
                    dev_jsonl=test200_jsonl,
                    fast_preds_path=c5_t200_dir / "predictions.jsonl",
                    think_preds_path=win_t200_dir / "predictions.jsonl",
                    out_preds_path=r_dir / "predictions.jsonl",
                    run_label=r_label,
                )
                if b_test200 is not None:
                    _sync_to_drive(r_dir, b_test200 / r_label)

    # 3C) 신규 기준선: 무튜닝 P0 + b512 + greedy (+ 라우팅 합성)
    if t200_cfg.get("run_p0_b512g", True):
        p0_t200_id = "test200_p0_b512g"
        p0_t200_dir = test200_runs_root / p0_t200_id
        _run_test200_arm(
            run_id=p0_t200_id,
            description="신규 설정 기준선: 무튜닝 P0 + b512 + greedy (sft-test-200)",
            adapter_dir=None,
            arm_eval_cfg=eval_common,
            test200_rows=test200_rows,
            out_dir=p0_t200_dir,
            seed=seed,
            drive_backup_dir=None if b_test200 is None else (b_test200 / p0_t200_id),
        )
        if (
            p0_test200_nothink.is_file()
            and (p0_t200_dir / "predictions.jsonl").is_file()
        ):
            p0_r_id = "test200_p0_routed"
            p0_r_dir = test200_runs_root / p0_r_id
            synthesize_routed_predictions(
                dev_jsonl=test200_jsonl,
                fast_preds_path=p0_test200_nothink,
                think_preds_path=p0_t200_dir / "predictions.jsonl",
                out_preds_path=p0_r_dir / "predictions.jsonl",
                run_label=p0_r_id,
            )
            if b_test200 is not None:
                _sync_to_drive(p0_r_dir, b_test200 / p0_r_id)

    test200_latency = summarize_v9_runs(test200_runs_root, baseline_run=c5_t200_id)
    total_hours = round((time.perf_counter() - t_global) / 3600.0, 2)
    final_summary = {
        "suite_id": suite_cfg["suite_id"],
        "total_hours": total_hours,
        "winner_selection": winner_info,
        "dev1_latency": dev1_latency,
        "test200_latency": test200_latency,
    }
    _save_overwrite(out_root / "v11_overnight_summary.json", final_summary)
    (out_root / "v11_test200_latency.md").write_text(
        test200_latency["markdown"], encoding="utf-8"
    )
    if drive_backup_root is not None and Path("/content/drive/MyDrive").exists():
        for fname in ("v11_overnight_summary.json", "v11_test200_latency.md"):
            shutil.copy2(out_root / fname, drive_backup_root / fname)

    print(f"\n=== [ALL DONE] v11 야간 통합 실험 완료 (총 {total_hours}시간) ===")
    print(dev1_latency["markdown"])
    print(test200_latency["markdown"])
    return final_summary


def main() -> None:
    """명령줄 진입점: v11 야간 전체 파이프라인을 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite-config",
        type=Path,
        default=PIPELINE_DIR / "configs/v11_final_suite.json",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=V11_DEFAULT_OUT / "datasets",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=V11_DEFAULT_OUT / "runs",
    )
    parser.add_argument("--drive-backup-root", type=Path, default=None)
    parser.add_argument(
        "--drive-root", type=Path, default=Path("/content/drive/MyDrive")
    )
    parser.add_argument("--skip-test200", action="store_true")
    args = parser.parse_args()
    run_v11_overnight_pipeline(
        suite_config_path=args.suite_config,
        dataset_root=args.dataset_root,
        out_root=args.out_root,
        drive_backup_root=args.drive_backup_root,
        drive_root=args.drive_root,
        skip_test200=args.skip_test200,
    )


if __name__ == "__main__":
    main()
