"""v13_final Strict P0 Lock RunPod 멀티 GPU 병렬 학습·가드레일 선별·봉인 Test200 실행기."""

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

from build_v13_final import has_ungrounded_company_prefix  # noqa: E402
from src.baseline import load_baseline  # noqa: E402
from src.evaluation import load, require, rows, text_hash  # noqa: E402
from train_eval import encode_example  # noqa: E402

V13_DEFAULT_SUITE = PIPELINE_DIR / "configs/v13_runpod_final_suite.json"
V13_DEFAULT_DATASET_ROOT = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v13_final/datasets"
)
V13_DEFAULT_OUT_ROOT = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v13_final/runs"

_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]{2,}")


def checkpoint_run_id(
    arm_run_id: str, eval_epoch: float, eval_epochs: list[float]
) -> str:
    """단일 에폭 후보는 원래 run_id를, 다중 에폭 후보는 _epXX 접미 ID를 반환한다."""
    if len(eval_epochs) <= 1:
        return arm_run_id
    return f"{arm_run_id}_ep{int(round(eval_epoch * 10))}"


def parent_arm_id(run_id: str) -> str:
    """체크포인트 ID에서 소속 학습 축(arm) ID를 추출한다."""
    return re.sub(r"_ep\d+$", "", str(run_id))


def resolve_mode_candidates(
    suite: dict[str, Any], mode: str
) -> tuple[list[dict[str, Any]], int]:
    """실행 모드(balanced/full/budget)에 따른 활성 Arm 목록과 최종 상위 K를 반환한다."""
    modes = suite.get("modes") or {}
    require(mode in modes, f"알 수 없는 실행 모드: {mode} (허용: {sorted(modes)})")
    mcfg = modes[mode]
    allowed = list(mcfg["arms"])
    overrides = mcfg.get("eval_epochs_override") or {}
    cand_map = {c["run_id"]: c for c in suite["sft_candidates"]}

    selected: list[dict[str, Any]] = []
    for arm_id in allowed:
        require(
            arm_id in cand_map, f"모드 '{mode}'의 Arm '{arm_id}'가 정의되지 않았습니다."
        )
        item = json.loads(json.dumps(cand_map[arm_id]))
        if arm_id in overrides:
            item["training"]["eval_epochs"] = [float(x) for x in overrides[arm_id]]
        selected.append(item)
    return selected, int(mcfg.get("top_k_final", 4))


def detect_repetition_loop(text: str) -> bool:
    """출력 답변에 동일 문장/구절 3회 이상 반복 루프가 발생했는지 감지한다."""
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


def _score_single_fact_proxy(answer: str, fact: Any) -> float:
    """단일 필수 사실(문자열 또는 딕셔너리)의 답변 내 재현 점수를 결정론적으로 계산한다."""
    fact_text = (
        fact.get("expect") or fact.get("text") or ""
        if isinstance(fact, dict)
        else str(fact or "")
    )
    if not fact_text.strip() or not answer.strip():
        return 0.0
    ans_compact = answer.replace(",", "")
    nums = [n.replace(",", "") for n in _NUM_RE.findall(fact_text)]
    words = [w.lower() for w in _WORD_RE.findall(fact_text) if not w.isdigit()]

    num_score = None
    if nums:
        hits = sum(1 for n in nums if n in ans_compact)
        num_score = hits / len(nums)

    word_score = None
    if words:
        ans_low = answer.lower()
        hits = sum(1 for w in words if w in ans_low)
        word_score = hits / len(words)

    if num_score is not None and word_score is not None:
        return 0.65 * num_score + 0.35 * word_score
    if num_score is not None:
        return num_score
    if word_score is not None:
        return word_score
    return 0.0


def summarize_predictions_telemetry(
    pred_rows: list[dict[str, Any]], run_id: str
) -> dict[str, Any]:
    """추론 결과에서 지연시간·토큰·잘림·반복·<think> 유출 텔레메트리를 집계한다."""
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
        "median_generated_tokens": round(float(statistics.median(gen_toks)), 1),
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


def _extract_facts_list(key_entry: Any) -> list[Any]:
    """answer-key 항목에서 필수 사실 목록을 일관되게 추출한다."""
    if isinstance(key_entry, list):
        return key_entry
    if isinstance(key_entry, dict):
        for k in ("required_facts", "facts", "must_include"):
            val = key_entry.get(k)
            if isinstance(val, list):
                return val
    return []


def rank_candidates_with_guardrail(
    *,
    pred_map: dict[str, list[dict[str, Any]]],
    eval_meta_map: dict[int, dict[str, Any]],
    key_facts_map: dict[int, Any],
    guardrail_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """프록시 재현율에 길이 팽창·지문 미기재 회사명 서두·잘림/반복 가드레일을 결합해 순위를 매긴다."""
    base_tok = float(guardrail_cfg.get("baseline_dev1_mean_tokens", 141.0))
    soft_ratio = float(guardrail_cfg.get("max_token_ratio_soft", 1.35))
    hard_ratio = float(guardrail_cfg.get("max_token_ratio_hard", 1.65))
    len_weight = float(guardrail_cfg.get("length_penalty_weight", 0.08))
    comp_weight = float(guardrail_cfg.get("ungrounded_company_penalty", 0.04))

    rankings: list[dict[str, Any]] = []
    for rid, pred_rows in pred_map.items():
        if not pred_rows:
            continue
        raw_sum = 0.0
        full_hits = 0
        ungrounded_comp_cnt = 0
        for rec in pred_rows:
            qid = int(rec["question_id"])
            ans = str(rec.get("answer") or "").strip()
            meta = eval_meta_map.get(qid, {})

            if meta and not meta.get("company_in_context", True):
                if has_ungrounded_company_prefix(
                    ans, company=str(meta.get("company", "")), context=""
                ):
                    ungrounded_comp_cnt += 1

            q_sc = 0.0
            if ans:
                facts = _extract_facts_list(key_facts_map.get(qid))
                if not facts:
                    q_sc = 1.0
                else:
                    q_sc = sum(_score_single_fact_proxy(ans, f) for f in facts) / len(
                        facts
                    )
            if rec.get("finish_reason") == "length":
                q_sc -= 0.25
            if _THINK_TAG_RE.search(ans):
                q_sc -= 0.5
            if detect_repetition_loop(ans):
                q_sc -= 1.0
            raw_sum += q_sc
            if q_sc >= 0.92:
                full_hits += 1

        n = len(pred_rows)
        tel = summarize_predictions_telemetry(pred_rows, rid)
        proxy_mean = raw_sum / n
        mean_tok = float(tel.get("mean_generated_tokens", base_tok))
        tok_ratio = mean_tok / max(1.0, base_tok)

        # 길이 팽창 페널티: soft 초과 시 완만 감점, hard 초과 시 2배 감점
        len_pen = 0.0
        if tok_ratio > soft_ratio:
            len_pen += len_weight * (tok_ratio - soft_ratio)
        if tok_ratio > hard_ratio:
            len_pen += len_weight * (tok_ratio - hard_ratio)

        # 지문 미기재 회사명 서두 페널티
        comp_rate = ungrounded_comp_cnt / n
        comp_pen = comp_weight * comp_rate * 5.0

        guardrail_score = proxy_mean - len_pen - comp_pen
        rankings.append(
            {
                "run_id": rid,
                "parent_arm": parent_arm_id(rid),
                "evaluated_count": n,
                "guardrail_score": round(guardrail_score, 5),
                "proxy_mean": round(proxy_mean, 5),
                "proxy_full_hits": full_hits,
                "mean_generated_tokens": round(mean_tok, 1),
                "token_ratio_vs_p0": round(tok_ratio, 3),
                "ungrounded_company_count": ungrounded_comp_cnt,
                "length_penalty": round(len_pen, 5),
                "company_penalty": round(comp_pen, 5),
                "empty_count": int(tel["empty_count"]),
                "length_trunc_count": int(tel["length_trunc_count"]),
                "repeat_loop_count": int(tel["repeat_loop_count"]),
                "think_leak_count": int(tel["think_leak_count"]),
                "mean_elapsed_sec": float(tel["mean_elapsed_sec"]),
                "p95_elapsed_sec": float(tel["p95_elapsed_sec"]),
            }
        )

    rankings.sort(
        key=lambda x: (
            x["guardrail_score"],
            x["proxy_full_hits"],
            -x["ungrounded_company_count"],
            -x["empty_count"],
            -x["repeat_loop_count"],
            -x["think_leak_count"],
            -x["length_trunc_count"],
        ),
        reverse=True,
    )
    return rankings


def select_distinct_top_k(rankings: list[dict[str, Any]], top_k: int) -> list[str]:
    """가드레일 순위에서 서로 다른 학습 축(parent_arm)을 우선해 상위 K개를 고른다."""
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


def merge_lora_adapters_svd(
    adapter_dirs: list[Path],
    weights: list[float],
    out_dir: Path,
) -> dict[str, Any]:
    """복수 LoRA 어댑터의 실효 델타(B@A)를 가중 합산해 SVD 재분해로 새 LoRA 어댑터를 생성한다."""
    import torch
    from safetensors.torch import load_file, save_file

    require(
        len(adapter_dirs) == len(weights) and len(adapter_dirs) >= 2,
        "어댑터 2개 이상 필요",
    )
    w_sum = sum(weights)
    norm_w = [float(w) / w_sum for w in weights]

    cfgs = [load(d / "adapter_config.json") for d in adapter_dirs]
    states = [load_file(str(d / "adapter_model.safetensors")) for d in adapter_dirs]

    # 출력 랭크는 입력 어댑터 중 최대 r(<=16)을 사용한다.
    out_r = max(int(c["r"]) for c in cfgs)
    require(out_r <= 16, f"팀 Lock 위반: Soup 출력 rank {out_r} > 16")
    out_alpha = out_r * 2
    out_scale = float(out_alpha) / float(out_r)

    a_keys = sorted(k for k in states[0] if ".lora_A." in k)
    merged_state: dict[str, torch.Tensor] = {}

    for a_key in a_keys:
        b_key = a_key.replace(".lora_A.", ".lora_B.")
        b_parts: list[torch.Tensor] = []
        a_parts: list[torch.Tensor] = []
        orig_dtype = states[0][a_key].dtype

        for st, cfg, w in zip(states, cfgs, norm_w):
            if a_key not in st or b_key not in st:
                continue
            coeff = math.sqrt((float(cfg["lora_alpha"]) / float(cfg["r"])) * w)
            a_parts.append(st[a_key].to(torch.float32) * coeff)
            b_parts.append(st[b_key].to(torch.float32) * coeff)

        require(bool(b_parts), f"병합 대상 텐서 누락: {a_key}")
        # 저랭크 QR-SVD: [m, 2r]와 [2r, n]의 QR 분해 후 [2r, 2r] 소행렬만 SVD해 전체 SVD와 100% 동일한 결과를 수천 배 빠르게 계산한다.
        b_cat = torch.cat(b_parts, dim=1)
        a_cat = torch.cat(a_parts, dim=0)
        q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
        q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
        u_m, s, vh_m = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
        k = min(out_r, int(s.shape[0]))
        s_sqrt = torch.sqrt(torch.clamp(s[:k], min=0.0) / out_scale)
        b_new = ((q_b @ u_m[:, :k]) * s_sqrt.unsqueeze(0)).to(orig_dtype)
        a_new = (s_sqrt.unsqueeze(1) * (vh_m[:k, :] @ q_a.T)).to(orig_dtype)

        if k < out_r:
            b_pad = torch.zeros((b_new.shape[0], out_r), dtype=orig_dtype)
            a_pad = torch.zeros((out_r, a_new.shape[1]), dtype=orig_dtype)
            b_pad[:, :k] = b_new
            a_pad[:k, :] = a_new
            b_new, a_new = b_pad, a_pad

        merged_state[a_key] = a_new.contiguous()
        merged_state[b_key] = b_new.contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_state, str(out_dir / "adapter_model.safetensors"))

    out_cfg = json.loads(json.dumps(cfgs[0]))
    out_cfg["r"] = out_r
    out_cfg["lora_alpha"] = out_alpha
    (out_dir / "adapter_config.json").write_text(
        json.dumps(out_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for tok_name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        src_tok = adapter_dirs[0] / tok_name
        if src_tok.is_file():
            shutil.copy2(src_tok, out_dir / tok_name)

    return {
        "out_dir": str(out_dir),
        "sources": [str(d) for d in adapter_dirs],
        "weights": norm_w,
        "out_r": out_r,
        "out_alpha": out_alpha,
        "merged_pairs": len(a_keys),
    }


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    """딕셔너리 목록을 UTF-8 JSONL 파일로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def _save_json(path: Path, payload: Any) -> None:
    """JSON 파일을 UTF-8 포맷으로 덮어쓴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_base_4bit_model(
    baseline: dict[str, Any], max_seq_length: int
) -> tuple[Any, Any]:
    """고정 베이스 모델(Qwen3-14B 4-bit NF4 BF16)을 단일 현재 CUDA 장치에 로드한다."""
    from unsloth import FastLanguageModel
    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )
    return model, tokenizer


def run_p0_greedy_inference(
    *,
    model: Any,
    tokenizer: Any,
    input_rows: list[dict[str, Any]],
    baseline: dict[str, Any],
    run_label: str,
    out_dir: Path,
    pred_filename: str = "predictions.jsonl",
    flush_every: int = 15,
) -> list[dict[str, Any]]:
    """Strict P0+greedy+thinking=False Lock으로 추론하고 중단 재개를 지원한다."""
    from unsloth import FastLanguageModel
    import torch

    gen = baseline["generation"]
    require(gen["thinking"] is False, "Lock 위반: thinking=False여야 합니다.")
    require(gen["do_sample"] is False, "Lock 위반: greedy(do_sample=False)여야 합니다.")

    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / pred_filename
    partial_path = out_dir / f"{Path(pred_filename).stem}.partial.jsonl"

    expected_ids = [int(r["question_id"]) for r in input_rows]
    expected_set = set(expected_ids)

    if final_path.is_file():
        existing = list(rows(final_path))
        if (
            len(existing) == len(input_rows)
            and {int(r["question_id"]) for r in existing} == expected_set
        ):
            print(
                f"[v13] 기존 추론 완료본 재사용: {final_path} ({len(existing)}건)",
                flush=True,
            )
            return existing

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
        f"[v13] 추론 시작: {run_label} -> {pred_filename} "
        f"(기완료 {len(done_map)}/{len(input_rows)}건)",
        flush=True,
    )

    processed = 0
    with torch.inference_mode():
        for rec in input_rows:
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

            processed += 1
            if processed % flush_every == 0:
                torch.cuda.empty_cache()
                print(
                    f"  [v13] {run_label} 진행 {len(done_map)}/{len(input_rows)} "
                    f"(최근 {elapsed:.1f}s, tok={len(out_ids)})",
                    flush=True,
                )

    ordered = [done_map[qid] for qid in expected_ids]
    _write_jsonl(final_path, ordered)
    tel = summarize_predictions_telemetry(ordered, run_label)
    _save_json(out_dir / f"{Path(pred_filename).stem}_telemetry.json", tel)
    print(
        f"[v13] 추론 완료: {run_label} ({pred_filename}) | "
        f"평균 {tel['mean_elapsed_sec']}s · 토큰 {tel['mean_generated_tokens']} | "
        f"잘림 {tel['length_trunc_count']} · 반복 {tel['repeat_loop_count']}",
        flush=True,
    )
    return ordered


def _eval_saved_adapter(
    *,
    baseline: dict[str, Any],
    max_seq_length: int,
    adapter_dir: Path,
    input_rows: list[dict[str, Any]],
    run_label: str,
    out_dir: Path,
    pred_filename: str,
) -> list[dict[str, Any]]:
    """저장된 LoRA 어댑터를 베이스 모델에 장착해 지정 분할을 추론한다."""
    from unsloth import FastLanguageModel  # noqa: F401
    import torch
    from peft import PeftModel

    final_path = out_dir / pred_filename
    expected_set = {int(r["question_id"]) for r in input_rows}
    if final_path.is_file():
        existing = list(rows(final_path))
        if (
            len(existing) == len(input_rows)
            and {int(r["question_id"]) for r in existing} == expected_set
        ):
            print(f"[v13] 기존 추론 재사용(로드 생략): {final_path}", flush=True)
            return existing

    base_model, tokenizer = _load_base_4bit_model(baseline, max_seq_length)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    preds = run_p0_greedy_inference(
        model=model,
        tokenizer=tokenizer,
        input_rows=input_rows,
        baseline=baseline,
        run_label=run_label,
        out_dir=out_dir,
        pred_filename=pred_filename,
    )
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return preds


def _completion_slice_logits(
    model: Any, input_t: Any, comp_start: int, comp_end: int
) -> Any:
    """24GB GPU OOM 방지를 위해 완성부 토큰 구간만 슬라이스해 lm_head 로짓을 계산한다."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    lm_head = getattr(base, "lm_head", None)
    require(lm_head is not None, "lm_head를 찾을 수 없습니다.")

    attn_t = input_t.new_ones(input_t.shape)
    out = inner(input_ids=input_t, attention_mask=attn_t, use_cache=False)
    hidden = out.last_hidden_state
    # 다음 토큰 예측 로짓 위치: [comp_start - 1, comp_end - 1)
    sliced = hidden[:, comp_start - 1 : comp_end - 1, :]
    return lm_head(sliced)


def train_and_eval_arm(
    *,
    cand_cfg: dict[str, Any],
    baseline: dict[str, Any],
    train_rows: list[dict[str, Any]],
    dev1_rows: list[dict[str, Any]],
    dev1_runs_root: Path,
    seed: int,
) -> list[str]:
    """단일 학습 축(Arm)을 학습하고 지정된 에폭 체크포인트를 저장 및 Dev-1 추론한다."""
    from unsloth import FastLanguageModel
    import torch
    import torch.nn.functional as F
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
    all_done = all(
        (dev1_runs_root / cid / "adapter/adapter_model.safetensors").is_file()
        for cid in ckpt_ids
    )
    if all_done:
        print(
            f"[v13] {arm_id} 어댑터 기완료 -> Dev-1 추론만 검증/재개: {ckpt_ids}",
            flush=True,
        )
        for cid in ckpt_ids:
            _eval_saved_adapter(
                baseline=baseline,
                max_seq_length=max_seq,
                adapter_dir=dev1_runs_root / cid / "adapter",
                input_rows=dev1_rows,
                run_label=cid,
                out_dir=dev1_runs_root / cid,
                pred_filename="predictions.jsonl",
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
    loss_reduction = str(tcfg.get("loss_reduction", "token_mean"))

    schedule_examples: list[tuple[list[int], list[int], int]] = []
    for ep_idx in range(int(math.ceil(num_epochs))):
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
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    print(
        f"[v13] 학습 시작: {arm_id} | ds={cand_cfg['dataset_name']}({n_samples}건) | "
        f"ep={num_epochs} ({total_steps} steps) | r={lcfg['r']}/α={lcfg['lora_alpha']} | "
        f"lr={tcfg['learning_rate']} | {loss_reduction} | kl={kl_beta}",
        flush=True,
    )

    t_start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    step_logs: list[dict[str, Any]] = []
    global_step = 0
    buf: list[tuple[list[int], list[int]]] = []
    saved_ckpts: list[str] = []

    def _comp_span(labels: list[int]) -> tuple[int, int]:
        start = next(i for i, v in enumerate(labels) if v != -100)
        return start, len(labels)

    def _optimizer_step(
        batch_items: list[tuple[list[int], list[int]]], seen: int
    ) -> None:
        nonlocal global_step
        if not batch_items:
            return
        if kl_beta <= 0.0:
            # Unsloth fused CE 커널 경로: token_mean도 comp_len/total_comp_tok 가중으로 OOM 없이 정확 구현
            spans = [_comp_span(lb) for _, lb in batch_items]
            comp_lens = [e - s for s, e in spans]
            total_tok = max(1, sum(comp_lens))
            denom_n = float(len(batch_items))
            ce_vals: list[float] = []
            for (in_ids, labels), c_len in zip(batch_items, comp_lens):
                input_t = torch.tensor([in_ids], dtype=torch.long, device="cuda")
                attn_t = torch.ones_like(input_t)
                label_t = torch.tensor([labels], dtype=torch.long, device="cuda")
                out = model(
                    input_ids=input_t,
                    attention_mask=attn_t,
                    labels=label_t,
                    use_cache=False,
                )
                weight = (
                    float(c_len) / float(total_tok)
                    if loss_reduction == "token_mean"
                    else (1.0 / denom_n)
                )
                loss = out.loss * weight
                loss.backward()
                ce_vals.append(float(out.loss.detach().cpu()) * weight)
                del input_t, attn_t, label_t, out, loss
            step_loss = sum(ce_vals)
            step_kl = 0.0
        else:
            # 24GB GPU 안전 KL 앵커 경로: 완성부 슬라이스만 lm_head로 계산한다.
            spans = [_comp_span(lb) for _, lb in batch_items]
            total_tok = max(1, sum(e - s for s, e in spans))
            ce_total = 0.0
            kl_total = 0.0
            for (in_ids, labels), (c_start, c_end) in zip(batch_items, spans):
                input_t = torch.tensor([in_ids], dtype=torch.long, device="cuda")
                target_t = torch.tensor(
                    labels[c_start:c_end], dtype=torch.long, device="cuda"
                )
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = _completion_slice_logits(
                        model, input_t, c_start, c_end
                    ).to(torch.float32)
                    ref_logp = F.log_softmax(ref_logits, dim=-1)
                    ref_p = ref_logp.exp()
                    del ref_logits

                pi_logits = _completion_slice_logits(model, input_t, c_start, c_end).to(
                    torch.float32
                )
                pi_logp = F.log_softmax(pi_logits, dim=-1)
                ce_sum = F.nll_loss(pi_logp.squeeze(0), target_t, reduction="sum")
                kl_sum = (ref_p * (ref_logp - pi_logp)).sum()
                obj = (ce_sum + kl_beta * kl_sum) / float(total_tok)
                obj.backward()
                ce_total += float(ce_sum.detach().cpu())
                kl_total += float(kl_sum.detach().cpu())
                del (
                    input_t,
                    target_t,
                    ref_logp,
                    ref_p,
                    pi_logits,
                    pi_logp,
                    ce_sum,
                    kl_sum,
                    obj,
                )
            step_loss = ce_total / float(total_tok)
            step_kl = kl_total / float(total_tok)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        if global_step % 5 == 0 or global_step == total_steps or seen in milestones:
            cur_lr = float(scheduler.get_last_lr()[0])
            rec_log = {
                "step": global_step,
                "epoch": round(seen / n_samples, 3),
                "loss": round(step_loss, 5),
                "kl": round(step_kl, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": cur_lr,
            }
            step_logs.append(rec_log)
            print(
                f"  [v13] {arm_id} step={global_step}/{total_steps} ep={rec_log['epoch']:.2f} "
                f"loss={step_loss:.4f} kl={step_kl:.4f} gnorm={grad_norm:.3f} lr={cur_lr:.2e}",
                flush=True,
            )

    for ex_idx, (in_ids, labels, _) in enumerate(schedule_examples, start=1):
        buf.append((in_ids, labels))
        hit = ex_idx in milestones
        if len(buf) >= grad_accum or ex_idx == total_examples or hit:
            _optimizer_step(buf, ex_idx)
            buf.clear()

        if hit:
            ep_val, ckpt_id = milestones[ex_idx]
            cdir = dev1_runs_root / ckpt_id
            ad_dir = cdir / "adapter"
            ad_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ad_dir))
            tokenizer.save_pretrained(str(ad_dir))
            elapsed = round(time.perf_counter() - t_start, 2)
            _save_json(
                cdir / "train_summary.json",
                {
                    "run_id": ckpt_id,
                    "parent_arm": arm_id,
                    "dataset_name": cand_cfg["dataset_name"],
                    "num_examples": n_samples,
                    "saved_at_epoch": ep_val,
                    "global_step": global_step,
                    "train_elapsed_sec": elapsed,
                    "lora": lcfg,
                    "training": tcfg,
                    "log_history": step_logs,
                },
            )
            print(
                f"[v13] 체크포인트 저장: {ckpt_id} (ep={ep_val}, {elapsed / 60:.1f}분)",
                flush=True,
            )
            saved_ckpts.append(ckpt_id)

    del optimizer, scheduler, model
    gc.collect()
    torch.cuda.empty_cache()

    for ckpt_id in saved_ckpts:
        _eval_saved_adapter(
            baseline=baseline,
            max_seq_length=max_seq,
            adapter_dir=dev1_runs_root / ckpt_id / "adapter",
            input_rows=dev1_rows,
            run_label=ckpt_id,
            out_dir=dev1_runs_root / ckpt_id,
            pred_filename="predictions.jsonl",
        )
    return saved_ckpts


def _format_rankings_md(title: str, rankings: list[dict[str, Any]]) -> str:
    """가드레일 순위 표를 마크다운 문자열로 렌더링한다."""
    lines = [
        f"# {title}",
        "",
        "| 순위 | Run ID | Guardrail | Proxy평균 | 완전근접 | 평균토큰(비율) | 회사명환각 | 잘림 | 반복 |",
        "| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for i, r in enumerate(rankings, start=1):
        lines.append(
            f"| {i} | `{r['run_id']}` | **{r['guardrail_score']:.5f}** | "
            f"{r['proxy_mean']:.5f} | {r['proxy_full_hits']} | "
            f"{r['mean_generated_tokens']} ({r['token_ratio_vs_p0']:.2f}x) | "
            f"{r['ungrounded_company_count']} | {r['length_trunc_count']} | "
            f"{r['repeat_loop_count']} |"
        )
    return "\n".join(lines) + "\n"


def _load_split_meta_and_keys(
    dataset_root: Path, split_dir: str, filename: str
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[int, Any]]:
    """지정 Dev 분할의 추론 입력 행, 문항 메타, 프록시 키를 읽어 반환한다."""
    eval_rows = list(rows(dataset_root / split_dir / filename))
    meta_map = {int(r["question_id"]): r for r in eval_rows}
    kf_path = dataset_root / split_dir / "dev_key_facts.json"
    kf_raw = load(kf_path) if kf_path.is_file() else {}
    if isinstance(kf_raw, list):
        kf_map = {
            int(item["question_id"]): item for item in kf_raw if "question_id" in item
        }
    else:
        kf_map = {int(k): v for k, v in kf_raw.items()}
    return eval_rows, meta_map, kf_map


def run_stage_soup_and_shortlist(
    *,
    suite: dict[str, Any],
    mode: str,
    baseline: dict[str, Any],
    dataset_root: Path,
    out_root: Path,
    skip_soup_eval: bool = False,
) -> list[str]:
    """Dev-1 가드레일 1차 순위 산출 -> Top-2 SVD LoRA Soup 생성/평가 -> 상위 K개 최종 리스트 확정."""
    _, top_k = resolve_mode_candidates(suite, mode)
    dev1_rows, dev1_meta, dev1_keys = _load_split_meta_and_keys(
        dataset_root, "dev1_eval", "dev.jsonl"
    )
    dev1_runs_root = out_root / "dev1_runs"

    def _collect_dev1_preds() -> dict[str, list[dict[str, Any]]]:
        pmap: dict[str, list[dict[str, Any]]] = {}
        if not dev1_runs_root.is_dir():
            return pmap
        for sub in sorted(dev1_runs_root.iterdir()):
            pred_fp = sub / "predictions.jsonl"
            if sub.is_dir() and pred_fp.is_file():
                pmap[sub.name] = list(rows(pred_fp))
        return pmap

    pre_preds = _collect_dev1_preds()
    pre_rankings = rank_candidates_with_guardrail(
        pred_map=pre_preds,
        eval_meta_map=dev1_meta,
        key_facts_map=dev1_keys,
        guardrail_cfg=suite["guardrail"],
    )
    _save_json(out_root / "dev1_pre_soup_rankings.json", pre_rankings)

    # 서로 다른 학습 축 상위 2개로 SVD LoRA Soup(0.5/0.5) 생성
    soup_id = "v13_m1_soup_top2"
    soup_sources = select_distinct_top_k(
        [r for r in pre_rankings if r["run_id"] != soup_id], top_k=2
    )
    if (
        len(soup_sources) == 2
        and not (
            dev1_runs_root / soup_id / "adapter/adapter_model.safetensors"
        ).is_file()
    ):
        merge_info = merge_lora_adapters_svd(
            [dev1_runs_root / s / "adapter" for s in soup_sources],
            [0.5, 0.5],
            dev1_runs_root / soup_id / "adapter",
        )
        _save_json(dev1_runs_root / soup_id / "merge_summary.json", merge_info)
        print(
            f"[v13] Top-2 SVD LoRA Soup 생성 완료: {soup_sources} -> {soup_id}",
            flush=True,
        )

    if (
        not skip_soup_eval
        and (dev1_runs_root / soup_id / "adapter/adapter_model.safetensors").is_file()
    ):
        _eval_saved_adapter(
            baseline=baseline,
            max_seq_length=int(baseline["generation"]["sequence_budget"]),
            adapter_dir=dev1_runs_root / soup_id / "adapter",
            input_rows=dev1_rows,
            run_label=soup_id,
            out_dir=dev1_runs_root / soup_id,
            pred_filename="predictions.jsonl",
        )

    all_preds = _collect_dev1_preds()
    final_dev1_rankings = rank_candidates_with_guardrail(
        pred_map=all_preds,
        eval_meta_map=dev1_meta,
        key_facts_map=dev1_keys,
        guardrail_cfg=suite["guardrail"],
    )
    _save_json(out_root / "dev1_guardrail_rankings.json", final_dev1_rankings)
    (out_root / "v13_dev1_summary.md").write_text(
        _format_rankings_md("v13 Dev-1 (120) 가드레일 순위", final_dev1_rankings),
        encoding="utf-8",
    )

    shortlist = select_distinct_top_k(final_dev1_rankings, top_k=top_k)
    _save_json(
        out_root / "v13_shortlist.json",
        {
            "suite_id": suite["suite_id"],
            "mode": mode,
            "top_k": top_k,
            "shortlist_run_ids": shortlist,
            "note": "상위 K개 후보는 Dev-2(60) 및 봉인된 Test-200 추론 대상입니다. 최종 승자 1개는 로컬 pure_llm 6-anchor Judge로 Dev 채점 후 동결하세요.",
        },
    )
    print(f"[v13] 가드레일 상위 {len(shortlist)}개 압축 완료: {shortlist}", flush=True)
    return shortlist


def run_stage_finalize_summary(
    *,
    suite: dict[str, Any],
    dataset_root: Path,
    out_root: Path,
) -> None:
    """Dev-2(60) 가드레일 요약 및 전체 실행 메타데이터 리포트를 생성한다."""
    _, dev2_meta, dev2_keys = _load_split_meta_and_keys(
        dataset_root, "dev2_eval", "dev.jsonl"
    )
    dev2_runs_root = out_root / "dev2_runs"
    dev2_preds: dict[str, list[dict[str, Any]]] = {}
    if dev2_runs_root.is_dir():
        for sub in sorted(dev2_runs_root.iterdir()):
            pred_fp = sub / "predictions.jsonl"
            if sub.is_dir() and pred_fp.is_file():
                dev2_preds[sub.name] = list(rows(pred_fp))

    dev2_rankings = rank_candidates_with_guardrail(
        pred_map=dev2_preds,
        eval_meta_map=dev2_meta,
        key_facts_map=dev2_keys,
        guardrail_cfg=suite["guardrail"],
    )
    _save_json(out_root / "dev2_guardrail_rankings.json", dev2_rankings)
    (out_root / "v13_dev2_summary.md").write_text(
        _format_rankings_md("v13 Dev-2 (60) 홀드아웃 가드레일 순위", dev2_rankings),
        encoding="utf-8",
    )

    sealed_dir = out_root / "sealed_test200"
    sealed_runs = (
        sorted(
            p.name for p in sealed_dir.iterdir() if (p / "predictions.jsonl").is_file()
        )
        if sealed_dir.is_dir()
        else []
    )
    _save_json(
        out_root / "v13_runpod_summary.json",
        {
            "suite_id": suite["suite_id"],
            "dev1_rankings_path": str(out_root / "dev1_guardrail_rankings.json"),
            "dev2_rankings_path": str(out_root / "dev2_guardrail_rankings.json"),
            "sealed_test200_runs": sealed_runs,
        },
    )
    print(
        f"[v13] 최종 요약 저장 완료 | 봉인 Test-200 준비 완료: {sealed_runs}",
        flush=True,
    )


def main() -> None:
    """CLI 진입점: 멀티 GPU 워커 단건 실행 또는 전체 통합 파이프라인을 수행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-config", type=Path, default=V13_DEFAULT_SUITE)
    parser.add_argument("--dataset-root", type=Path, default=V13_DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-root", type=Path, default=V13_DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--mode",
        choices=("balanced", "full", "budget"),
        default="balanced",
    )
    parser.add_argument("--only-arm", type=str, default=None)
    parser.add_argument(
        "--stage",
        choices=("all", "soup", "eval-dev2", "eval-test200", "summary"),
        default="all",
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--skip-test200", action="store_true")
    args = parser.parse_args()

    suite = load(args.suite_config)
    baseline = load_baseline()
    seed = int(suite.get("seed", 42))
    candidates, _ = resolve_mode_candidates(suite, args.mode)
    dev1_rows = list(rows(args.dataset_root / "dev1_eval/dev.jsonl"))

    if args.only_arm:
        matched = [c for c in candidates if c["run_id"] == args.only_arm]
        require(
            len(matched) == 1,
            f"Arm '{args.only_arm}'을 모드 '{args.mode}'에서 찾을 수 없습니다.",
        )
        cand = matched[0]
        train_rows = list(
            rows(args.dataset_root / cand["dataset_name"] / "train.jsonl")
        )
        train_and_eval_arm(
            cand_cfg=cand,
            baseline=baseline,
            train_rows=train_rows,
            dev1_rows=dev1_rows,
            dev1_runs_root=args.out_root / "dev1_runs",
            seed=seed,
        )
        return

    if args.stage == "soup":
        run_stage_soup_and_shortlist(
            suite=suite,
            mode=args.mode,
            baseline=baseline,
            dataset_root=args.dataset_root,
            out_root=args.out_root,
        )
        return

    if args.stage == "eval-dev2":
        require(bool(args.run_id), "--stage eval-dev2에는 --run-id가 필요합니다.")
        dev2_rows = list(rows(args.dataset_root / "dev2_eval/dev.jsonl"))
        _eval_saved_adapter(
            baseline=baseline,
            max_seq_length=int(baseline["generation"]["sequence_budget"]),
            adapter_dir=args.out_root / "dev1_runs" / args.run_id / "adapter",
            input_rows=dev2_rows,
            run_label=args.run_id,
            out_dir=args.out_root / "dev2_runs" / args.run_id,
            pred_filename="predictions.jsonl",
        )
        return

    if args.stage == "eval-test200":
        require(bool(args.run_id), "--stage eval-test200에는 --run-id가 필요합니다.")
        test200_rows = list(
            rows(args.dataset_root / "test200_eval/questions_with_messages.jsonl")
        )
        _eval_saved_adapter(
            baseline=baseline,
            max_seq_length=int(baseline["generation"]["sequence_budget"]),
            adapter_dir=args.out_root / "dev1_runs" / args.run_id / "adapter",
            input_rows=test200_rows,
            run_label=args.run_id,
            out_dir=args.out_root / "sealed_test200" / args.run_id,
            pred_filename="predictions.jsonl",
        )
        return

    if args.stage == "summary":
        run_stage_finalize_summary(
            suite=suite, dataset_root=args.dataset_root, out_root=args.out_root
        )
        return

    # 단일 프로세스 순차 실행 경로(단일 GPU 폴백)
    for cand in candidates:
        train_rows = list(
            rows(args.dataset_root / cand["dataset_name"] / "train.jsonl")
        )
        train_and_eval_arm(
            cand_cfg=cand,
            baseline=baseline,
            train_rows=train_rows,
            dev1_rows=dev1_rows,
            dev1_runs_root=args.out_root / "dev1_runs",
            seed=seed,
        )
    shortlist = run_stage_soup_and_shortlist(
        suite=suite,
        mode=args.mode,
        baseline=baseline,
        dataset_root=args.dataset_root,
        out_root=args.out_root,
    )
    dev2_rows = list(rows(args.dataset_root / "dev2_eval/dev.jsonl"))
    test200_rows = list(
        rows(args.dataset_root / "test200_eval/questions_with_messages.jsonl")
    )
    for rid in shortlist:
        _eval_saved_adapter(
            baseline=baseline,
            max_seq_length=int(baseline["generation"]["sequence_budget"]),
            adapter_dir=args.out_root / "dev1_runs" / rid / "adapter",
            input_rows=dev2_rows,
            run_label=rid,
            out_dir=args.out_root / "dev2_runs" / rid,
            pred_filename="predictions.jsonl",
        )
        if not args.skip_test200:
            _eval_saved_adapter(
                baseline=baseline,
                max_seq_length=int(baseline["generation"]["sequence_budget"]),
                adapter_dir=args.out_root / "dev1_runs" / rid / "adapter",
                input_rows=test200_rows,
                run_label=rid,
                out_dir=args.out_root / "sealed_test200" / rid,
                pred_filename="predictions.jsonl",
            )
    run_stage_finalize_summary(
        suite=suite, dataset_root=args.dataset_root, out_root=args.out_root
    )


if __name__ == "__main__":
    main()
