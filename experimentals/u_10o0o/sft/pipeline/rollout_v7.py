"""v7 순수 SFT용 안전 풀 계층 샘플링 및 P0 On-Policy 롤아웃(k=4) 엔진."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import digest, load, require, rows, save_new, text_hash  # noqa: E402

DRAFT_KEY_PATH = ROOT / "configs/evaluation/v1/train-dev-answer-key.draft.json"
V7_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs"

_HDR_UNIT_RE = re.compile(r"단위\s*[:：]\s*(백만원|천원|억원|주|명|천주|백만달러|USD)")
_MONETARY_HDR_RE = re.compile(r"단위\s*[:：]\s*(백만원|천원|억원|백만달러)")
_TABLE_CELL_RE = re.compile(r"\|([^|\n]+)")
_CEILING_EXHAUSTIVE_KWS = (
    "몇 개",
    "몇 명",
    "몇개",
    "몇명",
    "전체 목록",
    "전수",
    "임원",
    "전원",
)
_CEILING_MEGA_KWS = (
    "몇 개",
    "몇 명",
    "몇개",
    "몇명",
    "모두",
    "전부",
)
_CALC_KWS = (
    "증감률",
    "증가율",
    "감소율",
    "비중",
    "비율",
    "차이",
    "증감",
    "몇 %",
    "%p",
    "평균",
    "합계",
)
_COMPARE_KWS = (
    "종속",
    "특수관계",
    "계열",
    "연결",
    "별도",
    "채권",
    "채무",
    "지배",
    "비지배",
    "유동",
    "비유동",
    "부문",
    "계정",
    "차이",
    "비교",
    "구분",
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def classify_rollout_stratum(
    question: str,
    context: str,
    key_item: dict[str, Any] | None,
) -> tuple[str, list[str], bool]:
    """문항·지문·정답키의 구조 신호를 분석해 (주 계층, 특성 플래그 목록, 비사고 천장 여부)를 반환한다."""
    facts = (key_item or {}).get("facts", [])
    flags: list[str] = []

    has_limit = any(f.get("kind") == "limit" for f in facts)
    fact_units = {
        str((f.get("number") or {}).get("unit"))
        for f in facts
        if (f.get("number") or {}).get("unit")
    }
    has_num_fact = bool(fact_units) or any(
        re.search(r"\d", str(f.get("expect", ""))) for f in facts
    )

    if has_limit:
        flags.append("limit_evidence")

    # 1) Q11032 방어용 반례: '-' 셀 비중이 높은 희소 표이면서 실제 비영(non-zero) 수치 사실이 존재함
    cells = _TABLE_CELL_RE.findall(context)
    dash_cells = sum(1 for c in cells if c.strip() in ("-", "—", "–"))
    if (
        len(cells) >= 8
        and dash_cells >= 4
        and (dash_cells / max(len(cells), 1)) >= 0.12
        and has_num_fact
        and not has_limit
    ):
        flags.append("counter_sparse_nonzero")

    # 2) Q10696 방어용 반례: 표 상단 화폐 단위(백만원/천원 등)와 특정 행/사실 단위(원/비율 등)가 다름
    hdr_monetary = set(_MONETARY_HDR_RE.findall(context))
    if hdr_monetary and (
        ("원" in fact_units and "원" not in hdr_monetary)
        or (len(fact_units) >= 2 and bool(fact_units - hdr_monetary))
        or bool(fact_units & {"%", "%p", "배", "회"})
    ):
        flags.append("counter_row_unit_exception")

    # 3) %p 혼용 및 표 상단 단위 상속 함정
    has_pp = any(
        "%p" in str(f.get("expect", ""))
        or "퍼센트포인트" in str(f.get("expect", ""))
        or (f.get("number") or {}).get("unit") == "%p"
        for f in facts
    )
    has_hdr_unit = bool(_HDR_UNIT_RE.search(context))
    q_has_unit = any(
        u in question for u in ("백만원", "천원", "억원", "달러", "USD", "%p")
    )
    if has_pp or (has_hdr_unit and not q_has_unit and bool(fact_units)):
        flags.append("pct_point_and_unit_trap")

    # 4) 산술 계산 및 표 계정 대조
    has_calc = any(w in question for w in _CALC_KWS) and has_num_fact
    has_compare = any(w in question for w in _COMPARE_KWS) and context.count("\n|") >= 4
    if has_calc or has_compare:
        flags.append("calc_and_table")

    # 5) 6k+ 장문 또는 중장문 다중 사실
    clen = len(context)
    if clen >= 5500 or (clen >= 4500 and len(facts) >= 3):
        flags.append("long_multifact_6k")

    # 6) 비사고(thinking=false) 14B의 물리적 한계(40+행 대형 표 전수 나열·다중 항목·수동 카운팅)
    tbl_rows = context.count("\n|")
    is_ceiling = not has_limit and (
        (tbl_rows >= 40 and len(facts) >= 5)
        or (
            tbl_rows >= 40
            and any(w in question for w in _CEILING_EXHAUSTIVE_KWS)
            and len(facts) >= 3
        )
        or (tbl_rows >= 50 and any(w in question for w in _CEILING_MEGA_KWS))
    )
    if is_ceiling:
        flags.append("structural_ceiling")

    priority_order = (
        "counter_sparse_nonzero",
        "counter_row_unit_exception",
        "limit_evidence",
        "pct_point_and_unit_trap",
        "calc_and_table",
        "long_multifact_6k",
    )
    primary = "general_diverse"
    for p in priority_order:
        if p in flags:
            primary = p
            break

    return primary, flags, is_ceiling


def _ctx_bucket(chars: int) -> str:
    """지문 글자 수 기준 컨텍스트 길이 구간('<3k', '3k-6k', '6k+')을 반환한다."""
    if chars < 3000:
        return "<3k"
    if chars < 6000:
        return "3k-6k"
    return "6k+"


def sample_stratified_rollout_ids(
    corpus: Any,
    key_by_qid: dict[int, dict[str, Any]],
    *,
    blocked_ids: set[int],
    strata_quotas: dict[str, int],
    target_total: int = 1200,
    max_per_group: int = 4,
    max_ctx_chars: int = 7500,
    exclude_structural_ceiling: bool = True,
    exclude_question_ids: set[int] | None = None,
    ctx_bucket_quotas: dict[str, int] | None = None,
    prefer_ctx_buckets: list[str] | tuple[str, ...] | None = None,
    seed: int = 20261205,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """안전 Train/Dev 풀에서 그룹·컨텍스트 다양성을 극대화하며 계층 샘플링을 수행한다."""
    require(
        target_total > 0 and max_per_group > 0,
        "target_total과 max_per_group는 양수여야 합니다.",
    )
    blocked_groups = {corpus.group(q) for q in blocked_ids if q in corpus.qa} | set(
        corpus.protected_groups
    )
    prior_qids = set(exclude_question_ids or ())

    pool_meta: dict[int, dict[str, Any]] = {}
    ceiling_skipped = 0
    length_skipped = 0
    prior_skipped = 0
    for qid in sorted(corpus.qa):
        if qid in blocked_ids or corpus.group(qid) in blocked_groups:
            continue
        if qid in prior_qids:
            prior_skipped += 1
            continue
        qa_row = corpus.qa[qid]
        ctx = "\n\n".join(
            corpus.docs[d]["text"] for d in qa_row["expected_document_ids"]
        )
        if len(ctx) > max_ctx_chars:
            length_skipped += 1
            continue
        primary, flags, is_ceiling = classify_rollout_stratum(
            qa_row["question"], ctx, key_by_qid.get(qid)
        )
        if exclude_structural_ceiling and is_ceiling:
            ceiling_skipped += 1
            continue
        pool_meta[qid] = {
            "question_id": qid,
            "group_id": corpus.group(qid),
            "document_id": qa_row["expected_document_ids"][0],
            "context_chars": len(ctx),
            "primary_stratum": primary,
            "feature_flags": flags,
        }

    rng = random.Random(seed)
    tie_key = {qid: rng.random() for qid in pool_meta}

    by_stratum: dict[str, list[int]] = {}
    for qid, meta in pool_meta.items():
        by_stratum.setdefault(meta["primary_stratum"], []).append(qid)

    selected: list[int] = []
    selected_set: set[int] = set()
    group_counts: Counter[Any] = Counter()
    ctx_counts: Counter[str] = Counter()
    bkt_pref_rank = {b: i for i, b in enumerate(prefer_ctx_buckets or ())}

    def _pick_from_candidates(cands: list[int], need: int) -> int:
        picked_here = 0
        # 그룹 편중과 지정 컨텍스트 구간 편중을 막기 위해 우선순위를 반영해 선택한다.
        remaining = [q for q in cands if q not in selected_set]
        while remaining and picked_here < need and len(selected) < target_total:
            best_qid = None
            best_score = None
            next_remaining: list[int] = []
            for q in remaining:
                grp = pool_meta[q]["group_id"]
                if group_counts[grp] >= max_per_group:
                    continue
                bkt = _ctx_bucket(pool_meta[q]["context_chars"])
                if ctx_bucket_quotas is not None and ctx_counts[bkt] >= int(
                    ctx_bucket_quotas.get(bkt, target_total)
                ):
                    continue
                next_remaining.append(q)
                pref = bkt_pref_rank.get(bkt, 99) if bkt_pref_rank else 0
                score = (pref, group_counts[grp], tie_key[q])
                if best_score is None or score < best_score:
                    best_score = score
                    best_qid = q
            if best_qid is None:
                break
            selected.append(best_qid)
            selected_set.add(best_qid)
            group_counts[pool_meta[best_qid]["group_id"]] += 1
            ctx_counts[_ctx_bucket(pool_meta[best_qid]["context_chars"])] += 1
            picked_here += 1
            remaining = [q for q in next_remaining if q != best_qid]
        return picked_here

    # 1단계: 설정된 계층별 목표 쿼터 순서대로 채운다.
    stratum_filled: dict[str, int] = {}
    for stratum, quota in strata_quotas.items():
        cands = list(by_stratum.get(stratum, []))
        # 반례·특수 특성 보유 문항이 부족할 때 동일 특성 플래그 보유 문항도 보조 후보에 포함한다.
        if len(cands) < quota and stratum in (
            "counter_sparse_nonzero",
            "counter_row_unit_exception",
            "limit_evidence",
            "pct_point_and_unit_trap",
            "long_multifact_6k",
        ):
            extra = [
                q
                for q, m in pool_meta.items()
                if q not in set(cands) and stratum in m["feature_flags"]
            ]
            cands.extend(extra)
        got = _pick_from_candidates(cands, int(quota))
        stratum_filled[stratum] = got

    # 2단계: 희소 계층 미달로 빈 슬롯은 일반·다중사실 잔여 풀에서 그룹 균등 충원한다.
    if len(selected) < target_total:
        spill_cands = [q for q in sorted(pool_meta) if q not in selected_set]
        _pick_from_candidates(spill_cands, target_total - len(selected))

    # 공식 누수 검증으로 차단 문항/그룹 0건을 보장한다.
    corpus.assert_no_leakage(selected, sorted(blocked_ids))

    rows_meta = [pool_meta[q] for q in selected]
    ctx_bins = Counter(
        "<3k"
        if r["context_chars"] < 3000
        else ("3k-6k" if r["context_chars"] < 6000 else "6k+")
        for r in rows_meta
    )
    flag_counts = Counter(f for r in rows_meta for f in r["feature_flags"])
    summary = {
        "eligible_after_filters": len(pool_meta),
        "prior_rollout_excluded": prior_skipped,
        "ceiling_excluded": ceiling_skipped,
        "length_excluded": length_skipped,
        "selected_total": len(selected),
        "unique_groups": len({r["group_id"] for r in rows_meta}),
        "max_group_size": max(group_counts.values()) if group_counts else 0,
        "stratum_primary_counts": dict(
            Counter(r["primary_stratum"] for r in rows_meta)
        ),
        "stratum_quota_stage_filled": stratum_filled,
        "feature_flag_coverage": dict(flag_counts),
        "ctx_bins": dict(ctx_bins),
    }
    return rows_meta, summary


def prepare_rollout_bundle(
    *,
    cfg_path: Path,
    dev1_ids_path: Path,
    dev2_ids_path: Path,
    draft_key_path: Path,
    out_dir: Path,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """롤아웃 대상 1,200문항 프롬프트 JSONL과 Colab 1회차 실행 번들을 생성한다."""
    cfg = load(cfg_path)
    scfg = cfg["sampling"]
    corpus = load_train_dev_corpus()
    baseline = load_baseline()
    dev1_ids = [int(x) for x in load(dev1_ids_path)]
    dev2_ids = [int(x) for x in load(dev2_ids_path)]
    blocked_ids = set(dev1_ids) | set(dev2_ids)

    prior_qids: set[int] = set()
    excl_raw = scfg.get("exclude_rollouts_jsonl")
    if excl_raw:
        excl_path = Path(excl_raw)
        if not excl_path.is_absolute():
            excl_path = ROOT / excl_path
        if excl_path.is_file():
            prior_qids = {int(r["question_id"]) for r in rows(excl_path)}

    draft = load(draft_key_path)
    key_by_qid = {int(it["question_id"]): it for it in draft.get("items", [])}

    rows_meta, summary = sample_stratified_rollout_ids(
        corpus,
        key_by_qid,
        blocked_ids=blocked_ids,
        strata_quotas=dict(scfg["strata_quotas"]),
        target_total=int(scfg["target_total"]),
        max_per_group=int(scfg["max_per_group"]),
        max_ctx_chars=int(scfg.get("max_ctx_chars", 7500)),
        exclude_structural_ceiling=bool(scfg.get("exclude_structural_ceiling", True)),
        exclude_question_ids=prior_qids or None,
        ctx_bucket_quotas=scfg.get("ctx_bucket_quotas"),
        prefer_ctx_buckets=scfg.get("prefer_ctx_buckets"),
        seed=int(cfg["seed"]),
    )

    prompt_records: list[dict[str, Any]] = []
    for meta in rows_meta:
        qid = meta["question_id"]
        qa_row = corpus.qa[qid]
        doc_id = meta["document_id"]
        prompt_records.append(
            {
                **meta,
                "context_sha256": text_hash(corpus.docs[doc_id]["text"]),
                "messages": build_oracle_messages(
                    qa_row, corpus.docs, baseline=baseline
                ),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_filename = str(
        cfg.get("prompts_filename")
        or f"rollout_prompts_{int(scfg['target_total'])}.jsonl"
    )
    prompts_path = out_dir / prompts_filename
    _write_jsonl(prompts_path, prompt_records)

    manifest = {
        "run_id": cfg["run_id"],
        "prompt_id": baseline["prompt_id"],
        "prompts_sha256": digest(prompt_records),
        "leakage_checked": True,
        "dev1_blocked": len(dev1_ids),
        "dev2_blocked": len(dev2_ids),
        **summary,
    }
    prep_summary_path = out_dir / "rollout_prep_summary.json"
    if prep_summary_path.exists():
        prep_summary_path.unlink()
    save_new(prep_summary_path, manifest)

    if pack_bundle:
        bundle_filename = str(
            cfg.get("bundle_filename") or "colab_v7_rollout_bundle.zip"
        )
        bundle_path = out_dir / bundle_filename
        include_paths = [
            ROOT / "pyproject.toml",
            ROOT / "src",
            ROOT / "configs/sft-baseline",
            cfg_path,
            PIPELINE_DIR / "rollout_v7.py",
            prompts_path,
        ]
        with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in include_paths:
                resolved = item.resolve()
                if resolved.is_file():
                    zf.write(resolved, resolved.relative_to(ROOT).as_posix())
                elif resolved.is_dir():
                    for sub in sorted(resolved.rglob("*")):
                        if (
                            sub.is_file()
                            and "__pycache__" not in sub.parts
                            and not sub.name.endswith(".pyc")
                        ):
                            zf.write(sub, sub.relative_to(ROOT).as_posix())
        manifest["bundle_path"] = str(bundle_path)
        manifest["bundle_bytes"] = bundle_path.stat().st_size

    return manifest


def _load_completed_rollouts(path: Path, expected_k: int) -> dict[int, dict[str, Any]]:
    done: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        cands = rec.get("candidates")
        if isinstance(cands, list) and len(cands) == expected_k:
            done[int(rec["question_id"])] = rec
    return done


def _sync_file_to_drive(src: Path, dst: Path | None) -> None:
    if dst is None or not Path("/content/drive/MyDrive").exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp_dst)
    tmp_dst.replace(dst)


def _generate_k_for_prompt(
    *,
    model: Any,
    tokenizer: Any,
    input_ids: Any,
    attention_mask: Any,
    k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    split_token_threshold: int,
    seed: int,
) -> list[dict[str, Any]]:
    import torch

    prompt_len = int(input_ids.shape[1])
    cur_k = min(2, k) if prompt_len >= split_token_threshold else k
    candidates: list[dict[str, Any]] = []
    sub_idx = 0

    while len(candidates) < k:
        need = min(cur_k, k - len(candidates))
        try:
            torch.manual_seed(seed + sub_idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + sub_idx)
            bx = input_ids.repeat(need, 1)
            bm = attention_mask.repeat(need, 1)
            with torch.inference_mode():
                out = model.generate(
                    input_ids=bx,
                    attention_mask=bm,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            stop_ids = {tokenizer.eos_token_id}
            if tokenizer.pad_token_id is not None:
                stop_ids.add(tokenizer.pad_token_id)
            for row_i in range(need):
                out_ids = out[row_i, prompt_len:].tolist()
                trimmed_eos = False
                while out_ids and out_ids[-1] in stop_ids:
                    out_ids.pop()
                    trimmed_eos = True
                finish = (
                    "length"
                    if len(out_ids) >= max_new_tokens and not trimmed_eos
                    else "stop"
                )
                ans = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                candidates.append(
                    {
                        "sample_idx": len(candidates),
                        "answer": ans,
                        "char_len": len(ans),
                        "generated_tokens": len(out_ids),
                        "finish_reason": finish,
                        "has_think": ("<think>" in ans or "</think>" in ans),
                    }
                )
            sub_idx += 1
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if cur_k <= 1:
                raise exc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cur_k = max(1, cur_k // 2)
            print(f"[OOM/Fallback] reducing sub-batch size -> {cur_k} ({exc})")

    return candidates


def run_rollouts(
    *,
    cfg: dict[str, Any],
    prompts_jsonl: Path,
    out_dir: Path,
    drive_backup_dir: Path | None = None,
) -> dict[str, Any]:
    """L4 단일 GPU에서 P0 베이스 모델로 k=4 온폴리시 롤아웃을 체크포인트 기반으로 실행한다."""
    import torch
    from unsloth import FastLanguageModel

    baseline = load_baseline()
    gen = baseline["generation"]
    gcfg = cfg["generation"]
    k = int(gcfg["k"])
    max_seq = int(gcfg["max_seq_length"])
    max_new = int(gcfg["max_new_tokens"])
    temp = float(gcfg["temperature"])
    top_p = float(gcfg["top_p"])
    rep_pen = float(gcfg.get("repetition_penalty", gen["repetition_penalty"]))
    split_thr = int(gcfg.get("split_token_threshold", 4500))
    ckpt_every = int(gcfg.get("checkpoint_every", 25))
    seed = int(cfg["seed"])

    prompt_rows = list(rows(prompts_jsonl))
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = out_dir / "rollouts_partial.jsonl"
    drive_partial = (
        None
        if drive_backup_dir is None
        else (drive_backup_dir / "rollouts_partial.jsonl")
    )

    done_map = _load_completed_rollouts(partial_path, k)
    if drive_partial is not None and drive_partial.is_file():
        drive_done = _load_completed_rollouts(drive_partial, k)
        if len(drive_done) > len(done_map):
            done_map.update(drive_done)
            _write_jsonl(
                partial_path,
                [
                    done_map[q["question_id"]]
                    for q in prompt_rows
                    if q["question_id"] in done_map
                ],
            )
            print(
                f"[RESUME] Restored {len(done_map)}/{len(prompt_rows)} rollouts from Drive"
            )

    pending = [r for r in prompt_rows if int(r["question_id"]) not in done_map]
    print(
        f"[ROLLOUT] total={len(prompt_rows)} | completed={len(done_map)} | pending={len(pending)}"
    )

    if pending:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=baseline["model"],
            revision=baseline["revision"],
            max_seq_length=max_seq,
            dtype=torch.bfloat16,
            load_in_4bit=True,
            device_map={"": 0},
        )
        FastLanguageModel.for_inference(model)
        model.eval()

        t0 = time.time()
        with partial_path.open("a", encoding="utf-8") as stream:
            for idx, r in enumerate(pending, start=1):
                qid = int(r["question_id"])
                prompt_text = tokenizer.apply_chat_template(
                    r["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=gen["thinking"],
                )
                inp = tokenizer(prompt_text, return_tensors="pt").to("cuda")
                prompt_len = int(inp["input_ids"].shape[1])
                require(
                    prompt_len < max_seq - 64,
                    f"문항 {qid} 프롬프트 길이({prompt_len})가 max_seq_length({max_seq}) 한계에 근접했습니다.",
                )
                cands = _generate_k_for_prompt(
                    model=model,
                    tokenizer=tokenizer,
                    input_ids=inp["input_ids"],
                    attention_mask=inp["attention_mask"],
                    k=k,
                    max_new_tokens=min(max_new, max_seq - prompt_len),
                    temperature=temp,
                    top_p=top_p,
                    repetition_penalty=rep_pen,
                    split_token_threshold=split_thr,
                    seed=seed + qid * 17,
                )
                rec = {
                    "question_id": qid,
                    "group_id": r["group_id"],
                    "document_id": r["document_id"],
                    "context_sha256": r["context_sha256"],
                    "primary_stratum": r["primary_stratum"],
                    "feature_flags": r["feature_flags"],
                    "prompt_tokens": prompt_len,
                    "candidates": cands,
                }
                done_map[qid] = rec
                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

                if idx % ckpt_every == 0 or idx == len(pending):
                    _sync_file_to_drive(partial_path, drive_partial)
                    elapsed_m = (time.time() - t0) / 60
                    rate = idx / max(elapsed_m, 1e-6)
                    eta_m = (len(pending) - idx) / max(rate, 1e-6)
                    print(
                        f"[{cfg['run_id']}] {len(done_map)}/{len(prompt_rows)} "
                        f"(+{idx}/{len(pending)}, {elapsed_m:.1f}m elapsed, ~{eta_m:.1f}m left)"
                    )

    ordered = [done_map[int(r["question_id"])] for r in prompt_rows]
    final_path = out_dir / f"rollouts_{len(ordered)}_k{k}.jsonl"
    _write_jsonl(final_path, ordered)
    manifest = {
        "run_id": cfg["run_id"],
        "base_model": baseline["model"],
        "revision": baseline["revision"],
        "prompt_id": baseline["prompt_id"],
        "thinking": gen["thinking"],
        "total_questions": len(ordered),
        "k": k,
        "temperature": temp,
        "top_p": top_p,
        "output_jsonl": final_path.name,
        "output_sha256": digest(ordered),
    }
    save_new(out_dir / "rollout_manifest.json", manifest)
    if drive_backup_dir is not None:
        _sync_file_to_drive(final_path, drive_backup_dir / final_path.name)
        _sync_file_to_drive(
            out_dir / "rollout_manifest.json",
            drive_backup_dir / "rollout_manifest.json",
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="1,200문항 계층 샘플링 및 Colab 번들 생성")
    p_prep.add_argument(
        "--config",
        type=Path,
        default=PIPELINE_DIR / "configs/v7_rollout_p0_1200.json",
    )
    p_prep.add_argument(
        "--dev1-ids", type=Path, default=PIPELINE_DIR / "configs/dev_ids.json"
    )
    p_prep.add_argument(
        "--dev2-ids",
        type=Path,
        default=PIPELINE_DIR / "configs/dev2_holdout60_ids.json",
    )
    p_prep.add_argument("--draft-key", type=Path, default=DRAFT_KEY_PATH)
    p_prep.add_argument("--out", type=Path, default=V7_OUT_DIR / "rollouts")
    p_prep.add_argument("--no-bundle", action="store_true")

    p_run = sub.add_parser("run", help="Colab L4에서 P0 On-Policy 롤아웃 실행")
    p_run.add_argument(
        "--config",
        type=Path,
        default=PIPELINE_DIR / "configs/v7_rollout_p0_1200.json",
    )
    p_run.add_argument(
        "--prompts",
        type=Path,
        default=V7_OUT_DIR / "rollouts/rollout_prompts_1200.jsonl",
    )
    p_run.add_argument("--out", type=Path, default=V7_OUT_DIR / "rollouts")
    p_run.add_argument("--drive-backup-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "prepare":
        info = prepare_rollout_bundle(
            cfg_path=args.config,
            dev1_ids_path=args.dev1_ids,
            dev2_ids_path=args.dev2_ids,
            draft_key_path=args.draft_key,
            out_dir=args.out,
            pack_bundle=not args.no_bundle,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        info = run_rollouts(
            cfg=load(args.config),
            prompts_jsonl=args.prompts,
            out_dir=args.out,
            drive_backup_dir=args.drive_backup_dir,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
