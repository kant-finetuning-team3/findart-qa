"""v9 통합 돌파 실험기: 예산 제어 Thinking 스윕, 조건부 라우팅, 표·단위 핀 보강 및 초단기 길이정규화 DPO."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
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
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v6_targeted import _build_dev_records  # noqa: E402
from build_v7_rs_sft import _pick_p0_best_draft  # noqa: E402
from eval_adapter import resolve_adapter_path  # noqa: E402
from src.baseline import (  # noqa: E402
    build_oracle_messages,
    load_baseline,
    validate_preference_pair,
    validate_run_manifest,
)
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import digest, load, require, rows, save_new  # noqa: E402
from train_eval import (  # noqa: E402
    completion_logit_slice_bounds,
    encode_example,
    extract_completion_span,
    forward_completion_logits,
    generate_greedy_predictions,
)

V9_DEFAULT_OUT = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v9_breakthrough"
V7_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs"
V8_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v8_rs"
V5_DPO_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_dpo"

_THINK_OPEN_RE = re.compile(r"^\s*<think>\s*", flags=re.DOTALL)
_UNIT_DECL_RE = re.compile(r"[\(\[（]\s*단위\s*[:：]\s*([^\)\]）]{1,40})[\)\]）]")
_MD_SEP_RE = re.compile(r"^\s*\|[\s:\-\|]+\|\s*$")
_ROW_UNIT_CELL_RE = re.compile(
    r"([^\|\n]{1,36}[\(\[（]\s*(?:원|백만원|천원|억원|조원|%|%p|주|천주|명|건|배|회|달러|만달러)\s*[\)\]）])"
)

_CALC_ROUTE_KEYWORDS = (
    "증감",
    "증가율",
    "감소율",
    "상승률",
    "하락률",
    "비중",
    "비율",
    "차이",
    "합계",
    "합산",
    "평균",
    "%p",
    "몇 %",
    "환산",
    "배수",
    "스프레드",
)
_COMPARE_ROUTE_KEYWORDS = ("비교", "추이", "변동", "변화", "대비")
_TABLE_SCAN_KEYWORDS = (
    "모두",
    "각각",
    "전부",
    "가장",
    "최대",
    "최소",
    "초과",
    "미만",
    "이상",
    "이하",
    "미상환",
    "외국인",
    "누구",
    "어디",
    "추출",
    "나열",
    "목록",
    "있는",
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """UTF-8 JSONL 파일을 원자적으로 기록한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def _save_json_overwrite(path: Path, payload: Any) -> None:
    """기존 JSON 파일이 있으면 교체하여 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    save_new(path, payload)


def parse_thinking_response(raw_text: str) -> tuple[str, str, bool]:
    """Qwen3 디코딩 원문에서 사고 블록과 최종 답변을 분리하고 정상 닫힘 여부를 반환한다."""
    text = str(raw_text or "")
    if "</think>" in text:
        think_part, answer_part = text.split("</think>", 1)
        think_clean = _THINK_OPEN_RE.sub("", think_part).strip()
        return think_clean, answer_part.strip(), True
    if "<think>" in text:
        think_clean = _THINK_OPEN_RE.sub("", text).strip()
        return think_clean, "", False
    return "", text.strip(), True


def _extract_question_and_context_from_user_msg(user_content: str) -> tuple[str, str]:
    """표준 P0 유저 메시지에서 본문과 질문 문자열을 안전하게 분리한다."""
    text = str(user_content or "")
    q_part = ""
    ctx_part = text
    if "\n\n질문:" in text:
        before_q, q_raw = text.rsplit("\n\n질문:", 1)
        q_part = q_raw.strip()
        ctx_part = before_q
    if "\n\n본문:\n" in ctx_part:
        _, ctx_part = ctx_part.split("\n\n본문:\n", 1)
    elif ctx_part.startswith("본문:\n"):
        ctx_part = ctx_part[len("본문:\n") :]
    return q_part, ctx_part


def should_route_to_thinking(question: str, context: str) -> tuple[bool, list[str]]:
    """질문·지문 복잡도를 분석해 사고 모드(Thinking) 라우팅 대상인지 판정한다."""
    q = str(question or "")
    ctx = str(context or "")
    reasons: list[str] = []

    if any(kw in q for kw in _CALC_ROUTE_KEYWORDS):
        reasons.append("calc_or_rate")

    if any(kw in q for kw in _COMPARE_ROUTE_KEYWORDS) and bool(
        re.search(r"\d|전기|당기|직전|반기|분기|전년", q + " " + ctx[:800])
    ):
        reasons.append("period_compare")

    table_lines = ctx.count("\n|")
    if table_lines >= 10 and any(kw in q for kw in _TABLE_SCAN_KEYWORDS):
        reasons.append("dense_table_scan")

    return bool(reasons), reasons


def extract_pinned_table_hints(context: str, *, max_items: int = 8) -> str:
    """지문 내 표 단위 선언, 마크다운 열 헤더, 행별 예외 단위를 추출해 요약 메모를 만든다."""
    ctx = str(context or "")
    units: list[str] = []
    for m in _UNIT_DECL_RE.finditer(ctx):
        u = re.sub(r"\s+", " ", m.group(1).strip())
        if u and u not in units:
            units.append(u)

    lines = ctx.splitlines()
    headers: list[str] = []
    row_exceptions: list[str] = []
    for i, line in enumerate(lines):
        s = line.strip()
        if i + 1 < len(lines) and s.startswith("|") and _MD_SEP_RE.match(lines[i + 1]):
            hdr = re.sub(r"\s+", " ", s)
            if hdr not in headers and len(headers) < max_items:
                headers.append(hdr[:140])
        if s.startswith("|"):
            first_cells = "|".join(s.split("|")[:3])
            for rm in _ROW_UNIT_CELL_RE.finditer(first_cells):
                cell = re.sub(r"\s+", " ", rm.group(1).strip())
                if (
                    cell
                    and cell not in row_exceptions
                    and len(row_exceptions) < max_items
                ):
                    row_exceptions.append(cell)

    if not units and not headers and not row_exceptions:
        return ""

    memo_lines = ["[표·단위 점검 메모]"]
    if units:
        memo_lines.append(
            f"- 표 상단 단위: {' / '.join(f'단위: {u}' for u in units[:5])}"
        )
    if headers:
        memo_lines.append(f"- 주요 표 열 머리글: {' ; '.join(headers[:4])}")
    if row_exceptions:
        memo_lines.append(
            f"- 행별 개별 단위 명시 항목(상단 단위보다 우선): {', '.join(row_exceptions[:6])}"
        )
    return "\n".join(memo_lines)


def inject_pinned_hints_into_messages(
    messages: list[dict[str, str]], context: str
) -> list[dict[str, str]]:
    """표·단위 점검 메모가 추출된 경우에만 유저 메시지의 질문 직전에 삽입한다."""
    hints = extract_pinned_table_hints(context)
    if not hints:
        return [dict(m) for m in messages]

    updated: list[dict[str, str]] = []
    for idx, msg in enumerate(messages):
        copy_m = dict(msg)
        if idx == len(messages) - 1 and copy_m.get("role") == "user":
            content = copy_m.get("content", "")
            if "\n\n질문:" in content:
                head, tail = content.rsplit("\n\n질문:", 1)
                copy_m["content"] = f"{head}\n\n{hints}\n\n질문:{tail}"
            else:
                copy_m["content"] = f"{content}\n\n{hints}"
        updated.append(copy_m)
    return updated


def compute_length_normalized_dpo_terms(
    *,
    pi_c_sum: Any,
    c_len: int,
    pi_r_sum: Any,
    r_len: int,
    ref_c_sum: Any,
    ref_r_sum: Any,
    beta: float = 0.15,
    nll_alpha: float = 0.20,
) -> dict[str, Any]:
    """응답 길이 편향을 제거한 토큰 평균 기반 DPO 손실과 NLL 앵커 항을 계산한다."""
    require(
        c_len >= 1 and r_len >= 1, "chosen 및 rejected 토큰 길이는 1 이상이어야 합니다."
    )

    if hasattr(pi_c_sum, "device"):
        import torch.nn.functional as F

        pi_c_mean = pi_c_sum / float(c_len)
        pi_r_mean = pi_r_sum / float(r_len)
        ref_c_mean = float(ref_c_sum) / float(c_len)
        ref_r_mean = float(ref_r_sum) / float(r_len)
        margin = float(beta) * ((pi_c_mean - ref_c_mean) - (pi_r_mean - ref_r_mean))
        dpo_loss = -F.logsigmoid(margin)
        nll_loss = -pi_c_mean
        total_loss = dpo_loss + float(nll_alpha) * nll_loss
        return {
            "total_loss": total_loss,
            "dpo_loss": dpo_loss,
            "nll_loss": nll_loss,
            "margin": margin,
        }

    pi_c_mean_f = float(pi_c_sum) / float(c_len)
    pi_r_mean_f = float(pi_r_sum) / float(r_len)
    ref_c_mean_f = float(ref_c_sum) / float(c_len)
    ref_r_mean_f = float(ref_r_sum) / float(r_len)
    margin_f = float(beta) * (
        (pi_c_mean_f - ref_c_mean_f) - (pi_r_mean_f - ref_r_mean_f)
    )
    if margin_f >= 0:
        dpo_loss_f = math.log1p(math.exp(-margin_f))
    else:
        dpo_loss_f = -margin_f + math.log1p(math.exp(margin_f))
    nll_loss_f = -pi_c_mean_f
    total_loss_f = dpo_loss_f + float(nll_alpha) * nll_loss_f
    return {
        "total_loss": total_loss_f,
        "dpo_loss": dpo_loss_f,
        "nll_loss": nll_loss_f,
        "margin": margin_f,
    }


def _collect_verified_dpo_pairs(
    *,
    corpus: Any,
    baseline: dict[str, Any],
    blocked_ids: set[int],
    blocked_groups: set[Any],
    target_pairs: int = 96,
    max_per_group: int = 2,
    min_len_ratio: float = 0.55,
    max_len_ratio: float = 1.65,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """검증된 Surgical 최소수정 답안(chosen)과 실제 P0 오답 초안(rejected)으로 선호쌍을 조립한다."""
    rollout_drafts: dict[int, str] = {}
    for rpath in (
        V7_DIR / "rollouts/rollouts_1200_k4.jsonl",
        V8_DIR / "rollouts/rollouts_800_k4.jsonl",
    ):
        if not rpath.is_file():
            continue
        for rec in rows(rpath):
            qid = int(rec["question_id"])
            cands = list(rec.get("candidates") or [])
            if cands:
                best_d = _pick_p0_best_draft(cands)
                ans = str(best_d.get("answer") or "").strip()
                if ans:
                    rollout_drafts[qid] = ans

    candidates: list[tuple[int, dict[str, Any]]] = []
    seen_qids: set[int] = set()
    high_prio_tags = {
        "단위·환산 오류",
        "대상 행 누락",
        "근거 한계 처리 오류",
        "대상·계정 혼동",
        "사건·기간 혼동",
    }

    for train_p in (
        V8_DIR / "datasets/v8_sft_b2_rs_tok_b014_lr3e5/train.jsonl",
        V7_DIR / "datasets/v7_sft_a3_rs_tok_b010_lr3e5/train.jsonl",
    ):
        if not train_p.is_file():
            continue
        for rec in rows(train_p):
            if rec.get("tier") != "surgical":
                continue
            qid = int(rec["question_id"])
            if (
                qid in seen_qids
                or qid not in corpus.qa
                or qid in blocked_ids
                or corpus.group(qid) in blocked_groups
            ):
                continue
            chosen = str(rec.get("teacher_answer") or "").strip()
            rejected = rollout_drafts.get(qid, "").strip()
            if not chosen or not rejected or chosen == rejected:
                continue
            ratio = len(chosen) / max(len(rejected), 1)
            if not (min_len_ratio <= ratio <= max_len_ratio):
                continue
            qa_row = corpus.qa[qid]
            msgs = build_oracle_messages(qa_row, corpus.docs, baseline=baseline)
            tag = str(rec.get("target_error") or "요구 항목 누락")
            flags = set(rec.get("feature_flags") or [])
            prio = (
                0
                if (
                    "counter_sparse_nonzero" in flags
                    or "counter_row_unit_exception" in flags
                )
                else (1 if tag in high_prio_tags else 2)
            )
            pair = {
                "pair_id": f"v9_onpol_{qid}",
                "question_id": qid,
                "document_id": qa_row["expected_document_ids"][0],
                "split": "train",
                "target_error": tag,
                "prompt": msgs[-1]["content"],
                "chosen": chosen,
                "rejected": rejected,
                "group_id": corpus.group(qid),
                "source_kind": "v9_surgical_vs_p0_draft",
                "messages": msgs,
            }
            validate_preference_pair(pair)
            seen_qids.add(qid)
            candidates.append((prio, pair))

    v5_dpo_path = V5_DPO_DIR / "dataset/dpo_pairs.jsonl"
    if v5_dpo_path.is_file():
        for rec in rows(v5_dpo_path):
            qid = int(rec["question_id"])
            if (
                qid in seen_qids
                or qid not in corpus.qa
                or qid in blocked_ids
                or corpus.group(qid) in blocked_groups
            ):
                continue
            chosen = str(rec.get("chosen") or "").strip()
            rejected = str(rec.get("rejected") or "").strip()
            if not chosen or not rejected or chosen == rejected:
                continue
            ratio = len(chosen) / max(len(rejected), 1)
            if not (0.45 <= ratio <= 2.0):
                continue
            qa_row = corpus.qa[qid]
            msgs = build_oracle_messages(qa_row, corpus.docs, baseline=baseline)
            tag = str(rec.get("target_error") or "요구 항목 누락")
            pair = {
                "pair_id": f"v9_v5pair_{qid}",
                "question_id": qid,
                "document_id": qa_row["expected_document_ids"][0],
                "split": "train",
                "target_error": tag,
                "prompt": msgs[-1]["content"],
                "chosen": chosen,
                "rejected": rejected,
                "group_id": corpus.group(qid),
                "source_kind": "v5_verified_pair",
                "messages": msgs,
            }
            validate_preference_pair(pair)
            seen_qids.add(qid)
            candidates.append((3, pair))

    rng = random.Random(seed)
    tie = {p["question_id"]: rng.random() for _, p in candidates}
    candidates.sort(key=lambda x: (x[0], tie[x[1]["question_id"]]))

    selected: list[dict[str, Any]] = []
    group_counts: Counter[Any] = Counter()
    for _, pair in candidates:
        if len(selected) >= target_pairs:
            break
        grp = pair["group_id"]
        if group_counts[grp] >= max_per_group:
            continue
        selected.append(pair)
        group_counts[grp] += 1

    rng.shuffle(selected)
    return selected


def _pack_v9_colab_bundle(out_dir: Path, suite_config_path: Path) -> Path:
    """Colab 단일 세션 통합 실행용 경량 번들 ZIP을 생성한다."""
    bundle_path = out_dir / "colab_v9_breakthrough_bundle.zip"
    include_paths = [
        ROOT / "pyproject.toml",
        ROOT / "src",
        ROOT / "configs/sft-baseline",
        ROOT / "configs/evaluation/v1/policy.json",
        ROOT / "configs/evaluation/v1/pure_judge.md",
        ROOT / "configs/evaluation/v1/calibration-anchors.json",
        ROOT / "configs/evaluation/v1/calibration-policy.json",
        ROOT / "scripts/evaluate.py",
        PIPELINE_DIR / "configs",
        *sorted(PIPELINE_DIR.glob("*.py")),
        PIPELINE_DIR / "tests",
        suite_config_path,
        out_dir / "datasets",
    ]

    def _arc_name(p: Path) -> str:
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            rel_out = p.relative_to(out_dir).as_posix()
            return f"data/experiments/u_10o0o/u_10o0o_sft_v9_breakthrough/{rel_out}"

    added: set[str] = set()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in include_paths:
            if item.is_file():
                arc = _arc_name(item)
                if arc not in added:
                    zf.write(item, arc)
                    added.add(arc)
            elif item.is_dir():
                for sub in sorted(item.rglob("*")):
                    if (
                        sub.is_file()
                        and "__pycache__" not in sub.parts
                        and not sub.name.endswith(".pyc")
                    ):
                        arc = _arc_name(sub)
                        if arc not in added:
                            zf.write(sub, arc)
                            added.add(arc)
    return bundle_path


def prepare_v9_experiment_assets(
    *,
    suite_config_path: Path = PIPELINE_DIR / "configs/v9_breakthrough_suite.json",
    dev1_ids_path: Path = PIPELINE_DIR / "configs/dev_ids.json",
    dev2_ids_path: Path = PIPELINE_DIR / "configs/dev2_holdout60_ids.json",
    out_dir: Path = V9_DEFAULT_OUT,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """v9 전체 실험용 Dev-1/Dev-2 평가셋, 초단기 DPO 선호쌍 및 Colab 번들을 구축한다."""
    suite_cfg = load(suite_config_path)
    corpus = load_train_dev_corpus()
    baseline = load_baseline()
    dev1_ids = [int(x) for x in load(dev1_ids_path)]
    dev2_ids = [int(x) for x in load(dev2_ids_path)]
    all_dev_ids = sorted(set(dev1_ids) | set(dev2_ids))
    blocked_ids = set(all_dev_ids)
    blocked_groups = {corpus.group(q) for q in blocked_ids} | set(
        corpus.protected_groups
    )

    dev1_records = _build_dev_records(dev1_ids, corpus, baseline)
    dev2_records = _build_dev_records(dev2_ids, corpus, baseline)
    _write_jsonl(out_dir / "datasets/dev1_eval/dev.jsonl", dev1_records)
    _write_jsonl(out_dir / "datasets/dev2_eval/dev.jsonl", dev2_records)

    # 기존 c5 추론 결과를 번들에 동봉해 조건부 라우팅 합성 시 중복 추론 없이 즉시 재사용한다.
    c5_baseline_count = 0
    inc_preds_raw = suite_cfg.get("incumbent_predictions")
    if inc_preds_raw:
        inc_preds_path = Path(inc_preds_raw)
        if not inc_preds_path.is_absolute():
            inc_preds_path = ROOT / inc_preds_path
        if inc_preds_path.is_file():
            dst_c5_preds = out_dir / "datasets/c5_baseline/predictions.jsonl"
            dst_c5_preds.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(inc_preds_path, dst_c5_preds)
            c5_baseline_count = sum(1 for _ in rows(dst_c5_preds))

    dpo_enabled = bool((suite_cfg.get("short_ln_dpo") or {}).get("enabled", False))
    dpo_pairs: list[dict[str, Any]] = []
    if dpo_enabled:
        dcfg = suite_cfg.get("dpo_data") or {}
        dpo_pairs = _collect_verified_dpo_pairs(
            corpus=corpus,
            baseline=baseline,
            blocked_ids=blocked_ids,
            blocked_groups=blocked_groups,
            target_pairs=int(dcfg.get("target_pairs", 96)),
            max_per_group=int(dcfg.get("max_per_group", 2)),
            min_len_ratio=float(dcfg.get("min_len_ratio", 0.55)),
            max_len_ratio=float(dcfg.get("max_len_ratio", 1.65)),
            seed=int(suite_cfg.get("seed", 42)),
        )
        dpo_qids = [int(p["question_id"]) for p in dpo_pairs]
        corpus.assert_no_leakage(dpo_qids, all_dev_ids)

        dpo_dir = out_dir / "datasets/v9_short_lndpo"
        _write_jsonl(dpo_dir / "dpo_pairs.jsonl", dpo_pairs)
        _write_jsonl(dpo_dir / "dev.jsonl", dev1_records)
        dpo_manifest = {
            "run_id": suite_cfg["short_ln_dpo"]["run_id"],
            "pair_count": len(dpo_pairs),
            "dev_count": len(dev1_records),
            "train_ids": dpo_qids,
            "dev_ids": dev1_ids,
            "dev2_ids": dev2_ids,
            "pairs_sha256": digest(dpo_pairs),
            "dev_sha256": digest(dev1_records),
            "leakage_checked": True,
        }
        _save_json_overwrite(dpo_dir / "dataset_manifest.json", dpo_manifest)
    else:
        # 비활성화된 이전 DPO 산출물이 번들에 섞이지 않도록 정리한다.
        old_dpo_dir = out_dir / "datasets/v9_short_lndpo"
        if old_dpo_dir.is_dir():
            shutil.rmtree(old_dpo_dir)
        corpus.assert_no_leakage([], all_dev_ids)

    routed_dev1_count = 0
    pinned_dev1_count = 0
    for rec in dev1_records:
        q_txt, ctx_txt = _extract_question_and_context_from_user_msg(
            rec["messages"][-1]["content"]
        )
        ok_route, _ = should_route_to_thinking(q_txt, ctx_txt)
        if ok_route:
            routed_dev1_count += 1
        if extract_pinned_table_hints(ctx_txt):
            pinned_dev1_count += 1

    bundle_info = None
    if pack_bundle:
        bp = _pack_v9_colab_bundle(out_dir, suite_config_path)
        bundle_info = {"path": str(bp), "size_bytes": bp.stat().st_size}

    summary = {
        "suite_id": suite_cfg["suite_id"],
        "dev1_count": len(dev1_records),
        "dev2_count": len(dev2_records),
        "c5_baseline_count": c5_baseline_count,
        "dev1_routed_thinking_count": routed_dev1_count,
        "dev1_pinned_table_count": pinned_dev1_count,
        "dpo_enabled": dpo_enabled,
        "dpo_pair_count": len(dpo_pairs),
        "dpo_source_counts": dict(Counter(p["source_kind"] for p in dpo_pairs)),
        "dpo_error_distribution": dict(Counter(p["target_error"] for p in dpo_pairs)),
        "leakage_checked": True,
        "bundle": bundle_info,
    }
    _save_json_overwrite(out_dir / "v9_prep_summary.json", summary)
    return summary


def synthesize_routed_predictions(
    *,
    dev_jsonl: Path,
    fast_preds_path: Path,
    think_preds_path: Path,
    out_preds_path: Path,
    run_label: str,
) -> dict[str, Any]:
    """질문 복잡도 라우터에 따라 빠른 비사고 응답과 사고 응답을 결합해 하이브리드 예측을 만든다."""
    dev_rows = list(rows(dev_jsonl))
    fast_map = {int(r["question_id"]): r for r in rows(fast_preds_path)}
    think_map = {int(r["question_id"]): r for r in rows(think_preds_path)}

    merged: list[dict[str, Any]] = []
    think_cnt = 0
    fast_cnt = 0
    for drow in dev_rows:
        qid = int(drow["question_id"])
        require(
            qid in fast_map and qid in think_map,
            f"라우팅 합성에 필요한 문항 {qid} 예측이 누락되었습니다.",
        )
        q_txt, ctx_txt = _extract_question_and_context_from_user_msg(
            drow["messages"][-1]["content"]
        )
        use_think, reasons = should_route_to_thinking(q_txt, ctx_txt)
        src = dict(think_map[qid] if use_think else fast_map[qid])
        if use_think:
            think_cnt += 1
        else:
            fast_cnt += 1
        src["run"] = run_label
        src["routed_mode"] = "thinking" if use_think else "nothink"
        src["route_reasons"] = reasons
        merged.append(src)

    _write_jsonl(out_preds_path, merged)
    meta = {
        "run_id": run_label,
        "total": len(merged),
        "routed_think_count": think_cnt,
        "routed_fast_count": fast_cnt,
        "routed_think_ratio": round(think_cnt / max(len(merged), 1), 4),
    }
    _save_json_overwrite(out_preds_path.parent / "routing_manifest.json", meta)
    return meta


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """정렬된 실수 배열에서 지정 백분위수를 선형 보간 없이 안전하게 반환한다."""
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(len(sorted_vals) * pct) - 1)))
    return float(sorted_vals[idx])


def summarize_v9_runs(
    runs_root: Path, *, baseline_run: str = "v9_arm8_c5_nothink_pinned"
) -> dict[str, Any]:
    """완료된 모든 v9 실험군에 대해 지연시간·생성 토큰·강제 닫힘·잘림 지표를 요약한다."""
    summaries: list[dict[str, Any]] = []
    if not runs_root.is_dir():
        return {"baseline_run": baseline_run, "runs": []}

    for pred_file in sorted(runs_root.glob("*/predictions.jsonl")):
        run_id = pred_file.parent.name
        recs = list(rows(pred_file))
        if not recs:
            continue
        n = len(recs)
        times = sorted(float(r.get("elapsed_sec") or 0.0) for r in recs)
        gen_toks = [int(r.get("generated_tokens") or 0) for r in recs]
        think_toks = [int(r.get("think_tokens") or 0) for r in recs]
        ans_toks = [
            int(r.get("answer_tokens") or r.get("generated_tokens") or 0) for r in recs
        ]
        forced_cnt = sum(1 for r in recs if r.get("budget_forced") is True)
        trunc_cnt = sum(1 for r in recs if r.get("finish_reason") == "length")
        empty_cnt = sum(1 for r in recs if not str(r.get("answer") or "").strip())

        summaries.append(
            {
                "run_id": run_id,
                "count": n,
                "mean_elapsed_sec": round(sum(times) / n, 3),
                "median_elapsed_sec": round(_percentile(times, 0.50), 3),
                "p95_elapsed_sec": round(_percentile(times, 0.95), 3),
                "total_elapsed_min": round(sum(times) / 60.0, 2),
                "mean_generated_tokens": round(sum(gen_toks) / n, 1),
                "mean_think_tokens": round(sum(think_toks) / n, 1),
                "mean_answer_tokens": round(sum(ans_toks) / n, 1),
                "budget_forced_count": forced_cnt,
                "budget_forced_rate": round(forced_cnt / n, 4),
                "length_trunc_count": trunc_cnt,
                "empty_answer_count": empty_cnt,
            }
        )

    base_sec = next(
        (s["mean_elapsed_sec"] for s in summaries if s["run_id"] == baseline_run),
        None,
    )
    if base_sec is None and summaries:
        base_sec = summaries[0]["mean_elapsed_sec"]

    for s in summaries:
        s["latency_ratio_vs_base"] = (
            round(s["mean_elapsed_sec"] / base_sec, 2)
            if base_sec and base_sec > 0
            else 1.0
        )

    lines = [
        "# v9 통합 실험 지연시간 · 토큰 요약표",
        "",
        "| Run ID | 문항수 | 평균 지연(초) | 중앙값(초) | P95(초) | 지연 배수 | 평균 Think 토큰 | 평균 답 토큰 | 예산 강제닫힘 | 한도잘림 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['run_id']}` | {s['count']} | **{s['mean_elapsed_sec']:.2f}s** | "
            f"{s['median_elapsed_sec']:.2f}s | {s['p95_elapsed_sec']:.2f}s | "
            f"`{s['latency_ratio_vs_base']:.2f}x` | {s['mean_think_tokens']:.1f} | "
            f"{s['mean_answer_tokens']:.1f} | {s['budget_forced_count']} ({s['budget_forced_rate'] * 100:.1f}%) | "
            f"{s['length_trunc_count']} |"
        )

    report = {
        "baseline_run": baseline_run,
        "runs": summaries,
        "markdown": "\n".join(lines) + "\n",
    }
    return report


def _resolve_think_end_token_id(tokenizer: Any) -> int | None:
    """토크나이저에서 </think> 단일 토큰 ID를 탐색한다."""
    tid = tokenizer.convert_tokens_to_ids("</think>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tid, int) and tid >= 0 and tid != unk_id:
        return tid
    enc = tokenizer.encode("</think>", add_special_tokens=False)
    return int(enc[-1]) if enc else None


def _sync_dir_to_drive(local_dir: Path, drive_dir: Path | None) -> None:
    """지정된 Google Drive 경로가 마운트되어 있으면 산출물 디렉터리를 동기화한다."""
    if drive_dir is not None and Path("/content/drive/MyDrive").exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True)


def generate_v9_arm_predictions(
    *,
    model: Any,
    tokenizer: Any,
    dev_rows: list[dict[str, Any]],
    arm_cfg: dict[str, Any],
    baseline: dict[str, Any],
    out_dir: Path,
    seed_base: int = 42,
    drive_backup_dir: Path | None = None,
) -> dict[str, Any]:
    """단일 실험 설정(비사고 또는 예산 제어 Thinking)으로 추론하고 문항별 체크포인트를 남긴다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    run_id = arm_cfg["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    final_preds_path = out_dir / "predictions.jsonl"
    partial_preds_path = out_dir / "predictions.partial.jsonl"

    if (
        drive_backup_dir is not None
        and (drive_backup_dir / "predictions.jsonl").is_file()
        and not final_preds_path.is_file()
    ):
        shutil.copytree(drive_backup_dir, out_dir, dirs_exist_ok=True)

    if final_preds_path.is_file():
        done_rows = list(rows(final_preds_path))
        if len(done_rows) == len(dev_rows):
            print(
                f"[SKIP] {run_id}: 이미 {len(done_rows)}문항 추론이 완료되어 있습니다."
            )
            return {"run_id": run_id, "count": len(done_rows), "skipped": True}

    completed_by_qid: dict[int, dict[str, Any]] = {}
    if (
        drive_backup_dir is not None
        and (drive_backup_dir / "predictions.partial.jsonl").is_file()
        and not partial_preds_path.is_file()
    ):
        shutil.copy2(drive_backup_dir / "predictions.partial.jsonl", partial_preds_path)
    if partial_preds_path.is_file():
        for r in rows(partial_preds_path):
            completed_by_qid[int(r["question_id"])] = r
        print(
            f"[RESUME] {run_id}: 기존 완료 문항 {len(completed_by_qid)}/{len(dev_rows)}건 복원"
        )

    FastLanguageModel.for_inference(model)
    model.eval()
    think_end_id = _resolve_think_end_token_id(tokenizer)
    eos_id = int(tokenizer.eos_token_id)

    thinking = bool(arm_cfg.get("thinking", False))
    use_pinned = bool(arm_cfg.get("pinned_table_hints", False))
    do_sample = bool(arm_cfg.get("do_sample", False))
    temp = float(arm_cfg.get("temperature", 0.0))
    top_p = float(arm_cfg.get("top_p", 0.95))
    top_k = int(arm_cfg.get("top_k", 20))
    rep_pen = float(baseline["generation"].get("repetition_penalty", 1.0))

    # 첫 문항 시간 왜곡을 막기 위해 짧은 CUDA 커널 워밍업을 1회 수행한다.
    with torch.inference_mode():
        warm_inp = tokenizer("워밍업", return_tensors="pt").to("cuda")
        _ = model.generate(
            **warm_inp,
            max_new_tokens=2,
            do_sample=False,
            pad_token_id=eos_id,
        )
        torch.cuda.synchronize()

    with (
        torch.inference_mode(),
        partial_preds_path.open("a", encoding="utf-8") as pstream,
    ):
        for idx, r in enumerate(dev_rows, start=1):
            qid = int(r["question_id"])
            if qid in completed_by_qid:
                continue

            msgs = r["messages"]
            if use_pinned:
                _, ctx_txt = _extract_question_and_context_from_user_msg(
                    msgs[-1]["content"]
                )
                msgs = inject_pinned_hints_into_messages(msgs, ctx_txt)

            prompt_text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
            inp = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            prompt_len = int(inp["input_ids"].shape[1])
            set_seed(seed_base + qid)

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            if not thinking:
                max_new = int(arm_cfg.get("max_new_tokens", 1024))
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new,
                    "do_sample": do_sample,
                    "repetition_penalty": rep_pen,
                    "pad_token_id": eos_id,
                    "eos_token_id": eos_id,
                }
                if do_sample and temp > 0:
                    gen_kwargs.update(
                        {"temperature": temp, "top_p": top_p, "top_k": top_k}
                    )
                out_ids = model.generate(**inp, **gen_kwargs)[0, prompt_len:].tolist()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                answer = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                finish = (
                    "length"
                    if len(out_ids) >= max_new
                    and (not out_ids or out_ids[-1] != eos_id)
                    else "stop"
                )
                pred = {
                    "question_id": qid,
                    "status": "ok",
                    "run": run_id,
                    "answer": answer,
                    "document_ids": [r["document_id"]],
                    "context_sha256": r["context_sha256"],
                    "generated_tokens": len(out_ids),
                    "think_tokens": 0,
                    "answer_tokens": len(out_ids),
                    "max_new_tokens": max_new,
                    "finish_reason": finish,
                    "elapsed_sec": round(elapsed, 4),
                    "budget_forced": False,
                }
            else:
                think_budget = int(arm_cfg.get("think_budget", 512))
                answer_budget = int(arm_cfg.get("answer_budget", 512))
                total_cap = think_budget + answer_budget
                stage1_eos = (
                    [eos_id, think_end_id]
                    if (think_end_id is not None and think_end_id != eos_id)
                    else [eos_id]
                )
                s1_kwargs: dict[str, Any] = {
                    "max_new_tokens": think_budget,
                    "do_sample": do_sample,
                    "repetition_penalty": rep_pen,
                    "pad_token_id": eos_id,
                    "eos_token_id": stage1_eos,
                }
                if do_sample and temp > 0:
                    s1_kwargs.update(
                        {"temperature": temp, "top_p": top_p, "top_k": top_k}
                    )

                s1_seq = model.generate(**inp, **s1_kwargs)
                s1_ids = s1_seq[0, prompt_len:].tolist()

                ended_with_im_end = bool(s1_ids) and s1_ids[-1] == eos_id
                ended_with_think_close = (
                    think_end_id is not None
                    and bool(s1_ids)
                    and s1_ids[-1] == think_end_id
                )

                budget_forced = False
                close_ids: list[int] = []
                ans_ids: list[int] = []

                if not ended_with_im_end:
                    if ended_with_think_close:
                        prefix_ids = s1_seq
                    else:
                        budget_forced = True
                        close_ids = tokenizer.encode(
                            "\n</think>\n\n", add_special_tokens=False
                        )
                        close_tensor = torch.tensor(
                            [close_ids], device="cuda", dtype=s1_seq.dtype
                        )
                        prefix_ids = torch.cat([s1_seq, close_tensor], dim=1)

                    ans_do_sample = bool(arm_cfg.get("answer_do_sample", False))
                    s2_kwargs: dict[str, Any] = {
                        "input_ids": prefix_ids,
                        "attention_mask": torch.ones_like(prefix_ids),
                        "max_new_tokens": answer_budget,
                        "do_sample": ans_do_sample,
                        "repetition_penalty": rep_pen,
                        "pad_token_id": eos_id,
                        "eos_token_id": eos_id,
                    }
                    if ans_do_sample and temp > 0:
                        s2_kwargs.update(
                            {"temperature": temp, "top_p": top_p, "top_k": top_k}
                        )
                    p2_len = int(prefix_ids.shape[1])
                    s2_seq = model.generate(**s2_kwargs)
                    ans_ids = s2_seq[0, p2_len:].tolist()

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                combined_ids = s1_ids + close_ids + ans_ids
                raw_decoded = tokenizer.decode(combined_ids, skip_special_tokens=True)
                think_txt, final_ans, _ = parse_thinking_response(raw_decoded)
                if not final_ans and ans_ids:
                    final_ans = tokenizer.decode(
                        ans_ids, skip_special_tokens=True
                    ).strip()

                last_tok = ans_ids[-1] if ans_ids else (s1_ids[-1] if s1_ids else -1)
                finish = (
                    "length"
                    if (
                        not ended_with_im_end
                        and len(ans_ids) >= answer_budget
                        and last_tok != eos_id
                    )
                    else "stop"
                )
                pred = {
                    "question_id": qid,
                    "status": "ok",
                    "run": run_id,
                    "answer": final_ans,
                    "document_ids": [r["document_id"]],
                    "context_sha256": r["context_sha256"],
                    "generated_tokens": len(combined_ids),
                    "think_tokens": len(s1_ids),
                    "answer_tokens": len(ans_ids),
                    "max_new_tokens": total_cap,
                    "finish_reason": finish,
                    "elapsed_sec": round(elapsed, 4),
                    "budget_forced": budget_forced,
                    "think_preview": think_txt[:240],
                }

            completed_by_qid[qid] = pred
            pstream.write(json.dumps(pred, ensure_ascii=False) + "\n")
            pstream.flush()

            if idx % 20 == 0 or idx == len(dev_rows):
                print(
                    f"[{run_id}] {len(completed_by_qid)}/{len(dev_rows)} 완료 "
                    f"(최근 Q{qid}: {pred['elapsed_sec']:.2f}s, "
                    f"think={pred['think_tokens']}, ans={pred['answer_tokens']}, forced={pred['budget_forced']})"
                )
                _sync_dir_to_drive(out_dir, drive_backup_dir)

    ordered_preds = [completed_by_qid[int(r["question_id"])] for r in dev_rows]
    _write_jsonl(final_preds_path, ordered_preds)
    eval_manifest = {
        "run_id": run_id,
        "description": arm_cfg.get("description", ""),
        "count": len(ordered_preds),
        "arm_config": arm_cfg,
    }
    _save_json_overwrite(out_dir / "eval_manifest.json", eval_manifest)
    _sync_dir_to_drive(out_dir, drive_backup_dir)
    return eval_manifest


def _sum_completion_logprob_sliced(
    model: Any, input_ids: list[int], prompt_len: int, comp_targets: list[int]
) -> Any:
    """메모리 절약을 위해 응답 구간 로짓만 슬라이싱하여 정답 토큰 로그확률 합계를 구한다."""
    import torch
    import torch.nn.functional as F

    comp_len = len(comp_targets)
    x = torch.tensor([input_ids], device="cuda", dtype=torch.long)
    attn = torch.ones_like(x)
    comp_logits = forward_completion_logits(
        model, x, attn, prompt_len, comp_len, strategy="full_slice"
    ).float()
    log_probs = F.log_softmax(comp_logits, dim=-1)
    targets = torch.tensor(comp_targets, device="cuda", dtype=torch.long).view(
        1, comp_len, 1
    )
    tok_logps = log_probs.gather(-1, targets).squeeze(0).squeeze(-1)
    return tok_logps.sum()


def run_short_ln_dpo_on_loaded_c5(
    *,
    model: Any,
    tokenizer: Any,
    dpo_cfg: dict[str, Any],
    dpo_dataset_dir: Path,
    dev_rows: list[dict[str, Any]],
    baseline: dict[str, Any],
    lora_cfg: dict[str, Any],
    out_dir: Path,
    seed: int = 42,
    max_seq_length: int = 8192,
    drive_backup_dir: Path | None = None,
) -> dict[str, Any]:
    """적재된 c5 어댑터 위에서 초기 c5 참조분포 대비 초단기 길이정규화 DPO를 수행하고 추론한다."""
    from unsloth import FastLanguageModel
    import torch
    from transformers import get_cosine_schedule_with_warmup, set_seed

    run_id = dpo_cfg["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if (
        drive_backup_dir is not None
        and (drive_backup_dir / "predictions.jsonl").is_file()
        and not (out_dir / "predictions.jsonl").is_file()
    ):
        shutil.copytree(drive_backup_dir, out_dir, dirs_exist_ok=True)

    if (out_dir / "predictions.jsonl").is_file() and (
        out_dir / "run_manifest.json"
    ).is_file():
        print(f"[SKIP] {run_id}: 이미 DPO 학습 및 추론이 완료되어 있습니다.")
        return {"run_id": run_id, "skipped": True}

    set_seed(seed)
    pair_rows = list(rows(dpo_dataset_dir / "dpo_pairs.jsonl"))
    ds_manifest = load(dpo_dataset_dir / "dataset_manifest.json")
    require(
        ds_manifest.get("leakage_checked") is True,
        "DPO 매니페스트의 leakage_checked가 참이어야 합니다.",
    )

    encoded_pairs: list[dict[str, Any]] = []
    for r in pair_rows:
        c_ids, c_labels = encode_example(
            tokenizer,
            r["messages"],
            r["chosen"],
            max_seq_length=max_seq_length,
            thinking=False,
        )
        r_ids, r_labels = encode_example(
            tokenizer,
            r["messages"],
            r["rejected"],
            max_seq_length=max_seq_length,
            thinking=False,
        )
        p_len_c, c_targets = extract_completion_span(c_labels)
        p_len_r, r_targets = extract_completion_span(r_labels)
        _ = completion_logit_slice_bounds(p_len_c, len(c_targets))
        encoded_pairs.append(
            {
                "question_id": int(r["question_id"]),
                "c_ids": c_ids,
                "c_prompt_len": p_len_c,
                "c_targets": c_targets,
                "r_ids": r_ids,
                "r_prompt_len": p_len_r,
                "r_targets": r_targets,
            }
        )

    # c5 어댑터 초기 상태 자체가 신뢰 영역 기준(pi_ref = pi_c5)이 되도록 로그확률을 1회 캐싱한다.
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for item in encoded_pairs:
            item["ref_c_sum"] = float(
                _sum_completion_logprob_sliced(
                    model, item["c_ids"], item["c_prompt_len"], item["c_targets"]
                ).item()
            )
            item["ref_r_sum"] = float(
                _sum_completion_logprob_sliced(
                    model, item["r_ids"], item["r_prompt_len"], item["r_targets"]
                ).item()
            )
    print(f"[{run_id}] c5 초기 참조 로그확률 캐싱 완료 ({len(encoded_pairs)}쌍)")

    accum = int(dpo_cfg.get("gradient_accumulation_steps", 8))
    epochs = int(dpo_cfg.get("num_train_epochs", 1))
    lr = float(dpo_cfg.get("learning_rate", 5e-6))
    wd = float(dpo_cfg.get("weight_decay", 0.01))
    beta = float(dpo_cfg.get("beta", 0.15))
    nll_alpha = float(dpo_cfg.get("nll_alpha", 0.20))

    steps_per_epoch = math.ceil(len(encoded_pairs) / accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * float(dpo_cfg.get("warmup_ratio", 0.1)))

    FastLanguageModel.for_training(model)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    rng = random.Random(seed)
    step_logs: list[dict[str, Any]] = []
    global_step = 0

    for ep in range(1, epochs + 1):
        order = list(range(len(encoded_pairs)))
        rng.shuffle(order)
        for start in range(0, len(order), accum):
            batch_idx = order[start : start + accum]
            optimizer.zero_grad(set_to_none=True)
            loss_vals: list[float] = []
            margin_vals: list[float] = []

            for idx in batch_idx:
                it = encoded_pairs[idx]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pi_c_sum = _sum_completion_logprob_sliced(
                        model, it["c_ids"], it["c_prompt_len"], it["c_targets"]
                    )
                    pi_r_sum = _sum_completion_logprob_sliced(
                        model, it["r_ids"], it["r_prompt_len"], it["r_targets"]
                    )
                    terms = compute_length_normalized_dpo_terms(
                        pi_c_sum=pi_c_sum,
                        c_len=len(it["c_targets"]),
                        pi_r_sum=pi_r_sum,
                        r_len=len(it["r_targets"]),
                        ref_c_sum=it["ref_c_sum"],
                        ref_r_sum=it["ref_r_sum"],
                        beta=beta,
                        nll_alpha=nll_alpha,
                    )
                    micro_loss = terms["total_loss"] / len(batch_idx)
                micro_loss.backward()
                loss_vals.append(float(terms["total_loss"].detach().item()))
                margin_vals.append(float(terms["margin"].detach().item()))

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            mean_loss = sum(loss_vals) / len(loss_vals)
            mean_margin = sum(margin_vals) / len(margin_vals)
            step_logs.append(
                {
                    "epoch": ep,
                    "step": global_step,
                    "loss": round(mean_loss, 5),
                    "margin": round(mean_margin, 5),
                    "lr": scheduler.get_last_lr()[0],
                }
            )
            print(
                f"[{run_id}] epoch={ep}/{epochs} step={global_step}/{total_steps} "
                f"loss={mean_loss:.4f} margin={mean_margin:.4f}"
            )

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    arm_eval_cfg = {
        "run_id": run_id,
        "description": dpo_cfg.get("description", ""),
        "thinking": False,
        "do_sample": False,
        "temperature": 0.0,
        "max_new_tokens": int(baseline["generation"]["max_new_tokens"]),
        "pinned_table_hints": False,
    }
    generate_v9_arm_predictions(
        model=model,
        tokenizer=tokenizer,
        dev_rows=dev_rows,
        arm_cfg=arm_eval_cfg,
        baseline=baseline,
        out_dir=out_dir,
        seed_base=seed,
        drive_backup_dir=drive_backup_dir,
    )

    run_manifest = {
        "run_id": run_id,
        "method": "short_length_normalized_dpo_from_c5",
        "base_model": baseline["model"],
        "revision": baseline["revision"],
        "adapter_path": "adapter/",
        "prompt_id": baseline["prompt_id"],
        "generation": baseline["generation"],
        "train_ids": ds_manifest["train_ids"],
        "dev_ids": ds_manifest["dev_ids"],
        "leakage_checked": True,
        "training": dpo_cfg,
        "lora": lora_cfg,
        "step_logs": step_logs,
    }
    validate_run_manifest(run_manifest)
    _save_json_overwrite(out_dir / "run_manifest.json", run_manifest)
    _sync_dir_to_drive(out_dir, drive_backup_dir)
    return run_manifest


def run_v9_colab_suite(
    *,
    suite_config_path: Path,
    dataset_root: Path,
    out_root: Path,
    drive_backup_root: Path | None = None,
    drive_root: Path = Path("/content/drive/MyDrive"),
    enabled_arms: set[str] | None = None,
) -> dict[str, Any]:
    """단일 GPU 세션에서 모델 재로드를 최소화하여 v9 전체 실험군을 순차 실행·백업한다."""
    from unsloth import FastLanguageModel
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    suite_cfg = load(suite_config_path)
    baseline = load_baseline()
    seed = int(suite_cfg.get("seed", 42))
    max_seq_len = int(suite_cfg.get("max_seq_length", 11264))
    dev_jsonl = dataset_root / "dev1_eval/dev.jsonl"
    dev_rows = list(rows(dev_jsonl))
    require(bool(dev_rows), f"Dev 평가셋이 비어 있습니다: {dev_jsonl}")

    def _is_enabled(run_id: str) -> bool:
        return enabled_arms is None or run_id in enabled_arms

    base_arms = [a for a in suite_cfg.get("base_arms", []) if _is_enabled(a["run_id"])]
    adapter_arms = [
        a for a in suite_cfg.get("adapter_arms", []) if _is_enabled(a["run_id"])
    ]
    routed_arms = [
        a for a in suite_cfg.get("routed_arms", []) if _is_enabled(a["run_id"])
    ]
    dpo_cfg = dict(suite_cfg.get("short_ln_dpo") or {})
    run_dpo = bool(dpo_cfg.get("enabled", False)) and _is_enabled(
        dpo_cfg.get("run_id", "")
    )

    model = None
    tokenizer = None
    if base_arms or adapter_arms or run_dpo:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=baseline["model"],
            revision=baseline["revision"],
            max_seq_length=max_seq_len,
            dtype=torch.bfloat16,
            load_in_4bit=True,
            device_map={"": 0},
        )

    # 1단계: 무튜닝 P0 기반 실험군(비사고 기준선 + Thinking 예산 스윕) 실행
    for arm in base_arms:
        rid = arm["run_id"]
        bdir = None if drive_backup_root is None else (drive_backup_root / rid)
        generate_v9_arm_predictions(
            model=model,
            tokenizer=tokenizer,
            dev_rows=dev_rows,
            arm_cfg=arm,
            baseline=baseline,
            out_dir=out_root / rid,
            seed_base=seed,
            drive_backup_dir=bdir,
        )

    # 2단계: 현행 챔피언 c5 어댑터 1회 적재 후 c5 추론군 + 초단기 DPO 연속 실행
    if adapter_arms or run_dpo:
        try:
            c5_dir = resolve_adapter_path(
                suite_cfg["incumbent_adapter"], drive_root=drive_root
            )
        except FileNotFoundError as exc:
            print(f"[WARN] c5 어댑터를 찾지 못해 c5 의존 실험을 건너뜁니다: {exc}")
            c5_dir = None

        if c5_dir is not None:
            adapter_cfg = load(c5_dir / "adapter_config.json")
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(adapter_cfg["r"]),
                lora_alpha=int(adapter_cfg["lora_alpha"]),
                lora_dropout=float(adapter_cfg.get("lora_dropout", 0.0)),
                target_modules=list(adapter_cfg["target_modules"]),
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=seed,
            )
            init_weights = load_file(str(c5_dir / "adapter_model.safetensors"))
            res = set_peft_model_state_dict(model, init_weights)
            lora_missing = [k for k in res.missing_keys if "lora_" in k]
            require(
                not res.unexpected_keys and not lora_missing,
                f"c5 어댑터 가중치 매핑 불일치: {lora_missing[:5]}",
            )
            print(f"[LOADED] c5 어댑터 적재 완료: {c5_dir}")

            for arm in adapter_arms:
                rid = arm["run_id"]
                bdir = None if drive_backup_root is None else (drive_backup_root / rid)
                generate_v9_arm_predictions(
                    model=model,
                    tokenizer=tokenizer,
                    dev_rows=dev_rows,
                    arm_cfg=arm,
                    baseline=baseline,
                    out_dir=out_root / rid,
                    seed_base=seed,
                    drive_backup_dir=bdir,
                )

            if run_dpo:
                rid = dpo_cfg["run_id"]
                bdir = None if drive_backup_root is None else (drive_backup_root / rid)
                run_short_ln_dpo_on_loaded_c5(
                    model=model,
                    tokenizer=tokenizer,
                    dpo_cfg=dpo_cfg,
                    dpo_dataset_dir=dataset_root / "v9_short_lndpo",
                    dev_rows=dev_rows,
                    baseline=baseline,
                    lora_cfg={
                        "r": int(adapter_cfg["r"]),
                        "lora_alpha": int(adapter_cfg["lora_alpha"]),
                        "lora_dropout": float(adapter_cfg.get("lora_dropout", 0.0)),
                        "target_modules": list(adapter_cfg["target_modules"]),
                    },
                    out_dir=out_root / rid,
                    seed=seed,
                    max_seq_length=int(
                        suite_cfg.get("dpo_data", {}).get("max_seq_length", 8192)
                    ),
                    drive_backup_dir=bdir,
                )

    # 3단계: 조건부 사고 라우팅(Selective Thinking) 하이브리드 예측 즉시 합성
    for r_arm in routed_arms:
        rid = r_arm["run_id"]
        if r_arm.get("fast_preds_rel"):
            fast_p = dataset_root / r_arm["fast_preds_rel"]
        else:
            fast_p = out_root / r_arm["fast_run"] / "predictions.jsonl"
        think_p = out_root / r_arm["think_run"] / "predictions.jsonl"
        if fast_p.is_file() and think_p.is_file():
            out_p = out_root / rid / "predictions.jsonl"
            synthesize_routed_predictions(
                dev_jsonl=dev_jsonl,
                fast_preds_path=fast_p,
                think_preds_path=think_p,
                out_preds_path=out_p,
                run_label=rid,
            )
            if drive_backup_root is not None:
                _sync_dir_to_drive(out_root / rid, drive_backup_root / rid)
        else:
            print(
                f"[SKIP-ROUTE] {rid}: 선행 예측 파일이 부족합니다 ({fast_p}, {think_p})"
            )

    # 4단계: 전체 실험군 지연시간·토큰·잘림 종합 리포트 저장
    summary = summarize_v9_runs(out_root)
    _save_json_overwrite(out_root / "v9_latency_summary.json", summary)
    (out_root / "v9_latency_summary.md").write_text(
        summary["markdown"], encoding="utf-8"
    )
    if drive_backup_root is not None and Path("/content/drive/MyDrive").exists():
        drive_backup_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            out_root / "v9_latency_summary.json",
            drive_backup_root / "v9_latency_summary.json",
        )
        shutil.copy2(
            out_root / "v9_latency_summary.md",
            drive_backup_root / "v9_latency_summary.md",
        )
    print("\n" + summary["markdown"])
    return summary


def main() -> None:
    """명령줄 진입점: prepare(데이터·번들 생성), run-suite(Colab 일괄 실행), summarize를 지원한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="v9 데이터셋 및 Colab 업로드 번들 생성")
    p_prep.add_argument(
        "--suite-config",
        type=Path,
        default=PIPELINE_DIR / "configs/v9_breakthrough_suite.json",
    )
    p_prep.add_argument("--out-dir", type=Path, default=V9_DEFAULT_OUT)
    p_prep.add_argument("--no-bundle", action="store_true")

    p_run = sub.add_parser("run-suite", help="Colab GPU에서 v9 전체 실험군 순차 실행")
    p_run.add_argument(
        "--suite-config",
        type=Path,
        default=PIPELINE_DIR / "configs/v9_breakthrough_suite.json",
    )
    p_run.add_argument("--dataset-root", type=Path, default=V9_DEFAULT_OUT / "datasets")
    p_run.add_argument("--out-root", type=Path, default=V9_DEFAULT_OUT / "runs")
    p_run.add_argument("--drive-backup-root", type=Path, default=None)
    p_run.add_argument(
        "--drive-root", type=Path, default=Path("/content/drive/MyDrive")
    )
    p_run.add_argument("--only-arms", nargs="*", default=None)

    p_sum = sub.add_parser(
        "summarize", help="완료된 실험군의 지연시간·토큰 요약표 생성"
    )
    p_sum.add_argument("--runs-root", type=Path, default=V9_DEFAULT_OUT / "runs")

    args = parser.parse_args()
    if args.cmd == "prepare":
        res = prepare_v9_experiment_assets(
            suite_config_path=args.suite_config,
            out_dir=args.out_dir,
            pack_bundle=not args.no_bundle,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "run-suite":
        enabled = set(args.only_arms) if args.only_arms else None
        run_v9_colab_suite(
            suite_config_path=args.suite_config,
            dataset_root=args.dataset_root,
            out_root=args.out_root,
            drive_backup_root=args.drive_backup_root,
            drive_root=args.drive_root,
            enabled_arms=enabled,
        )
    elif args.cmd == "summarize":
        rep = summarize_v9_runs(args.runs_root)
        print(rep["markdown"])


if __name__ == "__main__":
    main()
