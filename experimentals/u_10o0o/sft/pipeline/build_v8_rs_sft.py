"""v8 순수 SFT용 다중 롤아웃 병합, 결정론적 산식·반올림 검증 및 컨텍스트 균형 데이터 조립기."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
import operator
from pathlib import Path
import random
import re
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v6_targeted import _build_dev_records  # noqa: E402
from build_v7_rs_sft import (  # noqa: E402
    DRAFT_KEY_PATH,
    _BOLD_SPAN_RE,
    _BULLET_LINE_RE,
    _load_key_by_qid,
    _pick_p0_best_draft,
    _save_overwrite,
    _write_jsonl,
    filter_single_candidate,
    validate_v7_dataset_guardrails,
)
from rollout_v7 import _ctx_bucket, classify_rollout_stratum  # noqa: E402
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import digest, load, require, rows  # noqa: E402

V7_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs"
V8_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v8_rs"

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_UNIT_STRIP_RE = re.compile(
    r"(?:백만원|천원|억원|조원|만달러|달러|원|천주|주|명|개|건|회|배|%p|%)"
)
_EQ_LHS_TAIL_RE = re.compile(r"([\(\)\d,\.\s\+\-\*/×÷]+)$")
_EQ_RHS_RE = re.compile(
    r"^\s*(?:약\s*)?([+-]?\d[\d,]*(?:\.\d+)?)\s*(%|%p|원|백만원|억원|천원|조원|천주|주|명|개|건|회|배)?"
)
_DATE_RANGE_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}\s*[-~]\s*(?:19|20)?\d{2}(?!\d)")
_ARITH_EXPR_RE = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*(?:[\+\-\*/×÷]|/(?=\s*[\(\d]))\s*\(?\s*\d[\d,]*(?:\.\d+)?"
)


def _eval_math_ast(node: ast.AST) -> float:
    """허용된 사칙연산 AST 노드만 안전하게 계산한다."""
    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_eval_math_ast(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        right = _eval_math_ast(node.right)
        if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
            raise ZeroDivisionError("0으로 나눌 수 없습니다.")
        return float(_SAFE_BINOPS[type(node.op)](_eval_math_ast(node.left), right))
    raise ValueError("지원하지 않는 수식 구문입니다.")


def safe_eval_arithmetic_expr(expr: str) -> float | None:
    """한국어 숫자·연산 기호(×, ÷)가 포함된 수식을 정적 파싱으로 계산한다."""
    cleaned = _UNIT_STRIP_RE.sub("", expr)
    cleaned = cleaned.replace(",", "").replace("×", "*").replace("÷", "/").strip()
    if not cleaned or not re.fullmatch(r"[\d\.\+\-\*/\(\)\s]+", cleaned):
        return None
    if not any(op in cleaned[1:] for op in ("+", "-", "*", "/")):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_math_ast(tree)
        if val != val or val in (float("inf"), float("-inf")):
            return None
        return val
    except Exception:
        return None


def has_inline_derivation(answer: str) -> bool:
    """답변 본문에 단순 연도 범위가 아닌 실제 사칙연산 도출식이 포함됐는지 확인한다."""
    masked = _DATE_RANGE_RE.sub(" ", str(answer or ""))
    if "=" in masked or "≈" in masked or "÷" in masked or "×" in masked:
        return bool(_ARITH_EXPR_RE.search(masked)) or (
            "=" in masked and bool(re.search(r"\d", masked))
        )
    return bool(_ARITH_EXPR_RE.search(masked))


def _trim_unmatched_parens(expr: str) -> str:
    """괄호 문맥 내부 수식에서 좌변 바깥의 여분 여는 괄호만 정리한다."""
    s = expr.strip()
    while s.startswith("(") and s.count("(") > s.count(")"):
        s = s[1:].lstrip()
    return s


def verify_inline_arithmetic(answer: str) -> tuple[bool, list[str]]:
    """답변 내 명시된 '수식 = 결과' 항목들의 수치·반올림 정합성을 O(n)으로 검증한다."""
    text = str(answer or "")
    if "=" not in text and "≈" not in text:
        return True, []

    issues: list[str] = []
    for pos, op_sym in enumerate(text):
        if op_sym not in ("=", "≈"):
            continue
        left_slice = _UNIT_STRIP_RE.sub("", text[max(0, pos - 120) : pos])
        m_lhs = _EQ_LHS_TAIL_RE.search(left_slice)
        m_rhs = _EQ_RHS_RE.match(text[pos + 1 : pos + 48])
        if not m_lhs or not m_rhs:
            continue
        lhs_raw = _trim_unmatched_parens(m_lhs.group(1))
        rhs_raw = m_rhs.group(1)
        rhs_unit = m_rhs.group(2) or ""
        after_rhs = text[pos + 1 + m_rhs.end() :].lstrip()
        # 우변 직후에 사칙연산 기호가 이어지면 중간 전개식(= 분자 / 분모 × 100 ≈ 결과)이므로 최종 등호에서 검증한다.
        if not rhs_unit and re.match(r"^(?:[\/÷\*×]|\+\s*\d|-\s*\d)", after_rhs):
            continue
        is_truncated = after_rhs.startswith(("...", "…"))

        lhs_val = safe_eval_arithmetic_expr(lhs_raw)
        if lhs_val is None:
            continue
        try:
            rhs_val = float(rhs_raw.replace(",", ""))
        except ValueError:
            continue

        cands = [lhs_val]
        if rhs_unit in ("%", "%p"):
            cands.append(lhs_val * 100.0)

        dec_places = len(rhs_raw.split(".", 1)[1]) if "." in rhs_raw else 0
        ok_match = False
        for cv in cands:
            diff = abs(cv - rhs_val)
            rel = diff / max(abs(cv), 1.0)
            scale = 1.05 if is_truncated else 0.75
            round_tol = (
                scale * (10.0 ** (-dec_places)) + 1e-6
                if op_sym == "=" and dec_places > 0
                else max(0.025 * abs(cv), 1.0)
            )
            if op_sym == "=" and dec_places > 0 and diff <= round_tol:
                ok_match = True
                break
            if op_sym == "≈" and (
                diff <= max(0.03 * abs(cv), 1.5 * (10.0 ** (-dec_places)))
            ):
                ok_match = True
                break
            if dec_places == 0 and rel <= 0.015:
                ok_match = True
                break
        if not ok_match:
            issues.append(
                f"arithmetic_mismatch:{lhs_raw.strip()}={rhs_raw}(calc={lhs_val:.4g})"
            )
    return (not issues), issues


def pick_best_onpolicy_candidate_v8(
    candidates: list[dict[str, Any]],
    *,
    primary_stratum: str,
    context_chars: int,
) -> dict[str, Any]:
    """Stage-2 통과 후보 중 산식 포함·적정 길이·저마크다운 균형이 가장 좋은 궤적을 고른다."""
    need_calc = primary_stratum in ("calc_and_table", "pct_point_and_unit_trap")
    target_len = 220.0 if context_chars >= 3000 else 160.0

    def _score(c: dict[str, Any]) -> tuple[int, int, int, float, int]:
        ans = str(c.get("answer") or "")
        math_ok, _ = verify_inline_arithmetic(ans)
        math_pen = 0 if math_ok else 1
        deriv_pen = 0 if (not need_calc or has_inline_derivation(ans)) else 1
        bolds = len(_BOLD_SPAN_RE.findall(ans))
        bullets = len(_BULLET_LINE_RE.findall(ans))
        fluff_pen = 1 if (bolds > 0 or bullets > 0) else 0
        # 3k-6k/6k+ 다중팩트에서 80자 미만 과압축을 피하고 목표 길이 대역을 선호한다.
        short_pen = 1 if (context_chars >= 3000 and len(ans) < 85) else 0
        return (
            math_pen,
            deriv_pen + short_pen,
            fluff_pen,
            abs(len(ans) - target_len),
            len(ans),
        )

    return min(candidates, key=_score)


def _load_merged_pools(
    *,
    rollout_files: list[Path],
    stage2_dirs: list[Path],
    surgical_dirs: list[Path],
    corpus: Any,
    blocked_ids: set[int],
    blocked_groups: set[Any],
    key_by_qid: dict[int, dict[str, Any]],
) -> tuple[
    dict[int, list[dict[str, Any]]],
    dict[int, int],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
]:
    """v7·v8 다중 롤아웃, Stage-2 채점 및 Surgical 수정 풀을 단일 안전한 사전으로 병합한다."""

    def _is_safe(qid: int) -> bool:
        return (
            qid in corpus.qa
            and qid not in blocked_ids
            and corpus.group(qid) not in blocked_groups
        )

    rollout_by_qid: dict[int, dict[str, Any]] = {}
    for rp in rollout_files:
        if rp.is_file():
            for rec in rows(rp):
                qid = int(rec["question_id"])
                if _is_safe(qid):
                    rollout_by_qid[qid] = rec

    passed_cands_by_qid: dict[int, list[dict[str, Any]]] = {}
    judged_counts_by_qid: Counter[int] = Counter()
    seen_cands: set[tuple[int, int]] = set()
    for s2_dir in stage2_dirs:
        if not s2_dir.is_dir():
            continue
        for fp in sorted(s2_dir.glob("out_*.json")):
            for row in load(fp):
                qid = int(row["question_id"])
                if not _is_safe(qid):
                    continue
                judged_counts_by_qid[qid] += 1
                if row.get("grade") != "완전 충족":
                    continue
                s_idx = row.get("sample_idx")
                if (
                    s_idx is None
                    and isinstance(row.get("candidate_id"), str)
                    and "_s" in row["candidate_id"]
                ):
                    try:
                        s_idx = int(row["candidate_id"].rsplit("_s", 1)[-1])
                    except ValueError:
                        s_idx = None
                s_key = (qid, -1 if s_idx is None else int(s_idx))
                if s_key in seen_cands:
                    continue
                ans = str(row.get("answer") or "").strip()
                if not ans and qid in rollout_by_qid:
                    for c in rollout_by_qid[qid].get("candidates") or []:
                        if s_idx is not None and int(c["sample_idx"]) == int(s_idx):
                            ans = str(c["answer"]).strip()
                            break
                if not ans:
                    continue
                seen_cands.add(s_key)
                passed_cands_by_qid.setdefault(qid, []).append(
                    {
                        "question_id": qid,
                        "sample_idx": 0 if s_idx is None else int(s_idx),
                        "answer": ans,
                    }
                )

    surgical_by_qid: dict[int, dict[str, Any]] = {}
    for s_dir in surgical_dirs:
        if not s_dir.is_dir():
            continue
        for fp in sorted(s_dir.glob("out_*.json")):
            for row in load(fp):
                qid = int(row["question_id"])
                if not _is_safe(qid) or qid in passed_cands_by_qid:
                    continue
                ans = str(row.get("answer") or "").strip()
                if not ans:
                    continue
                math_ok, _ = verify_inline_arithmetic(ans)
                if not math_ok:
                    continue
                draft_len = int(row.get("p0_draft_char_len") or 0)
                if not draft_len and qid in rollout_by_qid:
                    draft_c = _pick_p0_best_draft(
                        list(rollout_by_qid[qid].get("candidates") or [])
                    )
                    draft_len = len(str(draft_c.get("answer") or "").strip())
                surgical_by_qid[qid] = {
                    "question_id": qid,
                    "answer": ans,
                    "target_error": str(row.get("target_error") or "요구 항목 누락"),
                    "p0_draft_char_len": draft_len,
                }

    return (
        passed_cands_by_qid,
        dict(judged_counts_by_qid),
        rollout_by_qid,
        surgical_by_qid,
    )


def _pack_v8_train_bundle(out_dir: Path, config_paths: list[Path]) -> Path:
    """Colab 2회차 v8 3-arm 학습 스윕에 필요한 코드·설정·데이터셋 번들을 압축한다."""
    bundle_path = out_dir / "colab_v8_train_bundle.zip"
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
        *config_paths,
        out_dir / "datasets",
    ]

    def _arc_name(p: Path) -> str:
        for base in (ROOT, out_dir):
            try:
                return p.relative_to(base).as_posix()
            except ValueError:
                continue
        return p.name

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


def assemble_v8_datasets(
    *,
    config_paths: list[Path],
    rollout_files: list[Path],
    stage2_dirs: list[Path],
    surgical_dirs: list[Path],
    dev1_ids_path: Path,
    dev2_ids_path: Path,
    draft_key_path: Path = DRAFT_KEY_PATH,
    out_dir: Path = V8_OUT_DIR,
    require_surgical_derivation: bool = True,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """On-Policy 확장 풀과 산식 검증 완료 Surgical 풀을 컨텍스트 비율에 맞춰 v8 학습셋으로 조립한다."""
    corpus = load_train_dev_corpus()
    baseline = load_baseline()
    key_by_qid = _load_key_by_qid(draft_key_path)
    dev1_ids = [int(x) for x in load(dev1_ids_path)]
    dev2_ids = [int(x) for x in load(dev2_ids_path)]
    blocked_ids = set(dev1_ids) | set(dev2_ids)
    blocked_groups = {corpus.group(q) for q in blocked_ids} | set(
        corpus.protected_groups
    )

    passed_cands_by_qid, judged_counts_by_qid, rollout_by_qid, surgical_by_qid = (
        _load_merged_pools(
            rollout_files=rollout_files,
            stage2_dirs=stage2_dirs,
            surgical_dirs=surgical_dirs,
            corpus=corpus,
            blocked_ids=blocked_ids,
            blocked_groups=blocked_groups,
            key_by_qid=key_by_qid,
        )
    )

    pool_records_by_qid: dict[int, dict[str, Any]] = {}
    skipped_surgical_no_deriv = 0

    for qid, passed in passed_cands_by_qid.items():
        qa_row = corpus.qa[qid]
        ctx = "\n\n".join(
            corpus.docs[d]["text"] for d in qa_row["expected_document_ids"]
        )
        rec_meta = rollout_by_qid.get(qid, {})
        k_total = len(rec_meta.get("candidates") or []) or 4
        prim, flags, _ = classify_rollout_stratum(
            qa_row["question"], ctx, key_by_qid.get(qid)
        )
        raw_cands = list(rec_meta.get("candidates") or [])
        stage1_n = (
            sum(
                1
                for c in raw_cands
                if filter_single_candidate(
                    question_id=qid,
                    answer=str(c.get("answer") or ""),
                    finish_reason=str(c.get("finish_reason") or "stop"),
                    key_item=key_by_qid.get(qid),
                )[0]
            )
            if raw_cands
            else len(passed)
        )
        judged_n = judged_counts_by_qid.get(qid, len(passed))
        is_all_pass = (stage1_n >= k_total) and (len(passed) >= judged_n)
        tier = "anchor" if is_all_pass else "frontier"
        best_c = pick_best_onpolicy_candidate_v8(
            passed,
            primary_stratum=str(rec_meta.get("primary_stratum", prim)),
            context_chars=len(ctx),
        )
        pool_records_by_qid[qid] = {
            "question_id": qid,
            "group_id": corpus.group(qid),
            "document_id": qa_row["expected_document_ids"][0],
            "tier": tier,
            "source_kind": f"v8_rs_{tier}",
            "target_error": "정상 대조" if tier == "anchor" else str(prim),
            "primary_stratum": rec_meta.get("primary_stratum", prim),
            "feature_flags": rec_meta.get("feature_flags", flags),
            "context_chars": len(ctx),
            "p0_draft_char_len": len(best_c["answer"]),
            "messages": build_oracle_messages(qa_row, corpus.docs, baseline=baseline),
            "teacher_answer": best_c["answer"],
        }

    max_surg_ratio = max(
        (
            float(load(cp)["data"].get("max_surgical_len_ratio", 1.35))
            for cp in config_paths
        ),
        default=1.35,
    )
    skipped_surgical_len = 0

    for qid, s_info in surgical_by_qid.items():
        qa_row = corpus.qa[qid]
        ctx = "\n\n".join(
            corpus.docs[d]["text"] for d in qa_row["expected_document_ids"]
        )
        rec_meta = rollout_by_qid.get(qid, {})
        prim, flags, _ = classify_rollout_stratum(
            qa_row["question"], ctx, key_by_qid.get(qid)
        )
        ans = s_info["answer"]
        draft_len = int(s_info.get("p0_draft_char_len") or 0)
        if draft_len > 0 and len(ans) > max(int(draft_len * max_surg_ratio), 100):
            skipped_surgical_len += 1
            continue
        # 계산·방향 오류 타깃 또는 비율(%) 도출 Surgical 답안에 연산식이 전혀 없으면 v8 풀에서 배제한다.
        if require_surgical_derivation and (
            s_info["target_error"] == "계산·방향 오류"
            or (
                "pct_point_and_unit_trap" in flags
                and any(
                    w in qa_row["question"]
                    for w in ("증감률", "증가율", "감소율", "비중", "비율", "몇 %")
                )
            )
        ):
            if ("%" in ans or re.search(r"\d", ans)) and not has_inline_derivation(ans):
                skipped_surgical_no_deriv += 1
                continue
        pool_records_by_qid[qid] = {
            "question_id": qid,
            "group_id": corpus.group(qid),
            "document_id": qa_row["expected_document_ids"][0],
            "tier": "surgical",
            "source_kind": "v8_surgical_verified",
            "target_error": s_info["target_error"],
            "primary_stratum": rec_meta.get("primary_stratum", prim),
            "feature_flags": rec_meta.get("feature_flags", flags),
            "context_chars": len(ctx),
            "p0_draft_char_len": s_info["p0_draft_char_len"],
            "messages": build_oracle_messages(qa_row, corpus.docs, baseline=baseline),
            "teacher_answer": ans,
        }

    dev1_records = _build_dev_records(dev1_ids, corpus, baseline)
    dev2_records = _build_dev_records(dev2_ids, corpus, baseline)
    _write_jsonl(out_dir / "datasets/dev1_eval/dev.jsonl", dev1_records)
    _write_jsonl(out_dir / "datasets/dev2_eval/dev.jsonl", dev2_records)

    cfg_summaries: list[dict[str, Any]] = []
    for cfg_path in config_paths:
        cfg = load(cfg_path)
        run_id = cfg["run_id"]
        dcfg = cfg["data"]
        seed = int(cfg["seed"])
        target_total = int(dcfg.get("target_total", 1050))
        max_per_group = int(dcfg.get("max_per_group", 4))
        ratios = dict(
            dcfg.get("tier_ratios")
            or {"frontier": 0.30, "anchor": 0.46, "surgical": 0.24}
        )
        ctx_quotas = dict(
            dcfg.get("ctx_bucket_quotas") or {"<3k": 270, "3k-6k": 430, "6k+": 350}
        )
        min_sparse = int(dcfg.get("min_sparse_nonzero", 35))
        min_row_ex = int(dcfg.get("min_row_unit_exception", 35))

        rng = random.Random(seed)
        tie = {q: rng.random() for q in pool_records_by_qid}
        selected_qids: list[int] = []
        selected_set: set[int] = set()
        group_counts: Counter[Any] = Counter()
        tier_counts: Counter[str] = Counter()
        ctx_counts: Counter[str] = Counter()

        tier_targets = {
            "frontier": int(round(target_total * float(ratios.get("frontier", 0.30)))),
            "anchor": int(round(target_total * float(ratios.get("anchor", 0.46)))),
            "surgical": int(round(target_total * float(ratios.get("surgical", 0.24)))),
        }

        def _try_add(qid: int, enforce_ctx: bool = True) -> bool:
            if qid in selected_set or len(selected_qids) >= target_total:
                return False
            grp = pool_records_by_qid[qid]["group_id"]
            if group_counts[grp] >= max_per_group:
                return False
            bkt = _ctx_bucket(int(pool_records_by_qid[qid]["context_chars"]))
            if enforce_ctx and ctx_counts[bkt] >= int(
                ctx_quotas.get(bkt, target_total)
            ):
                return False
            selected_qids.append(qid)
            selected_set.add(qid)
            group_counts[grp] += 1
            tier_counts[pool_records_by_qid[qid]["tier"]] += 1
            ctx_counts[bkt] += 1
            return True

        def _pick_balanced(
            cands: list[int], need: int, enforce_ctx: bool = True
        ) -> None:
            rem = [q for q in cands if q not in selected_set]
            added = 0
            bkt_order = {"3k-6k": 0, "6k+": 1, "<3k": 2}
            while rem and added < need and len(selected_qids) < target_total:
                filtered: list[int] = []
                for q in rem:
                    if (
                        group_counts[pool_records_by_qid[q]["group_id"]]
                        >= max_per_group
                    ):
                        continue
                    bkt = _ctx_bucket(int(pool_records_by_qid[q]["context_chars"]))
                    if enforce_ctx and ctx_counts[bkt] >= int(
                        ctx_quotas.get(bkt, target_total)
                    ):
                        continue
                    filtered.append(q)
                if not filtered:
                    break
                best = min(
                    filtered,
                    key=lambda q: (
                        bkt_order[
                            _ctx_bucket(int(pool_records_by_qid[q]["context_chars"]))
                        ],
                        group_counts[pool_records_by_qid[q]["group_id"]],
                        tie[q],
                    ),
                )
                if _try_add(best, enforce_ctx=enforce_ctx):
                    added += 1
                rem = [q for q in filtered if q != best]

        tier_prio = {"frontier": 0, "anchor": 1, "surgical": 2}
        # 1단계: Q11032/Q10696 반례 최소 슬롯 확보
        for flag_name, min_n in (
            ("counter_sparse_nonzero", min_sparse),
            ("counter_row_unit_exception", min_row_ex),
        ):
            cur = sum(
                1
                for q in selected_qids
                if flag_name in (pool_records_by_qid[q].get("feature_flags") or ())
            )
            cands = sorted(
                [
                    q
                    for q, r in pool_records_by_qid.items()
                    if flag_name in (r.get("feature_flags") or ())
                    and q not in selected_set
                ],
                key=lambda q: (tier_prio[pool_records_by_qid[q]["tier"]], tie[q]),
            )
            _pick_balanced(cands, max(0, min_n - cur), enforce_ctx=True)

        # 2단계: 티어·컨텍스트 쿼터 균형 충원 (Frontier → Anchor → Surgical)
        for tname in ("frontier", "anchor", "surgical"):
            need = max(0, tier_targets[tname] - tier_counts[tname])
            cands = [
                q
                for q, r in pool_records_by_qid.items()
                if r["tier"] == tname and q not in selected_set
            ]
            _pick_balanced(cands, need, enforce_ctx=True)

        # 3단계: 잔여 슬롯은 On-Policy 우선으로, 필요 시 컨텍스트 상한을 완화해 목표 건수를 채운다.
        for enforce_ctx in (True, False):
            if len(selected_qids) >= target_total:
                break
            spill = sorted(
                [q for q in pool_records_by_qid if q not in selected_set],
                key=lambda q: (tier_prio[pool_records_by_qid[q]["tier"]], tie[q]),
            )
            _pick_balanced(
                spill, target_total - len(selected_qids), enforce_ctx=enforce_ctx
            )

        train_records = [pool_records_by_qid[q] for q in selected_qids]
        rng.shuffle(train_records)

        # 모든 최종 학습 답안에 대해 명시적 산식 정합성을 검증한다.
        math_bad = []
        for rec in train_records:
            ok_m, m_errs = verify_inline_arithmetic(rec["teacher_answer"])
            if not ok_m:
                math_bad.append((rec["question_id"], m_errs))
        require(not math_bad, f"학습셋 수식 검증 실패: {math_bad[:5]}")

        guard_summary = validate_v7_dataset_guardrails(
            records=train_records,
            corpus=corpus,
            blocked_ids=blocked_ids,
            key_by_qid=key_by_qid,
            max_per_group=max_per_group,
            min_sparse_nonzero=min_sparse,
            min_row_unit_exception=min_row_ex,
            min_median_chars=float(dcfg.get("min_median_chars", 120.0)),
            max_median_chars=float(dcfg.get("max_median_chars", 270.0)),
            max_surgical_len_ratio=float(dcfg.get("max_surgical_len_ratio", 1.35)),
        )
        guard_summary["ctx_buckets"] = dict(ctx_counts)
        guard_summary["inline_derivation_count"] = sum(
            1 for r in train_records if has_inline_derivation(r["teacher_answer"])
        )

        ds_dir = out_dir / "datasets" / run_id
        _write_jsonl(ds_dir / "train.jsonl", train_records)
        _write_jsonl(ds_dir / "dev.jsonl", dev1_records)
        manifest = {
            "run_id": run_id,
            "train_count": len(train_records),
            "dev_count": len(dev1_records),
            "dev2_blocked_count": len(dev2_records),
            "train_ids": [r["question_id"] for r in train_records],
            "dev_ids": [r["question_id"] for r in dev1_records],
            "dev2_ids": [r["question_id"] for r in dev2_records],
            "train_sha256": digest(train_records),
            "dev_sha256": digest(dev1_records),
            "leakage_checked": True,
            "guardrails": guard_summary,
        }
        _save_overwrite(ds_dir / "dataset_manifest.json", manifest)
        cfg_summaries.append({"run_id": run_id, **guard_summary})

    bundle_info = None
    if pack_bundle:
        bp = _pack_v8_train_bundle(out_dir, config_paths)
        bundle_info = {"path": str(bp), "size_bytes": bp.stat().st_size}

    summary = {
        "pool_verified_onpolicy": len(passed_cands_by_qid),
        "pool_surgical": len(surgical_by_qid),
        "skipped_surgical_no_derivation": skipped_surgical_no_deriv,
        "configs": cfg_summaries,
        "bundle": bundle_info,
    }
    _save_overwrite(out_dir / "v8_curation_summary.json", summary)
    return summary


def main() -> None:
    """v8 다중 풀 병합 및 산식 검증 기반 SFT 데이터셋 조립 CLI 진입점."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_asm = sub.add_parser(
        "assemble", help="v7+v8 병합 풀 기반 v8 SFT 데이터셋·번들 구축"
    )
    p_asm.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=sorted((PIPELINE_DIR / "configs").glob("v8_sft_*.json")),
    )
    p_asm.add_argument(
        "--rollouts",
        type=Path,
        nargs="+",
        default=[
            V7_OUT_DIR / "rollouts/rollouts_1200_k4.jsonl",
            V8_OUT_DIR / "rollouts/rollouts_800_k4.jsonl",
        ],
    )
    p_asm.add_argument(
        "--stage2-dirs",
        type=Path,
        nargs="+",
        default=[
            V7_OUT_DIR / "verify/stage2_judge_chunks",
            V8_OUT_DIR / "verify/stage2_judge_chunks",
        ],
    )
    p_asm.add_argument(
        "--surgical-dirs",
        type=Path,
        nargs="+",
        default=[
            V7_OUT_DIR / "verify/surgical_tasks",
            V8_OUT_DIR / "verify/surgical_tasks",
        ],
    )
    p_asm.add_argument(
        "--dev1-ids", type=Path, default=PIPELINE_DIR / "configs/dev_ids.json"
    )
    p_asm.add_argument(
        "--dev2-ids",
        type=Path,
        default=PIPELINE_DIR / "configs/dev2_holdout60_ids.json",
    )
    p_asm.add_argument("--draft-key", type=Path, default=DRAFT_KEY_PATH)
    p_asm.add_argument("--out", type=Path, default=V8_OUT_DIR)
    p_asm.add_argument("--no-require-surgical-deriv", action="store_true")
    p_asm.add_argument("--no-bundle", action="store_true")

    args = parser.parse_args()
    info = assemble_v8_datasets(
        config_paths=args.configs,
        rollout_files=args.rollouts,
        stage2_dirs=args.stage2_dirs,
        surgical_dirs=args.surgical_dirs,
        dev1_ids_path=args.dev1_ids,
        dev2_ids_path=args.dev2_ids,
        draft_key_path=args.draft_key,
        out_dir=args.out,
        require_surgical_derivation=not args.no_require_surgical_deriv,
        pack_bundle=not args.no_bundle,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
