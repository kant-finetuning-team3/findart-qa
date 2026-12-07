"""v7 순수 SFT용 On-Policy RS-SFT 2단계 엄격 검증, 반례 균형 및 스타일 가드레일 조립기."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v6_targeted import _build_dev_records, validate_teacher_quality  # noqa: E402
from curate_dataset import min_fact_token_recall, passes_numeric_contract  # noqa: E402
from rollout_v7 import classify_rollout_stratum  # noqa: E402
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    digest,
    load,
    load_policy,
    require,
    rows,
    save_new,
)

DRAFT_KEY_PATH = ROOT / "configs/evaluation/v1/train-dev-answer-key.draft.json"
V7_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs"

_BOLD_SPAN_RE = re.compile(r"\*\*[^*]+\*\*")
_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+\.)\s+")
_LIMIT_ACK_KWS = (
    "확인할 수 없",
    "확인되지 않",
    "명시되어 있지 않",
    "기재되어 있지 않",
    "포함되어 있지 않",
    "포함되어 있지",
    "설명되어 있지 않",
    "설명하지 않",
    "서술되어 있지 않",
    "다루고 있지 않",
    "나와 있지 않",
    "드러나 있지 않",
    "제시되어 있지 않",
    "알려져 있지 않",
    "찾을 수 없",
    "존재하지 않",
    "해당하지 않",
    "알 수 없",
    "단정할 수 없",
    "단정하기 어렵",
    "알기 어렵",
    "확정할 수 없",
    "확증",
    "제공되지 않",
    "언급되어 있지 않",
    "판단하기 어렵",
    "근거가 부족",
    "정보가 없",
    "확인 불가",
    "불가",
    "없음",
    "없습니",
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def _save_overwrite(path: Path, value: Any) -> None:
    if path.exists():
        path.unlink()
    save_new(path, value)


def _load_key_by_qid(
    draft_key_path: Path = DRAFT_KEY_PATH,
) -> dict[int, dict[str, Any]]:
    draft = load(draft_key_path)
    return {int(it["question_id"]): it for it in draft.get("items", [])}


def has_repetition_collapse(answer: str) -> bool:
    """표 서식 반복과 구별해 동일 문구·구절이 비정상 반복되는 생성 붕괴 여부를 판별한다."""
    compact = re.sub(r"\s+", " ", answer).strip()
    if len(compact) < 40:
        return False
    m = re.search(r"(.{10,}?)\s*(?:\1\s*){3,}", compact)
    if m and len(m.group(1).strip(" |-*")) >= 8:
        return True
    if len(compact) >= 120:
        chunks = Counter(compact[i : i + 32] for i in range(len(compact) - 31))
        if chunks and max(chunks.values()) >= 4:
            top = max(chunks, key=lambda k: chunks[k])
            if len(top.strip(" |-*")) >= 16:
                return True
    lines = [
        ln.strip()
        for ln in answer.splitlines()
        if len(ln.strip()) >= 18 and len(ln.strip(" |-*")) >= 12
    ]
    if lines and max(Counter(lines).values()) >= 3:
        return True
    return False


def has_limit_acknowledgment(answer: str) -> bool:
    """근거 한계(kind=limit) 문항에 대한 한계·부재 인지 표현 포함 여부를 검사한다."""
    return any(kw in answer for kw in _LIMIT_ACK_KWS)


def compute_style_stats(answers: list[str]) -> dict[str, Any]:
    """답변 집합의 길이 분포와 마크다운(볼드·불릿) 비율을 집계한다."""
    if not answers:
        return {
            "count": 0,
            "mean_chars": 0.0,
            "median_chars": 0.0,
            "p90_chars": 0.0,
            "max_chars": 0,
            "bold_rate": 0.0,
            "bullet_rate": 0.0,
        }
    lens = sorted(len(a) for a in answers)
    n = len(lens)
    bold_n = sum(1 for a in answers if "**" in a)
    bullet_n = sum(1 for a in answers if _BULLET_LINE_RE.search(a))
    return {
        "count": n,
        "mean_chars": round(sum(lens) / n, 1),
        "median_chars": round(float(statistics.median(lens)), 1),
        "p90_chars": float(lens[min(n - 1, int(0.9 * n))]),
        "max_chars": int(lens[-1]),
        "bold_rate": round(bold_n / n, 3),
        "bullet_rate": round(bullet_n / n, 3),
    }


def _candidate_fluff_rank(
    answer: str, *, target_len: float = 210.0
) -> tuple[int, float, int]:
    """검증 통과 후보 중 P0 원어민 분포(간결·저마크다운)에 가장 가까운 궤적을 우선한다."""
    bolds = len(_BOLD_SPAN_RE.findall(answer))
    bullets = len(_BULLET_LINE_RE.findall(answer))
    fluff = 1 if (bolds > 0 or bullets > 0) else 0
    return (fluff, abs(len(answer) - target_len), len(answer))


def _has_wrong_money_multiplier(facts: list[dict[str, Any]], answer: str) -> bool:
    """원·천원·백만원 등의 비환산 수치 뒤에 표 상단 다른 화폐 단위가 잘못 붙는 Q10696형 오류를 탐지한다."""
    money_units = ("조원", "억원", "백만원", "천원", "원")
    compact = answer.replace(",", "")
    for fact in facts:
        num = fact.get("number") or {}
        unit = str(num.get("unit") or "")
        val = str(num.get("value") or "").lstrip("+").replace(",", "")
        if unit not in money_units or not val:
            continue
        other_units = "|".join(re.escape(u) for u in money_units if u != unit)
        bad_pat = re.compile(
            rf"(?<![\d.]){re.escape(val)}(?![\d.])\s*(?:{other_units})"
        )
        ok_pat = re.compile(rf"(?<![\d.]){re.escape(val)}(?![\d.])\s*{re.escape(unit)}")
        if bad_pat.search(compact) and not ok_pat.search(compact):
            return True
    return False


def filter_single_candidate(
    *,
    question_id: int,
    answer: str,
    finish_reason: str,
    key_item: dict[str, Any] | None,
    max_chars: int = 1800,
    min_recall: float = 0.10,
) -> tuple[bool, list[str]]:
    """1단계 결정론적 규칙(태그·절단·반복·수치/단위/%p·한계 인지)으로 후보를 검증한다."""
    reasons: list[str] = []
    text = str(answer or "").strip()
    if len(text) < 4:
        reasons.append("empty_or_too_short")
    if len(text) > max_chars:
        reasons.append("over_max_chars")
    if finish_reason != "stop":
        reasons.append("length_truncated")
    if "<think>" in text or "</think>" in text:
        reasons.append("think_leak")
    if has_repetition_collapse(text):
        reasons.append("repetition_collapse")

    if key_item:
        facts = key_item.get("facts", [])
        if facts:
            if not passes_numeric_contract(facts, text):
                reasons.append("numeric_or_unit_mismatch")
            if _has_wrong_money_multiplier(facts, text):
                reasons.append("wrong_money_multiplier_unit")
            q_check = validate_teacher_quality(
                [{"question_id": question_id, "answer": text}],
                {question_id: key_item},
            )
            if q_check["pp_bad"]:
                reasons.append("pct_point_mismatch")
            if q_check["unit_bad"]:
                reasons.append("unit_missing")
            if any(
                f.get("kind") == "limit" for f in facts
            ) and not has_limit_acknowledgment(text):
                reasons.append("limit_ack_missing")
            if min_recall > 0 and min_fact_token_recall(facts, text) < min_recall:
                reasons.append("low_fact_recall")

    return (not reasons), reasons


def _pick_p0_best_draft(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [
        c
        for c in candidates
        if str(c.get("answer") or "").strip()
        and not c.get("has_think")
        and c.get("finish_reason") == "stop"
        and not has_repetition_collapse(str(c.get("answer") or ""))
    ]
    pool = clean or candidates
    # 너무 짧은 한 단어("아니오.")보다 근거가 담긴 적정 길이 초안을 Surgical 기준선으로 택한다.
    return max(
        pool,
        key=lambda c: (
            1 if len(str(c.get("answer") or "").strip()) >= 40 else 0,
            -abs(len(str(c.get("answer") or "").strip()) - 180),
        ),
    )


def filter_rollouts(
    *,
    rollouts_jsonl: Path,
    draft_key_path: Path = DRAFT_KEY_PATH,
    out_dir: Path,
    max_candidates_per_q: int = 2,
    chunk_size: int = 20,
) -> dict[str, Any]:
    """k=4 온폴리시 롤아웃을 1단계 결정론적 필터로 압축해 2단계 정밀 판정 청크와 0/k 초안을 만든다."""
    corpus = load_train_dev_corpus()
    key_by_qid = _load_key_by_qid(draft_key_path)
    allowed_errors = list(load_policy(DEFAULT_CONFIG_DIR)["errors"])

    rollout_rows = list(rows(rollouts_jsonl))
    reject_counts: Counter[str] = Counter()
    pass_hist: Counter[int] = Counter()
    all_raw_answers: list[str] = []
    stage2_items: list[dict[str, Any]] = []
    zero_pass_items: list[dict[str, Any]] = []

    for rec in rollout_rows:
        qid = int(rec["question_id"])
        qa_row = corpus.qa[qid]
        key_item = key_by_qid.get(qid, {})
        cands = list(rec.get("candidates") or [])
        all_raw_answers.extend(str(c.get("answer") or "").strip() for c in cands)

        passing: list[dict[str, Any]] = []
        for c in cands:
            ok, reasons = filter_single_candidate(
                question_id=qid,
                answer=str(c.get("answer") or ""),
                finish_reason=str(c.get("finish_reason") or "stop"),
                key_item=key_item,
            )
            if ok:
                passing.append(c)
            else:
                for rs in reasons:
                    reject_counts[rs] += 1

        pass_hist[len(passing)] += 1
        draft_c = _pick_p0_best_draft(cands)
        draft_ans = str(draft_c.get("answer") or "").strip()

        if not passing:
            zero_pass_items.append(
                {
                    "question_id": qid,
                    "group_id": rec["group_id"],
                    "primary_stratum": rec.get("primary_stratum", ""),
                    "feature_flags": rec.get("feature_flags", []),
                    "question": qa_row["question"],
                    "key": key_item,
                    "gold_evidence": [
                        corpus.docs[d]["text"].splitlines()[ln - 1]
                        for d in qa_row["expected_document_ids"]
                        for ln in key_item.get("evidence_lines", [])
                        if 1 <= ln <= len(corpus.docs[d]["text"].splitlines())
                    ],
                    "contexts": [
                        {"document_id": d, "text": corpus.docs[d]["text"]}
                        for d in qa_row["expected_document_ids"]
                    ],
                    "p0_best_draft": draft_ans,
                    "p0_draft_char_len": len(draft_ans),
                }
            )
            continue

        # 동일 내용 중복 응답을 제거하고 가장 P0 원어민 스타일에 가까운 최대 max_candidates_per_q개만 남긴다.
        dedup: dict[str, dict[str, Any]] = {}
        for c in passing:
            norm = re.sub(r"\s+", " ", str(c["answer"]).strip())
            if norm not in dedup or _candidate_fluff_rank(
                c["answer"]
            ) < _candidate_fluff_rank(dedup[norm]["answer"]):
                dedup[norm] = c
        chosen_cands = sorted(
            dedup.values(), key=lambda c: _candidate_fluff_rank(c["answer"])
        )[:max_candidates_per_q]

        docs_text = [
            {"document_id": d, "text": corpus.docs[d]["text"]}
            for d in qa_row["expected_document_ids"]
        ]
        gold_ev = [
            corpus.docs[d]["text"].splitlines()[ln - 1]
            for d in qa_row["expected_document_ids"]
            for ln in key_item.get("evidence_lines", [])
            if 1 <= ln <= len(corpus.docs[d]["text"].splitlines())
        ]
        for c in chosen_cands:
            s_idx = int(c["sample_idx"])
            stage2_items.append(
                {
                    "candidate_id": f"{qid}_s{s_idx}",
                    "question_id": qid,
                    "sample_idx": s_idx,
                    "primary_stratum": rec.get("primary_stratum", ""),
                    "feature_flags": rec.get("feature_flags", []),
                    "stage1_pass_count": len(passing),
                    "question": qa_row["question"],
                    "key": key_item,
                    "gold_evidence": gold_ev,
                    "contexts": docs_text,
                    "allowed_errors": allowed_errors,
                    "answer": str(c["answer"]).strip(),
                    "p0_draft_char_len": len(draft_ans),
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = out_dir / "stage2_judge_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old_f in chunks_dir.glob("chunk_*.json"):
        old_f.unlink()
    num_chunks = (len(stage2_items) + chunk_size - 1) // chunk_size
    for idx in range(num_chunks):
        chunk = stage2_items[idx * chunk_size : (idx + 1) * chunk_size]
        (chunks_dir / f"chunk_{idx:02d}.json").write_text(
            json.dumps(chunk, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )

    _write_jsonl(out_dir / "stage1_0ofk_candidates.jsonl", zero_pass_items)

    report = {
        "total_questions": len(rollout_rows),
        "raw_candidates_total": len(all_raw_answers),
        "raw_p0_style": compute_style_stats(all_raw_answers),
        "stage1_pass_hist": {str(k_n): pass_hist[k_n] for k_n in sorted(pass_hist)},
        "stage1_zero_pass_questions": len(zero_pass_items),
        "stage2_judge_candidates": len(stage2_items),
        "stage2_chunks": num_chunks,
        "reject_reasons": dict(reject_counts),
    }
    _save_overwrite(out_dir / "stage1_report.json", report)
    return report


def export_surgical_tasks(
    *,
    rollouts_jsonl: Path,
    stage2_judge_dir: Path,
    draft_key_path: Path = DRAFT_KEY_PATH,
    out_dir: Path,
    max_surgical_len_ratio: float = 1.3,
    min_surgical_floor: int = 100,
    chunk_size: int = 20,
) -> dict[str, Any]:
    """2단계 검증 후 0/k 전멸 문항을 추려 P0 초안 기반 최소 외과적 수정 작업을 내보낸다."""
    corpus = load_train_dev_corpus()
    key_by_qid = _load_key_by_qid(draft_key_path)

    passed_qids: set[int] = set()
    for fp in sorted(stage2_judge_dir.glob("out_*.json")):
        for row in load(fp):
            if row.get("grade") == "완전 충족":
                passed_qids.add(int(row["question_id"]))

    rollout_rows = list(rows(rollouts_jsonl))
    tasks: list[dict[str, Any]] = []
    priority_strata = (
        "counter_sparse_nonzero",
        "counter_row_unit_exception",
        "limit_evidence",
        "pct_point_and_unit_trap",
        "calc_and_table",
        "long_multifact_6k",
        "general_diverse",
    )
    prio_rank = {s: i for i, s in enumerate(priority_strata)}

    for rec in rollout_rows:
        qid = int(rec["question_id"])
        if qid in passed_qids:
            continue
        qa_row = corpus.qa[qid]
        key_item = key_by_qid.get(qid, {})
        draft_c = _pick_p0_best_draft(list(rec.get("candidates") or []))
        draft_ans = str(draft_c.get("answer") or "").strip()
        strict_budget = int(len(draft_ans) * max_surgical_len_ratio)
        practical_budget = max(strict_budget, min_surgical_floor)
        tasks.append(
            {
                "question_id": qid,
                "group_id": rec["group_id"],
                "primary_stratum": rec.get("primary_stratum", "general_diverse"),
                "feature_flags": rec.get("feature_flags", []),
                "question": qa_row["question"],
                "key": key_item,
                "gold_evidence": [
                    corpus.docs[d]["text"].splitlines()[ln - 1]
                    for d in qa_row["expected_document_ids"]
                    for ln in key_item.get("evidence_lines", [])
                    if 1 <= ln <= len(corpus.docs[d]["text"].splitlines())
                ],
                "contexts": [
                    {"document_id": d, "text": corpus.docs[d]["text"]}
                    for d in qa_row["expected_document_ids"]
                ],
                "p0_best_draft": draft_ans,
                "p0_draft_char_len": len(draft_ans),
                "strict_max_chars_13x": strict_budget,
                "practical_max_chars": practical_budget,
            }
        )

    tasks.sort(
        key=lambda t: (prio_rank.get(t["primary_stratum"], 99), t["question_id"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob("surgical_*.json"):
        old_f.unlink()
    num_chunks = (len(tasks) + chunk_size - 1) // chunk_size
    for idx in range(num_chunks):
        chunk = tasks[idx * chunk_size : (idx + 1) * chunk_size]
        (out_dir / f"surgical_{idx:02d}.json").write_text(
            json.dumps(chunk, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )

    summary = {
        "total_rollout_questions": len(rollout_rows),
        "stage2_passed_questions": len(passed_qids),
        "zero_pass_surgical_tasks": len(tasks),
        "chunks": num_chunks,
        "by_stratum": dict(Counter(t["primary_stratum"] for t in tasks)),
    }
    _save_overwrite(out_dir / "surgical_tasks_summary.json", summary)
    return summary


def validate_v7_dataset_guardrails(
    *,
    records: list[dict[str, Any]],
    corpus: Any,
    blocked_ids: set[int],
    key_by_qid: dict[int, dict[str, Any]],
    max_per_group: int,
    min_sparse_nonzero: int = 25,
    min_row_unit_exception: int = 25,
    min_median_chars: float = 140.0,
    max_median_chars: float = 280.0,
    max_surgical_len_ratio: float = 1.3,
    max_bold_rate: float = 0.45,
    max_bullet_rate: float = 0.40,
) -> dict[str, Any]:
    """누수 0건·품질·그룹 상한·반례 최소 슬롯·길이/스타일 가드레일을 검증하고 통계를 반환한다."""
    train_ids = [int(r["question_id"]) for r in records]
    require(
        len(train_ids) == len(set(train_ids)) and len(train_ids) > 0,
        "학습 ID가 비어 있거나 중복되었습니다.",
    )
    corpus.assert_no_leakage(train_ids, sorted(blocked_ids))

    group_counts = Counter(corpus.group(q) for q in train_ids)
    require(
        max(group_counts.values()) <= max_per_group,
        f"공시 그룹 상한({max_per_group}) 초과: {max(group_counts.values())}",
    )

    q_check = validate_teacher_quality(
        [
            {"question_id": r["question_id"], "answer": r["teacher_answer"]}
            for r in records
        ],
        key_by_qid,
    )
    require(q_check["ok"], f"교사 답안 품질 검증 실패: {q_check}")

    sparse_n = sum(
        1 for r in records if "counter_sparse_nonzero" in (r.get("feature_flags") or ())
    )
    row_ex_n = sum(
        1
        for r in records
        if "counter_row_unit_exception" in (r.get("feature_flags") or ())
    )
    require(
        sparse_n >= min_sparse_nonzero,
        f"희소표 비영 반례 수 부족: {sparse_n} < {min_sparse_nonzero}",
    )
    require(
        row_ex_n >= min_row_unit_exception,
        f"행 단위 예외 반례 수 부족: {row_ex_n} < {min_row_unit_exception}",
    )

    answers = [str(r["teacher_answer"]).strip() for r in records]
    style = compute_style_stats(answers)
    require(
        min_median_chars <= style["median_chars"] <= max_median_chars,
        f"전체 데이터 길이 중앙값 이탈: {style['median_chars']}자 (허용 {min_median_chars}~{max_median_chars}자)",
    )
    require(
        style["bold_rate"] <= max_bold_rate,
        f"볼드 비율 과다(스타일 충돌 위험): {style['bold_rate']} > {max_bold_rate}",
    )
    require(
        style["bullet_rate"] <= max_bullet_rate,
        f"불릿 비율 과다(스타일 충돌 위험): {style['bullet_rate']} > {max_bullet_rate}",
    )

    surgical_ratios: list[float] = []
    surgical_violations: list[tuple[int, int, int]] = []
    for r in records:
        if r.get("tier") != "surgical":
            continue
        ans_len = len(str(r["teacher_answer"]).strip())
        draft_len = int(r.get("p0_draft_char_len") or 0)
        if draft_len > 0:
            surgical_ratios.append(ans_len / draft_len)
            # 단답 한계(<80자) 초안은 1문장 최소 보완 바닥(100자)까지 허용하되 일반 초안은 1.3배를 엄수한다.
            cap = max(int(draft_len * max_surgical_len_ratio), 100)
            if ans_len > cap:
                surgical_violations.append((int(r["question_id"]), ans_len, cap))
    require(
        not surgical_violations,
        f"Surgical 길이 가드레일 위반: {surgical_violations[:5]}",
    )
    med_ratio = (
        round(float(statistics.median(surgical_ratios)), 3) if surgical_ratios else 1.0
    )
    if surgical_ratios:
        require(
            med_ratio <= max_surgical_len_ratio,
            f"Surgical 길이 배수 중앙값 초과: {med_ratio} > {max_surgical_len_ratio}",
        )

    tier_counts = Counter(r.get("tier", "unknown") for r in records)
    return {
        "total": len(records),
        "unique_groups": len(group_counts),
        "max_group_size": max(group_counts.values()),
        "tier_counts": dict(tier_counts),
        "counter_sparse_nonzero": sparse_n,
        "counter_row_unit_exception": row_ex_n,
        "style": style,
        "surgical_median_len_ratio": med_ratio,
        "median_in_200_280_band": (200.0 <= style["median_chars"] <= 280.0),
    }


def _pack_v7_train_bundle(out_dir: Path, config_paths: list[Path]) -> Path:
    """Colab L4 2회차 3-arm 학습 스윕에 필요한 코드·설정·데이터셋 번들을 압축한다."""
    bundle_path = out_dir / "colab_v7_train_bundle.zip"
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


def assemble_v7_datasets(
    *,
    config_paths: list[Path],
    rollouts_jsonl: Path,
    stage2_judge_dir: Path,
    surgical_dir: Path,
    dev1_ids_path: Path,
    dev2_ids_path: Path,
    draft_key_path: Path = DRAFT_KEY_PATH,
    out_dir: Path = V7_OUT_DIR,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """2단계 검증 통과 On-Policy 궤적과 Surgical 최소 수정본을 병합해 v7 3-arm 데이터셋을 구축한다."""
    corpus = load_train_dev_corpus()
    baseline = load_baseline()
    key_by_qid = _load_key_by_qid(draft_key_path)
    dev1_ids = [int(x) for x in load(dev1_ids_path)]
    dev2_ids = [int(x) for x in load(dev2_ids_path)]
    blocked_ids = set(dev1_ids) | set(dev2_ids)
    blocked_groups = {corpus.group(q) for q in blocked_ids} | set(
        corpus.protected_groups
    )

    def _is_safe(qid: int) -> bool:
        return (
            qid in corpus.qa
            and qid not in blocked_ids
            and corpus.group(qid) not in blocked_groups
        )

    rollout_by_qid = {int(r["question_id"]): r for r in rows(rollouts_jsonl)}

    # 1) Stage 2 정밀 판정 결과(완전 충족 vs 전체 채점 건수) 수집
    passed_cands_by_qid: dict[int, list[dict[str, Any]]] = {}
    judged_counts_by_qid: Counter[int] = Counter()
    for fp in sorted(stage2_judge_dir.glob("out_*.json")):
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
            ans = str(row.get("answer") or "").strip()
            if not ans and qid in rollout_by_qid:
                for c in rollout_by_qid[qid].get("candidates") or []:
                    if s_idx is not None and int(c["sample_idx"]) == int(s_idx):
                        ans = str(c["answer"]).strip()
                        break
            if not ans:
                continue
            passed_cands_by_qid.setdefault(qid, []).append(
                {
                    "question_id": qid,
                    "sample_idx": 0 if s_idx is None else int(s_idx),
                    "answer": ans,
                }
            )

    # 2) Surgical 최소 수정 풀 로드 (온폴리시 통과 문항이 없는 경우에만 활용)
    surgical_by_qid: dict[int, dict[str, Any]] = {}
    if surgical_dir.is_dir():
        for fp in sorted(surgical_dir.glob("out_*.json")):
            for row in load(fp):
                qid = int(row["question_id"])
                if not _is_safe(qid) or qid in passed_cands_by_qid:
                    continue
                ans = str(row.get("answer") or "").strip()
                if not ans:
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

    # 3) Frontier(1~k-1/k) · Anchor(k/k) · Surgical 티어 분류
    pool_records_by_qid: dict[int, dict[str, Any]] = {}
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
        # k개 모두 1차 필터를 통과하고 2단계 채점 제출 후보도 전부 통과하면 Anchor, 아니면 Frontier다.
        judged_n = judged_counts_by_qid.get(qid, len(passed))
        is_all_pass = (stage1_n >= k_total) and (len(passed) >= judged_n)
        tier = "anchor" if is_all_pass else "frontier"
        best_c = min(passed, key=lambda c: _candidate_fluff_rank(c["answer"]))
        pool_records_by_qid[qid] = {
            "question_id": qid,
            "group_id": corpus.group(qid),
            "document_id": qa_row["expected_document_ids"][0],
            "tier": tier,
            "source_kind": f"v7_rs_{tier}",
            "target_error": "정상 대조" if tier == "anchor" else str(prim),
            "primary_stratum": rec_meta.get("primary_stratum", prim),
            "feature_flags": rec_meta.get("feature_flags", flags),
            "context_chars": len(ctx),
            "p0_draft_char_len": len(best_c["answer"]),
            "messages": build_oracle_messages(qa_row, corpus.docs, baseline=baseline),
            "teacher_answer": best_c["answer"],
        }

    for qid, s_info in surgical_by_qid.items():
        qa_row = corpus.qa[qid]
        ctx = "\n\n".join(
            corpus.docs[d]["text"] for d in qa_row["expected_document_ids"]
        )
        rec_meta = rollout_by_qid.get(qid, {})
        prim, flags, _ = classify_rollout_stratum(
            qa_row["question"], ctx, key_by_qid.get(qid)
        )
        pool_records_by_qid[qid] = {
            "question_id": qid,
            "group_id": corpus.group(qid),
            "document_id": qa_row["expected_document_ids"][0],
            "tier": "surgical",
            "source_kind": "v7_surgical_minimal_diff",
            "target_error": s_info["target_error"],
            "primary_stratum": rec_meta.get("primary_stratum", prim),
            "feature_flags": rec_meta.get("feature_flags", flags),
            "context_chars": len(ctx),
            "p0_draft_char_len": s_info["p0_draft_char_len"],
            "messages": build_oracle_messages(qa_row, corpus.docs, baseline=baseline),
            "teacher_answer": s_info["answer"],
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
        target_total = int(dcfg.get("target_total", 1000))
        max_per_group = int(dcfg.get("max_per_group", 4))
        ratios = dict(
            dcfg.get("tier_ratios")
            or {"frontier": 0.48, "anchor": 0.30, "surgical": 0.22}
        )
        min_sparse = int(dcfg.get("min_sparse_nonzero", 25))
        min_row_ex = int(dcfg.get("min_row_unit_exception", 25))

        rng = random.Random(seed)
        tie = {q: rng.random() for q in pool_records_by_qid}
        selected_qids: list[int] = []
        selected_set: set[int] = set()
        group_counts: Counter[Any] = Counter()
        tier_counts: Counter[str] = Counter()

        tier_targets = {
            "frontier": int(round(target_total * float(ratios.get("frontier", 0.48)))),
            "anchor": int(round(target_total * float(ratios.get("anchor", 0.30)))),
            "surgical": int(round(target_total * float(ratios.get("surgical", 0.22)))),
        }

        def _try_add(qid: int) -> bool:
            if qid in selected_set or len(selected_qids) >= target_total:
                return False
            grp = pool_records_by_qid[qid]["group_id"]
            if group_counts[grp] >= max_per_group:
                return False
            selected_qids.append(qid)
            selected_set.add(qid)
            group_counts[grp] += 1
            tier_counts[pool_records_by_qid[qid]["tier"]] += 1
            return True

        def _pick_least_group(cands: list[int], need: int) -> None:
            rem = [q for q in cands if q not in selected_set]
            added = 0
            while rem and added < need and len(selected_qids) < target_total:
                rem = [
                    q
                    for q in rem
                    if group_counts[pool_records_by_qid[q]["group_id"]] < max_per_group
                ]
                if not rem:
                    break
                best = min(
                    rem,
                    key=lambda q: (
                        group_counts[pool_records_by_qid[q]["group_id"]],
                        tie[q],
                    ),
                )
                if _try_add(best):
                    added += 1
                rem.remove(best)

        # (a) Q11032/Q10696 방어용 반례 최소 슬롯을 먼저 확보한다 (Frontier→Surgical→Anchor 순).
        tier_prio = {"frontier": 0, "surgical": 1, "anchor": 2}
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
            _pick_least_group(cands, max(0, min_n - cur))

        # (b) 티어별 목표 슬롯 충원 (Frontier → Anchor → Surgical)
        for tname in ("frontier", "anchor", "surgical"):
            need = max(0, tier_targets[tname] - tier_counts[tname])
            cands = [
                q
                for q, r in pool_records_by_qid.items()
                if r["tier"] == tname and q not in selected_set
            ]
            _pick_least_group(cands, need)

        # (c) 잔여 슬롯이 있으면 Frontier → Anchor → Surgical 순으로 채운다.
        if len(selected_qids) < target_total:
            spill = sorted(
                [q for q in pool_records_by_qid if q not in selected_set],
                key=lambda q: (tier_prio[pool_records_by_qid[q]["tier"]], tie[q]),
            )
            _pick_least_group(spill, target_total - len(selected_qids))

        train_records = [pool_records_by_qid[q] for q in selected_qids]
        rng.shuffle(train_records)

        guard_summary = validate_v7_dataset_guardrails(
            records=train_records,
            corpus=corpus,
            blocked_ids=blocked_ids,
            key_by_qid=key_by_qid,
            max_per_group=max_per_group,
            min_sparse_nonzero=min_sparse,
            min_row_unit_exception=min_row_ex,
            min_median_chars=float(dcfg.get("min_median_chars", 140.0)),
            max_median_chars=float(dcfg.get("max_median_chars", 280.0)),
            max_surgical_len_ratio=float(dcfg.get("max_surgical_len_ratio", 1.3)),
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
        bp = _pack_v7_train_bundle(out_dir, config_paths)
        bundle_info = {"path": str(bp), "size_bytes": bp.stat().st_size}

    summary = {
        "pool_verified_onpolicy": len(passed_cands_by_qid),
        "pool_surgical": len(surgical_by_qid),
        "configs": cfg_summaries,
        "bundle": bundle_info,
    }
    _save_overwrite(out_dir / "v7_curation_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_flt = sub.add_parser(
        "filter-rollouts", help="1단계 결정론적 필터 및 2단계 판정 청크 생성"
    )
    p_flt.add_argument(
        "--rollouts",
        type=Path,
        default=V7_OUT_DIR / "rollouts/rollouts_1200_k4.jsonl",
    )
    p_flt.add_argument("--draft-key", type=Path, default=DRAFT_KEY_PATH)
    p_flt.add_argument("--out", type=Path, default=V7_OUT_DIR / "verify")
    p_flt.add_argument("--max-candidates-per-q", type=int, default=2)
    p_flt.add_argument("--chunk-size", type=int, default=20)

    p_urg = sub.add_parser(
        "export-surgical", help="2단계 0/k 실패 문항 최소 외과적 수정 작업 생성"
    )
    p_urg.add_argument(
        "--rollouts",
        type=Path,
        default=V7_OUT_DIR / "rollouts/rollouts_1200_k4.jsonl",
    )
    p_urg.add_argument(
        "--stage2-dir",
        type=Path,
        default=V7_OUT_DIR / "verify/stage2_judge_chunks",
    )
    p_urg.add_argument("--draft-key", type=Path, default=DRAFT_KEY_PATH)
    p_urg.add_argument("--out", type=Path, default=V7_OUT_DIR / "verify/surgical_tasks")
    p_urg.add_argument("--chunk-size", type=int, default=20)

    p_asm = sub.add_parser(
        "assemble", help="검증 완료 On-Policy + Surgical v7 SFT 데이터셋·번들 구축"
    )
    p_asm.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=sorted((PIPELINE_DIR / "configs").glob("v7_sft_*.json")),
    )
    p_asm.add_argument(
        "--rollouts",
        type=Path,
        default=V7_OUT_DIR / "rollouts/rollouts_1200_k4.jsonl",
    )
    p_asm.add_argument(
        "--stage2-dir",
        type=Path,
        default=V7_OUT_DIR / "verify/stage2_judge_chunks",
    )
    p_asm.add_argument(
        "--surgical-dir",
        type=Path,
        default=V7_OUT_DIR / "verify/surgical_tasks",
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
    p_asm.add_argument("--out", type=Path, default=V7_OUT_DIR)
    p_asm.add_argument("--no-bundle", action="store_true")

    args = parser.parse_args()
    if args.cmd == "filter-rollouts":
        info = filter_rollouts(
            rollouts_jsonl=args.rollouts,
            draft_key_path=args.draft_key,
            out_dir=args.out,
            max_candidates_per_q=args.max_candidates_per_q,
            chunk_size=args.chunk_size,
        )
    elif args.cmd == "export-surgical":
        info = export_surgical_tasks(
            rollouts_jsonl=args.rollouts,
            stage2_judge_dir=args.stage2_dir,
            draft_key_path=args.draft_key,
            out_dir=args.out,
            chunk_size=args.chunk_size,
        )
    else:
        info = assemble_v7_datasets(
            config_paths=args.configs,
            rollouts_jsonl=args.rollouts,
            stage2_judge_dir=args.stage2_dir,
            surgical_dir=args.surgical_dir,
            dev1_ids_path=args.dev1_ids,
            dev2_ids_path=args.dev2_ids,
            draft_key_path=args.draft_key,
            out_dir=args.out,
            pack_bundle=not args.no_bundle,
        )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
