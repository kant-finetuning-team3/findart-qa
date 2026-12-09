"""Stage 1 RAG 6종 및 확인 질문 ON/OFF 정량 평가 지표 산출 모듈."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .chunkers import normalize_markdown_escapes
from .config import AMBIGUITY_STRATA, DocumentRecord, PipelineOutput


def _unit_preserved(expected_units: list[str], joined_context: str) -> bool | None:
    if not expected_units:
        return None
    norm_ctx = normalize_markdown_escapes(joined_context).replace(" ", "")
    for unit in expected_units:
        u_clean = unit.replace(" ", "")
        if u_clean and u_clean in norm_ctx:
            return True
    return False


def _numeric_coverage(ref_numbers: list[str], joined_context: str) -> float | None:
    if not ref_numbers:
        return None
    norm_ctx = joined_context.replace(",", "")
    hits = sum(1 for num in ref_numbers if num in norm_ctx)
    return hits / len(ref_numbers)


def evaluate_stage1_run(
    outputs: list[PipelineOutput],
    dev_meta_by_qid: dict[int, dict[str, Any]],
    docs: dict[str, DocumentRecord],
) -> dict[str, Any]:
    """단일 파이프라인 출력 목록에 대한 종합·계층별·확인질문 지표를 계산한다."""
    n = len(outputs)
    if n == 0:
        raise ValueError("평가할 파이프라인 출력이 비어 있습니다")

    doc_recall1_hits = 0
    doc_in_ctx_hits = 0
    mrr_sum = 0.0
    comp_hit1_hits = 0
    wrong_comp_ctx_cnt = 0
    unit_checks: list[bool] = []
    num_covs: list[float] = []
    ctx_chars: list[int] = []
    latencies: list[float] = []

    stratum_buckets: dict[str, dict[str, int | float]] = {
        s: {
            "count": 0,
            "doc_recall_1": 0,
            "doc_in_context": 0,
            "company_hit_1": 0,
            "clarify_triggered": 0,
        }
        for s in AMBIGUITY_STRATA
    }

    clarify_cnt = 0
    crag_rewritten_cnt = 0
    insufficient_cnt = 0
    turn1_doc_in_ctx_hits = 0

    per_question: list[dict[str, Any]] = []

    for out in outputs:
        meta = dev_meta_by_qid[out.question_id]
        exp_doc = meta["expected_document_id"]
        exp_comp = meta["company"]
        stratum = meta["ambiguity_type"]

        ctx_doc_ids = [c.document_id for c in out.contexts]
        joined_ctx = "\n\n".join(c.text for c in out.contexts)
        top1_doc_id = ctx_doc_ids[0] if ctx_doc_ids else (
            out.retrieved_document_ids[0] if out.retrieved_document_ids else None
        )
        top1_comp = docs[top1_doc_id].company if top1_doc_id and top1_doc_id in docs else ""

        recall1 = top1_doc_id == exp_doc
        in_ctx = exp_doc in ctx_doc_ids
        comp_hit1 = top1_comp == exp_comp
        wrong_comp = any(
            did in docs and docs[did].company != exp_comp for did in ctx_doc_ids
        )

        rr = 0.0
        if exp_doc in out.retrieved_document_ids:
            rank_1 = out.retrieved_document_ids.index(exp_doc) + 1
            rr = 1.0 / rank_1

        unit_ok = _unit_preserved(meta.get("doc_units", []), joined_ctx)
        num_cov = _numeric_coverage(meta.get("ref_numbers", []), joined_ctx)

        doc_recall1_hits += int(recall1)
        doc_in_ctx_hits += int(in_ctx)
        mrr_sum += rr
        comp_hit1_hits += int(comp_hit1)
        wrong_comp_ctx_cnt += int(wrong_comp)
        if unit_ok is not None:
            unit_checks.append(unit_ok)
        if num_cov is not None:
            num_covs.append(num_cov)
        ctx_chars.append(len(joined_ctx))
        latencies.append(float(out.latency_s))

        if out.clarification_triggered:
            clarify_cnt += 1
        if out.crag_attempts > 1 or out.rewritten_queries:
            crag_rewritten_cnt += 1
        if out.evidence_status == "evidence_insufficient":
            insufficient_cnt += 1

        turn1_ids = out.notes.get("turn1_context_document_ids") or ctx_doc_ids
        if exp_doc in turn1_ids:
            turn1_doc_in_ctx_hits += 1

        sb = stratum_buckets[stratum]
        sb["count"] = int(sb["count"]) + 1
        sb["doc_recall_1"] = int(sb["doc_recall_1"]) + int(recall1)
        sb["doc_in_context"] = int(sb["doc_in_context"]) + int(in_ctx)
        sb["company_hit_1"] = int(sb["company_hit_1"]) + int(comp_hit1)
        sb["clarify_triggered"] = int(sb["clarify_triggered"]) + int(
            out.clarification_triggered
        )

        per_question.append(
            {
                "question_id": out.question_id,
                "ambiguity_type": stratum,
                "expected_company": exp_comp,
                "expected_document_id": exp_doc,
                "top1_company": top1_comp,
                "doc_recall_at_1": recall1,
                "doc_in_context": in_ctx,
                "rr": round(rr, 4),
                "unit_preserved": unit_ok,
                "numeric_coverage": None if num_cov is None else round(num_cov, 4),
                "clarification_triggered": out.clarification_triggered,
                "evidence_status": out.evidence_status,
                "context_chars": len(joined_ctx),
            }
        )

    by_stratum: dict[str, dict[str, Any]] = {}
    for s, sb in stratum_buckets.items():
        cnt = int(sb["count"])
        if cnt == 0:
            continue
        by_stratum[s] = {
            "count": cnt,
            "doc_recall_at_1": round(int(sb["doc_recall_1"]) / cnt, 4),
            "doc_in_context": round(int(sb["doc_in_context"]) / cnt, 4),
            "company_hit_at_1": round(int(sb["company_hit_1"]) / cnt, 4),
            "clarify_rate": round(int(sb["clarify_triggered"]) / cnt, 4),
        }

    # 확인 질문 정밀도/재현율/오탐률 (M0~M2 비교용)
    generic_total = int(stratum_buckets["missing_generic"]["count"])
    generic_trig = int(stratum_buckets["missing_generic"]["clarify_triggered"])
    fp_pool_total = (
        int(stratum_buckets["explicit"]["count"])
        + int(stratum_buckets["missing_with_clue"]["count"])
    )
    fp_pool_trig = (
        int(stratum_buckets["explicit"]["clarify_triggered"])
        + int(stratum_buckets["missing_with_clue"]["clarify_triggered"])
    )

    summary = {
        "run_id": outputs[0].run_id,
        "num_questions": n,
        "doc_recall_at_1": round(doc_recall1_hits / n, 4),
        "doc_in_context": round(doc_in_ctx_hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "company_hit_at_1": round(comp_hit1_hits / n, 4),
        "wrong_company_context_rate": round(wrong_comp_ctx_cnt / n, 4),
        "unit_preservation_rate": (
            round(sum(unit_checks) / len(unit_checks), 4) if unit_checks else None
        ),
        "numeric_fact_coverage": (
            round(sum(num_covs) / len(num_covs), 4) if num_covs else None
        ),
        "avg_context_chars": round(sum(ctx_chars) / n, 1),
        "avg_latency_s": round(sum(latencies) / n, 4),
        "clarification_rate": round(clarify_cnt / n, 4),
        "clarification_tp_generic_rate": (
            round(generic_trig / generic_total, 4) if generic_total else 0.0
        ),
        "clarification_fp_clear_rate": (
            round(fp_pool_trig / fp_pool_total, 4) if fp_pool_total else 0.0
        ),
        "turn1_doc_in_context": round(turn1_doc_in_ctx_hits / n, 4),
        "turn2_gain_in_context": round((doc_in_ctx_hits - turn1_doc_in_ctx_hits) / n, 4),
        "crag_rewrite_count": crag_rewritten_cnt,
        "evidence_insufficient_count": insufficient_cnt,
        "by_stratum": by_stratum,
    }
    return {"summary": summary, "per_question": per_question}
