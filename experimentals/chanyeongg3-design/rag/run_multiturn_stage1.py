"""대화형 멀티턴 3종(MT0 싱글턴 / MT1 Raw History / MT2 앞단 Rewrite+P0) Stage 1 실행기."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_PARENT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(PACKAGE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.chunkers import StructureAwareChunker  # noqa: E402
from rag.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DEFAULT_DENSE_MODEL,
    DEFAULT_RERANK_MODEL,
    PREPARED_DIR,
    RAG_DIR,
    STAGE1_OUTPUT_DIR,
    PipelineOutput,
)
from rag.corpus_loader import load_rag_corpus  # noqa: E402
from rag.metrics import evaluate_stage1_run  # noqa: E402
from rag.pipelines import (  # noqa: E402
    ChunkStore,
    _hybrid_candidates_for_queries,
    _should_trigger_rule_clarification,
    run_m1_clarify_rule,
    run_r3_contextual_parent_child,
)
from rag.retrievers import (  # noqa: E402
    BM25Index,
    CrossEncoderReranker,
    DenseIndex,
    KiwiTokenizer,
    extract_subject_company,
)
from rag.run_stage1_tournament import _write_retrieved_jsonl  # noqa: E402

_YEAR_EXTRACT_RE = re.compile(r"(20\d{2}\s*년|제\s*\d+\s*기)")


def rewrite_followup_question(
    question: str,
    active_company: str | None,
    active_period: str | None,
) -> str:
    """대화 상태(이전 회사명·연도)를 반영해 후속 질문을 독립 질문으로 재작성한다."""
    entity = extract_subject_company(question)
    if entity["has_exact_company"]:
        return question
    if not active_company:
        return question

    # '당사', '동사' 같은 대명사가 있으면 회사명으로 치환해 검색·SFT 정확도를 높인다.
    rewritten = re.sub(r"(?:당사|동사|해당\s*회사|해당\s*기업)", active_company, question)
    if active_company not in rewritten:
        prefix = f"{active_company}"
        if active_period and not _YEAR_EXTRACT_RE.search(rewritten):
            prefix = f"{active_company} {active_period}"
        rewritten = f"{prefix}의 {rewritten}"
    return rewritten


def _summarize_turn_subset(
    outputs: list[PipelineOutput],
    meta_by_qid: dict[int, dict[str, Any]],
    docs: dict[str, Any],
    *,
    turns_filter: set[int] | None = None,
) -> dict[str, Any]:
    filtered = [
        out
        for out in outputs
        if turns_filter is None or meta_by_qid[out.question_id]["turn"] in turns_filter
    ]
    return evaluate_stage1_run(filtered, meta_by_qid, docs)["summary"]


def main() -> None:
    """MT0(싱글턴), MT1(Raw History), MT2(앞단 Rewrite+P0) Stage 1을 실행한다."""
    scenarios = json.loads(
        (ARTIFACTS_DIR / "multiturn_scenarios.json").read_text(encoding="utf-8")
    )
    meta_list = json.loads(
        (ARTIFACTS_DIR / "multiturn_meta.json").read_text(encoding="utf-8")
    )
    meta_by_qid = {int(m["question_id"]): m for m in meta_list}
    docs = load_rag_corpus(PREPARED_DIR, verify_hash=True)

    struct_chunker = StructureAwareChunker(
        max_chunk_chars=1200, atomic_table_max_chars=1800, parent_section_max_chars=2400
    )
    struct_chunks = struct_chunker.chunk_corpus(docs)
    struct_bm25 = BM25Index(struct_chunks, tokenizer=KiwiTokenizer(use_kiwi=True))
    struct_dense = DenseIndex(
        struct_chunks, cache_key=struct_chunker.key, model_name=DEFAULT_DENSE_MODEL
    )
    struct_store = ChunkStore("struct", struct_chunks, struct_bm25, struct_dense)

    # 3가지 대화 방식에서 사용할 모든 질의 문자열을 미리 수집해 Dense 벡터를 1회 일괄 계산한다.
    queries_needed: list[str] = []
    seen_q: set[str] = set()
    mt1_query_by_qid: dict[int, str] = {}
    mt2_query_by_qid: dict[int, str] = {}
    mt2_active_comp_by_qid: dict[int, str | None] = {}

    for sc in scenarios:
        hist_questions: list[str] = []
        active_company: str | None = None
        active_period: str | None = None
        for t in sc["turns"]:
            qid = int(t["question_id"])
            q = str(t["question"])
            true_comp = str(t["company"])

            # MT1 Raw History 검색용 질의(직전 턴 질문 누적)
            q_raw = f"{' '.join(hist_questions[-2:])} {q}".strip() if hist_questions else q
            mt1_query_by_qid[qid] = q_raw

            # MT2 Rewrite + P0: Turn 1에서 기업 확정(명시 또는 M1 확인), 후속 턴 재작성
            ent = extract_subject_company(q)
            if ent["has_exact_company"]:
                active_company = ent["subject_company"]
            ym = _YEAR_EXTRACT_RE.search(q)
            if ym:
                active_period = ym.group(1)

            if t["turn"] == 1:
                q_rw = q
                mt2_active_comp_by_qid[qid] = None
                # 1턴이 모호해서 M1 확인이 뜨면 2턴부터는 확정 기업이 세션에 남는다.
                if not ent["has_exact_company"]:
                    active_company = true_comp
            else:
                q_rw = rewrite_followup_question(q, active_company, active_period)
                mt2_active_comp_by_qid[qid] = active_company
            mt2_query_by_qid[qid] = q_rw

            for cand_q in (q, q_raw, q_rw):
                if cand_q not in seen_q:
                    seen_q.add(cand_q)
                    queries_needed.append(cand_q)
            hist_questions.append(q)

    t_enc = time.perf_counter()
    q_vecs = struct_dense.encode_queries(queries_needed)
    enc_per_q = (time.perf_counter() - t_enc) / max(1, len(queries_needed))
    q_cache: dict[str, np.ndarray] = dict(zip(queries_needed, q_vecs))
    struct_dense.unload()
    qvec_lookup = lambda s: q_cache.get(s)

    # 모든 후보(원질문, MT1 누적, MT2 재작성 + 세션 필터)에 대한 Reranker 점수 일괄 계산
    unique_pairs: set[tuple[str, str]] = set()
    for t in meta_list:
        qid = int(t["question_id"])
        q0 = str(t["question"])
        q1 = mt1_query_by_qid[qid]
        q2 = mt2_query_by_qid[qid]
        true_comp = str(t["company"])
        sess_comp = mt2_active_comp_by_qid[qid]

        for q_use, c_filt in (
            (q0, None),
            (q0, true_comp),
            (q1, None),
            (q1, true_comp),
            (q2, None),
            (q2, sess_comp),
        ):
            cands = _hybrid_candidates_for_queries(
                struct_store,
                [q_use],
                top_k_per_retriever=20,
                top_n_rrf=20,
                company_filter=c_filt,
                query_vec_lookup=qvec_lookup,
            )
            for it in cands:
                unique_pairs.add((q_use, it.chunk.search_text))

    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANK_MODEL)
    pair_list = list(unique_pairs)
    t_rr = time.perf_counter()
    pair_scores = reranker.score_pairs(pair_list)
    rr_per_pair = (time.perf_counter() - t_rr) / max(1, len(pair_list))
    rerank_cache: dict[tuple[str, str], float] = dict(zip(pair_list, pair_scores))
    reranker.unload()
    rr_fn = lambda pairs: [rerank_cache[p] for p in pairs]

    mt0_outputs: list[PipelineOutput] = []
    mt1_outputs: list[PipelineOutput] = []
    mt2_outputs: list[PipelineOutput] = []
    mt3_outputs: list[PipelineOutput] = []

    # MT3용: (현재 재작성 질의 + 직전 턴 질의) Multi-Query RRF + 세션 기업 필터 후 q2 기준 Rerank
    mt3_cands_map: dict[int, list[Any]] = {}
    mt3_extra_pairs: set[tuple[str, str]] = set()
    for sc in scenarios:
        prev_q: str | None = None
        for t in sc["turns"]:
            qid = int(t["question_id"])
            q0 = str(t["question"])
            q2 = mt2_query_by_qid[qid]
            sess_comp = mt2_active_comp_by_qid[qid]
            if t["turn"] >= 2 and prev_q:
                cands3 = _hybrid_candidates_for_queries(
                    struct_store,
                    [q2, prev_q],
                    query_weights=[1.5, 0.7],
                    top_k_per_retriever=20,
                    top_n_rrf=20,
                    company_filter=sess_comp,
                    query_vec_lookup=qvec_lookup,
                )
                mt3_cands_map[qid] = cands3
                for it in cands3:
                    pair = (q2, it.chunk.search_text)
                    if pair not in rerank_cache:
                        mt3_extra_pairs.add(pair)
            prev_q = q0

    if mt3_extra_pairs:
        reranker_ex = CrossEncoderReranker(model_name=DEFAULT_RERANK_MODEL)
        ep_list = list(mt3_extra_pairs)
        ep_scores = reranker_ex.score_pairs(ep_list)
        for p, sc_val in zip(ep_list, ep_scores):
            rerank_cache[p] = sc_val
        reranker_ex.unload()

    from rag.pipelines import _rerank_items, _top_chunks_summary  # noqa: E402
    from rag.retrievers import assemble_contexts  # noqa: E402

    for sc in scenarios:
        for t in sc["turns"]:
            qid = int(t["question_id"])
            q0 = str(t["question"])
            q1 = mt1_query_by_qid[qid]
            q2 = mt2_query_by_qid[qid]
            true_comp = str(t["company"])
            sess_comp = mt2_active_comp_by_qid[qid]

            # MT0: 이력 없는 싱글턴 (매 턴 M1 확인 질문 여부 포함)
            base0 = run_r3_contextual_parent_child(
                qid,
                q0,
                struct_store,
                docs,
                run_id="MT0_single_turn",
                assembly_mode="naive_topk",
                max_chars=5200,
                top_k_chunks=4,
                query_vec_lookup=qvec_lookup,
                rerank_fn=rr_fn,
            )
            out0 = run_m1_clarify_rule(
                base0,
                true_comp,
                struct_store,
                docs,
                run_id="MT0_single_turn",
                assembly_mode="naive_topk",
                max_chars=5200,
                top_k_chunks=4,
                query_vec_lookup=qvec_lookup,
                rerank_fn=rr_fn,
            )
            out0.latency_s += enc_per_q + 20 * rr_per_pair
            mt0_outputs.append(out0)

            # MT1: Raw History 누적 검색
            base1 = run_r3_contextual_parent_child(
                qid,
                q1,
                struct_store,
                docs,
                run_id="MT1_raw_history",
                assembly_mode="naive_topk",
                max_chars=5200,
                top_k_chunks=4,
                query_vec_lookup=qvec_lookup,
                rerank_fn=rr_fn,
            )
            base1.question = q0
            base1.latency_s += enc_per_q + 20 * rr_per_pair
            mt1_outputs.append(base1)

            # MT2: 앞단 Rewrite + 세션 기업 유지 + P0 싱글턴 포맷
            if t["turn"] == 1:
                base2 = run_r3_contextual_parent_child(
                    qid,
                    q2,
                    struct_store,
                    docs,
                    run_id="MT2_rewrite_p0",
                    assembly_mode="naive_topk",
                    max_chars=5200,
                    top_k_chunks=4,
                    query_vec_lookup=qvec_lookup,
                    rerank_fn=rr_fn,
                )
                out2 = run_m1_clarify_rule(
                    base2,
                    true_comp,
                    struct_store,
                    docs,
                    run_id="MT2_rewrite_p0",
                    assembly_mode="naive_topk",
                    max_chars=5200,
                    top_k_chunks=4,
                    query_vec_lookup=qvec_lookup,
                    rerank_fn=rr_fn,
                )
            else:
                out2 = run_r3_contextual_parent_child(
                    qid,
                    q2,
                    struct_store,
                    docs,
                    run_id="MT2_rewrite_p0",
                    assembly_mode="naive_topk",
                    max_chars=5200,
                    top_k_chunks=4,
                    company_filter=sess_comp,
                    query_vec_lookup=qvec_lookup,
                    rerank_fn=rr_fn,
                )
                out2.rewritten_queries = [q2]
                out2.question = q0
            out2.latency_s += enc_per_q + 20 * rr_per_pair
            mt2_outputs.append(out2)

            # MT3: Turn 1은 MT2와 동일, Turn 2+는 (q2 + 직전질문) Multi-Query RRF + 세션 필터 + q2 Rerank
            if t["turn"] == 1 or qid not in mt3_cands_map:
                out3 = PipelineOutput(
                    run_id="MT3_hybrid_context_p0",
                    question_id=out2.question_id,
                    question=out2.question,
                    contexts=list(out2.contexts),
                    context_sha256=out2.context_sha256,
                    retrieved_document_ids=list(out2.retrieved_document_ids),
                    top_chunks=list(out2.top_chunks),
                    latency_s=out2.latency_s,
                    evidence_status=out2.evidence_status,
                    clarification_triggered=out2.clarification_triggered,
                    clarification_question=out2.clarification_question,
                    candidate_companies=list(out2.candidate_companies),
                    resolved_company_turn2=out2.resolved_company_turn2,
                    rewritten_queries=list(out2.rewritten_queries),
                )
            else:
                t3_start = time.perf_counter()
                reranked3 = _rerank_items(
                    q2,
                    mt3_cands_map[qid],
                    rerank_fn=rr_fn,
                    apply_soft_boost=False,
                )
                ctx3, hash3, doc_ids3 = assemble_contexts(
                    reranked3, docs, mode="naive_topk", max_chars=5200, top_k_chunks=4
                )
                out3 = PipelineOutput(
                    run_id="MT3_hybrid_context_p0",
                    question_id=qid,
                    question=q0,
                    contexts=ctx3,
                    context_sha256=hash3,
                    retrieved_document_ids=doc_ids3,
                    top_chunks=_top_chunks_summary(reranked3),
                    latency_s=(time.perf_counter() - t3_start) + enc_per_q + 20 * rr_per_pair,
                    rewritten_queries=[q2],
                )
            mt3_outputs.append(out3)

    _write_retrieved_jsonl(STAGE1_OUTPUT_DIR / "retrieved_MT0_single_turn.jsonl", mt0_outputs, docs)
    _write_retrieved_jsonl(STAGE1_OUTPUT_DIR / "retrieved_MT1_raw_history.jsonl", mt1_outputs, docs)
    _write_retrieved_jsonl(STAGE1_OUTPUT_DIR / "retrieved_MT2_rewrite_p0.jsonl", mt2_outputs, docs)
    _write_retrieved_jsonl(STAGE1_OUTPUT_DIR / "retrieved_MT3_hybrid_context_p0.jsonl", mt3_outputs, docs)

    summary = {
        "total_turns": len(meta_list),
        "followup_turns": sum(1 for m in meta_list if m["turn"] >= 2),
        "all_turns": {
            "MT0_single_turn": _summarize_turn_subset(mt0_outputs, meta_by_qid, docs),
            "MT1_raw_history": _summarize_turn_subset(mt1_outputs, meta_by_qid, docs),
            "MT2_rewrite_p0": _summarize_turn_subset(mt2_outputs, meta_by_qid, docs),
            "MT3_hybrid_context_p0": _summarize_turn_subset(mt3_outputs, meta_by_qid, docs),
        },
        "followup_only": {
            "MT0_single_turn": _summarize_turn_subset(mt0_outputs, meta_by_qid, docs, turns_filter={2, 3}),
            "MT1_raw_history": _summarize_turn_subset(mt1_outputs, meta_by_qid, docs, turns_filter={2, 3}),
            "MT2_rewrite_p0": _summarize_turn_subset(mt2_outputs, meta_by_qid, docs, turns_filter={2, 3}),
            "MT3_hybrid_context_p0": _summarize_turn_subset(mt3_outputs, meta_by_qid, docs, turns_filter={2, 3}),
        },
    }
    (ARTIFACTS_DIR / "multiturn_stage1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
