"""RAG 6종(R0~R5) 및 확인 질문 ON/OFF(M0~M2) 통합 파이프라인 모듈."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
import numpy as np

from .aux_llm import AuxLLMClient
from .chunkers import NaiveChunker, StructureAwareChunker
from .config import Chunk, ContextEntry, DocumentRecord, PipelineOutput, RetrievedItem
from .retrievers import (
    BM25Index,
    CrossEncoderReranker,
    DenseIndex,
    apply_soft_entity_boost,
    assemble_contexts,
    extract_subject_company,
    reciprocal_rank_fusion,
)


@dataclass
class ChunkStore:
    """특정 청킹 전략에 대한 청크, BM25 인덱스, Dense 인덱스 묶음."""

    name: str
    chunks: list[Chunk]
    bm25: BM25Index
    dense: DenseIndex | None = None

    @classmethod
    def build(
        cls,
        name: str,
        docs: dict[str, DocumentRecord],
        chunker: NaiveChunker | StructureAwareChunker,
        *,
        use_kiwi: bool = True,
        dense_index: DenseIndex | None = None,
        enable_dense: bool = True,
        dense_model: str = "BAAI/bge-m3",
        device: str | None = None,
    ) -> "ChunkStore":
        """문서 집합으로부터 청크 및 검색 인덱스를 한 번에 구축한다."""
        from .retrievers import KiwiTokenizer

        chunks = chunker.chunk_corpus(docs)
        bm25 = BM25Index(chunks, tokenizer=KiwiTokenizer(use_kiwi=use_kiwi))
        dense = dense_index
        if dense is None and enable_dense:
            dense = DenseIndex(
                chunks,
                cache_key=chunker.key,
                model_name=dense_model,
                device=device,
            )
        return cls(name=name, chunks=chunks, bm25=bm25, dense=dense)


QueryVecFn = Callable[[str], np.ndarray | None]
RerankFn = Callable[[list[tuple[str, str]]], list[float]]


def _get_query_vec(
    store: ChunkStore,
    query: str,
    query_vec_lookup: QueryVecFn | None = None,
) -> np.ndarray | None:
    if query_vec_lookup is not None:
        vec = query_vec_lookup(query)
        if vec is not None:
            return vec
    if store.dense is not None:
        return store.dense.encode_queries([query])[0]
    return None


def _hybrid_candidates_for_queries(
    store: ChunkStore,
    queries: list[str],
    *,
    query_weights: list[float] | None = None,
    top_k_per_retriever: int = 20,
    top_n_rrf: int = 20,
    company_filter: str | None = None,
    query_vec_lookup: QueryVecFn | None = None,
) -> list[RetrievedItem]:
    """단일 또는 복수 질의에 대해 BM25 + Dense 검색 후 RRF 후보를 생성한다."""
    if not queries:
        return []
    weights = query_weights or [1.0] * len(queries)
    ranked_lists: list[list[tuple[int, float]]] = []
    list_weights: list[float] = []
    bm25_ranks: dict[int, int] = {}
    dense_ranks: dict[int, int] = {}

    for q_idx, q in enumerate(queries):
        w = weights[q_idx]
        bm_res = store.bm25.search(
            q, top_k=top_k_per_retriever, company_filter=company_filter
        )
        ranked_lists.append(bm_res)
        list_weights.append(w)
        if q_idx == 0:
            bm25_ranks = {cid: r for r, (cid, _) in enumerate(bm_res, start=1)}

        if store.dense is not None:
            q_vec = _get_query_vec(store, q, query_vec_lookup)
            if q_vec is not None:
                dn_res = store.dense.search_with_query_vec(
                    q_vec, top_k=top_k_per_retriever, company_filter=company_filter
                )
                ranked_lists.append(dn_res)
                list_weights.append(w)
                if q_idx == 0:
                    dense_ranks = {cid: r for r, (cid, _) in enumerate(dn_res, start=1)}

    fused = reciprocal_rank_fusion(
        ranked_lists, weights=list_weights, k=60, top_n=top_n_rrf
    )
    items: list[RetrievedItem] = []
    for chunk_idx, rrf_score, _ in fused:
        items.append(
            RetrievedItem(
                chunk=store.chunks[chunk_idx],
                score=rrf_score,
                bm25_rank=bm25_ranks.get(chunk_idx),
                dense_rank=dense_ranks.get(chunk_idx),
            )
        )
    return items


def _rerank_items(
    question: str,
    candidates: list[RetrievedItem],
    rerank_fn: RerankFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    *,
    apply_soft_boost: bool = False,
    boost_weight: float = 0.15,
) -> list[RetrievedItem]:
    """후보 청크들을 Cross-Encoder로 재정렬하고 선택적으로 Soft Entity Boost를 적용한다."""
    if not candidates:
        return []

    pairs = [(question, item.chunk.search_text) for item in candidates]
    has_reranker = (rerank_fn is not None) or (reranker is not None)
    if rerank_fn is not None:
        scores = rerank_fn(pairs)
    elif reranker is not None:
        scores = reranker.score_pairs(pairs)
    else:
        scores = [item.score for item in candidates]

    reranked: list[RetrievedItem] = []
    for item, sc in zip(candidates, scores):
        reranked.append(
            RetrievedItem(
                chunk=item.chunk,
                score=float(sc),
                bm25_rank=item.bm25_rank,
                dense_rank=item.dense_rank,
                rerank_score=float(sc) if has_reranker else None,
                boost=0.0,
            )
        )
    if apply_soft_boost:
        entity = extract_subject_company(question)
        reranked = apply_soft_entity_boost(reranked, entity, boost_weight=boost_weight)
    else:
        reranked.sort(key=lambda x: -x.score)
    return reranked


def _top_chunks_summary(items: list[RetrievedItem], limit: int = 5) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": it.chunk.chunk_id,
            "document_id": it.chunk.parent_doc_id,
            "company": it.chunk.company,
            "doc_type": it.chunk.doc_type,
            "section": it.chunk.section,
            "unit": it.chunk.unit,
            "score": round(float(it.score), 5),
            "rerank_score": None
            if it.rerank_score is None
            else round(float(it.rerank_score), 5),
            "boost": round(float(it.boost), 4),
            "snippet": it.chunk.search_text[:220],
        }
        for it in items[:limit]
    ]


def run_r0_bm25(
    question_id: int,
    question: str,
    naive_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    run_id: str = "R0_bm25",
    top_k_chunks: int = 4,
    max_chars: int = 4500,
) -> PipelineOutput:
    """R0: Naive 청커 + BM25 키워드 검색 기준선."""
    t0 = time.perf_counter()
    raw = naive_store.bm25.search(question, top_k=20)
    retrieved = [
        RetrievedItem(chunk=naive_store.chunks[idx], score=sc, bm25_rank=r)
        for r, (idx, sc) in enumerate(raw, start=1)
    ]
    contexts, ctx_hash, doc_ids = assemble_contexts(
        retrieved, docs, mode="naive_topk", max_chars=max_chars, top_k_chunks=top_k_chunks
    )
    return PipelineOutput(
        run_id=run_id,
        question_id=question_id,
        question=question,
        contexts=contexts,
        context_sha256=ctx_hash,
        retrieved_document_ids=doc_ids,
        top_chunks=_top_chunks_summary(retrieved),
        latency_s=time.perf_counter() - t0,
    )


def run_r1_dense(
    question_id: int,
    question: str,
    naive_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    run_id: str = "R1_dense",
    top_k_chunks: int = 4,
    max_chars: int = 4500,
    query_vec_lookup: QueryVecFn | None = None,
) -> PipelineOutput:
    """R1: Naive 청커 + BGE-M3 순수 Dense 임베딩 검색."""
    t0 = time.perf_counter()
    if naive_store.dense is None:
        raise RuntimeError("R1 Dense 검색에는 DenseIndex가 필요합니다")
    q_vec = _get_query_vec(naive_store, question, query_vec_lookup)
    raw = (
        naive_store.dense.search_with_query_vec(q_vec, top_k=20)
        if q_vec is not None
        else []
    )
    retrieved = [
        RetrievedItem(chunk=naive_store.chunks[idx], score=sc, dense_rank=r)
        for r, (idx, sc) in enumerate(raw, start=1)
    ]
    contexts, ctx_hash, doc_ids = assemble_contexts(
        retrieved, docs, mode="naive_topk", max_chars=max_chars, top_k_chunks=top_k_chunks
    )
    return PipelineOutput(
        run_id=run_id,
        question_id=question_id,
        question=question,
        contexts=contexts,
        context_sha256=ctx_hash,
        retrieved_document_ids=doc_ids,
        top_chunks=_top_chunks_summary(retrieved),
        latency_s=time.perf_counter() - t0,
    )


def run_r2_hybrid_rerank(
    question_id: int,
    question: str,
    naive_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    run_id: str = "R2_hybrid_rerank",
    top_k_chunks: int = 4,
    max_chars: int = 4500,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
) -> PipelineOutput:
    """R2: Naive 청커 + BM25/Dense RRF + Cross-Encoder 재정렬."""
    t0 = time.perf_counter()
    candidates = _hybrid_candidates_for_queries(
        naive_store,
        [question],
        top_k_per_retriever=20,
        top_n_rrf=20,
        query_vec_lookup=query_vec_lookup,
    )
    reranked = _rerank_items(
        question,
        candidates,
        rerank_fn=rerank_fn,
        reranker=reranker,
        apply_soft_boost=False,
    )
    contexts, ctx_hash, doc_ids = assemble_contexts(
        reranked, docs, mode="naive_topk", max_chars=max_chars, top_k_chunks=top_k_chunks
    )
    return PipelineOutput(
        run_id=run_id,
        question_id=question_id,
        question=question,
        contexts=contexts,
        context_sha256=ctx_hash,
        retrieved_document_ids=doc_ids,
        top_chunks=_top_chunks_summary(reranked),
        latency_s=time.perf_counter() - t0,
    )


def run_r3_contextual_parent_child(
    question_id: int,
    question: str,
    struct_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    run_id: str = "R3_contextual_parent_child",
    assembly_mode: str = "parent_child",
    max_chars: int = 7500,
    top_k_chunks: int = 4,
    company_filter: str | None = None,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
    boost_weight: float = 0.15,
) -> PipelineOutput:
    """R3(또는 R2+R3 하이브리드): 구조 청커 + Hybrid RRF + Reranker + Soft Boost + 문맥 조립."""
    t0 = time.perf_counter()
    candidates = _hybrid_candidates_for_queries(
        struct_store,
        [question],
        top_k_per_retriever=20,
        top_n_rrf=20,
        company_filter=company_filter,
        query_vec_lookup=query_vec_lookup,
    )
    reranked = _rerank_items(
        question,
        candidates,
        rerank_fn=rerank_fn,
        reranker=reranker,
        apply_soft_boost=(company_filter is None),
        boost_weight=boost_weight,
    )
    contexts, ctx_hash, doc_ids = assemble_contexts(
        reranked,
        docs,
        mode=assembly_mode,
        max_chars=max_chars,
        top_k_chunks=top_k_chunks,
    )
    return PipelineOutput(
        run_id=run_id,
        question_id=question_id,
        question=question,
        contexts=contexts,
        context_sha256=ctx_hash,
        retrieved_document_ids=doc_ids,
        top_chunks=_top_chunks_summary(reranked),
        latency_s=time.perf_counter() - t0,
    )


def run_r4_query_transform(
    question_id: int,
    question: str,
    struct_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    aux_llm: AuxLLMClient,
    run_id: str = "R4_query_transform",
    max_chars: int = 7500,
    company_filter: str | None = None,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
    precomputed_transform: dict[str, Any] | None = None,
    boost_weight: float = 0.15,
) -> PipelineOutput:
    """R4: 보조 LLM 질의 재작성·하위질의 분해 후 Multi-Query Hybrid RRF + Rerank + Parent-Child."""
    t0 = time.perf_counter()
    transformed = precomputed_transform or aux_llm.transform_query(question)
    rewritten = str(transformed.get("rewritten") or "").strip()
    sub_queries = [str(s).strip() for s in (transformed.get("sub_queries") or []) if str(s).strip()]

    queries: list[str] = [question]
    weights: list[float] = [1.5]
    if rewritten and rewritten != question:
        queries.append(rewritten)
        weights.append(1.0)
    for sq in sub_queries[:2]:
        if sq not in queries:
            queries.append(sq)
            weights.append(0.8)

    candidates = _hybrid_candidates_for_queries(
        struct_store,
        queries,
        query_weights=weights,
        top_k_per_retriever=18,
        top_n_rrf=20,
        company_filter=company_filter,
        query_vec_lookup=query_vec_lookup,
    )
    reranked = _rerank_items(
        question,
        candidates,
        rerank_fn=rerank_fn,
        reranker=reranker,
        apply_soft_boost=(company_filter is None),
        boost_weight=boost_weight,
    )
    contexts, ctx_hash, doc_ids = assemble_contexts(
        reranked, docs, mode="parent_child", max_chars=max_chars
    )
    return PipelineOutput(
        run_id=run_id,
        question_id=question_id,
        question=question,
        contexts=contexts,
        context_sha256=ctx_hash,
        retrieved_document_ids=doc_ids,
        top_chunks=_top_chunks_summary(reranked),
        latency_s=time.perf_counter() - t0,
        rewritten_queries=queries[1:],
    )


class CRAGState(TypedDict, total=False):
    """R5 LangGraph CRAG 상태 정의."""

    question_id: int
    question: str
    company_filter: str | None
    attempt: int
    sufficient: bool
    reason: str
    rewritten_query: str
    rewritten_queries: list[str]
    candidates: list[RetrievedItem]
    reranked: list[RetrievedItem]
    contexts: list[ContextEntry]
    context_sha256: str
    retrieved_document_ids: list[str]
    evidence_status: str


def build_r5_crag_graph(
    struct_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    aux_llm: AuxLLMClient,
    max_chars: int = 7500,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
    precomputed_grade: dict[int, dict[str, Any]] | None = None,
    boost_weight: float = 0.15,
):
    """R5 CRAG 재검색 및 근거 부족 분기를 LangGraph StateGraph로 컴파일해 반환한다."""

    def retrieve_initial(state: CRAGState) -> CRAGState:
        q = state["question"]
        c_filter = state.get("company_filter")
        cands = _hybrid_candidates_for_queries(
            struct_store,
            [q],
            top_k_per_retriever=20,
            top_n_rrf=20,
            company_filter=c_filter,
            query_vec_lookup=query_vec_lookup,
        )
        reranked = _rerank_items(
            q,
            cands,
            rerank_fn=rerank_fn,
            reranker=reranker,
            apply_soft_boost=(c_filter is None),
            boost_weight=boost_weight,
        )
        contexts, ctx_hash, doc_ids = assemble_contexts(
            reranked, docs, mode="parent_child", max_chars=max_chars
        )
        return {
            "attempt": 1,
            "candidates": cands,
            "reranked": reranked,
            "contexts": contexts,
            "context_sha256": ctx_hash,
            "retrieved_document_ids": doc_ids,
            "rewritten_queries": [],
        }

    def grade_evidence(state: CRAGState) -> CRAGState:
        qid = state["question_id"]
        q = state["question"]
        contexts = state["contexts"]
        reranked = state["reranked"]
        top_rerank = reranked[0].rerank_score if reranked else None
        attempt = state.get("attempt", 1)

        if attempt == 1 and precomputed_grade is not None and qid in precomputed_grade:
            verdict = precomputed_grade[qid]
        elif attempt >= 2:
            # 2차 재검색 후에는 규칙 게이트(score & 핵심 용어)로 최종 상태만 판정한다.
            verdict = aux_llm._heuristic_grade_and_rewrite(
                q, contexts, top_score=top_rerank
            )
        else:
            verdict = aux_llm.grade_and_rewrite(q, contexts, top_score=top_rerank)

        return {
            "sufficient": bool(verdict.get("sufficient", True)),
            "reason": str(verdict.get("reason", "")),
            "rewritten_query": str(verdict.get("rewritten_query", "")),
        }

    def route_after_grade(state: CRAGState) -> str:
        if not state.get("sufficient", True) and state.get("attempt", 1) < 2:
            return "rewrite"
        return "done"

    def rewrite_and_reretrieve(state: CRAGState) -> CRAGState:
        q = state["question"]
        c_filter = state.get("company_filter")
        rq = (state.get("rewritten_query") or "").strip() or aux_llm._heuristic_transform_query(
            q
        )["rewritten"]
        cands2 = _hybrid_candidates_for_queries(
            struct_store,
            [q, rq],
            query_weights=[1.0, 1.3],
            top_k_per_retriever=20,
            top_n_rrf=24,
            company_filter=c_filter,
            query_vec_lookup=query_vec_lookup,
        )
        # 1차·2차 후보를 chunk_id 기준으로 합쳐 재정렬한다.
        merged_by_id: dict[str, RetrievedItem] = {
            it.chunk.chunk_id: it for it in state.get("candidates", [])
        }
        for it in cands2:
            if it.chunk.chunk_id not in merged_by_id:
                merged_by_id[it.chunk.chunk_id] = it
        merged = list(merged_by_id.values())[:24]

        reranked2 = _rerank_items(
            q,
            merged,
            rerank_fn=rerank_fn,
            reranker=reranker,
            apply_soft_boost=(c_filter is None),
            boost_weight=boost_weight,
        )
        contexts2, ctx_hash2, doc_ids2 = assemble_contexts(
            reranked2, docs, mode="parent_child", max_chars=max_chars
        )
        return {
            "attempt": state.get("attempt", 1) + 1,
            "candidates": merged,
            "reranked": reranked2,
            "contexts": contexts2,
            "context_sha256": ctx_hash2,
            "retrieved_document_ids": doc_ids2,
            "rewritten_queries": list(state.get("rewritten_queries", [])) + [rq],
        }

    def finalize(state: CRAGState) -> CRAGState:
        reranked = state.get("reranked", [])
        top_rerank = reranked[0].rerank_score if reranked else None
        low_conf = top_rerank is None or top_rerank < 0.15
        status = (
            "evidence_insufficient"
            if (not state.get("sufficient", True) and low_conf)
            else "sufficient"
        )
        return {"evidence_status": status}

    graph = StateGraph(CRAGState)
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_evidence", grade_evidence)
    graph.add_node("rewrite_and_reretrieve", rewrite_and_reretrieve)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "retrieve_initial")
    graph.add_edge("retrieve_initial", "grade_evidence")
    graph.add_conditional_edges(
        "grade_evidence",
        route_after_grade,
        {"rewrite": "rewrite_and_reretrieve", "done": "finalize"},
    )
    graph.add_edge("rewrite_and_reretrieve", "grade_evidence")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_r5_crag_langgraph(
    question_id: int,
    question: str,
    struct_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    aux_llm: AuxLLMClient,
    run_id: str = "R5_crag_langgraph",
    max_chars: int = 7500,
    company_filter: str | None = None,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
    precomputed_grade: dict[int, dict[str, Any]] | None = None,
    compiled_graph: Any = None,
    boost_weight: float = 0.15,
) -> PipelineOutput:
    """R5 LangGraph CRAG 그래프를 실행하고 PipelineOutput을 반환한다."""
    t0 = time.perf_counter()
    graph = compiled_graph or build_r5_crag_graph(
        struct_store,
        docs,
        aux_llm=aux_llm,
        max_chars=max_chars,
        query_vec_lookup=query_vec_lookup,
        reranker=reranker,
        rerank_fn=rerank_fn,
        precomputed_grade=precomputed_grade,
        boost_weight=boost_weight,
    )
    out_state = graph.invoke(
        {"question_id": question_id, "question": question, "company_filter": company_filter}
    )
    return PipelineOutput(
        run_id=run_id,
        question_id=question_id,
        question=question,
        contexts=out_state["contexts"],
        context_sha256=out_state["context_sha256"],
        retrieved_document_ids=out_state["retrieved_document_ids"],
        top_chunks=_top_chunks_summary(out_state["reranked"]),
        latency_s=time.perf_counter() - t0,
        evidence_status=out_state.get("evidence_status", "sufficient"),
        crag_attempts=int(out_state.get("attempt", 1)),
        rewritten_queries=list(out_state.get("rewritten_queries", [])),
        notes={"crag_reason": out_state.get("reason", "")},
    )


def run_m0_single_turn(
    base_output: PipelineOutput,
    *,
    run_id: str = "M0_single_turn_off",
) -> PipelineOutput:
    """M0: 확인 질문 OFF 싱글턴 기준선 (우승 RAG 결과를 그대로 유지)."""
    return PipelineOutput(
        run_id=run_id,
        question_id=base_output.question_id,
        question=base_output.question,
        contexts=list(base_output.contexts),
        context_sha256=base_output.context_sha256,
        retrieved_document_ids=list(base_output.retrieved_document_ids),
        top_chunks=list(base_output.top_chunks),
        latency_s=base_output.latency_s,
        evidence_status=base_output.evidence_status,
        clarification_triggered=False,
        clarification_question="",
        candidate_companies=[
            c.get("company", "") for c in base_output.top_chunks[:3] if c.get("company")
        ],
        notes={"turn1_document_ids": list(base_output.retrieved_document_ids)},
    )


def _should_trigger_rule_clarification(
    question: str,
    top_chunks: list[dict[str, Any]],
    margin_threshold: float = 0.08,
    high_conf_threshold: float | None = None,
) -> tuple[bool, list[str], str, str]:
    entity = extract_subject_company(question)
    if entity["has_exact_company"]:
        return False, [entity["subject_company"]], "", "확정 기업명 명시"
    if entity["ambiguous_group"]:
        cands = entity["subject_candidates"]
        return (
            True,
            cands,
            f"질문하신 '{entity['ambiguous_group']}' 관련 공시는 {', '.join(cands)} 중 어느 회사를 의미하나요?",
            f"그룹 약칭 모호성({entity['ambiguous_group']})",
        )

    if high_conf_threshold is not None and top_chunks:
        top1_rr = top_chunks[0].get("rerank_score")
        if top1_rr is not None and float(top1_rr) >= high_conf_threshold:
            return (
                False,
                [str(top_chunks[0].get("company", ""))],
                "",
                f"고신뢰 1위 가드 통과 (rerank={float(top1_rr):.3f} >= {high_conf_threshold:.2f})",
            )

    comp_best: dict[str, float] = {}
    for chunk in top_chunks[:5]:
        comp = str(chunk.get("company", ""))
        sc = float(chunk.get("score", 0.0))
        if comp and (comp not in comp_best or sc > comp_best[comp]):
            comp_best[comp] = sc
    ordered = sorted(comp_best.items(), key=lambda x: -x[1])
    if len(ordered) >= 2 and (ordered[0][1] - ordered[1][1]) < margin_threshold:
        cands = [c for c, _ in ordered[:3]]
        return (
            True,
            cands,
            f"질문에 기업명이 없어 {', '.join(cands)} 중 어느 회사의 공시를 찾으시는지 확인해 주세요.",
            f"상위 기업 점수 차 < {margin_threshold:.2f} ({ordered[0][1]:.3f} vs {ordered[1][1]:.3f})",
        )
    return (
        False,
        [c for c, _ in ordered[:2]],
        "",
        "단일 기업 집중 검색 결과",
    )


def _run_clarification_turn2(
    run_id: str,
    base_output: PipelineOutput,
    true_company: str | None,
    triggered: bool,
    cands: list[str],
    clar_q: str,
    reason: str,
    struct_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    assembly_mode: str = "parent_child",
    max_chars: int = 7500,
    top_k_chunks: int = 4,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
    turn1_eval_fn: Callable[[], dict[str, Any]] | None = None,
) -> PipelineOutput:
    t0 = time.perf_counter()
    if not triggered or not true_company:
        return PipelineOutput(
            run_id=run_id,
            question_id=base_output.question_id,
            question=base_output.question,
            contexts=list(base_output.contexts),
            context_sha256=base_output.context_sha256,
            retrieved_document_ids=list(base_output.retrieved_document_ids),
            top_chunks=list(base_output.top_chunks),
            latency_s=base_output.latency_s + (time.perf_counter() - t0),
            evidence_status=base_output.evidence_status,
            clarification_triggered=False,
            clarification_question="",
            candidate_companies=cands,
            notes={
                "clarify_reason": reason,
                "turn1_document_ids": list(base_output.retrieved_document_ids),
            },
        )

    # 2턴 시뮬레이션: 사용자가 확정한 기업명으로 메타데이터 필터 재검색을 수행한다.
    turn2_out = run_r3_contextual_parent_child(
        base_output.question_id,
        base_output.question,
        struct_store,
        docs,
        run_id=run_id,
        assembly_mode=assembly_mode,
        max_chars=max_chars,
        top_k_chunks=top_k_chunks,
        company_filter=true_company,
        query_vec_lookup=query_vec_lookup,
        reranker=reranker,
        rerank_fn=rerank_fn,
    )
    turn2_out.clarification_triggered = True
    turn2_out.clarification_question = clar_q
    turn2_out.candidate_companies = cands
    turn2_out.resolved_company_turn2 = true_company
    turn2_out.latency_s = base_output.latency_s + turn2_out.latency_s
    turn2_out.notes = {
        "clarify_reason": reason,
        "turn1_document_ids": list(base_output.retrieved_document_ids),
        "turn1_context_document_ids": [c.document_id for c in base_output.contexts],
    }
    if turn1_eval_fn is not None:
        turn2_out.notes.update(turn1_eval_fn())
    return turn2_out


def run_m1_clarify_rule(
    base_output: PipelineOutput,
    true_company: str | None,
    struct_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    run_id: str = "M1_clarify_rule",
    margin_threshold: float = 0.08,
    high_conf_threshold: float | None = None,
    assembly_mode: str = "parent_child",
    max_chars: int = 7500,
    top_k_chunks: int = 4,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
) -> PipelineOutput:
    """M1: 규칙 및 1차 검색 기업 분산도 기반 확인 질문 ON + 2턴 시뮬레이션."""
    triggered, cands, clar_q, reason = _should_trigger_rule_clarification(
        base_output.question,
        base_output.top_chunks,
        margin_threshold=margin_threshold,
        high_conf_threshold=high_conf_threshold,
    )
    return _run_clarification_turn2(
        run_id=run_id,
        base_output=base_output,
        true_company=true_company,
        triggered=triggered,
        cands=cands,
        clar_q=clar_q,
        reason=reason,
        struct_store=struct_store,
        docs=docs,
        assembly_mode=assembly_mode,
        max_chars=max_chars,
        top_k_chunks=top_k_chunks,
        query_vec_lookup=query_vec_lookup,
        reranker=reranker,
        rerank_fn=rerank_fn,
    )


def run_m2_clarify_llm(
    base_output: PipelineOutput,
    true_company: str | None,
    struct_store: ChunkStore,
    docs: dict[str, DocumentRecord],
    *,
    aux_llm: AuxLLMClient,
    run_id: str = "M2_clarify_llm",
    max_chars: int = 7500,
    query_vec_lookup: QueryVecFn | None = None,
    reranker: CrossEncoderReranker | None = None,
    rerank_fn: RerankFn | None = None,
    precomputed_verdict: dict[str, Any] | None = None,
) -> PipelineOutput:
    """M2: 보조 LLM 모호성 판단기 기반 확인 질문 ON + 2턴 시뮬레이션."""
    verdict = precomputed_verdict or aux_llm.judge_ambiguity(
        base_output.question, base_output.top_chunks
    )
    triggered = bool(verdict.get("needs_clarification", False))
    cands = [str(c) for c in (verdict.get("candidate_companies") or [])]
    clar_q = str(verdict.get("clarification_question") or "")
    reason = str(verdict.get("reason") or "")
    return _run_clarification_turn2(
        run_id=run_id,
        base_output=base_output,
        true_company=true_company,
        triggered=triggered,
        cands=cands,
        clar_q=clar_q,
        reason=reason,
        struct_store=struct_store,
        docs=docs,
        max_chars=max_chars,
        query_vec_lookup=query_vec_lookup,
        reranker=reranker,
        rerank_fn=rerank_fn,
    )
