"""Stage 1 RAG 6종(R0~R5) + 확인 질문(M0~M2) 토너먼트 실행 및 보고서 생성 스크립트."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_PARENT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(PACKAGE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.aux_llm import AuxLLMClient  # noqa: E402
from rag.chunkers import NaiveChunker, StructureAwareChunker  # noqa: E402
from rag.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DEFAULT_AUX_MODEL,
    DEFAULT_DENSE_MODEL,
    DEFAULT_RERANK_MODEL,
    PREPARED_DIR,
    RAG_DIR,
    STAGE1_OUTPUT_DIR,
    PipelineOutput,
)
from rag.corpus_loader import load_rag_corpus, load_train_dev_rows  # noqa: E402
from rag.metrics import evaluate_stage1_run  # noqa: E402
from rag.pipelines import (  # noqa: E402
    ChunkStore,
    _hybrid_candidates_for_queries,
    run_m0_single_turn,
    run_m1_clarify_rule,
    run_m2_clarify_llm,
    run_r0_bm25,
    run_r1_dense,
    run_r2_hybrid_rerank,
    run_r3_contextual_parent_child,
    run_r4_query_transform,
    run_r5_crag_langgraph,
)
from rag.retrievers import (  # noqa: E402
    CrossEncoderReranker,
    DenseIndex,
    KiwiTokenizer,
    BM25Index,
)


def _write_retrieved_jsonl(
    out_path: Path,
    outputs: list[PipelineOutput],
    docs: dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for out in outputs:
            top1_id = out.contexts[0].document_id if out.contexts else None
            if top1_id and top1_id in docs:
                ret_comp = docs[top1_id].company
                ret_dtype = docs[top1_id].doc_type
            else:
                ret_comp = "공시"
                ret_dtype = "문서"
            row = {
                "question_id": out.question_id,
                "question": out.question,
                "run_id": out.run_id,
                "contexts": [
                    {"document_id": c.document_id, "text": c.text}
                    for c in out.contexts
                ],
                "context_sha256": out.context_sha256,
                "retrieved_document_ids": out.retrieved_document_ids,
                "retrieved_company": ret_comp,
                "retrieved_doc_type": ret_dtype,
                "evidence_status": out.evidence_status,
                "clarification_triggered": out.clarification_triggered,
                "clarification_question": out.clarification_question,
                "candidate_companies": out.candidate_companies,
                "resolved_company_turn2": out.resolved_company_turn2,
                "crag_attempts": out.crag_attempts,
                "rewritten_queries": out.rewritten_queries,
                "latency_s": round(float(out.latency_s), 4),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _render_stage1_report(
    summaries: dict[str, dict[str, Any]],
    winner_base_id: str,
    stage2_candidates: list[str],
    meta_info: dict[str, Any],
) -> str:
    def pct(val: float | None) -> str:
        return "-" if val is None else f"{val * 100:.1f}%"

    lines: list[str] = []
    lines.append("# FinDart Stage 1 RAG 6종 · 확인 질문 토너먼트 결과 보고서\n")
    lines.append(
        f"- **고정 SFT 타깃**: `{meta_info['sft_adapter']}` (base `{meta_info['sft_base']}`, `P0 + greedy + thinking=False`)"
    )
    lines.append(
        f"- **평가 셋**: 개인 Train/Dev 층화 `{meta_info['num_questions']}`문항 (Test·Calibration 완전 격리) / 전체 색인 `{meta_info['num_docs']}`문서"
    )
    lines.append(
        f"- **사용 모델**: Dense `{meta_info['dense_model']}`, Reranker `{meta_info['rerank_model']}`, Aux LLM `{meta_info['aux_model']}` (`{meta_info['aux_backend']}`)\n"
    )

    lines.append("## 1. Track A — RAG 6종 종합 비교표 (검색 · 문맥 조립 품질)\n")
    lines.append(
        "| RAG ID | Doc Recall@1 | Doc in Context | MRR | 기업 Hit@1 | 타사 혼입률 | 단위 보존율 | 수치 커버리지 | 평균 문맥 길이 | 평균 지연 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rid in (
        "R0_bm25",
        "R1_dense",
        "R2_hybrid_rerank",
        "R3_contextual_parent_child",
        "R4_query_transform",
        "R5_crag_langgraph",
    ):
        s = summaries[rid]
        lines.append(
            f"| `{rid}` | {pct(s['doc_recall_at_1'])} | **{pct(s['doc_in_context'])}** | "
            f"{s['mrr']:.3f} | {pct(s['company_hit_at_1'])} | {pct(s['wrong_company_context_rate'])} | "
            f"{pct(s['unit_preservation_rate'])} | {pct(s['numeric_fact_coverage'])} | "
            f"{s['avg_context_chars']:.0f}자 | {s['avg_latency_s']:.2f}초 |"
        )

    lines.append("\n## 2. 모호성 계층별 `Doc in Context` 분해표 (Track A)\n")
    lines.append(
        "| RAG ID | explicit (30) | alias_affiliate (10) | missing_with_clue (30) | missing_generic (30) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for rid in (
        "R0_bm25",
        "R1_dense",
        "R2_hybrid_rerank",
        "R3_contextual_parent_child",
        "R4_query_transform",
        "R5_crag_langgraph",
    ):
        bs = summaries[rid]["by_stratum"]
        lines.append(
            f"| `{rid}` | {pct(bs['explicit']['doc_in_context'])} | "
            f"{pct(bs['alias_affiliate']['doc_in_context'])} | "
            f"{pct(bs['missing_with_clue']['doc_in_context'])} | "
            f"{pct(bs['missing_generic']['doc_in_context'])} |"
        )

    lines.append(f"\n## 3. Track B — 확인 질문 ON vs OFF 비교 (기반 RAG: `{winner_base_id}`)\n")
    lines.append(
        "| 모드 | 1턴 Doc in Context | 2턴 최종 Doc in Context | 개선폭 | 발동률 | 범용 모호 재현율(TP) | 명확 문항 오탐률(FP) | 평균 지연 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mid in ("M0_single_turn_off", "M1_clarify_rule", "M2_clarify_llm"):
        s = summaries[mid]
        lines.append(
            f"| `{mid}` | {pct(s['turn1_doc_in_context'])} | **{pct(s['doc_in_context'])}** | "
            f"+{s['turn2_gain_in_context']*100:.1f}%p | {pct(s['clarification_rate'])} | "
            f"{pct(s['clarification_tp_generic_rate'])} | {pct(s['clarification_fp_clear_rate'])} | "
            f"{s['avg_latency_s']:.2f}초 |"
        )

    lines.append("\n## 4. Stage 2 (Colab L4 SFT `Exp 2` 실제 생성 · 채점) 추천 후보\n")
    lines.append(
        "GPU 자원과 추론 시간을 아끼기 위해 아래 후보들만 Stage 2 Colab L4에서 `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball`로 최종 답변 생성·채점하는 것을 권장합니다.\n"
    )
    for idx, cid in enumerate(stage2_candidates, start=1):
        s = summaries[cid]
        lines.append(
            f"{idx}. **`{cid}`** — Doc in Context `{pct(s['doc_in_context'])}`, "
            f"Recall@1 `{pct(s['doc_recall_at_1'])}`, 단위 보존 `{pct(s['unit_preservation_rate'])}`"
        )
    lines.append("")
    return "\n".join(lines)


def run_tournament(
    *,
    dev_ids_path: Path,
    dev_meta_path: Path,
    aux_backend: str,
    aux_model: str,
    dense_model: str,
    rerank_model: str,
    use_kiwi: bool,
    out_dir: Path,
    report_path: Path,
    summary_json_path: Path,
) -> dict[str, Any]:
    """8GB VRAM 순차 로딩 전략으로 Stage 1 전체 9개 실행을 수행한다."""
    dev_ids = [int(x) for x in json.loads(dev_ids_path.read_text(encoding="utf-8"))]
    meta_list = json.loads(dev_meta_path.read_text(encoding="utf-8"))
    meta_by_qid = {int(m["question_id"]): m for m in meta_list}

    docs = load_rag_corpus(PREPARED_DIR, verify_hash=True)
    qa_rows = load_train_dev_rows(dev_ids, PREPARED_DIR)
    questions = [(qid, qa_rows[qid]["question"]) for qid in dev_ids]

    print(f"[Stage 1] 코퍼스 로드 완료: {len(docs)}문서 / Dev {len(questions)}문항")

    # Phase 1: Aux LLM Step 1 — R4 질의 변환 일괄 생성 (Dense 로딩 전 VRAM 완전 확보)
    aux_llm = AuxLLMClient(backend=aux_backend, model_name=aux_model)
    r4_transforms: dict[int, dict[str, Any]] = {}
    r4_transform_lat: dict[int, float] = {}
    t_p1 = time.perf_counter()
    for qid, q in questions:
        t0 = time.perf_counter()
        r4_transforms[qid] = aux_llm.transform_query(q)
        r4_transform_lat[qid] = time.perf_counter() - t0
    print(f"[Phase 1] R4 질의 변환 완료 ({time.perf_counter() - t_p1:.1f}초)")
    aux_llm.unload()

    # Phase 2: 청킹 + BM25 + Dense 코퍼스/질의 임베딩 일괄 계산 및 캐싱
    naive_chunker = NaiveChunker(chunk_chars=1200, overlap=150)
    struct_chunker = StructureAwareChunker(
        max_chunk_chars=1200, atomic_table_max_chars=1800, parent_section_max_chars=2400
    )
    naive_chunks = naive_chunker.chunk_corpus(docs)
    struct_chunks = struct_chunker.chunk_corpus(docs)
    print(f"[Phase 2] 청킹 완료: Naive={len(naive_chunks)}개, Struct={len(struct_chunks)}개")

    tokenizer = KiwiTokenizer(use_kiwi=use_kiwi)
    naive_bm25 = BM25Index(naive_chunks, tokenizer=tokenizer)
    struct_bm25 = BM25Index(struct_chunks, tokenizer=tokenizer)

    naive_dense = DenseIndex(naive_chunks, cache_key=naive_chunker.key, model_name=dense_model)
    struct_dense = DenseIndex(struct_chunks, cache_key=struct_chunker.key, model_name=dense_model)

    all_queries_to_encode: list[str] = []
    seen_q: set[str] = set()
    for qid, q in questions:
        for cand_q in [q, r4_transforms[qid]["rewritten"], *r4_transforms[qid]["sub_queries"]]:
            cq = str(cand_q).strip()
            if cq and cq not in seen_q:
                seen_q.add(cq)
                all_queries_to_encode.append(cq)

    t_enc0 = time.perf_counter()
    # 임베딩 모델이 동일하므로 naive_dense 또는 struct_dense 하나로 질의 벡터를 일괄 계산한다.
    q_vecs_arr = struct_dense.encode_queries(all_queries_to_encode)
    enc_per_q = (time.perf_counter() - t_enc0) / max(1, len(all_queries_to_encode))
    query_vec_cache: dict[str, np.ndarray] = {
        qtext: q_vecs_arr[i] for i, qtext in enumerate(all_queries_to_encode)
    }
    naive_dense.unload()
    struct_dense.unload()
    print(f"[Phase 2] Dense 질의 인코딩 {len(all_queries_to_encode)}개 완료 ({enc_per_q*1000:.1f}ms/q)")

    naive_store = ChunkStore("naive", naive_chunks, naive_bm25, naive_dense)
    struct_store = ChunkStore("struct", struct_chunks, struct_bm25, struct_dense)
    qvec_lookup = lambda q_str: query_vec_cache.get(q_str)

    # Phase 3: R0, R1 실행 + R2/R3/R4 1차 RRF 후보 수집 (CPU)
    r0_outputs = [
        run_r0_bm25(qid, q, naive_store, docs) for qid, q in questions
    ]
    r1_outputs = [
        run_r1_dense(qid, q, naive_store, docs, query_vec_lookup=qvec_lookup)
        for qid, q in questions
    ]
    for out in r1_outputs:
        out.latency_s += enc_per_q

    r2_cands_map: dict[int, list[Any]] = {}
    r3_cands_map: dict[int, list[Any]] = {}
    r4_cands_map: dict[int, list[Any]] = {}
    unique_pairs: set[tuple[str, str]] = set()

    for qid, q in questions:
        c2 = _hybrid_candidates_for_queries(
            naive_store, [q], top_k_per_retriever=20, top_n_rrf=20, query_vec_lookup=qvec_lookup
        )
        c3 = _hybrid_candidates_for_queries(
            struct_store, [q], top_k_per_retriever=20, top_n_rrf=20, query_vec_lookup=qvec_lookup
        )
        tf = r4_transforms[qid]
        q4_list = [q]
        w4_list = [1.5]
        if tf["rewritten"] and tf["rewritten"] != q:
            q4_list.append(tf["rewritten"])
            w4_list.append(1.0)
        for sq in tf["sub_queries"][:2]:
            if sq not in q4_list:
                q4_list.append(sq)
                w4_list.append(0.8)
        c4 = _hybrid_candidates_for_queries(
            struct_store,
            q4_list,
            query_weights=w4_list,
            top_k_per_retriever=18,
            top_n_rrf=20,
            query_vec_lookup=qvec_lookup,
        )
        r2_cands_map[qid] = c2
        r3_cands_map[qid] = c3
        r4_cands_map[qid] = c4
        for cands in (c2, c3, c4):
            for it in cands:
                unique_pairs.add((q, it.chunk.search_text))

    # Phase 4: Cross-Encoder Reranker 일괄 배치 채점 후 즉시 언로드
    reranker = CrossEncoderReranker(model_name=rerank_model)
    pair_list = list(unique_pairs)
    t_rr0 = time.perf_counter()
    pair_scores = reranker.score_pairs(pair_list)
    rr_total_s = time.perf_counter() - t_rr0
    rr_per_pair = rr_total_s / max(1, len(pair_list))
    rerank_cache: dict[tuple[str, str], float] = dict(zip(pair_list, pair_scores))
    reranker.unload()
    print(f"[Phase 4] Reranker {len(pair_list)}쌍 채점 완료 ({rr_total_s:.1f}초)")

    def cached_rerank_fn(pairs: list[tuple[str, str]]) -> list[float]:
        return [rerank_cache[p] for p in pairs]

    r2_outputs = [
        run_r2_hybrid_rerank(
            qid, q, naive_store, docs, query_vec_lookup=qvec_lookup, rerank_fn=cached_rerank_fn
        )
        for qid, q in questions
    ]
    r3_outputs = [
        run_r3_contextual_parent_child(
            qid, q, struct_store, docs, query_vec_lookup=qvec_lookup, rerank_fn=cached_rerank_fn
        )
        for qid, q in questions
    ]
    r4_outputs = [
        run_r4_query_transform(
            qid,
            q,
            struct_store,
            docs,
            aux_llm=aux_llm,
            query_vec_lookup=qvec_lookup,
            rerank_fn=cached_rerank_fn,
            precomputed_transform=r4_transforms[qid],
        )
        for qid, q in questions
    ]
    for out, (qid, _) in zip(r2_outputs, questions):
        out.latency_s += enc_per_q + len(r2_cands_map[qid]) * rr_per_pair
    for out, (qid, _) in zip(r3_outputs, questions):
        out.latency_s += enc_per_q + len(r3_cands_map[qid]) * rr_per_pair
    for out, (qid, _) in zip(r4_outputs, questions):
        out.latency_s += (
            r4_transform_lat[qid]
            + 3 * enc_per_q
            + len(r4_cands_map[qid]) * rr_per_pair
        )

    # Track A 중간 우승 기반 선택 (R3 vs R4 중 doc_in_context 높은 모델 기준 M0~M2 연결)
    r3_eval_tmp = evaluate_stage1_run(r3_outputs, meta_by_qid, docs)["summary"]
    r4_eval_tmp = evaluate_stage1_run(r4_outputs, meta_by_qid, docs)["summary"]
    clarify_base_id = (
        "R4_query_transform"
        if r4_eval_tmp["doc_in_context"] > r3_eval_tmp["doc_in_context"] + 0.015
        else "R3_contextual_parent_child"
    )
    clarify_base_outputs = (
        r4_outputs if clarify_base_id == "R4_query_transform" else r3_outputs
    )
    print(f"[Phase 4] Track B 기준 RAG 선택: {clarify_base_id}")

    # Phase 5: Aux LLM Step 2 — R5 1차 판정(grade_and_rewrite) + M2 모호성 판정(judge_ambiguity)
    r5_grades: dict[int, dict[str, Any]] = {}
    r5_grade_lat: dict[int, float] = {}
    m2_verdicts: dict[int, dict[str, Any]] = {}
    m2_lat: dict[int, float] = {}

    t_p5 = time.perf_counter()
    for out_r3, out_base in zip(r3_outputs, clarify_base_outputs):
        qid = out_r3.question_id
        top_sc = out_r3.top_chunks[0]["score"] if out_r3.top_chunks else 0.0
        t0 = time.perf_counter()
        r5_grades[qid] = aux_llm.grade_and_rewrite(
            out_r3.question, out_r3.contexts, top_score=top_sc
        )
        r5_grade_lat[qid] = time.perf_counter() - t0

        t1 = time.perf_counter()
        m2_verdicts[qid] = aux_llm.judge_ambiguity(out_base.question, out_base.top_chunks)
        m2_lat[qid] = time.perf_counter() - t1
    print(f"[Phase 5] Aux LLM 판정(R5+M2) 완료 ({time.perf_counter() - t_p5:.1f}초)")
    aux_llm.unload()

    # Phase 6: R5 재검색 쿼리 및 M1/M2 2턴 추가 후보에 대한 Dense + Rerank 일괄 보충
    extra_queries = [
        str(v["rewritten_query"]).strip()
        for v in r5_grades.values()
        if not v["sufficient"] and str(v.get("rewritten_query", "")).strip()
    ]
    extra_queries = [q for q in dict.fromkeys(extra_queries) if q not in query_vec_cache]
    if extra_queries:
        ex_vecs = struct_dense.encode_queries(extra_queries)
        for q_str, vec in zip(extra_queries, ex_vecs):
            query_vec_cache[q_str] = vec
        struct_dense.unload()

    # R5 2차 후보 및 M1/M2 2턴 후보 수집 후 미채점 쌍 일괄 재정렬
    from rag.pipelines import _should_trigger_rule_clarification

    extra_pairs: set[tuple[str, str]] = set()
    for qid, q in questions:
        v = r5_grades[qid]
        if not v["sufficient"]:
            rq = str(v.get("rewritten_query") or "").strip() or aux_llm._heuristic_transform_query(q)["rewritten"]
            cands2 = _hybrid_candidates_for_queries(
                struct_store, [q, rq], query_weights=[1.0, 1.3], top_k_per_retriever=20, top_n_rrf=24, query_vec_lookup=qvec_lookup
            )
            for it in cands2:
                pair = (q, it.chunk.search_text)
                if pair not in rerank_cache:
                    extra_pairs.add(pair)

    for out_base in clarify_base_outputs:
        qid = out_base.question_id
        q = out_base.question
        true_comp = meta_by_qid[qid]["company"]
        m1_trig, _, _, _ = _should_trigger_rule_clarification(q, out_base.top_chunks)
        m2_trig = bool(m2_verdicts[qid]["needs_clarification"])
        if m1_trig or m2_trig:
            cands_t2 = _hybrid_candidates_for_queries(
                struct_store,
                [q],
                top_k_per_retriever=20,
                top_n_rrf=20,
                company_filter=true_comp,
                query_vec_lookup=qvec_lookup,
            )
            for it in cands_t2:
                pair = (q, it.chunk.search_text)
                if pair not in rerank_cache:
                    extra_pairs.add(pair)

    if extra_pairs:
        ep_list = list(extra_pairs)
        ep_scores = reranker.score_pairs(ep_list)
        for p, sc in zip(ep_list, ep_scores):
            rerank_cache[p] = sc
        reranker.unload()
        print(f"[Phase 6] 추가 Reranker {len(ep_list)}쌍 보충 완료")

    # Phase 7: R5 LangGraph 그래프 실행 + M0/M1/M2 실행 + 지표/보고서 저장
    r5_outputs = []
    for qid, q in questions:
        out5 = run_r5_crag_langgraph(
            qid,
            q,
            struct_store,
            docs,
            aux_llm=aux_llm,
            query_vec_lookup=qvec_lookup,
            rerank_fn=cached_rerank_fn,
            precomputed_grade=r5_grades,
        )
        out5.latency_s += (
            enc_per_q * out5.crag_attempts
            + r5_grade_lat[qid]
            + 20 * rr_per_pair * out5.crag_attempts
        )
        r5_outputs.append(out5)

    m0_outputs = [run_m0_single_turn(out_b) for out_b in clarify_base_outputs]
    m1_outputs = []
    m2_outputs = []
    for out_b in clarify_base_outputs:
        qid = out_b.question_id
        true_comp = meta_by_qid[qid]["company"]
        out1 = run_m1_clarify_rule(
            out_b,
            true_comp,
            struct_store,
            docs,
            query_vec_lookup=qvec_lookup,
            rerank_fn=cached_rerank_fn,
        )
        if out1.clarification_triggered:
            out1.latency_s += enc_per_q + 20 * rr_per_pair
        m1_outputs.append(out1)

        out2 = run_m2_clarify_llm(
            out_b,
            true_comp,
            struct_store,
            docs,
            aux_llm=aux_llm,
            query_vec_lookup=qvec_lookup,
            rerank_fn=cached_rerank_fn,
            precomputed_verdict=m2_verdicts[qid],
        )
        out2.latency_s += m2_lat[qid]
        if out2.clarification_triggered:
            out2.latency_s += enc_per_q + 20 * rr_per_pair
        m2_outputs.append(out2)

    all_runs = [
        ("R0_bm25", r0_outputs),
        ("R1_dense", r1_outputs),
        ("R2_hybrid_rerank", r2_outputs),
        ("R3_contextual_parent_child", r3_outputs),
        ("R4_query_transform", r4_outputs),
        ("R5_crag_langgraph", r5_outputs),
        ("M0_single_turn_off", m0_outputs),
        ("M1_clarify_rule", m1_outputs),
        ("M2_clarify_llm", m2_outputs),
    ]

    summaries: dict[str, dict[str, Any]] = {}
    per_q_dump: dict[str, list[dict[str, Any]]] = {}
    for run_id, outputs in all_runs:
        _write_retrieved_jsonl(out_dir / f"retrieved_{run_id}.jsonl", outputs, docs)
        eval_res = evaluate_stage1_run(outputs, meta_by_qid, docs)
        summaries[run_id] = eval_res["summary"]
        per_q_dump[run_id] = eval_res["per_question"]

    # Stage 2 SFT 추론 추천 후보 선정 (기준선 R0 + R2 + Track A 최고 + Track B 최고)
    track_a_best = max(
        ("R3_contextual_parent_child", "R4_query_transform", "R5_crag_langgraph"),
        key=lambda rid: (
            summaries[rid]["doc_in_context"],
            summaries[rid]["doc_recall_at_1"],
            -summaries[rid]["avg_latency_s"],
        ),
    )
    track_b_best = max(
        ("M1_clarify_rule", "M2_clarify_llm"),
        key=lambda mid: (
            summaries[mid]["doc_in_context"],
            -summaries[mid]["clarification_fp_clear_rate"],
        ),
    )
    stage2_candidates = list(
        dict.fromkeys(["R0_bm25", "R2_hybrid_rerank", track_a_best, track_b_best])
    )

    meta_info = {
        "sft_adapter": "Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball",
        "sft_base": "unsloth/Qwen3-14B-unsloth-bnb-4bit@46105e24",
        "num_questions": len(questions),
        "num_docs": len(docs),
        "dense_model": dense_model,
        "rerank_model": rerank_model,
        "aux_model": aux_model,
        "aux_backend": aux_backend,
        "clarify_base_id": clarify_base_id,
    }

    summary_payload = {
        "meta": meta_info,
        "summaries": summaries,
        "stage2_recommended": stage2_candidates,
        "per_question": per_q_dump,
    }
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_md = _render_stage1_report(
        summaries, clarify_base_id, stage2_candidates, meta_info
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[Stage 1] 완료! 보고서 저장: {report_path}")
    return summary_payload


def main() -> None:
    """Stage 1 토너먼트 실행 CLI 진입점."""
    parser = argparse.ArgumentParser(description="FinDart Stage 1 RAG 토너먼트 실행")
    parser.add_argument(
        "--dev-ids",
        type=Path,
        default=ARTIFACTS_DIR / "dev100_ids.json",
        help="Dev 문항 ID 목록 JSON 경로",
    )
    parser.add_argument(
        "--dev-meta",
        type=Path,
        default=ARTIFACTS_DIR / "dev100_meta.json",
        help="Dev 문항 진단 메타 JSON 경로",
    )
    parser.add_argument(
        "--aux-backend",
        choices=("hf", "heuristic"),
        default="hf",
        help="보조 LLM 실행 백엔드",
    )
    parser.add_argument(
        "--aux-model",
        type=str,
        default=DEFAULT_AUX_MODEL,
        help="HF 보조 LLM 모델명",
    )
    parser.add_argument(
        "--dense-model",
        type=str,
        default=DEFAULT_DENSE_MODEL,
        help="Dense 임베딩 모델명",
    )
    parser.add_argument(
        "--rerank-model",
        type=str,
        default=DEFAULT_RERANK_MODEL,
        help="Cross-Encoder 재정렬 모델명",
    )
    parser.add_argument(
        "--no-kiwi",
        action="store_true",
        help="Kiwi 형태소 분석 대신 경량 정규식 토크나이저 사용",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=STAGE1_OUTPUT_DIR,
        help="retrieved_*.jsonl 저장 디렉터리",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=RAG_DIR / "STAGE1_TOURNAMENT_REPORT.md",
        help="Stage 1 마크다운 보고서 저장 경로",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=ARTIFACTS_DIR / "stage1_summary.json",
        help="Stage 1 요약 JSON 저장 경로",
    )
    args = parser.parse_args()

    run_tournament(
        dev_ids_path=args.dev_ids,
        dev_meta_path=args.dev_meta,
        aux_backend=args.aux_backend,
        aux_model=args.aux_model,
        dense_model=args.dense_model,
        rerank_model=args.rerank_model,
        use_kiwi=not args.no_kiwi,
        out_dir=args.out_dir,
        report_path=args.report_path,
        summary_json_path=args.summary_json,
    )


if __name__ == "__main__":
    main()
