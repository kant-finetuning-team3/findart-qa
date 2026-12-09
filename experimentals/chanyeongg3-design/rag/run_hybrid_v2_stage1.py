"""M1_hybrid_v2 (섹션 확장 + 점수 컷오프 + 고신뢰 가드) Stage 1 검증 실행기."""

from __future__ import annotations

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

from rag.chunkers import StructureAwareChunker  # noqa: E402
from rag.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DEFAULT_DENSE_MODEL,
    DEFAULT_RERANK_MODEL,
    PREPARED_DIR,
    STAGE1_OUTPUT_DIR,
)
from rag.corpus_loader import load_rag_corpus, load_train_dev_rows  # noqa: E402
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
)
from rag.run_stage1_tournament import _write_retrieved_jsonl  # noqa: E402


def main() -> None:
    """인접 섹션 확장, Rerank 컷오프, 고신뢰 가드를 적용한 v2 Stage 1 지표를 산출한다."""
    dev_ids = [
        int(x)
        for x in json.loads((ARTIFACTS_DIR / "dev100_ids.json").read_text(encoding="utf-8"))
    ]
    meta_list = json.loads((ARTIFACTS_DIR / "dev100_meta.json").read_text(encoding="utf-8"))
    meta_by_qid = {int(m["question_id"]): m for m in meta_list}

    docs = load_rag_corpus(PREPARED_DIR, verify_hash=True)
    qa_rows = load_train_dev_rows(dev_ids, PREPARED_DIR)
    questions = [(qid, qa_rows[qid]["question"]) for qid in dev_ids]

    struct_chunker = StructureAwareChunker(
        max_chunk_chars=1200, atomic_table_max_chars=1800, parent_section_max_chars=2400
    )
    struct_chunks = struct_chunker.chunk_corpus(docs)
    struct_bm25 = BM25Index(struct_chunks, tokenizer=KiwiTokenizer(use_kiwi=True))
    struct_dense = DenseIndex(
        struct_chunks, cache_key=struct_chunker.key, model_name=DEFAULT_DENSE_MODEL
    )

    t_enc = time.perf_counter()
    q_texts = [q for _, q in questions]
    q_vecs = struct_dense.encode_queries(q_texts)
    enc_per_q = (time.perf_counter() - t_enc) / max(1, len(q_texts))
    q_cache: dict[str, np.ndarray] = dict(zip(q_texts, q_vecs))
    struct_dense.unload()

    struct_store = ChunkStore("struct", struct_chunks, struct_bm25, struct_dense)
    qvec_lookup = lambda q_str: q_cache.get(q_str)

    unique_pairs: set[tuple[str, str]] = set()
    cands_map: dict[int, list[Any]] = {}
    for qid, q in questions:
        cands = _hybrid_candidates_for_queries(
            struct_store, [q], top_k_per_retriever=20, top_n_rrf=20, query_vec_lookup=qvec_lookup
        )
        cands_map[qid] = cands
        for it in cands:
            unique_pairs.add((q, it.chunk.search_text))

    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANK_MODEL)
    pair_list = list(unique_pairs)
    t_rr = time.perf_counter()
    pair_scores = reranker.score_pairs(pair_list)
    rr_per_pair = (time.perf_counter() - t_rr) / max(1, len(pair_list))
    rerank_cache: dict[tuple[str, str], float] = dict(zip(pair_list, pair_scores))

    # 1) R_hybrid_v2 (확인 질문 OFF: section_topk + max_chars=6000 + top_k=6 + 컷오프)
    r_v2_outputs = [
        run_r3_contextual_parent_child(
            qid,
            q,
            struct_store,
            docs,
            run_id="R_hybrid_v2",
            assembly_mode="section_topk",
            max_chars=6000,
            top_k_chunks=6,
            query_vec_lookup=qvec_lookup,
            rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
        )
        for qid, q in questions
    ]
    for out, (qid, _) in zip(r_v2_outputs, questions):
        out.latency_s += enc_per_q + len(cands_map[qid]) * rr_per_pair

    # 2) M1_hybrid_v2 (확인 질문 ON + 고신뢰 1위 가드 >= 0.65)
    extra_pairs: set[tuple[str, str]] = set()
    for out_h in r_v2_outputs:
        qid = out_h.question_id
        true_comp = meta_by_qid[qid]["company"]
        trig, _, _, _ = _should_trigger_rule_clarification(
            out_h.question, out_h.top_chunks, high_conf_threshold=0.65
        )
        if trig:
            cands_t2 = _hybrid_candidates_for_queries(
                struct_store,
                [out_h.question],
                top_k_per_retriever=20,
                top_n_rrf=20,
                company_filter=true_comp,
                query_vec_lookup=qvec_lookup,
            )
            for it in cands_t2:
                pair = (out_h.question, it.chunk.search_text)
                if pair not in rerank_cache:
                    extra_pairs.add(pair)

    if extra_pairs:
        ep_list = list(extra_pairs)
        ep_scores = reranker.score_pairs(ep_list)
        for p, sc in zip(ep_list, ep_scores):
            rerank_cache[p] = sc
    reranker.unload()

    m1_v2_outputs = []
    for out_h in r_v2_outputs:
        qid = out_h.question_id
        true_comp = meta_by_qid[qid]["company"]
        out_m1 = run_m1_clarify_rule(
            out_h,
            true_comp,
            struct_store,
            docs,
            run_id="M1_hybrid_v2",
            high_conf_threshold=0.65,
            assembly_mode="section_topk",
            max_chars=6000,
            top_k_chunks=6,
            query_vec_lookup=qvec_lookup,
            rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
        )
        if out_m1.clarification_triggered:
            out_m1.latency_s += enc_per_q + 20 * rr_per_pair
        m1_v2_outputs.append(out_m1)

    _write_retrieved_jsonl(
        STAGE1_OUTPUT_DIR / "retrieved_R_hybrid_v2.jsonl", r_v2_outputs, docs
    )
    _write_retrieved_jsonl(
        STAGE1_OUTPUT_DIR / "retrieved_M1_hybrid_v2.jsonl", m1_v2_outputs, docs
    )

    eval_r_v2 = evaluate_stage1_run(r_v2_outputs, meta_by_qid, docs)
    eval_m1_v2 = evaluate_stage1_run(m1_v2_outputs, meta_by_qid, docs)
    payload = {
        "R_hybrid_v2": eval_r_v2["summary"],
        "M1_hybrid_v2": eval_m1_v2["summary"],
    }
    (ARTIFACTS_DIR / "hybrid_v2_stage1_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
