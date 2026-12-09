"""1턴부터 기업명 Hard Filter(company_filter)를 적용한 M1_hybrid_wide_top3 Stage 1 검증 스크립트."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP_PARENT = ROOT / "experimentals" / "chanyeongg3-design"
for _p in (str(ROOT), str(EXP_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.chunkers import StructureAwareChunker  # noqa: E402
from rag.config import DEFAULT_DENSE_MODEL, DEFAULT_RERANK_MODEL, PREPARED_DIR  # noqa: E402
from rag.corpus_loader import load_rag_corpus, load_train_dev_rows  # noqa: E402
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
from src.rag import (  # noqa: E402
    DEFAULT_TOP3_MAX_CHARS,
    DEFAULT_TOP3_SHARES,
    _MULTIDOC_USER_GUIDE,
    _allocate_char_budgets,
    focus_table_preserving_excerpt,
    tokenize_korean_bigram,
)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_idf_map(docs: dict[str, Any]) -> dict[str, float]:
    df: Counter[str] = Counter()
    n_docs = len(docs)
    for doc in docs.values():
        for tok in set(tokenize_korean_bigram(doc.text)):
            df[tok] += 1
    return {
        tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for tok, freq in df.items()
    }


def main() -> None:
    """Dev 120건에 대해 1턴 Hard Filter 적용 후 기존 wide_top3와 Stage 1 지표를 비교한다."""
    t0 = time.perf_counter()
    base_wide_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/inputs_clean/rag_dev120_clean_ids.m1_hybrid_wide_top3.inputs.jsonl"
    out_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/inputs_clean/rag_dev120_clean_ids.m1_hybrid_wide_top3_hardfilter.inputs.jsonl"

    base_rows = [json.loads(l) for l in base_wide_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_by_qid = {int(r["question_id"]): r for r in base_rows}
    dev120_ids = [int(r["question_id"]) for r in base_rows]

    docs = load_rag_corpus(PREPARED_DIR, verify_hash=True)
    qa_rows = load_train_dev_rows(dev120_ids, PREPARED_DIR)
    idf_map = _compute_idf_map(docs)

    struct_chunker = StructureAwareChunker(
        max_chunk_chars=1200, atomic_table_max_chars=1800, parent_section_max_chars=2400
    )
    struct_chunks = struct_chunker.chunk_corpus(docs)
    struct_bm25 = BM25Index(struct_chunks, tokenizer=KiwiTokenizer(use_kiwi=True))
    struct_dense = DenseIndex(
        struct_chunks, cache_key=struct_chunker.key, model_name=DEFAULT_DENSE_MODEL
    )

    q_texts = [qa_rows[qid]["question"] for qid in dev120_ids]
    q_vecs = struct_dense.encode_queries(q_texts)
    q_cache: dict[str, np.ndarray] = dict(zip(q_texts, q_vecs))
    struct_dense.unload()

    struct_store = ChunkStore("struct", struct_chunks, struct_bm25, struct_dense)
    qvec_lookup = lambda q_str: q_cache.get(q_str)

    # 1턴 Hard Filter 여부 결정 + 후보 수집
    hard_filters: dict[int, str | None] = {}
    unique_pairs: set[tuple[str, str]] = set()
    for qid in dev120_ids:
        q = qa_rows[qid]["question"]
        ent = extract_subject_company(q)
        c_filt = str(ent["subject_company"]) if ent["has_exact_company"] else None
        hard_filters[qid] = c_filt
        cands = _hybrid_candidates_for_queries(
            struct_store,
            [q],
            top_k_per_retriever=20,
            top_n_rrf=20,
            company_filter=c_filt,
            query_vec_lookup=qvec_lookup,
        )
        if not cands and c_filt is not None:
            hard_filters[qid] = None
            cands = _hybrid_candidates_for_queries(
                struct_store, [q], top_k_per_retriever=20, top_n_rrf=20, query_vec_lookup=qvec_lookup
            )
        for it in cands:
            unique_pairs.add((q, it.chunk.search_text))

    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANK_MODEL)
    pair_list = list(unique_pairs)
    rerank_cache: dict[tuple[str, str], float] = dict(zip(pair_list, reranker.score_pairs(pair_list)))

    # 1차 실행 + M1 확인질문 2턴 후보 재정렬
    hybrid_outs = []
    extra_pairs: set[tuple[str, str]] = set()
    for qid in dev120_ids:
        q = qa_rows[qid]["question"]
        c_filt = hard_filters[qid]
        out_h = run_r3_contextual_parent_child(
            qid,
            q,
            struct_store,
            docs,
            run_id="M1_hybrid_hardfilter",
            assembly_mode="naive_topk",
            max_chars=5200,
            top_k_chunks=4,
            company_filter=c_filt,
            query_vec_lookup=qvec_lookup,
            rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
        )
        hybrid_outs.append(out_h)
        if c_filt is None:
            trig, _, _, _ = _should_trigger_rule_clarification(q, out_h.top_chunks)
            if trig:
                true_comp = str(qa_rows[qid]["company"])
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
        for p, sc in zip(ep_list, reranker.score_pairs(ep_list)):
            rerank_cache[p] = sc
    reranker.unload()

    out_rows: list[dict[str, Any]] = []
    for out_h in hybrid_outs:
        qid = out_h.question_id
        if hard_filters[qid] is None:
            out_m1 = run_m1_clarify_rule(
                out_h,
                str(qa_rows[qid]["company"]),
                struct_store,
                docs,
                run_id="M1_hybrid_wide_top3_hardfilter",
                assembly_mode="naive_topk",
                max_chars=5200,
                top_k_chunks=4,
                query_vec_lookup=qvec_lookup,
                rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
            )
        else:
            out_m1 = out_h

        selected_ids = [str(did) for did in out_m1.retrieved_document_ids[:3] if str(did) in docs]
        lengths = [len(docs[did].text) for did in selected_ids]
        budgets = _allocate_char_budgets(lengths, DEFAULT_TOP3_MAX_CHARS, DEFAULT_TOP3_SHARES)

        contexts: list[dict[str, Any]] = []
        for rank_idx, (did, budget) in enumerate(zip(selected_ids, budgets)):
            doc = docs[did]
            title = f"{doc.company} {doc.doc_type}"
            excerpt = focus_table_preserving_excerpt(
                doc.text, out_m1.question, max_chars=budget, idf_map=idf_map
            )
            contexts.append(
                {
                    "document_id": did,
                    "text": f"[후보 문서 {rank_idx + 1}] 문서 제목: {title}\n{excerpt}",
                }
            )

        joined = "\n\n".join(c["text"] for c in contexts)
        ctx_sha = _text_hash(joined)
        old_r = base_by_qid[qid]
        system_prompt = old_r["messages"][0]["content"]
        user_content = f"{_MULTIDOC_USER_GUIDE}\n\n{joined}\n\n질문: {out_m1.question}"
        expected_ids = [str(x) for x in old_r["expected_document_ids"]]
        ctx_doc_ids = {str(c["document_id"]) for c in contexts}
        ret_doc_ids = [str(rid) for rid in out_m1.retrieved_document_ids]

        new_r = dict(old_r)
        new_r["preset"] = "m1_hybrid_wide_top3_hardfilter"
        new_r["contexts"] = contexts
        new_r["context_sha256"] = ctx_sha
        new_r["retrieved_document_ids"] = ret_doc_ids
        new_r["filter_company"] = hard_filters[qid] or out_m1.resolved_company_turn2 or None
        new_r["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        new_r["gold_in_contexts"] = any(eid in ctx_doc_ids for eid in expected_ids)
        new_r["gold_in_retrieved"] = any(eid in set(ret_doc_ids) for eid in expected_ids)
        out_rows.append(new_r)

    with out_path.open("w", encoding="utf-8") as f:
        for nr in out_rows:
            f.write(json.dumps(nr, ensure_ascii=False) + "\n")

    def _wrong_comp(r: dict[str, Any]) -> bool:
        target = str(r["company"])
        return any(docs[str(c["document_id"])].company != target for c in r["contexts"])

    old_ctx_hit = sum(1 for r in base_rows if r["gold_in_contexts"])
    new_ctx_hit = sum(1 for r in out_rows if r["gold_in_contexts"])
    old_ret_hit = sum(1 for r in base_rows if r["gold_in_retrieved"])
    new_ret_hit = sum(1 for r in out_rows if r["gold_in_retrieved"])
    old_wrong = sum(1 for r in base_rows if _wrong_comp(r))
    new_wrong = sum(1 for r in out_rows if _wrong_comp(r))
    changed_qids = [
        r["question_id"]
        for r in out_rows
        if r["context_sha256"] != base_by_qid[r["question_id"]]["context_sha256"]
    ]
    print(
        json.dumps(
            {
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "turn1_hard_filtered_count": sum(1 for v in hard_filters.values() if v is not None),
                "wide_top3_baseline": {
                    "gold_in_contexts": f"{old_ctx_hit}/120 ({old_ctx_hit/120:.1%})",
                    "gold_in_retrieved": f"{old_ret_hit}/120 ({old_ret_hit/120:.1%})",
                    "wrong_company_in_contexts": f"{old_wrong}/120 ({old_wrong/120:.1%})",
                },
                "wide_top3_hardfilter": {
                    "gold_in_contexts": f"{new_ctx_hit}/120 ({new_ctx_hit/120:.1%})",
                    "gold_in_retrieved": f"{new_ret_hit}/120 ({new_ret_hit/120:.1%})",
                    "wrong_company_in_contexts": f"{new_wrong}/120 ({new_wrong/120:.1%})",
                },
                "changed_context_count": len(changed_qids),
                "changed_qids": changed_qids,
                "out_path": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
