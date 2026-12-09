"""test-200(200문항) 위에 M1_hybrid_wide_top3 고정 입력을 생성한다. 문항 본문은 출력하지 않고 개수·해시만 기록한다."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP_PARENT = ROOT / "experimentals" / "chanyeongg3-design"
RAG_V14_DIR = EXP_PARENT / "rag_v14"
for _p in (str(ROOT), str(EXP_PARENT), str(RAG_V14_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.chunkers import StructureAwareChunker  # noqa: E402
from rag.config import (  # noqa: E402
    DEFAULT_DENSE_MODEL,
    DEFAULT_RERANK_MODEL,
    PREPARED_DIR,
    PipelineOutput,
)
from rag.corpus_loader import load_rag_corpus  # noqa: E402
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
from src.rag import (  # noqa: E402
    DEFAULT_TOP3_MAX_CHARS,
    DEFAULT_TOP3_SHARES,
    _MULTIDOC_USER_GUIDE,
    _allocate_char_budgets,
    focus_table_preserving_excerpt,
)

from build_m1_wide_top3 import _compute_idf_map, _text_hash  # noqa: E402
from build_rag_v14_inputs import _format_official_row, _load_system_prompt  # noqa: E402

OUT_DIR = ROOT / "data/experiments/chanyeongg3-design/rag_v14/inputs_test200"


def _load_test200_rows() -> dict[int, dict[str, Any]]:
    """공통 test-200 문항 200개를 읽는다. v14 학습 ID와의 겹침이 있으면 즉시 중단한다."""
    ids = [int(x) for x in json.loads((ROOT / "configs/evaluation/v1/sets/test-200.json").read_text(encoding="utf-8"))]
    train_ids = {
        int(x)
        for x in json.loads((ROOT / "configs/sft-postthink/v14_train_ids.json").read_text(encoding="utf-8"))
    }
    sft_test_ids = {
        int(x)
        for x in json.loads((ROOT / "configs/evaluation/v1/sets/sft-test-200.json").read_text(encoding="utf-8"))
    }
    assert len(ids) == 200 and len(set(ids)) == 200, "test-200 문항 수 불일치"
    assert not (set(ids) & train_ids), "v14 학습 ID와 test-200이 겹칩니다"
    assert not (set(ids) & sft_test_ids), "sft-test-200과 test-200이 겹칩니다"

    rows: dict[int, dict[str, Any]] = {}
    with (PREPARED_DIR / "qa_test_200.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[int(row["question_id"])] = row
    assert set(rows) == set(ids), "qa_test_200.jsonl과 test-200.json의 ID 집합이 다릅니다"
    return {qid: rows[qid] for qid in sorted(ids)}


def main() -> None:
    """M1_hybrid_struct_topk 입력을 만든 뒤 wide_top3로 재조립해 저장하고 manifest를 남긴다."""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    system_prompt = _load_system_prompt()
    docs = load_rag_corpus(PREPARED_DIR, verify_hash=True)
    qa_rows = _load_test200_rows()
    qids = list(qa_rows)

    # 구조 청커 + BM25 + 캐시된 Dense 인덱스 (Dev 120과 동일 설정)
    chunker = StructureAwareChunker(
        max_chunk_chars=1200, atomic_table_max_chars=1800, parent_section_max_chars=2400
    )
    chunks = chunker.chunk_corpus(docs)
    bm25 = BM25Index(chunks, tokenizer=KiwiTokenizer(use_kiwi=True))
    dense = DenseIndex(chunks, cache_key=chunker.key, model_name=DEFAULT_DENSE_MODEL)

    q_list = sorted({qa_rows[q]["question"] for q in qids})
    q_vecs = dense.encode_queries(q_list)
    q_cache: dict[str, np.ndarray] = dict(zip(q_list, q_vecs))
    dense.unload()
    store = ChunkStore("struct", chunks, bm25, dense)
    qvec_lookup = lambda q_str: q_cache.get(q_str)

    # 1차 후보 수집 + Reranker 채점
    unique_pairs: set[tuple[str, str]] = set()
    for qid in qids:
        q = qa_rows[qid]["question"]
        cands = _hybrid_candidates_for_queries(
            store, [q], top_k_per_retriever=20, top_n_rrf=20, query_vec_lookup=qvec_lookup
        )
        unique_pairs.update((q, it.chunk.search_text) for it in cands)

    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANK_MODEL)
    pair_list = list(unique_pairs)
    rerank_cache: dict[tuple[str, str], float] = dict(zip(pair_list, reranker.score_pairs(pair_list)))
    rerank_fn = lambda pairs: [rerank_cache[p] for p in pairs]

    hybrid_outs: list[PipelineOutput] = []
    extra_pairs: set[tuple[str, str]] = set()
    for qid in qids:
        q = qa_rows[qid]["question"]
        out_h = run_r3_contextual_parent_child(
            qid, q, store, docs,
            run_id="R_hybrid_struct_topk", assembly_mode="naive_topk",
            max_chars=5200, top_k_chunks=4,
            query_vec_lookup=qvec_lookup, rerank_fn=rerank_fn,
        )
        hybrid_outs.append(out_h)
        trig, _, _, _ = _should_trigger_rule_clarification(q, out_h.top_chunks)
        if trig:
            # 2턴 시뮬레이션: Dev 120과 같은 프로토콜로 정답 기업 필터 후보를 미리 채점한다.
            cands_t2 = _hybrid_candidates_for_queries(
                store, [q], top_k_per_retriever=20, top_n_rrf=20,
                company_filter=str(qa_rows[qid]["company"]), query_vec_lookup=qvec_lookup,
            )
            extra_pairs.update(
                (q, it.chunk.search_text) for it in cands_t2 if (q, it.chunk.search_text) not in rerank_cache
            )
    if extra_pairs:
        ep_list = list(extra_pairs)
        rerank_cache.update(zip(ep_list, reranker.score_pairs(ep_list)))
    reranker.unload()

    m1_outs = [
        run_m1_clarify_rule(
            out_h, str(qa_rows[out_h.question_id]["company"]), store, docs,
            run_id="M1_hybrid_struct_topk", assembly_mode="naive_topk",
            max_chars=5200, top_k_chunks=4,
            query_vec_lookup=qvec_lookup, rerank_fn=rerank_fn,
        )
        for out_h in hybrid_outs
    ]
    m1_rows = [
        _format_official_row(
            out=out, qa_row=qa_rows[out.question_id], docs=docs,
            system_prompt=system_prompt, split_name="test", preset_name="m1_hybrid_struct_topk",
        )
        for out in m1_outs
    ]

    # wide_top3 재조립 (build_m1_wide_top3.py와 동일 로직)
    idf_map = _compute_idf_map(docs)
    wide_rows: list[dict[str, Any]] = []
    for r in m1_rows:
        selected = [str(d) for d in r["retrieved_document_ids"][:3] if str(d) in docs]
        budgets = _allocate_char_budgets(
            [len(docs[d].text) for d in selected], DEFAULT_TOP3_MAX_CHARS, DEFAULT_TOP3_SHARES
        )
        contexts: list[dict[str, Any]] = []
        for rank_idx, (did, budget) in enumerate(zip(selected, budgets)):
            doc = docs[did]
            excerpt = focus_table_preserving_excerpt(doc.text, r["question"], max_chars=budget, idf_map=idf_map)
            contexts.append(
                {"document_id": did, "text": f"[후보 문서 {rank_idx + 1}] 문서 제목: {doc.company} {doc.doc_type}\n{excerpt}"}
            )
        joined = "\n\n".join(c["text"] for c in contexts)
        new_row = dict(r)
        new_row["preset"] = "m1_hybrid_wide_top3"
        new_row["contexts"] = contexts
        new_row["context_sha256"] = _text_hash(joined)
        new_row["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{_MULTIDOC_USER_GUIDE}\n\n{joined}\n\n질문: {r['question']}"},
        ]
        ctx_ids = {str(c["document_id"]) for c in contexts}
        new_row["gold_in_contexts"] = any(str(e) in ctx_ids for e in r["expected_document_ids"])
        wide_rows.append(new_row)

    paths = {
        "m1_hybrid_struct_topk": (OUT_DIR / "test200.m1_hybrid_struct_topk.inputs.jsonl", m1_rows),
        "m1_hybrid_wide_top3": (OUT_DIR / "test200.m1_hybrid_wide_top3.inputs.jsonl", wide_rows),
    }
    manifest: dict[str, Any] = {
        "split": "test-200",
        "count": len(qids),
        "question_ids_sha256": _text_hash(json.dumps(qids)),
        "clarification_triggered": sum(1 for r in m1_rows if r["clarification_triggered"]),
        "note": "M1 2턴은 정답 기업을 가정한 시뮬레이션이므로 점수는 상한에 가깝다.",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "presets": {},
    }
    for name, (path, rows) in paths.items():
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["presets"][name] = {
            "path": str(path),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "gold_in_contexts": sum(1 for r in rows if r["gold_in_contexts"]),
            "gold_in_retrieved": sum(1 for r in rows if r["gold_in_retrieved"]),
            "avg_context_chars": round(sum(sum(len(c["text"]) for c in r["contexts"]) for r in rows) / len(rows), 1),
        }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
