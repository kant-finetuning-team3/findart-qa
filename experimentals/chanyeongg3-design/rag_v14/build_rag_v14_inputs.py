"""기존 최고 성능 RAG(싱글턴 M1_hybrid_struct_topk + 멀티턴 MT3)를 공식 inputs.jsonl 규격으로 생성한다."""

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
for _p in (str(ROOT), str(EXP_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.chunkers import StructureAwareChunker  # noqa: E402
from rag.config import (  # noqa: E402
    ARTIFACTS_DIR as OLD_ARTIFACTS_DIR,
    DEFAULT_DENSE_MODEL,
    DEFAULT_RERANK_MODEL,
    PREPARED_DIR,
    PipelineOutput,
)
from rag.corpus_loader import load_rag_corpus, load_train_dev_rows  # noqa: E402
from rag.metrics import evaluate_stage1_run  # noqa: E402
from rag.pipelines import (  # noqa: E402
    ChunkStore,
    _hybrid_candidates_for_queries,
    _rerank_items,
    _should_trigger_rule_clarification,
    _top_chunks_summary,
    assemble_contexts,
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
from rag.run_multiturn_stage1 import rewrite_followup_question  # noqa: E402
from src.rag import _MULTIDOC_USER_GUIDE  # noqa: E402


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_system_prompt() -> str:
    sample_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/inputs_clean/rag_dev120_clean_ids.top3_multidoc.inputs.jsonl"
    with sample_path.open("r", encoding="utf-8") as f:
        row = json.loads(f.readline())
    return str(row["messages"][0]["content"])


def _format_official_row(
    *,
    out: PipelineOutput,
    qa_row: dict[str, Any],
    docs: dict[str, Any],
    system_prompt: str,
    split_name: str,
    preset_name: str,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """PipelineOutput을 run_v14_rag_eval.py 및 evaluate.py prepare --mode rag 호환 JSONL 행으로 변환한다."""
    contexts: list[dict[str, Any]] = []
    for idx, c in enumerate(out.contexts):
        doc_id_str = str(c.document_id)
        doc = docs.get(doc_id_str)
        title = f"{doc.company} {doc.doc_type}" if doc is not None else "공시 문서"
        body = c.text.strip()
        if not body.startswith("[후보 문서"):
            formatted_text = f"[후보 문서 {idx + 1}] 문서 제목: {title}\n{body}"
        else:
            formatted_text = body
        contexts.append({"document_id": doc_id_str, "text": formatted_text})

    joined = "\n\n".join(ctx["text"] for ctx in contexts)
    ctx_sha = _text_hash(joined)
    prompt_question = (extra_meta or {}).get("rewritten_question", out.question)
    user_content = f"{_MULTIDOC_USER_GUIDE}\n\n{joined}\n\n질문: {prompt_question}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    expected_ids = [
        str(x) for x in qa_row.get("expected_document_ids", [qa_row["source_doc_id"]])
    ]
    ctx_doc_ids = {str(c["document_id"]) for c in contexts}
    ret_doc_ids = [str(rid) for rid in out.retrieved_document_ids]
    gold_in_contexts = any(eid in ctx_doc_ids for eid in expected_ids)
    gold_in_retrieved = any(eid in set(ret_doc_ids) for eid in expected_ids)

    row: dict[str, Any] = {
        "question_id": int(out.question_id),
        "split": split_name,
        "preset": preset_name,
        "question": out.question,
        "company": str(qa_row.get("company", "")),
        "doc_type": str(qa_row.get("doc_type", "")),
        "source_doc_id": int(qa_row["source_doc_id"]),
        "expected_document_ids": expected_ids,
        "messages": messages,
        "contexts": contexts,
        "context_sha256": ctx_sha,
        "retrieved_document_ids": ret_doc_ids,
        "filter_company": out.resolved_company_turn2 or None,
        "margin_gap": None,
        "stripped_header_artifact": False,
        "gold_in_contexts": gold_in_contexts,
        "gold_in_retrieved": gold_in_retrieved,
        "clarification_triggered": out.clarification_triggered,
        "clarification_question": out.clarification_question,
    }
    if extra_meta:
        row.update(extra_meta)
    return row


def main() -> None:
    """Dev 120 싱글턴(M1_hybrid_struct_topk) 및 멀티턴 75턴(MT3) inputs.jsonl을 생성한다."""
    t0 = time.perf_counter()
    system_prompt = _load_system_prompt()
    docs = load_rag_corpus(PREPARED_DIR, verify_hash=True)

    # 1) ID 및 메타 로드
    dev120_path = ROOT / "experimentals/chanyeongg3-design/rag_v14/artifacts/rag_dev120_clean_ids.json"
    dev120_ids = [int(x) for x in json.loads(dev120_path.read_text(encoding="utf-8"))]

    scenarios = json.loads((OLD_ARTIFACTS_DIR / "multiturn_scenarios.json").read_text(encoding="utf-8"))
    mt_meta_list = json.loads((OLD_ARTIFACTS_DIR / "multiturn_meta.json").read_text(encoding="utf-8"))
    mt_meta_by_qid = {int(m["question_id"]): m for m in mt_meta_list}
    mt_ids = [int(t["question_id"]) for sc in scenarios for t in sc["turns"]]

    v14_train_ids = {
        int(x)
        for x in json.loads((ROOT / "configs/sft-postthink/v14_train_ids.json").read_text(encoding="utf-8"))
    }
    mt_clean_ids = [qid for qid in mt_ids if qid not in v14_train_ids]
    (ROOT / "experimentals/chanyeongg3-design/rag_v14/artifacts/mt3_clean_ids.json").write_text(
        json.dumps(mt_clean_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    all_ids = sorted(set(dev120_ids) | set(mt_ids))
    qa_rows = load_train_dev_rows(all_ids, PREPARED_DIR)

    # 2) 구조 청커 + BM25 + 캐시된 Dense 인덱스 로드
    struct_chunker = StructureAwareChunker(
        max_chunk_chars=1200, atomic_table_max_chars=1800, parent_section_max_chars=2400
    )
    struct_chunks = struct_chunker.chunk_corpus(docs)
    struct_bm25 = BM25Index(struct_chunks, tokenizer=KiwiTokenizer(use_kiwi=True))
    struct_dense = DenseIndex(
        struct_chunks, cache_key=struct_chunker.key, model_name=DEFAULT_DENSE_MODEL
    )

    # 모든 질의 텍스트(싱글턴 + 멀티턴 재작성 질의) 사전 인코딩
    query_texts: set[str] = {qa_rows[qid]["question"] for qid in dev120_ids}
    mt_rewritten: dict[int, tuple[str, str | None]] = {}
    for sc in scenarios:
        active_comp: str | None = None
        active_period: str | None = None
        for idx, t in enumerate(sc["turns"]):
            qid = int(t["question_id"])
            raw_q = t["question"]
            if idx == 0:
                q_rew = raw_q
                ent = extract_subject_company(raw_q)
                active_comp = t["company"] if ent["has_exact_company"] else t["company"]
            else:
                q_rew = rewrite_followup_question(raw_q, active_comp, active_period)
            mt_rewritten[qid] = (q_rew, active_comp)
            query_texts.add(raw_q)
            query_texts.add(q_rew)

    q_list = sorted(query_texts)
    q_vecs = struct_dense.encode_queries(q_list)
    q_cache: dict[str, np.ndarray] = dict(zip(q_list, q_vecs))
    struct_dense.unload()

    struct_store = ChunkStore("struct", struct_chunks, struct_bm25, struct_dense)
    qvec_lookup = lambda q_str: q_cache.get(q_str)

    # 3) Reranker 1회 로드로 싱글턴 + 멀티턴 후보 모두 채점
    unique_pairs: set[tuple[str, str]] = set()
    dev_cands: dict[int, list[Any]] = {}
    for qid in dev120_ids:
        q = qa_rows[qid]["question"]
        cands = _hybrid_candidates_for_queries(
            struct_store, [q], top_k_per_retriever=20, top_n_rrf=20, query_vec_lookup=qvec_lookup
        )
        dev_cands[qid] = cands
        for it in cands:
            unique_pairs.add((q, it.chunk.search_text))

    mt_t1_cands: dict[int, list[Any]] = {}
    mt3_cands: dict[int, list[Any]] = {}
    for sc in scenarios:
        prev_q = ""
        for idx, t in enumerate(sc["turns"]):
            qid = int(t["question_id"])
            q_rew, active_comp = mt_rewritten[qid]
            if idx == 0:
                c1 = _hybrid_candidates_for_queries(
                    struct_store, [q_rew], top_k_per_retriever=20, top_n_rrf=20, query_vec_lookup=qvec_lookup
                )
                mt_t1_cands[qid] = c1
                for it in c1:
                    unique_pairs.add((q_rew, it.chunk.search_text))
            else:
                q_queries = [q_rew] + ([prev_q] if prev_q and prev_q != q_rew else [])
                c3 = _hybrid_candidates_for_queries(
                    struct_store,
                    q_queries,
                    top_k_per_retriever=20,
                    top_n_rrf=20,
                    company_filter=active_comp,
                    query_vec_lookup=qvec_lookup,
                )
                mt3_cands[qid] = c3
                for it in c3:
                    unique_pairs.add((q_rew, it.chunk.search_text))
            prev_q = q_rew

    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANK_MODEL)
    pair_list = list(unique_pairs)
    rerank_cache: dict[tuple[str, str], float] = dict(zip(pair_list, reranker.score_pairs(pair_list)))

    # 싱글턴 Dev 120: R_hybrid_struct_topk + M1 확인질문 2턴 후보 재정렬
    dev_hybrid_outs: list[PipelineOutput] = []
    extra_pairs: set[tuple[str, str]] = set()
    for qid in dev120_ids:
        q = qa_rows[qid]["question"]
        out_h = run_r3_contextual_parent_child(
            qid,
            q,
            struct_store,
            docs,
            run_id="R_hybrid_struct_topk",
            assembly_mode="naive_topk",
            max_chars=5200,
            top_k_chunks=4,
            query_vec_lookup=qvec_lookup,
            rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
        )
        dev_hybrid_outs.append(out_h)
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

    # 멀티턴 Turn 1 M1 확인질문 후보도 동일 처리
    mt_t1_outs: dict[int, PipelineOutput] = {}
    for sc in scenarios:
        t0_turn = sc["turns"][0]
        qid = int(t0_turn["question_id"])
        q_rew, _ = mt_rewritten[qid]
        out_t1 = run_r3_contextual_parent_child(
            qid,
            q_rew,
            struct_store,
            docs,
            run_id="MT3_hybrid_context_p0",
            assembly_mode="naive_topk",
            max_chars=5200,
            top_k_chunks=4,
            query_vec_lookup=qvec_lookup,
            rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
        )
        mt_t1_outs[qid] = out_t1
        trig, _, _, _ = _should_trigger_rule_clarification(q_rew, out_t1.top_chunks)
        if trig:
            true_comp = str(t0_turn["company"])
            cands_t2 = _hybrid_candidates_for_queries(
                struct_store,
                [q_rew],
                top_k_per_retriever=20,
                top_n_rrf=20,
                company_filter=true_comp,
                query_vec_lookup=qvec_lookup,
            )
            for it in cands_t2:
                pair = (q_rew, it.chunk.search_text)
                if pair not in rerank_cache:
                    extra_pairs.add(pair)

    if extra_pairs:
        ep_list = list(extra_pairs)
        for p, sc in zip(ep_list, reranker.score_pairs(ep_list)):
            rerank_cache[p] = sc
    reranker.unload()

    # 4) 최종 M1_hybrid_struct_topk (Dev 120) 생성 및 저장
    m1_dev120_outs = [
        run_m1_clarify_rule(
            out_h,
            str(qa_rows[out_h.question_id]["company"]),
            struct_store,
            docs,
            run_id="M1_hybrid_struct_topk",
            assembly_mode="naive_topk",
            max_chars=5200,
            top_k_chunks=4,
            query_vec_lookup=qvec_lookup,
            rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
        )
        for out_h in dev_hybrid_outs
    ]

    inputs_dir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/inputs_clean"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    m1_out_path = inputs_dir / "rag_dev120_clean_ids.m1_hybrid_struct_topk.inputs.jsonl"
    m1_rows = [
        _format_official_row(
            out=out,
            qa_row=qa_rows[out.question_id],
            docs=docs,
            system_prompt=system_prompt,
            split_name="dev",
            preset_name="m1_hybrid_struct_topk",
        )
        for out in m1_dev120_outs
    ]
    with m1_out_path.open("w", encoding="utf-8") as f:
        for r in m1_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5) 최종 MT3_hybrid_context_p0 (75턴) 생성 및 저장
    mt3_outs: list[PipelineOutput] = []
    mt3_extra: dict[int, dict[str, Any]] = {}
    for sc in scenarios:
        for idx, t in enumerate(sc["turns"]):
            qid = int(t["question_id"])
            q_rew, active_comp = mt_rewritten[qid]
            if idx == 0:
                out3 = run_m1_clarify_rule(
                    mt_t1_outs[qid],
                    str(t["company"]),
                    struct_store,
                    docs,
                    run_id="MT3_hybrid_context_p0",
                    assembly_mode="naive_topk",
                    max_chars=5200,
                    top_k_chunks=4,
                    query_vec_lookup=qvec_lookup,
                    rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
                )
            else:
                reranked3 = _rerank_items(
                    q_rew,
                    mt3_cands[qid],
                    rerank_fn=lambda pairs: [rerank_cache[p] for p in pairs],
                    apply_soft_boost=False,
                )
                ctx3, hash3, doc_ids3 = assemble_contexts(
                    reranked3, docs, mode="naive_topk", max_chars=5200, top_k_chunks=4
                )
                out3 = PipelineOutput(
                    run_id="MT3_hybrid_context_p0",
                    question_id=qid,
                    question=t["question"],
                    contexts=ctx3,
                    context_sha256=hash3,
                    retrieved_document_ids=doc_ids3,
                    top_chunks=_top_chunks_summary(reranked3),
                    rewritten_queries=[q_rew],
                    resolved_company_turn2=active_comp or "",
                )
            mt3_outs.append(out3)
            mt3_extra[qid] = {
                "scenario_id": sc["scenario_id"],
                "turn": t["turn"],
                "raw_question": t["question"],
                "rewritten_question": q_rew,
                "in_v14_train": qid in v14_train_ids,
            }

    mt3_out_path = inputs_dir / "mt3_hybrid_context_p0.inputs.jsonl"
    mt3_rows = [
        _format_official_row(
            out=out,
            qa_row=qa_rows[out.question_id],
            docs=docs,
            system_prompt=system_prompt,
            split_name="dev",
            preset_name="mt3_hybrid_context_p0",
            extra_meta=mt3_extra[out.question_id],
        )
        for out in mt3_outs
    ]
    with mt3_out_path.open("w", encoding="utf-8") as f:
        for r in mt3_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 6) Stage 1 요약 출력
    m1_in_ctx = sum(1 for r in m1_rows if r["gold_in_contexts"])
    m1_in_ret = sum(1 for r in m1_rows if r["gold_in_retrieved"])
    mt3_in_ctx = sum(1 for r in mt3_rows if r["gold_in_contexts"])
    mt3_in_ret = sum(1 for r in mt3_rows if r["gold_in_retrieved"])
    mt3_clean_rows = [r for r in mt3_rows if not r["in_v14_train"]]
    mt3_clean_ctx = sum(1 for r in mt3_clean_rows if r["gold_in_contexts"])

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "M1_hybrid_struct_topk_dev120": {
            "total": len(m1_rows),
            "gold_in_contexts": f"{m1_in_ctx}/{len(m1_rows)} ({m1_in_ctx/len(m1_rows):.1%})",
            "gold_in_retrieved": f"{m1_in_ret}/{len(m1_rows)} ({m1_in_ret/len(m1_rows):.1%})",
            "clarification_triggered": sum(1 for r in m1_rows if r["clarification_triggered"]),
            "avg_context_chars": round(sum(sum(len(c["text"]) for c in r["contexts"]) for r in m1_rows) / len(m1_rows), 1),
            "path": str(m1_out_path),
        },
        "MT3_hybrid_context_p0_75turns": {
            "total": len(mt3_rows),
            "gold_in_contexts": f"{mt3_in_ctx}/{len(mt3_rows)} ({mt3_in_ctx/len(mt3_rows):.1%})",
            "gold_in_retrieved": f"{mt3_in_ret}/{len(mt3_rows)} ({mt3_in_ret/len(mt3_rows):.1%})",
            "clean_non_v14_train_total": len(mt3_clean_rows),
            "clean_gold_in_contexts": f"{mt3_clean_ctx}/{len(mt3_clean_rows)} ({mt3_clean_ctx/len(mt3_clean_rows):.1%})",
            "avg_context_chars": round(sum(sum(len(c["text"]) for c in r["contexts"]) for r in mt3_rows) / len(mt3_rows), 1),
            "path": str(mt3_out_path),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
