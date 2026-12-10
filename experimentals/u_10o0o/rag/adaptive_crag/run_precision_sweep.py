"""Phase 3: Precision-Span Tool-RAG(H5) vs H0/H1a/H3 3축(회수·노이즈·지연) 비교 스윕."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import statistics
from typing import Any

from dotenv import load_dotenv

from experimentals.u_10o0o.rag.adaptive_crag.assembler import (
    assemble_multidoc_payload,
)
from experimentals.u_10o0o.rag.adaptive_crag.graph import AdaptiveCRAGWorkflow
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.precision_graph import (
    PrecisionSpanWorkflow,
    PrecisionToolClient,
)
from experimentals.u_10o0o.rag.adaptive_crag.run_retrieval_sweep import (
    _eval_case,
    write_run_metadata,
)
from experimentals.u_10o0o.rag.adaptive_crag.semantic_indexer import (
    load_or_build_semantic_db,
)
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    StructureCatalog,
)
from src.evaluation.catalog import corpus, select_key
from src.evaluation.constants import CATALOG
from src.evaluation.io import load
from src.rag import BM25RetrieverAssembler
from src.rag.crag.luna_client import LunaClient

ROOT = Path(__file__).resolve().parents[4]


_NORM_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_NORM_WS_RE = re.compile(r"\s+")


def _norm_exact(text: str) -> str:
    """<br> 태그와 공백만 제거한 엄격 정규화 문자열을 반환한다(퍼지 매칭 없음)."""
    return _NORM_WS_RE.sub("", _NORM_BR_RE.sub(" ", text)).lower()


def _eval_same_company_exact_norm(
    item: dict[str, Any],
    docs: dict[str, dict[str, Any]],
    contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    """동일 회사 대체 공시에 정답 근거 줄이 100% 정규화 원문 그대로 포함된 실질 회수 여부를 판정한다."""
    gold_did = item["document_id"]
    gold_cos = {sr["company"] for sr in docs[gold_did]["source_references"]}
    raw_lines = docs[gold_did]["text"].splitlines()
    ev_lines = [
        raw_lines[ln - 1].strip() for ln in item["evidence_lines"] if raw_lines[ln - 1].strip()
    ]

    # 엄격 동일 document_id 기준 포함 여부
    gctx = next((c["text"] for c in contexts if c["document_id"] == gold_did), None)
    strict_in = gctx is not None
    strict_all = strict_in and all(ln in gctx for ln in ev_lines)
    if strict_all:
        return {"eff_in_contexts": True, "eff_all_lines": True, "alt_source_hit": False}

    # 동일 회사의 다른 공시 컨텍스트에 정답 근거 줄이 100% 원문 정규화 일치로 들어있는지 검증한다.
    same_co_texts = [
        c["text"]
        for c in contexts
        if ({sr["company"] for sr in docs[c["document_id"]]["source_references"]} & gold_cos)
    ]
    if not same_co_texts:
        return {"eff_in_contexts": strict_in, "eff_all_lines": False, "alt_source_hit": False}

    joined_norm = _norm_exact("\n".join(same_co_texts))
    alt_ok = bool(ev_lines) and all(_norm_exact(ln) in joined_norm for ln in ev_lines)
    return {
        "eff_in_contexts": strict_in or alt_ok,
        "eff_all_lines": alt_ok,
        "alt_source_hit": alt_ok,
    }


def _compute_noise_and_signal(
    item: dict[str, Any],
    docs: dict[str, dict[str, Any]],
    contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    """단일 문항의 비정답 문서 문자량, 정답 근거 순수 문자량, 문서 개수를 계산한다."""
    gold_did = item["document_id"]
    gold_lines = item["evidence_lines"]
    raw_lines = docs[gold_did]["text"].splitlines()
    gold_pure_chars = sum(len(raw_lines[ln - 1]) + 1 for ln in gold_lines)

    total_chars = sum(len(c["text"]) for c in contexts)
    gold_doc_chars = sum(len(c["text"]) for c in contexts if c["document_id"] == gold_did)
    noise_doc_chars = total_chars - gold_doc_chars
    return {
        "doc_count": len(contexts),
        "total_chars": total_chars,
        "gold_doc_chars": gold_doc_chars,
        "noise_doc_chars": noise_doc_chars,
        "gold_pure_chars": gold_pure_chars,
    }


def _aggregate_3axis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """회수율·정밀도/노이즈·지연/비용 3축 지표를 통합 집계한다."""
    n = len(rows)
    req_lines = sum(r["required_lines"] for r in rows)
    del_lines = sum(r["delivered_lines"] for r in rows)
    tot_chars = sum(r["total_chars"] for r in rows)
    noise_chars = sum(r["noise_doc_chars"] for r in rows)
    pure_chars = sum(r["gold_pure_chars"] for r in rows if r["in_contexts"])

    lats = sorted(r["effective_latency_ms"] for r in rows)
    steps = [r.get("steps", 0) for r in rows]
    tools_cnt: Counter[str] = Counter()
    gen_cnt: Counter[str] = Counter()
    conf_cnt: Counter[str] = Counter()
    for r in rows:
        for t in r.get("tools_used") or ():
            tools_cnt[t] += 1
        gen_cnt[r.get("generation_mode", "b512g")] += 1
        if r.get("confidence"):
            conf_cnt[r["confidence"]] += 1

    return {
        "questions": n,
        "hit_at_5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows),
        "in_contexts": sum(r["in_contexts"] for r in rows),
        "all_lines": sum(r["all_lines"] for r in rows),
        "eff_in_contexts": sum(r.get("eff_in_contexts", r["in_contexts"]) for r in rows),
        "eff_all_lines": sum(r.get("eff_all_lines", r["all_lines"]) for r in rows),
        "alt_source_hits": sum(bool(r.get("alt_source_hit")) for r in rows),
        "line_recall": round(del_lines / req_lines, 4) if req_lines else 0.0,
        "mean_context_chars": round(statistics.mean(r["total_chars"] for r in rows), 1),
        "median_context_chars": round(statistics.median(r["total_chars"] for r in rows), 1),
        "noise_doc_ratio": round(noise_chars / tot_chars, 4) if tot_chars else 0.0,
        "signal_ratio": round(pure_chars / tot_chars, 4) if tot_chars else 0.0,
        "single_doc_rate": round(sum(r["doc_count"] == 1 for r in rows) / n, 4) if n else 0.0,
        "doc_count_dist": dict(sorted(Counter(r["doc_count"] for r in rows).items())),
        "fast_path_1step_rate": round(sum(s == 1 for s in steps) / n, 4) if n else 0.0,
        "mean_steps": round(statistics.mean(steps), 2) if n else 0.0,
        "tools_used": dict(tools_cnt),
        "latency_p50_ms": round(lats[n // 2], 1) if n else 0.0,
        "latency_p95_ms": round(lats[min(n - 1, int(n * 0.95))], 1) if n else 0.0,
        "total_luna_calls": sum(r.get("luna_calls", 0) for r in rows),
        "total_input_tokens": sum(r.get("input_tokens", 0) for r in rows),
        "total_output_tokens": sum(r.get("output_tokens", 0) for r in rows),
        "total_reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in rows),
        "generation_modes": dict(gen_cnt),
        "confidence_dist": dict(conf_cnt),
        "fallbacks": sum(bool(r.get("fallback_triggered")) for r in rows),
        "stages": dict(Counter(r["stage"] for r in rows)),
    }


def _eval_arm(
    arm_name: str,
    items: list[dict[str, Any]],
    qa: dict[int, dict[str, Any]],
    docs: dict[str, dict[str, Any]],
    runner: Any,
    *,
    workers: int = 1,
) -> dict[str, Any]:
    """단일 arm을 실행하고 3축 요약 지표를 출력·반환한다."""

    def _one(item: dict[str, Any]) -> dict[str, Any]:
        qid = item["question_id"]
        q = qa[qid]["question"]
        out = runner(q)
        ret_ids = out["retrieved_document_ids"]
        ctxs = out["contexts"]
        lat_ms = out["effective_latency_ms"]
        base = _eval_case(item, docs, ret_ids, ctxs, lat_ms)
        ns = _compute_noise_and_signal(item, docs, ctxs)
        alt = _eval_same_company_exact_norm(item, docs, ctxs)
        return {
            **base,
            **ns,
            **alt,
            "effective_latency_ms": lat_ms,
            "steps": out.get("steps", 0),
            "tools_used": out.get("tools_used", []),
            "luna_calls": out.get("luna_calls", 0),
            "input_tokens": out.get("input_tokens", 0),
            "output_tokens": out.get("output_tokens", 0),
            "reasoning_tokens": out.get("reasoning_tokens", 0),
            "generation_mode": out.get("generation_mode", "b512g"),
            "confidence": out.get("confidence"),
            "fallback_triggered": out.get("fallback_triggered", False),
        }

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_one, items))
    else:
        rows = [_one(it) for it in items]

    summary = _aggregate_3axis(rows)
    print(
        f"[{arm_name}] Hit@5={summary['hit_at_5']} | InCtx={summary['in_contexts']}/{summary['questions']} | "
        f"StrictAll={summary['all_lines']} | EffAll={summary['eff_all_lines']} (+{summary['alt_source_hits']}alt) | "
        f"LineRec={summary['line_recall']} | "
        f"Chars={summary['mean_context_chars']} | Noise={summary['noise_doc_ratio'] * 100:.1f}% | "
        f"Signal={summary['signal_ratio'] * 100:.1f}% | 1Doc={summary['single_doc_rate'] * 100:.1f}% | "
        f"1Step={summary['fast_path_1step_rate'] * 100:.1f}% (avg {summary['mean_steps']}) | "
        f"P50={summary['latency_p50_ms']}ms P95={summary['latency_p95_ms']}ms | "
        f"Tok={summary['total_input_tokens']}in/{summary['total_output_tokens']}out",
        flush=True,
    )
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Precision-Span 3축 비교 스윕")
    parser.add_argument(
        "--config",
        default="experimentals/u_10o0o/rag/adaptive_crag/configs/experiments.json",
    )
    parser.add_argument("--env-file", default="", help="OPENAI_API_KEY가 담긴 .env 경로")
    parser.add_argument("--dataset", default="axis_a", choices=["axis_a"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--use-sem-chunks", action="store_true", help="H1-Sem 시맨틱 헤더 청크 색인 비교 포함"
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[
            "H0_top3",
            "H1a_no_luna",
            "H3_HighRecall",
            "H5_Precision_none",
            "H5_Precision_low",
            "H5_Precision_tiered",
        ],
    )
    parser.add_argument(
        "--out",
        default="data/experiments/u_10o0o/rag_adaptive_crag/step5_precision_sweep/axis_a_120.json",
    )
    args = parser.parse_args()

    if args.env_file:
        load_dotenv(args.env_file, override=False)

    cfg = load(ROOT / args.config)
    prepared = ROOT / cfg["prepared_dir"]
    qa, docs = corpus(prepared, "dev")
    doc_list = [docs[did] for did in sorted(docs)]
    out_root = ROOT / cfg["output_root"]

    ids_path = ROOT / cfg["dev_ids_path"]
    ids = load(ids_path)
    if args.limit > 0:
        ids = ids[: args.limit]
    items = select_key(load(CATALOG), prepared, "dev", ids)["items"]

    catalog = StructureCatalog(doc_list, db_path=out_root / "catalog_v2.sqlite3")
    sem_db = load_or_build_semantic_db(catalog, cfg, workers=16, use_llm=True)
    h0 = BM25RetrieverAssembler(docs)
    ret_h1a = HybridContextualRetriever(catalog, cfg, chunk_strategy="blocks", use_dense=True)
    ret_sem = (
        HybridContextualRetriever(
            catalog, cfg, chunk_strategy="blocks", use_dense=True, sem_db=sem_db
        )
        if args.use_sem_chunks
        else ret_h1a
    )

    luna_h3 = LunaClient(
        model=cfg["luna"]["model"],
        cache_dir=out_root / "luna_cache",
        max_output_tokens=int(cfg["luna"]["max_output_tokens"]),
    )
    wf_h3 = AdaptiveCRAGWorkflow(catalog, ret_h1a, cfg, luna=luna_h3)

    tool_client = PrecisionToolClient(
        model=cfg["luna"]["model"],
        cache_dir=out_root / "precision_cache",
        max_output_tokens=1400,
    )
    wf_h5 = PrecisionSpanWorkflow(sem_db, ret_sem, cfg, tool_client=tool_client)

    def _run_h0(q: str) -> dict[str, Any]:
        import time

        t0 = time.perf_counter()
        out = h0.assemble_top3_multidoc(q)
        return {
            "retrieved_document_ids": out["retrieved_document_ids"],
            "contexts": out["contexts"],
            "effective_latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _run_h1(q: str, retriever: HybridContextualRetriever) -> dict[str, Any]:
        import time

        t0 = time.perf_counter()
        sr = retriever.search(q)
        payload = assemble_multidoc_payload(
            sr["candidates"],
            catalog,
            q,
            top_n=3,
            total_budget=10800,
            max_doc_chars=5200,
            idf_map=retriever.idf_map,
            retrieved_document_ids=sr["retrieved_document_ids"],
        )
        return {
            "retrieved_document_ids": sr["retrieved_document_ids"],
            "contexts": payload["contexts"],
            "effective_latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _run_h3(q: str) -> dict[str, Any]:
        out = wf_h3.run_turn(
            q,
            mode="batch_eval",
            run_options={
                "use_luna": True,
                "luna_strategy": "prune",
                "effort": "none",
                "adaptive_skip": True,
                "allow_section_trim": False,
                "enable_crag": True,
                "top_n": 3,
            },
        )
        t = out["telemetry"]
        return {
            "retrieved_document_ids": out["final_payload"]["retrieved_document_ids"],
            "contexts": out["final_payload"]["contexts"],
            "effective_latency_ms": t.get("luna_latency_ms", 0.0) + 55.0,
            "steps": t.get("luna_calls", 0),
            "luna_calls": t.get("luna_calls", 0),
            "input_tokens": t.get("input_tokens", 0),
            "output_tokens": t.get("output_tokens", 0),
            "reasoning_tokens": t.get("reasoning_tokens", 0),
            "generation_mode": out.get("generation_mode", "b512g"),
        }

    def _run_h5(q: str, effort: str, span_policy: str = "balanced") -> dict[str, Any]:
        out = wf_h5.run_question(
            q,
            mode="batch_eval",
            run_options={
                "effort": effort,
                "max_steps": 3,
                "preview_chars": 1200,
                "span_policy": span_policy,
            },
        )
        t = out["telemetry"]
        return {
            "retrieved_document_ids": out["final_payload"]["retrieved_document_ids"],
            "contexts": out["final_payload"]["contexts"],
            "effective_latency_ms": t.get("uncached_luna_latency_ms", 0.0) + 55.0,
            "steps": t.get("steps", 0),
            "tools_used": t.get("tools_used", []),
            "luna_calls": t.get("luna_calls", 0),
            "input_tokens": t.get("input_tokens", 0),
            "output_tokens": t.get("output_tokens", 0),
            "reasoning_tokens": t.get("reasoning_tokens", 0),
            "generation_mode": out.get("generation_mode", "b512g"),
            "confidence": t.get("confidence"),
            "fallback_triggered": out.get("fallback_triggered", False),
        }

    runners: dict[str, tuple[Any, int]] = {
        "H0_top3": (_run_h0, 1),
        "H1a_no_luna": (lambda q: _run_h1(q, ret_h1a), 1),
        "H1_sem_no_luna": (lambda q: _run_h1(q, ret_sem), 1),
        "H3_HighRecall": (_run_h3, args.workers),
        "H5_Precision_none": (lambda q: _run_h5(q, "none", "ultra_tight"), args.workers),
        "H5_Precision_low": (lambda q: _run_h5(q, "low", "ultra_tight"), args.workers),
        "H5_Precision_tiered": (lambda q: _run_h5(q, "tiered", "ultra_tight"), args.workers),
        "H5_Balanced_none": (lambda q: _run_h5(q, "none", "balanced"), args.workers),
        "H5_Balanced_low": (lambda q: _run_h5(q, "low", "balanced"), args.workers),
        "H5_Balanced_tiered": (lambda q: _run_h5(q, "tiered", "balanced"), args.workers),
    }

    results: dict[str, Any] = {"dataset": args.dataset, "questions": len(items), "arms": {}}
    for arm in args.arms:
        fn, w = runners[arm]
        results["arms"][arm] = _eval_arm(arm, items, qa, docs, fn, workers=w)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_run_metadata(
        out_path.parent,
        run_id=out_path.parent.name,
        split="dev",
        ids=ids,
        config={
            "config_path": args.config,
            "dataset": args.dataset,
            "use_sem_chunks": args.use_sem_chunks,
            "arms": args.arms,
        },
        extra={"script": "run_precision_sweep.py", "output_file": out_path.name},
    )
    print(f"저장 완료: {out_path}", flush=True)


if __name__ == "__main__":
    main()
