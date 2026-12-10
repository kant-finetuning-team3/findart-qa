"""Step 1(H0 vs H1a/H1b/H1c) 오프라인 검색·발췌·레이턴시 일괄 벤치마크 스크립트."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time
from typing import Any

from experimentals.u_10o0o.rag.adaptive_crag.assembler import (
    assemble_multidoc_payload,
)
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    StructureCatalog,
)
from src.evaluation import build_run_metadata
from src.evaluation.catalog import corpus, select_key
from src.evaluation.constants import CATALOG
from src.evaluation.io import load
from src.rag import BM25RetrieverAssembler

ROOT = Path(__file__).resolve().parents[4]


def write_run_metadata(
    out_dir: Path,
    *,
    run_id: str,
    split: str = "dev",
    ids: list[int] | None = None,
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """실험 결과 디렉터리에 공용 표준 실행 메타데이터(run.json)를 저장한다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = build_run_metadata(
        run_id=run_id,
        split=split,
        ids=ids,
        git_root=ROOT,
        config=config,
        extra=extra,
    )
    meta_path = out_dir / "run.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_path


def _eval_case(
    gold_item: dict[str, Any],
    docs: dict[str, dict[str, Any]],
    retrieved_ids: list[str],
    contexts: list[dict[str, Any]],
    latency_ms: float,
) -> dict[str, Any]:
    """단일 문항의 검색 순위, 문맥 포함 여부, 원문 정답 행 보존율을 정확히 채점한다."""
    parent = gold_item["document_id"]
    gold_lines = set(gold_item["evidence_lines"])
    rank = retrieved_ids.index(parent) + 1 if parent in retrieved_ids else None
    delivered = next((c for c in contexts if c["document_id"] == parent), None)

    hit_lines: set[int] = set()
    if delivered is not None:
        source_lines = docs[parent]["text"].splitlines()
        if "full_source_lines" in delivered:
            candidate_lines = set(delivered["full_source_lines"])
            for ln in candidate_lines:
                if not 1 <= ln <= len(source_lines):
                    raise ValueError(f"유효 범위를 벗어난 줄 번호입니다: {ln}")
                if source_lines[ln - 1].strip() not in delivered["text"]:
                    raise ValueError(f"발췌 본문에 없는 줄 번호를 보고했습니다: {ln}")
        else:
            candidate_lines = {
                i + 1
                for i, raw_line in enumerate(source_lines)
                if raw_line.strip() and raw_line.strip() in delivered["text"]
            }
        hit_lines = gold_lines & candidate_lines

    if rank is None:
        stage = "absent_from_top5"
    elif delivered is None:
        stage = "top5_outside_contexts"
    elif hit_lines != gold_lines:
        stage = "excerpt_missing_lines"
    else:
        stage = "all_lines_delivered"

    return {
        "question_id": gold_item["question_id"],
        "rank": rank,
        "in_contexts": delivered is not None,
        "required_lines": len(gold_lines),
        "delivered_lines": len(hit_lines),
        "all_lines": hit_lines == gold_lines,
        "some_lines": len(hit_lines) > 0,
        "context_chars": sum(len(c["text"]) for c in contexts),
        "latency_ms": latency_ms,
        "stage": stage,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """문항별 채점 결과를 요약 지표로 집계한다."""
    n = len(rows)
    latencies = sorted(r["latency_ms"] for r in rows)
    p50 = latencies[n // 2] if n else 0.0
    p95 = latencies[min(n - 1, int(n * 0.95))] if n else 0.0
    req_sum = sum(r["required_lines"] for r in rows)
    del_sum = sum(r["delivered_lines"] for r in rows)
    return {
        "questions": n,
        "hit_at_1": sum(r["rank"] == 1 for r in rows),
        "hit_at_3": sum(r["rank"] is not None and r["rank"] <= 3 for r in rows),
        "hit_at_5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows),
        "mrr_at_5": round(sum(1.0 / r["rank"] for r in rows if r["rank"]) / n, 4),
        "in_contexts": sum(r["in_contexts"] for r in rows),
        "some_lines": sum(r["some_lines"] for r in rows),
        "all_lines": sum(r["all_lines"] for r in rows),
        "delivered_lines": del_sum,
        "required_lines": req_sum,
        "line_recall": round(del_sum / req_sum, 4) if req_sum else 0.0,
        "mean_context_chars": round(statistics.mean(r["context_chars"] for r in rows), 1),
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "stages": dict(Counter(r["stage"] for r in rows)),
    }


def run_benchmark_arm(
    arm_name: str,
    items: list[dict[str, Any]],
    qa: dict[int, dict[str, Any]],
    docs: dict[str, dict[str, Any]],
    fn: Any,
) -> dict[str, Any]:
    """단일 실험 arm을 전체 평가 문항에 대해 실행하고 집계 지표를 반환한다."""
    rows: list[dict[str, Any]] = []
    for item in items:
        qid = item["question_id"]
        question = qa[qid]["question"]
        t0 = time.perf_counter()
        retrieved_ids, contexts = fn(question)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(_eval_case(item, docs, retrieved_ids, contexts, elapsed_ms))
    summary = _aggregate(rows)
    print(
        f"[{arm_name}] Hit@1={summary['hit_at_1']}/{summary['questions']} | "
        f"Hit@3={summary['hit_at_3']} | Hit@5={summary['hit_at_5']} | "
        f"MRR@5={summary['mrr_at_5']} | InCtx={summary['in_contexts']} | "
        f"AllLines={summary['all_lines']} | LineRec={summary['line_recall']} | "
        f"P50={summary['latency_p50_ms']}ms P95={summary['latency_p95_ms']}ms",
        flush=True,
    )
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 H0~H1 오프라인 검색·발췌 스윕")
    parser.add_argument(
        "--config",
        default="experimentals/u_10o0o/rag/adaptive_crag/configs/experiments.json",
    )
    parser.add_argument("--no-dense", action="store_true", help="GPU/Dense 없이 BM25만 빠르게 점검")
    parser.add_argument(
        "--out",
        default="data/experiments/u_10o0o/rag_adaptive_crag/step1_sweep/results.json",
    )
    args = parser.parse_args()

    cfg = load(ROOT / args.config)
    prepared = ROOT / cfg["prepared_dir"]
    qa, docs = corpus(prepared, "dev")
    doc_list = [docs[did] for did in sorted(docs)]
    catalog_key = load(CATALOG)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db_path = ROOT / cfg["output_root"] / "catalog.sqlite3"

    print("1) SQLite 구조 카탈로그 구축 중...", flush=True)
    t_cat = time.perf_counter()
    catalog = StructureCatalog(doc_list, db_path=db_path)
    print(f"   완료 ({time.perf_counter() - t_cat:.2f}s, 문서 {len(doc_list)}건)", flush=True)

    print("2) 공용 src/rag.py 기준선(H0) 색인 중...", flush=True)
    h0_assembler = BM25RetrieverAssembler(docs)

    print("3) H1a(문맥 블록) & H1b(절·표 원자 청크) 색인 중...", flush=True)
    use_dense = not args.no_dense
    h1a = HybridContextualRetriever(catalog, cfg, chunk_strategy="blocks", use_dense=use_dense)
    h1b = HybridContextualRetriever(catalog, cfg, chunk_strategy="atomic", use_dense=use_dense)
    print(
        f"   청크 수: H1a(blocks)={len(h1a.chunks)}, H1b(atomic)={len(h1b.chunks)}",
        flush=True,
    )

    dev_ids = load(ROOT / cfg["dev_ids_path"])
    datasets = {
        "axis_a_dev120": dev_ids,
    }

    all_results: dict[str, Any] = {
        "chunk_counts": {"h1a_blocks": len(h1a.chunks), "h1b_atomic": len(h1b.chunks)},
        "datasets": {},
    }

    for ds_name, ids in datasets.items():
        frozen = select_key(catalog_key, prepared, "dev", ids)
        items = frozen["items"]
        print(f"\n=== Dataset: {ds_name} (N={len(items)}) ===", flush=True)
        ds_res: dict[str, Any] = {}

        # H0 기준선 (top1_p0, top3_multidoc)
        ds_res["H0_top1_p0"] = run_benchmark_arm(
            "H0_top1_p0",
            items,
            qa,
            docs,
            lambda q: (
                (out := h0_assembler.assemble_top1_p0(q))["retrieved_document_ids"],
                out["contexts"],
            ),
        )["summary"]
        ds_res["H0_top3_multidoc"] = run_benchmark_arm(
            "H0_top3_multidoc",
            items,
            qa,
            docs,
            lambda q: (
                (out := h0_assembler.assemble_top3_multidoc(q))["retrieved_document_ids"],
                out["contexts"],
            ),
        )["summary"]

        # H1a / H1b × (bm25 / dense / rrf) × (top2 vs top3 조립)
        arms: list[tuple[str, HybridContextualRetriever, str, int, float, float]] = [
            ("H1a_blocks_bm25_top3", h1a, "bm25", 3, 1.0, 0.0),
            ("H1b_atomic_bm25_top3", h1b, "bm25", 3, 1.0, 0.0),
        ]
        if use_dense:
            arms.extend(
                [
                    ("H1a_blocks_dense_top3", h1a, "dense", 3, 0.0, 1.0),
                    ("H1b_atomic_dense_top3", h1b, "dense", 3, 0.0, 1.0),
                    ("H1a_blocks_rrf_50_50_top3", h1a, "rrf", 3, 0.5, 0.5),
                    ("H1b_atomic_rrf_50_50_top3", h1b, "rrf", 3, 0.5, 0.5),
                    ("H1c_blocks_rrf_40_60_top3", h1a, "rrf", 3, 0.4, 0.6),
                    ("H1c_atomic_rrf_40_60_top3", h1b, "rrf", 3, 0.4, 0.6),
                    ("H1c_blocks_rrf_60_40_top3", h1a, "rrf", 3, 0.6, 0.4),
                    ("H1c_atomic_rrf_60_40_top3", h1b, "rrf", 3, 0.6, 0.4),
                    # 레거시 top-2(총 3,200~10,800자) 비교용
                    ("H1a_blocks_rrf_top2", h1a, "rrf", 2, 0.5, 0.5),
                    ("H1b_atomic_rrf_top2", h1b, "rrf", 2, 0.5, 0.5),
                ]
            )

        for arm_name, retriever, mode, top_n, w_b, w_d in arms:

            def _run(
                q: str,
                _ret: HybridContextualRetriever = retriever,
                _mode: str = mode,
                _top_n: int = top_n,
                _wb: float = w_b,
                _wd: float = w_d,
            ) -> tuple[list[str], list[dict[str, Any]]]:
                sr = _ret.search(q, mode=_mode, bm25_weight=_wb, dense_weight=_wd)
                shares = (0.48, 0.30, 0.22) if _top_n == 3 else (0.55, 0.45)
                payload = assemble_multidoc_payload(
                    sr["candidates"],
                    catalog,
                    q,
                    top_n=_top_n,
                    total_budget=10800,
                    shares=shares,
                    max_doc_chars=5200,
                    idf_map=_ret.idf_map,
                    retrieved_document_ids=sr["retrieved_document_ids"],
                )
                return sr["retrieved_document_ids"], payload["contexts"]

            ds_res[arm_name] = run_benchmark_arm(arm_name, items, qa, docs, _run)["summary"]

        all_results["datasets"][ds_name] = ds_res

    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_run_metadata(
        out_path.parent,
        run_id=out_path.parent.name,
        split="dev",
        ids=dev_ids,
        config={"config_path": args.config, "use_dense": use_dense},
        extra={"script": "run_retrieval_sweep.py", "output_file": out_path.name},
    )
    print(f"\n저장 완료: {out_path}", flush=True)


if __name__ == "__main__":
    main()
