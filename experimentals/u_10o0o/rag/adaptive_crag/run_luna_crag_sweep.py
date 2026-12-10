"""Step 2·3(H2 Luna Pruner/Selector + effort 스윕 + H3 Bounded CRAG 1-Hop) 평가 스크립트."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
from typing import Any

from dotenv import load_dotenv

from experimentals.u_10o0o.rag.adaptive_crag.graph import AdaptiveCRAGWorkflow
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.run_retrieval_sweep import (
    _eval_case,
    write_run_metadata,
)
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    StructureCatalog,
)
from src.evaluation.catalog import corpus, select_key
from src.evaluation.constants import CATALOG
from src.evaluation.io import load
from src.rag.crag.luna_client import LunaClient

ROOT = Path(__file__).resolve().parents[4]


def _eval_graph_arm(
    arm_name: str,
    wf: AdaptiveCRAGWorkflow,
    items: list[dict[str, Any]],
    qa: dict[int, dict[str, Any]],
    docs: dict[str, dict[str, Any]],
    run_options: dict[str, Any],
    workers: int = 8,
) -> dict[str, Any]:
    """단일 H2/H3 그래프 설정을 평가 문항 집합에 대해 병렬 실행하고 정확도·비용·지연을 집계한다."""
    gen_modes: Counter[str] = Counter()
    crag_actions: Counter[str] = Counter()

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        qid = item["question_id"]
        q = qa[qid]["question"]
        out = wf.run_turn(q, mode="batch_eval", run_options=run_options)
        payload = out["final_payload"]
        telem = out["telemetry"]
        retrieved_ids = payload.get("retrieved_document_ids", [])
        contexts = payload.get("contexts", [])

        row = _eval_case(item, docs, retrieved_ids, contexts, telem["total_latency_ms"])
        row["luna_calls"] = telem.get("luna_calls", 0)
        row["input_tokens"] = telem.get("input_tokens", 0)
        row["output_tokens"] = telem.get("output_tokens", 0)
        row["reasoning_tokens"] = telem.get("reasoning_tokens", 0)
        row["luna_latency_ms"] = telem.get("luna_latency_ms", 0.0)
        row["generation_mode"] = out.get("generation_mode", "b512g")
        row["crag_action"] = out.get("crag_action")
        return row

    if workers > 1 and run_options.get("use_luna", False):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_run_one, items))
    else:
        rows = [_run_one(it) for it in items]

    for row in rows:
        gen_modes[row["generation_mode"]] += 1
        if row["crag_action"]:
            crag_actions[row["crag_action"]] += 1

    n = len(rows)
    latencies = sorted(r["latency_ms"] for r in rows)
    req_sum = sum(r["required_lines"] for r in rows)
    del_sum = sum(r["delivered_lines"] for r in rows)
    summary = {
        "questions": n,
        "hit_at_1": sum(r["rank"] == 1 for r in rows),
        "hit_at_3": sum(r["rank"] is not None and r["rank"] <= 3 for r in rows),
        "hit_at_5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows),
        "mrr_at_5": round(sum(1.0 / r["rank"] for r in rows if r["rank"]) / n, 4),
        "in_contexts": sum(r["in_contexts"] for r in rows),
        "some_lines": sum(r["some_lines"] for r in rows),
        "all_lines": sum(r["all_lines"] for r in rows),
        "line_recall": round(del_sum / req_sum, 4) if req_sum else 0.0,
        "mean_context_chars": round(statistics.mean(r["context_chars"] for r in rows), 1),
        "latency_p50_ms": round(latencies[n // 2], 2) if n else 0.0,
        "latency_p95_ms": round(latencies[min(n - 1, int(n * 0.95))], 2) if n else 0.0,
        "mean_latency_ms": round(statistics.mean(latencies), 2) if n else 0.0,
        "total_luna_calls": sum(r["luna_calls"] for r in rows),
        "total_input_tokens": sum(r["input_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
        "generation_modes": dict(gen_modes),
        "crag_actions": dict(crag_actions),
        "stages": dict(Counter(r["stage"] for r in rows)),
    }
    print(
        f"[{arm_name}] Hit@5={summary['hit_at_5']} | InCtx={summary['in_contexts']}/{n} | "
        f"AllLines={summary['all_lines']} | LineRec={summary['line_recall']} | "
        f"Chars={summary['mean_context_chars']} | "
        f"Luna={summary['total_luna_calls']}회 ({summary['total_input_tokens']}in/{summary['total_output_tokens']}out/r={summary['total_reasoning_tokens']}) | "
        f"P50={summary['latency_p50_ms']}ms P95={summary['latency_p95_ms']}ms | "
        f"Gen={summary['generation_modes']} CRAG={summary['crag_actions']}",
        flush=True,
    )
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2/3 Luna Pruner·CRAG 1-Hop 스윕")
    parser.add_argument(
        "--config",
        default="experimentals/u_10o0o/rag/adaptive_crag/configs/experiments.json",
    )
    parser.add_argument("--env-file", default="", help="OPENAI_API_KEY가 담긴 .env 경로")
    parser.add_argument("--chunk-strategy", default="blocks", choices=["blocks", "atomic"])
    parser.add_argument("--dataset", default="axis_a", choices=["axis_a"])
    parser.add_argument(
        "--limit", type=int, default=0, help="상위 N문항만 파일럿 실행 (0이면 전체)"
    )
    parser.add_argument("--workers", type=int, default=8, help="병렬 API 호출 워커 수")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[
            "H1_no_luna",
            "H2_prune_none",
            "H2_prune_low",
            "H2_select_low",
            "H2_prune_medium",
            "H2_prune_tiered_skip",
            "H3_crag_prune_low",
            "H3_crag_tiered_skip",
        ],
    )
    parser.add_argument(
        "--out",
        default="data/experiments/u_10o0o/rag_adaptive_crag/step2_luna_sweep/results.json",
    )
    args = parser.parse_args()

    if args.env_file:
        load_dotenv(args.env_file, override=False)

    cfg = load(ROOT / args.config)
    prepared = ROOT / cfg["prepared_dir"]
    qa, docs = corpus(prepared, "dev")
    doc_list = [docs[did] for did in sorted(docs)]
    catalog_key = load(CATALOG)

    ids_path = ROOT / cfg["dev_ids_path"]
    ids = load(ids_path)
    if args.limit > 0:
        ids = ids[: args.limit]
    items = select_key(catalog_key, prepared, "dev", ids)["items"]

    out_root = ROOT / cfg["output_root"]
    catalog = StructureCatalog(doc_list, db_path=out_root / "catalog.sqlite3")
    retriever = HybridContextualRetriever(catalog, cfg, chunk_strategy=args.chunk_strategy)
    luna = LunaClient(
        model=cfg["luna"]["model"],
        cache_dir=out_root / "luna_cache",
        max_output_tokens=int(cfg["luna"]["max_output_tokens"]),
    )
    wf = AdaptiveCRAGWorkflow(catalog, retriever, cfg, luna=luna)

    arm_specs: dict[str, dict[str, Any]] = {
        "H1_no_luna": {"use_luna": False, "enable_crag": False, "top_n": 3},
        "H2_prune_none": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "none",
            "enable_crag": False,
            "top_n": 3,
        },
        "H2_prune_low": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "low",
            "enable_crag": False,
            "top_n": 3,
        },
        "H2_prune_low_p1000": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "low",
            "preview_chars": 1000,
            "enable_crag": False,
            "top_n": 3,
        },
        "H2_select_low": {
            "use_luna": True,
            "luna_strategy": "select",
            "effort": "low",
            "enable_crag": False,
            "top_n": 3,
        },
        "H2_prune_medium": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "medium",
            "enable_crag": False,
            "top_n": 3,
        },
        "H2_prune_tiered_skip": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "tiered",
            "adaptive_skip": True,
            "enable_crag": False,
            "top_n": 3,
        },
        "H3_crag_prune_none": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "none",
            "enable_crag": True,
            "top_n": 3,
        },
        "H2_doc_prune_none": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "none",
            "allow_section_trim": False,
            "enable_crag": False,
            "top_n": 3,
        },
        "H3_crag_doc_prune_none": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "none",
            "allow_section_trim": False,
            "enable_crag": True,
            "top_n": 3,
        },
        "H3_crag_doc_prune_none_skip": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "none",
            "allow_section_trim": False,
            "adaptive_skip": True,
            "enable_crag": True,
            "top_n": 3,
        },
        "H3_crag_doc_prune_low": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "low",
            "allow_section_trim": False,
            "enable_crag": True,
            "top_n": 3,
        },
        "H3_crag_prune_low": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "low",
            "enable_crag": True,
            "top_n": 3,
        },
        "H3_crag_prune_low_p1000": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "low",
            "preview_chars": 1000,
            "enable_crag": True,
            "top_n": 3,
        },
        "H3_crag_tiered_skip": {
            "use_luna": True,
            "luna_strategy": "prune",
            "effort": "tiered",
            "adaptive_skip": True,
            "enable_crag": True,
            "top_n": 3,
        },
    }

    results: dict[str, Any] = {
        "dataset": args.dataset,
        "chunk_strategy": args.chunk_strategy,
        "questions": len(items),
        "arms": {},
    }
    for arm_name in args.arms:
        if arm_name not in arm_specs:
            raise ValueError(f"알 수 없는 arm 이름입니다: {arm_name}")
        results["arms"][arm_name] = _eval_graph_arm(
            arm_name, wf, items, qa, docs, arm_specs[arm_name], workers=args.workers
        )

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
            "chunk_strategy": args.chunk_strategy,
            "arms": args.arms,
        },
        extra={"script": "run_luna_crag_sweep.py", "output_file": out_path.name},
    )
    print(f"저장 완료: {out_path}", flush=True)


if __name__ == "__main__":
    main()
