"""Step 4(H4 슬롯 우선 멀티턴 + 온디맨드 이전 대화 확장) 30턴 자동 평가 스크립트."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv

from experimentals.u_10o0o.rag.adaptive_crag.graph import AdaptiveCRAGWorkflow
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.run_retrieval_sweep import (
    write_run_metadata,
)
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    StructureCatalog,
)
from src.evaluation.catalog import corpus
from src.evaluation.io import load
from src.rag.crag.luna_client import LunaClient

ROOT = Path(__file__).resolve().parents[4]


def _check_turn(out: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """단일 대화 턴의 액션·회사·출처·사실·이력 확장 여부를 기대 명세와 대조한다."""
    plan = out.get("routing_plan") or {}
    payload = out.get("final_payload") or {}
    contexts = payload.get("contexts") or []
    status = out.get("status")
    actual_action = status if status != "ok" else plan.get("action", "search")

    checks: dict[str, bool] = {}
    exp_action = expected["action"]
    if exp_action == "history_expand":
        checks["action"] = actual_action in {"history_expand", "search"}
    else:
        checks["action"] = actual_action == exp_action

    if "company" in expected:
        checks["company"] = plan.get("company") == expected["company"]
    if "confirmed" in expected:
        checks["confirmed"] = bool(plan.get("user_confirmed")) == bool(expected["confirmed"])
    if "assumption" in expected:
        checks["assumption"] = plan.get("raw") == expected["assumption"] and not plan.get(
            "user_confirmed"
        )

    if exp_action in {"search", "history_expand"}:
        checks["has_contexts"] = bool(contexts)
    if exp_action in {"clarify", "clarify_metric", "zero_catalog", "confirm"}:
        checks["no_search_contexts"] = not contexts

    refs = [r for c in contexts for r in c.get("source_references", [])]
    if "source" in expected:
        checks["expected_source"] = any(r["source_doc_id"] == expected["source"] for r in refs)
    if "exclude_source" in expected:
        checks["excluded_source"] = all(
            r["source_doc_id"] != expected["exclude_source"] for r in refs
        )
    if "exclude_company" in expected:
        checks["excluded_company"] = all(r["company"] != expected["exclude_company"] for r in refs)

    joined_ctx = "\n".join(c.get("text", "") for c in contexts)
    if "facts" in expected:
        checks["facts"] = all(bool(re.search(pat, joined_ctx)) for pat in expected["facts"])

    if "required_history_turns" in expected:
        loaded_turns = {h["turn"] for h in out.get("extra_history_loaded", [])}
        checks["history_loaded"] = set(expected["required_history_turns"]).issubset(loaded_turns)

    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "actual_action": actual_action,
        "actual_company": plan.get("company"),
        "latency_ms": out["telemetry"]["total_latency_ms"],
        "luna_calls": out["telemetry"]["luna_calls"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="H4 멀티턴 30턴 자동 평가")
    parser.add_argument(
        "--config",
        default="experimentals/u_10o0o/rag/adaptive_crag/configs/experiments.json",
    )
    parser.add_argument("--env-file", default="", help="OPENAI_API_KEY가 담긴 .env 경로")
    parser.add_argument("--chunk-strategy", default="blocks", choices=["blocks", "atomic"])
    parser.add_argument(
        "--no-luna", action="store_true", help="Luna 없이 결정론적 라우터+검색만 점검"
    )
    parser.add_argument(
        "--out",
        default="data/experiments/u_10o0o/rag_adaptive_crag/step4_multiturn/results.json",
    )
    args = parser.parse_args()
    if args.env_file:
        load_dotenv(args.env_file, override=False)

    cfg = load(ROOT / args.config)
    prepared = ROOT / cfg["prepared_dir"]
    _, docs = corpus(prepared, "dev")
    doc_list = [docs[did] for did in sorted(docs)]
    out_root = ROOT / cfg["output_root"]

    catalog = StructureCatalog(doc_list, db_path=out_root / "catalog.sqlite3")
    retriever = HybridContextualRetriever(catalog, cfg, chunk_strategy=args.chunk_strategy)
    luna = (
        None
        if args.no_luna
        else LunaClient(
            model=cfg["luna"]["model"],
            cache_dir=out_root / "luna_cache",
            max_output_tokens=int(cfg["luna"]["max_output_tokens"]),
        )
    )
    wf = AdaptiveCRAGWorkflow(catalog, retriever, cfg, luna=luna)

    dialogues = load(ROOT / cfg["dialogues_path"])
    run_options = {
        "use_luna": not args.no_luna,
        "use_stage_a": not args.no_luna,
        "stage_a_effort": "none",
        "luna_strategy": "prune",
        "effort": "low",
        "enable_crag": not args.no_luna,
        "top_n": 3,
    }

    records: list[dict[str, Any]] = []
    passed_cnt = 0
    for row in dialogues:
        out = wf.run_turn(
            row["question"],
            thread_id=row["thread"],
            mode="service",
            run_options=run_options,
        )
        verdict = _check_turn(out, row["expected"])
        if verdict["passed"]:
            passed_cnt += 1
        records.append(
            {
                "thread": row["thread"],
                "turn": row["turn"],
                "question": row["question"],
                **verdict,
            }
        )
        mark = "PASS" if verdict["passed"] else "FAIL"
        print(
            f"[{mark}] {row['thread']}#{row['turn']} | {row['question'][:40]} | "
            f"{verdict['checks']}",
            flush=True,
        )

    print(f"\n멀티턴 통과율: {passed_cnt}/{len(records)}", flush=True)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {"passed": passed_cnt, "total": len(records), "turns": records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_run_metadata(
        out_path.parent,
        run_id=out_path.parent.name,
        split="dev",
        config={
            "config_path": args.config,
            "chunk_strategy": args.chunk_strategy,
            "use_luna": not args.no_luna,
            "dialogues_path": cfg["dialogues_path"],
        },
        extra={
            "script": "run_multiturn_eval.py",
            "output_file": out_path.name,
            "passed": passed_cnt,
            "total": len(records),
        },
    )


if __name__ == "__main__":
    main()
