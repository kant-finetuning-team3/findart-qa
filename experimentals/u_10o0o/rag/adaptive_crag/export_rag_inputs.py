"""우승 RAG 파이프라인의 고정 입력 JSONL(14B 추론·공식 평가용) 내보내기 스크립트."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experimentals.u_10o0o.rag.adaptive_crag.graph import AdaptiveCRAGWorkflow  # noqa: E402
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (  # noqa: E402
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.luna_client import LunaClient  # noqa: E402
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (  # noqa: E402
    StructureCatalog,
)
from src.evaluation.catalog import checked_ids, corpus  # noqa: E402
from src.evaluation.io import load  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="14B 추론 및 공식 평가용 고정 RAG 입력 JSONL 생성")
    parser.add_argument(
        "--config",
        default="experimentals/u_10o0o/rag/adaptive_crag/configs/experiments.json",
    )
    parser.add_argument("--env-file", default="", help="OPENAI_API_KEY가 담긴 .env 경로")
    parser.add_argument("--split", default="dev", choices=["dev", "calibration", "test"])
    parser.add_argument("--ids", default="", help="문항 ID JSON 배열 경로 (dev 시 기본 dev_v2_120)")
    parser.add_argument("--chunk-strategy", default="blocks", choices=["blocks", "atomic"])
    parser.add_argument("--use-luna", action="store_true")
    parser.add_argument("--luna-strategy", default="prune", choices=["prune", "select"])
    parser.add_argument("--effort", default="low", choices=["none", "low", "medium", "tiered"])
    parser.add_argument("--adaptive-skip", action="store_true")
    parser.add_argument("--no-section-trim", action="store_true", help="문서 단위 프루닝만 적용하고 절 축소 비활성화")
    parser.add_argument("--enable-crag", action="store_true")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument(
        "--out",
        default="data/experiments/u_10o0o/rag_adaptive_crag/rag_inputs_dev120.jsonl",
    )
    args = parser.parse_args()

    if args.env_file:
        load_dotenv(args.env_file, override=False)

    cfg = load(ROOT / args.config)
    prepared = ROOT / cfg["prepared_dir"]
    qa, docs = corpus(prepared, args.split)
    doc_list = [docs[did] for did in sorted(docs)]
    out_root = ROOT / cfg["output_root"]

    ids_path = Path(args.ids) if args.ids else (ROOT / cfg["dev_ids_path"])
    qids = checked_ids(load(ids_path))

    catalog = StructureCatalog(doc_list, db_path=out_root / "catalog.sqlite3")
    retriever = HybridContextualRetriever(catalog, cfg, chunk_strategy=args.chunk_strategy)
    luna = (
        LunaClient(
            model=cfg["luna"]["model"],
            cache_dir=out_root / "luna_cache",
            max_output_tokens=int(cfg["luna"]["max_output_tokens"]),
        )
        if args.use_luna
        else None
    )
    wf = AdaptiveCRAGWorkflow(catalog, retriever, cfg, luna=luna)
    run_options = {
        "use_luna": args.use_luna,
        "luna_strategy": args.luna_strategy,
        "effort": args.effort,
        "adaptive_skip": args.adaptive_skip,
        "allow_section_trim": not args.no_section_trim,
        "enable_crag": args.enable_crag,
        "top_n": args.top_n,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fp:
        for qid in qids:
            question = qa[qid]["question"]
            res = wf.run_turn(question, mode="batch_eval", run_options=run_options)
            payload = res["final_payload"]
            record: dict[str, Any] = {
                "question_id": qid,
                "question": question,
                "messages": payload["messages"],
                "contexts": [
                    {"document_id": c["document_id"], "text": c["text"]}
                    for c in payload["contexts"]
                ],
                "context_sha256": payload["context_sha256"],
                "retrieved_document_ids": payload["retrieved_document_ids"],
                "generation_mode": res["generation_mode"],
                "crag_action": res["crag_action"],
                "telemetry": res["telemetry"],
            }
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"고정 RAG 입력 저장 완료: {out_path} ({len(qids)}문항)", flush=True)


if __name__ == "__main__":
    main()
