"""3종 비교 고정 RAG 입력 내보내기 및 튜터 배포 SFT 엔드포인트 추론·평가 연결 CLI."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experimentals.u_10o0o.rag.adaptive_crag.graph import AdaptiveCRAGWorkflow  # noqa: E402
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (  # noqa: E402
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.luna_client import LunaClient  # noqa: E402
from experimentals.u_10o0o.rag.adaptive_crag.precision_graph import (  # noqa: E402
    PrecisionSpanWorkflow,
    PrecisionToolClient,
)
from experimentals.u_10o0o.rag.adaptive_crag.semantic_indexer import (  # noqa: E402
    load_or_build_semantic_db,
)
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (  # noqa: E402
    StructureCatalog,
)
from src.evaluation.catalog import checked_ids, corpus  # noqa: E402
from src.evaluation.io import load  # noqa: E402
from src.postthink import strip_think_tags  # noqa: E402
from src.rag import BM25RetrieverAssembler  # noqa: E402


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")


def export_comparison_suite(args: argparse.Namespace) -> None:
    """H0_top3, H3_HighRecall, H5_PrecisionSpan 3종 고정 비교 입력 JSONL을 일괄 생성한다."""
    if args.env_file:
        load_dotenv(args.env_file, override=False)

    cfg = load(ROOT / args.config)
    prepared = ROOT / cfg["prepared_dir"]
    qa, docs = corpus(prepared, args.split)
    doc_list = [docs[did] for did in sorted(docs)]
    out_root = ROOT / cfg["output_root"]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ids_path = Path(args.ids) if args.ids else (ROOT / cfg["dev_ids_path"])
    qids = checked_ids(load(ids_path))

    catalog = StructureCatalog(doc_list, db_path=out_root / "catalog_v2.sqlite3")
    sem_db = load_or_build_semantic_db(catalog, cfg, workers=16, use_llm=True)
    h0 = BM25RetrieverAssembler(docs)
    ret = HybridContextualRetriever(catalog, cfg, chunk_strategy="blocks", use_dense=True)

    wf_h3 = AdaptiveCRAGWorkflow(
        catalog,
        ret,
        cfg,
        luna=LunaClient(
            model=cfg["luna"]["model"],
            cache_dir=out_root / "luna_cache",
            max_output_tokens=int(cfg["luna"]["max_output_tokens"]),
        ),
    )
    wf_h5 = PrecisionSpanWorkflow(
        sem_db,
        ret,
        cfg,
        tool_client=PrecisionToolClient(
            model=cfg["luna"]["model"],
            cache_dir=out_root / "precision_cache",
            max_output_tokens=1400,
        ),
    )

    h0_rows, h3_rows, h5_rows = [], [], []

    for qid in qids:
        q = qa[qid]["question"]
        o0 = h0.assemble_top3_multidoc(q)
        h0_rows.append(
            {
                "question_id": qid,
                "question": q,
                "arm": "H0_top3",
                "messages": o0["messages"],
                "contexts": o0["contexts"],
                "context_sha256": o0["context_sha256"],
                "retrieved_document_ids": o0["retrieved_document_ids"],
                "generation_mode": "b512g",
            }
        )

    def _build_h3(qid: int) -> dict[str, Any]:
        q = qa[qid]["question"]
        o3 = wf_h3.run_turn(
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
        p3 = o3["final_payload"]
        return {
            "question_id": qid,
            "question": q,
            "arm": "H3_HighRecall",
            "messages": p3["messages"],
            "contexts": [{"document_id": c["document_id"], "text": c["text"]} for c in p3["contexts"]],
            "context_sha256": p3["context_sha256"],
            "retrieved_document_ids": p3["retrieved_document_ids"],
            "generation_mode": o3["generation_mode"],
            "telemetry": o3["telemetry"],
        }

    def _build_h5(qid: int) -> dict[str, Any]:
        q = qa[qid]["question"]
        o5 = wf_h5.run_question(
            q,
            mode="batch_eval",
            run_options={"effort": args.h5_effort, "max_steps": 3, "preview_chars": 1200},
        )
        p5 = o5["final_payload"]
        return {
            "question_id": qid,
            "question": q,
            "arm": f"H5_Precision_{args.h5_effort}",
            "messages": p5["messages"],
            "contexts": [{"document_id": c["document_id"], "text": c["text"]} for c in p5["contexts"]],
            "context_sha256": p5["context_sha256"],
            "retrieved_document_ids": p5["retrieved_document_ids"],
            "generation_mode": o5["generation_mode"],
            "telemetry": o5["telemetry"],
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        h3_rows = list(pool.map(_build_h3, qids))
        h5_rows = list(pool.map(_build_h5, qids))

    p_h0 = out_dir / f"inputs_{args.split}_h0_top3.jsonl"
    p_h3 = out_dir / f"inputs_{args.split}_h3_high_recall.jsonl"
    p_h5 = out_dir / f"inputs_{args.split}_h5_precision_{args.h5_effort}.jsonl"
    _write_jsonl(p_h0, h0_rows)
    _write_jsonl(p_h3, h3_rows)
    _write_jsonl(p_h5, h5_rows)

    print(f"3종 고정 입력 내보내기 완료 ({len(qids)}문항):", flush=True)
    print(f"  - H0: {p_h0}", flush=True)
    print(f"  - H3: {p_h3}", flush=True)
    print(f"  - H5: {p_h5}", flush=True)


def call_chat_endpoint(
    *,
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    thinking_mode: str,
    item_gen_mode: str,
    api_token: str | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """OpenAI 호환 /v1/chat/completions SFT 엔드포인트를 호출해 답변과 텔레메트리를 반환한다."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if thinking_mode == "p0lock":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_mode == "b512g":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    elif thinking_mode == "adaptive":
        body["chat_template_kwargs"] = {
            "enable_thinking": (item_gen_mode == "b512g")
        }

    headers = {"Content-Type": "application/json"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"

    req = Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed_sec = round(time.perf_counter() - t0, 3)
            choice = (data.get("choices") or [{}])[0]
            raw_content = (choice.get("message") or {}).get("content") or ""
            # </think>가 포함된 응답이면 최종 답변부만 깔끔히 분리한다.
            if "</think>" in raw_content:
                answer = strip_think_tags(raw_content.split("</think>", 1)[1])
            else:
                answer = strip_think_tags(raw_content)
            usage = data.get("usage") or {}
            return {
                "status": "ok",
                "answer": answer,
                "finish_reason": choice.get("finish_reason"),
                "generated_tokens": usage.get("completion_tokens"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "elapsed_sec": elapsed_sec,
            }
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt == 2:
                return {
                    "status": "error",
                    "error": str(exc),
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                }
            time.sleep(1.5 * (attempt + 1))
    return {"status": "error", "error": "retry_exhausted", "elapsed_sec": 0.0}


def run_endpoint_inference(args: argparse.Namespace) -> None:
    """고정 입력 JSONL을 튜터 배포 SFT 엔드포인트로 추론해 공식 predictions.jsonl을 생성한다."""
    in_path = Path(args.inputs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        items = items[: args.limit]

    existing: dict[int, dict[str, Any]] = {}
    if args.resume and out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    existing[int(rec["question_id"])] = rec

    token = args.api_token or os.environ.get("SFT_ENDPOINT_TOKEN") or os.environ.get("OPENAI_API_KEY")

    def _infer_one(item: dict[str, Any]) -> dict[str, Any]:
        qid = int(item["question_id"])
        if qid in existing:
            return existing[qid]
        res = call_chat_endpoint(
            endpoint=args.endpoint,
            model=args.model,
            messages=item["messages"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            thinking_mode=args.thinking_mode,
            item_gen_mode=str(item.get("generation_mode", "b512g")),
            api_token=token,
            timeout=args.timeout,
        )
        base_rec: dict[str, Any] = {
            "question_id": qid,
            "run": args.run_name or item.get("arm", "rag"),
            "status": res["status"],
            "contexts": item["contexts"],
            "context_sha256": item["context_sha256"],
            "retrieved_document_ids": item["retrieved_document_ids"],
            "max_new_tokens": args.max_tokens,
            "thinking_mode_requested": args.thinking_mode,
            "generation_mode_hint": item.get("generation_mode"),
            "elapsed_sec": res.get("elapsed_sec"),
        }
        if res["status"] == "ok":
            base_rec["answer"] = res["answer"]
            base_rec["finish_reason"] = res.get("finish_reason")
            base_rec["generated_tokens"] = res.get("generated_tokens")
        else:
            base_rec["error"] = res.get("error")
        return base_rec

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            preds = list(pool.map(_infer_one, items))
    else:
        preds = [_infer_one(it) for it in items]

    _write_jsonl(out_path, preds)
    ok_cnt = sum(p["status"] == "ok" for p in preds)
    print(f"추론 완료: {out_path} (ok={ok_cnt}/{len(preds)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="3종 비교 입력 내보내기 및 배포 SFT 추론 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-suite", help="H0/H3/H5 3종 고정 비교 입력 JSONL 생성")
    p_exp.add_argument(
        "--config",
        default="experimentals/u_10o0o/rag/adaptive_crag/configs/experiments.json",
    )
    p_exp.add_argument("--env-file", default="")
    p_exp.add_argument("--split", default="dev", choices=["dev", "calibration", "test"])
    p_exp.add_argument("--ids", default="")
    p_exp.add_argument("--h5-effort", default="none", choices=["none", "low", "tiered"])
    p_exp.add_argument("--workers", type=int, default=12)
    p_exp.add_argument(
        "--out-dir",
        default="data/experiments/u_10o0o/rag_adaptive_crag/sft_compare_inputs",
    )

    p_inf = sub.add_parser("infer", help="배포된 SFT HTTP 엔드포인트 추론 실행")
    p_inf.add_argument("--endpoint", required=True, help="OpenAI 호환 /v1/chat/completions URL")
    p_inf.add_argument("--model", required=True, help="배포 모델 이름")
    p_inf.add_argument("--inputs", required=True, help="export-suite로 생성한 입력 JSONL")
    p_inf.add_argument("--out", required=True, help="저장할 predictions.jsonl 경로")
    p_inf.add_argument("--run-name", default="")
    p_inf.add_argument(
        "--thinking-mode",
        default="endpoint_default",
        choices=["endpoint_default", "p0lock", "b512g", "adaptive"],
    )
    p_inf.add_argument("--max-tokens", type=int, default=1024)
    p_inf.add_argument("--temperature", type=float, default=0.0)
    p_inf.add_argument("--workers", type=int, default=4)
    p_inf.add_argument("--timeout", type=float, default=180.0)
    p_inf.add_argument("--api-token", default="")
    p_inf.add_argument("--limit", type=int, default=0)
    p_inf.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "export-suite":
        export_comparison_suite(args)
    elif args.cmd == "infer":
        run_endpoint_inference(args)


if __name__ == "__main__":
    main()
