"""Run Luna, catalog lookup and evidence assembly. Requires no answer model or Ollama server."""

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from models import Models, compact
from run import (
    FIXTURES,
    HERE,
    ROOT,
    add_search_args,
    build_index,
    lines,
    read,
    remember,
    retrieve,
)

RAG_OUT = ROOT / "data/experiments/issuer-rag-structure-v5"


def step(qid, thread, question, state, arm, index, models, cfg):
    try:
        result = retrieve(question, state, arm, index, models, cfg)
        remember(state, result)
    except (OSError, ValueError, RuntimeError) as error:
        result = {
            "question": question,
            "status": "error",
            "error": type(error).__name__,
            "contexts": [],
            "retrieved_document_ids": [],
        }
    return {**result, "question_id": qid, "thread": thread, "arm": arm}


def write_rows(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            f.write(compact(row) + "\n")
            f.flush()
            if i % 25 == 0:
                print(path.stem, i, flush=True)
    temp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=RAG_OUT)
    add_search_args(cli)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = cli.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        cli.error("Provide the OpenAI Platform key through OPENAI_API_KEY.")
    cfg = read(HERE / "config.yaml")
    corpus = ROOT / "data/prepared/rag_documents.jsonl"
    ids = read(FIXTURES / "rag-dev-ids.json")
    questions = {
        r["question_id"]: r["question"]
        for r in lines(ROOT / "data/prepared/qa_train_dev_candidates.jsonl")
        if r["question_id"] in ids
    }
    dialogues = read(FIXTURES / "dialogues.json")
    args.out.mkdir(parents=True, exist_ok=True)
    files = (
        "models.py",
        "retrieval.py",
        "routing.py",
        "run.py",
        "retrieve_eval.py",
        "hybrid.py",
        "dense.py",
        "luna_tools.py",
        "structure.py",
    )
    meta = {
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "config": cfg,
        "inputs_sha256": hashlib.sha256(
            compact([ids, questions, dialogues]).encode()
        ).hexdigest(),
        "code_sha256": {
            n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in files
        },
        "stages": ["catalog", "luna_query_plan", "block_search", "evidence_assembly"],
    }
    meta["backend"] = args.backend
    if args.backend == "hybrid":
        meta["stages"] = [
            "catalog",
            "structure_index",
            "luna_tool_call",
            "bm25_and_dense_rrf",
            "read_evidence",
            "luna_source_selection",
        ]
    manifest = args.out / "run.json"
    previous = read(manifest) if manifest.exists() else None
    if (
        previous is not None
        and {k: v for k, v in previous.items() if k != "dense"} != meta
    ):
        raise ValueError("Run inputs or code changed. Choose a new --out.")
    index = build_index(list(lines(corpus)), cfg, args, compare_ranks=True)
    if args.backend == "hybrid":
        meta["dense"] = index.dense.manifest
    if previous is not None and previous != meta:
        raise ValueError("Vector snapshot changed. Choose a new --out.")
    manifest.write_text(compact(meta), encoding="utf-8")
    models = Models(cfg, args.out / "planner-cache", retrieval_only=True)
    print(
        f"{len(index.docs)} filings, {len(index.blocks)} blocks, {len(ids)} Dev questions",
        flush=True,
    )
    for arm in cfg["arms"]:

        def dev(qid):
            return step(qid, f"dev-{qid}", questions[qid], {}, arm, index, models, cfg)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            write_rows(args.out / f"{arm}-dev.jsonl", pool.map(dev, ids))
        states = {}
        write_rows(
            args.out / f"{arm}-dialogues.jsonl",
            (
                step(
                    i,
                    r["thread"],
                    r["question"],
                    states.setdefault(r["thread"], {}),
                    arm,
                    index,
                    models,
                    cfg,
                )
                for i, r in enumerate(dialogues, 1)
            ),
        )
    # These two unscripted-message forms are checked separately from the frozen 14-turn dialogue.
    state = {}
    write_rows(
        args.out / "bare-issuer.jsonl",
        (
            step(i, "bare", q, state, "catalog-first-turn", index, models, cfg)
            for i, q in enumerate(("HNN", "당기 기타 사업부문 매출 비중을 알려줘."), 1)
        ),
    )


if __name__ == "__main__":
    main()
