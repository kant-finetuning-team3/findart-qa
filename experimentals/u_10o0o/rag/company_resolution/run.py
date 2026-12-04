"""Run the paired experiment or a custom dialogue from the repository root."""

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

from models import Models, compact
from retrieval import Index, ratio_evidence
from routing import previous_topic, route


HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
ROOT = HERE.parents[3]
DEFAULT_OUT = ROOT / "data/experiments/issuer-structure-answers-v5"
VECTOR_DIR = ROOT / "data/experiments/filing-block-vectors"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def matching_notes(question, query, contexts):
    """Bind an explicitly requested table breakdown to the note marked on its matching row."""
    if not re.search(r"포함|구성|내역|종류|어떤 사업", question):
        return []
    notes = []
    for ref, c in enumerate(contexts, 1):
        source = c["text"].splitlines()
        for i, line in enumerate(source):
            m = re.match(r"\s*\|\s*([^|(*]+?)\s*(\((?:\*+|주\s*\d+)\))\s*\|", line)
            if not m or m[1].strip() not in query:
                continue
            end = i + 1
            while end < len(source) and source[end].lstrip().startswith("|"):
                end += 1
            for note in source[end : end + 5]:
                if note.startswith(("#", "|", "…")):
                    break
                if note.strip().startswith(m[2]):
                    notes.append({"citation": ref, "text": note.strip()})
                    break
    return notes


def contains_share(answer, expected):
    values = re.findall(r"(?<![\d,.])(\d[\d,]*(?:\.\d+)?)\s*%", answer)
    return bool(values) and all(
        abs(Decimal(v.replace(",", "")) - expected) < Decimal("0.005") for v in values
    )


def retrieve(question, state, arm, index, models, cfg):
    p = route(question, state, index.catalog, cfg["resolution"], arm)
    topic = previous_topic(question, p, state)
    types = [t for t in index.catalog.types if t in question]
    doc_type = max(types, key=len) if types else None
    source_type = (
        doc_type
        if doc_type
        and re.search(re.escape(doc_type) + r"['’”]?(?:에서만|만)", question)
        else None
    )
    wide_scope = re.search(
        r"(?:전체|모든)\s*공시|공시\s*유형\s*(?:제한\s*없이|무관)", question
    )
    if (
        source_type is None
        and not doc_type
        and not wide_scope
        and (topic or p.get("followup") or p["action"] == "redisplay")
    ):
        source_type = state.get("source_type")
    query, ids, contexts, planner, calc, notes = "", [], [], None, [], []
    if (
        p["action"] == "search"
        and source_type
        and not index.eligible(p["company"], source_type)
    ):
        p = {
            **p,
            "action": "empty_scope",
            "reason": f"현재 색인에서 {p['company'] or '전체 발행사'}의 {source_type}에 해당하는 지문은 0개입니다.",
        }
    bare = bool(
        p.get("raw")
        and not state.get("query")
        and question.strip(" !?.").casefold() == p["raw"].casefold()
    )
    if p["action"] == "search":
        if hasattr(index, "search_evidence") and not bare:
            from luna_tools import search_with_luna

            pending_topic = (
                state.get("awaiting_topic")
                and p.get("followup")
                and p["company"] == state.get("plan", {}).get("company")
            )
            query, ids, contexts, planner = search_with_luna(
                question,
                p,
                topic,
                doc_type,
                source_type,
                index,
                models,
                pending_topic=pending_topic,
            )
            if planner["status"] == "needs_clarification":
                p = {
                    **p,
                    "action": "clarify",
                    "company": None,
                    "user_confirmed": False,
                    "reason": "검색 계획에서 사용자 확인이 필요하다고 판단했습니다.",
                }
        else:
            decision, planner = models.planner(question, p, topic, doc_type)
            if (
                decision["decision"] != "accept"
                or decision["company"] != (p["company"] or "")
                or not decision["query"].strip()
            ):
                p = {
                    **p,
                    "action": "clarify",
                    "company": None,
                    "user_confirmed": False,
                    "reason": "질의 계획과 카탈로그만으로 회사를 확정하기 어렵습니다.",
                }
            elif bare:
                p = {**p, "action": "clarify", "needs": "topic"}
            else:
                query = decision["query"].strip()
                literal = (
                    question.replace(p["raw"], p["company"])
                    if p.get("raw") and p["company"]
                    else question
                )
                ids, contexts = index.search(
                    literal + " " + query, p["company"], source_type
                )
        if contexts:
            literal = (
                question.replace(p["raw"], p["company"])
                if p.get("raw") and p["company"]
                else question
            )
            calc = ratio_evidence(literal + " " + query, contexts, literal)
            notes = matching_notes(question, literal + " " + query, contexts)
    elif p["action"] == "redisplay":
        contexts, ids, query = state["contexts"], state["ids"], state["query"]
        notes = state.get("notes", [])

    status = "error" if planner and planner.get("status") == "tool_limit" else "ok"
    return {
        "question": question,
        "status": status,
        "interpretation": p,
        "previous_topic": topic,
        "source_type": source_type,
        "search_query": query,
        "retrieved_document_ids": ids,
        "contexts": contexts,
        "planner": planner,
        "calculation_from_evidence": calc,
        "cited_notes": notes,
    }


def is_assumed(p):
    return (p["action"] in {"search", "redisplay"} or p.get("needs") == "topic") and p[
        "origin"
    ] in {"history", "catalog"}


def remember(state, result, answer=None):
    if result["status"] != "ok":
        return
    p, contexts, ids = (
        result["interpretation"],
        result["contexts"],
        result["retrieved_document_ids"],
    )
    query, notes = result["search_query"], result["cited_notes"]
    if p["action"] in {"search", "redisplay", "empty_scope"}:
        state.update(
            plan=p,
            contexts=contexts,
            ids=ids,
            query=query or result["question"],
            answer=answer,
            notes=notes,
            awaiting_topic=False,
            source_type=result.get("source_type"),
        )
    elif p.get("needs") == "topic":
        state.update(
            plan={k: v for k, v in p.items() if k != "needs"},
            contexts=[],
            ids=[],
            query="",
            awaiting_topic=True,
        )
    elif p["action"] == "confirm":
        if state.get("plan", {}).get("company") != p["company"]:
            state.clear()
        state["plan"] = p
    state["pending_confirmation"] = (
        p["company"] if is_assumed(p) else p.get("suggestion")
    )


def turn(question, state, arm, index, models, cfg):
    result = retrieve(question, state, arm, index, models, cfg)
    if result["status"] != "ok" or result["interpretation"]["action"] == "empty_scope":
        answer = result["interpretation"]["reason"] if result["status"] == "ok" else ""
        remember(state, result, answer)
        return {
            **result,
            "answer": answer,
            "local": None,
            "revision_of": None,
            "finish_reason": None,
            "generated_tokens": 0,
            "max_new_tokens": cfg["answer"]["num_predict"],
        }
    p, query, contexts = (
        result["interpretation"],
        result["search_query"],
        result["contexts"],
    )
    calc, notes = result["calculation_from_evidence"], result["cited_notes"]
    payload = {
        "question": question,
        "interpretation": p,
        "search_query": query,
        "evidence": [
            {"number": i, "sources": c["source_references"], "text": c["text"]}
            for i, c in enumerate(contexts, 1)
        ],
        "calculation_from_evidence": calc,
    }
    if result["planner"] and "status" in result["planner"]:
        payload["retrieval_status"] = result["planner"]["status"]
        payload["missing_evidence"] = result["planner"].get("missing", [])
    if p["action"] == "redisplay":
        payload["previous_answer"] = state["answer"]
    answer, local = models.answer(payload)
    revision = None
    targets = {(c["row"], c["column"], Decimal(c["percent"])) for c in calc}
    if len(targets) == 1 and not re.search(r"비교|각각|부문별", question):
        expected = next(iter(targets))[2]
        if not contains_share(answer, expected):
            revision = local["id"]
            payload["revision_request"] = (
                "초안의 비중이 제공된 표의 계산값과 일치하지 않습니다."
            )
            answer, local = models.answer(payload)
            if not contains_share(answer, expected):
                c = calc[0]
                answer = f"공시 표에서 확인한 {c['row']}의 {c['column']} 기준 비중은 다음과 같습니다. {c['formula']} [{c['citation']}]"
                local["calculation_rendered"] = True
    for note in notes:
        if note["text"] not in answer:
            answer += f"\n공시 각주 [{note['citation']}] {note['text']}"
    inferred = is_assumed(p)
    if inferred and not (
        p["raw"] in answer
        and p["company"] in answer
        and re.search(r"가정|추정|해석|뜻하|의미|전제|보고|이해|오[타기]", answer)
    ):
        answer = (
            f"입력 표기 ‘{p['raw']}’의 추정 회사명은 ‘{p['company']}’입니다.\n" + answer
        )
    remember(state, result, answer)
    return {
        **result,
        "answer": answer,
        "revision_of": revision,
        "local": local,
        **{
            k: local[k] for k in ("finish_reason", "generated_tokens", "max_new_tokens")
        },
    }


def run_track(path, questions, arm, index, models, cfg, corpus_hash):
    # Replaying identical requests from the content-addressed cache rebuilds thread state on restart.
    files = (
        "models.py",
        "retrieval.py",
        "routing.py",
        "run.py",
        "config.yaml",
        "hybrid.py",
        "dense.py",
        "luna_tools.py",
        "structure.py",
    )
    versions = [hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files]
    backend = index.dense.manifest if hasattr(index, "dense") else "legacy-bm25"
    signature = hashlib.sha256(
        compact(
            [arm, questions, models.revision, corpus_hash, backend, versions]
        ).encode()
    ).hexdigest()
    marker = path.with_suffix(".signature")
    if marker.exists() and marker.read_text().strip() != signature:
        raise ValueError(
            f"Inputs or code changed for {path.name}. Choose a fresh --out."
        )
    marker.write_text(signature + "\n")
    states = {}
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        for i, (thread, qid, q) in enumerate(questions, 1):
            row = turn(q, states.setdefault(thread, {}), arm, index, models, cfg)
            row.update(
                thread=thread,
                question_id=qid,
                run=cfg["experiment"] + "-" + arm,
                trace_id=signature[:12] + "/" + str(i),
            )
            stream.write(compact(row) + "\n")
            stream.flush()
            print(
                f"{arm} {path.stem} {i}/{len(questions)} {row['interpretation']['action']}",
                flush=True,
            )
    tmp.replace(path)


def add_search_args(cli):
    cli.add_argument("--backend", choices=("hybrid", "legacy-bm25"), default="hybrid")
    cli.add_argument("--vector-dir", type=Path, default=VECTOR_DIR)
    cli.add_argument("--device", choices=("cpu", "cuda"))


def build_index(docs, cfg, args, *, compare_ranks=False):
    if args.backend == "legacy-bm25":
        return Index(docs, cfg["retrieval"], args.out / "catalog.sqlite3")
    from hybrid import HybridIndex

    return HybridIndex(
        docs,
        cfg,
        args.out / "catalog.sqlite3",
        args.vector_dir,
        device=args.device,
        compare_ranks=compare_ranks,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    add_search_args(cli)
    cli.add_argument("--dialogues", type=Path, default=FIXTURES / "dialogues.json")
    cli.add_argument("--track", choices=("dev", "dialogues", "both"), default="both")
    cli.add_argument("--arm", choices=("history-only", "catalog-first-turn"))
    args = cli.parse_args()
    cfg = read(HERE / "config.yaml")  # JSON-compatible YAML, standard library only.
    corpus = ROOT / "data/prepared/rag_documents.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    index = build_index(list(lines(corpus)), cfg, args)
    models = Models(cfg, args.out / "model-cache")
    print(
        f"{len(index.docs)} documents, {len(index.blocks)} blocks, {len(index.catalog.companies)} issuers",
        flush=True,
    )
    meta = {
        "config": cfg,
        "backend": args.backend,
        "model_digest": models.revision,
        "corpus_hash": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "companies": index.catalog.companies,
        "codes": {k: sorted(v) for k, v in index.catalog.codes.items()},
        "types": index.catalog.types,
    }
    (args.out / "catalog.json").write_text(compact(meta), encoding="utf-8")
    tracks = {}
    if args.track in {"dev", "both"}:
        selected = read(FIXTURES / "dev-ids.json")
        # Read only the question ID and original wording. Gold fields never enter retrieval or generation.
        qa = {
            r["question_id"]: r["question"]
            for r in lines(ROOT / "data/prepared/qa_train_dev_candidates.jsonl")
            if r["question_id"] in selected
        }
        tracks["dev"] = [(f"dev-{i}", i, qa[i]) for i in selected]
    if args.track in {"dialogues", "both"}:
        tracks["dialogues"] = [
            (r["thread"], i, r["question"])
            for i, r in enumerate(read(args.dialogues), 1)
        ]
    for arm in [args.arm] if args.arm else cfg["arms"]:
        for name, questions in tracks.items():
            run_track(
                args.out / f"{arm}-{name}.jsonl",
                questions,
                arm,
                index,
                models,
                cfg,
                meta["corpus_hash"],
            )


if __name__ == "__main__":
    main()
