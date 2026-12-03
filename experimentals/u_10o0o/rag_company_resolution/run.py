"""Run the paired experiment or a custom dialogue from the repository root."""
import argparse
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from models import Models, compact
from retrieval import Index
from routing import previous_topic, route


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_OUT = ROOT / "data/experiments/issuer-dev-v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def ratio_evidence(q, contexts):
    """Derive a period share only from matching numerator/total cells in one table."""
    if not re.search(r"비중|비율|점유율", q):
        return []
    period = "전전기" if "전전기" in q else "전기" if "전기" in q else "당기" if "당기" in q else None
    if not period:
        return []
    results = []
    for ref, context in enumerate(contexts, 1):
        for table in re.findall(r"(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$))+", context["text"], re.M):
            rows = [[s.strip() for s in line.strip().strip("|").split("|")] for line in table.splitlines()]
            header = rows[0]
            cols = [i for i, h in enumerate(header) if re.match(period + r"\s*매출액", h) and "비중" not in h]
            if len(cols) != 1:
                continue
            k = cols[0]
            total = next((r for r in rows[1:] if len(r) > k and r[0].replace(" ", "") in {"합계", "총계"}), None)
            if not total:
                continue
            for row in rows[1:]:
                label = re.sub(r"\([^)]*\)|[* ]", "", row[0])
                if not label or len(row) <= k or label not in q or row == total:
                    continue
                try:
                    a, b = (Decimal(s.replace(",", "")) for s in (row[k], total[k]))
                    if a < 0 or b <= 0:
                        continue
                except InvalidOperation:
                    continue
                results.append({"citation": ref, "row": label, "column": header[k],
                                "formula": f"{a:,} / {b:,} × 100 = {a/b*100:.2f}%"})
    return results


def turn(question, state, arm, index, models, cfg):
    p = route(question, state, index.catalog, cfg["resolution"], arm)
    topic = previous_topic(question, p, state)
    types = [t for t in index.catalog.types if t in question]
    doc_type = max(types, key=len) if types else None
    source_type = doc_type if doc_type and re.search(re.escape(doc_type) + r"['’”]?(?:에서만|만)", question) else None
    query, ids, contexts, planner, calc = "", [], [], None, []
    if p["action"] == "search":
        decision, planner = models.planner(question, p, topic, doc_type)
        if decision["decision"] != "accept" or decision["company"] != (p["company"] or "") or not decision["query"].strip():
            p = {**p, "action": "clarify", "company": None, "user_confirmed": False,
                 "reason": "질의 계획과 카탈로그만으로 회사를 확정하기 어렵습니다."}
        else:
            query = decision["query"].strip()
            literal = question.replace(p["raw"], p["company"]) if p.get("raw") and p["company"] else question
            ids, contexts = index.search(literal + " " + query, p["company"], source_type)
            calc = ratio_evidence(literal + " " + query, contexts)
    elif p["action"] == "redisplay":
        contexts, ids, query = state["contexts"], state["ids"], state["query"]

    payload = {"question": question, "interpretation": p, "search_query": query,
               "evidence": [{"number": i, "sources": c["source_references"], "text": c["text"]}
                            for i, c in enumerate(contexts, 1)], "calculation_from_evidence": calc}
    if p["action"] == "redisplay":
        payload["previous_answer"] = state["answer"]
    answer, local = models.answer(payload)
    inferred = p["action"] in {"search", "redisplay"} and p["origin"] in {"history", "catalog"}
    if inferred and not (p["raw"] in answer and p["company"] in answer and re.search(r"가정|추정|해석|뜻하|의미|전제|보고|이해|오[타기]", answer)):
        answer = f"‘{p['raw']}’를 ‘{p['company']}’로 가정한 답입니다.\n" + answer
    if p["action"] in {"search", "redisplay"}:
        state.update(plan=p, contexts=contexts, ids=ids, query=query, answer=answer)
    elif p["action"] == "confirm":
        if state.get("plan", {}).get("company") != p["company"]:
            state.clear()
        state["plan"] = p
    state["pending_confirmation"] = p["company"] if inferred else p.get("suggestion")
    return {"question": question, "status": "ok", "answer": answer, "interpretation": p,
            "previous_topic": topic, "search_query": query, "retrieved_document_ids": ids, "contexts": contexts,
            "calculation_from_evidence": calc, "planner": planner, "local": local,
            **{k: local[k] for k in ("finish_reason", "generated_tokens", "max_new_tokens")}}


def run_track(path, questions, arm, index, models, cfg, corpus_hash):
    # Replaying identical requests from the content-addressed cache rebuilds thread state on restart.
    files = ("models.py", "retrieval.py", "routing.py", "run.py", "config.yaml")
    versions = [hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files]
    signature = hashlib.sha256(compact([arm, questions, models.revision, corpus_hash, versions]).encode()).hexdigest()
    marker = path.with_suffix(".signature")
    if marker.exists() and marker.read_text().strip() != signature:
        raise ValueError(f"Inputs or code changed for {path.name}. Choose a fresh --out.")
    marker.write_text(signature + "\n")
    states = {}
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        for i, (thread, qid, q) in enumerate(questions, 1):
            row = turn(q, states.setdefault(thread, {}), arm, index, models, cfg)
            row.update(thread=thread, question_id=qid, run=cfg["experiment"]+"-"+arm,
                       trace_id=signature[:12]+"/"+str(i))
            stream.write(compact(row) + "\n")
            stream.flush()
            print(f"{arm} {path.stem} {i}/{len(questions)} {row['interpretation']['action']}", flush=True)
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    cli.add_argument("--dialogues", type=Path, default=HERE/"dialogues.json")
    cli.add_argument("--track", choices=("dev", "dialogues", "both"), default="both")
    cli.add_argument("--arm", choices=("history-only", "catalog-first-turn"))
    args = cli.parse_args()
    cfg = read(HERE / "config.yaml")  # JSON-compatible YAML, standard library only.
    corpus = ROOT/"data/prepared/rag_documents.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    index = Index(list(lines(corpus)), cfg["retrieval"], args.out/"catalog.sqlite3")
    models = Models(cfg, args.out/"model-cache")
    print(f"{len(index.docs)} documents, {len(index.blocks)} blocks, {len(index.catalog.companies)} issuers", flush=True)
    meta = {"config": cfg, "model_digest": models.revision, "corpus_hash": hashlib.sha256(corpus.read_bytes()).hexdigest(),
            "companies": index.catalog.companies, "codes": {k: sorted(v) for k, v in index.catalog.codes.items()},
            "types": index.catalog.types}
    (args.out/"catalog.json").write_text(compact(meta), encoding="utf-8")
    tracks = {}
    if args.track in {"dev", "both"}:
        selected = read(HERE/"dev-ids.json")
        # Read only the question ID and original wording. Gold fields never enter retrieval or generation.
        qa = {r["question_id"]: r["question"] for r in lines(ROOT/"data/prepared/qa_train_dev_candidates.jsonl")
              if r["question_id"] in selected}
        tracks["dev"] = [(f"dev-{i}", i, qa[i]) for i in selected]
    if args.track in {"dialogues", "both"}:
        tracks["dialogues"] = [(r["thread"], i, r["question"]) for i, r in enumerate(read(args.dialogues), 1)]
    for arm in ([args.arm] if args.arm else cfg["arms"]):
        for name, questions in tracks.items():
            run_track(args.out/f"{arm}-{name}.jsonl", questions, arm, index, models, cfg, meta["corpus_hash"])


if __name__ == "__main__":
    main()
