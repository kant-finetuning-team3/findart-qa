"""Offline review of the documents and exact filing lines actually returned by RAG."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from models import compact
from retrieve_eval import RAG_OUT
from retrieval import Index
from routing import route
from run import FIXTURES, HERE, ROOT, lines, read

sys.path.insert(0, str(ROOT))
from src.evaluation import CATALOG, check_key, corpus, digest, select_key


def dev_case(row, item, qa, docs):
    if row["question"] != qa["question"] or "answer" in row or "local" in row:
        raise ValueError(
            "Retrieval evaluation needs the original question and retrieval-only trace"
        )
    gold = set(item["evidence_lines"])
    parent = item["document_id"]
    ranked = row["retrieved_document_ids"]
    rank = ranked.index(parent) + 1 if parent in ranked else None
    delivered = next((c for c in row["contexts"] if c["document_id"] == parent), None)
    hit = set()
    if delivered:
        full = set(delivered["full_source_lines"])
        source = docs[parent]["text"].splitlines()
        for n in full:
            if (
                not 1 <= n <= len(source)
                or source[n - 1].strip() not in delivered["text"]
            ):
                raise ValueError(
                    "Returned source line does not occur in the actual excerpt"
                )
        hit = gold & full
    if row["status"] != "ok":
        stage = "execution_error"
    elif not rank and delivered:
        stage = "delivered_from_earlier_search"
    elif not rank:
        stage = "absent_from_top5"
    elif not delivered:
        stage = "top5_outside_contexts"
    elif hit != gold:
        stage = "excerpt_missing_lines"
    else:
        stage = "all_lines_delivered"
    return {
        "question_id": item["question_id"],
        "company": qa["company"],
        "rank": rank,
        "in_contexts": delivered is not None,
        "required_lines": len(gold),
        "delivered_lines": len(hit),
        "missing_line_numbers": sorted(gold - hit),
        "stage": stage,
        "action": row.get("interpretation", {}).get("action"),
    }


def aggregate(rows):
    return {
        "questions": len(rows),
        "hit_at_1": sum(r["rank"] == 1 for r in rows),
        "hit_at_5": sum(r["rank"] is not None for r in rows),
        "mrr_at_5": round(sum(1 / r["rank"] for r in rows if r["rank"]) / len(rows), 4),
        "in_contexts": sum(r["in_contexts"] for r in rows),
        "some_lines": sum(r["delivered_lines"] > 0 for r in rows),
        "all_lines": sum(r["delivered_lines"] == r["required_lines"] for r in rows),
        "delivered_lines": sum(r["delivered_lines"] for r in rows),
        "required_lines": sum(r["required_lines"] for r in rows),
        "stages": dict(Counter(r["stage"] for r in rows)),
    }


def unscoped_diagnostic(rows, cfg, documents):
    """Replay only a planner-blocked, unscoped search. Use the original question, without the key."""
    index = Index(list(documents), cfg["retrieval"])
    replay, attempted = [], []
    for row in rows:
        q = row["question"]
        if (
            row.get("planner")
            and row["interpretation"]["action"] == "clarify"
            and not any(
                s in q
                for s in (
                    "에서만",
                    "공시만",
                    "한정",
                    "종목코드",
                    "기업코드",
                    "회사코드",
                )
            )
        ):
            initial = route(
                q, {}, index.catalog, cfg["resolution"], "catalog-first-turn"
            )
            if initial["action"] == "search" and not initial["company"]:
                ids, ctx = index.search(q)
                row = {
                    **row,
                    "interpretation": initial,
                    "retrieved_document_ids": ids,
                    "contexts": ctx,
                }
                attempted.append(row["question_id"])
        replay.append(row)
    return replay, attempted


def dialogue_checks(row, expected, extra, previous):
    if row["status"] != "ok":
        return {"executed": False}
    p, ctx = row["interpretation"], row["contexts"]
    checks = {
        "action": p["action"] == expected["action"],
        "company": p["company"] == expected["company"],
    }
    if "confirmed" in expected:
        checks["confirmation"] = p["user_confirmed"] == expected["confirmed"]
    if "assumption" in expected:
        checks["provisional_subject"] = (
            p["raw"] == expected["assumption"]
            and not p["user_confirmed"]
            and bool(p.get("reason"))
        )
    if expected["action"] == "search":
        checks["search"] = bool(
            row["planner"]
            and row["search_query"]
            and row["retrieved_document_ids"]
            and ctx
        )
    if expected["action"] in {"clarify", "confirm"}:
        checks["no_irrelevant_filings"] = not ctx and not row["retrieved_document_ids"]
    refs = [r for c in ctx for r in c["source_references"]]
    if "exclude_source" in expected:
        checks["cleared_old_filings"] = all(
            r["source_doc_id"] != expected["exclude_source"] for r in refs
        )
    if "exclude_company" in expected:
        checks["excluded_issuer"] = all(
            r["company"] != expected["exclude_company"] for r in refs
        )
    if "source" in expected:
        matches = [
            i
            for i, c in enumerate(ctx, 1)
            if any(
                r["source_doc_id"] == expected["source"] for r in c["source_references"]
            )
        ]
        checks["source_delivered"] = bool(matches)
        # Formatting spaces can differ inside a Markdown date header. All required strings must be in the same passage.
        checks["required_content"] = any(
            all(
                "".join(t.split()) in "".join(ctx[i - 1]["text"].split())
                for t in extra.get("evidence", ())
            )
            for i in matches
        )
        if "percent" in extra:
            checks["calculation_bound_to_source"] = any(
                c["citation"] in matches and c["percent"] == extra["percent"]
                for c in row["calculation_from_evidence"]
            )
    if extra.get("reuse"):
        checks["same_evidence"] = bool(
            previous
            and ctx
            and not row["planner"]
            and ctx == previous["contexts"]
            and row["cited_notes"] == previous["cited_notes"]
        )
    return checks


def paired_first_search(rows, cases, qa, docs):
    """Hold the actual Luna query, filters, corpus and evidence budget fixed across rankers."""
    metrics, by_method = {}, {}
    queries, search_count, any_hit, finish_status = 0, 0, 0, Counter()
    for r in rows:
        planner = r.get("planner") or {}
        searches = planner.get("searches", [])
        queries += bool(searches)
        search_count += len(searches)
        any_hit += any(
            cases[r["question_id"]]["document_id"] in s["retrieved_document_ids"]
            for s in searches
        )
        finish_status[
            planner.get("status", r.get("interpretation", {}).get("action", "error"))
        ] += 1
    for method in ("bm25", "dense", "rrf"):
        evaluated = []
        for row in rows:
            searches = (row.get("planner") or {}).get("searches", [])
            evidence = (
                searches[0]["paired"][method]
                if searches
                else {"retrieved_document_ids": [], "contexts": []}
            )
            test = {**row, **evidence}
            if searches:
                test["status"] = (
                    "ok"  # Ranking already completed, independent of a later finish call.
                )
            qid = row["question_id"]
            evaluated.append(dev_case(test, cases[qid], qa[qid], docs))
        metrics[method] = aggregate(evaluated)
        by_method[method] = evaluated
    changes = {}
    for label, met in (
        ("top5", lambda r: bool(r["rank"])),
        ("all_lines", lambda r: r["delivered_lines"] == r["required_lines"]),
    ):
        comparisons = zip(by_method["bm25"], by_method["rrf"])
        pairs = [(b["question_id"], met(b), met(h)) for b, h in comparisons]
        changes[label] = {
            "gains": [q for q, b, h in pairs if h and not b],
            "losses": [q for q, b, h in pairs if b and not h],
        }
    return {
        "first_query": metrics,
        "rrf_vs_bm25": changes,
        "questions_with_search": queries,
        "executed_searches": search_count,
        "any_search_hit_at_5": any_hit,
        "finish_status": dict(finish_status),
    }


def evidence_availability(rows, cases, docs, legacy_excerpt=None):
    """Compare the chosen excerpt with every candidate actually observed, using gold only here."""
    stages, formats, reads, statuses = Counter(), {}, 0, Counter()
    fixed, best_lines, per_question = [], 0, []
    for row in rows:
        qid = row["question_id"]
        case = cases[qid]
        parent, gold = case["document_id"], set(case["evidence_lines"])
        source = docs[parent]["text"].splitlines()
        kind = (
            "includes_table"
            if any(source[n - 1].lstrip().startswith("|") for n in gold)
            else "prose_only"
        )
        planner = row.get("planner") or {}
        searches, rereads = planner.get("searches", []), planner.get("reads", [])
        reads += len(rereads)
        statuses[
            planner.get("status", row.get("interpretation", {}).get("action", "error"))
        ] += 1
        observed = [hit for search in searches for hit in search["ranks"]] + rereads
        hits = []
        for h in observed:
            if h["document_id"] != parent:
                continue
            numbers = h.get("full_source_lines")
            if numbers is None:
                if legacy_excerpt is None:
                    raise ValueError(
                        "Missing observed source lines in a structure-aware trace"
                    )
                numbers = legacy_excerpt(parent, h["block_start"])
            hits.append(len(gold.intersection(numbers)))
        best = max(hits, default=0)
        actual = max(
            (
                len(gold.intersection(c["full_source_lines"]))
                for c in row["contexts"]
                if c["document_id"] == parent
            ),
            default=0,
        )
        if actual > best:
            raise ValueError(
                "Delivered evidence did not appear in the observed tool candidates"
            )
        stage = (
            "delivered_all"
            if actual == len(gold)
            else "complete_candidate_not_selected"
            if best == len(gold)
            else "incomplete_candidate"
            if hits
            else "parent_missing"
        )
        stages[stage] += 1
        formats.setdefault(kind, Counter())[stage] += 1
        best_lines += best
        per_question.append(
            {
                "question_id": qid,
                "best_observed_lines": best,
                "required_lines": len(gold),
                "delivered_lines": actual,
                "stage": stage,
            }
        )
        contexts = searches[-1]["paired"]["rrf"]["contexts"] if searches else []
        fixed.append(
            max(
                (
                    len(gold.intersection(c["full_source_lines"]))
                    for c in contexts
                    if c["document_id"] == parent
                ),
                default=0,
            )
        )
    return {
        "stages": dict(stages),
        "by_gold_format": {k: dict(v) for k, v in formats.items()},
        "best_observed_lines": best_lines,
        "read_calls": reads,
        "finish": dict(statuses),
        "last_rrf_top2_all": sum(
            n == p["required_lines"] for n, p in zip(fixed, per_question)
        ),
        "last_rrf_top2_lines": sum(fixed),
        "per_question": per_question,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=RAG_OUT)
    args = cli.parse_args()
    prepared = ROOT / "data/prepared"
    run = read(args.out / "run.json")
    if (
        run["corpus_sha256"]
        != hashlib.sha256((prepared / "rag_documents.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("Prepared corpus changed after retrieval")
    ids = read(FIXTURES / "rag-dev-ids.json")
    key = select_key(read(CATALOG), prepared, "dev", ids)
    qa, docs = corpus(prepared, "dev")
    cases = {i["question_id"]: i for i in key["items"]}
    summary = {"key_hash": check_key(key, qa, docs)["key_hash"], "arms": {}}
    questions = read(FIXTURES / "dialogues.json")
    inputs = {i: qa[i]["question"] for i in ids}
    if (
        run["inputs_sha256"]
        != hashlib.sha256(compact([ids, inputs, questions]).encode()).hexdigest()
    ):
        raise ValueError("Frozen questions differ from the run")
    expected = read(FIXTURES / "expectations.json")
    checks = read(FIXTURES / "rag-checks.json")
    legacy_excerpt = None
    if run.get("backend") == "hybrid" and "structure_index" not in run["stages"]:
        legacy = Index(list(docs.values()), run["config"]["retrieval"])
        positions = {d["document_id"]: i for i, d in enumerate(legacy.docs)}

        def legacy_excerpt(parent, start):
            return legacy.excerpt(positions[parent], start - 1)[1]

    for arm in run["config"]["arms"]:
        rows = list(lines(args.out / f"{arm}-dev.jsonl"))
        if [r["question_id"] for r in rows] != ids:
            raise ValueError("Incomplete or reordered Dev run")
        evaluated = [
            dev_case(r, cases[r["question_id"]], qa[r["question_id"]], docs)
            for r in rows
        ]
        diag = list(lines(args.out / f"{arm}-dialogues.jsonl"))
        if len(diag) != len(questions) or len(expected) != len(questions):
            raise ValueError("Incomplete dialogue run")
        thread, turns = {}, []
        for i, (r, question, spec) in enumerate(zip(diag, questions, expected), 1):
            if (r["question_id"], r["thread"], r["question"]) != (
                i,
                question["thread"],
                question["question"],
            ):
                raise ValueError("Dialogue input changed")
            observations = dialogue_checks(
                r, spec, checks.get(str(i), {}), thread.get(r["thread"])
            )
            turns.append(
                {"turn": i, "pass": all(observations.values()), "checks": observations}
            )
            thread[r["thread"]] = r
        summary["arms"][arm] = {
            "dev": aggregate(evaluated),
            "by_issuer": {
                c: aggregate([r for r in evaluated if r["company"] == c])
                for c in sorted({r["company"] for r in evaluated})
            },
            "per_question": evaluated,
            "dialogue_passed": sum(t["pass"] for t in turns),
            "dialogue_turns": turns,
            "retrieval_fingerprints": [
                digest([r["retrieved_document_ids"], r["contexts"]]) for r in rows
            ],
        }
        if run.get("backend") == "hybrid":
            summary["arms"][arm]["tool_comparison"] = paired_first_search(
                rows, cases, qa, docs
            )
            summary["arms"][arm]["availability"] = evidence_availability(
                rows, cases, docs, legacy_excerpt
            )
        elif arm == "catalog-first-turn":
            replay, attempted = unscoped_diagnostic(rows, run["config"], docs.values())
            diagnostic = [
                dev_case(r, cases[r["question_id"]], qa[r["question_id"]], docs)
                for r in replay
            ]
            summary["unscoped_diagnostic"] = {
                "attempted_ids": attempted,
                "whole_set": aggregate(diagnostic),
                "recovered_top5_ids": [
                    r["question_id"]
                    for r in diagnostic
                    if r["question_id"] in attempted and r["rank"]
                ],
                "recovered_all_lines_ids": [
                    r["question_id"]
                    for r in diagnostic
                    if r["question_id"] in attempted
                    and r["stage"] == "all_lines_delivered"
                ],
            }
        print(
            arm,
            summary["arms"][arm]["dev"],
            "dialogue",
            sum(t["pass"] for t in turns),
            "/",
            len(turns),
        )
    bare, follow = list(lines(args.out / "bare-issuer.jsonl"))
    summary["bare_issuer"] = {
        "requested_topic": bare["interpretation"].get("needs") == "topic"
        and not bare["contexts"],
        "provisional_hmm": all(
            r["interpretation"]["company"] == "HMM"
            and not r["interpretation"]["user_confirmed"]
            for r in (bare, follow)
        ),
        "followup_evidence": any(
            "1.84" in c["text"]
            and any(r["source_doc_id"] == 2001 for r in c["source_references"])
            for c in follow["contexts"]
        ),
    }
    (args.out / "rag-scores.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
