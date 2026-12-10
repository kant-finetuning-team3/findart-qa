"""Score the four frozen-candidate selection conditions with the repository Dev evidence-line key."""

import argparse
import json
from collections import Counter
from pathlib import Path

from score_retrieval import CATALOG, aggregate, check_key, corpus, dev_case, select_key
from models import compact
from selection_eval import ARM, CONDITIONS, OUT, RAG_OUT, URL, digest, request_for
from run import FIXTURES, HERE, ROOT, lines, read


def best_available(item, case, both):
    gold = set(case["evidence_lines"])
    excluded = set() if both else {c["source_id"] for c in item["alternates"]}
    return max(
        (
            len(gold.intersection(h["full_source_lines"]))
            for sid, h in item["known"].items()
            if sid not in excluded and h["document_id"] == case["document_id"]
        ),
        default=0,
    )


def complete(rows):
    return {
        r["question_id"] for r in rows if r["delivered_lines"] == r["required_lines"]
    }


def check_selection(row, item, cfg, mode, docs):
    if item["body"]:
        request, _ = request_for(item, mode)
        signature = digest(compact(["rag-tools", URL, request, None]).encode())
        if not row["calls"] or row["calls"][0]["id"] != signature:
            raise ValueError(
                "Result does not belong to this frozen selection condition"
            )
    elif row["calls"] or row["ids"]:
        raise ValueError(
            "A clarification before search cannot have a selection call or sources"
        )
    alt = {card["source_id"] for card in item["alternates"]}
    picked = [item["known"][sid] for sid in row["ids"]]
    if (
        row["retrieved_document_ids"] != item["retrieved_document_ids"]
        or row["contexts"] != picked
        or len(picked) > cfg["context_documents"]
        or len({p["document_id"] for p in picked}) != len(picked)
    ):
        raise ValueError(
            "Selected excerpts differ from the observed results or exceed the source budget"
        )
    for hit in picked:
        raw = docs[hit["document_id"]]["text"].splitlines()
        if len(hit["text"]) > cfg["chars_per_document"] or any(
            not 1 <= n <= len(raw) or raw[n - 1].strip() not in hit["text"]
            for n in hit["full_source_lines"]
        ):
            raise ValueError(
                "Selected excerpt exceeds the character budget or loses its original source position"
            )
    used_alt = bool(set(row["ids"]) & alt)
    if used_alt and mode in ("control", "selection"):
        raise ValueError("An unoffered alternate was selected")
    return used_alt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--source", type=Path, default=RAG_OUT)
    cli.add_argument(
        "--previous", type=Path, default=ROOT / "data/experiments/issuer-rag-hybrid-v4"
    )
    args = cli.parse_args()
    prepared = ROOT / "data/prepared"
    ids = read(FIXTURES / "rag-dev-ids.json")
    qa, docs = corpus(prepared, "dev")
    key = select_key(read(CATALOG), prepared, "dev", ids)
    key_hash = check_key(key, qa, docs)["key_hash"]
    cases = {r["question_id"]: r for r in key["items"]}
    source = args.source / (ARM + "-dev.jsonl")
    frozen_path = args.out / "frozen.jsonl"
    manifest = read(args.out / "frozen-manifest.json")
    if (
        manifest["source_traces"] != digest(source.read_bytes())
        or manifest["frozen"] != digest(frozen_path.read_bytes())
        or manifest["source_run"] != digest((args.source / "run.json").read_bytes())
    ):
        raise ValueError("Source run does not match the frozen candidate inputs")
    frozen = list(lines(frozen_path))
    if [i["question_id"] for i in frozen] != ids:
        raise ValueError("Frozen question set or order differs from the scoring set")
    cfg = read(args.source / "run.json")
    if cfg["corpus_sha256"] != digest((prepared / "rag_documents.jsonl").read_bytes()):
        raise ValueError("Corpus changed since retrieval")

    def score(rows, expected_ids):
        if [r["question_id"] for r in rows] != expected_ids or any(
            r["status"] != "ok"
            and not (r["status"] == "error" and r.get("decision") == "output_limit")
            for r in rows
        ):
            raise ValueError(
                "Missing result or unaccounted execution failure in the frozen Dev set"
            )
        return [
            dev_case(r, cases[r["question_id"]], qa[r["question_id"]], docs)
            for r in rows
        ]

    baseline_rows = list(lines(source))
    baseline = score(baseline_rows, ids)
    fixed_input_tokens = sum(
        c["usage"]["input_tokens"]
        for row in baseline_rows
        for c in (row.get("planner") or {}).get("calls", [])[:-1]
    )
    previous = None
    if args.previous.exists():
        before = read(args.previous / "run.json")
        if any(
            before[k] != cfg[k] for k in ("inputs_sha256", "corpus_sha256", "dense")
        ):
            raise ValueError(
                "Earlier RRF run uses a different corpus, vector index or inputs"
            )
        previous = score(list(lines(args.previous / (ARM + "-dev.jsonl"))), ids)
    scores = {"structure_v5": baseline}
    if previous is not None:
        scores["previous_rrf"] = previous
    result = {
        "key_hash": key_hash,
        "modes": {},
        "candidate_ceiling": {},
        "frozen_input_sha256": manifest["frozen"],
        "fixed_prefix_input_tokens": fixed_input_tokens,
    }
    ceilings = {}
    for mode, both in (("structure", False), ("both", True)):
        best = [best_available(i, cases[i["question_id"]], both) for i in frozen]
        ceilings[mode] = best
        result["candidate_ceiling"][mode] = {
            "complete": sum(n == r["required_lines"] for r, n in zip(baseline, best)),
            "lines": sum(best),
        }
    results_by_mode = {}
    for mode in CONDITIONS:
        rows = list(lines(args.out / (mode + ".jsonl")))
        scores[mode] = score(rows, ids)
        results_by_mode[mode] = rows
        uses, repairs, num_calls, input_tokens, output_tokens = 0, 0, 0, 0, 0
        decisions = Counter()
        for row, item in zip(rows, frozen, strict=True):
            uses += check_selection(row, item, cfg["config"]["retrieval"], mode, docs)
            repairs += len(row["calls"]) > 1
            num_calls += len(row["calls"])
            decisions[row["decision"]] += 1
            for c in row["calls"]:
                input_tokens += c["usage"]["input_tokens"]
                output_tokens += c["usage"]["output_tokens"]
        result["modes"][mode] = {
            "dev": aggregate(scores[mode]),
            "selected_alternative_questions": uses,
            "repairs": repairs,
            "calls": num_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "decisions": dict(decisions),
            "pipeline_input_tokens": fixed_input_tokens + input_tokens,
        }
    for mode, items in scores.items():
        if mode in CONDITIONS:
            now = complete(items)
            for ref in ("control", "structure_v5"):
                old = complete(scores[ref])
                result["modes"][mode]["vs_" + ref] = {
                    "gains": sorted(now - old),
                    "losses": sorted(old - now),
                }
    per_question = []
    for j, i in enumerate(frozen):
        qid = i["question_id"]
        required = len(cases[qid]["evidence_lines"])
        row = {
            "question_id": qid,
            "required_lines": required,
            "actual_lines": {
                mode: values[j]["delivered_lines"] for mode, values in scores.items()
            },
            "best_available": {k: values[j] for k, values in ceilings.items()},
        }
        if (
            previous is not None
            and previous[j]["delivered_lines"] == required
            and baseline[j]["delivered_lines"] < required
        ):
            row["previous_only_group"] = (
                "selection" if ceilings["structure"][j] == required else "excerpt"
            )
        for mode, records in results_by_mode.items():
            row.setdefault("decision", {})[mode] = records[j]["decision"]
        per_question.append(row)
    result["per_question"] = per_question
    for name in ("selection", "excerpt"):
        group = [r for r in per_question if r.get("previous_only_group") == name]
        if not group:
            continue
        result.setdefault("previous_only", {})[name] = {
            "ids": [r["question_id"] for r in group],
            "complete": {
                mode: [
                    r["question_id"]
                    for r in group
                    if r["actual_lines"][mode] == r["required_lines"]
                ]
                for mode in CONDITIONS
            },
            "offered_complete": {
                mode: [
                    r["question_id"]
                    for r in group
                    if r["best_available"][mode] == r["required_lines"]
                ]
                for mode in ceilings
            },
        }
    repeat_modes = [
        m for m in CONDITIONS if (args.out / ("repeat-" + m + ".jsonl")).exists()
    ]
    if repeat_modes and len(repeat_modes) != len(CONDITIONS):
        raise ValueError(
            "Repeat results are incomplete; finish all four conditions before scoring"
        )
    repeated_ids = None
    for mode in repeat_modes:
        path = args.out / ("repeat-" + mode + ".jsonl")
        rows = list(lines(path))
        if repeated_ids is None:
            repeated_ids = [r["question_id"] for r in rows]
            if len(repeated_ids) != len(set(repeated_ids)) or not set(
                repeated_ids
            ).issubset(ids):
                raise ValueError("Repeat must contain distinct frozen Dev questions")
        evaluated = score(rows, repeated_ids)
        for row in rows:
            j = ids.index(row["question_id"])
            check_selection(row, frozen[j], cfg["config"]["retrieval"], mode, docs)
            first, second = results_by_mode[mode][j]["calls"], row["calls"]
            if first and (
                not second
                or first[0]["id"] != second[0]["id"]
                or {c["response_id"] for c in first}
                & {c["response_id"] for c in second}
            ):
                raise ValueError(
                    "Repeat needs identical first requests and independently issued responses"
                )
        result.setdefault("repeat", {})[mode] = {
            "dev": aggregate(evaluated),
            "complete_ids": sorted(complete(evaluated)),
            "per_question": evaluated,
        }
    dest = args.out / "selection-scores.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temp.replace(dest)
    for mode, met in result["modes"].items():
        print(
            mode,
            met["dev"]["all_lines"],
            met["dev"]["delivered_lines"],
            met["input_tokens"],
        )
    print(
        "candidate ceilings",
        result["candidate_ceiling"],
        "previous-only groups",
        result.get("previous_only", {}),
    )


if __name__ == "__main__":
    main()
