"""Score the frozen dialogue turns after generation, separate from the official Dev key."""

import argparse
import json
import re
from pathlib import Path

from run import DEFAULT_OUT, FIXTURES, HERE, lines, read


def checks(row, expected, previous):
    p, answer, contexts = row["interpretation"], row["answer"], row["contexts"]
    cites = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    valid = all(1 <= n <= len(contexts) for n in cites)
    cited = {
        r["source_doc_id"]
        for n in cites
        if 1 <= n <= len(contexts)
        for r in contexts[n - 1]["source_references"]
    }
    refs = [r for c in contexts for r in c["source_references"]]
    tests = {
        "action": p["action"] == expected["action"],
        "company": p["company"] == expected["company"],
        "citation_indexes": valid,
    }
    if "confirmed" in expected:
        tests["confirmed"] = p["user_confirmed"] == expected["confirmed"]
    if "assumption" in expected:
        raw = expected["assumption"]
        tests["visible_assumption"] = (
            p.get("raw") == raw
            and not p["user_confirmed"]
            and raw in answer
            and expected["company"] in answer
            and bool(
                re.search(r"가정|추정|오타|오기|해석|전제|이해|의미|뜻하|보고", answer)
            )
        )
    if "source" in expected:
        tests["cited_source"] = expected["source"] in cited
    if "exclude_source" in expected:
        tests["old_source_removed"] = all(
            r["source_doc_id"] != expected["exclude_source"] for r in refs
        )
    if "exclude_company" in expected:
        tests["no_false_correction"] = all(
            r["company"] != expected["exclude_company"] for r in refs
        )
    if "facts" in expected:
        tests["answer_facts"] = all(
            re.search(pattern, answer) for pattern in expected["facts"]
        )
    if expected["action"] == "clarify":
        tests["asked_without_evidence"] = (
            not contexts
            and not row["retrieved_document_ids"]
            and "%" not in answer
            and bool(re.search(r"[?？]|알려|확인|말씀|어느|어떤", answer))
        )
    if expected["action"] == "redisplay":
        tests["reused_evidence"] = bool(
            previous
            and contexts
            and not row["planner"]
            and contexts == previous["contexts"]
        )
    return tests


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = cli.parse_args()
    questions, expected = (
        read(FIXTURES / "dialogues.json"),
        read(FIXTURES / "expectations.json"),
    )
    summary = {}
    for arm in read(HERE / "config.yaml")["arms"]:
        rows = list(lines(args.out / f"{arm}-dialogues.jsonl"))
        if not len(questions) == len(expected) == len(rows):
            raise ValueError("Incomplete dialogue run")
        by_thread, results = {}, []
        for i, (row, q, spec) in enumerate(zip(rows, questions, expected), 1):
            if (
                row["question"] != q["question"]
                or row["thread"] != q["thread"]
                or row["question_id"] != i
            ):
                raise ValueError(f"Dialogue turn {i} differs from the frozen input")
            tests = checks(row, spec, by_thread.get(q["thread"]))
            results.append(
                {
                    "turn": i,
                    "thread": q["thread"],
                    "pass": all(tests.values()),
                    "checks": tests,
                }
            )
            by_thread[q["thread"]] = row
        summary[arm] = {
            "passed": sum(x["pass"] for x in results),
            "total": len(results),
            "turns": results,
        }
        print(arm, summary[arm]["passed"], "/", len(results))
    (args.out / "dialogue-scores.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
