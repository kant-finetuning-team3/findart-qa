"""Summarize direct reviews of the nine augmented Train answers independently of Dev selection."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from prepare import EXP, HERE, OUT, read, rows, sha
from restore import atomic_json
from target_followup import STAGES


TARGETS = ("남음", "해소", "판정 보류")
WHOLE = ("완전 충족", "부분 충족", "미흡", "보류")
SOURCE = EXP / "sft_rare_aug_p0_v1"
LEDGER = HERE / "target-reviews.tsv"
FIELDS = ("example_id", "parent_question_id", "answer_sha256", "target_status", "whole", "reason")


def load_reviews(examples):
    if not LEDGER.exists():
        return {}
    result = {}
    with LEDGER.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        assert tuple(reader.fieldnames) == FIELDS
        for row in reader:
            example = examples[row["example_id"]]
            signature = (row["example_id"], row["answer_sha256"])
            assert int(row["parent_question_id"]) == example["parent_question_id"]
            assert signature not in result and len(signature[1]) == 64
            assert row["target_status"] in TARGETS and row["whole"] in WHOLE and row["reason"]
            assert row["whole"] != "완전 충족" or row["target_status"] == "해소"
            result[signature] = row
    return result


def summarize(complete):
    examples = {r["example_id"]: r for r in rows(SOURCE / "selected_candidates.jsonl")}
    original = {r["example_id"]: r for r in rows(SOURCE / "assessments.jsonl") if r["example_id"] in examples}
    assert len(examples) == len(original) == 9 and all(r["status"] == "재현" for r in original.values())
    reviews = load_reviews(examples)
    folder = OUT / "target-followup"
    measured = {}
    reference = {}
    for stage in STAGES:
        path = folder / (stage + ".json")
        if not path.is_file():
            continue
        result = read(path)
        assert result["stage"] == stage and len(result["gold"]) == 15 and len(result["predictions"]) == 9
        if stage == "p0":
            reference = {a["question_id"]: a for a in result["gold"]}
        assert len(reference) == 15
        totals, whole = Counter(), Counter()
        by_type = defaultdict(Counter)
        cases = {}
        for pred in result["predictions"]:
            q, digest = pred["question_id"], pred["answer_sha256"]
            assert sha(pred["answer"].encode()) == digest and q not in cases
            review = reviews.get((q, digest))
            if review is None:
                continue
            status = review["target_status"]
            if digest == original[q]["answer_sha256"]:
                assert status == "남음"
            totals[status] += 1
            whole[review["whole"]] += 1
            by_type[examples[q]["target_error"]][status] += 1
            cases[q] = {k: review[k] for k in ("answer_sha256", "target_status", "whole", "reason")}
        nll = {}
        for group, is_augmented in (("revised6", False), ("augmented9", True)):
            selected = [a for a in result["gold"] if (a["question_id"] in examples) == is_augmented]
            assert len(selected) == (9 if is_augmented else 6)
            for a in selected:
                base = reference[a["question_id"]]
                assert (a["teacher_sha256"], a["n_tokens"]) == (base["teacher_sha256"], base["n_tokens"])
            tokens = sum(a["n_tokens"] for a in selected)
            nll[group] = dict(tokens=tokens, weighted_nll=sum(a["n_tokens"] * a["mean_nll"] for a in selected)/tokens,
                              lower_than_p0=sum(a["mean_nll"] < reference[a["question_id"]]["mean_nll"] for a in selected))
        measured[stage] = dict(graded=len(cases), target=totals, whole=whole, by_type=by_type,
                               cases=cases, gold=nll, sentinel_sha256=result["sentinel"]["answer_sha256"])
        if stage == "p0":
            measured[stage]["prior_exact_replay"] = sum(result["original_replay"].values())
    if complete:
        assert len(measured) == len(STAGES) and all(s["graded"] == 9 for s in measured.values())
    if measured:
        atomic_json(folder / "target-comparison.json", measured)
    for stage, summary in measured.items():
        print(stage, summary["graded"], dict(summary["target"]), dict(summary["whole"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true", help="Require all seven stages and all direct reviews")
    summarize(parser.parse_args().complete)
