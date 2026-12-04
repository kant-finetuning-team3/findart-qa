"""Compare fixed SFT arms on the same questions and describe the frozen split by type."""
from collections import Counter, defaultdict
import csv
import json
import zipfile
from statistics import median

from compare import paired
from prepare import HERE, OUT, read
from ratings import bank
from restore import atomic_json
from split import ITEMS, PERIOD


CONTRASTS = [
    ("history-e1", "history-e2"),
    ("original47-step12", "corrected47-step12"),
    ("scope47-step12", "corrected47-step12"),
    ("corrected47-step12", "corrected56-step12"),
    ("corrected47-step12", "corrected56-step14"),
    ("corrected56-step12", "corrected56-step14"),
    ("corrected56-step12", "expanded180-step12"),
    ("corrected56-step14", "expanded180-step45"),
    ("expanded180-step12", "expanded180-step45"),
    ("low180-step12", "low180-step45"),
    ("expanded180-step12", "low180-step12"),
    ("expanded180-step45", "low180-step45"),
]

TRAIN_SUBSETS = {"clean47", "augmented9", "probe_train", "extra89"}


def split_counts(keys):
    buckets = defaultdict(Counter)
    for row in keys.values():
        question = row["question"]
        if PERIOD.search(question):
            family = "기간·대상과 증감"
        elif ITEMS.search(question):
            family = "요청 항목·명단"
        else:
            family = "기타 원문 표현"
        side = "train" if row["subset"] in TRAIN_SUBSETS else "dev"
        buckets[family][side] += 1
    return {family: dict(counts) for family, counts in buckets.items()}


def checkpoint_exposure(observations, keys):
    steps = defaultdict(dict)
    for row in observations["loss"]:
        steps[row["stage"]][row["step"]] = row
    result = {}
    for checkpoint in observations["checkpoint"]:
        stage = checkpoint["stage"]
        stop = checkpoint["step"]
        through_step = [steps[stage][step] for step in range(1, stop + 1)]
        ids = [q for row in through_step for q in row["example_ids"]]
        assert len(ids) == len(set(ids)) == checkpoint["examples_seen"]
        assert through_step[-1]["cumulative_target_tokens"] == checkpoint["supervised_tokens_seen"]
        result[f"{stage}-step{stop:02d}"] = {
            "learning_rate": checkpoint["learning_rate"],
            "examples": len(ids),
            "target_tokens": checkpoint["supervised_tokens_seen"],
            "by_subset": dict(Counter(keys[q]["subset"] for q in ids)),
            "ordered_question_ids": ids,
            "mean_optimizer_step_loss": sum(row["loss"] for row in through_step) / stop,
        }
    for left, right in [("original47", "corrected47"), ("scope47", "corrected47"), ("expanded180", "low180")]:
        for stop in (12, 45):
            a = result.get(f"{left}-step{stop:02d}")
            b = result.get(f"{right}-step{stop:02d}")
            if a and b:
                assert a["ordered_question_ids"] == b["ordered_question_ids"], (left, right, stop)
    return result


def additional_yield(keys, base, grades):
    ledger = HERE / "additional-p0-review.tsv"
    counts = defaultdict(Counter)
    checked = set()
    if ledger.is_file():
        with ledger.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                q = int(row["question_id"])
                label = row["observed"]
                assert q not in checked and keys[q]["subset"] == "extra89"
                assert row["selection"] == keys[q]["ability"]
                assert row["answer_sha256"] == base[q]["answer_sha256"]
                normal = grades[q, row["answer_sha256"]]["scope"] == "완전 충족"
                assert normal == (label == "정상 대조")
                allowed = ("정상 대조", "대조 문항 오류") if row["selection"] == "기타 원문 대조" else ("정상 대조", "표적 재현", "다른 오류")
                assert label in allowed
                checked.add(q)
                counts[row["selection"]][label] += 1
    expected = Counter(k["ability"] for k in keys.values() if k["subset"] == "extra89")
    return {name: {"planned": n, "graded": sum(counts[name].values()), "observed": dict(counts[name])}
            for name, n in sorted(expected.items())}


def generation_lengths(records, ids):
    panel = [records[q] for q in ids if q in records]
    numeric = [r for r in panel if isinstance(r.get("generated_tokens"), int)]
    lengths = [r["generated_tokens"] for r in numeric]
    capped = [r["question_id"] for r in numeric if r["finish_reason"] == "length"]
    return dict(expected=len(ids), measured=len(numeric), median_tokens=median(lengths) if lengths else None,
                length_limited_ids=capped, length_limited=len(capped))


def main():
    folder = OUT / "restored"
    keys = {row["question_id"]: row for row in read(OUT / "evaluation-key.json")}
    grades = bank()
    stages = {
        p.name.removesuffix(".predictions.json"): {r["question_id"]: r for r in read(p)}
        for p in folder.glob("*.predictions.json")
    }
    with zipfile.ZipFile(OUT / "inputs-v2.zip") as archive:
        pools = json.loads(archive.read("pools.json"))
        legacy = json.loads(archive.read("legacy-teachers.json"))
        scoped = json.loads(archive.read("teachers.json"))
    with (HERE / "key-aligned.tsv").open() as stream:
        revised = {**scoped, **{r["question_id"]: r["answer"] for r in csv.DictReader(stream, delimiter="\t")}}
    original = [q for q in pools["clean47"] if q != 3117]
    diagnostic = pools["diagnostic31"] + pools["probe_dev"]
    panels = {
        "original_train46": original,
        "edited_train": [q for q in original if legacy[str(q)] != revised[str(q)]],
        "unedited_train": [q for q in original if legacy[str(q)] == revised[str(q)]],
        "diagnostic54": diagnostic,
        "general66": pools["general_dev"],
    }
    comparisons = {}
    for first, second in CONTRASTS:
        if first not in stages or second not in stages:
            continue
        left, right = stages[first], stages[second]
        comparisons[first + " → " + second] = {
            name: {view: paired(left, right, ids, grades, view) for view in ("key", "scope")}
            for name, ids in panels.items()
            if any(q in left and q in right for q in ids)
        }

    ability_groups = defaultdict(list)
    for q in diagnostic:
        ability_groups[keys[q]["ability"]].append(q)
    by_ability = {}
    if "p0" in stages:
        for stage, records in stages.items():
            by_ability[stage] = {
                ability: {view: paired(stages["p0"], records, ids, grades, view) for view in ("key", "scope")}
                for ability, ids in sorted(ability_groups.items())
            }

    output = {
        "additional_originals_vs_p0": additional_yield(keys, stages.get("p0", {}), grades),
        "generation_lengths": {stage: {name: generation_lengths(records, panels[name])
                                       for name in ("original_train46", "diagnostic54", "general66")}
                               for stage, records in stages.items()},
        "checkpoint_exposure": checkpoint_exposure(read(folder / "observations.json"), keys),
        "question_pattern_counts": split_counts(keys),
        "diagnostic_ability_ids": dict(sorted(ability_groups.items())),
        "edited_original_ids": panels["edited_train"],
        "paired_arm_contrasts": comparisons,
        "diagnostic_by_ability_vs_p0": by_ability,
    }
    atomic_json(folder / "arm-comparisons.json", output)
    print(len(comparisons), "available arm contrasts;", len(by_ability), "stages")


if __name__ == "__main__":
    main()
