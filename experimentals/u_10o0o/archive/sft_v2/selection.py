"""Freeze the choice using only the diagnostic Dev, then compare that choice on independent filings."""
import argparse
import json
import zipfile
from collections import Counter

from compare import paired
from prepare import OUT, read, save_once, sha
from ratings import bank


ARMS = {"expanded180-step45": 0.0001, "low180-step45": 0.00005}


def predictions(stage):
    return {r["question_id"]: r for r in read(OUT / "restored" / (stage + ".predictions.json"))}


def diagnostic_record(stage, ids, grades):
    answers = predictions(stage)
    direct = []
    for q in ids:
        r = answers[q]
        label = grades[(q, r["answer_sha256"])]["key"]
        direct.append([q, r["answer_sha256"], label])
    assert [q for q, _, label in direct if label == "보류"] == [595]
    counts = Counter(label for _, _, label in direct)
    assert sum(counts.values()) == 54
    return {
        "full": counts["완전 충족"], "partial": counts["부분 충족"], "poor": counts["미흡"],
        "held": counts["보류"], "question_answer_grade_sha256": sha(json.dumps(direct, ensure_ascii=False).encode()),
    }


def main(confirm):
    with zipfile.ZipFile(OUT / "inputs-v2.zip") as archive:
        pools = json.loads(archive.read("pools.json"))
    diagnostic = pools["diagnostic31"] + pools["probe_dev"]
    grades = bank()
    counts = {stage: diagnostic_record(stage, diagnostic, grades) for stage in ARMS}
    chosen = min(ARMS, key=lambda stage: (-counts[stage]["full"], counts[stage]["poor"], ARMS[stage]))
    frozen = dict(chosen=chosen, learning_rates=ARMS, diagnostic=counts,
                  protocol_sha256=sha((OUT / "grading/panel-protocol.json").read_bytes()))
    path = OUT / "grading" / "candidate-by-diagnostic.json"
    if confirm:
        assert read(path) == frozen
    else:
        save_once(path, frozen)
        print("진단 Dev 선택", chosen, counts)
        return
    base = diagnostic_record("p0", diagnostic, grades)
    chosen_counts = counts[chosen]
    diagnostic_gain = (chosen_counts["full"], -chosen_counts["poor"]) > (base["full"], -base["poor"])
    base_answers = predictions("p0")
    candidate = predictions(chosen)
    general = {view: paired(base_answers, candidate, pools["general_dev"], grades, view)
               for view in ("key", "scope")}
    assert all(r["graded_pairs"] == 66 and r["ungraded"] == 0 for r in general.values())
    no_general_decline = general["key"]["candidate_full"] >= general["key"]["baseline_full"]
    decision = dict(diagnostic_choice=chosen, p0_diagnostic=base, candidate_diagnostic=chosen_counts,
                    diagnostic_improved=diagnostic_gain, independent_general66=general,
                    recommended_model=chosen if diagnostic_gain and no_general_decline else "p0")
    save_once(OUT / "grading" / "candidate-confirmation.json", decision)
    print("일반 Dev 확인", decision["recommended_model"], general["key"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true",
                        help="After fixing the candidate, require complete P0 and independent Dev reviews")
    main(parser.parse_args().confirm)
