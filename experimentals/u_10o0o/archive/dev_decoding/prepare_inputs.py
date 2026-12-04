"""Pack the saved Dev inputs and sampling outputs for the VS Code Colab kernel."""

from pathlib import Path
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from src.evaluation import check_key, corpus, load, require, rows, save_new, unique


def save_if_new(path, value):
    try:
        save_new(path, value)
    except FileExistsError:
        require(load(path) == value, f"Existing file has different contents: {path}")


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    previous = yaml.safe_load(
        (HERE.parent / "base_model_call/config.yaml").read_text(encoding="utf-8")
    )
    require(config["source_study"] == previous["study"], "Unexpected sampling study")
    experiments = ROOT / "data/experiments"
    source = experiments / config["source_study"]
    metadata = load(source / "run_metadata.json")
    ids = previous["sample"]["tune"]
    require(
        len(ids) == len(set(ids)) == 20, "Expected the 20 fixed personal Dev questions"
    )
    qa, documents = corpus(ROOT / "data/prepared", "dev")
    questions = []
    for qid in ids:
        row = qa[qid]
        (doc_id,) = row["expected_document_ids"]
        questions.append(
            {
                "question_id": qid,
                "question": row["question"],
                "document_id": doc_id,
                "context": documents[doc_id]["text"],
            }
        )

    original = list(rows(source / "predictions.jsonl"))
    sampled, source_runs = [], {}
    for prompt_id, run in config["sampling_runs"].items():
        meta = metadata["runs"][run]
        require(
            meta["question_ids"] == ids
            and meta["model"] == previous["model"]
            and meta["model_commit"] == meta["revision"] == previous["revision"]
            and meta["generation"] == previous["settings"]
            and meta["system_prompt"] == previous["prompts"][prompt_id],
            f"Run settings differ: {run}",
        )
        history = unique((r for r in original if r["run"] == run), "question_id")
        require(history.keys() == set(ids), f"Sampling IDs differ: {run}")
        for q in questions:
            answer = history[q["question_id"]]
            require(
                answer["status"] == "ok"
                and answer["answer"].strip()
                and answer["question"] == q["question"]
                and answer["document_ids"] == [q["document_id"]]
                and answer["context_sha256"] == q["document_id"],
                f"Sampling record differs: {run}/{q['question_id']}",
            )
            sampled.append(answer)
        source_runs[prompt_id] = meta

    packet = {
        "config": config,
        "questions": questions,
        "sampling": sampled,
        "source_runs": source_runs,
        "source_versions": metadata["library_versions"],
    }
    calibration = load(ROOT / "configs/evaluation/v1/calibration.json")
    key_items = unique(calibration["items"], "question_id")
    dev_key = {
        "version": calibration["version"] + "-dev20",
        "split": "dev",
        "items": [key_items[qid] for qid in ids],
    }
    check_key(dev_key, qa, documents)
    destination = experiments / "dev_decoding"
    for name, value in [
        ("dev20_inputs.json", packet),
        ("dev20_key.draft.json", dev_key),
    ]:
        save_if_new(destination / name, value)
    print(
        f"{destination} · {len(questions)} questions, {len(sampled)} saved predictions"
    )


if __name__ == "__main__":
    main()
