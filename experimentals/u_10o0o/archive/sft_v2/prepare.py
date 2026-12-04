"""Prepare the personal P0 experiment from the local, pinned FinDart artifacts."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import hashlib
import json
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXP = ROOT / "data/experiments"
OUT = EXP / "sft_p0_v2"
PREPARED = ROOT / "data/prepared"
SEED = 20261203
BASE = EXP / "sft_p0_v1/findart-sft-20261203T081044118517Z"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save_once(path, data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    save_bytes_once(path, raw)


def save_bytes_once(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Frozen file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(raw)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise ValueError(f"Frozen file differs: {path}")
    finally:
        temp.unlink()


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Corpus:
    def __init__(self):
        self.qa = {r["question_id"]: r for r in rows(PREPARED / "qa_train_dev_candidates.jsonl")}
        self.docs = {r["document_id"]: r for r in rows(PREPARED / "rag_documents.jsonl")}
        # Merge all source IDs referring to an identical excerpt, including transitive links.
        parents = {}
        def root(x):
            while parents[x] != x:
                parents[x] = parents[parents[x]]
                x = parents[x]
            return x
        for d in self.docs.values():
            ids = [s["source_doc_id"] for s in d["source_references"]]
            for i in ids:
                parents.setdefault(i, i)
            reps = {root(i) for i in ids}
            for rep in reps:
                parents[rep] = min(reps)
        self.groups = {i: root(i) for i in parents}
        test = list(rows(PREPARED / "qa_test_candidates.jsonl"))
        self.protected = {self.groups[t["source_doc_id"]] for t in test}
        self.test_ids = {t["question_id"] for t in test}
        sets = ROOT / "configs/evaluation/v1/sets"
        assert self.test_ids == set(read(sets / "test.json"))
        team_ids = ROOT / "data/evaluation/sft-test-300-p0-verification-v1/verification-ids.json"
        if team_ids.is_file():
            assert set(read(team_ids)) <= self.test_ids
        self.protected.update(self.group(i) for i in read(sets / "calibration.json") if i in self.qa)
        self.seen = set()
        v3 = read(EXP / "sft_original_v3/manifest.json")
        for name, ids in v3["protected"].items():
            if isinstance(ids, list):
                self.note(ids)
        for f in sorted(EXP.glob("dev_*/run_settings.json")):
            self.note(read(f).get("question_ids", []))
        for f in sorted(EXP.rglob("*predictions*.jsonl")):
            if OUT not in f.parents and "test" not in str(f.relative_to(EXP)).lower():
                self.note(r.get("question_id") for r in rows(f))
        for f in ["sft_data_v1/errors_134.jsonl", "sft_original_v2/assessments.jsonl",
                  "sft_original_v2/citation_holdout_assessments.jsonl", "sft_original_v3/train_provenance.jsonl",
                  "sft_original_v3/dev_by_type.jsonl", "sft_original_v4_probe/candidates.jsonl",
                  "sft_rare_aug_v1/candidates.jsonl", "base_gpu_pilot48_v1/quality_labels.jsonl"]:
            self.note(r.get("question_id", r.get("parent_question_id")) for r in rows(EXP / f))

    def group(self, qid):
        return self.groups[self.qa[qid]["source_doc_id"]]

    def note(self, ids):
        self.seen.update(self.group(i) for i in ids if i in self.qa)

    def fresh(self):
        return sorted(q for q in self.qa if self.group(q) not in self.seen | self.protected)


def freeze_general(corpus):
    path = OUT / "general-dev-frozen.json"
    if path.exists():
        manifest = read(path)
        ids = manifest["question_ids"]
        groups = [corpus.group(q) for q in ids]
        assert len(ids) == len(set(groups)) == 66 and not set(groups) & corpus.protected
        assert groups == manifest["group_ids"]
        assert manifest["sha256_sorted_ids"] == sha(json.dumps(sorted(ids)).encode())
        return manifest
    pool = corpus.fresh()
    random.Random(SEED).shuffle(pool)
    ids, groups = [], set()
    for i in pool:
        group = corpus.group(i)
        if group not in groups:
            ids.append(i)
            groups.add(group)
        if len(ids) == 66:
            break
    assert len(ids) == len(groups) == 66
    manifest = {"seed": SEED, "method": "Shuffle eligible original question IDs; first question per distinct disclosure group, without using answers, grades or question text.",
                "eligible_questions": len(pool), "eligible_groups": len({corpus.group(i) for i in pool}),
                "question_ids": ids, "group_ids": [corpus.group(i) for i in ids],
                "sha256_sorted_ids": sha(json.dumps(sorted(ids)).encode())}
    save_once(OUT / "general-dev-frozen.json", manifest)
    return manifest


if __name__ == "__main__":
    c = Corpus()
    m = freeze_general(c)
    print(f"Frozen {len(m['question_ids'])} groups from {m['eligible_questions']} questions and {m['eligible_groups']} groups. {m['sha256_sorted_ids']}")
