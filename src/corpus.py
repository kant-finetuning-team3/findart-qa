"""Shared FinDart corpus loading, disclosure-group clustering, and leakage checks."""

from dataclasses import dataclass
from pathlib import Path

from src.evaluation import (
    ROOT,
    candidate_questions,
    corpus,
    default_ids,
    require,
)


def disclosure_groups(docs):
    """Map each source_doc_id to the minimum source_doc_id sharing any excerpt text."""
    parents = {}

    def find_root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for doc in docs.values():
        source_ids = [ref["source_doc_id"] for ref in doc["source_references"]]
        for source_id in source_ids:
            parents.setdefault(source_id, source_id)
        roots = {find_root(source_id) for source_id in source_ids}
        merged = min(roots)
        for root_id in roots:
            parents[root_id] = merged

    return {source_id: find_root(source_id) for source_id in parents}


@dataclass(frozen=True)
class IsolatedCorpus:
    """Train/Dev candidate pool paired with transitive Test/calibration disclosure isolation."""

    qa: dict
    docs: dict
    groups: dict
    test_ids: frozenset
    protected_groups: frozenset

    def group(self, question_id):
        """Return the disclosure group ID for a Train/Dev question."""
        return self.groups[self.qa[question_id]["source_doc_id"]]

    def assert_no_leakage(self, train_ids, dev_ids=()):
        """Verify disjoint question IDs, disjoint disclosure groups, and zero Test leakage."""
        train_set = set(train_ids)
        dev_set = set(dev_ids)
        require(train_set.isdisjoint(dev_set), "Train and Dev question IDs overlap")
        require(
            train_set.isdisjoint(self.test_ids), "Train overlaps protected Test IDs"
        )
        require(dev_set.isdisjoint(self.test_ids), "Dev overlaps protected Test IDs")

        missing = (train_set | dev_set) - self.qa.keys()
        require(
            not missing,
            f"Question IDs missing from Train/Dev pool: {sorted(missing)[:5]}",
        )

        train_groups = {self.group(qid) for qid in train_set}
        dev_groups = {self.group(qid) for qid in dev_set}
        require(
            train_groups.isdisjoint(dev_groups), "Train and Dev share disclosure groups"
        )
        require(
            train_groups.isdisjoint(self.protected_groups),
            "Train overlaps protected groups",
        )
        require(
            dev_groups.isdisjoint(self.protected_groups),
            "Dev overlaps protected groups",
        )

    def eligible_ids(self, excluded_groups=()):
        """Return sorted Train/Dev question IDs outside protected and excluded groups."""
        blocked = self.protected_groups | set(excluded_groups)
        return sorted(qid for qid in self.qa if self.group(qid) not in blocked)


def load_train_dev_corpus(prepared=ROOT / "data/prepared", include_calibration=True):
    """Load verified Train/Dev corpus and compute protected Test/calibration disclosure groups."""
    prepared = Path(prepared)
    qa, docs = corpus(prepared, "dev")
    test_qa = candidate_questions(prepared, "test")
    groups = disclosure_groups(docs)

    test_ids = frozenset(test_qa.keys())
    protected = {groups[row["source_doc_id"]] for row in test_qa.values()}
    if include_calibration:
        protected |= {
            groups[qa[qid]["source_doc_id"]]
            for qid in default_ids("calibration")
            if qid in qa
        }

    return IsolatedCorpus(
        qa=qa,
        docs=docs,
        groups=groups,
        test_ids=test_ids,
        protected_groups=frozenset(protected),
    )
