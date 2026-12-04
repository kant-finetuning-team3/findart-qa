"""FinDart 공용 코퍼스 로딩, 공시 그룹 클러스터링 및 데이터 누수 검증 모듈."""

from dataclasses import dataclass
from pathlib import Path

from src.evaluation.catalog import candidate_questions, corpus, default_ids
from src.evaluation.constants import ROOT
from src.evaluation.io import require


def disclosure_groups(docs):
    """동일 발췌 지문을 공유하는 source_doc_id들을 가장 작은 대표 ID로 묶는다."""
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
    """전이적 Test·보정 공시 격리가 적용된 Train/Dev 후보 코퍼스."""

    qa: dict
    docs: dict
    groups: dict
    test_ids: frozenset
    protected_groups: frozenset

    def group(self, question_id):
        """Train/Dev 문항의 공시 전이 그룹 ID를 반환한다."""
        return self.groups[self.qa[question_id]["source_doc_id"]]

    def assert_no_leakage(self, train_ids, dev_ids=()):
        """문항 ID 중복, 공시 그룹 중복 및 Test 풀 누수가 없음을 검증한다."""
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
        """보호 그룹 및 제외 그룹을 뺀 사용 가능 Train/Dev 문항 ID를 정렬해 반환한다."""
        blocked = self.protected_groups | set(excluded_groups)
        return sorted(qid for qid in self.qa if self.group(qid) not in blocked)


def load_train_dev_corpus(prepared=ROOT / "data/prepared", include_calibration=True):
    """해시 검증된 Train/Dev 코퍼스를 읽고 보호 대상 Test·보정 공시 그룹을 계산한다."""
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
