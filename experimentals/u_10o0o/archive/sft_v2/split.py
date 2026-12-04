"""Freeze the discovery Train/Dev split and select additional original questions."""
import csv
from collections import Counter, defaultdict
import random
import re
from prepare import Corpus, EXP, HERE, OUT, SEED, freeze_general, read, rows, save_once, sha


def split_probe(corpus):
    ledger = list(csv.DictReader((HERE / "probe-review.tsv").open(), delimiter="\t"))
    candidates = {r["question_id"]: r for r in rows(EXP / "sft_original_v4_probe/candidates.jsonl")}
    predictions = {r["question_id"]: r for r in rows(EXP / "sft_original_v4_probe/predictions.jsonl")}
    assert len(ledger) == len(candidates) == 58
    by_group = defaultdict(list)
    features = {}
    observed = []
    for r in ledger:
        q = int(r["question_id"])
        row = candidates[q]
        assert row["group"] == corpus.group(q)
        by_group[corpus.group(q)].append(q)
        tags = list(filter(None, r["관찰 오류"].split(",")))
        cls = r["질문 기준"]
        assert bool(tags) == (cls != "완전 충족")
        primary = tags[0] if tags else "정상 대조"
        features[q] = ["grade/" + cls, "primary/" + primary, "target/" + row["target"], *["tag/" + t for t in tags]]
        observed.append(dict(question_id=q, group=corpus.group(q), planned=row["target"], primary=primary,
                             errors=tags, task_grade=cls, rubric_grade=r["키 기준"], rationale=r["근거"],
                             answer_sha256=sha(predictions[q]["answer"].encode())))
    assert set(features) == set(candidates) == set(predictions)
    save_once(OUT / "probe-assessments.json", observed)
    total = Counter(f for fs in features.values() for f in fs)
    target = {f: 23 * n / 58 for f, n in total.items()}
    groups = sorted(by_group)
    rng = random.Random(SEED)
    best = None
    # A fixed-size document split, minimizing errors in grade, target and observed tag counts.
    for _ in range(9000):
        rng.shuffle(groups)
        ids = []
        for g in groups:
            if len(ids) + len(by_group[g]) <= 23:
                ids.extend(by_group[g])
            if len(ids) == 23:
                break
        counts = Counter(f for q in ids for f in features[q])
        cost = sum((counts[f] - v) ** 2 / max(1, v) for f,v in target.items())
        candidate = (round(cost, 10), sorted(ids))
        if best is None or candidate < best:
            best = candidate
    dev = best[1]
    train = sorted(set(features) - set(dev))
    assert not {corpus.group(i) for i in train} & {corpus.group(i) for i in dev}
    return train, dev


PERIOD = re.compile(r"증감|전기.{0,6}대비|전년.{0,8}대비|감소.{0,8}증가|증가.{0,8}감소|흑자.{0,5}전환|증가율|감소율")
ITEMS = re.compile(r"모두|각각|나열|열거|목록|명단|어느|어떤 항목|누구|포함되는")


def select_additional(corpus, blind):
    rng = random.Random(SEED + 11)
    groups = {corpus.group(i) for i in blind}
    official = {r["question_id"]: r for r in read(HERE.parents[3] / "configs/evaluation/v1/answer-key.json")["items"]}
    pool = corpus.fresh()
    rng.shuffle(pool)
    selected = []
    for label, quota in [("기간·대상과 증감", 38), ("요청 항목·명단", 33), ("기타 원문 대조", 18)]:
        for q in pool:
            group = corpus.group(q)
            if group in groups:
                continue
            question = corpus.qa[q]["question"]
            facts = official[q]["facts"]
            if label == "기간·대상과 증감":
                accept = bool(PERIOD.search(question) and any(re.search(r"\d",f["expect"]) for f in facts))
            elif label == "요청 항목·명단":
                accept = bool(ITEMS.search(question) and not PERIOD.search(question))
            else:
                accept = not PERIOD.search(question) and not ITEMS.search(question)
            if not accept or not official[q]["evidence_lines"]:
                continue
            groups.add(group)
            selected.append(dict(question_id=q, group=group, selection=label))
            quota -= 1
            if not quota:
                break
        assert quota == 0
    return selected


if __name__ == "__main__":
    corpus = Corpus()
    natural = freeze_general(corpus)["question_ids"]
    train, diagnostic = split_probe(corpus)
    frozen = OUT / "split.json"
    extra = read(frozen)["additional_train"] if frozen.exists() else select_additional(corpus, natural)
    assert all(r["group"] == corpus.group(r["question_id"]) for r in extra)
    split = dict(probe_train=train, probe_dev=diagnostic, additional_train=extra, general_dev=natural)
    save_once(OUT / "split.json", split)
    print("Original probe", len(train), len(diagnostic), "new originals", len(extra), "general Dev", len(natural))
