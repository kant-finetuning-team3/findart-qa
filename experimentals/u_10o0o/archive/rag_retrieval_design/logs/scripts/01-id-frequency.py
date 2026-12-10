import json
import hashlib
import statistics
from collections import Counter, defaultdict
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(
    description="Profile FinDart inputs prepared by scripts/prepare_findart.py"
)
parser.add_argument(
    "data_dir",
    type=Path,
    nargs="?",
    default=Path("data"),
    help="directory containing raw/ and prepared/ (default: data/)",
)
root = parser.parse_args().data_dir


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def emit(**fields):
    for name, value in fields.items():
        print(name, json.dumps(value, ensure_ascii=False, default=str))


docs = {d["document_id"]: d for d in jsonl(root / "prepared/rag_documents.jsonl")}

by_source = defaultdict(list)
for h, d in docs.items():
    for ref in d["source_references"]:
        by_source[ref["source_doc_id"]].append((h, ref["company"], ref["doc_type"]))
h_source = Counter()
h_parent = Counter()
qids = []
seq_src = []
source_minmax = defaultdict(list)
raw_sigs = defaultdict(set)
digest = hashlib.sha256()
with (root / "raw/data.jsonl").open("rb") as stream:
    for line in stream:
        digest.update(line)
        row = json.loads(line)
        s = row["doc_id"]
        h = hashlib.sha256(row["context"].encode()).hexdigest()
        q = row["id"]
        raw_sigs[s].add((h, row["company"], row["doc_type"]))
        h_source[s] += 1
        h_parent[h] += 1
        qids.append(q)
        seq_src.append(s)
        source_minmax[s].append(q)
assert set(raw_sigs) == set(by_source)
assert all(raw_sigs[s] == set(by_source[s]) for s in by_source)
assert all(
    h == hashlib.sha256(d["text"].encode()).hexdigest() and len(h) == 64 for h, d in docs.items()
)
qfreqs = list(h_source.values())
pfx = defaultdict(list)
for s, entries in by_source.items():
    pfx[s // 1000].append(s)
suffix = Counter(s % 1000 for s in by_source)
allq = set(qids)
h_counts = Counter(len(d["source_references"]) for d in docs.values())


def source_row(s):
    refs = by_source[s]
    return (s, h_source[s], [(h[:12], c, t) for h, c, t in refs])


def hrow(h):
    refs = docs[h]["source_references"]
    return (
        h[:12],
        h_parent[h],
        len(refs),
        [r["source_doc_id"] for r in refs],
        sorted({r["company"] for r in refs}),
        sorted({r["doc_type"] for r in refs}),
    )


emit(
    raw_sha=digest.hexdigest(),
    qa=[
        len(qids),
        len(allq),
        min(qids),
        max(qids),
        sum(a + 1 != b for a, b in zip(qids, qids[1:])),
    ],
    source=[len(by_source), min(by_source), max(by_source)],
    canonical=[len(docs), h_counts],
    source_to_parent_counts=Counter(len({r[0] for r in entries}) for entries in by_source.values()),
    countfreq_sources=[
        min(qfreqs),
        statistics.median(qfreqs),
        statistics.quantiles(qfreqs, n=10, method="inclusive")[-1],
        max(qfreqs),
        sum(n == 1 for n in qfreqs),
        sum(n >= 30 for n in qfreqs),
    ],
    top_source=[source_row(s) for s in sorted(h_source, key=lambda s: (-h_source[s], s))[:10]],
    top_parent=[hrow(h) for h in sorted(h_parent, key=lambda h: (-h_parent[h], h))[:6]],
    duplicate_example=[
        hrow(h) for h in sorted(docs, key=lambda h: (-len(docs[h]["source_references"]), h))[:3]
    ],
    multitype_example=next(
        hrow(h) for h, d in docs.items() if len({r["doc_type"] for r in d["source_references"]}) > 1
    ),
    aligned=sum(max(qs) - min(qs) + 1 == len(qs) for qs in source_minmax.values()),
    adjacent_same=sum(a == b for a, b in zip(seq_src, seq_src[1:])),
    multi_type=sum(len({r["doc_type"] for r in d["source_references"]}) > 1 for d in docs.values()),
    multi_company=sum(
        len({r["company"] for r in d["source_references"]}) > 1 for d in docs.values()
    ),
    prefix=[len(pfx), min(pfx), max(pfx), len(set(range(min(pfx), max(pfx) + 1)) - pfx.keys())],
    digits=Counter(len(str(s)) for s in by_source),
    suffixes=sorted(suffix.items()),
    prefix_sizes=sorted(Counter(map(len, pfx.values())).items()),
    prefix_gaps=sum(
        {s % 1000 for s in ss} != set(range(1, max(s % 1000 for s in ss) + 1))
        for ss in pfx.values()
    ),
    mixed_comp_prefix=sum(
        len({c for s in ss for _, c, _ in by_source[s]}) > 1 for ss in pfx.values()
    ),
    mixed_type_prefix=sum(
        len({t for s in ss for _, _, t in by_source[s]}) > 1 for ss in pfx.values()
    ),
    source_prefix_examples=[
        (p, sorted(pfx[p])) for p in sorted(pfx, key=lambda p: (-len(pfx[p]), p))[:3]
    ],
    hmm=sorted(
        [(s, h_source[s]) for s, refs in by_source.items() if any(c == "HMM" for _, c, _ in refs)]
    ),
)
devh = set()
devs = set()
devq = set()
testh = set()
tests = set()
testq = set()
expectlens = Counter()
for split in ["train_dev", "test"]:
    for q in jsonl(root / ("prepared/qa_" + split + "_candidates.jsonl")):
        hs, ss, qs = (devh, devs, devq) if split == "train_dev" else (testh, tests, testq)
        e = q["expected_document_ids"]
        expectlens[len(e)] += 1
        assert (
            all(h in {a[0] for a in by_source[q["source_doc_id"]]} for h in e)
            and q["question_id"] in allq
        )
        hs.update(e)
        ss.add(q["source_doc_id"])
        qs.add(q["question_id"])
emit(
    dev=[len(devq), len(devs), len(devh)],
    test_id_meta_only=[len(testq), len(tests), len(testh)],
    splitoverlap=[len(devh & testh), len(devs & tests), len(devq & testq)],
    excluded_qa=len(allq - devq - testq),
    expected_key_lengths=expectlens,
    unrepresented_source_ids=len(set(by_source) - devs - tests),
)
