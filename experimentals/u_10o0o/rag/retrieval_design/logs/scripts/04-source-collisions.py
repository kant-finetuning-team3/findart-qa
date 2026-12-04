import json
import hashlib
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

seen = defaultdict(set)
triples = defaultdict(set)
detail = Counter()
for h, d in docs.items():
    for r in d["source_references"]:
        s, c, t = r["source_doc_id"], r["company"], r["doc_type"]
        seen[s].add((h, c, t))
        triples[s, c, t].add(h)
for row in jsonl(root / "raw/data.jsonl"):
    h = hashlib.sha256(row["context"].encode()).hexdigest()
    detail[row["doc_id"], h, row["company"], row["doc_type"]] += 1


def case(s):
    return [
        s,
        [
            (h[:12], c, t, detail[s, h, c, t])
            for h, c, t in sorted(seen[s], key=lambda r: (r[1], r[2], r[0]))
        ],
    ]


collisions = [s for s, v in seen.items() if len({h for h, c, t in v}) > 1]
multi_c = [s for s, v in seen.items() if len({c for h, c, t in v}) > 1]
multi_t = [s for s, v in seen.items() if len({t for h, c, t in v}) > 1]
pfx = defaultdict(set)
for s, refs in seen.items():
    for h, c, t in refs:
        pfx[s // 1000].add((s, c, t))
bydoc = Counter()
for (s, h, c, t), n in detail.items():
    bydoc[s] += n
emit(
    collision_audit=[
        len(seen),
        len(triples),
        len(detail),
        sum(n > 1 for n in map(len, triples.values())),
        sum(bydoc[s] for s in collisions),
        len(multi_c),
        len(multi_t),
        len(set(multi_c) & set(multi_t)),
    ],
    first_cross=[case(s) for s in sorted(multi_c)[:3]],
    triple_collision=[(k, v) for k, v in triples.items() if len(v) > 1][:2],
    example_3=[case(s) for s in sorted(collisions) if len({h for h, c, t in seen[s]}) == 3][:2],
    prefix_example=[
        (p, sorted(v))
        for p, v in sorted(pfx.items())
        if len({c for s, c, t in v}) > 1 and len({s for s, c, t in v}) > 1
    ][:2],
    fivecompanies=[
        (c, sorted({t for rows in seen.values() for h, comp, t in rows if c == comp}))
        for c in ["HMM", "두나무", "국민은행", "기아", "한국전력"]
    ],
    small_docs=sum(len(d["text"]) <= 100 for d in docs.values()),
)
