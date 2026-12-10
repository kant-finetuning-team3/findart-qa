import json
from collections import Counter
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

counts = Counter()
for r in jsonl(root / "raw/data.jsonl"):
    counts[(r["company"], r["doc_type"], r["doc_id"])] += 1
companies = {comp for comp, typ, s in counts}
types = {typ for comp, typ, s in counts}


def by_field(field, domain):
    results = {}
    for name in domain:
        metakey = 0 if field == "company" else 1
        matching = {k for k in counts if k[metakey] == name}
        unique = sum(
            any(r[field] == name for r in doc["source_references"]) for doc in docs.values()
        )
        results[name] = (
            unique,
            len({k[2] for k in matching}),
            sum(counts[k] for k in matching),
            len({k[1 - metakey] for k in matching}),
        )
    return dict(sorted(results.items(), key=lambda kv: (-kv[1][0], kv[0])))


co = by_field("company", companies)
types = by_field("doc_type", types)
pairs = Counter()
for d in docs.values():
    for r in {(r["company"], r["doc_type"]) for r in d["source_references"]}:
        pairs[r] += 1
emit(
    companies=co,
    type_top=list(types.items())[:16],
    types_rare=[
        sum(a[0] == 1 for a in types.values()),
        sum(a[0] <= 3 for a in types.values()),
        sum(a[0] <= 5 for a in types.values()),
    ],
    typenames=list(types.keys()),
    pairs_count=len(pairs),
    pairtop=pairs.most_common(10),
    dsum=sum(x[0] for x in types.values()),
    has_nonraw_whitespace=any(s != s.strip() for s in types),
    possible_collisions=[(k, v) for k, v in pairs.most_common() if k[0] == "HMM"],
)
