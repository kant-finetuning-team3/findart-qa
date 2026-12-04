import json
import re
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

co = {r["company"] for d in docs.values() for r in d["source_references"]}
types = {r["doc_type"] for d in docs.values() for r in d["source_references"]}
copat = {
    c: re.compile(r"(?<![A-Za-z0-9])HMM(?![A-Za-z0-9])" if c == "HMM" else re.escape(c), re.I)
    for c in co
}
tpat = {t: re.compile(re.escape(t), re.I) for t in types}
patterns = {
    "YYYY년": r"(?<!\d)(?:19|20)\d{2}\s*년",
    "연결 또는 별도": r"연결|별도",
    "당기·전기·전년 표기": r"당기|전기|전년",
    "제n기": r"제\s*\d+\s*기(?!업)",
    "제n호": r"제\s*\d+\s*호",
    "제n조": r"제\s*\d+\s*조",
    "의안 또는 안건": r"의안|안건",
    "단위를 드러내는 말": r"백만\s*원|억\s*원|천\s*원|달러|퍼센트|%|USD|KRW",
    "비교·대비·증감·변화·차이": r"비교|대비|증감|변화|차이",
    "당사 또는 회사": r"당사|회사",
    "표·문단 요청 또는 참조": r"표로|표에서|표에\s*제시|문단|도표",
    "ID필드": r"\b(?:doc_id|source_doc_id|document_id|question_id|expected_document_ids)\b",
}
ps = {k: re.compile(p, re.I) for k, p in patterns.items()}
m = Counter()
feat = Counter()
years = Counter()
words = Counter()
wordqs = defaultdict(list)
text_terms = Counter()
corpmen = Counter()
sourcecount = Counter()
rules = {}
bad = defaultdict(list)
pool = defaultdict(list)
pairs = {
    h: {(r["company"], r["doc_type"]) for r in d["source_references"]} for h, d in docs.items()
}
bycomp = defaultdict(set)
bytype = defaultdict(set)
for h, p in pairs.items():
    for c, t in p:
        bycomp[c].add(h)
        bytype[t].add(h)


def apply(name, matches, byfield, e, q):
    r = rules.setdefault(name, Counter())
    if not matches:
        return
    if len(matches) > 1:
        r["multiple"] += 1
        return
    val = next(iter(matches))
    r["trigger"] += 1
    ids = byfield[val]
    pool[name].append(len(ids))
    if not (e & ids):
        r["gold_lost"] += 1
        if len(bad[name]) < 4:
            bad[name].append(
                [q["question_id"], q["company"], q["doc_type"], val, q["question"][:135]]
            )


for q in jsonl(root / "prepared/qa_train_dev_candidates.jsonl"):
    s = q["question"]
    gold = set(q["expected_document_ids"])
    la = s.casefold()
    simple = {c for c in co if c.casefold() in la}
    firm = {c for c, p in copat.items() if p.search(s)}
    kind = {t for t, p in tpat.items() if p.search(s)}
    m["total"] += 1
    m["own_company_lit"] += q["company"] in simple
    m["any_company_lit"] += bool(simple)
    m["own_type_lit"] += q["doc_type"] in kind
    m["any_type_lit"] += bool(kind)
    m["own_company_or_own_type_lit"] += q["company"] in firm or q["doc_type"] in kind
    m["neither_canonical_literal"] += not simple and not kind
    m["no_recognized_canonical_corrected"] += not firm and not kind
    m["hmm_boundary_filtered"] += "HMM" in simple and "HMM" not in firm
    m["multiple_years_written"] += len(set(re.findall(r"(?<!\d)((?:19|20)\d{2})\s*년", s))) >= 2
    m["mentions_different_no_own_company"] += bool(firm) and q["company"] not in firm
    sourcecount[q["company"]] += 1
    corpmen[q["company"]] += q["company"] in simple
    for k, p in ps.items():
        feat[k] += bool(p.search(s))
    for y in set(re.findall(r"(?<!\d)((?:19|20)\d{2})\s*년", s)):
        years[y] += 1
    for w in set(re.findall(r"(?<![A-Za-z0-9])(?:[A-Z][A-Z0-9-]{1,11})(?![A-Za-z0-9])", s)):
        words[w] += 1
    for word in [
        "이사회",
        "주주총회",
        "매출",
        "배당",
        "사채",
        "이사",
        "사업부문",
        "의결권",
        "감사위원회",
        "생산",
        "영업이익",
        "가동률",
        "신용등급",
        "운임",
        "지배구조",
        "총자산",
        "자산",
        "내부거래",
    ]:
        if word in s:
            text_terms[word] += 1
    apply("company simple", simple, bycomp, gold, q)
    apply("company with HMM boundary", firm, bycomp, gold, q)
    apply("doc_type literal", kind, bytype, gold, q)
emit(
    matches=m,
    features=feat,
    years=years.most_common(8),
    acronyms=words.most_common(26),
    topics=text_terms.most_common(),
    rules=rules,
    median_candidates={k: statistics.median(v) for k, v in pool.items()},
    bad=bad,
    source_mentions={k: [corpmen[k], sourcecount[k]] for k in sorted(co)},
)
