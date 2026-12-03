"""Read-only issuer catalog and lexical block search over prepared filing excerpts."""
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from tempfile import TemporaryDirectory
from pathlib import Path


CODE = re.compile(r"(?:회사코드|종목코드|기업코드|법인코드)[*\s:：|]*(\d{6})(?!\d)")
ACRONYM = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9&]{1,11}(?![A-Za-z0-9])")
WORDS = re.compile(r"[a-z]+(?:&[a-z]+)?|\d+(?:[,.]\d+)*|[가-힣]+", re.I)
PARTICLE = re.compile(r"(?:에서의|에서는|에서|으로|으로는|에는|은|는|이|가|을|를|와|과|의)$")
KEY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
KEYS = {letter: (2*i + shift, row) for row, (letters, shift) in enumerate(zip(KEY_ROWS, (0, 1, 2)))
        for i, letter in enumerate(letters)}


def ratio_evidence(q, contexts, original=""):
    """Derive a period share only from matching numerator/total cells in one table."""
    if not re.search(r"비중|비율|점유율", q):
        return []
    period_pattern = r"(?:전전기|전기|당기)(?=\s|매출|[의에는와도,.?]|$)"
    periods = set(re.findall(period_pattern, original) or re.findall(period_pattern, q))
    if len(periods) != 1:
        return []
    period = periods.pop()
    results = []
    for ref, context in enumerate(contexts, 1):
        for table in re.findall(r"(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$))+", context["text"], re.M):
            rows = [[s.strip() for s in line.strip().strip("|").split("|")] for line in table.splitlines()]
            header = rows[0]
            cols = [i for i, h in enumerate(header) if re.match(period + r"\s*매출액", h) and "비중" not in h]
            if len(cols) != 1:
                continue
            k = cols[0]
            total = next((r for r in rows[1:] if len(r) > k and r[0].replace(" ", "") in {"합계", "총계"}), None)
            if not total:
                continue
            for row in rows[1:]:
                label = re.sub(r"\([^)]*\)|[* ]", "", row[0])
                if not label or len(row) <= k or label not in q or row == total:
                    continue
                try:
                    a, b = (Decimal(s.replace(",", "")) for s in (row[k], total[k]))
                    if a < 0 or b <= 0:
                        continue
                except InvalidOperation:
                    continue
                percent = f"{a/b*100:.2f}"
                results.append({"citation": ref, "row": label, "column": header[k], "percent": percent,
                                "formula": f"{a:,} / {b:,} × 100 = {percent}%"})
    return results


def terms(text):
    result = []
    for word in WORDS.findall(text.lower()):
        if word[0] >= "가":
            if len(word) > 2:
                word = PARTICLE.sub("", word) or word
            result.extend(word[i:i+2] for i in range(len(word)-1))
        result.append(word)
    return result


def similarity(raw, name, adjacent_cost):
    """Normalized edit similarity, with less cost for adjacent Latin keyboard keys."""
    raw, name = raw.lower(), name.lower()
    last = list(range(len(name) + 1))
    for i, a in enumerate(raw, 1):
        row = [i]
        for j, b in enumerate(name, 1):
            cost = int(a != b)
            if cost and a in KEYS and b in KEYS:
                x, y = KEYS[a]
                u, v = KEYS[b]
                if abs(y-v) <= 1 and abs(x-u) <= (2 if y == v else 1):
                    cost = adjacent_cost
            row.append(min(row[-1]+1, last[j]+1, last[j-1]+cost))
        last = row
    return 1 - last[-1] / max(len(raw), len(name), 1)


def named(question, name):
    if name.isascii():
        return bool(re.search(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])", question, re.I))
    return name in question


class Catalog:
    def __init__(self, documents, database=None, filings=None):
        if database is None:
            self.build(documents, ":memory:", filings)
        else:
            # Publish a complete catalog per prepared snapshot, including all source relationships.
            with TemporaryDirectory(dir=database.parent) as tmp:
                staged = Path(tmp)/database.name
                self.build(documents, staged, filings)
                staged.replace(database)

    def build(self, documents, database, filings):
        sources, codes, terms_in_text = [], [], set()
        for doc in documents:
            parent = doc["document_id"]
            sources.extend((parent, r["source_doc_id"], r["company"], r["doc_type"]) for r in doc["source_references"])
            codes.extend((parent, code) for code in set(CODE.findall(doc["text"])))
            terms_in_text.update(ACRONYM.findall(doc["text"]))
        with closing(sqlite3.connect(database)) as db, db:
            db.executescript("""
                CREATE TABLE source(document_id TEXT, source_doc_id INTEGER, company TEXT, doc_type TEXT,
                                    PRIMARY KEY(document_id,source_doc_id,company,doc_type));
                CREATE TABLE labeled_code(document_id TEXT, code TEXT, PRIMARY KEY(document_id,code));
                CREATE TABLE body_term(term TEXT PRIMARY KEY);
            """)
            db.executemany("INSERT INTO source VALUES (?,?,?,?)", sources)
            db.executemany("INSERT INTO labeled_code VALUES (?,?)", codes)
            db.executemany("INSERT INTO body_term VALUES (?)", ((t,) for t in sorted(terms_in_text)))
            if filings is not None:
                from structure import save_structure
                save_structure(db, documents, filings)
            self.companies = [r[0] for r in db.execute("SELECT DISTINCT company FROM source ORDER BY company")]
            self.types = [r[0] for r in db.execute("SELECT DISTINCT doc_type FROM source ORDER BY doc_type")]
            self.codes = defaultdict(set)
            for code, name in db.execute("SELECT DISTINCT code,company FROM labeled_code JOIN source USING(document_id)"):
                self.codes[code].add(name)
            self.body_terms = {r[0] for r in db.execute("SELECT term FROM body_term")}

    def lookup(self, raw, cfg):
        ranks = sorted(((name, similarity(raw, name, cfg["adjacent_key_cost"])) for name in self.companies),
                       key=lambda x: (-x[1], x[0]))
        if not ranks:
            return [], False
        top = ranks[0]
        margin = top[1] - ranks[1][1] if len(ranks) > 1 else top[1]
        clear = top[1] >= cfg["min_similarity"] and margin >= cfg["min_margin"]
        return [{"company": name, "similarity": round(score, 3)} for name, score in ranks[:3]], clear


@dataclass
class Block:
    doc: int
    start: int
    length: int


class Index:
    def __init__(self, docs, config, database=None, *, filings=None):
        self.docs = docs
        self.catalog = Catalog(docs, database, filings)
        self.cfg = config
        self.lines = [d["text"].splitlines() for d in docs]
        self.blocks = []
        self.postings = defaultdict(list)
        for i, lines in enumerate(self.lines):
            meta = sorted({r["company"] for r in docs[i]["source_references"]})
            for start in range(0, len(lines), config["stride"]):
                words = Counter(terms(" ".join(meta + lines[start:start+config["block_lines"]])))
                if not words:
                    continue
                bid = len(self.blocks)
                self.blocks.append(Block(i, start, sum(words.values())))
                for token, count in words.items():
                    self.postings[token].append((bid, count))
        self.avg = sum(b.length for b in self.blocks) / max(len(self.blocks), 1)

    def excerpt(self, i, start):
        lines = self.lines[i]
        cap = self.cfg["chars_per_document"]
        if len(self.docs[i]["text"]) <= cap:
            return self.docs[i]["text"], list(range(1, len(lines)+1))
        nearby = list(range(start, min(len(lines), start + self.cfg["block_lines"])))
        # Include the header, units, and secondary column labels of a matching table.
        table = next((n for n in nearby if lines[n].lstrip().startswith("|")), None)
        first = table
        if table is not None:
            while first > 0 and lines[first-1].lstrip().startswith("|"):
                first -= 1
        head = [] if first is None else list(range(max(0, first-3), min(len(lines), first+4)))
        before = list(range(max(0, start-3), start))
        after = list(range(nearby[-1]+1, min(len(lines), nearby[-1]+7)))
        selected = {}
        remaining = cap
        for n in dict.fromkeys(head + nearby + before + after):
            line = lines[n].strip()
            if not line or remaining < 25:
                continue
            if len(line) > remaining and selected:
                continue
            selected[n] = line[:remaining]
            remaining -= len(selected[n]) + 1
        ordered, complete = [], []
        offset = 0
        previous = None
        for n in sorted(selected):
            if previous is not None and n != previous + 1:
                ordered.append("…")
                offset += 2
            ordered.append(selected[n])
            if selected[n] == lines[n].strip() and offset + len(selected[n]) <= cap:
                complete.append(n+1)
            offset += len(selected[n])+1
            previous = n
        return "\n".join(ordered)[:cap], complete

    def eligible(self, company, doc_type):
        return {i for i, d in enumerate(self.docs) if any(
            (not company or r["company"] == company) and (not doc_type or r["doc_type"] == doc_type)
            for r in d["source_references"])}

    def bm25_order(self, query, eligible):
        scores = defaultdict(float)
        for token in sorted(set(terms(query))):
            hits = self.postings.get(token, ())
            idf = math.log(1 + (len(self.blocks)-len(hits)+0.5)/(len(hits)+0.5))
            for bid, freq in hits:
                b = self.blocks[bid]
                if b.doc in eligible:
                    scores[bid] += idf * freq * 2.2 / (freq + 1.2*(0.25 + 0.75*b.length/self.avg))
        return sorted(scores, key=lambda k: (-scores[k], k))

    def distinct_blocks(self, ranked):
        selected, seen = [], set()
        for bid in ranked:
            parent = self.blocks[bid].doc
            if parent not in seen:
                selected.append(bid)
                seen.add(parent)
                if len(selected) == self.cfg["top_k"]:
                    break
        return selected

    def evidence(self, bid, company, doc_type):
        block = self.blocks[bid]
        doc = self.docs[block.doc]
        refs = [r for r in doc["source_references"] if
                (not company or r["company"] == company) and (not doc_type or r["doc_type"] == doc_type)]
        text, complete = self.excerpt(block.doc, block.start)
        return {"document_id": doc["document_id"], "text": text, "full_source_lines": complete,
                "source_references": refs, "block_start": block.start+1}

    def search(self, query, company=None, doc_type=None):
        ranked = self.bm25_order(query, self.eligible(company, doc_type))
        blocks = self.distinct_blocks(ranked)
        return ([self.docs[self.blocks[b].doc]["document_id"] for b in blocks],
                [self.evidence(b, company, doc_type) for b in blocks[:self.cfg["context_documents"]]])
