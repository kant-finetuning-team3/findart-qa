"""Line-addressable sections and tables inside one immutable FinDart parent."""
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from retrieval import terms


HEADING = re.compile(r"^(#{1,6})\s+(.+)|^\*\*([^*]{2,100})\*\*$")
UNIT = re.compile(r"^[\s(*（\[]*단\s*위\s*[:：]")
MARKER = re.compile(r"\(\s*(?:\*+\d*|주\s*\d+)\s*\)")
NOTE = re.compile(r"^\s*(?:\(\s*(?:\*+\d*|주\s*\d+)\s*\)|※|주\s*\d+[.)])")
SUBHEAD = {"금액", "비율", "비중", "수량", "단가", "당기", "전기", "증감", "구성비"}


def cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def divider(line):
    values = cells(line)
    return len(values) >= 2 and all(re.fullmatch(r":?-+:?", cell) for cell in values)


@dataclass
class Table:
    start: int
    end: int
    headers: tuple
    columns: tuple
    unit: int | None
    notes: tuple
    groups: dict


class Filing:
    def __init__(self, text):
        self.lines = text.splitlines()
        self.paths, self.headings, self.tables, self.row_table = [], [], [], {}
        path = []
        for n, raw in enumerate(self.lines):
            heading = HEADING.fullmatch(raw.strip())
            if heading:
                level = len(heading[1]) if heading[1] else 7
                path = [(k, i) for k, i in path if k < level] + [(level, n)]
                self.headings.append(n)
            self.paths.append(tuple(i for _, i in path))
        n = 0
        while n < len(self.lines):
            if not self.lines[n].lstrip().startswith("|"):
                n += 1
                continue
            start = n
            while n < len(self.lines) and self.lines[n].lstrip().startswith("|"):
                n += 1
            table = self.parse_table(start, n)
            self.tables.append(table)
            self.row_table.update((i, table) for i in range(start, n))
        self.words = [set(terms(line)) for line in self.lines]
        freq = Counter(word for words in self.words for word in words)
        self.idf = {word: math.log1p(len(self.lines) / count) for word, count in freq.items()}

    def parse_table(self, start, end):
        sep = next((i for i in range(start, min(end, start + 5)) if divider(self.lines[i])), None)
        headers = list(range(start, sep + 1)) if sep is not None else []
        if headers and sep + 1 < end:
            row = cells(self.lines[sep + 1])
            if row and not row[0] and any(c.strip(" (%)") in SUBHEAD for c in row if c):
                headers.append(sep + 1)
        columns = []
        labels = [cells(self.lines[i]) for i in headers if not divider(self.lines[i])]
        if labels:
            upper = ""
            for i, label in enumerate(labels[0]):
                lower = [row[i] for row in labels[1:] if i < len(row) and row[i]]
                if label:
                    upper = label
                # Carry a spanning upper label only over an explicitly labelled second header.
                columns.append(tuple(v for v in (label or (upper if lower else ""), *lower) if v))
        group_column = bool(columns and re.search(r"구분|부문|분류|품\s*목|항목|사업소|계정", " ".join(columns[0])))
        groups, group = {}, None
        for i in range(headers[-1] + 1 if headers else start, end):
            first = cells(self.lines[i])[0]
            if first:
                group = i if group_column and re.search(r"[A-Za-z가-힣]", first) else None
            elif group is not None:
                groups[i] = group
        unit = None
        for i in range(start - 1, max(-1, start - 6), -1):
            line = self.lines[i].strip()
            if line.startswith("|") or HEADING.fullmatch(line):
                break
            if UNIT.match(line):
                unit = i
                break
        notes = []
        for i in range(end, min(len(self.lines), end + 8)):
            line = self.lines[i].strip()
            if line and not NOTE.match(line):
                break
            if line:
                notes.append(i)
        return Table(start, end, tuple(headers), tuple(columns), unit, tuple(notes), groups)

    def outline(self, anchor):
        entries = [(n, {"line": n + 1, "section": self.lines[n].strip()[:75]}) for n in self.headings]
        for t in self.tables:
            header = [self.lines[i].strip()[:110] for i in t.headers if not divider(self.lines[i])]
            entries.append((t.start, {"table": [t.start + 1, t.end], "headers": header,
                                     "columns": [" / ".join(path)[:48] for path in t.columns[:12]]}))
        nearest = sorted(entries, key=lambda pair: abs(pair[0] - anchor))[:8]
        return [entry for _, entry in sorted(nearest, key=lambda pair: pair[0])]

    def dependencies(self, n):
        result = list(self.paths[n][-2:])
        t = self.row_table.get(n)
        if t:
            result.extend(t.headers)
            if t.unit is not None:
                result.append(t.unit)
            if n in t.groups:
                result.append(t.groups[n])
            marks = set(MARKER.findall(self.lines[n]))
            result.extend(i for i in t.notes if marks.intersection(MARKER.findall(self.lines[i])))
        return result

    def render(self, numbers):
        output, previous = [], None
        for n in sorted(numbers):
            if previous is not None and n > previous + 1:
                gap = self.lines[previous + 1:n]
                output.append("…" if any(line.strip() for line in gap) else "")
            output.append(self.lines[n].strip())
            previous = n
        return "\n".join(output)

    def assemble(self, query, anchor, cap, *, directed=False):
        """Choose complete lines, keeping every selected row with its observed labels."""
        words = set(terms(query))
        matches = [sum(self.idf[w] for w in sorted(words & row)) for row in self.words]
        def rank(n):
            table = self.row_table.get(n)
            group = table.groups.get(n) if table else None
            inherited = 0.6 * matches[group] if group is not None else 0
            headings = max((matches[k] for k in self.paths[n][-2:]), default=0)
            headers = max((matches[k] for k in table.headers), default=0) if table else 0
            return matches[n] + inherited + 0.15 * (headings + headers) + 1.8 / (1 + abs(n - anchor) / 5)
        ranked = sorted((i for i, line in enumerate(self.lines) if line.strip() and
                         not (i in self.row_table and divider(line))), key=lambda i: (-rank(i), i))
        if directed:
            ranked = [anchor] + [i for i in ranked if i != anchor]
        selected = set()
        def add(group):
            candidate = selected.union(i for i in group if 0 <= i < len(self.lines) and self.lines[i].strip())
            if len(candidate) > len(selected) and len(self.render(candidate)) <= cap:
                selected.update(candidate)
                return True
            return False
        for n in ranked:
            if len(self.render(selected)) >= cap - 20:
                break
            if n in selected:
                continue
            support = self.dependencies(n)
            if not add([n, *support]):
                continue
            if n not in self.row_table and n not in self.headings:
                # Preserve sentence continuations and lists in the same section, stopping at table boundaries.
                for step in (-1, 1):
                    for k in (n + step, n + 2 * step):
                        if (not 0 <= k < len(self.lines) or not self.lines[k].strip() or
                                k in self.row_table or self.paths[k] != self.paths[n]):
                            break
                        add([k])
        return self.render(selected), [i + 1 for i in sorted(selected)]


def save_structure(db, docs, filings):
    db.executescript("""
        CREATE TABLE section(document_id TEXT, line INTEGER, title TEXT, PRIMARY KEY(document_id,line));
        CREATE TABLE filing_table(document_id TEXT, first_line INTEGER, last_line INTEGER,
                                  header_lines TEXT, column_paths TEXT, unit_line INTEGER, note_lines TEXT,
                                  PRIMARY KEY(document_id,first_line));
        CREATE TABLE row_group(document_id TEXT, row_line INTEGER, group_line INTEGER,
                               PRIMARY KEY(document_id,row_line));
    """)
    def numbers(indices):
        return ",".join(str(i + 1) for i in indices)

    for doc, f in zip(docs, filings):
        ident = doc["document_id"]
        db.executemany("INSERT INTO section VALUES (?,?,?)", ((ident, n+1, f.lines[n]) for n in f.headings))
        for t in f.tables:
            db.execute("INSERT INTO filing_table VALUES (?,?,?,?,?,?,?)",
                       (ident, t.start+1, t.end, numbers(t.headers), json.dumps(t.columns, ensure_ascii=False),
                        t.unit+1 if t.unit is not None else None,
                        numbers(t.notes)))
            db.executemany("INSERT INTO row_group VALUES (?,?,?)", ((ident, n+1, g+1) for n,g in t.groups.items()))
