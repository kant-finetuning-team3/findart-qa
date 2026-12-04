import json
import re
import statistics
import itertools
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

heading = re.compile(r"^\s*#{1,6}\s+\S")
unit = re.compile(r"단\s*위\s*[:：]")
standalone_unit = re.compile(r"^\s*[\(\[<（※＊*\s]*단\s*위\s*[:：]")
footnote = re.compile(r"^\s*(?:※|\(\*\d*\)|\(\s*주\s*\d*\s*\)|주\s*\d+\s*[.)]|주\s*\))")
year = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*년")


def divider(line):
    cells = line.strip().strip("|").split("|")
    return len(cells) >= 2 and all(re.fullmatch(r":?-+:?", cell.strip()) for cell in cells)


features = Counter()
runstats = Counter()
sizes = []
charlens = []
topheaders = Counter()
years = Counter()
span = Counter()
intro = Counter()
examples = []
for h, d in docs.items():
    txt = d["text"]
    ls = txt.splitlines()
    charlens.append(len(txt))
    runs = [
        list(g)
        for yes, g in itertools.groupby(ls, lambda line: line.lstrip().startswith("|"))
        if yes
    ]
    valid = [run for run in runs if any(divider(line) for line in run)]
    if runs:
        features["pipe_docs"] += 1
    if valid:
        features["header_separator_docs"] += 1
    features["two_formal_tables"] += len(valid) >= 2
    for run in runs:
        sizes.append(len(run))
        runstats["pipe_runs"] += 1
        if any(divider(line) for line in run):
            runstats["with_separator"] += 1
            if len(run) > 1 and divider(run[1]):
                for c in {c.strip() for c in run[0].strip().strip("|").split("|") if c.strip()}:
                    topheaders[c] += 1
    hasunit = any(standalone_unit.search(line) for line in ls)
    features["table_and_separate_unit"] += bool(valid) and hasunit
    features["table_and_footnote"] += bool(valid) and any(footnote.search(line) for line in ls)
    features["standalone_unit"] += hasunit
    features["unit_anywhere"] += bool(unit.search(txt))
    features["footnote"] += any(footnote.search(line) for line in ls)
    features["heading"] += any(heading.search(line) for line in ls)
    features["leading_table_line"] += bool(ls and ls[0].lstrip().startswith("|"))
    features["table_mixed_with_paragraphs"] += bool(valid) and any(
        not line.lstrip().startswith("|") and not heading.match(line) and len(line.strip()) >= 35
        for line in ls
    )
    years_in_text = set(year.findall(txt))
    years.update(years_in_text)
    span[len(years_in_text)] += 1
    features["this_or_prev_term"] += bool(re.search("당기|전기", txt))
    for k in ["연결", "별도", "개별", "백만원", "억원", "당기", "당반기", "전년동기", "누적"]:
        if k in txt:
            intro[k] += 1
emit(
    features=features,
    runs=runstats,
    length_chars=[
        min(charlens),
        statistics.median(charlens),
        statistics.quantiles(charlens, n=10, method="inclusive")[-1],
        max(charlens),
    ],
    pipe_run_lengths=[
        min(sizes),
        statistics.median(sizes),
        statistics.quantiles(sizes, n=10, method="inclusive")[-1],
        max(sizes),
    ],
    top_headers=topheaders.most_common(16),
    years_most=years.most_common(7),
    docs_by_distinct_written_years=[
        span[0],
        span[1],
        sum(n for num, n in span.items() if num >= 2),
    ],
    counts_terms=intro,
)
