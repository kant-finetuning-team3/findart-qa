"""Cross-check source mappings, stock code spellings and the LG table example."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="directory holding the prepared JSONL files")
    args = parser.parse_args()
    docs = read_jsonl(args.prepared / "rag_documents.jsonl")
    dev = read_jsonl(args.prepared / "qa_train_dev_candidates.jsonl")
    marker = re.compile(r"(?:회사코드|종목코드|기업코드|법인코드)[*\s:：|]*(\d{6})(?!\d)")
    code_counts = Counter()
    code_docs = 0
    for d in docs:
        codes = set(marker.findall(d["text"]))
        code_counts.update(codes)
        code_docs += bool(codes)
    stock_regex = re.compile(r"(?<!\d)(?:" + "|".join(sorted(code_counts)) + r")(?!\d)")
    qids = {927, 928}
    lg_document = next(
        d
        for d in docs
        if any(
            r["company"] == "LG전자" and r["source_doc_id"] == 72005 for r in d["source_references"]
        )
    )
    lines = lg_document["text"].splitlines()
    assert (
        "억원" in lines[4]
        and "H&A" in lines[9]
        and "영업이익" in lines[12]
        and "20,446" in lines[12]
    )
    public_qa = [
        {k: d[k] for k in ("question_id", "source_doc_id", "company", "doc_type")}
        for d in dev
        if d["question_id"] in qids
    ]
    data = {
        "code_pattern": marker.pattern,
        "code_passages": code_docs,
        "passages_per_code": dict(sorted(code_counts.items())),
        "dev_questions_with_literal_code": sum(
            bool(stock_regex.search(q["question"])) for q in dev
        ),
        "lg_example": {
            "document_id": lg_document["document_id"],
            "source_references": lg_document["source_references"],
            "raw_1based_lines": {str(n): lines[n - 1] for n in (1, 5, 7, 8, 9, 10, 13)},
        },
        "doc_type_as_topic_examples": public_qa,
    }
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
