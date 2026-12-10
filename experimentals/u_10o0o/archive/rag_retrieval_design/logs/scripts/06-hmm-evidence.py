"""Replay the manual HMM excerpt measurement against the original local inputs."""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from tokenizers import Tokenizer, __version__ as tokenizers_version


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def cells(line):
    return [value.strip() for value in line.strip().strip("|").split("|")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", type=Path, help="prepared/rag_documents.jsonl")
    parser.add_argument("tokenizer", type=Path, help="Qwen3.5-9B tokenizer.json")
    args = parser.parse_args()

    with args.documents.open(encoding="utf-8") as source:
        documents = [json.loads(line) for line in source]
    hmm = [
        doc for doc in documents if any(ref["company"] == "HMM" for ref in doc["source_references"])
    ]
    target_hash = "35afaddce89e719be26e9fe24d31529ddb2fa8fce82a030d30736432455b7d76"
    target = next(doc for doc in hmm if doc["document_id"] == target_hash)
    original = target["text"]
    assert sha256(original.encode("utf-8")) == target_hash
    lines = original.splitlines()
    selected = [5, 8, 9, 12, 15]
    excerpt = "\n".join(lines[number - 1] for number in selected)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    full_count, excerpt_count = (
        len(tokenizer.encode(text, add_special_tokens=False).ids) for text in (original, excerpt)
    )
    header, other, total = (cells(lines[n - 1]) for n in (8, 12, 13))
    previous_index = header.index("전기 매출액 (백만원)")
    previous_other = Decimal(other[previous_index].replace(",", ""))
    previous_total = Decimal(total[previous_index].replace(",", ""))
    previous_percent = previous_other * 100 / previous_total
    data = {
        "passages": len(documents),
        "hmm_distinct_parents": len(hmm),
        "hmm_passages_containing_literal_HMM": sum("HMM" in d["text"] for d in hmm),
        "hmm_prospectus_distinct_parents": sum(
            any(
                r["company"] == "HMM" and r["doc_type"] == "투자설명서"
                for r in d["source_references"]
            )
            for d in hmm
        ),
        "document_id": target_hash,
        "source_references": target["source_references"],
        "selected_1based_lines": selected,
        "full_characters": len(original),
        "excerpt_characters": len(excerpt),
        "full_tokens": full_count,
        "excerpt_tokens": excerpt_count,
        "percentage_reduction": round(100 * (1 - excerpt_count / full_count), 1),
        "tokenizer_sha256": sha256(args.tokenizer.read_bytes()),
        "tokenizers_version": tokenizers_version,
        "current_direct_percent": other[header.index("당기 매출액 비중(%)")],
        "previous_operands_1based_lines": [12, 13],
        "previous_amount_unit": "백만원",
        "previous_other": str(previous_other),
        "previous_total": str(previous_total),
        "previous_derived_percent_2dp": str(previous_percent.quantize(Decimal("0.01"))),
    }
    assert (full_count, excerpt_count, len(original), len(excerpt)) == (734, 153, 1264, 346)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
