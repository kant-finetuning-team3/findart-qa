"""M1_hybrid 검색 순위(Top-3 문서, 90.0% 회수) + top3_multidoc 표·각주 보존 발췌(10,800자) 결합 입력 생성기."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
EXP_PARENT = ROOT / "experimentals" / "chanyeongg3-design"
for _p in (str(ROOT), str(EXP_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.config import PREPARED_DIR  # noqa: E402
from rag.corpus_loader import load_rag_corpus  # noqa: E402
from src.rag import (  # noqa: E402
    DEFAULT_TOP3_MAX_CHARS,
    DEFAULT_TOP3_SHARES,
    _MULTIDOC_USER_GUIDE,
    _allocate_char_budgets,
    focus_table_preserving_excerpt,
    tokenize_korean_bigram,
)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_idf_map(docs: dict[str, Any]) -> dict[str, float]:
    """src/rag.py의 BM25RetrieverAssembler와 동일한 문서 빈도 기반 IDF 맵을 계산한다."""
    import math
    from collections import Counter

    df: Counter[str] = Counter()
    n_docs = len(docs)
    for doc in docs.values():
        tokens = set(tokenize_korean_bigram(doc.text))
        for tok in tokens:
            df[tok] += 1
    return {
        tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for tok, freq in df.items()
    }


def main() -> None:
    """M1_hybrid_struct_topk의 Top-3 문서를 src/rag.py의 표 보존 10,800자 발췌로 재조립한다."""
    src_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/inputs_clean/rag_dev120_clean_ids.m1_hybrid_struct_topk.inputs.jsonl"
    out_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/inputs_clean/rag_dev120_clean_ids.m1_hybrid_wide_top3.inputs.jsonl"

    rows = [json.loads(l) for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    docs = load_rag_corpus(PREPARED_DIR, verify_hash=True)
    idf_map = _compute_idf_map(docs)

    out_rows: list[dict[str, Any]] = []
    for r in rows:
        selected_ids = [str(did) for did in r["retrieved_document_ids"][:3] if str(did) in docs]
        lengths = [len(docs[did].text) for did in selected_ids]
        budgets = _allocate_char_budgets(lengths, DEFAULT_TOP3_MAX_CHARS, DEFAULT_TOP3_SHARES)

        contexts: list[dict[str, Any]] = []
        for rank_idx, (did, budget) in enumerate(zip(selected_ids, budgets)):
            doc = docs[did]
            title = f"{doc.company} {doc.doc_type}"
            excerpt = focus_table_preserving_excerpt(
                doc.text, r["question"], max_chars=budget, idf_map=idf_map
            )
            contexts.append(
                {
                    "document_id": did,
                    "text": f"[후보 문서 {rank_idx + 1}] 문서 제목: {title}\n{excerpt}",
                }
            )

        joined = "\n\n".join(c["text"] for c in contexts)
        ctx_sha = _text_hash(joined)
        system_prompt = r["messages"][0]["content"]
        user_content = f"{_MULTIDOC_USER_GUIDE}\n\n{joined}\n\n질문: {r['question']}"

        expected_ids = [str(x) for x in r["expected_document_ids"]]
        ctx_doc_ids = {str(c["document_id"]) for c in contexts}
        gold_in_contexts = any(eid in ctx_doc_ids for eid in expected_ids)

        new_row = dict(r)
        new_row["preset"] = "m1_hybrid_wide_top3"
        new_row["contexts"] = contexts
        new_row["context_sha256"] = ctx_sha
        new_row["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        new_row["gold_in_contexts"] = gold_in_contexts
        out_rows.append(new_row)

    with out_path.open("w", encoding="utf-8") as f:
        for nr in out_rows:
            f.write(json.dumps(nr, ensure_ascii=False) + "\n")

    in_ctx = sum(1 for x in out_rows if x["gold_in_contexts"])
    in_ret = sum(1 for x in out_rows if x["gold_in_retrieved"])
    avg_chars = sum(sum(len(c["text"]) for c in x["contexts"]) for x in out_rows) / len(out_rows)
    print(
        json.dumps(
            {
                "preset": "m1_hybrid_wide_top3",
                "total": len(out_rows),
                "gold_in_contexts": f"{in_ctx}/{len(out_rows)} ({in_ctx/len(out_rows):.1%})",
                "gold_in_retrieved": f"{in_ret}/{len(out_rows)} ({in_ret/len(out_rows):.1%})",
                "avg_context_chars": round(avg_chars, 1),
                "out_path": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
