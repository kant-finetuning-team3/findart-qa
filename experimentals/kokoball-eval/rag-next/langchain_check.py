"""⑤ LangChain 재현 확인: BM25Retriever(strip_bi, k1=1.2, b=0.9) 1위 지문 vs rank_bm25 직접 구현 1위 지문. 계획은 report.md.
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/rag-next/langchain_check.py
결과: base-run/exp_rag_next/langchain_check.json (있으면 멈춤)"""
import json
import sys
from pathlib import Path

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tuning"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_retrieval import expected_id
from tune_grid import TOKENIZERS

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
OUT = ROOT.parent / "base-run" / "exp_rag_next" / "langchain_check.json"
TOK, K1, B = TOKENIZERS["strip_bi"], 1.2, 0.9


def main() -> None:
    assert not OUT.exists(), f"{OUT} 이미 있음"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    ids = list(docs)
    texts = [f"{head(docs[i])}\n{docs[i]['text']}" for i in ids]
    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    bm = BM25Okapi([TOK(t) for t in texts], k1=K1, b=B)
    lc = BM25Retriever.from_documents([Document(page_content=t, metadata={"id": i}) for i, t in zip(ids, texts)],
                                      k=1, preprocess_func=TOK, bm25_params={"k1": K1, "b": B})
    same = hit_d = hit_l = ties = 0
    diff = []
    for r in rows:
        s = bm.get_scores(TOK(r["question"]))
        d1 = ids[int(np.argmax(s))]
        l1 = lc.invoke(r["question"])[0].metadata["id"]
        top2 = np.sort(s)[-2:]
        ties += bool(top2[0] == top2[1])
        gold = expected_id(r)
        same += d1 == l1
        hit_d += d1 == gold
        hit_l += l1 == gold
        if d1 != l1 and len(diff) < 20:
            diff.append({"question_id": r["question_id"], "direct": d1, "langchain": l1, "score_direct": float(s[ids.index(d1)]), "score_langchain": float(s[ids.index(l1)])})
    n = len(rows)
    res = {"n": n, "top1_same": same / n, "recall@1_direct": hit_d / n, "recall@1_langchain": hit_l / n,
           "questions_with_tied_top2": ties, "examples_of_diff": diff,
           "judge": "같다" if same / n >= 0.995 and abs(hit_d - hit_l) / n <= 0.003 else "다르다"}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "examples_of_diff"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
