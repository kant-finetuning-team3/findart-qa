"""검색 비교 실험 2(벡터·결합·재순위). 계획은 report.md.

사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/retrieval-dense/run_dense.py [--out 폴더]
- 질문 문장만 검색에 쓰고, 정답 지문 ID는 채점에만 쓴다.
- 기준 R3(BM25 bigram + 출처 한 줄)도 같은 표본에서 다시 계산해 함께 저장한다.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder, SentenceTransformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_retrieval import bigram, expected_id, sha  # 같은 토큰화·정답 읽기를 그대로 쓴다

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
EMB = "intfloat/multilingual-e5-small"
EMB_REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
RER = "BAAI/bge-reranker-v2-m3"
RER_REV = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
RRF_K, POOL, RERANK_TOP, SAMPLE = 60, 20, 10, 2000


def metrics(ranked: dict, rows: list) -> dict:
    n = len(rows)
    out = {"n_questions": n}
    ranks = []
    for r in rows:
        got = ranked[r["question_id"]]
        g = expected_id(r)
        ranks.append(got.index(g) + 1 if g in got[:5] else None)
    for k in (1, 3, 5):
        out[f"recall@{k}"] = round(sum(bool(x and x <= k) for x in ranks) / n, 4)
    out["mrr@5"] = round(sum(1 / x for x in ranks if x) / n, 4)
    for named in (True, False):
        idx = [i for i, r in enumerate(rows) if (r["company"] in r["question"]) == named]
        out[f"recall@1_company_{'named' if named else 'not_named'}"] = round(sum(ranks[i] == 1 for i in idx) / len(idx), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT.parent / "base-run" / "exp_retrieval_dense")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert not (args.out / "summary.json").exists(), "이미 실행함(덮어쓰지 않음)"

    doc_path, q_path = PREPARED / "rag_documents.jsonl", PREPARED / "qa_train_dev_candidates.jsonl"
    raw = [json.loads(l) for l in doc_path.read_text(encoding="utf-8").splitlines()]
    ids = [d["document_id"] for d in raw]
    texts = [f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}\n{d['text']}" for d in raw]
    rows = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines()]

    # R3 기준: BM25 bigram + 출처 한 줄, 상위 POOL개
    bm25 = BM25Retriever.from_documents([Document(page_content=t, metadata={"id": i}) for t, i in zip(texts, ids)],
                                        k=POOL, preprocess_func=bigram)
    r3 = {r["question_id"]: [d.metadata["id"] for d in bm25.invoke(r["question"])] for r in rows}

    # V1 벡터
    emb = SentenceTransformer(EMB, revision=EMB_REV, device="cpu")
    P = emb.encode([f"passage: {t}" for t in texts], batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    Q = emb.encode([f"query: {r['question']}" for r in rows], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    S = Q @ P.T
    top = np.argsort(-S, axis=1)[:, :POOL]
    v1 = {r["question_id"]: [ids[j] for j in top[i]] for i, r in enumerate(rows)}

    # H1 결합(RRF)
    h1 = {}
    for r in rows:
        score = {}
        for lst in (r3[r["question_id"]], v1[r["question_id"]]):
            for rank, d in enumerate(lst, 1):
                score[d] = score.get(d, 0) + 1 / (RRF_K + rank)
        h1[r["question_id"]] = sorted(score, key=lambda d: -score[d])

    summary = {"embedding": f"{EMB}@{EMB_REV}", "reranker": f"{RER}@{RER_REV}", "rrf_k": RRF_K, "pool": POOL,
               "data_sha256": {"rag_documents": sha(doc_path), "qa_train_dev_candidates": sha(q_path)},
               "R3": metrics(r3, rows), "V1": metrics(v1, rows), "H1": metrics(h1, rows)}
    print(json.dumps({k: summary[k] for k in ("R3", "V1", "H1")}, ensure_ascii=False), flush=True)

    # RR1 재순위(표본)
    sample = random.Random(42).sample(rows, SAMPLE)
    rer = CrossEncoder(RER, revision=RER_REV, device="cpu", max_length=512)
    text_of = dict(zip(ids, texts))
    rr1 = {}
    for r in sample:
        cand = r3[r["question_id"]][:RERANK_TOP]
        sc = rer.predict([(r["question"], text_of[d]) for d in cand], batch_size=10, show_progress_bar=False)
        rr1[r["question_id"]] = [cand[i] for i in np.argsort(-sc)]
    summary["sample_seed"] = 42
    summary["R3_sample"] = metrics(r3, sample)
    summary["RR1_sample"] = metrics(rr1, sample)
    print(json.dumps({k: summary[k] for k in ("R3_sample", "RR1_sample")}, ensure_ascii=False))

    for name, ranked in (("R3_top20", r3), ("V1_top20", v1), ("H1", h1), ("RR1_sample", rr1)):
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for q, lst in ranked.items():
                f.write(json.dumps({"question_id": q, "top": lst[:POOL]}, ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
