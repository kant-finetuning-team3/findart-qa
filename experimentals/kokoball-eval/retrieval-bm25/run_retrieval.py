"""검색 비교 실험(BM25). 계획과 채택 규칙은 report.md.

사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/retrieval-bm25/run_retrieval.py <실행이름> [--out 결과폴더]
  실행이름: B0 | R1 | R1_R2 | B0_R2 | R4   (config.yaml 참고)
- R4는 "질문의 회사를 서비스가 알고 있다"고 가정한 상한 시뮬레이션이다(데이터의 회사 메타데이터로 색인을 그 회사 지문으로 좁힘).
- 질문 문장만 검색기에 넣고, 정답 지문 ID는 채점에만 쓴다(검색기·색인에 넣지 않음).
- 문항별 순위(전문)는 --out 폴더에 저장한다(레포 밖). 요약 지표만 화면에 출력한다.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[3]
PREPARED = ROOT / "data" / "prepared"
K = 5
RUNS = {  # 실행이름: (출처 한 줄 추가, 토큰화, 회사 필터)
    "B0": (False, "whitespace", False),
    "R1": (True, "whitespace", False),
    "B0_R2": (False, "bigram", False),
    "R1_R2": (True, "bigram", False),
    "R4": (True, "bigram", True),
}


def whitespace(text: str) -> list[str]:
    return text.split()  # LangChain BM25Retriever 기본 전처리와 같다


def bigram(text: str) -> list[str]:
    out = []
    for tok in text.split():
        out.extend([tok] if len(tok) < 2 else [tok[i:i + 2] for i in range(len(tok) - 1)])
    return out


assert bigram("SK하이닉스의 매출") == ["SK", "K하", "하이", "이닉", "닉스", "스의", "매출"]


def expected_id(row) -> str:
    ids = row["expected_document_ids"]
    ids = json.loads(ids.replace("'", '"')) if isinstance(ids, str) else ids
    assert len(ids) == 1, row["question_id"]
    return ids[0]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=sorted(RUNS))
    ap.add_argument("--out", type=Path, default=ROOT.parent / "base-run" / "exp_retrieval")
    args = ap.parse_args()
    with_source, tok, company_filter = RUNS[args.run]
    pre = whitespace if tok == "whitespace" else bigram

    doc_path, q_path = PREPARED / "rag_documents.jsonl", PREPARED / "qa_train_dev_candidates.jsonl"
    docs = []
    for d in map(json.loads, doc_path.read_text(encoding="utf-8").splitlines()):
        src = d["source_references"][0]
        assert len({s["company"] for s in d["source_references"]}) == 1  # 지문마다 회사는 하나(확인함)
        head = f"{src['company']} {src['doc_type']}\n" if with_source else ""
        docs.append(Document(page_content=head + d["text"], metadata={"document_id": d["document_id"], "company": src["company"]}))
    if company_filter:  # 회사별 색인. IDF가 회사 안에서 계산되는 것도 '회사를 알 때'의 일부로 본다
        by_company = {}
        for d in docs:
            by_company.setdefault(d.metadata["company"], []).append(d)
        retrievers = {c: BM25Retriever.from_documents(ds, k=K, preprocess_func=pre) for c, ds in by_company.items()}
    else:
        retriever = BM25Retriever.from_documents(docs, k=K, preprocess_func=pre)

    rows = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines()]
    out_rows, hit = [], {1: 0, 3: 0, 5: 0}
    sub = {True: {"n": 0, "r1": 0}, False: {"n": 0, "r1": 0}}
    mrr = 0.0
    for r in rows:
        r_used = retrievers[r["company"]] if company_filter else retriever
        got = [d.metadata["document_id"] for d in r_used.invoke(r["question"])]
        gold = expected_id(r)
        rank = got.index(gold) + 1 if gold in got else None
        for k in hit:
            hit[k] += bool(rank and rank <= k)
        mrr += 1 / rank if rank else 0
        named = r["company"] in r["question"]
        sub[named]["n"] += 1
        sub[named]["r1"] += rank == 1
        out_rows.append({"question_id": r["question_id"], "company_in_question": named, "gold": gold, "top": got, "rank": rank})

    n = len(rows)
    summary = {
        "run": args.run, "with_source": with_source, "tokenizer": tok, "company_filter": company_filter, "k": K, "n_questions": n,
        "recall@1": round(hit[1] / n, 4), "recall@3": round(hit[3] / n, 4), "recall@5": round(hit[5] / n, 4),
        "mrr@5": round(mrr / n, 4),
        "recall@1_company_named": round(sub[True]["r1"] / sub[True]["n"], 4), "n_company_named": sub[True]["n"],
        "recall@1_company_not_named": round(sub[False]["r1"] / sub[False]["n"], 4), "n_company_not_named": sub[False]["n"],
        "data_sha256": {"rag_documents": sha(doc_path), "qa_train_dev_candidates": sha(q_path)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.run}.jsonl"
    assert not target.exists(), f"{target} 이미 있음(실행 기록은 덮어쓰지 않음)"
    with target.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / f"{args.run}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
