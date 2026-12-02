"""D0(완전 기본 설정) 프롬프트: 개발 40문항 + 개발 2세트(80문항). 계획은 report.md "완전 기본 설정(D0) 베이스라인".
D0 = LangChain BM25Retriever 기본(공백 토큰화, k1=1.5, b=0.75, 색인에 지문 본문만) 1위 지문 1개를 앞에서부터 1,792토큰까지.
question_id: D0 = 1000000 + 원래 ID. 시스템 지시·생성 설정은 build_prompts3.py(B·F·FW)와 같다.
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/rag-next/build_prompts_d0.py --tokenizer <tokenizer.json> [--out 파일]
자가 점검: 같은 검색기로 질문 12,016개의 정답 지문 1위 비율을 다시 계산해 앞 실험 B0(0.3361)과 같은지 확인한다."""
import argparse
import json
import sys
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
sys.path.insert(0, str(HERE.parent / "context-model-check"))
from build_prompts import GEN
from run_context import LIMIT, SYSTEM, assemble
from run_retrieval import expected_id

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
DOCS = ROOT.parent / "docs"
BASE = 1000000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "base-run" / "exp_d0" / "prompts_d0.jsonl")
    ap.add_argument("--ids", type=Path, help="문항 ID 목록 JSON 하나만 쓴다(개발 3세트 확인용). 없으면 개발 40 + 개발 2세트 80문항")
    a = ap.parse_args()
    assert not a.out.exists(), f"{a.out} 이미 있음"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(str(a.tokenizer))
    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    retriever = BM25Retriever.from_documents(
        [Document(page_content=d["text"], metadata={"id": k}) for k, d in docs.items()], k=1)  # 기본: 공백 토큰화, k1=1.5, b=0.75
    allrows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    hit = sum(retriever.invoke(r["question"])[0].metadata["id"] == expected_id(r) for r in allrows) / len(allrows)
    print(f"자가 점검: 기본 검색 정답 지문 1위 {hit:.4f} (앞 실험 B0 0.3361)")
    assert abs(hit - 0.3361) < 0.003, hit
    ids_of = lambda f: set(json.loads(f.read_text(encoding="utf-8"))["question_ids"])
    want = ids_of(a.ids) if a.ids else ids_of(DOCS / "개발문항-40-목록.json") | ids_of(DOCS / "개발문항-2세트-목록.json")
    rows = sorted((r for r in allrows if r["question_id"] in want), key=lambda r: r["question_id"])
    assert len(rows) == len(want) == (40 if a.ids else 80)
    out = []
    for r in rows:
        q, gold = r["question"], expected_id(r)
        top = retriever.invoke(q)[0].metadata["id"]
        user, n = assemble(tk, [(head(docs[top]), docs[top]["text"])], q)
        assert n <= LIMIT
        out.append({"question_id": BASE + r["question_id"], "setting": "D0", "orig_question_id": r["question_id"], "company": r["company"],
                    "doc_type": r["doc_type"], "doc_title": "(검색 문서)", "expected_document_ids": [gold], "context": [[top, None]],
                    "gold_in_context": top == gold, "tokens": n, "user": user, "system": SYSTEM, "generation": GEN})
    with a.out.open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"D0 {len(out)}개 저장, 정답 지문이 입력에 든 문항 {sum(o['gold_in_context'] for o in out)}/{len(out)}, 최대 입력 {max(o['tokens'] for o in out)}")


if __name__ == "__main__":
    main()
