"""개발 40문항에 대해 C0(지문 1개)·CH800(청크) 방식으로 검색·조립한 프롬프트 파일을 만든다. 계획은 report.md.

사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/context-model-check/build_prompts.py \
    --ids <개발문항-40-목록.json> --tokenizer <qwen3-14b tokenizer.json> --out <prompts.jsonl>
- question_id: C0는 100000+원래 ID, CH800은 200000+원래 ID (한 파일로 Colab에서 한 번에 돌리기 위해).
- 시스템 지시·생성 설정은 1~3차와 같다(base-run/run_dev.py가 같은지 확인한다).
"""
import argparse
import json
import sys
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_chunk import MARGIN, chunk_text  # CH800과 같은 청크 규칙
from run_context import LIMIT, SYSTEM, assemble, chat, user_msg  # C0와 같은 조립 규칙
from run_retrieval import bigram  # R3와 같은 토큰화

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
GEN = {"max_tokens": 256, "temperature": 0, "top_p": 1, "top_k": -1, "repetition_penalty": 1,
       "frequency_penalty": 0, "presence_penalty": 0, "seed": 42}  # 1~3차와 같음


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert not a.out.exists(), f"{a.out} 이미 있음"
    tk = Tokenizer.from_file(str(a.tokenizer))
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)

    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    passage_ret = BM25Retriever.from_documents(
        [Document(page_content=f"{head(d)}\n{d['text']}", metadata={"id": k}) for k, d in docs.items()], k=1, preprocess_func=bigram)
    chunks = []
    for k, d in docs.items():
        for i, c in enumerate(chunk_text(d["text"], ntok, 800)):
            chunks.append(Document(page_content=f"{head(d)}\n{c}", metadata={"id": k, "chunk": i, "body": c, "head": head(d), "tok": ntok(c)}))
    chunk_ret = BM25Retriever.from_documents(chunks, k=20, preprocess_func=bigram)

    ids = set(json.loads(a.ids.read_text(encoding="utf-8"))["question_ids"])
    rows = [r for r in map(json.loads, (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()) if r["question_id"] in ids]
    assert len(rows) == len(ids) == 40
    out = []
    for r in sorted(rows, key=lambda x: x["question_id"]):
        q = r["question"]
        top = passage_ret.invoke(q)[0].metadata["id"]
        user, n = assemble(tk, [(head(docs[top]), docs[top]["text"])], q)
        out.append({"question_id": 100000 + r["question_id"], "setting": "C0", "context": [[top, None]], "tokens": n, "user": user})
        blocks, used = [], []
        total = len(tk.encode(chat(user_msg([], q))).ids) + MARGIN
        for d in chunk_ret.invoke(q):
            bh = f"[문서 {len(blocks) + 1}] {d.metadata['head']}\n"
            cost = ntok(bh) + d.metadata["tok"] + 2
            if total + cost <= LIMIT:
                blocks.append(bh + d.metadata["body"])
                used.append([d.metadata["id"], d.metadata["chunk"]])
                total += cost
        user = user_msg(blocks, q)
        n = len(tk.encode(chat(user)).ids)
        while n > LIMIT:
            blocks.pop(); used.pop()
            user = user_msg(blocks, q)
            n = len(tk.encode(chat(user)).ids)
        out.append({"question_id": 200000 + r["question_id"], "setting": "CH800", "context": used, "tokens": n, "user": user})
    with a.out.open("w", encoding="utf-8") as f:
        for o, r in zip(out, [x for x in sorted(rows, key=lambda x: x["question_id"]) for _ in range(2)]):
            gold = r["expected_document_ids"]
            gold = json.loads(gold.replace("'", '"')) if isinstance(gold, str) else gold
            f.write(json.dumps({"question_id": o["question_id"], "setting": o["setting"], "orig_question_id": r["question_id"],
                                "company": r["company"], "doc_type": r["doc_type"], "doc_title": "(검색 문서)",
                                "expected_document_ids": gold, "context": o["context"], "gold_in_context": any(c[0] in gold for c in o["context"]),
                                "tokens": o["tokens"], "user": o["user"], "system": SYSTEM, "generation": GEN}, ensure_ascii=False) + "\n")
    assert max(o["tokens"] for o in out) <= LIMIT
    for s in ("C0", "CH800"):
        rs = [json.loads(l) for l in a.out.read_text(encoding="utf-8").splitlines() if json.loads(l)["setting"] == s]
        print(s, "정답 지문 포함", sum(x["gold_in_context"] for x in rs), "/", len(rs), "최대 입력", max(x["tokens"] for x in rs))


if __name__ == "__main__":
    main()
