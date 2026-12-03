"""탐색으로 고른 설정(tuning/report.md)으로 개발 40문항 프롬프트를 만든다: C0N(지문 1개), CH8N(800토큰·겹침 100 청크).
검색은 tune_grid와 같은 직접 구현 BM25(BM25Okapi, strip_bi, k1=1.2, b=0.9)다(탐색 결과와 같은 조건).
사용: <venv>/python build_prompts2.py --ids <개발문항-40-목록.json> --tokenizer <tokenizer.json> --out <prompts.jsonl>
question_id: C0N = 300000+원래 ID, CH8N = 400000+원래 ID. 시스템 지시·생성 설정은 build_prompts.py와 같다."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tuning"))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
from build_prompts import GEN, PREPARED  # 같은 생성 설정
from run_chunk import MARGIN
from run_context import LIMIT, SYSTEM, assemble, chat, user_msg
from tune_grid import TOKENIZERS, chunk_with_overlap

TOK, K1, B, SIZE, OVERLAP = TOKENIZERS["strip_bi"], 1.2, 0.9, 800, 100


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
    pids = list(docs)
    pbm = BM25Okapi([TOK(f"{head(d)}\n{d['text']}") for d in docs.values()], k1=K1, b=B)
    cmeta, ctexts = [], []
    for k, d in docs.items():
        for i, c in enumerate(chunk_with_overlap(d["text"], ntok, SIZE, OVERLAP)):
            cmeta.append({"id": k, "chunk": i, "body": c, "head": head(d), "tok": ntok(c)})
            ctexts.append(f"{head(d)}\n{c}")
    cbm = BM25Okapi([TOK(t) for t in ctexts], k1=K1, b=B)

    ids = set(json.loads(a.ids.read_text(encoding="utf-8"))["question_ids"])
    rows = sorted((r for r in map(json.loads, (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()) if r["question_id"] in ids), key=lambda x: x["question_id"])
    assert len(rows) == len(ids) == 40
    out = []
    for r in rows:
        q = r["question"]
        gold = r["expected_document_ids"]
        gold = json.loads(gold.replace("'", '"')) if isinstance(gold, str) else gold
        top = pids[int(np.argmax(pbm.get_scores(TOK(q))))]
        user, n = assemble(tk, [(head(docs[top]), docs[top]["text"])], q)
        ctx = [[top, None]]
        out.append(("C0N", 300000, r, gold, ctx, n, user))
        blocks, used = [], []
        total = len(tk.encode(chat(user_msg([], q))).ids) + MARGIN
        for i in np.argsort(-cbm.get_scores(TOK(q)))[:20]:
            m = cmeta[i]
            bh = f"[문서 {len(blocks) + 1}] {m['head']}\n"
            cost = ntok(bh) + m["tok"] + 2
            if total + cost <= LIMIT:
                blocks.append(bh + m["body"]); used.append([m["id"], m["chunk"]]); total += cost
        user = user_msg(blocks, q)
        n = len(tk.encode(chat(user)).ids)
        while n > LIMIT:
            blocks.pop(); used.pop(); user = user_msg(blocks, q); n = len(tk.encode(chat(user)).ids)
        out.append(("CH8N", 400000, r, gold, used, n, user))
    with a.out.open("w", encoding="utf-8") as f:
        for s, base, r, gold, ctx, n, user in out:
            f.write(json.dumps({"question_id": base + r["question_id"], "setting": s, "orig_question_id": r["question_id"],
                                "company": r["company"], "doc_type": r["doc_type"], "doc_title": "(검색 문서)",
                                "expected_document_ids": gold, "context": ctx, "gold_in_context": any(c[0] in gold for c in ctx),
                                "tokens": n, "user": user, "system": SYSTEM, "generation": GEN}, ensure_ascii=False) + "\n")
    assert max(o[5] for o in out) <= LIMIT
    for s in ("C0N", "CH8N"):
        xs = [o for o in out if o[0] == s]
        print(s, "정답 지문 포함", sum(any(c[0] in o[3] for c in o[4]) for o in xs), "/", len(xs), "최대 입력", max(o[5] for o in xs))


if __name__ == "__main__":
    main()
