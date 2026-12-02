"""개발 2세트 40문항 × B(기준선)·F(① 회사명 필터)·FW(①+③ 관련 부분 자르기) 프롬프트를 만든다. 설계는 report.md "모델 답변 확인 설계".
question_id: B = 500000+원래 ID, F = 600000+, FW = 700000+. 시스템 지시·생성 설정은 build_prompts.py(1~3차)와 같다.
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/rag-next/build_prompts3.py --tokenizer <tokenizer.json> → base-run/exp_rag_next/prompts_rn.jsonl"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "context-model-check"))
from build_prompts import GEN  # 1~3차와 같은 생성 설정
from run_improve import B, K1, LIMIT, MARGIN, OUT, PREPARED, TOK, Window, assemble, chat, detect_company, expected_id, fit, user_msg
from run_context import SYSTEM

BASE = {"B": 500000, "F": 600000, "FW": 700000}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT / "prompts_rn.jsonl", help="재현 확인용으로 다른 곳에 만들 때")
    ap.add_argument("--ids", type=Path, default=HERE.parents[3] / "docs" / "개발문항-2세트-목록.json", help="문항 ID 목록(기본: 개발 2세트)")
    a = ap.parse_args()
    target = a.out
    assert not target.exists(), f"{target} 이미 있음"
    tk = Tokenizer.from_file(str(a.tokenizer))
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)
    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    ids = list(docs)
    comp_of = [{r["company"] for r in docs[i]["source_references"]} for i in ids]
    companies = sorted(set().union(*comp_of))
    bm = BM25Okapi([TOK(f"{head(docs[i])}\n{docs[i]['text']}") for i in ids], k1=K1, b=B)
    want = set(json.loads(a.ids.read_text(encoding="utf-8"))["question_ids"])
    rows = sorted((r for r in map(json.loads, (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()) if r["question_id"] in want), key=lambda r: r["question_id"])
    assert len(rows) == 40
    out = []
    for r in rows:
        q, gold = r["question"], expected_id(r)
        s = bm.get_scores(TOK(q))
        top = ids[int(np.argmax(s))]
        comp = detect_company(q, companies)
        ftop = top
        if comp:
            allowed = [j for j in range(len(ids)) if comp in comp_of[j]]
            if allowed:
                ftop = ids[max(allowed, key=lambda j: s[j])]
        bu, bn = assemble(tk, [(head(docs[top]), docs[top]["text"])], q)
        fu, fn = assemble(tk, [(head(docs[ftop]), docs[ftop]["text"])], q)
        bh = f"[문서 1] {head(docs[ftop])}\n"
        budget = LIMIT - len(tk.encode(chat(user_msg([bh], q))).ids) - MARGIN
        body = Window(docs[ftop]["text"], ntok).best(set(TOK(q)), budget) if ntok(docs[ftop]["text"]) > budget else None
        wu, wn = (fu, fn) if body is None else fit(tk, [bh + body], q)
        for name, did, user, n in (("B", top, bu, bn), ("F", ftop, fu, fn), ("FW", ftop, wu, wn)):
            assert n <= LIMIT
            out.append({"question_id": BASE[name] + r["question_id"], "setting": name, "orig_question_id": r["question_id"],
                        "company": r["company"], "doc_type": r["doc_type"], "doc_title": "(검색 문서)", "expected_document_ids": [gold],
                        "context": [[did, None]], "gold_in_context": did == gold, "company_detected": comp, "window_used": name == "FW" and body is not None,
                        "tokens": n, "user": user, "system": SYSTEM, "generation": GEN})
    with target.open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    for name in BASE:
        xs = [o for o in out if o["setting"] == name]
        print(name, "정답 지문 입력", sum(o["gold_in_context"] for o in xs), "/ 40, 관련 부분 자르기 적용", sum(o["window_used"] for o in xs),
              ", 최대 입력", max(o["tokens"] for o in xs))
    print("서로 다른 프롬프트: B≠F", sum(out[i]["user"] != out[i + 1]["user"] for i in range(0, 120, 3)), "/ F≠FW", sum(out[i + 1]["user"] != out[i + 2]["user"] for i in range(0, 120, 3)))


if __name__ == "__main__":
    main()
