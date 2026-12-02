"""토큰 예산 재배분 실험 입력: 최종 설정(FW)의 검색·조립을 입력 한도만 줄여 다시 만든다. 계획은 report.md.
L384 = 입력 한도 1,664 + max_tokens 384, L512 = 입력 한도 1,536 + max_tokens 512 (합계 2,048). 문항은 개발 40 + 개발 2세트(80).
question_id: L384 = 1400000+원래 ID, L512 = 1500000+원래 ID. 지시문(P0)·온도(0)는 그대로, 생성 설정의 max_tokens만 다르다.
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/token-budget/build_prompts_budget.py --tokenizer <tokenizer.json>
→ base-run/exp_budget/prompts_budget.jsonl (있으면 멈춤). 호출은 run_dev.py --generation-from-file."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "rag-next"))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "context-model-check"))
import run_context as rc
import run_improve as ri
from build_prompts import GEN
from run_retrieval import expected_id

CASES = {"L384": (1664, 384, 1400000), "L512": (1536, 512, 1500000)}
OUT = ROOT.parent / "base-run" / "exp_budget" / "prompts_budget.jsonl"
DOCS = ROOT.parent / "docs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    assert not a.out.exists(), f"{a.out} 이미 있음"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(str(a.tokenizer))
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)
    docs = {d["document_id"]: d for d in map(json.loads, (ri.PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    ids = list(docs)
    comp_of = [{r["company"] for r in docs[i]["source_references"]} for i in ids]
    companies = sorted(set().union(*comp_of))
    bm = BM25Okapi([ri.TOK(f"{head(docs[i])}\n{docs[i]['text']}") for i in ids], k1=ri.K1, b=ri.B)
    want = set(json.loads((DOCS / "개발문항-40-목록.json").read_text(encoding="utf-8"))["question_ids"]) | \
        set(json.loads((DOCS / "개발문항-2세트-목록.json").read_text(encoding="utf-8"))["question_ids"])
    rows = sorted((r for r in map(json.loads, (ri.PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()) if r["question_id"] in want), key=lambda r: r["question_id"])
    assert len(rows) == len(want) == 80
    fw = {}
    for run in ("exp_dev40_new", "exp_rag_next"):
        for l in (ROOT.parent / "base-run" / run / "prompts_rn.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r["setting"] == "FW":
                fw[r["orig_question_id"]] = r
    out, stat = [], {}
    for name, (limit, max_tokens, base) in CASES.items():
        rc.LIMIT = ri.LIMIT = limit  # 조립(assemble)과 줄이기(fit)가 같은 한도를 쓰도록 둘 다 바꾼다
        same = win = 0
        for r in rows:
            q, gold = r["question"], expected_id(r)
            s = bm.get_scores(ri.TOK(q))
            top = ids[int(np.argmax(s))]
            comp = ri.detect_company(q, companies)
            ftop = top
            if comp:
                allowed = [j for j in range(len(ids)) if comp in comp_of[j]]
                if allowed:
                    ftop = ids[max(allowed, key=lambda j: s[j])]
            fu, fn = rc.assemble(tk, [(head(docs[ftop]), docs[ftop]["text"])], q)
            bh = f"[문서 1] {head(docs[ftop])}\n"
            budget = limit - len(tk.encode(rc.chat(rc.user_msg([bh], q))).ids) - ri.MARGIN
            body = ri.Window(docs[ftop]["text"], ntok).best(set(ri.TOK(q)), budget) if ntok(docs[ftop]["text"]) > budget else None
            user, n = (fu, fn) if body is None else ri.fit(tk, [bh + body], q)
            assert n <= limit, (name, r["question_id"], n)
            same += user == fw[r["question_id"]]["user"]
            win += body is not None
            out.append({"question_id": base + r["question_id"], "setting": name, "orig_question_id": r["question_id"], "company": r["company"],
                        "doc_type": r["doc_type"], "doc_title": "(검색 문서)", "expected_document_ids": [gold], "context": [[ftop, None]],
                        "gold_in_context": ftop == gold, "same_input_as_FW": user == fw[r["question_id"]]["user"], "tokens": n, "user": user,
                        "system": rc.SYSTEM, "generation": {**GEN, "max_tokens": max_tokens}})
        stat[name] = (limit, max_tokens, same, win)
    with a.out.open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    for name, (limit, mt, same, win) in stat.items():
        print(f"{name}: 입력 한도 {limit} + max_tokens {mt} → FW와 입력이 글자까지 같은 문항 {same}/80, 관련 부분 자르기 적용 {win}/80, 최대 입력 {max(o['tokens'] for o in out if o['setting'] == name)}")


if __name__ == "__main__":
    main()
