"""①+③ 합친 설정(회사명 필터로 고른 1위 지문 + 관련 부분 자르기)의 근거 수치 포함을 잰다. report.md "공통 조건"의 사전 규칙
("채택된 것이 여러 개면 합친 설정을 검증용에서 한 번 더 잰다")에 따른 실행. 결과: base-run/exp_rag_next/combo_summary.json"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_improve import B, K1, LIMIT, MARGIN, OUT, PREPARED, TOK, Window, assemble, chat, detect_company, evidence_numbers, expected_id, fit, user_msg


def main() -> None:
    target = OUT / "combo_summary.json"
    assert not target.exists(), "이미 실행함"
    tk = Tokenizer.from_file(sys.argv[1])
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)
    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    ids = list(docs)
    comp_of = [{r["company"] for r in docs[i]["source_references"]} for i in ids]
    companies = sorted(set().union(*comp_of))
    bm = BM25Okapi([TOK(f"{head(docs[i])}\n{docs[i]['text']}") for i in ids], k1=K1, b=B)
    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    gold_ids = sorted({expected_id(r) for r in rows})
    random.Random(42).shuffle(gold_ids)
    tune_set = set(gold_ids[: len(gold_ids) // 2])
    doc_tok, windows, res = {i: ntok(docs[i]["text"]) for i in ids}, {}, {"tune": [], "valid": []}
    for r in rows:
        q, gold = r["question"], expected_id(r)
        ref = r["reference_answers"][0]["answer"] if isinstance(r["reference_answers"], list) else str(r["reference_answers"])
        ev = evidence_numbers(ref, docs[gold]["text"])
        if not ev:
            continue
        s = bm.get_scores(TOK(q))
        top = ids[int(np.argmax(s))]
        comp = detect_company(q, companies)
        if comp:
            allowed = [j for j in range(len(ids)) if comp in comp_of[j]]
            if allowed:
                top = ids[max(allowed, key=lambda j: s[j])]
        bh = f"[문서 1] {head(docs[top])}\n"
        budget = LIMIT - len(tk.encode(chat(user_msg([bh], q))).ids) - MARGIN
        body = None
        if doc_tok[top] > budget:
            windows.setdefault(top, Window(docs[top]["text"], ntok))
            body = windows[top].best(set(TOK(q)), budget)
        user, n = assemble(tk, [(head(docs[top]), docs[top]["text"])], q) if body is None else fit(tk, [bh + body], q)
        assert n <= LIMIT
        res["tune" if gold in tune_set else "valid"].append(all(x in user for x in ev))
    out = {h: {"n_with_evidence": len(v), "evidence_all_kept_filter_window": round(sum(v) / len(v), 4)} for h, v in res.items()}
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
