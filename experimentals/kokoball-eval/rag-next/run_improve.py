"""① 회사명 필터, ② 남는 공간 채우기, ③ 관련 부분 자르기 (자동 지표). 계획과 채택 규칙은 report.md.

사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/rag-next/run_improve.py --tokenizer <qwen3-14b tokenizer.json>
- 모델은 호출하지 않는다. 참고 답변은 근거 수치를 뽑는 데만 쓰고(채점), 검색·조립 로직에는 넘기지 않는다.
- 결과: base-run/exp_rag_next/improve_summary.json, improve_rows.jsonl (있으면 멈춤)
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tuning"))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_chunk import MARGIN, SEP
from run_context import LIMIT, assemble, chat, evidence_numbers, user_msg
from run_retrieval import expected_id
from tune_grid import TOKENIZERS

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
OUT = ROOT.parent / "base-run" / "exp_rag_next"
TOK, K1, B = TOKENIZERS["strip_bi"], 1.2, 0.9
FILL_MIN = 100  # ② 남은 공간이 이보다 작으면 2위를 넣지 않는다(제가 정한 값)
HEADING = re.compile(r"^#|^\(\d+\)|^[가-하]\.\s")


def is_heading(line):  # run_chunk.chunk_text와 같은 소제목 규칙
    return bool(HEADING.match(line)) or (line.startswith("**") and line.rstrip().endswith("**"))


def line_context(lines):
    """줄마다 (가장 가까운 앞 소제목 줄 번호, 속한 표의 머리글 줄 번호들)."""
    out, heading, header, prev_table = [], None, [], False
    for i, line in enumerate(lines):
        is_table = line.startswith("|")
        if is_table and not prev_table:
            header = [i]
        elif is_table and len(header) == 1 and SEP.match(line):
            header.append(i)
        elif not is_table:
            header = []
        out.append((heading, list(header) if is_table else []))
        if is_heading(line):
            heading = i
        prev_table = is_table
    return out


def detect_company(question, companies):
    """질문에 글자 그대로 있는 회사명. 겹치면 가장 긴 이름, 서로 다른 회사가 둘 이상이면 None."""
    hits = [c for c in companies if c in question]
    if not hits:
        return None
    longest = max(hits, key=len)
    others = [c for c in hits if c not in longest]
    return None if others else longest


assert detect_company("SK하이닉스의 매출", ["SK", "SK하이닉스", "LG"]) == "SK하이닉스"
assert detect_company("LG와 SK하이닉스 비교", ["SK하이닉스", "LG"]) is None


class Window:
    """③ 한도보다 긴 지문에서 질문 토큰을 가장 많이 담는 연속 줄 구간(+표 머리글·소제목)을 고른다."""

    def __init__(self, text, ntok):
        self.lines = text.split("\n")
        self.tok = [ntok(l) + 1 for l in self.lines]
        self.sets = [set(TOK(l)) for l in self.lines]
        self.ctx = line_context(self.lines)

    def prefix(self, s):
        heading, header = self.ctx[s]
        pre = ([heading] if heading is not None else []) + [h for h in header if h < s]
        return pre

    def best(self, qset, budget):
        score = [len(qset & st) for st in self.sets]
        n, best, e, tot, sc = len(self.lines), (-1, 0, 0), 0, 0, 0
        for s in range(n):
            if e < s:
                e, tot, sc = s, 0, 0
            pre_tok = sum(self.tok[p] for p in self.prefix(s))
            while e < n and pre_tok + tot + self.tok[e] <= budget:
                tot += self.tok[e]
                sc += score[e]
                e += 1
            if e > s and sc > best[0]:
                best = (sc, s, e)
            if e > s:
                tot -= self.tok[s]
                sc -= score[s]
        sc, s, e = best
        if sc < 0:  # 한 줄도 예산에 안 들어가는 드문 경우: 호출한 쪽이 앞에서부터 자르기로 대신한다
            return None
        return "\n".join(self.lines[i] for i in self.prefix(s)) + ("\n" if self.prefix(s) else "") + "\n".join(self.lines[s:e])


def fit(tk, blocks, q):
    """한도를 넘으면 마지막 블록의 끝 줄을 하나씩 뺀다."""
    user = user_msg(blocks, q)
    n = len(tk.encode(chat(user)).ids)
    while n > LIMIT:
        lines = blocks[-1].split("\n")
        if len(lines) <= 2:
            ids = tk.encode(blocks[-1], add_special_tokens=False).ids
            blocks[-1] = tk.decode(ids[: -(n - LIMIT) - 2])
        else:
            blocks[-1] = "\n".join(lines[:-1])
        user = user_msg(blocks, q)
        n = len(tk.encode(chat(user)).ids)
    return user, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    a = ap.parse_args()
    assert not (OUT / "improve_summary.json").exists(), "이미 실행함(덮어쓰지 않음)"
    OUT.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(str(a.tokenizer))
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)

    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    ids = list(docs)
    comp_of = [{r["company"] for r in docs[i]["source_references"]} for i in ids]
    companies = sorted(set().union(*comp_of))
    bm = BM25Okapi([TOK(f"{head(docs[i])}\n{docs[i]['text']}") for i in ids], k1=K1, b=B)
    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    ref = {r["question_id"]: (r["reference_answers"][0]["answer"] if isinstance(r["reference_answers"], list) else str(r["reference_answers"])) for r in rows}

    gold_ids = sorted({expected_id(r) for r in rows})  # tune_grid.py와 같은 분할
    random.Random(42).shuffle(gold_ids)
    tune_set = set(gold_ids[: len(gold_ids) // 2])

    doc_tok = {i: ntok(docs[i]["text"]) for i in ids}
    windows = {}
    rec = []
    for r in rows:
        q, qid, gold = r["question"], r["question_id"], expected_id(r)
        s = bm.get_scores(TOK(q))
        order = np.argsort(-s)
        top1, top2 = ids[order[0]], ids[order[1]]
        comp = detect_company(q, companies)
        f_top1 = top1
        if comp:
            allowed = [j for j in range(len(ids)) if comp in comp_of[j]]
            if allowed:
                f_top1 = ids[max(allowed, key=lambda j: s[j])]
        ev = evidence_numbers(ref[qid], docs[gold]["text"])

        def kept(user):
            return None if not ev else all(x in user for x in ev)

        def front(did):
            return assemble(tk, [(head(docs[did]), docs[did]["text"])], q)

        def window(did):
            bh = f"[문서 1] {head(docs[did])}\n"
            budget = LIMIT - len(tk.encode(chat(user_msg([bh], q))).ids) - MARGIN
            if doc_tok[did] <= budget:
                return front(did)
            if did not in windows:
                windows[did] = Window(docs[did]["text"], ntok)
            body = windows[did].best(set(TOK(q)), budget)
            return front(did) if body is None else fit(tk, [bh + body], q)

        def fill(did, second):
            user, n = front(did)
            room = LIMIT - n
            if room < FILL_MIN:
                return user, n, False
            body1 = user[len("검색 문서:\n"): user.rindex("\n\n질문: ")]
            bh2 = f"[문서 2] {head(docs[second])}\n"
            ids2 = tk.encode(docs[second]["text"], add_special_tokens=False).ids[: room]
            user2, n2 = fit(tk, [body1, bh2 + tk.decode(ids2)], q)
            return user2, n2, True

        out = {"question_id": qid, "half": "tune" if gold in tune_set else "valid", "company": comp,
               "company_ok": None if comp is None else comp in comp_of[ids.index(gold)], "has_ev": bool(ev),
               "base_top1": top1 == gold, "filter_top1": f_top1 == gold, "base_top2_gold": top2 == gold}
        u, n = front(top1)
        out["base_kept"], out["max_tok"] = kept(u), n
        u, n = front(f_top1)
        out["filter_kept"] = kept(u)
        u, n, used = fill(top1, top2)
        out["fill_kept"], out["fill_used"], out["fill_gold_in"] = kept(u), used, (top1 == gold) or (used and top2 == gold)
        out["max_tok"] = max(out["max_tok"], n)
        u, n = window(top1)
        out["window_kept"], out["max_tok"] = kept(u), max(out["max_tok"], n)
        u, n = front(gold)
        out["gold_front_kept"] = kept(u)
        u, n = window(gold)
        out["gold_window_kept"], out["max_tok"] = kept(u), max(out["max_tok"], n)
        assert out["max_tok"] <= LIMIT, (qid, out["max_tok"])
        rec.append(out)

    def rate(rs, key):
        xs = [x[key] for x in rs if x[key] is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    summary = {}
    for half in ("tune", "valid", "all"):
        rs = [x for x in rec if half == "all" or x["half"] == half]
        cs = [x for x in rs if x["company"]]
        summary[half] = {
            "n": len(rs), "n_with_evidence": sum(x["has_ev"] for x in rs),
            "recall@1_base": rate(rs, "base_top1"), "recall@1_filter": rate(rs, "filter_top1"),
            "company_detected": len(cs), "company_detected_correct": sum(bool(x["company_ok"]) for x in cs),
            "recall@1_base_on_detected": rate(cs, "base_top1"), "recall@1_filter_on_detected": rate(cs, "filter_top1"),
            "evidence_all_kept": {k: rate(rs, f"{k}_kept") for k in ("base", "filter", "fill", "window", "gold_front", "gold_window")},
            "fill_used": sum(x["fill_used"] for x in rs), "gold_in_context_base": rate(rs, "base_top1"), "gold_in_context_fill": rate(rs, "fill_gold_in"),
            "max_input_tokens": max(x["max_tok"] for x in rs)}
    # 자가 점검: 기준선 근거 수치 포함(검증용)이 설정 탐색의 C0 검증값 0.5409와 같아야 한다
    print("자가 점검 기준선 검증용 근거 수치 모두 포함", summary["valid"]["evidence_all_kept"]["base"], "(설정 탐색 0.5409)")
    assert abs(summary["valid"]["evidence_all_kept"]["base"] - 0.5409) < 0.003
    with (OUT / "improve_rows.jsonl").open("w", encoding="utf-8") as f:
        for x in rec:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    (OUT / "improve_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
