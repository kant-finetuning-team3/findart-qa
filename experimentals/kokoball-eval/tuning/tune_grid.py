"""설정 탐색(n-gram, BM25 매개변수, 청크 크기·겹침). 계획과 채택 규칙은 report.md.

사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/tuning/tune_grid.py --tokenizer <qwen3-14b tokenizer.json> [--out 폴더]
- 지문을 시드 42로 탐색용/검증용 절반으로 나누고(지문 단위), 값은 탐색용에서만 고른다.
- 모델은 호출하지 않는다. 결과는 --out 폴더의 JSON(단계마다 저장)과 화면 표로 남는다.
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
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_chunk import MARGIN, chunk_text  # 기존 청크 규칙(줄 단위, 표 머리글 재부착)
from run_context import LIMIT, chat, evidence_numbers, user_msg
from run_retrieval import bigram, expected_id, whitespace

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
POOL = 20
PARTICLES = ("에서는", "에서", "으로", "에게", "까지", "부터", "의", "은", "는", "이", "가", "을", "를", "에", "와", "과", "로", "도")


def trigram(text):
    out = []
    for tok in text.split():
        out.extend([tok] if len(tok) < 3 else [tok[i:i + 3] for i in range(len(tok) - 2)])
    return out


def bi_tri(text):
    return bigram(text) + trigram(text)


def ws_bi(text):
    return text.split() + bigram(text)


def strip_particle(tok):
    for p in PARTICLES:
        if len(tok) > len(p) + 1 and tok.endswith(p):
            return tok[: -len(p)]
    return tok


def strip_ws(text):
    return [strip_particle(t) for t in text.split()]


def strip_bi(text):
    return bigram(" ".join(strip_ws(text)))


TOKENIZERS = {"ws": whitespace, "bigram": bigram, "trigram": trigram, "bi_tri": bi_tri, "ws_bi": ws_bi,
              "strip_ws": strip_ws, "strip_bi": strip_bi}
assert strip_ws("SK하이닉스의 매출액은 증가했다") == ["SK하이닉스", "매출액", "증가했다"]
assert trigram("매출액") == ["매출액"] and bi_tri("매출") == ["매출", "매출"]


def metrics_retrieval(ranks):
    n = len(ranks)
    return {"n": n, "recall@1": sum(r == 1 for r in ranks) / n, "recall@3": sum(bool(r and r <= 3) for r in ranks) / n,
            "recall@5": sum(bool(r and r <= 5) for r in ranks) / n}


def run_passage(texts, ids, rows, tok, k1, b):
    bm = BM25Okapi([tok(t) for t in texts], k1=k1, b=b)
    ranks = []
    for r in rows:
        top = np.argsort(-bm.get_scores(tok(r["question"])))[:5]
        got = [ids[i] for i in top]
        gold = expected_id(r)
        ranks.append(got.index(gold) + 1 if gold in got else None)
    return metrics_retrieval(ranks)


def chunk_with_overlap(text, ntok, size, overlap):
    base = chunk_text(text, ntok, size)
    if overlap == 0:
        return base
    out = [base[0]]
    for prev, cur in zip(base, base[1:]):
        keep, t = [], 0
        for line in reversed(prev.split("\n")):
            t += ntok(line) + 1
            if t > overlap:
                break
            keep.insert(0, line)
        out.append("\n".join(keep + [cur]) if keep else cur)
    return out


def run_chunks(docs, head, rows, qs_ref, tk, ntok, tok, k1, b, size, overlap):
    chunk_ids, chunk_body, chunk_tok, chunk_text_idx = [], [], [], []
    for did, d in docs.items():
        for c in chunk_with_overlap(d["text"], ntok, size, overlap):
            chunk_ids.append(did)
            chunk_body.append(c)
            chunk_tok.append(ntok(c))
            chunk_text_idx.append(f"{head(d)}\n{c}")
    bm = BM25Okapi([tok(t) for t in chunk_text_idx], k1=k1, b=b)
    n_ev = full = gold_in = n_ch = 0
    for r in rows:
        q = r["question"]
        order = np.argsort(-bm.get_scores(tok(q)))[:POOL]
        total = len(tk.encode(chat(user_msg([], q))).ids) + MARGIN
        blocks, used = [], []
        for j in order:
            bh = f"[문서 {len(blocks) + 1}] {head(docs[chunk_ids[j]])}\n"
            cost = ntok(bh) + chunk_tok[j] + 2
            if total + cost <= LIMIT:
                blocks.append(bh + chunk_body[j])
                used.append(chunk_ids[j])
                total += cost
        if not blocks:  # 청크(+겹침)가 한도보다 큰 드문 경우: 가장 높은 청크를 한도에 맞게 자름
            ids = tk.encode(chunk_body[order[0]], add_special_tokens=False).ids[: LIMIT - total - 40]
            blocks, used = ["[문서 1] " + tk.decode(ids)], [chunk_ids[order[0]]]
        user = user_msg(blocks, q)
        gold = expected_id(r)
        ev = evidence_numbers(qs_ref[r["question_id"]], docs[gold]["text"])
        gold_in += gold in used
        n_ch += len(blocks)
        if ev:
            n_ev += 1
            full += all(x in user for x in ev)
    n = len(rows)
    return {"n": n, "n_with_evidence": n_ev, "evidence_all_kept": full / n_ev, "gold_in_context": gold_in / n, "chunks_per_q": n_ch / n,
            "n_chunks": len(chunk_ids)}


def run_c0(texts, ids, docs, head, rows, qs_ref, tk, tok, k1, b):
    """현재 기준 C0: 지문 1위 1개를 앞에서부터 한도까지."""
    bm = BM25Okapi([tok(t) for t in texts], k1=k1, b=b)
    n_ev = full = gold_in = 0
    for r in rows:
        q = r["question"]
        did = ids[int(np.argmax(bm.get_scores(tok(q))))]
        d = docs[did]
        bh = f"[문서 1] {head(d)}\n"
        fixed = len(tk.encode(chat(user_msg([bh], q))).ids)
        body = tk.decode(tk.encode(d["text"], add_special_tokens=False).ids[: LIMIT - fixed])
        user = user_msg([bh + body], q)
        gold = expected_id(r)
        ev = evidence_numbers(qs_ref[r["question_id"]], docs[gold]["text"])
        gold_in += did == gold
        if ev:
            n_ev += 1
            full += all(x in user for x in ev)
    return {"n": len(rows), "n_with_evidence": n_ev, "evidence_all_kept": full / n_ev, "gold_in_context": gold_in / len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "base-run" / "exp_tuning")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    assert not (a.out / "final.json").exists(), "이미 실행함(덮어쓰지 않음)"
    tk = Tokenizer.from_file(str(a.tokenizer))
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)

    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    ids = list(docs)
    texts = [f"{head(docs[i])}\n{docs[i]['text']}" for i in ids]
    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    qs_ref = {r["question_id"]: (r["reference_answers"][0]["answer"] if isinstance(r["reference_answers"], list) else str(r["reference_answers"])) for r in rows}

    gold_ids = sorted({expected_id(r) for r in rows})
    rng = random.Random(42)
    rng.shuffle(gold_ids)
    tune_set = set(gold_ids[: len(gold_ids) // 2])
    tune = [r for r in rows if expected_id(r) in tune_set]
    valid = [r for r in rows if expected_id(r) not in tune_set]
    sample = random.Random(42).sample(tune, 3000)
    print(f"지문 {len(gold_ids)}개 → 탐색 {len(tune_set)}개({len(tune)}문항) / 검증 {len(gold_ids) - len(tune_set)}개({len(valid)}문항), 청크 탐색 표본 {len(sample)}", flush=True)
    assert not ({expected_id(r) for r in tune} & {expected_id(r) for r in valid})

    # 자가 점검: 직접 구현한 BM25가 앞 실험(R3, bigram+출처, 기본값) 결과 0.5099와 같은지
    chk = run_passage(texts, ids, rows, bigram, 1.5, 0.75)
    print("자가 점검 bigram 기본값 전체 recall@1", round(chk["recall@1"], 4), "(앞 실험 0.5099)", flush=True)
    assert abs(chk["recall@1"] - 0.5099) < 0.003, chk

    out = {"split": {"tune_passages": len(tune_set), "valid_passages": len(gold_ids) - len(tune_set), "tune_q": len(tune), "valid_q": len(valid)},
           "selfcheck": chk}
    # T1
    t1 = {}
    for name, fn in TOKENIZERS.items():
        t1[name] = run_passage(texts, ids, tune, fn, 1.5, 0.75)
        print("T1", name, round(t1[name]["recall@1"], 4), flush=True)
    best_tok = max(t1, key=lambda k: t1[k]["recall@1"])
    out["T1"] = {"results": t1, "best": best_tok}
    # T2
    t2 = {}
    for k1 in (0.9, 1.2, 1.5, 2.0):
        for b in (0.5, 0.75, 0.9):
            t2[f"{k1}|{b}"] = run_passage(texts, ids, tune, TOKENIZERS[best_tok], k1, b)
            print("T2", k1, b, round(t2[f"{k1}|{b}"]["recall@1"], 4), flush=True)
    best_kb = max(t2, key=lambda k: t2[k]["recall@1"])
    k1_best, b_best = map(float, best_kb.split("|"))
    out["T2"] = {"results": t2, "best": best_kb}
    (a.out / "stage12.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # T1·T2 검증: 후보 vs 현재(bigram, 1.5, 0.75)
    cur_v = run_passage(texts, ids, valid, bigram, 1.5, 0.75)
    cand_v = run_passage(texts, ids, valid, TOKENIZERS[best_tok], k1_best, b_best)
    out["T12_valid"] = {"current": cur_v, "candidate": cand_v, "candidate_setting": {"tokenizer": best_tok, "k1": k1_best, "b": b_best}}
    print("T12 검증 현재", round(cur_v["recall@1"], 4), "후보", round(cand_v["recall@1"], 4), flush=True)
    adopt12 = cand_v["recall@1"] - cur_v["recall@1"] >= 0.01
    tok_use, k1_use, b_use = (TOKENIZERS[best_tok], k1_best, b_best) if adopt12 else (bigram, 1.5, 0.75)
    out["T12_adopted"] = adopt12
    # T3
    c0_tune = run_c0(texts, ids, docs, head, sample, qs_ref, tk, tok_use, k1_use, b_use)
    print("T3 C0(탐색 표본)", round(c0_tune["evidence_all_kept"], 4), flush=True)
    t3 = {}
    for size in (200, 400, 600, 800, 1200):
        for ov in (0, 50, 100):
            t3[f"{size}|{ov}"] = run_chunks(docs, head, sample, qs_ref, tk, ntok, tok_use, k1_use, b_use, size, ov)
            print("T3", size, ov, round(t3[f"{size}|{ov}"]["evidence_all_kept"], 4), "gold", round(t3[f"{size}|{ov}"]["gold_in_context"], 3), flush=True)
            (a.out / "stage3.json").write_text(json.dumps({"C0": c0_tune, "results": t3}, ensure_ascii=False, indent=1), encoding="utf-8")
    best_ch = max(t3, key=lambda k: t3[k]["evidence_all_kept"])
    s, o = map(int, best_ch.split("|"))
    c0_v = run_c0(texts, ids, docs, head, valid, qs_ref, tk, tok_use, k1_use, b_use)
    ch_v = run_chunks(docs, head, valid, qs_ref, tk, ntok, tok_use, k1_use, b_use, s, o)
    out["T3"] = {"C0_tune": c0_tune, "results": t3, "best": best_ch, "C0_valid": c0_v, "best_valid": ch_v,
                 "chunk_beats_c0_by_2pp": ch_v["evidence_all_kept"] - c0_v["evidence_all_kept"] >= 0.02}
    print("T3 검증 C0", round(c0_v["evidence_all_kept"], 4), f"최고 청크({best_ch})", round(ch_v["evidence_all_kept"], 4), flush=True)
    (a.out / "final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
