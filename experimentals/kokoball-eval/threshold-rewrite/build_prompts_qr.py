"""QR1_FW(1700000+)와 QR1_QR3_rrf(1800000+, tau=0.15) 프롬프트를 개발 120문항(1·2·3세트)에 대해 생성한다.

- 기존 FW 입력과 글자까지 같은 프롬프트는 호출하지 않고, 바뀐 고유 (orig_question_id, user)만 prompts_qr_new.jsonl에 모은다.
- 결과: base-run/exp_qr/prompts_qr_all.jsonl (240건), prompts_qr_new.jsonl (고유 변경 건).
"""
import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "retrieval-til"))
sys.path.insert(0, str(HERE.parent / "tuning"))
sys.path.insert(0, str(HERE.parent / "rag-next"))
sys.path.insert(0, str(HERE.parent / "context-model-check"))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from build_prompts import GEN
from run_chunk import MARGIN
from run_combo_eval import qr3_rrf_top1, top1_ids
from run_context import LIMIT, SYSTEM, assemble, chat, user_msg
from run_improve import Window, detect_company, fit
from run_retrieval import expected_id
from run_retrieval_til import FastBM25, build_masks
from run_threshold_rewrite import compute_masked_scores, extract_features, rewrite_qr1
from tune_grid import TOKENIZERS, chunk_with_overlap

ROOT = HERE.parents[2]
DOCS_DIR = ROOT.parent / "docs"
BASE_RUN = ROOT.parent / "base-run"
PREPARED = ROOT / "data" / "prepared"
OUT = BASE_RUN / "exp_qr"
TOK = TOKENIZERS["strip_bi"]
TAU = 0.15


def load_fw_prompts() -> dict[int, dict]:
    fw: dict[int, dict] = {}
    for pf in ("exp_dev40_new/prompts_rn.jsonl", "exp_rag_next/prompts_rn.jsonl", "exp_dev3/prompts_fw.jsonl"):
        for l in (BASE_RUN / pf).read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r.get("setting") == "FW":
                fw[int(r["orig_question_id"])] = r
    assert len(fw) == 120, f"기존 FW 프롬프트 수 {len(fw)} != 120"
    return fw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    args = ap.parse_args()
    assert not (OUT / "prompts_qr_all.jsonl").exists(), f"{OUT / 'prompts_qr_all.jsonl'} 이미 있음"

    tk = Tokenizer.from_file(str(args.tokenizer))

    @functools.lru_cache(maxsize=None)
    def ntok(s: str) -> int:
        return len(tk.encode(s, add_special_tokens=False).ids)

    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    ids = list(docs)
    comp_of = [{r["company"] for r in docs[i]["source_references"]} for i in ids]
    dt_of = [{r["doc_type"] for r in docs[i]["source_references"]} for i in ids]
    companies = sorted(set().union(*comp_of))

    want = []
    for fn in ("개발문항-40-목록.json", "개발문항-2세트-목록.json", "개발문항-3세트-목록.json"):
        want.extend(json.loads((DOCS_DIR / fn).read_text(encoding="utf-8"))["question_ids"])
    assert len(want) == 120 and len(set(want)) == 120
    want_set = set(want)

    rows_by_qid = {}
    for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r["question_id"] in want_set:
            rows_by_qid[r["question_id"]] = r
    rows = [rows_by_qid[qid] for qid in sorted(want_set)]

    doc_toks = [TOK(f"{head(docs[i])}\n{docs[i]['text']}") for i in ids]
    bm_doc = FastBM25(doc_toks, k1=1.2, b=0.9)

    c_toks, c_pidx = [], []
    for i, did in enumerate(ids):
        d = docs[did]
        h = head(d)
        for c in chunk_with_overlap(d["text"], ntok, 800, 100):
            c_toks.append(TOK(f"{h}\n{c}"))
            c_pidx.append(i)
    pidx_arr = np.asarray(c_pidx, dtype=np.int64)
    bm_pc = FastBM25(c_toks, k1=1.2, b=0.9)

    items_qr1 = []
    for r in rows:
        q = r["question"]
        items_qr1.append({
            "qid": r["question_id"],
            "gold": expected_id(r),
            "q": q,
            "qtok": TOK(rewrite_qr1(q)),
            "comp": detect_company(q, companies),
            "dts": None,
        })
    masks_F = build_masks(items_qr1, comp_of, dt_of, use_comp=True, use_dt=False)

    df_q1 = extract_features(items_qr1, compute_masked_scores(bm_doc, items_qr1, masks_F, len(ids)), ids)
    df_pc = extract_features(items_qr1, compute_masked_scores(bm_pc, items_qr1, masks_F, len(ids), parent_idx=pidx_arr), ids)
    p_qr1 = top1_ids(df_q1, ids)
    p_rrf = qr3_rrf_top1(df_q1, df_pc, ids, TAU)

    fw_prompts = load_fw_prompts()
    windows: dict[str, Window] = {}
    doc_tok = {i: ntok(docs[i]["text"]) for i in ids}
    prompt_cache: dict[tuple[int, str], tuple[str, int, bool]] = {}

    def build_user(r: dict, did: str) -> tuple[str, int, bool]:
        qid = int(r["question_id"])
        if (qid, did) in prompt_cache:
            return prompt_cache[(qid, did)]
        q = r["question"]
        fu, fn = assemble(tk, [(head(docs[did]), docs[did]["text"])], q)
        bh = f"[문서 1] {head(docs[did])}\n"
        budget = LIMIT - len(tk.encode(chat(user_msg([bh], q))).ids) - MARGIN
        if doc_tok[did] > budget:
            if did not in windows:
                windows[did] = Window(docs[did]["text"], ntok)
            body = windows[did].best(set(TOK(q)), budget)
        else:
            body = None
        wu, wn = (fu, fn) if body is None else fit(tk, [bh + body], q)
        assert wn <= LIMIT, (qid, wn)
        prompt_cache[(qid, did)] = (wu, wn, body is not None)
        return wu, wn, body is not None

    all_rows, new_rows, seen_new = [], [], set()
    changed_cnt = {"QR1_FW": 0, "QR1_QR3_rrf": 0}
    for r, did_q1, did_rrf in zip(rows, p_qr1, p_rrf):
        qid = int(r["question_id"])
        fw_row = fw_prompts[qid]
        fw_did = fw_row["context"][0][0]
        gold = expected_id(r)
        comp = detect_company(r["question"], companies)
        for name, base_id, did in (("QR1_FW", 1700000, did_q1), ("QR1_QR3_rrf", 1800000, did_rrf)):
            user, n, wused = build_user(r, did)
            if did == fw_did:
                assert user == fw_row["user"], f"동일 문서인데 user 불일치: qid={qid}, name={name}"
            is_diff = user != fw_row["user"]
            if is_diff:
                changed_cnt[name] += 1
            rec = {
                "question_id": base_id + qid,
                "setting": name,
                "orig_question_id": qid,
                "company": r["company"],
                "doc_type": r["doc_type"],
                "doc_title": "(검색 문서)",
                "expected_document_ids": [gold],
                "context": [[did, None]],
                "gold_in_context": did == gold,
                "company_detected": comp,
                "window_used": wused,
                "tokens": n,
                "user": user,
                "system": SYSTEM,
                "generation": GEN,
            }
            all_rows.append(rec)
            if is_diff and (qid, user) not in seen_new:
                seen_new.add((qid, user))
                new_rows.append(rec)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts_qr_all.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n", encoding="utf-8")
    (OUT / "prompts_qr_new.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in new_rows) + "\n", encoding="utf-8")
    print(f"전체 프롬프트 {len(all_rows)}개 저장 -> {OUT / 'prompts_qr_all.jsonl'}")
    print(f"변경 프롬프트: QR1_FW={changed_cnt['QR1_FW']}/120, QR1_QR3_rrf={changed_cnt['QR1_QR3_rrf']}/120 -> 고유 신규 호출 대상 {len(new_rows)}개")


if __name__ == "__main__":
    main()
