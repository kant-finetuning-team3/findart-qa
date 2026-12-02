"""QR1_strip + QR3_rrf_k60 결합 및 FW 관련구간 근거 수치 포함률 검증 (모델 호출 없음).

사용:
  <venv>/python -u -W ignore experimentals/kokoball-eval/threshold-rewrite/run_combo_eval.py \
      --tokenizer base-run/tok/qwen3-14b-tokenizer.json
- reference_answers는 오프라인 채점(evidence_numbers)에만 쓰고 검색·문맥 조립에는 넘기지 않는다.
- 결과: base-run/exp_threshold_rewrite/combo_summary.json (있으면 멈춤)
"""
import argparse
import functools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "retrieval-til"))
sys.path.insert(0, str(HERE.parent / "tuning"))
sys.path.insert(0, str(HERE.parent / "rag-next"))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_chunk import MARGIN
from run_context import LIMIT, assemble, chat, evidence_numbers, user_msg
from run_improve import Window, detect_company, fit
from run_retrieval import expected_id
from run_retrieval_til import FastBM25, build_masks
from run_threshold_rewrite import compute_masked_scores, eval_qr3, extract_features, rewrite_qr1
from tune_grid import TOKENIZERS, chunk_with_overlap, metrics_retrieval

ROOT = HERE.parents[2]
DOCS_DIR = ROOT.parent / "docs"
PREPARED = ROOT / "data" / "prepared"
OUT = ROOT.parent / "base-run" / "exp_threshold_rewrite"
TOK = TOKENIZERS["strip_bi"]


def top1_ids(feats: list[dict], ids: list[str]) -> list[str]:
    out = []
    for f in feats:
        idx = int(next(i for i in f["order"] if f["allowed"][i]))
        out.append(ids[idx])
    return out


def qr3_rrf_top1(feats_doc: list[dict], feats_pc: list[dict], ids: list[str], tau: float) -> list[str]:
    n = len(ids)
    out = []
    for fd, fp in zip(feats_doc, feats_pc):
        if fd["margin_gap"] < tau:
            r1 = np.empty(n, dtype=np.float64)
            r2 = np.empty(n, dtype=np.float64)
            r1[fd["order"]] = np.arange(1, n + 1)
            r2[fp["order"]] = np.arange(1, n + 1)
            rrf = np.where(fd["allowed"], 1.0 / (60.0 + r1) + 1.0 / (60.0 + r2), -np.inf)
            idx = int(np.argmax(rrf))
        else:
            idx = int(next(i for i in fd["order"] if fd["allowed"][i]))
        out.append(ids[idx])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    args = ap.parse_args()
    assert not (OUT / "combo_summary.json").exists(), f"{OUT / 'combo_summary.json'} 이미 있음(덮어쓰지 않음)"
    t0 = time.time()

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

    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    ref = {r["question_id"]: (r["reference_answers"][0]["answer"] if isinstance(r["reference_answers"], list) else str(r["reference_answers"])) for r in rows}

    gold_ids = sorted({expected_id(r) for r in rows})
    random.Random(42).shuffle(gold_ids)
    explore_set = set(gold_ids[: len(gold_ids) // 2])

    items_exp, items_val = [], []
    by_qid = {}
    for r in rows:
        gold = expected_id(r)
        q = r["question"]
        q1 = rewrite_qr1(q)
        it = {
            "qid": r["question_id"],
            "gold": gold,
            "q": q,
            "q1": q1,
            "qtok": TOK(q),
            "qtok_qr1": TOK(q1),
            "comp": detect_company(q, companies),
            "dts": None,
        }
        by_qid[it["qid"]] = it
        (items_exp if gold in explore_set else items_val).append(it)

    masks_F = build_masks(items_exp + items_val, comp_of, dt_of, use_comp=True, use_dt=False)

    # 1. 1차 문서 BM25 & 2차 Parent-Child(chunk_800_100) BM25 색인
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

    # 기준선 F (원본 질의)
    f_ds_exp = compute_masked_scores(bm_doc, items_exp, masks_F, len(ids))
    f_ds_val = compute_masked_scores(bm_doc, items_val, masks_F, len(ids))
    f_feats_exp = extract_features(items_exp, f_ds_exp, ids)
    f_feats_val = extract_features(items_val, f_ds_val, ids)

    # QR1 질의 (1차 문서 + 2차 Parent-Child)
    qr1_items_exp = [{**it, "qtok": it["qtok_qr1"]} for it in items_exp]
    qr1_items_val = [{**it, "qtok": it["qtok_qr1"]} for it in items_val]

    q1_doc_ds_exp = compute_masked_scores(bm_doc, qr1_items_exp, masks_F, len(ids))
    q1_doc_ds_val = compute_masked_scores(bm_doc, qr1_items_val, masks_F, len(ids))
    q1_doc_feats_exp = extract_features(qr1_items_exp, q1_doc_ds_exp, ids)
    q1_doc_feats_val = extract_features(qr1_items_val, q1_doc_ds_val, ids)

    q1_pc_ds_exp = compute_masked_scores(bm_pc, qr1_items_exp, masks_F, len(ids), parent_idx=pidx_arr)
    q1_pc_ds_val = compute_masked_scores(bm_pc, qr1_items_val, masks_F, len(ids), parent_idx=pidx_arr)
    q1_pc_feats_exp = extract_features(qr1_items_exp, q1_pc_ds_exp, ids)
    q1_pc_feats_val = extract_features(qr1_items_val, q1_pc_ds_val, ids)

    # 탐색용 절반에서 QR1 + QR3_rrf tau 선택
    qr1_rrf_grid = []
    for tau in (0.05, 0.10, 0.15, 0.20, 1.0):
        qr1_rrf_grid.append({"tau": tau, **eval_qr3(q1_doc_feats_exp, q1_pc_feats_exp, ids, tau, "rrf_k60")})
    best_qr1_rrf = max(qr1_rrf_grid, key=lambda x: x["recall@1"])
    best_tau = best_qr1_rrf["tau"]
    qr1_rrf_val_metrics = eval_qr3(q1_doc_feats_val, q1_pc_feats_val, ids, best_tau, "rrf_k60")

    # 검증용(val) Recall 및 FW Window 근거 수치 포함률 평가
    doc_tok = {i: ntok(docs[i]["text"]) for i in ids}
    windows: dict[str, Window] = {}
    ev_cache = {it["qid"]: evidence_numbers(ref[it["qid"]], docs[it["gold"]]["text"]) for it in items_val}
    win_cache: dict[tuple[str, int, bool], tuple[bool | None, int]] = {}

    def eval_window_kept(it: dict, did: str, use_qr1_win: bool) -> tuple[bool | None, int]:
        key = (did, it["qid"], use_qr1_win)
        if key in win_cache:
            return win_cache[key]
        q = it["q"]
        bh = f"[문서 1] {head(docs[did])}\n"
        budget = LIMIT - len(tk.encode(chat(user_msg([bh], q))).ids) - MARGIN
        if doc_tok[did] <= budget:
            user, n = assemble(tk, [(head(docs[did]), docs[did]["text"])], q)
        else:
            if did not in windows:
                windows[did] = Window(docs[did]["text"], ntok)
            qset = set(it["qtok_qr1"] if use_qr1_win else it["qtok"])
            body = windows[did].best(qset, budget)
            if body is None:
                user, n = assemble(tk, [(head(docs[did]), docs[did]["text"])], q)
            else:
                user, n = fit(tk, [bh + body], q)
        assert n <= LIMIT, (it["qid"], n)
        ev = ev_cache[it["qid"]]
        kept = None if not ev else all(x in user for x in ev)
        win_cache[key] = (kept, n)
        return kept, n

    fw_picks = top1_ids(f_feats_val, ids)
    qr1_picks = top1_ids(q1_doc_feats_val, ids)
    qr1_rrf_picks = qr3_rrf_top1(q1_doc_feats_val, q1_pc_feats_val, ids, best_tau)

    def summarize_val(picks: list[str], ret_metrics: dict, use_qr1_win: bool) -> dict:
        ev_vals = []
        max_tok = 0
        for it, did in zip(items_val, picks):
            kept, n = eval_window_kept(it, did, use_qr1_win)
            if kept is not None:
                ev_vals.append(kept)
            if n > max_tok:
                max_tok = n
        return {
            **ret_metrics,
            "n_with_evidence": len(ev_vals),
            "evidence_all_kept": sum(ev_vals) / len(ev_vals),
            "max_input_tokens": max_tok,
        }

    f_val_ret = eval_qr3(f_feats_val, f_feats_val, ids, 0.0, "switch")
    q1_val_ret = eval_qr3(q1_doc_feats_val, q1_doc_feats_val, ids, 0.0, "switch")

    val_table = {
        "FW": summarize_val(fw_picks, f_val_ret, use_qr1_win=False),
        "QR1_FW": summarize_val(qr1_picks, q1_val_ret, use_qr1_win=False),
        "QR1_FW_qwin": summarize_val(qr1_picks, q1_val_ret, use_qr1_win=True),
        "QR1_QR3_rrf": summarize_val(qr1_rrf_picks, qr1_rrf_val_metrics, use_qr1_win=False),
    }

    assert abs(val_table["FW"]["recall@1"] - 0.556) < 0.002, val_table["FW"]
    assert abs(val_table["FW"]["evidence_all_kept"] - 0.612) < 0.003, val_table["FW"]
    print(f"[자가점검] val FW R@1={val_table['FW']['recall@1']:.4f} (0.556), evidence_all_kept={val_table['FW']['evidence_all_kept']:.4f} (0.612)")

    # 개발 1·2·3세트 (120문항) 읽기 전용 1위 문서 변동 미리보기
    dev_sets = [
        ("dev1_40", DOCS_DIR / "개발문항-40-목록.json"),
        ("dev2_40", DOCS_DIR / "개발문항-2세트-목록.json"),
        ("dev3_40", DOCS_DIR / "개발문항-3세트-목록.json"),
    ]
    dev_preview = {}
    all_dev_items = []
    for name, path in dev_sets:
        qids = json.loads(path.read_text(encoding="utf-8"))["question_ids"]
        sub_items = [by_qid[qid] for qid in qids]
        all_dev_items.extend(sub_items)
        dev_preview[name] = sub_items
    dev_preview["total_120"] = all_dev_items

    def preview_diff(sub_items: list[dict]) -> dict:
        s_orig = [{**it} for it in sub_items]
        s_qr1 = [{**it, "qtok": it["qtok_qr1"]} for it in sub_items]
        df_f = extract_features(s_orig, compute_masked_scores(bm_doc, s_orig, masks_F, len(ids)), ids)
        df_q1 = extract_features(s_qr1, compute_masked_scores(bm_doc, s_qr1, masks_F, len(ids)), ids)
        df_pc = extract_features(s_qr1, compute_masked_scores(bm_pc, s_qr1, masks_F, len(ids), parent_idx=pidx_arr), ids)
        p_fw = top1_ids(df_f, ids)
        p_q1 = top1_ids(df_q1, ids)
        p_rrf = qr3_rrf_top1(df_q1, df_pc, ids, best_tau)
        out = {}
        for label, p_cand in (("QR1_FW", p_q1), ("QR1_QR3_rrf", p_rrf)):
            changed = sum(a != b for a, b in zip(p_fw, p_cand))
            fw_hit = sum(a == it["gold"] for a, it in zip(p_fw, sub_items))
            cand_hit = sum(b == it["gold"] for b, it in zip(p_cand, sub_items))
            gained = sum(a != it["gold"] and b == it["gold"] for a, b, it in zip(p_fw, p_cand, sub_items))
            lost = sum(a == it["gold"] and b != it["gold"] for a, b, it in zip(p_fw, p_cand, sub_items))
            out[label] = {"n": len(sub_items), "changed": changed, "fw_gold_top1": fw_hit,
                          "cand_gold_top1": cand_hit, "gained": gained, "lost": lost}
        return out

    dev120_summary = {name: preview_diff(sub) for name, sub in dev_preview.items()}

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "qr1_rrf_explore_grid": qr1_rrf_grid,
        "best_tau": best_tau,
        "val_comparison": val_table,
        "dev120_preview": dev120_summary,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "combo_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료 ({summary['elapsed_sec']}s) -> {OUT / 'combo_summary.json'}")
    print("\n[검증용(val) 최종 비교]")
    base_r1, base_ev = val_table["FW"]["recall@1"], val_table["FW"]["evidence_all_kept"]
    for name, m in val_table.items():
        print(f"  {name:14s} R@1={m['recall@1']:.4f} ({m['recall@1']-base_r1:+.4f})  R@3={m['recall@3']:.4f}  R@5={m['recall@5']:.4f}  ev_kept={m['evidence_all_kept']:.4f} ({m['evidence_all_kept']-base_ev:+.4f})")
    print(f"\n[개발 120문항 1위 문서 변동 미리보기 (QR1_QR3_rrf best_tau={best_tau})]")
    for sname, d in dev120_summary.items():
        for lbl, m in d.items():
            print(f"  {sname:10s} {lbl:12s} changed={m['changed']:2d}/{m['n']}  gold: {m['fw_gold_top1']}->{m['cand_gold_top1']} (+{m['gained']} / -{m['lost']})")


if __name__ == "__main__":
    main()
