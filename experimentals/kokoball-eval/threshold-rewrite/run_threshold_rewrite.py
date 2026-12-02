"""Threshold 기반 근거 부족 분기 & 오프라인 Query Rewrite 탐색 (모델 호출 없음).

사용:
  <venv>/python -u -W ignore experimentals/kokoball-eval/threshold-rewrite/run_threshold_rewrite.py \
      --tokenizer base-run/tok/qwen3-14b-tokenizer.json
- reference_answers는 읽지 않는다(누수 방지).
- 결과: base-run/exp_threshold_rewrite/summary.json (있으면 멈춤)
"""
import argparse
import functools
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval-til"))
sys.path.insert(0, str(HERE.parent / "tuning"))
sys.path.insert(0, str(HERE.parent / "rag-next"))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_improve import detect_company
from run_retrieval import expected_id
from run_retrieval_til import FastBM25, build_masks, score_to_ranks
from tune_grid import TOKENIZERS, chunk_with_overlap, metrics_retrieval

ROOT = HERE.parents[2]
BASE = ROOT.parent / "base-run"
PREPARED = ROOT / "data" / "prepared"
OUT = BASE / "exp_threshold_rewrite"
TOK = TOKENIZERS["strip_bi"]

PUNCT_RE = re.compile(r"[?.,·/()\[\]~\"'“”‘’]+")
QR1_STOP = {
    "어떻게", "무엇인가", "무엇이며", "무엇인지", "알려주세요", "설명하시오", "설명하세요",
    "서술하시오", "구체적으로", "간략히", "자세히", "각각", "되는가", "있는가", "얼마인가",
    "어떠했는가", "발생하였는가", "언제이며", "합니까", "입니까", "인가", "인가요", "인지",
    "문서에", "나타난", "제시된", "당사의", "당사", "해당", "어떤", "것들이", "기준으로",
    "대하여", "대해", "관하여", "관련하여", "비교하여", "포함하여", "요약하여", "정리하시오", "몇",
}
ABBR_MAP = [
    (re.compile(r"\bROE\b", re.I), "자기자본이익률"),
    (re.compile(r"\bROA\b", re.I), "총자산이익률"),
    (re.compile(r"\bPER\b", re.I), "주가수익비율"),
    (re.compile(r"\bPBR\b", re.I), "주가순자산비율"),
    (re.compile(r"\bEPS\b", re.I), "주당순이익"),
    (re.compile(r"\bBPS\b", re.I), "주당순자산"),
    (re.compile(r"\bDPS\b", re.I), "주당배당금"),
    (re.compile(r"\bCAPEX\b", re.I), "자본적지출 유형자산 취득"),
    (re.compile(r"\bEBITDA\b", re.I), "상각전영업이익"),
    (re.compile(r"\bYoY\b", re.I), "전년 대비"),
    (re.compile(r"\bQoQ\b", re.I), "전분기 대비"),
    (re.compile(r"\bBDI\b", re.I), "발틱운임지수"),
    (re.compile(r"\bIR\b", re.I), "기업설명회"),
    (re.compile(r"K-?IFRS", re.I), "한국채택국제회계기준"),
]


def auroc(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    assert n_pos > 0 and n_neg > 0
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


assert abs(auroc([0, 1], [0.1, 0.9]) - 1.0) < 1e-12
assert abs(auroc([0, 1], [0.9, 0.1]) - 0.0) < 1e-12


def rewrite_qr1(q: str) -> str:
    cleaned = PUNCT_RE.sub(" ", q)
    toks = [t for t in cleaned.split() if t not in QR1_STOP]
    return " ".join(toks) if toks else q


def rewrite_qr2(q: str) -> str:
    adds = [exp for pat, exp in ABBR_MAP if pat.search(q)]
    return (q + " " + " ".join(adds)) if adds else q


assert rewrite_qr1("당사의 ROE는 얼마인가?") == "ROE는"
assert rewrite_qr2("2024년 ROE 추이는?") == "2024년 ROE 추이는? 자기자본이익률"
assert rewrite_qr2("HEROES 매출액은?") == "HEROES 매출액은?"


def compute_masked_scores(bm: FastBM25, items: list[dict], masks: dict, ids_len: int,
                          parent_idx: np.ndarray | None = None, batch_size: int = 512) -> list[np.ndarray]:
    """문항별 마스크 적용 완료 BM25 점수 벡터 목록 반환."""
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        mat = bm.score_batch([it["qtok"] for it in chunk])
        for it, s in zip(chunk, mat):
            if parent_idx is not None:
                ds = np.full(ids_len, -np.inf, dtype=np.float64)
                np.maximum.at(ds, parent_idx, s)
            else:
                ds = s.copy()
            m = masks[it["qid"]]
            if m is not None:
                ds = np.where(m, ds, -np.inf)
            out.append(ds)
    return out


def extract_features(items: list[dict], ds_list: list[np.ndarray], ids: list[str]) -> list[dict]:
    feats = []
    for it, ds in zip(items, ds_list):
        order = np.argsort(-ds, kind="stable")
        finite = order[ds[order] > -np.inf]
        top1_idx = int(finite[0])
        s1 = float(ds[top1_idx])
        s2 = float(ds[finite[1]]) if len(finite) > 1 else 0.0
        gap = (s1 - s2) / (s1 + 1e-9) if s1 > 0 else 0.0
        has_comp = bool(it["comp"])
        feats.append({
            "qid": it["qid"],
            "gold": it["gold"],
            "hit": int(ids[top1_idx] == it["gold"]),
            "has_company": has_comp,
            "score1": s1,
            "score1_norm": s1 / max(len(it["qtok"]), 1),
            "margin_gap": gap,
            "comp_or_gap": (2.0 + gap) if has_comp else gap,
            "order": order,
            "allowed": ds > -np.inf,
        })
    return feats


def eval_threshold(feats: list[dict], sig: str, tau: float) -> dict:
    n = len(feats)
    abstained = [f for f in feats if f[sig] < tau]
    answered = [f for f in feats if f[sig] >= tau]
    tot_hit = sum(f["hit"] for f in feats)
    tot_miss = n - tot_hit
    ans_hit = sum(f["hit"] for f in answered)
    abs_miss = sum(1 - f["hit"] for f in abstained)
    abs_hit = len(abstained) - abs_miss
    return {
        "tau": float(tau),
        "n": n,
        "abstained": len(abstained),
        "abstain_rate": len(abstained) / n,
        "answered": len(answered),
        "answered_r1": (ans_hit / len(answered)) if answered else 0.0,
        "abstain_miss_prec": (abs_miss / len(abstained)) if abstained else 0.0,
        "false_abstain_rate": (abs_hit / tot_hit) if tot_hit else 0.0,
        "miss_caught_rate": (abs_miss / tot_miss) if tot_miss else 0.0,
    }


def load_fw_120() -> dict[int, str]:
    """이미 판정 완료된 exp_lead(80) + exp_lead_dev3(40)의 FW 최종 등급을 읽기 전용으로 불러온다."""
    out: dict[int, str] = {}
    for d in ("exp_lead", "exp_lead_dev3"):
        ai = json.loads((BASE / d / "judge_ai_lead.json").read_text(encoding="utf-8"))["judgments"]
        hu = json.loads((BASE / d / "judge_user.json").read_text(encoding="utf-8"))
        for k, v in ai.items():
            if "FW" in v.get("conds", []):
                qid = int(k.split(":")[0])
                assert qid not in out, f"중복 qid {qid}"
                out[qid] = hu[k]["grade"] if k in hu else v["grade_gold"]
    assert len(out) == 120, f"FW 판정 수 {len(out)} != 120"
    return out


def sim_fw_120(fw_grades: dict[int, str], feat_by_qid: dict[int, dict], sig: str, tau: float) -> dict:
    grades = ["완전 충족", "부분 충족", "미흡"]
    rows = [(qid, g, feat_by_qid[qid]) for qid, g in fw_grades.items()]
    abstained = [r for r in rows if r[2][sig] < tau]
    answered = [r for r in rows if r[2][sig] >= tau]
    cnt_all = {g: sum(r[1] == g for r in rows) for g in grades}
    cnt_abs = {g: sum(r[1] == g for r in abstained) for g in grades}
    cnt_ans = {g: sum(r[1] == g for r in answered) for g in grades}
    return {
        "tau": float(tau),
        "total": len(rows),
        "base_full_rate": cnt_all["완전 충족"] / len(rows),
        "abstained": len(abstained),
        "abstained_breakdown": cnt_abs,
        "answered": len(answered),
        "answered_breakdown": cnt_ans,
        "answered_full_rate": (cnt_ans["완전 충족"] / len(answered)) if answered else 0.0,
    }


def eval_qr3(feats_doc: list[dict], feats_pc: list[dict], ids: list[str], tau: float, mode: str) -> dict:
    ranks = []
    switched = 0
    for fd, fp in zip(feats_doc, feats_pc):
        if fd["margin_gap"] < tau:
            switched += 1
            if mode == "switch":
                top = [int(i) for i in fp["order"][:5] if fp["allowed"][i]]
            else:  # rrf_k60
                n = len(ids)
                r1 = np.empty(n, dtype=np.float64)
                r2 = np.empty(n, dtype=np.float64)
                r1[fd["order"]] = np.arange(1, n + 1)
                r2[fp["order"]] = np.arange(1, n + 1)
                rrf = np.where(fd["allowed"], 1.0 / (60.0 + r1) + 1.0 / (60.0 + r2), -np.inf)
                ord_rrf = np.argsort(-rrf, kind="stable")[:5]
                top = [int(i) for i in ord_rrf if rrf[i] > -np.inf]
        else:
            top = [int(i) for i in fd["order"][:5] if fd["allowed"][i]]
        got = [ids[i] for i in top]
        gold = fd["gold"]
        ranks.append(got.index(gold) + 1 if gold in got else None)
    return {"switched": switched, "switch_rate": switched / len(feats_doc), **metrics_retrieval(ranks)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    args = ap.parse_args()
    assert not (OUT / "summary.json").exists(), f"{OUT / 'summary.json'} 이미 있음(덮어쓰지 않음)"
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
    gold_ids = sorted({expected_id(r) for r in rows})
    random.Random(42).shuffle(gold_ids)
    explore_set = set(gold_ids[: len(gold_ids) // 2])

    items_exp, items_val = [], []
    for r in rows:
        gold = expected_id(r)
        q = r["question"]
        it = {
            "qid": r["question_id"],
            "gold": gold,
            "q": q,
            "qtok": TOK(q),
            "qtok_qr1": TOK(rewrite_qr1(q)),
            "qtok_qr2": TOK(rewrite_qr2(q)),
            "qtok_qr12": TOK(rewrite_qr1(rewrite_qr2(q))),
            "comp": detect_company(q, companies),
            "dts": None,
        }
        (items_exp if gold in explore_set else items_val).append(it)

    masks_F = build_masks(items_exp + items_val, comp_of, dt_of, use_comp=True, use_dt=False)

    # 1. 기준선 F + 특징량 추출
    doc_toks = [TOK(f"{head(docs[i])}\n{docs[i]['text']}") for i in ids]
    bm_F = FastBM25(doc_toks, k1=1.2, b=0.9)
    ds_exp = compute_masked_scores(bm_F, items_exp, masks_F, len(ids))
    ds_val = compute_masked_scores(bm_F, items_val, masks_F, len(ids))
    feats_exp = extract_features(items_exp, ds_exp, ids)
    feats_val = extract_features(items_val, ds_val, ids)

    val_F_r1 = sum(f["hit"] for f in feats_val) / len(feats_val)
    exp_F_r1 = sum(f["hit"] for f in feats_exp) / len(feats_exp)
    assert abs(val_F_r1 - 0.556) < 0.002, val_F_r1
    print(f"[자가점검] exp F R@1={exp_F_r1:.4f}, val F R@1={val_F_r1:.4f} (0.556)")

    # Part 1: 신호별 AUROC 및 임계값 평가
    signals = ("score1", "score1_norm", "margin_gap", "comp_or_gap")
    auroc_res = {}
    for sig in signals:
        auroc_res[sig] = {
            "explore": auroc([f["hit"] for f in feats_exp], [f[sig] for f in feats_exp]),
            "val": auroc([f["hit"] for f in feats_val], [f[sig] for f in feats_val]),
        }
    best_sig = max(signals, key=lambda s: auroc_res[s]["explore"])

    subgroup = {}
    for split_name, fs in (("explore", feats_exp), ("val", feats_val)):
        wc = [f for f in fs if f["has_company"]]
        nc = [f for f in fs if not f["has_company"]]
        subgroup[split_name] = {
            "with_company": {"n": len(wc), "hit_rate": sum(f["hit"] for f in wc) / len(wc)},
            "no_company": {"n": len(nc), "hit_rate": sum(f["hit"] for f in nc) / len(nc)},
        }

    # best_sig, margin_gap, comp_or_gap 운영 지점 (탐색용 분위수로 tau 고정 → 검증용 1회 평가)
    op_signals = list(dict.fromkeys([best_sig, "margin_gap", "comp_or_gap"]))
    op_tables = {}
    for sig in op_signals:
        exp_vals = [f[sig] for f in feats_exp]
        rows_op = []
        for p in (0.10, 0.20, 0.30, 0.40):
            tau = float(np.quantile(exp_vals, p))
            rows_op.append({
                "target_abstain": p,
                "explore": eval_threshold(feats_exp, sig, tau),
                "val": eval_threshold(feats_val, sig, tau),
            })
        op_tables[sig] = rows_op

    # 120문항 14B FW 읽기 전용 시뮬레이션
    fw_grades = load_fw_120()
    feat_by_qid = {f["qid"]: f for f in feats_exp + feats_val}
    sim120 = {}
    for sig in op_signals:
        sim120[sig] = [
            {"target_abstain": r["target_abstain"], **sim_fw_120(fw_grades, feat_by_qid, sig, r["explore"]["tau"])}
            for r in op_tables[sig]
        ]

    # Part 2: 오프라인 Query Rewrite (QR1, QR2, QR1+QR2)
    def run_qtok_key(key: str, items: list[dict]) -> dict:
        tmp = [{"qid": it["qid"], "gold": it["gold"], "qtok": it[key]} for it in items]
        return score_to_ranks(bm_F, tmp, ids, masks_F)

    qr2_cov_exp = sum(it["qtok_qr2"] != it["qtok"] for it in items_exp) / len(items_exp)
    qr2_cov_val = sum(it["qtok_qr2"] != it["qtok"] for it in items_val) / len(items_val)

    qr_rules = {}
    for label, key in (("QR1_strip", "qtok_qr1"), ("QR2_abbr", "qtok_qr2"), ("QR1_plus_QR2", "qtok_qr12")):
        qr_rules[label] = {
            "explore": run_qtok_key(key, items_exp),
            "val": run_qtok_key(key, items_val),
        }

    # Part 2: QR3 Corrective Re-search (Parent-Child chunk_800_100 2차 검색)
    c_toks, c_pidx = [], []
    for i, did in enumerate(ids):
        d = docs[did]
        h = head(d)
        for c in chunk_with_overlap(d["text"], ntok, 800, 100):
            c_toks.append(TOK(f"{h}\n{c}"))
            c_pidx.append(i)
    pidx_arr = np.asarray(c_pidx, dtype=np.int64)
    bm_pc = FastBM25(c_toks, k1=1.2, b=0.9)
    pc_ds_exp = compute_masked_scores(bm_pc, items_exp, masks_F, len(ids), parent_idx=pidx_arr)
    pc_ds_val = compute_masked_scores(bm_pc, items_val, masks_F, len(ids), parent_idx=pidx_arr)
    pc_feats_exp = extract_features(items_exp, pc_ds_exp, ids)
    pc_feats_val = extract_features(items_val, pc_ds_val, ids)

    qr3_res = {}
    for mode in ("switch", "rrf_k60"):
        grid = []
        for tau in (0.05, 0.10, 0.15, 0.20, 0.30, 1.0):
            grid.append({"tau": tau, **eval_qr3(feats_exp, pc_feats_exp, ids, tau, mode)})
        best_exp = max(grid, key=lambda x: x["recall@1"])
        best_val = eval_qr3(feats_val, pc_feats_val, ids, best_exp["tau"], mode)
        qr3_res[mode] = {"explore_grid": grid, "best_tau": best_exp["tau"], "best_exp": best_exp, "best_val": best_val}

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "split": {"explore_qs": len(items_exp), "val_qs": len(items_val)},
        "baseline_F": {
            "explore": metrics_retrieval([1 if f["hit"] else None for f in feats_exp]),
            "val": metrics_retrieval([1 if f["hit"] else None for f in feats_val]),
        },
        "part1_threshold": {
            "auroc": auroc_res,
            "best_signal": best_sig,
            "subgroup_has_company": subgroup,
            "operating_points": op_tables,
            "sim_fw_120": sim120,
        },
        "part2_query_rewrite": {
            "qr2_coverage": {"explore": qr2_cov_exp, "val": qr2_cov_val},
            "rules": qr_rules,
            "qr3_corrective": qr3_res,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료 ({summary['elapsed_sec']}s) -> {OUT / 'summary.json'}")

    print("\n[Part 1] AUROC (Hit 예측)")
    for s in signals:
        print(f"  {s:12s} exp={auroc_res[s]['explore']:.4f}  val={auroc_res[s]['val']:.4f}")
    print(f"  (최고 신호: {best_sig})")
    print(f"\n[Part 1] 검증용 운영 지점 ({best_sig})")
    for r in op_tables[best_sig]:
        v = r["val"]
        print(f"  target={r['target_abstain']:.0%} tau={v['tau']:.4f} -> abstain={v['abstain_rate']:.1%}, ans_R@1={v['answered_r1']:.4f}, miss_prec={v['abstain_miss_prec']:.4f}, false_abs={v['false_abstain_rate']:.4f}")
    print("\n[Part 1] 120문항 14B FW 시뮬레이션 (comp_or_gap vs best_sig)")
    for sig in op_signals:
        print(f"  -- {sig} --")
        for s in sim120[sig]:
            print(f"  target={s['target_abstain']:.0%} abs={s['abstained']}({s['abstained_breakdown']}) ans={s['answered']} full={s['base_full_rate']:.3f}->{s['answered_full_rate']:.3f}")

    print("\n[Part 2] Query Rewrite & Corrective Re-search (val R@1 vs F 0.5563)")
    print(f"  QR2 약어 확장 커버리지: exp={qr2_cov_exp:.2%}, val={qr2_cov_val:.2%}")
    for lbl, d in qr_rules.items():
        print(f"  {lbl:14s} exp_R@1={d['explore']['recall@1']:.4f}  val_R@1={d['val']['recall@1']:.4f} ({d['val']['recall@1'] - val_F_r1:+.4f})  val_R@5={d['val']['recall@5']:.4f}")
    for mode, d in qr3_res.items():
        be, bv = d["best_exp"], d["best_val"]
        print(f"  QR3_{mode:8s} (tau={d['best_tau']:.2f}, sw={bv['switch_rate']:.1%}) exp_R@1={be['recall@1']:.4f}  val_R@1={bv['recall@1']:.4f} ({bv['recall@1'] - val_F_r1:+.4f})  val_R@5={bv['recall@5']:.4f}")


if __name__ == "__main__":
    main()
