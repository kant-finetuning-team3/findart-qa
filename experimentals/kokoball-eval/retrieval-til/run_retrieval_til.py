"""TIL 기반 오프라인 검색 레버 탐색: Parent-Child, BM25 b 상한, 공시유형 필터.

사용(레포 루트 또는 아무 경로에서):
  <venv>/python experimentals/kokoball-eval/retrieval-til/run_retrieval_til.py --tokenizer <qwen3-14b-tokenizer.json>
- 모델 호출 없음, reference_answers 읽지 않음(누수 방지).
- 탐색용 절반(seed 42)에서만 후보를 고르고, 승자만 검증용 절반에서 1회 확인한다.
- 결과: base-run/exp_retrieval_til/summary.json (있으면 멈춤)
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
from rank_bm25 import BM25Okapi
from scipy import sparse
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tuning"))
sys.path.insert(0, str(HERE.parent / "rag-next"))
sys.path.insert(0, str(HERE.parent / "context-assembly"))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_improve import detect_company
from run_retrieval import expected_id
from tune_grid import TOKENIZERS, chunk_with_overlap, metrics_retrieval

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
OUT = ROOT.parent / "base-run" / "exp_retrieval_til"
TOK = TOKENIZERS["strip_bi"]

SEC_HEAD = re.compile(r"^#{2,3}\s")
EXPLICIT_DT_ALIASES = {
    "기업지배구조보고서": "기업지배구조보고서공시",
    "기업지배구조 보고서": "기업지배구조보고서공시",
    "의결권대리행사권유": "의결권대리행사권유참고서류",
    "의결권대리행사": "의결권대리행사권유참고서류",
    "의결권 대리행사": "의결권대리행사권유참고서류",
    "주주총회 소집공고": "주주총회소집공고",
    "주주총회 소집결의": "주주총회소집결의",
    "정기주주총회 결과": "정기주주총회결과",
    "감사보고서": "감사보고서제출",
    "잠정실적": "연결재무제표기준영업(잠정)실적(공정공시)",
    "영업(잠정)실적": "연결재무제표기준영업(잠정)실적(공정공시)",
    "지속가능경영보고서": "지속가능경영보고서등관련사항(자율공시)",
    "기업설명회": "기업설명회(IR)개최(안내공시)",
    "자기주식처분결정": "주요사항보고서(자기주식처분결정)",
    "현금배당결정": "현금_현물배당결정",
    "현물배당결정": "현금_현물배당결정",
}


def build_dt_aliases(doc_types: list[str]) -> dict[str, set[str]]:
    dt_set = set(doc_types)
    aliases: dict[str, set[str]] = {}
    for dt in doc_types:
        cands = {dt, dt.replace("_", " "), dt.replace("_", "")}
        if "(" in dt:
            base = dt.split("(", 1)[0].strip()
            if len(base) >= 4:
                cands.add(base)
        for c in cands:
            if len(c) >= 3:
                aliases.setdefault(c, set()).add(dt)
    for alias, target in EXPLICIT_DT_ALIASES.items():
        if target in dt_set:
            aliases.setdefault(alias, set()).add(target)
    return aliases


def detect_doc_types(question: str, aliases: dict[str, set[str]]) -> set[str] | None:
    """질문에서 공시유형명을 결정적으로 검출. 모호하게 여러 계열이 겹치면 None."""
    hits = [(a, dts) for a, dts in aliases.items() if a in question]
    if not hits:
        return None
    max_len = max(len(a) for a, _ in hits)
    matched: set[str] = set()
    for a, dts in hits:
        if len(a) == max_len:
            matched.update(dts)
    families = {d.split("(", 1)[0] for d in matched}
    return matched if len(families) == 1 else None


_TEST_ALIASES = build_dt_aliases([
    "사업보고서",
    "기업지배구조보고서공시",
    "투자설명서",
    "주식등의대량보유상황보고서(약식)",
    "주식등의대량보유상황보고서(일반)",
    "현금_현물배당결정",
])
assert detect_doc_types("기업지배구조보고서 기준 사외이사 현황은?", _TEST_ALIASES) == {"기업지배구조보고서공시"}
assert detect_doc_types("주식등의대량보유상황보고서 내역", _TEST_ALIASES) == {
    "주식등의대량보유상황보고서(약식)",
    "주식등의대량보유상황보고서(일반)",
}
assert detect_doc_types("사업보고서와 투자설명서 비교", _TEST_ALIASES) is None
assert detect_doc_types("현금 현물배당결정 금액은?", _TEST_ALIASES) == {"현금_현물배당결정"}


def split_sections(text: str) -> list[str]:
    """마크다운 소제목(##, ###) 기준 섹션 분할."""
    secs, cur = [], []
    for line in text.split("\n"):
        if SEC_HEAD.match(line) and cur:
            secs.append("\n".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        secs.append("\n".join(cur))
    return [s for s in secs if s.strip()]


assert split_sections("## 1. 개요\n본문\n### 1-1. 세부\n내용") == ["## 1. 개요\n본문", "### 1-1. 세부\n내용"]
assert split_sections("제목 없는 본문") == ["제목 없는 본문"]


class FastBM25:
    """BM25Okapi와 수치가 일치하는 희소 행렬 배치 점수기."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.2, b: float = 0.9):
        bm = BM25Okapi(corpus, k1=k1, b=b)
        self.vocab = {t: i for i, t in enumerate(bm.idf)}
        rows, cols, vals = [], [], []
        avgdl = bm.avgdl
        for doc_i, (df, dl) in enumerate(zip(bm.doc_freqs, bm.doc_len)):
            denom_base = k1 * (1.0 - b + b * dl / avgdl)
            for t, tf in df.items():
                rows.append(self.vocab[t])
                cols.append(doc_i)
                vals.append(bm.idf[t] * (tf * (k1 + 1.0)) / (tf + denom_base))
        self.W_T = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.vocab), len(corpus)), dtype=np.float64)
        q0 = corpus[0][:10]
        assert np.allclose(self.score_batch([q0])[0], bm.get_scores(q0), atol=1e-9), "FastBM25 수치 불일치"

    def score_batch(self, qtoks: list[list[str]]) -> np.ndarray:
        rows, cols, vals = [], [], []
        for qi, qt in enumerate(qtoks):
            counts: dict[int, int] = {}
            for t in qt:
                ti = self.vocab.get(t)
                if ti is not None:
                    counts[ti] = counts.get(ti, 0) + 1
            for ti, c in counts.items():
                rows.append(qi)
                cols.append(ti)
                vals.append(c)
        Q = sparse.csr_matrix((vals, (rows, cols)), shape=(len(qtoks), len(self.vocab)), dtype=np.float64)
        return (Q @ self.W_T).toarray()


def score_to_ranks(bm: FastBM25, items: list[dict], ids: list[str], masks: dict | None = None,
                   parent_idx: np.ndarray | None = None, batch_size: int = 512) -> dict:
    """items의 precomputed qtok로 BM25 검색 순위 계산."""
    ranks = []
    n_docs = len(ids)
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        scores_mat = bm.score_batch([it["qtok"] for it in chunk])
        for it, s in zip(chunk, scores_mat):
            if parent_idx is not None:
                ds = np.full(n_docs, -np.inf, dtype=np.float64)
                np.maximum.at(ds, parent_idx, s)
            else:
                ds = s.copy()
            if masks is not None:
                m = masks[it["qid"]]
                if m is not None:
                    ds = np.where(m, ds, -np.inf)
            top = np.argsort(-ds, kind="stable")[:5]
            got = [ids[i] for i in top if ds[i] > -np.inf]
            gold = it["gold"]
            ranks.append(got.index(gold) + 1 if gold in got else None)
    return metrics_retrieval(ranks)


def build_masks(items: list[dict], comp_of: list[set[str]], dt_of: list[set[str]],
                use_comp: bool, use_dt: bool) -> dict:
    n_docs = len(comp_of)
    comp_masks: dict[str, np.ndarray] = {}
    dt_masks: dict[tuple[str, ...], np.ndarray] = {}
    out = {}
    for it in items:
        m = None
        if use_comp and it["comp"]:
            c = it["comp"]
            if c not in comp_masks:
                comp_masks[c] = np.array([c in comp_of[j] for j in range(n_docs)], dtype=bool)
            if comp_masks[c].any():
                m = comp_masks[c]
        if use_dt and it["dts"]:
            key = tuple(sorted(it["dts"]))
            if key not in dt_masks:
                dt_masks[key] = np.array([bool(it["dts"] & dt_of[j]) for j in range(n_docs)], dtype=bool)
            dm = dt_masks[key]
            if m is not None:
                inter = m & dm
                if inter.any():
                    m = inter
            elif dm.any():
                m = dm
        out[it["qid"]] = m
    return out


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
    id_to_idx = {did: i for i, did in enumerate(ids)}
    comp_of = [{r["company"] for r in docs[i]["source_references"]} for i in ids]
    dt_of = [{r["doc_type"] for r in docs[i]["source_references"]} for i in ids]
    companies = sorted(set().union(*comp_of))
    all_doc_types = sorted(set().union(*dt_of))
    dt_aliases = build_dt_aliases(all_doc_types)

    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    gold_ids = sorted({expected_id(r) for r in rows})  # tune_grid.py·run_improve.py와 동일 분할
    random.Random(42).shuffle(gold_ids)
    explore_set = set(gold_ids[: len(gold_ids) // 2])

    items_exp, items_val = [], []
    for r in rows:
        gold = expected_id(r)
        it = {
            "qid": r["question_id"],
            "gold": gold,
            "qtok": TOK(r["question"]),
            "comp": detect_company(r["question"], companies),
            "dts": detect_doc_types(r["question"], dt_aliases),
        }
        (items_exp if gold in explore_set else items_val).append(it)

    masks_none = {it["qid"]: None for it in items_exp + items_val}
    masks_F = build_masks(items_exp + items_val, comp_of, dt_of, use_comp=True, use_dt=False)
    masks_DT = build_masks(items_exp + items_val, comp_of, dt_of, use_comp=True, use_dt=True)

    # 1. 기준선 재현 자가 점검 (B, F)
    doc_toks = [TOK(f"{head(docs[i])}\n{docs[i]['text']}") for i in ids]
    bm_base = FastBM25(doc_toks, k1=1.2, b=0.9)
    base_B_exp = score_to_ranks(bm_base, items_exp, ids, masks_none)
    base_B_val = score_to_ranks(bm_base, items_val, ids, masks_none)
    base_F_exp = score_to_ranks(bm_base, items_exp, ids, masks_F)
    base_F_val = score_to_ranks(bm_base, items_val, ids, masks_F)
    assert abs(base_B_val["recall@1"] - 0.539) < 0.002, base_B_val
    assert abs(base_F_val["recall@1"] - 0.556) < 0.002, base_F_val
    print(f"[자가점검] val B={base_B_val['recall@1']:.4f} (0.539), F={base_F_val['recall@1']:.4f} (0.556)")

    # 2. 실험 A: Parent-Child BM25 (탐색용만 먼저 실행)
    exp_a = []
    a_variants = [(f"chunk_{sz}_{ov}", sz, ov) for sz in (400, 600, 800) for ov in (0, 100)] + [("section_h2_h3", None, None)]
    a_cache = {}
    for name, sz, ov in a_variants:
        c_toks, c_pidx = [], []
        for i, did in enumerate(ids):
            d = docs[did]
            h = head(d)
            pieces = split_sections(d["text"]) if sz is None else chunk_with_overlap(d["text"], ntok, sz, ov)
            for c in pieces:
                c_toks.append(TOK(f"{h}\n{c}"))
                c_pidx.append(i)
        pidx_arr = np.asarray(c_pidx, dtype=np.int64)
        bm_c = FastBM25(c_toks, k1=1.2, b=0.9)
        m_exp = score_to_ranks(bm_c, items_exp, ids, masks_F, parent_idx=pidx_arr)
        exp_a.append({"name": name, "n_chunks": len(c_toks), **m_exp})
        a_cache[name] = (bm_c, pidx_arr, len(c_toks))
    best_a = max(exp_a, key=lambda x: x["recall@1"])
    bm_best_a, pidx_best_a, _ = a_cache[best_a["name"]]
    best_a_val = score_to_ranks(bm_best_a, items_val, ids, masks_F, parent_idx=pidx_best_a)

    # 3. 실험 B1: k1 x b (b=0.9, 0.95, 1.0)
    exp_b1 = []
    b1_cache = {}
    for k1 in (0.9, 1.2, 1.5):
        for b in (0.9, 0.95, 1.0):
            bm_kb = FastBM25(doc_toks, k1=k1, b=b)
            m_F = score_to_ranks(bm_kb, items_exp, ids, masks_F)
            m_B = score_to_ranks(bm_kb, items_exp, ids, masks_none)
            exp_b1.append({"k1": k1, "b": b, "with_company": m_F, "no_company": m_B})
            b1_cache[(k1, b)] = bm_kb
    best_b1 = max(exp_b1, key=lambda x: x["with_company"]["recall@1"])
    bm_best_b1 = b1_cache[(best_b1["k1"], best_b1["b"])]
    best_b1_val = score_to_ranks(bm_best_b1, items_val, ids, masks_F)

    # 4. 실험 B2: doc_type 필터 진단 + 평가
    def dt_stats(items):
        det = [it for it in items if it["dts"]]
        hit = sum(bool(it["dts"] & dt_of[id_to_idx[it["gold"]]]) for it in det)
        return {"n": len(items), "detected": len(det), "coverage": len(det) / len(items),
                "gold_match": hit, "precision": (hit / len(det)) if det else 0.0}

    b2_exp = score_to_ranks(bm_base, items_exp, ids, masks_DT)
    b2_val = score_to_ranks(bm_base, items_val, ids, masks_DT)

    # 5. 조합 (explore에서 best B1 + B2, 그리고 A가 F보다 높으면 A + best B1/B2도 확인)
    combos_exp = []
    c_b1_b2_exp = score_to_ranks(bm_best_b1, items_exp, ids, masks_DT)
    combos_exp.append({"name": f"B1(k1={best_b1['k1']},b={best_b1['b']})+B2(doc_type)", "kind": "doc", **c_b1_b2_exp})
    if best_a["recall@1"] > base_F_exp["recall@1"]:
        m_a_b2 = score_to_ranks(bm_best_a, items_exp, ids, masks_DT, parent_idx=pidx_best_a)
        combos_exp.append({"name": f"A({best_a['name']})+B2(doc_type)", "kind": "pc_dt", **m_a_b2})
        # A with best B1 k1,b
        sz_hit = [v for v in a_variants if v[0] == best_a["name"]][0]
        c_toks, c_pidx = [], []
        for i, did in enumerate(ids):
            d = docs[did]
            h = head(d)
            pieces = split_sections(d["text"]) if sz_hit[1] is None else chunk_with_overlap(d["text"], ntok, sz_hit[1], sz_hit[2])
            for c in pieces:
                c_toks.append(TOK(f"{h}\n{c}"))
                c_pidx.append(i)
        pidx_ab = np.asarray(c_pidx, dtype=np.int64)
        bm_ab = FastBM25(c_toks, k1=best_b1["k1"], b=best_b1["b"])
        m_ab_f = score_to_ranks(bm_ab, items_exp, ids, masks_F, parent_idx=pidx_ab)
        m_ab_dt = score_to_ranks(bm_ab, items_exp, ids, masks_DT, parent_idx=pidx_ab)
        combos_exp.append({"name": f"A({best_a['name']})+B1(k1={best_b1['k1']},b={best_b1['b']})", "kind": "pc_b1", **m_ab_f})
        combos_exp.append({"name": f"A({best_a['name']})+B1+B2", "kind": "pc_b1_dt", **m_ab_dt})

    best_combo = max(combos_exp, key=lambda x: x["recall@1"])
    if best_combo["kind"] == "doc":
        best_combo_val = score_to_ranks(bm_best_b1, items_val, ids, masks_DT)
    elif best_combo["kind"] == "pc_dt":
        best_combo_val = score_to_ranks(bm_best_a, items_val, ids, masks_DT, parent_idx=pidx_best_a)
    elif best_combo["kind"] == "pc_b1":
        best_combo_val = score_to_ranks(bm_ab, items_val, ids, masks_F, parent_idx=pidx_ab)
    else:
        best_combo_val = score_to_ranks(bm_ab, items_val, ids, masks_DT, parent_idx=pidx_ab)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "split": {"explore_docs": len(explore_set), "val_docs": len(gold_ids) - len(explore_set),
                  "explore_qs": len(items_exp), "val_qs": len(items_val)},
        "baseline": {"B_exp": base_B_exp, "B_val": base_B_val, "F_exp": base_F_exp, "F_val": base_F_val},
        "exp_A_parent_child": {"explore_all": exp_a, "best_name": best_a["name"], "best_exp": best_a, "best_val": best_a_val},
        "exp_B1_bm25_grid": {"explore_all": exp_b1, "best_k1": best_b1["k1"], "best_b": best_b1["b"],
                             "best_exp": best_b1["with_company"], "best_val": best_b1_val},
        "exp_B2_doc_type": {"detector_explore": dt_stats(items_exp), "detector_val": dt_stats(items_val),
                            "exp": b2_exp, "val": b2_val},
        "combos": {"explore_all": combos_exp, "best_name": best_combo["name"], "best_exp": best_combo, "best_val": best_combo_val},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료 ({summary['elapsed_sec']}s) -> {OUT / 'summary.json'}")
    print("\n[실험 A 탐색용]")
    for x in exp_a:
        print(f"  {x['name']:15s} chunks={x['n_chunks']:4d} R@1={x['recall@1']:.4f} R@3={x['recall@3']:.4f} R@5={x['recall@5']:.4f}")
    print("\n[실험 B1 탐색용 (회사필터 O)]")
    for x in exp_b1:
        m = x["with_company"]
        print(f"  k1={x['k1']:.1f} b={x['b']:.2f} R@1={m['recall@1']:.4f} R@3={m['recall@3']:.4f} R@5={m['recall@5']:.4f}")
    print("\n[검증용(val) 최종 비교 vs 기준선 F]")
    rows_cmp = [
        ("Baseline F (k1=1.2, b=0.9)", base_F_exp, base_F_val),
        (f"Exp A best ({best_a['name']})", best_a, best_a_val),
        (f"Exp B1 best (k1={best_b1['k1']}, b={best_b1['b']})", best_b1["with_company"], best_b1_val),
        ("Exp B2 (doc_type filter)", b2_exp, b2_val),
        (f"Combo ({best_combo['name']})", best_combo, best_combo_val),
    ]
    for label, me, mv in rows_cmp:
        d_val = mv["recall@1"] - base_F_val["recall@1"]
        print(f"  {label:38s} exp_R@1={me['recall@1']:.4f}  val_R@1={mv['recall@1']:.4f} ({d_val:+.4f})  val_R@5={mv['recall@5']:.4f}")


if __name__ == "__main__":
    main()
