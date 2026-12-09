"""M1_hybrid_struct_topk(Dev 120) 및 MT3(75턴) + v14_a1(b512g) 공식 집계·비교 스크립트."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.evaluation_reports as rep


def load_jsonl(path: Path) -> list[dict]:
    """UTF-8 JSONL 파일을 읽어 리스트로 반환한다."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _err_counts(score_obj: dict) -> dict[str, int]:
    c: Counter[str] = Counter()
    for q in score_obj["questions"]:
        for e in q.get("auto", {}).get("errors", []):
            c[e] += 1
    return dict(c)


def main() -> None:
    """M1_hybrid 및 MT3 채점 결과를 병합해 score·compare 및 무누수 서브셋 통계를 출력한다."""
    jdir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_m1_mt3/results"
    pdir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3"
    art_dir = ROOT / "experimentals/chanyeongg3-design/rag_v14/artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("v14_m1_hybrid", pdir / "packet_v14_m1_hybrid.json", ["m1_part1.jsonl", "m1_part2.jsonl"]),
        ("v14_mt3", pdir / "packet_v14_mt3.json", ["mt3_part1.jsonl", "mt3_part2.jsonl"]),
    ]

    scores: dict[str, dict] = {}
    for arm, pack_path, part_files in configs:
        rows = []
        for pf in part_files:
            rows.extend(load_jsonl(jdir / pf))
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        reviews = {
            "judge": {
                "model": "claude-opus-5-5",
                "revision": "medium",
                "judge_mode": "pure_llm",
            },
            "protocol": pack["protocol"],
            "rows": rows,
        }
        (art_dir / f"judge_{arm}.json").write_text(
            json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        sc = rep.score(pack, reviews, None)
        (art_dir / f"score_{arm}.json").write_text(
            json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        scores[arm] = sc
        summary = {k: v for k, v in sc.items() if k != "questions"}
        print(f"=== {arm} ({len(sc['questions'])} items) ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"{arm} errors:", _err_counts(sc))

    # 1) Dev 120 1:1 비교: top3_multidoc + v14 vs M1_hybrid + v14
    score_top3 = json.loads((art_dir / "score_v14.json").read_text(encoding="utf-8"))
    comp_top3_vs_m1 = rep.compare(score_top3, scores["v14_m1_hybrid"], scope="pipeline")
    (art_dir / "compare_v14_top3_vs_m1_hybrid.json").write_text(
        json.dumps(comp_top3_vs_m1, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== COMPARE: v14(top3_multidoc) vs v14(M1_hybrid) ===")
    print(
        json.dumps(
            {
                "pairs": comp_top3_vs_m1["pairs"],
                "base_rag_breakdown": comp_top3_vs_m1["base"]["rag_breakdown"],
                "cand_rag_breakdown": comp_top3_vs_m1["candidate"]["rag_breakdown"],
                "base_diagnostics": comp_top3_vs_m1["base"]["diagnostics"],
                "cand_diagnostics": comp_top3_vs_m1["candidate"]["diagnostics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    # M1_hybrid vs top3_multidoc 주요 승패 사례 출력
    top3_q = {q["question_id"]: q for q in score_top3["questions"]}
    m1_q = {q["question_id"]: q for q in scores["v14_m1_hybrid"]["questions"]}
    rank = {"완전 충족": 2, "부분 충족": 1, "미흡": 0}
    m1_wins, top3_wins = [], []
    for qid in top3_q:
        gt, gm = top3_q[qid].get("grade"), m1_q[qid].get("grade")
        if gt in rank and gm in rank:
            if rank[gm] > rank[gt]:
                m1_wins.append((rank[gm] - rank[gt], qid, gt, gm))
            elif rank[gt] > rank[gm]:
                top3_wins.append((rank[gt] - rank[gm], qid, gt, gm))
    m1_wins.sort(reverse=True)
    top3_wins.sort(reverse=True)
    print(f"Paired Dev120: M1_wins={len(m1_wins)}, top3_wins={len(top3_wins)}")
    print("Top M1 wins:", m1_wins[:8])
    print("Top top3 wins:", top3_wins[:8])

    # 2) MT3 무누수 69턴 통계 및 어제 Exp2+MT3 비교
    clean_ids = set(json.loads((art_dir / "mt3_clean_ids.json").read_text(encoding="utf-8")))
    clean_rows = [q for q in scores["v14_mt3"]["questions"] if q["question_id"] in clean_ids]
    clean_grades = Counter(q.get("grade") for q in clean_rows)
    print(
        f"=== MT3 clean subset (n={len(clean_rows)}): grades={dict(clean_grades)}, "
        f"full_rate={clean_grades['완전 충족']/max(1, len(clean_rows)):.4f} ==="
    )

    old_mt3_path = ROOT / "experimentals/chanyeongg3-design/rag/artifacts/stage2_multiturn/score_MT3.json"
    if old_mt3_path.exists():
        old_mt3 = json.loads(old_mt3_path.read_text(encoding="utf-8"))
        old_summary = old_mt3.get("adjudicated") or old_mt3.get("automatic")
        old_diag = old_mt3.get("diagnostics")
        old_rb = old_mt3.get("rag_breakdown")
        print("=== Old Exp2 + MT3 summary ===")
        print(json.dumps({"adjudicated": old_summary, "diagnostics": old_diag, "rag_breakdown": old_rb}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
