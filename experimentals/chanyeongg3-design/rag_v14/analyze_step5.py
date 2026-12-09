"""STEP 5 RAG(Base p0lock vs v14_a1_postthink_dual b512g) 채점 병합 및 공식 지표 집계 스크립트."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.evaluation_reports as rep


def load_jsonl(path: Path) -> list[dict]:
    """UTF-8 JSONL 파일을 읽어 딕셔너리 리스트로 반환한다."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    """Base와 v14 채점 결과를 병합·검증하고 공식 score/compare 및 대표 사례를 출력한다."""
    judge_dir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_clean/results"
    pred_dir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/predictions_clean"
    art_dir = ROOT / "experimentals/chanyeongg3-design/rag_v14/artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    scores: dict[str, dict] = {}
    for arm in ("base", "v14"):
        parts = load_jsonl(judge_dir / f"{arm}_part1.jsonl") + load_jsonl(
            judge_dir / f"{arm}_part2.jsonl"
        )
        pack = json.loads((pred_dir / f"packet_{arm}.json").read_text(encoding="utf-8"))
        reviews = {
            "judge": {
                "model": "claude-opus-5-5",
                "revision": "medium",
                "judge_mode": "pure_llm",
            },
            "protocol": pack["protocol"],
            "rows": parts,
        }
        (art_dir / f"judge_{arm}.json").write_text(
            json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        score_obj = rep.score(pack, reviews, None)
        print(f"=== {arm}: SCORED {len(score_obj.get('questions', []))} items ===")
        (art_dir / f"score_{arm}.json").write_text(
            json.dumps(score_obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        scores[arm] = score_obj
        summary_keys = {k: v for k, v in score_obj.items() if k != "questions"}
        print(json.dumps(summary_keys, ensure_ascii=False, indent=2))

    comp = rep.compare(scores["base"], scores["v14"], scope="pipeline")
    (art_dir / "compare_base_vs_v14.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comp_summary = {
        k: v for k, v in comp.items() if k not in ("rows", "per_question", "questions", "items")
    }
    print("=== COMPARE (scope=pipeline) ===")
    print(json.dumps(comp_summary, ensure_ascii=False, indent=2))

    # 보류(null) 항목 및 주요 승패(개선/회귀) 사례 요약 출력
    base_q = {q["question_id"]: q for q in scores["base"]["questions"]}
    v14_q = {q["question_id"]: q for q in scores["v14"]["questions"]}

    pending_base = [
        (qid, q.get("grade"), q.get("auto", {}).get("errors"), q.get("auto", {}).get("detail", {}).get("reason"))
        for qid, q in base_q.items()
        if q.get("grade") is None
    ]
    pending_v14 = [
        (qid, q.get("grade"), q.get("auto", {}).get("errors"), q.get("auto", {}).get("detail", {}).get("reason"))
        for qid, q in v14_q.items()
        if q.get("grade") is None
    ]
    print("=== PENDING (grade is None) ===")
    print("base:", pending_base)
    print("v14:", pending_v14)

    rank = {"완전 충족": 2, "부분 충족": 1, "미흡": 0}
    improved = []
    regressed = []
    for qid in base_q:
        gb = base_q[qid].get("grade")
        gv = v14_q[qid].get("grade")
        if gb in rank and gv in rank:
            if rank[gv] > rank[gb]:
                improved.append((rank[gv] - rank[gb], qid, gb, gv))
            elif rank[gv] < rank[gb]:
                regressed.append((rank[gb] - rank[gv], qid, gb, gv))

    improved.sort(reverse=True)
    regressed.sort(reverse=True)
    print(f"=== PAIRED DELTA: improved={len(improved)}, regressed={len(regressed)} ===")
    print("Top improved (diff, qid, base, v14):", improved[:10])
    print("Top regressed (diff, qid, base, v14):", regressed[:10])

    # 대표 사례 상세 출력 (개선 상위 5개 + 회귀 상위 5개 + 보류)
    sample_ids = [x[1] for x in improved[:5]] + [x[1] for x in regressed[:5]] + [x[0] for x in pending_base]
    print("=== SAMPLE CASES ===")
    for qid in sample_ids:
        bq = base_q[qid]
        vq = v14_q[qid]
        print(
            json.dumps(
                {
                    "question_id": qid,
                    "expected_document": bq.get("expected_document"),
                    "base": {
                        "grade": bq.get("grade"),
                        "coverage": bq.get("coverage"),
                        "grounding": bq.get("grounding"),
                        "errors": bq.get("auto", {}).get("errors"),
                        "reason": bq.get("auto", {}).get("detail", {}).get("reason"),
                    },
                    "v14": {
                        "grade": vq.get("grade"),
                        "coverage": vq.get("coverage"),
                        "grounding": vq.get("grounding"),
                        "errors": vq.get("auto", {}).get("errors"),
                        "reason": vq.get("auto", {}).get("detail", {}).get("reason"),
                    },
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
