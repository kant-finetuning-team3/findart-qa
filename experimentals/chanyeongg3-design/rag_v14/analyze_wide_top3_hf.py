"""Hard Filter 11건 + 기존 wide_top3 109건 채점 병합 및 공식 score·compare 집계 스크립트."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.evaluation_reports as rep


def main() -> None:
    """11건 신규 채점 + 109건 기존 채점을 병합해 score/compare를 출력한다."""
    art_dir = ROOT / "experimentals/chanyeongg3-design/rag_v14/artifacts"
    old_judge = json.loads((art_dir / "judge_v14_m1_wide_top3.json").read_text(encoding="utf-8"))
    hf_11_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_wide_top3_hf/results/hf_11.jsonl"
    hf_11 = {int(r["question_id"]): r for r in map(json.loads, hf_11_path.read_text(encoding="utf-8").splitlines()) if r}

    merged_rows = [
        hf_11[int(r["question_id"])] if int(r["question_id"]) in hf_11 else r
        for r in old_judge["rows"]
    ]
    pack_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/predictions_wide_top3_hf/packet_v14_m1_wide_top3_hardfilter.json"
    pack = json.loads(pack_path.read_text(encoding="utf-8"))

    reviews = {
        "judge": old_judge["judge"],
        "protocol": pack["protocol"],
        "rows": merged_rows,
    }
    (art_dir / "judge_v14_m1_wide_top3_hardfilter.json").write_text(
        json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sc_hf = rep.score(pack, reviews, None)
    (art_dir / "score_v14_m1_wide_top3_hardfilter.json").write_text(
        json.dumps(sc_hf, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sc_wide = json.loads((art_dir / "score_v14_m1_wide_top3.json").read_text(encoding="utf-8"))
    comp = rep.compare(sc_wide, sc_hf, scope="pipeline")
    (art_dir / "compare_wide_top3_vs_hardfilter.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    errs = Counter(e for q in sc_hf["questions"] for e in q.get("auto", {}).get("errors", []))
    print("=== v14_m1_wide_top3_hardfilter (120 items) ===")
    print(json.dumps({"clean_subset": sc_hf["clean_subset"], "rag_breakdown": sc_hf["rag_breakdown"], "errors": dict(errs)}, ensure_ascii=False, indent=2))

    # 11개 변경 문항의 Before -> After 변화 출력
    old_q = {q["question_id"]: q for q in sc_wide["questions"]}
    new_q = {q["question_id"]: q for q in sc_hf["questions"]}
    print("=== 11 CHANGED ITEMS (wide_top3 -> wide_top3 + hardfilter) ===")
    for qid in sorted(hf_11):
        print(qid, "|", old_q[qid].get("grade"), "->", new_q[qid].get("grade"), "| old_err=", old_q[qid].get("auto", {}).get("errors"), "| new_err=", new_q[qid].get("auto", {}).get("errors"))


if __name__ == "__main__":
    main()
