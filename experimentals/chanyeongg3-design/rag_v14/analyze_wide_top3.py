"""M1_hybrid_wide_top3(Dev 120) 공식 채점 집계 및 3자 비교(top3_multidoc vs M1_hybrid vs wide_top3) 스크립트."""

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
    """wide_part1 + wide_part2 병합 후 score/compare 및 3자 요약 지표를 출력한다."""
    jdir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_wide_top3/results"
    pdir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/predictions_wide_top3"
    art_dir = ROOT / "experimentals/chanyeongg3-design/rag_v14/artifacts"

    rows = load_jsonl(jdir / "wide_part1.jsonl") + load_jsonl(jdir / "wide_part2.jsonl")
    pack = json.loads((pdir / "packet_v14_m1_wide_top3.json").read_text(encoding="utf-8"))
    reviews = {
        "judge": {
            "model": "claude-opus-5-5",
            "revision": "medium",
            "judge_mode": "pure_llm",
        },
        "protocol": pack["protocol"],
        "rows": rows,
    }
    (art_dir / "judge_v14_m1_wide_top3.json").write_text(
        json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sc_wide = rep.score(pack, reviews, None)
    (art_dir / "score_v14_m1_wide_top3.json").write_text(
        json.dumps(sc_wide, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {k: v for k, v in sc_wide.items() if k != "questions"}
    print("=== v14_m1_wide_top3 (120 items) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wide errors:", _err_counts(sc_wide))

    # top3_multidoc + v14 대비 1:1 비교
    sc_top3 = json.loads((art_dir / "score_v14.json").read_text(encoding="utf-8"))
    comp_top3 = rep.compare(sc_top3, sc_wide, scope="pipeline")
    (art_dir / "compare_v14_top3_vs_wide_top3.json").write_text(
        json.dumps(comp_top3, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== COMPARE: top3_multidoc vs M1_hybrid_wide_top3 (v14) ===")
    print("pairs:", comp_top3["pairs"])
    print("wide diagnostics:", comp_top3["candidate"]["diagnostics"])

    # M1_hybrid_struct_topk + v14 대비 1:1 비교
    sc_m1 = json.loads((art_dir / "score_v14_m1_hybrid.json").read_text(encoding="utf-8"))
    comp_m1 = rep.compare(sc_m1, sc_wide, scope="pipeline")
    (art_dir / "compare_v14_m1_vs_wide_top3.json").write_text(
        json.dumps(comp_m1, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== COMPARE: M1_hybrid_struct_topk vs M1_hybrid_wide_top3 (v14) ===")
    print("pairs:", comp_m1["pairs"])


if __name__ == "__main__":
    main()
