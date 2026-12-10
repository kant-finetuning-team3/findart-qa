"""test-200 × M1_hybrid_wide_top3 3개 조합의 공식 채점 집계·비교·보고서 생성 스크립트(문항 원문은 저장소 산출물에 넣지 않는다)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.evaluation_reports as rep

DATA_DIR = ROOT / "data/experiments/chanyeongg3-design/rag_v14"
PRED_DIR = DATA_DIR / "predictions_test200"
JUDGE_DIR = DATA_DIR / "judge_test200"
ART_DIR = Path(__file__).resolve().parent / "artifacts"
REPORT_PATH = Path(__file__).resolve().parent / "TEST200_WIDE_TOP3_REPORT.md"
ARMS = {
    "base_p0lock": "base_test200_wide_top3_p0lock",
    "v14_p0lock": "v14_test200_wide_top3_p0lock",
    "v14_b512g": "v14_test200_wide_top3_b512g",
}
LABELS = {
    "base_p0lock": "Base (p0lock)",
    "v14_p0lock": "v14 (p0lock)",
    "v14_b512g": "v14 (b512g 2단계 post-think)",
}


def load_jsonl(path: Path) -> list[dict]:
    """UTF-8 JSONL 파일을 읽어 리스트로 반환한다."""
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _err_counts(score_obj: dict) -> dict[str, int]:
    c: Counter[str] = Counter()
    for q in score_obj["questions"]:
        for e in q.get("auto", {}).get("errors", []):
            c[e] += 1
    return dict(c)


def _gen_stats(arm: str) -> dict:
    """예측 파일에서 평균 토큰·지연·잘림 건수를 집계한다."""
    rows = load_jsonl(PRED_DIR / f"predictions_{ARMS[arm]}.jsonl")
    n = len(rows)
    return {
        "rows": n,
        "avg_tokens": round(sum(r.get("generated_tokens", 0) for r in rows) / n, 1),
        "avg_latency_s": round(sum(r.get("latency_s", 0) for r in rows) / n, 1),
        "truncated": sum(1 for r in rows if r.get("finish_reason") == "length"),
        "think_tag_leak": sum(1 for r in rows if r.get("think_tag_leak")),
    }


def _score(arm: str) -> tuple[dict, dict]:
    """샤드 결과를 병합해 공식 score를 계산한다. 반환: (score, packet)."""
    name = ARMS[arm]
    pack = json.loads((PRED_DIR / f"packet_{name}.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    for p in sorted((JUDGE_DIR / "results").glob(f"{name}__p*.jsonl")):
        rows += load_jsonl(p)
    if len(rows) != 200 or len({r["question_id"] for r in rows}) != 200:
        raise SystemExit(f"{arm}: 채점 행 {len(rows)}건 (200건 필요)")
    reviews = {
        "judge": {"model": "claude-opus-5-5", "revision": "medium", "judge_mode": "pure_llm"},
        "protocol": pack["protocol"],
        "rows": rows,
    }
    sc = rep.score(pack, reviews, None)
    (JUDGE_DIR / f"score_{arm}.json").write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")
    return sc, pack


def _compare(a: dict, b: dict) -> dict:
    """같은 컨텍스트이므로 sft 범위를 우선 쓰고 실패하면 pipeline 범위로 비교한다."""
    for scope in ("sft", "pipeline"):
        try:
            c = rep.compare(a, b, scope=scope)
            c["_scope_used"] = scope
            return c
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise SystemExit(f"비교 실패: {last}")


def _row(sc: dict) -> dict:
    cs = sc["clean_subset"]
    rb = sc["rag_breakdown"]
    return {
        "total": cs["total"],
        "full": cs["fully_met"],
        "partial": cs["partly_met"],
        "fail": cs["insufficient"],
        "exec_fail": cs["execution_failures"],
        "pending": cs["pending"],
        "full_rate": round(cs["full_rate"] * 100, 1),
        "reader_given_sufficient_full_rate": round(rb["reader_given_sufficient"]["full_rate"] * 100, 1),
        "abstention_grounded": rb["abstention_given_insufficient"]["grounded_count"],
        "abstention_total": rb["abstention_given_insufficient"]["total"],
        "hallucination_rate": round(rb["abstention_given_insufficient"]["hallucination_rate"] * 100, 1)
        if rb["abstention_given_insufficient"]["total"]
        else None,
        "retrieval_in_contexts_rate": round(rb["retrieval"]["in_contexts_rate"] * 100, 1),
        "retrieval_sufficient_rate": round(rb["retrieval"]["sufficient_coverage_rate"] * 100, 1),
    }


def main() -> None:
    """3개 조합 채점 집계 → 3쌍 비교 → 요약 JSON·마크다운 보고서 저장."""
    ART_DIR.mkdir(exist_ok=True)
    scores, rows, gens, errs = {}, {}, {}, {}
    manifest = json.loads((DATA_DIR / "inputs_test200/manifest.json").read_text(encoding="utf-8"))
    for arm in ARMS:
        scores[arm], _ = _score(arm)
        rows[arm] = _row(scores[arm])
        gens[arm] = _gen_stats(arm)
        errs[arm] = _err_counts(scores[arm])
    comps = {
        "base_vs_v14_p0lock": _compare(scores["base_p0lock"], scores["v14_p0lock"]),
        "base_vs_v14_b512g": _compare(scores["base_p0lock"], scores["v14_b512g"]),
        "p0lock_vs_b512g": _compare(scores["v14_p0lock"], scores["v14_b512g"]),
    }
    pair_counts = {
        k: {
            "scope": v["_scope_used"],
            **{g: len(v["pairs"].get(g, [])) for g in ("both", "base_only", "candidate_only", "neither", "pending")},
        }
        for k, v in comps.items()
    }
    summary = {
        "judge": {"model": "claude-opus-5-5", "revision": "medium", "judge_mode": "pure_llm"},
        "input_manifest": {
            k: manifest.get(k) for k in ("question_ids_sha256", "clarification_triggered", "count") if k in manifest
        },
        "arms": {a: {"label": LABELS[a], **rows[a], **gens[a], "errors": errs[a]} for a in ARMS},
        "pairs": pair_counts,
    }
    (ART_DIR / "test200_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(_report(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"보고서 -> {REPORT_PATH}")


def _report(s: dict) -> str:
    a = s["arms"]
    order = list(ARMS)
    lines = [
        "# Test 200 결과 — M1_hybrid_wide_top3 × 3개 조합",
        "",
        "## 1. 집계 (test-200, 200문항, 동일 입력)",
        "",
        "| 조합 | 완전 충족 | 부분 충족 | 불충분 | 완전 충족률 | 평균 토큰 | 평균 지연(s) | 답변 잘림 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in order:
        r = a[k]
        lines.append(
            f"| {r['label']} | {r['full']} | {r['partial']} | {r['fail']} | **{r['full_rate']}%** "
            f"| {r['avg_tokens']} | {r['avg_latency_s']} | {r['truncated']} |"
        )
    lines += [
        "",
        "(채점 보류 건수: " + ", ".join(f"{a[k]['label']} {a[k]['pending']}건" for k in order) + ")",
        "",
        "### 검색·독해 분해",
        "",
        "| 조합 | 정답 문서 컨텍스트 포함률 | 근거 충분 구간 완전 충족률 | 근거 부족 시 근거 있는 거절 | 근거 부족 시 환각률 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in order:
        r = a[k]
        hall = f"{r['hallucination_rate']}%" if r["hallucination_rate"] is not None else "-"
        lines.append(
            f"| {r['label']} | {r['retrieval_in_contexts_rate']}% | {r['reader_given_sufficient_full_rate']}% "
            f"| {r['abstention_grounded']}/{r['abstention_total']} | {hall} |"
        )
    lines += [
        "",
        "## 2. 1:1 비교 (같은 문항 기준 승패)",
        "",
        "| 비교 | 둘 다 완전 | 앞쪽만 | 뒤쪽만 | 둘 다 아님 | 보류 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "base_vs_v14_p0lock": "Base(p0lock) → v14(p0lock)",
        "base_vs_v14_b512g": "Base(p0lock) → v14(b512g)",
        "p0lock_vs_b512g": "v14(p0lock) → v14(b512g)",
    }
    for k, v in s["pairs"].items():
        lines.append(
            f"| {names[k]} | {v['both']} | {v['base_only']} | {v['candidate_only']} | {v['neither']} | {v['pending']} |"
        )
    lines += [
        "",
        "## 3. 조건 및 공시",
        "",
        "- 입력: test-200 전체 200문항 × `M1_hybrid_wide_top3` (BM25+bge-m3 RRF → bge-reranker 상위 3문서, 표 보존 발췌 10,800자). 3개 조합 모두 동일 입력.",
        "- 추론: Colab L4, Qwen3-14B 4bit. Base는 어댑터 비활성 `p0lock`(thinking 끄기, 최대 1024토큰, greedy), v14는 `aicampusLLM/team03` rev `622d4cd8…`. `b512g`는 Base `<think>` 최대 512토큰 후 어댑터 답변 최대 768토큰.",
        "- 채점: claude-opus-5-5 medium, `pure_llm` 6-앵커, 공식 `evaluate.py prepare --mode rag` 패킷, 샤드 50건 × 12 모두 `grade_pure_llm` 검증 통과.",
        "- **Test 추가 개봉**: 팀원 PR #36 이후 이 test-200을 추가로 사용했습니다(프롬프트·RAG 최종 비교 용도). sft-test-200은 봉인 상태 그대로입니다.",
        "- **M1 상한 성격**: M1의 되묻기 2턴째가 정답 회사를 hard filter로 사용합니다(되묻기 발동 "
        f"{s['input_manifest'].get('clarification_triggered', '?')}건). 따라서 점수는 사용자가 정확히 답했을 때의 상한값입니다.",
        "- 완전 충족률의 분모는 채점 보류(`grade: null`, 정답 키와 지문이 충돌한 문항)를 뺀 건수입니다(보류는 위 표의 건수).",
        "- 채점 메모: 검증기가 `계산 오류` 태그를 받지 않아 단순 계산 실수도 `단위·환산 오류`로 기록된 건이 있어, 오류 태그별 집계는 계산/단위를 구분하지 못합니다. 지문에 근거가 없어 '근거 없음'이라 답한 경우는 필수 사실 미충족으로 불충분 처리했습니다.",
        "- 비교 범위: Base→v14(p0lock)는 `sft` 범위, 나머지 두 쌍은 `pipeline` 범위로 `rep.compare`를 실행했습니다.",
        "- 팀원의 top2/b6000 결과(Base 86, p0lock 88, b512g 95)와는 컨텍스트 구성이 달라 직접 비교할 수 없습니다.",
        f"- 입력 문항 ID 해시: `{s['input_manifest'].get('question_ids_sha256', '?')}`",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
