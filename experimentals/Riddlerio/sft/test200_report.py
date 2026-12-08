"""Test 200 세 후보(p0·ep1·minedit_think) 채점 과제 만들기 / 점수 보고. 평가 모델(Gemini)은 사람이 돌린다.

사용(저장소 루트, PC):
  python experimentals/Riddlerio/sft/test200_report.py export <09_test200 폴더>
  python experimentals/Riddlerio/sft/test200_report.py report <09_test200 폴더> [--model Gemini-4-Neon --revision medium]

- 폴더 구조: <폴더>/<후보>/test.predictions.jsonl. export는 <후보>/judge/judge_input/batch_*.jsonl 을 만든다(이미 있으면 건너뜀).
- 채점 결과는 <후보>/results/*.jsonl 에 넣는다. report는 후보마다 collect 후 PR #19 형식(완전·부분·미흡·보류, 길이별, 응답 시간, 잘림)으로 출력하고
  <폴더>/test200_report.md 로 저장한다. 길이 구간 = 입력 토큰(input_tokens) ≤2048 / ≤4096 / 초과.
"""
import argparse
import json
import subprocess
import sys
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TEAM_JUDGE = REPO / "experimentals/Riddlerio/rag-baseline-14b/team_judge.py"
RUNS = ("p0", "ep1", "minedit_think")
FULL, PART, POOR = "완전 충족", "부분 충족", "미흡"
BUCKETS = (("<=2k", 0, 2048), ("2k-4k", 2048, 4096), (">4k", 4096, 10**9))


def team(*args):
    subprocess.run([sys.executable, str(TEAM_JUDGE), *map(str, args), "--repo", str(REPO)], check=True)


def export(root):
    for name in RUNS:
        pred, out = root / name / "test.predictions.jsonl", root / name / "judge"
        if pred.exists() and not out.exists():
            team("export", "--mode", "oracle", "--split", "test", "--run", pred, "--out", out)
        print(name, "과제", sorted(p.name for p in (out / "judge_input").glob("*.jsonl")) if out.exists() else "예측 없음")


def sign_p(up, dn):
    n = up + dn
    return min(1, 2 * sum(comb(n, k) for k in range(min(up, dn) + 1)) / 2 ** n) if n else 1.0


def report(root, model, revision):
    grades, lines = {}, []
    for name in RUNS:
        d = root / name
        if not (d / "results").exists():
            print(name, "채점 결과 없음, 건너뜀"); continue
        if not (d / "judge/score.json").exists():   # 이미 모았으면 다시 모으지 않음(결과를 바꿨으면 score.json을 지우고 다시)
            team("collect", "--out", d / "judge", "--judged", d / "results", "--model", model, "--revision", revision, "--judge-mode", "pure_llm")
        qs = {q["question_id"]: q for q in json.loads((d / "judge/score.json").read_text(encoding="utf-8"))["questions"]}
        preds = {r["question_id"]: r for r in map(json.loads, (d / "test.predictions.jsonl").read_text(encoding="utf-8").splitlines())}
        assert len(qs) == len(preds) == 200 and set(qs) == set(preds), f"{name}: 200문항이 아님"
        g = {q: (qs[q].get("auto") or {}).get("grade") for q in qs}
        grades[name] = g
        n = lambda x: sum(v == x for v in g.values())
        by = []
        for label, lo, hi in BUCKETS:
            ids = [q for q in preds if lo < preds[q]["input_tokens"] <= hi]
            ok = sum(g[q] == FULL for q in ids)
            by.append(f"{label} {ok / max(len(ids), 1):.1%} ({ok}/{len(ids)})")
        sec = sorted(r["elapsed_sec"] for r in preds.values())
        cut = sum(r["finish_reason"] == "length" for r in preds.values())
        lines += [f"### {name}", f"총점: {n(FULL)} / 200 ({n(FULL) / 2:.1f}%)  [완전 {n(FULL)} · 부분 {n(PART)} · 미흡 {n(POOR)} · 보류 {n(None)}]",
                  "길이 별: " + " · ".join(by),
                  f"평균 응답 {sum(sec) / 200:.2f}초 (P95 {sec[189]:.2f}초) · 길이 잘림 {cut}/200건 ({cut / 2:.1f}%)"]
        if name != "p0" and "p0" in grades:
            up = sum(g[q] == FULL and grades["p0"][q] != FULL for q in g); dn = sum(grades["p0"][q] == FULL and g[q] != FULL for q in g)
            lines.append(f"P0 대비: 개선 {up} / 회귀 {dn} (부호 검정 p={sign_p(up, dn):.3f})")
        lines.append("")
    text = f"# Test 200 결과 (pure_llm 6-anchor, {model} {revision}, P0 · greedy · 8192/1024)\n\n" + "\n".join(lines)
    (root / "test200_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "report"]); ap.add_argument("path", type=Path)
    ap.add_argument("--model", default="Gemini-4-Neon"); ap.add_argument("--revision", default="medium")
    a = ap.parse_args()
    export(a.path) if a.cmd == "export" else report(a.path, a.model, a.revision)
