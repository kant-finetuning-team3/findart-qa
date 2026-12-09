"""사람 판정 시트를 읽어 Judge 판정을 대체한 뒤 사전 고정 확정 조건(순증가 +3 이상, 회귀 2건 이하)을 판정한다.

사용: python -X utf8 tally_human.py [시트 경로]   (기본: 로컬 student-fastapi/step5_eval/dev100_budget_scoring/human_review/human_sheet.md)
"""
import json
import re
import sys
from pathlib import Path

import os

# 작업 폴더(kant_project_4) 루트: KANT_WS 환경 변수가 없으면 이 파일 위치에서 계산한다.
WS = Path(os.environ.get("KANT_WS") or Path(__file__).resolve().parents[5])
# 판정 시트·키·Judge 판정은 Git 제외 산출물이라 로컬 원본 위치에서 읽는다.
SCORING = WS / "student-fastapi/step5_eval/dev100_budget_scoring"
HERE = SCORING / "human_review"
GRADE = {"완전": "완전 충족", "부분": "부분 충족", "미흡": "미흡", "보류": None}
FULL = "완전 충족"


def parse_sheet(text: str) -> dict[str, dict[str, str]]:
    """`## Hxx` 아래 `| A | 판정 | ... |` 행을 읽는다. 빈 칸은 빠진다."""
    out: dict[str, dict[str, str]] = {}
    hid = None
    for line in text.splitlines():
        if m := re.match(r"^## (H\d\d)\s*$", line):
            hid = m.group(1)
        elif hid and (m := re.match(r"^\|\s*([AB])\s*\|\s*([^|]*?)\s*\|", line)):
            if m.group(2):
                out.setdefault(hid, {})[m.group(1)] = m.group(2)
    return out


def main() -> int:
    sheet = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "human_sheet.md"
    key = json.loads((HERE / "human_key.json").read_text(encoding="utf-8"))
    marks = parse_sheet(sheet.read_text(encoding="utf-8"))

    missing = [f"{h}-{ab}" for h in key for ab in "AB" if ab not in marks.get(h, {})]
    bad = [f"{h}-{ab}={v}" for h, d in marks.items() for ab, v in d.items() if v not in GRADE]
    if missing or bad:
        # 판정 전에는 조건 매핑을 노출하지 않도록 개수와 칸 이름만 알린다.
        print(f"[미완료] 빈 칸 {len(missing)}/22: {', '.join(missing)}")
        if bad:
            print(f"[형식 오류] 완전/부분/미흡/보류 중 하나로 적어 주세요: {', '.join(bad)}")
        return 1

    judge = {
        arm: {
            int(r["question_id"]): (r["result"] or {}).get("grade")
            for r in json.loads((SCORING / f"{arm}_pure_reviews.json").read_text(encoding="utf-8"))["rows"]
        }
        for arm in ("b3400", "b6000")
    }
    human = {arm: dict(judge[arm]) for arm in judge}
    agree = 0
    for h, m in key.items():
        for ab in "AB":
            g = GRADE[marks[h][ab]]
            agree += g == judge[m[ab]][m["question_id"]]
            human[m[ab]][m["question_id"]] = g
    assert set(human["b3400"]) == set(human["b6000"]) and len(human["b3400"]) == 100

    def summary(grades: dict) -> tuple[int, int, int]:
        f = {q: g == FULL for q, g in grades["b3400"].items()}, {q: g == FULL for q, g in grades["b6000"].items()}
        return sum(f[0].values()), sum(f[1].values()), sum(f[0][q] and not f[1][q] for q in f[0])

    j0, j1, jr = summary(judge)
    h0, h1, hr = summary(human)
    ok = (h1 - h0) >= 3 and hr <= 2
    qids = sorted(m["question_id"] for m in key.values())
    print(f"Judge 판정       : 완전 충족 b3400 {j0} -> b6000 {j1} (순증가 {j1 - j0:+d}), 회귀 {jr}")
    print(f"사람 판정 대체 후: 완전 충족 b3400 {h0} -> b6000 {h1} (순증가 {h1 - h0:+d}), 회귀 {hr}")
    print(f"사람-Judge 등급 일치: {agree}/22 (대상 {qids})")
    for q in qids:
        print(f"  {q}: b3400 {judge['b3400'][q]} -> {human['b3400'][q]} | b6000 {judge['b6000'][q]} -> {human['b6000'][q]}")
    print(f"확정 조건(순증가 +3 이상, 회귀 2건 이하): {'통과 -> b6000 확정' if ok else '미달 -> b3400 유지'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
