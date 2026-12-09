"""사람 판정용 블라인드 시트: 11문항 x 두 답(A/B 무작위). 조건 매핑은 별도 키 파일."""
import os
from pathlib import Path
# 작업 폴더(kant_project_4) 루트: KANT_WS 환경 변수가 없으면 이 파일 위치에서 계산한다.
WS = Path(os.environ.get("KANT_WS") or Path(__file__).resolve().parents[5])
import json
import random
from pathlib import Path

D = Path(str(WS / "student-fastapi/step5_eval/dev100_budget_scoring"))
OUT = D / "human_review"
QIDS = [411, 5623, 7814, 8798, 10391, 11875, 12228, 13037, 14362, 4218, 4221]

cases = {}
for arm in ("b3400", "b6000"):
    for c in json.load(open(D / f"{arm}_packet.json", encoding="utf-8"))["cases"]:
        cases.setdefault(int(c["question_id"]), {})[arm] = c
assert all(set(cases[q]) == {"b3400", "b6000"} for q in QIDS)

rng = random.Random(1209)
order = QIDS[:]
rng.shuffle(order)
key, lines = {}, [
    "# Dev 100 예산 실험 — 사람 판정 시트 (블라인드)",
    "",
    "- 각 문항의 답 A·B는 두 조건 중 하나이며 순서는 무작위다. **`human_key.json`은 판정을 모두 적은 뒤에 연다.**",
    "- 판정 기준: `pure_judge.md`와 같다. 필수 사실(`facts`)을 모두 맞히면 `완전`, 일부만 맞히면 `부분`, 핵심이 틀리거나 없으면 `미흡`, 정답 근거로 판단할 수 없으면 `보류`.",
    "- 지문 전체는 `b3400|b6000_packet.json`의 `task.contexts`에 있다. 아래에는 정답 근거(`gold_evidence`)만 싣는다.",
    "",
]
for n, q in enumerate(order, 1):
    t = cases[q]["b3400"]["task"]
    assert t["question"] == cases[q]["b6000"]["task"]["question"]
    arms = ["b3400", "b6000"]
    rng.shuffle(arms)
    hid = f"H{n:02d}"
    key[hid] = {"question_id": q, "A": arms[0], "B": arms[1]}
    lines += [f"## {hid}", "", f"**질문**: {t['question']}", "", "**필수 사실**:"]
    lines += [f"- `{f['id']}` ({f['kind']}): {f['expect']}" for f in t["key"]["facts"]]
    if t["key"].get("notes"):
        lines += [f"- 메모: {t['key']['notes']}"]
    lines += ["", "**정답 근거**:", "", "```text", json.dumps(t.get("gold_evidence"), ensure_ascii=False, indent=1)[:2500], "```", ""]
    for lab, arm in zip("AB", arms):
        ans = cases[q][arm]["task"]["answer"] or ""
        lines += [f"**답 {lab}**:", "", "```text", ans.strip(), "```", ""]
    lines += ["| 답 | 판정 (완전/부분/미흡/보류) | 근거 한 줄 |", "| --- | --- | --- |", "| A |  |  |", "| B |  |  |", ""]

OUT.mkdir(exist_ok=True)
(OUT / "human_sheet.md").write_text("\n".join(lines), encoding="utf-8")
(OUT / "human_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(key), "items ->", OUT)
