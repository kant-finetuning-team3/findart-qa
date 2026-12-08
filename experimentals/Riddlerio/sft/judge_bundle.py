"""채점(Judge) 작업 폴더 만들기: <바탕화면>/SFT_exp_judge/<실험>/ 에 평가 모델에 넘길 것을 모은다.

사용(저장소 루트, PC):
  python experimentals/Riddlerio/sft/judge_bundle.py <실험> <예측 파일 ...>
  예) ... judge_bundle.py calc_direction Downloads/x/p0.mine.predictions.jsonl Downloads/x/p0.dev.predictions.jsonl
- 예측 파일을 실험 폴더로 복사하고 judge_packets.py export로 채점 묶음을 만든 뒤, judge.md(시스템 지시)와 안내(README.md)를 넣는다.
- 평가 결과는 results/<이름>/ 에 *.jsonl로 저장하면 collect로 score.json을 만든다.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = Path.home() / "OneDrive" / "Desktop" / "SFT_exp_judge"
if not ROOT.parent.exists():
    ROOT = Path.home() / "Desktop" / "SFT_exp_judge"

README = """# {exp} 채점

## 평가 모델에 넘기는 것 (팀 PR #18 pure_llm 기준)
- 시스템 지시: 이 폴더의 `system_prompt.md` 전체 (`pure_judge.md` + 보정 앵커 6개를 팀 코드로 합친 것)
- 사용자 입력: `judge/<이름>/judge_input/batch_*.jsonl` 의 **한 줄 = 한 문항**. 줄의 `input`을 그대로 넘긴다.

| 이름 | 무엇 | 묶음 |
| --- | --- | --- |
{rows}

## 결과 저장 형식
문항마다 아래 한 줄을 `results/<이름>/` 안의 `*.jsonl` 파일에 저장한다(파일 이름·개수 자유).
```
{{"request_id": "<입력 줄의 request_id 그대로>", "result": <system_prompt.md 출력 형식의 JSON 한 개>}}
```
- `result` 예: `{{"grade":"완전 충족","fact_verdicts":{{"f1":"pass"}},"coverage":"sufficient","grounding":"grounded","errors":[],"reason":"..."}}`
- P0·교정 정답·SFT 답은 모두 **같은 평가 모델·같은 설정**으로 채점한다(#16 기준).

## 다음 (Claude가 처리)
`results/<이름>/`이 차면 `judge_packets.py collect`로 `judge/<이름>/score.json`을 만들어 Colab 같은 경로에 올린다.
"""


def main():
    exp, preds = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    out = ROOT / exp
    out.mkdir(parents=True, exist_ok=True)
    for p in preds:
        shutil.copyfile(p, out / p.name)
    subprocess.run([sys.executable, str(REPO / "experimentals/Riddlerio/sft/judge_packets.py"), "export", str(out)], check=True)
    sys.path.insert(0, str(REPO))
    from src.evaluation.calibration import render_calibrated_prompt
    from src.evaluation.constants import load_calibration_anchors, load_pure_judge_prompt
    # scripts/evaluate.py가 pure_llm 모드에서 만드는 시스템 지시와 같은 글(팀 PR #18)
    (out / "system_prompt.md").write_text(
        render_calibrated_prompt(load_pure_judge_prompt(), load_calibration_anchors()), encoding="utf-8")
    (out / "judge.md").unlink(missing_ok=True)  # 예전(hybrid) 지시는 헷갈리지 않게 지움
    rows = []
    for d in sorted((out / "judge").iterdir()):
        n = len(list((d / "judge_input").glob("batch_*.jsonl")))
        q = sum(1 for f in (d / "judge_input").glob("batch_*.jsonl") for _ in open(f, encoding="utf-8"))
        what = {"p0.mine": "P0 답 · 학습 후보(오류 찾기)", "p0.dev": "P0 답 · Dev 기준선",
                "label.mine": "교정 정답 검증", "sft.dev": "SFT 답 · Dev"}.get(d.name, d.name)
        rows.append(f"| `{d.name}` | {what} | {q}문항 · {n}개 |")
        (out / "results" / d.name).mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(README.format(exp=exp, rows="\n".join(rows)), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
