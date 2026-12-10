# Calibration 기반 순수 LLM Judge 검증 실험

- **실행 ID / 날짜**: `judge_calibration_v1` · `2026-12-04`
- **상태**: **공용 계층 승격 완료** ([`configs/evaluation/v1/pure_judge.md`](../../../../configs/evaluation/v1/pure_judge.md), [`src/evaluation/calibration.py`](../../../../src/evaluation/calibration.py), [`scripts/evaluate.py`](../../../../scripts/evaluate.py))
- **비교 기준선**: 팀 공식 `hybrid` 채점기 (`configs/evaluation/v1/judge.md` + `src/evaluation/numeric.py`)
- **설정 · 코드 커밋**: [`configs/calibration_v1.json`](configs/calibration_v1.json) · 공용 승격 반영 ([`calibration-policy.json`](../../../../configs/evaluation/v1/calibration-policy.json))
- **실행 산출물**: `data/experiments/u_10o0o/judge_calibration_v1/` (승격 6-앵커는 [`calibration-anchors.json`](../../../../configs/evaluation/v1/calibration-anchors.json)에 고정)

## 1. 핵심 결과 요약

| 구분 | 세트 / 문항 수 | Exact Accuracy | Cohen's κ | Weighted κ | Critical False Pass | 게이트 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `pure_llm` vs `eval_panel` (초안 대조) | Hold-out 24 | 100.0% (24/24) | 1.000 | 1.000 | 0 | **통과** *(동일 세션 초안 참고용)* |
| `pure_llm` vs 12/02 독립 판정 (`working_grades` + `smoke`) | Hold-out 24 | **95.8% (23/24)** | **0.920** | **0.867** | **0** | **통과** |

> [!NOTE]
> 격리 블라인드 서브에이전트 호출이 쿼터 제한(`429 RESOURCE_EXHAUSTED`)으로 중단되어 직접 판정으로 완료했으며, 동일 세션 초안 대조(`100%`)의 순환 편향을 배제하기 위해 **12/02 독립 작성 판정(`fin_prompt50_v1/working_grades.json` + `smoke.score.json`)**과 교차 검증해 게이트 통과(`κ=0.920`, `Weighted κ=0.867`, `False Pass=0`)를 확인했다.

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: 정규식 과감시(`number_verdict`, 문자 완전 일치 인용) 제거 후에도 `단위·환산 오류`, `근거 한계 처리 오류`, `지문 밖 주장`, `계산·방향 오류`가 기준 판정과 일치하는지 검증
2. **데이터 구성과 누수 검증**: 팀 보정 풀(`configs/evaluation/v1/sets/calibration.json`, `57`문항, Test 미노출)에서 수치·단위·한계 전수 + 일반 문항 층화 추출 `30`문항 선정 (`cal-ids.json`). 앵커 예시(`anchors.json`, 등급별 2건씩 총 6건)는 Hold-out 검증 패널(`eval_panel.json`, 24건)에서 완전 제외(겹침 `0`건).
3. **실제 변화 사례 (원문 대조)**:
   - **유일한 불일치 (`question_id=4074`)**: 12/02 독립 판정은 근삿값으로 보아 `완전 충족` 처리했으나, `pure_llm`은 실제 나눗셈(`2,585,167,792 / 3,369,451,313 × 100 = 76.7237%`) 대비 답변(`76.74%`)의 산술 오차를 검출해 `미흡`으로 판정(공식 채점표 `76.72%`, `round_places=[0..6]` 기준과 일치).
   - **오류 검출 유지 (`2770`, `6322`, `7198`, `13714`)**: 인접 열 오독, 문장 내 증가/감소 모순, 지문 밖 1% 의무 단정, 타 발전사 귀속 오류 모두 `False Pass=0`으로 정확히 `미흡` 분류.

## 3. 재현 방법

```bash
# 1) 30문항 층화 추출 + P0 Oracle 추론 입력 생성
python3 experimentals/u_10o0o/judge_calibration/select_subset.py

# 2) Colab L4에서 P0 + greedy 30문항 추론 (notebooks/infer_calibration_p0.ipynb 또는 infer_p0.py)
python3 experimentals/u_10o0o/judge_calibration/infer_p0.py

# 3) 공식 패킷 & 사람 채점 시트 생성
python3 scripts/evaluate.py prepare --mode oracle \
  --key data/experiments/u_10o0o/judge_calibration_v1/cal-key.json \
  --predictions data/experiments/u_10o0o/judge_calibration_v1/predictions.jsonl \
  --out data/experiments/u_10o0o/judge_calibration_v1/cal.packet.json

python3 scripts/evaluate.py human-sheet \
  --packet data/experiments/u_10o0o/judge_calibration_v1/cal.packet.json \
  --out data/experiments/u_10o0o/judge_calibration_v1/human_panel.json

# 3) 공용 CLI(`scripts/evaluate.py`)로 앵커/Hold-out 분리 -> pure_llm 채점 -> 게이트 검증
python3 scripts/evaluate.py split-anchors \
  --panel data/experiments/u_10o0o/judge_calibration_v1/human_panel.json \
  --anchors-out data/experiments/u_10o0o/judge_calibration_v1/anchors.json \
  --eval-out data/experiments/u_10o0o/judge_calibration_v1/eval_panel.json

python3 scripts/evaluate.py judge \
  --packet data/experiments/u_10o0o/judge_calibration_v1/cal.packet.json \
  --judge-mode pure_llm \
  --anchors data/experiments/u_10o0o/judge_calibration_v1/anchors.json \
  --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" \
  --out data/experiments/u_10o0o/judge_calibration_v1/pure.judge.json

python3 scripts/evaluate.py score \
  --packet data/experiments/u_10o0o/judge_calibration_v1/cal.packet.json \
  --reviews data/experiments/u_10o0o/judge_calibration_v1/pure.judge.json \
  --out data/experiments/u_10o0o/judge_calibration_v1/pure.score.json

python3 scripts/evaluate.py calibrate \
  --panel data/experiments/u_10o0o/judge_calibration_v1/eval_panel.json \
  --score data/experiments/u_10o0o/judge_calibration_v1/pure.score.json \
  --strict-gate \
  --out data/experiments/u_10o0o/judge_calibration_v1/cal_report.json
```
