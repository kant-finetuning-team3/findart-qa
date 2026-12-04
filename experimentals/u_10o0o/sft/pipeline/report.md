# 차기 SFT 대량 학습 파이프라인 (`v4_scaled`)

- **실행 ID / 날짜**: `u_10o0o_sft_v4_scaled` · `2026-12-04` (준비 완료 / 학습 전)
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`) · 이전 이력 [`sft_v2`](../../archive/sft_v2/report.md) · [`sft_v3`](../../archive/sft_v3/report.md)
- **설정 · 코드 커밋**: [`configs/v4_scaled.json`](configs/v4_scaled.json) · [`build_dataset.py`](build_dataset.py) · [`train_eval.py`](train_eval.py)
- **실행 산출물**: `data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/`

## 1. 핵심 결과 요약

| 구분 | 세트 / 문항 수 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 비고 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 기준선 (`P0`) | 개인 Dev | - | - | - | - | Calibration 완료 후 일괄 채점 |
| 후보 (`v4_scaled`) | 개인 Dev | - | - | - | - | 실행 대기 |

## 2. 공통 기록 3요소 (SFT / 개선 실험 필수)

1. **공략한 오류 유형**: 팀 4대 약점(`요구·행 누락`, `계산·방향 오류`, `대상·계정·기간`, `단위·환산 오류`) 오류 교정 350건 + 정상 대조군 350건 균형 학습
2. **데이터 구성과 누수 검증**: [`src/corpus.py`](../../../../src/corpus.py) `load_train_dev_corpus`로 `test` 및 `calibration` 공시 그룹과 전이적 겹침 `0`건 보장, 공시 그룹당 최대 `2`건 캡(`max_per_group=2`)
3. **실제 변화 사례 (원문 대조)**:
   - 학습 완료 후 개선·악화 대표 사례 기록 예정

## 3. 재현 방법

```bash
# 1) 데이터셋 빌드 및 누수 검사
python3 experimentals/u_10o0o/sft/pipeline/build_dataset.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v4_scaled.json \
  --out data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/dataset

# 2) L4 QLoRA 학습 및 greedy Dev 평가 (Colab L4)
python3 experimentals/u_10o0o/sft/pipeline/train_eval.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v4_scaled.json \
  --dataset data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/dataset \
  --out data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/run
```
