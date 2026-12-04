# 차기 SFT 대량 학습 파이프라인 (`v4_scaled`)

- **실행 ID / 날짜**: `u_10o0o_sft_v4_scaled` · `2026-12-04` (데이터·선호쌍 구축 완료 / L4 학습 대기)
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`) · 이전 이력 [`sft_v2`](../../archive/sft_v2/report.md) · [`sft_v3`](../../archive/sft_v3/report.md)
- **설정 · 코드 커밋**: [`configs/v4_scaled.json`](configs/v4_scaled.json) · [`configs/dev_ids.json`](configs/dev_ids.json) · [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) · [`curate_dataset.py`](curate_dataset.py) · [`build_dataset.py`](build_dataset.py) · [`train_eval.py`](train_eval.py)
- **실행 산출물**: `data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/` (`normal_teachers.jsonl`, `error_teachers.jsonl`, `preference_pairs.jsonl`, `dataset/`)

## 1. 핵심 결과 요약

| 구분 | 세트 / 문항 수 | 구성 내역 | 비고 |
| --- | --- | --- | --- |
| **학습셋 (`train.jsonl`)** | **700** (`396` 그룹, 그룹당 `<= 2`) | 정상 대조 **350** + 약점 교정 **350** | `v2/v3` 검수 `125` + `P0` 통과 `50` + 실제 `P0` 오답 교정 `31` + 한계 고지 `30` + 수치·다중사실 정제 `464` |
| **고정 검증 (`dev.jsonl`)** | **120** (`114` 그룹) | `diagnostic31`(31) + `probe_dev`(23) + `general_dev`(66) | `P0` 기준 응답 보존 · 공용 `--judge-mode pure_llm`으로 일괄 비교 |
| **선호쌍 (`preference_pairs.jsonl`)** | **8쌍** (`train` 문서 전용) | `단위·환산`, `계산·방향`, `대상·계정`, `사건·기간`, `요구 항목`, `대상 행`, `지문 밖 주장`, `근거 한계` | 모두 실제 `P0` 오답(`rejected`) vs 원문 기반 정답(`chosen`), `validate_preference_pair` 통과 |

## 2. 공통 기록 3요소 (SFT / 개선 실험 필수)

1. **공략한 오류 유형**: 팀 4대 약점 및 `policy.json` 오류 태그 전체를 표적으로 삼았다.
   - `error_teachers` 350건 중 `단위·증감 계산` 68+, `요구 항목 누락` 176+, `근거 한계 처리 오류` 30건, `행·기간·대상` / `표·명단 집계` / `회계·규정 범위` 포함
   - `preference_pairs.jsonl` 8건(`p01`~`p08`)으로 `9836`(%p 누락), `14347`(증감률·단위 오산), `5443`(계정 혼동), `1649`(연도·위원회 혼동), `1361`(세부 절차 누락), `13933`(임원 행 누락), `14327`(지문 밖 추측), `13577`(가동률 기반 설비투자 한계 미고지) 대조 확보
2. **데이터 구성과 누수 검증**: [`src/corpus.py`](../../../../src/corpus.py) `load_train_dev_corpus()`로 `test`(1,299) 및 `calibration`(57) 보호 그룹을 완전 차단하고 `assert_no_leakage(train_ids, dev_ids)`를 통과(`leakage_checked=true`)했다. `train.jsonl` 프롬프트+정답 최대 글자 수는 `7,895`자다.
3. **실제 변화 사례 (원문 대조)**:
   - L4 학습 완료 후 `scripts/evaluate.py judge --judge-mode pure_llm` 채점 결과를 기준으로 개선·악화 사례 기록 예정

## 3. 재현 방법

```bash
# 1) 교정·정상 모범답안 풀 및 선호쌍 구축
python3 experimentals/u_10o0o/sft/pipeline/curate_dataset.py

# 2) 누수 검증된 v4_scaled 학습/검증 JSONL 조립
python3 experimentals/u_10o0o/sft/pipeline/build_dataset.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v4_scaled.json \
  --normal data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/normal_teachers.jsonl \
  --corrected data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/error_teachers.jsonl \
  --dev-ids experimentals/u_10o0o/sft/pipeline/configs/dev_ids.json \
  --out data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/dataset

# 3) Colab L4에서 QLoRA 학습 및 greedy Dev 평가
python3 experimentals/u_10o0o/sft/pipeline/train_eval.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v4_scaled.json \
  --dataset data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/dataset \
  --out data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/run
```
