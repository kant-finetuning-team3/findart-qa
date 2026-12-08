# ① 요구·행 누락 SFT (Riddlerio)

- **실행 ID / 날짜**: `riddlerio_sft_omission_v1` · `2026-12-04`
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`, `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e2`)
- **설정 · 코드 커밋**: [`configs/omission.yaml`](../configs/omission.yaml) (공통 [`base.yaml`](../configs/base.yaml)) · `65bf8b7` + 노트북 [1] 셀 zip 업로드 수정(커밋 전)
- **실행 산출물**: `data/experiments/Riddlerio/riddlerio_sft_omission_v1/` (Colab L4, 노트북 [`notebooks/omission.ipynb`](../notebooks/omission.ipynb))

## 1. 핵심 결과 요약

> 실행 후 채움. 라벨이 `numeric`이라 노트북 [8]의 수치 대조 비교가 1차 결과이고, 등급(완전·부분·미흡·보류)은 P0·SFT Dev 답을 같은 Judge로 채점해 채운다.

| 구분 | 세트 / 문항 수 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 비고 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 기준선 (`P0`) | Dev 58 | - | - | - | - | - |
| 후보 (`riddlerio_sft_omission_v1`) | Dev 58 | - | - | - | - | - |

| 수치 대조 (노트북 [8]) | 값 |
| --- | --- |
| 교정 (대상 오류 → 정상) | - |
| 회귀 (정상 → 비정상) | - |

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: `요구 항목 누락`, `대상 행 누락` (`policy.json` 태그 / SFT 4대 약점 중 누락)
2. **데이터 구성과 누수 검증**
   - 분리: `src.corpus`로 Test 1,299·보정 세트의 공시 묶음을 뺀 뒤 묶음 단위 train 7 : dev 3 (seed 42)
   - 오답 탐색: train 중 필수 사실 2개 이상·수치 사실 2개 이상 문항 **141개**에서 P0 오답 탐색 (과거 기록 `요청 항목 누락` 중 같은 조건을 통과한 것 포함). 1차 실행은 조건 밖 이력 10개가 섞여 151개였음
   - Dev 비교: 같은 조건의 dev **58개**
   - 학습 데이터: 대상 오류 **21**(Judge 검증 전) + 정상 리플레이 **14**(대상:정상 60:40 비율 유지, 정답 = P0 자신의 답), 선호쌍 3쌍(rejected = P0 오답, chosen = 교정 정답)
   - 정답 정제: 라벨 `numeric` — 채점표 필수 수치가 답에 빠졌는지 코드로 대조("4조 3,766억"처럼 쪼갠 금액도 합쳐서 읽음). 교정 정답은 P0와 같은 Judge로 채점해 완전 충족만 사용
   - 1차 실행(재실행 전) 기록: 대상 26 중 5개(10106·10107·10108·10154·14036)는 쪼갠 한글 금액을 못 읽어 맞은 답이 오류로 분류됨. 학습 설정도 66행 → 21개 묶음, accumulation 8 → 2로 바뀌어 학습됨. Dev 58 결과: 대상 오류 6 → 5, 교정 0, 회귀 1(1938)
   - 확인: 노트북 [1] 출력 `Shared texts after exclusion: 0` (학습·개발과 Test의 지문 겹침 0)
3. **실제 변화 사례 (원문 대조)**: 실행 후 채움
   - 개선 사례 (`question_id=...`):
   - 악화·미개선 사례 (`question_id=...`):

## 3. 재현 방법

- Colab L4에서 [`notebooks/omission.ipynb`](../notebooks/omission.ipynb)를 [1]부터 실행. 코드는 PC에서 `python experimentals/Riddlerio/sft/make_colab_zip.py`로 만든 zip을 `/content`에 올림
- 환경: torch 2.14.1+cu130, unsloth 2026.11.13, transformers 5.17.0, bitsandbytes 0.50.2 (`v1.json`과 같음)
- 학습: QLoRA r=16, alpha=16, dropout 0, 7개 proj, lr 2e-4, 2 epoch, batch 1 × accum 8, 최대 길이 8,192, adamw_8bit, seed 42
- Judge 채점(등급 표): `python experimentals/Riddlerio/sft/judge_packets.py export <받은 결과 zip>` → 평가 모델 채점 → `collect`
- 한계·후속: 실행 후 채움
