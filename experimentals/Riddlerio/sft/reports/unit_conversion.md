# ④ 단위·환산 오류 SFT (Riddlerio)

- **실행 ID / 날짜**: `riddlerio_sft_unit_conversion_v1` · `2026-12-04`
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`, `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e2`)
- **설정 · 코드 커밋**: [`configs/unit_conversion.yaml`](../configs/unit_conversion.yaml) (공통 [`base.yaml`](../configs/base.yaml)) · `65bf8b7` + 노트북 [1] 셀 zip 업로드 수정(커밋 전)
- **실행 산출물**: `data/experiments/Riddlerio/riddlerio_sft_unit_conversion_v1/` (Colab L4, 노트북 [`notebooks/unit_conversion.ipynb`](../notebooks/unit_conversion.ipynb))

## 1. 핵심 결과 요약

> 실행 후 채움. 라벨이 `judge`라 P0(mine·dev)와 SFT(dev) 답을 **같은 평가 모델**로 채점한 `score.json`이 있어야 [5]·[8]이 돈다.

| 구분 | 세트 / 문항 수 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 비고 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 기준선 (`P0`) | Dev - | - | - | - | - | - |
| 후보 (`riddlerio_sft_unit_conversion_v1`) | Dev - | - | - | - | - | - |

| 대상 오류 비교 (노트북 [8]) | 값 |
| --- | --- |
| 교정 (대상 오류 → 정상) | - |
| 회귀 (정상 → 비정상) | - |

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: `단위·환산 오류` (`policy.json` 태그, 채점기의 `wrong_unit`·`unit_missing` / SFT 4대 약점 중 단위)
2. **데이터 구성과 누수 검증**
   - 분리: `src.corpus`로 Test 1,299·보정 세트의 공시 묶음을 뺀 뒤 묶음 단위 train 7 : dev 3 (seed 42)
   - 오답 탐색: train 중 필수 사실 1개 이상·수치 사실 1개 이상 문항 최대 300개 (과거 기록 `단위·증감 계산` 우선), 실제 수: 실행 후
   - Dev 비교: 같은 조건의 dev 최대 100개, 실제 수: 실행 후
   - 학습 데이터: 대상 오류 최대 60 + 정상 리플레이 최대 40(대상이 적으면 60:40 비율로 줄임, 정답 = P0 자신의 답), 선호쌍 3쌍 이상(rejected = P0 오답, chosen = 교정 정답)
   - 교정 정답 검증: 참고 답변(또는 채점표 문장)을 P0와 같은 Judge로 채점해 완전 충족만 사용
   - **② calc_direction과 공유하는 범위**: 후보 조건·시드·이력 유형이 같아 train 후보 301·Dev 100 문항과 P0 답·P0 채점을 같이 쓴다(같은 모델·같은 설정이라 다시 만들어도 같은 결과). 여기서부터 나뉜다: ④는 `단위·환산 오류` 태그 오답만 학습 → 어댑터 B → Dev 100에 B로 답 생성·채점 → 단위 오류 교정·회귀를 셈. ②의 어댑터 A와 SFT 답·평가는 따로다
   - 주의: Dev 100의 P0 답에서 `단위·환산 오류`가 너무 적으면 효과를 재기 어렵다. P0 Dev 채점 후 태그 수를 먼저 세고, 적으면 단위 관련 문항으로 Dev를 따로 뽑는다(그때는 P0 생성·채점을 따로 함)
   - 정답 정제: 라벨 `judge` — P0 답을 팀 채점표(`configs/evaluation/v1`)로 채점해 대상 오류 태그가 붙은 문항만 사용
   - 평가 모델: 실행 후 기록 (P0·SFT 같은 모델·설정)
   - 확인: 노트북 [1] 출력 `Shared texts after exclusion: 0`
3. **실제 변화 사례 (원문 대조)**: 실행 후 채움
   - 개선 사례 (`question_id=...`):
   - 악화·미개선 사례 (`question_id=...`):

## 3. 재현 방법

- Colab L4에서 [`notebooks/unit_conversion.ipynb`](../notebooks/unit_conversion.ipynb)를 [1]부터 실행. 코드는 PC에서 `python experimentals/Riddlerio/sft/make_colab_zip.py`로 만든 zip을 `/content`에 올림
- [4]에서 받은 P0 예측으로 `python experimentals/Riddlerio/sft/judge_packets.py export <받은 zip>` → 평가 모델 채점 → `collect --name p0.mine`(·`p0.dev`) → `score.json`을 런타임 `out/judge/<이름>/`에 올린 뒤 [5]부터 실행. [8] 전에 `sft.dev`도 같은 방식으로 채점
- 환경: torch 2.14.1+cu130, unsloth 2026.11.13, transformers 5.17.0, bitsandbytes 0.50.2 (`v1.json`과 같음)
- 학습: QLoRA r=16, alpha=16, dropout 0, 7개 proj, lr 2e-4, 2 epoch, batch 1 × accum 8, 최대 길이 8,192, adamw_8bit, seed 42
- 한계·후속: 실행 후 채움
