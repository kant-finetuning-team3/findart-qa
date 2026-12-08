# ①+④ 조합 (`omission_unit_big`, Riddlerio)

- **실행 ID / 날짜**: `riddlerio_sft_omission_unit_big` · `2026-12-07`
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`, `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e2`)
- **설정 · 코드**: [`configs/omission_unit_big.yaml`](../configs/omission_unit_big.yaml) (`extends: big.yaml`, 학습 설정은 [`base.yaml`](../configs/base.yaml) 그대로) · [`notebooks/omission_unit.ipynb`](../notebooks/omission_unit.ipynb)
- **실행 산출물**: Drive `SFT_exp/05_omission_unit/omission_unit_big/` (어댑터·Dev 답), 채점 `SFT_exp_judge/omission_unit_big/` (PC, git 제외)
- **목적**: 데이터 확대([`big.md`](big.md))에서 목표 오류가 준 ① 누락(68 → 41)과 ④ 단위(16 → 8)의 학습 데이터를 합치면 두 오류가 함께 줄고 완전 충족이 ① 단독(301)을 넘는지 본다. 단일 변인: 학습 데이터 구성.

## 1. 핵심 결과 요약

공통 Dev 418, Gemini-4-Neon medium, pure_llm. P0·①·④와 같은 Judge, 같은 418문항.

| 후보 | 학습 (대상+정상) | 완전 충족 | 부분 | 미흡 | 보류 | 누락 문항 | 단위 오류 문항 | 평균 토큰 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | — | 289 (69.1%) | 77 | 52 | 0 | 68 | 16 | 108 |
| ① `omission_big` | 250 (150+100) | **301 (72.0%)** | 52 | 62 | 3 | **41** | 15 | 183 |
| ④ `unit_conversion_big` | 65 (39+26) | 299 (71.5%) | 57 | 60 | 2 | 49 | **8** | 154 |
| ①+④ `omission_unit_big` | 289 (189+100) | 290 (69.4%) | 59 | 66 | 3 | 46 | 15 | 181 |

- **조합 효과 없음**: 완전 충족 290으로 P0(289)와 같은 수준이고 ① 단독(301)보다 11 낮다
  - P0 → 조합: 개선 37 / 악화 36 (부호 검정 p=1.00)
  - ① → 조합: 개선 23 / 악화 34 (p=0.19), ④ → 조합: 개선 28 / 악화 37 (p=0.32)
- **④의 효과가 사라졌다**: 단위 오류 문항이 ④ 단독 8에서 조합 15로 P0(16) 수준으로 돌아갔다. 누락도 46으로 ① 단독(41)보다 많다
- **부작용은 그대로**: 평균 토큰 181(① 183과 비슷), `지문 밖 주장` 5 → 25, `계산·방향 오류` 27 → 36, `대상·계정 혼동` 22 → 29 (네 후보 중 가장 많음)
- **보류 3개**: 7340·7637·13216(①과 같은 문항). 완전 충족이 아닌 것으로 셌다

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: `요구 항목 누락`·`대상 행 누락`(①) + `단위·환산 오류`(④)
2. **데이터 구성과 누수 검증**
   - 학습 = ① `omission_big` 250행 + ④ `unit_conversion_big` 65행의 합집합. 겹친 정상 26행은 내용이 같아 한 번만 넣었다 → 289행 (대상 189 · 정상 100)
   - Dev 418: ①④와 같은 `dev_eval`. 학습 문항과 겹치지 않음(생성 스크립트 assert), 받은 답 418개의 ID가 `dev_eval`과 일치
   - 학습: Colab NVIDIA L4, r16·α16, lr 2e-4, 2 epoch, batch 1 × accum 8 (base.yaml 고정), 74스텝. 최종 train_loss·시간은 어댑터(`train_log.json`)를 PC로 받지 않아 아직 기록하지 못했다
   - Dev 생성: greedy, max_new_tokens 1024, 약 1시간 20분. 잘림 1(9339, ①에서도 잘린 문항)
3. **실제 변화 사례**: 문항별 원문 대조는 하지 않았다. 위 수치는 Gemini 판정 집계

## 3. 해석과 결정

- **두 데이터를 합치면 각자의 효과가 상쇄된다**: 대상 189행 중 ④ 단위 교정은 39행(약 21%)뿐이라 단위 신호가 묽어지고, ① 누락 교정의 비중도 150/250 → 150/289로 줄었다(원문 대조 전 추정)
- **최종 SFT 후보는 ① `omission_big` 단독**(완전 충족 301, 72.0%). 단, P0 대비 +12는 유의하지 않다(p=0.20)
- **다음**: 데이터는 ① 그대로 두고 학습 설정 하나만 바꿔 길이·`지문 밖 주장` 부작용이 줄어드는지 본다(후보: epoch 2 → 1). 추론 설정(thinking on 등)은 팀 결정 뒤 최종 후보와 P0에만 같은 설정으로 한 번 적용한다
- **한계**: 시드 1개 · greedy 1회

## 4. 재현 방법

- 데이터: ①④의 `sft_train.jsonl`을 `question_id`로 합침(겹친 행은 내용이 같아야 함)
- 학습·생성: Colab L4에서 [`notebooks/omission_unit.ipynb`](../notebooks/omission_unit.ipynb) 전체 실행
- 채점: `judge_packets.py export SFT_exp_judge/omission_unit_big` → Gemini → `collect --name sft.dev --model Gemini-4-Neon --revision medium`
- 비교 기준선: `SFT_exp_judge/omission_unit_big/judge/p0.dev/score.json` (① `omission_big`의 P0 Dev 418과 같은 파일)
