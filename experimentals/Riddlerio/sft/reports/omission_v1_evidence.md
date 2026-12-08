# ① 누락 v1 근거 보강: Dev 재채점과 학습 문항 재풀이 (Riddlerio)

- **실행 ID / 날짜**: `riddlerio_sft_omission_v1` 재평가 · `2026-12-05`
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`, `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e2`)
- **설정 · 코드 커밋**: [`configs/omission.yaml`](../configs/omission.yaml) (공통 [`base.yaml`](../configs/base.yaml)) · 브랜치 `exp/riddlerio-sft` `65bf8b7` + 커밋 전 수정(`judge_packets.py` 실행 이름 추가, [`notebooks/omission_v1_train_check.ipynb`](../notebooks/omission_v1_train_check.ipynb))
- **실행 산출물**: v1 원본 `riddlerio_sft_omission_v1.zip`(어댑터·학습 데이터·Dev 답), 채점 묶음과 결과 `SFT_exp_judge/omission_v1/` (PC, git 제외)
- **목적**: v1(교정 0·회귀 1, 수치 대조)이 효과가 없던 원인을 가려, 학습 데이터와 Dev를 늘릴지 정한다. 상위 기록은 [`omission.md`](omission.md).

## 1. 핵심 결과 요약

### 방법 ① Dev 58문항을 같은 Judge로 재채점 (Gemini-4-Neon medium, pure_llm)

| 구분 | 세트 / 문항 수 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 비고 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 기준선 (`P0`) | Dev 58 | 44 | 8 | 6 | 0 | 누락 태그 4 |
| 후보 (`riddlerio_sft_omission_v1`) | Dev 58 | 46 | 6 | 6 | 0 | 누락 태그 4 |

- 문항별: 개선 3(33·1943·10956), 악화 1(2530), 부호 검정 p=0.62 → 차이를 주장할 수 없음
- 누락: P0 누락 4개 중 완전 충족으로 고친 것 1개, 새로 생긴 누락 1개 → 4 → 4
- 다른 태그: 단위·환산 4 → 1, 계산·방향 3 → 5
- 수치 대조와의 차이: 수치 대조는 누락 6·회귀 1938, Judge는 누락 4·회귀 2530 → 수치 대조만으로는 판정이 부정확

### 방법 ② v1 어댑터로 학습 문항 66개를 다시 풀기 (L4, greedy, 모범답안 비공개)

| 구분 | 문항 | P0 (학습 전) | v1 (학습 후) | 학습 정답과의 문장 유사도 |
| --- | ---: | --- | --- | --- |
| 학습 대상(누락) | 26 | 수치상 누락 21 · 정상 5 | 누락 15 · 정상 11 | 0.38 → 0.40 |
| 정상 리플레이 | 40 | 정상 37 · 기타 3 | 정상 36 · 누락 1 · 기타 3 | 1.00 → 0.87 |

- **학습한 문항조차 21개 중 6개(29%)만 고쳐짐**: 162, 12161, 13800, 10218, 1889, 6091
- **학습 정답과 거의 닮아지지 않음**: 유사도 0.38 → 0.40. 2 epoch을 돌았는데도 학습한 답을 따라 쓰지 않음
- 정상 40개는 37 → 36으로 거의 유지(망각 작음)

**같은 Gemini 채점으로 확정 (`p0.train`·`sft.train` score.json, 66/66)**

| 구분 | 문항 | P0 완전 / 부분 / 미흡 | v1 완전 / 부분 / 미흡 / 보류 | 개선 · 악화 | 누락 태그 |
| --- | ---: | --- | --- | --- | --- |
| 학습 대상 | 26 | 9 / 7 / 10 | 12 / 5 / 8 / 1 | 3(12161·13800·10218) · 0, p=0.25 | 9 → 4 |
| 정상 리플레이 | 40 | 32 / 5 / 3 | 33 / 5 / 2 | 2(10219·10257) · 1(8771), p=1.0 | 3 → 3 |

- **누락은 학습 문항에서 줄었다**: 누락 태그 9 → 4. 학습 신호가 누락 자체에는 들어갔다.
- **그래도 완전 충족은 3개만 늘었다**: 학습 대상의 주된 오류가 실제로는 계산·방향(P0 10건)이라 누락만 고쳐서는 완전 충족이 되지 않았다.
- **수치 대조 라벨이 틀렸다**: Gemini 기준으로 학습 '대상' 26개 중 9개는 이미 완전 충족이었고, '정상' 40개 중 8개는 완전 충족이 아니었다. 66건 중 17건(26%)이 잘못된 라벨로 학습됐다.

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: `요구 항목 누락`, `대상 행 누락` (SFT 4대 약점 중 누락)
2. **데이터 구성과 누수 검증**
   - v1 학습 데이터 66건: 대상 26(검증 전 교정 정답, 그중 5개는 쪼갠 한글 금액을 못 읽어 잘못 분류된 문항) + 정상 40(P0 자신의 답)
   - Dev 58: `src.corpus` 분리(Test·보정 공시 묶음 제외, train 7 : dev 3, seed 42) 후 수치 사실 2개 이상 문항
   - 학습 문항 재풀이는 train 문항이므로 Test와 무관. 재풀이 입력은 평가와 같은 P0 프롬프트(`build_oracle_messages`)
   - 판정: 팀 채점기(`scripts/evaluate.py` prepare/score, `--judge-mode pure_llm`), P0와 SFT 같은 Judge
3. **실제 변화 사례 (원문 대조)**
   - **개선 (`question_id=13800`, 학습 문항)**: P0는 특허 "11건"이라 답했고 v1은 "12건"과 최고 비용 특허를 답해 학습 정답 쪽으로 고쳐짐
   - **개선 (`question_id=162`, 학습 문항)**: P0는 매출 비중만 나열했고 v1은 "차이는 75.3%"까지 답함(질문한 비중 차이 추가)
   - **미개선 (`question_id=10210`, 학습 문항)**: 학습 정답과 달리 v1도 차량부문 투자 비중만 나열하고 요구 항목을 다 채우지 못함(이 정답은 이후 Gemini 검증에서 탈락한 문항)
   - **악화 (`question_id=2530`, Dev)**: P0 완전 충족 → v1 비완전(Gemini)

## 3. 해석과 결정

- **Dev 확대: 진행.** Dev 누락이 4개뿐이라 효과가 있어도 우연과 구분할 수 없다(p=0.62). 결과와 상관없이 필요하다.
- **학습 데이터 확대: 진행, 단 라벨 품질을 먼저 고친다.** 학습 문항에서 누락 태그는 9 → 4로 줄었지만 완전 충족은 3개만 늘었고(학습 정답 유사도 0.38 → 0.40), 업데이트도 22스텝뿐이라 학습 신호가 약했다. 동시에 v1 학습 데이터의 26%가 잘못된 라벨이었다.
- **함께 고칠 것**
  - ① 라벨을 수치 대조(A)에서 Gemini 판정(B)으로 바꾼다: 대상은 `요구 항목 누락`·`대상 행 누락` 태그, 정상은 Gemini 완전 충족만 쓴다.
  - 교정 정답은 지금처럼 Gemini로 검증한 것만 쓴다(v2: 19 + 정상 13).
  - 늘릴 때는 탐색 문항을 늘려 대상 오류를 키우고, epoch 확대는 데이터 확대와 따로 비교한다(단일 변인).
- **다음 실험 `riddlerio_sft_omission_v3`** ([`configs/omission_v3.yaml`](../configs/omission_v3.yaml), [`pooled.py`](../pooled.py), [`notebooks/omission_v3_train.ipynb`](../notebooks/omission_v3_train.ipynb)): 새 생성 없이 이미 Gemini로 채점한 P0 답을 모아 학습 후보 626(누락 대상 104)과 공통 Dev 218(누락 27)을 만든다. v1 대비 대상 약 4배, Dev 누락 약 7배. 교정 정답 104개 중 Gemini 검증 통과 79개(새 78개 중 55개 + 기존 검증분) → 학습 132 = 대상 79 + 정상 53(Gemini 완전 충족, 60:40). 대상 정답 평균 484자, 정상(P0 답) 119자로 길이 차이가 커서 학습 후 답 길이 변화를 함께 본다.
- **한계**: 학습 문항 재풀이는 "배운 걸 따라 하는지"를 보는 진단이고, 실제 성능 판단은 늘린 Dev에서 한다.

## 4. 재현 방법

- 방법 ①: `python experimentals/Riddlerio/sft/judge_packets.py export SFT_exp_judge/omission_v1` → Gemini 채점 → `collect --name p0.dev|sft.dev --model Gemini-4-Neon --revision medium` → `team_judge.py compare --scope sft`
- 방법 ②: Colab L4에서 [`notebooks/omission_v1_train_check.ipynb`](../notebooks/omission_v1_train_check.ipynb) [0]~[5] 실행(코드 zip, v1 zip 업로드). 2026-12-05 실행: NVIDIA L4 23,034MiB, torch 2.14.1+cu130, unsloth 2026.11.13, BF16, `PeftModelForCausalLM` 로드, 66문항 약 15분
- 결과 파일: `SFT_exp_judge/omission_v1/sft.train.predictions.jsonl` (Colab 출력에서 옮김, `answer_sha256`·`context_sha256` 재계산)
