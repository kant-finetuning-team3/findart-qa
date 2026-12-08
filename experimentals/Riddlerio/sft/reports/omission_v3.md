# ① 누락 v3: Gemini 라벨 + 모은 데이터 (Riddlerio)

- **실행 ID / 날짜**: `riddlerio_sft_omission_v3` · `2026-12-05`
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`, `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e2`)
- **설정 · 코드 커밋**: [`configs/omission_v3.yaml`](../configs/omission_v3.yaml) (공통 [`base.yaml`](../configs/base.yaml)) · 브랜치 `exp/riddlerio-sft` `65bf8b7` + 커밋 전 수정([`pooled.py`](../pooled.py), `dataset.py` `build_target`, [`notebooks/omission_v3_train.ipynb`](../notebooks/omission_v3_train.ipynb))
- **실행 산출물**: 어댑터 `riddlerio_sft_omission_v3.zip`, 채점 묶음과 결과 `SFT_exp_judge/omission_v3/` (PC, git 제외)
- **목적**: v1 근거([`omission_v1_evidence.md`](omission_v1_evidence.md))대로 라벨을 Gemini 판정으로 바꾸고 데이터·Dev를 늘렸을 때 누락이 줄어드는지 본다.

## 1. 핵심 결과 요약

공통 Dev 218 (calc_direction·target_period·omission_v1 Dev 합집합), Gemini-4-Neon medium, pure_llm, P0와 SFT 같은 Judge

| 구분 | 문항 | 완전 충족 | 부분 충족 | 미흡 | 누락 문항 | 평균 답 길이 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 기준선 (`P0`) | 218 | 155 | 36 | 27 | 27 | 132자 |
| 후보 (`riddlerio_sft_omission_v3`) | 218 | 160 | 17 | 41 | 13 | 223자 |

- **누락은 절반으로 줄었다**: 누락 문항 27 → 13 (`요구 항목 누락` 22 → 9, `대상 행 누락` 7 → 4). v1은 같은 방식 Dev에서 4 → 4였다.
  - P0 누락 중 완전 충족으로 고침 7(2439·3645·7127·9559·12709·13983·14236), 여전히 누락 9, 새 누락 4
- **완전 충족은 유의하지 않다**: 155 → 160, 개선 16 · 악화 11, 부호 검정 p=0.44
- **답이 길어지며 다른 오류가 늘었다**: 평균 132 → 223자(+69%), 미흡 27 → 41
  - 늘어난 태그: `계산·방향 오류` 17 → 22, `대상·계정 혼동` 11 → 16, `지문 밖 주장` 2 → 8, `사건·기간 혼동` 3 → 7
  - 악화 11개 중 7개는 답이 길어짐(예: 8183 93 → 501자, 13686 160 → 645자, 12790 334 → 759자)

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: `요구 항목 누락`, `대상 행 누락`
2. **데이터 구성과 누수 검증**
   - 학습 132 = 대상 79(Gemini 누락 태그 문항의 교정 정답, Gemini 완전 충족 검증 통과) + 정상 53(Gemini 완전 충족 P0 답, 60:40)
   - 후보 풀: 이미 채점한 train P0 답 626(누락 대상 104). 새 P0 생성 없음
   - Dev 218: `src.corpus` 분리(Test·보정 공시 묶음 제외, train 7 : dev 3, seed 42)의 dev 쪽만. 학습 문항과 겹치지 않음(`pooled.py`에서 확인)
   - 학습: Colab NVIDIA L4, r16·α16, lr 2e-4, 2 epoch, batch 1 × accum 8 → 34스텝, 1,407초, train_loss 0.391
   - Dev 생성: greedy, max_new_tokens 1024, 평균 161토큰, 잘림 3(1291·7127·13652)
3. **실제 변화 사례 (원문 대조)**
   - **개선 (`question_id=14236`, P0 누락)**: 요구 항목 일부만 답하던 P0가 v3에서 완전 충족
   - **개선 (`question_id=7127`)**: 1024토큰에서 잘렸는데도 완전 충족(필요 항목을 앞에 다 씀)
   - **악화 (`question_id=8183`)**: P0 93자 완전 충족 → v3 501자, 표 항목을 모두 더하며 `대상·계정 혼동`·`계산·방향 오류`
   - **악화 (`question_id=11204`)**: v3가 길게 풀어 쓰며 `지문 밖 주장`과 새 누락

## 3. 해석과 결정

**결정: 데이터 증가가 필요하다. ②③④도 같은 방식으로 늘린다.**

| 근거 | v1 (66건, 수치 대조 라벨) | v3 (132건, Gemini 라벨) |
| --- | --- | --- |
| 목표 오류(누락) | Dev 58에서 4 → 4, 변화 없음 | Dev 218에서 27 → 13, 절반 |
| 학습 신호 | 학습 문항 재풀이에서 학습 정답 유사도 0.38 → 0.40 | 누락 7문항이 완전 충족으로 고쳐짐 |
| 전체 성능 | 완전 44 → 46 (p=0.62) | 완전 155 → 160 (p=0.44), 떨어지지 않음 |

- **부작용**: 답 길이 132 → 223자, 미흡 27 → 41
  - 원인 추정: 학습 답의 60%가 긴 교정 정답이었다(중앙값 409자, 정상 81자). 응답만 학습하는 SFT가 길이까지 따라 배웠다.
  - 대응: 별도 대조 실험 없이 ②③④에서도 가장 짧은 모범답안을 쓰고, 최종 후보 선정 때 답 길이를 함께 본다.
- **한계**: v3는 라벨 방식과 데이터 수를 함께 바꿨다. Dev 218은 한 번, greedy로 한 번만 생성했다.

## 4. 재현 방법

- 데이터: `python -m experimentals.Riddlerio.sft.pooled prepare|finalize --config experimentals/Riddlerio/sft/configs/omission_v3.yaml --judge-root SFT_exp_judge --out SFT_exp_judge/omission_v3`
- 학습·생성: Colab L4에서 [`notebooks/omission_v3_train.ipynb`](../notebooks/omission_v3_train.ipynb) [0]~[8]
- 채점: `judge_packets.py export SFT_exp_judge/omission_v3` → Gemini → `collect --name sft.dev --model Gemini-4-Neon --revision medium`
- 비교: 기준선은 `pooled.py finalize`가 합친 `judge/p0.dev/score.json`(219문항, 공통 218로 비교)
