# `kokoball-eval` SFT 실험 보고서

- **실행 ID / 날짜**: `kokoball_sft_exp1_v1` · `kokoball_sft_exp2_v1` · `kokoball_sft_final_test200_v1` · `2026-12-06 ~ 2026-12-07`
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../configs/sft-baseline/v1.json) (`unsloth/Qwen3-14B-unsloth-bnb-4bit` `46105e24`, `P0 + greedy`, `thinking=false`, `NVIDIA L4`, `batch=1`, `r=16<=16`)
- **설정 · 노트북**: `experimentals/kokoball-eval/sft-exp1/colab_sft_exp1_l4.ipynb` · `experimentals/kokoball-eval/sft-exp2/colab_sft_exp2_l4.ipynb` · `experimentals/kokoball-eval/sft-final/colab_hf_upload_and_restore.ipynb` · `experimentals/kokoball-eval/sft-final/colab_eval_sft_test200_l4.ipynb`
- **실행 산출물**: `experimentals/kokoball-eval/sft-data-prep/`, `experimentals/kokoball-eval/sft-exp1/`, `experimentals/kokoball-eval/sft-exp2/`, `experimentals/kokoball-eval/sft-final/`, `data/evaluation/sft-test-200-key.v1.json`

---

## 1. 핵심 결과 요약

### 1-1. 개인 `SFT Dev 100` 비교 (`hybrid` Judge 기준, `P0 + greedy`)

| 구분 | 데이터셋 / 에폭 | 완전 충족 | 부분 충족 | 미흡 | 보류 | `2×2` 승패 (vs Base) | 길이별 (`<=2k / 2~4k / >4k`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | :---: |
| **기준선 (`Base P0`)** | `Dev 100` (무학습) | `40` (`40.0%`) | `17` | `43` | `0` | 기준점 | `14/33 · 12/32 · 14/35` |
| **후보 `Exp 1 (Ep3)`** | `Train 251` / `3 epoch` | `50` (`50.0%`) | `13` | `37` | `0` | `+15승 -5패` (**`+10`**) | `22/33 · 12/32 · 16/35` |
| **후보 `Exp 1 (Ep2)`** | `Train 251` / `2 epoch` | `53` (`53.0%`) | `11` | `36` | `0` | `+18승 -5패` (**`+13`**) | `22/33 · 12/32 · 19/35` |
| **최종 승자 `Exp 2`** | `Train 267` / `2 epoch` | **`55` (`55.0%`)** | `17` | **`28`** | `0` | **`+18승 -3패` (`+15`)** | **`25/33 · 15/32 · 15/35`** |

- **최종 승자 1개 확정 (`Exp 2`)**: `Exp 2`는 `Base (40/100)` 대비 **`+15.0%p`**, 직전 최고점 `Exp 1 Ep2 (53/100)` 대비 **`+2.0%p`** (`+8승 -6패`)를 기록했으며, 특히 **`미흡` 건수를 `36 → 28` (`-8`건)** 로 줄이고 목표했던 **`2k-4k` 정체 구간(`12/32 → 15/32`)** 과 **`<=2k` 구간(`22/33 → 25/33`)** 을 모두 개선했습니다.

### 1-2. `pure_llm` Judge 교차 검증 (민감도 확인, 6-anchor)

| 구분 | `완전 충족` | `부분 충족` | `미흡` | `보류` | 비고 |
| --- | ---: | ---: | ---: | ---: | --- |
| **`Base (P0)` (`pure_llm`)** | **`40` (`40.0%`)** | `24` | `36` | `0` | `hybrid`와 3등급 일치 `87/100`, 완전 일치 `92/100` |
| **최종 승자 `Exp 2` (`pure_llm`)** | **`55` (`55.0%`)** | `23` | `22` | `0` | `hybrid`와 3등급 일치 `87/100`, 완전 일치 `92/100` (`Base` 대비 **`+18승 -3패`**) |

### 1-3. `SFT 공통 Test 200` 최종 1회 평가 ([`sft-test-200.json`](../../../configs/evaluation/v1/sets/sft-test-200.json))

- **배포 어댑터**: `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball` (`Adapter SHA256`: `14a3cc87feb11b6b4db7152840952526a1e6a424e9092107d1e7c84e64abeb3c`, 새 Colab 복원 스모크 `2/2` 통과)

| 평가 항목 (`Exp 2`, `pure_llm` 6-anchor) | 결과 |
| --- | --- |
| **총점 (`n=200`, 보류 `0`)** | **`112 / 200 (56.0%)`** *(완전 충족 `112` · 부분 충족 `25` · 미흡 `63`)* |
| **길이별 정답률** | `<=2k`: **`46/67 (68.7%)`** · `2k-4k`: **`30/60 (50.0%)`** · `>4k`: **`36/73 (49.3%)`** |
| **데모 실용성 지표 (`200`건)** | 평균 **`11.05초`** · P50 `7.96초` · **P95 `27.46초`** · 최대 `56.31초` · `length` 잘림 **`4/200 (2.0%)`** · `<think>` `0`건 |
| **생성 토큰 (`max_new=1024`)** | 평균 `179.8` · P50 `123.5` · P95 `503` · 최대 `1,024` (총 추론 `36.83분`) |
| **잔여 9대 오류 (중복 태그)** | 계산·방향 `34` · 대상·계정 혼동 `30` · 요구 항목 누락 `27` · 지문 밖 주장 `15` · 행 누락 `9` · 근거 한계 `8` · 기간 `6` · 단위 `3` · 기타 `3` |

- *(참고)* `Dev 100(55.0%, 오류 60%)`과 유사한 `56.0%`(오류 65%)를 기록했으나, `SFT Test 200`에 대한 `Base (P0)` 공식 `pure_llm` 점수가 별도 산출되어 있지 않아 `Test` 구간의 순증가폭(`+%p`)은 미확인 상태이며 단일 최종 평가(`112/200, 56.0%`)로 보고합니다.

---

## 2. 공통 기록 3요소

1. **공략한 오류 유형**:
   - [`policy.json`](../../../configs/evaluation/v1/policy.json) 9대 오류 중 `Base (P0)`의 4대 약점(**요구·행 누락 `30`건, 계산·방향 오류 `18`건, 대상·계정·기간 혼동 `22`건, 단위·환산 오류 `6`건**)을 공략했습니다.
   - `Exp 1 Ep2`에서 **`단위·환산 오류` `6→0`건 완전 해소**, `사건·기간 혼동` `7→3`, `지문 밖 주장` `7→3` 감소를 달성했고, 잔존 과제인 **`2k-4k` 정체(`12/32 → 12/32`)** 와 **암산/비교 회귀(`4221`, `12230`)** 를 해결하기 위해 `Exp 2`에서 산식·불렛 `36`건 보강 + `2k-4k` 버퍼 오답 `16`건 표적 증강 + `2 epoch` 통제를 적용했습니다.

2. **데이터 구성과 누수 검증**:
   - **3중 누수 차단 (`overlap = 0`)**: `Test 1,299`, `calibration 57`, `Dev_120`, `sft_exclude`를 모두 제외한 순수 `Train_7903`을 `(source_doc_id, document_id, norm_question)` 연결 성분 단위로 `Pre-Train`과 `Pre-Dev`로 완전 분리했습니다.
   - **정공법 `P0` 오답 채굴**: `600`건 코어 추론(`78.9분`)에서 `224`건(`37.3%`) 오답을 확보해 **`SFT Dev 100`** (`오답 60 + 정상 40`, 길이 `33/34/33`, `10`개사 전원)과 **`SFT Train 251`** (`정제 163 + 정상 88`, 길이 `84/84/83`)을 동결했습니다. `Exp 2`에서는 `pre_train_buffer` 중 `2k-4k` `51`건에서 오답 `16`건을 추가 정제해 **`Train 267`** (`179` 오답 + `88` 정상)을 구축했습니다.
   - **발제 필수 선호쌍 `5`쌍**: `SFT Train` 내부 정제 문항에서만 5대 오류(`10609` 누락 · `7994` 계산 · `14346` 대상/계정 · `6869` 단위 · `8835` 근거 한계)를 추출했습니다(`experimentals/kokoball-eval/sft-exp1/preference_pairs.md`).

3. **실제 변화 사례 (원문 대조, `SFT Dev 100`)**:
   - **개선 사례 (`qid=2440`, `미흡 → 완전 충족`, 단위·환산 오류)**:
     - `Base (P0)`: *"TV(포함 OLED TV)의 2024년 세계 시장점유율은 16.6%로, 2023년 대비 0.3% 증가했습니다."* (`%`와 `%p` 혼용)
     - `Exp 1 (Ep2/Ep3)`: *"2024년 세계시장점유율(금액기준)은 16.6%로, 2023년 16.3%보다 **0.3%p 상승**했습니다."* (텔레매틱스 포함 `%p` 정확히 구분)
   - **개선 사례 (`qid=5038`, `부분 충족 → 완전 충족`, 단위·환산 오류)**:
     - `Base (P0)`: *"86.7"* → `Exp 1`: ***"지배구조핵심지표 준수율은 86.7%이며..."***
   - **악화·회귀 사례 (`qid=4221`, `완전 충족 → 미흡`, 계산·방향 오류)**:
     - `Base (P0)`: *"148,172 + 80,650 + 41,975 - 748 = 270,049 (백만원)"* (중간 산식 제시로 정답)
     - `Exp 1 (Ep2/Ep3)`: 산식 없이 순액 암산 중 `748`을 중복 차감해 `269,302백만원`으로 오산. `Exp 2`에서 계산 학습 문항 `36`건에 1줄 중간 산식을 보강해 기존 회귀 `5`건 중 `10002`·`13037` `2`건은 `hybrid` 기준 `완전 충족`으로 복구했으나, `qid=4221` 자체는 `Exp 2`에서도 동일 오산(`269,302백만원`)으로 잔존해 `thinking=False` 단일 패스의 다단계 산술 한계를 확인했습니다.

---

## 3. 재현 방법

- **환경**: `unsloth/Qwen3-14B-unsloth-bnb-4bit` (`46105e24`), `NVIDIA L4`, `max_seq_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `lr=1e-4`, `labels=-100` 응답 마스킹.
- **실행 순서**:
  1. 데이터 분할·채굴: `select_p0_mining_pool.py` → `colab_mine_p0_errors.ipynb` → `build_sft_splits.py` → `package_sft_dataset.py`
  2. 학습·Dev 평가: `colab_sft_exp1_l4.ipynb` (`3 epoch`, `70.4분`) · `colab_sft_exp2_l4.ipynb` (`2 epoch`, `68 steps`, `53.3분`, `loss 0.36644`, `sft_train_v2.jsonl`)
  3. 어댑터 배포·복원 검증: `colab_hf_upload_and_restore.ipynb` + `team_lead_handoff.md`
  4. 최종 `Test 200` 1회 평가: `colab_eval_sft_test200_l4.ipynb` 1회 실행 + `scripts/evaluate.py prepare/score` (`pure_llm` 6-anchor)
- **한계**: `Dev 100`과 `SFT Test 200` 점수 모두 AI 자체 채점(`antigravity-self-judge`, 사람 판정 `0`건) 기준이며, 팀 공통 외부 Judge로 재채점할 경우 점수가 일부 변동될 수 있습니다.
