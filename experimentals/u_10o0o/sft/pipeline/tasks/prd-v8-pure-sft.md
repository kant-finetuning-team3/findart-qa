# PRD: FinDart QA `v8_rs` 순수 SFT 극한 돌파 파이프라인 (Targeted On-Policy `3k-6k`/Calc 확장 + 결정론적 산식 검증 + `kl_beta` `0.10~0.18` 스윕)

- **작성일**: 2026-12-05
- **작성 트랙**: `experimentals/u_10o0o/sft/pipeline/` (개인 실험 영역 격리)
- **기준선 Lock**: [configs/sft-baseline/v1.json](../../../../../configs/sft-baseline/v1.json)
- **현행 챔피언 (Incumbent)**: [incumbent_baseline.json](../configs/incumbent_baseline.json) (`v5_sft_c5_core150_a16_acc4`, Dev-1 `76/120`, 5배치 avg `74.2`)
- **선행 결과 (`v7_rs`)**: `v7_sft_a3_rs_tok_b010_lr3e5` (`Dev-1 76/120`, `Dev-2 27/60` *(raw 28/60)*, 180문항 통합 `103` vs `c5 99`, `6k+ +7.5%p`, `G4 HOLD` 1문항 차)
- **상태**: 설계 확정

---

## 1. 배경 및 `v7` 감사에서 도출한 4대 근본 원인

`v7_rs`는 순수 On-Policy RS+KL만으로 `6k+` 장문(`47.0% → 54.5%`)과 `<3k`(`65.6% → 70.3%`), 180문항 통합 점수(`99 → 103`, `+4`)를 끌어올렸으나 `Dev-2` `G4` 게이트(`net >= +2`, `retention >= 93%`)에서 1문항 차이(`+1`, `92.3%`)로 보류됐다. 정밀 감사 결과 다음 4가지 원인이 확인됐다.

1. **`3k-6k` 중장문 구간 집중 하락 (`52.0% → 44.0%`, `-4`건)**:
   - `v7`의 `Stage-2` 통과 온폴리시 풀(595문항) 중 `3k-6k`는 `151`건(25.4%)뿐이었고, 학습셋 내 `3k-6k`의 약 40%(98/248)가 off-policy `surgical`이었다. 또한 `anchor` 468건 중앙값이 `111.5`자(전체 `131.5`자)로 과압축되면서 `Q7947`, `Q4292`, `Q14306` 등 조건 누락이 `3k-6k`에 집중됐다.
2. **`계산·방향 오류` 증가 (`Dev-1 9 → 13`) 및 중간 산식 누락 (`136/389`건)**:
   - `v7` 학습셋의 계산/표 문항 389건 중 **`136`건이 연산자(`=`, `/`, `÷`, `×`, `-`) 없이 결과 `%`만 단독 출력**했다(`anchor` 33/468, `surgical` 26/313). 비사고(`thinking=false`) 14B 모델이 중간 산식을 생략한 채 최종 반올림 숫자를 직접 예측하면서 `Q2107`(`19.516%→19.53%`), `Q10162`(`81,078-79,192→2,886`), `Q12162`(`6조→6,199조`) 오류가 발생했다.
3. **기존 `1,200` 롤아웃 내 미사용 `Surgical` `205`건 & 복수 통과 후보(`366`문항) 미활용**:
   - `surgical_20..30` (`205`건)이 미처리 상태이며, `Stage-2` 2개 이상 통과 문항 366건에서 무조건 짧은 답변만 골라 산식·비교 표현이 탈락했다.
4. **`kl_beta` `0.10` 이상 구간 미탐색**:
   - `Dev-1`에서 `kl_beta` `0.00 → 0.05 → 0.10`이 `72 → 73 → 76`(유지율 `90.4% → 90.1% → 95.9%`)로 상승 기울기 끝에서 멈췄다.

---

## 2. 목표 (`Goals`)

- **G-1 (`800 × k=4` 표적 On-Policy 확장)**: 미사용 안전 풀 `7,718`문항(중 `3k-6k` `2,367`문항, `467`개 독립 그룹)에서 `v7` `1,200`문항을 제외하고 **`3k-6k`(약 370건, `max_per_group=4` 한도 내 109개 그룹 전수 포화) + `6k+`(약 290건) + `<3k`(약 140건)`의 계산/비율(`calc`)·반례 중심 `800`문항**을 추가 롤아웃해 총 **`~1,000+`개 순수 On-Policy 검증 풀**을 확보한다.
- **G-2 (결정론적 중간 산식 & 반올림/자리수 검증기)**:
  - `calc` 관련 `Surgical` 답안에 **명시적 중간 산식(`(A - B) / B × 100` 등)을 필수 포함**시키고, Python 수식·반올림·단위 일관성 검증(`verify_arithmetic_and_precision`) 통과본만 편입해 `136/389` 맨숫자 비율을 획기적으로 낮춘다.
  - `Stage-2` 복수 통과 후보 선별 시 `calc`·`3k-6k` 문항은 무조건 최단 길이 대신 **산식·조건 포함 완성도가 높은 온폴리시 후보**를 우선 선택해 과압축(`v7 131.5자`)을 완화(`P0` 원어민 분포 정합 `135~240`자 범위)한다.
  - 기존 미처리 `surgical_20..30`(`205`건)까지 정제 완료해 반례(`counter_sparse_nonzero`, `counter_row_unit_exception`)와 품질을 끌어올리되 **전체 비율은 On-Policy ≥ 74% (`anchor+frontier` ~76% / `surgical` ≤ 24%)**로 유지한다.
- **G-3 (`kl_beta ∈ {0.10, 0.14, 0.18}` 3-arm 순수 SFT 스윕)**:
  - `v8_sft_b1_rs_tok_b010_lr25e6`: `kl_beta=0.10, lr=2.5e-5` (검증된 0.10 기반 보수 학습률 비교)
  - `v8_sft_b2_rs_tok_b014_lr3e5`: `kl_beta=0.14, lr=3.0e-5` (주력 상향 KL-Anchor)
  - `v8_sft_b3_rs_tok_b018_lr35e6`: `kl_beta=0.18, lr=3.5e-5` (강 KL 방어 + 적극적 신규 학습률)
- **G-4 (2단계 엄격 승격 게이트 동일 적용)**:
  - 1단계 `Dev-1 (120)` vs `c5`: `net >= +3`, `retention >= 95.0%`, `gen66 >= 47`.
  - 2단계 `Dev-2 (60)` vs `c5`: `net >= +2`, `retention >= 93.0%` 통과 시에만 [incumbent_baseline.json](../configs/incumbent_baseline.json) 갱신.

---

## 3. Colab 단일 세션 실행 및 격리 원칙

- 모든 Colab 실행은 **단일 GPU 세션(`WORKERS="1"`) 순차 실행**, Drive 자동 백업, 완료 직후 `runtime.unassign()`을 준수한다.
  - **세션 1 (`~1.2~1.6시간` 예상)**: [colab_v8_rollout_runner.ipynb](../notebooks/colab_v8_rollout_runner.ipynb) (`800 × k=4` 표적 롤아웃).
  - **세션 2 (`~1.8~2.2시간` 예상)**: `colab_v8_train_sweep_runner.ipynb` (`v8_b1`, `v8_b2`, `v8_b3` 3-arm 학습 + `Dev-1` 추론).
  - **세션 3 (조건부 `~10~15분`)**: 1단계 통과 1위 모델 `Dev-2 (60)` 검증.
- `Dev-1 (120)`, `Dev-2 (60)`, `Calibration (57)`, `Test (1,299)` ID 및 그룹 누수 `0`건 (`src/corpus.py` `assert_no_leakage`), 팀 Lock(`unsloth/Qwen3-14B-unsloth-bnb-4bit` `46105e24`, `P0`, `greedy`, `thinking=false`, `batch_size=1`, `r=16`, `lora_alpha=16`) 및 공용 계층 무수정을 엄수한다.
