# PRD: FinDart QA `v7` 순수 SFT 극한 고도화 파이프라인 (On-Policy RS-SFT + KL-Anchor + Token-Level Loss)

- **작성일**: 2026-12-05
- **작성 트랙**: `experimentals/u_10o0o/sft/pipeline/` (개인 실험 영역 격리)
- **기준선 Lock**: [configs/sft-baseline/v1.json](../../../../../configs/sft-baseline/v1.json)
- **현행 챔피언 (Incumbent)**: [incumbent_baseline.json](../configs/incumbent_baseline.json) (`v5_sft_c5_core150_a16_acc4`, Dev-1 120 `76/120 = 63.3%`, 5배치 평균 `74.2/120`)
- **상태**: 설계 확정 (구현 전 PRD 고정)

---

## 1. Introduction / Overview

지금까지 `v4` → `v5_clean` → `v6_targeted`에 걸친 11개 SFT 모델(총 13회 평가)을 전수 분석한 결과, 다음 두 가지 핵심 사실이 확인되었다.

1. **순수 SFT 내부에 충분한 잔여 천장이 존재한다.**
   - 11개 SFT 모델의 합집합(Oracle) 정답률은 **`87/120 (72.5%)`**(`P0` 포함 `88/120 = 73.3%`)으로, 현 챔피언 `c5`(`63.3%`) 대비 `+9~10%p`의 개선 여력이 이미 순수 SFT 가중치 공간 안에 존재한다.
2. **기존 `v5/v6` 정체 및 회귀의 근본 원인은 5가지 구조적 격차에 있다.**
   - **Off-Policy 스타일 충돌**: `P0` 원어민 출력은 평균 `212.3자`(중앙값 `152자`, 볼드 `14.2%`, 불릿 `17.5%`)인 반면, `v6` 신규 교사 데이터는 평균 `614.7자`(2.9배, 볼드 `85.8%`, 불릿 `75.0%`)였다. 이로 인해 초기 학습 loss가 `0.8443`(`c5`)에서 `1.2364`(`v6_a1`)로 급등했고, `LoRA r=16` 용량이 사실 검증 대신 문체 덮어쓰기에 소모되며 `Q11741`(13자리 산술), `Q9440`, `gen66` 망각이 발생했다.
   - **KL 닻(Anchor) 부재**: 순수 CE만 최소화해 `P0`가 이미 잘하던 행동(`Q11032` 11/11 전멸, `Q13822` 8/11 회귀)을 유지할 수학적 제약이 없었다.
   - **데이터 규모 한계**: 미사용 안전 `train-dev` 풀이 **`6,730`문항 (`480` 독립 그룹)** 남아 있음에도 `150~240`건 소규모로 학습해 소수 오류 태그에 과적합되었다.
   - **샘플 평균(Sample-Mean) Loss 편향**: 기존 [train_eval.py](../train_eval.py)가 샘플 단위로 gradient를 평균해, 30토큰 단답 거절 토큰이 400토큰 다중 팩트 답변 토큰보다 10배 이상 큰 가중치를 받았다.
   - **반례(Counter-Example) 페어링 부재**: `limit`("없음") 데이터만 넣고 '대부분 `-`이지만 1행만 값이 있는 표' 반례가 없어 `Q11032`가 11/11 전멸했고, `unit_header_trap`만 넣고 '표 상단 단위(`백만원`) ≠ 특정 행 단위(`원`)' 반례가 없어 `Q10696`이 `v6` 3종에서 모두 망가졌다.

본 PRD는 DPO·RPO 같은 후처리(Preference Optimization) 없이 **100% 순수 SFT만으로 대기업 표준(Qwen3 · Llama 3 · Tülu 3 · DeepSeek · Thinking Machines Lab) 수준까지 성능을 끌어올리는 `v7` 파이프라인**의 요구사항·아키텍처·검증 게이트를 고정한다.

---

## 2. Goals

- **G-1 (On-Policy 대규모 데이터 구축)**: `P0` 자체 롤아웃(`1,200`문항 × `k=4`)과 2단계 엄격 검증 + 최소 외과적 수정을 통해 `P0` 원어민 분포(중앙값 `200~280자`)를 유지하는 `~900~1,100`건 규모의 고품질 `v7` SFT 데이터셋을 구축한다.
- **G-2 (망각 억제 학습기 고도화)**: [train_eval.py](../train_eval.py)에 **Token-Level Mean Loss**와 **추가 VRAM ~30MB 수준의 completion-slice `KL-Anchor`(`model.disable_adapter()`)**를 구현한다.
- **G-3 (반례 기반 회귀 차단)**: `Q11032`형(희소 표 1행 비영 존재)과 `Q10696`형(표 상단 단위 vs 행 예외 단위) 반례를 학습셋에 대칭 배치해 `P0` 통과 문항 보존율을 `≥ 95%`로 끌어올린다.
- **G-4 (2단계 엄격 승격 검증)**: `Dev-1 (120)` 동일배치 블라인드 A/B 통과 후, 미개봉 [dev2_holdout60_ids.json](../configs/dev2_holdout60_ids.json) (`60`문항)에서 `c5`를 이길 때만 챔피언을 교체한다.
- **G-5 (규약·격리 100% 준수)**: [AGENTS.md](../../../../../AGENTS.md)의 개인 트랙 격리, 테스트/캘리브레이션 무누수, 한국어 주석 규약, 팀 SFT Lock([configs/sft-baseline/v1.json](../../../../../configs/sft-baseline/v1.json))을 단 1건의 예외 없이 지킨다.

---

## 3. User Stories

### US-001: 안전 풀 계층 샘플링 및 `P0` On-Policy 롤아웃 엔진 (`rollout_v7.py`)
**Description:** 실험자로서, 미사용 안전 `train-dev` 풀에서 `1,200`문항을 계층 추출하고 `P0` 베이스 모델로 문항당 `k=4`개의 후보 답변을 Colab L4에서 안정적으로 생성·저장하고 싶다. 그래야 외부 교사의 스타일 충돌 없이 `Qwen3-14B` 원어민 정답 궤적을 대규모로 확보할 수 있다.

**Acceptance Criteria:**
- [ ] `src/corpus.py`를 직접 import하여 안전 `train-dev` 풀을 로드하고, `Dev-1 (120)`, `Dev-2 (60)`, `Calibration`, `Test` 풀 및 해당 그룹(document/group 단위)과 단 1건도 겹치지 않음을 단위 테스트로 검증한다.
- [ ] `1,200`문항 추출 시 장문(`6k+`), `limit`/근거한계, 표·단위·계산, 희소표/행단위 예외 후보, 일반 문항을 계층 샘플링(stratified sampling)하고 동일 그룹 상한을 강제한다.
- [ ] `P0` 베이스 모델(`unsloth/Qwen3-14B-unsloth-bnb-4bit`, `46105e24`, `thinking=false`, `P0` 프롬프트)로 `do_sample=True, temperature=0.7, top_p=0.9, num_return_sequences=4` 롤아웃을 수행한다 (`>5k` 장문 프롬프트는 OOM 방지를 위해 `2×2` 분할 생성 옵션 지원).
- [ ] 매 25문항마다 JSONL 체크포인트를 Google Drive(`data/experiments/u_10o0o/u_10o0o_sft_v7_rs/rollouts/`)에 원자적 저장(resume 지원)하여 런타임 중단 시 처음부터 재실행하지 않도록 한다.
- [ ] Colab 실행 노트북(`notebooks/colab_v7_rollout_runner.ipynb`)의 마지막 셀에 Drive 동기화 확인 후 `runtime.unassign()` GPU 자동 해제를 포함한다.
- [ ] 단위 테스트 및 `tests/test_repo_conventions.py`를 통과한다.

### US-002: 2단계 엄격 검증기 및 `v7` Frontier/Anchor/Surgical 조립기 (`build_v7_rs_sft.py`)
**Description:** 실험자로서, `1,200 × k=4 = 4,800`건의 롤아웃에서 오답·환각·장황한 답변을 완벽히 걸러내고, Frontier·Anchor·Surgical(반례 포함) 비율과 스타일 길이 가드레일을 강제한 최종 `v7` 학습셋을 자동 조립하고 싶다.

**Acceptance Criteria:**
- [ ] **1단계 결정론적 필터**: 문항별 `k=4` 중복/유사 응답 제거, `<think>` 누출·반복 붕괴·과도한 길이 차단, `train-dev-answer-key.draft.json`의 `expected_answer`/`facts` 숫자·단위·핵심 개체 커버리지 점검을 통해 문항당 최유력 1~2개 후보(`~900~1,100`건)로 압축한다.
- [ ] **2단계 정밀 판정 연동**: 압축된 후보를 청크 단위 블라인드 정밀 채점(정답키 `key.facts` 대조 `fully_met` 판정) 포맷으로 내보내고, 판정 결과를 병합해 `100% fully_met` 통과 궤적만 On-Policy 채택한다.
- [ ] **난이도 층별 배합 강제**:
  - `Frontier` (`1/4 ~ 3/4` 통과): 전량 채택 (최종셋의 `~45~50%`)
  - `Anchor Replay` (`4/4` 전부 통과): 일반·산술·단문 균형 샘플링 (최종셋의 `~30%`)
  - `Surgical Minimal Diff` (`0/4` 실패 약점 + 반례 쌍): 최종셋의 `~20~25%` 상한 강제
- [ ] **반례(Counter-Example) 필수 슬롯 검증**:
  - `limit`("확인 불가/없음") 문항과 대칭되는 **희소 표(`-` 다수) + 1행 비영(nonzero) 존재** 반례(`Q11032` 방어용) 최소 할당량 충족 여부를 검사한다.
  - 표 상단 단위(`백만원`/`천원`) 함정 문항과 대칭되는 **표 상단 단위 ≠ 특정 행 단위(예: 주당이익 `원`, 비율 `%`)** 반례(`Q10696` 방어용) 최소 할당량 충족 여부를 검사한다.
- [ ] **스타일·분포 가드레일 자동 검사**: Surgical 수정본이 원본 `P0` 초안 길이의 `≤ 1.3×`이며, 전체 `v7` 학습셋 중앙값 `200~280자`, 볼드(`**`)·불릿 비율이 `P0` 원어민 분포에서 과도하게 이탈하지 않음을 리포트하고 위반 시 빌드를 실패시킨다.
- [ ] 단위 테스트 및 누수 검사(`Dev-1`/`Dev-2`/`Calib`/`Test` 교집합 0건)를 통과한다.

### US-003: Token-Level Mean Loss & Completion-Slice KL-Anchor 학습기 확장 (`train_eval.py`)
**Description:** 실험자로서, 기존 [train_eval.py](../train_eval.py)에 토큰 단위 정규화 손실과 추가 VRAM 부담이 없는 KL-Anchor 순수 SFT 옵션을 추가하고 싶다. 그래야 단답 거절 과대학습과 `P0` 원어민 능력 망각을 수학적으로 동시에 차단할 수 있다.

**Acceptance Criteria:**
- [ ] 설정 스키마에 `loss_reduction` (`"sample_mean"` | `"token_mean"`, 기본 하위호환 `"sample_mean"`)과 `kl_beta` (`float >= 0.0`, 기본 `0.0`), `kl_direction` (`"forward"` | `"reverse"`, 기본 `"forward"`) 파라미터를 추가한다.
- [ ] `token_mean` 모드에서 gradient accumulation 윈도우(`accum=8`) 내 유효 completion 토큰(`labels != -100`)의 총합으로 NLL 합계를 나누어 정규화한다 (짧은 응답과 긴 응답의 모든 completion 토큰이 동일한 단위 가중치를 가짐).
- [ ] `kl_beta > 0.0`일 때 `torch.no_grad()` + `model.disable_adapter()`로 기준(`P0`) 로짓을 계산하되, **유효 completion 토큰 위치만 인덱싱 슬라이싱**하여 `KL_tok`를 계산한다 (`max_seq_length=8192` 입력에서 L4 24GB VRAM OOM 미발생, 추가 로짓 텐서 메모리 `< 100MB`).
- [ ] 학습 스텝 로그(`train_metrics.json`)에 `ce_loss`, `kl_loss`, `total_loss`, `mean_completion_tokens`, `initial_ce_loss`를 분리 기록하여 `v5`/`v6`와 직접 비교 가능하게 한다.
- [ ] 기존 `v5`/`v6` 설정 파일(`kl_beta` 미지정)과의 100% 하위 호환성을 유지하고, 더미 토이 텐서 기반 단위 테스트(토큰 평균 수치 일치, `kl_beta=0` 동일성, `kl_beta>0` 양수 KL 및 gradient 전파 확인)를 통과한다.

### US-004: `v7` 3-arm KL × LR 학습 스윕 설정 및 Colab 러너 (`colab_v7_train_sweep_runner.ipynb`)
**Description:** 실험자로서, 확정된 `v7` 데이터셋 위에서 3개 실험군(`A1/A2/A3`)을 단일 Colab L4 세션(~2.8시간)으로 순차 학습·추론하고 결과를 자동 백업한 뒤 GPU를 해제하고 싶다.

**Acceptance Criteria:**
- [ ] `experimentals/u_10o0o/sft/pipeline/configs/` 아래 3개 설정 파일을 생성한다 (공통 Lock: `unsloth/Qwen3-14B-unsloth-bnb-4bit` `46105e24`, `P0`, `greedy`, `thinking=false`, `r=16`, `lora_alpha=16`, `all-linear`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `num_train_epochs=1`, `cosine`, `loss_reduction="token_mean"`):
  - `v7_sft_a1_rs_tok_b0_lr15e6.json`: `kl_beta=0.0`, `lr=1.5e-5` (순수 On-Policy + 스케일 + 토큰 Loss 기준)
  - `v7_sft_a2_rs_tok_b005_lr2e5.json`: `kl_beta=0.05`, `lr=2.0e-5` (주력 KL-Anchor)
  - `v7_sft_a3_rs_tok_b010_lr3e5.json`: `kl_beta=0.10`, `lr=3.0e-5` (강 KL-Anchor + 상향 LR)
- [ ] 각 arm 완료 직후 `Dev-1 (120)` greedy 추론(`predictions.jsonl`), 어댑터, 학습 메트릭을 Google Drive(`data/experiments/u_10o0o/u_10o0o_sft_v7_rs/runs/<run_id>/`)에 즉시 백업하고, 이미 완료된 arm은 재실행 시 자동 스킵(resume)한다.
- [ ] 노트북 마지막 셀에 완료 요약 출력 및 `runtime.unassign()` GPU 자동 해제를 포함한다.

### US-005: 2단계 블라인드 승격 판정 및 미개봉 `Dev-2 (60)` 최종 검증 워크플로
**Description:** 실험자로서, `v7` 3개 arm을 현 챔피언 `c5`와 동일배치 블라인드 A/B 채점하고, 1단계 게이트를 통과한 최상위 1개만 미개봉 `Dev-2 (60)`에서 `c5`와 1:1 최종 검증하여 객관적으로 챔피언 교체 여부를 결정하고 싶다.

**Acceptance Criteria:**
- [ ] 기존 [ab_compare.py](../ab_compare.py)를 재사용해 `v7_a1`, `v7_a2`, `v7_a3` 각각을 `c5`와 `Dev-1 (120)` 동일배치 블라인드 A/B 비교하고 통합 리포트(`v7_unified_ab_summary.md`)를 생성한다.
- [ ] **1단계 게이트(`Dev-1 120`)**를 모두 통과한 최상위 1개 arm만 선별한다:
  - `c5` 동일배치 대비 순이득(`net = fixed - broken`) **`+3` 이상**
  - `c5` 정답 보존율 **`≥ 95.0%`**
  - 일반 문항 `gen66 ≥ P0` (`47/66` 이상) 및 핵심 회귀 감시 문항(`Q11032`, `Q11741`, `Q10696`, `Q13822`) 회복 추이 기록
- [ ] **2단계 게이트(`Dev-2 60`, 미개봉 홀드아웃)**: 1단계 통과 arm이 존재할 때만 [dev2_holdout60_ids.json](../configs/dev2_holdout60_ids.json)에 대해 `c5`와 최상위 `v7` arm의 greedy 추론 및 1:1 블라인드 A/B 채점을 실행한다 (`Dev-2` 통과 시에만 [incumbent_baseline.json](../configs/incumbent_baseline.json) 갱신).
- [ ] 결과를 [report.md](../report.md)에 팀 표준 템플릿에 맞춰 기록한다.

---

## 4. Functional Requirements

- **FR-1 (데이터 무결성 및 누수 차단)**: 모든 롤아웃·학습 데이터 빌더는 `src/corpus.py`를 통해 로드된 `qa_train_dev_candidates.jsonl`만 사용하며, `qa_test_candidates.jsonl`, `qa_test_200.jsonl`, `configs/evaluation/v1/sets/test*.json`, `sft-test-200.json`, `Calibration`, `Dev-1 (120)`, `Dev-2 (60)`의 문항 ID 및 동일 문서 그룹을 코드 레벨 assert로 완전 배제해야 한다.
- **FR-2 (On-Policy 롤아웃 생성)**: `rollout_v7.py`는 `P0` 베이스 모델(`enable_thinking=False`)로 `1,200`문항 × `k=4` (`temperature=0.7`, `top_p=0.9`, `max_new_tokens=1024`)를 생성하고, 문항별 4개 응답과 메타데이터(`qid`, `group_id`, `stratum`, `context_len`, `char_lens`)를 25문항 단위 체크포인트로 JSONL 저장해야 한다.
- **FR-3 (2단계 검증 및 중복 제거)**: `build_v7_rs_sft.py`는 1단계 결정론적 필터(중복 제거, `<think>` 누출 차단, 길이 이상치 차단, `key.facts` 핵심 수치·단위 점검)로 후보를 압축한 뒤, 2단계 정밀 채점 결과(`fully_met`)가 확인된 응답만 On-Policy 학습 대상으로 채택해야 한다. 동일 문항에 복수 정답 궤적이 존재하면 **`P0` 원어민 길이에 가장 가깝고 간결하며 불필요한 마크다운이 적은 궤적 1개**를 선택한다.
- **FR-4 (최소 외과적 수정 및 반례 균형)**: `0/4` 실패 약점 및 반례 슬롯(`Q11032`형 희소표 비영 1행, `Q10696`형 행 단위 예외, `limit`, `%p`, `6k+`)의 Surgical 타깃은 외부 장문 작성이 아닌 **`P0` 자체 초안 기반 최소 diff 수정**으로 구성하며, 수정본 길이가 `P0` 초안의 `1.3×`를 초과하거나 전체 학습셋 중앙값이 `280자`를 초과하면 검증 경고/실패 처리해야 한다.
- **FR-5 (Token-Level Mean Loss)**: [train_eval.py](../train_eval.py)의 `token_mean` 모드는 gradient accumulation 윈도우 전체의 유효 completion 토큰 수 $N_{\text{tok}}$를 먼저 계산하거나 누적 가중치로 보정하여, $\mathcal{L}_{\text{CE}} = \frac{1}{N_{\text{tok}}} \sum_{b \in \text{accum}} \sum_{t \in \text{comp}(b)} -\log \pi_\theta(y_t \mid x, y_{<t})$를 정확히 구현해야 한다.
- **FR-6 (Completion-Slice KL-Anchor)**: `kl_beta > 0`일 때 [train_eval.py](../train_eval.py)는 `model.disable_adapter()` 컨텍스트에서 `torch.no_grad()`로 기준 로짓을 구하되 유효 completion 토큰 위치만 슬라이싱하여 토큰 평균 KL 손실 $\mathcal{L}_{\text{KL}}$을 계산하고, $\mathcal{L} = \mathcal{L}_{\text{CE}} + \beta \cdot \mathcal{L}_{\text{KL}}$로 역전파해야 한다.
- **FR-7 (단일 Colab 세션 순차 실행 및 자동 GPU 반납)**: 모든 Colab 실행은 동시 병렬 세션 없이 **단일 NVIDIA L4 세션에서 순차 실행**하며, 단계별 Google Drive 체크포인트·재개(resume) 저장을 수행하고 모든 단계 완료 직후 마지막 셀에서 `from google.colab import runtime; runtime.unassign()`으로 **GPU를 자동 반납**하여 컴퓨팅 유닛 낭비를 원천 차단해야 한다.
- **FR-8 (2단계 블라인드 승격 및 산출물 격리)**: 모든 대용량 산출물(롤아웃 JSONL, 어댑터, 예측, 채점 JSON)은 Git 제외 경로 `data/experiments/u_10o0o/u_10o0o_sft_v7_rs/`에만 저장하고, Git에는 코드·경량 `configs/`·고정 ID 목록·요약 [report.md](../report.md) 및 본 PRD만 추적한다.

---

## 5. Non-Goals (Out of Scope)

- **DPO / RPO / GRPO / PPO 등 선호·강화학습 후처리 금지**: 본 PRD 범위는 **100% 순수 SFT**로 엄격히 한정한다.
- **팀 공용 계층 수정 금지**: `src/`, `configs/`(루트), `scripts/`는 수정하지 않으며, 모든 코드·설정·노트북·테스트는 `experimentals/u_10o0o/sft/pipeline/` 내부에만 작성한다.
- **SFT 기준선 Lock 변경 금지**: 모델(`Qwen3-14B` 4-bit `46105e24`), `P0` 프롬프트, `greedy` 평가, `thinking=false`, `NVIDIA L4`, `batch_size=1`, `r <= 16` 조건을 변경하지 않는다.
- **14B `thinking=false` 구조적 천장 문항 강제 암기 금지**: 58행 수동 카운팅(`Q7317`), 대규모 임원 전수 나열(`Q7436`, `Q12857`), 13자리 정밀 나눗셈(`Q13403`) 등 비사고 14B의 물리적 한계 유형에 과도한 학습 슬롯을 낭비하지 않는다.
- **Test 풀 (`test.json`, `test-200.json`, `sft-test-200.json`) 접근 금지**: 최종 팀 공식 평가 시점 전까지 Test 풀은 절대 열람·추론하지 않는다.
- **다중 체크포인트 Model Soup 강제 포함 금지**: `v7`에서는 단일 순수 SFT 모델의 실력 돌파에 집중하며, 사후 병합은 `v7` 완료 후 필요 시 별도 후속 실험으로만 검토한다.

---

## 6. Design Considerations

- **기존 코드 최대 재사용**:
  - 데이터 격리·로드: `src/corpus.py`
  - 학습·추론 코어: [train_eval.py](../train_eval.py) 확장 (기존 `v5/v6` CLI·설정 호환 유지)
  - 스윕 오케스트레이터: [sweep_eval.py](../sweep_eval.py) 재사용
  - 동일배치 블라인드 A/B 집계·게이트 판정: [ab_compare.py](../ab_compare.py) 재사용
- **기존 실험 자산과의 연속성**:
  - `Dev-1 (120)` ID 목록: [dev_ids.json](../configs/dev_ids.json)
  - 미개봉 `Dev-2 (60)` ID 목록: [dev2_holdout60_ids.json](../configs/dev2_holdout60_ids.json)
  - 현행 챔피언 포인터: [incumbent_baseline.json](../configs/incumbent_baseline.json)
- **한국어 주석 규약**: `experimentals/u_10o0o/sft/pipeline/` 하위 모든 신규/수정 `.py` 파일의 docstring과 `#` 주석은 반드시 한국어로 작성한다 (`tests/test_repo_conventions.py` 자동 검사 대상).

---

## 7. Technical Considerations

- **Colab L4 (24GB VRAM) 메모리 안전성**:
  - `Qwen3-14B` 4-bit 가중치 약 `10~11GB`.
  - **세션 1 롤아웃 (`k=4`)**: `6k` 프롬프트 기준 `num_return_sequences=4` KV 캐시는 bf16 약 `3.9GB`로 24GB 이내 수용 가능하나, `>5,000` 토큰 프롬프트는 안전하게 `2×2` 배치로 자동 분할 생성하여 OOM을 원천 차단한다.
  - **세션 2 KL-Anchor 학습**: `8,192` 전체 시퀀스 로짓(`8192 × 151,936 × 4B ≈ 4.9GB`)을 복제하지 않고, **유효 completion 토큰 마스크(`~100~300` 토큰)만 추출해 로짓을 슬라이싱**하므로 추가 VRAM은 `~30~90MB` 수준이다.
- **Colab GPU 단일 세션 순차 운영 원칙 및 시간 예산**:
  - **동시 다중 세션 금지**: 항상 **단일 NVIDIA L4 세션 1개만 순차 실행**하며, 모든 Colab 노트북은 Google Drive 체크포인트·재개(resume) 저장 후 마지막 셀에서 `runtime.unassign()`으로 **GPU를 자동 반납**한다.
  - **1회차 실행 (롤아웃 전용)**: `1,200`문항 × `k=4` → 약 **2.0~2.5시간** 실행 → Drive 저장 확인 후 **GPU 즉시 반납** (25문항 체크포인트 저장으로 중단 시 이어 돌리기 가능).
  - **중간 로컬 단계 (GPU `0`, 유휴 과금 없음)**: 1단계 규칙 필터 + 2단계 정밀 판정 + Surgical 최소 외과적 수정 조립 + 분포/누수 검증.
  - **2회차 실행 (3-arm 학습 스윕)**: `~1,000`건 × 1 epoch(`accum=8`, `~125` 스텝) + `Dev-1 (120)` 추론 × 3 arms (`A1` ~47분, `A2` ~62분, `A3` ~62분) → 단일 노트북 내 순차 약 **2.8~3.0시간** 실행 → Drive 저장 확인 후 **GPU 즉시 반납**.
  - **3회차 실행 (조건부 `Dev-2 60` 검증)**: 1단계 게이트 통과 시에만 실행 (`c5` + 최상위 `v7` 60문항 추론, 약 **15분** → 완료 후 **GPU 즉시 반납**).
- **Forward KL vs Reverse KL 수치 안정성**:
  - `F.kl_div(log_p_theta, p_ref, reduction="none", log_target=False)` 형태의 **Forward KL (`KL(π_ref || π_θ)`)**을 기본값으로 채택해 `P0`가 높은 확률을 부여하는 정답·산술 토큰의 확률 붕괴(망각)를 직접 억제하며, `float32` 캐스팅으로 `bf16` 언더플로를 방지한다.
- **Token-Level Mean Loss 구현 정밀도**:
  - gradient accumulation 윈도우(`accum=8`)를 묶어서 먼저 각 샘플의 completion 토큰 수 합 $N_{\text{tok}}$을 산출한 뒤, 개별 샘플의 completion 토큰 NLL 합계를 $N_{\text{tok}}$으로 나누어 `.backward()` 호출하면 `batch_size=1` 제약 하에서도 정확한 토큰 평균 gradient를 얻을 수 있다.

---

## 8. Success Metrics

| 지표 | 현 챔피언 (`c5`) | `v7` 1단계 통과 기준 (`Dev-1 120`) | `v7` 최종 목표 (`Dev-1` / `Dev-2`) |
| :--- | :---: | :---: | :---: |
| **Dev-1 (120) 동일배치 순이득** | 기준 (`74.2` 평균 / `76` 최고) | **`c5` 대비 `net >= +3`** | `78~82 / 120` (`65.0~68.3%`) |
| **`c5` 정답 보존율 (Retention)** | `100%` | **`>= 95.0%`** | `>= 96.0%` |
| **일반 문항 (`gen66`)** | `48/66` (`P0 47/66`) | **`>= 47/66` (`P0` 이상)** | `>= 49/66` |
| **초기 학습 CE Loss** | `0.8443` (`v6_a1: 1.2364`) | **`<= 0.50`** (원어민 분포 정합 확인) | `0.25~0.45` |
| **핵심 회귀 문항 회복 (`Q11032`, `Q11741`, `Q10696`, `Q13822`)** | `Q11032` 0/11, `Q13822` 3/11 | 회귀 문항 순개선 (`+2` 이상 회복) | `Q11032`·`Q10696`·`Q11741` 동시 통과 |
| **미개봉 `Dev-2 (60)` 1:1 블라인드** | 미측정 (2단계 시 동시 평가) | 1단계 통과 arm 1개만 진입 | **`c5` 대비 순이득 `>= +2` & 보존율 `>= 93%`** |
| **저장소 무결성 테스트** | `40/40`, `9/9`, `13,315 OK` | 전 항목 `100% PASS` | 전 항목 `100% PASS` |

---

## 9. Open Questions

*(5단계 `/grill-me` 인터뷰로 핵심 아키텍처·데이터·알고리즘·승격 정책은 모두 확정되었으며, 구현 단계에서 확인하면 되는 실무 세부 항목만 남김)*

1. **세션 1 `1,200`문항 계층 추출의 정확한 버킷 비율**: `6k+` 장문, `limit`/근거한계, 표·단위·계산, 희소표/행예외 반례 후보, 일반 풀 각각의 정확한 할당 비율(예: `250 / 200 / 250 / 150 / 350`)은 안전 `train-dev` 풀(`6,730`문항)의 실제 태그/길이 분포를 스크립트로 전수 스캔한 뒤 확정한다.
2. **2단계 정밀 판정 운영 방식**: 1단계 필터 통과분(`~900~1,100`건)은 기존 블라인드 채점과 동일하게 청크 병렬 서브에이전트 판정으로 처리할지, 혹은 `expected_answer` 완전일치 단답은 결정론적 자동 통과시켜 판정량을 `~500~600`건으로 더 압축할지 구현 착수 시 확정한다.
3. **Surgical 최소 외과적 수정(`~200~250`건) 생성 주체**: `0/4` 실패 문항 중 `key.facts` 기반으로 `P0` 초안에서 틀린 1~2문장만 고치는 최소 diff 패치를 로컬 반자동 검증 스크립트 + 에이전트 검수로 생성할 때, 길이 초과(`>1.3×`) 시 자동 재압축 루프를 둘지 결정한다.
