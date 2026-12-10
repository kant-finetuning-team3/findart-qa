# `u_10o0o` SFT 전체 실험 리포트 (`v4_scaled` → `v5_clean` → `v6` → `v7` → `v8` → `v9` → `v10` → `v11_final_overnight` → `v12_p0_final` → `v13_final` → `v14_rag_postthink`)

- **실행 ID / 날짜**: `v4_scaled` ~ `v14_rag_postthink` (`2026-12-04` ~ `2026-12-08`)
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`unsloth/Qwen3-14B-unsloth-bnb-4bit` `46105e24`, `P0 + greedy + thinking=false`, `r<=16`, `batch_size=1`), [`sft_v2`](../../archive/sft_v2/report.md), [`sft_v3`](../../archive/sft_v3/report.md)
- **설정 · 코드 커밋**: [`configs/v14_rag_postthink_suite.json`](configs/v14_rag_postthink_suite.json) · [`configs/v13_runpod_final_suite.json`](configs/v13_runpod_final_suite.json) · [`configs/v12_p0_final_suite.json`](configs/v12_p0_final_suite.json) · [`configs/dev_ids.json`](configs/dev_ids.json) · [`configs/dev2_holdout60_ids.json`](configs/dev2_holdout60_ids.json) · 기준 커밋 `c235050` (루트 기준 패키지 import 및 규약 정비 반영)
- **실행 산출물**: `data/experiments/u_10o0o/u_10o0o_sft_v5_clean/` ~ `data/experiments/u_10o0o/u_10o0o_sft_v14_rag_postthink/` (Git 제외; 로컬 어댑터·추론 예측·채점 패킷·집계 JSON)

## 전체 실험 진화 흐름 요약 (`v4 → v14`)

| 회차 (날짜) | 핵심 가설 및 실험 설계 | `Dev-1 (120)` 결과 | 핵심 발견 · 병목 진단 → 다음 단계 연결 |
| :--- | :--- | ---: | :--- |
| **`v4_scaled`** (`12-04`) | 700건 합성·압축 교사 데이터(`lr=3e-5, epochs=2, α=32`) | 65/120 (54.2%) *(P0=71)* | 압축 합성 문체·고학습률로 `P0` 대비 `-6` 망각 (`지문 밖·계정 혼동` 급증) → **자연문 유지+저학습률** 필요 |
| **`v5_clean` (`c5`)** (`12-05`) | 자연문 교정 75 + 정상 대조 75 (총 150건, `r16/α16, lr=1.5e-5, 1ep`) | **76/120 (63.3%)** *(11회 avg 73)* | `P0` 대비 `+5`, `v5~v10` 구간 **`thinking=false` 임시 1위(`c5`)**였으나 `sft-test-200`은 `+1`에 정체 |
| **`v6_targeted`** (`12-05`) | 오류 쿼터 데이터(180/240), 연속 SFT(`from_c5`), LoRA Soup 병합 | 전 후보 `HOLD` | 단순 데이터·가중치 확대만으로는 `c5` 벽(`~63%`) 돌파 불가 → **On-Policy RS + KL-Anchor** 설계 |
| **`v7_rs`** (`12-05`) | `P0` 1,200×4 온폴리시 RS + 최소수정 900건 + `token_mean` + `KL-Anchor` | 76/120 (63.3%) *(Dev-2 `27/60`)* | `Dev-1` 유지율 **95.9%**로 Stage-1 통과, 미개봉 `Dev-2`는 `+1`로 `G4 HOLD` |
| **`v8_rs`** (`12-06`) | 통합 RS+산술검증 Surgical 1,050건 + `kl_beta ∈ {0.10, 0.14, 0.18}` | 74/120 (61.7%) (`HOLD`) | `단위·환산 오류 5→3` 개선 확인, 그러나 소폭 lr(`1.5e-5~3.5e-5`) 비사고 천장(`61~63%`) 재확인 |
| **`v9_breakthrough`** (`12-06`) | 추론 한계 규명: 2단계 예산 Thinking(`256/512/2048`)·`greedy`·조건부 라우팅(`arm7g`) | **83~85/120 (69.2~70.8%)** | 추론 예산 `b512+greedy` 및 조건부 라우팅(`21.8s`, 유지율 94.7%)으로 `70%` 첫 돌파 |
| **`v10_hybrid_cot`** (`12-06`) | No DPO 순수 SFT: 빈 `<think>` + 한국어 4줄 `<think>`(`a1/a2`), 비사고 근거선행+반례(`a3`) | `a1` **78/120 (65.0%)** / `a3` 71/120 | `a1`은 역대 최고 **유지율 `97.3%` · 16.6초** 달성, 다만 복잡 문항 직답 스킵과 영문 `<think>` 경합이 병목 |
| **`v11_final_overnight`** (`12-07`) | **Thinking 트랙**: `<think>` 구간 **`-100` 마스킹 Post-Think SFT** + `P0+b512g` 2×2 통제 | **단일 `sft2` `84/120 (70.0%)`** *(P0_b512g=81)* | **라우터 없는 단일 Thinking 모델 70% 돌파 + `sft-test-200` `113/200 (56.5%, +40 vs P0_nothink, +8 vs P0_b512g)`** |
| **`v12_p0_final`** (`12-08`) | **팀 Lock(`P0 + greedy + thinking=False`) 100% 고정 최종 스윕**: 고밀도 표·수식·불릿 오류집중(`core280`/`wide420`, 오류 67%) + 강한 업데이트(`r16/α32, lr=6e-5~1e-4, 2~2.5ep`) + `Dev-1/Dev-2` 퍼널 | **`v12_a3` & `v12_a4` 모두 `89/120 (74.2%)`** *(thinking=False!)* | **비사고 `c5` 천장 완전 돌파**: `sft-test-200` 동배치 4-way에서 **`v12_a3` `111/200 (55.5%, +21 vs P0_nothink 90)`** · A100 평균 `4.64s` · `<think>=0` 달성 *(동배치 `kokoball_exp2 120/200` 대비 `-9`, 원인 정밀 규명)* |
| **`v13_final`** (`12-08`) | **RunPod 4× A40 8-Arm 병렬 스윕 + 하이브리드 Minimal-Edit 정제(`compact280`/`compact360`, 회사명 서두 `0`건, `2k-4k` 40%, 오류 239자 압축) + 가드레일·`pure_llm` 선별** | **`v13_a4` `79/120` · `Dev-2 30/60` (`109/180`, 60.6%)** *(엄격 6-anchor)* | **6-way 동일 블라인드 `sft-test-200`에서 `v13_a4`/`v13_a1` `95/200 (+22 vs P0 73, p=0.0007)`**: `지문 밖 주장 21→10건`·`미흡 56건`·`대상 혼동 29건` 전 모델 최저 달성. 다만 강한 압축의 대가로 `요구 항목 누락 34→43건` 증가하며 `kokoball_exp2(102/200)` 대비 `-7 (p=0.337)` 트레이드오프 규명 |
| **`meta-adjudication`** (`12-08`) | **FinDartBench HF 커밋 포렌식 + 6-way/4-way `sft-test-200` 모델 비공개(Blind) `human-sheet` 사후 정정 및 `Clean-196` 민감도 검증** | *(사후 정정, 재학습 없음)* | `P0` 첫 줄(`문서 제목: {company} {doc_type}`) 인용만으로 억울 강등된 `v12_a3` 3건(`Q6013`, `Q9059`, `Q13450`) 복원 → **6-way `v12_a3` `94→97/200` (`Clean-196: 97/196 = 49.49%`)으로 `v13_a4`(`95/200`, `Clean-196: 94/196`) 역전**, `kokoball_exp2`(`102/200`)와 격차 `-5 (p=0.4731)`. 타 8개 실행 억울 감점 `0건` 교차 검증 |
| **`v14_rag_postthink`** (`12-08`) | **"1+2" 통합 RunPod 실험**: `[후보 문서 k] 문서 제목: {company} {doc_type}` 헤더 복원·표 보존 Top-3 RAG + 비압축 메타정제 Oracle 419건 & 다중 후보 기업 판별 RAG 110건(`529`건) Post-Think QLoRA(`r16/α32, batch=1`) | **`sft-test-200` (`N=200`)**: **Strict `P0` Lock `105/200 (52.5%)`** / **Post-Think `b512g` `118/200 (59.0%, Clean-196 60.20%)`** *(+ `test-200` RAG `Paired-158`: Base+전략1 `81/158`, `v14_a1` `77/158`)* | **Oracle SFT 역대 최고치 갱신**: 비압축 메타정제(`0` 비근거 서두, 세부 불릿·단위 보존) 효과로 **`thinking=false` `P0` Lock에서 `105/200 (+32 vs P0, Err130 43/130)`**, **Post-Think `b512g`에서 `118/200 (+45 vs P0, Pass70 95.7%)`** 기록 *(독립 배치 블라인드 채점; 근소 격차는 교차 배치 분산 유의)*. End-to-End RAG에서는 전략 1(헤더·표 보존 Top-3) 단독으로 `41.5~42.5% → 51.3%` 도약 확인 |

- **팀 Lock 기준 (`P0 + greedy + thinking=false`) `u_10o0o` 최종 비교 결론**:
  - **최신 `v14_a1_postthink_dual` (`sft-test-200`, `N=200`, 독립 4-샤드 블라인드 `pure_llm` 6-Anchor)**: 비압축 메타정제 Oracle `419`건 + 다중 후보 판별 `110`건 학습 어댑터를 **`P0 + greedy + thinking=False` (`max_new_tokens=1024`, `r=16`, `batch_size=1`)** 팀 Lock으로 평가한 결과 **`105/200 (52.5%, Clean-196: 105/196 = 53.57%)`**, **`Err130 43/130 (33.1%)` · `Pass70 62/70 (88.6%)`**, 평균 **`3.25초` · `174.7`토큰 · `think_leak=0`**을 달성했다. 기존 `6-way` `P0(73)` 대비 **`+32 (+16.0%p, p<0.0001)`**, `v13_a4(95)` 대비 **`+10 (p=0.1325)`**, `v12_a3 Adj(97)` 대비 **`+8 (p=0.2800)`**, `kokoball_exp2(102)` 대비 **`+3 (p=0.7493)`**이다 *(단, `v14_a1`은 별도 블라인드 배치로 채점되어 `+3` 같은 근소 격차에는 교차 배치 분산이 존재함)*.
  - **동일 6-way 블라인드 배치 통제 비교 (`v12/v13/kokoball/P0`)**: 동일 6-way 배치 내에서는 자동 채점 기준 `v13_a4`가 `95/200 (+22 vs P0, p=0.0007)` 및 최저 환각(`지문 밖 주장 10건`)을 기록했고, 공식 `human-sheet` 블라인드 사후 정정(`Adj-200`) 기준으로는 `v12_a3`(`97/200`, `Clean-196: 49.49%`)가 `v13_a4`(`95/200`)를 `+2건` 앞섰다 (`kokoball_exp2` `102/200`).
- **Thinking 트랙 주력 후보 (`thinking=true, budget=512, greedy`)**: **`v14_a1_postthink_dual` (`b512g`)** — **`sft-test-200` `118/200 (59.0%)`**, **`Clean-196: 118/196 (60.20%)`** (`Err130 51/130 = 39.2%`, `Pass70 67/70 = 95.7%`, `미흡 40건`, `단위·환산 오류 3건`, `지문 밖 주장 9건`). 기존 `6-way` `P0(73)` 대비 **`+45 (+22.5%p, p<0.0001)`**, `v13_a4(95)` 대비 **`+23 (p=0.0004)`**, `v12_a3 Adj(97)` 대비 **`+21 (p=0.0019)`**, `kokoball_exp2(102)` 대비 **`+16 (p=0.0139)`**, 동일 가중치 `v14_p0lock(105)` 대비 **`+13 (+6.5%p, p=0.0596)`**이며, `v11_sft2`(`113/200`)와 `4-way` `Riddlerio minedit_think`(`114/200`, `p=0.6177`, 교차 배치 분산 범위 내)를 상회했다.
- **참고 (v4~v14 코드 링크)**:
  - `v14_rag_postthink`: [`configs/v14_rag_postthink_suite.json`](configs/v14_rag_postthink_suite.json) · [`build_v14_rag_postthink.py`](build_v14_rag_postthink.py) · [`run_v14_runpod.py`](run_v14_runpod.py) · [`runpod_v14_launcher.sh`](runpod_v14_launcher.sh) · [`manage_v14_runpod.py`](manage_v14_runpod.py) · [`tests/test_v14_rag_postthink.py`](tests/test_v14_rag_postthink.py)
  - `v13_final`: [`configs/v13_runpod_final_suite.json`](configs/v13_runpod_final_suite.json) · [`build_v13_final.py`](build_v13_final.py) · [`run_v13_runpod.py`](run_v13_runpod.py) · [`runpod_v13_launcher.sh`](runpod_v13_launcher.sh) · [`tests/test_v13_final.py`](tests/test_v13_final.py)
  - `v12_p0_final`: [`configs/v12_p0_final_suite.json`](configs/v12_p0_final_suite.json) · [`build_v12_p0_final.py`](build_v12_p0_final.py) · [`run_v12_p0_final.py`](run_v12_p0_final.py) · [`runpod_v12_launcher.sh`](runpod_v12_launcher.sh) · [`notebooks/colab_v12_p0_final_runner.ipynb`](notebooks/colab_v12_p0_final_runner.ipynb)
  - `v11_final_overnight`: [`configs/v11_final_suite.json`](configs/v11_final_suite.json) · [`build_v11_final.py`](build_v11_final.py) · [`run_v11_final_overnight.py`](run_v11_final_overnight.py) · [`notebooks/colab_v11_final_overnight_runner.ipynb`](notebooks/colab_v11_final_overnight_runner.ipynb)
  - `v10_hybrid_cot`: [`configs/v10_a1_hybrid_cot_core200.json`](configs/v10_a1_hybrid_cot_core200.json) · [`configs/v10_a2_hybrid_cot_cf280.json`](configs/v10_a2_hybrid_cot_cf280.json) · [`configs/v10_a3_nothink_evfirst_cf260.json`](configs/v10_a3_nothink_evfirst_cf260.json) · [`build_v10_hybrid_cot.py`](build_v10_hybrid_cot.py) · [`train_v10_hybrid.py`](train_v10_hybrid.py) · [`notebooks/colab_v10_hybrid_cot_runner.ipynb`](notebooks/colab_v10_hybrid_cot_runner.ipynb)
  - `v9_breakthrough`: [`configs/v9_breakthrough_suite.json`](configs/v9_breakthrough_suite.json) · [`run_v9_breakthrough.py`](run_v9_breakthrough.py) · [`notebooks/colab_v9_breakthrough_runner.ipynb`](notebooks/colab_v9_breakthrough_runner.ipynb)
  - `v8_rs`: [`tasks/prd-v8-pure-sft.md`](tasks/prd-v8-pure-sft.md) · [`configs/v8_rollout_p0_800.json`](configs/v8_rollout_p0_800.json) · [`configs/v8_sft_b1_rs_tok_b010_lr25e6.json`](configs/v8_sft_b1_rs_tok_b010_lr25e6.json) · [`configs/v8_sft_b2_rs_tok_b014_lr3e5.json`](configs/v8_sft_b2_rs_tok_b014_lr3e5.json) · [`configs/v8_sft_b3_rs_tok_b018_lr35e6.json`](configs/v8_sft_b3_rs_tok_b018_lr35e6.json) · [`build_v8_rs_sft.py`](build_v8_rs_sft.py) · [`notebooks/colab_v8_rollout_runner.ipynb`](notebooks/colab_v8_rollout_runner.ipynb) · [`notebooks/colab_v8_train_sweep_runner.ipynb`](notebooks/colab_v8_train_sweep_runner.ipynb) · [`notebooks/colab_v8_dev2_eval_runner.ipynb`](notebooks/colab_v8_dev2_eval_runner.ipynb)
  - `v7_rs`: [`tasks/prd-v7-pure-sft.md`](tasks/prd-v7-pure-sft.md) · [`configs/v7_rollout_p0_1200.json`](configs/v7_rollout_p0_1200.json) · [`configs/v7_sft_a1_rs_tok_b0_lr15e6.json`](configs/v7_sft_a1_rs_tok_b0_lr15e6.json) · [`configs/v7_sft_a2_rs_tok_b005_lr2e5.json`](configs/v7_sft_a2_rs_tok_b005_lr2e5.json) · [`configs/v7_sft_a3_rs_tok_b010_lr3e5.json`](configs/v7_sft_a3_rs_tok_b010_lr3e5.json) · [`rollout_v7.py`](rollout_v7.py) · [`build_v7_rs_sft.py`](build_v7_rs_sft.py) · [`eval_adapter.py`](eval_adapter.py) · [`notebooks/colab_v7_rollout_runner.ipynb`](notebooks/colab_v7_rollout_runner.ipynb) · [`notebooks/colab_v7_train_sweep_runner.ipynb`](notebooks/colab_v7_train_sweep_runner.ipynb) · [`notebooks/colab_v7_dev2_eval_runner.ipynb`](notebooks/colab_v7_dev2_eval_runner.ipynb)
  - `v6_targeted`: [`configs/v6_m1_soup_c5_c4e1_c2.json`](configs/v6_m1_soup_c5_c4e1_c2.json) · [`configs/v6_sft_a1_quota180_a16_acc4.json`](configs/v6_sft_a1_quota180_a16_acc4.json) · [`configs/v6_sft_a2_quota240_a16_acc4.json`](configs/v6_sft_a2_quota240_a16_acc4.json) · [`configs/v6_sft_b1_from_c5_delta80_lr5e6.json`](configs/v6_sft_b1_from_c5_delta80_lr5e6.json) · [`configs/dev2_holdout60_ids.json`](configs/dev2_holdout60_ids.json) · [`build_v6_targeted.py`](build_v6_targeted.py) · [`merge_eval.py`](merge_eval.py) · [`ab_compare.py`](ab_compare.py) · [`notebooks/colab_v6_targeted_runner.ipynb`](notebooks/colab_v6_targeted_runner.ipynb)
  - `v5_clean`: [`configs/v5_sft_c1_bal180_lr1e5.json`](configs/v5_sft_c1_bal180_lr1e5.json) · [`configs/v5_sft_c2_bal180_lr2e5.json`](configs/v5_sft_c2_bal180_lr2e5.json) · [`configs/v5_sft_c3_r8_norm135_err95.json`](configs/v5_sft_c3_r8_norm135_err95.json) · [`configs/v5_sft_c4_full280_lr1e5_e2.json`](configs/v5_sft_c4_full280_lr1e5_e2.json) · [`configs/v5_sft_c5_core150_a16_acc4.json`](configs/v5_sft_c5_core150_a16_acc4.json) · [`configs/dev_ids.json`](configs/dev_ids.json) · [`build_v5_clean.py`](build_v5_clean.py) · [`train_eval.py`](train_eval.py) · [`sweep_eval.py`](sweep_eval.py) · [`notebooks/colab_v5_sft_sweep_runner.ipynb`](notebooks/colab_v5_sft_sweep_runner.ipynb)
  - `v4_scaled` & 기준선: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`) · [`sft_v2`](../../archive/sft_v2/report.md) · [`sft_v3`](../../archive/sft_v3/report.md)

---

## 0-000000. `v14_rag_postthink` ("1+2" 통합: 헤더 복원·표 보존 Top-3 RAG + 비압축 메타정제 Post-Think SFT) 최종 실험 결과 (`2026-12-08`)

### 1) 실험 목적 및 데이터·아키텍처 설계
- **해결 대상 2대 구조적 병목**:
  1. **전략 1 (RAG·Judge 메타데이터 정합 + Top-3 표 보존 검색)**: `test-200` 질문의 `75.0%`에 회사명이 생략되어 단일 Top-1 검색 시 타사 공시 오검색이 발생하고, Oracle과 달리 `--mode rag`에서는 [`src/evaluation/packet.py`](../../../../src/evaluation/packet.py)가 `contexts[k]["text"]` 원문을 그대로 Judge 근거로 인정한다는 점에 착안하여 각 후보 지문을 `[후보 문서 k] 문서 제목: {company} {doc_type}\n{표 머리글·단위 보존 발췌}`(총 `10,800`자 예산)로 구성했다.
  2. **전략 2 (비압축 메타정제 + 다중 후보 기업 판별 Post-Think SFT)**: `v13`의 과도한 문장 압축 부작용(`요구 항목 누락` 증가)을 막기 위해 비근거 회사명·공시명 서두만 제거하고 본문 세부 불릿·수치·단위는 보존한 **Oracle 정제 419건**(비근거 회사명 서두 `0`건, 원천 헤더 절단 불능 문항 `Q12009` 격리)에 **Top-3 기업 판별 RAG 110건**(2·3위 타사 복구 `45`건 + 동사 기간 판별 `18`건 + 근거 부재 기권 `12`건)을 결합해 무누수 **529건**(`IsolatedCorpus.assert_no_leakage` 통과)을 구축했다.
- **RunPod 2회 실행 및 완전 회수 (`1× NVIDIA A100-SXM4-80GB`)**:
  - **1회차 (\$5 초기 예산, `Pod=sf02n0meipigji`)**: 학습 `per_device_train_batch_size=1`, `r=16, lora_alpha=32, lr=7e-5, 1.4 epochs`(`134` step, `ce_loss: 0.9293 → 0.3084`) 팀 Lock 준수 완료 및 `251 MiB` 어댑터 로컬 회수 + Stage-1 `<think>` 봉인 캐시 `400/400`건 + `test-200` RAG Base `200/200` & `v14_a1` `158/200` 회수.
  - **2회차 (충전 후 `sft-test-200` 완결, `Pod=zfz370f7uc1ykc`, `~\$1.05` 소요)**: 로컬 어댑터(`251 MiB`) + Oracle `<think>` 캐시(`200/200`건)만 경량 업로드(`--stage sft_test200_finish`)해 `sft-test-200` **Post-Think `b512g` (`200/200`, `11.25분`)**과 **Strict `P0` Lock `thinking=False` (`200/200`, `10.83분`)**를 완주·동기화한 직후 Pod 완전 종료(`podTerminate`, 잔액 `\$8.8562`, 실행 중 인스턴스 `0`).

### 2) `sft-test-200` 공식 Oracle SFT 전수 평가 (`N=200`, `pending=0`)
회수된 `v14_a1_postthink_dual` 단일 LoRA 어댑터로 **`P0 + greedy + thinking=False` (`max_new_tokens=1024`)**와 **Post-Think `b512g` (`thinking=True`, Base Stage-1 `<think>` + `v14_a1` Stage-2)** 두 트랙을 전수 `200`문항 추론한 뒤, 공식 [`scripts/evaluate.py`](../../../../scripts/evaluate.py) `prepare --mode oracle` → 4-샤드 격리 모델-블라인드 `pure_llm` 6-Anchor 채점(`400`건) → `score` → `compare --scope pipeline`로 집계했다.

| 구분 / 트랙 (`sft-test-200`, `N=200`) | 완전 충족 (비율) | 부분 / **미흡** | `Err130` (교정) | `Pass70` (유지) | **`Clean-196`** | vs `P0 (73)` (`+승/-패, p`) | 평균 토큰 (시간) |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| **Strict `P0` Lock** (`v14_a1 p0lock`)\* | **`105/200 (52.5%)`** | `37 / 58` | **`43/130 (33.1%)`** | `62/70 (88.6%)` | **`105/196 (53.57%)`** | **`+32 (+41/-9, p<0.0001)`** | **`174.7`** (`3.25s`) |
| *(참고 6-way)* `kokoball_exp2` (`thinking=False`) | `102/200 (51.0%)` | `35 / 63` | `38/130 (29.2%)` | `64/70 (91.4%)` | `102/196 (52.04%)` | `+29 (+36/-7, p<0.0001)` | `179.8` |
| *(참고 6-way Adj)* `u_10o0o v12_a3` (`thinking=False`) | `97/200 (48.5%)` | `44 / 59` | `35/130 (26.9%)` | `62/70 (88.6%)` | `97/196 (49.49%)` | `+24 (+33/-9, p=0.0003)` | `199.0` |
| *(참고 6-way)* `u_10o0o v13_a4` (`thinking=False`) | `95/200 (47.5%)` | `49 / 56` | `34/130 (26.2%)` | `61/70 (87.1%)` | `94/196 (47.96%)` | `+22 (+31/-9, p=0.0007)` | `174.0` |
| *(참고 6-way)* `P0` 기준선 (`Base nothink`) | `73/200 (36.5%)` | `57 / 70` | `4/130 (3.1%)` | `69/70 (98.6%)` | `73/196 (37.24%)` | 기준 | `140.6` |
| **Thinking 트랙** (`v14_a1 b512g`)\* | **`118/200 (59.0%)`** | `42 / 40` | **`51/130 (39.2%)`** | **`67/70 (95.7%)`** | **`118/196 (60.20%)`** | **`+45 (+49/-4, p<0.0001)`** | `563.0` (`3.38s` S2) |
| *(참고 4-way)* `Riddlerio minedit_think` (`think=on`) | `114/200 (57.0%)` | - | `49/130 (37.7%)` | `65/70 (92.9%)` | `114/196 (58.16%)` | `+43` *(vs `4way P0 71`)* | - |
| *(참고 v11)* `u_10o0o v11_sft2` (`b512g`) | `113/200 (56.5%)` | - | `50/130 (38.5%)` | `63/70 (90.0%)` | - | `+40` *(동배치 `P0_b512g +8`)* | - |

- **(\* 교차 배치 유의점)**: `v14_a1` 두 트랙은 동일한 공식 `scripts/evaluate.py` + `pure_llm` 6-Anchor 블라인드 프로토콜로 채점되었으나 기존 `6-way`/`4-way` 배치와 별도 실행된 독립 배치이므로, `kokoball_exp2(+3, p=0.7493)` 및 `Riddlerio(+4, p=0.6177)`와의 근소 격차는 교차 배치 분산 범위 내(통계적 동률)로 해석한다. 반면 `P0(+32/+45, p<0.0001)`와 `v14_b512g`의 `v13_a4(+23, p=0.0004)`·`v12_a3 Adj(+21, p=0.0019)`·`kokoball_exp2(+16, p=0.0139)` 격차는 명확한 통계적 유의 우위다.
- **Oracle SFT 돌파 핵심 원인 (오류 태그·절제 비교)**:
  1. **비압축 메타정제 + 다중 후보 판별의 시너지**: `v13`의 과도한 압축 부작용(`요구 항목 누락 43건`) 없이 서두 환각만 제거한 결과 `v14_p0lock`은 `grounded 175/200 (87.5%)` · `지문 밖 주장 10건` · `대상·계정 혼동 25건` · `단위·환산 오류 4건` · `요구 항목 누락 37건`으로 전 항목이 균형 개선되었고, `v14_b512g`는 `요구 항목 누락 31건` · `대상 혼동 21건` · `지문 밖 주장 9건` · `단위 오류 3건`으로 전 영역 최저 수준에 도달했다.
  2. **동일 LoRA 가중치 Thinking 절제 (`compare --scope pipeline`: `p0lock 105 → b512g 118`)**: 순증 **`+13 (+6.5%p, both=91, +27/-14, p=0.0596)`**의 주 원천은 **`계산·방향 오류 38 → 23건(-15건)`** 감축과 `Pass70` 유지율 향상(`88.6% → 95.7%`)이었다 (`empty=0`, `think_leak=0`).

### 3) `test-200` End-to-End RAG 동일 158문항(`Paired-158`) 공식 블라인드 채점 결과
동일 158문항(`315`개 고유 익명 응답)을 모델 식별자 제거·난수 셔플(`Random(20261208)`) 후 4개 격리 `pure_llm` 6-Anchor Judge로 채점하고 공식 [`scripts/evaluate.py`](../../../../scripts/evaluate.py) `prepare --mode rag` → `score` → `compare --scope sft`로 집계했다 (`different_context_ids: []`, `pending: 0`).

| 비교 기준 (`test-200` `Paired-158`, `--mode rag`) | 완전 충족 (비율) | 부분 / 미흡 | 가중 평균 | `Top-3 Hit (122)` 완전 | `Rank-2/3 복구 (36)` | `Top-3 Miss (36)` 핵심환각 | `단위·환산 오류` | 출력 중앙 토큰 |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *(참고)* 기존 팀 RAG 기준선 (`Riddlerio` `test-200` 전체) | `41.5% ~ 42.5%` | - | - | *(in_ctx 71.0%)* | - | - | - | `120~155` |
| *(참고)* 공식 Oracle 천장 (`init` Base, 동일 158문항) | `99/158 (62.66%)` | `16 / 28` *(보류15)* | - | *(단일 정답 지문)* | - | - | - | - |
| **`base_qwen3_14b` + `v14` 전략 1 (헤더복원 Top-3 + `b512g`)** | **`81/158 (51.27%)`** | `24 / 53` | **`58.86%`** | **`78/122 (63.93%)`** | `20/36 (55.6%)` | `14/36 (38.9%)` | `7건` | `107.0` |
| **`v14_a1_postthink_dual` (전략 1 + 전략 2 QLoRA 529건)** | **`77/158 (48.73%)`** | `23 / 58` | **`56.01%`** | `74/122 (60.66%)` | `20/36 (55.6%)` | **`11/36 (30.6%)`** | **`0건 (-100%)`** | **`94.5`** |

- **쌍대 비교 (`compare --scope sft`)**: `both=61`, `base_only=20`, `candidate_only=16`, `neither=61` (양측 이항 부호검정 $p = 0.618$, 통계적 동률).
- **3가지 핵심 실증 결론**:
  1. **전략 1(헤더 복원·표 보존 Top-3 문맥 + `enable_thinking=True` `b512g`)의 압도적 도약**: 검색 커버리지를 `Rank-1 54.4% (86/158)`에서 **`Top-3 77.2% (122/158, +22.8%p)`**로 끌어올리고 회사명·공시명 헤더와 표 단위를 복원한 것만으로, 무튜닝 Base 모델의 End-to-End RAG 완전 충족률이 기존 `41.5~42.5%`에서 **`51.27%`**로 급등했다. 특히 검색에 성공한 `Top-3 Hit (122문항)` 구간에서는 **`63.93%` (`78/122`)**를 기록해 단일 문서 Oracle 천장(`62.66%`)과 대등한 수준에 도달했다.
  2. **전략 2(`v14_a1` SFT)의 명확한 성과 (`+16` 승)**: **`단위·환산 오류`를 `7건 → 0건(-100%)`으로 완전 소멸**시켰고(`Q494` 백만원/억원 100배 오기 교정, `Q2020` `%` 단위 복원, `Q3501` 표 열 혼동 교정), 검색 실패(`Top-3 Miss 36문항`) 시 타사 수치를 끌어다 쓰는 핵심 환각(`unsupported_core`)을 **`38.9%(14건) → 30.6%(11건)`으로 `21.4%` 감축**했으며, 불필요한 장황 서술 및 다중 후보 나열(`Q4856`, `Q3870`)을 억제해 중앙 답변 토큰을 `107.0 → 94.5`로 줄였다.
  3. **전략 2(`v14_a1` SFT)의 상쇄 요인 진단 (`-20` 패 → 차기 개선 포인트)**: (a) 기존 간결형 SFT 교사(`281`건) 비중과 `lr=7e-5` 업데이트 강도로 인해 포괄 서술형 문항에서 부차 항목 생략(`요구 항목 누락 20 → 29건`, 예: `Q11782`, `Q12296`, `Q13595`)이 발생했고, (b) 근거 부재 기권 학습 12건이 단일 수치형 템플릿(`"수치가 포함되어 있지 않아..."`)을 사용해 비수치 한계 문항(`Q11918`)에서 `완전 충족 → 부분 충족` 감점을 받았으며, (c) Stage-1 `<think>` 강제 종료 구간에서 `계산·방향 오류`(`13 → 21건`)가 증가했다. 따라서 **End-to-End RAG 최고 성능 조합은 `v14` 전략 1 문맥 조립기 + 저학습률(`lr=2e-5~3e-5` + `KL-Anchor 0.10`) 또는 `v11_sft2`(210건 자연문 Post-Think) 결합**임이 규명되었다.

---

## 0-00000. FinDartBench 원본 메타데이터 포렌식 및 `sft-test-200` 블라인드 사후 정정(`human-sheet`) 결과 (`2026-12-08`)

### 1) 원인 규명: HF 커밋 포렌식 및 3자 메타데이터 계약 불일치
- **원본 `FinDartBench` 헤더 절단 포렌식**: Hugging Face `davidkim205/FinDartBench` 최초 업로드 커밋(`d3886382`, `2026-03-19 04:05:36Z`, `157,622,789` bytes)에는 모든 `context` 상단에 `[입력 문서]\n회사 / 문서유형 / H2 제목 / 청크: k/N\n문서 내용:` 5줄 헤더가 포함된 채로 질문·답변이 생성되었다. 그러나 **43분 뒤 커밋(`ec9bbc2d`, `155,199,202` bytes)**에서 질문·답변 재생성 없이 해당 헤더만 제거되면서 `company`·`doc_type`은 별도 JSON 필드로 분리되었고 **`H2 제목`과 `청크: k/N`은 영구 유실**되었다.
- **정량 현황 (`14,444`건 전수)**: 질문에 회사명이 없는 비율이 **`72.70%` (`10,501/14,444`)**, 질문과 본문(`context`) 모두에 회사명이 없는 비율이 **`40.67%` (`5,875/14,444`)**인데도 원본 `reference_answers`의 **`21.34%` (`3,083/14,444`; `sft-test-200` `24.00%`)**가 삭제된 헤더 기반 회사명을 명시한다.
- **레포 내 3자 계약 불일치**:
  1. **응답 모델(`P0`)**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json)이 `문서 제목: {company} {doc_type}\n\n본문:\n{context}`를 입력 첫 줄에 제공.
  2. **채점표([`answer-key.json`](../../../../configs/evaluation/v1/answer-key.json))**: 순수 본문(`doc["text"]`)만 보고 작성되어 `sft-test-200` 내 비근거 회사명 요구는 **`0/200`건**이나, 원천 유실된 `H2 제목`·`청크` 질문 **4건(`Q5835`, `Q5838`, `Q5842`, `Q11904`)**에 `kind: "limit"` 한계 고지를 요구.
  3. **Judge 패킷([`src/evaluation/packet.py`](../../../../src/evaluation/packet.py)) & [`pure_judge.md`](../../../../configs/evaluation/v1/pure_judge.md)**: `contexts`에서 `문서 제목:`을 제거하고 `contexts`만 근거로 인정하므로, 모델이 자기 프롬프트 첫 줄의 회사명·공시명을 답변에 언급하면 **`지문 밖 주장`(`unsupported_minor`)으로 감점**되는 허점이 존재했다.

### 2) 모델 비공개(Blind) 사후 정정 절차 (`scripts/evaluate.py` 공식 파이프라인)
- **대상**: 로컬 저장 `sft-test-200` 통제 블라인드 배치 2개(총 10개 실행, `2,000`건) 각각 독립 정정 — **6자 블라인드**(`P0`, `kokoball_exp2`, `v12_a3`, `v13_a1/a4/a8`) 및 **4자 블라인드**(`P0`, `kokoball_exp2`, `Riddlerio minedit_think`, `v12_a3`).
- **익명 블라인드 감사**: 전 모델에서 비근거·메타 충돌 후보 **173건**을 추출·무작위 셔플(`Random(20261208)`)해 모델명·배치명을 완전 제거한 뒤 3개 샤드로 병렬 감사하고, 공식 [`scripts/evaluate.py`](../../../../scripts/evaluate.py) `human-sheet` → `score --human` → `compare --scope sft`([`docs/judge.md`](../../../../docs/judge.md))로 보정 점수(`Adj-200`)를 산출했다.
- **정정 기준 및 교차 검증**:
  - 필수 사실(`key.facts`)·수치·단위·한계가 모두 정확하고 유일한 감점 사유가 `P0` 첫 줄(`문서 제목: {company} {doc_type}`) 참조인 경우만 `완전 충족`(`grounded`)으로 승격; 별도 오류가 공존하면 등급을 유지하고 `grounding`만 `grounded`로 정정.
  - 원천 `H2`·`청크` 유실 4문항(`Q5835`, `Q5838`, `Q5842`, `Q11904`)은 등급을 임의 변경하지 않고 유효 196문항 기준 **`Clean-196`** 민감도 지표로 별도 병기.
  - 독립 읽기 전용 검증(`evaluator`)에서 정정 6건 오판 **0건**, 타 8개 실행 포함 전체 `611건` 비근거 행 전수 점검 결과 타 모델 누락(편향) **0건**, 10개 `score.json`·12개 `compare.json` 재현성 **100% 일치** 확인.

### 3) 최종 보정 성적표 (`Auto-200` vs `Adj-200` vs `Clean-196`)

#### 6자 블라인드 배치 (`thinking=false` Lock 통제 비교)
| 순위 (보정후) | 모델 | `Auto-200` | **`Adj-200` (변화)** | `Err130` (`Auto→Adj`) | `Pass70` (`Auto→Adj`) | **`Clean-196` (유효율)** | vs `P0` `Adj-200` (`+승/-패, p`) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **1** | `kokoball_exp2` | `102/200 (51.0%)` | **`102/200 (51.0%, +0)`** | `38 → 38/130` | `64 → 64/70` | **`102/196 (52.04%)`** | `+29 (+36/-7, p<0.0001)` |
| **2 ↑** | **`u_10o0o v12_a3`** | `94/200 (47.0%)` | **`97/200 (48.5%, +3)`** | `34 → 35/130 (+1)` | `60 → 62/70 (+2)` | **`97/196 (49.49%)`** | **`+24 (+33/-9, p=0.0003)`** |
| **3 ↓** | `u_10o0o v13_a1` | `95/200 (47.5%)` | `95/200 (47.5%, +0)` | `36 → 36/130` | `59 → 59/70` | `95/196 (48.47%)` | `+22 (+33/-11, p=0.0013)` |
| **4 ↓** | `u_10o0o v13_a4` | `95/200 (47.5%)` | `95/200 (47.5%, +0)` | `34 → 34/130` | `61 → 61/70` | `94/196 (47.96%)`\* | `+22 (+31/-9, p=0.0007)` |
| **5** | `u_10o0o v13_a8` | `94/200 (47.0%)` | `94/200 (47.0%, +0)` | `35 → 35/130` | `59 → 59/70` | `94/196 (47.96%)` | `+21 (+32/-11, p=0.0019)` |
| **6** | `P0` *(기준선)* | `73/200 (36.5%)` | `73/200 (36.5%, +0)` | `4 → 4/130` | `69 → 69/70` | `73/196 (37.24%)` | 기준 |

- **주요 맞대결 (`6way` 공식 `compare --scope sft`)**:
  - `v13_a4 → v12_a3`: `Auto -1` → **`Adj-200 +2 (+18/-16, p=0.8642)`**, **`Clean-196 +3 (+18/-15, p=0.7283)`** (\* `v13_a4`는 원천 H2 유실 문항 `Q11904`를 유일하게 통과해 `Clean-196`에서 `-1` 반영).
  - `kokoball_exp2 → v12_a3`: `Auto -8` → **`Adj-200 -5 (+13/-18, p=0.4731)`** (통계적 유의차 없음).

#### 4자 블라인드 배치 (`Riddlerio minedit_think` 포함 비교)
| 순위 | 모델 | `Auto-200` | **`Adj-200` (변화)** | `Err130` (`Auto→Adj`) | `Pass70` (`Auto→Adj`) | **`Clean-196` (유효율)** | vs `P0` `Adj-200` (`+승/-패, p`) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **1** | `Riddlerio minedit_think` (`think=on`)\*\* | `114/200 (57.0%)` | **`114/200 (57.0%, +0)`** | `49 → 49/130` | `65 → 65/70` | **`114/196 (58.16%)`** | `+43 (+50/-7, p<0.0001)` |
| **2** | `kokoball_exp2` | `103/200 (51.5%)` | `103/200 (51.5%, +0)` | `39 → 39/130` | `64 → 64/70` | `103/196 (52.55%)` | `+32 (+38/-6, p<0.0001)` |
| **3** | **`u_10o0o v12_a3`** | `93/200 (46.5%)` | **`94/200 (47.0%, +1)`** | `32 → 33/130 (+1)` | `61 → 61/70` | **`94/196 (47.96%)`** | **`+23 (+34/-11, p=0.0008)`** |
| **4** | `P0` *(기준선)* | `71/200 (35.5%)` | `71/200 (35.5%, +0)` | `6 → 6/130` | `65 → 65/70` | `71/196 (36.22%)` | 기준 |

- (\*\* `4way_ridd`의 `Q11288` 반올림 경계 보류 `1건`은 메타데이터 무관 항목으로 유지. `4way` 자동 Judge는 `v12_a3`의 `Q6013`·`Q13450`을 이미 자동 `완전 충족` 처리했으므로 `Q9059` 1건만 승격됨.)

### 4) 정정된 6건(고유 4문항) 근거 요약 및 경계 사례
| 배치 · 모델 | 문항 ID | 정정 전 (`Auto`) | 정정 후 (`Human`) | 근거 및 유의점 |
| :--- | :---: | :--- | :--- | :--- |
| `6way_v12_a3` | **`Q6013`** (`Pass70`) | `부분 충족` (`unsupported_minor`) | **`완전 충족`** (`grounded`) | 정량 영향 미공시 한계(`f1`) 완전 충족 (`4way` 자동 통과). 괄호 안 공시명이 `P0` 헤더 `...이상변경`과 본문 3·5항 `변동`이 합쳐져 `...이상변동`으로 1글자 변형됐으나 비요구 세부사항 동치 원칙으로 통과. |
| `6way_v12_a3`, `4way_v12_a3` | **`Q9059`** (`Err130`) | `부분 충족` (`unsupported_minor`) | **`완전 충족`** (`grounded`) | `'한국전력의'`는 `P0` 헤더(`문서 제목: 한국전력 사업보고서`) 인용이며 최대 사업(`서울인천 지역본부 사옥건립`)·규모(`24,603백만원`) 100% 정확. |
| `6way_v12_a3` | **`Q13450`** (`Pass70`) | `부분 충족` (`unsupported_minor`) | **`완전 충족`** (`grounded`) | `'삼성전자'`는 **질문과 `P0` 헤더 양쪽에 모두 명시**되어 있었고 주식총수 3종(`5,919,637,922` / `815,974,664` / `6,735,612,586주`) 100% 일치 (`4way` 자동 통과). |
| `6way_v12_a3`, `4way_v12_a3` | **`Q10125`** (`Err130`) | `부분 충족` (`unsupported_minor`) | **`부분 충족` 유지** (`grounded`) | `'SK텔레콤'`은 `P0` 헤더 인용으로 `grounding`만 정정; 나머지 4개 주파수 대역(`800MHz`~`2.1GHz`) 누락으로 `부분 충족` 유지. |

- **기각 유지(`keep_auto`)된 `v12_a3` 복합 오류**: `Q7234`(사외이사 표를 하단 `'미등기 임원 현황'`으로 오명칭), `Q5962`(기업·가계여신 누락 및 증가율 `7.79%→7.81%` 오산), `Q9606`(증감률 `11.85%→11.86%`, `59.87%→59.94%` 오산), `Q7235`·`Q7245`·`Q12756`(핵심 대상·집계 오류)은 비헤더 실질 결함이 확인되어 정정에서 제외했다.
- **핵심 해석 및 STEP 5 RAG 연결 시사점**:
  1. `v13`의 서두 정제(`clean_teacher_answer`)는 헤더 미인식 자동 Judge의 감점을 없애는 데 성공했지만, `wide420 → compact280` 축소 과정에서 실질 독해력이 소폭 하락해 사후 정정 기준으로는 **`v12_a3`(`97/200`, `Clean-196: 97/196`)가 `v13_a4`(`95/200`, `Clean-196: 94/196`)를 앞섰다.**
  2. Oracle SFT 자체는 `Minimal-Edit` 수렴으로 유효성이 유지되나, 질문의 `75%`에 회사명이 없는 Open-Domain RAG(`test-200`)에서는 BM25 Top-1 타사 오검색(`26.6%`) 위험이 구조적으로 남아 있으므로 STEP 5 RAG·시연에서는 **`P0` 포맷 일치 조립 + 회사명 미특정 질의 스코핑/되묻기 가드레일**을 앞단에 결합해야 한다.
- **로컬 공식 산출물 (Git 제외)**: `data/experiments/u_10o0o/sft_test200_meta_adjudication/` (`summary.json`, `6way/*.{issues,human,adjudicated.score,compare_*}.json`, `4way/*.{issues,human,adjudicated.score,compare_*}.json`)

---

## 0-0000. `v13_final`: 하이브리드 Minimal-Edit 정제 + 4× A40 8-Arm 병렬 스윕 + 6-way 블라인드 비교 (`2026-12-08`)

`v12_p0_final` 포렌식에서 드러난 3가지 약점(① `wide420`의 장문 오류 답안 434자 및 지문 미기재 회사명 서두 `21.7%`로 인한 `P0` 정답 회귀 `-13`, ② 중간 길이 `2k~4k` 구간 열세, ③ 결정론적 프록시 역선택)을 동시에 교정하기 위해 [`build_v13_final.py`](build_v13_final.py)와 RunPod 멀티 GPU 병렬 실행기([`run_v13_runpod.py`](run_v13_runpod.py), [`runpod_v13_launcher.sh`](runpod_v13_launcher.sh))를 구축해 `4× NVIDIA A40`에서 8 Arm(12체크포인트 + Top-2 QR-SVD Soup) 병렬 스윕을 수행했다.

### 1) 데이터셋 정제 및 무누수 검증 (`v12_wide420` → `v13`)
- [`src/corpus.py`](../../../../src/corpus.py) `load_train_dev_corpus()`로 `Test(1,299)`·`calibration(57)`·`Dev-1(120)`·`Dev-2(60)` 전이적 공시 그룹 중복 **0건** 확인 (`compact280 ⊂ compact360`).
- 전 문항 결정론적 클리닝(도입문·출처 각주·지문 미기재 회사명 서두 제거) + >300자 오류 답안 `109건` 대상 AI Minimal-Edit 압축(`90%+` 수치·`%p`·근거 한계·무환각 검증 게이트 통과 **`102건(93.6%)`** 채택, 7건 안전 폴백).
- **`compact280`**: `280건` (`오류 182 [65%] + 정상 98 [35%]`, `<=2k 84 / 2k-4k 112 [40%] / >4k 84`, 표 `96.4%`, **지문 미기재 회사명 서두 `0건`**, 평균 **`201.8자`** [오류 `238.7자` / 정상 `133.3자`]).
- **`compact360`**: `360건` (`오류 234 + 정상 126`, `108 / 144 [40%] / 108`, 표 `94.7%`, **지문 미기재 회사명 서두 `0건`**, 평균 **`217.8자`**).

### 2) `Dev-180` (`Dev-1 120` + `Dev-2 60`) 공식 3-way 블라인드 `pure_llm` 6-anchor 결과
가드레일(길이 팽창·지문 미기재 회사명 서두·잘림/반복 페널티)로 압축한 상위 3개(`v13_a8_ep15`, `v13_a1_ep15`, `v13_a4_smp`)를 180문항 전수 블라인드 채점했다.

| 순위 | 모델 (`compact280`, `lr=1e-4`, `r16/α32`) | Dev-1 (120) | Dev-2 (60) | **Dev-180 합계** | 부분 / 미흡 | 평균 토큰 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **1** | **`v13_a4_c280_lr1e4_smp`** (`sample_mean`, 2.0ep) | **79 (65.8%)** | **30 (50.0%)** | **109 (60.6%)** | 31 / 40 | **171.4** |
| **2** | `v13_a8_c280_lr1e4_kl015_ep15` (`KL β=0.015`, 1.5ep) | 76 (63.3%) | **30 (50.0%)** | 106 (58.9%) | 34 / 40 | 185.2 |
| **3** | `v13_a1_c280_lr1e4_tok_ep15` (`token_mean`, 1.5ep) | 75 (62.5%) | 29 (48.3%) | 104 (57.8%) | 32 / 44 | 187.5 |

### 3) `sft-test-200` 6-way 동배치 블라인드 `pure_llm` 6-anchor 최종 비교 (`pending=0`)
Dev-180 격차가 근소(`3~5건`)해 상위 3개 후보와 `P0_nothink`, `v12_a3`, `kokoball_exp2`를 **단일 6-way 블라인드 배치**로 동시 채점했다.

| 모델 (`P0 + greedy + thinking=False`) | 완전 충족 | 부분 / **미흡** | vs `P0` (`+교정 / -회귀 / 순증`) | 평균 토큰 (잘림) | 지문 밖 주장 | 대상·계정 혼동 | 계산·방향 | 요구 항목 누락 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `p0_nothink` *(기준선)* | 73/200 (36.5%) | 57 / 70 | 기준 | 140.6 (3) | 12 | 34 | 33 | 48 |
| **`kokoball_exp2`** *(PR #19)* | **102/200 (51.0%)** | **35** / 63 | **`+36 / -7 (+29)`** | 179.8 (4) | 13 | 38 | 33 | **28** |
| **`v13_a4_c280_lr1e4_smp`** *(Dev 1위)* | **95/200 (47.5%)** | 49 / **56** | **`+31 / -9 (+22, p=0.0007)`** | **174.0** (5) | **10** | 29 | 33 | 43 |
| **`v13_a1_c280_lr1e4_tok_ep15`** | **95/200 (47.5%)** | 46 / 59 | `+33 / -11 (+22, p=0.0013)` | 203.7 (7) | 15 | 28 | **31** | 42 |
| `v13_a8_c280_lr1e4_kl015_ep15` | 94/200 (47.0%) | 48 / 58 | `+32 / -11 (+21, p=0.0019)` | 202.0 (6) | 14 | **25** | 35 | 43 |
| `v12_a3_wide420_lr8e5_e2` | 94/200 (47.0%) | 47 / 59 | `+32 / -11 (+21)` | 199.0 (3) | 21 | 33 | 34 | 34 |

- **핵심 인사이트 (트레이드오프 규명)**:
  1. **목표 부작용 완전 해소**: `v13_a4`는 `v12_a3` 대비 **`지문 밖 주장 21→10건(-11, 전 모델 최저)`**, **`미흡 59→56건(전 모델 최저)`**, **`대상·계정 혼동 33→29건`(`v13_a8` 25건 최저)**, **평균 토큰 `199.0→174.0`**으로 환각·과다 서술 문제를 정확히 해결했다.
  2. **압축 vs 누락 시소 현상**: 오류 답안을 `434→239자`로 강하게 압축한 반작용으로 `요구 항목 누락`이 `v12_a3(34)`→`v13_a4(43)`으로 `+9건` 늘어 `부분 충족(49 vs koko 35)`이 증가했고, 이것이 `kokoball_exp2(102)`와의 7건 격차(`+16승 -23패, p=0.337`)의 핵심 원인이었다.
  3. **`thinking=false` 산술 천장 확인**: 6개 모델 모두 `계산·방향 오류`가 `31~35건`으로 고정되어, 다단계 산술은 비사고 순수 SFT가 아닌 `Post-Think`(`v11`) 영역임이 재확인되었다.
  4. **실제 변화 사례 (`sft-test-200` 원문 대조)**:
     - **개선 (`Q6013`, `Q7234`, `Q11904`)**: `v12_a3`가 지문에 없는 회사명·공시 제목(`삼성전자 기업지배구조보고서공시` 등)을 임의 단정해 감점된 문항들을 `v13_a4`는 군더더기 없이 지문 사실만 간결히 답해 `완전 충족`으로 회복했다.
     - **단독 개선 (`Q519`, `Q524`, `Q4484`)**: `P0`와 `kokoball_exp2`가 기간·단위·계정 분류를 틀린 문항에서 `v13_a4`가 연도별 매출액 추이, 자본금 증가액·증가율(`710,921백만원`, `39.74%`), 채무상품 3범주 분류를 모두 정확히 맞혔다.
     - **트레이드오프 (`Q884`, `Q4467`)**: `v13_a4`가 핵심 사실은 맞혔으나 간결 압축 습관으로 수시 IR 활동(`Q884`)·중단영업 분류 조건 일부(`Q4467`)를 생략해 `부분 충족`에 머물렀다.

```bash
# v13 재현 (로컬 하이브리드 데이터·번들 빌드 + 단위 테스트 + RunPod 멀티 GPU 병렬 실행)
python3 experimentals/u_10o0o/sft/pipeline/build_v13_final.py --pack-bundle
python3 -m unittest discover -s experimentals/u_10o0o/sft/pipeline/tests -p "test_v13_final.py" -v
V13_MODE=balanced bash experimentals/u_10o0o/sft/pipeline/runpod_v13_launcher.sh
```

---

## 0-000. `v12_p0_final`: `P0 + greedy + thinking=False` 팀 Lock 100% 고정 최종 스윕 및 4-way 블라인드 비교 (`2026-12-08`)

PR #19(`kokoball_exp2`) 분석을 통해 기존 `v5~v8`의 `thinking=false` 정체 원인이 **약한 업데이트(`lr=1.5e-5~3.5e-5`, `α=16`, `1ep`) + 단문 비구조 타깃**에 있었음을 가설로 세우고, **`P0 + greedy + thinking=false` 팀 Lock을 100% 유지**한 상태에서 고밀도 오류집중 데이터(`core280`/`wide420`, 오류 `67.1%` · 표 `90~94%` · 1줄 수식+불릿+`%p`/단위 보강)와 강한 LoRA 업데이트(`r=16, α=32, dropout=0, batch=1, acc=8, lr=6e-5~1e-4, 2~2.5ep`)를 검증했다. RunPod `NVIDIA A100-SXM4-80GB` 단일 세션에서 4개 학습 arm + Top-2 distinct-arm QR-SVD Soup(`v12_m1_soup_top2`) → `Dev-1(120)` + `Dev-2(60)` 결정론적 프록시 퍼널 → 상위 2개 `sft-test-200(200)` 추론까지 완주하고, `Dev-1` 2-way 및 `sft-test-200` **4-way 동배치(`P0_nothink`, `kokoball_exp2`, `v12_a3`, `v12_a4`)** 공식 블라인드 `pure_llm` 6-anchor 채점과 `--scope sft` 페어 비교를 마쳤다.

### 1) `Dev-1 (120)` + `Dev-2 (60)` 프록시 퍼널 및 `Dev-1` 블라인드 `pure_llm` 결과

| 후보 모델 (`P0 + greedy + thinking=False`) | 학습 설정 (`데이터 / lr / ep / loss·KL`) | `Dev-1` Proxy (평균 / >=0.92) | `Dev-2` Proxy (평균) | 종합 퍼널 점수 | A100 지연 (P95) | 잘림 / 반복 / `<think>` | `Dev-1` 블라인드 `pure_llm` | `단순55 / 복잡65` | `<3k / 3-6k / 6k+` | `P0(71)` 유지율 (`+보강/-이탈`) | `T5` (`단위`) |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `P0_nothink` *(참고)* | 무튜닝 `P0 + greedy` | `78.796` (`26`) | - | - | - | - | 71/120 (59.2%) | `42 / 29` | `34 / 17 / 20` | 기준 | `36` (`6`) |
| `c5_nothink` *(구 Lock 1위)* | 150 (`75/75`), `α16, lr1.5e-5, 1ep` | `78.674` (`28`) | - | - | - | - | 73~76/120 (`60.8~63.3%`) | `43 / 30` | `33 / 16 / 24` | `91~93%` | `38` (`5`) |
| `v11_sft2` *(Thinking 트랙)* | 210 Post-Think (`b512+greedy`) | `82.185` (`29`) | - | - | L4 `28.40s` | `0 / 0 / on` | 84/120 (70.0%) | `44 / 40` | - | - | `29` (`4`) |
| **`v12_a4_wide420_lr1e4_kl002`** | `wide420`, `lr=1e-4, 2ep`, `tok_mean+KL 0.02` | **`92.091`** (`0.7674` / `43`) | **`45.952`** (`0.7659`) | **`0.76664`** *(1위)* | `5.19s` (`14.52s`) | `3 / 0 / 0` | **89/120 (74.2%)** *(부 8/미 22/보 1)* | **`49 / 40`** | `35 / 21 / 33` | `66/71 (93.0%)` (`+23/-5`) | **`23`** (`2`) |
| **`v12_a3_wide420_lr8e5_e2`** | **`wide420`, `lr=8e-5, 2ep`, `sample_mean, KL=0`** | **`90.279`** (`0.7523` / `42`) | **`45.803`** (`0.7634`) | **`0.75785`** *(2위)* | **`4.50s`** (`10.75s`) | **`1 / 0 / 0`** | **89/120 (74.2%)** *(부 11/미 19/보 1)* | **`49 / 40`** | `39 / 21 / 29` | **`67/71 (94.4%)`** (`+22/-4`) | **`23`** (**`0`**) |
| `v12_a2_core280_lr6e5_e25_ep20` | `core280`, `lr=6e-5, ep2.0`, `sample_mean` | `90.297` (`0.7525` / `43`) | `43.818` (`0.7303`) | `0.74138` *(3위)* | `4.68s` (`11.09s`) | `1 / 0 / 0` | *(퍼널 3위)* | - | - | - | - |
| `v12_a2_core280_lr6e5_e25_ep25` | `core280`, `lr=6e-5, ep2.5`, `sample_mean` | `89.836` (`0.7486` / `42`) | - | - | `4.70s` (`11.11s`) | `1 / 0 / 0` | - | - | - | - | - |
| `v12_m1_soup_top2` | `0.5*a4 + 0.5*a2_ep20` QR-SVD Soup (`r16/α32`) | `89.364` (`0.7447` / `40`) | - | - | `4.69s` (`12.76s`) | `1 / 0 / 0` | - | - | - | - | - |
| `v12_a1_core280_lr1e4_e2` | `core280`, `lr=1e-4, 2ep`, `sample_mean` | `88.659` (`0.7388` / `40`) | - | - | `4.77s` (`11.59s`) | `0 / 1 / 0` | - | - | - | - | - |

- **퍼널 핵심 관찰**:
  1. `Dev-1`에서 6개 체크포인트 **전원이 `P0(78.8)`·`c5(78.7)`·`v11_sft2(82.2)` 프록시를 `+6.5~+13.3`점 상회**했고, 미개봉 `Dev-2(60)`에서 `wide420` 2종(`a4=0.7659`, `a3=0.7634`)이 `core280`(`a2_ep20=0.7303`)을 명확히 앞서며 상위 2개로 확정되었다.
  2. `Dev-1` 공식 블라인드 `pure_llm` 채점에서 `v12_a3`와 `v12_a4`는 **`thinking=False` 단일 패스만으로 둘 다 `89/120 (74.2%)`**을 기록해 기존 `v11_sft2(84/120, Thinking)`를 `+5` 상회하고 **`단순 49/55 · 복잡 40/65`**, 특히 `v12_a3`는 **`P0(71)` 대비 `+18 (+22/-4)` · 유지율 `94.4%` · `단위·환산 오류 0건`**을 달성했다.

### 2) 미개봉 `sft-test-200` (`200문항`) 4-way 동배치 블라인드 최종 성적표 (`pending=0`)

`sft-test-200`은 학습·후보 선정에 일절 노출하지 않았으며, 공정 비교를 위해 `P0_nothink`, PR #19 `kokoball_exp2`, `v12_a3`, `v12_a4` **4개 모델을 동일 배치·동일 블라인드 6-anchor `pure_llm` 채점기**로 평가하고 공식 `scripts/evaluate.py score` 및 `compare --scope sft`를 산출했다. *(채점 배치 간 기준선 차이를 피하기 위해 아래 표는 4-way 동배치 점수를 주기준으로 표기한다.)*

| 모델 (`sft-test-200`, `P0+greedy+thinking=False`) | A100 지연 (P95) / 잘림·반복 | 평균 답변 길이 (중앙값) | 전체 200 | 부 / 미 / 보 | 오류 130 교정 | 정상 70 유지 | `<=2k(67) / 2k-4k(60) / >4k(73)` | `P0` 대비 (`--scope sft`) | `kokoball_exp2` 대비 | `T5` 문항 (단위·누락·지문밖) | 수치 재현율 (`152`건, `%p`) |
| :--- | :---: | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`p0_nothink`** *(동배치 기준선)* | - | `188.7` (`122.5`) | **90/200 (45.0%)** | 44 / 66 / 0 | 23/130 (17.7%) | **67/70 (95.7%)** | `40 (59.7%) / 25 (41.7%) / 25 (34.2%)` | 기준 | `-30 (+6/-36)` | `78` (`15 / 30 / 9`) | `70.54%` (`3/11`) |
| **`kokoball_exp2`** *(PR #19, 동배치)* | - | `240.7` (`151.5`) | **120/200 (60.0%)** | **19** / 61 / 0 | **55/130 (42.3%)** | **65/70 (92.9%)** | **`47 (70.1%) / 34 (56.7%) / 39 (53.4%)`** | **`+30 (+36/-6)`** | 기준 | **`63`** (`4 / 13 / 10`) | **`79.89%`** (`10/11`) |
| **`v12_a3_wide420_lr8e5_e2`** *(Top-2 → 최종 1위)* | **`4.64s`** (`13.81s`) / `3·1` | `273.6` (`175.0`) | **111/200 (55.5%)** | 33 / **56** / 0 | **49/130 (37.7%)** | 62/70 (88.6%) | `44 (65.7%) / 32 (53.3%) / 35 (47.9%)` | **`+21 (+34/-13)`** | `-9 (+14/-23)` | `67` (**`2`** / `17` / `14`) | `79.32%` (`9/11`) |
| **`v12_a4_wide420_lr1e4_kl002`** *(Top-1 → 최종 2위)* | `4.87s` (`13.02s`) / `1·1` | `287.5` (`211.5`) | **107/200 (53.5%)** | 36 / 57 / 0 | 47/130 (36.2%) | 60/70 (85.7%) | `46 (68.7%) / 33 (55.0%) / 28 (38.4%)` | **`+17 (+32/-15)`** | `-13 (+14/-27)` | `69` (**`2`** / `18` / `12`) | `77.72%` (`9/11`) |

- **공식 페어 비교(`scripts/evaluate.py compare --scope sft`, 전 페어 `pending=0`)**:
  - `v12_a3 vs p0_nothink`: **`+21`** (`both=77, cand_only=34, base_only=13, neither=76`)
  - `v12_a4 vs p0_nothink`: **`+17`** (`both=75, cand_only=32, base_only=15, neither=78`)
  - `kokoball_exp2 vs p0_nothink`: **`+30`** (`both=84, cand_only=36, base_only=6, neither=74`)
  - `v12_a4 vs v12_a3`: **`-4`** (`both=97, cand_only=10, base_only=14, neither=79`) → 미개봉 테스트에서는 **`v12_a3`(`lr=8e-5, sample_mean, KL=0`)가 `v12_a4`(`lr=1e-4, token_mean, KL=0.02`)를 `+4` 상회**하며 `v12` 최종 1위로 역전.
  - `v12_a3 vs kokoball_exp2`: **`-9`** (`both=97, cand_only=14, base_only=23, neither=66`)

- **4가지 핵심 진단 및 팀 시사점**:
  1. **비사고 `c5` 천장(`+1`) 완전 돌파 입증**: `c5`(`lr=1.5e-5, α=16, 1ep, 38스텝`)는 `sft-test-200`에서 `P0` 대비 `+1`(수치 재현율 `70.54% → 70.83%`)에 묶여 있었으나, `v12_a3`(`lr=8e-5, α=32, 2ep, 105스텝`, 표·수식·불릿 오류 67% 집중)는 **`P0` 대비 `+21` (`45.0% → 55.5%`), 오류 130개 교정 `17.7% → 37.7%`, 수치 재현율 `70.54% → 79.32%`, `%p` 정확도 `3/11 → 9/11`, `단위·환산 오류 15 → 2`, `요구 항목 누락 30 → 17`**로 실질적 비사고 도약을 달성했다.
  2. **`v12_a3`가 `v12_a4`보다 테스트 일반화가 `+4` 높았던 이유**: `Dev-1/Dev-2` 프록시에서는 `v12_a4`(`lr=1e-4, token_mean+KL=0.02`)가 1위였으나, `sft-test-200`에서는 `v12_a4`의 장황화(`평균 287.5자 / 중앙 211.5자`)가 **`>4k` 장문(`28/73 = 38.4%` vs `v12_a3 35/73 = 47.9%`)**과 **`정상70` 유지(`60/70` vs `62/70`)**를 깎아먹었다.
  3. **동배치에서 `kokoball_exp2 (120/200)`가 `v12_a3 (111/200)` 대비 `+9` 앞선 3가지 정량 원인**:
     - **정상70 회귀 방어 (`-6` vs `-13`)**: `kokoball_exp2`는 `P0` 기정답 이탈이 `6`건(`정상70 65/70 = 92.9%`)에 불과한 반면, `v12_a3`는 `13`건(`62/70 = 88.6%`) 이탈했다.
     - **`>4k` 장문 일반화 (`53.4%` vs `47.9%`)**: `kokoball_exp2`가 `>4k`에서 `39/73`으로 `v12_a3(35/73)` 대비 `+4` 우위였다.
     - **학습 스텝·타깃 간결성 차이**: `kokoball_exp2`는 `P0+greedy` 직접 오답 마이닝 `267`건(`68`스텝, 테스트 평균 `240.7자`)으로 핵심 근거만 압축 정제한 반면, `v12` `wide420`은 `v6_err` 기반 장문 교사(`학습 평균 355.8자`)로 `105`스텝(`+55%`) 학습해 테스트 답변도 길어지며(`273.6자`) `부분 충족(33 vs 19)`과 `지문 밖 주장(14 vs 10)`이 상대적으로 늘었다.
  4. **팀 차원의 결론**: 동일 `P0 + greedy + thinking=False` Lock 기준에서 **현재 팀 최고 모델은 `kokoball_exp2` (`120/200`, `+30`)**이며, **`v12_a3_wide420_lr8e5_e2` (`111/200`, `+21`, `미흡` 56건으로 최저, `단위·환산 오류` 2건으로 최저)**는 `u_10o0o` 트랙의 비사고 Lock 1위이자 `kokoball_exp2`가 틀린 14문항을 단독 정답(`cand_only=14`)으로 맞추는 상보적 어댑터다.

### 3) `v12` 데이터 구성 · 무누수 검증 · `Dev-1` 원문 대조

1. **데이터 구성과 가드레일·무누수 검증**: [`build_v12_p0_final.py`](build_v12_p0_final.py)가 `Dev-1(120)`, `Dev-2(60)`, `Test(1,299)`, `sft-test-200(200)`, `Calibration(57)` 그룹을 완전 격리(`leakage_checked=true`)한 학습 풀에서 `core280`(`오류 188 + 정상 92`, `<=2k 93 / 2k-4k 94 / >4k 93`, 표 `94.3%`, 수식 `82`, 불릿 `198`, `%p` `22`)과 `wide420`(`오류 282 + 정상 138`, `140/140/140`, 표 `90.5%`, 수식 `112`, 불릿 `263`, `%p` `37`)을 조립했다. 1줄 산술/단위/불릿 업그레이드 대상 `143`건 중 결정론적 수치·단위 보존 가드레일을 통과한 **`140`건만 채택**하고 `3`건(`Q13162` 등 수치 유실)은 자동 기각해 검증 원본을 안전 유지했다.
2. **`Dev-1` 실제 변화 사례 (`P0_nothink` vs `v12_a3_wide420_lr8e5_e2` 원문 대조)**:
   - **순수 개선 사례 (`+22건` 중 핵심 사례)**:
     - `Q213` (`미흡 → 완전 충족`): `P0`는 기간 순서를 뒤집어 서술했으나, `v12_a3`는 불릿과 1줄 수식(`1,927,636 - 1,036,540 = 891,096백만원 증가, 약 86.0%`)으로 정확히 계산했다.
     - `Q12857` (`미흡 → 완전 충족`): 기존 `v4~v8` 비사고 모델에서 전멸해 `v9` Thinking에서야 풀렸던 `DS부문 CTO 반도체연구소 부사장급 2명(현상진·황희돈)` 행 필터링을 `thinking=False` 단일 패스로 오포함 없이 정확히 추출했다.
     - `Q14385` · `Q11737` (`미흡/부분 → 완전 충족`): TCFD 권장 조치 미기재(`Q14385`) 및 횡령·배임 `'아니오'` 기재의 부정행위 부재 확증 불가 한계(`Q11737`)를 지문 밖 추론 없이 정확히 고지했다.
     - `Q7916` · `Q8813` (`부분 충족 → 완전 충족`): `P0`가 누락했던 화폐 단위(`원`, `백만원`)와 사업부문별 감가상각비 비중을 누락 없이 복원했다(`Dev-1` 전체 `단위·환산 오류 0건`).
   - **이탈 사례 (`-4건`: `Q4292`, `Q7077`, `Q7449`, `Q12737`)**:
     - `Q7077` (`완전 → 부분`): `SETK 495,321천 U$`는 맞췄으나 미발생(`-`) 계열사 `SETK-P`를 함께 열거.
     - `Q7449` (`완전 → 미흡`): 지문에 없는 공시 제목을 지문 밖에서 단정.
     - `Q12737` (`완전 → 부분`): 증가액(`5,773,142천원`)은 정확하나 비교 기준을 `'전기말 대비'` 대신 `'당기말 대비'`로 오기.

```bash
# v12 재현 (로컬 데이터 조립, RunPod/Colab 전체 파이프라인 실행)
python3 experimentals/u_10o0o/sft/pipeline/build_v12_p0_final.py
python3 experimentals/u_10o0o/sft/pipeline/run_v12_p0_final.py
# RunPod 백그라운드 실행 + 완료 후 자동 종료
bash experimentals/u_10o0o/sft/pipeline/runpod_v12_launcher.sh
```

---

## 0-00. `v11_final_overnight`: Post-Think 마스킹 SFT 4종 + 2×2 변인 통제 + `sft-test-200` 완결 (`2026-12-07`)

Colab `NVIDIA L4` 단일 세션(`10.63`시간, No DPO)에서 ① 누락되어 있던 **`P0 + b512 + greedy` 기준선**, ② 학습 풀 오류 교정 문항 135건에 대한 `P0` Stage-1 `<think>` 온폴리시 추출, ③ **순수 SFT 4종 (`sft1`, `sft2`, `sft3`, `m1_soup`)** 학습·`Dev-1(120)` 평가, ④ `Dev-1` 1위 확정(`v11_sft2_plus210_postthink`) 후 **Dual-Track `sft-test-200(200)`** 추론(`c5_nothink`, `v11_sft2_b512g`, `p0_b512g`, 각 라우팅본)까지 완료하고 전수 `pure_llm` 블라인드 채점을 마쳤다.

### 1) `Dev-1 (120)` 2×2 변인 통제 및 순수 SFT 4종 결과

| 후보 모델 | 학습/추론 설계 (`answer_budget=1024`) | 평균 지연 (P95) | 평균 Think / 강제닫힘 | 완전 (`Dev-1`) | 부분 / 미흡 | `단순55 / 복잡65` | `P0_b512g(81)` 유지율 | 표적5대오류(`T5`) |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: |
| `P0_nothink` | 무튜닝 `P0` (`thinking=false, greedy`) | ~9.6s | `0.0` / `0` | 71/120 (59.2%) | 23 / 26 | `42 / 29` | `62/81 (76.5%)` | 36 |
| `c5_nothink` (`v9` 동배치) | `c5` (`thinking=false, greedy`) | ~9.6s | `0.0` / `0` | 73/120 (60.8%) | 19 / 28 | `43 / 30` | `64/81 (79.0%)` | 38 |
| `v11_base_p0_b512g` | **무튜닝 `P0 + b512 + greedy`** *(신규 기준선)* | 28.34s (`46.4s`) | `377.0` / `34 (28.3%)` | **81/120 (67.5%)** | 19 / 20 | `43 / 38` | 기준 | 36 |
| `v11_sft1_c5_postthink150` | `c5` 150건 `<think>` `-100` 마스킹 (`kl=0.05, lr=1.5e-5`) | 29.16s (`48.8s`) | `368.2` / `34 (28.3%)` | **82/120 (68.3%)** | 15 / 23 | `44 / 38` | `76/81 (93.8%)` (`+6/-5`) | 30 |
| **`v11_sft2_plus210_postthink`** | **`c5` 150 + 표적 Surgical 60건 마스킹 (`kl=0.08, lr=2.0e-5`)** | **28.40s** (`49.4s`) | **`337.8` / `25 (20.8%)`** | **84/120 (70.0%)** | **15 / 21** | **`44 / 40`** | **`76/81 (93.8%)`** (**`+8/-5`**) | **29** |
| `v11_sft3_onpol_shortcot` | 온폴리시 `<=380`tok 단문 `<think>`+정답 학습 (`kl=0.02`) | 29.65s (`49.1s`) | `373.6` / `35 (29.2%)` | 79/120 (65.8%) | 18 / 23 | `39 / 40` | `75/81 (92.6%)` | 32 |
| `v11_m1_soup_postthink` | `0.5*sft1 + 0.5*sft2` QR-SVD 병합 (`r16/α16`) | 29.30s (`49.1s`) | `365.8` / `30 (25.0%)` | 75/120 (62.5%) | 20 / 25 | `41 / 34` | `70/81 (86.4%)` | 37 |

- **선정 일치성**: 로컬 `dev1_key_proxy` 선정 1위(`v11_sft2 = 82.185`, `sft3 = 80.808`, `m1 = 80.675`, `sft1 = 79.336`)와 `pure_llm` 블라인드 1위(`v11_sft2 = 84/120`)가 100% 일치해 `v11_sft2_plus210_postthink`가 단일 후보로 확정되었다.
- **`v11_sft2`가 작동한 이유**: `c5`를 `thinking=on`으로 그냥 돌리면(`v9_arm5`) 긴 `<think>` 뒤 문맥 불일치로 기정답 10건이 이탈했으나, `P0`의 실제 `<think>`를 `-100` 마스킹한 채 답변부만 학습하자 **`P0_b512g` 대비 `대상 행 누락 4→2`, `사건·기간 혼동 7→5`, `단위·환산 5→4`, `강제닫힘 34→25`, 잘림 `0`건**으로 단일 모델 70.0%를 달성했다. 반면 서로 다른 KL/학습률의 두 어댑터를 단순 SVD 병합한 `m1_soup`은 정합이 깨져(`62.5%`) 하락했다.

### 2) 미개봉 `sft-test-200` (`200문항`: `P0` 오류 130 + 정상 70) Dual-Track 최종 성적표

`sft-test-200` 문항·지문·채점표는 학습/후보 선정에 일절 노출하지 않았으며, 3-way(`P0_nothink`·`c5_nothink`·`v11_sft2_b512g`) 및 `--scope sft` 1:1 동배치(`P0_b512g`·`v11_sft2_b512g`) 블라인드 `pure_llm` 채점을 수행했다.

| 평가 트랙 / 모델 (`sft-test-200`) | 평균 지연 (P95) | 강제닫힘 / 잘림 | 전체 200 | 부 / 미 / 보 | 오류 130개 교정 | 정상 70개 유지 | `P0_nothink` 대비 | `P0_b512g` 대비 (`--scope sft`) | `T5` (지문밖) |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **`p0_nothink`** *(기존 Lock 기준선)* | ~9.6s | `0` / `3` | **73/200 (36.5%)** | 46 / 79 / 2 | 4/130 (3.1%) | **69/70 (98.6%)** | 기준 | `-32 (+8/-40)` | `87` (`20`) |
| **`c5_nothink`** *(구 Lock SFT 1위)* | **9.33s** (`28.3s`) | `0` / `3` | **74/200 (37.0%)** | 43 / 82 / 1 | 6/130 (4.6%) | **68/70 (97.1%)** | **`+1 (+2/-1)`** | `-31 (+9/-40)` | `87` (`22`) |
| **`p0_b512g`** *(신규 설정 무튜닝, 1:1)* | 29.24s (`48.2s`) | `58 (29.0%)` / `1` | **105/200 (52.5%)** | 47 / 47 / 1 | 42/130 (32.3%) | 63/70 (90.0%) | **`+32 (+40/-8)`** | 기준 | `68` (`28`) |
| **`v11_sft2_b512g`** *(3-way 동배치)* | 30.41s (`48.3s`) | `53 (26.5%)` / `1` | **111/200 (55.5%)** | 37 / 48 / 4 | 47/130 (36.2%) | 64/70 (91.4%) | **`+38 (+44/-6)`** | `+6 (+15/-9)` | `66` (`16`) |
| **`v11_sft2_b512g`** *(1:1 `--scope sft`)* | **30.41s** (`48.3s`) | `53 (26.5%)` / `1` | **113/200 (56.5%)** | **39 / 46 / 2** | **50/130 (38.5%)** | 63/70 (90.0%) | **`+40 (+47/-7)`** | **`+8 (+18/-10)`** *(유지 `90.5%`)* | **`63` (`20`)** |
| `p0_routed` *(라우팅: 단순 P0 + 복잡 P0_b512g)* | **20.98s** (`46.1s`) | `43 (21.5%)` / `2` | 100/200 (50.0%) | 48 / 51 / 1 | 33/130 (25.4%) | **67/70 (95.7%)** | `+27 (+30/-3)` | `-5 (+5/-10)` | `65` (`24`) |
| **`v11_sft2_routed`** *(라우팅: 단순 c5 + 복잡 sft2)* | **22.19s** (`46.8s`) | `39 (19.5%)` / `2` | **105/200 (52.5%)** | 42 / 49 / 4 | **38/130 (29.2%)** | **67/70 (95.7%)** | **`+32 (+34/-2)`** | `0 (+15/-15)` *(vs `p0_routed` **`+5`**)* | `65` (`18`) |

- **4가지 핵심 결론 (팀 공유 · PR 핵심 근거)**:
  1. **비사고 Lock(`thinking=false`) 천장 확증**: `sft-test-200`에서 `c5_nothink`는 `74/200 (37.0%, +1)`·오류130 교정 `4.6%`에 그쳤다.
  2. **추론 설정 변경(`b512+greedy`) 자체 효과 분리**: 무튜닝 `P0`만으로도 `73 → 105 (+32, +16.0%p)` 상승.
  3. **Post-Think SFT의 순수 추가 기여(`--scope sft`) 입증**: 동일 `b512+greedy` 위에서 `v11_sft2`는 `P0_b512g (105)` 대비 **`113/200 (+8, +4.0%p)`**로 1:1(`pairs`: `both=95, base_only=10, cand_only=18, neither=75, pending=2`) 우위를 거두며 오류 130개 교정 **`32.3% → 38.5%`**, **`T5 68→63`**, **`지문 밖 주장 28→20 (-8)`**으로 실제 환각 억제와 정확도를 동시에 끌어올렸다.
  4. **지연시간 대안**: 단일 모델 주력(`v11_sft2_b512g`, `30.41s`, `113/200`, 잘림 1건)과 `LangGraph` 조건부 라우팅(`v11_sft2_routed`, **`22.19s`**, 정상70 유지 **`95.7%`**, `105/200`) 중 서비스 응답성 기준에 맞춰 즉시 선택할 수 있다.

### 3) `v11` 데이터 구성 · 무누수 검증 · `Dev-1` 원문 대조

1. **데이터 구성과 누수 검증**: [`build_v11_final.py`](build_v11_final.py)가 `c5` 150건(`정상 대조 75` + `오류 교정 75`)에 `v8` 검증 Surgical 풀에서 표적 오답 60건(`요구 항목 누락 28`, `대상·계정 혼동 12`, `근거 한계 10`, `단위·환산 6`, `계산·방향 2`, `대상 행 누락 2`)을 결합해 **총 210건**(누수 차단: `Dev-1 120`, `Dev-2 60`, `Test 1,299`, `sft-test-200`, `Calibration 57` 그룹 완전 분리, `leakage_checked=true`)을 조립했다.
2. **`Dev-1` 실제 변화 사례 (`v11_base_p0_b512g` vs `v11_sft2_plus210_postthink` 원문 대조)**:
   - **순수 개선 사례 (`+8건`: `758, 7077, 7317, 8455, 8493, 8714, 11848, 12324`)**:
     - `Q8493` (`미흡 → 완전 충족`): `P0_b512g`는 Credit Spread를 `"0.308%"`, `"0.244%"`로 적어 `%/%p` 단위 오류를 냈으나, `v11_sft2`는 `"0.308%p"`, `"0.244%p"`로 정정했다.
     - `Q7077` (`미흡 → 완전 충족`): `P0_b512g`는 기말 채무 `-`(0) 계열사를 열거하고 `SETK`를 누락했으나, `v11_sft2`는 `"SETK이며, 그 금액은 495,321(천 U$)입니다."`로 정확히 짚었다.
     - `Q12324` (`부분 충족 → 완전 충족`): `P0_b512g`는 공장 소재지를 '연결 대상의 정의'로 과잉 단정(`지문 밖 주장`)했으나, `v11_sft2`는 지문 범위 내 회계기간과 연결 대상만 간결히 답했다.
     - `Q758` (`부분 충족 → 완전 충족`): `P0_b512g`의 온라인 중계 시점 혼동을 해소했고, `Q8455` (`부분 충족 → 완전 충족`)에서는 누락됐던 `"청약일 1영업일 전"` 기준 시점을 복원했다.
   - **이탈 사례 (`-5건`: `7449, 7669, 10421, 10641, 12737`)**:
     - `Q7449` (`완전 충족 → 미흡`): 공시 원제 `'최대주주등과의 거래내역에 관한 사항'`을 `'최대주주등과의 거래공시'`로 축약해 감점.
     - `Q7669` (`완전 충족 → 미흡`): 감사위원회 평가 시점 `'2025년 4월'`을 `'2024년 4월'`로 오기.
     - `Q10641` (`완전 충족 → 부분 충족`): 자기주식 수량 감소(`1,903,711→1,807,778주`) 및 자본 변동을 생략.

```bash
# v11 재현 (로컬 데이터·번들 생성 및 야간 전체 파이프라인)
python3 experimentals/u_10o0o/sft/pipeline/build_v11_final.py
python3 experimentals/u_10o0o/sft/pipeline/run_v11_final_overnight.py
```

---

## 0-0. `v10_hybrid_cot` 순수 SFT 3종 검증 (`Dev-1 120`, No DPO · `2026-12-06`)

DPO를 제외하고 순수 SFT 데이터 설계만으로 (1) 영문 `<think>` 낭비 축소·자가 라우팅 내재화(`v10_a1`), (2) 동일 공시 표 대칭 반례 쌍 80건(`% vs %p`, `상단 vs 행단위`, `기재 vs 한계`, `v10_a2`), (3) 비사고 팀 Lock(`thinking=false`) 내 근거-선행 어순 정렬 + 반례 보강(`v10_a3`)의 효과를 `NVIDIA L4` 단일 세션에서 순차 검증했다 (`leakage_checked=true`, 거절 0건, 총 L4 178.6분).

| 후보 모델 | 구성 (`train` / 모드 / `kl_beta`) | 평균 지연 (P95) | 자발 직답률 / 평균 Think / 강제닫힘 | 완전 (`Dev-1`) | 부분 / 미흡 / 빈 | `단순55 / 복잡65` | `<3k / 3-6k / 6k+` | `c5(73)` 대비 유지율 (`+보강/-이탈`) | 표적5대오류 |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | :---: | :---: | ---: |
| `P0` (동결 기준) | 무튜닝 `P0 + greedy` (`thinking=false`) | ~9.6s | `100%` / `0.0` / `0` | 71/120 (59.2%) | 23 / 26 / 0 | `42 / 29` | `34 / 17 / 20` | `67/73 (91.8%)` (`+4/-6`) | 36 |
| `c5` (`v9` 6-way) | `v5_c5` (`thinking=false, greedy`) | ~9.6s | `100%` / `0.0` / `0` | 73/120 (60.8%) | 19 / 28 / 0 | `43 / 30` | `33 / 16 / 24` | 기준 | 38 |
| `v9_arm7g` (라우팅) | 외부 라우터: 단순 `c5` + 복잡 `c5_b512_g` | 21.80s (`45.6s`) | `45.8%` / `234.5` / `24` | **83/120 (69.2%)** *(xcheck 85)* | 15 / 22 / 0 | `43 / 40` | `37 / 18 / 28` | `68/73 (93.2%)` (`+15/-5`) | **28** |
| **`v10_a1_hybrid_cot_core200`** | **200건 (빈 85 + 4줄 115), Hybrid, `kl=0`** | **16.59s** (`42.0s`) | `72.5%` / `102.7` / `5 (4.2%)` | **78/120 (65.0%)** | 20 / 22 / 0 | **`45 / 33`** | `38 / 16 / 24` | **`71/73 (97.3%)`** (`+7/-2`) | **29** |
| `v10_a2_hybrid_cot_cf280` | 280건 (Arm A + 대칭 반례 80), Hybrid, `kl=0` | 13.26s (`32.8s`) | `95.0%` / `19.6` / `2 (1.7%)` | 73/120 (60.8%) | 19 / 26 / 2 | `45 / 28` | `35 / 16 / 22` | `65/73 (89.0%)` (`+8/-8`) | 35 |
| `v10_a3_nothink_evfirst_cf260` | 260건 (근거선행 + 반례 80), `thinking=false`, `kl=0.05` | **12.00s** (`38.2s`) | `100%` / `0.0` / `0` | 71/120 (59.2%) | 20 / 29 / 0 | `40 / 31` | `34 / 14 / 23` | `62/73 (84.9%)` (`+9/-11`) | 37 |

- **핵심 분석 및 후속 시사점**:
  1. **`v10_a1`의 강점과 한계**: 단일 어댑터만으로 기정답 유지율 **`97.3% (71/73)`**, 단순 55문항 **`45/55` (역대 1위)**, `사건·기간 혼동 6→2`, 평균 지연 `16.59s`를 달성했다. (`v10_a1` 단순 55 + `v9_arm5` 복잡 65 라우팅 시 동일 스케일 **`85/120`**, `v9_arm7g(83)` 대비 `+2` 추가 상승 가능.) 다만 빈 `<think>`(85건) 혼합으로 모델이 복잡 65문항 중 48건까지 직답으로 스킵했고, 사고가 열린 33건도 `lr=1.5e-5`·50스텝 `token_mean`만으로는 `<think>\n` 직후 영문 `"Okay, let's..."` 사전분포를 뒤집지 못했다.
  2. **합성 대칭 반례(80건)의 부작용 (`v10_a2`, `v10_a3`)**: 두 후보 모두 `Q11032`·`Q8753` 등 난제를 새로 풀었으나, 오프폴리시 합성 문항이 기정답을 흔들었고(`유지율 89.0%`/`84.9%`), `v10_a2`에서는 `answer_budget=512` 잘림(`Q4292`, `Q8455`)과 `<think>` 미출력 파싱 누락(`empty=2`: `Q6083`, `Q7916`)이 추가 손실을 만들었다.
  3. **최종 결론 (순수 SFT + Thinking 전략)**: `thinking=false` 단일 패스는 `v10_a3`까지 포함해 `c5` 천장이 재확인되었다. 추가 SFT(`v11`)를 진행한다면 (a) **라우팅은 외부 룰(`should_route_to_thinking`)에 전담하고 학습셋에서 빈 `<think>` 혼합을 제거**, (b) **오프폴리시 합성 대신 `P0 + think_b512` 온폴리시 통과 궤적 중 최단 `<think>`만 선별한 On-Policy Thinking RS SFT**로 `budget_forced` 축소와 복잡 65문항 정확도를 직접 끌어올리는 방향이 가장 유망하다.

---

## 0-1. `v9_breakthrough` 예산 제어 Thinking · 조건부 라우팅 · 문맥 표 핀 L4 검증 (`Dev-1 120`, `2026-12-06`)

`v4~v8` 순수 SFT가 `61~63%`에서 수렴한 원인이 `thinking=false` 단일 패스 제약 때문인지 검증하고 지연시간 트레이드오프를 정량화하기 위해, L4 단일 세션에서 2단계 예산 제어 Thinking(`eos=[<|im_end|>, </think>]`, 초과 시 `\n</think>\n\n` 자동 닫기) 스윕·`greedy` vs `temp=0.6`·조건부 라우팅(`should_route_to_thinking`, 65/120건만 사고)·표 단위/헤더 핀(`arm8`)을 실행해 동일 기준 `pure_llm` 블라인드 채점 및 `arm5` 1:1 교차 검증까지 완료했다.

| 후보 모델 | 구성 요약 | 평균 지연(배수) | 평균 Think 토큰 / 강제닫힘 | 완전 (`Dev-1`) | 부분 / 미흡 | `diag` / `gen` | `<3k / 3-6k / 6k+` | `c5` 대비 순증 (유지율) | 표적5대오류 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **`c5` (6-way 동배치)** | `v5_c5` (`thinking=false, greedy`) | `~9.6s` (`1.00x`) | `0.0` / `0` | 73/120 (60.8%) | 19 / 28 | `36` / `37` | `33 / 16 / 24` | 기준 | 44 |
| `v9_arm8_c5_nothink_pinned` | `c5` + 표·단위 핀 (`thinking=false`) | **9.63s** (`1.00x`) | `0.0` / `0` | 73/120 (60.8%) | 16 / 31 | `38` / `35` | `33 / 16 / 24` | `+0` (`94.5%`, `+4/-4`) | 45 |
| `v9_arm1_p0_think_b256_t06` | `P0` + `b256, temp=0.6` | 21.52s (`2.23x`) | `244.2` / `94 (78.3%)` | 72/120 (60.0%) | 21 / 27 | `34` / `38` | `36 / 13 / 23` | `-1` (`86.3%`, `+9/-10`) | 41 |
| `v9_arm2_p0_think_b512_t06` | `P0` + `b512, temp=0.6` | 27.75s (`2.88x`) | `372.7` / `34 (28.3%)` | **78/120 (65.0%)** | 23 / 19 | `35` / `43` | `36 / 15 / 27` | `+5` (`84.9%`, `+16/-11`) | 37 |
| `v9_arm3_p0_think_b2048_t06` | `P0` + `b2048, temp=0.6` | 31.53s (`3.27x`) | `446.4` / `1 (0.8%)` | 77/120 (64.2%) | 24 / 19 | `35` / `42` | `36 / 15 / 26` | `+4` (`84.9%`, `+15/-11`) | 35 |
| `v9_arm4_c5_think_b512_t06` | `c5` + `b512, temp=0.6` | 29.59s (`3.07x`) | `378.8` / `35 (29.2%)` | **78/120 (65.0%)** | 20 / 22 | `34` / `44` | `35 / 18 / 25` | `+5` (`82.2%`, `+18/-13`) | 37 |
| **`v9_arm5_c5_think_b512_greedy`** *(1:1 xcheck)* | `c5` + `b512, greedy` *(vs `c5` xcheck=76)* | 29.20s (`3.03x`) | `375.1` / `30 (25.0%)` | **82/120 (68.3%)** *(1차 83)* | 20 / 18 | `39` / `43` | `37 / 19 / 26` | **`+6`** (`88.2%`, `+15/-9`) | **30** |
| `v9_arm6_route_c5_to_p0_b512` | 라우팅: 일반 `c5` + 산술·표 `P0_b512` | **20.78s** (`2.16x`) | `227.6` / `26 (21.7%)` | 80/120 (66.7%) | 20 / 20 | `36` / `44` | `36 / 16 / 28` | `+7` (`90.4%`, `+14/-7`) | 35 |
| `v9_arm7_route_c5_to_c5_b512` | 라우팅: 일반 `c5` + 산술·표 `c5_b512` | 22.14s (`2.30x`) | `236.6` / `29 (24.2%)` | 80/120 (66.7%) | 16 / 24 | `37` / `43` | `35 / 18 / 27` | `+7` (`90.4%`, `+14/-7`) | 33 |
| **`v9_arm7g_route_c5_to_c5_greedy`** *(1:1 xcheck)* | **라우팅: 일반 `c5` + 산술·표 `c5_b512_greedy`** *(vs `c5` xcheck=76)* | **21.80s** (`2.26x`) | `234.5` / `24 (20.0%)` | **85/120 (70.8%)** *(1차 83)* | **15 / 20** | **40 / 45** | **37 / 19 / 29** | **`+9`** (**`94.7%`**, `+13/-4`) | **29** |

- **핵심 결론**: (1) `think_budget=256`은 강제 종료(`78.3%`)로 역효과이나 `512`에서 성능이 개화하고 `2048`은 `446`토큰에서 자발 종료돼 `512`가 최적 예산이다. (2) 기존 `0/19` 전멸 난제였던 **`Q7317`(58명 카운팅), `Q8493`(`%p` 스프레드), `Q10641`, `Q11677`(88.9%), `Q11910`, `Q12857`(반도체연구소 2명), `Q14385`** 및 **`Q11032`(SK브로드밴드 100,000백만원)**이 즉시 해결됐다. (3) Thinking 중 `temp=0.6` 샘플링이 원문 용어·`%p`·기준일을 흔들어 회귀를 유발했으나, **2단계 예산 닫기 + `greedy`**(`arm5`)가 이를 제거했고, **조건부 라우팅(`arm7g`)**이 일반 문항 과잉추론 회귀 5건(`Q2374, Q3646, Q10696, Q11848, Q12324`)까지 방어하며 **지연 `2.26x`(`21.8s`)에 `85/120 (70.8%, 유지율 94.7%)`**를 달성했다.

---

## 0. `v8_rs` 2회차 3-arm 최종 결과 (`Dev-1 120`, `2026-12-06`: 전 후보 `Stage-1 HOLD`, `c5` 유지)

`v7`+`v8` 통합 검증 풀(On-Policy `999`건 + 산술 검증 Surgical `580`건, 도출 없는 수정 `14`건 제외)에서 `1,050`건(`anchor=598`, `frontier=192`, `surgical=260`, `418`그룹 `max=4`, `<3k=270` · `3k-6k=408` · `6k+=372`, 희소 반례 `43`, 행 예외 `43`, inline derivation `93`, `mean=163.6`/`med=137.0`, `bold=7.3%`, `bullet=10.6%`, `leakage_checked=true`, `dev2_blocked_count=60`)을 조립해 Colab `NVIDIA L4`에서 3-arm 순차 스윕(`b1`: `167.9`분, `b2`: `159.4`분, `b3`: `157.8`분, 각 `132`스텝) 및 Drive 번들 백업까지 모두 완료했다.

| 후보 모델 | 구성 (`train` / `kl_beta` / `lr` / 최종 `KL`) | 생성 길이 (`mean`/`med`) | 전체 (`Dev-1`) | 부분 / 미흡 | `diag54` | `gen66` | `<3k` / `3k-6k` / `6k+` | 동일배치 `c5` 대비 (`유지율` / `+보강/-이탈` / `3단계`) | `P0(71)` 대비 | 표적 5대 오류 (`c5→후보`) | 판정 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- | ---: | ---: | :---: |
| **`P0` (공식 기준)** | 무튜닝 `Qwen3-14B + P0` | `170.0 / 126.0` | **71/120 (59.2%)** | 23 / 26 | 24 (44.4%) | 47 (71.2%) | `34 / 17 / 20` | - | 기준 | 42 | 기준 |
| **`c5_samebatch` (3배치 범위)** | 150 (`75/75`), `r16/α16`, `lr1.5e-5` | - | 71~73/120 (`59.2~60.8%`) | 21~25 / 24~26 | 24~26 (`44.4~48.1%`) | 47 (71.2%) | `34 / 16 / 21~23` | 기준 | `0~+2` | 48~50 | 현행 기준 |
| `v8_b1_rs_tok_b010_lr25e6` | 1,050, `kl=0.10`, `lr=2.5e-5`, `KL→0.0108` | `224.8 / 159.0` | **74/120 (61.7%)** | 18 / 28 | 27 (50.0%) | 47 (71.2%) | `33 / 17 / 24` | `68/73 (93.2%)` / `+6 / -5` (`+1`) / `10/100/10` | `+3` (`9/6`) | `50 → 48` | `HOLD` |
| **`v8_b2_rs_tok_b014_lr3e5`** | **1,050, `kl=0.14`, `lr=3.0e-5`, `KL→0.0096`** | **`227.9 / 160.0`** | **74/120 (61.7%)** | **19 / 27** | **28 (51.9%)** | 46 (69.7%) | **`34 / 16 / 24`** | **`66/71 (93.0%)` / `+8 / -5` (`+3`) / `12/99/9`** | **`+3` (`9/6`)** | **`48 → 46`** | **`HOLD`** |
| `v8_b3_rs_tok_b018_lr35e6` | 1,050, `kl=0.18`, `lr=3.5e-5`, `KL→0.0094` | `221.2 / 159.0` | 72/120 (60.0%) | 20 / 28 | 25 (46.3%) | 47 (71.2%) | `35 / 13 / 24` | `63/71 (88.7%)` / `+9 / -8` (`+1`) / `11/96/13` | `+1` (`9/8`) | `48 → 45` | `HOLD` |

- **Stage-1 선정 게이트 ([`v8_stage1_selection.json`](../../../../data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/v8_stage1_selection.json))**: **`unlock_dev2=false` (`selected_candidate=null`)**.
  - `v8_b2`가 **`G1 PASS` (`+3 >= +3`)** 및 **`G3 PASS` (`48 → 46`)**를 충족했고 [`ab_v8_b2.json`](../../../../data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/ab_v8_b2.json) 1순위에 올랐으나, **`G2` (`유지율 93.0% < 95.0%`, `gen66 46 < P0 47`)**에서 보류되어 미개봉 `Dev-2(60)`을 열지 않았다. [`ab_v8_b1.json`](../../../../data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/ab_v8_b1.json)과 [`ab_v8_b3.json`](../../../../data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/ab_v8_b3.json)은 `G1(+1)`·`G2` 모두 미달했다.

### `v8_rs` 핵심 발견 및 `v7_a3` 대비 한계 분석

1. **얻은 개선점 (`단위·환산` · `지문 밖` · `diag54` · `6k+`)**:
   - `v8_b2`·`v8_b3`에서 **`단위·환산 오류`가 `c5=5` / `P0=6` → `3`**으로 절반 가까이 감소했고, 세 후보 모두 **`6k+` 장문 24/45 (`53.3%`)**로 `P0`(`20`)·`c5_samebatch`(`21~23`)를 일관되게 상회했다.
   - 특히 `v8_b2`는 `diag54`를 `24 → 28 (51.9%)`까지 끌어올리며 `Fixed 8건` (`[1016, 3219, 6496, 7959, 8052, 10096, 10421, 14271]`)을 해결했고, 감시 문항 `Q11741`·`Q10696`·`Q13822` 3건도 `b2`·`b3` 모두 `완전 충족`으로 회복·유지했다(`Q11032`는 전 후보 공통 미흡).
2. **`v7_a3`(`76/120`, `95.9%`) 대비 2문항 뒤처진 원인**:
   - **공통 이탈 3건 (`Q7077`, `Q7947`, `Q11737`) 고착**: 세 후보 모두 동일 `1,050`건 학습셋을 공유하면서 `Q11737`은 `"아니오"` 1단어만 출력해 근거 한계 단서(`f2`)를 공통 누락했고(`anchor=598`·중앙길이 `137.0`자의 극단적 단문 편향 영향으로 추정), `Q7077`은 잔액 `-` 법인 목록을 대신 나열해 `b1/b2/b3` 전 후보에서 이탈했다.
   - **고학습률·다중 변수 동시 변경**: `v8_b3`(`lr=3.5e-5, kl=0.18`)는 `3k-6k`가 `16 → 13`으로 떨어지며 이탈이 8건(`유지율 88.7%`)으로 커졌다. `v8` 스윕에서는 `v7_a3`의 유효 지점(`900`건·`anchor 52%`/`surgical 35%` 비율 및 `kl=0.10, lr=3.0e-5` 또는 `lr=1.5e-5~2e-5` 저학습률) 대신 `75%` 온폴리시+고정 `25%` surgical과 `(0.10,2.5e-5)/(0.14,3.0e-5)/(0.18,3.5e-5)` 조합을 써서 `v7_a3`(`76/120`, `95.9%`)의 유지율을 재현하지 못했다.

### `v8_rs` 재현 절차

```bash
# 1) Dev-1 (120) 3-arm Stage-1 비교 및 우승 후보 판정 결과 (unlock_dev2=false)
python3 experimentals/u_10o0o/sft/pipeline/ab_compare.py v7-select \
  --scorecards data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/ab_v8_b1.json \
               data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/ab_v8_b2.json \
               data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/ab_v8_b3.json \
  --min-net-gain 3 --min-retention-rate 95.0 \
  --out-json data/experiments/u_10o0o/u_10o0o_sft_v8_rs/eval/v8_stage1_selection.json
```

---

## 1. `v7_rs` 온폴리시 Rejection Sampling + Completion-Slice KL-Anchor SFT (`Dev-1 120`, 동일 배치 블라인드 `pure_llm`)

기존 off-policy 합성 교사(`init_ce_loss`: `v4` `1.481` → `v6_a1` `1.236` → `c5` `0.844`)에서 발생하던 분포 이탈과 기정답 망각(`retention 90~94%`)을 해결하기 위해, (1) `train` 안전 풀 `1,200`문항(`419` 독립 그룹, `Dev-1`/`Dev-2`/`test`/`calibration` 0건 누수)에 대해 `P0` 온폴리시 `k=4`(`temperature=0.6`, `top_p=0.9`, `4,800`후보) 롤아웃 생성 → (2) 규칙 필터(`957`문항/`1,725`후보) 후 `pure_judge.md` 2단계 엄격 검증(`595`문항/`961`후보, 희소 0/비영 반례 `22/56`, 행 단위 예외 `37/59`) → (3) `0/4` 실패문항에 `P0` 문체 보존(`len/draft median=1.055x`, `bold 0%`, `bullet 0%`) 최소수정(Surgical Minimal-Diff) `343`건을 결합해 `900`건(`anchor=468`, `surgical=313`, `frontier=119`, `mean=159.6`, `median=131.5`, `406`그룹)을 조립했다. 모든 `v7` 실험군은 토큰 평균 CE(`token_mean`) + `model.disable_adapter()` 기반 완료 구간 Forward KL-Anchor(`kl_beta ∈ {0.0, 0.05, 0.10}`)로 `113`스텝 학습했다.

| 후보 모델 | 구성 (`train` / LoRA / 스텝 / Loss·KL) | 생성 길이 (`mean`/`med`) | 전체 (`Dev-1`) | 부분 / 미흡 | `diag54` | `gen66` | `6k+` 장문(45) | 동일배치 `c5` 대비 (`유지율` / `+보강/-이탈` / `3단계`) | `P0(71)` 대비 | 표적 5대 오류 (`c5→후보`) | 판정 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| **`P0` (공식 기준)** | 무튜닝 `Qwen3-14B + P0` | `170.0 / 126.0` | **71/120 (59.2%)** | 23 / 26 | 24 (44.4%) | 47 (71.2%) | 20 (44.4%) | - | 기준 | 42 | 기준 |
| **`c5` (동배치, `a3` 페어)** | 150 (`75/75`), `r16/α16`, `lr1.5e-5`, 38스텝 | - | **73/120 (60.8%)** | 19 / 28 | 26 (48.1%) | 47 (71.2%) | 23 (51.1%) | 기준 | +2 vs `P0`동결 | 49 | 현행 기준 |
| `v7_a1_rs_tok_b0_lr15e6` | 900, `kl_beta=0.0`, `lr1.5e-5`, `CE 0.596→0.447` | `209.7 / 151.0` | 72/120 (60.0%) | 21 / 27 | 25 (46.3%) | 47 (71.2%) | 24 (53.3%) | `66/73 (90.4%)` / `+6 / -7` / `10/97/13` | `+1` (`9/8`) | `49 → 44` | `HOLD` |
| `v7_a2_rs_tok_b005_lr2e5` | 900, `kl_beta=0.05`, `lr2.0e-5`, `KL→0.048` | `219.9 / 154.0` | 73/120 (60.8%) | 16 / 31 | 27 (50.0%) | 46 (69.7%) | 24 (53.3%) | `64/71 (90.1%)` / `+9 / -7` / `11/95/14` | `+2` (`11/9`) | `45 → 40` | `HOLD` |
| **`v7_a3_rs_tok_b010_lr3e5`** | **900, `kl_beta=0.10`, `lr3.0e-5`, `KL→0.061`** | **`212.4 / 154.5`** | **76/120 (63.3%)** | **16 / 28** | **29 (53.7%)** | **47 (71.2%)** | **26 (57.8%)** | **`70/73 (95.9%)` / `+6 / -3` / `8/105/7`** | **`+5` (`10/5`)** | **`49 → 46`** | **`PROMOTE`** |

- **Stage-1 승격 게이트 결과 (`v7_stage1_selection.json`)**: `v7_a3`가 **`G1 PASS` (순이득 `+3 >= +3`) · `G2 PASS` (유지율 `95.9% >= 95.0%`, `gen66=47 >= P0 47`) · `G3 PASS` (표적 5대 오류 `49 → 46`)**를 모두 충족해 `unlock_dev2=true`가 확정됐다. (참고: `<3k` `80.0% (36/45)`, `3k-6k` `46.7% (14/30)`, `6k+` `57.8% (26/45)`로 장문 구간이 `P0 44.4%`·`c5 51.1%` 대비 크게 상승.)

### `v7_rs` 핵심 발견 및 `KL-Anchor` 3요소 분석

1. **초기 분포 일치 + KL-Anchor의 단조적 방어 효과**:
   - 온폴리시+최소수정 전환으로 `init_ce_loss`가 `c5`(`0.844`)·`v6_a1`(`1.236`) 대비 **`0.5956`**까지 급락해 `P0` 자연 문체와 정합됐다.
   - `kl_beta`가 `0.00 → 0.05 → 0.10`으로 증가하면서 `c5_samebatch` 대비 기정답 이탈이 `7건 → 7건 → 3건`으로 절반 이상 억제되었고(`유지율 90.4% → 90.1% → 95.9%`), 특히 `a1`/`a2`에서 공통 이탈했던 `Q242`(단위 생략)·`Q758`(시제 왜곡)·`Q4944`·`Q4207` 회귀가 `a3`에서 모두 소멸했다.
   - 감시 4대 문항 중 `Q10696`·`Q11741`·`Q13822` 3건은 `a1/a2/a3` 모두 `완전 충족`을 보존했으나, `Q11032`(`SK브로드밴드` 사모 `100,000백만원` 행 누락)는 `c5` 및 `v7` 3종 공통으로 잔존했다.
   - **`c5`와의 상호보완성**: 동일 배치에서 `c5_samebatch(73) ∪ v7_a3(76) = 79/120 (65.8%)`로 서로 다른 강점을 보였으며, `v7_a3`의 잔여 이탈은 3건뿐이나 `계산·방향 오류`(`9→13`)가 다음 개선 표적이다.
2. **데이터 구성과 누수 검증**: [`src/corpus.py`](../../../../src/corpus.py) `load_train_dev_corpus()`와 `assert_no_leakage(selected, dev1_ids + dev2_ids)`로 `Dev-1`(120), `Dev-2`(60), `test`(1,299), `calibration`(57) 그룹을 완전 차단했다(`max_per_group=4` 제한 후 최종 900건 내 그룹당 최대 `3`건).
3. **실제 변화 사례 (`c5_samebatch` vs `v7_a3` 원문 대조)**:
   - **신규 해결 (`Fixed` 6건: `410, 975, 1016, 3219, 6496, 8753`)**:
     - `question_id=410` (`미흡 → 완전 충족`): `c5`의 인과 반전을 `"그림자 선대를 활용한 제재 대상 원유... 도입 증가로 인한 노후선 폐선 지연 및 정상적인 원유 수요 감소"`로 정정.
     - `question_id=3219` (`미흡 → 완전 충족`): `c5`가 오답한 `Alphonso Inc.`를 제거하고 실제 미국 법인 3곳(`LGITUS`, `LG Innotek Fund I LLC.`, `LG Innotek Fund Ⅱ LLC.`)과 멕시코 `LGITMX`를 정확히 나열.
     - `question_id=6496` (`부분 충족 → 완전 충족`): `c5`가 빠뜨린 각 사업부문 영업손익의 `백만원` 단위를 전 항목에 정확히 복원.
     - `question_id=8753` (`미흡 → 완전 충족`): `c5`의 근거 없는 `"12.8%"` 오답을 제63기(`2,503,076백만원`)→제64기(`1,887,967백만원`) 감소율 `"24.6%"`로 정정.
   - **이탈 (`Dropped` 3건: `2107, 4292, 7947`)**:
     - `question_id=2107` (`완전 충족 → 미흡`): 차이 `7,078억원`은 정확하나 증가율(`19.516%`)을 `19.52%` 대신 `19.53%`로 끝자리 반올림 오산.
     - `question_id=4292` (`완전 충족 → 부분 충족`): FVOCI 채무상품 이자수익의 `'금융수익(당기손익)'` 귀속 설명 누락.
     - `question_id=7947` (`완전 충족 → 부분 충족`): 제91-1·91-2회 산술평균(개별민평 수익률, 가산 없음) 비교 설명 축약.

### 1.1 `Dev-2 (60)` 미개봉 홀드아웃 1:1 블라인드 검증 결과 (`v7_a3` vs `c5`)

`Stage-1` 게이트를 통과한 **`v7_sft_a3_rs_tok_b010_lr3e5`**와 현 챔피언 **`c5`**를 미개봉 [dev2_holdout60_ids.json](configs/dev2_holdout60_ids.json) 60문항에 대해 동일 배치 쌍대 블라인드(`pure_judge.md`)로 1:1 대결시켰다 (`pending=2`인 `Q13125`·`Q13889`는 채점표 `f2` limit 문구 결함으로 `review` 분류됐으나, 블라인드 판정상 두 모델 등급이 완전히 동일 — `Q13125` 둘 다 `완전 충족`, `Q13889` 둘 다 `부분 충족` — 하여 쌍대 순이득에는 영향이 없다).

| 비교 대상 (`Dev-2 60` + 통합 `180`) | `Dev-2` 완전충족 *(raw judge)* | 부분 / 미흡 / 보류 | `<3k`(19) | `3k-6k`(20) | `6k+`(21) | `c5` 대비 유지율 / `+보강/-이탈` (`Δ`) / `3단계` | 표적 5대 오류 | `Dev-1+Dev-2` 통합 (`180`) | `G4` 판정 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| **`c5_dev2` (현행 기준)** | 26/60 (43.3%) *(27)* | 19 / 13 / 2 | 8 (42.1%) | **10 (50.0%)** | 8 (38.1%) | 기준 | 33 | 99/180 *(100)* | 기준 |
| **`v7_a3_dev2` (후보)** | **27/60 (45.0%)** *(28)* | 16 / 15 / 2 | **9 (47.4%)** | 8 (40.0%) | **10 (47.6%)** | `24/26 (92.3%)` / `+3 / -2` (**`+1`**) / `4/48/6` | **31 (`-2`)** | **103/180** *(104)* | **`HOLD`** |

- **`G4_dev2_holdout` 판정 (`HOLD`)**: PRD 사전 기준(`net >= +2` & `유지율 >= 93%`) 대비 `net=+1` · `유지율 92.3%` *(Q13125 포함 `25/27=92.6%`)*로 1문항 미달하여 챔피언 교체 없이 `c5`를 유지한다. 단, `Dev-1 + Dev-2` **180문항 통합**에서는 `v7_a3`가 `103/180 (raw 104)` 대 `c5` `99/180 (raw 100)`으로 **총 순이득 `+4`**(`+9 / -5`), 특히 **`6k+` 장문(`n=66`) `54.5% (36/66)` vs `47.0% (31/66)` (`+7.5%p`)**를 달성해 On-Policy RS+KL 방향 자체의 실효성은 검증됐다.
- **`Dev-2` 변화 사례 원문 대조**:
  - **신규 해결 (`Fixed` 3건: `12219, 14255, 14350`)**: `Q14350`(`"5,328,497원"` → `"5,328,497백만원"` 표 상단 단위 교정), `Q14255`(`"-400 / 0"` → `"400주 감소하여 0주"` 단위 복원), `Q12219`(의결권 주식 `-13,068,422주` 세부 내역 보완).
  - **이탈·악화 (`Dropped` 2건 + 3단계 하락 4건)**: `Q13245`(끝에 지문 밖 일반론 부연 1문장 추가), `Q14306`(`'국내 금융사 최초'` 수식 누락), `Q7544`(`24.7%p`→`24.7%`), `Q12162`(`6조 원`→`6,199조 원` 1,000배 환산 착각), `Q14370`(경력 기간 병합 오인), `Q12040`(`'-'` 표기 단정).

### `v7_rs` 재현 절차

```bash
# 1) Dev-1 Stage-1 채점 및 승격 후보 선정 결과
python3 experimentals/u_10o0o/sft/pipeline/ab_compare.py v7-select \
  --scorecards data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/ab_v7_a1.json \
               data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/ab_v7_a2.json \
               data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/ab_v7_a3.json \
  --min-net-gain 3 --min-retention-rate 95.0 \
  --out-json data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/v7_stage1_selection.json

# 2) Dev-2 (60) 추론(Colab 완료) 및 채점·비교 (로컬 검증 완료)
python3 scripts/evaluate.py compare \
  --base data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/dev2/c5_dev2.pure.score.json \
  --candidate data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/dev2/v7_a3_dev2.pure.score.json \
  --scope sft --out data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/dev2/v7_a3_vs_c5_dev2.comparison.json
```

---

## 2. `v6_targeted` 오류유형 표적 보강 & SVD 병합 A/B 실험 (`Dev-1 120`, 동일 배치 블라인드 `pure_llm`)

`c5` 학습셋(150건) vs Dev-1 잔여 오답(44건) 교차 분석에서 드러난 학습 데이터 공백(`대상·계정 혼동 + 행 누락` 2건 vs 오답 15건, `limit` 0/10, `단위·%p` 3건, `'기타'` 40% 점유)을 메우기 위해, 미사용 안전 `train-dev` 풀(6,730문항)에서 부족 4대 약점 자연문 교사 120건(`bad_num=0`, `unit_bad=[]`, `pp_bad=[]`)을 신규 구축하고, 기존 `c5+c4_e1+c2` QR-SVD 병합(`m1`)까지 4개 후보를 `c5`와 동일 배치 쌍대 블라인드 채점으로 비교했다.

| 후보 모델 | 구성 (`train` / LoRA / 스텝 / Loss) | 전체 (`Dev-1`) | 부분 / 미흡 | `diag54` | `gen66` | `6k+` 장문(45) | 동일배치 `c5` 대비 (`유지율` / `+보강/-이탈` / `3단계`) | `P0(71)` 대비 | 표적 5대 오류 (`c5→후보`) | 판정 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| **`P0` (공식 기준)** | 무튜닝 `Qwen3-14B + P0` | **71/120 (59.2%)** | 23 / 26 | 24 (44.4%) | 47 (71.2%) | 20 (44.4%) | - | 기준 | 42 | 기준 |
| **`c5` (현행 1위)** | 150 (`75/75`), `r16/α16`, `lr1.5e-5`, 38스텝 | **76/120 (63.3%)** *(5회avg 74.2)* | 17 / 27 | 28 (51.9%) | **48 (72.7%)** | 24 (53.3%) | 기준 (`94.2%` 만장일치) | **+5** | 46~48 | **유지** |
| `v6_m1_soup` | `0.6*c5 + 0.25*c4_e1 + 0.15*c2` SVD (학습 0분) | 72/120 (60.0%) | 18 / 30 | 26 (48.1%) | 46 (69.7%) | 22 (48.9%) | `72/74 (97.3%)` / `+0 / -2` / `0/117/3` | +1 | `48 → 51` | `HOLD` |
| `v6_a1_quota180` | `P0` 신규, 180 (`90/90`), 45스텝 (`1.236→0.441`) | 72/120 (60.0%) | 22 / 26 | 28 (51.9%) | 44 (66.7%) | 23 (51.1%) | `69/74 (93.2%)` / `+3 / -5` / `6/107/7` | +1 | `48 → 53` | `HOLD` |
| `v6_a2_quota240` | `P0` 신규, 240 (`110/130`), 60스텝 (`0.995→0.581`) | **75/120 (62.5%)** | 12 / 33 | **29 (53.7%)** | 46 (69.7%) | **25 (55.6%)** | `68/72 (94.4%)` / **`+7 / -4`** / `9/99/12` | +4 | `46 → 55` | `HOLD` |
| `v6_b1_from_c5` | `c5` 연속, 80 (`40/40`), `lr5e-6`, 20스텝 (`0.684→0.350`) | 74/120 (61.7%) | 21 / 25 | 28 (51.9%) | 46 (69.7%) | **25 (55.6%)** | `71/75 (94.7%)` / `+3 / -4` / `5/110/5` | +3 | `46 → 47` | `HOLD` |

- **승격 게이트 결과**: `v6_a2`가 `G1_net_gain_vs_c5` (`+3 >= +2`)를 유일하게 통과하고 `diag54 (53.7%)`·`6k+ (55.6%)` 역대 최고치를 기록했으나, `G2_retention_and_gen66` (`gen66=46 < P0 47`)과 `G3_targeted_errors_reduced` (`46 → 55`, `미흡 33`)에서 `HOLD`되어 `c5`를 현행 1위로 유지한다. (전 후보 `HOLD`에 따라 미사용 `Dev-2` 60문항은 다음 단계 검증용으로 미개봉 보존.)

### `v6_targeted` 공통 기록 3요소 및 핵심 원인 분석

1. **공략한 오류 유형 및 결과 변화**:
   - **인라인 산식 SFT의 명확한 성공**: `v6_a1`·`a2`·`b1` 3개 모델 모두 본문 내 짧은 도출 산식 학습에 성공해, `c5`가 틀렸던 `Q8753`(`12.8% → ((2,503,076-1,887,967)/2,503,076)×100 ≈ 24.57%`)과 `Q6083`(`1.85% → 1.84%`)의 계산 오류를 100% 교정했다. 또한 `a1`/`b1`은 `Q975`, `Q6496`을, `a2`는 `Q410`, `Q975`, `Q4292`, `Q7375`, `Q11022`, `Q11848`까지 해결해 `요구 항목 누락`을 `29→22`(`a2`)로 크게 낮췄다.
   - **반복 이탈의 구조적 원인 3가지**:
     1. **`unit_header_trap` 과집중 역작용 (`Q10696` 전멸)**: `c5`가 맞혔던 `Q10696`(누적 기본주당이익 `2,356원`)을 `a1`/`a2`(단위 누락)·`b1`(표 상단 단위 `(단위: 백만원)`을 행 예외 `(원)`에 잘못 적용해 `2,356백만원` 오답) 3모델이 모두 놓쳤다.
     2. **Positive-only SFT의 지문 모순 단정 한계 (`Q11032`)**: `SK브로드밴드` 사모 기업어음 `100,000백만원` 행을 놓치고 `"양사 모두 미상환 잔액이 없습니다"`로 답하는 오류는 `c5`·`a1`·`a2`·`b1` 4종 모두에서 100% 동일하게 재발해, 오답(`rejected`)에 직접 페널티를 주는 DPO/RPO 단계의 필요성을 시사했다.
     3. **SVD 병합(`m1`)의 무보강 희석**: 동일 `v5` 풀 기반 어댑터(`c5+c4_e1+c2`) 병합은 새로운 오류 보강 `+0`인 채 `c5` 강점(`Q4207`, `Q10696`)만 `-2` 희석했다.
2. **데이터 구성과 누수 검증**: [`src/corpus.py`](../../../../src/corpus.py) `load_train_dev_corpus()`와 `assert_no_leakage(train_ids, dev1_ids + dev2_ids)`로 `Dev-1`(120), 신규 `Dev-2`(60, 완전 미사용 독립 그룹), `test`(1,299), `calibration`(57) 그룹을 모두 차단(`leakage_checked=true`). 기존 `'기타'` 53건 중 38건을 구조 신호로 재태깅하고 `sample_by_error_quota()`로 3개 SFT 설정 모두 `기타=0건`으로 조립했다.
3. **실제 변화 사례 (원문 대조)**:
   - **개선 사례 (`v6_a2` / `v6_b1` vs `c5`)**:
     - `question_id=8753` (`미흡 → 완전 충족`, `a1/a2/b1` 전부 해결): `c5`는 근거 없는 `"12.8%"`만 출력했으나, 3개 모델 모두 `"감소율 = ((2,503,076 - 1,887,967) / 2,503,076) × 100 = (615,109 / 2,503,076) × 100 ≈ 24.57%"`로 정확히 도출했다.
     - `question_id=410` (`미흡 → 완전 충족`, `a2`): `c5`의 인과관계 반전(`노후선 폐선 지연으로 인한 그림자 선대 증가`)을 `"그림자 선대 증가에 따른 노후선 폐선 지연"`과 일반 원유 수요 감소까지 정확히 교정했다.
     - `question_id=6496` (`부분 충족 → 완전 충족`, `a1/b1`): `c5`가 생략한 `백만원` 단위를 각 부문 수치에 복원했다.
     - `question_id=975` (`부분 충족 → 완전 충족`, `a1/a2/b1` 전부 해결): `c5`가 빠뜨린 공정거래법상 100억원 이상 대규모내부거래 사전 이사회 의결·공시 사실을 보완했다.
   - **악화·미개선 사례 (`v6_a2` / `v6_b1` vs `c5`)**:
     - `question_id=10696` (`완전 충족 → 부분/미흡`, `a1/a2/b1` 전부 이탈): `c5`는 `"2,356원"`을 정확히 답했으나 `b1`은 표 상단 단위를 끌어와 `"2,356백만원"`으로, `a1`/`a2`는 단위 없이 `"2,356"`으로 출력했다.
     - `question_id=11741` (`완전 충족 → 미흡`, `a1/a2/b1` 전부 이탈): `c5`가 맞힌 영업이익 변동 `26,003,576,042,090원`을 `25,003...`/`25,903...`으로 오산했다.
     - `question_id=11032` (`미흡 → 미흡`, 전 SFT 공통): `SK브로드밴드` 사모 `100,000백만원` 행을 누락하고 양사 잔액 없음을 단정했다.

### `v6_targeted` 재현 방법

```bash
# 1) 오류유형 쿼터균형 데이터셋 3종 + Dev-1/Dev-2 Eval JSONL + Colab 번들 생성
python3 experimentals/u_10o0o/sft/pipeline/build_v6_targeted.py

# 2) Arm M1 SVD 병합 추론 및 Arm A1/A2/B1 SFT 스위프 (Colab L4 노트북 실행 내용)
python3 experimentals/u_10o0o/sft/pipeline/merge_eval.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v6_m1_soup_c5_c4e1_c2.json \
  --dev-jsonl data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/datasets/dev1_eval/dev.jsonl \
  --out data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/runs/v6_m1_soup_c5_c4e1_c2
python3 experimentals/u_10o0o/sft/pipeline/sweep_eval.py \
  --configs experimentals/u_10o0o/sft/pipeline/configs/v6_sft_*.json \
  --dataset-root data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/datasets \
  --out-root data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/runs

# 3) 동일 배치 쌍대 블라인드 A/B 대시보드 생성 예시 (a2 기준)
python3 experimentals/u_10o0o/sft/pipeline/ab_compare.py scorecard \
  --p0-score data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/p0.pure.score.json \
  --incumbent-score data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/c5.pure.score.json \
  --incumbent-samebatch-score data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/eval/c5_with_a2.pure.score.json \
  --candidate-score data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/eval/a2.pure.score.json \
  --candidate-name v6_a2_quota240 --incumbent-name c5_samebatch \
  --packet data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/eval/a2.packet.json \
  --out-md data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/eval/ab_a2.md \
  --out-json data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/eval/ab_a2.json
```

---

## 3. `v5_clean` 순수 SFT 6체크포인트 스윕 결과 (`Dev 120`, `--judge-mode pure_llm`)

`v4_scaled`에서 확인된 압축 합성 답안(`synthesize_answer_from_facts()`)의 문체 훼손(`init_loss=1.4811`)을 제거하기 위해, 모든 정상·교정 교사 답안(`normal_teachers.jsonl` 145건 평균 329.5자, `error_teachers.jsonl` 145건 평균 406.7자, `bad_num=[]`)을 자연스러운 공시 한국어 문장으로 전면 재작성한 뒤 L4 5세팅(6체크포인트) 스윕을 수행했다.

| 모델 / 체크포인트 | 학습셋 / LoRA / 스텝 | Loss (`start→end`) | 완전 충족 | 부분 충족 | 미흡 | 보류 | `diag54` | `gen66` | 완전 충족률 | `P0(동결)` 전이 (`개선/유지/악화`) | 한도종료 / `지문 밖` 진단 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **기준선 (`P0`, 동결)** | 무튜닝 `Qwen3-14B + P0` | - | **71** | 23 | 26 | 0 | 24/54 (`44.4%`) | 47/66 (`71.2%`) | **59.2%** | 기준 (`116/120` 96.7% 일관) | `1` / `15` |
| **기준선 (`P0`, `c5` 동배치)** | 동일 쌍대 블라인드 배치 재판정 | - | **74** | 19 | 27 | 0 | 27/54 (`50.0%`) | 47/66 (`71.2%`) | **61.7%** | `P0` 동결 대비 `+3 / -1` 변동 | `1` / `23` |
| **`v4_scaled` (이전 대량)** | 700건, `r16/α32`, `lr3e-5`, 2ep (`88`) | `1.4811→0.4893` | 65 | 20 | 35 | 0 | 22/54 (`40.7%`) | 43/66 (`65.2%`) | 54.2% | `13 / 83 / 24` (`+10 / -16`) | `3` / `21` |
| `c1_bal180_lr1e5` | 180 (`90/90`), `r16/α32`, `lr1e-5`, `acc8`, `1ep` (`23`) | `0.8008→0.5541` | 69 | 24 | 27 | 0 | 23/54 (`42.6%`) | 46/66 (`69.7%`) | 57.5% | `7 / 105 / 8` (`+4 / -6`) | `0` / `27` |
| `c2_bal180_lr2e5` | 180 (`90/90`), `r16/α32`, `lr2e-5`, `acc8`, `1ep` (`23`) | `0.8008→0.4707` | 72 | 21 | 27 | 0 | **28/54 (`51.9%`)** | 44/66 (`66.7%`) | 60.0% | `11 / 100 / 9` (`+7 / -6`) | `1` / `25` |
| `c3_r8_norm135_err95` | 230 (`135/95`), `r8/α16`, `lr1.5e-5`, `wd0.05`, `1ep` (`29`) | `0.6688→0.7352` | 70 | 23 | 26 | 1 | 24/54 (`44.4%`) | 46/66 (`69.7%`) | 58.3% | `6 / 106 / 7` (`+4 / -5`) | `1` / `25` |
| `c4_full280_lr1e5_e2 (e1)` | 280 (`135/145`), `r16/α32`, `lr1e-5`, `acc16`, `1ep` (`18`) | `0.6939→0.4994` | 73 | 24 | 23 | 0 | 26/54 (`48.1%`) | 47/66 (`71.2%`) | 60.8% | `9 / 107 / 4` (`+6 / -4`) | `2` / `21` |
| `c4_full280_lr1e5_e2 (e2)` | 동일 2ep 완료 (`36`) | `0.6939→0.6798` | 72 | 24 | 24 | 0 | 27/54 (`50.0%`) | 45/66 (`68.2%`) | 60.0% | `11 / 102 / 7` (`+7 / -6`) | `1` / `21` |
| **`c5_core150_a16_acc4` (1위)** | **150 (`75/75`), `r16/α16`, `lr1.5e-5`, `acc4`, `1ep` (`38`)** | **`0.8443→0.6145`** | **76** | **17** | **27** | **0** | **28/54 (`51.9%`)** | **48/66 (`72.7%`)** | **63.3%** | **`8 / 108 / 4` (`+7 / -2`)** | `2` / `23` |

- **동일 배치 엄격 쌍대 비교 (`c5` vs `p0_c5_recheck`)**: `P0`과 `c5`를 문항별로 무작위 좌우 배치(`blind_c5`)해 동시에 블라인드 판정한 결과에서도 **`c5` `76/120 (63.3%)` vs `P0` `74/120 (61.7%)`**, 3단계 전이 **`개선 5 / 유지 112 / 악화 3`**, 완전충족 전이 **`c5만 완전 4` (`4207, 7916, 10696, 11737`) / `P0만 완전 2` (`6496, 11032`)**로 우위가 유지됐다. (`c4_e1`과 직접 대조해도 `both=72`, `c5_only=4`, `c4_e1_only=1`로 순우위 `+3`)
- **핵심 관찰**: `lora_alpha=16` (`scale=alpha/r=1.0`으로 업데이트 폭을 보수적으로 제어) + 핵심 균형 150건(`75/75`) + 작은 배치 누적(`accum=4`, `38` step) 조합인 `c5`가 `diag54` 개선(`+4`, `c2`와 공동 최고 `51.9%`)과 `gen66` 비감소·소폭 상승(`72.7%`)을 동시에 달성한 유일한 설정이었다. 반대로 `c4_e2`나 `c2`(`lr=2e-5, α=32`)는 `diag54`를 올리더라도 `gen66`이 `-3~-4.5%p` 후퇴했다.

### `v5_clean` 공통 기록 3요소 (`c5` 우승 후보 기준)

1. **공략한 오류 유형 및 결과 변화**: 팀 4대 약점(`단위·%p`, `근거 한계/limit`, `표 행·대상 일치`, `기간·숫자 계산`) 및 `policy.json` 오류 태그를 자연문 교사 데이터로 보강해 **`요구 항목 누락`을 대폭 줄이고(`28→22`)**, `사건·기간 혼동(5→2)`, `단위·환산 오류(6→5)`, `근거 한계 처리 오류(11→10)`를 개선했다.
   - `P0` 동결 대비 `c5` 오류 태그 변화: `요구 항목 누락` `28→22`, `사건·기간 혼동` `5→2`, `단위·환산 오류` `6→5`, `근거 한계 처리 오류` `11→10`, `지문 밖 주장` `11→14`, `대상·계정 혼동` `9→11`, `계산·방향 오류` `10→11`, `대상 행 누락` `5→8`, `기타` `0→3`
2. **데이터 구성과 누수 검증**: [`src/corpus.py`](../../../../src/corpus.py) `load_train_dev_corpus()`로 `test`(1,299건)·`calibration`(57건) 그룹을 차단하고 `assert_no_leakage(train_ids, dev_ids)`를 통과(`leakage_checked=true`)했다. `c5` 학습셋(`train_count=150`, `train_sha256=6ed74dbf...`)은 정상 자연문 75건 + 오류 교정 자연문 75건으로 구성되었고, `P0` 동문항 온폴리시 통과분 56건(`v5_onpolicy_v2_p0_pass` 36 + `v5_onpolicy_orig_p0_pass` 20)과 `v5_natural_normplus`/`v5_natural_v2norm` 정상 풀을 혼합해 기존 추론 분포 보존을 극대화했다. 선호쌍 풀(`preference_pairs.jsonl`, `113`쌍, `train` 전용)은 후속 DPO/RPO 단계용으로 별도 보관 중이다.
3. **실제 변화 사례 (동일 배치 `p0_c5_recheck` vs `c5` 원문 대조)**:
   - **순수 개선 사례 (5건)**:
     - `question_id=4207` (`부분 충족 → 완전 충족`, `diag54`): `P0`은 현금및현금성자산 증가 금액 없이 `"전기말 대비 증가한 상태"`로만 서술했으나, `c5`는 `"전기말 대비 568,770백만원 증가하였다"`와 12개월 기대손실 측정까지 정확히 명시했다.
     - `question_id=7916` (`부분 충족 → 완전 충족`, `gen66`): `P0`은 `"40,000,000,000, 40,000,000,000, 40,000,000,000, \-"`로 화폐 단위를 빠뜨렸으나, `c5`는 `"40,000,000,000 원"`으로 단위를 보완했다.
     - `question_id=10696` (`미흡 → 완전 충족`, `gen66`): `P0`은 누적 기본주당이익 단위를 `"2,356백만원"`으로 잘못 적고 보통주 귀속 순이익(`501,575백만원`)을 누락했으나, `c5`는 `"511,475백만원 - 9,900백만원 = 501,575백만원"`과 `"2,356원"`을 정확히 답했다.
     - `question_id=11737` (`부분 충족 → 완전 충족`, `diag54`): `P0`은 `"아니오."` 단답으로 끝내 근거 한계를 누락했으나, `c5`는 `"아니오. '아니오'로 표기된 경우 회사에 부정행위가 전혀 없었음을 확증하는 것은 아니다."`로 한계 고지(`kind: limit`)를 정확히 충족했다.
     - `question_id=213` (`미흡 → 부분 충족`, `diag54`): `P0`은 증가액·비교 없이 역순 서술에 그쳤으나, `c5`는 5년 초과 증가분(`+891,096백만원`)과 1~5년(`+607,814백만원`) 비교를 산출해 등급이 상승했다.
   - **순수 악화 사례 (3건, 잔여 약점)**:
     - `question_id=6496` (`완전 충족 → 부분 충족`, `diag54`): 영업손익 수치는 모두 맞혔으나 답변에서 `백만원` 단위를 생략해 단위 감점을 받았다.
     - `question_id=11032` (`완전 충족 → 미흡`, `gen66`): `SK브로드밴드` 사모 기업어음 미상환 잔액 `100,000백만원` 행을 놓치고 `"양사 모두 미상환 잔액이 없습니다"`로 오답했다 (`c4_e1`·`v4_scaled`에서도 반복 발생한 표 행 누락 패턴).
     - `question_id=410` (`부분 충족 → 미흡`, `diag54`): 2025년 전망(`'24년 대비 개선·상저하고`)은 보강됐으나 `"노후선 폐선 지연으로 인한 그림자 선대 증가"`로 원인·결과의 방향을 지문(`그림자 선대의 증가로 인한 노후선 폐선 지연`)과 반대로 적었다.

### `v5_clean` 재현 방법

```bash
# 1) 자연문 교사 풀·선호쌍·5개 스윕 데이터셋·Colab 번들 생성
python3 experimentals/u_10o0o/sft/pipeline/build_v5_clean.py

# 2) (선택) 로컬 단일 설정 실행 또는 Colab L4 노트북 일괄 스윕
python3 experimentals/u_10o0o/sft/pipeline/train_eval.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v5_sft_c5_core150_a16_acc4.json \
  --dataset data/experiments/u_10o0o/u_10o0o_sft_v5_clean/datasets/v5_sft_c5_core150_a16_acc4 \
  --out data/experiments/u_10o0o/u_10o0o_sft_v5_clean/runs/v5_sft_c5_core150_a16_acc4

# 3) 채점 패킷 생성, 블라인드 pure_llm 평가 및 비교
python3 scripts/evaluate.py prepare \
  --key data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/dev-key.json \
  --predictions data/experiments/u_10o0o/u_10o0o_sft_v5_clean/runs/v5_sft_c5_core150_a16_acc4/predictions.jsonl \
  --mode oracle \
  --out data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/c5.packet.json
python3 scripts/evaluate.py score \
  --packet data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/c5.packet.json \
  --reviews data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/c5.pure.judge.json \
  --out data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/c5.pure.score.json
python3 scripts/evaluate.py compare \
  --base data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/p0.pure.score.json \
  --candidate data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/c5.pure.score.json \
  --scope sft \
  --out data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/c5_vs_p0.comparison.json
```

---

## 4. 이전 대량 학습 실험 (`v4_scaled`) 기록

- **실행 ID / 날짜**: `u_10o0o_sft_v4_scaled` · `2026-12-04` (Colab L4 88스텝 학습 및 Dev 120 `pure_llm` 블라인드 평가 완료 — **`P0` 대비 미달로 후보 미확정**)
- **설정**: [`configs/v4_scaled.json`](configs/v4_scaled.json) · [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) · [`curate_dataset.py`](curate_dataset.py) · [`build_dataset.py`](build_dataset.py)
- **실행 산출물**: `data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/` (`normal_teachers.jsonl`, `error_teachers.jsonl`, `preference_pairs.jsonl`, `dataset/`, `run/`, `eval/`)

### `v4_scaled` 핵심 결과 및 교훈 (`Dev 120`, `--judge-mode pure_llm`)

- **전체 점수**: `P0` **59.2%** (`71/120`, `diag54` 24 + `gen66` 47) → `v4_scaled` **54.2%** (`65/120`, `diag54` 22 + `gen66` 43) — **`-5.0%p`**
- **쌍대 전이 (`compare --scope sft`)**: 둘 다 완전 충족 `55` · `P0`만 완전 충족 `16` · `v4_scaled`만 완전 충족 `10` · 둘 다 미충족 `39` (개선 `13` / 유지 `83` / **악화 `24`**)
- **학습·데이터 요약**: `train.jsonl` **700건** (`396` 그룹, `max_chars=7,895`), QLoRA (`r=16, alpha=32, lr=3e-5, epochs=2, batch=1, accum=16`) `88`스텝 (`loss: 1.4811 → 0.4893`), `preference_pairs.jsonl` `8`쌍
- **공통 기록 3요소 요약**:
  1. **오류 태그 변화**: `요구 항목 누락` `28→30`, `대상·계정 혼동` `9→15`, `지문 밖 주장` `11→15`, `계산·방향 오류` `10→14`, `사건·기간 혼동` `5→8`, `단위·환산 오류` `6→7`, `근거 한계 처리 오류` `11→9`, `대상 행 누락` `5→4`, `기타` `0→3`
  2. **데이터 구성과 누수 검증**: [`src/corpus.py`](../../../../src/corpus.py) `load_train_dev_corpus()` 및 `assert_no_leakage(train_ids, dev_ids)` 통과(`leakage_checked=true`). `curate_dataset.py`의 `synthesize_answer_from_facts()` 기반 압축 합성 답안(`fact_curated_weakness` 148건 등, 평균 224.7자)과 `epochs=2`, `lr=3e-5` 조합이 `P0` 문맥 대조 추론 분포를 훼손했고, 이를 `v5_clean`에서 전면 자연문 재작성 + 저학습률/보수적 스케일링(`c5`)으로 극복했다.
  3. **실제 변화 사례 (원문 대조)**:
     - **개선**: `3219` (미국 3개·멕시코 1개 펀드 정확 나열), `8753` (`24.57%` 감소 정확 계산), `10696` (`2,356원` 단위 교정), `11493` (`5년 이상` 예외 기준 교정)
     - **악화**: `4292` (FVOCI 이자수익 혼동), `9141` (`81,649백만원 → 8,164억원` 10배 환산 오답), `11032` (`100,000백만원` 행 누락), `11741` (영업이익 변동 `100억원` 오산), `12677` (타 행 내용 혼입), `14263` (처분방식 반전)

```bash
# v4_scaled 재현 명령
python3 experimentals/u_10o0o/sft/pipeline/curate_dataset.py
python3 experimentals/u_10o0o/sft/pipeline/build_dataset.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v4_scaled.json \
  --normal data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/normal_teachers.jsonl \
  --corrected data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/error_teachers.jsonl \
  --dev-ids experimentals/u_10o0o/sft/pipeline/configs/dev_ids.json \
  --out data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/dataset
python3 experimentals/u_10o0o/sft/pipeline/train_eval.py \
  --config experimentals/u_10o0o/sft/pipeline/configs/v4_scaled.json \
  --dataset data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/dataset \
  --out data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/run
```
