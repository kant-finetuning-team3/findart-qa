# FinDart RAG 실험 리포트 (`H0 → H5 v6` Precision-Span Tool-RAG + 배포 SFT 종단간 검증)

- **실행 ID / 날짜**: `adaptive-crag-v1` + `precision-span-v6` + `sft-e2e-v14` · `2026-12-09` *(상위 Judge 교차 재채점 `2026-12-10`)*
- **비교 기준선**: [`src/rag/`](../../../../src/rag/) (`BM25RetrieverAssembler`: `top1_p0` / `top3_multidoc`) 및 [`company_resolution/report.md`](../../archive/rag_company_resolution/report.md) (`issuer-rag-structure-v5`)
- **설정 · 코드 커밋**: [`experiments.json`](configs/experiments.json) · [`dev_v2_120_ids.json`](configs/dev_v2_120_ids.json) · [`dialogues_v2.json`](configs/dialogues_v2.json) · 기준 커밋 `ffa1925` (이후 공용 모듈 통합·메타 정합화 반영)
  - 배포 SFT 모델 (고정): [`aicampusLLM/team03`](https://huggingface.co/aicampusLLM/team03) (`v14_a1_postthink_dual`, Base `qwen3-14b-base`, vLLM 0.11.0 `--max-model-len 8192`)
  - 공용 재사용 모듈: [`src/rag/crag/chunking.py`](../../../../src/rag/crag/chunking.py) · [`src/rag/crag/luna_client.py`](../../../../src/rag/crag/luna_client.py) · [`src/evaluation/io.py`](../../../../src/evaluation/io.py) (`build_run_metadata`, `is_loopback_url`)
  - 1차(고회수 `H1~H4`, 승격 완료 코어는 `src/rag/crag/` 참조): [`structure_db.py`](../../../../src/rag/crag/structure_db.py) · [`hybrid_retriever.py`](../../../../src/rag/crag/hybrid_retriever.py) · [`assembler.py`](../../../../src/rag/crag/assembler.py) · [`routing_v2.py`](../../../../src/rag/crag/routing_v2.py) · [`graph.py`](graph.py)
  - 2차(정밀발췌 `H5` + 이중 채점 + 배포 SFT 종단간 평가, 승격 완료 코어는 `src/rag/crag/` 참조): [`semantic_indexer.py`](../../../../src/rag/crag/semantic_indexer.py) · [`span_assembler.py`](../../../../src/rag/crag/span_assembler.py) · [`tools_v2.py`](../../../../src/rag/crag/tools_v2.py) · [`precision_graph.py`](../../../../src/rag/crag/precision_graph.py) · [`run_precision_sweep.py`](run_precision_sweep.py) · [`run_sft_endpoint_eval.py`](run_sft_endpoint_eval.py)
- **실행 산출물**: `data/experiments/u_10o0o/rag_adaptive_crag/` (Git 제외, 각 실행 디렉터리에 `run.json` 표준 메타 기록)
  - 구조·시맨틱 DB: `catalog_v2.sqlite3` (`doc_semantic` 905건, `table_semantic` 2,307건, `section` 6,176건, `filing_table` 2,350건, `row_group` 1,971건, `footnote_link` 5,721건, `total_row` 369건)
  - 오프라인 3축·이중 채점: `step5_precision_sweep/axis_a_120_pareto_v5.json`, `step5_precision_sweep/axis_b_100_pareto_v5.json` *(과거 비교 기록)*, `step4_multiturn/results_v5.json`
  - 실배포 SFT Dev 120 종단간 결과: `sft_compare_inputs_v6/`, `sft_eval_dev120_p0lock/`, `sft_eval_dev120_b512g/`, `sft_eval_dev120_v6_b896_chk/`
  - **공식 Hold-out Test 200 (`test-200.json`) 1회 최종 검증 결과**: `test200_official_v6/` (`blind_rejudge_neon/`에 `gemini-4-neon` 20-샤드 통합 블라인드 재채점·쌍대 비교 결과 병행 보관)

---

## 1. 핵심 결과 요약

### 1.1 공식 Hold-out Test 200 (`test-200.json`, `N=200`) 1회 최종 검증 결과

Dev 120에서 동결한 상위 후보 3종과 팀 기준선(`H0_top3`)을 공식 프롬프트·RAG 평가 세트([`configs/evaluation/v1/sets/test-200.json`](../../../../configs/evaluation/v1/sets/test-200.json), `N=200`)에서 각 1회 실행했습니다. 1차 경량 채점(`gpt-6-luna`, `effort=low`)에 이어, 4개 Arm 유효 문항 794건 전체를 하나의 익명·무작위 20-샤드로 통합해 공식 [`scripts/evaluate.py`](../../../../scripts/evaluate.py) (`pure_llm` 6-앵커 블라인드 Judge **`gemini-4-neon`**, `effort=high`, `subagents-20shard-blind-2026-12-10`)로 재채점·쌍대 비교해 교차 검증을 완료했다.

#### 종단간 정확도 · 환각 · 지연(평균 / P50 / P95) 통합표 (`gemini-4-neon` 20-샤드 통합 블라인드 기준)

| 파이프라인 + 생성 모드 (`test-200`, `N=200`) | **완전 충족 (`Full Pass`)** *(보류 제외)* | `1차 Luna` 참고 | 부분 / 미흡 / 실패 / 보류 | **Judge 충분 근거율** | **근거 충분 시 독해율** | **근거 부족 무환각 기권율** | 지문 밖 주장(환각) | 평균 입력 토큰 | 추론 지연 `Mean / P50 / P95` *(6병렬)* |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `H0_top3` (`p0lock`, 클램핑 보정) | `84 / 200 (42.0%)` *(43.3%)* | 79 (39.5%) | 19 / 85 / 6 *(원본 초과 66)* / 6 | 153/200 (76.5%) | 54.9% (84/153) | 72.5% (29/40) | 26건 *(핵심 23)* | 6,344 | 50.8s / 35.3s / 144.9s |
| **`H5_Balanced_v6` (`p0lock`, 저지연 모드)** | **`114 / 200 (57.0%)`** *(60.6%)* | 100 (50.0%) | 19 / 55 / **0** *(초과 0)* / 12 | 169/200 (84.5%) | 66.9% (113/169) | 69.0% (20/29) | 17건 *(핵심 14)* | **1,737** | **27.9s / 19.0s / 76.2s** |
| **`H5_Balanced_v6` (2-Stage `b512g`, 순수 `P0`, 실서비스 추천)** | **`125 / 200 (62.5%)`** ***(66.5%)*** | 117 (58.5%) | **16 / 47 / 0 *(초과 0)* / 12** | **168/200 (84.0%)** | **73.8% (124/168)** | **80.0% (24/30)** | **`16건` *(핵심 13, -43.5%)*** | **1,733** | **90.4s / 84.1s / 147.7s** |
| `H5_Balanced_v6` (2-Stage `b896` + Stage-1 체크리스트) | `124 / 200 (62.0%)` *(66.7%)* | 119 (59.5%) | 21 / 41 / **0** *(초과 0)* / 14 | 167/200 (83.5%) | 73.7% (123/167) | **87.1% (27/31)** | `16건` *(핵심 10)* | 1,984 | 156.8s / 147.6s / 311.4s\* |

- **RAG 검색·정밀발췌 구간 지연 (`H5_Balanced_v6`, `test-200`, `N=200`)**: `Mean 2.53s / P50 1.89s / P95 5.04s / Max 12.21s` (`EffAll 155/200 = 77.5%`, 평균 `2,474.9`자 `-74.9%`, 신호 밀도 `3.8×`).
- **공식 쌍대 비교 (`scripts/evaluate.py compare --scope pipeline`, 양측 부호 검정, `gemini-4-neon`)**:
  - `H0_top3 (p0lock)` → `H5_v6 (p0lock)`: `both=71, base_only=12, cand_only=42, pending=14` (**순증 `+30 / +15.0%p`, `p=5.21e-5`**)
  - `H0_top3 (p0lock)` → **`H5_v6 (b512g)`**: `both=68, base_only=13, cand_only=57, pending=13` (**순증 `+44 / +22.0%p`, `p=1.03e-7`**)
  - `H0_top3 (p0lock)` → `H5_v6 (b896+체크리스트)`: `both=72, base_only=11, cand_only=52, pending=15` (**순증 `+41 / +20.5%p`, `p=1.67e-7`**)
  - `H5_v6 (p0lock)` → `H5_v6 (b512g)`: `both=97, base_only=13, cand_only=25, pending=17` (**순증 `+12 / +6.0%p`, `p=0.0730`**)
  - `H5_v6 (b512g)` → `H5_v6 (b896+체크리스트)`: `both=110, base_only=12, cand_only=12, pending=17` (**순증 `0`, `p=1.000`, 완전 동률**)
- **Judge 교차 검증 (`gpt-6-luna low` vs `gemini-4-neon high`, `N=794` 유효 문항)**:
  - 4범주 완전 일치 **83.8% (665/794, κ=0.729)** · 보류 제외 3등급 일치 **88.4% (662/749, κ=0.796)** · 완전 충족 이진 일치 **90.4% (718/794)**.
  - 1차 `gpt-6-luna (low)`는 점수를 부풀린 것이 아니라 오히려 더 보수적(`-4~7%p`)이었으며, 주요 불일치는 ① `Luna`가 동치 표현(`Q499`의 `-` 미기재 표현 등)을 `부분 충족`으로 깎은 45건, ② `Q6297`·`Q7556`·`Q7562`·`Q9331`·`Q9381`·`Q9388`·`Q9451`(KAPES 건수) 등 타 팀원도 독립 보고한 채점표-원문 충돌 문항을 `Luna`가 `미흡` 처리한 반면 `Neon`이 `판정 보류(null)`로 분류한 25건이다.
- **실서비스 파레토 최종 판정**: Hold-out Test 200 상위 Judge 재검증 결과 **`H5_Balanced_v6 + 2-Stage b512g (순수 P0)` (`125/200, 62.5%`, 보류 제외 `66.5%`, 핵심 환각 `-43.5%`, 근거부족 무환각 기권율 `80.0%`, `P95 147.7s`)**가 정확도·안정성·지연의 단독 최적 균형점이며, 빠른 응답 모드는 **`H5_Balanced_v6 + p0lock` (`114/200, 57.0%`, `P95 76.2s`)**가 최적이다. (\*`b896+체크리스트`는 생성 토큰 `+20.5%` 증가 + 공용 L4 서버 혼잡 영향으로 지연이 약 2배 늘어난 반면, `b512g` 대비 쌍대 비교에서 `12:12` 완전 동률(`p=1.000`)로 채택 실익이 없음을 확정했다.)

---

### 1.2 배포 SFT 종단간 검증 (`v14_a1_postthink_dual` 고정, 무누수 Dev 120)

튜터가 배포한 Hugging Face Dedicated vLLM 0.11.0 서버(`qwen3-14b-base` + `v14_a1_postthink_dual`, `--max-model-len 8192`)에서 동일 무누수 Dev `120`문항을 추론하고, 공식 [`scripts/evaluate.py`](../../../../scripts/evaluate.py) (`pure_llm` 6-앵커 블라인드 Judge `gpt-6-luna`, `effort=low`)로 채점·쌍대 비교한 누적 결과다.

| 파이프라인 + 생성 모드 | **완전 충족 (`Full Pass`)** | 부분 충족 | 미흡 | 8,192 초과 실패 *(원본)* | **Judge 충분 근거율** | **근거 충분 시 14B 독해율** | 지문 밖 주장(환각) | 평균 입력 토큰 | 추론 지연 `P50` *(6병렬)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `H0_top3` (`p0lock`, 미보정 원본) | `37 / 120 (30.8%)` | 17 | 26 | **40건** | 70/120 (58.3%) | 52.9% (37/70) | - | 5,450+ | 27.3s |
| `H3_HighRecall` (`p0lock`, 미보정 원본) | `44 / 120 (36.7%)` | 16 | 23 | **37건** | 75/120 (62.5%) | 58.7% (44/75) | - | 4,697+ | 26.3s |
| `H0_top3` (`p0lock`, `max_tokens` 클램핑 보정) | `59 / 120 (49.2%)` | 26 | 34 | 1 *(원본 40)* | 102/120 (85.0%) | 57.8% (59/102) | 30건 | 6,109 | 31.9s |
| `H3_HighRecall` (`p0lock`, `max_tokens` 클램핑 보정) | `59 / 120 (49.2%)` | 26 | 26 | 9 *(원본 37)* | 102/120 (85.0%) | 57.8% (59/102) | 24건 | 5,413 | 32.7s |
| `H5_Balanced_low` (`p0lock`) | `63 / 120 (52.5%)` | 30 | 27 | **0** *(원본 0)* | **107/120 (89.2%)** | 58.9% (63/107) | 22건 | **1,613** | **16.4s** |
| `H5_UltraTight_low` (`p0lock`) | `63 / 120 (52.5%)` | 33 | 24 | **0** *(원본 0)* | 99/120 (82.5%) | 63.6% (63/99) | 22건 | **797** | **13.5s** |
| `H5_UltraTight_low` (2-Stage `b512g`) | `61 / 120 (50.8%)` | 37 | 22 | **0** *(원본 0)* | 97/120 (80.8%) | 62.9% (61/97) | 17건 | 793 | 61.2s |
| `H5_Balanced_low` (`Adaptive Post-Think`) | `66 / 120 (55.0%)` | 32 | 22 | **0** *(원본 0)* | 105/120 (87.5%) | 62.9% (66/105) | - | 1,610 | 74.3s |
| `H5_Balanced_low` (2-Stage `b512g`, `v5`) | `68 / 120 (56.7%)` | 32 | 20 | **0** *(원본 0)* | 105/120 (87.5%) | 64.8% (68/105) | 18건 | 1,609 | 75.5s |
| **`H5_Balanced_v6` + Stage-1 체크리스트 + `think=896` (최종 우승)** | **`74 / 120 (61.7%)`** | **26** | **20** | **0** *(원본 0)* | **107/120 (89.2%)** | **`69.2% (74/107)`** | **`15건`** | **1,863** | **74.2s** |

### 공식 쌍대 비교 (`scripts/evaluate.py compare --scope pipeline`)
- **`H0_top3 (p0lock, 클램핑)` → `v6 (H5_Balanced_v6 + Stage-1 체크리스트 + think=896)`**: `both=50, base_only=9, cand_only=24` (**순증 `+15문항 (+12.5%p)`**, 미보정 원본 대비 **`+37문항 (+30.8%p)`**). 부분+완전 충족 `85 → 100/120 (83.3%)`, 실제 지문 밖 주장(환각) `30 → 15건 (-50.0%)`.
- **`v5 (H5_Balanced + 2-Stage b512g)` → `v6 (Stage-1 체크리스트 + think=896 + RAG v6)`**: `both=62, base_only=6, cand_only=12` (**순증 `+6문항 (+5.0%p)`**, SFT 재학습 `0회`).
  - `v5` 오답 해부에서 확인된 3대 병목(Stage-1 `<think>` 512토큰 절단 `31→15건`, 세부 항목·상대변화율·산술 `0.01%` 오차 `Q133`/`Q4255`, 표 첫 셀 공백 상위 기간행 누락 `Q6521`·명시 회사 타사 보조문서 차단)을 **Stage-1(`qwen3-14b-base`) 전용 체크리스트(Stage-2 `v14` LoRA는 원문 `P0` 유지)**와 결정론적 표 조립 보강으로 해결했으며, 지연도 `P50 75.5s → 74.2s`로 오히려 단축됐다.

### 실서비스 1인 채팅 체감 지연 (`concurrency=1`, `H5_Balanced_low` 대표 3문항 실측)
- **RAG 구간 (`gpt-6-luna`, `effort=low`)**: `Dev 120` 전체 `P50 1.72초 / P95 4.29초` (대표 3문항 `1.44~2.55초`).
- **단일 사용자 총 E2E (RAG + L4 14B SFT)**:
  - **`p0lock` (`52.5%`)**: 일반 조회·중간 복합 질의 **`~8.0초`** (장문 327토큰 답변 `22.2초`).
  - **정식 2-Stage Post-Think (`56.7~61.7%`)**: 일반 조회 **`20.2초`**, 중간 복합 **`32.8초`**, 장문 복합 **`45.8초`**.

---

## 2. 공통 기록 3요소 및 오프라인 3축·멀티턴 검증 (`v5`)

1. **공략한 오류 유형**: 다문서 노이즈로 인한 8,192 토큰 초과 실패, 표 단위·연결/별도 기준·상위 기간행 누락(`Q6521`), 세부 항목·상대변화율·산술 오차(`Q133`/`Q4255`), 근거 부족 시 지문 밖 주장(환각).
2. **데이터 구성과 누수 검증**: 오프라인 시맨틱 전처리 DB는 전체 공시 `905`건 원문(`text` + `source_references`, QA·Test 0% 참조)만 사용했고, 신규 개발·비교는 무누수 `dev_v2_120_ids.json`(`N=120`)으로 단일화했으며 Hold-out `test-200.json`은 동결 후보 1회 최종 검증에만 사용했다.
3. **실제 변화 사례 (원문 대조)**: `Q6521`(표 첫 셀 공백 상위 기간행 자동 첨부로 누락 해소), `Q133`/`Q4255`(Stage-1 체크리스트+`think=896`으로 상대변화율 검산 개선), `Q8333`(저유사도 컷오프 적용 시 보완 문서 절단으로 악화 확인 후 기각·되돌림).

- **오프라인 시맨틱 전처리 DB**: 전체 공시 `905`건 원문(`text` + `source_references`, QA·Test 0% 참조)을 `gpt-6-luna`로 1회 태깅(`LLM 895건` + HTTP 400 안전필터 폴백 `10건`, 표 요약 `2,307건`).
- **이중 채점 기준** ([`run_precision_sweep.py`](run_precision_sweep.py)): `StrictAll`(`document_id` 고정)과 동일 회사·100% 원문 정규화 일치 대체 출처 지표 **`EffAll` (`Same-Co ExactNorm`, 거짓양성 0%)** 병기.

### 2.1 Axis A — 무누수 신규 Dev 120 (`dev_v2_120_ids.json`, `N=120`)

| 구분 (Arm) | `Hit@5` | `InCtx` (`Eff`) | `StrictAll` | **`EffAll` (`Same-Co ExactNorm`)** | `LineRec` | 평균 문자 | 비정답 노이즈 | 신호 밀도 | 단일 문서율 | 1스텝 비율 | RAG 지연 `P50 / P95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `H0_top3` (`src/rag.py`) | 106 | 93 (96) | 86 (71.7%) | 90 (+4alt, 75.0%) | 0.7230 | 9,465.5 | 72.2% | 4.7% | 0.0% | - | 5.3ms / 9.4ms |
| `H1a_no_luna` (Contextual RRF) | 110 | 104 (106) | **102 (85.0%)** | **104 (+2alt, 86.7%)** | 0.8250 | 9,511.8 | 70.2% | 4.9% | 0.0% | - | 62.2ms / 85.2ms |
| `H3_HighRecall` | **111** | **105 (107)** | **102 (85.0%)** | **104 (+2alt, 86.7%)** | **0.8326** | 8,546.7 | 64.1% | 5.5% | 15.0% | 83.3% | 2.43s / **3.61s** |
| **`H5_Balanced_low`** | 110 | 94 (**99**) | **89 (74.2%)** | **94 (+5alt, 78.3%)** | **0.7869** | **2,335.4** | **42.8%** | **18.0% (3.8×)** | **60.8%** | **75.8%** | **1.72s** / 4.29s |
| `H5_Precision_low` (`ultra_tight`) | 110 | 92 (96) | 79 (65.8%) | 83 (+4alt, 69.2%) | 0.7534 | **1,102.0** | **30.2%** | **37.8% (8.0×)** | **89.2%** | **75.8%** | **1.72s** / 4.29s |

### 2.2 과거 비교 기록 — 레거시 Dev 100 ([`rag-dev-ids.json`](../../archive/rag_company_resolution/fixtures/rag-dev-ids.json), `N=100`, 누수 세트) & Axis C 멀티턴

> **참고**: `rag-dev-ids.json`은 과거 `structure-v5` 기준선과 동일 문항 대조를 위해 기록한 레거시 세트(SFT 학습 풀과 일부 문항 중복 가능)로, 현재 `configs/experiments.json` 및 모든 스윕 CLI에서 참조를 제거했다. 신규 평가·비교는 무누수 [`dev_v2_120_ids.json`](configs/dev_v2_120_ids.json)만 사용한다.

| 구분 (Arm) | `Hit@5` | `InCtx` (`Eff`) | `StrictAll` | `EffAll` | `LineRec` | 평균 문자 | 비정답 노이즈 | 신호 밀도 | 단일 문서율 | RAG `P50 / P95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 기존 `structure-v5` (Luna `medium`) | 95 | 68 | 55 | - | 0.5007 | - | - | - | - | - |
| `H0_top3` (`src/rag.py`) | 92 | 87 (89) | 80 | 83 (+3alt) | 0.6993 | 9,471.0 | 73.2% | 4.9% | 0.0% | 4.9ms / 9.5ms |
| `H3_HighRecall` | **99** | 93 (93) | **91** | **91** | **0.8497** | 7,523.0 | 59.1% | 6.6% | 25.0% | 2.09s / 3.10s |
| **`H5_Balanced_low`** | **99** | 86 (87) | 79 | **80 (+1alt)** | 0.7114 | **2,302.6** | **33.0%** | **19.9% (4.0×)** | **67.0%** | **1.73s** / **3.08s** |
| `H5_Precision_low` (`ultra_tight`) | **99** | 81 (82) | 73 | 74 (+1alt) | 0.6725 | **1,174.0** | **23.2%** | **38.4% (7.8×)** | **94.0%** | **1.73s** / **3.08s** |

- **Axis C 멀티턴 30턴 시나리오 (`H4`, [`dialogues_v2.json`](configs/dialogues_v2.json))**: **`30 / 30 (100.0%)`** 통과(`results_v5.json`).

### 2.3 후속 절제 검증 (`v7`: 장거리 단위·기준줄 상속, 저유사도 컷오프 기각, 실서비스 기권 게이트)

Dev 120(`v14_a1_postthink_dual`) 및 코퍼스 외(Out-of-Corpus) 5문항에서 세 가지 후속 아이디어를 절제 검증한 결과, 효과가 검증된 항목만 최종 유지했다.

- **보조 후보 저유사도 상대 컷오프 (기각·되돌림)**: Dev 120 종단간 블라인드 채점에서 `b512g` `Full 68→68 (+0), Part 31→29 (-2), Halluc 19→22 (+3)` · `b896+체크리스트` `Full 74→74 (+0), Part 26→25 (-1), Halluc 15→17 (+2)`로 소폭 악화(`Q8333` 보완 문서 절단 등)가 확인되어 `precision_graph.py`에서 제거했다. (`DocCandidate` 원시 `bm25_score`·`dense_score` 노출만 진단용으로 유지)
- **장거리 단위줄(`inherited_unit_line`) 및 `연결/별도` 기준줄(`scope_lines`) 상속 (유지)**: 기존 `KURE-v3` 벡터 캐시 변경 없이 905개 공시 2,350개 표 중 265개 표의 절·문서 상단 공통 단위줄을 원문 그대로 보존하며 Dev 120 회귀 `0건`을 확인했다.
- **실서비스 `insufficient` 기권 게이트 (`mode="service"` 전용, 유지)**: `batch_eval` 회수 경로에는 영향을 주지 않으면서, 코퍼스 외 5문항 테스트에서 `v6` **`0/5 (0%)`** → `v7` **`3/5 (60%)`** 즉시 기권(`docs=0`, 14B 미호출)으로 불필요한 환각·지연을 차단했다.

---

## 3. 재현 방법 (실서비스 권장 조합 및 검증 명령)

- **실서비스 최종 권장 조합**: **`H5_Balanced_v6` (`gpt-6-luna`, `effort=low`, `max_steps=3`, RAG `P50 1.89s`) + `v14_a1_postthink_dual` 2-Stage Post-Think (`b512g`, 순수 `P0`)** → Hold-out `test-200` 완전 충족 **`62.5% (125/200)`** *(보류 제외 `66.5%`, `gemini-4-neon` 20-샤드 블라인드)*, 근거 충분 시 독해율 **`73.8%`**, 근거 부족 무환각 기권율 **`80.0%`**, 8,192 초과 **`0건`**. *(Dev 120에서 1위였던 `b896+체크리스트`는 `test-200`에서 `b512g`와 `12:12` 동률(`p=1.000`)·지연 2배로 미채택)*
- **저지연 빠른 답변 모드**: 동일 `H5_Balanced_v6`에 **`p0lock`** (`test-200` **`57.0% (114/200)`**, 1인 체감 **~8초**)을 UI 모드 토글("빠른 답변 / 정밀 분석") 또는 `Adaptive Post-Think`로 병행 제공.

```bash
# 1) 단위·회귀 테스트 및 저장소 규약 검증 (루프백 프록시 우회는 코드 내장)
uv run python -m unittest discover -s tests -v
uv run python scripts/evaluate.py check-key
uv run python -m unittest discover -s experimentals/u_10o0o/rag/adaptive_crag/tests -v

# 2) 실서비스 추천 조합 (H5_Balanced_v6 + 2-Stage b512g, 순수 P0) 재현
uv run python experimentals/u_10o0o/rag/adaptive_crag/run_sft_endpoint_eval.py infer \
  --env-file .env \
  --endpoint "${TUTOR_LLM_BASE_URL:-https://<tutor-hf-endpoint>/v1}/chat/completions" \
  --model v14_a1_postthink_dual --base-model qwen3-14b-base \
  --inputs data/experiments/u_10o0o/rag_adaptive_crag/test200_official_v6/inputs/inputs_test_h5_balanced_low.jsonl \
  --out data/experiments/u_10o0o/rag_adaptive_crag/test200_official_v6/eval_h5_v6_b512g/preds.jsonl \
  --thinking-mode postthink_b512g --think-budget 512 --answer-budget 768 --stage1-guide none --workers 6 --resume
```
