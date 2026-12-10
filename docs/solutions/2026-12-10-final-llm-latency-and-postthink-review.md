# 최종 14B 추론 지연시간 분석 및 2-Stage Post-Think · 서빙 모드 검토 로그

- **Date:** 2026-12-10
- **Branch / Base Commit:** `main` (`61afa06`)
- **대상 파이프라인:** `H5_Balanced_v6` (`adaptive_crag`, `gpt-6-luna low`) + `v14_a1_postthink_dual` (`qwen3-14b-base` Multi-LoRA, HF Dedicated vLLM 0.11.0 `--max-model-len 8192`)
- **근거 문서·설정:** [`configs/service/base.yaml`](../../configs/service/base.yaml) · [`configs/sft-postthink/v14.json`](../../configs/sft-postthink/v14.json) · [`reports/test-results.md`](../../reports/test-results.md) · [`docs/architecture.md`](../architecture.md) · [`docs/sft-experiment-guide.md`](../sft-experiment-guide.md) · [`experimentals/u_10o0o/rag/adaptive_crag/report.md`](../../experimentals/u_10o0o/rag/adaptive_crag/report.md) · [`experimentals/u_10o0o/sft/pipeline/report.md`](../../experimentals/u_10o0o/sft/pipeline/report.md)

---

## 1. 최종 14B 지연시간 병목 정량 해부

앞단 `H5_Balanced_v6` RAG 구간(`gpt-6-luna low` + `BM25 + KURE-v3` + 시맨틱 DB)은 `P50 1.72~1.89s / Mean 2.53s / P95 4.29~5.04s` 수준이며, **전체 종단간 지연의 85~90% 이상은 최종 14B 호출(`qwen3-14b-base` + `v14_a1_postthink_dual`)에 집중**된다.

### 1.1 동시성별 실측 지연 비교 (튜터 HF Dedicated vLLM 0.11.0)

| 동시 요청 수 | `p0lock` (단일 1회 호출) | `postthink_b512g` (2-Stage) | 관찰 지표 / 출처 |
| :---: | :--- | :--- | :--- |
| **1개 (1인 채팅)** | **~8.0s** (장문 327 tok `22.2s`) | **20.2 ~ 45.8s** | 순수 14B 약 `16~18 tok/s` ([`adaptive_crag/report.md`](../../experimentals/u_10o0o/rag/adaptive_crag/report.md)) |
| **2병렬** | Mean `13.9~16.1s` (P95 `34.8~38.2s`) | — | 입력 `4,744` tok 장문 기준 ([`rag-budget/report.md`](../../experimentals/kokoball-eval/rag-budget/report.md)) |
| **6병렬 (`test-200`)** | Mean **`27.9s`** (P50 `19.0s` / P95 `76.2s`) | Mean **`90.4s`** (P50 `84.1s` / P95 `147.7s`) | 요청당 약 `5.8 tok/s`, 서버 합산 ~`35 tok/s` ([`reports/test-results.md`](../../reports/test-results.md)) |
| **6병렬 + 서버 혼잡** | — | `b896+체크리스트` Mean **`156.8s`** (P95 **`311.4s`**) | 공용 L4 포화 중첩 ([`adaptive_crag/report.md`](../../experimentals/u_10o0o/rag/adaptive_crag/report.md)) |

### 1.2 지연을 만드는 4대 구조적 원인

1. **생성 토큰 수 3.5배 증가 (`<think>`가 전체의 71~74%)**:
   - `p0lock` 평균 생성 `145~152` tok vs `postthink_b512g` 평균 `523~531` tok(**Stage-1 `<think>` `375~387` tok** + Stage-2 답변 `136~156` tok).
   - Stage-1 `512` 상한 강제 종료 비율이 `Dev 120 25.8% (31/120)`, `Test 200 28.0% (56/200)`이며, 해당 구간 평균 지연은 `Dev 120` 6병렬 기준 `103.9s`로 P95 꼬리를 지배한다.
2. **2-Stage 직렬 호출 + Multi-LoRA Stage-2 전체 재프리필**:
   - [`src/service/llm_client.py`](../../src/service/llm_client.py)가 Stage-1(`qwen3-14b-base`, `stop=["</think>"]`) 종료 후 Stage-2(`v14_a1_postthink_dual`, `continue_final_message=true`)로 HTTP 요청을 한 번 더 보낸다.
   - vLLM Multi-LoRA에서는 `lora_id`가 달라 Stage-1 KV 캐시가 Stage-2로 공유되지 않으므로 `~2,100` tok 전체를 재프리필한다.
3. **양자화 · 하드웨어 물리 하한 (`bnb-4bit` + Multi-LoRA @ NVIDIA L4)**:
   - `unsloth/Qwen3-14B-unsloth-bnb-4bit`은 vLLM에서 Marlin 고속 GEMM 커널을 쓰지 못해 L4(300 GB/s) 단건 `~16~18 tok/s`에 묶인다. (`520 tok ÷ 17 tok/s ≈ 30s`가 물리적 하한)
   - 반면 동일 가중치 `v14_a1`의 A100 80GB 실측은 `p0lock 3.25s`, Stage-2 `3.38s`로 3~5배 빠르다([`configs/sft-postthink/v14.json`](../../configs/sft-postthink/v14.json)).
   - vLLM Continuous Batching으로 다중 요청을 묶어 처리하더라도 단일 L4(추정) 대역폭·KV 캐시 한계로 6병렬 시 건당 속도가 ~1/3로 둔화된다.
4. **클라이언트 · 운영 오버헤드**:
   - **HF Cold-Start (`~220s`)**: Scale-to-Zero 절전 복귀 시 `HTTP 502/503/504`와 함께 단일 요청 `219.9~223.6s` 지연 실측([`rag-budget/report.md`](../../experimentals/kokoball-eval/rag-budget/report.md)).
   - **`discover_models()` 동기 호출**: 300초 TTL 만료 시마다 채팅 요청 크리티컬 패스에서 `GET /v1/models`를 동기 대기([`src/service/llm_client.py`](../../src/service/llm_client.py)).
   - **FastAPI 동시성 세마포어 (`llm.max_concurrency: 2`)**: [`src/service/run_manager.py`](../../src/service/run_manager.py)는 최대 32개 Run을 수용하지만, HF 과부하 방어를 위해 [`configs/service/base.yaml`](../../configs/service/base.yaml)에서 14B 동시 호출을 `2`개로 제한해 3번째 요청부터 Stage-1+2 전체 완료까지 서버 내 대기열을 탄다.
   - **일반 모드 체감 TTFT**: `<think>` 원문이 `DEBUG_PIN` 보호 대상([`src/service/app.py`](../../src/service/app.py))이라 Stage-1 15~30초 동안 정적 문구만 표시된다.

---

## 2. `max_tokens` / 예산 축소 실측 검증 (기각 근거)

`data/experiments/u_10o0o/rag_adaptive_crag/`의 `Dev 120`·`Test 200` 실제 예측 로그 토큰 분포를 전수 집계한 결과, **`max_tokens` 축소는 “성능 무저하 + 체감 지연 단축” 목적에 실익이 없음**을 확인했다.

- **핵심 원리**: vLLM은 EOS 또는 `stop=["</think>"]` 토큰이 나오면 즉시 종료하고 KV 캐시도 PagedAttention으로 동적 할당하므로, 원래 `90~150` tok에서 끝나는 대다수 질문은 상한을 줄여도 단건 지연이 전혀 줄지 않는다. (`H5_Balanced_v6` 최대 입력 `3,662` tok으로 8,192 클램핑도 이미 `0`건)

| 설정 (`base.yaml`) | 실측 사용량 (`Dev 120` / `Test 200`) | 상한 축소 시 전체 생성 토큰 절감 | `Dev 120` 기존 `완전 충족` 잘림 | 판정 |
| :--- | :--- | :--- | :--- | :---: |
| **Stage-2 `answer_budget: 768`** (`b512g`) | 평균 `136~156` · P50 `92~93` · P95 `336~523` · 상한 도달 `1.0~1.7%` | `768→512`: **`1.5%`** · `640`: **`0.4%`** | `512`: **4건 잘림** · `640`: **1건 잘림** | 기각 (평균 지연 ~0초 변화, 장문 표 정답만 훼손) |
| **단일 `max_tokens: 1024`** (`p0lock`) | 평균 `145~152` · P50 `92~96` · P95 `457~550` · 상한 도달 `0.5~0.8%` | `1024→768`: `1.0~1.7%` · `640`: `2.6~3.4%` | `640`: **3건 잘림** · `512`: **4건 잘림** | 기각 (`768`만 무한반복 최악 꼬리 방어용 무해) |
| **Stage-1 `think_budget: 512`** (`b512g`) | 평균 `375~387` · P50 `362~383` · P75 `512` · 상한 도달 **`25.8~28.0%`** | `512→384`: **`8.1%`** · `320`: **`14.5%`** | **46.7~50.0% 문항 사고 절단** (`완전 충족` 26건 영향; `256`은 `v9`에서 정확도 역전 확인) | 기각 (절감 대비 정확도 리스크 과다) |

---

## 3. 발제 조건 · 성능 무저하 원칙 기반 의사결정 매트릭스

### 3.1 발제 · 일정상 고정 제약
1. **튜터 배포 고정 엔드포인트**: GPU·양자화·vLLM 플래그는 팀 단독 변경 불가하며 `12/11` 발표 전 재배포·회귀 검증 리스크가 과다하다.
2. **STEP 5 배치 평가 ↔ STEP 6 시연 동일 설정 & Test 1회 동결**: 공식 `test-200` (`b512g 62.5%`, `p0lock 57.0%`) 설정과 괴리되는 미검증 프롬프트·예산 수정은 금지한다([`docs/evaluation.md`](../evaluation.md)).
3. **보안 계약**: `include_thinking`은 `DEBUG_PIN` 보호를 유지한다([`docs/architecture.md`](../architecture.md)).

### 3.2 대응 항목별 판정

| 구분 | 항목 | 기대 효과 / 정확도 영향 | 비고 |
| :--- | :--- | :--- | :--- |
| **즉시 적용 권장 (성능 손실 0%)** | **HF 워밍업 & 시연 중 배치 호출 금지** | Cold-Start **`~220s` 사고 0% 차단** · 공용 L4 혼잡 방지 (손실 0%) | 시연 5~10분 전 `make verify-hf`([`scripts/verify_live_hf_endpoint.py`](../../scripts/verify_live_hf_endpoint.py)) 또는 1건 사전 호출 |
| **즉시 적용 권장 (성능 손실 0%)** | **`discover_models()` 사전 탐색 + 백그라운드 갱신** | 5분 주기 크리티컬 패스 `/v1/models` RTT 제거 (손실 0%) | 앱 초기화 시 1회 조회 + stale-while-revalidate 개선 후보 |
| **즉시 적용 권장 (성능 손실 0%)** | **대기 중 `sources` 선노출 활용 UX** | 14B 호출 전 이미 내려온 근거 원문 먼저 확인 유도 (손실 0%, PIN 유지) | [`src/service/orchestrator.py`](../../src/service/orchestrator.py) 이벤트 순서 활용 |
| **현행 유지 (권장 파레토)** | **기본 `postthink_b512g` (`62.5%`) + 공개 토글 `빠른 답변(p0lock, ~8초, 57.0%)`** | 기본 정확도 손실 **0%**, 속도 니즈는 UI 토글로 즉시 제공 | [`web/src/components/ThinkingPresetToggle.tsx`](../../web/src/components/ThinkingPresetToggle.tsx) 이미 구현 완료 |
| **보조 선택지** | **`adaptive_postthink` 활용** | `Dev 120` `-1.7%p` (`68→66/120`), 단순 질의(22.5%) `~20s→~8s`, 전체 평균 `-13.5%` | `test-200` 단독 점수 미기록; 라우터 프롬프트 임의 50:50 조정은 Dev120 `-3.3%p`로 비추천 |
| **기각 (금지)** | **Stage-1 베이스를 `gpt-6-luna`로 대체** | 지정 14B 핵심 추론·계산을 상용 모델로 우회(발제 위반 위험) + off-policy 분포 불일치 | 앞단 검색·발췌(`gpt-6-luna`) vs 독해·검산·생성(`Qwen3-14B + v14`) 경계 엄수 |
| **기각 (금지)** | **LoRA 병합 단일 모델 `b512g`** | Post-Think `-100` 마스킹 어댑터가 `<think>`를 ~3토큰 만에 조기 종료 | [`Riddlerio/final_report.md`](../../experimentals/Riddlerio/sft/reports/final_report.md) 실험 검증 완료 |
| **기각 (금지)** | **`H5_UltraTight` 축소 / `max_concurrency ≥ 6`** | `UltraTight` Dev120 `b512g` `-5.9%p` 하락 / 6병렬 L4 포화(지연 3배) | `max_concurrency`는 1인 시연 `2` 유지(다중 체험 시 최대 `3~4`) |
| **차기 운영 고도화 (발표 로드맵)** | **`FP8/AWQ-Marlin` · `L40S/A100` · `ngram` Speculative Decoding · `--enable-prefix-caching`** | **정확도 손실 0%로 2~5배 단축** (`5~12s`대 기대; `temperature=0.0` lossless) | 튜터 고정 서버 제약 밖의 운영 고도화 항목으로 제시 |

*(보조 확인)* `my-cloud` ARM64 2 vCPU 실배포 직후 `KURE-v3` 질의 인코딩 지연이 `1.5s`를 넘는지 확인하고 초과 시 `KURE-v2` 또는 `openai` 임베딩으로 전환한다([`deployment/README.md`](../../deployment/README.md)).

---

## 4. 2-Stage Post-Think · 점검 모드 · SFT 설계 원리 정리 (발표/Q&A 레퍼런스)

### 4.1 2-Stage Post-Think 원리와 `Single Think` 사고 단축 원인
- **학습 (`Post-Think SFT`)**: 프롬프트와 순정 Base의 `<think>` 구간에 모두 `label = -100` 마스킹을 적용해 **오직 `</think>\n\n` 이후 최종 답변만 학습**한다([`configs/sft-postthink/v14.json`](../../configs/sft-postthink/v14.json)).
- **`Single Think`에서 `<think>`가 짧아지는 이유**: Transformer의 LoRA 가중치($\Delta W$)는 생각/답변 전용으로 나뉘지 않은 공통 회로다. 학습 내내 *“바로 정답 출력”* 기울기만 누적되고 *“생각 전개”* 보상은 0%이므로, LoRA가 켜진 채 `<think>\n`을 시작하면 확률 분포가 조기 `</think>` 종료(`~3토큰` 스킵) 쪽으로 쏠린다.
- **추론 (`2-Stage Multi-LoRA`)**: GPU 1장의 동일 `Qwen3-14B` 본체 위에서 **Stage-1은 `qwen3-14b-base`(LoRA OFF, 로컬 `disable_adapter()`)로 순정 추론력을 100% 보존**하고, 경계를 `<think>\n...\n</think>\n\n`으로 정합한 뒤 **Stage-2에서만 `v14_a1_postthink_dual`(LoRA ON, `continue_final_message=true`)로 도메인 답변 정밀도를 입힌다**([`src/postthink.py`](../../src/postthink.py)).

### 4.2 점검 모드 UI 옵션 레퍼런스 ([`FindartChatPortal.tsx`](../../web/src/components/FindartChatPortal.tsx))
- **앞단 프로파일 (3종)**:
  - `adaptive_crag` *(기본)*: `BM25 + KURE-v3` + 시맨틱 DB + `gpt-6-luna (low)` 도구 루프 정밀 발췌(평균 `~1,733` tok), 근거 부족 자동 기권, 되묻기, 난이도 힌트 생성.
  - `hybrid_no_luna`: `gpt-6-luna` 0회, 하이브리드 RRF + 규칙 표 보존 조립(`7,200`자). OpenAI 장애 폴백·비교 시연용.
  - `bm25_top3`: `gpt-6-luna`·`KURE-v3` 모두 미사용, 순수 BM25 Top-3(`7,200`자). 초기 기준선(`H0`, `42.0%`) 비교용.
- **후단 14B 추론 모드 (5종 — 최종 답변은 모두 `v14_a1_postthink_dual`, 베이스 모델은 `2-Stage`/`Adaptive`의 Stage-1 전용)**:
  - `2-Stage Post-Think` (`postthink_b512g`, *기본 · 일반 "정밀 분석"*): Base Stage-1 + `v14` Stage-2 (`62.5%`, 20~45초).
  - `Adaptive Post-Think` (`adaptive_postthink`): `adaptive_crag`의 `generation_mode` 힌트로 `p0lock`/`2-Stage` 자동 분기.
  - `Single Think` (`b512g`): `v14` 단독 1회 호출 + `enable_thinking=True` (단일 모델 폴백 비교·진단용).
  - `직답 p0lock` (`p0lock`, *일반 "빠른 답변"*): `v14` 단독 1회 호출 + `enable_thinking=False` (`57.0%`, ~8초).
  - `Endpoint Default` (`endpoint_default`): `enable_thinking` 옵션 미전달 1회 호출 (서버 기본 템플릿 디버깅용).

### 4.3 소규모 정제 SFT(529건) 선택 이유 및 대규모 확장 경로
- **12,016건 원문 전수 SFT를 하지 않은 이유**: ① `FinDartBench` 원본 `reference_answers`의 `21.3% (3,083건)`가 삭제된 헤더 기반 비근거 회사명을 서두에 포함해 그대로 학습 시 환각이 급증하며, ② 고유 공시 지문은 `767`개뿐이라 과적합·치명적 망각 위험이 크고, ③ 팀원 4인 실험 모두 대량 미정제(`700~1,050건`)보다 소수 정예 정제(`150~529건`)가 일관되게 우세했다(`v11`에서 `<think>` 통째 학습 `79/120` < Post-Think 마스킹 `84/120`).
- **3단 역할 분리 논리 (SFT 본질)**:
  - **지식·근거 부족** → RAG (`H5 Precision-Span`)
  - **복잡 계산·추론 작업 공간 부족** → Base `<think>` (`Stage 1`)
  - **단위·항목 누락·환각 습관 교정** → Post-Think LoRA SFT (`Stage 2`, `v14`)
- **차기 1-Stage Thinking 모델 고도화 경로**: 충분한 GPU와 기간이 확보되면 수천~수만 건에서 모델 스스로 풀어 맞힌 깔끔한 `<think>`만 선별하는 **온폴리시 추론 궤적 검증·수집(Rejection Sampling)** 후 CoT SFT 및 **GRPO(Group Relative Policy Optimization, Critic 없이 그룹 내 상대 보상으로 추론 습관 강화)**로 단일 호출(1-Stage) 모델로 통합할 수 있다.
