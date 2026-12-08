# FinDart 고정 SFT(`Exp 2`) 기반 RAG · 확인 질문 · 멀티턴 종합 보고서

- **고정 SFT 모델**: 김경민(`kokoball-eval`) 최종 모델 `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball` (Base `unsloth/Qwen3-14B-unsloth-bnb-4bit@46105e24`)
- **고정 추론 계약**: `P0` 프롬프트, `do_sample=False` (greedy), `enable_thinking=False`, `max_new_tokens=1024`, `max_seq_length=8192`
- **데이터 격리 원칙**: 모든 개발·평가는 `train-dev.json` 내부 격리 셋(`Dev 100`, `Multiturn 30세트 75턴`)에서만 수행했으며 `test.json` / `test-200.json` / `sft-test-200.json` / `calibration.json`은 완전히 격리했습니다.

---

## 1. 데이터 선행 분석 핵심 발견 (`train-dev` 12,016문항 · 767문서)

1. **질문 모호성 구조**: 회사명 명시 `27.6%`, 약칭·계열·타사 `6.5%`, **회사명 완전 누락 `65.9%`** (이 중 고유 단서가 있어 RAG만으로 특정 가능 `29.0%`, 순수 범용 완전모호 **`36.9%`**).
2. **공시 원문 메타데이터·단위 유실 위험**:
   - 본문(`text`) 자체에 회사명 누락 **`54.4%`**, 공시종류 누락 **`88.9%`**
   - 마크다운 파이프 표 포함 문서 `76.8%` (구분선 누락 `0%`, 2단 서브헤더 표 `18.3%`)
   - `(단위: ...)` 표기가 표 내부가 아닌 **표 위쪽에만 존재하는 비율 `52.9%`** (바로 위 1~6줄 `35.3%` + 문서 더 위 `17.6%`)

---

## 2. Stage 1 RAG 6종 + 확인 질문 3종 토너먼트 (`Dev 100`, RTX 5060)

| 트랙 / ID | Doc Recall@1 | Doc in Context | MRR | 기업 Hit@1 | 타사 혼입률 | 단위 보존율 | 평균 길이 | 평균 지연 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_bm25` (기준선) | 59.0% | 80.0% | 0.708 | 77.0% | 65.0% | 94.2% | 4,144자 | 0.03초 |
| `R1_dense` (`bge-m3`) | 45.0% | 70.0% | 0.588 | 72.0% | 63.0% | 90.4% | 4,040자 | 0.00초 |
| `R2_hybrid_rerank` | 63.0% | 90.0% | 0.759 | 85.0% | 50.0% | 94.2% | 4,234자 | 0.76초 |
| `R3_contextual_parent_child` | 59.0% | 74.0% | 0.756 | 85.0% | 25.0% | 94.2% | 5,003자 | 0.77초 |
| `R4_query_transform` (`Qwen3-1.7B`) | 59.0% | 74.0% | 0.746 | 84.0% | 27.0% | 94.2% | 5,013자 | 23.41초 |
| `R5_crag_langgraph` | 59.0% | 75.0% | 0.755 | 85.0% | 25.0% | 94.2% | 5,002자 | 6.12초 |
| **`R_hybrid_struct_topk`** *(R2+R3)* | **68.0%** | **96.0%** | **0.806** | **89.0%** | **39.0%** | 94.2% | **3,265자** | 1.02초 |
| **`M1_hybrid_struct_topk`** *(R2+R3+M1)* | **74.0%** | **97.0%** | **0.848** | **97.0%** | **20.0%** | 94.2% | **3,251자** | 1.23초 |

- **확인 질문(`M1` 규칙 vs `M2` 1.7B LLM)**: `M1`은 `M2`와 동일한 2턴 개선폭(`+7.0%p`)을 내면서도 명확한 문항 오탐률(FP)이 `8.3%` vs `25.0%`로 1/3 수준이고 속도가 5배 빠름(`0.93초` vs `4.64초`).
- *(참고: `M1_hybrid_v2`에서 시도한 고신뢰 가드 `>=0.65` + 점수 컷오프는 모호 문항 구제율을 `43.3% → 6.7%`로 떨어뜨려 Stage 1에서 사전 기각.)*

---

## 3. Stage 2 실제 답변 생성 · `gpt-6.2-sol` 공식 채점 (`Dev 100`, Colab L4)

> 채점 기준: `gpt-6.2-sol` (`medium`, `codex_direct`, `pure_llm` 6-anchor, `scoring_version=2`)

| 구분 | 완전 충족 | 부분 | 미흡 | 보류 | `explicit` (30) | `missing_generic` (30) | 평균 토큰 | 생성 지연 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R2_hybrid_rerank` | 50 (50.0%) | 14 | 36 | 0 | 56.7% | 33.3% | 186.4 | 11.20초 |
| `R3_contextual_parent_child` | 43 (43.0%) | 14 | 43 | 0 | 50.0% | 26.7% | **159.3** | 10.36초 |
| `R_hybrid_struct_topk` *(R2+R3)* | 47 (47.0%) | **19** | 34 | 0 | **63.3%** | 26.7% | 162.3 | 9.51초 |
| **`M1_hybrid_struct_topk`** *(선정)* | **51 (51.0%)** | **19** | **29** | 1 | **63.3%** | **40.0%** | 159.9 | **9.38초** |

- **결론**: `R3`의 구조 청커(`[회사명|공시|단위]` 헤더·표 2단 헤더 복제) + `R2`의 Top-4 조립 + `M1` 확인 질문을 결합한 **`M1_hybrid_struct_topk`**가 **최고 정답률(51.0%), 최저 미흡(29건), 최단 지연(9.38초), 단위 오류 0건**을 기록했습니다.

---

## 4. 대화형 멀티턴 검증 (`30세트 · 75턴 · 후속 45턴`)

> Stage 2 채점 기준: `claude-opus-5-5` (`medium`, `claude_direct`, `pure_llm` 6-anchor, `scoring_version=2`). Judge 모델이 달라 위 `gpt-6.2-sol` 표와 직접 절대값 비교는 하지 않고 `MT0` vs `MT3` 상대 비교만 수행합니다.

| 구분 | Stage 1 후속 `Doc in Context` | Stage 1 후속 `타사 혼입` | Stage 1 후속 재되묻기 | Stage 2 전체 75턴 `완전 충족` | 부분 | 미흡 | 보류 | 생성 지연 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MT0_single_turn` | 91.1% | 40.0% | 22.2% | 41/75 (54.7%) | 15 | 19 | 0 | 8.98초 |
| **`MT3_hybrid_context_p0`** | **93.3%** | **0.0%** | **0.0%** | **42/75 (56.0%)** | 15 | **16** | 2 | **8.49초** |

- **후속 모호 질문(`missing_generic` 21턴)**: `MT0` `42.9% (9/21, 미흡 9)` → **`MT3` `47.6% (10/21, 미흡 7, 보류 2)`** *(매 턴 재되묻기 0번 없이 세션 맥락만으로 달성)*
- **오류 감소 (`MT0 → MT3`)**: `대상·계정 혼동` `15 → 11 (-4건)`, `계산·방향 오류` `8 → 6 (-2건)`, `검색·문맥 근거 부족` `18 → 16 (-2건)`.

---

## 5. 최종 권장 아키텍처 & 다음 단계

- **권장 파이프라인**:
  - **청킹·검색**: `StructureAwareChunker` + `BM25(Kiwi)` + `bge-m3` RRF + `bge-reranker-v2-m3` + Soft Entity Boost + Top-4 조립(`max_chars=5200`)
  - **모호성·대화 상태 관리**: `M1` 규칙 확인 질문(1턴 모호 시에만 되묻기) + **`MT3` 세션 기업 필터 + 직전 턴 주제 보강 검색 + SFT `Exp 2`에는 항상 `P0` 단일 턴 전달**
- **다음 액션**:
  1. 팀 공통 **`test-200` (200문항)** 최종 1회 평가 (`gpt-6.2-sol`)로 팀 RAG 기준선(`41.5~42.5%`) 대비 향상폭 확정
  2. `src/` 승격 및 **STEP 6 (`FastAPI + LangGraph + Langfuse`)** 서빙·데모 연결

---

### 주요 산출물 링크
- Stage 1 보고서: [`STAGE1_TOURNAMENT_REPORT.md`](STAGE1_TOURNAMENT_REPORT.md)
- Stage 2 4종 비교 보고서: [`STAGE2_4WAY_COMPARISON_REPORT.md`](STAGE2_4WAY_COMPARISON_REPORT.md)
- Stage 1 멀티턴 보고서: [`MULTITURN_STAGE1_REPORT.md`](MULTITURN_STAGE1_REPORT.md)
- 멀티턴 채점 결과 JSON: [`score_MT0.json`](artifacts/stage2_multiturn/score_MT0.json), [`score_MT3.json`](artifacts/stage2_multiturn/score_MT3.json), [`compare_MT0_vs_MT3.json`](artifacts/stage2_multiturn/compare_MT0_vs_MT3.json)
- 팀원 공유용 슬랙 초안: [`SLACK_SHARE_MESSAGE.md`](SLACK_SHARE_MESSAGE.md)
