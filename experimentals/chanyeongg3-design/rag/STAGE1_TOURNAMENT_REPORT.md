# FinDart Stage 1 RAG 6종 · 확인 질문 토너먼트 결과 보고서

- **고정 SFT 타깃**: `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball` (base `unsloth/Qwen3-14B-unsloth-bnb-4bit@46105e24`, `P0 + greedy + thinking=False`)
- **평가 셋**: 개인 Train/Dev 층화 `100`문항 (Test·Calibration 완전 격리) / 전체 색인 `905`문서
- **사용 모델**: Dense `BAAI/bge-m3`, Reranker `BAAI/bge-reranker-v2-m3`, Aux LLM `Qwen/Qwen3-1.7B` (`hf`)

## 1. Track A — RAG 6종 종합 비교표 (검색 · 문맥 조립 품질)

| RAG ID | Doc Recall@1 | Doc in Context | MRR | 기업 Hit@1 | 타사 혼입률 | 단위 보존율 | 수치 커버리지 | 평균 문맥 길이 | 평균 지연 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R0_bm25` | 59.0% | **80.0%** | 0.708 | 77.0% | 65.0% | 94.2% | 73.7% | 4144자 | 0.03초 |
| `R1_dense` | 45.0% | **70.0%** | 0.588 | 72.0% | 63.0% | 90.4% | 68.5% | 4040자 | 0.00초 |
| `R2_hybrid_rerank` | 63.0% | **90.0%** | 0.759 | 85.0% | 50.0% | 94.2% | 77.4% | 4234자 | 0.76초 |
| `R3_contextual_parent_child` | 59.0% | **74.0%** | 0.756 | 85.0% | 25.0% | 94.2% | 73.9% | 5003자 | 0.77초 |
| `R4_query_transform` | 59.0% | **74.0%** | 0.746 | 84.0% | 27.0% | 94.2% | 74.1% | 5013자 | 23.41초 |
| `R5_crag_langgraph` | 59.0% | **75.0%** | 0.755 | 85.0% | 25.0% | 94.2% | 74.5% | 5002자 | 6.12초 |

## 2. 모호성 계층별 `Doc in Context` 분해표 (Track A)

| RAG ID | explicit (30) | alias_affiliate (10) | missing_with_clue (30) | missing_generic (30) |
| --- | ---: | ---: | ---: | ---: |
| `R0_bm25` | 73.3% | 90.0% | 93.3% | 70.0% |
| `R1_dense` | 70.0% | 90.0% | 63.3% | 70.0% |
| `R2_hybrid_rerank` | 86.7% | 100.0% | 90.0% | 90.0% |
| `R3_contextual_parent_child` | 76.7% | 90.0% | 76.7% | 63.3% |
| `R4_query_transform` | 80.0% | 90.0% | 73.3% | 63.3% |
| `R5_crag_langgraph` | 80.0% | 90.0% | 76.7% | 63.3% |

## 3. Track B — 확인 질문 ON vs OFF 비교 (기반 RAG: `R3_contextual_parent_child`)

| 모드 | 1턴 Doc in Context | 2턴 최종 Doc in Context | 개선폭 | 발동률 | 범용 모호 재현율(TP) | 명확 문항 오탐률(FP) | 평균 지연 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_single_turn_off` | 74.0% | **74.0%** | +0.0%p | 0.0% | 0.0% | 0.0% | 0.77초 |
| `M1_clarify_rule` | 74.0% | **81.0%** | +7.0%p | 21.0% | 43.3% | 8.3% | 0.93초 |
| `M2_clarify_llm` | 74.0% | **81.0%** | +7.0%p | 40.0% | 63.3% | 25.0% | 4.64초 |

## 4. Stage 2 (Colab L4 SFT `Exp 2` 실제 생성 · 채점) 추천 후보

GPU 자원과 추론 시간을 아끼기 위해 아래 후보들만 Stage 2 Colab L4에서 `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball`로 최종 답변 생성·채점하는 것을 권장합니다.

1. **`R0_bm25`** — Doc in Context `80.0%`, Recall@1 `59.0%`, 단위 보존 `94.2%`
2. **`R2_hybrid_rerank`** — Doc in Context `90.0%`, Recall@1 `63.0%`, 단위 보존 `94.2%`
3. **`R5_crag_langgraph`** — Doc in Context `75.0%`, Recall@1 `59.0%`, 단위 보존 `94.2%`
4. **`M1_clarify_rule`** — Doc in Context `81.0%`, Recall@1 `69.0%`, 단위 보존 `94.2%`
