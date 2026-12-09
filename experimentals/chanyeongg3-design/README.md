# `chanyeongg3-design` 실험 아카이브

FinDart QA (`Qwen3-14B`) 프롬프트·SFT·RAG·멀티턴 실험 코드와 공식 평가 산출물을 정리한 개인 실험 공간입니다.

---

## 1. 디렉터리 및 주요 문서 구성

| 구분 | 주제 | 핵심 내용 / 대표 성과 |
| --- | --- | --- |
| [`rag_v14/`](./rag_v14/README.md) | **STEP 5 최종 모델(`v14_a1_postthink_dual`) RAG 평가** | 무누수 Dev `120건` 기준 `M1_hybrid_wide_top3` **`85/120` (70.8%)** 달성 (`top3_multidoc` 61.7% 대비 +9.2%p) |
| [`rag/`](./rag/README.md) | **Stage 1·2 RAG / 확인질문 / 멀티턴 벤치마크** | `R0~R5` 토너먼트, `M1_hybrid_struct_topk` (`in_contexts 97.0%`), 멀티턴 `MT3` (`42/75`, 56.0%) |
| [`sft/`](./sft/) | **QLoRA SFT 실험** | Replay/MinEdit 기반 SFT 데이터셋·학습·평가 스크립트 |
| [`prompt-v0-v6/`](./prompt-v0-v6/) | **프롬프트 비교 실험 (`v0`~`v6`)** | P0~P6 프롬프트 컴포넌트 실험 및 `test-200` 검증 |
| [`SFT_실험_종합_정리.md`](./SFT_실험_종합_정리.md) | **SFT 실험 종합 정리** | Model D~H 등 SFT 실험 경과·결과 요약 |
| [`01_PROJECT4_메인_파이프라인.ipynb`](./01_PROJECT4_메인_파이프라인.ipynb) | **메인 파이프라인 노트북** | PROJECT 4 메인 실행 파이프라인 정리 |
| [`02_PROJECT4_튜닝_및_실험_모음.ipynb`](./02_PROJECT4_튜닝_및_실험_모음.ipynb) | **튜닝·실험 모음 노트북** | 튜닝 및 비교 실험 노트북 |
| [`PROJECT_4.ipynb`](./PROJECT_4.ipynb) | **통합 작업 노트북** | PROJECT 4 통합 실험 노트북 |

---

## 2. STEP 5 (`v14_a1_postthink_dual`) 최종 결과 요약 (`Dev 120건`)

| 조합 | `in_contexts` | Judge `sufficient_coverage` | `요구 항목 누락` | **최종 정답률 (`fully_met`)** |
| :--- | ---: | ---: | ---: | ---: |
| `Base (p0lock) + top3_multidoc` | 77.5% (93) | 82.5% (99) | 18 | `72 / 120` (**60.0%**) |
| `v14 (b512g) + M1_hybrid` *(Top-4 청크)* | **90.0% (108)** | 81.7% (98) | 30 | `72 / 120` (**60.0%**) |
| `v14 (b512g) + top3_multidoc` | 77.5% (93) | 84.2% (101) | 24 | `74 / 120` (**61.7%**) |
| **`v14 (b512g) + M1_hybrid_wide_top3`** | **90.0% (108)** | **92.5% (111)** | **11** | **`85 / 120` (`70.8%`)** |

---

## 3. 주요 리포트 바로가기

- **STEP 5 최종 결정 리포트 (`70.8%`)**: [`rag_v14/WIDE_TOP3_DECISION_REPORT.md`](./rag_v14/WIDE_TOP3_DECISION_REPORT.md)
- **STEP 5 공용 기준선(`Base` vs `v14`) 리포트**: [`rag_v14/STEP5_RAG_V14_REPORT.md`](./rag_v14/STEP5_RAG_V14_REPORT.md)
- **`M1_hybrid` & 멀티턴 `MT3` × `v14` 리포트**: [`rag_v14/M1_HYBRID_MT3_V14_REPORT.md`](./rag_v14/M1_HYBRID_MT3_V14_REPORT.md)
- **이전 `Exp 2` 기반 RAG·멀티턴 종합 리포트**: [`rag/FINAL_RAG_MULTITURN_REPORT.md`](./rag/FINAL_RAG_MULTITURN_REPORT.md)
