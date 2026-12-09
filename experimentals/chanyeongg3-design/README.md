# `chanyeongg3-design` 실험 아카이브

FinDart QA (`Qwen3-14B`) 프롬프트·SFT·RAG·멀티턴 실험 코드와 공식 평가 산출물을 정리한 개인 실험 공간입니다.

## 디렉터리 구성

| 디렉터리 | 주제 | 핵심 내용 / 대표 성과 |
| --- | --- | --- |
| [`rag_v14/`](./rag_v14/README.md) | **STEP 5 최종 모델(`v14_a1_postthink_dual`) RAG 평가** | 무누수 Dev `120건` 기준 `M1_hybrid_wide_top3` **`85/120` (70.8%)** 달성 (`top3_multidoc` 61.7% 대비 +9.2%p) |
| [`rag/`](./rag/README.md) | **Stage 1·2 RAG / 확인질문 / 멀티턴 벤치마크** | `R0~R5` 토너먼트, `M1_hybrid_struct_topk` (`in_contexts 97.0%`), 멀티턴 `MT3` (`42/75`, 56.0%) |
| [`sft/`](./sft/) | **QLoRA SFT 실험** | Replay/MinEdit 기반 SFT 데이터셋·학습 스크립트 |
| [`prompt-v0-v6/`](./prompt-v0-v6/) | **프롬프트 비교 실험 (`v0`~`v6`)** | P0~P6 프롬프트 컴포넌트 실험 |

## 주요 리포트 바로가기
- **STEP 5 최종 결정 리포트 (`70.8%`)**: [`rag_v14/WIDE_TOP3_DECISION_REPORT.md`](./rag_v14/WIDE_TOP3_DECISION_REPORT.md)
- **STEP 5 공용 기준선(`Base` vs `v14`) 리포트**: [`rag_v14/STEP5_RAG_V14_REPORT.md`](./rag_v14/STEP5_RAG_V14_REPORT.md)
- **`M1_hybrid` & 멀티턴 `MT3` × `v14` 리포트**: [`rag_v14/M1_HYBRID_MT3_V14_REPORT.md`](./rag_v14/M1_HYBRID_MT3_V14_REPORT.md)
- **이전 `Exp 2` 기반 RAG·멀티턴 종합 리포트**: [`rag/FINAL_RAG_MULTITURN_REPORT.md`](./rag/FINAL_RAG_MULTITURN_REPORT.md)
