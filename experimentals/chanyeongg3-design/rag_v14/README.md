# `rag_v14` — STEP 5 최종 SFT (`v14_a1_postthink_dual`) RAG 실험

PR #24, PR #25 기준에 따라 `v14_train_ids.json`(529건)을 제외한 **무누수 개인 Dev `120건`** 위에서 `Base (p0lock)` vs `v14_a1_postthink_dual (b512g)` 및 검색기 결합(`M1_hybrid`, `M1_hybrid_wide_top3`, `MT3`)을 실측 평가한 결과입니다. (채점: `claude-opus-5-5 medium`, `pure_llm` 6-Anchor)

## 결과 한눈에 보기

| 실험 조합 | 분할 | `in_contexts` | `sufficient_coverage` | **최종 정답률 (`fully_met`)** | 리포트 |
| --- | --- | ---: | ---: | ---: | --- |
| `Base (p0lock) + top3_multidoc` | Dev `120건` | 77.5% | 82.5% | `72/120` (**60.0%**) | [`STEP5_RAG_V14_REPORT.md`](./STEP5_RAG_V14_REPORT.md) |
| `v14 (b512g) + top3_multidoc` | Dev `120건` | 77.5% | 84.2% | `74/120` (**61.7%**) | [`STEP5_RAG_V14_REPORT.md`](./STEP5_RAG_V14_REPORT.md) |
| `v14 (b512g) + M1_hybrid` *(Top-4 청크)* | Dev `120건` | **90.0%** | 81.7% | `72/120` (**60.0%**) | [`M1_HYBRID_MT3_V14_REPORT.md`](./M1_HYBRID_MT3_V14_REPORT.md) |
| **`v14 (b512g) + M1_hybrid_wide_top3`** | Dev `120건` | **90.0%** | **92.5%** | **`85/120` (`70.8%`)** | [`WIDE_TOP3_DECISION_REPORT.md`](./WIDE_TOP3_DECISION_REPORT.md) |
| `v14 (b512g) + MT3` *(멀티턴)* | `75턴` *(무누수 69)* | **93.3%** | 81.3% | `42/75` (**56.0%**, 무누수 **56.5%**) | [`M1_HYBRID_MT3_V14_REPORT.md`](./M1_HYBRID_MT3_V14_REPORT.md) |

## 스크립트 & 산출물 안내

- **입력 생성**: [`build_rag_v14_inputs.py`](./build_rag_v14_inputs.py) (`M1_hybrid` & `MT3`), [`build_m1_wide_top3.py`](./build_m1_wide_top3.py) (`M1_hybrid_wide_top3`)
- **추론 실행**: [`run_v14_rag_eval.py`](./run_v14_rag_eval.py) (`src/postthink.py`, `MAX_SEQ_LENGTH=12288`)
- **채점 샤딩**: [`prepare_m1_mt3_judge.py`](./prepare_m1_mt3_judge.py), [`prepare_wide_top3_judge.py`](./prepare_wide_top3_judge.py)
- **집계·비교**: [`analyze_step5.py`](./analyze_step5.py), [`analyze_m1_mt3.py`](./analyze_m1_mt3.py), [`analyze_wide_top3.py`](./analyze_wide_top3.py)
- **공식 점수·비교 JSON**: [`artifacts/`](./artifacts/)
