# 최종 조합 실험 보고서: `M1_hybrid_wide_top3` × `v14_a1_postthink_dual` (Dev 120)

- **작성일**: 2026-12-09
- **평가 분할**: 무누수 개인 Dev `120건` ([rag_dev120_clean_ids.json](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/artifacts/rag_dev120_clean_ids.json))
- **모델 / 추론 계약**: `v14_a1_postthink_dual` (`aicampusLLM/team03@622d4cd8`, `b512g`, `MAX_SEQ_LENGTH=12288`)
- **채점 기준**: Claude Code (`claude-opus-5-5`, `medium`) 단일 심판관, `pure_llm` 6-Anchor (`VALIDATED 120`)

---

## 1. 결론: **최종 채택 추천 (`61.7% → 70.8%`, +9.2%p 상승)**

> **`M1_hybrid`의 문서 검색(90.0% 회수) + `src/rag.py`의 표·각주 보존 10,800자 발췌**를 결합한 **`M1_hybrid_wide_top3`**가 동일 `v14` 모델 위에서 **Dev 120건 `85/120` (70.8%)**을 기록하며, 기존 `top3_multidoc`(`61.7%`) 대비 **+9.2%p (+11건)**, `M1_hybrid_struct_topk` 및 `Base`(`60.0%`) 대비 **+10.8%p (+13건)** 상승했습니다.

---

## 2. Dev 120 4-Way 전체 비교표

| 구분 | `Base + top3` | `v14 + M1_hybrid` *(4조각)* | `v14 + top3_multidoc` | **`v14 + M1_hybrid_wide_top3`** |
| --- | ---: | ---: | ---: | ---: |
| **1단: `retrieved_rate`** | 88.3% (106) | **96.7% (116)** | 88.3% (106) | **96.7% (116)** |
| **1단: `in_contexts_rate`** | 77.5% (93) | **90.0% (108)** | 77.5% (93) | **90.0% (108)** |
| **1단: Judge `sufficient_coverage`** | 82.5% (99) | 81.7% (98) | 84.2% (101) | **92.5% (111)** |
| **2단: `reader_given_sufficient`** | 72.7% (72/99) | 73.5% (72/98) | 73.3% (74/101) | **76.6% (85/111)** |
| **2단: `reader_given_in_contexts`** | 71.0% (66/93) | 64.8% (70/108) | 73.1% (68/93) | **75.9% (82/108)** |
| **최종 `fully_met` (`clean_subset`)** | `72/120` (60.0%) | `72/120` (60.0%) | `74/120` (61.7%) | **`85/120` (70.8%)** |
| **부분 충족 / 미흡 / 보류** | 12 / 34 / 2 | 20 / 28 / 0 | 17 / 29 / 0 | **16 / 18 / 1** |
| **오류: `요구 항목 누락`** | 18 | 30 | 24 | **11** |
| **평균 문맥 길이 / 추론 지연** | ~9,800자 / 10.37s | 2,965자 / 28.03s | ~9,800자 / 35.69s | **9,881자 / 35.89s** |

---

## 3. 가설 검증: 왜 `70.8%`까지 뛰었는가?

1. **청크 절단 문제 완벽 해소 (`sufficient_coverage` `81.7% → 92.5%`)**:
   - `M1_hybrid`는 정답 문서를 90% 찾아왔지만 4조각(`2,965자`)만 잘라 넣으면서 `요구 항목 누락`이 **30건** 발생했습니다.
   - `M1_hybrid_wide_top3`는 같은 Top-3 문서를 **`10,800자` 표·각주 보존 발췌**로 넓게 넣자 `요구 항목 누락`이 **`30 → 11건` (-63.3%)**으로 급감했고, Judge `sufficient_coverage`가 **`92.5% (111/120)`**까지 치솟았습니다.
2. **Paired 승패 (`top3_multidoc` vs `M1_hybrid_wide_top3`)**:
   - `both=65`, `top3`만 정답 `8건`, **`wide_top3`만 정답 `20건`** (`2403`, `7061`, `7141`, `8005`, `8756`, `9010`, `10219`, `10696`, `10872`, `11067`, `11371`, `11477`, `12203`, `12340`, `12384`, `12405`, `13992`, `14023`, `14225`, `14440`).
   - `M1_hybrid` 단독 대비해서도 `M1`만 정답 `7건` vs **`wide_top3`만 정답 `20건`**으로 압도적 우위입니다.

---

## 4. 최종 결정 및 `test-200` 진행 제안

- **최종 RAG 파이프라인 확정 권장**: **`M1_hybrid_wide_top3` (`M1_hybrid` Top-3 문서 검색 + `src/rag.py` 10,800자 표·각주 보존 발췌) × `v14_a1_postthink_dual (b512g)`**
- **다음 단계**: Dev 120에서 **`70.8%` (`+9.2%p`)**의 확실한 우위가 검증되었으므로, 이 조합 그대로 팀 공용 **`test-200` 1회 최종 평가**에 투입하시면 됩니다.
- 관련 산출물:
  - 입력 생성기: [build_m1_wide_top3.py](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/build_m1_wide_top3.py)
  - 집계 스크립트: [analyze_wide_top3.py](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/analyze_wide_top3.py)
  - 공식 점수/비교 JSON: [score_v14_m1_wide_top3.json](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/artifacts/score_v14_m1_wide_top3.json), [compare_v14_top3_vs_wide_top3.json](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/artifacts/compare_v14_top3_vs_wide_top3.json)
