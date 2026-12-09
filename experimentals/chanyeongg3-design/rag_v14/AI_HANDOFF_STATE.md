# FinDart QA — 작업 인수인계 문서 (AI 공용 컨텍스트)

- **최종 갱신일**: 2026-12-09
- **작업 브랜치**: `exp/chanyeongg3-rag-v14-step5` (최신 `origin/main` `135b981` 병합 완료, PR #33 연결)
- **작업 디렉터리**: `experimentals/chanyeongg3-design/rag_v14/`
- **대용량 로컬 산출물 경로**: `data/experiments/chanyeongg3-design/rag_v14/` *(Git 제외)*
- **Python 가상환경**: `C:\Users\chany\.venvs\findart-rag\Scripts\python.exe`

---

## 1. 절대 준수 규칙 (모든 AI 공통)
1. **`test-200` / `sft-test-200` / `calibration` 문항 내용 절대 열람 금지** (무누수 유지).
2. **Colab L4 런타임 유지**: 사용자가 명시적으로 지시할 때까지 브라우저의 Colab L4 런타임을 끊지 말 것.
3. **공식 추론·채점 계약**:
   - Base: `unsloth/Qwen3-14B-unsloth-bnb-4bit` (`rev=46105e245750aad3be7fd1d81c21cb03a0e438ed`)
   - SFT 어댑터: `aicampusLLM/team03` (`rev=622d4cd86939d3f242722c28030d84564f2be809`, `v14_a1_postthink_dual`)
   - 추론 길이 가드: `MAX_SEQ_LENGTH=12288`, `truncation=True`
   - 채점: `claude-opus-5-5` (`medium`), `pure_llm` 6-Anchor (`scripts/evaluate.py`)

---

## 2. 지금까지 완료된 실험 결과 요약

### A. 무누수 Dev 120 (`rag_dev120_clean_ids.json`, `v14_train_ids.json` 529건 제외)
| 조합 | `in_contexts` | Judge `sufficient_coverage` | `요구 항목 누락` | **완전 충족 (`fully_met`)** |
| :--- | ---: | ---: | ---: | ---: |
| `Base (p0lock) + top3_multidoc` | 77.5% (93) | 82.5% (99) | 18 | `72 / 120` (**60.0%**) |
| `v14 (b512g) + M1_hybrid` *(Top-4 청크)* | **90.0% (108)** | 81.7% (98) | 30 | `72 / 120` (**60.0%**) |
| `v14 (b512g) + top3_multidoc` | 77.5% (93) | 84.2% (101) | 24 | `74 / 120` (**61.7%**) |
| **`v14 (b512g) + M1_hybrid_wide_top3`** *(최종 확정)* | **90.0% (108)** | **92.5% (111)** | **11** | **`85 / 120` (`70.8%`)** |
| `v14 (b512g) + M1_hybrid_wide_top3 + 1턴 Hard Filter` | 90.0% (108) | 92.5% (111) | 11 | `85 / 120` (70.8%, 기각: 추가 이득 없음) |

### B. 멀티턴 `MT3_hybrid_context_p0` × `v14 (b512g)`
- **75턴 전체**: `42/75` (**56.0%**, 부분 11, 미흡 21, 보류 1 [`7547`]), `in_contexts 93.3%`
- **무누수 69턴 (`v14_train_ids` 6건 제외)**: `39/69` (**56.5%**)

### C. 반응 속도 (Colab L4 4-bit 단건 기준)
- `Base (p0lock) + top3_multidoc`: 생성 `10.37s` (`132.5 tok`)
- `v14 (b512g) + M1_hybrid_wide_top3`: 검색 `~1.23s` + 생성 `35.89s` (`515.0 tok`) = **약 `37.1s`**

---

## 3. 다음 가능한 작업 (사용자 지시 대기 중)
1. **최종 `test-200` 3-Arm 비교 (사용자 검토 중)**:
   - 고정 RAG **`M1_hybrid_wide_top3`** (`build_m1_wide_top3.py` 로직) 위에서 아래 3개 모델 모드 비교:
     1. `Base (p0lock, thinking=False)`
     2. `v14_a1_postthink_dual (p0lock, thinking=False)`
     3. `v14_a1_postthink_dual (b512g, 2-Stage Post-Think)`
   - 팀 내 `v14` 기준 `test-200` RAG 실행자는 아직 없음 (`u_10o0o` 및 `chanyeongg3-design` 모두 Dev 120까지 완료).

---

## 4. 핵심 파일 위치
- 요약 인덱스: [`experimentals/chanyeongg3-design/README.md`](../README.md), [`README.md`](./README.md)
- 리포트: [`STEP5_RAG_V14_REPORT.md`](./STEP5_RAG_V14_REPORT.md), [`M1_HYBRID_MT3_V14_REPORT.md`](./M1_HYBRID_MT3_V14_REPORT.md), [`WIDE_TOP3_DECISION_REPORT.md`](./WIDE_TOP3_DECISION_REPORT.md)
- 스크립트: [`build_rag_v14_inputs.py`](./build_rag_v14_inputs.py), [`build_m1_wide_top3.py`](./build_m1_wide_top3.py), [`build_m1_wide_top3_hardfilter.py`](./build_m1_wide_top3_hardfilter.py), [`run_v14_rag_eval.py`](./run_v14_rag_eval.py)
- 공식 점수·비교 JSON: [`artifacts/`](./artifacts/)
