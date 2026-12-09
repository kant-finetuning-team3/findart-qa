# 기존 1등 RAG (`M1_hybrid_struct_topk` · `MT3`) × `v14_a1_postthink_dual` 평가 보고서

- **작성일**: 2026-12-09
- **모델 / 추론 계약**: `v14_a1_postthink_dual` (`aicampusLLM/team03@622d4cd8`, `b512g`, `MAX_SEQ_LENGTH=12288`)
- **채점 기준**: Claude Code (`claude-opus-5-5`, `medium`) 단일 심판관, `pure_llm` 6-Anchor (`VALIDATED 120` / `VALIDATED 75`)

---

## 1. 핵심 요약 (Executive Summary)

1. **싱글턴 Dev 120 비교 (`top3_multidoc` vs `M1_hybrid_struct_topk`, 동일 `v14 b512g`)**:
   - **검색 회수율(`gold_in_contexts`)**은 `M1_hybrid`가 **`90.0% (108/120)`**로 `top3_multidoc` (`77.5%`, `93/120`)보다 **+12.5%p (+15건)** 높았습니다.
   - 그러나 **최종 정답률(`fully_met`)**은 `top3_multidoc` **`61.7% (74/120)`** vs `M1_hybrid` **`60.0% (72/120)`**로 `top3_multidoc`이 **+1.7%p (+2건)** 앞섰습니다.
   - **원인**: `M1_hybrid`는 `Top-4 청크(평균 2,965자)`만 잘라 넣기 때문에 문서 ID는 맞춰도(`90.0%`) 질문이 요구하는 세부 항목·각주 일부가 청크 밖에 남는 경우가 생겨, `sufficient_coverage_rate`는 오히려 `84.2% → 81.7%`로 낮아지고 `요구 항목 누락`이 `24 → 30건`으로 늘었습니다. 반대로 `top3_multidoc`이 못 찾던 15건(`14440`, `12768`, `12384` 등)은 `M1_hybrid`가 정확히 구제해 냈습니다.
2. **멀티턴 `MT3_hybrid_context_p0` × `v14` (75턴)**:
   - 전체 `75턴`: **`42/75` (56.0%)** (`부분 11`, `미흡 21`, `보류 1` [`7547`]) — 어제 `Exp 2 + MT3` (`42/75`, `56.0%`)와 동일 수준.
   - `v14` 학습셋 6건 제외 **무누수 `69턴`**: **`39/69` (56.5%)** (`부분 10`, `미흡 19`, `보류 1`).

---

## 2. 싱글턴 Dev 120 정밀 비교: `top3_multidoc` vs `M1_hybrid_struct_topk` (모두 `v14 b512g`)

| 구분 | `top3_multidoc + v14` | `M1_hybrid_struct_topk + v14` | 차이 (`M1 - top3`) |
| --- | ---: | ---: | ---: |
| **1단: `retrieved_rate`** | `106/120` (88.3%) | **`116/120` (96.7%)** | **+8.3%p (+10건)** |
| **1단: `in_contexts_rate`** | `93/120` (77.5%) | **`108/120` (90.0%)** | **+12.5%p (+15건)** |
| **1단: Judge `sufficient_coverage`** | **`101/120` (84.2%)** | `98/120` (81.7%) | -2.5%p (-3건) |
| **2단: `reader_given_sufficient`** | `74/101` (73.3%) | **`72/98` (73.5%)** | +0.2%p |
| **2단: `reader_given_in_contexts`** | **`68/93` (73.1%)** | `70/108` (64.8%) | -8.3%p |
| **3단: 근거부족 기권율** | **`16/19` (84.2%)** | `15/22` (68.2%) | -16.0%p |
| **3단: 근거부족 환각률** | **`3/19` (15.8%)** | `7/22` (31.8%) | +16.0%p |
| **최종 `fully_met` (`clean_subset`)** | **`74/120` (61.7%)** | `72/120` (60.0%) | -1.7%p (-2건) |
| **부분 충족 / 미흡 / 보류** | `17` / `29` / `0` | `20` / `28` / `0` | 부분 `+3`, 미흡 `-1` |
| **평균 토큰 / 지연시간** | `522.7 tok` / `35.69s` | **`520.1 tok` / `28.03s`** | **-7.66s/건** |

### 오류/진단 태그 비교
- **진단(`diagnostics`)**: `실제 지문 밖 주장` (`top3` 13 → `M1` 21), `검색·문맥 근거 부족` (`19 → 22`), `생성 답변 검토` (`27 → 26`)
- **`M1_hybrid` 주요 오류(`errors`)**: `요구 항목 누락` **30**, `근거 한계 처리 오류` 8, `대상·계정 혼동` 8, `대상 행 누락` 4, `사건·기간 혼동` 3, `계산·방향 오류` 3, `단위·환산 오류` 2, `지문 밖 주장` 1, `기타` 1
- **Paired 승패 (`scope=pipeline`)**: 양쪽 정답 `both=57`, `top3`만 정답 `17`, `M1`만 정답 `15`, 양쪽 미달 `31` (등급 기준 `M1` 우세 `19건` vs `top3` 우세 `20건`).
  - `M1` 단독 정답 대표(`미흡→완전 충족`): `14440`, `12768`, `12384`, `12340`, `11477`, `10872`, `10219`, `9010`
  - `top3` 단독 정답 대표(`완전 충족→미흡`): `14270`, `11314`, `10000`, `9240`, `8002`, `7951`, `6254`, `4586`

---

## 3. 멀티턴 `MT3_hybrid_context_p0` × `v14` (75턴)

| 구분 | 전체 75턴 | 무누수 69턴 (`v14_train_ids` 6건 제외) |
| --- | ---: | ---: |
| **1단: `retrieved_rate` / `in_contexts_rate`** | `72/75` (96.0%) / **`70/75` (93.3%)** | `64/69` (92.8%) |
| **1단: Judge `sufficient_coverage`** | `61/75` (81.3%) | - |
| **2단: `reader_given_sufficient`** | `42/61` (68.9%) | - |
| **3단: 근거부족 기권율 / 환각률** | `9/14` (64.3%) / `5/14` (35.7%) | - |
| **최종 `fully_met`** | **`42/75` (56.0%)** | **`39/69` (56.5%)** |
| **부분 충족 / 미흡 / 보류** | `11` / `21` / `1` (`7547`) | `10` / `19` / `1` (`7547`) |
| **평균 토큰 / 지연시간** | `501.7 tok` / `27.26s` | - |

---

## 4. 시사점 및 다음 개선 방향

- **`M1_hybrid`의 검색기(`90.0%` 회수율) + `top3_multidoc`의 넓은 문맥/표 보존 발췌(`sufficient_coverage 84.2%`)**가 서로 상호보완적입니다.
- 즉, `M1_hybrid`(Dense+Rerank+M1)로 **문서 Top-3 순위를 먼저 정밀하게 잡은 뒤**, 청크 4개만 잘라 넣는 대신 **`src/rag.py`의 표·각주 보존 발췌(`max_chars=10800`)로 문맥을 조립**하면, `M1`이 찾아낸 15건의 추가 정답 문서를 살리면서도 청크 절단으로 잃은 17건을 함께 회수할 수 있습니다.
- 관련 산출물:
  - 집계 스크립트: [analyze_m1_mt3.py](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/analyze_m1_mt3.py)
  - 점수/비교 JSON: [score_v14_m1_hybrid.json](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/artifacts/score_v14_m1_hybrid.json), [score_v14_mt3.json](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/artifacts/score_v14_mt3.json), [compare_v14_top3_vs_m1_hybrid.json](file:///C:/Users/chany/OneDrive/바탕%20화면/KANT%20PROJECT%204/findart-qa/experimentals/chanyeongg3-design/rag_v14/artifacts/compare_v14_top3_vs_m1_hybrid.json)
