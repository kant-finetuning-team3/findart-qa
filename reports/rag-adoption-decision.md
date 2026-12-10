# STEP 5 팀 RAG 최종 비교 및 실서비스 채택안 (`test-200`)

- **작성일**: 2026-12-10
- **목적**: 팀 합의 SFT 모델([`v14_a1_postthink_dual`](../configs/sft-postthink/v14.json), `aicampusLLM/team03@622d4cd8`) 위에서 팀원 4인 전원이 완료한 공식 `test-200` RAG 실험 결과를 정량 비교하고, **실서비스 승격 및 시연 서버(`my-cloud`) 반영 대상 파이프라인**을 확정하기 위한 회의용 의사결정 문서입니다.
- **전제**: 각 팀원의 실험은 **추론 환경(`8,192` vs `12,288`), 평가 조건(순수 1턴 vs 2턴 정답 회사 주입), Judge 모델**이 다르므로 단순 절대 점수 비교를 피하고 **공정성·실배포 적합성·오류/환각·지연·인프라 6축**으로 비교합니다.

---

## 1. 최종 채택 권고안 (요약)

| 역할 | 채택 대상 | 근거 요약 |
| --- | --- | --- |
| **메인 실서비스 (기본 `adaptive_crag`)** | **`u_10o0o` `H5_Balanced_v6` (+ `v7` 보강) × `v14 postthink_b512g`** | 순수 1턴 · 실배포 `8,192` 초과 **0건** 조건에서 **`125/200` (전체 62.5%, 보류 제외 66.5%)** 단독 1위. `H0` 대비 **+44건(`p=1.03e-7`)**, 핵심 환각 **-43.5%**, 근거 부족 무환각 기권 **80.0%**, `v7` 코퍼스 외 **60% 즉시 기권**. |
| **빠른 응답 프리셋 (`fast` 토글)** | **`H5_Balanced_v6` (+ `v7`) × `v14 p0lock`** | 동일 RAG 입력(평균 1,737토큰)으로 **`114/200` (57.0%, 보류 제외 60.6%)**, 단일 사용자 체감 지연 **~8초**(`b512g` 20~45초 대비 3~4배 단축). 일반 채팅 UI에 PIN 없는 안전 프리셋 토글(`정밀 분석 / 빠른 답변`)로 병행 제공. |
| **경량·무비용 폴백** | **기존 `hybrid_no_luna` / `bm25_top3`** *(참고: `kokoball-eval` BM25 `fw_top2_off`)* | 외부 API·임베딩 장애 시 무과금 로컬 동작 유지 (`bm25_top3`·`hybrid_no_luna` 기존 서비스 테스트 자산 보존). |
| **미채택 (기록 보존)** | `H5_v6 b896+체크리스트`, `M1_hybrid_wide_top3`, `A_wide`, 구 `Bounded H3` | `b896+체크리스트`는 `b512g`와 `12:12` 동률(`p=1.000`)·지연 2배; `M1`은 52건 정답 회사 주입 상한·`8,192` 초과·GPU 리랭커 부담; `A_wide`는 순수 1턴 `51.0%`로 `H5` 대비 `-11.5%p`; 구 `H3`는 평균 5,413토큰·`8,192` 초과 다발. |

---

## 2. 팀원 4인 STEP 5 `test-200` (`N=200`, `v14 b512g` 중심) 정량 비교표

| 팀원 | 파이프라인 | 추론 환경 / 컨텍스트 | 평가 조건 | `v14 b512g` 완전 충족 *(전체 / 보류 제외)* | `v14 p0lock` 완전 충족 | 근거 충분 시 독해율 | 근거 부족 무환각 기권 *(환각률)* | 평균 입력 / `8,192` 실패 | Judge |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`u_10o0o`** | **`H5_Balanced_v6`** (+`v7` 보강) | **실배포 HF vLLM (`8,192`)** · 2,475자 | **순수 1턴** | **`125/200` (`62.5%` / `66.5%`)** *(1차 Luna 117, 58.5%)* | **`114/200` (`57.0%` / `60.6%`)** | **73.8%** *(124/168)* | **80.0%** *(24/30 · 핵심환각 13건)* | **1,733 tok** / **0건** | `gemini-4-neon` (high, 20-샤드 블라인드) |
| **`chanyeongg3-design`** | `M1_hybrid_wide_top3` *(BM25+bge-m3+reranker Top3)* | Colab L4 (**`12,288`**) · 10,800자 | **2턴 상한** *(52건 정답 회사 hard filter)* | `125/200` (`62.5%` / `62.8%`) | `107/200` (`53.5%` / `53.8%`) | 72.3% | 55.6% *(15/27 · **환각 44.4%**)* | ~10,800자 / `8,192` 미검증 | `claude-opus-5-5` (medium) |
| **`Riddlerio`** | `A_wide` *(BM25+BGE-M3+BGE리랭커 Top3+Stage1 점검)* | Colab L4 · 넓은 발췌 | **순수 1턴** *(오라클 미공급)* | `102/200` (`51.0%` / `51.3%`) | — | 66.7% *(102/153)* | **80.9%** *(38/47 · 환각 19.1%)* | 넓은 발췌 / 0건 *(Colab)* | `pure_llm` *(모델·리비전 미기록)* |
| **`kokoball-eval`** | `fw_top2_off + b6000` *(순수 BM25 Top2)* | **실배포 HF vLLM (`8,192`)** · 6,000tok 상한 | **순수 1턴** *(별도 역질문 ON 집계)* | `95/200` (`47.5%` / `50.8%`) | `88/200` (`44.0%` / `45.6%`) | — | *(역질문 ON 시 68건 되묻기, 미흡 33~34건 차단)* | 4,744 tok / **0건** | `claude-opus-5-5` + 보류 32문항 사람판정 |

- **원본 실험 보고서**:
  - `u_10o0o`: [`experimentals/u_10o0o/rag/adaptive_crag/report.md`](../experimentals/u_10o0o/rag/adaptive_crag/report.md)
  - `chanyeongg3-design`: [`experimentals/chanyeongg3-design/rag_v14/TEST200_WIDE_TOP3_REPORT.md`](../experimentals/chanyeongg3-design/rag_v14/TEST200_WIDE_TOP3_REPORT.md)
  - `Riddlerio`: [`experimentals/Riddlerio/rag-baseline-14b/STEP5_RAG_TEST200_REPORT.md`](../experimentals/Riddlerio/rag-baseline-14b/STEP5_RAG_TEST200_REPORT.md)
  - `kokoball-eval`: [`experimentals/kokoball-eval/rag-budget/report.md`](../experimentals/kokoball-eval/rag-budget/report.md)

---

## 3. 결정적 비교 분석 (왜 `H5_Balanced_v6 + v7`인가?)

### 3.1 순수 1턴 공정 비교: `Riddlerio A_wide`가 입증한 오라클 상한 효과
- `chanyeongg3-design`의 `M1_hybrid_wide_top3`(`125/200`)과 `Riddlerio`의 `A_wide`(`102/200`)는 모두 **BM25 + BGE-M3 RRF → BGE 리랭커 Top-3 + 표 보존 넓은 발췌**라는 동일한 검색·발췌 계열을 사용했습니다.
- 결정적 차이는 **2턴째 정답 회사 hard filter 주입(52/200건, 26%)** 여부였습니다. 오라클을 제거한 순수 1턴 실측(`Riddlerio A_wide`)은 **`102/200 (51.0%)`**으로, 순수 1턴 기준 `H5_Balanced_v6 + b512g`(**`125/200, 62.5%`**)가 모든 순수 1턴 후보를 **`+11.5%p ~ +15.0%p`** 앞섭니다.
- 심지어 `H5_Balanced_v6 + p0lock` 저지연 모드(**`114/200, 57.0%`**)만으로도 다른 순수 1턴 `b512g` 후보들(`102/200`, `95/200`)을 크게 상회합니다.

### 3.2 실배포 HF vLLM `8,192` 컨텍스트 한도와 입력 효율
- 팀 튜터 HF Dedicated Endpoint는 `--max-model-len 8192`로 고정되어 있습니다([`configs/service/base.yaml`](../configs/service/base.yaml)).
- 넓은 발췌 계열(`H0_top3` 9,867자 · `M1` 10,800자)은 `8,192` 한도를 대량 초과합니다(`H0_top3`에서 200문항 중 **66건 초과**, 클램핑 보정 후에도 6건 실행 실패; 현재 공용 `Bounded H3` 역시 Dev 120 기준 평균 5,413토큰·37건 초과).
- 반면 `H5_Balanced_v6`는 시맨틱 카드 + 라인 스팬 정밀 발췌로 평균 입력을 **1,733토큰**(`H0` 대비 `-72.7%`)으로 압축해 **`8,192` 초과 0건**을 달성했고, 신호 밀도(`3.8×`) 상승으로 14B 독해율(`73.8%`)과 응답 지연 모두를 개선했습니다.

### 3.3 Judge 신뢰도 교차 검증 및 `b512g` vs `b896+체크리스트` 종결
- `u_10o0o` 4개 Arm 유효 문항 794건 전체를 1차 경량 Judge(`gpt-6-luna low`)에 이어 상위 Judge(**`gemini-4-neon high`, 20-샤드 통합 블라인드**)로 재채점한 결과:
  - 4범주 완전 일치 **83.8% (665/794, κ=0.729)**, 보류 제외 3등급 일치 **88.4% (662/749, κ=0.796)**, 완전 충족 이진 일치 **90.4% (718/794)**.
  - 1차 `Luna`가 점수를 부풀린 것이 아니라 더 보수적이었으며, `Neon`은 `Q6297`·`Q7556`·`Q7562`·`Q9331`·`Q9381`·`Q9388`·`Q9451`(KAPES 건수) 등 `Riddlerio`·`kokoball-eval`도 독립 제보한 **채점표-원문 충돌 문항**을 정확히 `판정 보류(null)`로 걸러냈습니다.
  - 공식 쌍대 비교에서 **`H5_v6 (b512g)` vs `H5_v6 (b896+체크리스트)`는 `both=110, 12:12` 완전 동률(`p=1.000`)**이므로, 지연이 약 2배인 `b896+체크리스트`를 기각하고 **`b512g`를 단독 채택**합니다.

### 3.4 6축 실서비스 적합성 매트릭스

| 평가 축 | `u_10o0o` `H5_v6 (+v7)` | `chanyeongg3` `M1_wide_top3` | `Riddlerio` `A_wide` | `kokoball` `fw_top2_off` |
| --- | :---: | :---: | :---: | :---: |
| 순수 1턴 정확도 (`test-200`) | **최우수 (62.5% / 보류제외 66.5%)** | 미측정 *(52건 오라클 상한 62.8%)* | 중 (51.0%) | 중하 (47.5%) |
| 실배포 `8,192` 컨텍스트 안정성 | **최우수 (1,733 tok, 초과 0건)** | 위험 *(10,800자, 12,288 기준)* | 미검증 *(Colab 넓은 발췌)* | 우수 *(4,744 tok, 초과 0건)* |
| 근거 부족 기권 · 환각 억제 | **최우수 (기권 80.0%, 핵심환각 13건, OOC 60% 차단)** | 미흡 *(환각률 44.4%)* | 우수 *(기권 80.9%, 환각 19.1%)* | 양호 *(되묻기 ON 차단 검증)* |
| `my-cloud` ARM64 CPU 서빙 적합성 | **우수** *(KURE-v3 캐시 + 사전태깅 SQLite 5.4MB + Luna API)* | 부적합 *(실시간 `bge-m3`+`bge-reranker` GPU 부담)* | 부적합 *(실시간 `bge-m3`+`bge-reranker`)* | **최우수** *(순수 CPU BM25, API 0개)* |
| 저지연 모드 / 시연 UX 확장성 | **최우수** *(`p0lock` 57.0% ~8초 + 라인 스팬 하이라이트 직결)* | 보통 | 보통 | 양호 |
| 멀티턴·단위줄 보존 완성도 | **최우수** *(멀티턴 30/30, v7 장거리 단위줄·연결/별도 상속)* | 양호 *(MT3 56.0%)* | 단일 턴 | 단일 턴 |

---

## 4. 회의 채택 후 승격 및 정리 계획 (2단계 실행 범위)

회의에서 본 채택안이 확정되면 별도 승격 브랜치에서 아래 항목을 순차 반영합니다.

1. **`src/rag/crag/` H5(v6+v7) 직교체 승격**: `semantic_indexer`, `span_assembler`, `tools_v2`, `precision_graph` 및 `v7` 보강(`inherited_unit_line`, `scope_lines`, 실서비스 `insufficient` 기권 게이트)을 `src/rag/crag/`로 승격하고, 구 `Bounded H3`(`graph.py`)를 제거해 이중 유지보수를 차단합니다. (`hybrid_no_luna`·`bm25_top3` 경량 폴백 유지)
2. **시맨틱 DB(`catalog_v2.sqlite3`) 표준화 및 배포 연동**: `scripts/prepare_semantic_catalog.py` 공용 CLI 및 `configs/service/*.yaml`의 `paths.semantic_db_path`(`runtime/catalog_v2.sqlite3`)를 추가하고, `deployment/deploy_my_cloud.sh`에 사전 태깅 DB 1회 동기화 옵션을 추가합니다(DB 미존재 시 기동 타임아웃·과금 없이 결정론적 fallback 자동 생성).
3. **서비스·웹 UI 안전 프리셋 토글**: 백엔드 기본 `llm.thinking_mode`를 `postthink_b512g`로 맞추고, 일반 채팅 입력창에 PIN 없이 전환 가능한 **`정밀 분석(b512g)` / `빠른 답변(p0lock)`** 토글을 추가합니다.
4. **레포 및 문서 정리**: `experimentals/u_10o0o/rag/adaptive_crag/`의 중복 코어 모듈을 제거해 `src/rag/crag/` 직접 import로 전환(평가 러너·`report.md`·테스트 보존, 타 팀원 `experimentals/` 무변경), `docs/architecture.md`·`deployment/README.md` 계약 동기화 및 `make check` 전수 통과 검증.
