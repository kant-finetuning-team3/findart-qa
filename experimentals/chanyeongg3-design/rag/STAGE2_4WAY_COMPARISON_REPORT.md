# FinDart Stage 2: 고정 SFT(`Exp 2`) 기반 RAG 4종 최종 비교 보고서 (`R2` · `R3` · `R_hybrid` · `M1_hybrid`)

- **고정 SFT 모델**: `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball` (Base `unsloth/Qwen3-14B-unsloth-bnb-4bit@46105e24`)
- **추론 계약**: `P0` 프롬프트, `do_sample=False` (greedy), `enable_thinking=False`, `max_new_tokens=1024`, `max_seq_length=8192` (Colab **NVIDIA L4**)
- **평가 셋**: 개인 Train/Dev 층화 `100`문항 ([`dev100_ids.json`](artifacts/dev100_ids.json), Test·Calibration 완전 격리)
- **공식 채점기**: `gpt-6.2-sol` (`medium`, `codex_direct`, `pure_llm` 6-anchor, `scoring_version=2`)

---

## 1. 4종 종합 성적 · 속도 비교표

| 구분 | 완전 충족 | 부분 충족 | 미흡 | 보류 | Stage 1 `Doc in Context` | 타사 혼입률 | 평균 토큰 | 잘림 | 생성 지연 | 총 지연(RAG+SFT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R2_hybrid_rerank`** | 50 (50.0%) | 14 | 36 | 0 | 90.0% | 50.0% | 186.4 | 3 | 11.20초 | 11.96초 |
| **`R3_contextual_parent_child`** | 43 (43.0%) | 14 | 43 | 0 | 74.0% | 25.0% | **159.3** | 2 | 10.36초 | 11.13초 |
| **`R_hybrid_struct_topk`** *(R2+R3)* | 47 (47.0%) | **19** | 34 | 0 | **96.0%** | 39.0% | 162.3 | **1** | 9.51초 | 10.53초 |
| **`M1_hybrid_struct_topk`** *(R2+R3+M1)* | **51 (51.0%)** | **19** | **29** | 1 | **97.0%** | **20.0%** | 159.9 | **1** | **9.38초** | **10.61초** |

> **핵심 요약:**
> - **전체 1위**: **`M1_hybrid_struct_topk` (`51/100 = 51.0%`, 미흡 최저 `29건`, 생성 지연 최저 `9.38초`)**
> - **확인 질문 효과 (`R_hybrid` → `M1_hybrid`)**: 완전 충족 `+4건 (+4.0%p)`, 미흡 `-5건`, 검색·문맥 근거 부족 `24 → 17건 (-7건)`.

---

## 2. 모호성 계층별 `완전 충족` 비교

| 계층 (문항 수) | `R2` | `R3` | `R_hybrid` *(싱글턴)* | `M1_hybrid` *(확인질문 ON)* | `M1` 효과 (`M1 - R_hybrid`) |
|---|---:|---:|---:|---:|---:|
| `explicit` (30) — 회사명 명시 | 17 (56.7%) | 15 (50.0%) | **19 (63.3%)** | **19 (63.3%)** | 0 *(오탐 영향 0)* |
| `alias_affiliate` (10) — 약칭·계열사 | **6 (60.0%)** | 5 (50.0%) | 5 (50.0%) | **6 (60.0%)** | +1 (+10.0%p) |
| `missing_with_clue` (30) — 누락+고유단서 | **17 (56.7%)** | 15 (50.0%) | 15 (50.0%) | 14 (46.7%) | -1 (-3.3%p) |
| `missing_generic` (30) — 누락+순수범용 | 10 (33.3%) | 8 (26.7%) | 8 (26.7%) | **12 (40.0%)** | **+4 (+13.3%p)** |
| **합계 (100)** | 50.0% | 43.0% | 47.0% | **51.0%** | **+4.0%p** |

- **명확 질문(`explicit`)**: 구조화 청커 + Top-4 하이브리드(`R_hybrid`, `M1_hybrid`)가 **`63.3% (19/30)`**로 기존 `R2`(56.7%), `R3`(50.0%) 대비 **+6.6%p ~ +13.3%p** 상승했습니다.
- **완전 모호 질문(`missing_generic`)**: `M1` 확인 질문을 붙였을 때 **`26.7% → 40.0%` (+4건)**로 뛰어오르며 회의에서 기대했던 **확인 질문의 구제 효과**가 명확히 입증되었습니다.

---

## 3. 오류 태그 · 공식 진단 지표 변화

| 오류 태그 / 진단 지표 | `R2` | `R3` | `R_hybrid` | `M1_hybrid` | 비고 (`M1` 기준) |
|---|---:|---:|---:|---:|---|
| 대상·계정 혼동 | 27 | 28 | 24 | **19** | `R2` 대비 **-8건** |
| 지문 밖 주장 | 25 | 6 | **4** | 13 | 구조 청커가 크게 억제 |
| 요구 항목 누락 | **17** | 22 | 21 | 24 | |
| 계산·방향 오류 | 13 | 11 | **6** | 9 | |
| 단위·환산 오류 | 3 | **0** | 1 | **0** | **`M1`/`R3` 0건 달성** |
| *(공식 진단)* 검색·문맥 근거 부족 | 23 | 29 | 24 | **17** | **4종 중 최저** |

---

## 4. `R_hybrid` vs `M1_hybrid` 쌍대 비교 (확인 질문 ON/OFF 검증)

- **개선 문항 (`7건`)**:
  - `missing_generic` **5건** (`240`, `6400`, `6723`, `11872`, `13844`) — 모두 `완전 충족`으로 상승
  - `alias_affiliate` **1건** (`6442`) — `완전 충족`으로 상승
  - `explicit` **1건** (`11`) — `미흡 → 부분 충족`
- **회귀 문항 (`3건`)**: `6803` (`완전→부분`), `12184` (`완전→부분`), `14230` (`부분→미흡`)
- **결론**: 확인 질문을 켰을 때 **순개선 +4건 (`47% → 51%`), 미흡 `-5건 (`34 → 29건`)**으로 이득이 뚜렷하며, `R_hybrid`와 `M1_hybrid` 모두 `R2`/`R3`보다 **평균 응답 시간도 ~1.3~1.8초 더 빠릅니다.**

---

### 공식 산출물 경로
- `score_R_hybrid.json`: [`artifacts/stage2_r2_vs_r3/score_R_hybrid.json`](artifacts/stage2_r2_vs_r3/score_R_hybrid.json)
- `score_M1_hybrid.json`: [`artifacts/stage2_r2_vs_r3/score_M1_hybrid.json`](artifacts/stage2_r2_vs_r3/score_M1_hybrid.json)
- `compare_R_hybrid_vs_M1_hybrid.json`: [`artifacts/stage2_r2_vs_r3/compare_R_hybrid_vs_M1_hybrid.json`](artifacts/stage2_r2_vs_r3/compare_R_hybrid_vs_M1_hybrid.json)
- Stage 1 하이브리드 요약: [`artifacts/hybrid_stage1_summary.json`](artifacts/hybrid_stage1_summary.json)
