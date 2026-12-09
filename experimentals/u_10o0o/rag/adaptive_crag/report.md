# FinDart Bounded Adaptive-CRAG + Contextual Hybrid RAG 실험 리포트 (`H0 → H4`)

- **실행 ID / 날짜**: `adaptive-crag-v1` · `2026-12-09`
- **비교 기준선**: [`src/rag.py`](../../../../src/rag.py) (`BM25RetrieverAssembler`: `top1_p0` / `top3_multidoc`) 및 [`company_resolution/report.md`](../company_resolution/report.md) (`issuer-rag-structure-v5`)
- **설정 · 코드 위치**: [`experiments.json`](configs/experiments.json) · [`dev_v2_120_ids.json`](configs/dev_v2_120_ids.json) · [`dialogues_v2.json`](configs/dialogues_v2.json)
- **실행 산출물**: `data/experiments/u_10o0o/rag_adaptive_crag/` (`step1_sweep/results.json`, `step2_luna_sweep/axis_a_120.json`, `axis_a_120_v2.json`, `axis_b_100_v2.json`, `step4_multiturn/results_v2.json`, `rag_inputs_dev120_h3.jsonl`)

## 1. 핵심 결과 요약

### 1.1 Axis A — 무누수 신규 Dev 120 (`dev_v2_120_ids.json`, `N=120`)

`v14_a1` SFT 학습 풀(`529`건)·Test(`1,299`)·Calibration(`57`) 공시 그룹과 0% 겹치는 10개 발행사 균형 Dev `120`문항에서의 오프라인 검색·발췌·레이턴시·토큰 비교 결과입니다.

| 구분 | `Hit@1` | `Hit@3` | `Hit@5` | `MRR@5` | `InCtx` | `AllLines` | `LineRec` | 평균 문자 | Luna 호출(입력/추론토큰) | 비고 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `H0_top1_p0` (`src/rag.py`) | 69 | 93 | 106 | 0.6949 | 69 | 66 (55.0%) | 0.5449 | - | 0회 | P50 `4.63ms` |
| `H0_top3_multidoc` (`src/rag.py`) | 69 | 93 | 106 | 0.6949 | 93 | 86 (71.7%) | 0.7230 | - | 0회 | P50 `6.16ms` |
| **`H1a` Contextual Blocks RRF (No LLM)** | **81** | **104** | 110~111 | **0.7731** | 103~104 | **98~99 (82.5%)** | 0.8174~0.8204 | 9,510 | 0회 | P50 `57~65ms` |
| `H1b` Atomic Section/Table RRF | 73 | 101 | 107 | 0.7232 | 101 | 94 (78.3%) | 0.8204 | - | 0회 | 겹침 경계 부재로 `H1a` 대비 열세 |
| `H2_select_low` *(20q 파일럿)* | - | - | 20/20 | - | 17/20 | 17/20 | 0.9684 | 3,236 | 20회 | Rank 1~3 정답 탈락 재현(`-15%p`) |
| `H2_prune_medium` *(절 포함)* | - | - | 110 | - | 102 | 91 (75.8%) | 0.7976 | 5,466 | 120회 (`1.11M` / `r=47.7k`) | 비캐시 P50 `4.6~4.9s` · 과도한 절단 |
| `H2_prune_low` *(절 포함)* | - | - | 110 | - | 103 | 95 (79.2%) | 0.8128 | 6,304 | 120회 (`1.11M` / `r=5.1k`) | 비캐시 P50 `2.43s` |
| `H2_prune_none` *(절 포함)* | - | - | 110 | - | **107** | 97 (80.8%) | 0.8387 | 6,465 | 120회 (`1.11M` / `r=0`) | Rank 4~5 정답 `+4` 승격, 절 축소로 `-5`행 |
| `H3_crag_prune_low_p1000` | - | - | **111** | - | 106 | 98 (81.7%) | 0.8356 | 6,745 | 120회 (`860k` / `r=4.9k`) | `struct_expand=16`, `requery=4` |
| **`H2_doc_prune_none`** *(문서단위)* | - | - | 110 | - | **107** | **101 (84.2%)** | **0.8478** | 7,553 | 120회 (`1.11M` / `r=0`) | 비캐시 P50 `2.34s / P95 2.97s` |
| **`H3_crag_doc_prune_none_skip`** *(최종)* | - | - | **111** | - | **107 (89.2%)** | **101 (84.2%)** | **0.8478** | 8,065 | **103회** (`945k` / `r=0`) | **`Adaptive Skip 17건 무손실` · `CRAG 6건` · `p0lock 27 / b512g 93`** |

### 1.2 Axis B — 레거시 Dev 100 ([`rag-dev-ids.json`](../company_resolution/fixtures/rag-dev-ids.json), `N=100`)

기존 [`company_resolution/report.md`](../company_resolution/report.md)와 완전 동일 100문항 비교 결과입니다.

| 구분 | `Hit@1` | `Hit@5` | `MRR@5` | `InCtx` | `AllLines` | `LineRec` | 입력 토큰 (Luna) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 기존 `structure-v5` (Luna `medium` 루프, Top-2) | - | 95 | - | 68 | 55 | 0.5007 (`373/745`) | `1,202k` (`cross-v1` `1,441k` · `59/100`) |
| `H0_top1_p0` (`src/rag.py`) | 65 | 92 | 0.7615 | 65 | 62 | 0.4617 | 0 |
| `H0_top3_multidoc` (`src/rag.py`) | 65 | 92 | 0.7615 | 87 | 80 | 0.6993 | 0 |
| `H1a` Contextual Blocks RRF (Top-2) | 75 | **99** | **0.8478** | 89 | 85 | 0.8013 | 0 |
| `H1a` Contextual Blocks RRF (Top-3) | 75 | **99** | **0.8478** | 93 | **88** | 0.8188 | 0 |
| **`H3_crag_doc_prune_none_skip`** | - | **99** | **0.8478** | **94** | **88** | **0.8805** | **`725k` (`84회`, 16% Skip)** |
| `H3_crag_doc_prune_low` | - | **99** | **0.8478** | **94** | **88** | **0.8980** | `859k` (`100회`, `CRAG struct_expand=8`) |

### 1.3 Axis C — 멀티턴 30턴 시나리오 (`H4`, [`dialogues_v2.json`](configs/dialogues_v2.json))

- **전체 통과율**: **`30 / 30 (100.0%)`** (13개 스레드, 오타 보정 `HNN`/`삼성젼자`, 종목코드 `066570`, 약칭 `한전`, 본문 약어 `HMMA`, 단순 재표시 검색 0회, **1턴 원문 온디맨드 이력 확장(`history_expand`)**, 명시 출처 0건 차단, 모호성 `SK` 되묻기, 스레드 격리 전 항목 통과).

## 2. 핵심 발견 및 설계 근거

1. **슬라이딩 문맥 블록(`H1a`) > 절·표 원자 분할(`H1b`)**: `H1a`는 4줄 겹침으로 표-본문-각주 경계 문맥을 동시에 유지해 `H1b` 대비 `Hit@1` +8~10건, `AllLines` +5건 우위를 보였다. 여기에 `<br>` 정규화(346/905 문서의 `br` 토큰 오염 제거)와 **표 불변식 Small-to-Big 조립**(`assembler.py`)을 결합해 생성 시 표·합계·각주를 온전히 복원했다.
2. **Direct Selector(`95→68`) 대신 `Doc-Level Negative Pruner`**: LLM이 1~2개 문서·절을 직접 찍는 방식(`H2_select`, `sections_only`)은 `20q` 파일럿(`20→17`)과 `120q`(`101→95`) 모두에서 정답 행을 잘라냈다. 반대로 **문서 단위 타사 오검색 제거만 수행(`allow_section_trim=False`)**하면 Rank 4~5 정답을 Top-3로 승격(`InCtx 103→107`)시키면서도 절단 손실을 0건으로 막았다.
3. **`gpt-6-luna` `reasoning.effort` 역전 현상 및 합의점**: `medium`(`r=47.7k`, `P50=4.9s`)과 `low`(`r=5.1k`, `P50=2.4s`)는 사고 토큰이 늘수록 과감하게 문서를 제거해 오히려 `InCtx`/`AllLines`가 하락했다. **`effort="none"` + Consensus `Adaptive Skip`**(`BM25`와 `Dense` 1순위가 일치하고 `bm25_margin_gap >= 0.18`이면 Luna 0회 스킵)이 **정확도(`InCtx 107/120`, `AllLines 101/120`)·지연(`비캐시 P50 ~2.2s, P95 ~2.9s`, 스킵 시 ~60ms)·비용(`945k`, 14~16% 호출 절감)** 모두에서 파레토 최적점이었다.
4. **외부 API 안전 필터 폴백**: `axis_b` 내 특정 공시 본문이 OpenAI HTTP 400 콘텐츠 필터를 유발했으나, `graph.py`의 무손실 `H1` 폴백 가드로 중단 없이 `99/100 Hit@5`를 완주했다.

## 3. 재현 방법 및 다음 단계

```bash
# 1) 단위·회귀 테스트 및 저장소 규약 검증
.venv-rag/bin/python -m unittest discover -s experimentals/u_10o0o/rag/adaptive_crag/tests -v
python3 -m unittest discover -s tests -v
python3 scripts/evaluate.py check-key

# 2) Step 1~4 실행 및 우승 RAG 입력 내보내기
.venv-rag/bin/python experimentals/u_10o0o/rag/adaptive_crag/run_retrieval_sweep.py
.venv-rag/bin/python experimentals/u_10o0o/rag/adaptive_crag/run_luna_crag_sweep.py --env-file <ENV_PATH> --dataset axis_a --arms H1_no_luna H2_doc_prune_none H3_crag_doc_prune_none_skip --out data/experiments/u_10o0o/rag_adaptive_crag/step2_luna_sweep/axis_a_120_v2.json
.venv-rag/bin/python experimentals/u_10o0o/rag/adaptive_crag/run_multiturn_eval.py --env-file <ENV_PATH> --out data/experiments/u_10o0o/rag_adaptive_crag/step4_multiturn/results_v2.json
.venv-rag/bin/python experimentals/u_10o0o/rag/adaptive_crag/export_rag_inputs.py --env-file <ENV_PATH> --use-luna --luna-strategy prune --effort none --adaptive-skip --no-section-trim --enable-crag --out data/experiments/u_10o0o/rag_adaptive_crag/rag_inputs_dev120_h3.jsonl
```

- **후속 단계 (`Step 4` 14B 종단간 검증)**: 생성된 `data/experiments/u_10o0o/rag_adaptive_crag/rag_inputs_dev120_h3.jsonl`(각 문항의 `messages`, `contexts`, `generation_mode` 포함)을 RunPod GPU에서 [`v14_a1_postthink_dual`](../../../../configs/sft-postthink/v14.json)의 `p0lock` / `b512g` / **`adaptive_think`**(`generation_mode`에 따라 `p0lock` 27건 + `b512g` 93건 동적 전환) 및 `Base`로 추론한 뒤 `scripts/evaluate.py`로 `rag_breakdown`을 최종 비교한다.
