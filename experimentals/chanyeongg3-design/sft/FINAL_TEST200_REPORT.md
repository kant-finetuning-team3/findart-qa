# FinDart SFT 공통 Test 200 최종 평가 보고서 (`Model E 1ep`)

- **실행 ID / 날짜**: `model_e_minedit550_ep1_sft_test_200` · `2026-12-08`
- **비교 기준선**: `configs/sft-baseline/v1.json` (`P0 + greedy`, `eval-sft-test-200-p0-v1`)
- **공통 Judge**: `gpt-6.2-sol` (`medium`, `pure_llm` 6-앵커, `prompt_sha256=d5949799...`)
- **Hugging Face 모델**: `https://huggingface.co/chazero/findart-qwen3-14b-sft-e-v1` (커밋 SHA: `73e632b6431583a2a983a4c46d9079f9ab57`)
- **경량 산출물**: [baseline_p0_score.json](artifacts/sft_test_200_scores/baseline_p0_score.json) · [model_e_ep1_score.json](artifacts/sft_test_200_scores/model_e_ep1_score.json) · [run_manifest.json](artifacts/run_manifest.json)

---

## 1. 핵심 결과 요약 (`sft-test-200`, 200문항)

| 구분 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 완전 충족률 | 평균 토큰 |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (`P0 + greedy`)** | 70 | 54 | 76 | 0 | 35.0% | 140.6 |
| **Model E 1ep (`560건, lr=5e-5`)** | **100** | **33** | **67** | 0 | **50.0% (`+15.0%p`)** | 194.1 |

- **1:1 문항 이동**: 개선 **`40건`** · 악화 `14건` · 동일 `146건` (신규 `완전 충족` **`+36건`** / 기존 `완전 충족` 회귀 `6건`)

### 선정군별 교정 · 회귀 분해 (`p0-review.jsonl` 기준)

| 선정 당시 구분 | 문항 수 | Baseline 완전 | Model E 완전 | 증감 | 등급 개선 / 악화 | 신규 완전 / 회귀 |
|---|---:|---:|---:|---:|---:|---:|
| **선정 정상군 (`완전 충족`)** | 70 | 68 | **64** | -4 | 1 / 5 | 1 / 5 *(91.4% 유지)* |
| **선정 오류군 (`비완전`)** | 130 | 2 | **36** | **+34** | **39** / 9 | **+35** / 1 |

### 오류 유형별 변화 (`Baseline` → `Model E 1ep`)
- **단위·환산 오류**: `12 → 4` (**`-8`**, -66.7%)
- **요구 항목 누락**: `49 → 42` (**`-7`**)
- **대상·계정 혼동**: `36 → 31` (**`-5`**)
- **지문 밖 주장**: `18 → 15` (**`-3`**)
- **계산·방향 오류**: `25 → 23` (**`-2`**)
- **대상 행 누락**: `1 → 0` (**`-1`**)
- **사건·기간 혼동 / 근거 한계 처리 오류**: `9 → 10 (+1)` / `10 → 11 (+1)`

---

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: `요구 항목 누락`, `단위·환산 오류`, `대상·계정 혼동`, `계산·방향 오류` (SFT 4대 약점 표적)
2. **데이터 구성과 누수 검증**:
   - `src/corpus.py`로 `Test(1,299)`·`calibration(57)`·`Dev(90)` 지문 그룹 완전 격리(누수 `0%`, `run_manifest.json` `leakage_checked=True`)
   - `train_minedit_v3_550.jsonl` **560건** (`Minimal-Edit` 오답 교정 `403건` + `Self-distill` `157건`)로 표준 LoRA(`r=16, alpha=32, lr=5e-5`) 학습 후 `1에폭 (checkpoint-70)` 선정
3. **실제 변화 사례 (원문 대조)**:
   - **개선 사례 1 (`question_id=519`, LG전자 금전대여결정)**:
     - 질문: *"상대회사의 매출액은 전전년도→전년도→당해 연도 순으로 어떻게 변화하였는가?"*
     - 기준선(`미흡`, `사건·기간 혼동`): *"전전년도 26,615,347 → 전년도 21,330,819 → 당해 연도 26,615,347으로 변화하였다."* (전전년도에 당해 연도 수치 오기)
     - 후보(`완전 충족`): *"전전년도 26,151,781백만원 → 전년도 21,330,819백만원 → 당해 연도 26,615,347백만원"* (기간별 수치 및 단위 모두 정확)
   - **개선 사례 2 (`question_id=2011`, LG전자 사업보고서)**:
     - 질문: *"2024년 기준 연결기준 매출 비중이 가장 높은 사업부문은 어디이며, 해당 부문의 매출액과 비중은 각각 얼마인가?"*
     - 기준선(`미흡`, `대상·계정 혼동`): *"이노텍이며, 해당 부문의 매출액은 212,008억원, 비중은 24.2%입니다."*
     - 후보(`완전 충족`): *"H&A이며, 해당 부문의 매출액은 332,033억원, 비중은 37.8%입니다."*
   - **악화 사례 (`question_id=5819`, SK텔레콤 기업지배구조보고서공시)**:
     - 질문: *"2024년 기준 감사위원과 비감사위원 사외이사의 보수 총액·1인당 평균 보수 및 양자 간 보수 비율, 보수정책이 감사위원회의 독립성에 미치는 영향 및 개선 방안은?"*
     - 기준선(`완전 충족`) → 후보(`미흡`, `지문 밖 주장` · `요구 항목 누락`): 보수 수치와 비율(`1.05배`)은 맞았으나 *"독립성에 직접 영향이 없다"*고 단정하고 독립 보수정책 도입 제안을 누락함.

---

## 3. 재현 방법
- **학습 스크립트**: [run_model_e.py](run_model_e.py) (`train_sft.py` + `configs/sft_3way_v1.json`)
- **평가 명령 (`sft-test-200`)**:
```bash
python experimentals/chanyeongg3-design/sft/eval_p0.py \
  --baseline-config configs/sft-baseline/v1.json \
  --questions data/evaluation/sft-test-200.questions.jsonl \
  --rag-docs data/prepared/rag_documents.jsonl \
  --adapter-dir chazero/findart-qwen3-14b-sft-e-v1 \
  --output-dir data/evaluation/sft_test_200_codex/model_e_ep1_eval \
  --run-name model_e_minedit550_ep1_sft_test_200
```
