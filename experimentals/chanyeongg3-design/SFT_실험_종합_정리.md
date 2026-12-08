# FinDart SFT 실험 종합 정리 (`chanyeongg3-design`)

> **기준**: `Dev 90` (`dev_90.jsonl`) · 공식 `pure_llm` 6-앵커 · **`gpt-6.2-sol` (`medium`)** 통일 채점  
> **고정 환경**: `unsloth/Qwen3-14B-unsloth-bnb-4bit`, Colab Pro `NVIDIA L4` (`BF16`, 4-bit `NF4`), `P0 + greedy`  
> **금지·격리 준수**: `sft-test-200.json` 미실행 · `Test(1,299)` / `calibration(57)` 누수 `0%`

---

## 1. 전체 모델 비교 (`gpt-6.2-sol medium`, Dev 90)

| 모델 (학습 설정) | 완전 충족 | 부분 / 미흡 | Baseline 대비 | 개선 / 악화 | `완전` 회귀 / 신규 | 평균 토큰 |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (`P0+greedy`)** | **44 (48.9%)** | 28 / 18 | - | - | - | 140.2 |
| **E 1ep (`560건, lr=5e-5`)** ★1위 | **46 (51.1%)** | 22 / 22 | **+2** | 13 / 14 | 10 / **12** | 192.0 |
| **E 1ep (`560건, lr=4e-5`)** ★2위 | **45 (50.0%)** | 24 / 21 | **+1** | 10 / 11 | 8 / 9 | 204.2 |
| **G 1ep (`698건, rsLoRA r=8, 2e-5`)** | 44 (48.9%) | 23 / 23 | 0 | 6 / 8 | 6 / 6 | 178.8 |
| **H 1ep (`560 Compact, 5e-5`)** | 43 (47.8%) | 27 / 20 | -1 | 10 / 11 | 9 / 8 | 143.8 |
| **E 2ep (`560건, lr=5e-5`)** | 42 (46.7%) | 24 / 24 | -2 | 8 / 14 | 9 / 7 | 185.0 |
| **F 1ep (`Replay 560건, lr=3e-5`)** | 42 (46.7%) | 28 / 20 | -2 | 7 / 10 | 8 / 6 | 171.4 |
| **B s2-2ep (`2단계 커리큘럼`)** | 41 (45.6%) | 24 / 25 | -3 | 9 / 16 | 10 / 7 | 170.7 |
| **C 2ep (`표준LoRA, lr=3e-5`)** | 40 (44.4%) | 31 / 19 | -4 | 5 / 9 | 7 / 3 | 156.7 |
| **D 2ep (`MinEdit 207건, lr=3e-5`)** | 40 (44.4%) | 29 / 21 | -4 | **1 / 6** | **5** / 1 | 145.8 |
| **A 1ep (`rsLoRA, lr=1e-4`)** | 39 (43.3%) | 30 / 21 | -5 | 9 / 13 | 11 / 6 | 182.1 |
| **A 2ep (`rsLoRA, lr=1e-4`)** | 39 (43.3%) | 30 / 21 | -5 | 8 / 14 | 10 / 5 | 158.0 |
| **A 3ep (`rsLoRA, lr=1e-4`)** | 39 (43.3%) | 31 / 20 | -5 | 10 / 14 | 12 / 7 | 160.4 |
| **B s2-1ep (`2단계 커리큘럼`)** | 37 (41.1%) | 29 / 24 | -7 | 6 / 16 | 10 / 3 | 188.0 |

*(모두 보류 0건 / 회귀 = Baseline `완전 충족` 44건 중 하락 건수, 신규 = Baseline 비완전에서 `완전 충족` 도달 건수)*

---

## 2. 모델별 좋아진 점 vs 안 좋아진 점 (`Baseline` 대비)

- **Model A (`ep1~3`, `210건`, `rsLoRA 1e-4`) — `39/90`**
  - **좋아진 점**: `단위·환산 오류`(-2건), `근거 한계 처리 오류`(-1~-2건), `요구 항목 누락`(-1~-3건) 소폭 감소. `ep1`은 `계산·단위` 버킷 소폭 상승(`9→10`).
  - **안 좋아진 점**: 기존 `완전 충족` 회귀(`10~12건`)와 `대상·계정 혼동`(+2~+5), `지문 밖 주장`(+3~+4), `사건·기간 혼동`(+1~+3)이 크게 늘어 모든 에폭이 Baseline을 하회.
- **Model B (`s2-1ep`, `s2-2ep`, 2단계 커리큘럼) — `37 → 41/90`**
  - **좋아진 점**: `s2-2ep`에서 `계산·단위` 버킷 크게 개선(`9→11/14`), `요구 항목 누락`(-3)·`근거 한계`(-2) 감소.
  - **안 좋아진 점**: `대상·계정 혼동`(+7건)과 `지문 밖 주장`(+2), `미흡` 문항 급증(`18→25건`)으로 전체 순감(`-3`).
- **Model C (`ep2`, `210건`, 저강도 표준LoRA `3e-5`) — `40/90`**
  - **좋아진 점**: `A`/`B` 대비 악화(`9건`)와 `미흡`(`19건`) 방어가 양호했고, `계산·단위`(`9→10`)·`사건·기간`(`7→8`)·`대상 행 누락`(-2) 소폭 개선.
  - **안 좋아진 점**: 학습 강도가 약해 신규 `완전 충족`이 `3건`에 그쳤고 `normal` 버킷(`18→14`) 하락.
- **Model D (`ep2`, Minimal-Edit `207건`, `3e-5`) — `40/90`**
  - **좋아진 점**: 전 모델 중 **회귀(`5건`)·악화(`6건`)가 가장 적고** 평균 토큰(`145.8`)이 Baseline(`140.2`)과 가장 유사.
  - **안 좋아진 점**: 교정 샘플(`104건`) 부족으로 신규 `완전 충족`이 `1건`뿐이었고 `계산·방향 오류`가 증가(`+5건`).
- **Model E `1ep` (`560건`: 교정 403 + Self-distill 157, `lr=5e-5`) — `46/90` ★1위**
  - **좋아진 점**: **약점 버킷 4종 전부 Baseline 상회** (`계산·단위` `9→11`, `근거` `6→8`, `사건·기간` `7→8`, `누락` `4→5`). `요구 항목 누락` 오류가 **`30→23건(-7)`**으로 크게 줄어 신규 `완전 충족` `+12건` 달성.
  - **안 좋아진 점**: `normal` 버킷 회귀(`18→14`, 회귀 6건), 평균 토큰 증가(`140.2→192.0`), `대상·계정 혼동`(+5)·`지문 밖 주장`(+4) 증가. *(2에폭 `42/90`은 과적합으로 하락)*
- **Model E `1ep` (`560건`, `lr=4e-5`) — `45/90` ★2위**
  - **좋아진 점**: `5e-5` 대비 전체 회귀(`10→8건`)와 `normal` 회귀(`6→5건`, `normal 14→15`)가 소폭 줄었고, `대상 행 누락`(**`5→0건`**)·`요구 항목 누락`(`30→22건, -8`)·`계산·방향`(-1) 개선.
  - **안 좋아진 점**: 신규 `완전 충족`도 `12→9건`으로 함께 줄었고, 평균 토큰(`204.2`)과 `지문 밖 주장`(+5)·`대상·계정 혼동`(+6)은 남아 회귀 `8건` 중 4건이 `지문 밖 주장`에서 발생.
- **Model F `1ep` (`560건`: 교정 265 + Self-distill 295, `lr=3e-5`) — `42/90`**
  - **좋아진 점**: `E` 대비 평균 토큰(`171.4`)과 `지문 밖 주장`(+0)·`대상·계정 혼동`(+1) 부작용 감소, `근거` 버킷은 최고(`6→9/18`).
  - **안 좋아진 점**: `Self-distill` 비중을 52.7%로 높였으나 **`normal` 버킷은 `18→12/30`으로 최저**였고, 교정 샘플 축소(`403→265`) + 저학습률(`3e-5, 1ep`)로 신규 `완전 충족`이 `6건`으로 반감.
- **Model G `1ep` (`698건`: 교정 403 + Self-distill 295, `rsQLoRA r=8, α=16, lr=2e-5`) — `44/90`**
  - **좋아진 점**: **`normal` 버킷 `16/30` (회귀 4건) · 전체 회귀 `6건`으로 560+건 모델 중 최저 회귀** 달성. `지문 밖 주장`도 Baseline 대비 `-2건`(4→2건)으로 완전 억제했고, `요구 항목 누락`(-7)·`대상 행 누락`(-4)·`근거 한계`(-3) 모두 개선.
  - **안 좋아진 점**: `r=8` 축소 + `Self-distill 295` 희석 영향으로 **`계산·방향 오류`가 급증(`+7건`, `calc_unit 11→8/14`)**하며 총점이 `44/90`(Baseline 동률)에 머무름.

---

## 3. 산출물 위치 요약 (`data/` 경로는 `.gitignore` 제외)

- **스크립트 (`experimentals/chanyeongg3-design/sft/`)**:
  - 학습/추론: [train_sft.py](sft/train_sft.py), [eval_p0.py](sft/eval_p0.py), [sft_3way_v1.json](sft/configs/sft_3way_v1.json)
  - 데이터 구축: [dataset.py](sft/dataset.py), [expand_train_500.py](sft/expand_train_500.py), [build_minedit_dataset.py](sft/build_minedit_dataset.py), [build_minedit_550.py](sft/build_minedit_550.py), [build_replay_v4.py](sft/build_replay_v4.py), [build_model_g_dataset.py](sft/build_model_g_dataset.py)
  - Colab 실행기: [run_model_d.py](sft/run_model_d.py), [run_model_e.py](sft/run_model_e.py), [run_model_e_lr4e5.py](sft/run_model_e_lr4e5.py), [run_model_f.py](sft/run_model_f.py), [run_model_g.py](sft/run_model_g.py)
- **로컬 데이터 & 채점 패킷** (`data/experiments/chanyeongg3-design/sft_3way_20261204/`):
  - 데이터셋: `dataset/train_210_structured.jsonl`, `train_minedit_v2.jsonl`, `train_minedit_v3_550.jsonl`, `train_replay_v4.jsonl`, `train_minedit_g_698.jsonl`, `dev_90.jsonl`, `dev_90_key.json`, `preference_pairs.jsonl`
  - 추론 & 공식 채점: `evals/<model_tag>/predictions.jsonl`, `codex_eval_packets/<model_tag>/{packet.json, judge.json, score.json}`, `codex_eval_packets/HANDOFF.md`
- **Google Drive 어댑터** (`MyDrive/PROJECT 4/07-SFT-3Way-20261204/runs/`):
  - `model_a_single`, `model_b_stage1`, `model_b_stage2`, `model_c_lowlr_stdlora`, `model_d_minedit`, `model_e_minedit550`, `model_e_lr4e5`, `model_f_replay`
