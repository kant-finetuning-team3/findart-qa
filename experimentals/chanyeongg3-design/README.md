# FinDart-QA 개인 실험 트랙 (`chanyeongg3-design`)

> **공통 고정 기준 (`Lock`)**: `unsloth/Qwen3-14B-unsloth-bnb-4bit` · Colab Pro `NVIDIA L4` (`BF16`, 4-bit `NF4`) · `P0 + greedy` (`thinking=False, temperature=0`) · 누수 격리(`Test 1,299` · `calibration 57` 제외)

---

## 1. 한눈에 보는 실험 흐름 & 핵심 결과

| 단계 | 주요 내용 | 평가셋 · Judge | 핵심 결과 | 상세 문서 |
|---|---|---|---|---|
| **1단계. 프롬프트 튜닝 (`V0~V6`)** | 공시 QA 지침 누적 개선 (`V0 → V6`) | `test-200` (`gpt-6-luna`, Oracle) | `Baseline 54.0% (108/200)` → **`V6 61.0% (122/200, +7.0%p)`** (`단위·환산 9→0`) | [prompt-v0-v6/report.md](prompt-v0-v6/report.md) |
| **2단계. 4-Way SFT 통제 (`A·B·C`)** | 격리 `Train 210 / Dev 90` 구축 + `rsLoRA`/`2단계`/`저강도` 비교 | `Dev 90` (`gpt-6.2-sol medium`, 6-앵커) | `Baseline 44/90` vs `A(39)` · `B(37~41)` · `C(40)` *(전면 재작성 분포 충돌 규명)* | [sft/report.md](sft/report.md) |
| **3단계. Minimal-Edit · 확장 (`D·E·F·G`)** | Base 오답 최소 수정 + Self-distill 리플레이 + `lr` 통제 (`560~698건`) | `Dev 90` (`gpt-6.2-sol medium`, 6-앵커) | **`E 1ep (5e-5) 46/90 (51.1%)`** ★1위 · **`E 1ep (4e-5) 45/90`** ★2위 *(Baseline 초과)* | [SFT_실험_종합_정리.md](SFT_%EC%8B%A4%ED%97%98_%EC%A2%85%ED%95%A9_%EC%A0%95%EB%A6%AC.md) |

---

## 2. 폴더 및 파일 안내

| 경로 | 역할 | 비고 |
|---|---|---|
| [SFT_실험_종합_정리.md](SFT_%EC%8B%A4%ED%97%98_%EC%A2%85%ED%95%A9_%EC%A0%95%EB%A6%AC.md) | `Baseline` 및 `A~F` 12개 모델 비교표, 모델별 장단점, 산출물 맵 | **가장 먼저 보기 추천** |
| [sft/](sft) | QLoRA 학습(`train_sft.py`), 추론(`eval_p0.py`), 데이터 구축(`dataset.py`, `build_*.py`), 실행기(`run_model_*.py`) | `tests/test_repo_conventions.py` 한국어 주석 규약 준수 |
| [sft/artifacts/](sft/artifacts) | 경량 핵심 산출물 (`run_manifest.json`, `dataset_summary.json`, `preference_pairs.jsonl`, 12개 모델 `score.json`, `HANDOFF.md`) | `gpt-6.2-sol medium` 집계 결과 포함 |
| [prompt-v0-v6/](prompt-v0-v6) | 프롬프트 누적 튜닝(`V0~V6`) 프롬프트·설정·오류 분석 리포트 | PR #12 `main` 머지 완료분 |
| [02_PROJECT4_튜닝_및_실험_모음.ipynb](02_PROJECT4_튜닝_및_실험_모음.ipynb) | 현재 사용 중인 Colab `L4` 실행 노트북 | SFT 학습·추론 전용 |
| [01_PROJECT4_메인_파이프라인.ipynb](01_PROJECT4_메인_파이프라인.ipynb) | 초기 파이프라인 노트북 *(보관용)* | 재실행 비권장 |

---

## 3. SFT 실행 순서 요약 (`sft/`)

1. **데이터 구축 & 누수 검증**: `sft/dataset.py` (초기 `Train 210 / Dev 90`) → `sft/expand_train_500.py` → `sft/build_minedit_550.py` (`Model E`, 560건) / `sft/build_model_g_dataset.py` (`Model G`, 698건)
2. **Colab `L4` 학습 & `Dev 90` 추론**: `sft/run_model_e.py`, `sft/run_model_e_lr4e5.py`, `sft/run_model_g.py`
3. **공식 채점 패킷 생성 & 집계**: `scripts/evaluate.py prepare --mode oracle` → `gpt-6.2-sol (medium)` 채점 → `scripts/evaluate.py score`

---

## 4. 데이터 · 어댑터 보관 안내

- 저장소 `.gitignore` 정책상 학습 데이터셋(`data/experiments/chanyeongg3-design/sft_3way_20261204/`), 추론 결과(`predictions.jsonl`), 채점 파일(`packet.json`, `judge.json`, `score.json`), LoRA 어댑터 가중치는 Git에 포함되지 않습니다.
- 전체 학습 데이터와 LoRA 어댑터 체크포인트는 Google Drive(`MyDrive/PROJECT 4/07-SFT-3Way-20261204/`)에 백업·관리되고 있습니다.
- 봉인 평가셋 `sft-test-200.json`은 최종 1등 모델 확정 전까지 미실행 상태를 유지하고 있습니다.
