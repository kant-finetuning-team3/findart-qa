# `sft/` — FinDart-QA QLoRA SFT 실험 스크립트 및 산출물

> **공통 제약 (`configs/sft_3way_v1.json`)**: `Qwen3-14B-4bit (NF4)`, `QLoRA r <= 16`, `batch=1`, `grad_accum=8`, `max_seq_length=8192`, `P0 + greedy`, `seed=42`, Colab Pro `L4`

---

## 1. 파일 구성

| 분류 | 파일 | 설명 |
|---|---|---|
| **설정** | [configs/sft_3way_v1.json](configs/sft_3way_v1.json) | 3-Way 및 후속 SFT 공통 설정 |
| **학습 · 추론** | [train_sft.py](train_sft.py) · [eval_p0.py](eval_p0.py) | Assistant-Only Loss QLoRA 학습기 및 `P0+greedy` 추론기 |
| **데이터 구축** | [dataset.py](dataset.py) · [expand_train_500.py](expand_train_500.py) | 누수 격리 `Train 210 / Dev 90` 및 추가 500건 후보 선별 |
| | [build_minedit_dataset.py](build_minedit_dataset.py) · [build_minedit_550.py](build_minedit_550.py) | `Model D` (207건) · `Model E` (560건) Minimal-Edit 데이터 구축 |
| | [build_replay_v4.py](build_replay_v4.py) · [build_model_g_dataset.py](build_model_g_dataset.py) | `Model F` (560건 리플레이) · `Model G` (698건 균형 결합) 구축 |
| **Colab 실행기** | [run_model_d.py](run_model_d.py) · [run_model_e.py](run_model_e.py) · [run_model_e_lr4e5.py](run_model_e_lr4e5.py) · [run_model_f.py](run_model_f.py) · [run_model_g.py](run_model_g.py) | Colab `L4` 원클릭 학습 + `Dev 90` 추론 스크립트 |
| **보조 유틸** | [average_adapters.py](average_adapters.py) · [codex_judge.py](codex_judge.py) · [compare_3way.py](compare_3way.py) | 어댑터 가중치 평균, Codex 채점 수집, 비교 리포트 생성 |
| **경량 산출물** | [artifacts/](artifacts) | `run_manifest.json`, `dataset_summary.json`, `preference_pairs.jsonl` (4쌍), 12개 모델 `score.json` |
| **리포트 · 계획** | [report.md](report.md) · [개선_계획.md](개선_계획.md) · [artifacts/codex_scores/HANDOFF.md](artifacts/codex_scores/HANDOFF.md) | 1차 3-Way 리포트, 개선 체크리스트, `gpt-6.2-sol medium` 통일 채점 요약 |

---

## 2. 재현 실행 순서

1. **데이터 구축 (로컬)**:
   - `python experimentals/chanyeongg3-design/sft/build_minedit_550.py` (`Model E`, 560건)
   - `python experimentals/chanyeongg3-design/sft/build_model_g_dataset.py` (`Model G`, 698건)
2. **학습 및 Dev 90 추론 (Colab `L4`)**:
   - Drive `MyDrive/PROJECT 4/07-SFT-3Way-20261204/`에 `dataset/` 및 `scripts/` 배치 후 `run_model_e.py` 또는 `run_model_g.py` 실행
3. **공식 채점 및 집계 (로컬)**:
   - `python scripts/evaluate.py prepare --mode oracle ...` → `gpt-6.2-sol (medium)` 채점 → `python scripts/evaluate.py score ...`
