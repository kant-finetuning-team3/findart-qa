# FinDart-QA SFT 실험 트랙 (`chanyeongg3-design`)

> **프로젝트**: KANT LLM 1기 4차 프로젝트 3팀 — FinDartBench 한국어 기업공시 QA  
> **고정 기준 (`Lock`)**: `unsloth/Qwen3-14B-unsloth-bnb-4bit` · Colab Pro `NVIDIA L4` (`BF16`, 4-bit `NF4`) · `P0 + greedy` · `Test(1,299)` / `calibration(57)` 누수 `0%`

---

## 1. 핵심 요약

1. **프롬프트 튜닝 (`V0 → V6`)**: `test-200` (`gpt-6-luna`, Oracle) 기준 **`54.0% (108/200)` → `61.0% (122/200, +7.0%p)`** (`단위·환산 오류 9→0`).
2. **SFT 통제 실험 (`Baseline` vs `A~H`, `Dev 90`, `gpt-6.2-sol medium`)**:
   - `Train 210` 전면 재작성(`A·B·C`, `37~41/90`)은 분포 충돌·회귀로 Baseline(`44/90`)을 넘지 못함.
   - **560건 확장 + Minimal-Edit(`Model E`)**로 처음 Baseline을 초과해 **`E 1ep (5e-5)` `46/90 (51.1%)` ★1위**, **`E 1ep (4e-5)` `45/90 (50.0%)` ★2위** 달성 (`G` 44/90, `H` 43/90).
3. **최종 `sft-test-200` 1회 평가 (`gpt-6.2-sol medium`)**: 1위 후보 **`Model E 1ep (5e-5)`**가 `Baseline P0 (70/200, 35.0%)` 대비 **`100/200 (50.0%, +30건 / +15.0%p)`** 달성 ([FINAL_TEST200_REPORT.md](sft/FINAL_TEST200_REPORT.md)).

---

## 2. 주요 모델 성적 요약 (`Dev 90`, `gpt-6.2-sol medium`)

> 전체 12개 모델 비교표·장단점 상세 분석은 [SFT_실험_종합_정리.md](SFT_%EC%8B%A4%ED%97%98_%EC%A2%85%ED%95%A9_%EC%A0%95%EB%A6%AC.md)에서 확인할 수 있습니다.

| 모델 | 데이터 구성 (`교정` / `Self-distill`) | 완전 / 부분 / 미흡 | Baseline 대비 | `완전` 회귀 / 신규 | 평균 토큰 |
|---|---|---:|---:|---:|---:|
| **Baseline (`P0+greedy`)** | - | **44** / 28 / 18 | - | - | 140.2 |
| **E 1ep (`5e-5`)** ★1위 | 560건 (`403` / `157`) | **46** / 22 / 22 | **+2** | 10 / **12** | 192.0 |
| **E 1ep (`4e-5`)** ★2위 | 560건 (`403` / `157`) | **45** / 24 / 21 | **+1** | 8 / 9 | 204.2 |
| **G 1ep (`rsQLoRA r=8, 2e-5`)** | 698건 (`403` / `295`) | 44 / 23 / 23 | 0 | **6** / 6 | 178.8 |
| **E 2ep (`5e-5`)** | 560건 (`403` / `157`) | 42 / 24 / 24 | -2 | 9 / 7 | 185.0 |
| **F 1ep (`3e-5`)** | 560건 (`265` / `295`) | 42 / 28 / 20 | -2 | 8 / 6 | 171.4 |
| **B s2-2ep (`2단계`)** | Stage1 `90` → Stage2 `150` | 41 / 24 / 25 | -3 | 10 / 7 | 170.7 |
| **C 2ep / D 2ep** | `210건` / `207건` | 40 / 31 / 19 · 40 / 29 / 21 | -4 | 7 / 3 · **5** / 1 | 156.7 · 145.8 |

---

## 3. 폴더 구조 및 파일 안내

```text
experimentals/chanyeongg3-design/
├── README.md                              # 전체 실험 개요 (현재 문서)
├── SFT_실험_종합_정리.md                    # 12개 모델 상세 비교·장단점·산출물 맵
├── 02_PROJECT4_튜닝_및_실험_모음.ipynb       # [활성] Colab L4 학습·추론 실행 노트북
├── 01_PROJECT4_메인_파이프라인.ipynb         # [보관] 초기 메인 파이프라인 (재실행 금지)
├── PROJECT_4.ipynb                        # [보관] 초기 탐색 노트북
├── prompt-v0-v6/                          # 1단계: 프롬프트 튜닝 (V0~V6, test-200 61%)
└── sft/                                   # 2~3단계: QLoRA SFT 코드 및 경량 산출물
    ├── README.md                          # SFT 디렉토리 상세 가이드 및 실행 순서
    ├── configs/sft_3way_v1.json           # SFT 공통 하이퍼파라미터·Lock 설정
    ├── artifacts/                         # 경량 산출물 (manifest, 선호쌍, 12개 모델 score.json)
    ├── dataset.py / expand_train_500.py   # 격리 데이터셋 및 500건 추가 채굴
    ├── build_*.py                         # D(207) · E(560) · F(560) · G(698) 데이터셋 구축
    ├── train_sft.py / eval_p0.py          # QLoRA 학습 및 P0 greedy 추론기
    └── run_model_*.py                     # Colab L4 일괄 실행기 (D · E · E_lr4e5 · F · G)
```

| 바로가기 | 설명 |
|---|---|
| [SFT_실험_종합_정리.md](SFT_%EC%8B%A4%ED%97%98_%EC%A2%85%ED%95%A9_%EC%A0%95%EB%A6%AC.md) | 12개 모델 비교표, 모델별 좋아진 점/안 좋아진 점, 전체 산출물 위치 |
| [sft/README.md](sft/README.md) | SFT 스크립트 역할 및 재현 실행 순서 |
| [sft/artifacts/codex_scores/HANDOFF.md](sft/artifacts/codex_scores/HANDOFF.md) | `gpt-6.2-sol medium` 통일 채점 공식 집계 및 문항별 전이 요약 |
| [prompt-v0-v6/report.md](prompt-v0-v6/report.md) | 프롬프트 튜닝(`V0~V6`) & `test-200` 분석 리포트 |

---

## 4. 대용량 파일 및 평가 정책 안내

- **Git 제외 항목 (`.gitignore`)**: 학습 데이터셋(`*.jsonl`), 추론 예측(`predictions.jsonl`), Judge 원문/패킷(`packet.json`, `judge.json`), LoRA 어댑터 가중치는 용량상 Git에 포함하지 않으며 Google Drive(`MyDrive/PROJECT 4/07-SFT-3Way-20261204/`)에 보관 중입니다.
- **Hugging Face 어댑터 (Public)**: `https://huggingface.co/chazero/findart-qwen3-14b-sft-e-v1` (`commit: 73e632b6431583a2a983a4c46d9079f9ab57`)
- **봉인 테스트셋**: `sft-test-200.json` 최종 1회 평가 완료 (`70/200 → 100/200`, [FINAL_TEST200_REPORT.md](sft/FINAL_TEST200_REPORT.md)).
