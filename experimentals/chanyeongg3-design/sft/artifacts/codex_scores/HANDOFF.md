# Antigravity 인계 — FinDart SFT Dev 90 채점 결과

## 목표

완료된 Dev 90 판정과 공식 집계를 Antigravity에서 읽어 기준선 대비 문항별 변화와 후보별 차이를 검토한다.

## 실행 및 검증 상태

- Baseline과 SFT 후보 10개에서 모델당 90건씩, 총 990건을 판정했다.
- Codex 직접 채점에서 gpt-6.2-sol, 추론 수준 medium, pure_llm 6-앵커를 사용했다.
- 공용 grade_pure_llm으로 판정을 검증하고 scripts/evaluate.py score로 집계했다. 인계 작성 시 각 packet.json과 judge.json에서 계산한 집계를 저장된 score.json과 다시 대조했다.
- 실행 식별자는 codex-direct-medium-2026-12-06이고, 결합한 채점 프롬프트의 SHA-256은 d5949799d1d7843b1757fd241e823ec8bbffd3ecb20f3187e2bbc9223fd757a0이다.

## Baseline 대비 결과

| 모델 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 개선 | 악화 | 완전 충족 증감 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](baseline_dev90/score.json) | 44 | 28 | 18 | 0 | — | — | — |
| [A 1에폭](model_a_ep1_dev90/score.json) | 39 | 30 | 21 | 0 | 9 | 13 | -5 |
| [A 2에폭](model_a_ep2_dev90/score.json) | 39 | 30 | 21 | 0 | 8 | 14 | -5 |
| [A 3에폭](model_a_ep3_dev90/score.json) | 39 | 31 | 20 | 0 | 10 | 14 | -5 |
| [B 2단계 1에폭](model_b_s2ep1_dev90/score.json) | 37 | 29 | 24 | 0 | 6 | 16 | -7 |
| [B 2단계 2에폭](model_b_s2ep2_dev90/score.json) | 41 | 24 | 25 | 0 | 9 | 16 | -3 |
| [C 2에폭](model_c_ep2_dev90/score.json) | 40 | 31 | 19 | 0 | 5 | 9 | -4 |
| [D 2에폭](model_d_minedit_ep2_dev90/score.json) | 40 | 29 | 21 | 0 | 1 | 6 | -4 |
| [E 1에폭 (`5e-5`)](model_e_minedit550_ep1_dev90/score.json) | 46 | 22 | 22 | 0 | 13 | 14 | +2 |
| [E 1에폭 (`4e-5`)](model_e_lr4e5_ep1_dev90/score.json) | 45 | 24 | 21 | 0 | 10 | 11 | +1 |
| [E 2에폭 (`5e-5`)](model_e_minedit550_ep2_dev90/score.json) | 42 | 24 | 24 | 0 | 8 | 14 | -2 |
| [F 1에폭 (`3e-5`)](model_f_replay_ep1_dev90/score.json) | 42 | 28 | 20 | 0 | 7 | 10 | -2 |

개선·악화는 동일 문항 ID에서 등급이 상승·하락한 건수다. 완전 충족 증감은 Baseline 대비 완전 충족 건수 차이다.

## E 1에폭의 문항별 비교

| 비교 기준 | 개선 | 악화 | 동일 | 완전 충족 증감 | 미흡 증감 |
|---|---:|---:|---:|---:|---:|
| Baseline 대비 | 13 | 14 | 63 | +2 | +4 |
| E 2에폭 대비 | 9 | 3 | 78 | +4 | -2 |

E 1에폭의 완전 충족은 46/90(51.1%)이다. Baseline과 비교하면 완전 충족은 2건 늘었고 미흡도 4건 늘었다. E 2에폭과 비교하면 완전 충족은 4건 늘었고 미흡은 2건 줄었다. 각 모델은 Dev 90에서 한 번 채점했다.

`E 1에폭 판정` (`model_e_minedit550_ep1_dev90/judge.json`) · [E 1에폭 점수](model_e_minedit550_ep1_dev90/score.json)

## F 1에폭의 문항별 비교

| 비교 기준 | 개선 | 악화 | 동일 | 비교 보류 | 완전 충족 증감 | 미흡 증감 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 대비 | 7 | 10 | 73 | 0 | -2 | +2 |
| E 1에폭 대비 | 11 | 11 | 68 | 0 | -4 | -2 |

F 1에폭의 완전 충족은 42/90(46.7%)이다. Baseline 대비 완전 충족에 새로 도달한 문항은 6건이고, Baseline의 완전 충족에서 하락한 문항은 8건이다. E 1에폭과 비교하면 각각 6건과 10건이다.

`F 1에폭 판정` (`model_f_replay_ep1_dev90/judge.json`) · [F 1에폭 점수](model_f_replay_ep1_dev90/score.json)

## 파일 및 후속 검토

- 저장소 루트 C:\Users\chany\OneDrive\바탕 화면\KANT PROJECT 4\findart-qa
- 저장소 기준 결과 경로 data/experiments/chanyeongg3-design/sft_3way_20261204/codex_eval_packets
- 각 모델 폴더의 packet.json에는 문항·정답 기준·지문·모델 답변, judge.json에는 문항별 판정과 사유, score.json에는 평가 CLI의 집계 입력이 되는 최종 문항별 등급이 있다.
- 기존 `codex_eval_packets/README.md`에 채점 규격과 집계 명령이 있다.
- 후속 분석이 필요하면 baseline_dev90/score.json과 후보 score.json을 question_id로 맞춘 뒤, 등급이 달라진 문항의 judge.json 사유와 packet.json의 지문·응답을 대조한다.
- 비교에 포함할 결과는 이 폴더의 Dev 90 한정이다. 다른 Judge 실행과 이전 채점은 비교 범위에서 제외한다. 봉인된 sft-test-200은 실행하지 않는다.

## 완료된 후속 실험 — E 데이터, 학습률 4e-5 (`model_e_lr4e5_ep1_dev90`)

- **결과 (`gpt-6.2-sol medium`, pure_llm 6-앵커)**: 완전 충족 **45/90 (50.0%)** · 부분 충족 24 · 미흡 21 · 보류 0 (`Baseline` 대비 개선 10 · 악화 11 · 완전 충족 `+1`, 평균 204.2 tok).
- **학습률(`5e-5 → 4e-5`) 효과**: Baseline `완전 충족`(44건) 기준 전체 회귀는 `10건 → 8건`(-2), `normal` 버킷 회귀는 `6건 → 5건`(-1, `normal` 최종 14→15/30)으로 소폭 감소했으나, 신규 `완전 충족`도 `12건 → 9건`(-3)으로 줄어 총점은 `46 → 45/90`이 됨.
- **원인 분석**: `E` 데이터(`minimal_edit_error` 403건 평균 406.1자 vs `self_distill` 131.5자)의 긴 답변 스타일 때문에 `normal` 문항에서 `지문 밖 주장` 회귀가 발생함(`4e-5` 회귀 8건 중 4건).

## 다음 실험 준비 — Model G (`train_minedit_g_698.jsonl`)

- **구성**: `E`의 `minimal_edit_error` **403건** 전량 유지 + 검증된 `self_distill_correct` **295건** (`v2 103 + 500_add 192`) 결합 = **총 698건** (누수 `0%` 검증 완료).
- **스크립트**: [build_model_g_dataset.py](../../build_model_g_dataset.py) · [run_model_g.py](../../run_model_g.py)
- **Colab L4 실행**: Drive `dataset/`에 `train_minedit_g_698.jsonl`, `scripts/`에 `run_model_g.py`를 올린 뒤 아래 명령 실행:
```python
!python "/content/drive/MyDrive/PROJECT 4/07-SFT-3Way-20261204/scripts/run_model_g.py"
```
