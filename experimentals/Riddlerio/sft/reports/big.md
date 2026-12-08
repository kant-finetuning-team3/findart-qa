# ①②③④ 데이터 확대 (`*_big`, Riddlerio)

- **실행 ID / 날짜**: `riddlerio_sft_{omission,calc_direction,target_period,unit_conversion}_big` · `2026-12-06`
- **비교 기준선**: [`configs/sft-baseline/v1.json`](../../../../configs/sft-baseline/v1.json) (`P0 + greedy`, `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e2`)
- **설정 · 코드**: [`configs/*_big.yaml`](../configs/) (공통 [`base.yaml`](../configs/base.yaml), 데이터 [`big.yaml`](../configs/big.yaml)) · [`notebooks/big_all.ipynb`](../notebooks/big_all.ipynb) (오류별 [`omission.ipynb`](../notebooks/omission.ipynb) 등 4개와 같은 셀)
- **실행 산출물**: 어댑터·`run_manifest.json`·Dev 답 Drive `SFT_exp/0N_<오류>/<오류>_big/`, 채점 묶음과 결과 `SFT_exp_judge/<오류>_big/` (PC, git 제외)
- **목적**: ① v3에서 데이터를 늘리자 누락이 줄었으므로([`omission_v3.md`](omission_v3.md)), 새 문항 P0(train 600·dev 200)를 더해 ①②③④ 모두 데이터를 늘렸을 때 목표 오류가 줄어드는지 본다. 학습 설정은 고정(단일 변인: 데이터).

## 1. 핵심 결과 요약

공통 Dev 418 (기존 218 + 새 200), Gemini-4-Neon medium, pure_llm, P0와 SFT 같은 Judge. 기준선 P0: 완전 289 · 부분 77 · 미흡 52 · 평균 108토큰

| 후보 | 학습 (대상+정상) | 완전 충족 | 부분 | 미흡 | 보류 | 목표 오류 문항 | 개선 / 악화 (부호 검정 p) | 평균 토큰 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ① `omission_big` | 250 (150+100) | **301 (+12)** | 52 | 62 | 3 | 68 → **41** | 42 / 30 (0.20) | 183 |
| ② `calc_direction_big` | 122 (73+49) | 286 (−3) | 58 | 71 | 3 | 27 → **38** | 32 / 35 (0.81) | 151 |
| ③ `target_period_big` | 122 (73+49) | 289 (0) | 54 | 73 | 2 | 30 → 28 | 36 / 36 (1.00) | 160 |
| ④ `unit_conversion_big` | 65 (39+26) | **299 (+10)** | 57 | 60 | 2 | 16 → **8** | 39 / 29 (0.28) | 154 |

- **목표 오류가 준 것은 ①④뿐**: ① 누락 68 → 41(교정 25), ④ 단위 16 → 8(교정 9). ②는 학습한 계산·방향 오류가 오히려 27 → 38, ③은 30 → 28로 거의 그대로
- **완전 충족은 넷 다 유의하지 않다**: 가장 큰 ①도 +12, p=0.20
- **공통 부작용: 답이 길어지고 다른 오류가 는다** (P0 → ①/②/③/④)
  - 평균 토큰 108 → 183/151/160/154 (1.4~1.7배), 미흡 52 → 62/71/73/60
  - `지문 밖 주장` 5 → 22/14/24/20, `계산·방향 오류` 27 → 32/38/40/33 (②만이 아니라 넷 다 증가)
- **보류 2~3개**: 7340·7637은 넷 다 Gemini가 판정 보류(`review`), 그 외 13216(①)·9734(②). 완전 충족이 아닌 것으로 셌다

### 데이터 수 효과: ① v3(132) vs ① big(250), 공통 Dev 218

| | 완전 충족 | 미흡 | 누락 문항 | 평균 토큰 |
| --- | ---: | ---: | ---: | ---: |
| P0 | 155 | 27 | 27 | 99 |
| v3 (132 = 79+53) | **160** | 41 | **13** | 161 |
| big (250 = 150+100) | 157 | 33 | 20 | 174 |

- 데이터를 약 2배로 늘렸지만 누락은 13 → 20으로 늘었다(v3 대비 교정 2 · 회귀 19). **데이터 수 증가가 성능을 올린다는 근거는 없다**
- 단, big에 새로 더한 교정 정답은 Gemini가 아니라 GPT(Codex GPT-6)로 검증했다(30문항 표본 일치 29/30). 순수한 데이터 수 비교는 아니다

## 2. 공통 기록 3요소

1. **공략한 오류 유형**: ① `요구 항목 누락`·`대상 행 누락`, ② `계산·방향 오류`, ③ `대상·계정 혼동`·`사건·기간 혼동`, ④ `단위·환산 오류`
2. **데이터 구성과 누수 검증**
   - 후보 풀: 기존 P0 답 626 + 새 P0(train 600, [`notebooks/pool2_mine.ipynb`](../notebooks/pool2_mine.ipynb)) → 학습 후보 1,226, 공통 Dev 218 + 200 = 418
   - 학습 = 대상(교정 정답, 완전 충족 검증 통과) + 정상(완전 충족 P0 답), 60:40. 오류별 행 수는 위 표
   - Dev 418: `src.corpus` 분리(Test·보정 공시 묶음 제외)의 dev 쪽만. 학습 문항과 겹치지 않음(`pooled.py`), 네 후보 Dev ID와 P0 Dev ID 일치 확인
   - 학습: Colab NVIDIA L4, r16·α16, lr 2e-4, 2 epoch, batch 1 × accum 8 (base.yaml 고정)

     | | 스텝 | 시간 | train_loss |
     | --- | ---: | ---: | ---: |
     | ① | 64 | 2,533초 | 0.364 |
     | ② | 32 | 1,308초 | 0.346 |
     | ③ | 32 | 1,430초 | 0.381 |
     | ④ | 18 | 692초 | 0.373 |

   - Dev 생성: greedy, max_new_tokens 1024. 잘림(P0 3): ① 5(1291·4442·6808·9339·13652), ② 1(1291), ③ 2(1291·13156), ④ 1(12873)
   - `run_manifest.json`: 노트북이 어댑터만 Drive에 복사해 처음엔 빠졌고, Colab `out_dir`에서 꺼내 각 `adapter/`에 넣었다. 노트북도 이후 실행부터 함께 복사하도록 고쳤다
3. **실제 변화 사례**: 문항별 원문 대조는 아직 하지 않았다. 위 수치는 Gemini 판정 집계

## 3. 해석과 결정

- **②③은 데이터 확대로도 목표 오류가 줄지 않았다** → 이 방식(교정 정답 SFT)으로는 ②③을 더 밀지 않는다. 계획했던 ②+④, ①+③ 조합 실험은 효과 없는 ②③을 넣게 되므로 취소한다
- **①④는 목표 오류가 절반 가까이 줄었다** → 두 데이터를 합친 ①+④ 하나만 조합 실험으로 돌린다
- **데이터 수를 늘리는 것만으로는 ①이 나아지지 않았다**(v3 > big, 공통 218) → 데이터를 더 모으지 않는다
- **길이 부작용이 모든 실험에서 반복된다**: 교정 정답이 P0 답보다 길어 SFT가 길이를 함께 배운다. 늘어난 `지문 밖 주장`·`계산·방향 오류`가 이 길이에서 나온다고 본다(원문 대조 전 추정)
- **한계**: 모두 시드 1개 · greedy 1회. 완전 충족 차이는 넷 다 유의하지 않다

## 4. 재현 방법

- 데이터: `python -m experimentals.Riddlerio.sft.pooled prepare|finalize --config experimentals/Riddlerio/sft/configs/<오류>_big.yaml --judge-root SFT_exp_judge --out SFT_exp_judge/<오류>_big`
- 학습·생성: Colab L4에서 [`notebooks/big_all.ipynb`](../notebooks/big_all.ipynb) (또는 오류별 노트북) 전체 실행
- 채점: `judge_packets.py export SFT_exp_judge/<오류>_big` → Gemini → `collect --name sft.dev --model Gemini-4-Neon --revision medium`
- 비교: 기준선은 `SFT_exp_judge/<오류>_big/judge/p0.dev/score.json`(합친 P0, 공통 418로 비교)
