> **이 폴더에서의 적용 방식 (2026-12-04)**
> - 이 문서는 2차 기준이다. 1차 기준(팀 PR #14~#17: `configs/sft-baseline/v1.json`, `docs/sft-experiment-guide.md`, `docs/team-rules.md`)과 부딪히면 1차 기준을 따른다.
> - 1차 기준으로 바뀐 점: 데이터 분리는 `src.corpus`(Test·보정 공시 묶음 제외) 후 train 7 : dev 3, 비교는 개인 Dev(`valid 300` 대신), 최종 평가는 **SFT 공통 Test 200** 1회(`Test 2,000` 대신), 선호쌍 3쌍 필수, 기록은 `report.md` 표준 양식.
> - 실행 순서: 오류 유형별 단독 실험(`notebooks/omission`, `calc_direction`, `target_period`, `unit_conversion`)을 먼저 하고, 그 결과로 아래 Step 1~4의 합친 실험(Exp-0 · Exp-A · Exp-B · Final)을 진행한다.
> - 아래 고정값은 `configs/base.yaml`에 그대로 들어 있다.
> - 노트북 `[1]` 셀 수정(2026-12-04, 설정값 변경 없음): ① 코드는 GitHub 토큰 대신 zip 업로드로 받음. PC에서 `python experimentals/Riddlerio/sft/make_colab_zip.py`로 `findart-qa-colab.zip`(.git·data 제외, 커밋 기록 `COMMIT.txt` 포함)을 만들어 `[1]`에서 올리고, 런타임 재시작 뒤에는 풀린 폴더를 그대로 씀. 결과는 PC로 받아 PC에서 커밋·푸시, ② 두 번째 `pip install`에 `torch==2.14.1`을 다시 적고 `-e .`를 같은 줄로 합쳐 torch 버전이 바뀌지 않게 함, 설치 후 `pip list`로 버전 출력. 확인: 단위 테스트 27개 통과, `[2]`(분리·후보 선정)를 설정 4개 모두 로컬에서 실행해 오류·누수 0, SFT Test 200(#16)은 전부 Test 후보 안에 있어 학습에서 제외됨.

# SFT(QLoRA) 오류 기반 파인튜닝 실행 계획 및 근거

프롬프트와 기본 하이퍼파라미터를 동결한 상태에서, **SFT로 확실히 개선되고 시너지가 나는 오류 조합을 수치로 검증해 전체 `valid` 성능과 안정성(정상 문항 유지율)을 극대화**하는 실행 가이드입니다. 각 단계마다 **왜 이 방식을 선택하는지(원리 및 실무 근거)**를 함께 정리했습니다.

## 1. 기본 설정 동결 (Baseline Freeze)

실험 간 인과관계를 명확히 파악하기 위해 아래 항목은 1차 실험 내내 고정합니다.

| 항목 | 고정 설정 | 비고 |
| :--- | :--- | :--- |
| 학습·평가 입력 형식 | `build_messages()` 동일 템플릿, `thinking` OFF | 학습과 평가 입력 100% 일치 |
| LoRA 구성 | Unsloth QLoRA (`r=16`, `alpha=16`, `dropout=0`) | Attention 4개 + MLP 3개 Linear 레이어 병렬 부착 |
| 트레이너 | TRL `SFTTrainer` + `train_on_responses_only` | `assistant` 정답 토큰에만 Loss 계산 |
| 하이퍼파라미터 | `lr 1e-4 ~ 2e-4`, `2 epoch` (최대 3), `batch 1 + grad_accum 8` | 소규모 데이터 과적합 방지 |
| 검증·최종 평가 | `valid 300`으로 후보 비교 → 최종 후보 1개만 `Test 2,000` 평가 | `Test` 데이터 누수 방지 |

### 실험 공통 원칙 및 근거
- **항상 동일 베이스 모델에서 시작**: 이전 어댑터 위에 덧씌워 학습하면 학습 순서 의존성과 누적 망각이 섞여, 어떤 데이터 조합이 실제로 좋았는지 공정하게 비교할 수 없습니다.
- **정상 문항(리플레이) 고정 비율 포함**: 오류 데이터만 학습하면 모델의 출력 분포가 특정 오류 패턴에 과도하게 쏠려 기존에 잘 맞히던 정상 문항이 망가지는 **치명적 망각(Catastrophic Forgetting)**이 발생합니다. [OpenAI 파인튜닝 모범 사례](https://developers.openai.com/api/docs/guides/fine-tuning-best-practices)에서도 실제 추론 분포에 맞는 데이터 균형 유지를 강조하며, [Collaboratively Adding New Knowledge to an LLM (arXiv:2410.14753)](https://arxiv.org/html/2410.14753v2)에서도 기존 정상 데이터를 일정 비율 섞는 리플레이(Replay) 전략이 망각 방지에 핵심임을 보였습니다.
- **오류별·정상별 분리 집계**: 전체 평균 점수만 보면 "오류 ①은 +5개 올랐는데 정상 문항이 -4개 망가진" 상황을 놓치기 쉽습니다. `valid 300`에서 **오류 유형별 개선 수 / 회귀 수 / 정상 문항 유지율**을 반드시 따로 기록합니다.

## 2. 오류 유형 분류 및 시너지 축 설계

현재 식별된 4개 주요 오류와 발생 건수입니다.

| 번호 | 오류 유형 | 발생 건수 | 시너지 축 | 핵심 개선 역량 |
| :--- | :--- | ---: | :--- | :--- |
| ① | 요구·행 누락 | 28 | **축 A (조회·매칭)** | 문서·표에서 요구 조건과 행을 빠짐없이 추출 |
| ③ | 대상·계정·기간 혼동 | 13 | **축 A (조회·매칭)** | 정확한 회사·계정과목·연도/분기 매칭 |
| ② | 계산·방향 오류 | 20 | **축 B (수치·표기)** | 수치 연산 및 증감 방향(`+`/`-`) 정확도 |
| ④ | 단위·환산 오류 | 8 | **축 B (수치·표기)** | 표 헤더 단위 인식 및 환산·표기 일관성 |

### 왜 '연관 없는 오류 묶기' 대신 '연관 있는 오류 묶기'인가?
- **소수 오류 신호 보호 (Positive Transfer)**: ③(13건)과 ④(8건)는 단독으로 LoRA를 돌리기엔 샘플이 너무 적어 과적합·분산이 큽니다. 그렇다고 성격이 전혀 다른 다수 오류(예: ① 누락 28건 + ④ 단위 8건)를 묶으면, 수적 열세인 ④의 그래디언트 신호가 ①에 묻혀 개선되지 않을 위험이 큽니다. 반면 **표 헤더 단위를 읽어야 계산·방향도 맞는 ②+④**, **정확한 대상·기간을 집어야 행 누락도 줄어드는 ①+③**처럼 하위 능력이 겹치는 오류끼리 묶으면 소수 오류도 다수 오류의 표현 학습에 업혀 함께 개선됩니다.
- **치우침 방지의 역할 분리**: 모델이 한쪽 스타일로 치우치는 문제는 연관 없는 오류를 섞는 방식이 아니라, **모든 실험에 동일한 정상 문항 리플레이를 앵커로 고정**하는 방식으로 해결합니다.

## 3. 단계별 실행 순서와 각 단계의 근거

### Step 1. 전체 통합 SFT 베이스라인 (빠른 기준점)
- **구성**: `① + ② + ③ + ④ + 정상 문항` 전체를 한 JSONL로 섞어 1회 학습합니다.
- **근거**: 오류가 4개이고 전체 데이터가 수백 건 규모일 때는 처음부터 모든 조합을 쪼개서 실험하는 것이 오버엔지니어링이 될 수 있습니다. 통합 모델이 한 번에 고르게 오른다면 바로 종료할 수 있고, **특정 오류가 안 잡히거나 회귀할 때만** Step 2로 내려가 원인을 분해하는 편이 시간·GPU 효율이 가장 높습니다.

### Step 2. 시너지 축별 분리 실험 (원인 진단)
- **구성**:
  - **Exp-A (축 A)**: `① 요구·행 누락 + ③ 대상·계정·기간 혼동 + 정상`
  - **Exp-B (축 B)**: `② 계산·방향 + ④ 단위·환산 + 정상`
  - *(필요 시)* 건수가 충분한 **① 단독 + 정상**, **② 단독 + 정상**을 대조군으로 추가합니다.
- **근거**: 통합 학습에서 점수가 정체되었을 때, 어떤 오류 데이터가 성능을 끌어올리는 '약'이고 어떤 데이터가 라벨 노이즈·형식 충돌로 점수를 깎는 '독'인지 분리해 내기 위한 진단 단계입니다. 효과가 없거나 정상 문항을 크게 해치는 오류는 과감히 제외 후보로 분류합니다.

### Step 3. 어댑터 병합으로 빠른 시너지·간섭 스크리닝 (선택)
Step 2에서 학습해 둔 어댑터(`LoRA_A`, `LoRA_B`)를 재학습 없이 가중치 단계에서 합쳐 충돌 여부만 빠르게 확인합니다.

```python
model.load_adapter("path/to/lora_axis_A", adapter_name="axis_A")
model.load_adapter("path/to/lora_axis_B", adapter_name="axis_B")

model.add_weighted_adapter(
    adapters=["axis_A", "axis_B"],
    weights=[0.6, 0.4],
    adapter_name="merged_AB",
    combination_type="dare_ties",  # "ties", "svd", "cat" 비교 가능
    density=0.5,
)
model.set_adapter("merged_AB")
```

- **근거 및 한계**: [Hugging Face PEFT 모델 병합 가이드](https://huggingface.co/docs/peft/developer_guides/model_merging)의 `TIES / DARE-TIES`는 두 어댑터의 가중치 변화량($\Delta W = B \cdot A$)에서 불필요한 노이즈를 쳐내고 부호(`+`/`-`) 충돌을 정리한 뒤 SVD로 재압축합니다. [Mix Data or Merge Models? (arXiv:2410.10801)](https://arxiv.org/html/2410.10801v1)에서도 다중 목표 간 균형 탐색에 효과적임을 보였습니다. 다만 **가중치 희석, 반대 방향 업데이트 상쇄, SVD 압축 손실** 때문에 단위·문장 끝맺음 같은 세세한 디테일이 무뎌질 수 있으므로, 데이터가 작은 현재 환경에서는 **최종 모델용이 아니라 간섭 여부 스크리닝용**으로만 활용합니다.

### Step 4. 최종 통합 재학습 (Joint SFT)
- **구성**: Step 2~3에서 효과가 검증된 오류 조합과 정상 문항을 하나의 JSONL에 모아 **베이스 모델에서 최종 1회 재학습**합니다.
- **근거**: 어댑터 병합에서 발생하는 디테일 손실 없이, 검증된 데이터만으로 7개 Linear 레이어의 A·B 가중치를 처음부터 일관되게 최적화할 수 있습니다. Step 1(전체 통합), Step 3(병합), Step 4(선별 통합)의 `valid 300` 결과를 수치로 비교해 최종 1개 모델만 `Test 2,000`에 올립니다.

### Step 5. 잔여 소수 오류 별도 처리 (SFT 밖에서 해결)
- **구성**: SFT에 넣었을 때 전체 점수를 깎거나 끝까지 남는 소수 오류는 억지로 SFT에 끼워 넣지 않고 별도 수단으로 분리합니다.
  - **규칙·후처리**: 단위 표기 통일, 단순 사칙연산 검산 등은 코드 기반 후처리로 보완합니다.
  - **2단계 DPO (오류 대조 학습)**: 최종 SFT 모델이 `train`에서 실제로 틀린 답을 `rejected`, 수정된 모범답안을 `chosen`으로 묶어 짧은 DPO를 1회 추가합니다.
- **근거**: SFT는 모범답안 토큰의 확률만 높일 뿐 **자주 발생하는 특정 오답 패턴에 명시적인 페널티를 주지 못하는 구조적 한계**가 있습니다. [Hugging Face 비챗봇 DPO 적용 사례](https://huggingface.co/blog/Dharma-AI/direct-preference-optimization-beyond-chatbots)에서도 SFT만으로 줄지 않던 구조적 오류를 2단계 DPO로 평균 59.4% 추가 감소시켰으며, [OpenAI SFT vs DPO 가이드](https://developers.openai.com/cookbook/examples/fine_tuning_direct_preference_optimization_guide)에서도 1단계 SFT 이후 잔여 행동 교정에 DPO를 권장합니다.

## 4. 학습 데이터셋(JSONL) 구성 규칙 및 원리

- **해설 없이 최종 모범답안만 넣는 이유 (Loss 메커니즘)**: SFT는 토큰별 Cross-Entropy Loss를 계산합니다. 기존 모델이 이미 잘 맞히는 구간에서는 예측 확률이 높아 Loss가 0에 가깝고 가중치가 거의 변하지 않습니다. 반면 **기존 모델이 행을 누락하거나 단위를 틀렸던 바로 그 토큰 지점에서만 Loss와 그래디언트가 크게 튀면서** A·B 어댑터가 그 오류 습관만 핀포인트로 교정합니다. 따라서 모범답안에 "여기서 누락하지 마라" 같은 설명을 넣으면 오히려 추론 출력 형식이 망가지므로, **평가 때 원하는 깔끔한 최종 정답 형식 그대로**만 넣어야 합니다.
- **중복 오류 문항 처리**: 한 문항에 ①과 ③이 동시에 발생했다면 두 오류가 모두 교정된 최종 정답 1건을 넣습니다.
- **총 샘플 수 통제**: 실험 간 공정 비교를 위해 총 학습 데이터 크기를 일정하게 맞추고(예: 300건 내외), 정상 문항 비율을 고정합니다.
- **라벨 품질 검수**: 채점표 초안 기반 정답에 노이즈나 형식 불일치가 섞여 있으면 모델이 일관된 패턴을 학습하지 못하므로([OpenAI 파인튜닝 모범 사례](https://developers.openai.com/api/docs/guides/fine-tuning-best-practices)), 학습 전 일부 샘플을 직접 검수합니다.

## 5. 실험 기록표 (`valid 300` 기준)

| 실험 ID | 데이터 구성 (오류 + 정상) | 전체 점수 | ① 누락 (개선/회귀) | ② 계산 (개선/회귀) | ③ 혼동 (개선/회귀) | ④ 단위 (개선/회귀) | 정상 유지율 | 비고 / 채택 여부 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Base | 학습 없음 (프롬프트 동결) | - | - | - | - | - | - | 기준점 |
| Exp-0 | ①+②+③+④ + 정상 (전체 통합) | - | - | - | - | - | - | Step 1 |
| Exp-A | ①+③ + 정상 (축 A) | - | - | - | - | - | - | Step 2 |
| Exp-B | ②+④ + 정상 (축 B) | - | - | - | - | - | - | Step 2 |
| Merge-AB | LoRA_A + LoRA_B (`dare_ties`) | - | - | - | - | - | - | Step 3 스크리닝 |
| Final | 선별 조합 + 정상 (최종 Joint SFT) | - | - | - | - | - | - | Step 4 최종 후보 |

## 6. 참고 자료

- [OpenAI Fine-tuning Best Practices](https://developers.openai.com/api/docs/guides/fine-tuning-best-practices) — 타겟 오류 샘플 추가, 데이터 균형·일관성 유지 원칙
- [Collaboratively Adding New Knowledge to an LLM (arXiv:2410.14753)](https://arxiv.org/html/2410.14753v2) — 기존 데이터 리플레이(Replay) 및 Joint SFT를 통한 망각 방지
- [Hugging Face PEFT Model Merging Guide](https://huggingface.co/docs/peft/developer_guides/model_merging) — `add_weighted_adapter()` 기반 TIES / DARE-TIES 어댑터 병합
- [Mix Data or Merge Models? (arXiv:2410.10801)](https://arxiv.org/html/2410.10801v1) — 데이터 믹싱과 모델 병합(SLERP, TIES, DARE-TIES) 성능 비교
- [Direct Preference Optimization Beyond Chatbots (Hugging Face)](https://huggingface.co/blog/Dharma-AI/direct-preference-optimization-beyond-chatbots) — SFT 이후 잔여 구조적 오류를 2단계 DPO로 추가 감소시킨 사례
- [Fine-tuning Techniques: Choosing Between SFT and DPO (OpenAI)](https://developers.openai.com/cookbook/examples/fine_tuning_direct_preference_optimization_guide) — SFT와 DPO의 역할 구분 및 단계적 적용 기준
