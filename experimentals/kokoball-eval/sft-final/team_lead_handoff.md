# 팀장·튜터 전달용 SFT 최종 어댑터 인계서 (`kokoball-eval`)

> 아래 **전달용 메시지** 블록을 팀장/튜터에게 그대로 복사해 전달하세요. (현재 Hugging Face 리포지토리는 **`Public` 전환 완료** 상태입니다.)

---

## 1. 팀장·튜터 전달용 메시지 (복사용)

```text
[FinDart QA SFT 최종 어댑터 전달 — kokoball-eval]

1. 최종 선정 모델: Exp 2 (kokoball_sft_exp2_v1)
- Hugging Face Repo ID: Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball
- Base Model: unsloth/Qwen3-14B-unsloth-bnb-4bit
- Base Revision: 46105e245750aad3be7fd1d81c21cb03a0e438ed
- Adapter SHA256: 14a3cc87feb11b6b4db7152840952526a1e6a424e9092107d1e7c84e64abeb3c
- 새 Colab 복원 스모크 테스트: 2/2 통과

2. 개인 SFT Dev 100 검증 성적 (P0 + greedy, antigravity-self-judge)
- hybrid Judge: 55/100 (55.0%) — Base(40/100) 대비 +15.0%p (+18승 -3패), Exp 1 Ep2(53/100) 대비 +2.0%p
- pure_llm Judge (6-anchor): 55/100 (55.0%) — Base(40/100) 대비 +15.0%p (+18승 -3패)
- 학습 요약: sft_train_v2.jsonl (267건), 2 epoch (68 steps), NVIDIA L4 53.3분, training_loss=0.36644

3. 개인 SFT Test 200 1회 평가 결과 (pure_llm 6-anchor, antigravity-self-judge)
- 점수: 112/200 (56.0%) [완전 112 / 부분 25 / 미흡 63 / 보류 0]
- 길이별: <=2k 68.7% (46/67) · 2k-4k 50.0% (30/60) · >4k 49.3% (36/73)
- 데모 실용성 지표: 평균 11.05초 (P95 27.46초), finish_reason=length 잘림 4/200건 (2.0%)

4. 필수 추론 계약 (v1 기준선 동일)
- Prompt: P0 (system/user 템플릿 v1.json 동일)
- Decoding: do_sample=False (greedy), enable_thinking=False, max_new_tokens=1024, max_seq_length=8192
```

---

## 2. 팀장 측 복원 코드 (10줄)

```python
import torch
from unsloth import FastLanguageModel
from peft import PeftModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-14B-unsloth-bnb-4bit",
    revision="46105e245750aad3be7fd1d81c21cb03a0e438ed",
    max_seq_length=8192,
    dtype=torch.bfloat16,
    load_in_4bit=True,
)
model = PeftModel.from_pretrained(model, "Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball")
FastLanguageModel.for_inference(model)
```

---

## 3. `SFT Test 200` 실행 분기 안내

- **팀장 총괄 재채점/검증 경로**:
  - 위 `HF Repo ID` (`Public`)와 `Base Revision (46105e245750aad3be7fd1d81c21cb03a0e438ed)`, 추론 계약(`P0 + greedy + enable_thinking=False`)으로 팀장 환경에서 동일하게 복원·일괄 재채점할 수 있습니다.
- **개인 실행 완료 기록**:
  - [`colab_eval_sft_test200_l4.ipynb`](colab_eval_sft_test200_l4.ipynb)로 개인 1회 평가를 완료(`112/200 = 56.0%`, `pure_llm` 6-anchor / `antigravity-self-judge` 기준)했으며, Drive 또는 `HF_REPO_ID` 양쪽 로드 방식을 모두 지원합니다.
