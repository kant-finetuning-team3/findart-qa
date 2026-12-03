# 공통 Test 평가 결과

팀원이 Train/Dev에서 최종 후보를 정하면 같은 200문항에서 한 번 평가하고 아래 표에 한 줄을 추가합니다. 프롬프트나 생성 설정을 바꾼 Oracle 후보는 지정 공시 지문을 제공한 `init`과 비교합니다. RAG 후보는 검색을 거친 RAG 기준선과 비교합니다. [공통 Test 200문항 ID](../configs/evaluation/v1/sets/test-200.json) · [평가 규약](../docs/evaluation.md)

| 평가일 | 실행 | 모델에 제공한 입력 | 평가 범위 | 완전 충족 | 부분 충족 | 미흡 | 판정 보류 | 완전 충족률 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-03 | `init` · 고정 판정 v1 | 지정 지문 (Oracle) | **팀 공통 200문항** | 128 | 26 | 43 | 3 | **64.0%** |
| 2026-12-03 | 10o0o Dev 채택 설정 · 재채점 v1 | 지정 지문 (Oracle) | **팀 공통 200문항** | 126 | 25 | 46 | 3 | **63.0%** |
| 2026-12-03 | `init` | 지정 지문 (Oracle) | 수업 Test 후보 전체 1,299문항 | 774 | 147 | 224 | 154 | 59.6% |

완전 충족률은 완전 충족 건수를 보류까지 포함한 전체 문항 수로 나눈 값입니다. `init`은 1,299문항 모두 답변 생성과 자동 채점을 마쳤습니다. 원문과 채점 기준의 불일치 등으로 결론을 유보한 문항은 판정 보류에 포함합니다. 공통 200개의 최초 자동 집계는 완전 116·부분 20·미흡 36·보류 28건(58.0%)이었습니다. 이후 같은 답변을 공시와 대조해 위의 200문항 판정을 고정했습니다. 전수 1,299문항 행은 최초 자동 집계입니다.

## 10o0o의 Dev 튜닝과 고정 init 비교

Dev에서 고른 `dev_98d1f54f6e00d886`의 temperature 0.3·top-p 0.95를 지정 지문 Test에 한 번 적용한 실행은 `final_test_c4e5a69c856c807c`입니다. 두 답변이 같은 60문항은 고정 init 판정을 승계하고 달라진 140문항은 Codex가 공시와 대조했습니다. 튜닝으로 14문항이 개선되고 16문항이 하락했으며 167문항은 동급, 3문항은 양쪽 보류입니다. 기준선 유지 의견과 개선·회귀 사례는 [개인 실험 보고서](../experimentals/u_10o0o/baseline_inference/report.md)와 [Dev 선정 기록](../experimentals/u_10o0o/dev_tuning/report.md)에 있습니다.

## init 실행 조건

- 실행 ID는 `baseline_a_test_31f9a5a623414d40`입니다. L4에서 715개, A100에서 584개를 생성했습니다. 두 구간 모두 배치 크기는 1입니다.
- 모델은 `unsloth/Qwen3-14B-unsloth-bnb-4bit`의 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed`입니다. 가중치는 NF4, 연산 자료형은 bfloat16입니다.
- 시스템 프롬프트는 “제공된 공시 지문에 근거해 답하고, 수치와 단위를 정확히 표시하세요.”입니다. Thinking은 껐고, 전체 토큰 예산은 8,192, 최대 출력은 1,024입니다. 샘플링을 켜고 `temperature=0.7`, `top_p=0.8`, `top_k=20`, 문항별 시드 `42 + question_id`를 사용했습니다.
- 채점표는 `findart-answer-key-v1`, 채점 코드 버전은 `scoring_version=2`입니다. Judge는 `gpt-6.2-sol`의 `xhigh` 설정으로 실행했고, 점수 파일에 방식 `codex_direct`와 실행 식별자 `xhigh-subagents-2026-12-03`을 기록했습니다.

## 상세 결과로 후보와 비교하기

기본 모델이 실제로 한 답변과 문항별 채점 결과는 팀 저장소에서 바로 받을 수 있습니다. 답변과 판정을 함께 볼 때는 두 파일의 `question_id`를 맞춥니다. [eval-init-v1 Release](https://github.com/kant-finetuning-team3/findart-qa/releases/tag/eval-init-v1)

| 내려받을 파일 | 내용 |
| --- | --- |
| [전체 1,299문항 답변](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/predictions.jsonl) | 질문과 모델이 생성한 답변 원문. 한 줄에 한 문항이 들어 있습니다. |
| [전체 1,299문항 채점 결과](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/score.all.json) | 문항별 최종 등급, 필수 사실별 판정, 채점 사유와 보류 여부 |
| [공통 200문항 최초 자동 채점 결과](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/score.common-200.json) | 고정 판정 이전의 자동 채점 이력 |
| [생성 설정](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/run_settings.json) | 모델 리비전, 프롬프트, 샘플링 설정, 출력 한도와 실행 ID |

같은 공통 Test 답변을 비교할 때는 고정 v1 점수 파일의 `questions[].grade`를 사용합니다. `auto`에는 기존 블라인드 판정이 남아 있습니다. [고정 init 200문항 점수](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/init-adjudicated-200-v1.score.json) · [튜닝 200문항 점수](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/tuned-adjudicated-200-v1.score.json) · [문항별 비교 결과](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/init-vs-tuned-adjudicated-v1.json)

두 점수를 내려받은 폴더에서 저장소 루트로 옮긴 뒤 다음 명령으로 결과를 재현합니다. [실험 근거 ZIP](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/personal-baseline-evidence-20261203-v1.zip)에는 양쪽의 판정 근거, 답변, 공시 인용, 설정과 SHA-256 목록도 들어 있습니다.

```bash
python3 scripts/evaluate.py compare --base init-adjudicated-200-v1.score.json --candidate tuned-adjudicated-200-v1.score.json --scope sft --out comparison.json
```

<details>
<summary>최초 자동 채점 Release 파일의 SHA-256</summary>

```text
490ac32f8d6b2d513f9f19c21b12f66abede6d7e48a00a3ad07828fb0908ae13  run_settings.json
3e48e3d773b85732cbd88787d3fa0e77eb0be62fd7705c52c1ba700ade8f7daf  predictions.jsonl
e3e6b267d3da55d5891e90bb51917f62125398da60578963230edfcea1084ad7  score.all.json
67207e9f65dd9acb666b66d569f502bf0eff0a8438dfea3c2308aba186570e1d  score.common-200.json
```

</details>

<details>
<summary>고정 v1 점수와 실험 근거 파일의 SHA-256</summary>

```text
c93505ef41e29d974681a4677aab53642cc491707d5a9f3e487020b4b6224dc2  init-adjudicated-200-v1.score.json
ce5ac6b0e2296079e2aefa7b6f45555dc581ae0ac99d44cdab06aeef53667e5b  tuned-adjudicated-200-v1.score.json
0dcc41558c9d521e3fb16daf17c649a9946d7423060377851cdba8aecae7cfaa  init-adjudication-v1.decisions.json
e936434279f370ed9e62bd5a40005231ce87bbad7f9f8ebde478a091d3d59a2b  tuned-adjudication-v1.decisions.json
3e1fdeb9e5dfc256d807d3daa4fb6e3a6cfecf2726a5364babd7bdca66a33fee  init-vs-tuned-adjudicated-v1.json
fa44ab78f06a99c45b163e31028e2976541075bbf2baa77b9467ffe8c667404e  personal-baseline-evidence-20261203-v1.zip
```

</details>
