# 공통 Test 평가 결과

프롬프트·생성 설정 및 RAG 후보는 Train/Dev에서 확정한 뒤 기존 200문항에서 한 번 평가하고 아래 표에 기록합니다. SFT 후보는 [SFT 전용 Test 200](#sft-공통-test-200-선정-검수)을 사용합니다. 프롬프트나 생성 설정을 바꾼 Oracle 후보는 지정 공시 지문을 제공한 `init`과 비교합니다. RAG 후보는 검색을 거친 RAG 기준선과 비교합니다. [공통 Test 200문항 ID](../configs/evaluation/v1/sets/test-200.json) · [평가 규약](../docs/evaluation.md)

| 평가일 | 실행 | 모델에 제공한 입력 | 평가 범위 | 완전 충족 | 부분 충족 | 미흡 | 판정 보류 | 완전 충족률 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-03 | `init` | 지정 지문 (Oracle) | **팀 공통 200문항** | 116 | 20 | 36 | 28 | **58.0%** |
| 2026-12-03 | `init` | 지정 지문 (Oracle) | 수업 Test 후보 전체 1,299문항 | 774 | 147 | 224 | 154 | 59.6% |
| 2026-12-03 | `baseline-test200` (Riddlerio) | BM25 검색 상위 10개 (RAG) | 팀 공통 200문항 | 83 | 31 | 68 | 18 | 41.5% |
| 2026-12-03 | `qwen3-14b-best-test200` (Riddlerio) | BM25 검색 상위 10개 (RAG) | 팀 공통 200문항 | 85 | 9 | 79 | 27 | 42.5% |

완전 충족률은 완전 충족 건수를 보류까지 포함한 전체 문항 수로 나눈 값입니다. `init`은 1,299문항 모두 답변 생성과 자동 채점을 마쳤습니다. 원문과 채점 기준의 불일치 등으로 결론을 유보한 문항은 판정 보류에 포함합니다. 공통 200개 등급은 전수 판정에서 같은 `question_id`로 추출했습니다.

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
| [공통 200문항 채점 결과](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/score.common-200.json) | 팀 최종 후보와 비교할 200개 ID의 판정 |
| [생성 설정](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/run_settings.json) | 모델 리비전, 프롬프트, 샘플링 설정, 출력 한도와 실행 ID |

Oracle 프롬프트·생성 설정 실험은 같은 200개 ID와 같은 채점 설정으로 후보를 채점합니다. Release의 `score.common-200.json`과 후보 점수를 아래 경로에 두면 개선·회귀·보류 문항을 확인할 수 있습니다. 다른 Judge나 채점표를 쓸 경우에는 저장한 양쪽 답변을 같은 설정으로 다시 채점합니다. [채점 방법](../docs/judge.md)

```bash
python3 scripts/evaluate.py compare \
  --base data/evaluation/score.common-200.json \
  --candidate data/evaluation/candidate.score.json \
  --scope pipeline --out data/evaluation/comparison.json
```

<details>
<summary>다운로드 파일의 SHA-256</summary>

```text
490ac32f8d6b2d513f9f19c21b12f66abede6d7e48a00a3ad07828fb0908ae13  run_settings.json
3e48e3d773b85732cbd88787d3fa0e77eb0be62fd7705c52c1ba700ade8f7daf  predictions.jsonl
e3e6b267d3da55d5891e90bb51917f62125398da60578963230edfcea1084ad7  score.all.json
67207e9f65dd9acb666b66d569f502bf0eff0a8438dfea3c2308aba186570e1d  score.common-200.json
```

</details>

## Riddlerio RAG 실행 조건

- 두 실행 모두 LangChain BM25Retriever(kiwi 형태소)로 상위 10개 청크를 검색하고, 입력 1,792 토큰 안에서 검색 순위대로 넣었습니다. greedy, 최대 출력 256, Thinking 끔. 4bit(NF4), L4, 배치 8.
- `baseline-test200`: `Qwen/Qwen3-14B-Base`, 청크 350 토큰, 튜터 SYSTEM 프롬프트 그대로.
- `qwen3-14b-best-test200`: `unsloth/Qwen3-14B-unsloth-bnb-4bit` 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed`, 청크 700 토큰, 프롬프트 v2(모든 항목·단위·기간, 다른 회사 값 금지, 예시 1개)와 끝에 `
답:`.
- Judge는 `claude-opus-5-5`(실행 식별자 `subagents-2026-12-03`), 채점표 `findart-answer-key-v1`, `scoring_version=2`입니다. `init`과 Judge가 다르므로 `init`과 직접 비교하지 말고 두 RAG 실행끼리 비교합니다. 같은 기준선을 Codex로 채점하면 38.0%였고 두 Judge의 등급 일치는 86.6%(149/172)입니다.
- 두 실행 문항별 비교(`compare --scope pipeline`): 둘 다 완전 충족 66, 기준선만 15, 후보만 18, 둘 다 아님 66, 보류 35. 부호 검정 p=0.73으로 차이는 유의하지 않습니다. 출력 잘림은 25.5%에서 5.0%로 줄었습니다.
- 상세 근거: [실험 보고서](../experimentals/Riddlerio/rag-baseline-14b/report.md) · [eval-riddlerio-rag-test200-v1 Release](https://github.com/kant-finetuning-team3/findart-qa/releases/tag/eval-riddlerio-rag-test200-v1)

| 내려받을 파일 | 내용 |
| --- | --- |
| [기준선 답변](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-riddlerio-rag-test200-v1/baseline-test200.predictions.jsonl) · [후보 답변](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-riddlerio-rag-test200-v1/qwen3-14b-best-test200.predictions.jsonl) | 질문, 답변, 실제로 넣은 검색 지문, 생성 토큰과 종료 사유 |
| [기준선 채점](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-riddlerio-rag-test200-v1/baseline-test200.score.common-200.json) · [후보 채점](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-riddlerio-rag-test200-v1/qwen3-14b-best-test200.score.common-200.json) | 문항별 등급, 필수 사실별 판정, 근거 포함 여부 |
| [기준선 설정](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-riddlerio-rag-test200-v1/baseline-test200.run_settings.json) · [후보 설정](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-riddlerio-rag-test200-v1/qwen3-14b-best-test200.run_settings.json) | 모델 리비전, 프롬프트, 검색·생성 설정 |

<details>
<summary>Riddlerio 다운로드 파일의 SHA-256</summary>

```text
f46e30132abf37da1d6ff3c0bf4784d545872858e787f36e62b69616943db359  baseline-test200.predictions.jsonl
4ca17630efedfcb559cbe28aa6d6fcf72a3a6dba1857e6d73c691abf948c5f13  baseline-test200.score.common-200.json
75255d009372417c18d6e7921937c3300a42fe03c2159c07ed33fca184fb7323  baseline-test200.run_settings.json
82dfdc0696063ea0d6cb9e3f3b79da52b82263d32b176724df402018ff0b733d  qwen3-14b-best-test200.predictions.jsonl
2ca0f0de5cfb2e9fbccc284bee874402f31a0d61aac6ebf05aa06c461243adbd  qwen3-14b-best-test200.score.common-200.json
f9f2c28d9168fee5f139b07680b2f26f1469f6f716689123a6b6c20bbcbab042  qwen3-14b-best-test200.run_settings.json
```

</details>

## SFT 공통 Test 200 선정 검수

고정 P0에 지정된 공시 지문을 제공해 후보 378개의 답변을 저장하고, 공통 채점표와 원문을 대조했습니다. 기존 선정안 300개 중 P0가 틀린 130개를 모두 포함하고, 정답 170개에서 70개를 추출했습니다. 개인 SFT 후보의 답변은 선정에 사용하지 않았습니다. [최종 200개 ID](../configs/evaluation/v1/sets/sft-test-200.json) · [선정 실험·유형별 분포](../experimentals/u_10o0o/sft_test_selection/report.md)

| P0 선정 검수 등급 | 문항 수 |
| --- | ---: |
| 완전 충족 | 70 |
| 부분 충족 | 73 |
| 미흡 | 57 |
| 합계 | 200 |

완전 충족 35.0%(70/200)는 오류 사례를 골라 구성한 이 표본에서의 선정용 검수 결과입니다. SFT의 최종 점수는 저장된 P0 답변과 후보 답변을 같은 Judge로 채점해 비교합니다. [실행 가이드](../docs/sft-experiment-guide.md)

팀 Release에서 [평가용 질문·지문 ID](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-sft-test-200-p0-v1/questions.jsonl), [P0 답변 200개](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-sft-test-200-p0-v1/predictions.jsonl), [문항별 선정 판정과 사유](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-sft-test-200-p0-v1/p0-review.jsonl), [생성 설정](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-sft-test-200-p0-v1/run-settings.json), [전체 선정 실험·로그](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-sft-test-200-p0-v1/selection-audit.zip)를 받을 수 있습니다. 각 파일은 `question_id`로 연결하고, 내려받은 파일은 [SHA-256 목록](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-sft-test-200-p0-v1/SHA256SUMS)으로 확인합니다.

## 팀 합의 SFT Post-Think (`v14_a1_postthink_dual`) `sft-test-200` 평가 결과

팀 합의 후보인 **`v14_a1_postthink_dual`**([`configs/sft-postthink/v14.json`](../configs/sft-postthink/v14.json) · [`src/postthink.py`](../src/postthink.py))의 공식 `sft-test-200` (`N=200`, Oracle 지정 지문) 듀얼 트랙 평가 결과입니다. 동일 어댑터(`r=16, α=32, batch_size=1`, 비압축 메타정제 Oracle 419건 + 다중 후보 기업 판별 110건 = 무누수 529건 Post-Think QLoRA)로 **`b512g` (2-Stage Post-Think)**와 **`p0lock` (Strict `P0` Lock `thinking=False`)** 두 모드를 전수 200문항 추론하고, 공식 `scripts/evaluate.py` + 4-샤드 격리 모델-블라인드 `pure_llm` 6-Anchor 프로토콜로 채점했습니다 (`pending=0`).

| 평가일 | 실행 (`v14_a1_postthink_dual`) | 추론 모드 | 완전 충족 (`N=200`) | 부분 / 미흡 | `Err130` (교정) | `Pass70` (유지) | `Clean-196` | vs `P0 (73)` |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | :---: |
| 2026-12-08 | `v14_oracle_b512g` | **2-Stage Post-Think** (`b512g`, `greedy`) | **118 (59.0%)** | 42 / 40 | **51/130 (39.2%)** | **67/70 (95.7%)** | **118/196 (60.20%)** | **`+45 (+22.5%p, p<0.0001)`** |
| 2026-12-08 | `v14_oracle_p0lock` | **Strict `P0` Lock** (`thinking=False`, `greedy`) | **105 (52.5%)** | 37 / 58 | **43/130 (33.1%)** | 62/70 (88.6%) | **105/196 (53.57%)** | **`+32 (+16.0%p, p<0.0001)`** |

- **동일 가중치 Thinking 절제 (`compare --scope pipeline`)**: `p0lock (105)` → `b512g (118)` 순증 **`+13 (+6.5%p, both=91, +27/-14, p=0.0596)`**이며 `계산·방향 오류`가 `38 → 23건(-15건)`으로 대폭 감소했습니다 (`empty=0`, `think_leak=0`).
- **해석 유의점**: `v14_a1` 두 트랙은 기존 `6-way`(`P0 73`, `v13_a4 95`, `v12_a3 Adj 97`, `kokoball_exp2 102`)·`4-way`(`Riddlerio minedit_think 114`)와 동일한 `pure_llm` 6-Anchor 루브릭을 사용했으나 별도 블라인드 배치로 채점되었습니다. `P0`·`v12_a3`·`v13_a4` 대비 향상은 큰 폭으로 유의하지만 근소 격차 비교 시 교차 배치 분산을 함께 고려합니다.
- **Hugging Face Hub 비공개 어댑터**: [`aicampusLLM/team03`](https://huggingface.co/aicampusLLM/team03) (`main`, 커밋 SHA [`622d4cd86939d3f242722c28030d84564f2be809`](https://huggingface.co/aicampusLLM/team03/commit/622d4cd86939d3f242722c28030d84564f2be809), `adapter_model.safetensors` SHA-256 `387b5d31ae0b4609ad0b0213eebdbb347bee812488353b811a98464b62d1b246`)
- **상세 분석 및 재현 코드**: [`experimentals/u_10o0o/sft/pipeline/report.md`](../experimentals/u_10o0o/sft/pipeline/report.md) · [`configs/sft-postthink/v14.json`](../configs/sft-postthink/v14.json) · [`src/postthink.py`](../src/postthink.py)
