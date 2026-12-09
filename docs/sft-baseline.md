# SFT 공식 베이스라인 (`P0 + greedy`, `v1`)

팀 합의에 따라 **`unsloth/Qwen3-14B-unsloth-bnb-4bit` (`46105e24`) + `P0` 프롬프트 + `greedy` (`do_sample=False`)** 조합을 SFT 공식 기준선으로 고정한다. 기존 무작위 Test 200문항 Oracle 기준 자체 1차 채점 완전 충족률은 **69.5% (`139/200`)**다.

- 기준 설정 JSON(단일 진실 공급원): [`configs/sft-baseline/v1.json`](../configs/sft-baseline/v1.json)
- 팀 합의 Post-Think 추론 설정 & 공용 모듈: [`configs/sft-postthink/v14.json`](../configs/sft-postthink/v14.json) · [`src/postthink.py`](../src/postthink.py)
- 팀 확정 기준 및 실험 가이드: [`docs/sft-experiment-guide.md`](sft-experiment-guide.md)
- Test 200 실행 메타 및 상세 분석: [`experimentals/kokoball-eval/test200-oracle-baseline/`](../experimentals/kokoball-eval/test200-oracle-baseline/report.md)

---

## 1. 기준선 고정 원칙

1. **통제 변수 고정**: 파인튜닝 전후 성능을 비교할 때 베이스 모델·프롬프트·디코딩 설정이 달라지면 학습 효과를 분리할 수 없으므로, 아래 기준을 비교용 고정 기준으로 사용한다.
2. **어댑터 단위 교체**: `LoRA` 실험 시 베이스 모델, `P0` 프롬프트, `greedy` 디코딩은 유지하고 학습 데이터와 어댑터만 교체해 전후 차이를 비교한다.
3. **간결 지시문(`P0`)**: 14B 모델의 공시 QA에서는 긴 제약 프롬프트보다 핵심 조건·원문 표현·간결성을 지정한 4줄 지시문(`P0`)이 가장 안정적이었다.

```text
[공통 Test 200문항 Oracle 완전 충족률 — 기준선 비교]
init  (기본 + temp=0.7) | █████████████████████████░░░░░░░░░░░░░░░  128/200 (64.0%, gpt-6.2-sol + 사후 정정)
tuned (기본 + temp=0.3) | █████████████████████████░░░░░░░░░░░░░░░  126/200 (63.0%, gpt-6.2-sol + 사후 정정)
P0 + greedy (temp=0.0)  | ████████████████████████████░░░░░░░░░░░░  139/200 (69.5%, 자체 1차 antigravity-self-judge)
```

> [!NOTE]
> `69.5%`는 공통 채점표(`configs/evaluation/v1/answer-key.json`)와 `scripts/evaluate.py` 기준 자체 1차 채점 수치다. `init`/`tuned`와 동일한 Judge(`gpt-6.2-sol`) 비교 결과는 공식 재채점 후 [`reports/test-results.md`](../reports/test-results.md)에 기록한다.

---

## 2. 고정 베이스라인 스펙 (`configs/sft-baseline/v1.json`)

| 구분 | 고정 값 | 비고 |
| --- | --- | --- |
| **베이스 모델** | `unsloth/Qwen3-14B-unsloth-bnb-4bit` | 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| **양자화 · 연산** | `4-bit` `NF4` (`bfloat16`, `batch_size=1`) | NormalFloat 4-bit 양자화 |
| **추론 모드** | `thinking=false`, `greedy` (`do_sample=false`, `temperature=0`) | `seed_base=42`, `repetition_penalty=1.0` |
| **토큰 예산** | 입력 포함 `sequence_budget=8192`, `max_new_tokens=1024` | Test 200 평균 출력 `102.0`토큰 · 잘림 `0`건 |
| **`P0` 시스템 프롬프트** | `v1.json` 내 `prompt.system_prompt` | 조건·방법 누락 방지 + 본문 표현 유지 + 간결 출력 |
| **실행 환경** | `NVIDIA L4` (`torch 2.14.1+cu130`, `unsloth 2026.11.13`) | `transformers 5.17.0`, `bitsandbytes 0.50.2` |
| **데이터 지문(`SHA-256`)** | `qa`: `c5d05c7e...76105` / `docs`: `e31b2d46...35ba9` | `scripts/prepare_findart.py` 산출물 기준 |

공용 모듈 [`src/baseline.py`](../src/baseline.py)에서 기준선 로딩과 메시지 구성을 직접 호출할 수 있다.

```python
from src.baseline import build_oracle_messages, load_baseline

cfg = load_baseline()  # configs/sft-baseline/v1.json
messages = build_oracle_messages(qa_row, docs, baseline=cfg)
```

---

## 3. SFT가 겨냥할 4대 약점 표적 (Test 200 오답 해부)

기준선 `P0 + greedy`의 오답 `52`건(부분 `22` + 미흡 `30`, 중복 집계 포함) 중 **지문 밖 환각은 `3`건(1.5%)**뿐이며 오류는 아래 4개 영역에 집중된다. 공식 채점기 태그와의 대응은 [오류 태그 표준 매핑](architecture.md#3-오류-태그-표준-매핑)을 따른다.

```text
[SFT 집중 공략 표적 TOP 4 (오답 52건 내 빈도, 중복 포함)]
1위 요구 · 행 누락    | ████████████████████████████  28건 (항목 23 + 행 5)  -> 나열·누락 방지 학습
2위 계산 · 방향 오류  | ████████████████████          20건                    -> 증감 방향·산술 학습
3위 대상 · 계정 · 기간| █████████████                 13건 (계정 10 + 기간 3) -> 표 행·열 대조 학습
4위 단위 · 환산 오류  | ████████                       8건                    -> % / %p / 원 단위 고정
```

## 4. 결과 기록 및 비교

개인 실험 결과는 `experimentals/<github-id>/sft/` 아래 [표준 리포트 양식](team-rules.md#개인-실험-reportmd-표준-템플릿)에 따라 정리하고(미개선·악화 사례 포함), SFT 공통 Test 200 최종 비교 수치는 [팀 결과표](../reports/test-results.md)에 등재한다.
