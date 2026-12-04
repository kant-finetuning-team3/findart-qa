# SFT 공식 베이스라인 (`P0 + greedy`, `v1`)

> **3초 요약**: 팀 회의 합의에 따라 **`unsloth/Qwen3-14B-unsloth-bnb-4bit` (`46105e24`) + `P0` 프롬프트 + `greedy`(`do_sample=False`)** 조합을 **`SFT`(Supervised Fine-Tuning, 지도 미세 조정) 공식 베이스라인(기준 모델)** 으로 고정합니다. 기존 무작위 Test 200문항 `Oracle`(정답 지문 직접 제공) 기준 자체 1차 채점 정답률은 **69.5% (`139/200`)**입니다.

- 기계 판독용 고정 설정(단일 진실 공급원): [`configs/sft-baseline/v1.json`](../configs/sft-baseline/v1.json)
- 팀 확정 기준 및 실험 가이드 (L4 스모크 실측 · 공통 기록 3요소 · SFT Test 200): [`docs/sft-experiment-guide.md`](sft-experiment-guide.md)
- Test 200 상세 해설 · 실행 메타 · Colab 노트북: [`experimentals/kokoball-eval/test200-oracle-baseline/`](../experimentals/kokoball-eval/test200-oracle-baseline/report.md)

---

## 1. 왜 기준선을 고정하나요? — "강철 자와 트레이싱 페이퍼"

1. **고무줄 자가 아닌 강철 자**: 파인튜닝(`Fine-Tuning`) 전후 점수를 비교할 때 베이스 모델·프롬프트·디코딩 세팅이 매번 달라지면, 점수가 **실력(학습) 때문인지 운(세팅 변경) 때문인지** 가릴 수 없습니다. 아래 세팅은 **실험 비교용 강철 자(고정 기준점)**입니다.
2. **같은 도화지 위 `LoRA` 트레이싱 페이퍼**: `LoRA`(Low-Rank Adaptation, 저랭크 적응) 실험자는 기본 도화지(베이스 모델 + `P0` + `greedy`)를 그대로 두고 **자신의 어댑터와 학습 전략만 교체**해 전후 차이를 공정하게 비교합니다.
3. **10장짜리 잔소리보다 4줄 핵심 레시피**: 공시 QA(`Question Answering`, 질의응답)에서 14B(`14 Billion`, 140억 매개변수) 모델에 프롬프트를 길게 늘리면 핵심 조건을 놓치는 역효과가 나타났습니다. 주사위(`sampling`)를 빼고(`greedy`) 핵심만 짚은 **`P0` 4줄 지시문**이 가장 안정적이었습니다.

```text
[공통 Test 200문항 Oracle 완전 충족률 — 기준선 비교]
init  (기본 + temp=0.7) | █████████████████████████░░░░░░░░░░░░░░░  128/200 (64.0%, gpt-6.2-sol + 사후 정정)
tuned (기본 + temp=0.3) | █████████████████████████░░░░░░░░░░░░░░░  126/200 (63.0%, gpt-6.2-sol + 사후 정정)
P0 + greedy (temp=0.0)  | ████████████████████████████░░░░░░░░░░░░  139/200 (69.5%, 자체 1차 antigravity-self-judge)
```

> [!NOTE]
> `69.5%`는 공식 채점표(`configs/evaluation/v1/answer-key.json`)와 `scripts/evaluate.py` 기준으로 수행한 자체 1차 채점 결과입니다. `init`/`tuned`와 완전히 동일한 Judge(`gpt-6.2-sol`) 비교 수치는 팀 공식 재채점 후 [`reports/test-results.md`](../reports/test-results.md)에 등재됩니다.

---

## 2. 고정 베이스라인 스펙 (`configs/sft-baseline/v1.json`)

| 구분 | 고정 값 | 비고 |
| --- | --- | --- |
| **베이스 모델** | `unsloth/Qwen3-14B-unsloth-bnb-4bit` | 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| **양자화 · 연산** | `4-bit` `NF4` (`bfloat16`, `batch_size=1`) | `NF4`: NormalFloat 4-bit 양자화 포맷 |
| **추론 모드** | `thinking=false`, `greedy` (`do_sample=false`, `temperature=0`) | `seed_base=42`, `repetition_penalty=1.0` |
| **토큰 예산** | 입력 포함 `sequence_budget=8192`, `max_new_tokens=1024` | Test 200 평균 출력 `102.0`토큰 · 잘림 `0`건 |
| **`P0` 시스템 프롬프트** | 아래 코드 블록 참고 | 조건·방법 누락 방지 + 본문 표현 유지 + 간결 출력 |
| **실행 환경** | `NVIDIA L4` (`torch 2.14.1+cu130`, `unsloth 2026.11.13`) | `transformers 5.17.0`, `bitsandbytes 0.50.2` |
| **데이터 지문(`SHA-256`)** | `qa`: `c5d05c7e...76105` / `docs`: `e31b2d46...35ba9` | `scripts/prepare_findart.py` 산출물 기준 |

### 복사해서 바로 쓰는 설정 로더 (`Python`)

```python
import json
from pathlib import Path

BASELINE = json.loads(Path("configs/sft-baseline/v1.json").read_text(encoding="utf-8"))
SYSTEM_PROMPT = BASELINE["prompt"]["system_prompt"]
USER_TEMPLATE = BASELINE["prompt"]["user_template"]
GEN = BASELINE["generation"]  # thinking=False, do_sample=False, temperature=0, max_new_tokens=1024

user_prompt = USER_TEMPLATE.format(company=company, doc_type=doc_type, context=context, question=question)
```

---

## 3. SFT 전략 & 데이터 분리 원칙: "냉동 금고에 봉인된 시험지"

```mermaid
flowchart TD
    RAW["FinDartBench 원천 (data/raw/data.jsonl)"] --> PREP["scripts/prepare_findart.py (문서 지문 기준 완전 분리)"]
    PREP --> TD["학습·검증 후보 풀 (data/prepared/qa_train_dev_candidates.jsonl)"]
    PREP --> TEST["최종 평가용 냉동 금고 (qa_test_candidates.jsonl · qa_test_200.jsonl)"]
    TD --> CURATE["오류 유형별 · 정상 균형 표본 선별 (약 300개 제안 · 오류 의심 직접 검수)"]
    CURATE --> SPLIT["학습 : 검증 분할 (7:3 또는 6:4)"]
    SPLIT --> SFT["SFT + LoRA 실험 (DPO 등 타 기법은 후순위 · 여유 시 RAG/DP 검토)"]
    SFT --> EVAL["최종 1회 봉인 평가 (평가 전 TEST 노출 엄금)"]
    TEST -.->|"학습 · 프롬프트 수정에 절대 사용 금지"| EVAL
```

- **우선순위 집중**: 당장은 `SFT`와 `LoRA` 전략 설계·비교에 집중하고, `DPO`(Direct Preference Optimization, 직접 선호 최적화) 등 다른 정렬 기법은 우선순위에서 미룹니다(여유가 생길 때 `RAG`·`DP` 추가 검토).
- **오류 + 정상 균형 선별**: 학습 데이터가 한쪽 유형으로 쏠리지 않게 **정상 사례와 반복 오류 유형**을 섞어 표본(회의 제안 약 `300`개 수준)을 만들고, 학습(`Train`)·검증(`Dev`)으로 `7:3` 또는 `6:4` 분할해 사용합니다.
- **단단한 시험지 봉인**: `qa_test_candidates.jsonl`과 `qa_test_200.jsonl`은 어떤 형태로도 학습·데이터 선별·반복 개선 루프에 넣지 않습니다.

---

## 4. SFT가 겨냥할 4대 약점 표적 (Test 200 오답 해부)

기준선 `P0 + greedy`의 오답 `52`건(부분 `22` + 미흡 `30`, 오류 유형 중복 집계 포함)을 뜯어보면, **지문 밖 환각은 단 `3`건(1.5%)**뿐이고 약점은 4곳에 몰려 있습니다.

```text
[SFT 집중 공략 표적 TOP 4 (오답 52건 내 빈도, 중복 포함)]
1위 요구 · 행 누락    | ████████████████████████████  28건 (항목 23 + 행 5)  -> 나열·누락 방지 학습
2위 계산 · 방향 오류  | ████████████████████          20건                    -> 증감 방향·산술 학습
3위 대상 · 계정 · 기간| █████████████                 13건 (계정 10 + 기간 3) -> 표 행·열 대조 학습
4위 단위 · 환산 오류  | ████████                       8건                    -> % / %p / 원 단위 고정
```

> [!TIP]
> **실패도 소중한 기록입니다**: 파인튜닝이 모든 약점을 단번에 고치지는 못합니다. 어떤 유형은 올랐고 어떤 유형은 그대로인지(개선되지 않은 항목 포함)를 숨기지 않고 실험 기록에 함께 남겨야 팀이 가장 강한 최종 후보를 고를 수 있습니다.

---

## 5. 팀원 SFT 실험 비교 보드 (개인 실험 PR 작성용)

각자 실험한 결과는 `experimentals/<본인-폴더>/`에 남기고, 공통 Test 비교표 갱신은 팀 규약([`docs/team-rules.md`](team-rules.md))에 따라 PR로 공유합니다.

| 실험명 / 담당 | 학습 데이터 / 방식 | 완전 충족률 | 기준선(`69.5%`) 대비 | 개선된 약점 / 한계 |
| --- | --- | ---: | ---: | --- |
| **`SFT Baseline v1` (`kokoball`)** | 무학습 (`P0 + greedy`) | **69.5%** (자체 1차) | `0.0%p` (기준점) | 환각 `1.5%` 억제 / 누락(`28`)·계산(`20`) 잔존 |
| *(팀원 SFT 실험 추가 슬롯)* | 예: `LoRA r=16`, 균형 300건 `7:3` | `-` | `-` | `-` |
