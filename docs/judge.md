# FinDart 공통 채점 기준과 사후 검토

답변 등급 기준, 수치·단위·근거 판정 규칙, `answer-key.json` 구조와 사후 사람 검토(`human-sheet`) 규약을 정의한다. CLI 실행 명령은 [채점 CLI 안내](train-dev-grading.md)를, 데이터 분할과 평가 세트 규칙은 [데이터와 평가 규약](evaluation.md)을 따른다.

## 평가 전 사전 고정

1. 프롬프트·RAG는 [프롬프트·RAG Test 200](../configs/evaluation/v1/sets/test-200.json), SFT는 [SFT Test 200](../configs/evaluation/v1/sets/sft-test-200.json)에서 최종 비교한다. 개인 Dev에서 후보를 확정한 뒤 답변을 생성한다. (`init`은 [전수 채점 결과](../reports/test-results.md)에서 추출한 동일 ID 판정을 사용한다.)
2. [공통 채점표](../configs/evaluation/v1/answer-key.json)에서 해당 ID의 필수 사실, 출처 행, 허용 단위와 반올림을 사용한다. 원본의 `reference_answers`는 참고용 모델 답안이다.
3. Judge 모델·실제 배포 리비전·모드(`hybrid` 또는 `pure_llm`)·프롬프트([`judge.md`](../configs/evaluation/v1/judge.md) / [`pure_judge.md`](../configs/evaluation/v1/pure_judge.md))·정책([`policy.json`](../configs/evaluation/v1/policy.json))을 고정한다. [보정용 57문항](../configs/evaluation/v1/sets/calibration.json)은 Judge 일치율 확인에 쓰며, 사람은 자동 보류·근거 판정 불일치·오류 제보 문항만 사후 검토한다.
4. SFT 단독 효과 비교(`--scope sft`)는 같은 프롬프트·실제 입력·생성 설정에서 어댑터만 바꾼다. 검색·프롬프트까지 변경한 후보는 `--scope pipeline`으로 전체 파이프라인 성능을 비교한다.

## 판정 기준

| 항목 | 판정 기준 |
| --- | --- |
| 답변 등급 | 필수 사실을 모두 충족하고 실제 입력이 뒷받침하면 **완전 충족**. 일부 누락·미표기 또는 부수 오류는 **부분 충족**. 핵심 수치·단위·부호·대상이 틀리거나 근거 없는 핵심 단정, 필수 사실 전부 누락은 **미흡**. 미해결 판정은 보류한다. |
| 출력 한도 | 서버의 `finish_reason=length`는 한도 종료로, 종료 사유 없이 `at_limit` 또는 생성 토큰 수가 한도에 도달한 기록은 추정으로 남긴다. 종료 사유가 `stop`이면 이를 존중한다. 실제로 제출된 답의 내용으로 등급을 계산한다. 이미 정답을 완성했으면 한도 종료여도 완전 충족이다. |
| 실제 근거 | `coverage`는 질문을 해결할 실제 입력 근거가 충분(`sufficient`)·일부(`partial`)·없음(`absent`)·보류인지, `grounding`은 제출한 주장이 그 입력에 근거했는지(`grounded` / `unsupported_minor` / `unsupported_core`)를 뜻한다. 지정 지문 ID가 검색 후보/최종 입력에 있었는지도 따로 기록한다. 다른 지문이 같은 공시 대상·기간의 사실을 입증해도 인정한다. 검색 후보에 있던 표가 최종 문맥에서 사라졌다면 문맥 조립부터 점검한다. |
| 수치 · 단위 | **질문이나 답의 공통 머리글로 단위가 정해지거나 해당 수치 사실의 키에서 생략을 허용하면 단위를 생략할 수 있다.** 그 밖의 단위 누락은 부분 충족, 핵심 단위·배수·부호 오류는 미흡이다. 지정 원문 자체에 단위가 없으면 문항 키에 불확실성과 허용 답을 먼저 명시한다. 같은 금액의 유효한 환산은 인정한다. 원문 공시 수치는 기본 오차 `0`, 계산값은 문항 키에 명시된 자릿수의 반올림 또는 절대오차를 적용한다. |
| 실행과 점검 | 빈 답변·오류·누락도 전체 분모에 포함한다. 답이 있는 항목 중 Judge 오류나 모호한 판정은 보류로 보고한다. 실제 근거가 충분한데 틀린 답은 생성 개선 후보, 근거가 부족한 답은 검색·조립 개선 후보로 검토한다. 한도 도달과 지문 밖 주장은 동시에 기록할 수 있다. |

### 판정 참고 사례

- **반례 인정 범위 (11474번)**: 재직 8개월인 임원이 모두 본부장인지 묻는 질문에서 입력 표에 `전종민 · 담당 · 8개월` 행이 있으면 반례 하나로 충분하다(지정·검색 지문 ID `370070`·`371071`, 동일 공시·시점). 단, '회사 전체에서 8개월 임원은 유일하다' 같은 추가 단정에는 별도 근거가 필요하다.
- **단위 생략 기록 (12662번)**: 금액 단위가 원문 표에만 있고 질문과 답 양쪽에서 빠졌다면 수치가 맞아도 단위 생략을 기록한다. ([팀 실험 자료](https://2026kant.slack.com/archives/C0CL15PF23G/p1796174479981599))

## 공통 채점표(`answer-key.json`) 규칙

기준 오류가 확인되면 공통 채점표의 해당 `question_id`를 수정한다. `facts`는 필수 사실, `evidence_lines`는 공시 원문의 1부터 시작하는 근거 행, `notes`는 허용 표현과 예외다. `kind: "limit"`는 원자료의 한계 고지를 뜻한다.

```json
{"id": "f1", "expect": "주당 현금배당 합계 1,000원", "number": {"value": "1000", "unit": "원", "tolerance": "0"}}
```

- 반올림 허용: 예를 들어 `76.725%`에서 소수 둘째 자리 반올림을 허용하면 `"round_places": [2]`로 `76.73%`를 인정한다.
- 단위 생략 허용: 414번(BDI 지수)처럼 지표만으로 단위가 확정되는 경우 `number.allow_unit_omission: true`를 사용한다. 단위 생략에만 적용하며 잘못된 단위·배수·수치는 감점한다.

## 순수 LLM Judge (`pure_llm`) 모드와 Calibration

기존 규칙·수치 검산 결합 모드(`hybrid`) 외에, 팀 합의에 따라 보정된 **순수 LLM Judge(`pure_llm`)**를 공용 계층(`src/evaluation/`)에서 함께 지원한다.

- **고정 프롬프트 및 앵커**: [`pure_judge.md`](../configs/evaluation/v1/pure_judge.md)와 등급별 균형 6-앵커([`calibration-anchors.json`](../configs/evaluation/v1/calibration-anchors.json), `완전 충족 2 · 부분 충족 2 · 미흡 2`, `calibration.json` 57문항 풀 내 `13714` 포함)를 결합해 정규식 수치 덮어쓰기 없이 의미·동치 환산·근거 한계·단위 규칙을 일괄 판정한다.
- **메타데이터·타사 오검색 판정 규칙 (`pure_judge.md`)**:
  - 입력의 `source_scope`(지정 출처 `company`, `doc_type`, `source_doc_id`)와 `context_sources`(실제 전달된 각 지문의 `source_references`)를 대조한다.
  - `contexts` 헤더(`문서 제목: ...`) 또는 `context_sources`에 명시된 회사명·공시유형을 답변에 언급해도 지문 밖 주장으로 감점하지 않는다.
  - `source_scope`와 `context_sources`가 다른 회사·기간을 가리키는 타사 오검색에서는 `coverage="absent"`로 판정하며, 타사 수치를 대상 회사 수치처럼 단정하면 `wrong` / `대상·계정 혼동`(`미흡`), 근거 부재를 정직하게 고지하면 `grounding="grounded"`로 판정한다.
  - 메타데이터성 `kind="limit"` 항목을 실제 전달된 `contexts` 헤더나 지문으로 정확히 답한 경우 `pass`로 인정한다(단, H2 제목·청크 순번 등 실제 입력에 없는 정보 단정은 `wrong` / `unsupported_core`).
- **모드 분리 비교**: `score`와 `compare`는 `judge.judge_mode`를 기록해 `hybrid` 결과와 `pure_llm` 결과의 혼합 비교를 차단한다.
- **보정 게이트 기준** ([`calibration-policy.json`](../configs/evaluation/v1/calibration-policy.json)): Hold-out 보정 패널 대비 `Exact Accuracy >= 0.85`, `Cohen's κ >= 0.75`, `Weighted κ >= 0.80`, `Critical False Pass == 0`, `Review Rate <= 0.15`. (직전 검증 실측: 독립 12/02 기준 `95.8%`, `κ=0.920`, `Weighted κ=0.867`, `False Pass=0`.)

## 결과 해석과 사후 사람 검토

`score` 결과의 `questions`에는 자동 판정(`auto`), 선택적 사람 판정(`human`), 최종 집계용 `grade`가 함께 기록된다. 사람 판정이 있으면 그 등급과 근거가 집계를 덮어쓴다. `key_checked`는 선택한 키에 사람 서명(`reviewed_by`)이 모두 있는지 알려 주는 참고 정보다.

| 결과 필드 | 읽는 방법 |
| --- | --- |
| `automatic_complete` | 선택한 모든 문항에서 응답과 유효한 자동 판정을 받으면 참이다(내용상 보류 반환 포함). 생성 누락·실패나 Judge 호출·형식 오류는 거짓이다. |
| `review_needed` | 사후 확인 대상(`count`, `question_ids`). 응답이 있는데 등급을 정하지 못한 문항, 비교에서 같은 입력의 근거 충분성 판정이 갈린 문항이 포함된다. 생성 실패는 `execution_failures`에 별도 집계한다. |
| `final_ready` | Test RAG 비교에서 제출된 답의 보류와 근거 충분성 불일치가 해소되면 참이다(사람 검토 0건 허용). 생성 실패는 분모 포함 실패로 확정된다. |
| `rag_breakdown` | RAG 3단 분리 지표. `retrieval`(검색·문맥 회수율), `reader_given_sufficient`(`coverage="sufficient"` 조건부 독해 정확도), `reader_given_in_contexts`(지정 지문 포함 조건부 독해 정확도), `abstention_given_insufficient`(`coverage="absent"\|"partial"` 조건부 무환각 기권율 `grounded` vs 타사·지문 밖 환각 `unsupported_core`)를 분리 집계한다. |
| `clean_subset` | 공식 전체 분모 점수는 유지하면서, 원천 HF 헤더 절단으로 본문만으로 해결 불가능한 문항(`is_stripped_header_artifact()`)을 제외한 `excluded_count`, `excluded_question_ids`와 유효 문항 등급 집계를 함께 제공한다. |

`compare` 출력은 `automatic`(자동 등급), `adjudicated`(사후 정정 반영 등급), `human_panel`(양쪽 모두 사람이 검토한 문항)을 구분하며, `pairs`에서 기준선/후보 단독 완전 충족·보류 ID를, `agreement`에서 사람·자동 판정 일치율과 혼동표를 확인한다.

- **사후 시트(`human-sheet`) 작성 규칙**: `reviewed_by`, `reason`, `grade`(`완전 충족` | `부분 충족` | `미흡`), `coverage`(`sufficient` | `partial` | `absent`), `grounding`(`grounded` | `unsupported_minor` | `unsupported_core`), 실제 입력 근거 `evidence`(`[{"index": 0, "quote": "원문 문구"}]`)를 채운다.
- 정정 시 원래 자동 판정·검토자·근거·사유가 결과에 함께 남는다. 구체적인 CLI 실행은 [채점 CLI 안내](train-dev-grading.md#5-두-모델-비교와-사후-정정)를 따른다.
