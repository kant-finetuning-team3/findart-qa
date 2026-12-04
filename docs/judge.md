# FinDart 공통 채점기

개인 실험에서 저장한 모델 답변을 채점하려면 [공통 채점표로 모델 답변 채점하기](train-dev-grading.md)의 데이터 준비와 실행 예시를 따른다.

개인별로 Train/Dev에서 프롬프트·검색·생성 설정·SFT를 실험한다. 팀 최종 비교에 제출할 후보와 기준선을 먼저 정한 뒤, 분리된 같은 Test에서 각 후보의 답을 한 번 생성해 저장한다. 같은 출력으로 채점 오류를 정정할 수 있다. Test 결과를 보고 다시 튜닝한 후보에는 새 평가 자료가 필요하다.

## 먼저 정할 것

1. 프롬프트와 RAG는 [기존 공통 Test 200](../configs/evaluation/v1/sets/test-200.json), SFT는 [SFT Test 200](../configs/evaluation/v1/sets/sft-test-200.json)에서 최종 비교한다. 개인 Dev에서 후보를 확정한 뒤 답변을 생성한다. `init`은 [전수 채점에서 추출한 같은 ID의 판정](../reports/test-results.md)을 사용한다.
2. [공통 채점표](../configs/evaluation/v1/answer-key.json)에서 해당 ID의 필수 사실, 출처 행, 허용 단위와 반올림을 사용한다. 원본의 여러 `reference_answers`는 모델이 작성한 참고 답이다.
3. Judge 모델·실제 배포 리비전·프롬프트·정책을 고정한다. [보정용 57문항](../configs/evaluation/v1/sets/calibration.json)은 공통 채점표의 ID를 가리킨다. 사람은 자동 보류·근거 판정 불일치·오류 제보가 생긴 문항을 사후에 검토한다.
4. SFT의 효과를 주장할 비교는 같은 프롬프트·실제 입력·생성 설정에서 어댑터만 바꾼다. 팀원별로 검색·프롬프트까지 최적화한 후보는 전체 파이프라인 성능으로 비교한다. 개인 Dev 점수는 해당 실험 안에서 해석한다.

## 무엇을 채점하는가

| 기록 | 판정 기준 |
| --- | --- |
| 답변 등급 | 필수 사실을 모두 충족하고 실제 입력이 뒷받침하면 **완전 충족**. 일부 누락·미표기 또는 부수 오류는 **부분 충족**. 핵심 수치·단위·부호·대상이 틀리거나 근거 없는 핵심 단정, 필수 사실 전부 누락은 **미흡**. 미해결 판정은 보류한다. |
| 출력 한도 | 서버의 `finish_reason=length`는 한도 종료로, 종료 사유 없이 `at_limit` 또는 생성 토큰 수가 한도에 도달한 기록은 추정으로 남긴다. 종료 사유가 `stop`이면 이를 존중한다. 실제로 제출된 답의 내용으로 등급을 계산한다. 이미 정답을 완성했으면 한도 종료여도 완전 충족이다. |
| 실제 근거 | `coverage`는 질문을 해결할 실제 입력 근거가 충분·일부·없음·보류인지, `grounding`은 제출한 주장이 그 입력에 근거했는지를 뜻한다. 지정 지문 ID가 검색 후보/최종 입력에 있었는지도 따로 기록한다. 다른 지문이 같은 공시 대상·기간의 사실을 입증해도 인정한다. 검색 후보에 있던 표가 최종 문맥에서 사라졌다면 문맥 조립부터 점검한다. |
| 수치 | **질문이나 답의 공통 머리글로 단위가 정해지거나 해당 수치 사실의 키에서 생략을 허용하면 단위를 생략할 수 있다.** 그 밖의 단위 누락은 부분 충족, 핵심 단위·배수·부호 오류는 미흡이다. 지정 원문 자체에 단위가 없으면 문항 키에 불확실성과 허용 답을 먼저 명시한다. 같은 금액의 유효한 환산은 인정한다. 원문 공시 수치는 기본 오차 0, 계산값은 문항 키에 명시된 자릿수의 반올림 또는 절대오차를 적용한다. |
| 실행과 점검 | 빈 답변·오류·누락도 전체 분모에 포함한다. 답이 있는 항목 중 Judge 오류나 모호한 판정은 보류로 보고한다. 실제 근거가 충분한데 틀린 답은 생성 개선 후보, 근거가 부족한 답은 검색·조립 개선 후보로 검토한다. 한도 도달과 지문 밖 주장은 동시에 기록할 수 있다. |

실제 사례로 11474번은 재직 8개월인 임원이 모두 본부장인지 묻는다. 경민님의 입력 표에는 ‘전종민 · 담당 · 8개월’ 행이 있다. 이 행은 입력 지문에 근거한 반례다. 지정 지문과 검색 지문의 원본 ID는 각각 370070과 371071이며, 둘 다 SK텔레콤 투자설명서로 표시되고 기준일은 확인되지 않는다. 원래 질문의 공시·시점과 일치하면 반례 하나로 충분하다. ‘회사 전체에서 8개월인 임원은 유일하다’거나 ‘한 명도 본부장이 아니다’라는 단정에는 별도의 근거가 필요하다. 12662번처럼 금액 단위가 원문 표에만 나오고 질문과 답 양쪽에서 빠졌다면, 수치가 맞아도 단위 생략을 기록한다. [팀 실험 자료](https://2026kant.slack.com/archives/C0CL15PF23G/p1796174479981599)

## 문항 키 준비

Python 3.10 이상과 표준 라이브러리를 사용한다. 먼저 `python3 scripts/prepare_findart.py`로 데이터를 준비한다. 다른 위치의 준비 자료를 사용하려면 `select-key`, `make-key`, `check-key`, `prepare`에 `--prepared`를 지정한다. 실행 결과는 Git에서 제외되는 `data/evaluation/`에 둔다.

```bash
E=data/evaluation/test-run-01
mkdir -p "$E"
python3 scripts/evaluate.py check-key
python3 scripts/evaluate.py select-key --split test --out "$E/test-200-key.v1.json"
```

`prepare`는 1,299개 응답이 담긴 init JSONL을 그대로 받아 위 키의 200개 ID만 채점 패킷에 넣는다. 프롬프트·RAG 후보에도 같은 키를 사용한다. SFT는 [SFT 평가 가이드](sft-experiment-guide.md)의 `--ids`로 별도의 키를 추출한다. 수업 후보 1,299개 전체의 키가 필요한 별도 분석은 `select-key --split test --ids configs/evaluation/v1/sets/test.json`을 사용한다. 보정 실행은 `--split calibration`으로 같은 원본의 보정 문항을 추출한다.

기준의 오류가 확인되면 공통 채점표의 해당 `question_id`를 수정한다. `facts`는 필수 사실, `evidence_lines`는 공시 원문의 1부터 시작하는 근거 행, `notes`는 허용 표현과 예외다. `kind: "limit"`는 원자료의 한계 고지를 뜻한다. 수치형 사실은 다음과 같이 기록한다.

```json
{"id":"f1","expect":"주당 현금배당 합계 1,000원","number":{"value":"1000","unit":"원","tolerance":"0"}}
```

값이 76.725%이고 소수 둘째 자리 반올림을 허용하면 `"round_places":[2]`를 써서 76.73%를 인정한다. 414번의 BDI 지수처럼 지표만으로 단위가 확정되는 수치 사실은 `number.allow_unit_omission: true`로 표시한다. 이 예외는 단위 생략에만 적용하며 잘못 쓴 단위·배수·수치는 감점한다.

새 문항의 작성 초안이 필요하면 `make-key --split test --ids … --version … --out …`을 쓸 수 있다. 기본 출력은 원문 행을 포함한 작성 양식이다. `--endpoint`, `--model`, `--revision`을 함께 주면 질문과 공시 원문을 보내 초안을 받는다. 검토자 서명을 별도로 감사할 때는 추출한 키에 `check-key --key … --require-reviewed`를 쓸 수 있다.

## 입력과 출력 보존

예측은 문항당 한 줄인 JSONL로 저장한다. `status="ok"`인 RAG 응답에는 모델이 실제로 받은 지문만 조립된 순서대로 넣는다. 문서를 잘랐다면 잘린 뒤의 텍스트를 저장하고 검색 결과가 비면 `contexts: []`로 기록한다. `retrieved_document_ids`, `finish_reason`, `generated_tokens`, `max_new_tokens`, `trace_id`는 로그가 제공하는 경우에 남긴다. 아래는 형식 예시다.

```json
{"question_id":38,"status":"ok","run":"base","answer":"…","contexts":[{"document_id":"실제 검색 지문 ID","text":"모델에 넣은 지문"}],"retrieved_document_ids":["실제 검색 지문 ID"],"finish_reason":"length","generated_tokens":256,"max_new_tokens":256}
```

지정 원문 전체를 준 개인 실험은 `--mode oracle`을 사용한다. 기존 로그의 `document_ids`와 `context_sha256`으로 실제 지정 원문을 복원할 수 있다. RAG에는 실제 지문을 제공한다. RAG 행에 선택적으로 `context_sha256`을 제공하면, 순서대로 지문 본문을 빈 줄 하나로 연결한 UTF-8 텍스트의 SHA-256과 대조한다. 같은 파일에 여러 실행 결과가 있으면 `--run`을 사용한다. 누락 ID는 분모에 남고, 한 실행에 같은 ID가 여러 번 있으면 오류가 난다.

## 저장한 답을 비교하는 순서

아래 명령은 사람이 정한 Judge 엔드포인트(전체 `/v1/chat/completions` 주소), 모델, 실제 배포 리비전을 환경변수에 넣은 예다. 인증이 필요한 엔드포인트는 `FINDART_JUDGE_TOKEN`을 환경에 넣는다. 원문·모델 답을 보낼 수 있는 팀 승인 환경을 선택한다. 모형 답을 생성하는 코드는 각 팀원의 실험에 둔다.

```bash
E=data/evaluation/test-run-01
for run in base sft; do
    python3 scripts/evaluate.py prepare --mode rag --key "$E/test-200-key.v1.json" --predictions "$E/$run.jsonl" --out "$E/$run.packet.json"
    python3 scripts/evaluate.py judge --packet "$E/$run.packet.json" --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" --out "$E/$run.judge.json"
    python3 scripts/evaluate.py score --packet "$E/$run.packet.json" --reviews "$E/$run.judge.json" --out "$E/$run.score.json"
done
python3 scripts/evaluate.py compare --base "$E/base.score.json" --candidate "$E/sft.score.json" --scope sft --out "$E/comparison.json"
```

SFT 비교는 동일 문항의 실제 지문·순서와 기록된 출력 예산을 대조한다. 프롬프트, 모델 리비전, 어댑터, 나머지 생성 설정은 각 실행 기록으로 확인한다. 검색까지 다른 최종 후보끼리는 `--scope pipeline`으로 전체 효과를 보고한다. 실행기는 두 비교 모두에서 같은 키·Judge 설정·평가 방식을 요구한다.

## 두 실행의 점수와 사후 검토

`score`의 `questions`에는 자동 판정(`auto`), 선택적으로 작성한 사람 판정(`human`), 집계에 쓰는 `grade`가 함께 있다. 사람 판정이 있으면 그 등급과 근거를 집계에 반영한다. `key_checked`는 선택한 키에 사람 서명이 모두 있는지를 알려 주는 참고 정보다.

| 결과 필드 | 읽는 방법 |
| --- | --- |
| `automatic_complete` | 선택한 모든 문항에서 응답과 유효한 자동 판정을 받으면 참이다. Judge가 내용상 보류를 반환해도 호출은 완료된 것으로 센다. 생성 누락·실패나 Judge 호출·형식 오류는 거짓이다. |
| `review_needed` | `count`와 `question_ids`로 사후 확인 대상을 표시한다. 응답이 있는데 등급을 정하지 못한 문항, 비교에서 같은 입력의 근거 충분성 판정이 갈린 문항이 대상이다. 생성 실패는 `execution_failures`에 별도로 집계한다. |
| `final_ready` | Test RAG 비교에서 제출된 답의 보류와 근거 충분성 불일치가 해소되면 참이다. 사람 검토 0건도 허용한다. 생성 실패는 분모에 포함한 실패로 확정하므로 실행 상태는 `automatic_complete`와 `execution_failures`에서 확인한다. |

`compare`의 `automatic`은 전체 자동 등급, `adjudicated`는 사후 정정을 반영한 전체 등급, `human_panel`은 양쪽을 모두 사람이 검토한 문항이다. 완전 충족률의 분모에는 누락·실패도 남는다. `pairs`에서 기준선만 또는 후보만 완전 충족한 ID와 보류 ID를 볼 수 있다. `agreement`는 사람·자동 판정의 일치 수와 혼동표다.

특정 문항의 이상을 발견하면 `review_needed.question_ids`나 팀원이 제보한 ID로 시트를 만든다. 아래는 두 실행 중 후보 답변에서 한 문항을 확인하는 예다. `issues.json`은 이번 실행에 있는 문항의 정수 ID 배열이다.

```bash
python3 scripts/evaluate.py human-sheet --packet "$E/sft.packet.json" --ids "$E/issues.json" --out "$E/sft.human.json"
```

시트에 `reviewed_by`, `reason`, `grade`, `coverage`, `grounding`, 실제 입력의 근거 `evidence`를 채운다. 근거는 `[{"index":0,"quote":"원문에 있는 문구"}]` 형식이다. 등급은 완전 충족·부분 충족·미흡, `coverage`는 sufficient·partial·absent, `grounding`은 grounded·unsupported_minor·unsupported_core 중에서 고른다.

```bash
python3 scripts/evaluate.py score --packet "$E/sft.packet.json" --reviews "$E/sft.judge.json" --human "$E/sft.human.json" --out "$E/sft.corrected.score.json"
python3 scripts/evaluate.py compare --base "$E/base.score.json" --candidate "$E/sft.corrected.score.json" --scope sft --out "$E/corrected-comparison.json"
```

다른 문항을 나중에 정정할 때는 `--human`을 반복해 이전 시트와 새 시트를 함께 전달한다. 같은 문항을 다시 고치면 해당 시트에서 정정하고 최신본 하나를 전달한다. 원래 자동 판정과 정정 사유는 결과에 함께 남는다. 직접 수작업으로만 채점한 실험은 `score`에 `--human`만 전달할 수 있다.

모든 명령은 새 파일에 저장한다. Judge 재시도에는 새 출력명을 쓰고 같은 설정·입력의 유효한 자동 판정은 캐시로 재사용한다. 공통 채점표나 Judge 정책이 바뀌면 양쪽의 저장 답변을 다시 채점한다. Langfuse를 쓰는 실행은 `trace_id`와 판정 버전을 함께 연결한다.
