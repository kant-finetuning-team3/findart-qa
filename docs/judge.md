# FinDart 공통 채점기

개인 실험에서 저장한 모델 답변을 채점하려면 [Train/Dev 모델 답변 채점하기](train-dev-grading.md)의 데이터 준비와 실행 예시를 따른다.

개인별로 Train/Dev에서 프롬프트·검색·생성 설정·SFT를 실험한다. 팀 최종 비교에 제출할 후보와 기준선을 먼저 정한 뒤, 분리된 같은 Test에서 각 후보의 답을 한 번 생성해 저장한다. 같은 출력으로 채점 오류를 정정할 수 있다. Test 결과를 보고 다시 튜닝한 후보에는 새 평가 자료가 필요하다.

## 먼저 정할 것

1. 기존 Test 문항 ID를 확인한다. 수업의 후보 1,299개 전체를 쓰면 그대로 사용하고, 팀이 별도로 확정한 부분집합이 있으면 정수 ID 배열을 사용한다. 개인 Dev 문항 수와 ID는 자유다.
2. 후보 답을 열기 전에 문항별 필수 사실, 출처 행, 허용 단위와 반올림을 확정한다. 원본의 여러 `reference_answers`는 모델이 작성한 참고 답이다. 사람이 공시에서 수치·범위·시점을 확인하고 `reviewed_by`를 기록한다.
3. Judge 모델·실제 배포 리비전·프롬프트·정책과 사람 검토 대상 ID를 고정한다. 개인 실험 57문항의 [캘리브레이션 키](../configs/evaluation/v1/calibration.json)는 단위·계산·근거 부족 등 경계 사례에 사용할 수 있다. 사람 검토 전 초안이며 팀원의 Dev 분할과 독립적이다.
4. SFT의 효과를 주장할 비교는 같은 프롬프트·실제 입력·생성 설정에서 어댑터만 바꾼다. 팀원별로 검색·프롬프트까지 최적화한 후보는 전체 파이프라인 성능으로 비교한다. 개인 Dev 점수는 해당 실험 안에서 해석한다.

## 무엇을 채점하는가

| 기록 | 판정 기준 |
| --- | --- |
| 답변 등급 | 필수 사실을 모두 충족하고 실제 입력이 뒷받침하면 **완전 충족**. 일부 누락·미표기 또는 부수 오류는 **부분 충족**. 핵심 수치·단위·부호·대상이 틀리거나 근거 없는 핵심 단정, 필수 사실 전부 누락은 **미흡**. 미해결 판정은 보류한다. |
| 출력 한도 | 서버의 `finish_reason=length`는 한도 종료로, 종료 사유 없이 `at_limit` 또는 생성 토큰 수가 한도에 도달한 기록은 추정으로 남긴다. 종료 사유가 `stop`이면 이를 존중한다. 실제로 제출된 답의 내용으로 등급을 계산한다. 이미 정답을 완성했으면 한도 종료여도 완전 충족이다. |
| 실제 근거 | `coverage`는 질문을 해결할 실제 입력 근거가 충분·일부·없음·보류인지, `grounding`은 제출한 주장이 그 입력에 근거했는지를 뜻한다. 지정 지문 ID가 검색 후보/최종 입력에 있었는지도 따로 기록한다. 다른 지문이 같은 공시 대상·기간의 사실을 입증해도 인정한다. 검색 후보에 있던 표가 최종 문맥에서 사라졌다면 문맥 조립부터 점검한다. |
| 수치 | **질문에 출력 단위가 명시됐거나 답의 표 머리글·공통 단위로 유일하게 정해지면 생략을 인정한다. 수치만 맞고 단위가 질문·답 어디에도 없으면 부분 충족, 핵심 단위·배수·부호가 틀리면 미흡이다.** 지정 원문 자체에 단위가 없으면 문항 키에 불확실성과 허용 답을 먼저 명시한다. 같은 금액의 유효한 환산은 인정한다. 원문 공시 수치는 기본 오차 0, 계산값은 문항 키에 명시된 자릿수의 반올림 또는 절대오차를 적용한다. |
| 실행과 점검 | 빈 답변·오류·누락도 전체 분모에 포함한다. 답이 있는 항목 중 Judge 오류나 모호한 판정은 보류로 보고한다. 실제 근거가 충분한데 틀린 답은 생성 개선 후보, 근거가 부족한 답은 검색·조립 개선 후보로 검토한다. 한도 도달과 지문 밖 주장은 동시에 기록할 수 있다. |

실제 사례로 11474번은 재직 8개월인 임원이 모두 본부장인지 묻는다. 경민님의 입력 표에는 ‘전종민 · 담당 · 8개월’ 행이 있다. 이 행은 입력 지문에 근거한 반례다. 지정 지문과 검색 지문의 원본 ID는 각각 370070과 371071이며, 둘 다 SK텔레콤 투자설명서로 표시되고 기준일은 확인되지 않는다. 원래 질문의 공시·시점과 일치하면 반례 하나로 충분하다. ‘회사 전체에서 8개월인 임원은 유일하다’거나 ‘한 명도 본부장이 아니다’라는 단정에는 별도의 근거가 필요하다. 12662번처럼 금액 단위가 원문 표에만 나오고 질문과 답 양쪽에서 빠졌다면, 수치가 맞아도 단위 생략을 기록한다. [팀 실험 자료](https://2026kant.slack.com/archives/C0CL15PF23G/p1796174479981599)

## 문항 키 준비

프로젝트 루트에서 Python 3.10 이상과 표준 라이브러리로 실행한다. 먼저 `python3 scripts/prepare_findart.py`로 `data/prepared/`를 준비한다. 이미 다른 위치에 준비했다면 `make-key`, `check-key`, `prepare`에 `--prepared`로 경로를 지정한다. 결과는 Git에서 제외되는 `data/evaluation/`에 둔다.

```bash
E=data/evaluation
python3 scripts/evaluate.py make-key --split test --version team-test-v1 --out "$E/test-key.draft.json"
python3 scripts/evaluate.py check-key --key configs/evaluation/v1/calibration.json
```

`make-key`의 기본 출력에는 각 문항의 ID·질문·문서 ID와 지문별 원문 줄 배열(`source_lines`)이 있다. 팀이 확정한 ID 파일은 `--ids "$E/test-ids.json"`으로 전달한다. 손으로 키를 작성하거나 같은 명령에 `--endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION"`을 더해 문항별 초안을 만든다. 이 호출에는 질문과 줄 번호를 붙인 원문만 전달한다. 생성된 초안의 서명란은 비어 있다.

각 항목의 `facts`는 독립적으로 확인할 조건이다. `evidence_lines`는 공시 원문의 1부터 시작하는 행 번호다. 표에서 계산하면 항목명·단위와 피연산자를 모두 포함한다. `notes`에는 동치 표현·예외를 적고, 근거의 한계를 고지해야 하면 `kind: "limit"`를 쓴다. 아래는 한 숫자 사실의 형식이다.

```json
{"id":"f1","expect":"주당 현금배당 합계 1,000원","number":{"value":"1000","unit":"원","tolerance":"0"}}
```

예를 들어 비율의 정확한 산출값이 76.725%이고 소수 둘째 자리로 반올림하기로 했다면 `"value":"76.725","unit":"%","round_places":[2]`를 사용한다. 이 규칙은 76.73%를 허용한다. 원자료의 근사 표현, 회계식 괄호, 한글 복합 금액 등 코드로 해석하기 어려운 사례는 근거를 보고 사람이 마무리한다. 작성한 키를 새 이름에 저장한 뒤 **모델 실행 전** 확인한다.

```bash
python3 scripts/evaluate.py check-key --key "$E/test-key.v1.json" --require-reviewed
```

## 입력과 출력 보존

예측은 문항당 한 줄인 JSONL로 저장한다. `status="ok"`인 RAG 응답에는 모델이 실제로 받은 지문만 조립된 순서대로 넣는다. 문서를 잘랐다면 잘린 뒤의 텍스트를 저장하고 검색 결과가 비면 `contexts: []`로 기록한다. `retrieved_document_ids`, `finish_reason`, `generated_tokens`, `max_new_tokens`, `trace_id`는 로그가 제공하는 경우에 남긴다. 아래는 형식 예시다.

```json
{"question_id":38,"status":"ok","run":"base","answer":"…","contexts":[{"document_id":"실제 검색 지문 ID","text":"모델에 넣은 지문"}],"retrieved_document_ids":["실제 검색 지문 ID"],"finish_reason":"length","generated_tokens":256,"max_new_tokens":256}
```

지정 원문 전체를 준 개인 실험은 `--mode oracle`을 사용한다. 기존 로그의 `document_ids`와 `context_sha256`으로 실제 지정 원문을 복원할 수 있다. RAG에는 실제 지문을 제공한다. RAG 행에 선택적으로 `context_sha256`을 제공하면, 순서대로 지문 본문을 빈 줄 하나로 연결한 UTF-8 텍스트의 SHA-256과 대조한다. 같은 파일에 여러 실행 결과가 있으면 `--run`을 사용한다. 누락 ID는 분모에 남고, 한 실행에 같은 ID가 여러 번 있으면 오류가 난다.

## 저장한 답을 비교하는 순서

아래 명령은 사람이 정한 Judge 엔드포인트(전체 `/v1/chat/completions` 주소), 모델, 실제 배포 리비전을 환경변수에 넣은 예다. 인증이 필요한 엔드포인트는 `FINDART_JUDGE_TOKEN`을 환경에 넣는다. 원문·모델 답을 보낼 수 있는 팀 승인 환경을 선택한다. 모형 답을 생성하는 코드는 각 팀원의 실험에 둔다.

```bash
E=data/evaluation
for run in base sft; do
    python3 scripts/evaluate.py prepare --mode rag --key "$E/test-key.v1.json" --predictions "$E/$run.jsonl" --out "$E/$run.packet.json"
    python3 scripts/evaluate.py judge --packet "$E/$run.packet.json" --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" --out "$E/$run.judge.json"
    python3 scripts/evaluate.py human-sheet --packet "$E/$run.packet.json" --ids "$E/human-ids.json" --out "$E/$run.human.json"
done
```

`human-ids.json`은 미리 정한 같은 정수 ID 배열이다. 사람에게 시트는 중립적인 이름으로 전달하고 두 답의 순서를 섞는다. 시트에는 질문·필수 사실·실제 지문·지정 근거·답이 있다. 사람은 `grade`(완전 충족·부분 충족·미흡), `coverage`(sufficient·partial·absent), `grounding`(grounded·unsupported_minor·unsupported_core), `reason`, `reviewed_by`, `evidence`를 입력한다. 근거는 실제 contexts의 0부터 시작하는 index 및 인용문을 사용한다. 예를 들면 `[{"index":0,"quote":"원문에 있는 문구"}]`다. 사람 판정과 자동 판정은 모두 남는다. 자동 판정 없이 직접 채점할 때는 `score`에 작성한 `--human` 파일만 전달할 수 있다. 빈 시트는 미검토로 집계한다.

```bash
for run in base sft; do
    python3 scripts/evaluate.py score --packet "$E/$run.packet.json" --reviews "$E/$run.judge.json" --human "$E/$run.human.json" --out "$E/$run.score.json"
done
python3 scripts/evaluate.py compare --base "$E/base.score.json" --candidate "$E/sft.score.json" --scope sft --out "$E/comparison.json"
```

SFT 비교는 동일 문항의 실제 지문·순서와 기록된 출력 예산을 대조한다. 프롬프트, 모델 리비전, 어댑터, 나머지 생성 설정은 각 실행 기록으로 확인한다. 검색까지 다른 최종 후보끼리는 `--scope pipeline`으로 전체 효과를 보고한다. 실행기는 두 비교 모두에서 같은 키·Judge 설정·평가 방식을 요구한다.

결과에서 `automatic`은 자동 등급, `human_panel`은 양쪽 모두 사람이 검토한 문항, `adjudicated`는 사람의 확정 판정을 반영한 전체 분포다. 완전 충족률은 전체 문항 수가 분모다. `pairs`는 양쪽 성공·기준선만 성공·후보만 성공·양쪽 미충족·판정 보류의 문항 ID다. `agreement`에서 자동/사람 일치 수, 등급별 혼동표, 자동 완전/사람 미흡 건수를 확인한다. 같은 질문·같은 실제 입력의 근거 충분성을 두 후보에서 다르게 판정하면 `coverage_disagreements`에 남긴다. 사람이 그 입력으로 답할 수 있는지 다시 확인해 일치시켜야 최종 비교를 확정한다. 진단 태그는 중복될 수 있다. Test의 `final_ready`는 공통 키 사람 검토, 양쪽 최소 20문항 직접 검토, RAG 비교와 보류 해소를 확인한다. 실행 실패 수는 별도로 확인한다.

모든 명령은 새 결과 파일을 작성한다. Judge의 일시 오류를 다시 채점할 때는 새 출력명을 사용한다. 같은 설정과 같은 입력의 유효한 판정은 로컬 캐시에서 재사용한다. Judge·정책 변경 시 같은 저장 답변 양쪽을 다시 채점한다. Langfuse를 쓰는 실행은 `trace_id`와 판정 버전을 함께 연결한다.
