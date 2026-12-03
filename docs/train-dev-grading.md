# 공통 채점표로 모델 답변 채점하기

팀원이 저장한 모델 답변 JSONL을 같은 기준으로 평가한다. 저장소 루트에서 Bash(WSL 포함)와 Python 3.10 이상으로 실행한다.

## 1. 데이터와 채점표 확인

```bash
python3 scripts/prepare_findart.py
python3 scripts/evaluate.py check-key
```

공통 채점표에는 고유 문항 13,315개, 공시 지문 905개, 필수 사실 22,643개가 있다. `check-key`는 준비된 후보와 문항 ID·질문·지문·근거 행을 대조하고 Train/Dev와 Test의 ID·지문 겹침을 검사한다. `human_reviewed`는 채점표에 검토자를 기록한 문항 수이며 실행 조건과 독립적이다.

| 위치 | 역할 |
| --- | --- |
| [공통 채점표](../configs/evaluation/v1/answer-key.json) | `question_id`마다 지정 지문, 필수 사실, 근거 행, 수치·단위 예외를 한 번만 저장한다. AI가 공시를 바탕으로 작성한 기준이다. |
| [Train/Dev 후보](../configs/evaluation/v1/sets/train-dev.json) · [Test 후보](../configs/evaluation/v1/sets/test.json) · [보정 문항](../configs/evaluation/v1/sets/calibration.json) | 각각 12,016개, 1,299개, 57개의 ID 배열이다. 보정용 ID는 Train/Dev에 포함되며 각 문항의 공통 기준을 사용한다. 개인별 학습·Dev 분할은 문서 단위로 정한다. |
| `data/prepared/rag_documents.jsonl` | 지정 문서와 1부터 시작하는 근거 행 번호로 공시 원문을 복원한다. |
| [Judge 지침](../configs/evaluation/v1/judge.md) · [등급 정책](../configs/evaluation/v1/policy.json) | 실제 입력에 근거한 사실 충족 여부를 판정하고 완전 충족·부분 충족·미흡 등급을 집계한다. |

Test의 정답·근거 행은 최종 채점에만 사용한다. 학습·검색 색인·답변 생성에는 공통 채점표를 입력하지 않는다. 데이터 출처와 라이선스는 [데이터 준비 안내](../README.md#데이터-준비)에 있다.

## 2. 평가할 문항 고정

모델 출력을 보기 전에 문항 ID를 고른 뒤, `select-key`로 이번 실행에 사용할 기준을 저장한다. 예를 들어 개인 Dev에서 1번과 2번을 평가한다면 다음과 같이 실행한다. 두 모델에 같은 키 파일을 사용한다.

```bash
E=data/evaluation/dev-run-01
mkdir -p "$E"
printf '%s\n' '[1, 2]' > "$E/dev-ids.json"
KEY="$E/dev-key.json"
python3 scripts/evaluate.py select-key --split dev --ids "$E/dev-ids.json" --out "$KEY"
python3 scripts/evaluate.py check-key --key "$KEY"
```

`--ids`를 생략하면 `--split dev`는 Train/Dev 후보, `--split calibration`은 보정용 57문항, `--split test`는 [프롬프트·RAG Test 200문항](../configs/evaluation/v1/sets/test-200.json)을 사용한다. SFT는 `--split test --ids configs/evaluation/v1/sets/sft-test-200.json`으로 [SFT 전용 200문항](../configs/evaluation/v1/sets/sft-test-200.json)을 지정한다. 수업 Test 후보 1,299개 전체는 `--split test --ids configs/evaluation/v1/sets/test.json`으로 지정한다. ID 중복, 빈 목록, 다른 분할에 속한 ID는 오류로 처리한다. 추출한 키의 해시는 선택한 문항을 기준으로 계산하므로 같은 목록을 다른 순서로 전달해도 같다.

이전 채점기로 저장한 답변 JSONL도 사용할 수 있다. 새 기준과 예전 결과를 비교할 때는 기준선과 후보 모두 공통 채점표에서 키를 선택하고 저장한 답변으로 패킷·판정·점수를 다시 만든다.

## 3. 모델 답변 저장

`$E/predictions.jsonl`에 문항당 JSON 객체 한 줄을 저장한다. RAG는 `contexts`에 **모델이 실제로 읽은 텍스트**를 입력 순서와 잘린 위치까지 보존한다. 아래는 해당 공시 표의 한 행만 전달한 예시이며, 2번은 검색 결과가 빈 경우다.

```jsonl
{"question_id":1,"status":"ok","answer":"컨테이너 매출은 10,147,727백만원으로 86.73%입니다.","contexts":[{"document_id":"a03a934df545e8b17d8e27d817dafe9682d4f77d2b8789722c4a57820b9a9b81","text":"| 컨테이너 | 용역   | 컨테이너 운송 | 컨테이너 수송 | 10,147,727 | 86.73  |"}]}
{"question_id":2,"status":"ok","answer":"제공된 지문에서 사업부문별 수치를 확인할 수 없습니다.","contexts":[]}
```

생성에 실패했다면 `{"question_id":2,"status":"error"}`처럼 기록한다. 채점표에만 있는 ID도 `missing`으로 분모에 남는다. 한 JSONL에 여러 실행을 보관할 때는 각 행에 `run`을 넣고 다음 단계의 `prepare`에 `--run 실행이름`을 전달한다.

## 4. Judge 실행과 결과 확인

`JUDGE_URL`에는 팀이 사용할 전체 `/v1/chat/completions` 주소, `JUDGE_MODEL`에는 모델 식별자, `JUDGE_REVISION`에는 실제 배포 리비전을 설정한다. 서버 인증이 필요하면 `FINDART_JUDGE_TOKEN` 환경변수에 토큰을 설정한다. `judge` 호출 시 해당 서버로 질문, 답변, 실제 입력 지문, 채점 기준과 근거가 전달된다.

```bash
python3 scripts/evaluate.py prepare --mode rag --key "$KEY" \
  --predictions "$E/predictions.jsonl" --out "$E/packet.json"
python3 scripts/evaluate.py judge --packet "$E/packet.json" \
  --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" \
  --out "$E/judge.json"
python3 scripts/evaluate.py score --packet "$E/packet.json" \
  --reviews "$E/judge.json" --out "$E/score.json"
```

지정 공시 원문 전체를 그대로 준 실험은 `--mode oracle`을 쓴다. 이 경우 답변 행에 지정 원문 전체를 `contexts`로 남기거나, `document_ids`에 지정 문서 ID 하나를 담고 `context_sha256`에 실제 입력 텍스트의 SHA-256을 기록한다.

`score.json`의 `questions`에서 문항별 `grade`와 `diagnostics`를 확인한다. `grade`가 `null`이면 `status`와 `judge_error`를 열어 생성 실패와 Judge 판정 보류를 구분한다. `automatic_complete`는 모든 문항의 자동 판정 수신 여부, `review_needed`는 사후 확인할 문항 수와 ID다. `key_checked`는 키의 사람 서명 여부를 기록한다. Judge 호출을 재시도할 때는 새 `--out` 파일명을 지정하면 같은 설정·입력의 유효한 판정은 캐시에서 재사용한다.

## 두 모델 비교

같은 Dev 키로 각각 3~4단계를 실행해 두 점수 파일을 만든다. 어댑터만 바꾸고 프롬프트·입력·생성 조건을 고정한 경우에는 `--scope sft`를 사용한다. 검색기나 프롬프트까지 바꾼 경우에는 `--scope pipeline`을 사용한다.

```bash
python3 scripts/evaluate.py compare \
  --base data/evaluation/dev-base/score.json \
  --candidate data/evaluation/dev-candidate/score.json \
  --scope sft --out data/evaluation/dev-comparison.json
```

`base.adjudicated`와 `candidate.adjudicated`에서 각 모델의 전체 문항 기준 등급 분포와 완전 충족률(`full_rate`)을 확인한다. `pairs.base_only`와 `pairs.candidate_only`에는 한 모델에서만 완전 충족한 문항 ID가 들어간다. 이상 문항의 사후 정정과 최종 Test 비교 기준은 [공통 채점기 사용법](judge.md)에 있다.
