# Train/Dev 모델 답변 채점하기

팀원이 생성해 둔 답변을 같은 기준으로 평가하는 절차다. 모델 학습이나 답변 생성은 각자의 실험에서 진행하고, 여기서는 저장한 답변 JSONL을 입력으로 사용한다. 아래 명령은 저장소 루트에서 Bash(WSL 포함)와 Python 3.10 이상으로 실행한다.

## 1. 데이터와 채점표 준비

```bash
python3 scripts/prepare_findart.py
POOL=configs/evaluation/v1/train-dev-answer-key.draft.json
python3 scripts/evaluate.py check-key --key "$POOL"
```

첫 실행은 고정 버전의 FinDartBench를 내려받는다. 이미 받은 원본이 `data/raw/data.jsonl`에 있으면 체크섬을 확인하고 재사용한다. 채점표는 Train/Dev 후보 **12,016문항**, 공시 지문 **767개**, 필수 사실 **20,428개**를 담는다. 배포 시 검증 출력은 `questions=12016`, `human_reviewed=0`이다. `split="dev"`는 실행기가 Train/Dev 후보를 읽는다는 뜻이다. 실제 학습용과 Dev용 문항은 실험자가 나눈다.

| 파일 | 채점할 때 하는 일 |
| --- | --- |
| [문항별 채점표](../configs/evaluation/v1/train-dev-answer-key.draft.json) | 질문, 지정 문서 ID, 필수 사실(`facts`), 근거 행(`evidence_lines`), 단위·반올림·예외(`number`, `notes`), 검토자(`reviewed_by`)를 제공한다. 근거 행은 1부터 센다. |
| `data/prepared/rag_documents.jsonl` | 지정 문서 ID와 근거 행 번호로 공시 원문을 복원한다. `prepare_findart.py`가 생성한다. |
| [Judge 프롬프트](../configs/evaluation/v1/judge.md) · [등급 정책](../configs/evaluation/v1/policy.json) | Judge가 사실별 충족 여부와 근거를 판정하고, 실행기가 그 판정을 완전 충족·부분 충족·미흡 등급으로 집계한다. |

채점표는 AI가 공시를 바탕으로 작성한 초안이다. 실험에서 수치나 판정이 의심되면 해당 문서의 근거 행을 대조한다. 사람이 확정한 채점표에는 문항별 `reviewed_by`를 기록하고 `check-key --require-reviewed`로 검증할 수 있다. 데이터 출처와 라이선스는 [저장소의 데이터 준비 안내](../README.md#데이터-준비)에 있다.

공유 키의 `key_hash`는 `6cc72f302730dd9b84ada74ec139f91fb2990111fc5c4319fdb59c8ad8d3b63a`다. 이전 로컬 초안과 문항별 기준은 동일하지만, 중복 원문(`source_lines`)을 덜어내 파일 전체의 키 해시가 달라졌다. 두 모델을 비교할 때는 둘 다 같은 공유 키로 패킷을 만든다.

## 2. 평가할 문항 고정

전체 후보를 평가하려면 아래 변수만 설정하고 3단계로 간다. `E`에는 이번 실행의 새 결과 디렉터리를 지정한다.

```bash
E=data/evaluation/dev-run-01
mkdir -p "$E"
KEY="$POOL"
```

개인 Dev만 평가하려면 **답변을 생성하기 전에** 정한 문항 ID 배열을 사용한다. 예를 들어 1번과 2번만 실행한다면 아래와 같다. 팀 실험에서는 예시 배열을 실제 Dev ID 목록으로 바꾸고 두 모델에 같은 키를 사용한다. 채점 대상 문서가 학습에도 들어갔는지는 `document_id`로 확인할 수 있다.

```bash
printf '%s\n' '[1, 2]' > "$E/dev-ids.json"
KEY="$E/dev-key.json"
python3 - "$POOL" "$E/dev-ids.json" "$KEY" <<'PY'
import json
import sys
from pathlib import Path

pool, selection, target = map(Path, sys.argv[1:])
key = json.loads(pool.read_text(encoding="utf-8"))
ids = json.loads(selection.read_text(encoding="utf-8"))
if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
    raise SystemExit("Dev ID 목록에는 정수를 하나 이상 넣으세요.")
wanted = set(ids)
items = [item for item in key["items"] if item["question_id"] in wanted]
if len(wanted) != len(ids) or len(items) != len(wanted):
    raise SystemExit("Dev ID 목록의 중복 또는 Train/Dev 후보 밖의 ID를 확인하세요.")
key["items"] = items
with target.open("x", encoding="utf-8") as out:
    print(json.dumps(key, ensure_ascii=False, indent=2), file=out)
PY
python3 scripts/evaluate.py check-key --key "$KEY"
```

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

`score.json`의 `questions`에서 문항별 `grade`와 `diagnostics`를 확인한다. `grade`가 `null`이면 `status`와 `judge_error`를 열어 생성 실패와 Judge 판정 보류를 구분한다. `key_checked=false`는 채점표에 사람의 검토를 기다리는 문항이 있다는 뜻이다. Judge 호출을 재시도할 때는 새 `--out` 파일명을 지정하면 같은 설정·입력의 유효한 판정은 캐시에서 재사용한다.

## 두 모델 비교

같은 Dev 키로 각각 3~4단계를 실행해 두 점수 파일을 만든다. 어댑터만 바꾸고 프롬프트·입력·생성 조건을 고정한 경우에는 `--scope sft`를 사용한다. 검색기나 프롬프트까지 바꾼 경우에는 `--scope pipeline`을 사용한다.

```bash
python3 scripts/evaluate.py compare \
  --base data/evaluation/dev-base/score.json \
  --candidate data/evaluation/dev-candidate/score.json \
  --scope sft --out data/evaluation/dev-comparison.json
```

`base.adjudicated`와 `candidate.adjudicated`에서 각 모델의 전체 문항 기준 등급 분포와 완전 충족률(`full_rate`)을 확인한다. `pairs.base_only`와 `pairs.candidate_only`에는 한 모델에서만 완전 충족한 문항 ID가 들어간다. 사람만으로 채점하는 방법, 블라인드 검토 시트, 최종 Test 비교 기준은 [공통 채점기 사용법](judge.md)에 있다.
