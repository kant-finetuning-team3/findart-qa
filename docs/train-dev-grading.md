# 공통 채점 CLI 안내 (`scripts/evaluate.py`)

팀원이 저장한 모델 답변 JSONL을 [공통 채점 기준](judge.md)에 맞춰 로컬(Bash/WSL, Python 3.10+)에서 채점·비교하는 실행 절차다.

## 1. 데이터와 채점표 검증

```bash
python3 scripts/prepare_findart.py
python3 scripts/evaluate.py check-key
```

공통 채점표에는 고유 문항 `13,315`개, 공시 지문 `905`개, 필수 사실 `22,643`개가 있다. `check-key`는 준비된 후보와 문항 ID·질문·지문·근거 행을 대조하고 Train/Dev와 Test의 ID·지문 겹침을 검사한다. `human_reviewed`는 채점표에 검토자가 기록된 문항 수다.

| 위치 | 역할 |
| --- | --- |
| [`configs/evaluation/v1/answer-key.json`](../configs/evaluation/v1/answer-key.json) | `question_id`별 지정 지문, 필수 사실, 근거 행, 수치·단위 예외 |
| [`sets/train-dev.json`](../configs/evaluation/v1/sets/train-dev.json) · [`test.json`](../configs/evaluation/v1/sets/test.json) · [`calibration.json`](../configs/evaluation/v1/sets/calibration.json) · [`rag-dev-120.json`](../configs/evaluation/v1/sets/rag-dev-120.json) | 각각 `12,016`개, `1,299`개, `57`개, `120`개 ID 배열 (`calibration`·`rag-dev-120`은 Train/Dev 내 포함, `rag-dev-120`은 Test·Calibration 및 저장소 추적 SFT/Dev 매니페스트 공시 전이 그룹 완전 격리) |
| `data/prepared/rag_documents.jsonl` | 지정 문서와 1부터 시작하는 근거 행 번호로 공시 원문 복원 |
| [`judge.md`](../configs/evaluation/v1/judge.md) · [`pure_judge.md`](../configs/evaluation/v1/pure_judge.md) · [`policy.json`](../configs/evaluation/v1/policy.json) | `hybrid` / `pure_llm` Judge 프롬프트와 공식 등급·오류 태그 정책 |
| [`calibration-anchors.json`](../configs/evaluation/v1/calibration-anchors.json) · [`calibration-policy.json`](../configs/evaluation/v1/calibration-policy.json) | `pure_llm` 기본 6-앵커 예시와 Calibration 게이트 임계치 |

> Test의 정답·근거 행은 최종 채점에만 사용하며, 학습·검색 색인·답변 생성 입력에는 절대 넣지 않는다.

## 2. 평가할 문항 키 고정

모델 출력을 보기 전에 문항 ID를 정한 뒤, `select-key`로 기준 파일을 추출한다. 결과 파일은 Git에서 제외되는 `data/evaluation/` 아래에 둔다.

```bash
E=data/evaluation/dev-run-01
mkdir -p "$E"
printf '%s\n' '[1, 2]' > "$E/dev-ids.json"
KEY="$E/dev-key.json"
python3 scripts/evaluate.py select-key --split dev --ids "$E/dev-ids.json" --out "$KEY"
python3 scripts/evaluate.py check-key --key "$KEY"
```

- `--ids`를 생략할 때 기본 세트:
  - `--split dev`: Train/Dev 후보 전체(`12,016`)
  - `--split calibration`: 보정용 `57`문항
  - `--split test`: [프롬프트·RAG Test 200](../configs/evaluation/v1/sets/test-200.json)
- SFT 최종 평가는 `--ids configs/evaluation/v1/sets/sft-test-200.json`을 명시한다. 수업 Test `1,299`개 전체는 `--ids configs/evaluation/v1/sets/test.json`을 사용한다.
- ID 중복, 빈 목록, 다른 분할 ID 혼합은 오류로 중단된다. 키 해시는 정렬된 문항 기준이므로 ID 순서는 무관하다.
- 새 문항의 키 초안을 만들 때는 `make-key --split test --ids … --version … --out …`를 쓰며, `--endpoint`/`--model`/`--revision`을 주면 초안을 자동 작성한다. 서명 감사는 `check-key --key … --require-reviewed`를 사용한다.
- 다른 위치의 준비 데이터를 쓰면 `select-key`, `make-key`, `check-key`, `prepare`에 `--prepared`를 전달한다.
- **고정 RAG 평가 입력 생성 (`scripts/prepare_rag_eval.py`)**: 공용 `src/rag.py`의 `top1_p0`(단일문서 P0 호환, 5,200자) 및 `top3_multidoc`(상위 3후보, 10,800자) 프리셋으로 모델 입력과 헤더 포함 `contexts`를 고정 JSONL로 생성한다(기본 출력 `data/evaluation/rag_eval_sets/`).

```bash
# 공용 무누수 RAG Dev 120문항 세트 재현 추출(저장소 추적 SFT/Dev 제외 목록 전체 적용)
python3 scripts/prepare_rag_eval.py select-dev-ids \
  --exclude-ids \
    experimentals/chanyeongg3-design/sft/artifacts/run_manifest.json \
    experimentals/kokoball-eval/sft-data-prep/p0_mining_manifest.json \
    experimentals/kokoball-eval/sft-data-prep/sft_dev_100_ids.json \
    experimentals/u_10o0o/sft/pipeline/configs/dev_ids.json \
    experimentals/u_10o0o/sft/pipeline/configs/dev2_holdout60_ids.json \
    experimentals/u_10o0o/rag/company_resolution/fixtures/rag-dev-ids.json \
  --count 120 --seed 20261208 --max-per-group 5 \
  --out data/evaluation/custom-rag-dev-120.json

# 고정 RAG 평가 입력(top1_p0 + top3_multidoc) 생성
python3 scripts/prepare_rag_eval.py build-inputs \
  --split dev --ids configs/evaluation/v1/sets/rag-dev-120.json --preset both
```

## 3. 모델 답변 저장

`$E/predictions.jsonl`에 문항당 한 줄의 JSON 객체를 저장한다.

- **RAG (`--mode rag`)**: `contexts`에 **모델이 실제로 읽은 텍스트**만 입력 순서·잘린 위치 그대로 넣는다(검색 결과 없음은 `contexts: []`). 모델 프롬프트에 `문서 제목: <회사명> <공시유형>` 헤더를 포함했다면 `contexts[i]["text"]`에도 동일한 문서 제목 헤더를 포함해야 Judge의 회사명·공시유형 근거 판정과 일치한다. `retrieved_document_ids`, `finish_reason`, `generated_tokens`, `max_new_tokens`, `trace_id`는 로그가 있으면 함께 남긴다. 선택적으로 `context_sha256`을 제공하면 지문 본문을 빈 줄 하나로 연결한 UTF-8 해시와 대조한다.

```jsonl
{"question_id":1,"status":"ok","run":"base","answer":"컨테이너 매출은 10,147,727백만원으로 86.73%입니다.","contexts":[{"document_id":"a03a934df545e8b17d8e27d817dafe9682d4f77d2b8789722c4a57820b9a9b81","text":"| 컨테이너 | 용역 | 컨테이너 운송 | 컨테이너 수송 | 10,147,727 | 86.73 |"}],"retrieved_document_ids":["a03a934df545e8b17d8e27d817dafe9682d4f77d2b8789722c4a57820b9a9b81"],"finish_reason":"stop","generated_tokens":24,"max_new_tokens":1024}
{"question_id":2,"status":"error"}
```

- **Oracle (`--mode oracle`)**: 지정 원문 전체를 `contexts`로 남기거나, `document_ids`에 지정 문서 ID를 담고 `context_sha256`에 실제 입력 텍스트 SHA-256을 기록한다.
- 한 파일에 여러 실행을 담았으면 `prepare`에 `--run 실행이름`을 지정한다. 누락 ID는 `missing`으로 분모에 남고, 동일 실행 내 중복 ID는 오류를 낸다.

## 4. Judge 실행과 점수 확인

`JUDGE_URL`(전체 `/v1/chat/completions` 주소), `JUDGE_MODEL`, `JUDGE_REVISION`을 설정하고, 인증이 필요하면 `FINDART_JUDGE_TOKEN` 환경변수를 지정한다.

```bash
python3 scripts/evaluate.py prepare --mode rag --key "$KEY" \
  --predictions "$E/predictions.jsonl" --out "$E/packet.json"
python3 scripts/evaluate.py judge --packet "$E/packet.json" \
  --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" \
  --out "$E/judge.json"
python3 scripts/evaluate.py score --packet "$E/packet.json" \
  --reviews "$E/judge.json" --out "$E/score.json"
```

- `score.json`의 `questions`에서 문항별 `grade`와 `diagnostics`를, 상단에서 `automatic_complete`·`review_needed`·`key_checked`와 함께 `rag_breakdown`(회수율 · 근거충분 독해율 · 근거부족 무환각 기권율) 및 `clean_subset`(원천 헤더 절단 불능 문항 제외 집계)을 확인한다. `compare` 출력의 `base`/`candidate` 요약에도 동일한 두 지표가 포함된다.
- 모든 명령은 새 파일에 저장한다. Judge 재시도 시 새 `--out` 파일명을 쓰면 같은 설정·입력의 유효한 판정은 캐시(`data/evaluation/cache`)에서 재사용한다.
- **보정된 100% LLM Judge (`pure_llm`) 실행 및 게이트 검증**:
  - `judge`에 `--judge-mode pure_llm`을 주면 [`pure_judge.md`](../configs/evaluation/v1/pure_judge.md)와 기본 6-앵커([`calibration-anchors.json`](../configs/evaluation/v1/calibration-anchors.json))를 자동 결합하며(`--anchors`로 교체, `--no-anchors`로 제외 가능), `score`가 자동으로 `grade_pure_llm()` 경로를 탄다.

```bash
# 보정 패널을 앵커(6)와 Hold-out 검증셋(나머지)으로 겹치지 않게 분리
python3 scripts/evaluate.py split-anchors \
  --panel "$E/human_panel.json" \
  --anchors-out "$E/anchors.json" --eval-out "$E/eval_panel.json"

# pure_llm 모드로 채점 및 점수 산출
python3 scripts/evaluate.py judge --packet "$E/packet.json" \
  --judge-mode pure_llm --anchors "$E/anchors.json" \
  --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" \
  --out "$E/pure.judge.json"
python3 scripts/evaluate.py score --packet "$E/packet.json" \
  --reviews "$E/pure.judge.json" --out "$E/pure.score.json"

# Hold-out 보정 패널 대비 일치율·Cohen's κ·게이트 통과 여부 검증
python3 scripts/evaluate.py calibrate --panel "$E/eval_panel.json" \
  --score "$E/pure.score.json" --strict-gate --out "$E/cal_report.json"
```

## 5. 두 모델 비교와 사후 정정

어댑터만 바꾼 SFT 비교는 `--scope sft`, 검색·프롬프트까지 바꾼 비교는 `--scope pipeline`을 사용한다.

```bash
python3 scripts/evaluate.py compare \
  --base "$E/base.score.json" \
  --candidate "$E/sft.score.json" \
  --scope sft --out "$E/comparison.json"
```

`review_needed.question_ids`나 팀원이 제보한 문항(`issues.json`, 정수 ID 배열)이 있으면 사후 검토 시트를 생성·작성한 뒤 `--human`으로 반영한다.

```bash
python3 scripts/evaluate.py human-sheet --packet "$E/sft.packet.json" --ids "$E/issues.json" --out "$E/sft.human.json"
# 시트 작성 규약(reviewed_by, reason, grade, coverage, grounding, evidence)은 docs/judge.md 참고
python3 scripts/evaluate.py score --packet "$E/sft.packet.json" --reviews "$E/sft.judge.json" --human "$E/sft.human.json" --out "$E/sft.corrected.score.json"
python3 scripts/evaluate.py compare --base "$E/base.score.json" --candidate "$E/sft.corrected.score.json" --scope sft --out "$E/corrected-comparison.json"
```

- 나중에 다른 문항을 추가 정정할 때는 `--human`을 반복해 이전 시트와 새 시트를 함께 전달한다. 같은 문항을 다시 고치면 최신 시트 하나만 전달한다. 직접 수작업으로만 채점할 때는 `score`에 `--reviews` 없이 `--human`만 전달할 수 있다.
