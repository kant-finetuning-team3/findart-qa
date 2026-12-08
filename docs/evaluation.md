# 데이터와 평가 규약

데이터 분할, 팀 평가 세트 구분, 실험별 통제 조건, 비교·추적 원칙을 정의한다. 세부 판정 기준은 [채점 기준과 사후 검토](judge.md), CLI 실행 절차는 [채점 CLI 안내](train-dev-grading.md)를 따른다.

## 데이터 분할과 근거

- 실제 학습·개발·최종 평가 자료는 **공시 문서 단위**로 나눈다. 문서 ID(`source_doc_id`)와 지문 해시(`document_id`)를 함께 대조해 동일 문서·동일 지문은 한 분할에만 배정한다. 최종 평가 지문과 동일한 예시는 학습·개발에서 제외한다.
- 개인별 성능 개선은 Train/Dev 후보(`12,016`문항) 안에서 자유롭게 진행한다. 각자 비교에 쓸 Dev 문항 ID와 선택 근거를 기록하고, 사용할 ID와 후보 설정은 최종 후보의 답변을 확인하기 전에 확정한다.
- 개인 Dev, 보정, 최종 Test는 문항 ID로 같은 [공통 채점표](../configs/evaluation/v1/answer-key.json)의 기준을 선택한다.
- 검색 색인에는 공시 본문과 출처를 넣는다. 최종 평가 공시의 본문도 검색 대상이 될 수 있다. 평가용 참고 답변과 판정 근거는 채점 단계에서만 사용한다.

### 팀 공식 문항 세트

| 세트 | 파일 | 규모 / 용도 |
| --- | --- | --- |
| Train/Dev 후보 | [`train-dev.json`](../configs/evaluation/v1/sets/train-dev.json) | `12,016`문항 · 개인 학습 및 Dev 구성 풀 (지문 중복 제외) |
| 보정용 | [`calibration.json`](../configs/evaluation/v1/sets/calibration.json) | `57`문항 · Judge 보정·일치율 점검용 (Train/Dev 풀 내부 포함) |
| 공용 RAG Dev | [`rag-dev-120.json`](../configs/evaluation/v1/sets/rag-dev-120.json) | `120`문항 · Test·Calibration 및 저장소 추적 SFT/Dev 매니페스트(`run_manifest.json`, `p0_mining_manifest.json`, `sft_dev_100_ids.json`, `dev_ids.json`, `dev2_holdout60_ids.json`, `rag-dev-ids.json`) 공시 전이 그룹 완전 격리, 헤더 절단 불능 문항 제외(`seed=20261208`, `max_per_group=5`, 회사명 미포함 비율 층화). `scripts/prepare_rag_eval.py`로 고정 입력 재현 |
| 수업 Test 전체 | [`test.json`](../configs/evaluation/v1/sets/test.json) | `1,299`문항 · SFT 학습·튜닝 노출 엄금 |
| 프롬프트·RAG Test 200 | [`test-200.json`](../configs/evaluation/v1/sets/test-200.json) | `200`문항 · ID 오름차순 `Random(42).sample` 고정. 프롬프트·RAG 비교용 (`init`은 1,299개 전수 결과에서 추출 재사용) |
| SFT Test 200 | [`sft-test-200.json`](../configs/evaluation/v1/sets/sft-test-200.json) | `200`문항 · P0 오류 130개 + 정상 대조 70개. SFT 후보 1회 최종 평가용 ([SFT 가이드](sft-experiment-guide.md)) |

팀 공통 Test 집계는 [팀 공통 Test 결과표](../reports/test-results.md)에 기록한다.

## 공통 기준선과 실험 비교

개인 실험에서는 각자 정한 개발 문항으로 검색, 문맥 조립, 답변 생성과 저장, 채점까지 실행한다. 최종 비교에서는 기준선과 동결한 후보를 같은 Test에서 각 1회 실행한다. 실험마다 가설 하나와 바꿀 조건 하나를 정하고, 기준 실행 ID·코드 커밋·공통 조건을 함께 남긴다.

| 실험 | 비교에 공통으로 쓰는 조건 | 확인할 내용 |
| --- | --- | --- |
| 검색 | 개발 문항과 공시 색인 | 검색 방식을 바꿨을 때 후보에 정답 근거가 포함되는지 확인한다. |
| 문맥 조립 | 문항별 검색 결과와 문맥 예산 | 표의 열 제목, 보고 기간, 단위가 모델에 전달되는 최종 문맥에 포함되는지 확인한다. |
| SFT | 기본 모델 리비전, 채팅 템플릿, 프롬프트, 실제 문맥과 생성 설정 | 어댑터 적용 전후의 근거 해석과 답변 정확도를 비교한다. |
| Judge | 저장된 문항별 입력·답변과 사람 판정 | 보고 기간, 연결·별도 범위, 단위 등의 판정이 사람과 일치하는지 비교한다. |

## 비교, 재채점 및 실행 추적

- SFT 전후 효과를 측정하는 최종 RAG 비교는 문항당 검색을 한 번 실행해 모델에 실제로 전달하는 지문과 순서를 확정한 뒤(`scripts/prepare_rag_eval.py build-inputs`), 기본 모델과 SFT 모델이 그 입력을 함께 사용한다. 모델 입력에 포함된 문서 제목 헤더(`문서 제목: ...`)는 `predictions.jsonl`의 `contexts[i]["text"]`에도 동일하게 포함해 Judge와 모델의 관측 입력을 일치시킨다.
- RAG 평가 해석 시 공식 전체 분모 점수 외에 `score.json`/`comparison.json`의 `rag_breakdown`(회수율 · 근거충분 독해율 · 근거부족 무환각 기권율)과 `clean_subset`(원천 헤더 절단 불능 문항 제외 집계)을 함께 확인해 검색 한계와 독해·환각 억제 효과를 분리 판독한다.
- Judge 모델이나 채점 기준이 바뀌면 저장한 기준·후보 답변을 모두 새 설정으로 다시 채점한다.
- 실행 ID마다 아래 메타데이터를 연결한다:
  - 코드 커밋, 데이터·문항 목록 버전 및 ID 해시
  - 색인·검색 설정과 문맥 조립·프롬프트·생성 설정
  - 기본 모델 리비전, 사용한 SFT 어댑터 버전, Judge 모델·리비전 및 채점 기준 버전
- Langfuse에 실험을 기록할 때는 **Dataset(고정 문항 집합) → Experiment Run(설정/체크포인트 1개) → Trace(문항 처리 1건)** 계층을 사용하며, 점수는 `findart_grade`, `findart_coverage`, `findart_grounding` 이름과 채점 버전을 `trace_id`에 연결한다. ([Langfuse Score SDK](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk))
