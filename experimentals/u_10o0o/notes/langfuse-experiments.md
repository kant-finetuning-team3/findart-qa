# 개인 실험을 Langfuse에서 검토하는 방법 (초안)

2026-12-03 · `u_10o0o` 개인 실험에 적용할 제안이다. 목표는 Langfuse에서 문항 하나를 열어 실제 모델 입력, 공시 근거, 기대 답변, 설정별 출력, 판정 이유를 함께 읽는 것이다. 팀의 채점 기준과 결과 보관 위치는 [평가 규약](../../../docs/evaluation.md)과 [팀 협업 규약](../../../docs/team-rules.md)을 따른다.

## 구성 단위

팀에서 접근을 제한한 Langfuse 프로젝트 하나를 사용한다. **Dataset은 함께 평가할 문항 집합**, **Experiment Run은 그 집합에 적용한 모델·프롬프트·체크포인트 한 가지**, **Trace는 그 실행에서 문항을 한 번 처리한 기록**으로 둔다. 예를 들어 고정 Dev 31개를 한 Dataset에 올리고 P0·1에폭·2에폭을 세 Run으로 연결하면, Compare에서 31개 행마다 답변 세 개를 나란히 읽을 수 있다. [Langfuse 실험 데이터 모델](https://langfuse.com/docs/evaluation/experiments/data-model) · [실험 비교 화면](https://langfuse.com/docs/evaluation/experiments/compare-experiments)

| 실험 | Dataset과 Run 구성 | 검토할 항목 |
|---|---|---|
| 베이스 모델 호출, 프롬프트·디코딩 튜닝 | 같은 Dev 표본에 `init`, 개인 후보, 팀 P0를 각각 Run으로 둔다. 무작위 Dev는 선정 시드와 정렬된 문항 ID 목록의 해시를 남긴다. | 같은 문항의 실제 메시지, 샘플링 설정·생성 시드, 출력, 등급 변화. 문항이 다른 라운드는 각각의 표본으로 집계한다. |
| 원문·증강 오류 재현 | 원문 후보 58개와 증강 후보 20개를 별도 Dataset으로 둔다. 같은 증강 질문의 과거 샘플링과 P0 greedy는 같은 문항에 대한 다른 Run이다. | 목표 오류, 실제 오류, 재현 여부와 이유. 증강 20개는 P0에서 재현 9개·미재현 10개·보류 1개였다. 재현 9개는 원문 47개에 더해 준비한 Train 56개 입력에 표시한다. 첫 SFT가 실제 학습한 수는 원문 47개다. |
| SFT 학습 자료와 학습 점검 | Train 버전마다 실제 학습에 사용한 모범답안과 근거를 보관한다. 첫 실행의 `train.json`에서 `answer`로 저장한 값을 화면의 `teacher_answer`로 표시한다. 정답을 숨기고 같은 Train 문항을 다시 풀리는 점검은 별도 Run으로 둔다. | 실제 학습한 정답, 수정 전후 차이, Train 재생성 결과. 학습 loss·업데이트 수·학습 정답 토큰 수와 어댑터 해시는 학습 실행에 연결한다. 가중치와 step 로그는 WSL 보관본을 참조한다. |
| SFT 효과 평가 | 기존 오류 진단 Dev 31개와 사전 동결한 일반 Dev 66개는 별도 Dataset으로 둔다. 각 Dataset 안에서 무학습 P0와 체크포인트를 비교한다. | 완전 충족·부분 충족·미흡·보류, 기존 정답 유지, 표적 오류 교정. 일반 Dev와 진단 Dev의 분모를 각각 표시한다. |
| RAG·회사명 해석·검색 | 고정 질의에 검색 방식별 Run을 둔다. 멀티턴은 대화 ID와 턴 번호를 보존한다. 최종 QA는 정답 지문을 주는 Oracle과 실제 검색을 쓰는 RAG를 구분한다. | 회사 해석, 검색 순위·문서 ID, 조립 후 실제 전달한 표·본문, 생성 답변. 검색만 수행한 실행은 정답 문서 순위나 MRR@k 등 실제 측정 지표를 기록한다. |
| 공통 Test | 기존 기준선과 팀이 확정한 최종 평가 세트를 해당 문항 목록·버전으로 식별한다. 개인 후보는 Dev로 결정한 후 팀 규약에 따라 비교한다. | 동결한 `init`의 답변·판정 출처와 최종 후보 결과. 기존 Test 200과 SFT 가이드의 최종 Test 200은 별도 집계한다. [SFT 실험 가이드](../../../docs/sft-experiment-guide.md) |

## 문항을 열었을 때 보여 줄 내용

| 화면 위치 | 넣을 값 |
|---|---|
| Dataset item의 Input | 원래 질문과 실행에 필요한 공통 입력. Oracle은 고정 공시와 출처, RAG는 질의와 필요한 대화 이력을 기록한다. |
| Expected output | Dev는 공식 키의 필수 사실, 허용 단위·반올림, 근거 행과 판정 메모를 담는다. Train 검토 화면은 실제로 학습한 `teacher_answer`와 정답 출처를 보여 준다. 추론 함수에는 모델이 받아야 할 입력 필드만 전달한다. |
| Trace의 Generation | 실행 시점의 `system`·`user` 메시지 전문, 제목·공시·질문 순서, 모델·리비전·어댑터, 채팅 템플릿·thinking·디코딩 설정, 출력 전문, 종료 사유와 기록된 토큰 수. RAG에서는 검색 후보와 최종 입력의 순서·잘린 본문을 각각 관찰할 수 있게 한다. |
| Score와 Comment | 등급과 한 문장 판정 이유, 판단에 사용한 근거, 판정 출처와 버전. 자동 Judge, Codex 직접 판정, 사람의 사후 정정을 식별한다. 사후 정정은 원래 판정과 함께 남긴다. |

### 실제 예시 · 고정 Dev 10421번

질문은 전기말 대비 당반기말 특수관계자 채무 합계가 어떻게 바뀌었는지, SK네트웍스의 변화까지 포함해 묻는다. 팀 채점 키의 기대 사실은 전체 **389,162 → 381,419백만원(7,743 감소)**, SK네트웍스 **140,120 → 147,561백만원(7,441 증가)**다. 아래는 WSL에 저장된 답변을 요약한 예시다. UI에서는 같은 행에서 답변 전문과 원래 공시 표를 열 수 있게 한다.

| 실행 | 실제 답변의 핵심 | 저장된 Codex 직접 판정과 이유 |
|---|---|---|
| 팀 P0 · 학습 전 | 전체 채무 감소를 맞히고 개별 회사는 특정하지 않았다. | **부분 충족** · SK네트웍스가 전체와 반대로 증가했다는 사실이 빠졌다. |
| 1에폭 | 전체 채무가 증가했고 SK네트웍스 채무가 감소했다고 답했다. | **미흡** · 두 증감 방향을 모두 뒤집었다. |
| 2에폭 | 전체 채무와 SK네트웍스 채무가 각각 7,743백만원, 7,441백만원 증가했다고 답했다. | **미흡** · 개별 회사의 변화는 맞혔지만 전체 채무의 방향을 뒤집었다. |

## 식별자와 채점 이력

- Dataset 이름 예시는 `u_10o0o/sft/dev-diagnostic-v3`다. 같은 세트의 비교에는 동일한 Langfuse Dataset 버전 시각, 로컬 ID 목록 해시와 채점 키 해시를 기록한다. Dataset item ID는 프로젝트 전체에서 고유하므로 Dataset 이름과 원문 `question_id` 또는 증강 `example_id`를 조합해 만든다. 원래 ID도 메타데이터에 보존한다. [Dataset 버전과 폴더](https://langfuse.com/docs/evaluation/experiments/datasets)
- 문항 메타데이터에는 Train/Dev/Test, 오류 유형 또는 정상 대조, 원문/증강, 공시 그룹, 증강의 부모 질문 ID를 남긴다. 유형별 성능과 정상 문항의 퇴행을 찾고 같은 공시에서 파생한 문항의 분할을 확인하는 데 쓴다.
- Run에는 원본 실행 ID, 체크포인트, Git 커밋, 프롬프트 버전·해시, 생성 설정, 데이터·분할 버전을 기록한다. 같은 입력을 여러 시드로 돌린 실험은 시드별 Run으로 묶어 문항당 출력 하나씩을 비교한다. 기존 채점기의 `request_id`는 키와 답변에도 의존하므로, 생성의 `trace_id`와 각각 보관한다. SFT 기준 실행의 모델과 설정은 [팀 P0 설정](../../../configs/sft-baseline/v1.json)을 참조한다.
- 기존 RAG 스크립트의 점수 이름은 `findart_grade`, `findart_coverage`, `findart_grounding`이다. 이 초안에서는 코덱스 직접 판정을 `findart_grade_direct`, 질문이 요구한 범위를 따로 검토한 판정을 `findart_grade_question_scope`, 증강 재현 판정을 `findart_target_reproduced`로 구분한다. 점수에는 Judge 모델·리비전 또는 직접 검토 주체, 키·정책·Judge 프롬프트 해시와 채점 버전을 연결한다.
- 미채점, 판정 보류, 생성 실패는 각각 상태를 보존한다. 판정 없는 항목에는 임의의 0점을 넣지 않는다. 비교할 때는 판정 출처와 버전을 고정하고 전체 문항 수·판정 완료 수·보류 수도 표시한다. 공통 점수의 분모·등급 판정은 [팀 채점기](../../../docs/judge.md)를 따른다.

## 첫 적용 — 저장된 고정 Dev 31문항

WSL 보관본은 `data/experiments/sft_p0_v1/findart-sft-20261203T081044118517Z/`(이관 전 구 경로)에 있다. 세 체크포인트에 같은 31개 ID가 있고, 채점 입력 93개의 `trace_id`는 모두 비어 있다. 다음 순서는 **WSL 게시기를 구현할 때 사용할 절차**다.

1. WSL 게시 환경에 팀 프로젝트의 `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`를 설정하고 서버와 호환되는 Python SDK 버전을 고정한다. 키 값은 비밀 관리 위치에서 읽는다. Colab은 추론·학습 결과를 저장하며, WSL에서 백업을 확인한 뒤 게시한다. [공식 SDK 연결 설정](https://langfuse.com/docs/observability/sdk/overview)
2. `inputs.zip`의 `dev.json`에서 원본 메시지를 읽는다. `base.packet.json`에서 문항별 필수 사실과 근거를 읽어 Dataset 31개 항목을 구성하고 버전을 고정한다. `run.json`은 모델·학습 설정, 세 `*.jsonl`은 실제 답변, `direct_review_dev31.md`는 세 등급과 판정 이유의 출처다. 결합 키는 `question_id`다.
3. SDK의 `dataset.run_experiment(...)`에 **선택한 체크포인트의 저장 답변을 반환하는 함수**를 연결한다. 함수는 해당 문항의 실제 메시지와 답변을 Trace 안의 Generation에도 기록한다. 저장된 직접 판정은 그 Trace의 `findart_grade_direct`와 Comment에 연결한다. 세 Run에 같은 Dataset 버전을 쓰고, 이름에는 원본 실행 ID와 `base`·`epoch1`·`epoch2`를 붙인다. `backfill` 표시로 보관본에서 가져온 결과임을 밝힌다. 모델을 다시 호출할 필요가 없다. 원래 지연·비용·시각은 원본에 있는 값만 기록하고 게시 시간은 추론 지연에서 제외한다. [Experiments via SDK](https://langfuse.com/docs/evaluation/experiments/experiments-via-sdk)
4. WSL에 원본 실행·체크포인트·문항·시드와 응답 해시, 원격 Run·item·Trace ID, 전송한 점수 버전을 대응시킨다. 전송 완료가 불분명하면 원격 항목을 읽어 누락분을 확인한다. 이름이 같은 Run이나 Trace를 통째로 재전송하면 중복될 수 있다. 새 판정은 원래 답변의 Trace에 버전이 있는 Score로 추가한다. [Score 기록](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk) · [기록 재전송 시 동작](https://langfuse.com/faq/all/tracing-data-updates)
5. `Experiments → Compare`에서 P0를 기준으로 세 Run을 연다. 문항 31개, 실제 답변 93개, 각 Run의 보류 1개(595번), 10421번의 입력·근거·출력·판정이 WSL 자료와 일치하면 첫 게시를 검증한 것이다. 이후 원문 후보 58개는 `sft_original_v4_probe/predictions.jsonl`과 `sft_p0_v2/probe-assessments.json`의 답변·판정 이유를 연결한다. 증강 후보 20개는 `sft_rare_aug_p0_v1/assessments.jsonl`의 재현 여부를 연결한다. 일반 Dev 66개의 문항은 `sft_p0_v2/general-dev-frozen.json`에 고정되어 있으며 실제 실행별 답변이 생길 때 Run을 추가한다. 이 경로들은 WSL의 `data/experiments/`(이관 전 구 경로)를 기준으로 한다.

저장소에는 [RAG 실행용 trace·score 기록 예시](../../Riddlerio/rag-baseline-14b/langfuse_log.py)가 있다. 이 스크립트는 해당 RAG 로그 형식을 읽는다. 공통 [채점 CLI](../../../docs/train-dev-grading.md)는 예측에 있는 `trace_id`를 로컬 결과로 전달한다. 위 Dataset 생성, SFT 보관본 연결, 게시 상태 대조는 후속 구현 범위다.
