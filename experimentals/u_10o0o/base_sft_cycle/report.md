# Base 실행기 검증 기록

문항별 실행 기록은 [실험 근거 ZIP](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/personal-baseline-evidence-20261203-v1.zip)에서 받을 수 있다. 압축을 저장소 루트에 풀면 본문에 적힌 경로로 열 수 있다.

2026-12-02 · 실행 ID `base_cycle_smoke_v1` · 개인 실험 1단계

**Qwen3-14B 4비트로 새 문항 6개를 생성하고 모두 채점했다.** 두 문항을 저장한 뒤 중단하자 재개 시 네 문항만 생성했다. 완료 후 다시 실행하자 여섯 문항 모두 기존 답을 사용했다. 처음 두 답의 본문·생성 시각·해시가 중단 전과 재개 후에 같은지 확인했다. [실험 진행표](plan.md) · 시각별 작업 기록 (`data/experiments/base_cycle_smoke_v1/worklog.jsonl`) · 실행 이벤트 (`data/experiments/base_cycle_smoke_v1/events.jsonl`)

## 입력과 생성 조건

- 합산 후보 12,016개가 참조하는 767개 지문을 모두 확인했다. 같은 질문 ID와 정규화 후 같은 질문 문자열은 각각 0개다. 생성기에 전달한 값은 질문과 지정 지문이다. 공통 준비 스크립트가 기록한 별도 수업 Test 1,299개는 이번 추론에서 제외했다.
- 기존 프롬프트 비교에 쓰지 않은 6개를 골라 모델 출력 열람 전에 질문 유형과 필수 답안 요소를 적었다. 별도로 과거 D 답변 3개를 사용해 원화 배당금 합계, 이사 추천과 선임 결의의 구분, 백만원과 억원의 환산 오류에 등급을 적용해 보았다. [사전 기준](rubric_v1.json) · 과거 답변 대조 (`data/experiments/base_cycle_smoke_v1/calibration.json`)
- 체크포인트 `unsloth/Qwen3-14B-unsloth-bnb-4bit`, 모델 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed`, 4비트 가중치와 BF16 연산을 사용했다. 기존 프롬프트 D, thinking 끔, 총 8,192토큰, 응답 최대 1,024토큰, 배치 1, temperature 0.7, top-p 0.8, top-k 20, 시드 `42 + question_id`를 적용했다. 실제 설정과 버전 (`data/experiments/base_cycle_smoke_v1/run_settings.json`)
- Colab UI에서 L4를 요청했으나 실제 커널은 **NVIDIA A100-SXM4-40GB**를 보고했다. 당시 VS Code가 표시한 소비율은 8.16 CU/시간이었다. 런타임을 반환한 후 활성 세션 0개, 0.00 CU/시간을 확인했다. 재현용 노트북에는 패키지 설치 전에 실제 GPU를 검사하는 셀을 추가했다. 실제로 실행한 노트북 (`data/experiments/base_cycle_smoke_v1/colab_smoke.ipynb`) · [새 노트북 생성기](make_smoke_notebook.py)

## 문항별 판정

`codex_source_review_v1`은 Codex가 질문·지정 지문·사전 채점 기준을 대조해 내린 판정이다. 원데이터의 참고 답안은 보조로 조회했다. 각 판정에는 검토한 답의 SHA-256, 판단 이유, 공시 원문의 직접 근거, 주·보조 오류 태그, 기준 판본을 저장했다. 원응답 6건 (`data/experiments/base_cycle_smoke_v1/predictions.jsonl`) · 문항별 채점 6건 (`data/experiments/base_cycle_smoke_v1/grades.jsonl`)

| 질문 ID | 질문이 요구한 것 | 판정 | 확인한 내용 |
| --- | --- | --- | --- |
| 38 | HMM 두 사업부문의 매출 비중과 차이 | 미흡 · 단위·환산 오류 | 86.73%, 11.43%와 뺄셈의 숫자는 맞았다. 차이의 최종 표기는 75.30%였다. 이번 기준은 요청된 차이의 단위 75.30%p를 필수로 둔다. |
| 247 | MMT 선물환 회계 처리와 벌크 운임선도거래 손익 비교 | 부분 충족 · 요구 항목 누락 | MMT 회계 처리와 두 거래의 손실 120,137백만원·703백만원을 맞혔다. 벌크의 당기말 평가대상 계약이 없다는 설명이 빠졌다. |
| 414 | 하반기 BDI 최저 월과 수치 | 완전 충족 | 2024년 12월, 1,099를 모두 찾았다. |
| 535 | ROE와 부채비율의 변화 | 완전 충족 | ROE 1.8% → 8.3%, 부채비율 160% → 150%의 수치와 방향이 맞았다. |
| 566 | 기업설명회 결정일·개최일과 경과 일수 | 완전 충족 | 2026년 1월 9일에서 30일까지 경과 21일을 맞혔다. |
| 1240 | 등기 사외이사와 위원장 직무 | 완전 충족 | 네 명과 네 직무를 모두 올바르게 연결했다. |

합계는 **완전 충족 4, 부분 충족 1, 미흡 1**이다. 38번처럼 계산은 맞고 표기만 갈리는 사례는 전수 채점 전에 평가자 간 일치를 점검할 만한 사례다. 이 6개는 판정·저장 절차를 검증하기 위해 골랐다. 입력은 498~1,839토큰으로, 가장 긴 문항도 전체 후보의 중앙값인 2,406.5토큰보다 짧았다. GPU 선택과 전수 품질 추정에는 다음 48문항 파일럿을 사용한다.

## 중단·재개와 로그

| 단계 | 실제 결과 |
| --- | --- |
| 최초 호출 | 38·247번을 저장했다. 세 번째 문항인 414번의 생성 직전에 중단 이벤트를 기록했다. |
| 같은 설정으로 재개 | 414·535·566·1240번만 새로 생성했다. 기존 두 건을 건너뛰었고 생성 실패와 출력 한도 도달은 0건이었다. |
| 완료 후 재호출 | 신규 0건, 건너뜀 6건. 동일한 채점 기록을 다시 입력했을 때도 신규 0건이었다. |
| WSL 복원 | 2건 시점과 6건 시점의 SQLite 두 개를 각각 복원해 노트북 출력의 SHA-256, DB 무결성, 두 공통 문항의 전체 레코드를 비교했다. 체크포인트 디렉터리 (`data/experiments/base_cycle_smoke_checkpoints`) |

`cycle.sqlite3`가 문항별 완료 시점의 저장소다. `export_run`은 같은 DB 시점의 `run_settings.json`, `predictions.jsonl`, `grades.jsonl`, `events.jsonl`을 만든다. 실행 중 예외·빈 답·토큰 예산 초과는 이벤트로 남고 재시도할 수 있다. 채점은 저장된 답과 원문 근거를 확인한 뒤 한 번에 반영한다. 모델·입력·실행 코드·대상 ID가 달라지면 별도 실행 디렉터리를 사용한다. [실행기와 채점 저장 함수](base_cycle.py)

## 재현 방법

프로젝트 루트에서 실행한다. 아래 첫 명령은 기존 출력과 다른 경로에 검증 노트북을 만든다. VS Code에서 해당 파일을 열어 Colab 커널을 연결하고 **모두 실행**한 뒤 노트북을 저장한다. `--expect-gpu L4`가 기본값이며 기록된 장치에서 재현하려면 `--expect-gpu A100`을 지정한다. 실제 사용한 과거 노트북에는 이 장치 선확인 셀이 없었다.

~~~bash
python3 experimentals/u_10o0o/base_sft_cycle/make_smoke_notebook.py data/experiments/base_cycle_replay/check.ipynb --expect-gpu L4
python3 experimentals/u_10o0o/base_sft_cycle/restore_checkpoint.py data/experiments/base_cycle_replay/check.ipynb data/experiments/base_cycle_replay/base_cycle_smoke_v1
~~~

두 번째 명령은 완료 시점 DB를 복원한다. `--checkpoint partial`을 사용하면 2건 시점부터 확인할 수 있다. 출력 폴더 마지막 이름은 실행 ID와 같아야 한다. 채점이 추가된 DB가 이미 있으면 복원기가 기존 DB를 보호한다. [복원기](restore_checkpoint.py)

Colab의 `/content`는 VM에 귀속된다. 이번에는 **2건·6건 시점**을 노트북 출력으로 WSL에 보존했다. 전수 실행 때는 영구 저장 경로에 체크포인트를 주기적으로 내보내고 새 VM에서 복원하는 절차를 48문항 파일럿에서 확인한다. 같은 배치 실행은 `run_batch(..., question_ids=같은_ID목록)`로 재개한다. 전체 후보를 대상으로 할 때는 `question_ids`를 생략하고 `max_new`로 한 번에 처리할 수를 제한할 수 있다.

로컬 검증 명령은 다음과 같다. 별도 프로세스가 쓰기 도중 종료되는 경우, 동시 실행, 오래된 답에 대한 재채점, 원문 밖 근거, 다른 설정으로 재개, 체크포인트 손상·덮어쓰기, 실제 장치 불일치를 검사한다.

~~~bash
python3 -m unittest discover -s experimentals/u_10o0o/base_sft_cycle -p 'test_*.py' -v
~~~

WSL에서 회귀 테스트 9개와 Python 컴파일을 통과했다. 두 체크포인트의 무결성, 문항별 답·원문·판정 해시의 일치, 이벤트 18개의 순서, JSONL 재내보내기 결과를 검산했다. 코드와 채점은 Codex 자체 검토를 거쳤으며 독립 리뷰는 미실시다.

이 검증 후 같은 48문항으로 L4 배치 1·2·4를 측정했다. A100 비교는 생략했고 전수 생성 준비로 넘어간다. [48문항 측정 결과](gpu_pilot/report.md) · [현재 진행표](plan.md)
