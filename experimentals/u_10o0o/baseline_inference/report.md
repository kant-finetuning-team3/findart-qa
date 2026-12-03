# FinDart 공통 Test에서 init과 최종 baseline 평가

문항별 실행 기록은 [실험 근거 ZIP](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/personal-baseline-evidence-20261203-v1.zip)에서 받을 수 있다. 압축을 저장소 루트에 풀면 본문에 적힌 경로로 열 수 있다.

[baseline.ipynb](baseline.ipynb)는 최초 설정 `init`으로 수업 후보 1,299개에 답한다. 개인 Dev에서 채택한 최종 설정은 [팀 공통 Test 200문항](../../../configs/evaluation/v1/sets/test-200.json)에 한 번 적용한다. 두 설정의 점수는 같은 200문항에서 비교한다. 모델에는 질문과 지정된 공시 지문을 준다. 공통 채점기의 이 실행 모드는 `oracle`이다.

## 현재 사용 중인 init 판정 · v1 (2026-12-03)

이 개인 실험의 공통 Test 200문항 기준선은 **완전 충족 128건(64.0%), 부분 충족 26건, 미흡 43건, 보류 3건**이다. 이후 같은 init 실행과 공통 패널을 비교할 때는 [고정 점수 파일](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/init-adjudicated-200-v1.score.json)을 그대로 읽는다. 프로토콜·질문 ID·응답이 같은 경우에 적용한다.

Codex가 기존 자동 판정과 블라인드 재채점의 등급이 달랐던 36문항 및 두 번 모두 보류였던 11문항을 질문·답변·공시 지문으로 직접 검토했다. 36문항 중 11건은 최초 등급, 22건은 블라인드 재채점 등급, 3건은 양쪽과 다른 등급을 채택했다. 공통 보류 11건은 모두 등급을 결정했다. 같은 등급에서 세부 판정 차이 또는 기존 오류 제보가 있던 34건은 근거를 점검해 등급을 유지했고, 나머지 119건은 두 채점의 일치 판정을 승계했다. 팀 공통 채점표와 두 자동 채점본은 원래 기록으로 남아 있다. 고정 파일의 `questions[].grade`가 유효 등급이며, `auto`는 당시 블라인드 자동 판정, `adjudication`은 이번 AI 검토 이력이다.

보류로 고정한 문항은 9317(조회할 계약의 만기 조건 미지정), 12239(보고의무 발생일 매도 전·후 잔고), 13618(세 열별 합계와 열 간 산술합의 해석)이다. 세 문항은 완전 충족률의 분모에 포함한다. 상세 결정마다 근거와 답변 해시를 남겼다. [200문항 판정과 공시 인용](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/init-adjudication-v1.decisions.json) · 입력·출력 SHA-256과 기준 버전 (`data/evaluation/final-test-200-20261203/init-adjudication-v1/manifest.json`)

최종 설정도 같은 기준으로 검토한 결과는 아래에 기록했다. 튜닝 답변의 기존 블라인드 채점(완전 충족 116건)과 고정 init을 대조한 중간 기록도 보존했다. 이전 비교 (`data/evaluation/final-test-200-20261203/init-adjudication-v1/comparison.json`)

저장소 루트에서 다음 명령으로 고정 파일의 SHA-256을 확인할 수 있다. 기준을 다시 정정할 때는 기존 버전과 해시를 남기고 새 버전을 발행한다.

```bash
echo 'c93505ef41e29d974681a4677aab53642cc491707d5a9f3e487020b4b6224dc2  data/experiments/baseline_a_test_31f9a5a623414d40/test-200.score.json' | sha256sum --check
```

## 튜닝 답변 재채점과 고정 init 비교 (2026-12-03)

같은 질문·지문·채점표로 저장된 Test 답변 200쌍을 대조했다. 프롬프트가 같은 두 실행에서 init은 temperature 0.7·top-p 0.8, 튜닝은 0.3·0.95였다. 답변 원문까지 동일한 60문항에는 고정 init 판정을 적용했고, 답변이 달라진 140문항은 Codex가 질문의 요구와 공시 원문을 대조했다. 보류 3건을 포함해 분모는 양쪽 모두 200이다.

| 유효 판정 | 고정 init v1 | 튜닝 v1 |
|---|---:|---:|
| 완전 충족 | 128 (64.0%) | 126 (63.0%) |
| 부분 충족 | 26 | 25 |
| 미흡 | 43 | 46 |
| 보류 | 3 | 3 |

튜닝 답변의 등급이 오른 문항은 14개, 내려간 문항은 16개, 같은 등급을 받은 문항은 167개였다. 나머지 3개(9317, 12239, 13618)는 양쪽 모두 보류다. 양쪽 모두 완전 충족한 문항은 116개, 튜닝만 완전 충족한 문항은 10개, init만 완전 충족한 문항은 12개다. 이 Test에서 튜닝의 완전 충족률은 init보다 1.0%p 낮았다.

- 9387번은 두 답변 모두 파생상품자산 증가액 245,906백만원을 맞혔다. init은 중간 설명에서 비교 연도를 거꾸로 썼고 튜닝 답변은 방향까지 맞혀 부분 충족에서 완전 충족으로 올랐다.
- 10043번은 튜닝 답변이 두 반기의 순손실을 맞게 옮겼지만 확대액을 4,373백만원으로 잘못 계산했다. 실제 차이는 3,373백만원으로, init의 완전 충족에서 미흡으로 내려갔다.

기존 블라인드 채점과 이번 검토의 유효 등급은 튜닝 24문항에서 달랐다. 같은 튜닝 답변에서 완전 충족은 116건에서 126건으로, 보류는 20건에서 3건으로 바뀌었다. 각 점수 파일의 `questions[].grade`가 이 비교에 사용한 유효 등급이다. [튜닝 점수](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/tuned-adjudicated-200-v1.score.json) · [문항별 판정·공시 인용](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/tuned-adjudication-v1.decisions.json) · [공식 비교 결과](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/init-vs-tuned-adjudicated-v1.json) · 입출력 SHA-256 및 등급 변화 문항 ID (`data/evaluation/final-test-200-20261203/final-adjudication-v1/manifest.json`)

## 처음 실행

1. VS Code에서 [Test 노트북](baseline.ipynb)을 열고 **커널 선택 → Colab → L4**를 선택한다. 첫 실행은 `FINAL_BASELINE_FILE = None`이다. 긴 생성에 Drive를 사용할 경우 실행 전 `SAVE_TO_DRIVE = True`로 둔다.
2. **모두 실행**한다. `!pip`로 이전 L4 실험과 같은 패키지를 설치한다. 커널 재시작 안내가 뜨면 재시작한 뒤 위에서부터 실행한다. `/content/data/prepared/`에 `qa_test_candidates.jsonl`과 `rag_documents.jsonl`이 있으면 사용하고, 새 런타임에서는 노트북에 포함한 [전처리 스크립트](../../../scripts/prepare_findart.py)가 고정 버전 데이터를 준비한다.
3. 데이터 셀의 `test 풀 1,299개 중 1,299문항 | init`을 확인한다. 공개 데이터에서 재현한 전체 질문 ID를 대조한 뒤 각 문항에 한 번 답한다. 이미 생성된 성공 응답은 이어서 쓴다.
4. 마지막 셀에 출력된 ZIP을 WSL 레포의 `data/experiments/` 아래에 푼다. `run_settings.json`에는 모델·질문 ID·프롬프트·생성 설정이, `predictions.jsonl`에는 답변과 상태가 들어간다.

## Test baseline 점수 저장

위에서 고정한 실행의 init 채점은 완료됐다. 이 실행을 비교할 때는 아래 비교 명령으로 바로 진행한다. 별도의 신규 실행을 처음 채점할 때는 내보내기 셀에서 아직 실행하지 않은 문항이 0개인지 확인한 뒤 WSL에서 채점한다. 빈 응답이나 실행 실패도 평가 분모에 남긴다. 아래의 `RUN`은 ZIP을 푼 실제 폴더다. 팀이 질문·공시 원문으로 확정한 Test 채점표와 [공통 Judge 설정](../../../docs/judge.md#저장한-답을-비교하는-순서)을 사용한다. `select-key`로 공통 200문항 키를 한 번 준비한다. `check-key` 결과의 split이 test이고 문항 수가 200인지 확인한다. 이미 추출한 같은 키는 그대로 사용한다.

```bash
RUN='data/experiments/baseline_a_test_실행해시'
KEY='data/evaluation/test-200-key.v1.json'
python3 scripts/evaluate.py select-key --split test --ids configs/evaluation/v1/sets/test-200.json --out "$KEY"
python3 scripts/evaluate.py check-key --key "$KEY"
python3 scripts/evaluate.py prepare --mode oracle --key "$KEY" --predictions "$RUN/predictions.jsonl" --out "$RUN/test-200.packet.json"
python3 scripts/evaluate.py judge --packet "$RUN/test-200.packet.json" --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" --out "$RUN/test-200.judge.json"
python3 scripts/evaluate.py score --packet "$RUN/test-200.packet.json" --reviews "$RUN/test-200.judge.json" --out "$RUN/test-200.score.json"
```

튜닝과 채택은 [개인 Dev 노트북](../dev_tuning/dev_tuning.ipynb)에서 얻은 증거로 진행한다. 개인 Dev에서 마지막으로 채택한 `run_settings.json`을 `final_baseline.json` 이름으로 Colab에 올리고, 이 Test 노트북 설정 셀에서 `FINAL_BASELINE_FILE = Path("/content/final_baseline.json")`을 지정한다. 프롬프트와 생성 파라미터는 이 파일에서 가져오고 데이터 셀이 `test 풀 1,299개 중 200문항 | final`을 출력한다. 마지막까지 init을 채택했다면 기존 init 응답에서 산출한 200문항 점수를 사용한다.

최종 설정이 달라졌으면 출력에 `final`이 표시된다. 최종 ZIP의 `selected_dev_run.json`에는 실제로 채택한 Dev 실행 ID와 설정이 담긴다. 그 실행 폴더를 위 `RUN`에 지정해 같은 Test 키와 Judge로 한 번 채점한다. 사람 판정을 포함할 때도 양쪽에 같은 검토 패널을 적용한다. 실제 두 점수 파일을 지정해 미리 계산한 init과 최종 baseline을 비교한다.

```bash
INIT_RUN='data/experiments/baseline_a_test_31f9a5a623414d40'
FINAL_RUN='data/experiments/final_test_c4e5a69c856c807c'
python3 scripts/evaluate.py compare --base "$INIT_RUN/test-200.score.json" --candidate "$FINAL_RUN/test-200.score.json" --scope sft --out "$FINAL_RUN/vs_init.json"
```

<a id="고정한-팀-baseline"></a>

## 고정 설정 init

- Qwen3-14B의 `unsloth/Qwen3-14B-unsloth-bnb-4bit`, 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed`를 L4에 로드한다. NF4 가중치, BF16 연산, 한 번에 한 문항이다.
- 원본 A는 “제공된 공시 지문에 근거해 답하고, 수치와 단위를 정확히 표시하세요.”다. thinking 끔, 전체 8,192·최대 생성 1,024토큰, sampling 켬, temperature 0.7, top-p 0.8, top-k 20, 문항별 시드 `42 + question_id`다. [기존 설정](../base_model_call/config.yaml)
- 기존 기본값으로 실행한 Test init은 같은 실행 ID와 체크포인트를 사용한다. 기본 결과는 `/content/findart_runs/`, Drive 결과는 `내 드라이브/findart-qa/data/experiments/`다. 런타임 교체 시에는 같은 Drive를 쓰거나 ZIP을 원래 위치에 복원한다.

## 공통 Test 200문항 적용 · 2026-12-03

시드 42로 동결한 200개는 9개 회사, 원본 공시 ID 85개, 고유 지문 90개에 걸쳐 있다. Train/Dev와 겹치는 질문 ID와 지문은 각각 0개였다. 준비된 `qa_test_200.jsonl`의 200행을 수업 후보의 같은 ID 행과 바이트 단위로 대조했다. [선정 규약](../../../docs/evaluation.md#데이터-분할과-근거)

실제 데이터와 로컬 모의 생성기로 init 1,299문항과 최종 후보 200문항을 각각 생성하고 같은 실행을 재개했다. 재개 시 신규 호출은 양쪽 모두 0건이었다. 공통 채점표에서 200개 기준을 추출해 실제 `prepare`, `score`, `compare` 명령에 모의 응답과 모의 판정을 전달했고, 최종 비교의 질문 ID 200개가 동결 목록과 일치했다.

## 이전 전수 비교 검증 · 2026-12-02

실제 데이터와 로컬 Jupyter 모의 생성기로 init 1,299건을 실행했다. 기존 init과 동일한 실행 ID를 사용했고, 현재 baseline으로 채택한 Dev 설정 한 개만 같은 Test 1,299문항으로 전달됐다. 기존 init 응답을 바이트 단위로 대조했다. 완료한 최종 실행을 다시 열었을 때 신규 호출은 0건이었다. 일부만 포함한 Test 파일과 변경된 Dev 실행 기록은 모델 로드 전에 거부했다. 이 검증에는 실제 GPU 모델 답변이나 실제 평가 점수가 포함되지 않는다.

## 이전 버전 세팅 검증 · 2026-12-02

WSL에서 Jupyter 커널을 새로 띄워 실제 FinDart 데이터와 모의 생성기로 확인했다. 두 번째 문항에서 의도적으로 멈춘 후 다시 실행했을 때 첫 번째 응답 파일이 바이트 단위로 보존됐고, 남은 19개만 생성했다. 완료 후 다시 실행하자 생성 호출은 0회였고 JSONL은 동일했다. 공통 채점기의 실제 57문항 보정용 채점표에 연결해 이번 20건의 지정 지문과 답변 해시가 일치하는 것도 확인했다.

별도 임시 폴더에서 원본 스냅숏으로 전처리한 세 파일은 레포에 준비된 데이터와 해시가 같았다. 지정 Test ID 선택, 전체 후보 1,299개 선택, Dev ID 혼입 거부, 입력 초과·빈 응답의 내보내기도 확인했다. 고정 패키지 세 개는 Python 3.12에서 함께 설치 가능한 것으로 해석됐다. 이번 기록은 노트북 세팅 검증이며, Colab L4의 실제 모델 답변과 점수는 다음 실행에서 기록한다.

공통 Test를 기본값으로 바꾼 뒤 새 Jupyter 커널에서 설정을 건드리지 않고 다시 검증했다. 데이터 파일과 작성 중인 Test 채점표 초안의 1,299개 질문 ID·지정 문서 ID가 모두 일치했고 Train/Dev와 겹치는 질문 ID는 0개였다. 모의 생성기로 Test 1,299개만 순서대로 생성·저장했고, 새 커널에서 다시 실행한 결과 신규 호출은 0건이었다. 개인 Dev 20개와 Test ID 부분집합도 명시적으로 선택해 확인했다.

## L4 baseline 생성 속도 검토

2026-12-02 19:05 KST에 VS Code에서 Test init 1,299문항 중 250번째의 완료를 확인했다. 실행 ID는 `baseline_a_test_81b3e5e0552b1bf4`다. 프롬프트 A로 문항별 시드를 설정하고 `model.generate()`를 한 번씩 호출한다. Unsloth 추론 모드와 `torch.inference_mode()`가 적용되어 있고 응답은 문항마다 Colab 로컬 디스크에 저장한다. 입력과 답변 예산은 이번 Test 전체에서 충분하다. [노트북](baseline.ipynb) · [입력 토큰 실측](../dev_tuning/report.md#지문-수에-따른-입력-토큰-측정)

이전 L4 파일럿은 같은 모델·샘플링 설정으로 Train/Dev 48문항을 돌렸다. 길이가 비슷한 입력을 왼쪽 패딩으로 묶고 각 문항에 GPU 난수 생성기를 배정했다. 아래 시간은 입력 준비부터 답변 디코딩까지이며 모델 로드·워밍업·채점은 제외했다. [파일럿 측정 기록](../base_sft_cycle/gpu_pilot/report.md#l4-실측) · [측정 코드](../base_sft_cycle/gpu_pilot/pilot.py)

| 한 번에 생성한 문항 | 48문항 생성 시간 | 시간당 문항 | 최대 GPU 할당 메모리 |
| ---: | ---: | ---: | ---: |
| 1 | 452.5초 | 382 | 12.10 GiB |
| 2 | 413.5초 | 418 | 13.93 GiB |
| 4 | 379.5초 | 455 | 17.39 GiB |

배치 4는 배치 1보다 시간이 16.1% 짧았다. 파일럿은 프롬프트 D를 사용했고 두 조건의 실제 출력도 각각 7,649토큰과 7,964토큰이었다. 이 처리량을 Test 1,299개에 그대로 적용한 가정값은 배치 1 약 3시간 24분, 배치 4 약 2시간 51분이다. 전부 다시 생성한다면 약 210문항을 마친 시점부터는 남은 문항을 배치 1로 끝내는 편이 빠르다. 별도 설정 시간도 제외한 계산이다.

두 배치의 원응답을 질문 ID로 연결했다. 시드와 지문 해시는 48개 모두 같았고, 답변 해시와 생성 토큰 해시가 일치한 문항은 29/48개였다. 19개의 답변이 달라졌고, 별도로 원문 대조한 8개 중 완전 충족은 두 배치 모두 4개였다. 이 결과를 근거로 이번 init은 배치 1로 마치는 것을 권한다. 다음 Dev 실험에서는 고정한 프롬프트 A와 같은 질문으로 배치 1·4의 처리량, 최대 GPU 메모리, 답변 변화와 공통 루브릭 점수를 대조한다. 배치 4를 정식으로 채택하는 경우 init과 튜닝 후보 모두 같은 실행 조건에서 비교한다.

또 다른 속도 실험 후보는 같은 공시 지문의 입력 계산을 재사용하는 것이다. Test 1,299문항의 고유 지정 지문은 138개이고, 질문 ID 순서로 이어지는 1,298쌍 중 1,139쌍이 같은 지문을 사용한다. 고정 프롬프트에서 질문 앞까지의 토큰을 지문별 한 번씩만 계산한다고 가정하면 전체 입력 3,488,725토큰 중 3,057,408개(87.6%)의 중복 처리를 피할 수 있다. 이 수치는 입력에만 해당한다. 실제 전체 속도 개선 폭은 출력 생성 시간을 포함한 별도 측정으로 판단한다. [vLLM의 입력 접두사 캐시 설명](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

## 공통 Test init 중간 백업 · 2026-12-02

20시 45분 17초(KST)에 L4에서 생성한 1,299문항 중 715개의 응답을 WSL에 저장했다. 모두 `ok`였고 마지막 질문 ID는 `9282`였다. 이 시점의 잔여 문항은 584개였다. `ok`는 답변 생성 상태다. 채점은 별도로 진행한다.

문항별 답변 해시와 입력 자료 해시를 대조하고 ZIP 무결성을 확인했다. 압축 파일에는 실행 설정, 문항별 응답 파일, 질문 ID 순서로 합친 JSONL이 들어 있다. 같은 실행의 Colab 로그에서 백업 후 20시 46분에 719번째 응답 완료를 확인했다. WSL 답변 JSONL (`data/experiments/baseline_a_test_81b3e5e0552b1bf4/predictions.jsonl`) · WSL 복구용 ZIP (`data/experiments/baseline_a_test_81b3e5e0552b1bf4_partial_715_20261202_204517.zip`)

## L4 응답에 이어 A100에서 공통 Test 재개

L4의 마지막 실행 로그는 726개의 성공을 기록했다. WSL에서 검증한 원응답은 715개다. A100에서는 복구한 L4 성공 응답을 문항 ID로 재사용하고 나머지만 같은 모델 리비전·프롬프트·시드로 생성한다. 원래 L4 응답과 실행 설정을 보존하고, 합산 결과에서 각 답변의 생성 GPU를 구분한다. 기존 L4 실행과 최종 평가의 경로는 유지한다.

### A100 재개 노트북 사용

이번 실행 노트북 (`data/experiments/a100_resume/session-x8s219uj/a100_resume.ipynb`)에는 검증한 L4 백업이 포함되어 있다. Colab A100 커널을 연결해 **모두 실행**하면 문항별로 기존 성공 응답을 확인하고 남은 문항을 생성한다. 같은 A100 런타임에서 다시 실행하면 그동안 성공한 A100 문항도 건너뛴다. 새 런타임에서 이 노트북만 열면 내장한 L4 백업 시점으로 돌아가므로, A100에서 만든 응답을 보관하려면 결과 ZIP도 내려받는다.

다른 L4 init 백업으로 실행 노트북을 다시 만들 때는 WSL 레포 루트에서 다음 명령을 쓴다. [생성 스크립트](prepare_a100_resume.py)는 개인 실험의 [기준 노트북](baseline.ipynb)에서 프롬프트, 모델 로드, 생성과 내보내기 셀을 가져온다. 답변이 담긴 실행 노트북은 로컬 `data/experiments/a100_resume/`에 생성한다.

```bash
python3 experimentals/u_10o0o/baseline_inference/prepare_a100_resume.py \
  data/experiments/baseline_a_test_81b3e5e0552b1bf4_partial_715_20261202_204517.zip
```

결과의 `predictions.jsonl`에는 문항마다 `source_gpu`와 `source_run`이 있다. 최종 ZIP에는 A100의 `run_settings.json`과 L4의 `l4_run_settings.json`이 함께 들어간다. 채점에는 합산한 JSONL을 사용한다. 정확도와 속도를 해석할 때는 L4와 A100을 함께 사용한 실행으로 기록한다.

**A100 실측 재개 · 2026-12-02 22:46 KST.** NVIDIA A100-SXM4-40GB에서 L4 응답 715개를 가져왔고, 첫 신규 성공은 전체 716번째 질문 ID `9283`이었다. 확인 시점에는 전체 719/1,299번째(ID `9308`)까지 생성했다. 실행 ID는 `baseline_a_test_31f9a5a623414d40`다. L4 중단 로그에만 남은 11개 문항도 A100 재생성 대상에 포함했다. 기존 715개의 답변·시드·해시 보존, 중단 행 재시도, 두 GPU의 결과 내보내기를 로컬에서 재현했다. 자체 검토 후 저장소 단위 테스트 18개가 통과했다.

**A100 배치 1의 초기 속도 · 22:50:36 KST.** 22:46:51의 719개에서 757개 완료까지 38문항을 처리했다. 노트북 출력 시각 기준 문항당 약 5.9초였다. 같은 속도라면 답변 생성 종료는 23:44 전후로 추정한다. A100의 배치 4는 미측정이다. [L4 배치별 생성 시간과 응답 비교](#l4-baseline-생성-속도-검토)에서 배치 4는 48문항의 시간을 16.1% 줄였고, 단건과 답변이 달라진 문항은 19개였다.

## A100 배치 4 전환

A100 단건 생성이 진행되는 동안 배치 4 실행을 준비한다. 전환 시점에 저장된 L4·A100 단건 성공 행은 원문과 출처를 보존하고, 누락된 문항만 같은 모델과 프롬프트·문항별 시드로 배치 처리한다. 생성에 사용한 배치 크기와 실제 전환 시점은 결과와 함께 기록한다.

**배치 4 실측 전환 · 2026-12-02 23:01 KST.** A100 단건 셀을 중단한 뒤 같은 커널의 모델·토크나이저로 [배치 4 노트북](a100_batch4.ipynb)을 시작했다. 단건 중단과 배치 인수 로그 시각은 각각 23:01:46과 23:01:47이었다. L4 단건 715개와 A100 단건 162개, 합계 877개를 인계했고 미완료 422개를 배치 대상으로 삼았다. 첫 배치 ID 10127·10128·10129·10130의 답변 4개가 모두 저장됐으며 첫 배치 생성에 46.2초가 걸렸다. 실행 ID는 `baseline_a_test_29be3dba0c34cf54`다.

질문 ID 순서로 첫 네 미완료 문항을 처리한 뒤 입력 문자 길이가 비슷한 문항을 묶는다. 채점 파일은 공식 질문 ID 순으로 내보낸다. 문항별 `source_gpu`, `source_run`, `source_batch_size`를 보존하고 배치 4 응답에 실제 배치 구성·소요 시간을 기록한다. 같은 A100 커널에서 다시 실행하면 성공 응답을 건너뛴다. 자체 검증에서 중단 문항 재시도, 마지막 4개 미만 처리, 재실행 중복 방지, 원본 보존, 합산 ZIP의 무결성과 문항 순서를 확인했다. 저장소 단위 테스트 18개가 통과했다.

## 고정 설정의 최종 Test 200문항 · 2026-12-03

A100에서 Dev 실행 `dev_98d1f54f6e00d886`의 프롬프트와 생성 설정을 고정해 공통 Test 200문항 생성을 시작했다. 최종 실행은 `final_test_c4e5a69c856c807c`이며, 같은 문항에 대한 기존 init 실행 `baseline_a_test_31f9a5a623414d40`의 답을 비교 기준으로 사용한다. 문항별 비교는 X/Y 순서를 무작위로 섞어 같은 Sol 6.2 xhigh 평가자 4명에게 나누었다. 시작 설정과 평가 프로토콜 (`data/evaluation/final-test-200-20261203/start.json`)

### 당시 생성 및 블라인드 채점 결과 (init 고정 전)

2026년 12월 3일 11:19~11:36 KST에 A100 40GB에서 고정 설정으로 공통 Test 200문항 모두 응답했다. 저장된 init 답변에서 동일한 200개를 골랐다. 양쪽의 질문 ID, 실제 지문 해시, 모델 리비전, 생성 코드와 문항별 시드를 대조했다. 시스템 프롬프트는 원본 그대로이며 최종 설정에서 temperature가 0.7에서 0.3으로, top-p가 0.8에서 0.95로 바뀌었다. thinking 끔, top-k 20, 최대 출력 1,024토큰, 전체 예산 8,192토큰, 생성 시드 기준 42는 같았다.

| 공통 Test 200문항 · 지정 지문 제공 | init (이번 블라인드 재채점) | 고정한 최종 설정 |
| --- | ---: | ---: |
| 완전 충족 | 121 (60.5%) | 116 (58.0%) |
| 부분 충족 | 22 | 24 |
| 미흡 | 38 | 40 |
| 보류 | 19 | 20 |
| 생성 실패 | 0 | 0 |
| 출력 토큰 | 48,704 | 47,295 |
| 출력 한도 도달 | 4 | 4 |

전체 200문항에서 완전 충족률은 2.5%p 낮아졌고 출력 토큰은 1,409개(2.9%) 줄었다. 같은 문항에서 등급이 오른 경우는 11건, 동일 155건, 하락 14건, 한쪽 이상 보류 20건이었다. 양쪽 모두 등급이 확정된 180문항 중 모두 완전 충족은 109건, init만 완전 충족은 11건, 최종 설정만 완전 충족은 7건이다. 5509번은 최종 답변이 두 이익의 차이에 충당금과 법인세가 모두 반영된다고 설명해 미흡에서 완전 충족으로 올랐다. 10043번은 순손실 확대액을 3,373백만원에서 4,373백만원으로 잘못 계산해 완전 충족에서 미흡으로 떨어졌다. 원본 문항과 전체 판단 사유는 문항별 비교 (`data/evaluation/final-test-200-20261203/paired-questions.json`)에 있다.

init 200건 중 114건은 L4, 86건은 A100에서 생성됐다. 양쪽 모두 A100인 86문항에서도 완전 충족은 46건에서 42건으로 줄었다. 최종 설정에서 기록한 문항별 생성 시간은 합계 1,040.7초다. 이번 Test에서 Dev의 품질 향상은 재현되지 않았다. 이 비교 결과를 추가 Test 튜닝에 사용하지 않았다.

같은 Sol 6.2 xhigh 평가자 4명이 문항별로 무작위 배치된 X/Y 답변을 각자 50쌍씩 채점했다. 팀 채점기에 400개 답변의 필수 사실 판정 680건을 넣었고, 답변 인용 610건과 실제 지문 인용 680건을 검증했다. 60쌍은 답변 원문도 같았고 같은 등급을 받았다. 두 버전 모두 200개 자동 판정이 저장됐다. 사람 사후 검토가 필요한 20쌍은 분모에 남겼다. 예를 들어 11297번의 1.26배와 126%는 수치 검증기가 자동으로 동치 판정하지 못했다. 검토 대상과 문항 분포 (`data/evaluation/final-test-200-20261203/comparison.json`) · 평가자가 기록한 채점표·지문 불일치 (`data/evaluation/final-test-200-20261203/key-observations.json`)

과거 저장된 init의 자동 점수는 완전 116·부분 20·미흡 36·보류 28이었다. 이번 블라인드 재채점과 36문항의 등급이 달랐다. 기존 기록은 보존하고, 같은 평가 절차로 두 설정을 비교한 위 표와 과거 init 점수를 고정한 별도 비교 (`data/evaluation/final-test-200-20261203/comparison.with-saved-init.json`)를 함께 남겼다.

실험 집계 (`data/evaluation/final-test-200-20261203/summary.json`) · 문항·시각·평가 파일 해시를 담은 배치별 로그 (`data/evaluation/final-test-200-20261203/run-log.json`) · 실행 셀과 실제 출력 (`data/evaluation/final-test-200-20261203/executed.ipynb`) · 최종 설정·답변·체크포인트 ZIP (`data/experiments/final_test_c4e5a69c856c807c.zip`) · 팀 채점기로 집계하는 코드 (`data/evaluation/final-test-200-20261203/compile_results.py`)
