# FinDart 개인 Dev에서 프롬프트와 생성 방식 비교

문항별 실행 기록은 [실험 근거 ZIP](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/personal-baseline-evidence-20261203-v1.zip)에서 받을 수 있다. 압축을 저장소 루트에 풀면 본문에 적힌 경로로 열 수 있다.

[dev_greedy.ipynb](dev_greedy.ipynb)는 이전에 사용한 개인 Dev 20문항에서 프롬프트 A와 D를 greedy로 실행한다. 같은 프롬프트의 샘플링 답을 재사용해 질문과 지문을 고정한 채 두 생성 방식을 비교한다. 팀의 [Test baseline](../baseline_inference/report.md#고정한-팀-baseline)은 별도 실행이다.

이 폴더는 과거 고정 20문항의 A/D 비교를 재현할 때 쓴다. 현재 개인 실험에서는 무작위 Dev 표본에서 init으로 시작해 채택한 설정을 다음 baseline으로 갱신한다. [현재 Dev 노트북](../dev_tuning/dev_tuning.ipynb) · [전체 실험 순서](../base_sft_cycle/plan.md#이번-팀-실험)

## Colab에서 실행

1. WSL의 dev20_inputs.json (`data/experiments/dev_decoding/dev20_inputs.json`)을 VS Code Colab 확장으로 `/content/`에 올린다. 준비된 `data/` 전체를 올렸다면 `/content/data/experiments/dev_decoding/dev20_inputs.json`을 자동으로 찾는다. 파일에는 실제 질문·지문 20개와 기존 샘플링 답변 40개, 이전 실행 설정이 들어 있다.
2. [노트북](dev_greedy.ipynb)을 열고 **커널 선택 → Colab → L4 → 모두 실행**한다. 첫 코드 셀이 입력을 확인하고 이전 L4 실험과 같은 Unsloth·Transformers·bitsandbytes 버전을 `!pip`로 설치한다. 커널 재시작 안내가 뜨면 재시작 후 위에서부터 실행한다.
3. 모델을 한 번 로드하면 A 20건, D 20건 순서로 생성한다. 기본 결과 위치는 `/content/findart_runs/`다. 런타임을 바꿔 이어가려면 실행 전 `SAVE_TO_DRIVE = True`로 설정하고 같은 Google Drive에서 재개한다. 문항마다 저장하며 동일 실행의 성공 응답은 건너뛴다.
4. 마지막에 출력되는 `dev_greedy_<실행 해시>.zip`을 받아 WSL 레포의 `data/experiments/` 아래에 푼다. 기본 임시 경로를 썼다면 Colab 서버를 반환하기 전에 ZIP을 받는다. ZIP으로 새 커널에서 재개할 때는 입력 파일을 다시 올리고, ZIP 안 실행 폴더를 `/content/findart_runs/` 아래에 복원한다. 중단 직후에도 내보내기 셀로 완료분을 받을 수 있다.

## 실험 조건

| 공통 채점기에 전달할 `run` | 프롬프트 | 생성 방식 |
| --- | --- | --- |
| `tune_A` | 공시 근거와 수치·단위를 요구하는 원본 A | 기존 샘플링 응답 |
| `tune_D` | A에 추측 금지와 근거 부족 시 보류를 추가한 D | 기존 샘플링 응답 |
| `greedy_A` | A | 신규 greedy 응답 |
| `greedy_D` | D | 신규 greedy 응답 |

기존 [실행 설정](../base_model_call/config.yaml)의 모델 리비전, 시스템 프롬프트 원문, 문항 ID·순서, thinking 끔, 문항별 시드, 전체 8,192·최대 생성 1,024토큰을 따른다. 기존 샘플링은 temperature 0.7, top-p 0.8, top-k 20이다. 이번 [config.yaml](config.yaml)은 `do_sample: false`와 `temperature`, `top_p`, `top_k`의 `null` 값을 정한다. 생성 함수는 [기존 비교 코드](../base_model_call/prompt_sweep.py)와 같다.

## 답변 확인과 채점

노트북 마지막 셀에서 `COMPARE_QID`를 바꾸면 해당 문항의 네 답을 한 셀에서 확인할 수 있다. 실행 상태·토큰 수와 실제 문항 판정은 별도로 본다. 네 조건 모두 완료하면 ZIP의 `predictions.jsonl`에 80개 행이 있으며 `run_settings.json`에는 실행 ID와 조건, 소프트웨어 버전이 있다. `checkpoints/`는 재개에 사용한다.

WSL에 준비한 Dev 20문항 채점 키 (`data/experiments/dev_decoding/dev20_key.draft.json`)는 ZIP에 보존된 당시의 57문항 보정용 키 (`configs/evaluation/v1/calibration.json`)에서 같은 문항을 골랐다. 사람 검토 전 초안이다. 네 조건을 비교할 때 같은 키 버전을 쓴다. 네 조건의 모든 문항에 실행 결과가 기록되면 노트북 내보내기 셀이 실제 실행 폴더명과 함께 네 조건의 `scripts/evaluate.py prepare --mode oracle` 명령을 출력한다. 이 명령으로 조건별 20개 채점 입력을 만든 뒤 [공통 채점 절차](../../../docs/judge.md)를 따른다.

## WSL에서 입력 재구성

입력 파일과 채점 키는 이미 Git 제외 경로에 준비했다. 원본 실행 기록이 있는 WSL에서 다시 만들려면 프로젝트 루트에서 아래 명령을 실행한다. Python과 PyYAML을 사용한다.

```bash
python3 experimentals/u_10o0o/dev_decoding/prepare_inputs.py
```

[준비 스크립트](prepare_inputs.py)는 이전 `tune_A`·`tune_D`의 모델, 프롬프트, 생성 설정과 답변의 지정 지문을 대조한다. 입력 파일에는 모델에 줄 질문·공시와 비교할 과거 응답을 담고, 문항별 판정 기준은 WSL의 별도 파일에 저장한다.

## 세팅 검증

- 실제 Dev 20문항과 기존 샘플링 응답 40건으로 입력을 두 번 만들어 동일한 파일이 나오는 것을 확인했다. 같은 ID 20개로 공통 채점기의 채점 키 검사도 통과했다.
- 로컬 Jupyter에서 모델 생성을 모의 실행했다. A 20건과 D 1건을 저장한 뒤 오류를 발생시키고 재개하자 D의 남은 19건만 호출했다. 완료한 상태에서 한 번 더 실행했을 때 신규 호출은 0건이었다.
- 결과 ZIP 안의 80개 응답을 WSL 공통 채점기에 전달했다. 네 조건 각각 지정 지문이 일치하는 Dev 20문항을 읽었다. 실제 L4 응답과 채점 결과는 Colab 실험 뒤 이곳에 기록한다.
