# 개인 Dev에서 baseline 갱신

문항별 실행 기록은 [실험 근거 ZIP](https://github.com/kant-finetuning-team3/findart-qa/releases/download/eval-init-v1/personal-baseline-evidence-20261203-v1.zip)에서 받을 수 있다. 압축을 저장소 루트에 풀면 본문에 적힌 경로로 열 수 있다.

[Test 노트북](../baseline_inference/baseline.ipynb)은 최초 설정 `init`으로 1,299개 응답을 보관하고, Dev에서 고른 최종 설정을 팀 공통 Test 200문항에 적용한다. 튜닝 중에는 [dev_tuning.ipynb](dev_tuning.ipynb)에서 현재 baseline과 후보를 같은 Dev 문항에 적용하고 채점한다. 첫 라운드의 baseline은 `init`이다. 기존 개인 표본 실험은 [과거 A/D 비교](../dev_decoding/report.md)에 있다.

## Colab에서 한 라운드 실행

1. VS Code에서 Colab의 L4 또는 A100 GPU 커널을 선택한 뒤 같은 노트북을 실행한다. 첫 셀에서 실제 장치 이름을 확인한다. 이미 올린 `/content/data/prepared/`가 있으면 읽고, 빈 런타임이면 노트북에 포함된 프로젝트 전처리 스크립트가 고정 버전의 데이터를 준비한다.
2. 첫 라운드는 `CURRENT_BASELINE_FILE = None`으로 둔다. 후보는 현재 프롬프트와 생성 설정을 상속한다. 첫 예시는 `CANDIDATE_GENERATION = {"do_sample": False}`로 greedy만 비교한다. 이후에는 `CANDIDATE_PROMPT` 또는 바꾸려는 생성 파라미터를 적는다. 샘플링을 끄면 temperature·top-p·top-k가 비활성화되고 다시 켜면 생략한 세 값은 init 기본값을 쓴다. 모델 로드 길이는 8,192토큰이다.
3. **모두 실행**한다. Train/Dev 후보 12,016개의 질문 ID를 정렬한 뒤 `DEV_SEED = None`이면 설정 셀에서 매번 새 시드를 출력하고 `DEV_SIZE`개를 중복 없이 뽑는다(생성 기본값 30). 실행 노트북은 현재 20문항을 사용한다. 기준과 후보는 같은 질문과 같은 공시 지문에 답한다. 같은 라운드를 재개하려면 설정 셀에 이전 출력이나 ZIP의 `run_settings.json`에 저장된 `dev_seed` 숫자를 지정한다. 바꾸면 두 버전을 새 표본으로 함께 평가한다. 모델이 받는 입력에는 질문, 지정 지문과 시스템 프롬프트만 들어간다.
4. 출력에 표시되는 `baseline`과 `candidate` 각각의 ZIP을 WSL 레포의 `data/experiments/` 아래에 푼다. ZIP에는 실제 설정 `run_settings.json`, 표본 `dev_ids.json`, 답변 `predictions.jsonl`과 문항별 재개 파일이 있다. 같은 저장소에서 GPU·소프트웨어 버전·설정·표본이 같으면 이미 성공한 문항을 재사용한다. GPU를 바꿔도 채택한 설정 파일을 전달할 수 있다. 바뀐 GPU에서는 새 실행 ID로 기준과 후보를 비교한다. Colab 서버 교체에 대비하려면 처음부터 `SAVE_TO_DRIVE = True`로 두거나 이전 ZIP을 새 서버의 `/content/findart_runs/` 아래에 복원한다.

## 채점하고 다음 baseline 선택

WSL 프로젝트 루트에서 다음 순서로 진행한다. 아래 예시의 `B`와 `C`에는 각각 노트북이 출력한 실제 baseline 및 candidate 폴더 이름을 넣는다.

```bash
D=data/experiments/dev_tuning
B='data/experiments/dev_기준실행해시'
C='data/experiments/dev_후보실행해시'
KEY="$B/dev-key.json"
```

두 ZIP의 `dev_ids.json`이 같은지 확인하고 이번 라운드의 ID로 팀 공통 정답표에서 채점 키를 선택한다. 시드 42의 기존 30문항 (`data/experiments/dev_tuning/dev_ids.json`)과 새 표본은 별도로 채점한다. 같은 실행 폴더에 키가 이미 있으면 재사용한다.

```bash
cmp "$B/dev_ids.json" "$C/dev_ids.json" && python3 scripts/evaluate.py select-key --split dev --ids "$B/dev_ids.json" --out "$KEY"
```

두 실행 모두 아직 실행하지 않은 문항이 0개인지 확인한 뒤, 같은 키로 두 버전을 채점한다. 아래 명령의 `cmp`로 양쪽 ID가 같은지 대조하고 `check-key`로 문항 수를 확인한다. 첫 라운드에는 `grade_dev`를 두 실행에 적용한다. 다음 라운드에서 채택된 baseline의 응답·키·Judge가 같으면 이미 있는 점수를 쓰고, 새 후보에 대해서만 `grade_dev`를 실행한다.

```bash
cmp "$B/dev_ids.json" "$C/dev_ids.json"
python3 scripts/evaluate.py check-key --key "$KEY"

grade_dev() {
    local run="$1"
    python3 scripts/evaluate.py prepare --mode oracle --key "$KEY" --predictions "$run/predictions.jsonl" --out "$run/packet.json" &&
    python3 scripts/evaluate.py judge --packet "$run/packet.json" --endpoint "$JUDGE_URL" --model "$JUDGE_MODEL" --revision "$JUDGE_REVISION" --out "$run/judge.json" &&
    python3 scripts/evaluate.py score --packet "$run/packet.json" --reviews "$run/judge.json" --out "$run/score.json"
}

grade_dev "$B"
grade_dev "$C"
python3 scripts/evaluate.py compare --base "$B/score.json" --candidate "$C/score.json" --scope pipeline --out "$D/$(basename "$B")_vs_$(basename "$C").json"
```

비교 결과의 `base.adjudicated`와 `candidate.adjudicated`는 동일 분모의 등급 분포이고, `pairs.candidate_only`와 `pairs.base_only`는 한쪽만 완전 충족한 문항이다. 실제 지문이 같으면 `different_context_ids`가 비어 있다. 미판정과 중요한 회귀도 확인한 뒤 후보를 채택하거나 현재 baseline을 유지한다. 채점 키·Judge·응답이 달라졌으면 새 이름으로 양쪽 점수를 맞춰 비교한다.

- **후보를 채택**하면 WSL에서 `cp "$C/run_settings.json" "$D/current_baseline.json"`을 실행한다.
- **현재 baseline을 유지**하면 `cp "$B/run_settings.json" "$D/current_baseline.json"`으로 같은 설정을 계속 가리킨다. 두 경우 모두 원래 실행 폴더에 응답·점수·설정이 남는다.
- 다음 Dev 라운드에는 이 파일을 Colab에 올리고 `CURRENT_BASELINE_FILE = Path("/content/current_baseline.json")`으로 지정한다. 채택된 설정부터 새 후보를 만든다. 채택 이유와 두 실행 ID를 아래에 남긴다.
- 튜닝 종료 때 현재 파일을 최종본으로 복사해 `final_baseline.json`으로 보관한다. Test 노트북의 `FINAL_BASELINE_FILE = Path("/content/final_baseline.json")`으로 그 버전만 한 번 실행하고, 미리 계산한 init Test 점수와 비교한다. 최종 설정이 init 그대로면 저장된 init 평가를 재사용한다. [Test 실행과 채점](../baseline_inference/report.md#test-baseline-점수-저장)

## 실험 기록

| 라운드 | 현재 baseline | 후보 변경 | Dev 평가 및 선택 |
| --- | --- | --- | --- |
| 1 · 2026-12-03 | `init` · `dev_14860a48356ff5d9` | `dev_52401a920dd5bc9e` · 표의 행·열, 계산, 근거 부족 시 답변 지침을 추가 | 완전 충족 17/30 → 13/30. 다음 비교의 기준으로 `init` 유지 권고 |
| 2 · 2026-12-03 | 같은 `init` | 원본 프롬프트에서 `do_sample=False`만 적용 | 20문항에서 완전 충족 13 → 13건. 샘플링 유지. 후속 실험은 아래 2–11라운드 표에 기록 |

### 1라운드 측정 결과

같은 A100 40GB에서 Qwen3-14B NF4에 동일한 질문과 지정 공시를 입력했다. Dev 표본 시드는 42였다. 두 실행 모두 thinking을 끄고 temperature 0.7, top-p 0.8, top-k 20, 최대 출력 1,024토큰을 사용했다. 기준과 후보 모두 30개 응답을 생성했고 출력 한도에 도달한 답은 없었다.

| Dev 30문항 | 기준 | 후보 |
| --- | ---: | ---: |
| 완전 충족 / 부분 충족 / 미흡 | 17 / 7 / 6 | 13 / 6 / 11 |
| 총 출력 토큰 | 7,992 | 11,766 |
| 문항별 생성 시간 합계 | 369.57초 | 535.42초 |

Codex가 실행 이름을 가리고 팀 공통 Dev 정답표와 실제 입력 지문으로 두 답을 대조했다. 이 라운드의 팀 Judge API 점수는 없다. 후보의 등급이 오른 문항은 1개(1607), 같았던 문항은 20개, 내려간 문항은 9개(410, 1496, 2404, 3458, 3929, 7998, 10622, 10629, 10982)였다. 1607번에서는 경영위원회에 사외이사가 위원으로도 참여하지 않는다는 사실을 보완했다. 2404번에서는 본문에 맞게 설명한 계절성을 비교표에서 뒤집었고, 3929번에서는 하락 원인 네 가지를 인용한 뒤 확인할 수 없다고 결론 내렸다. 출력 토큰은 47.2% 늘었다. 문항별 판정과 공시 근거 (로컬 실행 결과) (`data/experiments/dev_tuning/dev_14860a48356ff5d9__dev_52401a920dd5bc9e.codex-review.json`)

### 2라운드 당시 비교 방법

가설은 짧은 원본 프롬프트에서 샘플링을 끄면 한 답 안에서 결론이 뒤집히는 사례가 줄어드는지다. 노트북에서 `CURRENT_BASELINE_FILE = None`, `CANDIDATE_PROMPT = None`, `CANDIDATE_GENERATION = {"do_sample": False}`로 지정한다. 두 번째 설정이 1라운드의 긴 후보 프롬프트를 원본으로 되돌린다. 기본 설정에서는 새 표본에 두 버전을 모두 실행한다. 시드 42와 크기 30을 지정하면 1라운드와 같은 표본으로 비교할 수 있다.

이번 표본의 같은 키와 판정 방식으로 문항을 짝지어 완전 충족 수와 기준만·후보만 맞힌 ID를 먼저 비교한다. 미흡 수와 출력 토큰도 기록한다. 시드 42를 재현한 경우에는 양쪽 모두 미흡했던 8493번의 증감 방향, 9836번의 %와 %p, 11755번의 반올림을 다시 확인할 수 있다.

Dev 기본값은 [config.yaml](config.yaml)에 있다. 자기 완결형 Colab 노트북을 다시 만들 때는 WSL에서 `python3 experimentals/u_10o0o/dev_tuning/build_notebook.py`를 실행한다. [생성 스크립트](build_notebook.py)는 Test 노트북의 모델 로드·생성·체크포인트 셀을 그대로 사용한다.

## 무작위 20문항 튜닝 · 2026-12-03

매 라운드마다 새 시드로 20문항을 뽑고 한 A100 40GB에서 기준과 후보에 같은 질문·지문을 입력한다. Qwen3-14B NF4, thinking 끔, 최대 생성 1,024토큰을 사용한다. 표본별 팀 키를 선택하고 문항마다 X/Y 순서를 섞은 뒤 Sol 6.2 xhigh 평가자 4명이 5쌍씩 판정한다. 저장한 인용이 실제 입력 지문에 있는지 확인한 뒤 실행 이름을 복원한다. 아래 두 등급 분포는 각각 완전·부분·미흡 순서다.

| 라운드 · 시드 | 비교 조건 | 기준 → 후보 등급 | 개선/동일/하락 | 출력 토큰 기준 → 후보 | 실행 기록 |
| --- | --- | --- | --- | --- | --- |
| 2 · 2872903806 | 원본 프롬프트에서 기본 샘플링과 greedy 비교 | 13·1·6 → 13·2·5 | 2/16/2 | 3,921 → 4,317 | 기준 dev_8b19e956670b7762 · 후보 dev_725086f29cd3ed3c (`data/experiments/dev_tuning/campaign_20261203/2872903806/review.json`) |
| 3 · 654653478 | 기본 샘플링에서 짧은 프롬프트 비교 | 16·3·1 → 12·7·1 | 2/13/5 | 4,508 → 1,729 | 기준 dev_e125ed7345b07076 · 후보 dev_98e6c7728c760c1c (`data/experiments/dev_tuning/campaign_20261203/654653478/review.json`) |
| 4 · 2417957554 | 원본 프롬프트, temperature 0.7 → 0.3 | 9·5·6 → 11·5·4 | 3/17/0 | 5,818 → 5,265 | 기준 dev_4cb0a5edfc8ec271 · 후보 dev_caac9b318c201b7c (`data/experiments/dev_tuning/campaign_20261203/2417957554/review.json`) |
| 5 · 3421363764 | 기본 샘플링에서 항목·행·기간을 명시한 프롬프트 | 9·5·6 → 9·6·5 | 4/14/2 | 6,484 → 5,010 | 기준 dev_2df9419f920ac92a · 후보 dev_d1b621218432819e (`data/experiments/dev_tuning/campaign_20261203/3421363764/review.json`) |
| 6 · 430129805 | 원본 프롬프트에서 temperature 0.3 재검증 | 13·0·7 → 13·1·6 | 1/19/0 | 5,948 → 6,713 | 기준 dev_7fec87d6ea31ad29 · 후보 dev_39d9dcd35227c736 (`data/experiments/dev_tuning/campaign_20261203/430129805/review.json`) |
| 7 · 2551597644 | 온도 0.3에서 원본과 항목·행·기간 프롬프트 비교 | 16·3·1 → 11·8·1 | 1/13/6 | 5,128 → 4,363 | 기준 dev_d42bb5324e8d3cac · 후보 dev_123e0ad068f4555e (`data/experiments/dev_tuning/campaign_20261203/2551597644/review.json`) |
| 8 · 3099119003 | 온도 0.3에서 top-p 0.8 → 0.95 | 10·5·5 → 10·6·4 | 1/19/0 | 4,001 → 3,949 | 기준 dev_457138832a4f1cc8 · 후보 dev_6aaec9d4696c7c6d (`data/experiments/dev_tuning/campaign_20261203/3099119003/review.json`) |
| 9 · 884060181 | 온도 0.3에서 최대 출력 1,024 → 1,536 | 13·3·4 → 13·3·4 | 0/20/0 | 4,265 → 4,265 | 기준 dev_b22f75a594451d96 · 후보 dev_925834276abf3941 (`data/experiments/dev_tuning/campaign_20261203/884060181/review.json`) |
| 10 · 328518498 | init → T=0.3, top_p=0.95 · 미사용 표본 1 | 12·5·3 → 15·4·1 | 4/16/0 | 4,761 → 4,543 | 기준 dev_27fe00434c890505 · 후보 dev_255d128a7745b7e5 (`data/experiments/dev_tuning/campaign_20261203/328518498/review.json`) |
| 11 · 3522167036 | init → T=0.3, top_p=0.95 · 미사용 표본 2 | 9·5·6 → 8·6·6 | 1/17/2 | 7,332 → 6,661 | 기준 dev_ef66efc112784fef · 후보 dev_98d1f54f6e00d886 (`data/experiments/dev_tuning/campaign_20261203/3522167036/review.json`) |

2라운드에서 greedy는 10519·12451번을 고쳤고 11423·12677번은 하락했다. 완전 충족 수가 같고 응답 길이는 늘어 기본 샘플링을 후속 비교의 기준으로 둔다.

3라운드는 응답이 61.6% 짧아졌으나 요청 항목의 누락이 늘었다. 짧게 쓰라는 지시를 뺀 별도 후보에서 항목 충족률을 다시 비교한다.

4라운드는 온도만 0.3으로 낮췄을 때 완전 충족이 두 문항 늘고 미흡이 두 문항 줄었다. 두 설정 모두 2개 답변에서 1,024토큰에 도달했다. 다른 무작위 표본에서 이 온도 효과를 재검증한다.

5라운드는 완전 충족이 9개로 같고 미흡이 1개 줄었다. 원본보다 총 출력이 1,474토큰 적었다. 낮은 온도에서도 이 프롬프트가 효과가 있는지 별도 표본에서 확인한다.

6라운드에서는 완전 충족이 양쪽 13개로 같고 미흡 1건이 부분 충족으로 개선됐다. 원본 프롬프트로 온도만 비교한 두 표본 40문항에서 완전 충족 22 → 24개, 미흡 13 → 10개, 등급 하락 0건이었다.

7라운드에서는 온도가 같은데도 항목·행·기간 지시를 추가한 후보의 완전 충족이 5건 줄었다. 이후 디코딩 검증에는 원본 프롬프트를 사용한다.

8라운드에서 15쌍의 답변은 글자까지 같았다. top-p 0.95는 완전 충족 수가 같았고 미흡 1개가 부분 충족으로 올랐다. 이 소폭 차이는 새 문항에서 원본 설정과 직접 비교한다.

9라운드에서는 상한 1,024에 도달한 문항이 없었다. 두 설정의 20개 답변이 각각 글자까지 같아 이 표본에서 상한 확대의 효과를 관찰할 수 없었다. 검증 후보는 1,024를 유지한다.

10라운드는 먼저 고정한 후보를 새 20문항에서 init과 비교했다. 완전 충족은 12건에서 15건으로 늘었고, 4문항의 등급이 올랐으며 하락은 없었다.

11라운드에서는 완전 충족이 9건에서 8건으로 줄었고 미흡은 양쪽 모두 6건이었다. 후보는 1문항에서 개선되고 2문항에서 하락했다.

### 선택한 Dev baseline

원본 시스템 프롬프트 “제공된 공시 지문에 근거해 답하고, 수치와 단위를 정확히 표시하세요.”를 유지한다. 채택한 생성 설정은 `do_sample=True`, `temperature=0.3`, `top_p=0.95`, `top_k=20`, `thinking=False`, `max_new_tokens=1024`, `sequence_budget=8192`, `seed_base=42`다. 최종 확인 두 표본은 후보를 고정한 뒤 뽑았으며, 앞선 탐색과 기존 고정 30문항에 등장한 질문을 제외했다.

| 미사용 Dev 40문항 | init | 채택 설정 |
| --- | ---: | ---: |
| 완전 충족 | 21 (52.5%) | 23 (57.5%) |
| 부분 충족 | 10 | 10 |
| 미흡 | 9 | 7 |
| 출력 토큰 | 12,093 | 11,204 |
| 문항별 생성 시간 합계 | 261.51초 | 242.76초 |

초기 설정 대비 5문항의 등급이 올랐고 33문항은 같았으며 2문항은 낮아졌다. 두 번째 검증에서는 완전 충족이 한 건 감소했다. 두 표본을 합쳐 완전 충족이 늘고 미흡이 줄어 이 설정을 채택한다. top-p만 바꾼 8라운드는 완전 충족 수가 같아서, 최종 차이 전부를 top-p 효과로 해석할 수 없다. 이 수치는 지정 지문을 제공한 Dev 결과다.

총 10라운드, 200쌍(고유 문항 199개), 답변 400개를 평가했다. 실행 ZIP 20개·답변 해시·같은 질문의 지문과 생성 시드·근거 인용 1,068건을 원본과 대조했다. 전체 집계와 라운드별 기록 (`data/experiments/dev_tuning/campaign_20261203/summary.json`)과 출력이 포함된 실행 노트북 (`data/experiments/dev_tuning/campaign_20261203/executed.ipynb`)에 보관했다.

다음 Dev용 설정 (`data/experiments/dev_tuning/current_baseline.json`)과 최종 Test 인계용 설정 (`data/experiments/dev_tuning/final_baseline.json`)은 모두 마지막 후보 실행의 원본 manifest다. Dev 표본을 새로 뽑을 때는 설정 셀의 `DEV_SIZE = 20`, `DEV_SEED = None`을 유지하고 그 셀부터 실행한다. 처음의 init과 채택 설정을 재비교하려면 `CURRENT_BASELINE_FILE = None`, `CANDIDATE_PROMPT = None`, `CANDIDATE_GENERATION = {"temperature": 0.3, "top_p": 0.95}`를 사용한다. 같은 문항으로 재현하려면 출력된 숫자를 `DEV_SEED`에 지정한다.

## 세팅 검증

L4와 A100 40GB·80GB 장치명으로 첫 셀의 GPU 검사를 확인했다. 실제 Dev 30문항과 모의 생성기로 L4에서 채택한 설정을 A100에 넘기고, 같은 A100 실행을 반복했을 때 신규 생성이 0건인 것을 확인했다. [GPU 선택과 설정 인계 테스트](test_workflow.py)

실제 준비 데이터와 로컬 Jupyter 모의 생성기로 첫 Dev 30문항씩을 실행했다. 후보의 두 번째 문항에서 오류를 낸 뒤 재개하자 나머지 29건만 호출됐다. 후보를 다음 라운드의 baseline으로 채택하자 같은 설정의 30건을 모두 재사용하고 새 후보만 생성했다. 두 번째 후보를 기각한 사례에서는 이전에 채택한 설정만 최종 Test 1,299문항에 적용됐다. 같은 키로 비교하는 공통 채점기 연결은 격리한 모의 판정으로 확인했다. 실제 모델 품질은 Colab 생성과 실측 채점 뒤에 기록한다.

공통 테스트 17개와 [개인 흐름 회귀 테스트](test_workflow.py) 2개를 통과했다. 완성된 최종 ZIP에서 선택한 Dev 실행 기록이 원본과 같은지, 최종 설정이 init인 경우 기존 응답을 재사용하는지도 확인했다. 이번 검증은 자체 점검으로 진행했으며 독립 리뷰는 수행하지 않았다.

## 지문 수에 따른 입력 토큰 측정

2026-12-02에 고정된 Qwen3-14B 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed`의 토크나이저·채팅 템플릿으로 CPU에서 측정했다. init 프롬프트 A와 thinking 끔을 사용했다. 과거 L4의 `tune_A` 입력 길이 20개를 다시 계산해 모두 일치했다. 다음 표의 범위는 입력이며, 답변 1,024토큰을 별도로 확보할 수 있는 문항 수를 함께 적었다.

| 입력 | 중앙값 | 95백분위 | 최댓값 | 전체 예산 8,192에서 답변 1,024 확보 | 16,384에서 확보 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test 1,299문항의 지정 지문 한 개 | 2,812 | 4,859 | 5,378 | 1,299/1,299 | 1,299/1,299 |
| Train/Dev 무작위 512문항의 BM25 상위 세 지문 전문 | 7,709 | 13,996 | 15,578 | 231/512 | 510/512 |

검색 길이 측정은 질문 ID를 정렬하고 `Random(42).sample(ids, 512)`로 고른 표본을 사용했다. 고유 지문 905개에 회사명·문서 유형을 붙여 BM25Okapi(`rank-bm25 0.2.2`, k1 1.2, b 0.9, 조사 제거 뒤 어절 내 글자 bigram)로 검색했다. 질의의 검색 점수순 상위 세 지문 앞에 `[문서 n] 회사 문서유형`을 붙이고 빈 줄로 구분한 후 질문과 한꺼번에 토큰화했다. 개인 Dev 30문항으로 같은 계산을 하면 8,192에서 11/30, 16,384에서 30/30이었다.

별도로 가장 긴 지문 세 개와 Train/Dev의 가장 긴 질문 프롬프트를 조합한 입력은 17,080토큰, 답변 여유까지 18,104토큰이었다. 전문 세 개를 보존하는 RAG 조건은 총 20,480·답변 1,024·배치 1을 L4 Dev에서 시험할 후보로 기록한다. 이 표는 입력 길이 측정이며 해당 긴 입력에서의 GPU 최대 메모리·처리 시간·답변 품질은 실측 전이다.

Test init에서 가장 긴 입력도 답변 1,024토큰을 모두 써야 총 6,402토큰이다. 8,192까지 1,790토큰이 남는다. RAG가 지문 전문 대신 최대 1,024토큰의 청크 세 개를 반환하면 본 표본의 질문·지시문과 답변까지 8,192에 들어간다. 전문 세 개에서는 20,480으로 계산한 512/512문항에 답변 여유가 있다.

실행 화면에서 관찰한 11.57GB는 한 시점의 사용량이다. 배치 1·BF16 KV 캐시를 가정하면 이 모델의 토큰당 키·값은 40개 레이어 × 8개 KV 헤드 × 128차원 × 2(키와 값) × 2바이트다. 8,192와 20,480을 각각 끝까지 채울 때 그 차이는 캐시만 약 1.875 GiB다. 실제 최대 메모리에는 긴 입력을 처음 처리할 때 생기는 임시 텐서와 메모리 할당 방식도 영향을 준다. 20,480을 채택하기 전에는 검색 지문이 긴 Dev 문항으로 최대 GPU 메모리와 소요 시간을 함께 측정한다. [고정 모델 설정](https://huggingface.co/unsloth/Qwen3-14B-unsloth-bnb-4bit/blob/46105e245750aad3be7fd1d81c21cb03a0e438ed/config.json)
