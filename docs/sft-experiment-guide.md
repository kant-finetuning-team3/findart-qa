# SFT(지도 미세 조정) 팀 확정 기준 및 실험 가이드

2026-12-03 팀 확정 기준에 따라 **자율(`Free`: 개인 Train/Dev·학습 전략)** 과 **고정(`Lock`: `P0 + greedy` 기준선·Test 제외·공통 기록·Test 200 최종 1회 평가)** 의 경계를 정의한다.

- 관련 문서: [`docs/sft-baseline.md`](sft-baseline.md) · [`docs/team-rules.md`](team-rules.md) · [`docs/architecture.md`](architecture.md)

---

## 1. 진행 구조 및 3대 원칙

1. **지식은 `RAG`, 습관은 `SFT`**: 공시 수치를 암기시키지 않고 본문 근거 기반의 **[4대 약점](sft-baseline.md#3-sft가-겨냥할-4대-약점-표적-test-200-오답-해부) 교정 + 정상 대조군**을 균형 학습한다. (`DPO` 등 타 정렬 기법은 후순위)
2. **`Colab L4` 8,192 토큰 전수 학습 가능**: `NVIDIA L4` 스모크 실측에서 `QLoRA`가 `7,981`토큰까지 `OOM 0`건(최대 `17.88 GiB`)으로 통과했다. (`batch_size=1` 고정 + `grad_accum` 필수)
3. **핵심 평가 관점 = 통제된 전후 설명**: 절대 점수 합격선 대신 **공통 실험 기록(표적 오류·데이터 구성·개선/악화 원문)** 과 한계 기록의 명확성을 기준으로 삼는다.

```mermaid
flowchart LR
    B["0. 기준선 고정 (v1.json)"] --> D["1. 개인 Train/Dev 설계 (Test 지문 제외)"]
    D --> T["2. 각자 SFT 학습 (L4, batch=1)"]
    T --> P["3. 개인 Dev로 후보 1개 선정"]
    P --> E["4. SFT 공통 Test 200 평가 (동일 P0+greedy)"]
    E --> F["5. 배포 모델 선정 -> RAG/시연 연결"]
```

---

## 2. 팀 확정 경계선 (`Lock` vs `Free`)

| 구분 | 팀 공통 고정 (**Lock**) | 각자 자율 (**Free**) |
| --- | --- | --- |
| **모델 · 환경** | `unsloth/Qwen3-14B-unsloth-bnb-4bit` (`46105e24`), **`L4 BF16`**, `r<=16`, `batch=1` | `lr`, `epoch`, `grad_accum`, `max_seq_len` |
| **포맷 · 평가** | [`configs/sft-baseline/v1.json`](../configs/sft-baseline/v1.json) 동일 (`P0`, `thinking=False`, `greedy`) | SFT 학습 방식 (`DPO`는 후순위, [선호쌍](architecture.md#2-선호쌍-최소-형식) 3쌍+ 필수) |
| **데이터 · Dev** | **`Test` 문항 및 지문 학습 절대 제외** (`qa_test_candidates.jsonl` 및 `test.json` 기준) | **개인 `Train`/`Dev` 규모·구성 자유** (문서 그룹 단위 분리 필수) |
| **실험 기록** | **[`report.md` 표준 템플릿](team-rules.md#개인-실험-reportmd-표준-템플릿) 공통 기록 3요소** | 추가 로그 (`W&B`, Langfuse 등) |
| **최종 비교 · 배포** | **후보 1개 확정 → [SFT 공통 Test 200](../configs/evaluation/v1/sets/sft-test-200.json) 1회 평가 → [어댑터 매니페스트](architecture.md#1-sft-실행-및-어댑터-산출물) 저장** | 개인 `Dev` 기반 후보 선정 기준 |

> [!NOTE]
> **개인 `Dev` 검수 참고**: `train-dev` [`answer-key.json`](../configs/evaluation/v1/answer-key.json)은 현재 `human_reviewed=0/12,016`이므로, 개인 `Dev` 문항은 원문과 기대답변을 사전 확인하고 사용한다. (`A100` 사용 금지, `r>16` 실험 시 튜터 사전 확인)

---

## 3. SFT 공통 Test 200 최종 평가 절차

개인 Dev에서 최종 어댑터 1개를 선정한 뒤 [SFT 전용 200개 ID](../configs/evaluation/v1/sets/sft-test-200.json)(오류 130개 + 정상 70개)로 1회 평가한다. 기준선과 후보에 동일한 지정 지문(Oracle), `P0` 프롬프트, `greedy` 설정을 적용한다.

- 문항(`questions.jsonl`)과 저장된 기준선 `P0` 답변(`predictions.jsonl`): [SFT Test 200 Release](https://github.com/kant-finetuning-team3/findart-qa/releases/tag/eval-sft-test-200-p0-v1)
- 프로젝트 루트에서 아래 명령으로 SFT 200개 채점 키를 추출한 뒤 [채점 CLI 안내](train-dev-grading.md#4-judge-실행과-점수-확인)에 따라 P0와 후보를 같은 Judge로 채점·비교한다.

```bash
python3 scripts/evaluate.py select-key --split test \
  --ids configs/evaluation/v1/sets/sft-test-200.json \
  --out data/evaluation/sft-test-200-key.v1.json
```

전체 완전 충족률과 함께, 선정 당시 오류 130개와 정상 70개 각각에서 같은 Judge가 관찰한 교정·회귀 건수를 기록한다. 선정 검수 등급과 최종 Judge 등급은 다를 수 있다. ([팀 결과표](../reports/test-results.md#sft-공통-test-200-선정-검수))

---

## 4. 팀 합의 Post-Think 추론 규약 (`v14_a1_postthink_dual`)

기존 SFT 비교 기준선([`configs/sft-baseline/v1.json`](../configs/sft-baseline/v1.json), `P0 + greedy + thinking=false`)은 그대로 유지하되, 팀 합의로 채택한 **2-Stage Post-Think (`v14_a1_postthink_dual`)** 스펙과 추론 유틸리티를 공용 계층([`configs/sft-postthink/v14.json`](../configs/sft-postthink/v14.json), [`src/postthink.py`](../src/postthink.py))에 승격했다.

- **`b512g` (기본 Post-Think 모드)**: Stage-1에서는 `model.disable_adapter()`로 LoRA 어댑터를 끄고 Base 모델로 `<think>` 사고(`think_budget=512`, `greedy`)를 추출한 뒤, 학습 시 `-100` 마스킹 경계와 동일한 `<think>\n...\n</think>\n\n`을 주입해 Stage-2에서 LoRA 어댑터로 최종 답변(`max_answer_tokens=768`, `greedy`)을 생성한다 (`sft-test-200`: **`118/200 (59.0%)`**, `Clean-196: 60.20%`, `Pass70 95.7%`).
- **`p0lock` (Strict `P0` Lock 호환 모드)**: 동일 어댑터로 `thinking=false`, `max_new_tokens=1024`, `greedy` 단일 직답을 생성한다 (`sft-test-200`: **`105/200 (52.5%)`**, `Clean-196: 53.57%`, 평균 `3.25초`).
- **비공개 Hugging Face Hub 어댑터**: [`aicampusLLM/team03`](https://huggingface.co/aicampusLLM/team03) (`main`, 40자리 커밋 SHA [`622d4cd86939d3f242722c28030d84564f2be809`](https://huggingface.co/aicampusLLM/team03/commit/622d4cd86939d3f242722c28030d84564f2be809), `r=16, lora_alpha=32`, `adapter_model.safetensors` SHA-256 `387b5d31ae0b4609ad0b0213eebdbb347bee812488353b811a98464b62d1b246`).
- **학습 문항 ID 격리 파일**: [`configs/sft-postthink/v14_train_ids.json`](../configs/sft-postthink/v14_train_ids.json) (`529`건). STEP 5 RAG Dev 추출 시 `scripts/prepare_rag_eval.py select-dev-ids --exclude-ids configs/sft-postthink/v14_train_ids.json`으로 전달해 학습 공시 그룹 누수를 차단한다.
- 상세 호출 인터페이스: [`src/postthink.py`](../src/postthink.py) (`load_postthink_config`, `generate_postthink_answer`, `build_postthink_run_manifest`).

---

## 5. L4 스모크 실측 결과 (`8,192` 무잘림 학습 확인)

`qa_train_dev_candidates.jsonl`(`12,016`)에서 보정·기존 개발 지문 `186`개를 제외한 **가용 풀 `8,433`문항** 전수 측정(`>8,192` **`0`건**) 및 `NVIDIA L4` (`batch=1`, 로드 `10.61 GiB`) 5스텝 실측 결과 **OOM `0`건**을 확인했다.

| 구간 | 가용 문항 (누적) | 실측 ID | 토큰 (정답) | 상태 | `loss` (`1→5`스텝) | 최대 `VRAM` | 소요 |
| --- | ---: | ---: | ---: | :---: | --- | ---: | ---: |
| `<= 2,048` | `2,438` (`28.9%`) | `13189` | `2,048` (`244`) | `ok` | `0.831 → 0.145` | **`17.88 GiB`** | `61.7s` |
| `<= 4,096` | `3,053` (`65.1%`) | `9189` | `4,095` (`990`) | `ok` | `0.582 → 0.093` | **`17.43 GiB`** | `35.4s` |
| `<= 8,192` | `2,942` (`100.0%`) | `1294` | `7,981` (`3,537`) | `ok` | `0.042 → 0.004` | **`17.73 GiB`** | `77.2s` |

- **안전 세팅**: `max_seq_length=8,192` + **`per_device_train_batch_size=1` 고정** + `gradient_accumulation_steps` (가용 풀 `100%` 커버)

---

## 6. 일정 및 발제 필수 체크리스트

```text
12/03(목) SFT 기준선(PR #14)·방향 확정 · L4 스모크 실측 완료
12/04(금) 개인 Train/Dev 구축 · 선호쌍 3쌍 이상 작성 · QLoRA 1차 학습
12/05~06  SFT 반복 실험 · 공통 기록 3요소 정리 · 개인 후보 1개 선정
12/07(월) SFT 공통 Test 200 평가 · 배포 모델 1개 확정 -> HF 업로드 & 튜터 배포 DM
12/08~10  새 Colab 복원 · STEP 5 RAG 비교(20+문항) · FastAPI/Langfuse 시연 녹화
12/11(금) 오전 리허설(09~11시) -> 최종 발표(11시, 20분 + Q&A 10분)
```

- [ ] **데이터**: `Test` 문항·지문(`document_id`) 학습 완전 제외 + 개인 `Dev` 키 사전 확인
- [ ] **학습·기록**: `P0 + greedy` 기준선과 동일 포맷 + [`report.md` 표준 양식](team-rules.md#개인-실험-reportmd-표준-템플릿) 작성
- [ ] **최종 평가**: 개인 후보 **1개** 확정 후 **SFT 공통 `Test 200`문항** 1회 평가 + [`run_manifest.json`](architecture.md#1-sft-실행-및-어댑터-산출물) 보관
- [ ] **발제 필수**: [선호쌍](architecture.md#2-선호쌍-최소-형식) 3쌍+(학습 문서만) · STEP 5 `RAG` 20+문항 원문 대조 · STEP 6 시연 녹화
