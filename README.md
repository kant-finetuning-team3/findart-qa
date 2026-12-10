# FinDart QA

KANT LLM 1기 4차 프로젝트 3팀의 기업 공시 질의응답 프로젝트입니다. [FinDartBench](https://huggingface.co/datasets/davidkim205/FinDartBench)를 사용하며, 팀 기본 모델은 [4차 프로젝트 발제문서](https://app.notion.com/p/teamsparta/4-Fine-tuning-4252dc3ef51480dca55ce271fbc903d8)에서 지정한 [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)입니다.

## 발표자료 및 시연 영상

- **발표자료 (16:9 PDF)**: [findart-qa-presentation.pdf](reports/presentation/findart-qa-presentation.pdf) (본편 17장 + 부록 5장) · [20분 발표 대본](reports/presentation/speaker-notes.md) · [종합 자료집](reports/presentation-research.md)
- **핵심 성과**: 지정 원문 `sft-test-200` **59.0%** (`Base P0 36.5% → v14 2-Stage`, `+22.5%p`) · 실배포 `test-200` **62.5%** (보류 제외 66.5%, `H5_Balanced_v6` + `v14 2-Stage`, 8,192 한도 초과 0건)

https://github.com/user-attachments/assets/ec8c9a02-53e1-4091-808a-79bb08ab0455

<details>
<summary>시연 영상 구성 (9개 씬 · 5분 20초 · 1440×900)</summary>

1. **첫 화면 & 핵심 인터페이스** — 905건 공시 기반 채팅, 답변 방식 토글, 일반·점검 모드 분리
2. **빠른 답변 · 근거 원문 검산 · 멀티턴 문맥 상속** — 원문 패널 자동 스크롤·하이라이트·표 가로 스크롤 및 발행사 슬롯 유지
3. **지능형 질의 가드레일** — 일상 발화 즉답 단락 · 원클릭 후보 칩 되묻기 · 오타 교정 안내 · 무환각 기권
4. **정밀 분석(2-Stage Post-Think) · 새로고침 복구 · 응답 중단** — 백그라운드 Run 스트리밍 복구 및 즉시 취소
5. **피드백 · 프로덕션 PIN 보안 · 온디맨드 진단 & Langfuse** — 지연 분해, Top-k 검색표, `<think>` 조회 및 Trace 딥링크
6. **공시 문서 라이브러리 탐색 & 원클릭 질문 연동** — 발행사·공시 유형 필터 및 원문 열람
7. **공시 문서 스튜디오 — 실시간 증분 등록 & 즉시 RAG 반영** — 서버 재기동 없이 신규 공시 반영 및 원복
8. **서버 DB 스레드 관리 · 리사이즈 · 일반 모드 복귀** — 스레드 영속화·정리 및 패널 폭 조절
9. **모바일 반응형 UX (`420×880`)** — 모바일 드로어 및 전체 화면 원문 오버레이

상세 촬영 시나리오와 실측 검증 기준은 [시연 영상 촬영 가이드](docs/demo-recording-guide.md)에서 확인할 수 있습니다.

</details>

## 프로젝트 문서

| 문서 | 역할 | 언제 보는가 |
| --- | --- | --- |
| [팀 협업 규약](docs/team-rules.md) | 브랜치·PR, 실험 폴더 구조, `src/` 승격 기준, `report.md` 템플릿 | 새 실험을 시작하거나 리포트를 작성할 때 |
| [레포 구조와 설계 원칙](docs/architecture.md) | 현재 `src/`·목표 서비스 구조, 어댑터·선호쌍·오류 태그 규약 | 공통 코드를 작성하거나 SFT/RAG를 연결할 때 |
| [데이터와 평가 규약](docs/evaluation.md) | 문서 단위 분할, 평가 세트(`test-200` / `sft-test-200`), 비교·추적 원칙 | 데이터 분할과 실험 비교 조건을 맞출 때 |
| [공통 채점 기준과 사후 검토](docs/judge.md) | 등급 판정 기준, 수치·단위·근거 규칙, `human-sheet` 사후 정정 | 채점 결과를 해석하거나 오답을 검토할 때 |
| [공통 채점 CLI 안내](docs/train-dev-grading.md) | `scripts/evaluate.py` 단계별 실행 명령과 `predictions.jsonl` 형식 | 저장한 모델 답변을 채점·비교할 때 |
| [SFT 공식 베이스라인](docs/sft-baseline.md) · [`v1.json`](configs/sft-baseline/v1.json) · [Post-Think `v14.json`](configs/sft-postthink/v14.json) | 고정 기준선(`P0 + greedy`) 스펙, 팀 합의 Post-Think(`v14`) 설정, 4대 약점 표적 | SFT 기준선과 팀 합의 Post-Think 설정을 확인할 때 |
| [SFT 팀 확정 기준 및 실험 가이드](docs/sft-experiment-guide.md) | `Lock`/`Free` 경계, L4 스모크 실측, SFT Test 200 절차, 일정 | SFT 학습·개인 Dev 선정·최종 평가를 진행할 때 |
| [SFT 선호쌍 (발제 필수)](experimentals/kokoball-eval/sft-exp1/preference_pairs.md) · [`preference_pairs.jsonl`](experimentals/kokoball-eval/sft-exp1/preference_pairs.jsonl) · [팀원 선호쌍](experimentals/chanyeongg3-design/sft/artifacts/preference_pairs.jsonl) · [Riddlerio 근거](experimentals/Riddlerio/sft/submission/preference_pairs.md) · [Riddlerio JSONL](experimentals/Riddlerio/sft/submission/preference_pairs.jsonl) | 학습(`train`) 전용 Chosen/Rejected 선호쌍과 원문 근거·선호 이유 | 발제 필수 선호쌍(3쌍 이상)과 판정 근거를 확인할 때 |
| [공통 Test 결과표와 `init` 기준선](reports/test-results.md) · [STEP 5 RAG 채택안](reports/rag-adoption-decision.md) · [발표용 종합 자료집](reports/presentation-research.md) | 팀 공통 200문항 비교 결과, Release 링크, 4인 STEP 5 정량 비교·채택안, 발제·노션·PR·4인 실험·코드 흐름 종합 정리 | 팀 기준선 점수, 최종 RAG 채택 근거, 발표 자료 제작 원천을 확인할 때 |
| [발표자료 PDF](reports/presentation/findart-qa-presentation.pdf) · [발표 대본](reports/presentation/speaker-notes.md) · [시연 촬영 가이드](docs/demo-recording-guide.md) | 16:9 발표 슬라이드(22장), 20분 구두 대본·Q&A 대응, 실측 9개 씬 시연 대본 | 최종 발표 슬라이드, 발표 스크립트, 시연 시나리오를 확인할 때 |
| [4차 프로젝트 발제문서 (Notion)](https://app.notion.com/p/teamsparta/4-Fine-tuning-4252dc3ef51480dca55ce271fbc903d8) · [발표회 안내](https://app.notion.com/p/teamsparta/4-4252dc3ef514807fa940c3418852e007) | 프로젝트 필수 과제 4개, 10대 요구사항 평가표, 발표회 구성·제출 기준 | 발제 요구사항과 발표 평가 기준을 대조할 때 |
| [프로덕션 배포 가이드](deployment/README.md) | `my-cloud` ARM64 단일 컨테이너 빌드, Caddy SSE 프록시, 튜터 14B 전환 체크리스트 | 시연 서버를 배포하거나 14B 엔드포인트를 연결할 때 |

첫 실험을 시작할 때는 [개인 실험 폴더 규약](docs/team-rules.md#개인-실험-폴더와-src-승격-기준)에서 작업 위치와 템플릿을 확인하고, [공통 기준선과 실험 비교](docs/evaluation.md#공통-기준선과-실험-비교)에서 비교 조건을 맞춥니다.

## SFT 모델 제출

| 항목 | 제출 내용 |
| --- | --- |
| 최종 모델 | `v14_a1_postthink_dual` · Post-Think QLoRA · LoRA `r=16`, `lora_alpha=32` |
| 비공개 Hugging Face 제출 커밋 | [aicampusLLM/team03 · 622d4cd86939d3f242722c28030d84564f2be809](https://huggingface.co/aicampusLLM/team03/commit/622d4cd86939d3f242722c28030d84564f2be809). [고정 커밋 파일 목록](https://huggingface.co/aicampusLLM/team03/tree/622d4cd86939d3f242722c28030d84564f2be809)에 어댑터 가중치·설정과 `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`가 있습니다. |
| 기본 모델 및 버전 | [unsloth/Qwen3-14B-unsloth-bnb-4bit · 46105e245750aad3be7fd1d81c21cb03a0e438ed](https://huggingface.co/unsloth/Qwen3-14B-unsloth-bnb-4bit/tree/46105e245750aad3be7fd1d81c21cb03a0e438ed) · 4비트 |
| Colab 복원 | NVIDIA L4에서 고정 베이스 리비전의 모델·토크나이저를 로드하고, Drive에 저장한 v14 LoRA를 가중치 SHA-256 대조 후 PEFT로 복원했습니다. `b512g` greedy, Stage 1 Base 생각 최대 512토큰, Stage 2 v14 답변 최대 768토큰, 입력·생성 예산 8,192토큰입니다. [공용 설정](configs/sft-postthink/v14.json) · [실제 실행 Colab](https://colab.research.google.com/drive/1yqyKp9XqZYvY7KLNb4LHt4A0--8eEhAX) |
| 복원 모델의 실제 답변 | 질문 “SK 하이닉스 사업보고서 '주요계약 및 연구개발활동' 장 내에서 연구개발 실적을 다루는 소제목은 무엇인가?” → 저장된 Colab L4 Dev 출력 “다. 연구개발 실적” (`A_wide`, Stage 1 근거 점검 적용). |
| 학습 기록 | RunPod A100 80GB · 529문항 · 134스텝 · 1.4에폭 · 학습률 `7e-5` · 배치 1 · 누적 8. 기록된 CE loss는 `0.9293 → 0.3084`입니다. [v14 학습 리포트](experimentals/u_10o0o/sft/pipeline/report.md) · [학습 ID](configs/sft-postthink/v14_train_ids.json) |
| 선호쌍 및 DPO | [선호쌍 3쌍 JSONL](experimentals/Riddlerio/sft/submission/preference_pairs.jsonl) · [원문 근거 및 선호 이유](experimentals/Riddlerio/sft/submission/preference_pairs.md). 제출 모델은 Post-Think QLoRA로 학습했고 DPO는 실행하지 않았습니다. 세 쌍은 후속 학습용으로 작성했습니다. |

## 프로젝트 파일 구조

```text
.
├── .env.example                 # 비밀 전용 6키 환경변수 템플릿 (FINDART_ENV + 5종 비밀)
├── .github/workflows/ci.yml     # GitHub Actions CI (web typecheck/test/build, ruff, unittest, mock 검증)
├── .gitignore
├── .python-version              # 고정 Python 3.12 버전
├── AGENTS.md
├── CLAUDE.md
├── DESIGN.md                    # 웹 UI 디자인 토큰·컴포넌트 규칙·Anti-AI-Slop 체크리스트
├── Makefile                     # setup, dev, dev-mock, lint, format, test, test-e2e, check, verify-hf
├── pyproject.toml
├── uv.lock                      # uv 잠금 파일 (로컬·CI·Docker 재현성 보장)
├── README.md
├── docs/
│   ├── architecture.md
│   ├── demo-recording-guide.md
│   ├── evaluation.md
│   ├── judge.md
│   ├── sft-baseline.md
│   ├── sft-experiment-guide.md
│   ├── team-rules.md
│   ├── train-dev-grading.md
│   └── solutions/               # 해결 기록·아키텍처 결정 노트
├── experimentals/
│   └── .gitkeep
├── configs/
│   ├── evaluation/v1/
│   ├── service/                 # 2계층 서비스 YAML 설정 (base.yaml + local/production/test.yaml)
│   ├── sft-baseline/v1.json
│   └── sft-postthink/
│       ├── v14.json
│       └── v14_train_ids.json
├── deployment/                  # my-cloud ARM64 단일 컨테이너 배포 자산 (Dockerfile.api, compose, Caddyfile, .env.example, deploy_my_cloud.sh)
├── reports/
│   ├── presentation/            # 발표자료 16:9 PDF(findart-qa-presentation.pdf) · HTML/SVG 빌더 · 20분 대본
│   ├── presentation-research.md # 발표 자료 제작용 종합 자료집 (발제·노션·PR·4인 실험·코드 흐름)
│   ├── rag-adoption-decision.md # STEP 5 팀원 4인 RAG 정량 비교 및 실서비스 채택안
│   └── test-results.md          # 공통 Test 200·sft-test-200 공식 평가 결과표
├── scripts/
│   ├── evaluate.py
│   ├── prepare_findart.py
│   ├── prepare_rag_eval.py
│   ├── prepare_semantic_catalog.py # H5 시맨틱 DB(catalog_v2.sqlite3) 준비 CLI (deterministic/llm/copy-from)
│   └── verify_live_hf_endpoint.py # HF vLLM 14B 엔드포인트 4대 검증 CLI (모델 탐색·p0lock·postthink_b512g·8192 클램핑)
├── src/
│   ├── AGENTS.md
│   ├── __init__.py
│   ├── baseline.py
│   ├── corpus.py
│   ├── postthink.py
│   ├── rag/                     # 통합 공용 RAG 패키지 (parsing.py·bm25.py + 승격된 H5 Precision-Span Tool-RAG 코어 crag/)
│   ├── service/                 # FastAPI HTTP/SSE 서버, SQLite 스레드/예산/레이트리밋, PII 마스킹, Langfuse 트레이서
│   ├── evaluation/              # 계층형 평가 패키지 (io, constants, catalog, packet, numeric, grading, calibration, reporting)
│   └── evaluation_reports.py    # 하위 호환 리포팅 파사드
├── tests/
│   ├── test_common_test.py
│   ├── test_evaluation.py
│   ├── test_evaluation_modules.py
│   ├── test_postthink.py
│   ├── test_pure_judge_calibration.py
│   ├── test_rag_assembly.py
│   ├── test_rag_eval_cli.py
│   ├── test_repo_conventions.py
│   └── test_shared_utils.py
├── tests_service/               # 서비스·Adaptive-CRAG 승격·SSE·재개 가능 Runs API·FastAPI·E2E 스모크 테스트
└── web/                         # Vite + React 19 + TypeScript + Tailwind v4 공시 챗봇 SPA
    └── AGENTS.md                # 프론트엔드 전용 규약 (DESIGN.md, tsconfig 분리, Vite SSE 프록시)
```

공통 모듈(`src.*`)은 루트에서 `make setup`(또는 `uv sync`)으로 단일 `.venv`를 동기화하면 경로 조작(`sys.path`) 없이 `uv run python`으로 어디서든 import할 수 있습니다. 데이터 준비 과정에서 각자 환경에 `data/`가 생성됩니다.

## 공통 채점표

Train/Dev 12,016문항과 Test 1,299문항의 기준은 [공통 채점표](configs/evaluation/v1/answer-key.json)에 문항 ID당 한 번씩 저장합니다. 보정용 57문항은 같은 기준을 참조합니다. 아래 데이터 준비를 마친 뒤 `uv run python scripts/evaluate.py check-key`로 전체 채점표를 검증할 수 있습니다. 평소에는 자동 채점하고, 특이사항이 있는 문항만 사후 검토합니다.

## 데이터 준비

프로젝트 루트에서 `uv sync` 완료 후 Python 3.12(`.python-version`) 환경으로 실행합니다. 첫 실행에는 원본을 받을 Hugging Face 접속이 필요합니다.

```bash
uv run python scripts/prepare_findart.py
```

스크립트가 고정 버전의 FinDartBench 원본을 내려받아 SHA-256으로 확인합니다. 이후에는 검증된 로컬 원본을 재사용합니다. 이미 받아 둔 동일 버전의 원본은 `data/raw/data.jsonl`로 옮겨 재사용할 수 있습니다.

| 경로 | 역할 |
| --- | --- |
| `data/raw/data.jsonl` | 자동으로 내려받는 FinDartBench 원본 14,444문항 |
| `data/prepared/rag_documents.jsonl` | RAG 검색용 고유 지문 905개와 원본 출처 |
| `data/prepared/qa_train_dev_candidates.jsonl` | 평가와 동일한 지문을 제외한 학습·개발 후보 12,016문항 |
| `data/prepared/qa_test_candidates.jsonl` | 수업 기준으로 고른 최종 평가 후보 1,299문항 |
| `data/prepared/qa_test_200.jsonl` | 프롬프트·RAG 후보가 답할 [고정된 공통 Test 200문항](configs/evaluation/v1/sets/test-200.json), 질문 ID순 |

SFT 최종 비교는 [SFT 전용 200개 ID](configs/evaluation/v1/sets/sft-test-200.json)를 사용합니다. 질문과 지정 지문 ID, 저장된 P0 답변은 [SFT 평가 가이드](docs/sft-experiment-guide.md)에서 받을 수 있습니다.

[수업 데이터 준비 가이드](https://app.notion.com/p/4-finance-legal-mrc-KoRAG-FinDart-42316981183880f79e70c50c319c3e90?pvs=24)의 평가 ID 목록은 스크립트가 원본에서 재현합니다. 숫자형 `doc_id`를 정렬한 뒤 시드 0으로 섞어 앞 10%를 고르고, 수업 목록과 같은지 해시로 검증합니다. 발견한 동일 지문 70개, 제외한 학습·개발 후보 1,129문항, 제외 후 겹침 0개를 실행 로그에 남깁니다.

문서의 `document_id`는 지문 텍스트의 SHA-256입니다. 같은 텍스트를 한 번만 저장하고 `source_references`에 원본 ID, 회사, 공시 유형을 모읍니다. 검색 색인에는 지문과 출처를 넣고 검색 결과에도 `document_id`를 보존합니다.

QA의 `question_id`는 원본 질문 `id`이며, `expected_document_ids`로 근거 문서를 찾습니다. `reference_answers`에는 참고 답변 후보와 모델명을 보존합니다. 실제 학습·개발 자료와 최종 평가 문항을 확정할 때는 [데이터와 평가 규약](docs/evaluation.md#데이터-분할과-근거)을 따릅니다.

`data/`는 Git에서 제외합니다. 원본 데이터는 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)입니다.

## 로컬 공시 챗봇 시연 실행

데이터 준비(`data/prepared/rag_documents.jsonl`)가 끝난 뒤 서비스 의존성을 설치해 FastAPI 백엔드와 Vite 프론트엔드를 로컬에서 바로 시연할 수 있습니다.

서비스 설정은 `configs/service/`의 **2계층 YAML 프로파일**([`base.yaml`](configs/service/base.yaml) + 환경별 프로파일)과 **6키 비밀 전용 `.env`**([`.env.example`](.env.example))로 분리되어 있습니다. 활성 프로파일에 필요한 비밀 키나 YAML 설정이 누락·오타이면 앱 기동 시점에 즉시 중단(Fail-Fast)됩니다.

```bash
# 1) Python 3.12(.python-version) 단일 가상환경(.venv) + 프론트엔드 의존성 설치
make setup

# 2) 비밀 전용 6키 템플릿 복사 후 필수 비밀 입력 (local 프로파일: HF_CALL_TOKEN, OPENAI_API_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY)
cp .env.example .env

# 3) 풀스택 로컬 개발 서버 동시 실행 (권장: FastAPI API :8001 정적서빙 비활성 + Vite HMR :5173)
#    - 브라우저 접속: http://127.0.0.1:5173 (/api -> 127.0.0.1:8001 자동 프록시, Ctrl+C로 동시 종료)
#    - API 포트 변경이 필요할 때: make dev API_PORT=8002
#    - 비밀 0개 오프라인 모의 풀스택 실행: make dev-mock
#    - 개별 실행이 필요할 때: make server-dev / make web-dev / make server / make server-mock
make dev

# 4) 확정 HF vLLM 14B 엔드포인트(6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1) 4대 검증
make verify-hf-mock
make verify-hf
```

*(전체 Make 타깃 목록은 `make` 또는 `make help`로 확인할 수 있습니다. `make check`로 린트·타입체크·빌드·회귀·서비스·프론트엔드·채점표 전수 검증을 한 번에 실행하며, `make lint`·`make format`·`make test-e2e`로 개별 검사 및 Playwright E2E 검증을 실행할 수 있습니다.)*

- **14B 추론 연동**: 팀 합의 2-Stage Post-Think 기본 실연동, 단일 모델 자동 폴백, 컨텍스트 가드 및 Cold-Start 재시도를 지원합니다.
- **근거·원문 탐색 UX**: 동일 공시의 비연속 발췌를 계층 번호 트리로 묶어 표시하고, 원문 뷰어 하이라이트·점프·표 가로 스크롤로 근거를 바로 확인할 수 있습니다.
- **재개 가능 스트리밍 · 진단**: 백그라운드 Run 프로토콜과 SQLite 영속화로 새로고침·스레드 전환 시에도 답변을 복구하며, 점검 모드에서 PII 마스킹된 진단과 `<think>`를 온디맨드 조회하고, 검색(Luna 포함)과 답변 생성(TTFT·Decode)의 지연 시간을 구분해 표시합니다.
- **상세 계약 · 배포**: API·응답·설정·보안 계약은 [레포 구조와 설계 원칙](docs/architecture.md#4-모델-제출--복원--서비스-응답-최소-규약), 프로덕션 단일 컨테이너·`my-cloud` ARM64 배포 절차는 [프로덕션 배포 가이드](deployment/README.md)를 참고합니다.
