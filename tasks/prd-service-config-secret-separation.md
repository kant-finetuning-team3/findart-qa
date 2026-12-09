# PRD: FinDart QA 서비스 설정(YAML) · 비밀(`.env`) 완전 분리 및 Fail-Fast 단일 키 정립

## 1. Introduction / Overview

현재 FinDart QA 챗봇 서비스([src/service/config.py](../src/service/config.py))는 총 39개 설정 필드 중 실제 비밀은 5개뿐인데 나머지 34개의 비민감 구조 설정(엔드포인트 URL, 모델 ID, 추론 모드, 토큰 예산, 레이트리밋, 경로 등)까지 모두 `.env` 평면 환경변수로 관리하고 있습니다. 또한 아래와 같은 불필요한 별칭·암묵 추론 폴백이 남아 있어 운영·로컬 설정 출처가 불투명하고 오설정 시 조용히 잘못된 모드로 기동될 위험이 있습니다:

- **키 별칭 폴백 3종:** `TUTOR_LLM_API_KEY → HF_CALL_TOKEN → SFT_ENDPOINT_TOKEN → HF_TOKEN`, `DEFAULT_PROFILE → FINDART_DEFAULT_PROFILE`, `LANGFUSE_HOST → LANGFUSE_BASE_URL`
- **암묵 추론 폴백 4종:** `TUTOR_LLM_PROVIDER` 빈값 → `mock` 자동 추론, `TUTOR_LLM_MODEL` 빈값 → `auto` 추론, `OpenAICompatTutorLLM` 키 누락 → `"not-needed"` 더미 주입, `LANGFUSE_ENABLED=true`인데 키 없어도 조용히 비활성화

본 PRD는 실무 표준(**LiteLLM `config.yaml` + `.env`**, **Spring Boot/Qdrant/`oraeweb-kit` 2계층 YAML 프로파일**, **Kubernetes ConfigMap vs Secret + Fail-Fast**, **Pydantic v2 `SecretStr` + `extra="forbid"`**)에 따라 **비민감 설정은 Git 추적 YAML(`configs/service/*.yaml`)로, 진짜 비밀만 `.env`(고정 5개 키 + `FINDART_ENV`)로 완전 분리**하고, 설정 누락·오타 시 기동 단계에서 즉시 실패(Fail-Fast)하도록 리팩토링하는 요구사항을 정의합니다.

---

## 2. Goals

1. **설정 vs 비밀 물리적 완전 분리:** 비민감 서비스 설정 34개는 `configs/service/{base,local,production,test}.yaml`에서만 관리(`extra="forbid"`)하고, `.env`에는 실제 비밀 5개(`HF_CALL_TOKEN`, `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `DEBUG_PIN`)와 환경 스위치(`FINDART_ENV`)만 남긴다.
2. **키 별칭 및 암묵 추론 폴백 0개 (Fail-Fast):** 14B 추론 엔드포인트 토큰을 단일 키 `HF_CALL_TOKEN`으로 고정하고, `mock` 자동 추론·`model="auto"`·`"not-needed"` 더미 키를 제거하며, 선택된 YAML 프로파일에 필요한 비밀키가 하나라도 누락되면 누락 키 이름만 명시해 기동 즉시 실패한다.
3. **운영 복원력은 명확히 구분해 보존:** 설정 모호성과 무관한 런타임 장애 복구(vLLM 8192 HTTP 400 `max_tokens` 클램핑·문맥 축약 재시도, HF 502/503/504 Cold-Start 재시도, Langfuse 네트워크 일시 장애 시 fail-open + `runs.jsonl`, OpenAI 콘텐츠 필터 `H1a` 폴백)는 그대로 유지한다.
4. **비밀 누출 구조적 차단:** 모든 비밀 필드는 Pydantic `SecretStr`로 관리해 `str()`/`repr()`/로그/예외 메시지에 평문 비밀이 절대 출력되지 않게 한다.
5. **로컬·운영 실행 단순화:** 기존 로컬 `.env`에 이미 있는 `HF_CALL_TOKEN`과 `OPENAI_API_KEY` 이름 그대로 추가 `.env` 편집 없이 `FINDART_ENV=local`로 즉시 기동하고, `my-cloud` 운영은 `FINDART_ENV=production` + 6줄 비밀 `.env`만으로 기동한다.

---

## 3. User Stories

### US-001: 2계층 YAML 설정(`configs/service/*.yaml`), 비밀 전용 `ServiceSecrets`(`SecretStr`) 및 기동 시 Fail-Fast 교차 검증
**Tier:** hard
**Description:** As a FinDart developer and operator, I want all non-secret service settings versioned in 2-layer YAML profiles (`configs/service/base.yaml` + `local`/`production`/`test.yaml`) strictly separated from `.env` secrets (`ServiceSecrets` with `SecretStr` and zero alias fallbacks) so that configuration typos and missing secrets fail fast at startup with zero ambiguity.

**Acceptance Criteria:**
- [ ] `configs/service/`에 4개 YAML 파일을 생성한다:
  - `configs/service/base.yaml`: 공통 불변 구조 설정(`service`, `llm`[`provider: openai_compat`, `base_url: "https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1"`, `model: "v14_a1_postthink_dual"`, `base_model: "qwen3-14b-base"`, `model_version: "qwen3-14b-postthink-v14"`, `thinking_mode: "adaptive_postthink"`, `think_budget: 512`, `answer_budget: 768`, `max_model_len: 8192`, `max_context_chars: 7200`, `max_tokens: 1024`, `temperature: 0.0`, `timeout_sec: 180.0`, `cold_start_retries: 3`, `max_concurrency: 2`, `extra_body: {}`], `rag`[`default_profile: "adaptive_crag"`, `luna_model: "gpt-6-luna"`, `dense_backend: "kure"`, `dense_model: "nlpai-lab/KURE-v3"`], `observability`[`langfuse_enabled: true`, `langfuse_host: "https://cloud.langfuse.com"`, `langfuse_project_id: ""`, `langfuse_environment: "production"`, `langfuse_release: "0.1.0"`], `security`[`require_debug_pin: true`, `daily_chat_limit: 300`, `rate_limit_per_min: 20`, `debug_pin_rate_limit_per_min: 5`, `feedback_rate_limit_per_min: 30`, `thread_ttl_hours: 24`], `paths`[`data_dir: "data"`, `runtime_dir: "runtime"`, `static_dir: "web/dist"`, `dense_cache_dir: "runtime/vectors"`, `rag_config_path: null`]).
  - `configs/service/local.yaml`: 로컬 오버레이(`service.docs_enabled: true`, `observability.langfuse_enabled: false`, `observability.langfuse_environment: "local"`, `security.require_debug_pin: false`, `paths.dense_cache_dir: "data/experiments/u_10o0o/rag_adaptive_crag/vectors"`).
  - `configs/service/production.yaml`: `my-cloud` 운영 오버레이(`service.docs_enabled: false`, `observability.langfuse_enabled: true`, `observability.langfuse_environment: "production"`, `security.require_debug_pin: true`, `paths.data_dir: "/opt/findart-qa/data"`, `paths.runtime_dir: "/opt/findart-qa/runtime"`, `paths.static_dir: "/app/web/dist"`, `paths.dense_cache_dir: "/opt/findart-qa/runtime/dense-cache"`).
  - `configs/service/test.yaml`: 단위/CI 테스트 오버레이(`llm.provider: "mock"`, `llm.model: "mock-grounded-v1"`, `llm.model_version: "mock-grounded-v1"`, `rag.default_profile: "bm25_top3"`, `rag.dense_backend: "none"`, `observability.langfuse_enabled: false`, `observability.langfuse_environment: "test"`, `security.require_debug_pin: false`, `service.docs_enabled: false`).
- [ ] `.gitignore`에 `runtime`을 추가해 로컬 실행 시 생성되는 `runtime/`이 Git dirty로 잡히지 않게 한다.
- [ ] `src/service/config.py`를 이중 모델 + 교차 검증 구조로 재작성하고 `src/service/__init__.py` 익스포트를 정렬한다:
  - `ConfigValidationError(ValueError)` 정의.
  - `ServiceFileConfig` (`ConfigDict(extra="forbid", frozen=True)`): `base.yaml`과 `{env}.yaml`을 딕셔너리 deep-merge하여 로드하며, 미정의 키·오타·잘못된 `FINDART_ENV` 값(`local`|`production`|`test` 외) 시 즉시 `ConfigValidationError`를 발생시킨다. 비민감 설정에 대한 환경변수 덮어쓰기는 수행하지 않는다.
  - `ServiceSecrets` (`ConfigDict(frozen=True)`): 환경변수/dotenv에서 정확히 5개 단일 키(`HF_CALL_TOKEN`, `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `DEBUG_PIN`)만 `SecretStr | None`으로 읽는다. `TUTOR_LLM_API_KEY`, `SFT_ENDPOINT_TOKEN`, `HF_TOKEN`, `FINDART_DEFAULT_PROFILE`, `LANGFUSE_BASE_URL` 등 모든 키 별칭 폴백을 제거한다.
  - `validate_runtime_contract(file_cfg, secrets)`에서 기동 시 Fail-Fast 교차 검증을 수행한다:
    - `llm.provider == "openai_compat"` → `HF_CALL_TOKEN` 필수, `llm.base_url`·`llm.model` 명시 필수(`"auto"`·공백 금지).
    - `llm.provider == "openai_compat"` 및 `llm.thinking_mode in {"postthink_b512g", "adaptive_postthink"}` → `llm.base_model` 명시 필수.
    - `rag.default_profile == "adaptive_crag"` 또는 `rag.dense_backend == "openai"` → `OPENAI_API_KEY` 필수.
    - `observability.langfuse_enabled is True` → `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `observability.langfuse_host` 필수.
    - `security.require_debug_pin is True` → `DEBUG_PIN` 필수(4자 이상).
    - 누락·위반 항목을 모두 모아 정확한 키 이름만 포함한 `ConfigValidationError`를 발생시키며 비밀 값은 절대 메시지에 포함하지 않는다.
  - `ServiceSettings.load(env_name=None, *, config_dir=None, env=None, load_dotenv_file=False)`를 새 표준 로더로 제공한다(`env_name` 미지정 시 `env["FINDART_ENV"]` 참조, 미설정 시 `"local"`). *(주의: US-002에서 전체 호출부와 테스트를 일괄 전환·삭제할 때까지 기존 `from_env()` 시그니처만 임시 유지해 US-001 시점에도 전체 `tests_service/` 게이트가 100% 통과하도록 보장한다.)*
  - `ServiceSettings`의 `repr()`/`str()` 출력에 어떠한 `SecretStr` 평문 값도 노출되지 않는다.
- [ ] `tests_service/test_config_separation.py`를 신설해 ① 4개 YAML(`local`/`production`/`test` + `base` deep-merge) 정상 파싱, ② YAML 미정의 키 오타 시 `extra="forbid"` 즉시 차단, ③ 별칭 키(`TUTOR_LLM_API_KEY`, `SFT_ENDPOINT_TOKEN`, `HF_TOKEN`, `LANGFUSE_BASE_URL`, `FINDART_DEFAULT_PROFILE`)가 무시됨을 확인, ④ 각 교차 검증 실패 케이스별 누락 키명 에러 및 `SecretStr` 마스킹(`repr`/`str` 평문 비노출)을 검증한다.
- [ ] 모든 주석·docstring이 한국어이며 `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service/test_config_separation.py -v`가 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-002: 런타임 모듈(`llm_client`, `app`, `orchestrator`, `tracing`), 검증 CLI 및 기존 서비스 테스트의 폴백 제거 정합화
**Tier:** standard
**Description:** As a FinDart maintainer, I want `llm_client.py`, `app.py`, `orchestrator.py`, `tracing.py`, `scripts/verify_live_hf_endpoint.py`, and the entire `tests_service/` suite aligned with the new strict `ServiceSettings.load()` contract so that no `"not-needed"` dummy tokens, `"auto"` model guesses, or legacy env fallbacks remain anywhere in the codebase.

**Acceptance Criteria:**
- [ ] `src/service/config.py`에서 임시 유지했던 레거시 `ServiceSettings.from_env()`와 모든 평면 환경변수 별칭(`TUTOR_LLM_API_KEY`, `SFT_ENDPOINT_TOKEN`, `HF_TOKEN`, `FINDART_DEFAULT_PROFILE`, `LANGFUSE_BASE_URL`, `TUTOR_LLM_*` 평면 파서)을 완전히 삭제한다.
- [ ] `src/service/llm_client.py`를 정리한다:
  - `OpenAICompatTutorLLM`에서 `api_key` 빈값 → `"not-needed"` 더미 폴백을 제거하고, 비어 있으면 `ValueError("HF_CALL_TOKEN이 필요합니다.")`로 즉시 실패시킨다.
  - `model` 기본값 `"auto"` 및 `model == "auto"` 자동 모델 추론 분기를 제거하고 명시적 `model` 문자열을 필수로 받는다(`"auto"` 전달 시 `ValueError`). 단, `discover_models()` 메서드는 `/v1/models` 헬스/진단 확인과 2-Stage `base_model` 가용성 확인 용도로 유지한다.
  - 운영 복원력(vLLM 8192 HTTP 400 `max_tokens` 클램핑·문맥 축약 재시도, HF 502/503/504 Cold-Start 지수 백오프 재시도, `ThinkStreamSplitter`)은 100% 보존한다.
- [ ] `src/service/app.py`, `src/service/orchestrator.py`, `src/service/tracing.py`를 `ServiceSettings.load(load_dotenv_file=True)` 및 `SecretStr` 접근자 기준으로 정렬한다(`tracing.py`는 기동 시 키 검증을 통과한 뒤 런타임 Langfuse 네트워크 장애 시에만 fail-open 유지).
- [ ] `scripts/verify_live_hf_endpoint.py`를 `configs/service/base.yaml` + `HF_CALL_TOKEN` 단일 키 기반으로 정리한다(`TUTOR_LLM_API_KEY`/`SFT_ENDPOINT_TOKEN`/`HF_TOKEN` 폴백 체인과 `--model auto` 기본값 제거, `--env-name`/`--config-dir` 또는 명시적 `--base-url`/`--model`/`--base-model` 오버라이드 지원, 출력 내 비밀값 스크러빙 유지).
- [ ] 기존 서비스 테스트(`tests_service/test_service_core.py`, `tests_service/test_hf_endpoint_client.py`, `tests_service/test_orchestrator_stream.py`, `tests_service/test_fastapi_endpoints.py`, `tests_service/test_e2e_demo_smoke.py`, `tests_service/test_live_hf_verifier.py`)를 `ServiceSettings.load("test")` / 명시적 설정 객체 기반으로 전환하고, `api_key` 누락·`model="auto"` 거부 회귀 테스트를 추가한다.
- [ ] `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service -v`가 전수 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-003: 배포 템플릿(`.env.example`, `compose.production.yaml`, `Dockerfile.api`) 6줄 비밀화 및 Living Docs 동기화
**Tier:** standard
**Description:** As a deployer, I want `.env.example`, `deployment/.env.example`, `deployment/compose.production.yaml`, `deployment/Dockerfile.api`, and all living docs updated to the 2-layer YAML + 6-line secret-only `.env` contract with automated contract tests so that local and `my-cloud` deployments stay clean and drift-free.

**Acceptance Criteria:**
- [ ] 루트 `.env.example`과 `deployment/.env.example`을 **정확히 6개 키(`FINDART_ENV`, `HF_CALL_TOKEN`, `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `DEBUG_PIN`)** 만 포함하는 비밀 전용 템플릿으로 교체한다(비민감 설정 키 0개, 폴백 별칭 안내 0개, 실제 비밀값 0개).
- [ ] `deployment/compose.production.yaml`에서 YAML(`configs/service/production.yaml`)과 중복되는 경로·문서 환경변수(`DATA_DIR`, `RUNTIME_DIR`, `STATIC_DIR`, `DOCS_ENABLED`)를 제거하고 `FINDART_ENV: production`과 `HF_HOME: /opt/findart-qa/runtime/hf-cache`, `env_file: [.env]`만 유지한다.
- [ ] `deployment/Dockerfile.api`에 `COPY configs/service /app/configs/service`가 명시적으로 포함되어 컨테이너 내부에서 `configs/service/{base,production}.yaml`이 정상 로드되도록 보장한다.
- [ ] `tests_service/test_config_separation.py`에 배포 계약 검증 테스트를 추가한다:
  - `.env.example`과 `deployment/.env.example`에서 선언된 키 집합이 정확히 `{"FINDART_ENV", "HF_CALL_TOKEN", "OPENAI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "DEBUG_PIN"}`와 일치함 검증.
  - `deployment/compose.production.yaml`에 `FINDART_ENV: production` 명시 및 중복 `DATA_DIR`/`RUNTIME_DIR`/`STATIC_DIR`/`DOCS_ENABLED` 미존재 검증.
  - `deployment/Dockerfile.api`에 `configs/service` 복사 포함 검증.
  - `configs/service/production.yaml`이 더미 비밀 5개와 함께 `ServiceSettings.load("production", ...)` 교차 검증을 통과하고, 5개 중 하나라도 빠지면 즉시 실패함을 검증.
- [ ] `README.md`, `docs/architecture.md`, `deployment/README.md`를 2계층 YAML(`configs/service/*.yaml`) + 6줄 `.env` + `HF_CALL_TOKEN` 단일 키 + 기동 시 Fail-Fast 계약으로 동기화한다(깨진 상대경로 마크다운 링크 0건).
- [ ] 전수 검증 통과: `python3 -m unittest discover -s tests -v`, `python3 scripts/evaluate.py check-key`, `.venv-rag/bin/python -m unittest discover -s tests_service -v`, `npm --prefix web run typecheck && npm --prefix web run build && npm --prefix web test`.
- [ ] Typecheck passes.
- [ ] Build passes.

---

## 4. Functional Requirements

- **FR-1 (비민감 설정 YAML 단일 소스):** 모든 비민감 서비스 설정은 `configs/service/base.yaml` + `configs/service/{FINDART_ENV}.yaml` deep-merge로만 로드하며, Pydantic `extra="forbid"`로 미정의 키·오타를 기동 시 즉시 차단한다.
- **FR-2 (비밀 전용 `.env` 및 `SecretStr` 보호):** `.env` / 환경변수에서는 오직 `FINDART_ENV`와 5개 비밀 키(`HF_CALL_TOKEN`, `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `DEBUG_PIN`)만 읽으며, 모든 비밀은 Pydantic `SecretStr`로 저장해 `str`/`repr`/로그/에러 메시지에 평문이 노출되지 않게 한다.
- **FR-3 (별칭·암묵 추론 폴백 전면 제거):** `TUTOR_LLM_API_KEY`, `SFT_ENDPOINT_TOKEN`, `HF_TOKEN`, `FINDART_DEFAULT_PROFILE`, `LANGFUSE_BASE_URL` 별칭 체인과 `mock` 자동 추론, `model="auto"`, `"not-needed"` 더미 키 주입을 모두 제거한다.
- **FR-4 (기동 시 Fail-Fast 교차 검증):** 선택된 프로파일의 기능 플래그(`llm.provider`, `llm.thinking_mode`, `rag.default_profile`, `rag.dense_backend`, `observability.langfuse_enabled`, `security.require_debug_pin`)에 따라 필요한 비밀키가 누락되면 누락된 정확한 환경변수 이름 목록을 포함한 `ConfigValidationError`로 기동을 즉시 중단한다.
- **FR-5 (운영 복원력 유지):** vLLM 8192 HTTP 400 `max_tokens` 클램핑/문맥 축약 재시도, HF 502/503/504 Cold-Start 지수 백오프 재시도, Langfuse 네트워크 장애 시 fail-open + `runs.jsonl` 기록, OpenAI 콘텐츠 필터 `H1a` 폴백은 그대로 유지한다.
- **FR-6 (배포·문서 정합성):** `.env.example`, `deployment/.env.example`, `deployment/compose.production.yaml`, `deployment/Dockerfile.api`, `scripts/verify_live_hf_endpoint.py`, `README.md`, `docs/architecture.md`, `deployment/README.md`가 단일 설정 계약과 100% 일치한다.

---

## 5. Non-Goals (Out of Scope)

- 프론트엔드(`web/`) UI/UX 기능 변경 (백엔드 설정 구조 리팩토링이며 HTTP/SSE API 계약은 유지).
- 외부 Secret Manager(AWS Secrets Manager, Vault, Bitwarden 런타임 연동) 도입 — 로컬·`my-cloud` 단일 서버 기준 `.env` 파일 기반 유지.
- `experimentals/` 하위 개인 실험 스크립트 수정.
- 실제 `my-cloud` SSH 원격 배포 실행 또는 라이브 `.env` 파일 수정.

---

## 6. Design Considerations

- **설정 가독성:** `configs/service/base.yaml`은 `service` / `llm` / `rag` / `observability` / `security` / `paths` 6개 논리 섹션으로 구조화하고 한국어 주석으로 허용값과 의도를 명시한다.
- **개발자 경험(DX):** 로컬 개발자는 기존 `.env`(`HF_CALL_TOKEN`, `OPENAI_API_KEY` 보유)를 수정하지 않고 `.venv-rag/bin/uvicorn src.service.app:app --host 127.0.0.1 --port 8000` 한 줄로 바로 `local.yaml` 프로파일을 기동할 수 있다.

---

## 7. Technical Considerations

- **기존 테스트 호환 전환:** `tests_service/`의 6개 테스트 파일 중 `ServiceSettings(...)` 직접 생성 또는 `ServiceSettings.from_env(...)` 호출부를 `ServiceSettings.load("test")` 및 `ServiceSettings.model_copy(...)` / 명시적 생성자로 깔끔히 이관한다.
- **`src/` 규약 준수:** `tests/test_repo_conventions.py`에 따라 `src/service/`, `scripts/`, `tests_service/`의 모든 Python 주석·docstring은 한국어로 작성하고 `experimentals/` import는 0건 유지한다.
- **표준 라이브러리 팀 회귀 보호:** `python3 -m unittest discover -s tests -v`(표준 라이브러리 전용)에 영향을 주지 않도록 `yaml`/`pydantic` 의존은 기존과 동일하게 `src/service/`·`tests_service/`에 격리한다.

---

## 8. Success Metrics

- `.env.example` 및 `deployment/.env.example` 키 개수: **39개 → 6개** (`FINDART_ENV` + 비밀 5개).
- `src/service/` 및 `scripts/verify_live_hf_endpoint.py` 내 레거시 별칭(`TUTOR_LLM_API_KEY`, `SFT_ENDPOINT_TOKEN`, `LANGFUSE_BASE_URL`, `FINDART_DEFAULT_PROFILE`, `"not-needed"`, `model="auto"`) 잔존 건수: **0건**.
- Fail-Fast 검증 테스트: YAML 오타, 잘못된 `FINDART_ENV`, 필수 시크릿 누락 각 케이스 100% 기동 차단 및 `SecretStr` 평문 노출 0건.
- 전수 회귀 통과: `tests/`(58+), `tests_service/` 전체, `evaluate.py check-key`, `web/` typecheck·build·test 100% PASS.

---

## 9. Open Questions

- 없음 (설정 포맷, 완전 분리 강도, 폴백 제거 경계, 단일 토큰 키 `HF_CALL_TOKEN`, `base_url` YAML 배치 모두 확정 완료).
