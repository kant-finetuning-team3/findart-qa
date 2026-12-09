# PRD: FinDart QA 저장소 하네스 전면 정비 (Config · Eval · Conventions · Ruff/CI · uv.lock Docker · AGENTS/Docs)

## 1. Introduction / Overview

`findart-qa` 저장소는 코어 평가·데이터 격리·2계층 설정 분리·AST 기반 아키텍처 경계 검사를 잘 갖추고 있으나, 최근 `src/service/`, `web/`, `deployment/`, `uv`/`Makefile`로 빠르게 확장되면서 다음 5가지 영역에 구조적 드리프트와 검증 사각지대가 생겼습니다.

1. **서비스 설정·시크릿 전달 버그:** `src/service/config.py`의 `ServiceSettings.load_base()` 복사·붙여넣기 버그 및 `ServiceSettings` `extra="forbid"` 누락, `configs/service/local.yaml`의 개인 경로(`data/experiments/u_10o0o/...`) 혼입, `src/rag/crag/encoders.py`의 암묵적 `os.getenv("OPENAI_API_KEY")` 의존, 비-튜터 OpenAI 클라이언트의 루프백 `trust_env=False` 누락.
2. **평가·SFT CLI 하네스 일관성:** `src/baseline.py`의 `validate_run_manifest()`/`validate_preference_pair()` 검증 보강, `src/evaluation/` 및 `scripts/evaluate.py`의 `get_config_dir()` vs `DEFAULT_CONFIG_DIR` 혼용, `scripts/prepare_rag_eval.py`의 출력 덮어쓰기 위험, `scripts/verify_live_hf_endpoint.py`의 8192 클램핑 검증 미흡.
3. **컨벤션 테스트·프론트엔드·E2E 사각지대:** `tests/test_repo_conventions.py`의 `src/rag/` stdlib-only 미검증·`reports/`/`deployment/`/`DESIGN.md`/`#anchor` 마크다운 링크 누락(`reports/test-results.md:118`의 깨진 `../src/rag.py` 링크 방치)·`rglob("AGENTS.md")`의 `node_modules`/`.venv` 미제외·`tests_service/` 역참조 미검사, `web/tsconfig.json`의 브라우저/Node 미분리, Playwright E2E 2건의 silent skip.
4. **정적 분석·CI·빌드 재현성 공백:** `ruff` 미설정(전역 실행 기준 79건 경고), `Makefile`의 시스템 `python3`(3.14) vs `uv run python`(3.12) 혼용 및 `web-build` 이전 `tests_service/` 실행 순서 버그, `.github/workflows/ci.yml` 부재, `deployment/Dockerfile.api`의 unpinned `pip install` 빌드(`uv.lock` 미사용), `deployment/deploy_my_cloud.sh` 및 `.gitignore` 잔재.
5. **에이전트 규칙 및 Living Docs 드리프트:** `AGENTS.md`·`src/AGENTS.md`가 `make check`·`uv`·`tests_service/`·`web/`·`deployment/`·`configs/service/` 2계층 계약을 누락하고 있으며, `README.md`·`docs/architecture.md`·`deployment/README.md`에 구형 명령(`pip install -e .`, `python3`) 및 미사용 `LangChain` 표기가 남아 있음.

본 PRD는 타 팀원 실험 폴더(`experimentals/`)를 건드리지 않고 공용 계층 전체의 엔지니어링·에이전트·CI·배포 하네스를 일관되게 강화합니다.

---

## 2. Goals

1. **서비스 설정·시크릿·루프백 무결성 확립:** `ServiceSettings.load_base()` 버그와 `extra="forbid"` 누락을 수정하고, 공용 YAML에서 개인 경로를 제거하며, `OpenAIDenseEncoder` 명시적 키 전달 및 루프백 `trust_env=False`를 모든 HTTP 클라이언트에 통일한다.
2. **하위 호환 유지형 평가/SFT 하네스 보강:** 기존 `experimentals/` 호출부를 깨지 않으면서 `baseline.py` 비중복/선택 Lock 검증, `get_config_dir()` 일관성, `prepare_rag_eval.py` 덮어쓰기 방지(`--force`), `evaluate.py` 루프백 프록시 우회 및 `verify_live_hf_endpoint.py` 클램핑 확인을 적용한다.
3. **자동 컨벤션·프론트·E2E 가드레일 완성:** `tests/test_repo_conventions.py`의 5개 사각지대를 메우고, `web/tsconfig.{app,test}.json` 프로젝트 레퍼런스 분리 및 `make test-e2e`(명시적 Playwright 검증)를 도입한다.
4. **Ruff · `Makefile` · GitHub Actions CI · `uv.lock` Docker 재현성 확보:** `pyproject.toml`에 `ruff`와 `e2e`/`ci` 그룹을 정의하고 기존 경고 0건 정리 후 `make check`와 `.github/workflows/ci.yml`을 구축하며, `Dockerfile.api`를 `uv.lock` 기반으로 전환한다.
5. **`AGENTS.md` 체계 및 Living Docs 100% 동기화:** 루트 `AGENTS.md`, `src/AGENTS.md`, 신규 `web/AGENTS.md`(총합 150줄 이하) 및 `README.md`·`docs/architecture.md`·`deployment/README.md`·`reports/test-results.md`를 최신 코드베이스와 일치시킨다.

---

## 3. User Stories

### US-001: 서비스 설정(`ServiceSettings`) 버그 수정 · 개인 경로 제거 · RAG 키 전달 및 루프백 `trust_env=False` 보강
**Tier:** standard
**Description:** As a FinDart service maintainer, I want `ServiceSettings` strict validation fixed, personal paths removed from shared `local.yaml`, explicit `OPENAI_API_KEY` forwarding into `HybridContextualRetriever`, and loopback `trust_env=False` applied across RAG OpenAI clients so that configuration and secret contracts hold without ambient env leaks.

**Acceptance Criteria:**
- [ ] `src/service/config.py`:
  - `ServiceSettings.model_config`에 `extra="forbid"`를 추가한다(`_SECRET_KWARG_MAP`의 `model_validator(mode="before")`는 유지해 기존 `model_copy(update={"tutor_llm_api_key": ...})` 호환성 보존).
  - `ServiceSettings.load_base()`가 `ServiceFileConfig.load_base(config_dir=config_dir)`를 위임 호출해 실제 검증된 `ServiceFileConfig`를 반환하도록 수정한다.
- [ ] `configs/service/local.yaml`:
  - `paths.dense_cache_dir: "data/experiments/u_10o0o/rag_adaptive_crag/vectors"` 오버라이드를 제거해 `base.yaml`의 `"runtime/vectors"`를 상속한다.
- [ ] `src/rag/crag/hybrid_retriever.py`, `src/rag/crag/encoders.py`, `src/rag/crag/luna_client.py`, `src/service/orchestrator.py`:
  - `HybridContextualRetriever` 및 `DenseChunkStore`에 선택 인자 `dense_api_key: str | None = None`을 추가하고 `FinDartChatOrchestrator`가 `self.settings.secrets.get_openai_api_key()`를 전달해 `dense_backend="openai"` 시 주변 `os.environ` 없이도 동작하도록 한다.
  - `OpenAIDenseEncoder` 및 `LunaClient`가 루프백 `base_url`(`127.0.0.1`, `localhost`, `::1`)일 때 `httpx.Client(timeout=..., trust_env=False)`를 사용하도록 보강한다.
- [ ] `tests_service/test_config_separation.py` 및 관련 서비스 테스트를 갱신·추가한다:
  - `local` 프로파일 `dense_cache_dir == Path("runtime/vectors")` 검증.
  - `ServiceSettings.load_base()`의 `ServiceFileConfig` 반환 및 `extra="forbid"` 동작, `ServiceSettings` 알 수 없는 키워드 거부, `OpenAIDenseEncoder` 명시 키 전달 및 루프백 `trust_env=False` 검증.
- [ ] `uv run python -m unittest discover -s tests_service -v` 통과 및 Typecheck passes.

---

### US-002: 평가 · SFT 유틸 및 CLI 하네스 하위 호환 보강
**Tier:** standard
**Description:** As a FinDart ML engineer, I want backward-compatible leakage/lock validation in `src/baseline.py`, consistent `get_config_dir()` resolution across `src/evaluation/` and `scripts/evaluate.py`, safe no-overwrite defaults in `scripts/prepare_rag_eval.py`, and stronger loopback/clamping checks so that evaluation scripts behave deterministically and safely.

**Acceptance Criteria:**
- [ ] `src/baseline.py`:
  - `validate_run_manifest(manifest, *, forbidden_question_ids=None, enforce_baseline_lock=False, baseline_cfg=None)`를 하위 호환 방식으로 보강한다: 기본 호출에서도 `train_ids`와 `dev_ids`의 교집합을 금지하고, 선택 인자 전달 시 금지 문항 ID 교집합 및 `configs/sft-baseline/v1.json` Lock 항목(`base_model`, `revision`, `prompt_id`, `generation.do_sample is False`, `r <= 16`, `per_device_train_batch_size == 1`)을 검증한다.
  - `validate_preference_pair(pair, *, forbidden_doc_ids=None, forbidden_question_ids=None)`에 금지 문항 ID 검사 선택 인자를 추가한다.
- [ ] `src/evaluation/packet.py`, `src/evaluation/calibration.py`, `scripts/evaluate.py`:
  - `make-key`, `hybrid`, `auto_judge`, `select-key`, `packet`, `calibration`의 모든 설정 경로 조회가 `DEFAULT_CONFIG_DIR` 대신 `get_config_dir()`를 사용하도록 통일한다.
  - `scripts/evaluate.py` `request_json`에서 `_LOCAL_HOSTS` 루프백 호출 시 `urllib.request.ProxyHandler({})`를 적용하고 JSON 디코딩 실패 시 시크릿이 포함되지 않은 진단 에러 메시지를 제공한다.
- [ ] `scripts/prepare_rag_eval.py`:
  - `select-dev-ids`와 `build-inputs`에 `--force` 옵션을 추가하고, `--force` 미지정 시 기존 출력 파일이 있으면 덮어쓰지 않고 오류로 종료한다.
- [ ] `scripts/verify_live_hf_endpoint.py`:
  - `long_input_8192_clamp` 점검이 장문 입력에 대한 클램핑 작동(`max_tokens_clamped` 또는 정상 8192 예산 가드 작동)을 명시 검증하도록 보강한다.
- [ ] `tests/test_shared_utils.py`, `tests/test_evaluation_modules.py`, `tests/test_rag_eval_cli.py`, `tests_service/test_live_hf_verifier.py`에 회귀 테스트를 추가하고 `uv run python -m unittest discover -s tests -v` 및 `tests_service`가 통과한다.
- [ ] Typecheck passes.

---

### US-003: 저장소 컨벤션 AST 테스트 보강 · `web/` `tsconfig` 분리 · E2E 실행 계약 정비
**Tier:** standard
**Description:** As a FinDart repository maintainer, I want all gaps in `tests/test_repo_conventions.py` closed, broken markdown links fixed, `web/tsconfig.json` split into browser/node project references, and Playwright E2E tests explicitly enforceable via `FINDART_REQUIRE_E2E=1` so that architectural, documentation, and frontend boundaries are mechanically enforced.

**Acceptance Criteria:**
- [ ] `tests/test_repo_conventions.py` 보강:
  - `test_src_rag_internal_layering_preserves_stdlib_core`가 `sys.stdlib_module_names`를 사용해 `src/rag/__init__.py`, `src/rag/parsing.py`, `src/rag/bm25.py`의 서드파티 import 0건을 실제 검증한다.
  - `test_tracked_markdown_relative_links_resolve`가 `reports/*.md`, `deployment/*.md`, `DESIGN.md`를 검사 대상에 포함하고, 펜스드 코드 블록 밖의 `#anchor` 프래그먼트도 대상 파일 헤딩 슬러그와 대조 검증한다.
  - `ROOT.rglob("AGENTS.md")`에서 `.git`, `.venv`, `node_modules`, `data`, `runtime` 경로를 제외한다.
  - `test_shared_packages_do_not_import_experimentals`가 `tests_service/`도 검사한다.
  - `configs/service/*.yaml`에 `data/experiments/` 개인 경로가 없음을 검증하는 테스트를 추가한다.
  - `_KOREAN_ENFORCED_DIRS`의 `experimentals/` 대상은 기존 2개 폴더만 유지한다(타 팀원 트랙 미수정).
- [ ] `reports/test-results.md:118`의 깨진 링크 `[`src/rag.py`](../src/rag.py)`를 `[`src/rag/`](../src/rag/)`로 수정하고 `tests/test_rag_assembly.py`·`tests_service/test_orchestrator_stream.py`의 구형 `src/rag.py` 주석을 정리한다.
- [ ] `web/tsconfig.json`을 `web/tsconfig.app.json`(브라우저 DOM 전용, `"types": []`, `*.test.ts(x)` 제외)과 `web/tsconfig.test.json`(Node 타입, `*.test.ts(x)` 포함) 프로젝트 레퍼런스로 분리하고 `npm --prefix web run typecheck`, `npm --prefix web test`, `npm --prefix web run build` 통과를 확인한다.
- [ ] `tests_service/test_e2e_demo_smoke.py`의 Playwright 테스트 2건이 `FINDART_REQUIRE_E2E=1` 환경에서는 미설치 시 skip 대신 명시적으로 실패(`fail`)하고, 기본 실행에서는 기존처럼 skip되도록 정비한다.
- [ ] `uv run python -m unittest discover -s tests -v`, `tests_service`, `npm --prefix web run typecheck`, `npm --prefix web run build`가 모두 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-004: Ruff 린트/포맷 · 의존성 정리 · `Makefile` · GitHub Actions CI · `uv.lock` Docker 배포 정비
**Tier:** hard
**Description:** As a FinDart engineer, I want Ruff lint/format configured and enforced, unused direct `langchain-core` removed, `Makefile` unified on `uv run python` with proper build-before-test ordering, a lightweight GitHub Actions CI workflow added, and `Dockerfile.api` switched to `uv.lock` so that local, CI, and production environments stay reproducible and clean.

**Acceptance Criteria:**
- [ ] `pyproject.toml` 및 `uv.lock`:
  - `[project.optional-dependencies]`에서 미사용 직접 의존성 `"langchain-core"`를 제거하고 `e2e = ["playwright"]`를 추가한다.
  - `[dependency-groups]`에 `lint = ["ruff>=0.11"]`, `ci = ["findart-qa[experiments,service]", { include-group = "lint" }]`, `dev = ["findart-qa[experiments,service,dense-local]", { include-group = "lint" }]`를 정의한다.
  - `[tool.ruff]` 및 `[tool.ruff.lint]` 설정을 추가하고 `uv lock && uv sync`로 `uv.lock`을 갱신한다.
- [ ] `src/`, `scripts/`, `tests/`, `tests_service/`의 모든 Ruff 린트 경고(기존 `B023`, `F401`, `F841`, `SIM115`, `I001`, `RUF100` 등) 및 포맷 차이를 정리해 `uv run ruff check src scripts tests tests_service`와 `uv run ruff format --check src scripts tests tests_service`가 경고 0건으로 통과한다(`experimentals/`는 절대 수정하지 않음, 한국어 주석 규약 유지).
- [ ] `Makefile`:
  - 모든 Python 호출을 `uv run python`으로 통일한다(시스템 `python3` 제거).
  - `lint`, `format`, `test-e2e` 타깃을 추가하고 `.PHONY` 및 `help` 주석을 갱신한다.
  - `check`와 `test`에서 `tests_service/` 실행 전 `web/dist` 빌드가 선행되거나 보장되도록 순서를 바로잡고, `check`에 `lint`를 통합한다.
- [ ] `.github/workflows/ci.yml` 신설:
  - `push`(`main`) 및 `pull_request`(`main`)에서 실행.
  - Node 22(`npm --prefix web ci`, `typecheck`, `test`, `build`) 선행 후 `astral-sh/setup-uv` + Python 3.12 + `uv sync --locked --no-default-groups --group ci` → `ruff check` → `ruff format --check` → `tests/` → `tests_service/` → `verify_live_hf_endpoint.py --mock-local`을 실행한다.
- [ ] `deployment/Dockerfile.api`, `deployment/deploy_my_cloud.sh`, `.gitignore`:
  - `Dockerfile.api` Stage 2를 `uv` + `uv.lock`(`uv sync --locked --no-dev --extra service`, `INSTALL_DENSE_LOCAL=true` 시 `--extra dense-local` 포함) 기반으로 전환하고, 기존 보안/계약(`FROM node:22-alpine`, `FROM python:3.12-slim`, `USER 10001:10001`, 단일 `COPY configs/ ./configs/`, `src.service.app:app`)을 100% 유지한다.
  - `deploy_my_cloud.sh`에서 레거시 `--exclude=.venv-rag/`를 제거하고 `.ruff_cache/`, `.serena/`, `tasks/`, `*.tsbuildinfo`, `findart_qa.egg-info/`를 제외 목록에 추가하며 `--dry-run` 및 문법 테스트를 통과한다.
  - `.gitignore`에 `.ruff_cache/`, `tasks/handoff-*.md`를 추가하고 레거시 `.venv-rag`를 제거한다.
- [ ] `make check` 및 `make verify-hf-mock`이 100% 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-005: `AGENTS.md` 체계 확장 및 Living Docs (`README.md` · `docs/architecture.md` · `deployment/README.md`) 동기화
**Tier:** simple
**Description:** As an AI agent or teammate joining `findart-qa`, I want root `AGENTS.md`, `src/AGENTS.md`, new `web/AGENTS.md`, and core living docs fully aligned with the hardened harness (`make check`, `uv`, `ruff`, `CI`, `configs/service/`, `web/`, `deployment/`) so that documentation never drifts from enforced behavior.

**Acceptance Criteria:**
- [ ] `AGENTS.md` 현행화: `make check`/`make lint`/`make test-e2e`/`uv run python` 검증 명령, `web/`·`deployment/`·`tests_service/`·`runtime/` 경계, 2계층 YAML(`configs/service/*.yaml`) vs 6키 비밀 전용 `.env` 계약, `DESIGN.md` 참조, `tests_service/` 한국어 주석 대상을 간결히 반영한다.
- [ ] `src/AGENTS.md` 현행화: 수정 후 필수 검증 명령에 `tests_service/`(`make check`)를 반영한다.
- [ ] `web/AGENTS.md` 신설(20줄 이내): `DESIGN.md` 준수, `tsconfig.{app,test}.json` 분리, `npm --prefix web run typecheck`/`test`/`build`, Tailwind v4 `line-clamp-*`+`block` 금지, Vite SSE `timeout: 0`/`proxyTimeout: 0` 핵심 가드레일을 기재한다.
- [ ] 전체 `AGENTS.md` 합계가 150줄 이하 예산(`tests/test_repo_conventions.py`)을 통과한다.
- [ ] `README.md`: `pip install -e .`를 `uv sync`/`make setup`으로 교체하고 파일 트리(`Makefile`, `DESIGN.md`, `.python-version`, `uv.lock`, `.github/workflows/ci.yml`, `web/AGENTS.md`, `docs/solutions/`, `configs/sft-postthink/v14_train_ids.json`) 및 `make lint`/`format`/`test-e2e` 안내를 최신화한다.
- [ ] `docs/architecture.md`: 구형 미래형 문구("단계적 승격 예정")와 미사용 `LangChain` 표기를 제거하고 실제 `src/rag/`·`src/service/`·`web/`·CI 아키텍처를 반영한다.
- [ ] `deployment/README.md`: bare `python3`를 `uv run python` / `make verify-hf`로 통일하고 `uv.lock` 고정 Docker 빌드를 문서화한다.
- [ ] `experimentals/` 변경 0건, 깨진 상대경로·앵커 마크다운 링크 0건, 최종 `make check` + `make verify-hf-mock` + `deployment/deploy_my_cloud.sh --dry-run` 전체 통과.
- [ ] Typecheck passes.
- [ ] Build passes.

---

## 4. Functional Requirements

- **FR-1 (설정·시크릿 무결성):** `ServiceSettings`는 `extra="forbid"`를 강제하며 `ServiceSettings.load_base()`는 검증된 `ServiceFileConfig`를 반환한다. `configs/service/*.yaml`에는 개인 실험 경로(`data/experiments/`)를 포함할 수 없다.
- **FR-2 (명시적 키 전달·루프백 격리):** `FinDartChatOrchestrator`는 `OPENAI_API_KEY`를 `HybridContextualRetriever`에 명시 전달하며, 모든 루프백 HTTP 클라이언트(`llm_client.py`, `encoders.py`, `luna_client.py`, `evaluate.py`)는 환경 프록시를 우회한다(`trust_env=False` / `ProxyHandler({})`).
- **FR-3 (평가/SFT 하위 호환 보강):** `src/baseline.py`는 기본 호출에서 `train_ids`/`dev_ids` 비중복을 강제하고 선택 인자로 금지 ID 및 `v1.json` SFT Lock을 검증한다. `src/evaluation/`과 `scripts/evaluate.py`는 `get_config_dir()`로 설정 경로를 일원화하고 `scripts/prepare_rag_eval.py`는 `--force` 없이 기존 출력을 덮어쓰지 않는다.
- **FR-4 (기계적 컨벤션·웹/E2E 가드):** `tests/test_repo_conventions.py`는 `src/rag/` stdlib-only 코어, 확장 마크다운 파일·`#anchor` 링크, `tests_service/` 역참조 금지, `AGENTS.md` 스캔 제외 경로, 공용 YAML 개인 경로 금지를 검증한다. `web/`은 앱/테스트 `tsconfig`를 분리하고, Playwright E2E는 `FINDART_REQUIRE_E2E=1`로 명시 실행을 지원한다.
- **FR-5 (Ruff · Makefile · CI · Lock Docker):** `ruff` 린트·포맷이 `pyproject.toml`과 `make check`·`.github/workflows/ci.yml`에 통합되며, `Makefile`은 `uv run python` 및 올바른 빌드 선행 순서를 따르고, `Dockerfile.api`는 `uv.lock`으로 의존성을 고정한다.
- **FR-6 (문서 및 에이전트 규칙 동기화):** `AGENTS.md` 체계(총 150줄 이하)와 `README.md`·`docs/architecture.md`·`deployment/README.md`·`reports/test-results.md`가 코드베이스와 100% 일치한다.

---

## 5. Non-Goals (Out of Scope)

- `experimentals/` 하위 타 팀원 및 본인 과거 실험 코드·노트북·아티팩트 수정 또는 삭제.
- Python 정적 타입체커(`mypy`/`pyright`) 또는 프론트엔드 린터(`eslint`/`biome`) 신규 도입.
- 로컬 Git Hook(`.pre-commit-config.yaml`) 도입.
- `web/` DOM 컴포넌트 테스트(`jsdom`/`@testing-library/react`) 추가.
- Docker 베이스 이미지의 `@sha256` manifest digest 고정(멀티아키텍처 태그 `node:22-alpine`/`python:3.12-slim` 유지).
- 로컬 디스크의 `data/experiments/u_10o0o/rag_adaptive_crag/vectors`(505MB) 자동 이동/삭제.

---

## 6. Design Considerations

- 루트 `DESIGN.md` 및 기존 UI/UX 동작은 변경하지 않는다(`web/` 변경은 `tsconfig` 분리 및 `web/AGENTS.md` 추가에 한정).
- `python-project-kit` 표준(단일 루트 `.venv`, 2계층 YAML vs 비밀 전용 `.env`, `Makefile` 표준, 루프백 `trust_env=False`, 루트 앵커 `.gitignore`)을 준수한다.

---

## 7. Technical Considerations

- **선행 커밋 주의:** 현재 로컬 `main` 워킹트리에 동시 작업 중인 `ondemand-thread-diagnostics` 변경분이 있으므로, 해당 작업이 `main`에 커밋된 뒤 `ralph-tmux`를 실행해 최신 `main` 기준으로 `ralph/repo-harness-hardening` 워크트리를 생성한다.
- **CI 경량성:** GitHub Actions CI는 `data/`가 없고 `dense-local`(PyTorch/sentence-transformers)이 무거우므로 `--no-default-groups --group ci`(`experiments` + `service` + `ruff`)로 빠르게 실행하고, 로컬 `make check`는 기존처럼 `evaluate.py check-key`까지 포함한다.
- **`uv.lock` 동기화:** `US-004`에서 `pyproject.toml` 수정 후 반드시 `uv lock && uv sync`를 실행해 로컬 `.venv`와 `uv.lock`을 일치시키며, `Dockerfile.api`의 `uv` 버전은 현재 검증된 `0.12.5`로 핀 고정한다.
- **한국어 주석 규약:** `src/`, `scripts/`, `tests/`, `tests_service/`에 추가하는 모든 docstring과 `#` 주석은 한국어로 작성한다.

---

## 8. Success Metrics

- `make check` 100% PASS (`ruff check`, `ruff format --check`, `web typecheck`, `web test`, `web build`, `tests/`, `tests_service/`, `evaluate.py check-key`).
- `make verify-hf-mock` 및 `deployment/deploy_my_cloud.sh --dry-run` 100% PASS.
- `uv run ruff check src scripts tests tests_service` 경고 0건, `uv run ruff format --check` 차이 0건.
- 전체 `AGENTS.md` 합계 ≤ 150줄, 깨진 마크다운 상대경로·`#anchor` 링크 0건.
- `git diff --name-only` 기준 `experimentals/` 변경 0건.

---

## 9. Open Questions

- 없음 (`/grill-me` 9개 설계 분기에서 모든 범위·정책·우선순위 합의 완료).
