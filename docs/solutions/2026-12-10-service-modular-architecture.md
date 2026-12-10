# Compound Learnings — ralph/service-modular-architecture

- **Date:** 2026-12-10
- **Branch:** `ralph/service-modular-architecture`

## Codebase Patterns
- `src/service/infra/__init__.py`는 도메인 리포지토리를 조합하는 `ServiceStorage`를 eager import하지 않고 `__getattr__`로 지연 위임한다(`threads/repository.py` 등이 `infra.sqlite`를 독립 import할 때 순환 초기화를 방지).
- `src/service/infra/sqlite.py`의 `SQLiteDatabase`가 단일 WAL 연결(`conn`)·`RLock`(`lock`)·`clock`·스키마 마이그레이션을 소유하고, 각 도메인 리포지토리(`ThreadRepository`, `FeedbackRepository`, `RateLimitAndBudgetStore`)가 이를 주입받아 공유한다.
- git worktree에서 `test_e2e_demo_smoke.py`와 `npm --prefix web run typecheck`를 실행하려면 `web/node_modules` 링크와 `web/dist` 빌드가 필요하다(둘 다 `.gitignore` 대상).
- `DocumentService`는 `engine_provider`/`catalog_provider` 콜백과 `on_snapshot_updated` 동기화 콜백을 수용하므로 오케스트레이터 초기화 전(`ServiceContainer.build()` 시점)에도 안전하게 조립할 수 있다.
- `src/service/__init__.py`도 `src/service/chat/__init__.py`와 동일하게 `_LAZY_EXPORTS` + `__getattr__`로 지연 재노출해야 `import src.service.chat.events` 같은 리프 모듈 독립 import 시 상위 `app`/`container`/`orchestrator`가 `sys.modules`에 로드되지 않는다.

## Story Learnings
- **US-001**: `infra/__init__.py`에서 `ServiceStorage`를 지연 `__getattr__`로 노출하면 17개 서브모듈 독립 import 시 순환 참조가 0건으로 유지됨. `_normalize_openai_error`·`_trim_last_user_message` 공개 승격으로 private 크로스-임포트 0건 달성.
- **US-002**: `_CompiledOverlayDoc`→`CompiledOverlayDoc`, `_normalize_newlines`→`normalize_newlines`, `_sync_snapshot_views`→`sync_snapshot_views` 공개 승격으로 31개 서브모듈 독립 import 통과 및 private 크로스-임포트 0건 유지. `schemas.py`는 US-003 전까지 명시적 `as` 재노출로 Ruff F401 없이 호환 유지.
- **US-003**: `chat/events.py`를 `chat/schemas.py`의 `RunStatus`만 참조하는 리프 모듈로 분리해 `orchestrator ↔ run_manager` 순환 참조를 완전히 해소하고 39개 서브모듈 독립 import 및 private 크로스-임포트 0건 유지.
- **US-004**: 샌드박스에서 worktree의 git index.lock(메인 저장소 `.git/worktrees/`)이 읽기 전용이라 커밋만 샌드박스 밖에서 실행해야 한다. 검색 함수 패치는 `src.service.chat.retrieval.run_hybrid_no_luna` 모듈 경로로 한다.
- **US-005**: `src/service/__init__.py`를 `__getattr__` 지연 재노출로 전환해 50개 서브모듈 독립 import 속도를 절반으로 단축하고 `chat/events.py` 런타임 리프 격리 달성. Starlette 예외 MRO상 `RunForbiddenError(PermissionError)`는 403, 일반 `PermissionError`는 존재 은폐 404로 분리 매핑됨.
- **US-006**: `sys.modules`에서 `src.service*`만 초기화하며 50개 서브모듈 독립 import를 검증하고, `chat/events.py` 리프 격리만 단일 서브프로세스로 확인하면 전체 불변식 스위트가 ~1.3초에 완료된다.

## Evaluator Findings
- **[Minor][quality] `tests_service/test_service_architecture.py:173-178`** — 테스트가 sys.modules의 src.service* 항목을 지운 뒤 복원하지 않아, 이후 테스트 결과가 실행 순서에 따라 달라질 위험이 있습니다. -> 스냅샷 후 finally에서 복원하거나 subprocess로 격리합니다.
- **[Minor][quality] `src/service/app.py:34`** — 내장 PermissionError가 앱 전체에서 '대화 스레드를 찾을 수 없습니다.' 404로 바뀌어, 스레드와 무관한 오류도 같은 응답으로 가려집니다. -> 스레드 전용 예외 타입으로 매핑 범위를 좁힙니다.

## AGENTS.md Promotion Candidates
- [x] `src/service/infra/__init__.py`는 도메인 리포지토리를 조합하는 `ServiceStorage`를 eager import하지 않고 `__getattr__`로 지연 위임한다(`threads/repository.py` 등이 `infra.sqlite`를 독립 import할 때 순환 초기화를 방지).
- [x] `src/service/infra/sqlite.py`의 `SQLiteDatabase`가 단일 WAL 연결(`conn`)·`RLock`(`lock`)·`clock`·스키마 마이그레이션을 소유하고, 각 도메인 리포지토리(`ThreadRepository`, `FeedbackRepository`, `RateLimitAndBudgetStore`)가 이를 주입받아 공유한다.
- [x] git worktree에서 `test_e2e_demo_smoke.py`와 `npm --prefix web run typecheck`를 실행하려면 `web/node_modules` 링크와 `web/dist` 빌드가 필요하다(둘 다 `.gitignore` 대상).
- [x] `DocumentService`는 `engine_provider`/`catalog_provider` 콜백과 `on_snapshot_updated` 동기화 콜백을 수용하므로 오케스트레이터 초기화 전(`ServiceContainer.build()` 시점)에도 안전하게 조립할 수 있다.
- [x] `src/service/__init__.py`도 `src/service/chat/__init__.py`와 동일하게 `_LAZY_EXPORTS` + `__getattr__`로 지연 재노출해야 `import src.service.chat.events` 같은 리프 모듈 독립 import 시 상위 `app`/`container`/`orchestrator`가 `sys.modules`에 로드되지 않는다.
