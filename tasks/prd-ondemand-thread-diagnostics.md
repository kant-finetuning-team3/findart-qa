# PRD: FinDart QA 일반 모드 턴 진단 영속화 및 점검 모드 온디맨드 조회

## 1. Introduction / Overview

현재 FinDart QA 공시 챗봇([src/service/orchestrator.py](../src/service/orchestrator.py), [src/service/app.py](../src/service/app.py), [web/src/components/FindartChatPortal.tsx](../web/src/components/FindartChatPortal.tsx), [web/src/components/DiagnosticsDrawer.tsx](../web/src/components/DiagnosticsDrawer.tsx))은 공개 데모 보안 경계(`DEBUG_PIN`)를 지키기 위해 `점검 모드(debugMode)`가 켜진 상태에서 보낸 요청에만 `include_diagnostics=true`를 전달합니다.

이로 인해 운영자나 개발자가 **일반 모드에서 먼저 질문해 답변을 확인한 뒤, 사후 분석을 위해 `점검 모드`를 켜면** 다음과 같은 불편과 혼선이 발생합니다:

1. **진단 드로어 대량 `—` 표시:** 일반 모드 `done` 응답에 포함된 `trace_id`, `langfuse_trace_url`, `profile`, `model_version`, `latency_ms`만 표시되고, `routing_action`, `adaptive_skip`, `crag_action`, `margin_gap`, `effective_thinking_mode`, `effective_max_tokens`, 단계별 지연(`retrieval`/`luna`/`ttft`/`generation`), `standalone_query`, `tracked_slots`, `Top-k 검색 후보`, `<think>` 추론 원문이 모두 비어(`—` 또는 미렌더링) 버그처럼 보입니다.
2. **오류·복구 턴 메타 손실:**
   - [FindartChatPortal.tsx](../web/src/components/FindartChatPortal.tsx)의 SSE `error` 이벤트 핸들러가 `langfuseTraceUrl`, `thinking`, `diagnostics`를 저장하지 않아 실패 턴 사후 추적이 어렵습니다.
   - Resumable Run TTL 만료 후 `recoverExpiredTurn()`으로 복구된 턴도 `trace_id`만 복원되어 `diagnostics`, `langfuse_trace_url`, `thinking`이 누락됩니다.
3. **보안 경계 유지 제약:** 기존 `GET /api/v1/threads/{thread_id}`는 비인증 엔드포인트(Resumable Run 폴백 복구용)이므로 여기에 `diagnostics`를 그대로 포함하면 `DEBUG_PIN` 격리 원칙([docs/architecture.md](../docs/architecture.md))을 위반합니다.

본 PRD는 **백엔드 SQLite(`threads` 테이블)에 모든 완료·오류 턴의 PII 마스킹된 `diagnostics`(+ `<think>` 원문)를 자동 저장하되 일반 응답에는 노출하지 않고, 프론트엔드가 `점검 모드` 진입 및 스레드 전환 시 `X-Debug-Pin` 인증된 전용 엔드포인트(`GET /api/v1/threads/{thread_id}/diagnostics`)로 누락된 진단을 일괄 온디맨드 조회·병합**하는 구조를 정의합니다.

---

## 2. Goals

1. **일반 모드 보안 경계 100% 유지:**
   - 일반 모드(`include_diagnostics=false`) 응답과 비인증 `GET /api/v1/threads/{thread_id}`에는 `diagnostics`와 `<think>` 원문을 절대 노출하지 않는다.
   - 신규 진단 조회 API `GET /api/v1/threads/{thread_id}/diagnostics`는 `DEBUG_PIN` 설정 시 `X-Debug-Pin` 상수 시간 검증(`403`) 및 `debug_pin` 스코프 IP 레이트리밋(`429`, 기본 분당 5회)으로 보호한다.
2. **전 완료·오류 턴 진단 서버 영속화 및 PII 보호:**
   - `sufficient`, `clarify`, `evidence_insufficient`, `model_call_failed` 모든 저장 경로에서 `ChatDiagnostics`(`thinking_text` 포함)를 항상 생성해 PII 마스킹 후 SQLite `threads.turn_diagnostics_json`에 저장한다.
   - 기존 SQLite DB(`runtime/service.sqlite3`)를 무중단 자동 마이그레이션(`ALTER TABLE`)하고 스레드 TTL(24시간)·삭제와 수명을 자동 동기화한다.
3. **매끄러운 점검 모드 온디맨드 일괄 Hydration UX:**
   - `점검 모드` ON 전환, 점검 모드 중 스레드 전환, 일반 모드 스트리밍 완료 직후(점검 모드 ON 상태), 만료 복구 턴 모두에서 누락된 진단을 활성 스레드 단위로 1회 자동 조회해 채워 넣는다.
   - 24시간 TTL 만료·취소 턴·도입 이전 기록처럼 서버에 진단이 없는 턴은 무한 재조회하지 않고, 빈 `—` 표 대신 명확한 안내 문구와 확보된 기본 요약(`model_version`, `total`, `Trace ID`, `Langfuse에서 열기`)만 깔끔하게 보여준다.
4. **저장소 규약·회귀 테스트·Living Docs 동기화:**
   - `src/`·`tests_service/` 100% 한국어 주석·docstring, `src/`→`experimentals/` import 0건, 기존 `make check` 게이트 100% 통과 및 [docs/architecture.md](../docs/architecture.md)·[README.md](../README.md) 최신화.

---

## 3. User Stories

### US-001: 백엔드 턴 진단 SQLite 영속화(PII 마스킹·자동 마이그레이션) 및 PIN 인증 조회 API
**Tier:** standard  
**Description:** As a FinDart backend service, I want every completed and failed chat turn's PII-scrubbed `ChatDiagnostics` (including `<think>` text) persisted alongside its thread in SQLite while keeping normal and unauthenticated endpoints untouched, and exposed only via a `X-Debug-Pin`-guarded diagnostics endpoint so that operators can inspect any prior turn securely after enabling Debug Mode.

**Acceptance Criteria:**
- [ ] [src/service/storage.py](../src/service/storage.py) 스키마 및 저장소 메서드를 확장한다:
  - `threads` 테이블에 `turn_diagnostics_json TEXT NOT NULL DEFAULT '{}'` 컬럼을 추가하고, `_init_schema()`에서 기존 SQLite DB에 컬럼이 없으면 `ALTER TABLE threads ADD COLUMN turn_diagnostics_json TEXT NOT NULL DEFAULT '{}'`로 하위 호환 마이그레이션을 수행한다.
  - `save_thread()`에 선택 인자 `turn_diagnostics: Mapping[str, dict[str, Any]] | None = None`을 추가한다(기본 `None` 시 기존 저장값 보존, 전달 시 기존 스레드 진단 맵에 병합).
  - 저장 전 식별자 키(`trace_id`, `langfuse_trace_url`, `document_id`)는 보존하고 나머지 모든 자유 텍스트 문자열(`standalone_query`, `tracked_slots`, `thinking_text`, `fallback_reason`, `thinking_fallback_reason` 등)에 `mask_pii_payload()`를 적용한다.
  - 기존 `get_thread(thread_id)` 반환 구조에는 `turn_diagnostics_json`을 절대 포함하지 않는다.
  - 신규 메서드 `get_thread_diagnostics(thread_id: str) -> dict[str, Any] | None`을 추가해 TTL 만료 검사(만료 시 스레드 삭제 후 `None` 반환)와 `{"thread_id", "diagnostics_by_trace", "updated_at", "expires_at"}` 반환을 구현한다.
- [ ] [src/service/schemas.py](../src/service/schemas.py)에 `ThreadDiagnosticsResponse(thread_id: str, diagnostics_by_trace: dict[str, ChatDiagnostics], updated_at: str, expires_at: str)` 스키마를 추가한다.
- [ ] [src/service/orchestrator.py](../src/service/orchestrator.py)에서 저장 로직을 갱신한다:
  - `stream_chat()`의 3개 영속 경로(단락 `clarify`/`evidence_insufficient`, 오류 `model_call_failed`, 정상 `sufficient`)에서 `request.include_diagnostics` 값과 무관하게 `persisted_diagnostics = self._build_diagnostics(...)`를 생성해 `_persist_turn_and_log(..., diagnostics=persisted_diagnostics)`로 SQLite에 저장한다.
  - 응답 노출은 기존과 동일하게 `public_diagnostics = persisted_diagnostics if request.include_diagnostics else None`으로 분리하여, 일반 모드(`include_diagnostics=False`)에서는 `diagnostics` SSE 이벤트 미발행, `ChatResponse.diagnostics is None`, `thinking_delta` 미발행, `ChatResponse.thinking is None` 계약을 100% 유지한다.
  - `asyncio.CancelledError` 취소 경로는 기존 정책대로 `_persist_turn_and_log()`를 호출하지 않는다(SQLite 미저장 유지).
  - `get_thread_diagnostics(thread_id: str) -> ThreadDiagnosticsResponse | None` 메서드를 추가하고, 개별 레코드 검증 실패 시 해당 `trace_id`만 안전하게 건너뛰도록(fail-open) 처리한다.
- [ ] [src/service/app.py](../src/service/app.py)에 공통 `_enforce_debug_pin_guard()` 헬퍼를 추출하고 신규 엔드포인트 `GET /api/v1/threads/{thread_id}/diagnostics`를 추가한다:
  - `_get_ready_orchestrator()` 검증(미준비 시 `503`).
  - `DEBUG_PIN` 설정 시 `X-Debug-Pin` 상수 시간 검증 및 `debug_pin` 스코프 IP 레이트리밋(`403` / `429` + `Retry-After`) 적용; `DEBUG_PIN` 미설정 시 통과.
  - 일일 채팅 예산(`daily_budget`) 및 채팅 레이트리밋(`scope="chat"`)은 차감하지 않는다.
  - 스레드 미존재 또는 TTL 만료 시 `404` 반환.
  - 응답 헤더에 `Cache-Control: no-store`를 설정한다.
- [ ] [tests_service/test_service_core.py](../tests_service/test_service_core.py), [tests_service/test_orchestrator_stream.py](../tests_service/test_orchestrator_stream.py), [tests_service/test_fastapi_endpoints.py](../tests_service/test_fastapi_endpoints.py)에 단위·통합 테스트를 추가한다:
  - 기존 `threads` 테이블(컬럼 없음) 자동 마이그레이션, 병합 저장, TTL 만료 삭제, `trace_id`/`document_id`/`langfuse_trace_url` 보존 + PII 마스킹 검증
  - 일반 모드(`include_diagnostics=False, include_thinking=False`) 요청 후 응답에는 `diagnostics=None`/`thinking=None`이지만 SQLite에는 `diagnostics`와 `thinking_text`가 저장됨(정상·단락·오류 3경로 모두)
  - 비인증 `GET /api/v1/threads/{thread_id}`에는 진단이 미노출되고, `GET /api/v1/threads/{thread_id}/diagnostics`는 PIN 누락/오류 시 `403`, 5회 초과 오입력 시 `429`, 올바른 PIN 시 `200` + `Cache-Control: no-store`, 만료/삭제 시 `404`, 일일 예산 미차감 검증
- [ ] `src/service/`·`tests_service/` 모든 주석·docstring이 한국어이며, `uv run python -m unittest tests_service/test_service_core.py tests_service/test_orchestrator_stream.py tests_service/test_fastapi_endpoints.py -v` 및 `python3 -m unittest discover -s tests -v`가 통과한다.

---

### US-002: 프론트엔드 온디맨드 일괄 Hydration(`rag-api.ts`, `FindartChatPortal.tsx`) 및 미보관/만료 안내 UX(`DiagnosticsDrawer.tsx`)
**Tier:** standard  
**Description:** As a FinDart operator, I want toggling Debug Mode ON or switching threads to automatically batch-fetch missing turn diagnostics from the server once per thread and cleanly explain unavailable/expired turns instead of showing an all-dash table so that prior normal-mode conversations are immediately inspectable without confusion.

**Acceptance Criteria:**
- [ ] [web/src/lib/rag-api.ts](../web/src/lib/rag-api.ts)를 확장한다:
  - `ThreadDiagnosticsResponseSchema` 및 타입 `ThreadDiagnosticsResponse` 추가.
  - `fetchThreadDiagnostics(threadId, { debugPin?, signal?, fetchImpl? })` 구현: `GET /api/v1/threads/{thread_id}/diagnostics` 호출(`debugPin` 존재 시 `X-Debug-Pin` 헤더 전달), `404` 시 `null` 반환, `403`/`429`/`5xx` 시 `buildFriendlyHttpError()`로 `RagApiError` 발생.
  - 순수 병합 헬퍼 `mergeThreadDiagnosticsIntoTurns(turns, diagnosticsByTrace)` 구현: `!turn.running && !turn.diagnostics && turn.traceId`인 턴에 서버 진단 매칭 시 `diagnostics`, `thinking`(기존 없을 때 `diag.thinking_text`), `langfuseTraceUrl`, `modelVersion`, `latencyMs`, `profile`을 안전하게 보강하고 매칭 결과 메타(`updatedCount`, `hydratedTraceIds`, `missingTraceIds`)를 반환한다.
- [ ] [web/src/components/FindartChatPortal.tsx](../web/src/components/FindartChatPortal.tsx)를 확장한다:
  - `ev.event === "error"` 핸들러에서도 `langfuseTraceUrl`, `thinking`, `diagnostics`를 보존하도록 보완한다(`done` 핸들러와 일관).
  - `debugMode === true`이고 `activeThread`가 있으며 PIN 요구 환경에서 `debugPin`이 확보된 상태에서, 완료되었지만 `diagnostics`가 없고 아직 조회 시도하지 않은 `traceId`를 가진 턴이 1개 이상 존재하면 자동으로 `fetchThreadDiagnostics(activeThread.id, ...)`를 **스레드당 1회 일괄 호출**한다(점검 모드 ON 직후, 점검 모드 중 다른 스레드 선택, 진행 중이던 일반 모드 턴의 완료, 만료 복구 턴 모두 자동 커버).
  - `AbortController`로 스레드 전환·언마운트 시 진행 중 조회를 안전하게 취소한다.
  - `404` 또는 서버 응답에 해당 `traceId`가 없는 턴은 조회 완료(`unavailable`)로 기록해 무한 재요청을 차단한다.
  - `403` 수신 시 기존 `executeQuestion`과 동일하게 `setDebugPin("")`, `setDebugMode(false)`, `setShowPinDialog(true)`로 PIN 재인증을 유도한다.
  - 일시적 네트워크 오류·`429`·`5xx` 시 자동 무한 재시도를 막고 `error` 상태 + 드로어 내 수동 `"다시 시도"` 콜백을 제공한다.
  - 조회로 확보된 `diagnostics`는 `setThreads`를 통해 기존 `localStorage` 저장 흐름에 자연스럽게 반영된다.
- [ ] [web/src/components/DiagnosticsDrawer.tsx](../web/src/components/DiagnosticsDrawer.tsx)를 개선한다:
  - `diagnosticsStatus?: "ready" | "loading" | "unavailable" | "error"` 및 `onRetryFetch?: () => void` optional props를 추가한다(기본값은 `diagnostics ? "ready" : "unavailable"`로 하위 호환 유지).
  - `diagnosticsStatus === "loading"`일 때 헤더에 간결한 로딩 표시(`불러오는 중…`)와 펼침 영역 안내를 보여준다.
  - `diagnostics === null`이고 `unavailable`일 때 펼침 영역에서 **빈 `—` 표를 렌더링하지 않고**, `"저장된 상세 진단 정보가 없습니다. 보관 기한(24시간)이 만료되었거나, 중단된 응답 또는 이전 기록입니다."` 안내 문구와 확보된 기본 요약 메타(`model_version`, `total`, `profile`, `error_code`)만 깔끔하게 표시한다(상단 헤더의 `Trace ID` 복사 버튼과 `Langfuse에서 열기` 링크는 그대로 유지).
  - `diagnostics === null`이고 `error`일 때 안내 문구와 `"다시 시도"` 버튼(`cursor-pointer`, `focus-visible`)을 표시한다.
  - `DESIGN.md` 가드레일(일반 모드 개발자 용어 비노출, 모바일 390px 오버플로 0, 접근성 `aria-expanded`/`focus-visible`)을 준수한다.
- [ ] [web/src/lib/rag-api.test.ts](../web/src/lib/rag-api.test.ts)에 단위 테스트를 추가한다:
  - `ThreadDiagnosticsResponseSchema` 및 `fetchThreadDiagnostics` 정상 `200`(헤더 `X-Debug-Pin` 포함), `404 -> null`, `403`/`429` `RagApiError` 처리 검증
  - `mergeThreadDiagnosticsIntoTurns`의 일반 턴 병합, 이미 진단이 있는 턴 보존, 실행 중(`running: true`) 턴 스킵, 미존재 `traceId` 분류, `thinking_text`·`langfuse_trace_url` 보강 검증
- [ ] `npm --prefix web run typecheck && npm --prefix web test && npm --prefix web run build`가 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-003: 풀스택 E2E 스모크 회귀 테스트, Living Docs 동기화 및 `make check` 최종 검증
**Tier:** simple  
**Description:** As a FinDart maintainer, I want end-to-end tests covering normal-mode chat followed by PIN-authenticated diagnostics hydration and updated living docs so that the contract stays verified across backend, frontend, and documentation.

**Acceptance Criteria:**
- [ ] [tests_service/test_e2e_demo_smoke.py](../tests_service/test_e2e_demo_smoke.py)에 풀스택 E2E 회귀 시나리오를 추가한다:
  - `DEBUG_PIN` 설정 서버에서 일반 모드(`include_diagnostics=false`, PIN 없음)로 턴 1 실행 → 응답의 `diagnostics`는 `None`이고 비인증 `GET /api/v1/threads/{thread_id}`에도 진단 미노출 확인 → PIN 없이 `GET /api/v1/threads/{thread_id}/diagnostics` 호출 시 `403` → 올바른 `X-Debug-Pin`으로 호출 시 `200` + `diagnostics_by_trace[trace_id]`의 `routing_action`, `latency_breakdown`, `candidates`, `thinking_text` 확인.
  - Playwright가 가용한 환경에서 브라우저 시나리오(일반 모드 질문 → 완료 후 점검 모드 ON → `진단 정보` 펼쳤을 때 `routing_action`·`retrieval`·`Top-k 검색 후보` 등이 `—`가 아닌 실제 값으로 표시됨) 검증.
- [ ] Living Docs를 동기화하고 깨진 상대경로 마크다운 링크가 없음을 확인한다:
  - [docs/architecture.md](../docs/architecture.md): `GET /api/v1/threads/{thread_id}/diagnostics` 계약(`X-Debug-Pin`, `debug_pin` 레이트리밋, `Cache-Control: no-store`, `404`), SQLite `threads.turn_diagnostics_json`(PII 마스킹·24h TTL 동기화), 프론트 점검 모드 온디맨드 일괄 Hydration 및 미보관/만료 안내 UX 반영.
  - [README.md](../README.md): 관련 서비스 기능/엔드포인트 요약 최신화.
- [ ] 전체 검증 게이트 `make check` 통과:
  - `python3 -m unittest discover -s tests -v`
  - `uv run python -m unittest discover -s tests_service -v`
  - `npm --prefix web test`
  - `uv run python scripts/evaluate.py check-key`
  - `npm --prefix web run typecheck`
  - `npm --prefix web run build`

---

## 4. Functional Requirements

- **FR-1 (전 턴 진단 자동 생성·저장):** `FinDartChatOrchestrator.stream_chat()`은 `request.include_diagnostics`와 무관하게 `sufficient`, `clarify`, `evidence_insufficient`, `model_call_failed` 경로에서 `_build_diagnostics()`를 항상 호출하고, `thinking_text`를 포함한 전체 `ChatDiagnostics`를 `ServiceStorage.save_thread()`를 통해 `threads.turn_diagnostics_json`에 `trace_id` 키로 병합 저장한다.
- **FR-2 (일반 응답·비인증 스레드 격리):** `request.include_diagnostics=False`인 채팅 응답(`POST /api/v1/chat`, `/api/v1/chat/stream`, `/api/v1/chat/runs`)은 기존과 동일하게 `diagnostics` SSE 이벤트를 발행하지 않으며 `ChatResponse.diagnostics`는 `None`을 유지한다. 비인증 `GET /api/v1/threads/{thread_id}` 역시 `turn_diagnostics_json`을 반환하지 않는다.
- **FR-3 (저장 전 PII 마스킹):** `ServiceStorage.save_thread()`는 `turn_diagnostics_json` 직렬화 전 `trace_id`, `langfuse_trace_url`, `document_id` 식별자 키를 제외한 모든 문자열 필드에 `mask_pii_payload()`를 적용한다.
- **FR-4 (기존 SQLite DB 무중단 마이그레이션 및 TTL 동기화):** `ServiceStorage._init_schema()`는 `PRAGMA table_info(threads)`로 `turn_diagnostics_json` 컬럼 유무를 확인해 누락 시 자동 `ALTER TABLE`한다. 스레드 TTL(24시간) 만료 또는 `DELETE /api/v1/threads/{thread_id}` 시 진단 데이터도 동일 레코드에서 원자적으로 삭제된다.
- **FR-5 (PIN 인증 진단 조회 API):** `GET /api/v1/threads/{thread_id}/diagnostics`는 `DEBUG_PIN` 설정 시 `X-Debug-Pin` 상수 시간 검증 및 `debug_pin` 스코프 IP 레이트리밋(기본 5회/분)을 강제하며, 채팅 예산/채팅 레이트리밋은 차감하지 않는다. 스레드 미존재/만료 시 `404`, 성공 시 `ThreadDiagnosticsResponse`와 `Cache-Control: no-store`를 반환한다.
- **FR-6 (프론트 온디맨드 일괄 Hydration):** `FindartChatPortal`은 `debugMode === true`이고 인증 상태가 준비된 상태에서 활성 스레드에 `diagnostics`가 비어 있는 완료 턴(`!running && !diagnostics && traceId`)이 존재하면 `fetchThreadDiagnostics()`를 스레드당 1회 자동 호출해 일괄 병합한다(점검 모드 ON, 스레드 전환, 스트리밍 완료, 만료 복구 턴 포함).
- **FR-7 (재시도 폭주 방지 및 403/오류 처리):** `404` 또는 서버 맵에 없는 `traceId`는 `unavailable`로 마킹해 동일 세션 내 반복 요청을 차단한다. `403` 응답 시 PIN 상태를 초기화하고 `DebugPinDialog`를 다시 띄운다. 네트워크/`429`/`5xx` 오류 시 자동 무한 재시도를 금지하고 수동 재시도 버튼을 제공한다.
- **FR-8 (미보관/만료 턴 안내 UX):** `DiagnosticsDrawer`는 `diagnostics === null`인 턴을 펼쳤을 때 빈 `—` 표 대신 상태별 안내(로딩/보관 만료·중단·이전 기록/일시 오류+다시 시도)와 확보된 기본 요약 메타(`model_version`, `total`, `profile`, `error_code`)를 표시하며, 헤더의 `Trace ID` 복사 및 `Langfuse에서 열기` 링크는 유지한다.
- **FR-9 (오류 턴 SSE 메타 보존):** `FindartChatPortal`의 SSE `error` 이벤트 핸들러는 `langfuseTraceUrl`, `thinking`, `diagnostics`를 유실하지 않고 턴 상태에 저장한다.

---

## 5. Non-Goals (Out of Scope)

- 일반 모드 응답 JSON(`POST /api/v1/chat*`)이나 비인증 `GET /api/v1/threads/{thread_id}`에 `diagnostics` 또는 `<think>`를 직접 포함하는 변경.
- 취소(`cancelled`)된 턴을 SQLite `threads`에 저장하는 정책 변경(기존 정책대로 취소 턴은 SQLite 미저장 유지).
- 24시간 `thread_ttl_hours`를 초과하는 장기 영구 진단 아카이브(장기 관측·검색은 기존 Langfuse를 사용).
- `DEBUG_PIN`을 `localStorage`나 쿠키에 영구 저장하는 인증 방식 변경(기존 메모리 세션 보관 정책 유지).
- `src/rag/` 파이프라인 알고리즘이나 `ChatDiagnostics` 지표 자체의 신규 항목 추가.

---

## 6. Design Considerations

- **기존 컴포넌트 재사용:** 별도 모달이나 새 패널을 만들지 않고 기존 [DiagnosticsDrawer.tsx](../web/src/components/DiagnosticsDrawer.tsx)와 [DebugPinDialog.tsx](../web/src/components/DebugPinDialog.tsx)를 그대로 확장한다.
- **`DESIGN.md` 준수:**
  - 일반 모드(`debugMode === false`)에서는 어떤 경우에도 진단 배지·로딩 인디케이터·개발자 용어(`RRF`, `BM25`, `CRAG`, `trace_id`)가 노출되지 않는다.
  - `DiagnosticsDrawer`의 로딩/안내/재시도 컨트롤은 기존 FinDart Navy(`#1d4354`)·Slate 팔레트, `cursor-pointer`, `focus-visible` 아웃라인, 모바일 `390px` 무오버플로 규칙을 따른다.
- **시각적 일관성:** `diagnostics === null`일 때 기존 2열 표(12개 `—` 행)를 숨기고, 1단 안내 카드 + 확보된 기본 요약 칩(`model_version`, `total`)만 표시해 사용자가 "고장난 표"로 오해하지 않도록 한다.

---

## 7. Technical Considerations

- **스토리지 크기:** `ChatDiagnostics` 1건(후보 5건 + `<think>` 최대 512 토큰 포함)은 약 3~8 KB 수준이며, 스레드 TTL(24시간)로 자동 청소되므로 SQLite WAL 용량 부담은 매우 작다.
- **동시성 안전성:** `ServiceStorage`는 `threading.RLock()`으로 직렬화되어 있으며, `save_thread()`가 `INSERT ... ON CONFLICT DO UPDATE` 단일 트랜잭션 내에서 기존 `turn_diagnostics_json`을 읽어 새 턴을 병합하므로 같은 스레드의 멀티턴 동시 갱신에도 유실이 없다.
- **PII 마스킹 안전성:** `mask_pii_payload()`는 10~16자리 하이픈 숫자 등 자유 텍스트 패턴을 치환하므로, `trace_id`(32자 hex), `langfuse_trace_url`, `candidates[*].document_id`(64자 hex) 키는 마스킹 제외 목록으로 보호해 딥링크·문서 매칭이 절대 변형되지 않게 한다.
- **프론트 `localStorage` 용량:** 이미 `FindartChatPortal`은 최근 24개 스레드(`MAX_STORED_THREADS = 24`)만 `localStorage`에 보관하며, 저장 실패 시 `threadStorage.ts`가 조용히 무시(`try/catch`)하므로 진단 병합 후에도 안전하다.
- **캐시 안전성:** `GET /api/v1/threads/{thread_id}/diagnostics`에 `Cache-Control: no-store`를 부여해 공용 브라우저·프록시 캐시에 PIN 보호 데이터가 잔류하지 않도록 한다.

---

## 8. Success Metrics

- 일반 모드에서 질문 완료 후 `점검 모드` ON 시, 24시간 이내 저장된 모든 완료·오류 턴의 진단 필드(`routing_action`, `latency_breakdown`, `candidates`, `standalone_query`, `tracked_slots`, `<think>`)가 **1회 API 호출로 100% 채워짐**(0개의 불필요한 `—` 표).
- `DEBUG_PIN` 설정 상태에서 비인증 채팅 응답 및 `GET /api/v1/threads/{thread_id}`의 `diagnostics`/`thinking` 노출 건수 **0건**, PIN 미인증 `GET /api/v1/threads/{thread_id}/diagnostics` 차단율 **100% (`403`/`429`)**.
- 만료(`404`)·취소·이전 턴에 대한 중복 API 재호출 **0건** 및 사용자 친화적 안내 문구 표시.
- `make check` 전체 회귀 테스트·타입체크·빌드 통과율 **100%**.

---

## 9. Open Questions

- 현재 핵심 요구사항(조회 시점, 저장 범위, 만료 UI)은 모두 확정되었으며 구현을 막는 미결 사항은 없습니다.
- 향후 스레드 수가 크게 늘어나 `localStorage` 5MB 상한에 근접하는 사례가 생기면 `threadStorage.ts` 저장 시 오래된 스레드의 `diagnostics`만 strip하고 필요 시 서버에서 재조회하도록 후속 최적화할 수 있습니다(현 24개 스레드 한도에서는 불필요).
