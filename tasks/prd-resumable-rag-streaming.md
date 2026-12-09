# PRD: FinDart QA 새로고침 무중단 스트리밍 (`oraeweb-kit` Resumable RAG Run Protocol v1 이식·적용)

## 1. Introduction / Overview

현재 FinDart QA 공시 챗봇([src/service/app.py](../src/service/app.py), [src/service/orchestrator.py](../src/service/orchestrator.py), [web/src/components/FindartChatPortal.tsx](../web/src/components/FindartChatPortal.tsx))은 다음과 같은 스트리밍 단절 한계가 있습니다:

1. **새로고침 시 응답 유실:** `POST /api/v1/chat/stream`이 HTTP `StreamingResponse` 생명주기에 직접 묶여 있어, 2-Stage Post-Think·HF Cold-Start·14B 생성 도중 브라우저를 새로고침하면 백엔드 `stream_chat()` 제너레이터가 취소되고 `_persist_turn_and_log()`(SQLite 저장)에 도달하지 못해 응답이 유실됩니다(단, IP 레이트리밋·일일 예산은 이미 1회 차감됨).
2. **서버 저장본 미복구:** `GET /api/v1/threads/{thread_id}` API가 이미 존재하지만 프론트엔드가 호출하지 않고 `localStorage`만 읽으며, 마운트 시 `loadStoredThreads()`가 `running === true` 턴을 무조건 `"이전 응답이 완료되기 전에 화면이 새로고침되었습니다. 다시 시도해 주세요."`로 덮어씁니다.
3. **스레드 전환 시 강제 중단:** `FindartChatPortal`이 단일 `isRunning` + 단일 `abortControllerRef`만 사용해, 답변을 기다리며 다른 스레드를 보거나 새 대화를 열면 진행 중이던 요청이 즉시 취소됩니다.

본 PRD는 선행 트랙 **`oraeweb-kit`(`ralph/resumable-rag-streaming`)의 Resumable RAG Run Protocol v1**(`RunManager`, `resumableStream.ts`, `threadStorage.ts`, `RagChatWorkspace` 백그라운드 인디케이터)을 `findart-qa`의 FastAPI + SQLite WAL + 2-Stage Post-Think + Vite SPA 환경에 이식·적용하여, **새로고침·네트워크 순단·스레드 전환에도 응답 유실 없이 스트리밍을 이어받고 만료 시 SQLite 최종본까지 자동 복구**하는 완결된 UX를 구축합니다.

---

## 2. Goals

1. **백엔드 실행 분리 & 2-Step Resumable Run API (`POST /api/v1/chat/runs` → `GET /api/v1/chat/runs/{run_id}/stream` → `POST /api/v1/chat/runs/{run_id}/cancel`):**
   - 단일 컨테이너 Uvicorn `--workers 1` 환경에서 `ChatRunManager`가 `orch.stream_chat()`을 독립 `asyncio.Task`로 끝까지 실행해 클라이언트 새로고침 시에도 생성이 중단되지 않고 SQLite `threads`에 정상 저장되게 한다.
   - `POST /api/v1/chat/runs` 시작 시 기존 가드(`X-Debug-Pin`, IP 레이트리밋, 일일 예산)를 1회만 검증하고 `202 Accepted` + `run_id`/`run_token`을 즉시 반환하며, `GET .../stream` 및 `POST .../cancel`은 `X-Run-Token` 헤더(상수 시간 비교)로 보호한다(재구독 시 예산·레이트리밋 재차감 없음, PIN 재입력 불필요).
   - 명시적 `POST .../cancel` 호출 시 백그라운드 태스크와 `OpenAICompatTutorLLM` 세마포어 슬롯이 즉시 해제되고 Langfuse trace가 `cancelled`로 마감된다.
   - 기존 `POST /api/v1/chat` 및 `POST /api/v1/chat/stream`은 100% 하위 호환으로 유지한다.
2. **`oraeweb-kit` 프론트 코어 이식 & 스레드별 백그라운드 스트리밍 UX:**
   - `oraeweb-kit/registry/blocks/rag/`의 `resumableStream.ts`, `threadStorage.ts`, 확장 `types.ts`, `RagChatWorkspace.tsx`(사이드바 진행 배지·재연결 문구)을 `web/src/components/rag/`에 이식하되, 기존 `RagCitationTree`·`citationGrouping.ts`·`FindartSourcePanel` 기능을 100% 보존한다.
   - `FindartChatPortal`에서 스레드별 독립 구독(`Map<threadId, AbortController>`)을 관리해 스레드 전환·새 대화 시에도 진행 중인 스레드의 백그라운드 스트리밍을 유지하고, 새로고침 직후 미완료 턴을 자동으로 `after=<lastEventSeq>`부터 이어받는다.
3. **인메모리 버퍼(10분 TTL) + SQLite `GET /api/v1/threads/{thread_id}` 자동 폴백:**
   - 버퍼 TTL 만료 또는 컨테이너 재시작으로 `404`/`410`을 받으면 자동으로 `GET /api/v1/threads/{thread_id}`를 조회해 SQLite에 저장된 완성본(`trace_id` 또는 질문 매칭)이 있으면 무손실 복구한다.
4. **저장소 규약·보안·회귀 무결성 100% 유지:**
   - `src/`·`tests_service/` 100% 한국어 주석·docstring, `src/`→`experimentals/` import 0건, 2계층 YAML(`extra="forbid"`, `frozen=True`) 설정 계약, `DESIGN.md` 가드레일, `make check` 전수 통과 및 Living Docs 동기화.

---

## 3. User Stories

### US-001: 백엔드 `ChatRunManager` (`src/service/run_manager.py`), 2-Step Resumable Runs API (`app.py`) 및 설정·취소 통합
**Tier:** hard
**Description:** As a FinDart backend service, I want chat runs decoupled from HTTP stream connections via a `ChatRunManager` with sequence-numbered SSE replay, `X-Run-Token` verification, heartbeat, TTL eviction, and explicit task/semaphore cancellation so that browser refreshes never abort 14B generation or lose SQLite persistence.

**Acceptance Criteria:**
- [ ] `configs/service/base.yaml`의 `service` 섹션과 `src/service/config.py`(`ServiceSectionConfig`·`ServiceSettings`)에 2계층 YAML `extra="forbid"` 계약을 유지하며 아래 3개 설정을 추가한다:
  - `run_ttl_sec: 600` (`ge=30`, `le=86400`) — 완료/실패/취소 후 인메모리 버퍼 보존 시간(초)
  - `max_buffered_runs: 200` (`ge=10`, `le=5000`) — 인메모리 버퍼 최대 보관 Run 수
  - `stream_heartbeat_sec: 15.0` (`ge=1.0`, `le=120.0`) — SSE 유휴 keep-alive 코멘트 간격(초)
- [ ] `src/service/schemas.py`에 Resumable Run 스키마를 추가한다:
  - `RunStatus = Literal["running", "completed", "failed", "cancelled"]`
  - `ChatRunCreateResponse(run_id: str, run_token: str, thread_id: str, status: RunStatus, created_at: str)`
  - `ChatRunCancelResponse(run_id: str, status: RunStatus, cancelled: bool)`
- [ ] `oraeweb-kit`(`templates/rag-api/app/rag/run_manager.py`) 패턴을 이식해 `src/service/run_manager.py`를 구현한다(모든 주석·docstring 한국어):
  - `ChatRunManager`는 `start_run(event_factory, *, thread_id)` 호출 시 `run_id`(`run_` + `secrets.token_urlsafe(18)`), `run_token`(`secrets.token_urlsafe(24)`)을 발급하고 독립 `asyncio.Task`로 `orch.stream_chat()`을 실행한다.
  - 모든 `SSEEvent`에 1부터 단조 증가하는 `seq`를 부여해 `id: <seq>\nevent: <event>\ndata: <json>\n\n` 형식으로 버퍼링하며 대기 중인 구독자(`asyncio.Condition`)에게 notify한다.
  - `subscribe(run_id, *, run_token, after=0)`: `hmac.compare_digest`로 토큰 검증(불일치 시 권한 오류, 미존재/만료 시 미존재 오류), `seq > after` replay 후 실행 중이면 실시간 이벤트를 이어서 스트리밍, `stream_heartbeat_sec` 경과 시 `: ping\n\n` 전송(`seq` 미증가). 구독자가 연결을 끊어도 백그라운드 태스크는 취소하지 않는다.
  - `cancel_run(run_id, *, run_token)`: 토큰 검증 후 실행 중인 태스크에 `cancel()`을 요청하고, 취소 완료 시 누적된 부분 답변·출처 메타가 담긴 `cancelled` 터미널 이벤트를 버퍼에 기록·브로드캐스트한다. 이미 종료된 Run에 호출하면 멱등하게 현재 상태를 반환한다.
  - `run_ttl_sec` 및 `max_buffered_runs` 기준 자동 청소와 `shutdown()` 시 활성 태스크 일괄 취소·정리를 제공한다.
- [ ] `src/service/orchestrator.py`의 `stream_chat()`에서 `asyncio.CancelledError` 발생 시 `OpenAICompatTutorLLM` 스트림/세마포어 슬롯이 즉시 해제되고 Langfuse trace가 `status="cancelled"`로 안전하게 마감되도록 처리한다(중간 취소 턴을 완료 턴으로 오인 저장하지 않음).
- [ ] `src/service/app.py`에 Resumable Run 엔드포인트 3종을 추가한다(기존 `POST /api/v1/chat`, `POST /api/v1/chat/stream` 100% 하위 호환 유지):
  - `POST /api/v1/chat/runs` (`202 Accepted`, `ChatRunCreateResponse`): `_get_ready_orchestrator()` + `_enforce_chat_guards()` 1회 실행 후 `thread_id`를 확정해 `run_manager.start_run(...)`을 시작한다.
  - `GET /api/v1/chat/runs/{run_id}/stream`: `X-Run-Token` 검증(`403`), 미존재/만료(`404`), `after: int = 0` 쿼리 + `Last-Event-ID` 헤더 동시 지원(둘 다 있으면 더 큰 유효 정수 사용), `text/event-stream` + `Cache-Control: no-cache`, `Connection: keep-alive`, `X-Accel-Buffering: no`. 예산·레이트리밋·PIN 재검증 없음.
  - `POST /api/v1/chat/runs/{run_id}/cancel` (`ChatRunCancelResponse`): `X-Run-Token` 검증(`403`), 미존재(`404`), 멱등 취소 반환.
  - `lifespan` 종료 시 `await run_manager.shutdown()` 호출.
- [ ] `tests_service/test_resumable_runs.py`를 추가해 아래 시나리오를 검증한다:
  - 2-Step 시작 → 중간 클라이언트 단절 후에도 백그라운드 턴이 끝까지 실행되어 SQLite `GET /api/v1/threads/{thread_id}`에 저장됨
  - 두 번째 구독자가 `after=<seq>` 및 `Last-Event-ID`로 재구독 시 누락·중복 이벤트 0건, `thinking_delta`/`sources`/`delta`/`diagnostics`/`done` 순서 보존
  - 디버그 모드(`X-Debug-Pin` 검증 후 `include_diagnostics=true`, `include_thinking=true`)로 시작한 Run을 PIN 재전송 없이 `X-Run-Token`만으로 재구독 가능하며, 일일 예산은 시작 시 1회만 차감됨
  - `X-Run-Token` 누락/위조 시 `403`, 미존재 및 TTL 만료 시 `404`
  - 실행 중 `POST /api/v1/chat/runs/{run_id}/cancel` 호출 시 태스크 및 `max_concurrency=1` 세마포어 슬롯이 즉시 해제되고 후속 요청이 막히지 않으며 `cancelled` 이벤트 발행 + 2회차 호출 멱등성 확인
- [ ] `src/service/`·`tests_service/` 100% 한국어 주석·docstring이며 `python3 -m unittest discover -s tests -v`, `uv run python -m unittest tests_service/test_resumable_runs.py tests_service/test_fastapi_endpoints.py tests_service/test_orchestrator_stream.py tests_service/test_config_separation.py -v`, `uv run python -m compileall -q src scripts tests tests_service`가 통과한다.
- [ ] Typecheck passes.

---

### US-002: `oraeweb-kit` Resumable 코어 이식(`web/src/components/rag/`) 및 `web/src/lib/rag-api.ts` Runs·Thread API 통합
**Tier:** standard
**Description:** As a FinDart frontend developer, I want the shared `oraeweb-kit` resumable SSE client, thread storage helper, and workspace running indicators integrated with FinDart's Zod-validated Runs and Thread APIs so that the portal can start, resume, cancel, and fallback-recover runs cleanly without regressing citation trees.

**Acceptance Criteria:**
- [ ] `/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`의 신규·확장 코어 모듈(`resumableStream.ts`, `threadStorage.ts`, 확장 `types.ts`, `RagChatWorkspace.tsx` 사이드바 진행 인디케이터 및 재연결 상태 문구, `index.ts`)을 `web/src/components/rag/`로 이식·동기화한다:
  - `findart-qa`에 이미 구현된 `RagCitationTree.tsx`, `citationGrouping.ts`, `RagMarkdown.tsx` 다중 하이라이트, `RagChatTurn` FinDart 확장 필드(`traceId`, `profile`, `thinking`, `langfuseTraceUrl`, `diagnostics`, `latencyMs`, `modelVersion`, `feedbackPending`, `feedbackError`)를 **100% 손실 없이 보존**한다.
  - `RagChatTurn`에 Resumable 선택 필드(`runId?`, `runToken?`, `lastEventSeq?`, `reconnecting?`, `cancelled?`)를 포함한다.
- [ ] `web/src/lib/rag-api.ts`를 확장한다(기존 `streamChat()` 하위 호환 유지):
  - Zod 스키마 추가: `RunStatusSchema`, `ChatRunCreateResponseSchema`, `ChatRunCancelResponseSchema`, `ThreadTurnRecordSchema`, `ThreadResponseSchema`, `SSECancelledPayloadSchema`.
  - `ChatStreamEvent` 유니온에 `{ event: "cancelled"; data: z.infer<typeof SSECancelledPayloadSchema> }`를 추가한다.
  - 공용 `resumableStream.ts`의 프레임 파서(`id:`/`event:`/`data:`)와 재연결 엔진을 재사용해 아래 4개 API 함수를 구현한다:
    - `startChatRun(params)`: `POST /api/v1/chat/runs` 호출(필요 시 `X-Debug-Pin` 포함, 429/403/503 친화적 `RagApiError` 변환).
    - `subscribeChatRun(params)`: `GET /api/v1/chat/runs/{run_id}/stream?after=<seq>` + `Last-Event-ID` + `X-Run-Token` 구독, 각 이벤트의 `seq` 전달(`onEvent(event, seq)`), 순단 시 최대 3회 지수 백오프 자동 재연결 + `onReconnecting` 콜백, `404`/`410`은 `RagRunStreamError("expired")`로 즉시 전파.
    - `cancelChatRun({ runId, runToken })`: `POST /api/v1/chat/runs/{run_id}/cancel` (`X-Run-Token`).
    - `fetchThread(threadId, signal?)`: `GET /api/v1/threads/{thread_id}` 조회 후 `ThreadResponseSchema`로 검증(404 시 `null` 반환).
- [ ] `web/src/lib/rag-api.test.ts` 및 `web/src/lib/resumable-stream.test.ts`에 단위 테스트를 추가한다:
  - SSE `id:`/`event:`/`data:` + `: ping` heartbeat 파싱 및 FinDart `thinking_delta`/`delta`/`cancelled`/`done` 디코딩
  - 중복 `seq` 무시, 네트워크 순단 시 `after` 갱신 자동 재연결, `404`/`410` 만료 에러 즉시 전파
  - `threadStorage`의 `running + runId` 보존, 구형 `running`(runId 없음) 안전 중단, 완료 턴 `runToken` 자동 scrub 검증
  - `fetchThread` 정상 응답 및 404 → `null` 처리 검증
- [ ] `npm --prefix web run typecheck && npm --prefix web test && npm --prefix web run build`가 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-003: `FindartChatPortal` 스레드별 백그라운드 스트리밍·새로고침 자동 재개·SQLite 폴백 복구, E2E 스모크 및 문서 동기화
**Tier:** standard
**Description:** As a FinDart user, I want refreshing the browser or switching threads while a 14B answer is being generated to seamlessly continue streaming without losing the answer, automatically recover completed answers from SQLite if the in-memory buffer expired, and cancel generation only when I explicitly click "중단".

**Acceptance Criteria:**
- [ ] `web/src/components/FindartChatPortal.tsx`를 Resumable Run 프로토콜과 `threadStorage` 기반으로 업그레이드한다:
  - `executeQuestion()`을 2-Step 흐름으로 전환한다: `startChatRun()` → `runId`/`runToken`/`lastEventSeq: 0` 및 확정 `thread_id`를 즉시 상태·`localStorage`에 반영 → `subscribeChatRun()`으로 스트림 구독.
  - 단일 `abortControllerRef`와 전역 `isRunning`을 **스레드별 구독 맵(`subscriptionsRef = useRef<Map<string, AbortController>>(new Map())`)**으로 교체한다:
    - `handleSelectThread()`와 `handleResetChat()`은 진행 중인 다른 스레드의 구독·백그라운드 실행을 끊지 않고 유지한다.
    - `RagChatWorkspace`에 전달하는 `isRunning`은 **현재 활성 스레드**에 `running: true` 턴이 존재하는지로 계산한다.
    - 사이드바 스레드 목록에는 백그라운드 실행 중인 스레드 옆에 진행 인디케이터가 표시된다.
  - 마운트 시 자동 재개: `loadStoredRagThreads()`에서 `running && runId && runToken`인 미완료 턴을 에러로 덮어쓰지 않고 즉시 `subscribeChatRun(afterSeq = turn.lastEventSeq ?? 0)`으로 자동 재연결한다(동일 턴 중복 구독 방지 가드 포함).
  - 만료(`404`/`410`) 시 SQLite 자동 폴백: `fetchThread(threadId)`를 호출해 서버 SQLite `turns`에서 `traceId` 일치 또는 동일 질문의 완료된 최신 턴을 찾으면 `running: false` + 완성된 `answer`/`sources`/`status`/`traceId`로 무손실 복구한다. SQLite에도 없는 경우(컨테이너 재시작 중 실제 유실 등)에만 부분 텍스트를 유지하거나 자연스러운 안내 문구 + 재시도 버튼으로 마감한다.
  - `handleCancelRun()`: 현재 활성 스레드에서 실행 중인 턴의 `cancelChatRun({ runId, runToken })`을 호출하고 해당 스레드 구독을 종료하며, 이미 수신한 부분 `answer`를 유지한 채 `statusLabel: "응답 중단"`으로 마감한다.
  - `handleDeleteThread()`: 삭제 대상 스레드에 실행 중인 턴이 있으면 `cancelChatRun()` + 구독 종료 + `deleteThread()`를 수행한다.
  - `done` / `error` / `cancelled` / 만료 복구 시 해당 턴의 `runToken`을 즉시 `undefined`로 제거하고 `reconnecting: false`로 정리한다.
  - `DESIGN.md` 가드레일(일반 모드 개발자 은어 비노출, 모바일 `390px` 오버플로 0, `cursor-pointer`, `focus-visible`)을 준수한다.
- [ ] `tests_service/test_e2e_demo_smoke.py`에 풀스택 Resumable E2E 회귀 테스트를 추가한다:
  - 빌드된 SPA + FastAPI 실기동 서버 대상 `POST /api/v1/chat/runs` → 중간 연결 종료 → `GET /api/v1/chat/runs/{run_id}/stream?after=<seq>` 완주 및 `GET /api/v1/threads/{thread_id}` 일치 확인, `POST /api/v1/chat/runs/{run_id}/cancel` 동작 확인, 만료 `404` 이후 `GET /api/v1/threads/{thread_id}` 복구 경로 확인.
  - Playwright가 설치된 환경에서는 실제 브라우저에서 질문 전송 → 진행 중 `page.reload()` → 새로고침 오류 배너 없이 완성된 답변이 화면에 자동 렌더링되는 스모크까지 검증한다.
- [ ] Living Docs를 동기화한다(깨진 상대경로 마크다운 링크 0건):
  - `docs/architecture.md`: 신규 Resumable Run 엔드포인트 3종(`POST /api/v1/chat/runs`, `GET /api/v1/chat/runs/{run_id}/stream`, `POST /api/v1/chat/runs/{run_id}/cancel`), `X-Run-Token`·`id: <seq>`·`Last-Event-ID` 규약, `src/service/run_manager.py`, `service.run_ttl_sec`/`max_buffered_runs`/`stream_heartbeat_sec` 설정, 프론트 새로고침 무중단·SQLite 폴백 흐름 반영.
  - `README.md` 및 `deployment/README.md`: `src/service/`·`tests_service/` 구조 요약 및 Resumable Runs 스모크 안내 최신화.
- [ ] 전체 검증 `make check` 통과: `python3 -m unittest discover -s tests -v`, `uv run python -m unittest discover -s tests_service -v`, `npm --prefix web test`, `uv run python scripts/evaluate.py check-key`, `npm --prefix web run typecheck`, `npm --prefix web run build`.
- [ ] Typecheck passes.
- [ ] Build passes.

---

## 4. Functional Requirements

- **FR-1 (백그라운드 Run 분리 실행):** `POST /api/v1/chat/runs`는 가드(PIN·레이트리밋·일일 예산)를 1회 검증한 뒤 즉시 `202` + `{run_id, run_token, thread_id, status, created_at}`를 반환하고, `orch.stream_chat()`을 독립 `asyncio.Task`로 끝까지 실행해 SQLite `threads`에 저장한다.
- **FR-2 (무손실 SSE 재구독):** 모든 SSE 프레임은 1부터 단조 증가하는 `id: <seq>`를 포함하며, `GET /api/v1/chat/runs/{run_id}/stream`은 `after` 쿼리와 `Last-Event-ID` 헤더를 지원해 누락·중복 없이 replay 후 실시간 스트리밍으로 전환한다.
- **FR-3 (`X-Run-Token` 보안 및 폐기):** 스트림 구독·취소 요청은 `X-Run-Token` 헤더를 상수 시간 비교로 검증하며, 프론트엔드는 Run 종료 시 즉시 `localStorage`에서 `runToken`을 제거한다.
- **FR-4 (스레드별 백그라운드 유지 및 명시적 취소):** 스레드 전환·새 대화 시 진행 중인 스레드의 백그라운드 수신과 실행을 유지하고 사이드바 진행 인디케이터를 표시한다. 사용자가 **중단** 버튼을 누를 때만 `POST /api/v1/chat/runs/{run_id}/cancel`로 LLM 실행 및 세마포어 슬롯을 즉시 해제하고 부분 텍스트를 보존한다.
- **FR-5 (만료 시 SQLite 자동 폴백):** 인메모리 버퍼 TTL(10분) 만료 또는 컨테이너 재시작으로 `404`/`410` 수신 시 `GET /api/v1/threads/{thread_id}`로 완성본을 조회해 자동 복구하고, 실제 유실된 경우에만 재시도 안내를 표시한다.
- **FR-6 (하위 호환 및 저장소 규약):** 기존 `POST /api/v1/chat`, `POST /api/v1/chat/stream`, `RagCitationTree`·`FindartSourcePanel` 동작을 100% 보존하며, `src/`·`tests_service/` 한국어 주석·docstring 및 2계층 YAML `extra="forbid"` 계약을 준수한다.

---

## 5. Non-Goals (Out of Scope)

- Redis 등 외부 상태 저장소 도입 (단일 컨테이너 `--workers 1` + 인메모리 버퍼 + 기존 SQLite WAL 폴백으로 완결).
- 멀티 탭 간 실시간 동기화(`BroadcastChannel`) 및 로그인 기반 다중 기기 동기화.
- `src/rag_crag/` 검색·리랭킹·CRAG 알고리즘 또는 14B 프롬프트·모델 파라미터 변경.
- `oraeweb-kit` 저장소 파일 직접 수정 (선행 트랙 `oraeweb-kit` `ralph/resumable-rag-streaming` 완료 후 `findart-qa`로 이식).

---

## 6. Design Considerations

- 루트 [DESIGN.md](../DESIGN.md)의 FinDart 네이비(`#1d4354`) 팔레트, 1px 경계선, `cursor-pointer`, `focus-visible:outline-2`, 모바일 `390px` 수평 오버플로 0 원칙을 준수한다.
- 일반 모드 UI에는 `run_id`, `run_token`, `SSE`, `SQLite`, `서버`, `토큰`, `스냅샷` 같은 개발자 용어를 노출하지 않고 `"이전 답변을 이어서 불러오고 있습니다…"`, `"연결이 잠시 끊어져 답변을 다시 이어받고 있습니다…"`, `"답변 생성 중"` 같은 자연스러운 한국어 안내를 사용한다.

---

## 7. Technical Considerations

- **선행 의존성:** `US-002`는 `/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`에 선행 트랙 `oraeweb-kit` `ralph/resumable-rag-streaming`이 먼저 완료·반영되어 있음을 전제로 이식한다(만약 선행 트랙에 아직 없는 FinDart 전용 확장 `RagCitationTree`·`citationGrouping.ts`는 덮어쓰지 않고 병합 보존한다).
- **Caddy SSE 호환:** 기존 [deployment/Caddyfile.findart.snippet](../deployment/Caddyfile.findart.snippet)의 `flush_interval -1` 및 `X-Accel-Buffering: no`가 `GET /api/v1/chat/runs/{run_id}/stream`에도 동일하게 적용되며, 15초 `: ping\n\n` heartbeat로 프록시 유휴 끊김을 방지한다.
- **세마포어 안전성:** `OpenAICompatTutorLLM`의 `max_concurrency=2` 세마포어는 `async with` 블록 안에서 보호되므로, 명시적 취소(`task.cancel()`) 시 `asyncio.CancelledError`가 `stream_chat()` 밖으로 정상 전파되어 세마포어가 누수 없이 즉시 반환되도록 테스트로 검증한다.

---

## 8. Success Metrics

- 답변 생성 중 클라이언트 단절·새로고침 후 `after`/`Last-Event-ID` 재구독 완주율 **100%** (누락·중복 이벤트 0건).
- 버퍼 만료 후 `GET /api/v1/threads/{thread_id}` SQLite 폴백 복구율 **100%**.
- `X-Run-Token` 미인증 접근 차단률 **100%** (`403`), 종료 턴 `localStorage` `runToken` 잔류 **0건**.
- 명시적 취소 후 `max_concurrency` 세마포어 슬롯 즉시 해제 및 후속 요청 정상 응답.
- `make check` (`tests/`, `tests_service/`, `web test`, `check-key`, `web typecheck`, `web build`) **100% PASS**.

---

## 9. Open Questions

- 없음 (선행 `oraeweb-kit` → 후행 `findart-qa` 이식 순서, 2-Step Runs API + `X-Run-Token`, 스레드별 백그라운드 유지 + 명시적 취소, 인메모리 10분 TTL + SQLite `GET /api/v1/threads/{id}` 폴백 모두 확정).
