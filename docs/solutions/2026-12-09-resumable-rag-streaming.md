# Compound Learnings — ralph/resumable-rag-streaming

- **Date:** 2026-12-09
- **Branch:** `ralph/resumable-rag-streaming`

## Codebase Patterns
- `src/service/config.py`: `ServiceMetaConfig` is aliased as `ServiceSectionConfig` (`extra="forbid"`, `frozen=True`); new `service:` YAML keys must be wired into both `ServiceMetaConfig`, `ServiceSettings`, and `ServiceSettings.from_components()`.
- `tests_service/` SSE disconnect tests: `httpx.ASGITransport` buffers streaming responses until completion, so mid-stream disconnect tests must drive the ASGI app directly (`http.disconnect`) or use a live server.
- Async generator cancellation: wrap nested async generators (`llm_client.stream_chat`, `_stream_single_stage`) with `contextlib.aclosing` and close OpenAI stream objects in `finally` so `task.cancel()` releases `max_concurrency` semaphores immediately even when suspended at `yield`.
- Node.js Web Streams in `web/src/lib/*.test.ts`: use `pull(controller)` (not synchronous `enqueue`+`error` inside `start()`) when simulating a mid-stream network drop after delivering initial SSE chunks.

## Story Learnings
- **US-001**: Resolve `thread_id` before `start_run()` and pass it into both `ChatRequest` and `ChatRunManager.start_run()` so `ChatRunCreateResponse.thread_id`, SSE payloads, and SQLite threads always match; shut down `run_manager` before `orchestrator` in FastAPI lifespan.
- **US-002**: Keep `rag-api.ts` `parseSseFrame` returning `{ event, data }` (delegating to `resumableStream.parseSseFrame`) to preserve existing unit test contracts while `subscribeChatRun` uses `subscribeRagRun` for `id`/seq tracking.
- **US-003**: On component unmount / React StrictMode double-mount, `AbortError` from `subscriptionsRef` cleanup must leave `running: true` intact so auto-resume re-attaches without losing the run; explicit cancel updates turn state directly before aborting. Playwright browser smoke tests skipped in headless `.venv` (Playwright not installed); manual visual verification recommended when Playwright is available.

## Evaluator Findings
- **[Minor][security] `src/service/run_manager.py:354`** — An unexpected exception's text goes straight to the client: f"응답 생성 중 오류가 발생했습니다: {exc}". This can expose internal details such as hostnames or paths. -> Send a generic Korean message to the client and log the exception on the server only.
- **[Minor][spec] `web/src/components/FindartChatPortal.tsx:800-841 with 690-725`** — Race: clicking '중단' before startChatRun resolves (turn has no runId yet) only marks the turn cancelled on the client. startChatRun then attaches runId/runToken and subscribes, so the backend run is never cancelled and its events still stream into the turn that says it was cancelled. -> After startChatRun resolves, check whether the turn was cancelled; if so, call cancelChatRun and skip attachToRun.
- **[Minor][quality] `web/src/components/FindartChatPortal.tsx:866-897`** — handleDeleteThread sends cancelChatRun and deleteThread in parallel. If the run finishes and saves to SQLite after the delete lands, the thread can reappear on the server. -> Await cancelChatRun (best-effort) before calling deleteThread.
- **[Minor][quality] `web/src/components/rag/resumableStream.ts:217`** — Some code comments in the ported web/ files are in English. AGENTS.md's Korean-comment rule only covers src/, scripts/ and tests/, so this is a consistency issue only. -> Optional: translate the comments for consistency.

## AGENTS.md Promotion Candidates
- [ ] `src/service/config.py`: `ServiceMetaConfig` is aliased as `ServiceSectionConfig` (`extra="forbid"`, `frozen=True`); new `service:` YAML keys must be wired into both `ServiceMetaConfig`, `ServiceSettings`, and `ServiceSettings.from_components()`.
- [ ] `tests_service/` SSE disconnect tests: `httpx.ASGITransport` buffers streaming responses until completion, so mid-stream disconnect tests must drive the ASGI app directly (`http.disconnect`) or use a live server.
- [ ] Async generator cancellation: wrap nested async generators (`llm_client.stream_chat`, `_stream_single_stage`) with `contextlib.aclosing` and close OpenAI stream objects in `finally` so `task.cancel()` releases `max_concurrency` semaphores immediately even when suspended at `yield`.
- [ ] Node.js Web Streams in `web/src/lib/*.test.ts`: use `pull(controller)` (not synchronous `enqueue`+`error` inside `start()`) when simulating a mid-stream network drop after delivering initial SSE chunks.
- [ ] **[Minor][security] `src/service/run_manager.py:354`** — An unexpected exception's text goes straight to the client: f"응답 생성 중 오류가 발생했습니다: {exc}". This can expose internal details such as hostnames or paths. -> Send a generic Korean message to the client and log the exception on the server only.
