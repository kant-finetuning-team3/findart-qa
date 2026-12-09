# Compound Learnings — ralph/findart-chatbot-demo

- **Date:** 2026-12-09
- **Branch:** `ralph/findart-chatbot-demo`

## Codebase Patterns
- Localhost HTTP tests in `.venv-rag` need `NO_PROXY=127.0.0.1,localhost` when a proxy env var is active.
- `tests/test_repo_conventions.py` enforces 100% Korean comments/docstrings across `src/`, `scripts/`, `tests/`, and `tests_service/` and zero `experimentals/` imports in `src/` and `scripts/`.
- Use instance-bound `self._fn = lru_cache(maxsize=1024)(self._fn_uncached)` instead of `@lru_cache` on methods to avoid ruff `B019`.
- Langfuse v5 (`5.3.0`) supports async-safe nested spans via `root.start_observation(...)` wrapped briefly in `propagate_attributes(session_id=...)` without holding OTel context across async `yield` boundaries; `InMemorySpanExporter` enables offline OTel span verification.
- Bind `AsyncOpenAI` and `asyncio.Semaphore` per running event loop so production reuses one pool while repeated `asyncio.run()` calls in unit tests never hit `Event loop is closed`.
- `AdaptiveCRAGWorkflow.run_turn()` mutates `workflow.threads[thread_id]` in place without returning `slot_state`; seed/pop `workflow.threads[thread_id]` under a per-thread lock to keep SQLite the single source of truth.
- On this host (Node v22 + system npm 9.2.0), online `npm install` stalls on slow/hanging registry sockets; align versions with `web/package-lock.json` and run `npm --prefix web install --offline --no-audit --no-fund` using the local `~/.npm/_cacache`.

## Story Learnings
- **US-001**: `route_query` returns `action="search"`, `AdaptiveCRAGWorkflow` exposes `run_turn()`, and `DenseChunkStore` signature keys should default optional fields (`revision`, `max_tokens`, `backend`) for OpenAI embedding compatibility.
- **US-002**: Langfuse v5 OTel attributes JSON-escape non-ASCII chars (`ensure_ascii=True`), so tests inspecting exported spans should `json.loads` string attributes; checking `LANGFUSE_PROJECT_ID` before `client.get_trace_url()` avoids blocking network lookups.
- **US-003**: Keep `status` strictly before `sources` for monotonic SSE event ordering, and bind `AsyncOpenAI`/`asyncio.Semaphore` per running event loop for clean multi-`asyncio.run()` tests.
- **US-004**: Deferring `FinDartChatOrchestrator` instantiation into FastAPI `lifespan` keeps `import src.service.app` free of SQLite side effects, and SPA catch-all routes must explicitly 404 reserved prefixes (`api`, `docs`, `redoc`, `openapi.json`).
- **US-005**: Aligning `web/package.json` with `oraeweb-kit/templates/vite-admin` enabled 1s `--offline` npm install; `verifyDebugPin` returns 403 JSON `{ok: false, pin_required: true}` so parse 403 gracefully before throwing. Manual visual check on desktop/mobile deferred to Playwright smoke in US-007.
- **US-006**: System Node v22.22.1 lacks `--experimental-strip-types`, so bundling `src/**/*.test.ts` via Vite's already-installed `esbuild` into `os.tmpdir()` + `node --test` runs TS unit tests offline in ~150ms. Manual visual check on desktop/mobile deferred to Playwright smoke in US-007.
- **US-007**: Guard `importlib.util.find_spec("playwright.sync_api")` with `find_spec("playwright")` first to avoid `ModuleNotFoundError`. Playwright Python package is not installed in `.venv-rag`, so headless viewport check skipped cleanly; run a quick manual desktop/mobile visual pass after container deployment.

## Evaluator Findings
- **[Minor][security] `src/service/app.py:288-310, src/service/app.py:134-140`** — No failed-attempt limit on /api/v1/debug/verify; wrong-PIN chat requests return 403 before the rate limit is recorded, so DEBUG_PIN can be guessed without limit. -> Apply the IP rate limiter or a failed-attempt counter to PIN checks and return 429 when exceeded.
- **[Minor][security] `src/service/app.py:260-264`** — /api/v1/feedback has no IP rate limit (can flood SQLite and Langfuse scores). -> Reuse check_and_record_rate_limit for feedback.
- **[Minor][security] `src/service/app.py:266-286; src/service/schemas.py:24`** — Thread GET/DELETE is unauthenticated (anyone with the id); clients may supply short, guessable thread_ids. -> Accept server-issued ids only, or require a full uuid4 format.
- **[Minor][quality] `web/tsconfig.tsbuildinfo`** — tsc build cache committed in US-005 and rewritten by every typecheck (working tree is dirty now). -> Untrack it and add *.tsbuildinfo to .gitignore.
- **[Minor][quality] `src/service/masking.py:29-31`** — Account pattern also masks public business registration numbers (123-45-67890 -> [ACCOUNT]) in traces/logs. -> Exclude the 3-2-5 business-number format or require account context.
- **[Minor][quality] `.gitignore:18-19`** — '.venv-rag/' with a trailing slash does not match a symlink; .venv-rag and data show as untracked. -> Add slash-less entries (.venv-rag, data) if these are symlinks.

## AGENTS.md Promotion Candidates
- [ ] Localhost HTTP tests in `.venv-rag` need `NO_PROXY=127.0.0.1,localhost` when a proxy env var is active.
- [ ] `tests/test_repo_conventions.py` enforces 100% Korean comments/docstrings across `src/`, `scripts/`, `tests/`, and `tests_service/` and zero `experimentals/` imports in `src/` and `scripts/`.
- [ ] Use instance-bound `self._fn = lru_cache(maxsize=1024)(self._fn_uncached)` instead of `@lru_cache` on methods to avoid ruff `B019`.
- [ ] Langfuse v5 (`5.3.0`) supports async-safe nested spans via `root.start_observation(...)` wrapped briefly in `propagate_attributes(session_id=...)` without holding OTel context across async `yield` boundaries; `InMemorySpanExporter` enables offline OTel span verification.
- [ ] Bind `AsyncOpenAI` and `asyncio.Semaphore` per running event loop so production reuses one pool while repeated `asyncio.run()` calls in unit tests never hit `Event loop is closed`.
- [ ] `AdaptiveCRAGWorkflow.run_turn()` mutates `workflow.threads[thread_id]` in place without returning `slot_state`; seed/pop `workflow.threads[thread_id]` under a per-thread lock to keep SQLite the single source of truth.
- [ ] On this host (Node v22 + system npm 9.2.0), online `npm install` stalls on slow/hanging registry sockets; align versions with `web/package-lock.json` and run `npm --prefix web install --offline --no-audit --no-fund` using the local `~/.npm/_cacache`.
- [ ] **[Minor][security] `src/service/app.py:288-310, src/service/app.py:134-140`** — No failed-attempt limit on /api/v1/debug/verify; wrong-PIN chat requests return 403 before the rate limit is recorded, so DEBUG_PIN can be guessed without limit. -> Apply the IP rate limiter or a failed-attempt counter to PIN checks and return 429 when exceeded.
- [ ] **[Minor][security] `src/service/app.py:260-264`** — /api/v1/feedback has no IP rate limit (can flood SQLite and Langfuse scores). -> Reuse check_and_record_rate_limit for feedback.
- [ ] **[Minor][security] `src/service/app.py:266-286; src/service/schemas.py:24`** — Thread GET/DELETE is unauthenticated (anyone with the id); clients may supply short, guessable thread_ids. -> Accept server-issued ids only, or require a full uuid4 format.
