# Compound Learnings — ralph/repo-harness-hardening

- **Date:** 2026-12-09
- **Branch:** `ralph/repo-harness-hardening`

## Codebase Patterns
- `tests_service/test_e2e_demo_smoke.py` requires `web/dist` to exist (`npm --prefix web ci --offline && npm --prefix web run build` in fresh worktrees).
- `make check` runs `uv run python scripts/evaluate.py check-key`, which needs `data/prepared/`; in git worktrees, symlink `/data` from the main repo (root-anchored `/data` in `.gitignore` ignores it).
- Loopback URLs (`127.0.0.1`, `localhost`, `::1`) in OpenAI SDK clients must pass `httpx.Client(trust_env=False)` / `httpx.AsyncClient(trust_env=False)` so ambient HTTP proxies cannot hijack localhost traffic.

## Story Learnings
- **US-001**: `ServiceFileConfig.load_base` and `ServiceSettings.load_base` had identical bodies; include surrounding context when editing. `tests_service` requires `web/dist` built first.
- **US-002**: `tests/test_evaluation.py` monkeypatches both `src.evaluation.CONFIG` and `scripts.evaluate.CATALOG` (`common.json`); `_resolve_catalog_path()` preserves compatibility with both patches.
- **US-003**: Archived experiment logs under `experimentals/*/archive/` contain historical `#anchor` links to renamed headings; skipping `#anchor` validation only for archived `experimentals/` keeps `experimentals/` untouched while enforcing strict anchor integrity across all active docs.
- **US-004**: In `tests/test_evaluation.py`, `reviews()` intentionally zips shorter `answers` (`strict=False`); `UV_NO_CACHE=1` + `UV_PYTHON_DOWNLOADS=never` with 2-step `uv sync --locked --no-dev` keeps Docker builds slim and layer-cached.
- **US-005**: Keeping `web/AGENTS.md` to 9 lines keeps total AGENTS.md line count at 67 (well under the 150-line convention limit) while covering all frontend guardrails.

## Evaluator Findings
- **[Minor][quality] `src/rag/crag/encoders.py:159`** — Unrequested OPENAI_BASE_URL environment fallback adds an ambient env read -> Remove it, or source the base URL from config
- **[Minor][quality] `deployment/README.md:118-151`** — Remote smoke-test examples still pipe through bare python3 -m json.tool -> Acceptable; optionally switch to jq
- **[Nit][quality] `tests/test_repo_conventions.py`** — Personal-path check tests both 'data/experiments/' and 'data/experiments'; the first is redundant -> Keep a single condition
- **[Nit][quality] `tasks/prd-repo-harness-hardening.md`** — File is untracked in the working tree -> Commit or delete it per team policy

## AGENTS.md Promotion Candidates
- [ ] `tests_service/test_e2e_demo_smoke.py` requires `web/dist` to exist (`npm --prefix web ci --offline && npm --prefix web run build` in fresh worktrees).
- [ ] `make check` runs `uv run python scripts/evaluate.py check-key`, which needs `data/prepared/`; in git worktrees, symlink `/data` from the main repo (root-anchored `/data` in `.gitignore` ignores it).
- [ ] Loopback URLs (`127.0.0.1`, `localhost`, `::1`) in OpenAI SDK clients must pass `httpx.Client(trust_env=False)` / `httpx.AsyncClient(trust_env=False)` so ambient HTTP proxies cannot hijack localhost traffic.
