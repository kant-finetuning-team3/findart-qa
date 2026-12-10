# Compound Learnings — ralph/docs-hygiene-and-harness-boundaries

- **Date:** 2026-12-10
- **Branch:** `ralph/docs-hygiene-and-harness-boundaries`

## Codebase Patterns
- (none)

## Story Learnings
- **US-001**: 워크트리에서 `npm --prefix web ci --offline`으로 `web/node_modules`를 설치해야 `tsc -b` 타입체크가 동작함
- **US-002**: 전체 AGENTS.md 합계는 67줄(예산 150줄 이하)로 유지되었으며 `audit_docs.py . --strict`가 ERROR 0건·WARN 0건으로 통과함
- **US-003**: 워크트리에서 `make check`의 `check-key`까지 완주하려면 메인 레포의 `data/`를 심볼릭 링크로 연결하면 됨(`data/`는 gitignored)

## Evaluator Findings
- (none)

## AGENTS.md Promotion Candidates
- (none)
