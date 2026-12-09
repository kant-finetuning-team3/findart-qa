# Compound Learnings — ralph/ui-ux-polish-and-table-ergonomics

- **Date:** 2026-12-09
- **Branch:** `ralph/ui-ux-polish-and-table-ergonomics`

## Codebase Patterns
- When porting `oraeweb-kit/registry/blocks/rag/` into `web/src/components/rag/`, always preserve FinDart extensions (`submitDisabled`, `submitDisabledMessage`, `statusBanner`, `headerExtra`, `renderTurnFooter`, `renderSourcePanel` with `theme`, `citationGroupBy`, `citationNumbering`), `TRAILING_BROKEN_BR_RE`, `findClosingLinkParen` (for nested parens in `javascript:alert(1)`), `span ?? lineSpan`, and `DESIGN.md` `tabular-nums` on table cells.
- In git worktrees where `web/node_modules` is absent, symlinking `web/node_modules` to the main repo's `web/node_modules` enables offline sandboxed `npm --prefix web` checks.

## Story Learnings
- **US-003**: Avoid literal angle-bracketed URL markdown link syntax (`[<url>]` + `(<url>)`) even inside backticks in tracked docs because `test_tracked_markdown_relative_links_resolve` treats it as a broken relative link; symlink `data` in worktrees for `check-key`.

## Evaluator Findings
- **[Minor][quality] `tasks/prd-ui-ux-polish-and-table-ergonomics.md`** — Untracked PRD file left in the working tree -> Commit it or remove it
- **[Info][quality] `web/src/components/rag/RagChatWorkspace.tsx (brandSubtitle xl:inline; setActiveCitationTurnId(null) on reset/thread change)`** — Small changes beyond the spec -> Harmless; no action needed

## AGENTS.md Promotion Candidates
- [ ] When porting `oraeweb-kit/registry/blocks/rag/` into `web/src/components/rag/`, always preserve FinDart extensions (`submitDisabled`, `submitDisabledMessage`, `statusBanner`, `headerExtra`, `renderTurnFooter`, `renderSourcePanel` with `theme`, `citationGroupBy`, `citationNumbering`), `TRAILING_BROKEN_BR_RE`, `findClosingLinkParen` (for nested parens in `javascript:alert(1)`), `span ?? lineSpan`, and `DESIGN.md` `tabular-nums` on table cells.
- [ ] In git worktrees where `web/node_modules` is absent, symlinking `web/node_modules` to the main repo's `web/node_modules` enables offline sandboxed `npm --prefix web` checks.
