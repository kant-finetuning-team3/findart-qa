# Compound Learnings — ralph/ui-ux-polish-and-table-ergonomics

- **Date:** 2026-12-09
- **Branch:** `ralph/ui-ux-polish-and-table-ergonomics`

## Codebase Patterns
- (none)

## Story Learnings
- **US-001**: Symlinked web/node_modules to main repo for offline worktree npm checks; all 41 web tests, tsc -b, and vite build pass.
- **US-002**: Confirmed tsc -b, 41/41 web tests, and vite production build pass; manual visual spot-check on 703px/390px viewports can be done interactively if desired.
- **US-003**: Symlinked data/ in worktree for evaluate.py check-key; all 62 repo tests, 94 service tests, 41 web tests, tsc -b, and vite build pass.

## Evaluator Findings
- **[Minor][spec] `git log e24a1f4..HEAD`** — US-001 and US-002 were already in the base; this branch only adds a docs fix. -> Informational only.
- **[Minor][quality] `web/node_modules, data symlinks`** — The worktree links to the main repo's node_modules and data (gitignored, not committed). -> Keep them untracked.

## AGENTS.md Promotion Candidates
- (none)
