# Compound Learnings — ralph/citation-tree-and-multi-excerpt

- **Date:** 2026-12-09
- **Branch:** `ralph/citation-tree-and-multi-excerpt`

## Codebase Patterns
- `full_source_lines` in `src/rag_crag/assembler.py` is 1-based, while `FilingStructure.raw_lines` and `line_to_section` are 0-based (`start_line - 1`).
- In git worktrees, symlink `.venv-rag -> ../findart-qa/.venv-rag`, `data -> ../findart-qa/data`, and `web/node_modules -> ../../findart-qa/web/node_modules` (all gitignored) and build `web/dist` so `check-key` and `test_e2e_demo_smoke.py` pass.

## Story Learnings
- **US-001**: `test_e2e_demo_smoke.py` requires `web/dist` to exist; all 58 `tests/` and 78 `tests_service/` tests + `compileall` passed.
- **US-002**: `oraeweb-kit` `ralph/rag-citation-tree` was not yet merged in `/home/jake/workspace/projects/oraeweb-kit`, so the core contract was implemented directly in `web/src/components/rag/` per PRD; all 12 web tests, `tsc -b`, `vite build`, and 58 repo tests passed.
- **US-003**: Filter `highlightTargets` by `item.citation.docId === citation.docId` so `docTitle`-grouped siblings from different `docId`s never mis-highlight unrelated line spans; manual visual check on 390px mobile & desktop smooth scroll recommended when running live UI (Playwright python package not installed in `.venv-rag`).

## Evaluator Findings
- **[Minor][spec] `web/src/components/rag/RagChatWorkspace.tsx:356-367 / FindartSourcePanel.tsx chip nav`** — findSiblingCitations groups by citationGroupBy='docTitle', so the chip bar can list excerpts from a different docId that shares the same title. Clicking one of those fetches a new document, which is not the promised 0ms jump. -> Show only same-docId siblings in the chip bar, or mark chips that point to another document.
- **[Minor][quality] `src/service/orchestrator.py:540-580`** — The model context is still labelled '[후보 문서 k]' per document, while source_id is now renumbered per excerpt. If the model cites by document number, Sk can point to a different excerpt than intended. -> Document or align the numbering between context labels and split source_ids (low impact: the prompt does not currently request inline Sk markers).
- **[Minor][quality] `git status`** — Three untracked tasks/prd-*.md files are left in the working tree. -> Commit them or remove them deliberately.

## AGENTS.md Promotion Candidates
- [ ] `full_source_lines` in `src/rag_crag/assembler.py` is 1-based, while `FilingStructure.raw_lines` and `line_to_section` are 0-based (`start_line - 1`).
- [ ] In git worktrees, symlink `.venv-rag -> ../findart-qa/.venv-rag`, `data -> ../findart-qa/data`, and `web/node_modules -> ../../findart-qa/web/node_modules` (all gitignored) and build `web/dist` so `check-key` and `test_e2e_demo_smoke.py` pass.
