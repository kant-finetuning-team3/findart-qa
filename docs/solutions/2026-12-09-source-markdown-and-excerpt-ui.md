# Compound Learnings — ralph/source-markdown-and-excerpt-ui

- **Date:** 2026-12-09
- **Branch:** `ralph/source-markdown-and-excerpt-ui`

## Codebase Patterns
- `RagHighlightTarget` accepts both `span` (oraeweb-kit) and `lineSpan` (FinDart); `groupHighlightedBlocks` and `RagMarkdown` resolve `target.span ?? target.lineSpan`.
- `RagNumberedCitation` populates both `itemIndex`/`displayNumber` (FinDart) and `excerptIndex`/`displayIndex` (oraeweb-kit), and `RagCitationGroup` populates both `key` and `groupKey`.
- In `markdownParser.ts`, link paren matching must track balanced parentheses (`findClosingLinkParen`) so URLs with parens and `javascript:alert(1)` don't leak trailing `)`.

## Story Learnings
- **US-001**: Worktree needs `web/node_modules -> ../../findart-qa/web/node_modules`; `findClosingLinkParen` with balanced depth fixes `javascript:alert(1)` trailing `)` leak; trailing truncated `<br` at snippet end should be stripped in `formatSnippetPreview`/`sanitizeInlineLabel`.
- **US-002**: Wrap `RagMarkdown` document/excerpt cards inside `grid min-w-0` + `min-w-0 overflow-hidden` so wide pipe tables and negative-margin edge-bleed bands (`-mx-4`) stay clipped cleanly at 390px mobile width. Manual visual check recommended for desktop drag-resize smoothness and 390px mobile viewport alignment.
- **US-003**: Worktree also needs `data -> ../findart-qa/data` symlink (gitignored) so `uv run python scripts/evaluate.py check-key` and `make check` can read `data/prepared/qa_train_dev_candidates.jsonl`.

## Evaluator Findings
- **[Minor][quality] `web/src/components/rag/index.ts`** — The type SubscribeRagRunResult was removed from the shared index exports, which the task did not ask for. -> Export the type from index.ts again so the public API does not shrink.
- **[Minor][quality] `web/src/components/rag/markdownParser.ts:87-98`** — normalizeLineSpan now treats zero and negative entries differently: [0,5] used to give [5,5] and now gives [1,5]. -> Either document the change with a test or restore the old behaviour, since the PRD asks for backward compatibility.
- **[Minor][quality] `web/src/components/rag/markdownParser.ts:116-120`** — sanitizeInlineLabel keeps leading '####' heading marks, so a chip label can read '#### 2. …'. -> Strip the leading #{1,6} from labels.

## AGENTS.md Promotion Candidates
- [ ] `RagHighlightTarget` accepts both `span` (oraeweb-kit) and `lineSpan` (FinDart); `groupHighlightedBlocks` and `RagMarkdown` resolve `target.span ?? target.lineSpan`.
- [ ] `RagNumberedCitation` populates both `itemIndex`/`displayNumber` (FinDart) and `excerptIndex`/`displayIndex` (oraeweb-kit), and `RagCitationGroup` populates both `key` and `groupKey`.
- [ ] In `markdownParser.ts`, link paren matching must track balanced parentheses (`findClosingLinkParen`) so URLs with parens and `javascript:alert(1)` don't leak trailing `)`.
