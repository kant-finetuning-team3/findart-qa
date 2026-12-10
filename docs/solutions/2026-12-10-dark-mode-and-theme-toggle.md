# Compound Learnings — ralph/dark-mode-and-theme-toggle

- **Date:** 2026-12-10
- **Branch:** `ralph/dark-mode-and-theme-toggle`

## Codebase Patterns
- `web/scripts/run-tests.mjs`는 `esbuild`로 `format: "esm"` 번들을 생성하므로 `react-dom/server`(CJS `require("util")`) 대신 순수 프레젠테이션 함수(`ThemeToggleView`, `ThemeToggleMenu`)를 직접 호출해 React Element 트리를 검증한다.
- 클린 워크트리에서는 `npm --prefix web ci --offline`으로 `web/node_modules`를 빠르게 복원할 수 있다.
- 공용 RAG 블록은 `[data-rag-theme-scope]` + `buildRagThemeScopeVars(theme)`로 `--rag-light-*`/`--rag-dark-*`를 주입해 `.dark` 토글 시 CSS 변수(`--rag-accent`, `--rag-accent-fill`, `--rag-accent-soft`, `--rag-user-bubble`, `--rag-canvas`)가 React 재렌더 없이 즉시 전환된다.

## Story Learnings
- **US-001**: ESM 번들 테스트 러너 제약으로 컴포넌트 테스트는 순수 뷰 함수 분리 패턴을 유지하면 빠르고 안정적이다.
- **US-002**: 빈 화면 radial-gradient에서 `${theme.accentSoft}99` 같은 hex alpha 접미사는 다크 `rgba(...)` 토큰에서 깨지므로 `var(--rag-accent-soft)` + `transparent` 조합으로 통일해야 한다. (수동 시각 확인 필요: US-003/US-004 완료 후 다크/라이트 실제 렌더 육안 점검)
- **US-003**: `FindartSourcePanel`은 `theme.accent`/`theme.accentSoft` 정적 문자열 대신 `data-rag-theme-scope` + `buildRagThemeScopeVars(theme)` + `var(--rag-accent*)`를 주입해야 다크 전환 시 `RagMarkdown` 연속 하이라이트 밴드와 배지가 즉시 고대비 다크 톤으로 전환된다. (수동 시각 확인 필요: US-004 완료 후 점검 모드 드로어·PIN 모달·원문 패널 다크/라이트 육안 점검)
- **US-004**: `browser.new_context(color_scheme=...)` + `page.emulate_media(color_scheme=...)` 조합으로 OS 테마 초기 진입과 실시간 전환을 결정론적으로 검증할 수 있다. (수동 시각 확인 권장: 실제 브라우저에서 다크/라이트 채팅·원문 패널·점검 드로어·PIN 모달 최종 육안 점검)

## Evaluator Findings
- **[Minor][quality] `web/src/components/rag/RagChatWorkspace.tsx, DiagnosticsDrawer.tsx, RagDocumentStudio.tsx`** — 다크 hex 값이 dark:[#...] 클래스로 수백 곳에 직접 박혀 있어 tokens.css의 --kit-* 변수와 중복된다. -> 이후 정리 작업에서 dark:bg-[var(--kit-surface-muted)] 같은 토큰 참조로 통일
- **[Minor][quality] `web/src/lib/theme-mode.test.ts`** — navy 프리셋 hex 값을 deepEqual로 고정한 Change-Detector 성격의 단언이 있다. -> 다크 쌍 필드 존재와 폴백 규칙만 검증하고 hex 고정은 최소화
- **[Minor][quality] `scripts/ralph/.gitignore`** — 커밋되지 않은 prd-*.json 추가가 작업 트리에 남아 있다(PRD 범위 밖). -> 의도한 변경이면 별도 커밋, 아니면 되돌리기

## AGENTS.md Promotion Candidates
- [ ] `web/scripts/run-tests.mjs`는 `esbuild`로 `format: "esm"` 번들을 생성하므로 `react-dom/server`(CJS `require("util")`) 대신 순수 프레젠테이션 함수(`ThemeToggleView`, `ThemeToggleMenu`)를 직접 호출해 React Element 트리를 검증한다.
- [ ] 클린 워크트리에서는 `npm --prefix web ci --offline`으로 `web/node_modules`를 빠르게 복원할 수 있다.
- [ ] 공용 RAG 블록은 `[data-rag-theme-scope]` + `buildRagThemeScopeVars(theme)`로 `--rag-light-*`/`--rag-dark-*`를 주입해 `.dark` 토글 시 CSS 변수(`--rag-accent`, `--rag-accent-fill`, `--rag-accent-soft`, `--rag-user-bubble`, `--rag-canvas`)가 React 재렌더 없이 즉시 전환된다.
