# Compound Learnings — ralph/findart-modern-ui

- **Date:** 2026-12-10
- **Branch:** `ralph/findart-modern-ui`

## Codebase Patterns
- `web/scripts/run-tests.mjs`의 esbuild ESM 번들(`platform: "node"`)에서 `react-dom/server` 등 CJS 패키지가 Node 내장 모듈을 동적 `require`할 수 있도록 `createRequire` 배너를 유지한다.

## Story Learnings
- **US-001**: `oraeweb-kit` 델타(`65e9b9f..dfae437`)를 기준으로 이식하면 FinDart의 `buildRagThemeScopeVars`, 다크 hex 토큰(`#16202b`, `#334457`, `#e6edf3`), 한국어 카피 및 확장 props를 손실 없이 유지할 수 있음. 수동 시각 검수(라이트/다크, 데스크톱/모바일 390px)는 전체 스토리 완료 후 진행 필요.
- **US-002**: 취소된 턴(`응답 중단`)은 부분 응답 유무에 따라 `answerStatus`가 `answered`일 수 있으므로 배지 색상 매핑 시 `응답 중단`/`답변 중단` 라벨을 우선 분기해야 녹색(`근거 충족`)으로 오표시되지 않음.
- **US-003**: `useState`를 사용하는 React 컴포넌트의 Node 단위 테스트에서 `react-dom/server` `renderToStaticMarkup`을 esbuild ESM 번들로 실행하려면 `createRequire` 배너가 필요하다. 헤드리스 E2E 외 라이트/다크·데스크톱/모바일 수동 시각 검수는 최종 리뷰 시 병행 권장.

## Evaluator Findings
- **[Minor][quality] `web/src/components/rag/RagChatWorkspace.tsx:182`** — welcomeEyebrow가 `_welcomeEyebrow`로 바뀌어 쓰이지 않는데, FindartChatPortal.tsx:1708은 여전히 값을 넘깁니다. -> prop과 호출부를 정리하거나 deprecated로 표시하는 것이 좋습니다.
- **[Minor][quality] `web/src/components/rag/docClient.ts:830-871`** — 새 공개 함수 extractDistinctSectionPreview에 단위 테스트가 없습니다. -> 접두어 제거, 중복 제거, summary 폴백을 다루는 행위 테스트를 추가하는 것이 좋습니다.
- **[Minor][quality] `scripts/ralph/.gitignore:9`** — 커밋되지 않은 범위 밖 working-tree 변경이 남아 있습니다. -> 별도 커밋으로 분리하거나 되돌리는 것이 좋습니다.

## AGENTS.md Promotion Candidates
- [x] `web/scripts/run-tests.mjs`의 esbuild ESM 번들(`platform: "node"`)에서 `react-dom/server` 등 CJS 패키지가 Node 내장 모듈을 동적 `require`할 수 있도록 `createRequire` 배너를 유지한다.
