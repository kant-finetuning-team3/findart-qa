# web/AGENTS.md

`web/`는 Vite + React 19 + TypeScript + Tailwind v4 기반 공시 챗봇 SPA다.

- **디자인·UI 가드레일**: 색상·타이포(`tabular-nums`)·여백·일반/점검 모드 분리·Anti-AI-Slop 체크리스트는 [DESIGN.md](../DESIGN.md)를 따른다.
- **TypeScript 프로젝트 분리**: `tsconfig.app.json`(브라우저 전용, `types: []`, `*.test.ts(x)` 제외)과 `tsconfig.test.json`(Node 테스트 전용) 경계를 유지하며, 앱 코드에서 `node:*` 모듈을 import하지 않는다.
- **Tailwind v4 `line-clamp-*` 규칙**: `line-clamp-*` 유틸리티와 `block` 클래스를 같은 요소에 함께 쓰지 않는다(`display: -webkit-box` 충돌 방지).
- **Vite SSE 프록시 유지**: `vite.config.ts`의 `/api` 프록시 `timeout: 0`, `proxyTimeout: 0` 설정을 제거하지 않는다.
- **테스트 러너(`web/scripts/run-tests.mjs`) 제약**: esbuild ESM 번들을 `/tmp/findart-web-tests-*`에서 실행하므로 `jsx: "automatic"` 및 CJS 호환 `createRequire` 배너를 유지하고, 테스트 내 소스 파일 경로는 `import.meta.url` 대신 `process.cwd()`(`web/`) 기준으로 해석한다. Node Web Streams SSE 중단 모의 테스트는 `start()` 대신 `pull(controller)`를 사용한다.
- **`oraeweb-kit` RAG 블록 포팅 호환성**: `web/src/components/rag/` 갱신 시 FinDart 확장 props·호환 별칭(`span ?? lineSpan`, `itemIndex`/`excerptIndex`, `[data-rag-theme-scope]` + `buildRagThemeScopeVars`), `markdownParser.ts`의 균형 괄호 링크 파싱(`findClosingLinkParen`, `javascript:` 차단), 표 `tabular-nums`를 보존한다.
- **SSE `done` 출처 덮어쓰기 & 비근거 방어**: `done` 이벤트는 `sources.length > 0` 조건 없이 `ev.data.sources`로 덮어쓰며, 비근거 상태(`insufficient`, `general`, `blocked`, `needs_clarification`)에서는 `RagCitationTree`를 렌더링하지 않는다.
- **수정 후 필수 검증**: `npm --prefix web run typecheck`, `npm --prefix web test`, `npm --prefix web run build` 통과 및 루트 `make check` 확인.
