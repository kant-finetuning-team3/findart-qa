# web/AGENTS.md

`web/`는 Vite + React 19 + TypeScript + Tailwind v4 기반 공시 챗봇 SPA다.

- **디자인·UI 가드레일**: 색상·타이포(`tabular-nums`)·여백·일반/점검 모드 분리·Anti-AI-Slop 체크리스트는 [DESIGN.md](../DESIGN.md)를 따른다.
- **TypeScript 프로젝트 분리**: `tsconfig.app.json`(브라우저 전용, `types: []`, `*.test.ts(x)` 제외)과 `tsconfig.test.json`(Node 테스트 전용) 경계를 유지하며, 앱 코드에서 `node:*` 모듈을 import하지 않는다.
- **Tailwind v4 `line-clamp-*` 규칙**: `line-clamp-*` 유틸리티와 `block` 클래스를 같은 요소에 함께 쓰지 않는다(`display: -webkit-box` 충돌 방지).
- **Vite SSE 프록시 유지**: `vite.config.ts`의 `/api` 프록시 `timeout: 0`, `proxyTimeout: 0` 설정을 제거하지 않는다.
- **수정 후 필수 검증**: `npm --prefix web run typecheck`, `npm --prefix web test`, `npm --prefix web run build` 통과 및 루트 `make check` 확인.
