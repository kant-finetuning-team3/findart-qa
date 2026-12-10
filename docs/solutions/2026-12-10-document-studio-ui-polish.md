# Compound Learnings — ralph/document-studio-ui-polish

- **Date:** 2026-12-10
- **Branch:** `ralph/document-studio-ui-polish`

## Codebase Patterns
- `web/scripts/run-tests.mjs`는 테스트를 `/tmp/findart-web-tests-*`에 번들 실행하므로, 테스트에서 저장소 소스 파일을 읽을 때는 `import.meta.url` 대신 `process.cwd()`(`web/`) 기준으로 경로를 해석한다.

## Story Learnings
- **US-001**: 워크트리에서 `web/node_modules`가 없으면 `npm --prefix web ci --offline`으로 즉시 복구 가능.
- **US-002**: `defaultDraft`는 모듈 상수(`FINDART_DEFAULT_DOC_DRAFT`)로 분리해 매 렌더 새 객체 생성을 방지한다.
- **US-003**: `_build_app`에 선택적 `docs` 인자를 두면 기존 E2E 스모크(`document_count == 2`)를 건드리지 않고 넓은 표 전용 픽스처를 주입할 수 있다.

## Evaluator Findings
- **[Minor][quality] `web/src/components/rag/RagDocumentStudio.tsx:286`** — 문서 화면 안에서 뒤로가기(doc=X에서 목록으로)를 하면 initialDocId가 null이 됩니다. 이때 동기화 effect가 바로 빠져나가 상세 화면에 머물 가능성이 있습니다(코드로 추론, 브라우저에서 재현하지 않음). -> 외부에서 null로 명시적으로 바뀌면 list 화면으로 복원하고, 이를 확인하는 E2E를 추가합니다.
- **[Minor][quality] `web/src/lib/markdown-parser.test.ts:342`** — PRD가 요구한 className 소스 정규식 검사라서 동적 className 표현식은 잡지 못합니다. -> 장기적으로 렌더링된 화면 기준 검사(E2E에서 계산된 display 값 확인)로 옮기는 것을 검토합니다.

## AGENTS.md Promotion Candidates
- [x] `web/scripts/run-tests.mjs`는 테스트를 `/tmp/findart-web-tests-*`에 번들 실행하므로, 테스트에서 저장소 소스 파일을 읽을 때는 `import.meta.url` 대신 `process.cwd()`(`web/`) 기준으로 경로를 해석한다.
