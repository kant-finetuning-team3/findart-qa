# PRD: FinDart QA 공시 원문 마크다운 정제 · 연속 발췌 하이라이트 밴드 UI · 리사이즈 원문 패널

## 1. Introduction / Overview

현재 FinDart QA 웹 클라이언트([web/src/components/rag/RagMarkdown.tsx](../web/src/components/rag/RagMarkdown.tsx), [web/src/components/rag/RagCitationTree.tsx](../web/src/components/rag/RagCitationTree.tsx), [web/src/components/FindartSourcePanel.tsx](../web/src/components/FindartSourcePanel.tsx))는 실제 DART 공시 코퍼스(`data/prepared/rag_documents.jsonl` 905건)와 발췌 결과를 렌더링할 때 아래 네 가지 UX 결함을 노출하고 있습니다.

1. **공시 마크다운 문법·백슬래시 이스케이프·`<br>` 미렌더링:**
   - CommonMark 백슬래시 이스케이프(`\-` 11,601건, `\.` 1,807건, `\~` 1,286건, `\*` 561건, `\)` 316건, `\&` 108건 등 총 **15,860+건**)가 해제되지 않아 `1\.`, `\-`, `R\&D`, `2024.1.1\~2024.12.31`이 그대로 노출됨.
   - `####`(659건), `#####`(234건), `######`(10건) 총 **903건**의 4~6단계 소제목이 `#{1,3}` 제한에 걸려 기호 그대로 평문 출력됨(제목 내 백슬래시 44건 포함).
   - 표 셀(1,209행)과 본문의 `<br>`/`<br/>` **5,540건**, 중첩 불릿 **857건**, 오토링크 `<https://...>` **180건**, 마크다운 링크 **43건**, 단일 `-` 표 구분선 및 **근거 발췌 탭**의 헤더 없는 표 중간 발췌 조각이 깨짐.
2. **채팅창 하단 발췌 미리보기 HTML 태그 깨짐:**
   - [RagCitationTree.tsx](../web/src/components/rag/RagCitationTree.tsx#L33-L38)의 `formatSnippetPreview()`가 `/[#>*`|]+/g`로 `<br>`의 `>`만 제거해 실제 채팅창 미리보기에 `개최 <br <br 일자`처럼 깨진 HTML 조각과 `---` 표 구분선·백슬래시가 노출됨.
3. **공시 원문 발췌 UI의 끊김 및 좌측 정렬 흔들림:**
   - [RagMarkdown.tsx](../web/src/components/rag/RagMarkdown.tsx#L170-L217)가 `grid gap-3` 안에서 개별 블록(제목·문단·리스트)마다 `rounded-lg border-l-[3px] px-3 py-2`로 따로 감싸고 표만 별도 테두리를 써서, 하나의 연속 발췌 구간(예: 20~55행)이 10~20개 조각 박스로 쪼개지며 왼쪽 강조선이 점선처럼 끊기고 비강조 본문과 좌측 정렬선도 흔들림.
4. **고정 폭 원문 패널의 재무표 가독성 제약:**
   - [FindartSourcePanel.tsx](../web/src/components/FindartSourcePanel.tsx#L110)가 `lg:w-[440px] xl:w-[480px]` 고정 폭이라 다열 공시 재무표를 비교·검증하기 불편함.

본 PRD는 선행 트랙 **`oraeweb-kit`(`ralph/rag-markdown-and-excerpt-ux`)의 제로 의존성 마크다운 파서·연속 하이라이트 밴드·정제된 `RagCitationTree`·우측 드래그 리사이즈 코어**를 `findart-qa`에 이식·통합하고, 백엔드·코퍼스 SHA-256 무결성을 전혀 건드리지 않은 채 프론트엔드에서 공시 특화 엣지 케이스(원화 `\80,000` 보존, 한글 꺾쇠 `<주요 원재료...>`/`<IR>` 보존, 헤더 없는 표 조각, `FindartSourcePanel` UX 마감)까지 완결합니다.

---

## 2. Goals

1. **공시 원문·발췌 렌더링 무결성 확보:** 백엔드·코퍼스 원문과 줄 번호(`line_span`)를 변경하지 않고 프론트엔드에서 `H1~H6`, CommonMark 백슬래시 해제(`\숫자` 원화 표기 보존), `<br>`/`<br/>` 줄바꿈(한글/비태그 꺾쇠 보존), 중첩 리스트, 안전한 링크/오토링크, 단일 `-` 표 구분선 및 헤더 없는 표 발췌 조각을 외부 npm 패키지 없이 완벽히 렌더링한다.
2. **채팅창 발췌 미리보기 및 칩 라벨 완전 정제:** `formatSnippetPreview()`와 `sanitizeInlineLabel()`로 채팅창 발췌 설명·형제 점프 칩·섹션 제목에서 깨진 `<br` 조각·`---`·`1\.` 백슬래시 노출을 0건으로 만든다.
3. **연속 통합 하이라이트 밴드 + 좌측 정렬선 통일 + 시작부 스크롤:** 공시 원문의 동일 발췌 구간(제목·문단·리스트·표)을 하나의 연속 밴드로 묶어 끊김 없는 좌측 3px 세로 바·연한 배경 틴트·상단 `[1-1]` 라벨 스트립을 제공하고, `-mx-4 pl-[13px] pr-4`로 비강조 본문과 텍스트 시작선을 일직선으로 맞추며 `근거 위치` 클릭 시 구간 최상단(`block: "start"`)으로 부드럽게 이동한다.
4. **우측 공시 원문 패널 드래그 리사이즈 & 저장소 규약 100% 준수:** 데스크톱에서 우측 공시 원문 패널 좌측 경계를 드래그·키보드 화살표·더블클릭 초기화로 자유롭게 조절(폭 `360~760px`, 채팅 최소 `360px` 보존, 모바일 390px 오버플로 0)하고 `make check` 전체 통과 및 Living Docs 동기화를 완료한다.

---

## 3. User Stories

### US-001: `oraeweb-kit` 마크다운 파서·연속 하이라이트·트리·리사이즈 코어 이식 및 FinDart 공시 실측 회귀 테스트
**Tier:** standard
**Description:** As a FinDart frontend developer, I want the upgraded zero-dependency `oraeweb-kit` RAG core (`markdownParser.ts`, `RagMarkdown.tsx`, `RagCitationTree.tsx`, `citationGrouping.ts`, `RagSourcePanel.tsx`, `RagChatWorkspace.tsx`, `types.ts`, `index.ts`) cleanly merged into `web/src/components/rag/` with full FinDart-specific disclosure regression tests so that all FinDart portal features stay intact while fixing every markdown and snippet preview defect.

**Acceptance Criteria:**
- [ ] 선행 트랙 완료본(`/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`)의 `markdownParser.ts`, `citationGrouping.ts`, `RagMarkdown.tsx`, `RagCitationTree.tsx`, `RagSourcePanel.tsx`, `RagChatWorkspace.tsx`, `types.ts`, `index.ts`를 `web/src/components/rag/`로 이식·병합한다(Vite SPA 환경에 맞게 Next 전용 `"use client";`는 필요 시 정리 가능):
  - **FinDart 기존 확장 계약 100% 보존:** `RagChatWorkspace`의 `submitDisabled`, `submitDisabledMessage`, `statusBanner`, `headerExtra`, `renderTurnFooter`, `renderSourcePanel`, `citationGroupBy`, `citationNumbering`, `onCancelRun`, `onRetryTurn`, `onSendFeedback` 및 `RagChatTurn`의 `thinking`, `diagnostics`, `traceId`, `langfuseTraceUrl`, `profile`, `modelVersion`, `latencyMs`, `errorCode`, `runId`, `runToken`, `lastEventSeq`, `reconnecting`, `cancelled` 필드를 누락 없이 유지한다.
  - `web/src/lib/rag-api.ts`의 기존 export(`normalizeLineSpan`, `isLineRangeOverlapping`) 호환성을 유지한다.
- [ ] `web/src/lib/source-panel.ts`의 `formatSiblingChipLabel()` 및 `buildSourceHighlightTargets()`가 `sanitizeInlineLabel()`을 통해 `excerptLabel`/`sectionHeading`의 백슬래시 이스케이프(`1\.`, `\-`)와 `<br>`을 정제하도록 갱신한다.
- [ ] `web/src/lib/markdown-parser.test.ts` 단위 테스트를 신규 작성해 실제 `data/prepared/rag_documents.jsonl` 및 `runtime/service.sqlite3`에서 실측된 공시 패턴을 전수 검증한다:
  - `#### 1\. 정정대상 공시서류 :`, `##### 가. 권유기간`, `###### 확인서` (H4~H6 + 제목 내 백슬래시 해제).
  - `\-`, `\.`, `\~`, `\*`, `\)`, `\&`, `\[`, `\]`, `` \` ``, `\<`, `\>`, `\+`, `\_` 언이스케이프 및 `\80,000,000,000` / `\190,000,000,000` 원화 표기 보존.
  - `**개최**<br> <br>**일자**`, `8.34<br>91.66<br>91.66` 줄바꿈 토큰화 vs `<주요 원재료 등의 가격변동 추이>`, `<IR>` 한글/비태그 꺾쇠 보존.
  - `<http://www.skhynix.com>`, `<https://www.lge.co.kr>`, `<mailto:ircontactus@samsung.com>`, `[링크](https://...)` 안전 링크 허용 및 `javascript:` 차단.
  - 중첩 들여쓰기 불릿(`  - 2026년 01월 28일`) depth 보존, 단일 `-` 표 구분선(`| - | - |`), 헤더 없는 표 중간 발췌 조각(`| 미래전략위원회(C) | 김용학 | ...` 연속 행 -> `hasHeader: false`).
  - `formatSnippetPreview`에서 `**[감사위원회 개최 내역]**\n\n|  | **개최**<br> <br>**일자** | ... | --- |\n| 2024년 | \- 단밀기유통법 |` 입력 시 `<br` 조각·`---`·`\-` 0건 검증.
  - `groupHighlightedBlocks`에서 `[heading, list, heading, list, table, paragraph]`가 단일 연속 그룹으로 통합되고 비활성 형제 구간과 분리되는지 검증.
  - `clampSourcePanelWidth` 데스크톱 클램핑(360~760, 채팅 최소 360px 확보) 검증.
- [ ] `npm --prefix web run typecheck && npm --prefix web test && npm --prefix web run build`가 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-002: `FindartSourcePanel.tsx` 연속 하이라이트 밴드 · 좌측 정렬선 통일 · 리사이즈 연동 · 시작부 스크롤 마감
**Tier:** standard
**Description:** As a FinDart user verifying corporate filings and financial tables, I want the disclosure panel to render each cited excerpt as a single seamless highlight band aligned with surrounding body text, scroll to the top of the band with its badge visible, clean up labels/snippets, and follow desktop drag-resize smoothly.

**Acceptance Criteria:**
- [ ] `web/src/components/FindartSourcePanel.tsx`를 개선한다:
  - `<aside>`의 고정 폭(`lg:w-[440px] xl:w-[480px]`)을 `w-full`로 변경해 `RagChatWorkspace`의 우측 드래그 리사이즈 래퍼 폭을 그대로 추종하게 한다(모바일 `< lg` 풀폭 오버플로 0 유지).
  - "공시 원문" 탭 원문 카드에 `overflow-hidden rounded-xl border border-slate-200 bg-white p-4`를 적용하고 `<RagMarkdown ... highlightEdgeBleed />`를 전달해, 연속 발췌 구간(제목·문단·리스트·표)이 끊김 없는 좌측 3px 강조 바 + 연한 배경 틴트 + 상단 `[1-1]` 라벨 스트립으로 표시되며 비강조 본문과 좌측 텍스트 시작선이 일직선으로 정렬되게 한다(3중 중첩 테두리 제거).
  - `scrollToHighlighted()`가 `[data-active-highlight="true"]` 우선으로 `scrollIntoView({ behavior: "smooth", block: "start" })`를 호출해 긴 발췌 구간에서도 상단 `[1-1]` 배지 헤더부터 본문·표로 자연스럽게 스크롤되게 한다.
  - "근거 발췌" 탭에서도 `baseTextSize="text-[13.5px]"`로 원문 뷰어와 타이포그래피 일관성을 맞추고, 헤더 없는 표 조각이 표로 깔끔히 렌더링되며 `sectionHeading`/형제 칩 `chipTitle`·`chipLabel`에 `sanitizeInlineLabel`이 적용되도록 한다.
  - `DESIGN.md` 가드레일(FinDart 네이비 `#1d4354`, `tabular-nums`, `cursor-pointer`, `focus-visible:outline-2`, 일반 모드 개발자 은어 비노출, 모바일 `390px` 수평 오버플로 0)을 준수한다.
- [ ] `web/src/lib/source-panel.test.ts`에 백슬래시(`1\.`)·`<br>` 포함 `excerptLabel` 정제 및 `buildSourceHighlightTargets` 회귀 테스트를 추가한다.
- [ ] `npm --prefix web run typecheck && npm --prefix web test && npm --prefix web run build`가 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-003: Living Docs 동기화 및 저장소 전체 `make check` 최종 검증
**Tier:** simple
**Description:** As a FinDart maintainer, I want `docs/architecture.md` and `README.md` updated to reflect the upgraded disclosure markdown parser, continuous highlight band viewer, and resizable source panel, and verified via full `make check`.

**Acceptance Criteria:**
- [ ] `docs/architecture.md`와 `README.md`에 공시 원문 마크다운 정제(H1~H6·CommonMark 이스케이프 해제·`<br>` 줄바꿈·헤더 없는 표 조각 폴백·미리보기 정제), 연속 통합 하이라이트 밴드 UI, 우측 공시 원문 패널 드래그 리사이즈 기능을 반영한다(깨진 상대경로 마크다운 링크 0건).
- [ ] 백엔드(`src/service/`, `data/prepared/rag_documents.jsonl`) 무변경 및 `AGENTS.md` 규약(한국어 주석/docstring, `src/`→`experimentals/` import 0건) 위반 없음을 확인한다.
- [ ] 전체 검증 `make check` 통과:
  - `python3 -m unittest discover -s tests -v`
  - `uv run python -m unittest discover -s tests_service -v`
  - `npm --prefix web test`
  - `uv run python scripts/evaluate.py check-key`
  - `npm --prefix web run typecheck`
  - `npm --prefix web run build`
- [ ] Typecheck passes.
- [ ] Build passes.

---

## 4. Functional Requirements

- **FR-1 (프론트 완결 마크다운·이스케이프·`<br>` 렌더링):** `web/src/components/rag/markdownParser.ts` 및 `RagMarkdown.tsx`는 백엔드/코퍼스 원문을 수정하지 않고 `H1~H6`, CommonMark ASCII 문장부호 이스케이프 해제(`\숫자` 원화 표기 보존), `<br>`/`<br/>` 줄바꿈(한글/비태그 꺾쇠 보존), 중첩 불릿, 안전한 링크/오토링크, 단일 `-` 표 구분선, 헤더 없는 연속 파이프 행(표 조각) 폴백을 지원한다.
- **FR-2 (채팅창 발췌 미리보기·칩 라벨 정제):** `RagCitationTree.tsx`와 `FindartSourcePanel.tsx`는 `formatSnippetPreview()`·`sanitizeInlineLabel()`로 `<br>` 태그·`---` 구분선·백슬래시 이스케이프를 제거해 깨진 HTML 조각 노출을 0건으로 유지한다.
- **FR-3 (연속 통합 하이라이트 밴드 & 좌측 정렬선 통일):** `FindartSourcePanel` 원문 뷰어는 동일 발췌 구간의 연속 블록(제목·문단·리스트·표)을 단일 통합 밴드로 묶고 `highlightEdgeBleed`로 비강조 본문과 텍스트 좌측 시작선을 일직선으로 맞추며, 활성 구간 시작부(`block: "start"`)로 스크롤한다.
- **FR-4 (우측 원문 패널 드래그 리사이즈):** 데스크톱(`lg` 이상)에서 좌측 경계 드래그·키보드 `ArrowLeft`/`ArrowRight`·더블클릭 초기화·`localStorage` 폭 저장을 지원하고, 모바일(`< lg`) 풀폭 오버플로 0을 보장한다.
- **FR-5 (FinDart 확장 기능 무회귀 & 저장소 규약):** 기존 준비중 배너(`statusBanner`), 제출 가드(`submitDisabled`), Resumable Streaming, 진단 드로어(`errorCode`), `make check` 전체 회귀 테스트가 100% 통과한다.

---

## 5. Non-Goals (Out of Scope)

- `data/prepared/rag_documents.jsonl` 원문 변경(SHA-256 해시 및 검색 줄 번호 무결성 유지).
- `src/service/orchestrator.py`·`src/rag_crag/` 백엔드 검색/발췌 로직 변경.
- `react-markdown`, `remark-gfm`, `jsdom`, `@testing-library/react` 등 신규 외부 npm 패키지 추가.
- `oraeweb-kit` 저장소 파일 직접 수정(선행 트랙 `oraeweb-kit` `ralph/rag-markdown-and-excerpt-ux`에서 완료 후 본 트랙으로 이식).

---

## 6. Design Considerations

- 루트 [DESIGN.md](../DESIGN.md)의 FinDart 네이비(`#1d4354`), 소프트 틴트(`#e9f2f6`), 1px 슬레이트 경계선, `tabular-nums`, `cursor-pointer`, `focus-visible:outline-2`, 모바일 `390px` 수평 오버플로 0 원칙을 준수한다.
- 공시 원문 카드(`p-4 overflow-hidden`) 내부에서 연속 하이라이트 밴드는 `-mx-4 pl-[13px] pr-4 border-l-[3px]`로 좌측 오프셋 `16px`을 맞춰 일반 본문과 강조 본문의 텍스트 좌측 정렬선을 일직선으로 유지한다.

---

## 7. Technical Considerations

- **선행 의존성:** `US-001`은 `/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`에 선행 트랙(`ralph/rag-markdown-and-excerpt-ux`)이 완료·반영되어 있음을 전제로 이식한다.
- **테스트 하네스:** `web/scripts/run-tests.mjs`는 `web/src/**/*.test.ts(x)`를 `esbuild`로 번들링해 Node 22 `node:test`로 실행(DOM 없음)하므로, 마크다운 파싱·미리보기·그룹핑·리사이즈 클램핑 로직을 순수 TypeScript(`markdownParser.ts`, `citationGrouping.ts`, `source-panel.ts`)로 유지해 결정론적 단위 테스트로 100% 커버한다.

---

## 8. Success Metrics

- 실제 코퍼스 실측 패턴(백슬래시 13종·원화 `\숫자`·H4~H6·`<br>`/`<br/>`·한글 꺾쇠·중첩 불릿·단일 `-` 및 헤더 없는 표·미리보기 `<br` 0건·연속 그룹핑·리사이즈 클램핑) 단위 테스트 100% PASS.
- `make check` (`tests/`, `tests_service/`, `web test`, `check-key`, `web typecheck`, `web build`) 100% PASS.

---

## 9. Open Questions

- 없음 (`/grill-me` 인터뷰로 선 `oraeweb-kit` → 후 `findart-qa` 2-트랙, 제로 의존성 순수 파서 고도화, 연속 통합 밴드 + 좌측 정렬선 통일, 프론트 완결 표 폴백/라벨 정제, 우측 원문 패널 드래그 리사이즈 모두 합의 완료).
