# PRD: FinDart QA UI/UX 폴리싱 · 공시 표 가로 스크롤 가독성 · 점검 모드 보조 바 · 모바일 터치 타깃 마감

## 1. Introduction / Overview

데스크톱(`1440×900`), 중간 폭(`~703px`), 모바일(`390×844`) 브라우저 실사 점검을 통해 확인된 FinDart QA 웹 앱의 8가지 UI/UX 개선 항목을 해소합니다.

1. **인용 트리 중복 메타 라벨:** [RagCitationTree.tsx](../web/src/components/rag/RagCitationTree.tsx)의 다중 발췌 자식 행에 `2-1 1~2행 1~2행`, `2-2 8~45행 8~45행`, `2-3 69행 69행`처럼 행 범위가 중복되고, 단일 행(`SK하이닉스 사업보고서 SK하이닉스 1~41행`) 및 그룹 헤더에서도 제목에 이미 포함된 회사명이 반복됩니다.
2. **넓은 공시 표 가로 스크롤 힌트 부재 & 짧은 항목 줄바꿈:** 7~15컬럼 공시 표가 우측 패널에서 잘려 보이지만 우측 페이드·`↔ 좌우 스크롤` 힌트가 없고, 짧은 항목 셀(`목적 및 / 내용`, `계약 / 체결일`, `감 가 상 각 / 비`)이 쪼개지며 기본 패널 폭(`480px`)도 넓은 재무표 확인에 좁습니다.
3. **`점검 모드` 활성화 시 중간 폭(`~700px`) 헤더 깨짐:** [FindartChatPortal.tsx](../web/src/components/FindartChatPortal.tsx)가 `headerExtra`에 `<select>` 2개를 직접 넣어 중간 폭에서 `"기업 공시 도우미"` 서브타이틀이 세로 4줄로 찌그러집니다.
4. **빈 입력창 `전송` 버튼 활성 색·문구 불일치 & `새 대화` 버튼 중복:** 빈 입력창에서도 전송 버튼이 진한 네이비로 활성화된 것처럼 보이고(`질문 보내기` vs `전송 ↑` 문구 불일치), 사이드바가 열려 있을 때 좌측 `"새 대화 시작"`과 헤더 `"새 대화"`가 동시에 보입니다.
5. **우측 리사이즈 핸들 어포던스·`select-none` 및 스크롤 상단 여유:** 리사이즈 경계선이 hover 전에는 일반 테두리처럼 보이고 경계 드래그 시 콘솔 `IndexSizeError` 위험이 있으며, 하이라이트 밴드 `scroll-mt-4`가 상단에 바짝 붙습니다.
6. **`사용 안내` 문구 불일치:** [RagUsageGuideDialog.tsx](../web/src/components/rag/RagUsageGuideDialog.tsx)가 본문 인라인 출처 번호를 안내하지만 실제 FinDart 답변은 하단 `"참고한 원문"` 카드로 근거를 제공합니다.
7. **랜딩 예시 질문 1줄 잘림 & 모바일(`390px`) 터치 타깃:** 초기 2×2 예시 질문 카드가 1줄 `truncate`로 문장 중간에서 잘리고, 모바일에서 [FindartSourcePanel.tsx](../web/src/components/FindartSourcePanel.tsx) 닫기(`32px`)·탭/칩(`28px`)·헤더 아이콘(`34~38px`)이 권장 터치 크기(`40~44px`)보다 작습니다.
8. **공시 원문 잔여 마크다운 엣지 케이스 2건:** SK하이닉스 밸류업 공시(`ad97879e9d`)의 `[<https://...>](<https://...>)` 꺾쇠 감싼 링크 목적지와 `- \- 보다 자세한 내용은...` 이중 불릿(`• - ...`).

본 PRD는 선행 트랙 **`oraeweb-kit`(`ralph/rag-ui-ux-polish`)의 공용 UI/UX 폴리싱 코어**를 `findart-qa`에 이식·병합하고, FinDart 전용 화면(`FindartChatPortal`, `FindartSourcePanel`, `RagUsageGuideDialog`)과 공시 실측 회귀 테스트·Living Docs를 완결합니다.

---

## 2. Goals

1. **`oraeweb-kit` 폴리싱 코어 무회귀 이식:** `dedupeCitationMeta`, `ScrollableMarkdownTable`(동적 우측 페이드 + `↔ 좌우 스크롤` 힌트 + `keep-all`), `scroll-mt-6`, `540px` 기본 리사이즈 폭(`380~780px`) + 상시 은은한 그립 핸들·`select-none`, `headerSubBar` 슬롯, 빈 입력창 `disabled` 중립 `"전송"` 버튼, 중복 `"새 대화"` 숨김, 2줄 예시 카드, `[<url>](<url>)`/이중 불릿 파싱을 `web/src/components/rag/`에 이식한다.
2. **FinDart 전용 헤더·원문 패널·사용 안내 UX 마감:** `FindartChatPortal`의 `점검 모드` 드롭다운을 `headerSubBar`로 분리해 중간 폭 헤더 깨짐을 없애고, `FindartSourcePanel` 모바일 터치 타깃을 `40~44px` 수준으로 키우며, `RagUsageGuideDialog` 문구를 실제 화면과 일치시킨다.
3. **실제 공시 패턴 회귀 검증 & 저장소 규약 100% 준수:** 백엔드·코퍼스 원문 무변경 상태를 유지하며 `make check` 전체 통과 및 Living Docs(`docs/architecture.md`, `README.md`) 동기화를 완료한다.

---

## 3. User Stories

### US-001: `oraeweb-kit` UI/UX 폴리싱 코어 이식 (`web/src/components/rag/`) 및 FinDart 실측 회귀 테스트
**Tier:** standard
**Description:** As a FinDart frontend developer, I want the polished `oraeweb-kit` RAG core (`markdownParser.ts`, `RagMarkdown.tsx`, `RagCitationTree.tsx`, `RagChatWorkspace.tsx`, `RagSourcePanel.tsx`, `index.ts`) cleanly ported into `web/src/components/rag/` with FinDart corpus regression tests so that table scrolling, metadata deduplication, composer states, grip resize handle, and remaining CommonMark edge cases are resolved without regressing FinDart extensions.

**Acceptance Criteria:**
- [ ] 선행 트랙 완료본(`/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`)의 `markdownParser.ts`, `RagMarkdown.tsx`, `RagCitationTree.tsx`, `RagChatWorkspace.tsx`, `RagSourcePanel.tsx`, `index.ts` 변경분을 `web/src/components/rag/`로 이식·병합한다:
  - **FinDart 기존 확장 props/필드 100% 보존:** `submitDisabled`, `submitDisabledMessage`, `statusBanner`, `headerExtra`, `headerSubBar`, `renderTurnFooter`, `renderSourcePanel`, `citationGroupBy`, `citationNumbering`, `onCancelRun`, `onRetryTurn`, `onSendFeedback`, `RagChatTurn` 진단/추론/에러/resumable 필드 모두 누락 없이 유지.
- [ ] `web/src/lib/markdown-parser.test.ts` 및 `web/src/lib/citation-grouping.test.ts`를 확장한다:
  - SK하이닉스 밸류업 공시(`ad97879e9d`) 실측 패턴: `[<https://www.skhynix.com/ir/UI-FR-IR12_T6>](<https://www.skhynix.com/ir/UI-FR-IR12_T6>)` 링크 토큰화 + `javascript:` 차단, `- \- 보다 자세한 내용은...` 이중 불릿 제거 vs `- **※ 관련공시**: \-` 값 보존.
  - `dedupeCitationMeta` 중복 제거(`1~2행`/`1~2행`, `배당 정책 (10~20행)`/`10~20행`, `SK하이닉스 사업보고서`/`SK하이닉스`).
  - `clampSourcePanelWidth` 새 기본/범위(`540`, `380~780`, 채팅 최소 `360px` 보존) 검증.
  - `RagCitationTree.tsx` 및 `RagChatWorkspace.tsx` 전체에서 `line-clamp-*` + `block` Tailwind v4 충돌 0건 회귀 테스트.
- [ ] `npm --prefix web run typecheck && npm --prefix web test && npm --prefix web run build`가 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-002: `FindartChatPortal` 점검 모드 `headerSubBar` 분리, `FindartSourcePanel` 모바일 터치 타깃 및 `RagUsageGuideDialog` 문구 정합성 마감
**Tier:** standard
**Description:** As a FinDart user on desktop, mid-width, or mobile viewports, I want debug-mode selectors placed cleanly in a sub-bar without crushing the header, comfortable touch targets in the disclosure viewer, and accurate usage guide copy matching the actual citation card UI.

**Acceptance Criteria:**
- [ ] `web/src/components/FindartChatPortal.tsx`를 개선한다:
  - `headerExtra`에는 `"점검 모드"` 토글 버튼 1개만 유지(모바일 `min-h-10 min-w-10 sm:min-h-9`, `title="점검 모드"`)해 중간 폭(`~703px`)에서도 헤더 1줄을 깔끔히 유지한다.
  - `debugMode === true`일 때만 `RagChatWorkspace`의 `headerSubBar` prop으로 프로파일(`selectedProfile`)·추론 모드(`selectedThinkingMode`) `<select>` 드롭다운과 `"점검 모드 활성"` 배지를 배치한다(좁은 화면에서 자연스럽게 `flex-wrap`, `min-h-9` 터치 타깃, `DESIGN.md` 네이비 토큰 준수).
- [ ] `web/src/components/FindartSourcePanel.tsx`를 개선한다:
  - 모바일(`< lg`) 터치 타깃 확대: 닫기 버튼 `min-h-10 min-w-10 lg:min-h-8 lg:min-w-8`, `"공시 원문"`/`"근거 발췌"` 탭 `min-h-9 lg:min-h-7`, `"근거 위치"` 버튼 및 형제 발췌 점프 칩 `min-h-9 lg:min-h-7` (`390px` 가로 오버플로 0 유지).
- [ ] `web/src/components/rag/RagUsageGuideDialog.tsx`를 개선한다:
  - `"알아두실 점"` 첫 항목 문구를 실제 화면 동작에 맞게 *"답변 하단의 참고한 원문 카드를 누르면 오른쪽에서 해당 공시 원문과 발췌 구간을 바로 확인할 수 있습니다."*로 수정한다(존재하지 않는 본문 인라인 출처 번호 안내 제거).
  - 닫기 버튼에 `min-h-10 min-w-10 sm:min-h-9 sm:min-w-9` 적용.
- [ ] `DESIGN.md` 가드레일(`#1d4354`, `tabular-nums`, `cursor-pointer`, `focus-visible:outline-2`, 일반 모드 개발자 은어 비노출, 모바일 `390px` 오버플로 0)을 준수한다.
- [ ] `npm --prefix web run typecheck && npm --prefix web test && npm --prefix web run build`가 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-003: Living Docs 동기화 및 저장소 전체 `make check` 최종 검증
**Tier:** simple
**Description:** As a FinDart maintainer, I want `docs/architecture.md` and `README.md` updated to document the UI/UX refinements and verified with the full `make check` gate.

**Acceptance Criteria:**
- [ ] `docs/architecture.md`와 `README.md`에 `점검 모드` 보조 바(`headerSubBar`), 넓은 공시 표 가로 스크롤 힌트/페이드, 인용 중복 메타 제거, 원문 패널 기본폭 `540px`·그립 핸들, `[<url>](<url>)`/이중 불릿 정제 및 모바일 터치 타깃 개선을 반영한다(깨진 상대경로 마크다운 링크 0건).
- [ ] 백엔드(`src/`, `data/prepared/rag_documents.jsonl`) 무변경 및 `AGENTS.md` 규약 준수를 확인한다.
- [ ] 전체 검증 게이트 `make check` 통과 (`python3 -m unittest discover -s tests -v`, `uv run python -m unittest discover -s tests_service -v`, `npm --prefix web test`, `uv run python scripts/evaluate.py check-key`, `npm --prefix web run typecheck`, `npm --prefix web run build`).
- [ ] Typecheck passes.
- [ ] Build passes.

---

## 4. Functional Requirements

- **FR-1 (공용 폴리싱 코어 이식):** `oraeweb-kit`의 `dedupeCitationMeta`, `ScrollableMarkdownTable`(동적 페이드·`↔ 좌우 스크롤` 힌트·`keep-all`), `scroll-mt-6`, `540px` 기본 리사이즈 폭 + 상시 은은한 그립 핸들·`select-none`, `headerSubBar`, 빈 입력창 `disabled` 중립 `"전송"` 버튼, 중복 `"새 대화"` 숨김, 2줄 예시 카드(`line-clamp-2` without `block`), `[<url>](<url>)`/이중 불릿 파싱을 `web/src/components/rag/`에 무회귀로 반영한다.
- **FR-2 (점검 모드 보조 바 분리):** `FindartChatPortal`은 `debugMode` ON 시 프로파일/추론 모드 컨트롤을 `headerSubBar`로 분리해 중간 폭 헤더 깨짐을 방지한다.
- **FR-3 (모바일 터치 타깃 & 사용 안내 정합성):** 모바일(`< lg`) 주요 조작 버튼/탭/칩을 `36~44px`(`min-h-9`~`min-h-10`)로 확대하고 `RagUsageGuideDialog` 안내 문구를 실제 하단 `"참고한 원문"` 카드 UI에 맞춘다.
- **FR-4 (백엔드 무변경 & `make check` 통과):** `src/` 및 코퍼스 파일은 수정하지 않으며 `make check` 100% PASS를 보장한다.

---

## 5. Non-Goals (Out of Scope)

- `src/service/`·`src/rag_crag/`·`data/prepared/rag_documents.jsonl` 변경(본문 인라인 `[1]` 강제 삽입 프롬프트/SFT 변경 포함하지 않음).
- 신규 외부 npm 패키지 추가.
- `oraeweb-kit` 저장소 파일 직접 수정(선행 트랙 `oraeweb-kit` `ralph/rag-ui-ux-polish`에서 완료 후 이식).

---

## 6. Design Considerations

- 루트 [DESIGN.md](../DESIGN.md)의 FinDart 네이비(`#1d4354`), 소프트 틴트(`#e9f2f6`), 1px 경계선, `tabular-nums`, `cursor-pointer`, `focus-visible:outline-2`, 모바일 `390px` 수평 오버플로 0을 준수한다.
- Tailwind v4에서 `line-clamp-*`와 `block`은 절대 함께 사용하지 않는다.

---

## 7. Technical Considerations

- **선행 의존성:** `US-001`은 `/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`에 선행 트랙(`ralph/rag-ui-ux-polish`)이 완료·미러링되어 있음을 전제로 이식한다.
- **실행 브랜치 주의:** 현재 로컬 `findart-qa` 워킹트리가 실험 브랜치(`exp/...`)에 있다면 `main` 최신 커밋(`8127255` 이상)에서 `ralph-tmux`를 실행한다.

---

## 8. Success Metrics

- `npm --prefix web test` 100% PASS (SK하이닉스 `[<url>](<url>)`, `- \-` 이중 불릿, `dedupeCitationMeta`, `540px` 리사이즈 폭, `line-clamp-*`+`block` 금지 가드 포함).
- `make check` (`tests/`, `tests_service/`, `web test`, `check-key`, `web typecheck`, `web build`) 100% PASS.

---

## 9. Open Questions

- 없음 (`/grill-me` 인터뷰로 8개 항목 및 4개 설계 브랜치 모두 합의 완료).
