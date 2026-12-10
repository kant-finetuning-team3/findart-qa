# 오래웹 킷(`oraeweb-kit`) 역이식 명세 — 질의 가드레일 UI 프리미티브 (`queryNotice` · `clarificationOptions`)

- **작성일:** 2026-12-10
- **적용 브랜치:** `ralph/query-guardrails-and-kit-clarify-ui`, `ralph/gatekeeper-multiturn-consolidation`
- **참조 구현:** [`web/src/components/rag/types.ts`](../../web/src/components/rag/types.ts), [`web/src/components/rag/RagChatWorkspace.tsx`](../../web/src/components/rag/RagChatWorkspace.tsx), [`web/src/components/rag/index.ts`](../../web/src/components/rag/index.ts), [`web/src/components/rag/RagGuardrailUi.test.tsx`](../../web/src/components/rag/RagGuardrailUi.test.tsx)
- **업스트림 목표 경로:** `oraeweb-kit/registry/blocks/rag/`

---

## 1. 목적 및 설계 원칙

FinDart 서비스의 2계층 질의 가드레일(자동 교정 안내, 문맥 상속 안내, 되묻기/미보유 대상 후보 원클릭 선택)을 구현하면서, UI 프리미티브를 특정 도메인(공시·발행사·DART)에 종속시키지 않고 **`oraeweb-kit` 공용 RAG 채팅 블록(`RagChatWorkspace`)의 범용 기능**으로 설계했다.

- **도메인 비의존성:** `company`, `DART`, `FinDart` 같은 도메인 용어나 로직을 공용 프리미티브에 포함하지 않는다.
- **순수 답변 분리:** 질의 교정·상속 안내 문구(`queryNotice`)는 답변 마크다운(`turn.answer`)과 시각적·구조적으로 분리하며, 복사 버튼은 항상 순수 `turn.answer`만 복사한다.
- **기존 계약 100% 하위 호환:** 신규 필드는 모두 선택(`optional`)이며, 기존 확장 props(`submitDisabled`, `submitDisabledMessage`, `statusBanner`, `headerExtra`, `headerSubBar`, `composerControls`, `renderTurnFooter`, `renderSourcePanel`, `citationGroupBy`, `citationNumbering`, `enableThemeToggle`)와 비근거 출처 숨김 가드를 그대로 보존한다.

---

## 2. 공개 타입 계약 (`types.ts`)

```ts
export type RagQueryNoticeKind = "corrected" | "inherited" | "info";

export interface RagQueryNotice {
  kind: RagQueryNoticeKind;
  text: string;
  originalText?: string;
  resolvedLabel?: string;
}

export interface RagClarificationOption {
  label: string;
  value: string;
  description?: string;
}
```

`RagChatTurn`과 서버 스레드 wire 타입(`RagThreadTurnRecord`, `fetchRagThread()` 응답)에 아래 선택 필드를 추가한다.

```ts
export interface RagThreadQueryNoticeRecord {
  kind: RagQueryNoticeKind;
  text: string;
  original_text?: string | null;
  resolved_label?: string | null;
}

export interface RagThreadTurnRecord {
  // ...기존 필드
  query_notice?: RagThreadQueryNoticeRecord | null;
  clarification_options?: RagClarificationOption[];
}

export interface RagChatTurn {
  // ...기존 필드
  queryNotice?: RagQueryNotice | null;
  clarificationOptions?: RagClarificationOption[];
}
```

---

## 3. `RagChatWorkspaceProps` 및 공개 프리미티브 계약 (`RagChatWorkspace.tsx`, `index.ts`)

### 3.1 `RagChatWorkspaceProps` 추가 프로퍼티

```ts
onSelectClarificationOption?: (
  option: RagClarificationOption,
  turn: RagChatTurn,
) => void;
```

- `onSelectClarificationOption`이 전달되면 `(option, turn)`을 호출한다.
- 미전달 시 기본 폴백으로 `onSendQuestion(option.value)`를 호출해 소비 앱이 별도 핸들러 없이도 즉시 동작하도록 한다.

### 3.2 공개 컴포넌트 및 순수 헬퍼 (`index.ts` re-export)

| 심볼 | 역할 |
| --- | --- |
| `RagQueryNoticeBar` | 답변 본문 상단에 렌더링되는 컴팩트 인라인 안내 바 (`notice.text`가 공백이면 `null` 반환) |
| `RagClarificationOptions` | 최신 완료 턴 하단에 렌더링되는 원클릭 후보 선택 칩 그룹 (`options`가 비어 있으면 `null` 반환) |
| `getTurnCopyText(turn)` | 복사 버튼 전용 텍스트 추출기 — 항상 순수 `turn.answer` 반환 |
| `shouldShowClarificationOptions(turn, isLatestTurn)` | `!turn.running && isLatestTurn && (turn.clarificationOptions?.length ?? 0) > 0` 조건으로 노출 여부 결정 |
| `dispatchClarificationSelection(params)` | `isRunning \|\| submitDisabled \|\| turn.running \|\| !isLatestTurn` 시 실행 차단(중복 클릭 방지), 통과 시 `onSelectClarificationOption ?? onSendQuestion(option.value)` 호출 |

---

## 4. 렌더링 · 접근성 · 다크모드 규약

### 4.1 `RagQueryNoticeBar`

- **배치:** 어시스턴트 답변 본문(`RagMarkdown`) 바로 위, 1줄 컴팩트 콜아웃.
- **시맨틱·속성:** `role="note"`, `data-rag-query-notice={notice.kind}`. 아이콘(`Info` / `CornerDownRight`)에는 `aria-hidden="true"` 지정.
- **시각 톤 (라이트 / 다크 4.5:1 이상 대비):**
  - `corrected`: 라이트 `border-[#c8dce6] bg-[#eef5f8] text-[#14303d]`, 다크 `dark:border-[#2a4254] dark:bg-[#13222e] dark:text-[#cde7f2]`, 아이콘 `text-[#1d4354] dark:text-[#7cc4df]`
  - `inherited` / `info`: 라이트 `border-slate-200/90 bg-slate-50 text-slate-700`, 다크 `dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1]`, 아이콘 `text-slate-500 dark:text-[#94a3b8]`
- **줄바꿈:** `min-w-0 break-words`로 모바일 390px 뷰포트에서도 가로 오버플로 없이 자연 줄바꿈.
- **보류 질문 재개(`resume_pending`) 공용 매핑:** 도메인 전용 `kind`를 추가하지 않고 기존 `queryNotice.kind = "info"`로 매핑한다(예: 자연어 확인·정정으로 보류 질문이 자동 재개될 때 중립 정보 톤 안내 바로 표시).

### 4.2 `RagClarificationOptions`

- **노출 범위:** **최신 완료 턴에만** 렌더링한다. 사용자가 후보 칩을 클릭하지 않고 입력창에 자연어 확인·정정 응답(예: `"어 맞아"`, `"아니 LG전자로"`)을 직접 입력해 후속 턴이 생성되거나 스트리밍이 재개되는 즉시 과거 턴의 칩은 숨겨져 stale 클릭을 구조적으로 차단한다.
- **시맨틱·속성:** 래퍼 `role="group"`, `aria-label={ariaLabel}`(기본 `"선택 가능한 항목"`), `data-rag-clarification-options=""`. 각 항목은 `<button type="button" disabled={disabled} title={option.description || undefined}>`.
- **중복 클릭 차단:** `disabled={isRunning || submitDisabled}`를 버튼에 전달하고, `dispatchClarificationSelection`에서도 동일 가드를 이중 적용한다.
- **레이아웃·터치·키보드 접근성:**
  - `flex flex-wrap gap-1.5 pt-0.5`로 칩 개수가 많아도 모바일 390px에서 가로 오버플로 없이 줄바꿈.
  - `min-h-8 max-w-full rounded-full px-3 py-1.5 text-xs font-medium`, 내부 텍스트 `truncate`.
  - 키보드 포커스: `focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--rag-accent)]`.
  - 비활성 상태: `disabled:cursor-not-allowed disabled:opacity-50`.
- **다크모드 고대비:** `border-slate-300 bg-white text-slate-800` / `dark:border-[#334457] dark:bg-[#16202b] dark:text-[#e6edf3]` + hover 강조(`var(--rag-accent)` / `dark:hover:border-[#56a8c8] dark:hover:text-[#7cc4df]`).

---

## 5. 업스트림(`oraeweb-kit`) 역이식 체크리스트

1. `oraeweb-kit/registry/blocks/rag/types.ts`에 `RagQueryNoticeKind`, `RagQueryNotice`, `RagClarificationOption`, `RagThreadQueryNoticeRecord`와 `RagThreadTurnRecord`·`RagChatTurn`의 선택 필드(`query_notice`/`clarification_options`, `queryNotice`/`clarificationOptions`)를 추가해 `fetchRagThread()` wire 계약과 정합한다.
2. `oraeweb-kit/registry/blocks/rag/RagChatWorkspace.tsx`에 `onSelectClarificationOption` prop, `RagQueryNoticeBar`, `RagClarificationOptions`, 순수 헬퍼 3종(`getTurnCopyText`, `shouldShowClarificationOptions`, `dispatchClarificationSelection`)을 이식한다.
3. `oraeweb-kit/registry/blocks/rag/index.ts`에서 신규 타입·컴포넌트·헬퍼를 모두 re-export한다.
4. 단위 테스트([`web/src/components/rag/RagGuardrailUi.test.tsx`](../../web/src/components/rag/RagGuardrailUi.test.tsx) 기준) 및 통합/E2E로 아래 계약을 검증한다:
   - `queryNotice` 렌더링(`corrected`·`inherited`·보류 재개 `info`) 및 복사 본문(`getTurnCopyText`)이 순수 `turn.answer`만 반환함
   - `clarificationOptions`가 최신 완료 턴에만 노출되고, 칩 클릭뿐 아니라 자연어 직접 입력으로 후속 턴이 시작될 때도 과거 턴·실행 중 턴의 칩이 자동 숨김됨
   - 칩 클릭 시 `onSelectClarificationOption` 우선 호출 및 미지정 시 `onSendQuestion(option.value)` 폴백
   - `isRunning` 또는 `submitDisabled` 상태에서 클릭 차단
   - `fetchRagThread()` 응답의 `query_notice`·`clarification_options` 선택 필드 하위 호환(누락 시 무오류) 및 기존 `RagChatWorkspace` 확장 props·비근거 출처 숨김 가드 무회귀
5. 업스트림 토큰 정리 시 `dark:[#...]` 하드코딩 색상은 `tokens.css`의 `--kit-*` 변수와 정렬할 수 있으나, 라이트/다크 4.5:1 이상 대비율과 `var(--rag-accent)` 포커스 링 계약은 유지한다.
