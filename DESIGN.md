# Design System & UI Guardrails (DESIGN.md)

FinDart QA 기업 공시 질의응답 챗봇(`web/`)의 시각·인터랙션·카피 기준입니다. `oraeweb-kit`의 `RAG_THEME_PRESETS.navy` 금융·기업공시 팔레트를 기본으로 삼고, 재무제표 표 가독성과 근거 원문 대조 경험을 최우선으로 설계합니다.

## 1. Color Tokens
최초 진입 시 OS 시스템 설정(`prefers-color-scheme`)을 기본값(`"system"`)으로 자동 추종하며, 헤더 테마 메뉴에서 `시스템 설정 / 라이트 / 다크`를 즉시 전환할 수 있다(`localStorage["kit-theme-mode"]`, `web/index.html` 동기 부트 스크립트로 FOUC 방지). 라이트·다크 양 모드 모두 본문·재무표·상태 배지 대비율 `>= 4.5:1`을 유지한다.

### Light Tokens (`:root`, `[data-kit-theme="findart"]`)
- **Canvas Background:** `#f6f8fa` (`--kit-canvas`)
- **Surface / Card:** `#ffffff` (`--kit-surface`, 보조 패널·사이드바 `#f4f7f9` / `--kit-surface-muted`)
- **Text Primary:** `#0f172a` (`--kit-ink`, `slate-900`) — 본문 대비율 `>= 4.5:1` 유지
- **Text Secondary / Muted:** `#475569` (`--kit-ink-muted`, `slate-600`) / `#64748b` (`slate-500`)
- **Border / Divider:** `#e2e8f0` (`--kit-border`), 강조 구분선 `#cbd5e1` (`--kit-border-strong`)
- **Primary Accent (FinDart Navy):** `#1d4354` (hover `#14303d`, soft tint `#e9f2f6`, user bubble `#edf3f7`, text-on-accent `#ffffff`)
- **Semantic Status:**
  - `sufficient` (근거 충족): `#15803d` / soft `#f0fdf4`
  - `general` (안내): `#1d4354` / soft `#e9f2f6`
  - `clarify` (추가 확인 필요): `#b45309` / soft `#fffbeb`
  - `evidence_insufficient` (근거 부족): `#475569` / soft `#f1f5f9`
  - `model_call_failed` / `blocked` (오류·차단): `#b91c1c` / soft `#fef2f2`

### Dark Tokens — 딥 슬레이트-네이비 (`:root.dark`, `.dark[data-kit-theme="findart"]`)
| 역할 | CSS 변수 | 값 | 비고 |
| --- | --- | --- | --- |
| Canvas Background | `--kit-canvas` | `#0b1117` | 페이지 배경·원문 패널 바탕 |
| Surface / Card | `--kit-surface` | `#111922` | 헤더·사이드바·카드·표 본문 |
| Surface Muted / Elevated | `--kit-surface-muted` | `#16202b` | 입력창·팝오버·보조 칩·표 헤더 |
| Border / Divider | `--kit-border` / `--kit-border-strong` | `#243242` / `#334457` | 기본/강조 1px 경계선 |
| Text Primary | `--kit-ink` | `#e6edf3` | `#111922` 대비 `>= 14:1` |
| Text Secondary / Muted | `--kit-ink-muted` | `#94a3b8` | `#111922` 대비 `>= 6.8:1` |
| Primary Accent (Text / Icon) | `--kit-primary` | `#56a8c8` | 링크·활성 아이콘·인용 텍스트 (`>= 6.5:1`) |
| Primary Fill (Button) | `--kit-primary-fill` / `--kit-primary-hover` | `#21536a` / `#296580` | 주 버튼 배경 (text-on-accent `#ffffff`, `>= 7.5:1`) |
| Primary Soft Tint / Ring | `--kit-primary-tint` / `--kit-primary-ring` | `rgba(86, 168, 200, 0.14)` / `rgba(86, 168, 200, 0.32)` | 활성 배지·하이라이트·포커스 링 |
| User Bubble | `--rag-user-bubble` | `#182838` | 사용자 질문 말풍선 |

- **Dark Semantic Status (고대비 `>= 4.5:1`):**
  - `sufficient` (근거 충족): `emerald-300` / soft `emerald-500/15`
  - `general` (안내): `#7cc4df` / soft `rgba(86, 168, 200, 0.16)`
  - `clarify` (추가 확인 필요): `amber-300` / soft `amber-500/15`
  - `evidence_insufficient` (근거 부족): `#cbd5e1` / soft `#16202b`
  - `model_call_failed` / `blocked` (오류·차단): `red-300` / soft `red-500/15`

## 2. Typography Tokens
- **Sans Font:** `"Pretendard Variable", Pretendard, "Noto Sans KR", system-ui, -apple-system, sans-serif`
- **Mono Font (수치 · 코드 · Trace ID):** `"JetBrains Mono", ui-monospace, SFMono-Regular, monospace`
- **Numeric Tabular Rule:** 재무제표 표(`table td`, `table th`), 지연 시간(`ms`), 점수·토큰 수치에는 `tabular-nums`를 적용해 자리수 정렬을 보장한다.
- **Scale:** `xs 12px` / `sm 13px` / `base 14px` (채팅 본문) / `lg 18px` / `xl 20px`
- **Line Height & Measure:** 채팅 본문 `1.7~1.75`, 원문 패널 `1.65`, 헤딩 `1.25~1.35`, 본문 폭 `max-w-3xl`

## 3. Spacing, Radius & Elevation Tokens
- **Base Grid:** `4px` (`4, 8, 12, 16, 20, 24, 32px`)
- **Control Padding:** compact `6px 10px`, standard `8px 14px`
- **Border Radius:** 인용 배지 `6px`, 컨트롤·버튼 `8px`, 카드·표 래퍼 `12px`, 입력창 `16px`, 알약 배지 `9999px`
- **Elevation:** 무거운 그림자 대신 선명한 `1px` 경계선(`border-slate-200`)을 우선 사용한다.

## 4. Component & Layout Rules
- `oraeweb-kit`의 검증된 프리미티브(`RagChatWorkspace`, `RagMarkdown`, `RagSourcePanel`, `registry/ui/*`)를 우선 재사용하고 일회성 중복 컴포넌트를 만들지 않는다.
- **일반 모드 / 점검 모드 UX 분리:** 일반 방문자 화면에는 `BM25`, `RRF`, `CRAG`, `trace_id`, `프로파일` 등 개발자 용어와 파이프라인 판정 상태 배지(`근거 충족`, `근거 부족`, `안내`, `추가 확인 필요` 등)를 노출하지 않는다. 상단 `점검 모드` 토글 활성화 시에만 프로파일 전환·`DiagnosticsDrawer` 요약 헤더 상태 배지 및 상세 진단·`<think>` 접이식 보기·Langfuse 딥링크를 표시한다.
- **공시 표 & 원문 가독성:** 마크다운 파이프 표는 항상 `overflow-x-auto` 래퍼로 감싸 모바일(`390px`)·사이드 패널(`440~480px`)에서 수평 오버플로가 페이지 전체로 새지 않게 한다.
- **접근성 · 포커스 · 인터랙션:** 모든 활성 `<button>`, `<select>`, `<a href>`에 `cursor-pointer`와 가시적 `focus-visible:outline-2` 및 키보드(`Escape` 닫기, `Enter` 전송 / `Shift+Enter` 줄바꿈) 지원을 보장한다.
- **상태 완결성:** 모든 비동기 영역(스트리밍 생성 중, 원문 온디맨드 로딩, 빈 스레드, `evidence_insufficient`, `model_call_failed`, Rate Limit `429`)에 명시적인 UI 상태와 복구 액션(재시도/새 대화)을 구현한다.
- **반응형 검증 기준:** 데스크톱(`1440x1080`)과 모바일(`390x844`) 양 뷰포트에서 `scrollWidth <= innerWidth`를 유지한다.

## 5. Anti-AI-Slop Ban Checklist
- [ ] **No generic AI gradients:** 보라/인디고-핑크 그라데이션, 네온 글로우 테두리, 글래스모피즘 카드 금지.
- [ ] **No fake filler:** 임의의 대시보드 KPI 카드, 가짜 통계 숫자, 장식용 이모지 남발 금지.
- [ ] **No developer jargon in normal mode:** 일반 화면 문구에 `DB`, `API`, `스냅샷`, `백엔드`, `토큰`, `벡터` 같은 내부 구현 은어 노출 금지.
- [ ] **No Test-set leakage in sample prompts:** 초기 예시 질문에는 `qa_test_candidates.jsonl` / `test-200` / `sft-test-200` 문항을 절대 넣지 않는다.
- [ ] **Clear visual hierarchy:** 화면당 핵심 행동 1개(질문 입력·전송)에 시각 무게를 집중하고 경쟁하는 주 버튼 배치를 피한다.
- [ ] **No skipped states:** 빈 상태·로딩·중단·근거 부족·호출 오류·오프라인/지연 상태를 누락하지 않는다.
