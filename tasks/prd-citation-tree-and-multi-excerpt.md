# PRD: FinDart QA 근거 원문 트리 (`RagCitationTree`) · 비연속 다중 발췌 분리 · 원문 즉시 점프

## 1. Introduction / Overview

현재 FinDart QA 챗봇([web/src/components/rag/RagChatWorkspace.tsx](../web/src/components/rag/RagChatWorkspace.tsx), [web/src/components/FindartSourcePanel.tsx](../web/src/components/FindartSourcePanel.tsx), [src/service/orchestrator.py](../src/service/orchestrator.py))에서는 아래와 같은 근거 탐색 UX 한계가 존재합니다:

1. **동일 문서(또는 동일 공시 제목) 중복 나열:** `참고한 원문` 영역이 평면 버튼 목록이라 `HMM 사업보고서` 같은 동일 공시의 발췌 여러 건이 같은 제목으로 나란히 중복 표시됩니다.
2. **비연속 발췌 구간 단일 병합:** [orchestrator.py](../src/service/orchestrator.py#L472-L475)가 한 문서 내 멀리 떨어진 발췌 줄들(`full_source_lines`)을 `[min, max]` 단일 범위로 합쳐버려, 상단 재무표와 하단 각주가 별도 발췌로 구분되지 않습니다.
3. **클릭 시 원문 해당 위치로 바로 이동하지 않음:** [FindartSourcePanel.tsx](../web/src/components/FindartSourcePanel.tsx#L30)가 기본 탭 `"excerpt"`로 열려 사용자가 매번 `"공시 원문"` 탭을 추가로 눌러야 하고, 동일 문서 내 여러 발췌를 빠르게 점프하는 컨트롤이 없습니다.

본 PRD는 **`oraeweb-kit` 코어(`ralph/rag-citation-tree`)에 선반영된 `RagCitationTree` · 다중 하이라이트 `RagMarkdown` · 형제 발췌 점프 패턴**을 `findart-qa`에 이식·확장하고, 백엔드 비연속 발췌 구간 분리까지 결합해 FinDart 기업 공시 근거 탐색 UX를 완성합니다.

---

## 2. Goals

1. **백엔드 비연속 발췌 정밀 분리:** 한 공시 문서(`document_id`) 내에서 `max_gap=5`줄 이상 떨어진 비연속 발췌 구간(`full_source_lines`)을 개별 `SourceCitation`(고유 `source_id`, `line_span`, `excerpt`, `excerpt_index`, `excerpt_label`)으로 분리해 반환한다.
2. **문서별 접이식 트리 + 발췌 계층 번호(`1-1`, `1-2`):** `oraeweb-kit`의 `RagCitationTree`를 `groupBy="docTitle"`로 연결해, 동일 공시의 복수 발췌(동일 `document_id` 비연속 발췌 및 동일 공시 제목 복수 지문 모두 포함)를 접이식 트리와 `1-1`, `1-2` 번호로 깔끔히 보여주고 단일 발췌 문서는 1클릭 직행을 유지한다.
3. **클릭 즉시 원문 해당 발췌 위치로 이동 & 0ms 점프:** 발췌 클릭 시 `FindartSourcePanel`이 바로 **`공시 원문(full)`** 모드로 열려 활성 발췌(`data-active-highlight="true"`)로 자동 스크롤하고, 동일 문서의 나머지 발췌는 보조 강조 + 상단 **발췌 점프 칩**으로 패널 닫힘 없이 0ms 즉시 이동한다.
4. **저장소 규약·회귀 무결성 100% 유지:** `src/`·`tests_service/` 100% 한국어 주석·docstring, `src/`→`experimentals/` import 0건, 기존 `tests/`·`tests_service/`·`web/` 빌드·테스트 전수 통과 및 Living Docs 동기화.

---

## 3. User Stories

### US-001: 백엔드 비연속 발췌 구간 분리(`orchestrator.py`) 및 `SourceCitation` 확장 스키마
**Tier:** standard
**Description:** As a FinDart backend developer, I want disjoint line spans within a single retrieved filing (`gap > 5` lines) split into distinct `SourceCitation` items with `excerpt_index` and `excerpt_label` so that tables and footnotes in separate parts of the same disclosure can be individually numbered and jumped to in the UI.

**Acceptance Criteria:**
- [ ] `src/service/schemas.py`의 `SourceCitation`에 하위 호환 선택 필드를 추가한다:
  - `excerpt_index: int | None = None` (동일 문서 내 1-based 발췌 순번)
  - `excerpt_label: str | None = None` (예: 직전 소제목 또는 `"42~68행"`, 표 포함 시 짧은 요약 라벨)
- [ ] `src/service/orchestrator.py`에 순수 헬퍼 `_split_contiguous_line_spans(full_lines: Sequence[int], *, max_gap: int = 5) -> list[tuple[int, int]]` 및 `_extract_span_excerpt(filing, start_line, end_line)`를 구현한다:
  - 정렬된 `full_lines`에서 인접 줄 간격이 `max_gap`(기본 `5`) 초과이면 별도 `(start_line, end_line)` 구간으로 분리한다.
  - 구간이 1개뿐이거나 `full_lines`가 비어 있으면 기존 단일 `SourceCitation` 동작과 100% 동일하게 유지한다(하위 호환 보장).
  - 구간이 2개 이상이면 각 구간마다 개별 `SourceCitation`을 생성하되, 고유 `source_id`(`S1`, `S2`, ...), 연속 `rank`, 동일한 `document_id`/`company`/`doc_type`/`title`/`score`, 구간별 `line_span=[start, end]`/`excerpt`/`excerpt_index`(1, 2, ...)/`excerpt_label`을 부여한다.
- [ ] `tests_service/test_orchestrator_stream.py`에 ① 연속 줄(`10..20`) 단일 발췌 유지, ② 비연속 줄(`5..12` + `80..95`) 2개 `SourceCitation` 분리(동일 `document_id`, 서로 다른 `line_span`/`excerpt`/`excerpt_index`/`excerpt_label`), ③ SSE `sources` 이벤트 직렬화 검증 테스트를 추가한다.
- [ ] `src/service/` 및 `tests_service/`의 모든 주석·docstring은 한국어이며 `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service -v`가 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-002: `oraeweb-kit` `RagCitationTree` · 다중 하이라이트 코어 이식 및 `FindartChatPortal` 트리 연결
**Tier:** standard
**Description:** As a FinDart user, I want multiple excerpts from the same disclosure grouped in a collapsible numbered tree (`1-1`, `1-2`) synced with inline `[1]` citations so that the "참고한 원문" section stays scannable and unambiguous.

**Acceptance Criteria:**
- [ ] `/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`의 확장된 코어 모듈(`types.ts`, `citationGrouping.ts`, `RagCitationTree.tsx`, `RagMarkdown.tsx`, `RagChatWorkspace.tsx`, `index.ts`)을 `web/src/components/rag/`로 이식·동기화한다(FinDart 기존 `FindartChatPortal` props 및 테마 토큰 100% 호환 유지).
- [ ] `web/src/lib/rag-api.ts`의 `sourceCitationSchema` 및 매퍼에 선택 필드 `excerpt_index`, `excerpt_label`을 추가하고 `RagCitation`으로 전달한다(각 발췌별 고유 `sectionId` = `${doc_id}:${line_span_or_rank}` 보장해 동일 문서 발췌 간 선택 상태 충돌 방지).
- [ ] `web/src/components/FindartChatPortal.tsx`에서 `RagChatWorkspace`에 `citationGroupBy="docTitle"` 및 `citationNumbering="hierarchical"`을 연결한다:
  - 동일 공시 제목(`HMM 사업보고서` 등)의 여러 발췌(동일 `docId` 비연속 발췌 + 동일 제목 복수 지문 모두)가 1개 접이식 문서 트리 아래 `1-1`, `1-2` 번호로 표시되고, 단일 발췌 문서는 1클릭 직행 행으로 표시된다.
  - 본문 인라인 `[1]`/`[S2]` 클릭 시 해당 문서 트리가 자동 펼쳐지고 활성 발췌가 강조된다.
- [ ] `web/src/lib/citation-grouping.test.ts` 및 `web/src/lib/rag-api.test.ts`에 FinDart 공시 멀티 발췌(동일 `docId` 2건 + 동일 `docTitle` 다른 `docId` 2건 + 단일 문서 1건) 그룹핑·번호·`excerpt_index`/`excerpt_label` 스키마 검증 테스트를 추가한다.
- [ ] `npm --prefix web run typecheck && npm --prefix web run build && npm --prefix web test`가 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-003: `FindartSourcePanel` 클릭 즉시 원문 해당 발췌 스크롤 · 발췌 점프 칩 · 다중 하이라이트 및 문서 동기화
**Tier:** standard
**Description:** As a FinDart user verifying financial figures, I want clicking any excerpt (`1-1`, `1-2`) to open the full corporate disclosure scrolled directly to that highlighted excerpt, show subtle secondary highlights for sibling excerpts in the same filing, and let me jump across sibling excerpts in 0ms from the panel header.

**Acceptance Criteria:**
- [ ] `web/src/components/FindartSourcePanel.tsx`를 확장한다:
  - props에 `siblingCitations?: RagNumberedCitation[]`, `onSelectCitation?: (citation: RagCitation) => void`를 추가하고 `FindartChatPortal` / `RagChatWorkspace`에서 연결한다.
  - 기본 보기 탭을 `"full"`(**공시 원문**)로 전환해 발췌 클릭 시 원문이 로드되는 즉시 `[data-active-highlight="true"]` 위치로 부드럽게 자동 스크롤한다(`"근거 발췌"` 탭 전환 버튼은 유지해 빠른 발췌 전용 보기도 가능).
  - 동일 `docId`에 속한 형제 발췌들은 `RagMarkdown`의 `highlightTargets`로 함께 전달해 **활성 발췌(`active: true`, 진한 네이비 액센트 + 번호 배지)** 와 **비활성 형제 발췌(연한 보조 강조 + 번호 배지)** 를 원문 안에서 동시에 구분 표시한다.
  - `siblingCitations`가 2건 이상이면 패널 헤더 하단에 **발췌 점프 칩 바**(`[1-1] 42~68행`, `[1-2] 180~215행`)를 표시해 클릭 시 `onSelectCitation`으로 즉시 활성 발췌를 전환·스크롤한다(같은 `docId`면 TanStack Query 캐시 히트로 0ms 즉시 이동; 같은 제목의 다른 `docId`면 온디맨드 조회 후 자동 스크롤).
  - 동일 문서 내에서 발췌를 전환할 때마다(`citation.id` 또는 `citation.sectionId` 변경 시) `"full"` 탭에서 `[data-active-highlight="true"]`로 정확히 재스크롤된다.
- [ ] `DESIGN.md` 가드레일(모바일 `390px` 수평 오버플로 0, `tabular-nums`, `cursor-pointer`, `focus-visible`, 일반 모드 개발자 은어 비노출)을 준수한다.
- [ ] Living Docs를 갱신한다: `README.md`, `docs/architecture.md`에 근거 원문 트리·비연속 다중 발췌 분리(`excerpt_index`, `excerpt_label`)·원문 즉시 점프 UX를 반영한다(깨진 상대경로 마크다운 링크 0건).
- [ ] 전체 검증 통과: `python3 -m unittest discover -s tests -v`, `python3 scripts/evaluate.py check-key`, `.venv-rag/bin/python -m unittest discover -s tests_service -v`, `npm --prefix web run typecheck`, `npm --prefix web run build`, `npm --prefix web test`.
- [ ] Typecheck passes.
- [ ] Build passes.

---

## 4. Functional Requirements

- **FR-1 (비연속 발췌 구간 분리):** `orchestrator._build_sources_from_contexts`는 `full_source_lines`의 인접 줄 간격이 5줄을 초과할 때 구간별 `SourceCitation`(`excerpt_index`, `excerpt_label`, `line_span`, `excerpt`)으로 분리하며, 단일 연속 구간은 기존 출력을 그대로 유지한다.
- **FR-2 (하이브리드 공시 트리):** `FindartChatPortal`은 `oraeweb-kit` 코어 `RagCitationTree`를 `citationGroupBy="docTitle"`·`citationNumbering="hierarchical"`로 연결해 발췌 1건 공시는 1클릭 직행, 발췌 2건 이상 공시는 접이식 트리 + `1-1`/`1-2` 번호로 렌더링한다.
- **FR-3 (원문 즉시 오픈 및 활성 발췌 스크롤):** 트리 발췌 항목 또는 본문 인라인 `[N]` 클릭 시 `FindartSourcePanel`이 `"full"`(공시 원문) 탭으로 열려 `[data-active-highlight="true"]` 위치로 자동 스크롤한다.
- **FR-4 (동일 문서 다중 하이라이트 및 발췌 점프 칩):** 동일 `docId`의 복수 발췌는 원문 내 활성/보조 하이라이트 + 번호 배지로 동시 표시되고, 패널 상단 점프 칩으로 패널을 닫지 않고 발췌 간 즉시 이동할 수 있다.
- **FR-5 (저장소 규약 준수):** 모든 신규/수정 Python 파일은 100% 한국어 주석·docstring, `experimentals/` import 0건, 마크다운 상대경로 링크 무결성을 유지한다.

---

## 5. Non-Goals (Out of Scope)

- `src/rag_crag/` 검색·리랭킹·CRAG 알고리즘 로직 변경 (기존 검색 결과의 `full_source_lines`만 구조화해 표현 개선).
- `oraeweb-kit` 저장소 파일 직접 수정 (선행 트랙 `oraeweb-kit` `ralph/rag-citation-tree`에서 완료 후 `findart-qa`로 이식).
- `src/service/config.py` / `.env` 리팩토링(별도 트랙 `ralph/service-config-secret-separation` 소관).

---

## 6. Design Considerations

- 루트 [DESIGN.md](../DESIGN.md)의 FinDart 네이비(`#1d4354`) 팔레트, `tabular-nums`, 1px 경계선, 모바일 `390px` 오버플로 0 원칙을 준수한다.
- 트리 발췌 항목은 `1-1` 네이비 소프트 배지 + 구간 라벨(`42~68행` 또는 소제목) + 1줄 `truncate` 미리보기 조합으로 과밀하지 않게 구성한다.

---

## 7. Technical Considerations

- **선행 의존성:** `US-002`는 `/home/jake/workspace/projects/oraeweb-kit/registry/blocks/rag/`에 `oraeweb-kit` 트랙(`ralph/rag-citation-tree`)이 먼저 완료·반영되어 있음을 전제로 이식한다.
- **기존 활성 워크트리 충돌 방지:** 현재 `findart-qa`에서 실행 중인 `ralph/service-config-secret-separation`이 완료·머지된 뒤 본 트랙(`ralph/citation-tree-and-multi-excerpt`)을 실행하면 `orchestrator.py` 병합 충돌을 원천 예방할 수 있다.
- **고유 키 보장:** 동일 `document_id`에서 여러 발췌가 분리되면 `sectionId`가 중복되지 않도록 `${document_id}:${line_span[0]}-${line_span[1]}:${rank}` 형태로 고유화해 React `key`와 `activeCitation` 비교 충돌을 막는다.

---

## 8. Success Metrics

- 비연속 발췌(`5..12`, `80..95`) 테스트 시 2개 개별 `SourceCitation` 분리 및 각 발췌 클릭 시 정확한 `[data-active-highlight="true"]` 스크롤 동작 100%.
- `python3 -m unittest discover -s tests -v`, `python3 scripts/evaluate.py check-key`, `.venv-rag/bin/python -m unittest discover -s tests_service -v`, `npm --prefix web run typecheck && build && test` 100% PASS.

---

## 9. Open Questions

- 없음 (그룹핑 `docTitle` + 백엔드 비연속 분리, 하이브리드 트리, 기본 `"full"` 탭 즉시 스크롤, `oraeweb-kit` 선반영 → `findart-qa` 이식 순서 모두 확정).
