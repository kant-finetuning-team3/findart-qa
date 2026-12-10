# Compound Learnings — ralph/chat-intent-and-source-attribution

- **Date:** 2026-12-10
- **Branch:** `ralph/chat-intent-and-source-attribution`

## Codebase Patterns
- `PrecisionToolClient.call_step(..., service_mode=False)`는 `batch_eval`의 `prec-v2` 캐시·프롬프트·4종 도구 스키마를 100% 불변으로 유지하고, `service_mode=True`에서만 `prec-v2-svc` 캐시·`out_of_scope` 스키마·비공시 판별 지침을 활성화한다.
- `classify_general_utterance`는 `mode="service"` 전용이며, 재무 키워드 가드에서 `"감사"` 단독 대신 `"감사인"`/`"감사의견"`을 써야 `"감사합니다"` 일상 발화와 충돌하지 않는다.
- `orchestrator.stream_chat`은 기존 SSE 순서를 유지한 채 14B 완료 직후 `is_no_evidence_answer` 보강 `delta` 송출(`evidence_insufficient`, `sources=[]`) 또는 `attribute_sources_to_answer` 선별을 수행하고 `stage.candidates[].selected`를 최종 채택 `document_id` 집합과 동기화한다.
- 프론트엔드 `done` SSE 처리(`applyStreamEvent`·`FindartChatPortal`)는 `sources.length > 0` 조건 없이 `ev.data.sources`를 무조건 덮어써야 하며, `RagChatWorkspace`는 비근거 4상태(`insufficient`, `general`, `blocked`, `needs_clarification`)에서 `RagCitationTree`를 이중 방어로 비노출한다.

## Story Learnings
- **US-001**: `PrecisionToolClient`의 `transport` 테스트 콜백 시그니처(`*, history, reasoning_effort, force_commit, tools`) 호환을 유지한 채 `tools` 인자만 `service_mode`별로 분기하면 기존 테스트를 깨지 않고 스키마 격리를 검증할 수 있다.
- **US-002**: `enrich_short_no_evidence_answer`가 원본 `answer`를 접두사로 보존해야 추가 `delta` 송출 합과 `done.answer`가 100% 일치하며, `span_assembler`의 `balanced` 정책은 요청 구간 앞뒤를 확장하므로 테스트는 절대 시작 행 대신 핵심 내용 포함과 미참고 구간 배제를 검증해야 견고하다.
- **US-003**: `applyStreamEvent`의 `case "done"`과 `case "error"`를 분리해야 `done.sources=[]` 덮어쓰기를 `error` 이벤트의 기존 출처 보존과 충돌 없이 검증할 수 있으며, 수동 시각 확인(데스크톱/모바일 `general` 배지·출처 카드 숨김)은 브라우저 UI 점검 시 확인이 필요하다.
- **US-004**: `_build_app` 기본 `debug_pin="2026"` 픽스처에서는 `bm25_top3` 같은 비기본 프로파일 요청에 `X-Debug-Pin` 헤더가 필요하며, `SourceCitation`의 인용 식별자 필드는 `source_id`이다.

## Evaluator Findings
- **[Minor][quality] `src/service/orchestrator.py:1358-1388`** — bm25_top3의 general 단락 경로가 turn_history·turn_summaries 갱신 로직을 직접 다시 구현했다. `_update_multiturn_memory`의 general 분기(orchestrator.py:452-468)와 내용이 같다. -> `_update_multiturn_memory`(raw_status='general')를 재사용해 중복을 없앤다
- **[Minor][quality] `src/service/attribution.py:51-68`** — `_NO_EVIDENCE_CLAUSE_RE`가 '기재되어 있지 않/언급되지 않' 같은 표현도 근거 부재로 본다. 그래서 '최대주주 변동 내역은 기재되어 있지 않습니다.'처럼 공시를 근거로 한 부정형 사실도 True(evidence_insufficient, 출처 제거)로 판정된다. 직접 실행해서 확인했다. -> 주어가 문서·공시·자료인 경우에만 매칭하도록 범위를 좁히거나, 경계 사례를 테스트로 명시한다
- **[Minor][quality] `src/service/orchestrator.py:849-851`** — `_collect_structural_line_indices(filing)`을 context마다, 비연속 span이 생길 때마다 다시 계산한다(문서 단위 캐시 없음). -> filing 단위로 한 번만 계산해 재사용한다(성능상 경미)

## AGENTS.md Promotion Candidates
- [ ] `PrecisionToolClient.call_step(..., service_mode=False)`는 `batch_eval`의 `prec-v2` 캐시·프롬프트·4종 도구 스키마를 100% 불변으로 유지하고, `service_mode=True`에서만 `prec-v2-svc` 캐시·`out_of_scope` 스키마·비공시 판별 지침을 활성화한다.
- [ ] `classify_general_utterance`는 `mode="service"` 전용이며, 재무 키워드 가드에서 `"감사"` 단독 대신 `"감사인"`/`"감사의견"`을 써야 `"감사합니다"` 일상 발화와 충돌하지 않는다.
- [ ] `orchestrator.stream_chat`은 기존 SSE 순서를 유지한 채 14B 완료 직후 `is_no_evidence_answer` 보강 `delta` 송출(`evidence_insufficient`, `sources=[]`) 또는 `attribute_sources_to_answer` 선별을 수행하고 `stage.candidates[].selected`를 최종 채택 `document_id` 집합과 동기화한다.
- [ ] 프론트엔드 `done` SSE 처리(`applyStreamEvent`·`FindartChatPortal`)는 `sources.length > 0` 조건 없이 `ev.data.sources`를 무조건 덮어써야 하며, `RagChatWorkspace`는 비근거 4상태(`insufficient`, `general`, `blocked`, `needs_clarification`)에서 `RagCitationTree`를 이중 방어로 비노출한다.
