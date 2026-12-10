# Compound Learnings — ralph/gatekeeper-multiturn-consolidation

- **Date:** 2026-12-10
- **Branch:** `ralph/gatekeeper-multiturn-consolidation`

## Codebase Patterns
- `routing_v2.py`에서 `is_gatekeeper_defer = bool(defer_unresolved and mode == "service")`로 분기해 `defer_unresolved=False`(batch_eval·비-Luna·폴백) 기존 확인 규칙을 100% 보존한다.
- `query_gatekeeper.py`에서 `resume_pending` 숫자 보존 검증 시 순번 선택(`1번`, `2번째`)과 6자리 종목코드는 의미 있는 기간·수치 정정에서 제외해야 오폴백을 막을 수 있다.
- `retrieval.py`에서 Gatekeeper 예외·키 부재 폴백(`defer_unresolved=False`) 결과에도 `precomputed_plan`의 `normalized_query`와 `resumed_from_pending` `QueryNotice(info)`를 공통 후처리로 반영해야 한다.
- 워크트리에서 `tests_service` 전체 실행 시 `test_e2e_demo_smoke.py`는 Playwright/포트 바인딩으로 별도 E2E 검증(`REQUIRE_E2E=1 make test-e2e`)을 사용한다.

## Story Learnings
- **US-001**: `_PENDING_CORRECTION_OR_NEGATION_RE`는 Step 4(복수 회사) 이전에서 평가해야 `"아니 삼성전자 말고 SK하이닉스로"`가 다중 회사 검색으로 빠지지 않고 Gatekeeper로 위임된다.
- **US-002**: Gatekeeper 장애 폴백 경로(`defer_unresolved=False`)가 `l1_plan`의 `else` 분기를 우회하므로 `normalized_query`/`resumed_from_pending` 안내 생성은 공통 후처리에서 적용해야 하며, LLM 오류(`error_code is not None`) 턴도 `slot_state=None`으로 넘겨야 보류 슬롯이 보존된다.
- **US-003**: 클린 git worktree에서는 `data/` 심볼릭 링크 및 `npm --prefix web ci --offline` 부트스트랩 후 `make check`와 `REQUIRE_E2E=1 make test-e2e`를 실행해야 웹 빌드·채점표·Playwright E2E가 정상 동작한다.

## Evaluator Findings
- **[Minor][quality] `src/service/chat/retrieval.py:536, :800; src/service/chat/memory.py:129`** — 규칙 clarify에서 prev_pq or question 순서를 쓰기 때문에, 이전 보류 질문이 남은 상태에서 새로운 모호한 질문을 하면 옛 보류 질문이 유지됩니다. 그 뒤 칩을 누르면 옛 지표로 검색될 수 있습니다. -> 현재 입력이 구체적인 질의 내용을 담고 있으면 새 질문을 보류 질문으로 쓰고, 단순 응답·부정일 때만 기존 질문을 유지합니다. 이 경우의 회귀 테스트도 추가합니다.

## AGENTS.md Promotion Candidates
- [ ] `routing_v2.py`에서 `is_gatekeeper_defer = bool(defer_unresolved and mode == "service")`로 분기해 `defer_unresolved=False`(batch_eval·비-Luna·폴백) 기존 확인 규칙을 100% 보존한다.
- [ ] `query_gatekeeper.py`에서 `resume_pending` 숫자 보존 검증 시 순번 선택(`1번`, `2번째`)과 6자리 종목코드는 의미 있는 기간·수치 정정에서 제외해야 오폴백을 막을 수 있다.
- [ ] `retrieval.py`에서 Gatekeeper 예외·키 부재 폴백(`defer_unresolved=False`) 결과에도 `precomputed_plan`의 `normalized_query`와 `resumed_from_pending` `QueryNotice(info)`를 공통 후처리로 반영해야 한다.
- [ ] 워크트리에서 `tests_service` 전체 실행 시 `test_e2e_demo_smoke.py`는 Playwright/포트 바인딩으로 별도 E2E 검증(`REQUIRE_E2E=1 make test-e2e`)을 사용한다.
