# Compound Learnings — ralph/db-thread-ssot

- **Date:** 2026-12-10
- **Branch:** `ralph/db-thread-ssot`

## Codebase Patterns
- `src/service/storage.py`는 정규화 `threads` + `thread_turns(ON DELETE CASCADE)` 스키마를 사용하며, 일반 조회(`list_threads`/`get_thread`)에서는 `diagnostics_json`을 SELECT 목록에서 완전 제외한다.
- `src/service/app.py`는 `POST /api/v1/chat*`에서 기존 `thread_id` 소유권을 가드·일일 예산 차감 전에 선검증(`404` fail-closed)하고, `GET /api/v1/threads/{id}/diagnostics`도 세션 소유권(`404`) -> `X-Debug-Pin`(`403`/`429`) 순으로 이중 검증한다.
- `ChatRunManager`는 `owner_token_hash` 또는 `X-Run-Token` 상수 시간 일치로 Run 구독·취소를 허용하며, `POST /api/v1/chat/runs`는 `start_turn(is_running=True)` 즉시 기록 후 `on_terminal` 콜백(`orchestrator.finalize_run_terminal`)으로 취소·미처리 오류 턴을 안전하게 마감한다.
- 신규 워크트리에서는 `web/node_modules`와 `web/dist`가 미설치 상태이므로 US-003/US-004 실행 전 `npm --prefix web ci`가 필요하다.

## Story Learnings
- **US-001**: 구 `threads` 테이블 클린 컷 마이그레이션 시 `owner_token_hash` 컬럼 유무로 판별해 `daily_budget`·`rate_limits`·`feedback` 데이터를 100% 보존할 수 있으며, `reconcile_orphaned_running_turns` 오류 문구는 일반 모드 UX 가드레일에 맞춰 개발자 용어 없이 작성해야 한다.
- **US-002**: `ThreadTurnRecord.status`는 `ChatStatus` 리터럴을 따르므로 명시적 취소 턴은 `status="sufficient", cancelled=True`로 마감해 부분 답변·출처를 보존하고 `slot_state`/`turn_history`/`diagnostics_json`을 오염시키지 않아야 하며, `StreamingResponse`는 FastAPI 주입 `Response`가 아닌 반환 인스턴스 자체에 `set_cookie`를 호출해야 쿠키가 전송된다.
- **US-003**: 경량 스레드 목록(`GET /api/v1/threads`)은 `turns: []`, `turnsLoaded: false`, `turnCount`, `hasRunningTurn`만 내려오므로 `RagChatWorkspace` 사이드바가 `turnCount`/`hasRunningTurn` 폴백을 읽어야 하고, 신규 대화는 `pending-thread-*` 낙관적 ID를 쓰되 `startChatRun`에는 `threadId`를 생략해 서버 발급 `thread_id`/`turn_id`로 리키잉(`rekeyThreadId`/`rekeyTurnId`)해야 `retry_turn_id` 제자리 재시도와 URL `?thread=<id>`가 일치한다.
- **US-004**: FastAPI `TestClient` 컨텍스트 종료 시 lifespan shutdown이 `ServiceStorage` SQLite 연결을 닫으므로 동일 앱 인스턴스에서 다중 세션 시나리오를 검증할 때는 단일 `TestClient` 내에서 `cookies.clear()`/`cookies.set()`으로 전환해야 하며, git worktree에서 `make check`의 `check-key` 실행 시 메인 워크트리의 `data/prepared` 심볼릭 링크가 필요하다.

## Evaluator Findings
- **[Minor][quality] `src/service/app.py:205-243`** — start_turn(is_running=True) 이후 start_run에서 동시 요청 때문에 RunCapacityError가 나면 429만 반환하고 실행 중 턴이 남습니다. 다음 GET 때 정리되므로 데이터가 깨지지는 않습니다. -> 429를 반환하기 전에 방금 만든 턴을 즉시 마감하거나 롤백해야 합니다.
- **[Minor][quality] `docs/architecture.md`** — reconcile_orphaned_running_turns, on_terminal 같은 내부 함수 이름이 아키텍처 문서에 들어갔습니다. PRD가 요구한 계약 범위 안이라 큰 문제는 아니지만 문서 소유 원칙에서 약간 벗어납니다. -> 다음 문서 정리 때 내부 함수 이름 대신 동작 계약으로 다시 써야 합니다.

## AGENTS.md Promotion Candidates
- [ ] `src/service/storage.py`는 정규화 `threads` + `thread_turns(ON DELETE CASCADE)` 스키마를 사용하며, 일반 조회(`list_threads`/`get_thread`)에서는 `diagnostics_json`을 SELECT 목록에서 완전 제외한다.
- [ ] `src/service/app.py`는 `POST /api/v1/chat*`에서 기존 `thread_id` 소유권을 가드·일일 예산 차감 전에 선검증(`404` fail-closed)하고, `GET /api/v1/threads/{id}/diagnostics`도 세션 소유권(`404`) -> `X-Debug-Pin`(`403`/`429`) 순으로 이중 검증한다.
- [ ] `ChatRunManager`는 `owner_token_hash` 또는 `X-Run-Token` 상수 시간 일치로 Run 구독·취소를 허용하며, `POST /api/v1/chat/runs`는 `start_turn(is_running=True)` 즉시 기록 후 `on_terminal` 콜백(`orchestrator.finalize_run_terminal`)으로 취소·미처리 오류 턴을 안전하게 마감한다.
- [ ] 신규 워크트리에서는 `web/node_modules`와 `web/dist`가 미설치 상태이므로 US-003/US-004 실행 전 `npm --prefix web ci`가 필요하다.
