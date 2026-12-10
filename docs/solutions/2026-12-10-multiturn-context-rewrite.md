# Compound Learnings — ralph/multiturn-context-rewrite

- **Date:** 2026-12-10
- **Branch:** `ralph/multiturn-context-rewrite`

## Codebase Patterns
- `routing_v2.py`에서 짧은 회사 전환 위임(`_is_short_company_switch_query`)은 스팬 앞뒤를 토큰 단위로 분리하고 회사명 직후 조사는 경계 조건(`(?=$|[\s,.!?~·•])`) 하에 1회만 제거해 `'어음'` 등 금융 단어 오탐을 차단한다.
- `query_gatekeeper.py`에서 `inherit_active` 가드레일은 `_extract_meaningful_numbers`로 6자리 종목코드를 원문 숫자 보존 대상에서 제외하고, 타사 전환 시 원문에 없는 직전 활성 회사명 잔존·개행/장문 환각을 결정론적으로 폴백한다.

## Story Learnings
- **US-001**: 짧은 전환 발화에서 `min_len` 오폴백을 막으려면 전환 접속사·어미를 `_FILLER_TOKENS`에 포함하고, `enforce_gatekeeper_guardrails`에 `recent_turn_summaries`를 전달해 `search_all` 직후 타사 전환과 문맥 확장 상한을 안전하게 산출해야 한다.
- **US-002**: `_persist_turn_and_log`에서 `stage.updated_turn_summaries`를 얕은 복사해 `status == "sufficient"` 및 `error_code is None` 조건일 때만 마지막 항목에 `answer_preview`를 부착하면 비충족·일상·오류·취소 턴의 문맥 오염을 깔끔하게 차단할 수 있다.
- **US-003**: `GET /api/v1/threads/{thread_id}` 응답은 `slot_state`만 노출하고 `turn_summaries`는 SQLite `threads` 테이블(`ServiceStorage.get_thread`)에 별도 영속화되므로, 엔드포인트 테스트에서 HTTP 응답(`query_notice`·`slot_state`·`diagnostics` 비노출)과 스토리지 `turn_summaries`를 함께 검증하면 계약 누락 없이 확인 가능하다.

## Evaluator Findings
- **[Minor][quality] `src/service/chat/memory.py:522`** — `_MARKDOWN_EMPHASIS_RE = [`*_~]+`가 `~`와 `_`까지 지워서, '2023~2024년'이 '20232024년'처럼 기간 표기가 망가진 answer_preview가 저장됩니다. 이 값은 Gatekeeper가 기준 연도를 복원할 때 참고하는 입력입니다. -> `**`, `__`, 백틱처럼 짝을 이루는 마크다운 강조 기호만 제거하고, 숫자 사이의 `~`(기간 범위)와 일반 `_`는 남겨야 합니다.

## AGENTS.md Promotion Candidates
- [ ] `routing_v2.py`에서 짧은 회사 전환 위임(`_is_short_company_switch_query`)은 스팬 앞뒤를 토큰 단위로 분리하고 회사명 직후 조사는 경계 조건(`(?=$|[\s,.!?~·•])`) 하에 1회만 제거해 `'어음'` 등 금융 단어 오탐을 차단한다.
- [ ] `query_gatekeeper.py`에서 `inherit_active` 가드레일은 `_extract_meaningful_numbers`로 6자리 종목코드를 원문 숫자 보존 대상에서 제외하고, 타사 전환 시 원문에 없는 직전 활성 회사명 잔존·개행/장문 환각을 결정론적으로 폴백한다.
