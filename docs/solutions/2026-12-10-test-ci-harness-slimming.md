# Compound Learnings — ralph/test-ci-harness-slimming

- **Date:** 2026-12-10
- **Branch:** `ralph/test-ci-harness-slimming`

## Codebase Patterns
- 테스트용 로컬 `ThreadingHTTPServer.serve_forever`는 기본 `poll_interval=0.5`로 `shutdown()`마다 0.5초씩 대기하므로 `kwargs={"poll_interval": 0.02}`를 전달해 테스트 병목을 방지한다.

## Story Learnings
- **US-001**: `tests/` 스위트는 stdlib-only 제약을 유지해야 하며, 워크트리 초기 실행 시 `web/node_modules`가 미설치 상태이므로 프론트엔드 검증(US-003/US-004) 시 `npm --prefix web ci` 또는 의존성 확인이 필요함.
- **US-002**: 워크트리에서 `npm --prefix web ci --offline && npm --prefix web run build`로 네트워크 없이 `web/node_modules`와 `web/dist`를 복구할 수 있음.
- **US-003**: Python `ThreadingHTTPServer.serve_forever()`의 기본 `poll_interval=0.5`가 로컬 모의 서버 테스트 종료마다 누적 8초 이상의 병목을 유발하므로 `poll_interval=0.02`로 단축하면 안정적으로 10초 이내 통과함.
- **US-004**: 워크트리에는 Git 제외 대상인 `data/prepared/`가 없어 `make check` 마지막 단계(`scripts/evaluate.py check-key`)만 파일 부재로 종료되며, `lint`·`web-build`·`typecheck`·`tests`·`tests_service`(6.64s)·`web test`(52건)·`verify-hf-mock`·`deploy-verify`는 모두 통과함. GitHub Branch Protection 필수 체크를 `CI Passed`로 전환하면 문서/`experimentals/` PR이 즉시 통과함.

## Evaluator Findings
- **[Minor][quality] `src/AGENTS.md:7`** — 하위 AGENTS.md가 아직 '최상위 도메인 Allowlist·허용 의존성 DAG(`tests/test_repo_conventions.py`)'를 자동 검사 근거로 적고 있다. 이 검사는 US-001에서 제거됐으므로 문서가 실제와 다르다. -> DAG/allowlist는 코드 리뷰 기준이라고 고치거나 해당 참조를 지운다.
- **[Minor][security] `tests_service/test_h5_precision_crag.py:444`** — PRD가 '중복'으로 지목한 OPENAI_BASE_URL 케이스를 지웠는데, PrecisionToolClient가 base_url 없이 주변 OPENAI_BASE_URL을 무시한다는 검증은 이것뿐이었다. test_config_separation.py:530은 OpenAIDenseEncoder와 LunaClient만 본다. -> test_config_separation.py:530의 기존 테스트에 PrecisionToolClient(api_key만 지정) 케이스를 한 줄 추가해 방어를 되살린다.
- **[Minor][spec] `tests/test_pure_judge_calibration.py:100-110`** — 13714 리터럴을 없애면서 '보정 앵커의 key.facts/notes가 answer-key.json과 일치해야 한다'는 데이터 무결성 검증까지 사라졌다. 리터럴과 상관없이 모든 앵커에 일반화할 수 있는 불변식이었다. -> 모든 앵커에 대해 answer-key의 facts/notes와 같은지 반복 검사하는 형태로 되살린다.
- **[Minor][spec] `tests_service/test_live_hf_verifier.py, tests_service/test_prepare_semantic_catalog.py`** — PRD는 '중복' dry-run 단언 제거를 요청했지만 두 파일의 deploy_my_cloud.sh --dry-run 테스트가 모두 삭제됐다. 실행 권한, rsync 제외 목록, --sync-semantic-db 동작을 검증하는 테스트가 하나도 남지 않았다. CI의 deploy-verify는 bash -n만 한다. -> 핵심 행위(exit 0, 원격 semantic DB 경로 출력)만 보는 dry-run 스모크를 한 곳에 남기거나, 뺀 이유를 PRD나 리뷰에 명시한다.

## AGENTS.md Promotion Candidates
- [x] 테스트용 로컬 `ThreadingHTTPServer.serve_forever`는 기본 `poll_interval=0.5`로 `shutdown()`마다 0.5초씩 대기하므로 `kwargs={"poll_interval": 0.02}`를 전달해 테스트 병목을 방지한다.
- [x] **[Minor][security] `tests_service/test_h5_precision_crag.py:444`** — PRD가 '중복'으로 지목한 OPENAI_BASE_URL 케이스를 지웠는데, PrecisionToolClient가 base_url 없이 주변 OPENAI_BASE_URL을 무시한다는 검증은 이것뿐이었다. test_config_separation.py:530은 OpenAIDenseEncoder와 LunaClient만 본다. -> test_config_separation.py:530의 기존 테스트에 PrecisionToolClient(api_key만 지정) 케이스를 한 줄 추가해 방어를 되살린다.
