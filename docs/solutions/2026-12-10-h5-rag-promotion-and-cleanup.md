# Compound Learnings — ralph/h5-rag-promotion-and-cleanup

- **Date:** 2026-12-10
- **Branch:** `ralph/h5-rag-promotion-and-cleanup`

## Codebase Patterns
- `src/rag/crag/` 내부 모듈은 `src.rag` 루트 대신 `src.rag.parsing`을 직접 import해야 `test_src_rag_internal_layering_preserves_stdlib_core`를 통과한다.
- `TableInfo.inherited_unit_line`은 기존 `unit_line`을 덮어쓰지 않고 별도 필드로 유지해 `chunking.py` 문맥 헤더 및 벡터 캐시 해시 호환성을 보존한다.
- `PrecisionToolClient`·`SemanticTagger` 등 공용 OpenAI 클라이언트는 비허용 `OPENAI_BASE_URL` 환경변수를 읽지 않고 명시 인자 `base_url`과 `src.evaluation.is_loopback_url` 기반 `httpx.Client(trust_env=False)`만 사용한다.
- `HybridContextualRetriever`는 벡터 캐시 해시 호환성을 위해 `sem_db`를 주입하지 않고, `SemanticStructureDB`는 `PrecisionSpanWorkflow`에만 전달한다.
- git worktree에서 `tests_service/test_e2e_demo_smoke.py`를 통과하려면 `web/node_modules` 심볼릭 링크 후 `web/dist`를 빌드해야 한다.
- `web/scripts/run-tests.mjs` esbuild 옵션에 `jsx: "automatic"`을 설정해야 `.test.tsx` 컴포넌트 테스트가 React 19 automatic JSX 런타임으로 실행된다.

## Story Learnings
- **US-001**: 구 `src/rag/crag/graph.py` 삭제 후 `src/service/orchestrator.py`와 `tests_service/test_rag_crag_promotion.py`의 H3 참조는 US-003에서 H5 계약으로 전환 예정이다.
- **US-002**: `src/service/__init__.py`가 `orchestrator.py`를 즉시 import하므로 US-003 전환 전까지 `orchestrator.py`의 구 `AdaptiveCRAGWorkflow` import를 `try/except ModuleNotFoundError`로 가드해 `src.service.config` 단위 테스트가 정상 동작하도록 유지했다.
- **US-003**: `PrecisionSpanWorkflow.run_question()`이 `search_result`를 반환하도록 보강해야 오케스트레이터 후보 텔레메트리가 유지되며, `span_assembler` 2문서 비대칭 캡과 `assembler` 7,000자 롤오버 캡은 `multi_doc_total_chars`/`total_budget` 상한으로 클램핑해야 `max_context_chars` 가드가 깨지지 않는다.
- **US-004**: Playwright 미설치 환경이라 브라우저 E2E 3건은 skip되었으며, 데스크톱/모바일 뷰포트 시각 확인은 Playwright 설치 환경 또는 수동 브라우저 점검으로 확인 필요.
- **US-005**: git worktree에서 `make check`의 `scripts/evaluate.py check-key`를 통과하려면 메인 저장소의 `data/prepared` 심볼릭 링크가 필요하며, 삭제된 실험 모듈을 가리키는 `report.md` 상대 링크도 `../../../../src/rag/crag/`로 갱신해야 `doc-gardening` 감사가 0 ERROR/0 WARN을 유지한다.

## Evaluator Findings
- **[Minor][spec] `scripts/ralph/prd.json (US-004 acceptanceCriteria[5])`** — 인수 기준 명령 `uv run python -m unittest tests_service/test_web_e2e_smoke.py -v`가 존재하지 않는 파일을 가리켜 exit 1로 끝난다. US-004 notes에는 'E2E 스모크 통과'라고 적혀 있지만, 구현 환경에서는 Playwright가 없어 브라우저 E2E 3건이 skip되었다(progress.txt:30). -> PRD 명령을 `make test-e2e`(또는 FINDART_REQUIRE_E2E=1 tests_service/test_e2e_demo_smoke.py)로 바로잡고, notes에 Playwright 환경에서 실제로 실행했는지 여부를 정확히 남긴다.

## AGENTS.md Promotion Candidates
- [ ] `src/rag/crag/` 내부 모듈은 `src.rag` 루트 대신 `src.rag.parsing`을 직접 import해야 `test_src_rag_internal_layering_preserves_stdlib_core`를 통과한다.
- [ ] `TableInfo.inherited_unit_line`은 기존 `unit_line`을 덮어쓰지 않고 별도 필드로 유지해 `chunking.py` 문맥 헤더 및 벡터 캐시 해시 호환성을 보존한다.
- [ ] `PrecisionToolClient`·`SemanticTagger` 등 공용 OpenAI 클라이언트는 비허용 `OPENAI_BASE_URL` 환경변수를 읽지 않고 명시 인자 `base_url`과 `src.evaluation.is_loopback_url` 기반 `httpx.Client(trust_env=False)`만 사용한다.
- [ ] `HybridContextualRetriever`는 벡터 캐시 해시 호환성을 위해 `sem_db`를 주입하지 않고, `SemanticStructureDB`는 `PrecisionSpanWorkflow`에만 전달한다.
- [ ] git worktree에서 `tests_service/test_e2e_demo_smoke.py`를 통과하려면 `web/node_modules` 심볼릭 링크 후 `web/dist`를 빌드해야 한다.
- [ ] `web/scripts/run-tests.mjs` esbuild 옵션에 `jsx: "automatic"`을 설정해야 `.test.tsx` 컴포넌트 테스트가 React 19 automatic JSX 런타임으로 실행된다.
