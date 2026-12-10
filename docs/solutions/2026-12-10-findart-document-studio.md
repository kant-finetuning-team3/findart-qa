# Compound Learnings — ralph/findart-document-studio

- **Date:** 2026-12-10
- **Branch:** `ralph/findart-document-studio`

## Codebase Patterns
- `ServiceSettings`는 `documents: DocumentsFileConfig`(`extra="forbid"`, `frozen=True`)와 `overlay_db_path` 프로퍼티를 노출하며 `.env` 6키 계약을 유지한다.
- `OverlayCorpusEngine`은 Base 905건(`StructureCatalog`, `SemanticStructureDB`, `HybridContextualRetriever`, `BM25RetrieverAssembler`)을 불변으로 유지하고, `RLock` + 불변 `OverlaySearchSnapshot` 참조 교체로 3프로파일(`adaptive_crag`, `hybrid_no_luna`, `bm25_top3`)과 `PrecisionSpanWorkflow(corpus_rev=...)`를 원자적으로 동기화한다.
- `OverlayDocumentStore`는 SQLite WAL(`overlay_docs`, `overlay_chunks`, `overlay_meta/corpus_rev`)을 사용하며 재기동 시 `embedding_dim`이 일치하면 `embedding_blob`을 재임베딩 없이 복원한다.
- `FinDartChatOrchestrator`는 매 검색 턴 시작 시 불변 `OverlaySearchSnapshot`을 단일 고정하고 `_sanitize_slot_state_for_snapshot`으로 `corpus_rev` 변경 시 `last_contexts`/비활성 발행사 슬롯 오염을 차단한다. Overlay가 비어 있을 때 `bm25_assembler`는 Base `BM25RetrieverAssembler`를 무복사 재사용한다.
- `/api/v1/docs/parse`는 `request.form()` 진입 전 `Content-Length` 사전 검사(+4KiB 멀티파트 오버헤드)와 청크 스트리밍 읽기로 `max_upload_bytes` 초과 업로드를 즉시 413 거절한다.
- `FindartChatPortal`은 `RagDocumentStudio`에 `extraToolbarFilters`로 발행사 필터를 결합하고, 문서 변경 후 TanStack Query `["findart-docs"]`·`["findart-doc"]`·`["findart-health"]`를 함께 무효화하며, 403 응답 시 `debugPin`을 초기화하고 `DebugPinDialog`를 재오픈한다.

## Story Learnings
- **US-001**: `SemanticStructureDB(catalog_view, merged_tags, db_path=None)`은 SQLite 쓰기 없이 메모리에서 즉시 재사용 가능하며, `OverlayHybridRetriever`는 `base_allowed - masked_base_indices` 마스킹으로 Base `vectors.npy`를 1바이트도 수정하지 않고 수정·중단 문서를 차단한다.
- **US-002**: Overlay가 없을 때 `OverlayCorpusEngine`이 `self.base_bm25`를 직접 재사용해야 기존 `BM25RetrieverAssembler.assemble_top3_multidoc` 클래스 패치 스파이 계약이 깨지지 않으며, `runtime_dir` 오버라이드 시 `overlay_db_path`도 `semantic_db_path`처럼 격리 해석해야 테스트가 공용 `runtime/`을 오염시키지 않는다.
- **US-003**: `RagDocumentStudio`의 `metadataFields`에 `required: true`가 있으면 편집/생성 진입 시 `detailsOpen`을 기본 열어두어야 발행사 입력 UX와 브라우저 테스트가 매끄럽고, `FindartSourcePanel` 원문 캐시 키는 `["findart-doc", docId]`이므로 문서 수정·복원 시 `["findart-doc"]`도 함께 무효화해야 한다.
- **US-004**: `RagDocumentStudio` 목록 행 버튼은 `편집`, 원문 상세(read) 뷰 버튼은 `본문 편집`이며, `uv sync --extra service --extra e2e --offline`으로 오프라인 캐시에서 Playwright를 즉시 복원해 `make test-e2e`를 강제 실행할 수 있다.

## Evaluator Findings
- **[Minor][quality] `src/service/document_overlay.py:1154-1455`** — OverlayBM25Assembler가 BM25RetrieverAssembler의 private 필드(_doc_ids, _docs, _term_freqs, _avgdl 등)에 직접 접근합니다. assemble_top1_p0와 assemble_top3_multidoc 조립 로직도 src/rag/bm25.py에서 복제했습니다. 그래서 공용 조립기가 바뀌면 두 코드가 어긋날 수 있습니다. avgdl과 기존 토큰 IDF도 Overlay 반영 없이 근사값으로 둡니다. -> bm25.py에 문서 집합을 주입받는 공개 팩토리나 조립 헬퍼를 두고 재사용합니다. 근사 처리는 # debt: 주석으로 표시합니다.
- **[Minor][security] `src/service/app.py:676-700`** — Content-Length 헤더가 없는 chunked 업로드는 사전 검사를 통과합니다. 이 경우 Starlette request.form()이 파일 전체를 임시 파일로 스풀링한 뒤에야 청크 단위 읽기에서 413을 냅니다. 디스크 사용량을 늘리는 DoS 여지가 있습니다. PIN 인증 뒤에만 호출되므로 위험도는 낮습니다. -> Content-Length가 없으면 411/413으로 거절하거나, request.stream() 단계에서 누적 바이트 상한을 적용합니다.
- **[Minor][quality] `src/service/document_overlay.py`** — 저장소, 파서, 카탈로그 뷰, 하이브리드 검색기, BM25 뷰, 엔진이 2112줄 모듈 하나에 모여 있어 리뷰와 유지보수 부담이 큽니다. -> 역할별(store, parsing, retrieval views, engine)로 하위 모듈을 나누는 것을 검토합니다.

## AGENTS.md Promotion Candidates
- [x] `ServiceSettings`는 `documents: DocumentsFileConfig`(`extra="forbid"`, `frozen=True`)와 `overlay_db_path` 프로퍼티를 노출하며 `.env` 6키 계약을 유지한다.
- [x] `OverlayCorpusEngine`은 Base 905건(`StructureCatalog`, `SemanticStructureDB`, `HybridContextualRetriever`, `BM25RetrieverAssembler`)을 불변으로 유지하고, `RLock` + 불변 `OverlaySearchSnapshot` 참조 교체로 3프로파일(`adaptive_crag`, `hybrid_no_luna`, `bm25_top3`)과 `PrecisionSpanWorkflow(corpus_rev=...)`를 원자적으로 동기화한다.
- [x] `OverlayDocumentStore`는 SQLite WAL(`overlay_docs`, `overlay_chunks`, `overlay_meta/corpus_rev`)을 사용하며 재기동 시 `embedding_dim`이 일치하면 `embedding_blob`을 재임베딩 없이 복원한다.
- [x] `FinDartChatOrchestrator`는 매 검색 턴 시작 시 불변 `OverlaySearchSnapshot`을 단일 고정하고 `_sanitize_slot_state_for_snapshot`으로 `corpus_rev` 변경 시 `last_contexts`/비활성 발행사 슬롯 오염을 차단한다. Overlay가 비어 있을 때 `bm25_assembler`는 Base `BM25RetrieverAssembler`를 무복사 재사용한다.
- [x] `/api/v1/docs/parse`는 `request.form()` 진입 전 `Content-Length` 사전 검사(+4KiB 멀티파트 오버헤드)와 청크 스트리밍 읽기로 `max_upload_bytes` 초과 업로드를 즉시 413 거절한다.
- [x] `FindartChatPortal`은 `RagDocumentStudio`에 `extraToolbarFilters`로 발행사 필터를 결합하고, 문서 변경 후 TanStack Query `["findart-docs"]`·`["findart-doc"]`·`["findart-health"]`를 함께 무효화하며, 403 응답 시 `debugPin`을 초기화하고 `DebugPinDialog`를 재오픈한다.
- [ ] **[Minor][security] `src/service/app.py:676-700`** — Content-Length 헤더가 없는 chunked 업로드는 사전 검사를 통과합니다. 이 경우 Starlette request.form()이 파일 전체를 임시 파일로 스풀링한 뒤에야 청크 단위 읽기에서 413을 냅니다. 디스크 사용량을 늘리는 DoS 여지가 있습니다. PIN 인증 뒤에만 호출되므로 위험도는 낮습니다. -> Content-Length가 없으면 411/413으로 거절하거나, request.stream() 단계에서 누적 바이트 상한을 적용합니다.
