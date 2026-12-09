# PRD: FinDart QA 공시 챗봇 시연 시스템 (`oraeweb-kit` SPA + FastAPI/LangGraph + Langfuse)

## 1. Introduction / Overview

FinDart QA 프로젝트는 한국어 기업 공시 905건(`data/prepared/rag_documents.jsonl`)을 대상으로 정확한 수치·표·근거 기반 질의응답을 제공하는 시스템입니다. 지금까지 공용 평가 계층(`src/evaluation/`), 공용 BM25 RAG 조립기(`src/rag.py`), 팀 합의 SFT Post-Think 모델(`configs/sft-postthink/v14.json`), 그리고 멀티턴 30/30 통과를 검증한 개인 실험 Bounded Adaptive-CRAG(`experimentals/u_10o0o/rag/adaptive_crag/`)가 구축되었습니다.

본 PRD는 이를 **외부 공개 URL(`https://findart.29232923.xyz`)로 시연 가능한 완성형 챗봇 서비스**로 승격·구축하기 위한 요구사항을 정의합니다.
- **프론트엔드:** `oraeweb-kit`의 `templates/vite-admin` 및 `RagChatWorkspace`/`RagSourcePanel`/`RagMarkdown`을 `web/`에 이식해 멀티턴 스레드, 실시간 SSE 스트리밍, 마크다운 재무제표 표 렌더링, 클릭형 온디맨드 공시 원문 하이라이트, 그리고 `점검(디버그) 모드` + Langfuse 1클릭 딥링크를 제공합니다.
- **백엔드:** `adaptive_crag`의 Bounded H3 핵심 모듈을 `src/rag_crag/`로 공용 승격하고, `src/service/`에 FastAPI 서버(3종 RAG 프로파일 전환, SQLite 멀티턴 영속화·일일 예산·IP Rate Limit, 한국어 PII 마스킹, Fail-Open Langfuse 계층형 트레이싱, 방어적 튜터 14B 스트리밍 클라이언트, 정적 SPA 동시 서빙)를 구축합니다.
- **배포 패키징:** `my-cloud`(`oci-free-01`, `aarch64` 2 vCPU, 가용 RAM ~10 GiB, `oraeweb-caddy` on `my-cloud_default`) 실측 결과에 맞춰 단일 컨테이너 ARM64 Docker·Compose·Caddy 설정과 튜터 14B 엔드포인트 확정 시점 검증 절차를 `deployment/`에 완성합니다.

---

## 2. Goals

1. **멀티턴 + 실시간 토큰 스트리밍 + 근거 원문 대조 시연 완성:** 후속 질문(오타 보정·종목코드·약칭·이전 턴 비교·모호성 되묻기·단순 재표시)이 정상 동작하고, 14B 응답이 첫 토큰부터 실시간 SSE로 출력되며, 인라인 `[1]` 배지 클릭 시 905건 공시 원문을 온디맨드로 열어 발췌 구간과 재무제표 표를 하이라이트해 보여준다.
2. **디버깅 친화적 Langfuse 연동 및 점검 모드 분리:** 일반 방문자에게는 깔끔한 공시 QA 화면만 제공하고, 상단 `점검 모드`(PIN 보호 가능)를 켜면 턴별 라우팅·슬롯·검색 순위·CRAG·지연·`<think>` 사고 과정을 인앱 패널로 확인하고 Langfuse Cloud/팀 프로젝트의 해당 `trace_id`로 원클릭 이동한다.
3. **3종 RAG 프로파일 무중단 전환:** 기본 `adaptive_crag`(H3) 외에 `hybrid_no_luna`(H1a)와 공용 `bm25_top3`(`src/rag.py`)를 요청 프로파일로 전환해 비교 시연 및 장애 폴백을 지원한다.
4. **튜터 14B 엔드포인트 미정 상태에서도 100% 종단간 구현·검증 완료:** 방어적 `TutorLLMClient`(Mock/OpenAI 호환 스위치, 실시간 `<think>` 태그 분리기, `stream=False` 폴백)를 통해 엔드포인트 수령 전까지 로컬·CI·Docker 빌드·E2E 스모크를 전부 통과시키고, 수령 후 `.env` 교체만으로 즉시 실연동한다.
5. **저장소 규약 및 팀 회귀 100% 준수:** `src/`→`experimentals/` import 0건, 전 공용/서비스 파일 한국어 주석·docstring, 기존 표준 라이브러리 `python3 -m unittest discover -s tests -v`(58개+) 무훼손, `python3 scripts/evaluate.py check-key` 통과, Living Docs(`README.md`, `docs/architecture.md`, `docs/team-rules.md`) 동시 갱신.

---

## 3. User Stories

### US-001: `adaptive_crag` 핵심 모듈 공용 승격 (`src/rag_crag/`) 및 플러그형 `DenseEncoder`
**Tier:** standard
**Description:** As a FinDart developer, I want the verified Bounded H3 Adaptive-CRAG core modules promoted from `experimentals/u_10o0o/rag/adaptive_crag/` into `src/rag_crag/` with a pluggable `DenseEncoder` interface so that the shared FastAPI service can use them cleanly without violating `AGENTS.md` boundaries and can swap dense encoders on ARM64 `my-cloud` if needed.

**Acceptance Criteria:**
- [ ] `pyproject.toml`에 `[project.optional-dependencies]`로 `service`(`fastapi>=0.115,<1`, `uvicorn[standard]>=0.30,<1`, `pydantic>=2.8,<3`, `PyYAML>=6,<7`, `numpy>=1.26,<3`, `httpx>=0.27,<1`, `python-dotenv>=1.0,<2`, `langgraph>=0.3,<2`, `langchain-core>=0.3,<2`, `openai>=1.50,<3`, `langfuse>=3,<6`) 및 `dense-local`(`sentence-transformers>=3.3,<7`)을 추가한다.
- [ ] `.gitignore`에 `web/node_modules/`, `web/dist/`, `.venv/`, `.venv-rag/`를 추가한다.
- [ ] `experimentals/u_10o0o/rag/adaptive_crag/`의 Bounded H3 핵심 7모듈(`structure_db.py`, `chunking.py`, `hybrid_retriever.py`, `assembler.py`, `routing_v2.py`, `luna_client.py`, `graph.py`)을 `src/rag_crag/`로 승격한다(`precision_graph.py`, `tools_v2.py`, 벤치마크 CLI는 `experimentals/`에 유지).
- [ ] `src/rag_crag/encoders.py`에 `DenseEncoder` 프로토콜, `KureEncoder`(로컬 `KURE-v3`/`KURE-v2`/`KURE-v1` 설정 지원), `OpenAIDenseEncoder`(OpenAI Embeddings API 기반, RAM 0 GB 대안), `build_dense_encoder(dense_cfg)` 팩토리를 구현하고 `src/rag_crag/hybrid_retriever.py`가 이를 사용하도록 연결한다.
- [ ] `src/rag_crag/`의 모든 파일은 `experimentals/`를 전혀 import하지 않으며, 모든 주석(`#`)과 docstring을 한국어로 작성한다.
- [ ] `tests/test_repo_conventions.py`의 `_KOREAN_ENFORCED_DIRS`에 `ROOT / "tests_service"`를 추가한다.
- [ ] `tests_service/test_rag_crag_promotion.py`에서 `src/rag_crag/`의 구조 파싱, 하이브리드 RRF 검색, 표 보존 발췌, 멀티턴 라우팅/슬롯 유지, 플러그형 `DenseEncoder`(`Fake`/`OpenAIDenseEncoder` mock)를 외부 네트워크 없이 단위 검증한다.
- [ ] `python3 -m unittest discover -s tests -v`, `.venv-rag/bin/python -m unittest discover -s tests_service -v`, `.venv-rag/bin/python -m unittest discover -s experimentals/u_10o0o/rag/adaptive_crag/tests -v`가 모두 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-002: 서비스 코어 계층 — SQLite 스레드·예산·레이트리밋, 한국어 PII 마스킹, Fail-Open Langfuse 계층형 트레이서
**Tier:** hard
**Description:** As a service operator, I want persistent SQLite thread memory, abuse protection (IP rate limiting and daily budget), Korean PII masking, and fail-open nested Langfuse tracing so that the public `findart.29232923.xyz` demo runs safely and every turn is fully inspectable in Langfuse.

**Acceptance Criteria:**
- [ ] `src/service/__init__.py`와 `src/service/config.py`에 환경변수 기반 `ServiceSettings` 로더(`default_profile`, `tutor_llm_*`, `openai_api_key`, `dense_backend`, `langfuse_*`, `debug_pin`, `daily_chat_limit`, `rate_limit_per_min`, `thread_ttl_hours=24`, `data_dir`, `runtime_dir`, `static_dir`, `docs_enabled=False`)를 구현한다.
- [ ] `src/service/schemas.py`에 Pydantic v2 계약(`ChatRequest`, `ChatResponse`, `SourceCitation`, `DiagnosticsPayload`, `DocumentDetailResponse`, `FeedbackRequest`, `FeedbackResponse`, `HealthReadyResponse`, `ThreadStateResponse`, `DebugVerifyRequest`)을 정의하며, `docs/architecture.md` 필수 필드(`answer`, `sources`[`document_id`, `company`, `doc_type`, `title`, `excerpt`, `line_span`, `score`], `model_version`, `latency_ms`, `trace_id`, `status` [`sufficient`|`clarify`|`evidence_insufficient`|`model_call_failed`|`blocked`])를 모두 포함한다.
- [ ] `src/service/storage.py`에 단일 SQLite(`runtime/service.sqlite3`, WAL 모드, 스레드 안전 락)로 ① 멀티턴 스레드 저장소(`load_thread`/`save_thread`/`delete_thread`/`purge_expired_threads`, 24시간 TTL), ② 일일 총 호출 예산 카운터(`check_and_consume_daily_budget`), ③ IP 슬라이딩 윈도우 Rate Limiter(`check_rate_limit`, `X-Real-IP` 헤더 지원), ④ 사용자 피드백 기록 테이블 및 로컬 JSONL 실행 로그(`runs.jsonl`)를 구현한다.
- [ ] `src/service/masking.py`에 한국어 조사 결합 숫자 함정을 피하는 lookaround 정규식(`(?<!\d)...(?!\d)`) 기반 PII 마스킹(주민등록번호, 휴대전화/유선전화, 이메일, 카드번호, 계좌번호)을 구현한다.
- [ ] `src/service/tracing.py`에 Fail-Open Langfuse 계층형 트레이서(`ServiceTracer`)를 구현한다:
  - `deterministic_trace_id(request_id)` 생성 및 `langfuse_trace_url` (`{LANGFUSE_PUBLIC_BASE_URL}/project/{LANGFUSE_PROJECT_ID}/traces/{trace_id}`) 조립.
  - `Trace(trace_id, session_id=thread_id, tags=[profile, status])` 하위에 `route_and_rewrite`(span) → `luna_stage_a`(generation, 실행 시) → `retrieve`(retriever) → `crag_prune_and_assemble`(span) → `luna_stage_b`(generation, 실행 시) → `answer_14b`(generation: 실제 `messages` 전문, `model_version`, `usage`, `ttft_ms`) 계층 스팬 기록.
  - `record_feedback(trace_id, score_value, comment)`로 Langfuse `create_score` 전송.
  - 모든 Langfuse/JSONL 페이로드는 `masking.scrub_payload`를 거치며, SDK 미설치·키 미설정·네트워크 예외 시 절대 호출자에게 예외를 전파하지 않는다.
- [ ] `tests_service/test_service_core.py`에서 SQLite TTL 만료, 일일 예산 초과 차단, IP Rate Limit 초과 차단, 한국어 PII 마스킹(`900101-1234567로`, `010-1234-5678에서` 등), Langfuse fail-open 및 mock Langfuse 클라이언트 기반 계층 스팬·딥링크·스코어 기록을 검증한다.
- [ ] `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service -v`가 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-003: 방어적 14B 추론 클라이언트(`TutorLLMClient`), 3프로파일 통합 오케스트레이터 및 실제 토큰 SSE 스트리밍
**Tier:** hard
**Description:** As a FinDart user and developer, I want real token-by-token SSE streaming from a defensive OpenAI-compatible 14B client paired with all 3 RAG profiles (`adaptive_crag`, `hybrid_no_luna`, `bm25_top3`) so that responses stream smoothly, `<think>` tags never pollute final answers, and failure states are cleanly separated.

**Acceptance Criteria:**
- [ ] `src/service/llm_client.py`에 방어적 추론 계층을 구현한다:
  - `ThinkStreamSplitter`: 스트리밍 중 `<think>...</think>` 구간을 임의 청크 경계(1글자 단위 분할 포함)에서도 안전하게 파싱해 `("thinking_delta", text)`와 `("delta", text)`로 분리한다. `<think>` 태그가 없으면 원문 그대로 `delta`로 즉시 전달한다.
  - `OpenAICompatTutorLLM`: `AsyncOpenAI(base_url=..., api_key=...)` 기반 호출, `TUTOR_LLM_EXTRA_BODY_JSON` 파싱 전달, `stream=True` + `stream_options={"include_usage": True}` 지원(미지원 시 `TUTOR_LLM_STREAM_ENABLED=false` 폴백 및 근사 토큰 카운트), `asyncio.Semaphore` 동시성 상한, 타임아웃/HTTP 오류를 `ModelCallError`로 정규화.
  - `DeterministicMockTutorLLM`: 외부 엔드포인트 없이도 검색된 근거와 질문을 바탕으로 한국어 grounded 답변과 선택적 `<think>` 블록을 토큰 청크로 스트리밍하는 개발·테스트용 프로바이더(`TUTOR_LLM_PROVIDER=mock|openai_compat`).
- [ ] `src/service/orchestrator.py`에 `FinDartChatOrchestrator`를 구현한다:
  - 3종 프로파일 전환 지원: `adaptive_crag`(기본, `src/rag_crag/graph.py` `AdaptiveCRAGWorkflow` `service` 모드), `hybrid_no_luna`(`use_luna=False` `H1a` RRF), `bm25_top3`(`src/rag.py` `BM25RetrieverAssembler.assemble_top3_multidoc`).
  - `adaptive_crag` 실행 전 SQLite에서 `thread_id` 슬롯·이력을 로드하고 완료 후 저장한다. 동기 검색/그래프 호출은 `asyncio.to_thread`로 오프로드한다.
  - 비검색/조기 종료 분기(`clarify`, `clarify_metric`, `confirm`, `zero_catalog`, `insufficient`)에서는 14B 모델 호출 없이 해당 상태(`clarify` 또는 `evidence_insufficient`)와 안내 메시지를 반환한다.
  - `stream_chat(request)`는 실제 이벤트 순서 `status(routing/searching)` → `sources` → `status(generating)` → `thinking_delta`(있을 때만) → `delta`(실시간 토큰) → `diagnostics`(요청 시) → `done` (또는 오류 시 `error` + `status="model_call_failed"`)를 yield 한다.
  - `chat(request)`(동기 JSON)와 `stream_chat(request)`가 동일한 RAG·트레이싱·저장소 계약을 공유한다.
- [ ] `tests_service/test_orchestrator_stream.py`에서 ① `ThinkStreamSplitter` 경계 테스트(1글자 분할, 닫힘 미완료, 태그 없음), ② 3프로파일(`adaptive_crag`, `hybrid_no_luna`, `bm25_top3`) 정상 실행, ③ 멀티턴 2턴 슬롯 유지 및 `clarify`/`evidence_insufficient` 분기, ④ 로컬 Mock OpenAI 호환 HTTP 서버(`NO_PROXY=127.0.0.1,localhost`) 상대 실시간 `stream=True`, `stream=False` 폴백, HTTP 500 → `model_call_failed` 구분을 검증한다.
- [ ] `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service -v`가 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-004: FastAPI HTTP/SSE 앱, 온디맨드 공시 원문 API, 점검 모드 PIN 가드 및 단일 컨테이너 SPA 서빙
**Tier:** standard
**Description:** As a frontend client and API caller, I want a clean FastAPI server exposing streaming chat, on-demand document lookup, feedback, thread reset, PIN-guarded debug mode, and static SPA serving so that one lightweight container handles the entire FinDart web app behind `oraeweb-caddy`.

**Acceptance Criteria:**
- [ ] `src/service/app.py`에 `create_app(settings=None, orchestrator=None, auto_initialize=True)` 팩토리와 기본 `app` 인스턴스를 구현한다:
  - `GET /api/health/ready`: 코퍼스·인덱스 초기화 완료 시 `200`, 미준비 시 `503`(fail-closed)과 활성 프로파일·문서 수·Dense 백엔드·Langfuse 활성 여부 반환.
  - `POST /api/v1/chat`: 동기 JSON 응답(`docs/architecture.md` 계약 준수), Rate Limit/일일 예산 초과 시 `429`.
  - `POST /api/v1/chat/stream`: `StreamingResponse(..., media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})`.
  - `GET /api/v1/docs/{document_id}`: 905문서 중 해당 `document_id`의 원문 마크다운, 회사명, 공시유형, `source_references`, 절/표 목차를 온디맨드 반환(미존재 시 `404`).
  - `GET /api/v1/companies`: 코퍼스 등록 고유 발행사 목록 반환.
  - `POST /api/v1/feedback`: `trace_id`와 `helpful`/`comment`를 받아 SQLite와 Langfuse Score에 기록.
  - `GET /api/v1/threads/{thread_id}` 및 `DELETE /api/v1/threads/{thread_id}`: 스레드 슬롯 상태 조회 및 초기화.
  - `POST /api/v1/debug/verify`: `DEBUG_PIN` 설정 시 PIN 검증(일치 `200`, 불일치 `403`, 미설정 시 `200` + `pin_required: false`). `DEBUG_PIN`이 설정된 상태에서 유효한 `X-Debug-Pin` 헤더 없이 `include_diagnostics=true` 또는 비기본 `profile`을 요청하면 `403` 또는 진단 필드 자동 제거로 격리한다.
  - `DOCS_ENABLED=False`(기본)일 때 `/docs`, `/redoc`, `/openapi.json`을 비활성화한다.
  - `STATIC_DIR`(`web/dist`)이 존재할 경우 `/assets/*` 정적 파일(`Cache-Control: public, max-age=31536000, immutable`)과 비-`/api/*` 경로의 SPA `index.html` 폴백을 서빙한다.
- [ ] `tests_service/test_fastapi_endpoints.py`에서 FastAPI `TestClient`로 위 전 엔드포인트(`/api/health/ready` 200/503, `/api/v1/chat`, `/api/v1/chat/stream` SSE 이벤트 파싱, `/api/v1/docs/{id}` 200/404, `/api/v1/companies`, `/api/v1/feedback`, `/api/v1/threads/{id}`, `/api/v1/debug/verify` 및 PIN 강제, Rate Limit `429`, `DOCS_ENABLED=False` `/docs` 404, 임시 `STATIC_DIR` SPA 폴백)을 검증한다.
- [ ] `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service -v`가 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-005: `web/` Vite SPA 스캐폴드 및 `oraeweb-kit` `RagChatWorkspace` FinDart 브랜딩·SSE 이식
**Tier:** standard
**Description:** As a FinDart demo visitor, I want a clean Korean corporate-disclosure chat interface built from `oraeweb-kit`'s Vite SPA and `RagChatWorkspace` with multi-turn thread history and real-time streaming so that I can ask follow-up questions smoothly on desktop and mobile.

**Acceptance Criteria:**
- [ ] `/home/jake/workspace/projects/oraeweb-kit/templates/vite-admin` 및 `registry/blocks/rag/*`(`RagChatWorkspace`, `RagMarkdown`, `RagSourcePanel`, `RagUsageGuideDialog`, `types.ts`), `registry/styles/tokens.css`, 필요한 `registry/ui/*`를 참조해 `web/` Vite + React 19 + TypeScript + Tailwind v4 SPA를 구성한다(`web/vite.config.ts`에 `/api` → `http://127.0.0.1:8000` 개발 프록시 포함).
- [ ] `DESIGN.md`의 FinDart 네이비 테마(`#1d4354`), 한국어 공시 도메인 문구(`enableDocumentManager={false}`), 비-Test 시연 예시 질문 4종(단일 수치 조회, 재무 표 비교, 멀티턴 후속 질문 유도, 약칭/오타 시연 — `qa_test_*` 문항 0건)을 적용한다.
- [ ] `web/src/lib/rag-api.ts`에 Zod 스키마 기반 API/SSE 클라이언트를 구현한다(`streamChat`으로 `status`/`sources`/`thinking_delta`/`delta`/`diagnostics`/`done`/`error` 이벤트 파싱, `fetchDocument`, `sendFeedback`, `deleteThread`, `verifyDebugPin`, `fetchHealth`).
- [ ] `web/src/components/FindartChatPortal.tsx`에서 ① `localStorage` 기반 멀티턴 스레드 영속화 및 서버 `thread_id` 동기화(스레드 삭제 시 `DELETE /api/v1/threads/{id}` 호출), ② `AbortController` 기반 스트리밍 중단·재시도, ③ `sufficient`/`clarify`/`evidence_insufficient`/`model_call_failed`/`429` 상태별 명확한 배지 및 한국어 안내 표시를 구현한다.
- [ ] `web/`에 개발자 은어(`DB`, `API`, `벡터`, `토큰`)가 일반 화면 문구에 노출되지 않도록 점검한다.
- [ ] `npm --prefix web ci && npm --prefix web run typecheck && npm --prefix web run build`가 에러 없이 통과한다.
- [ ] Typecheck passes.

---

### US-006: 온디맨드 공시 원문 뷰어(표·발췌 하이라이트) 및 `점검(디버그) 모드` · Langfuse 딥링크 패널
**Tier:** standard
**Description:** As a presenter and developer, I want clicking citation badges to load full corporate disclosures on demand with highlighted excerpt spans and financial tables, plus a toggleable Debug/Inspector mode showing routing/retrieval/CRAG telemetry and a 1-click Langfuse trace deep-link.

**Acceptance Criteria:**
- [ ] `web/src/components/FindartSourcePanel.tsx`(또는 `RagSourcePanel` 확장)에서 인용 배지(`[1]`/`[S1]`) 또는 근거 카드 클릭 시 TanStack Query(`useQuery`)로 `GET /api/v1/docs/{document_id}`를 온디맨드 조회한다(초기 페이지 로드 시 905문서 전체를 내려받지 않음; 로딩 스켈레톤 및 오류 재시도 버튼 제공).
- [ ] 원문 뷰어 상단에 회사명·공시유형·짧은 `document_id` 배지와 **`발췌 구간 보기` / `전체 원문 보기` 전환 탭**을 제공하고, 전체 원문 보기에서 `line_span` 발췌 구간을 하이라이트 + 자동 스크롤하며 마크다운 재무제표 표의 `tabular-nums` 및 가로 스크롤을 유지한다.
- [ ] 상단 헤더에 **`점검 모드` 토글 버튼**을 배치한다:
  - 서버에 `DEBUG_PIN`이 설정된 경우 간결한 PIN 입력 모달(`/api/v1/debug/verify`) 통과 후 활성화되고 세션 메모리에 `X-Debug-Pin`을 보관한다(미설정 시 즉시 토글).
  - `점검 모드`가 꺼져 있으면 일반 화면에 프로파일·점수·`trace_id`·`<think>` UI가 일절 노출되지 않는다.
  - `점검 모드`가 켜지면 ① **RAG 프로파일 전환 셀렉터**(`adaptive_crag` / `hybrid_no_luna` / `bm25_top3`), ② 턴별 접이식 **`DiagnosticsDrawer`**(라우팅 `action`·추적 슬롯 `company`/`doc_type`·`standalone_query`, 후보 문서별 `bm25_rank`/`dense_rank`/`rrf_score`/`margin_gap`, `adaptive_skip`/`crag_action`, `model_version`, 지연 분해 `retrieval_ms`/`luna_ms`/`ttft_ms`/`generation_ms`, 접이식 `<think>` 사고 과정, `trace_id` 복사 버튼, `langfuse_trace_url`이 있을 때 새 탭 **`Langfuse에서 열기`** 링크 버튼)를 표시한다.
- [ ] 답변 하단 👍/👎 피드백 버튼이 `POST /api/v1/feedback`을 호출하고 완료 상태 및 오류 복구를 표시한다.
- [ ] `web/src/lib/rag-api.test.ts` (또는 Vitest 단위 테스트: SSE 파서·`<think>` 이벤트·`diagnostics` 파싱) 및 `npm --prefix web run typecheck && npm --prefix web run build`가 통과한다.
- [ ] Typecheck passes.

---

### US-007: `my-cloud` ARM64 단일 컨테이너 배포 패키징(`deployment/`), 통합 E2E/UI 스모크 및 Living Docs 동기화
**Tier:** standard
**Description:** As a team deployer, I want production-ready ARM64 Docker/Compose/Caddy assets for `my-cloud`, an automated full-stack E2E + UI smoke test, and synchronized repository documentation so that deploying `findart.29232923.xyz` and swapping in the tutor 14B endpoint later takes minutes with zero surprises.

**Acceptance Criteria:**
- [ ] `deployment/Dockerfile.api`를 멀티스테이지로 작성한다: Stage 1(`node:22-alpine`)에서 `web/` Vite 프로덕션 빌드 → Stage 2(`python:3.12-slim`, `linux/arm64` 호환, CPU-only PyTorch 옵션 지원, 비루트 유저 `10001:10001`, `web/dist` 복사, `uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --workers 1 --proxy-headers`).
- [ ] `deployment/compose.production.yaml`을 작성한다: `findart-api` 단일 서비스, `my-cloud_default` 외부 네트워크 연결(호스트 포트 미노출), `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `mem_limit: 7g`, `tmpfs: /tmp`, `/opt/findart-qa/data` read-only 마운트, `/opt/findart-qa/runtime` 볼륨, `/api/health/ready` `healthcheck`.
- [ ] `deployment/Caddyfile.findart.snippet`(`findart.29232923.xyz` → `reverse_proxy findart-api:8000` + `header_up X-Real-IP {remote_host}` + `flush_interval -1`)과 `deployment/.env.example`(시크릿 값 0, 튜터 14B·OpenAI·Langfuse·Dense 백엔드·PIN·예산 환경변수 설명)을 작성한다.
- [ ] `deployment/README.md`에 ① `my-cloud` ARM64 빌드·배포 및 무중단 `caddy reload` 절차, ② `KURE-v3` ARM64 2 vCPU 쿼리 지연 실측 및 `KURE-v2`/OpenAI 임베딩 전환 가이드, ③ **튜터 14B 엔드포인트 확정 시 5분 `curl` 검증 체크리스트**(스트리밍·`<think>`·`usage`·타임아웃)를 정리한다.
- [ ] `tests_service/test_e2e_demo_smoke.py`에서 Mock OpenAI 호환 튜터 서버 + 실제 `create_app()` + 빌드된 `web/dist`를 로컬 포트로 기동해 SPA `index.html`, `/api/health/ready`, 멀티턴 2턴 SSE 스트리밍, 온디맨드 `/api/v1/docs/{id}`, `/api/v1/feedback` 종단간 동작을 검증한다(가능한 환경에서는 Playwright 헤드리스 스모크로 데스크톱 `1440x1080`·모바일 `390x844` 수평 오버플로 0 및 콘솔 에러 0 확인).
- [ ] Living Docs를 최신 구조와 일치시킨다:
  - `README.md`: 파일 구조 트리에 `src/rag_crag/`, `src/service/`, `web/`, `deployment/`, `tests_service/` 반영 및 로컬 챗봇 시연 실행 가이드 추가.
  - `docs/architecture.md`: `현재 코드와 공통 계층` 표 및 FastAPI 서비스 엔드포인트·응답/오류 구분 계약 최신화.
  - `docs/team-rules.md`: Git 추적 대상 경로 최신화.
- [ ] 최종 전체 검증 통과: `python3 -m unittest discover -s tests -v`, `python3 scripts/evaluate.py check-key`, `.venv-rag/bin/python -m unittest discover -s tests_service -v`, `npm --prefix web run typecheck && npm --prefix web run build`.
- [ ] Typecheck passes.

---

## 4. Functional Requirements

- **FR-1 (공용 RAG 승격):** `src/rag_crag/`는 `experimentals/`를 import하지 않고 독립 실행되며, 905문서 `data/prepared/rag_documents.jsonl` 및 `catalog.sqlite3`/벡터 번들을 로드해 Bounded H3 Adaptive-CRAG(`route` → `stage_a` → `retrieve` → `stage_b` → `struct_expand`/`requery` → `assemble`)를 수행해야 한다.
- **FR-2 (플러그형 Dense 인코더):** `DENSE_BACKEND` 설정(`kure_local` | `openai_api` | `none`)에 따라 `KURE-v3`/`KURE-v2`/`KURE-v1` 로컬 모델 또는 OpenAI 임베딩 API를 선택할 수 있어야 하며, `none` 또는 장애 시 BM25 단독(`bm25_top3`)으로 안전하게 동작해야 한다.
- **FR-3 (3종 프로파일 전환):** `ChatRequest.profile`은 `adaptive_crag`(기본), `hybrid_no_luna`, `bm25_top3` 3개 값을 지원해야 하며, `adaptive_crag` 실행 중 OpenAI `gpt-6-luna` 키 누락·오류 시 무손실 `hybrid_no_luna`로 폴백하고 진단에 폴백 사유를 기록해야 한다.
- **FR-4 (멀티턴 상태 유지):** 서버는 `thread_id` 단위로 `slot_state`, `turn_history`, `turn_summaries`를 SQLite에 영속 저장(24시간 TTL)하고, 클라이언트는 `localStorage`에 스레드 목록을 유지하며 스레드 전환·신규 대화·삭제(`DELETE /api/v1/threads/{id}`)를 지원해야 한다.
- **FR-5 (실시간 토큰 SSE 스트리밍):** `POST /api/v1/chat/stream`은 `status` → `sources` → (`thinking_delta` 선택) → `delta` → (`diagnostics` 선택) → `done` (또는 `error`) 순서의 표준 SSE 이벤트를 전송하며, 튜터 엔드포인트가 `stream=True`를 반환할 때 답변 완성 대기 없이 토큰 단위로 즉시 `delta`를 스트리밍해야 한다.
- **FR-6 (방어적 `<think>` 스트림 분리):** `TutorLLMClient`는 `<think>...</think>` 태그가 여러 청크에 걸쳐 분할 도착하더라도 답변 본문(`delta`)에 `<think>`/`</think>` 태그가 절대 누출되지 않도록 실시간 분리해야 한다.
- **FR-7 (`docs/architecture.md` 응답·오류 계약):** `POST /api/v1/chat` 및 `done` 페이로드는 `answer`, `sources`(`document_id`, `company`, `doc_type`, `title`, `excerpt`, `line_span`, `score`), `model_version`, `latency_ms`, `trace_id`, `status`를 반드시 포함하며, 근거 부족(`evidence_insufficient`), 되묻기(`clarify`), 모델 호출 실패(`model_call_failed`), 정책 차단(`blocked`)을 명확히 구분해야 한다.
- **FR-8 (온디맨드 공시 원문 보기):** `GET /api/v1/docs/{document_id}`는 요청된 단일 공시의 전문 마크다운·메타·목차를 반환하며, 프론트엔드 `FindartSourcePanel`은 인용 클릭 시에만 이를 조회·캐싱하고 발췌 라인 구간을 하이라이트해야 한다.
- **FR-9 (Langfuse 계층형 트레이싱 & Fail-Open):** 한 턴의 실행은 단일 `trace_id`와 `session_id=thread_id` 아래 `route_and_rewrite`, `retrieve`, `crag_prune_and_assemble`, `answer_14b` 스팬/제너레이션으로 기록되며, Langfuse 장애 시에도 채팅 응답은 정상 완료되고 `var/runs.jsonl`에 동일 `trace_id`로 남는다.
- **FR-10 (점검 모드 & Langfuse 딥링크):** 일반 화면에는 개발자 진단 용어를 숨기고, 상단 `점검 모드` 활성화(설정 시 PIN 인증) 시에만 프로파일 전환, 턴별 라우팅/검색/CRAG/지연/`<think>` 진단 패널, `trace_id` 복사, `Langfuse에서 열기` 새 탭 딥링크를 노출한다.
- **FR-11 (사용자 피드백 스코어링):** 답변 하단 👍/👎 버튼은 `POST /api/v1/feedback`을 통해 `trace_id`와 연결된 피드백을 SQLite 및 Langfuse Score(`user_feedback`)로 기록한다.
- **FR-12 (공개 데모 보안 & 남용 방지):** `X-Real-IP` 기반 IP Rate Limit(분당 기본 10회), SQLite 일일 총 호출 상한(`DAILY_CHAT_LIMIT`, 기본 300회), 질문 길이 상한(1,000자), 한국어 lookaround PII 마스킹, 운영 `/docs` 비활성화(`DOCS_ENABLED=0`)를 적용한다.
- **FR-13 (단일 컨테이너 ARM64 배포 패키징):** `findart-api` 컨테이너 1개가 `/api/*`와 `web/dist` 정적 SPA를 함께 서빙하며, `my-cloud_default` 네트워크 + `oraeweb-caddy` `flush_interval -1` 설정과 `linux/arm64` 멀티스테이지 Dockerfile을 제공한다.
- **FR-14 (저장소 규약 및 문서 동기화):** `src/`, `scripts/`, `tests/`, `tests_service/`의 모든 Python 주석·docstring은 한국어이며, `src/`→`experimentals/` import 0건, 전체 `AGENTS.md` 150줄 이하, `README.md`·`docs/architecture.md`·`docs/team-rules.md` 상대경로 링크 무결성을 유지한다.

---

## 5. Non-Goals (Out of Scope)

- **자율 도구 호출 에이전트(`H5 precision_graph.py`, `tools_v2.py`)의 공용 승격 및 시연 노출** (`AGENTS.md` 서비스 범위 경계 준수).
- **실제 `my-cloud` 서버 SSH 자동 배포, `/opt/oraeweb/infra/my-cloud/Caddyfile` 직접 수정 및 DNS 레코드 변경** (자동 구현 루프에서는 검증된 `deployment/` 산출물까지만 생성, 실배포는 수동 1회 실행).
- **튜터 14B 엔드포인트 실서버 호출 테스트** (엔드포인트 URL·키 확정 시점에 `deployment/README.md` 5분 체크리스트로 수행).
- **Langfuse 자체 셀프호스팅(`my-cloud` ClickHouse/Redis/MinIO 설치)** — Langfuse Cloud 또는 팀 공용 인스턴스 연동으로 확정.
- **회원가입·로그인·RBAC·공시 문서 편집 스튜디오(`enableDocumentManager=true`)** — 공개 시연 + 점검 모드 PIN 분리로 단순화.
- **Test 풀(`qa_test_candidates.jsonl`, `test-200`, `sft-test-200`) 문항의 시연 예시 질문 노출 또는 튜닝 활용.**

---

## 6. Design Considerations

- **디자인 기준 문서:** 루트 [DESIGN.md](../DESIGN.md)의 FinDart 네이비(`#1d4354`) 토큰과 Anti-AI-Slop 규칙을 준수한다.
- **`oraeweb-kit` 재사용 맵:**
  - 스타터 뼈대: `/home/jake/workspace/projects/oraeweb-kit/templates/vite-admin/` (`package.json`, `vite.config.ts`, `tsconfig.json`, `src/providers/QueryProvider.tsx`, `src/index.css`)
  - 채팅·근거·표 블록: `/home/jake/workspace/projects/oraeweb-kit/templates/next-app/src/components/blocks/rag/` (`RagChatWorkspace.tsx`, `RagMarkdown.tsx`, `RagSourcePanel.tsx`, `RagUsageGuideDialog.tsx`, `types.ts`) 및 `RagChatPortal.tsx`
  - 테마 토큰: `/home/jake/workspace/projects/oraeweb-kit/registry/styles/tokens.css`
- **공시 원문 하이라이트 UX:** `RagSourcePanel`을 확장해 인용된 `line_span`(예: 42~68행)을 부드러운 네이비 틴트(`#e9f2f6`)와 좌측 3px 액센트 바로 강조하고, `발췌 구간 / 전체 원문` 탭 전환으로 긴 공시(수만 자)에서도 핵심 재무표를 즉시 확인할 수 있게 한다.
- **시연 예시 질문 4종 (비-Test 안전 시나리오):**
  1. 단일 수치 조회 (예: `삼성전자` 또는 Train/Dev 코퍼스 공시 기반 질문)
  2. 표 비교·증감 확인
  3. 약칭·오타 질의 (예: `한전` / `HNN` 등 `adaptive_crag` 멀티턴 시나리오)
  4. 멀티턴 후속 질문 유도 안내 (첫 질문 후 "연결 기준 말고 별도는?" 같은 후속 질문 팁)

---

## 7. Technical Considerations

- **`my-cloud` (`oci-free-01`) 실측 스펙 (`2026-12-09`):**
  - `aarch64` (Oracle Ampere `Neoverse-N1`, 2 vCPU, `bf16` 미지원) / 총 RAM `11.65 GiB` (가용 `~10 GiB`, **Swap `0 B`**) / 디스크 여유 `35 GB`.
  - 가동 중 컨테이너 총합 `~612 MiB` (`oraeweb-caddy`, `oraeweb-stage`, `daily-n8n`, `daily-n8n-postgres`, `wg-easy`). `oraeweb-caddy`는 `my-cloud_default` 네트워크에 연결되어 있으며 `/opt/oraeweb/infra/my-cloud/Caddyfile`만 마운트됨.
  - 따라서 **`findart-api` 단일 컨테이너**가 `/api/*`와 `web/dist`를 동시 서빙하고 `my-cloud_default`에 붙는 구조가 기존 운영 서비스 무중단(`caddy reload`)에 최적이다.
  - `KURE-v3`는 디스크 2.2 GB(CPU `fp32` ~4.5~5.5 GB)로 10 GiB RAM에 적재 가능하나, 2 vCPU 지연 또는 Swap 0 B 피크에 대비해 `mem_limit: 7g` + 플러그형 `DenseEncoder`(`KURE-v2` 295 MB / OpenAI 임베딩 API 0 GB) 전환 경로를 기본 탑재한다.
- **저장소 규약 및 테스트 격리 (`tests/test_repo_conventions.py`):**
  - `python3 -m unittest discover -s tests -v`: 표준 라이브러리 전용 공용 테스트(58개) — 외부 패키지 없이 항상 통과해야 함.
  - `.venv-rag/bin/python -m unittest discover -s tests_service -v`: `[service]` 선택 의존성 테스트(신규 `rag_crag` + `service` + `e2e`) — 스킵 0으로 전수 실행.
  - `NO_PROXY=127.0.0.1,localhost`: 로컬 Mock HTTP 서버 테스트 시 프록시 환경 우회 적용.
  - `AGENTS.md` 총 줄 수 상한 150줄 유지(현재 41줄 — `web/` 등에 `AGENTS.md` 추가 금지).
- **`src/rag.py` 내부 헬퍼 의존 정리:** `adaptive_crag`가 참조하던 `src.rag`의 `_`-접두사 함수(`_is_table_line`, `_allocate_char_budgets` 등)는 `src/rag_crag/` 승격 시 기존 동작을 깨지 않는 범위에서 깔끔하게 재사용하거나 공개 별칭을 유지한다.

---

## 8. Success Metrics

- **회귀 무결성:** 기존 `python3 -m unittest discover -s tests -v` 100% PASS, `python3 scripts/evaluate.py check-key` 100% PASS, `tests_service/` 전체 100% PASS, `experimentals/u_10o0o/rag/adaptive_crag/tests/` 12/12 PASS.
- **스트리밍 체감 지연:** Mock/로컬 서버 기준 SSE `status` 이벤트 `< 100ms`, `sources` 이벤트가 `delta`보다 항상 선행, `<think>` 누출 건수 `0건`.
- **프론트엔드 품질:** `npm --prefix web run typecheck` 및 `build` 에러 0, 데스크톱(`1440x1080`)·모바일(`390x844`) 수평 오버플로 0, 콘솔 에러 0, 초기 번들에 905문서(6.4 MB) 미포함.
- **관측성 및 장애 격리:** Langfuse 키 미설정/오류 시에도 채팅 성공률 100%(fail-open), 정상 요청 100%에 `trace_id` 반환, `evidence_insufficient`와 `model_call_failed` 오분류 0건.
- **배포 준비도:** `deployment/Dockerfile.api`·`compose.production.yaml`·`Caddyfile.findart.snippet`·`.env.example`·`README.md`가 실제 `my-cloud` 실측 구조(`aarch64`, `my-cloud_default`, `flush_interval -1`)와 100% 일치.

---

## 9. Open Questions

1. **튜터 14B 엔드포인트 확정 스펙 (추후 수령 시 확인):** 실제 `TUTOR_LLM_BASE_URL` / `MODEL`이 `stream=True`, `stream_options.include_usage`, `extra_body.chat_template_kwargs.enable_thinking`을 어떻게 처리하는지 `deployment/README.md`의 5분 체크리스트로 1회 확인 후 `.env` 값 확정.
2. **`my-cloud` ARM64 2 vCPU에서의 `KURE-v3` 실측 지연:** 실배포 직후 쿼리 1회 인코딩 P95가 1.5초를 초과하면 `DENSE_BACKEND`를 `KURE-v2` 또는 `openai_api`로 전환(재색인 비용 < \$0.02).
3. **공개 데모 기본 프로파일과 OpenAI `gpt-6-luna` 월 예산:** `DAILY_CHAT_LIMIT`(기본 300회) 및 `DEBUG_PIN` 값을 실제 배포 `.env`에서 최종 지정.
