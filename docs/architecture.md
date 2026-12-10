# 구조 설계 원칙

FinDart 공시 질의응답에 적용할 코드·모듈·인터페이스 규약이다. 한 질문의 기본 흐름은 **공시 검색 → 문맥 조립 → 답변 생성 → 답변과 출처 검증**이다.

## 현재 코드와 공통 계층

현재 저장소에는 공통 평가·데이터 준비·SFT Post-Think·RAG·FastAPI 서비스 계층이 `src/`에 구현되어 있으며, 신규 실험 모듈은 검증·합의 후 `src/`로 승격한다.

| 경로 | 현재 구현 상태 | 역할과 승격 대상 |
| --- | --- | --- |
| `src/` | `evaluation/` 패키지, `corpus.py`, `baseline.py`, `postthink.py`, `evaluation_reports.py`, `rag/` 패키지(`parsing.py`·`bm25.py`·`crag/`), `service/` 패키지 구현 | 팀 공통 모듈. 평가 패키지, 데이터 격리·기준선·2단계 Post-Think 추론기(`b512g`/`p0lock`), 통합 RAG 패키지(stdlib-only 공시 파싱 기반 `parsing.py`·BM25 조립기 `bm25.py` 및 승격된 H5 Precision-Span Tool-RAG 코어 `src/rag/crag/`: `structure_db`·`hybrid_retriever`·`assembler`·`routing_v2`·`query_gatekeeper`·`semantic_indexer`·`span_assembler`·`tools_v2`·`precision_graph`·`chunking`·`luna_client`, 교체형 `DenseEncoder` 포함), `ServiceContainer` Composition Root + 6개 도메인 패키지(`infra/`, `chat/`, `documents/`, `threads/`, `feedback/`, `system/`) 기반 FastAPI HTTP/SSE 백엔드(`src/service/`) |
| `scripts/` | `prepare_findart.py`, `prepare_rag_eval.py`, `prepare_semantic_catalog.py`, `evaluate.py`, `verify_live_hf_endpoint.py` 구현 | 팀 공용 데이터 준비, 무누수 RAG Dev 추출·고정 RAG 입력 조립, H5 시맨틱 DB(`catalog_v2.sqlite3`) 3모드 준비, 배치 평가·보정(`hybrid`/`pure_llm`, `calibrate`), 확정 HF vLLM 14B 엔드포인트 4대 검증 CLI |
| `configs/` | `evaluation/v1/`, `service/{base,local,production,test}.yaml`, `sft-baseline/v1.json`, `sft-postthink/v14.json` 구현 | 평가 기준(`judge.md`·`pure_judge.md`·`calibration-anchors.json`·`calibration-policy.json`), 공식 고정 세트(`test*.json`·`calibration.json`)·후보 풀(`train-dev.json`), 2계층 서비스 YAML 프로파일(`configs/service/`), SFT 기준선 및 팀 합의 Post-Think 설정 |
| `tests/` | `test_evaluation.py`, `test_evaluation_modules.py`, `test_pure_judge_calibration.py`, `test_rag_assembly.py`, `test_rag_eval_cli.py`, `test_postthink.py`, `test_common_test.py`, `test_shared_utils.py`, `test_repo_conventions.py` 구현 | 채택한 공통 동작·데이터 분할·평가·순수 LLM Judge 보정·공용 RAG 조립·CLI·Post-Think 추론·저장소 규약 회귀 검사 |
| `tests_service/` | `test_config_separation.py`, `test_service_config.py`, `test_service_architecture.py`, `test_document_overlay.py`, `test_document_studio_endpoints.py`, `test_h5_precision_crag.py`, `test_query_gatekeeper.py`, `test_prepare_semantic_catalog.py`, `test_rag_crag_promotion.py`, `test_service_core.py`, `test_chat_attribution.py`, `test_orchestrator_stream.py`, `test_fastapi_endpoints.py`, `test_resumable_runs.py`, `test_e2e_demo_smoke.py`, `test_hf_endpoint_client.py`, `test_live_hf_verifier.py` 구현 | 2계층 YAML·비밀 분리 및 배포 계약, `ServiceContainer`·중앙 예외 매핑·모듈 경계 아키텍처 불변식, Base+Overlay 증분 문서 저장소·`/api/v1/docs*` CRUD/파싱 API, `src/rag/crag/` H5 Precision-Span·2계층 질의 가드레일(`routing_v2`·`query_gatekeeper`)·시맨틱 DB CLI·`src/service/`(결정론적 사후 근거 귀속 `chat/attribution.py` 포함)·HF 8192 클램핑/2-Stage Post-Think 클라이언트·실시간 SSE·재개 가능 Runs API(`ChatRunManager`)·FastAPI 보안 가드·실엔드포인트 검증 CLI·빌드된 SPA 포함 풀스택 E2E 스모크 회귀 검사 |
| `web/` | Vite + React 19 + TypeScript + Tailwind v4 SPA 구현 | 공시 챗봇 UI, 일반 사용자용 정밀 분석(`postthink_b512g`)/빠른 답변(`p0lock`) 프리셋 토글, 익명 세션 쿠키·URL `?thread=<id>` 복원 기반 서버 DB Thread SSOT 및 재개 가능 백그라운드 SSE 스트리밍(`resumableStream.ts`·`threadClient.ts`, `localStorage` 대화·`runToken`·진단 비저장), 공시 문서 라이브러리·점검 모드 편집 스튜디오(`RagDocumentStudio.tsx`·`docClient.ts`, `?view=docs(&doc=<id>)` URL 공존), 공시 마크다운 파서(`markdownParser.ts`), 근거 원문 트리(`RagCitationTree`), 연속 하이라이트 밴드·형제 발췌 점프 칩 뷰어(`FindartSourcePanel`) 및 데스크톱 우측 원문 패널 드래그 리사이즈(`RagChatWorkspace`), 디버그 인스펙터(5종 추론 모드 전환 포함) 및 Langfuse 딥링크 |
| `deployment/` | `Dockerfile.api`, `compose.production.yaml`, `Caddyfile.findart.snippet`, `.env.example`, `deploy_my_cloud.sh`, `README.md` 구현 | `my-cloud` ARM64 단일 컨테이너 프로덕션 패키징, Caddy SSE 무버퍼링 역방향 프록시, 안전한 원격 배포 스크립트 및 HF 14B 실연동 체크리스트 |
| `AGENTS.md` / `CLAUDE.md` | 루트 규칙 진입점 구현 | 에이전트 자동 인지용 디렉터리 경계·승격·누수 방지 요약 규약 |
| `experimentals/` | 팀원별 개인 실험 코드 | `experimentals/<github-id>/<track>/` 아래 개인 실험 ([협업 규약](team-rules.md#개인-실험과-공통-반영) 준수) |

> [!NOTE]
> 초기 문서에 표기했던 루트 `notebooks/` 디렉터리는 아직 생성되지 않았으며, 현재 실행 노트북은 각 실험 트랙의 `notebooks/`에서 관리한다. 팀 공용 SFT 실행 노트북을 채택하면 루트 `notebooks/`로 승격한다.

## 목표 서비스 구성 요소의 책임

| 구성 요소 | 책임 |
| --- | --- |
| FastAPI | HTTP 요청을 받아 공통 질문 처리 흐름을 호출하고 답변과 출처를 반환한다. |
| LangGraph | H5 Precision-Span(`PrecisionSpanWorkflow`)의 도구 루프, 정밀 스팬 발췌 및 근거 부족(`abstain`) 분기를 정의한다. |
| 공용 RAG (`src/rag/`) | 공시 구조·시맨틱 색인(`StructureCatalog`·`SemanticStructureDB`), 하이브리드 검색(`HybridContextualRetriever`), 정밀 라인 스팬 조립(`span_assembler`·`tools_v2`)과 답변 프롬프트를 구성한다. |
| 모델 연결부 | 공통 입력 형식(`configs/sft-baseline/v1.json` 호환)으로 기본 모델 또는 SFT LoRA 어댑터를 호출한다. |
| Langfuse | 한 요청의 검색 결과, 실제 최종 입력, 모델 버전·어댑터, 응답과 오류를 같은 `trace_id`로 연결한다. |

## 공통 실행과 근거 원칙

- 그래프 정의에서 전체 흐름을 읽을 수 있게 하고, 각 단계의 처리와 외부 서비스 연결은 책임을 가진 `src/` 모듈에 둔다.
- API와 배치 평가는 `src/`의 검색·문맥 조립·답변 생성 로직을 공유한다. 개인 실험은 비교 대상 단계의 설정이나 동작만 바꾸고, 함께 사용하는 단계는 공통 구현을 호출한다.
- 근거 지문을 조립할 때 공시의 출처(복수 공시유형 포함 `문서 제목: ...` 헤더), 표의 열 제목, 보고 기간, 단위와 하단 각주를 보존하며, 모델 입력에 포함한 문서 제목 헤더를 평가 `contexts[i]["text"]`에도 동일하게 기록한다.
- 응답에 표시하는 인용은 실제 모델 입력의 출처와 대응해야 한다. 필요한 근거를 확보하지 못하면 근거 부족을 알려 주고, 모델 호출 오류는 서비스 오류로 기록한다.
- 평가는 저장한 입력과 응답으로 수행하고, 채점 결과는 해당 실행에 연결한다(`rag_breakdown` 3단 분리 지표와 `clean_subset` 보조 집계 포함). 구체적인 비교·판정 기준은 [데이터와 평가 규약](evaluation.md)에 둔다.

## SFT · RAG · 평가 연결 최소 규약

### 1. SFT 실행 및 어댑터 산출물

SFT 학습 결과를 RAG 비교(STEP 5)나 FastAPI 시연(STEP 6)에 연결할 때는 어댑터 가중치와 함께 아래 최소 메타데이터(`run_manifest.json`)를 남긴다.

```json
{
  "run_id": "u_10o0o_sft_v2_corrected56",
  "base_model": "unsloth/Qwen3-14B-unsloth-bnb-4bit",
  "revision": "46105e245750aad3be7fd1d81c21cb03a0e438ed",
  "adapter_path": "adapter/",
  "prompt_id": "P0",
  "generation": { "thinking": false, "do_sample": false, "temperature": 0, "max_new_tokens": 1024 },
  "train_ids": [123, 456],
  "dev_ids": [789],
  "leakage_checked": true
}
```

- 모델 연결부는 [SFT 기준선 설정](../configs/sft-baseline/v1.json)의 `system_prompt`·`user_template`·`generation`을 기본 계약으로 받아, `base_model`(`revision`) 단독 호출과 `adapter_path` 장착 호출을 동일 인터페이스로 전환할 수 있어야 한다.
- 팀 합의 Post-Think 어댑터(`v14_a1_postthink_dual`, [`configs/sft-postthink/v14.json`](../configs/sft-postthink/v14.json))를 호출할 때는 [`src/postthink.py`](../src/postthink.py)의 `generate_postthink_answer(..., mode="b512g" | "p0lock")`를 사용해 Stage-1 Base `<think>`(`disable_adapter()`)와 `</think>\n\n` 경계 정합을 보장하고, `build_postthink_run_manifest()`로 위 `run_manifest.json` 계약을 준수한다.
- 배치 평가 산출물은 [채점 CLI 안내](train-dev-grading.md#3-모델-답변-저장)의 `predictions.jsonl` 형식을 따른다.

### 2. 선호쌍 최소 형식

발제 체크리스트에 포함된 선호쌍(3쌍 이상)은 **학습(`train`) 문서 출처만 사용**하며(Test 문서 제외), 아래 최소 필드를 포함하는 `preference_pairs.jsonl`로 저장한다.

```json
{"pair_id": "p01", "question_id": 123, "document_id": "<sha256>", "split": "train", "target_error": "계산·방향 오류", "prompt": "...", "chosen": "...", "rejected": "..."}
```

### 3. 오류 태그 표준 매핑
채점기와 SFT 실험 간 용어 혼선을 막기 위해, 개인 데이터 태깅·리포트 작성 시 아래 매핑을 기준으로 삼는다.

| SFT 실험 4대 약점 묶음 | 공식 채점기 태그 ([`policy.json`](../configs/evaluation/v1/policy.json)) | 비고 |
| --- | --- | --- |
| 1위 요구 · 행 누락 | `요구 항목 누락`, `대상 행 누락` | 나열·세부 항목·특정 행 빠짐 |
| 2위 계산 · 방향 오류 | `계산·방향 오류` | 증감 방향 반전, 사칙·비율 계산 오차 |
| 3위 대상 · 계정 · 기간 | `대상·계정 혼동`, `사건·기간 혼동` | 연결/별도·회사·행·시점 착오 |
| 4위 단위 · 환산 오류 | `단위·환산 오류` | 원/백만원/억원/%/%p 혼동·누락 |
| 기타 · 근거 검증 | `지문 밖 주장`, `근거 한계 처리 오류`, `기타` | 환각, 근거 부족 미고지, 형식·완결성 등 |

### 4. 모델 제출 · 복원 · 서비스 응답 최소 규약

발제 필수 체크리스트(평가표 6·7·10번)에 따라 배포 모델 확정 및 FastAPI 시연 연결 시 아래 최소 계약을 준수한다.

- **비공개 Hugging Face Hub 제출 & 새 Colab 복원**:
  - 저장소 주소, **40자리 커밋 SHA**, 기본 모델 ID·리비전(`46105e245750aad3be7fd1d81c21cb03a0e438ed`), 어댑터 설정(`r`, `lora_alpha`), 새 코랩 복원 설정과 **실제 답변 1건 재현 결과**를 남긴다.
  - 튜터 배포 요청 시 **팀·요청 종류 / 저장소·브랜치 / 40자리 커밋 SHA 링크 / 모델 ID·버전(LoRA `r`·학습 방식) / 버전 선택 이유 1줄 / 새 코랩 재현 결과** 6요소를 함께 전달한다.
- **FastAPI 서비스 모듈 아키텍처 & Composition Root (`src/service/`)**:
  - **진입·조립 계층**: `container.py`(`ServiceContainer` Composition Root: 모든 App-scoped 인프라·도메인 서비스 조립, 비동기 초기화 및 안전 종료 일원화), `dependencies.py`(`Annotated`/`Depends` 주입, 익명 세션 쿠키, PIN·레이트리밋·예산·스트리밍 업로드 가드), 얇은 `app.py`(`create_app(container=...)` 팩토리, lifespan, 중앙 `add_exception_handler` 예외→HTTP 상태 매핑, 6개 도메인 `APIRouter` 등록 및 지연 `app` 노출).
  - **도메인 패키지 수직 구조**: `infra/`(단일 `SQLiteDatabase`·`RateLimitAndBudgetStore`·`RunAuditLogger`·`ServiceStorage`·`llm/` 4분할·`masking`·`tracing`), `chat/`(리프 `events.py`·`schemas`·`citation`·`memory`·`retrieval`·`attribution`·`run_manager`·`orchestrator`·`router`), `documents/`(Base+Overlay `exceptions`·`schemas`·`parser`·`store`·`retrievers`·`engine`·`DocumentService`·`router`), `threads/`(`ThreadRepository`·`ThreadService`·`schemas`·`router`), `feedback/`(`FeedbackRepository`·`FeedbackService`·`schemas`·`router`), `system/`(`schemas`·`health_router`·`static_router`).
- **FastAPI 서비스 응답 & 오류 구분 계약 (`src/service/app.py`)**:
  - **엔드포인트**:
    - `GET /api/health/ready`: 코퍼스·검색기 준비 완료 시 `200 ready`, 백그라운드 초기화 진행 중·초기화 실패/미준비 시 fail-closed `503 not_ready` (실서버 진입점 `src.service.app:app`은 `background_initialize=True`로 HTTP 포트를 즉시 열고 초기화 중에도 `503 not_ready`를 반환하며 프론트엔드가 준비 완료까지 자동 재조회)
    - `POST /api/v1/chat`: 단건 JSON 응답 (`ChatResponse`)
    - `POST /api/v1/chat/stream`: 실시간 SSE(`Cache-Control: no-cache`, `X-Accel-Buffering: no`), 이벤트 순서 `status -> sources -> [thinking_delta] -> delta -> [diagnostics] -> done` (실패 시 `error`)
    - `POST /api/v1/chat/runs`: 재개 가능 백그라운드 Run 시작 (`202 Accepted`, 서버 발급 `thread_id`·`turn_id` 및 `run_id`·`run_token`·`status`·`created_at` 반환; `retry_turn_id` 지정 시 해당 턴 제자리 UPSERT 재시도; 시작 즉시 `thread_turns.is_running=1` 기록 및 PIN·레이트리밋·일일 예산 가드 1회 검증)
    - `GET /api/v1/chat/runs/{run_id}/stream`: 익명 세션 쿠키 소유권(`owner_token_hash`) 또는 `X-Run-Token`(하위 호환) 상수 시간 검증 후(`403` 불일치, `404` 만료·미존재) `after` 쿼리 또는 `Last-Event-ID` 헤더 기준으로 단조 증가 1-based `id: <seq>` 프레임 재생 및 실시간 구독(`: ping` 하트비트 포함; 재연결 시 예산·레이트리밋·PIN 재차감 없음)
    - `POST /api/v1/chat/runs/{run_id}/cancel`: 익명 세션 쿠키 소유권 또는 `X-Run-Token` 검증 후 백그라운드 실행을 멱등 취소하고 `cancelled` 터미널 이벤트(누적 부분 답변·출처 포함, `slot_state`·`diagnostics_json` 미오염) 발행 및 `max_concurrency` 세마포어·Langfuse 트레이스(`status="cancelled"`) 즉시 정리
    - `GET /api/v1/docs`: 공개 공시 카탈로그 페이징 목록·검색(`company`, `doc_type`, `q`, `status`, `offset`, `limit`) 및 색인 메타(`index_meta`: `corpus_rev`, `published_docs`, `custom_docs`, `modified_base_docs`, `withdrawn_docs`, `write_enabled`) 반환
    - `GET /api/v1/docs/{document_id}`: Overlay가 반영된 온디맨드 공시 원문 마크다운·메타데이터(`status`, `version`, `updated_at`, `is_custom`, `is_modified`, `summary`)·섹션 목차 (`404` 미존재)
    - `POST /api/v1/docs`, `PUT /api/v1/docs/{document_id}`, `PATCH /api/v1/docs/{document_id}/status`, `DELETE /api/v1/docs/{document_id}`(신규 공시 삭제 또는 Base 공시 원본 복원), `POST /api/v1/docs/reset`, `POST /api/v1/docs/parse`(multipart/form-data `.md`/`.txt`/`.pdf` 파싱, `Content-Length` 사전 검사 및 청크 스트리밍으로 `max_upload_bytes` 초과 시 즉시 `413` 거절): 모두 `X-Debug-Pin` 및 `documents.write_enabled` 가드 적용, CPU 파싱·단건 임베딩은 `asyncio.to_thread`로 오프로딩
    - `GET /api/v1/companies`: 현재 활성(`published`) 문서 기준 발행사 및 공시 유형별 건수 목록
    - `POST /api/v1/feedback`: 👍/👎 피드백 SQLite 저장, 해당 `thread_turns.feedback_rating` 동기화 및 Langfuse 점수 내보내기
    - `GET /api/v1/threads`: 현재 익명 세션이 소유한 스레드 경량 요약 목록(`turn_count`, `has_running_turn`, 최대 24개, `diagnostics_json` 미조회; 무쿠키 요청은 DB 쓰기·쿠키 발급 없이 `[]` 반환)
    - `GET / DELETE /api/v1/threads/{thread_id}`: 익명 세션 소유권 검증(타 세션·무쿠키 `404` fail-closed) 기반 멀티턴 스레드 상세 조회(7일 슬라이딩 TTL; 비인증 경로이므로 진단·`<think>` 미노출) 및 삭제(`ON DELETE CASCADE` + 진행 중 Run 즉시 취소)
    - `GET /api/v1/threads/{thread_id}/diagnostics`: 익명 세션 소유권(`404` fail-closed)과 `X-Debug-Pin`(`403`·`debug_pin` 레이트리밋 `429`) 이중 검증 후 해당 스레드 `thread_turns.diagnostics_json`에 저장된 `trace_id`별 `ChatDiagnostics`(PII 마스킹 + `<think>` 포함)를 `Cache-Control: no-store`로 일괄 조회(일일 채팅 예산 미차감)
    - `POST /api/v1/debug/verify`: `DEBUG_PIN` 설정 시 디버그 모드 PIN 검증 (`200` / `403`)
  - **응답 페이로드**: **답변(`answer`), 근거 출처(`sources`: `document_id`, `company`, `doc_type`, `title`, `excerpt`, `line_span`, `score`, 선택 필드 `excerpt_index`·`excerpt_label`), 모델·어댑터 버전(`model_version`), 처리 시간(`latency_ms`), Langfuse `trace_id`, 상태(`status`: `sufficient | general | clarify | evidence_insufficient | model_call_failed | blocked`), 선택 필드 `query_notice`(`kind`, `text`, `original_text`, `resolved_label`)·`clarification_options`(`label`, `value`, `description`)** 를 포함한다.
  - **익명 HttpOnly 세션 쿠키 & 정규화 DB Thread SSOT (`src/service/threads/repository.py`, `src/service/chat/run_manager.py`, `web/src/components/FindartChatPortal.tsx`)**:
    - **세션 소유권 격리**: 백엔드는 첫 `POST /api/v1/chat*` 요청 시 익명 세션 쿠키(`findart_sid`, `HttpOnly; SameSite=Lax`, `Secure`는 환경별 YAML 제어)를 지연 발급하고 요청마다 슬라이딩 `Max-Age`를 갱신한다. DB에는 원문 토큰 대신 SHA-256 해시(`owner_token_hash`)만 저장하며, 무쿠키 `GET /api/v1/threads`는 DB 쓰기·쿠키 발급 없이 `[]`를 반환하고 타 세션·무쿠키의 스레드 조회·삭제·진단·이어쓰기는 `404` fail-closed로 격리한다.
    - **정규화 SQLite WAL 스키마**: `threads` + `thread_turns(FK ON DELETE CASCADE)` 2테이블 구조로 스레드당 턴 단위 생성·`retry_turn_id` 제자리 UPSERT·취소 부분 답변 보존·피드백 반영(`feedback_rating`)·질의 가드레일 메타(`query_notice_json`, `clarification_options_json`, 기존 DB는 `PRAGMA table_info(thread_turns)` 기반 무손실 `ALTER TABLE` 마이그레이션)를 처리하며, 일반 조회(`list_threads`·`get_thread`)에서는 `diagnostics_json` 컬럼을 SELECT 목록에서 제외한다. 슬라이딩 7일 TTL(`security.thread_ttl_hours=168`)과 세션당 최대 24개 상한(`security.max_threads_per_session=24`)을 자동 유지한다.
    - **재개 가능 백그라운드 스트리밍 & 고아 턴 정리**: `ChatRunManager`가 `orchestrator.stream_chat()`을 HTTP 연결과 분리된 독립 `asyncio.Task`로 실행하고 `on_terminal` 콜백으로 완료·오류·취소 턴을 안전하게 마감한다. 서버 재기동이나 인메모리 버퍼 만료로 실제 활성 Run이 사라진 `is_running=1` 턴은 `reconcile_orphaned_running_turns`가 조회 시점에 자동 정리한다.
    - **프론트엔드 DB SSOT & URL `?thread=<id>` · `?view=docs(&doc=<id>)` 복원**: 프론트엔드 모든 API 요청은 `credentials: 'same-origin'`을 사용하며, `localStorage`에 대화·`runToken`·`activeThreadId`·진단을 일절 저장하지 않는다(부팅 시 구 키 `findart:chat:threads:v1`, `findart:chat:active-thread:v1` 1회 정리). 스레드 목록은 `GET /api/v1/threads`로 로드하고 활성 스레드는 URL `?thread=<id>`(`history.replaceState`, `404` 시 `/` 폴백)로 복원하며, 새로고침 시 `running && runId` 턴은 쿠키 단독 `after=0`으로 자동 재개한다. 공시 문서 뷰는 `?view=docs` 및 `?view=docs&doc=<id>` URL 파라미터를 `?thread=<id>`와 공존시켜 새로고침 시에도 공시 목록·원문 열람 상태를 그대로 유지한다.
  - **Base+Overlay 증분 공시 문서 아키텍처 & 캐시 무효화 (`src/service/documents/`, `src/rag/crag/precision_graph.py`)**:
    - **Base 불변 + Overlay SQLite 영속 저장**: `data/prepared/` 원본 905건과 Base Dense 캐시(`vectors.npy`)는 전혀 수정하지 않고, 변경분(신규 공시·수정본·`withdrawn` 상태)과 단건 청크 임베딩(`embedding_blob`)만 SQLite WAL(`runtime/overlay_docs.sqlite3`, 테이블 `overlay_docs`·`overlay_chunks`·`overlay_meta/corpus_rev`)에 저장한다. 서버 재기동 시 `embedding_dim`이 일치하면 재임베딩 없이 즉시 복원한다.
    - **단건 증분 재임베딩 & 원자적 스냅샷 교체**: 문서 1건 추가·수정 시 해당 문서만 `FilingStructure` 파싱·청킹·상주 `DenseEncoder` 임베딩·`deterministic_fallback_tag` 요약을 수행하고, `RLock` 하에 불변 `OverlaySearchSnapshot`을 원자적으로 교체한다. `adaptive_crag`·`hybrid_no_luna`·`bm25_top3` 3개 프로파일 모두에서 `withdrawn` 및 덮어쓰인 Base 문서를 마스킹한다.
    - **`corpus_rev` 기반 캐시 무효화 & `slot_state` 오염 차단**: 문서 변경마다 `corpus_rev`를 단조 증가시키며, `PrecisionToolClient.call_step`·`PrecisionSpanWorkflow`의 `req_sig` 캐시 키에 `corpus_rev`를 포함해 `runtime/h5_tool_cache/` stale 히트를 즉시 무효화한다. 오케스트레이터는 매 검색 턴 시작 시 단일 `OverlaySearchSnapshot`을 고정하고, `corpus_rev`가 변경된 이전 스레드의 `last_contexts`·비활성 발행사 슬롯이 새 턴을 오염시키지 않도록 정리한다.
    - **일반 모드 턴 진단 영속화 및 점검 모드 온디맨드 Hydration (`src/service/threads/repository.py`, `src/service/chat/orchestrator.py`, `web/src/components/FindartChatPortal.tsx`, `DiagnosticsDrawer.tsx`)**:
      - 백엔드는 일반 모드(`include_diagnostics=false`)에서도 완료·오류 턴(`sufficient`, `clarify`, `evidence_insufficient`, `model_call_failed`)의 `ChatDiagnostics`와 `<think>` 원문을 생성해 식별자(`trace_id`, `langfuse_trace_url`, `document_id`)를 보존한 PII 마스킹 후 SQLite `thread_turns.diagnostics_json`에 저장한다(취소 턴 미저장, 일반 응답과 비인증 `GET /api/v1/threads/{thread_id}`에는 절대 미노출).
      - 프론트엔드는 `점검 모드` ON 전환·스레드 전환·턴 완료 시 활성 스레드에 진단이 비어 있는 완료 턴이 있으면 `GET /api/v1/threads/{thread_id}/diagnostics`를 스레드당 1회 일괄 호출해 `diagnostics`·`thinking`·`langfuseTraceUrl`을 메모리에만 병합한다. `404`/취소/도입 이전 기록처럼 서버에 진단이 없는 턴은 무한 재조회하지 않고 `DiagnosticsDrawer`에서 빈 `—` 표 대신 안내 카드와 확보된 기본 요약 메타(`model_version`, `total`, `Trace ID`, `Langfuse에서 열기`)를 표시한다.
    - 버퍼 수명·하트비트와 스레드·세션 보안 정책은 [`configs/service/base.yaml`](../configs/service/base.yaml) 및 `production.yaml`의 `service`(`run_ttl_sec=600`, `max_buffered_runs=200`, `stream_heartbeat_sec=15.0`)·`security`(`thread_ttl_hours=168`, `max_threads_per_session=24`, `session_cookie_name="findart_sid"`, `session_cookie_secure`: `base`/`local`/`test`=`false`, `production`=`true`) 섹션으로 제어한다.
  - **비연속 다중 발췌 분리 및 원문 트리 UX**:
    - 백엔드(`src/service/chat/citation.py`)는 단일 공시 문서 내에서 `gap > 5`행 이상 떨어진 비연속 `full_source_lines` 구간을 개별 `SourceCitation`(`S1`, `S2`..., 선택 필드 `excerpt_index`, `excerpt_label`)으로 분리해 반환하며(단일 연속 구간은 기존 단일 인용 계약 유지), 1~2줄 단독 조상 소제목·단위·기준줄·표 구분선 조각의 독립 `SourceCitation` 분리를 차단한다(배치 평가 `full_source_lines` 불변).
    - 프론트엔드 인용 트리(`web/src/components/rag/RagCitationTree.tsx`, `web/src/components/FindartChatPortal.tsx`)는 동일 공시의 복수 발췌를 접이식 계층 번호 트리(`1-1`, `1-2`)로 묶고 단일 발췌 문서는 1클릭 행으로 유지하며, 중복 메타 배지를 제거하고 본문 인용 번호(`[1]`/`[S2]`) 클릭 시 해당 부모 그룹을 자동 전개한다.
    - 점검 모드 지연 시간은 전체 대비 검색·생성 비중을 표시한다. Luna(전단 Gatekeeper `routing_ms` 포함)는 검색(`retrieval_ms`) 하위 구간으로 측정하며, 생성 안에서는 첫 답변 토큰까지(TTFT)와 그 이후(Decode)를 구분한다. 검색과 생성에 포함되지 않은 시간은 기타 처리로 표시한다.
    - 근거 부족 턴에서는 검색 후보를 사용자용 근거 카드로 표시하지 않는다. 원문·발췌 표의 머리글은 유지하고 데이터 행이 비어 있으면 표시할 행이 없다고 안내한다.
    - 원문 뷰어(`web/src/components/FindartSourcePanel.tsx`)는 기본 `공시 원문` 탭(`근거 발췌` 탭 토글 유지)으로 열려 활성 발췌 상단으로 즉시 스크롤하며, 동일 문서의 형제 발췌를 보조 하이라이트와 상단 점프 칩으로 표시해 캐시된 원문 내에서 즉시 이동하고 모바일 뷰포트에서도 가로 오버플로 없이 동작한다.
    - **공시 마크다운 정규화·표 스크롤·연속 하이라이트·패널 리사이즈 (`web/src/components/rag/`)**:
      - `markdownParser.ts`는 공시 코퍼스 패턴에 맞춰 `H1`~`H6` 제목, 문장부호 백슬래시 이스케이프 해제(단 `\80,000,000,000` 같은 원화 `\숫자` 표기는 보존), 꺾쇠 URL 링크 파싱(`javascript:` 차단 유지), 이중 불릿·`<br>` 줄바꿈·일반 꺾쇠(`<IR>`, `<주요 원재료...>`) 보존 및 헤더 없는 파이프 표 조각의 표 폴백 렌더링을 지원한다.
      - `RagMarkdown`은 넓은 공시 표에 좌우 스크롤 안내와 수치 열 고정폭 정렬을 적용하고, 인용 구간에 속한 연속 블록·표를 하나의 끊김 없는 하이라이트 밴드로 통합 표시한다.
      - 데스크톱에서는 `RagChatWorkspace.tsx`가 채팅 영역 최소 여백을 유지하는 범위에서 우측 원문 패널 드래그 리사이즈를 제공하며, `FindartChatPortal.tsx`는 상단 주 헤더에 `점검 모드` 토글만 두고 디버그 프로필·`thinkingMode` 선택 메뉴는 보조 바로 분리해 헤더 레이아웃 찌그러짐을 방지한다.
  - **오류 구분 및 보안 가드**:
    - **2계층 질의 가드레일(Layer 1 Fast-Path + 조건부 전단 Luna Gatekeeper) (`src/rag/crag/routing_v2.py`, `src/rag/crag/query_gatekeeper.py`, `src/service/chat/memory.py`, `src/service/chat/retrieval.py`, `src/service/chat/orchestrator.py`)**:
      - **Layer 1 규칙 Fast-Path (`routing_v2.py`)**: 공백·ASCII 대소문자 변형 정식 회사명·검증 약칭·종목코드 매칭과 일상 대화 단락(`classify_general_utterance`)을 추가 지연 0ms로 처리한다. `adaptive_crag` 서비스 모드(`defer_unresolved=True`)에서는 `pending_question` 존재 시 정식 회사명·종목코드·검증 약칭의 단독 입력(UI 후보 칩 클릭 포함)만 0ms로 즉시 재개하고, 자연어 확인·선택·정정·부정·제외 표현 포함 질의, 직전 문맥 존재 시 조사·접속사·짧은 후속 어미만 동반된 짧은 회사 전환 발화(`'SK하이닉스는?'`, `'그럼 SK하이닉스도?'`, `'000660은?'` 등) 및 미확정 질의는 Layer 2로 위임한다(구체 지표 명시 질의는 0ms Fast-Path, 첫 턴 회사 단독 입력은 `clarify_metric`, `batch_eval`·`hybrid_no_luna`·`bm25_top3`·`defer_unresolved=False` 폴백은 외부 Luna 호출 0회 불변).
      - **Layer 2 조건부 전단 Gatekeeper (`query_gatekeeper.py`)**: OpenAI Responses API(`strict=True` Structured Output, `gpt-6-luna`, `rag.gatekeeper_enabled=true`·`rag.gatekeeper_effort="none"`)에 보류 문맥 4종(`pending_confirmation`, `pending_candidates`, `pending_question`, `last_clarify_message`)과 최근 턴 요약(`recent_turn_summaries`: `standalone_query`·`answer_preview`)을 입력해 7종 판정(`resolve`, `inherit_active`, `resume_pending`, `search_all`, `clarify`, `unsupported_company`, `out_of_scope`)을 수행한다. `inherit_active`는 동일 회사 지표 생략 후속의 주제·기준 연도 복원, 타사 전환 후속의 새 회사+직전 주제 결합, 새 지표 명시 후속의 회사명 단독 상속을 구분해 문맥 독립 `normalized_query`를 생성한다. 결정론적 안전장치(활성 카탈로그 화이트리스트 검증, `resolve`·`resume_pending` `high` 확신도 제한, 원문 숫자·기간·확장 길이 보존 및 타사 전환 시 직전 회사명 잔존·장문/개행 환각 차단 폴백, 연쇄 `clarify` 시 기존 `pending_question` 보존, 미보유 기업명 제거 정제)와 `query_gatekeeper_v2` 원자 디스크 캐시를 적용하며, 장애·키 부재 시 기존 규칙 라우터(`defer_unresolved=False`)로 무손실 폴백한다.
      - **멀티턴 재개·문맥 메모리·순수 답변·관측 계약**: 스레드 `turn_summaries`는 검색 턴의 `standalone_query`(최대 120자)를 기록하고, `status="sufficient"`·무오류 완료 턴에 한해 PII 마스킹·공백 정리된 `answer_preview`(최대 160자)를 SQLite에 영속화해 3턴 이상 연쇄 문맥을 유지한다(레거시 스레드 하위 호환; `general`·`clarify`·`evidence_insufficient`·오류·취소 턴 비오염). 전단 Gatekeeper 및 후단 H5 `ambiguous_clarify` 되묻기·미보유 기업 턴은 `slot_state`에 `pending_question`·`pending_candidates`·`last_clarify_message`(최대 300자, H5 회사 미확정 시 `pending_question` 보강)를 영속화(`sanitize_slot_state_for_snapshot`으로 삭제·변경 기업 stale 슬롯 정화, 정상 검색 완료 시 정리, `general` 턴 보존)하고 `clarification_options`를 반환해 원클릭·자연어 확인/정정 재개를 모두 지원한다. 자동 교정·문맥 상속 재작성(`QueryNotice(kind="inherited")`)·`resume_pending`(`QueryNotice(kind="info")`) 시 14B `P0` 프롬프트와 순수 `answer` 본문은 유지한 채 구조화된 `query_notice`와 `normalized_query`를 분리 전달하며, 전단 라우팅 시간은 `diagnostics.latency_breakdown.routing_ms`(`retrieval_ms` 하위 구간) 및 Langfuse `luna_stage_a` 스팬으로 추적한다.
    - **서비스 모드 전용 일상 대화 단락 및 사후 근거 귀속 (`src/rag/crag/routing_v2.py`, `src/rag/crag/precision_graph.py`, `src/service/chat/attribution.py`, `src/service/chat/orchestrator.py`)**:
      - `routing_v2.classify_general_utterance`(`mode="service"` 전용 1차 규칙, `adaptive_crag`·`hybrid_no_luna`·`bm25_top3` 3프로파일 공통)와 H5 Luna 2차 `out_of_scope` 분류(`service_mode=True` 전용 `prec-v2-svc` 캐시·스키마 분리, `batch_eval` 불변)로 비공시 일상 대화를 `status="general"`·`sources=[]`·14B 미호출로 단락 반환하며 기존 `slot_state`를 오염시키지 않는다.
      - 14B 생성 완료 직후 `P0` 프롬프트를 변경하지 않은 채 `src/service/chat/attribution.py`가 근거 부재 응답을 감지하면 짧은 단답에 안내를 보강(추가 `delta` 송출)해 `status="evidence_insufficient"`·`sources=[]`로 확정하고, 근거 충족 시 고유 수치·기간·발행사·어휘·구절 중복도 및 내부 `<think>` 보조 신호로 실제 참고 문서·발췌만 결정론적으로 선별(`S1..Sn`·`rank` 재정렬 및 `diagnostics.candidates[].selected` 동기화)한다.
    - H5 `PrecisionSpanWorkflow(mode="service", abstain_on_insufficient=True)`가 근거 부족으로 `abstain`을 반환하면 오케스트레이터(`src/service/chat/orchestrator.py`)가 이를 서비스 상태 `evidence_insufficient`로 매핑해 14B 호출 없이 단락 반환한다. 질의 모호(`clarify`/`clarify_metric`/`confirm` → `clarify`)도 14B 호출 전 단락 반환하며, 모델 엔드포인트 호출 실패(`model_call_failed`)와 명확히 분리한다.
    - `DEBUG_PIN` 설정 시 기본 RAG 프로필·`include_diagnostics=false`·`include_thinking=false` 조건에서는 일반 사용자용 공개 안전 프리셋 `{"postthink_b512g", "p0lock"}` 전환과 공개 공시 탐색(`GET /api/v1/docs`, `GET /api/v1/docs/{document_id}`)을 `X-Debug-Pin` 없이 허용한다. 반면 비공개 `thinking_mode`(`adaptive_postthink`, `b512g`, `endpoint_default`), 비기본 RAG 프로필, `include_diagnostics`·`include_thinking`, `GET /api/v1/threads/{thread_id}/diagnostics` 조회 및 공시 문서 쓰기·파싱 API(`POST/PUT/PATCH/DELETE /api/v1/docs*`)는 `X-Debug-Pin` 불일치 시 `403`으로 차단한다(프론트엔드 403 수신 시 `debugPin` 초기화 및 `DebugPinDialog` 재오픈).
    - **설정(YAML) · 비밀(`.env`) 완전 분리 및 기동 시 Fail-Fast 계약 (`src/service/config.py`)**:
      - 비민감 구조 설정은 2계층 YAML 프로파일([`configs/service/base.yaml`](../configs/service/base.yaml) + `local.yaml` / `production.yaml` / `test.yaml`)에서 `extra="forbid"`·`frozen=True`로 버전 관리하며, 평면 환경변수로 덮어쓰지 않는다. H5 시맨틱 DB 경로는 `paths.semantic_db_path`(기본 `runtime/catalog_v2.sqlite3`, production `/opt/findart-qa/runtime/catalog_v2.sqlite3`, test `runtime/test_catalog_v2.sqlite3`), 밀집 임베딩 가중치 정밀도는 `rag.dense_dtype`(기본 `auto`, production `bfloat16`), H5 도구 추론 강도는 `rag.h5_effort`(기본 `low`, test `none`), 전단 질의 가드레일은 `rag.gatekeeper_enabled`(기본 `true`)·`rag.gatekeeper_effort`(기본 `none`), 공시 문서 Overlay 정책은 `documents`(`overlay_db_path`: 기본 `runtime/overlay_docs.sqlite3`·production `/opt/findart-qa/runtime/overlay_docs.sqlite3`·test `runtime/test_overlay_docs.sqlite3`, `write_enabled=true`, `max_custom_docs=30`, `max_upload_bytes=5242880`, `max_pdf_pages=100`) 섹션으로 제어하며, 런타임 로더(`SemanticStructureDB.load_for_runtime`)는 유효한 SQLite를 외부 API 호출 없이 즉시 로드하고 파일 미존재 시에만 `runtime/`에 결정론적 폴백(`use_llm=False`)으로 자동 생성한다.
      - `.env`([`.env.example`](../.env.example), [`deployment/.env.example`](../deployment/.env.example))는 `FINDART_ENV`와 5개 표준 `SecretStr` 비밀(`HF_CALL_TOKEN`, `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `DEBUG_PIN`) 총 6키만 허용하며, 레거시 별칭·`model="auto"`·더미 토큰 폴백을 전면 금지한다.
      - `ServiceSettings.load()`는 활성 프로파일에 필요한 비밀 누락, YAML 오타, 공백/`auto` 모델명, `require_debug_pin=true` 시 4자 미만 PIN 등을 기동 시점에 `ConfigValidationError`로 즉시 차단(Fail-Fast)하며, 오류·로그·`repr()`에 비밀 평문을 노출하지 않는다.
    - IP 슬라이딩 레이트리밋(`chat` 기본 20/분, `debug_pin` 5/분, `feedback` 30/분) 및 일일 채팅 예산 초과 시 `429`를 반환하며, `service.docs_enabled=false`(`base.yaml`·`production.yaml` 기본값)에서는 `/docs`·`/openapi.json`을 비활성화한다.
    - 정적 SPA 서빙은 `service.serve_static`으로 제어한다: `local.yaml`에서는 `false`(FastAPI는 API·`/docs` 전용, `make dev`로 Vite HMR `:5173`과 동시 실행해 구버전 `web/dist` 오인 방지), `production.yaml`·`test.yaml`에서는 `true`(단일 컨테이너 FastAPI가 `web/dist` 정적 자산과 SPA 폴백을 통합 서빙).
    - 확정 HF vLLM 엔드포인트(`https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1`, `max_model_len=8192`) 연동 시 [`configs/service/base.yaml`](../configs/service/base.yaml)의 기본 추론 모드는 `postthink_b512g`(명시 모델 `v14_a1_postthink_dual`, Stage-1 `qwen3-14b-base` + Stage-2 LoRA `continue_final_message=true`)이며 Base 모델 미노출 시 단일 모델 `b512g_fallback`으로 자동 폴백한다. 선제 문맥 상한(`llm.max_context_chars=7200`), HTTP 400 `max_tokens` 자동 클램핑, Cold-Start 재시도(`warming_up` 상태)를 내장하며 [`scripts/verify_live_hf_endpoint.py`](../scripts/verify_live_hf_endpoint.py)와 [`deployment/deploy_my_cloud.sh`](../deployment/deploy_my_cloud.sh)로 검증·배포한다.
    - 동일 `trace_id`로 Langfuse에서 라우팅·검색·CRAG·14B 생성(`effective_thinking_mode`·`max_tokens_clamped`·`cold_start_retries` 메타데이터 포함)·오류·피드백을 연결 추적하고, 기동 검증 통과 후 런타임 Langfuse 네트워크 장애 시에는 fail-open으로 서비스 응답을 유지한다.
