# PRD: FinDart QA 챗봇 HF 배포 엔드포인트 실연동 · 2-Stage Post-Think · 보안/배포 완성 (Wave 2)

## 1. Introduction / Overview

PR #26(`ralph/findart-chatbot-demo`, `US-001`~`US-007`, Evaluator `PASS`)에서 `src/rag_crag/` 공용 승격, `src/service/` FastAPI·SSE·SQLite·Langfuse 백엔드, `web/` Vite SPA(`oraeweb-kit` 기반), `deployment/` ARM64 단일 컨테이너 패키징까지 1차 구현이 완료되었습니다.

이제 팀 공용 Hugging Face Inference Endpoint(`https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud`)가 확정되었으며, 실제 120문항 추론 로그([preds_h3_high_recall.jsonl](../data/experiments/u_10o0o/rag_adaptive_crag/sft_eval_dev120_p0lock/preds_h3_high_recall.jsonl))와 코드 점검을 통해 **실서비스 시연 전 반드시 해결해야 할 5가지 갭**이 확인되었습니다:

1. **vLLM `max_model_len=8192` HTTP 400 다발 (`37/120`, 30.8%):** `H3` 문맥이 7,200+ 입력 토큰에 도달하면 `max_tokens=1024` 요청이 `HTTP 400 ("'max_tokens' or 'max_completion_tokens' is too large: 1024. This model's maximum context length is 8192 tokens and your request has 7243 input tokens")`로 실패합니다. 현재 `src/service/llm_client.py`는 HTTP 400을 스트리밍 폴백으로 오분류해 동일 `max_tokens`로 재시도하다 실패합니다.
2. **팀 합의 최고 성능 추론 모드(`postthink_b512g`, `v14.json` 59.0% vs `p0lock` 52.5%) 지원:** 현재 서비스는 단일 호출만 지원하므로, Multi-LoRA 2-Stage Post-Think(`Stage-1 Base <think>` → `Stage-2 LoRA continue_final_message=True` 실시간 스트리밍)를 기본 모드로 지원하되, 엔드포인트에 `base_model`이 노출되지 않은 단일 모델 구성일 때는 자동으로 Single-Stage Thinking(`enable_thinking=True` + `ThinkStreamSplitter`)으로 무손실 폴백해야 합니다.
3. **HF Inference Endpoint 운영 특성 대응:** Bearer 인증 토큰(`HF_CALL_TOKEN` / `TUTOR_LLM_API_KEY`), 모델 ID 자동 탐색(`/v1/models`), Cold-Start/큐 지연(`HTTP 502/503/504` 지수 백오프 재시도 + SSE `warming_up` 상태 알림 + 타임아웃 `180s` 상향), 그리고 `config.py`의 `LUNA_MODEL` 기본값 불일치(`gpt-5.4-nano` → `gpt-6-luna`) 수정이 필요합니다.
4. **Evaluator Security Audit Minor 2건 보강:** 공개 `findart.29232923.xyz` 배포 전 `/api/v1/debug/verify`(및 잘못된 `X-Debug-Pin` 요청) 브루트포스 제한과 `/api/v1/feedback` IP 레이트리밋을 추가합니다.
5. **실엔드포인트 1커맨드 검증 및 `my-cloud` 배포 자동화:** 확정 HF 엔드포인트 실연동 검증 CLI(`scripts/verify_live_hf_endpoint.py`)와 `my-cloud` ARM64 원커맨드 배포 스크립트(`deployment/deploy_my_cloud.sh`)를 추가해 배포·시연 전환 리스크를 제거합니다.

---

## 2. Goals

1. **vLLM `8192` 컨텍스트 초과 오류 0%:** 선제적 문맥 문자 예산 제어(`7,200`자 기본) + 정확한 HF vLLM HTTP 400 파싱·`max_tokens` 자동 클램핑/문맥 축약 재시도로 장문 공시 질의에서도 안정적으로 답변을 생성한다.
2. **팀 합의 `postthink_b512g` 기본 지원 + 자동 폴백:** Multi-LoRA 엔드포인트에서는 정식 2-Stage Post-Think(`Stage-1 Base <think>` → `Stage-2 LoRA continue_final_message=True` 스트리밍)를 수행하고, 단일 모델 엔드포인트에서는 Single-Stage Thinking(`enable_thinking=True`)으로 자동 폴백하며 점검 모드에서 모드 전환(`postthink_b512g` / `adaptive_postthink` / `b512g` / `p0lock`)을 제공한다.
3. **HF Cold-Start 및 장시간 대기 회복력 확보:** `HTTP 502/503/504` 지수 백오프 재시도(최대 3회)와 SSE `warming_up` / `thinking` 진행 상태 표시, `180s` 타임아웃을 적용한다.
4. **공개 데모 보안 Minor 2건 완전 해소 및 설정 정합화:** PIN 브루트포스 제한, 피드백 IP 레이트리밋, `LUNA_MODEL=gpt-6-luna` 기본값, `HF_CALL_TOKEN` 자동 폴백을 반영한다.
5. **PR #26(`ralph/findart-chatbot-demo`) 단일 PR 완성:** 기존 PR #26 브랜치 위에 이어서 커밋해 공용 테스트·서비스 테스트·프론트엔드 빌드·실연동 검증 CLI 단위 테스트까지 전수 통과시킨다.

---

## 3. User Stories

### US-008: HF vLLM 8192 컨텍스트 가드, HTTP 400 자동 클램핑, Cold-Start 재시도 및 2-Stage Post-Think 스트리밍
**Tier:** hard
**Description:** As a FinDart service operator, I want `OpenAICompatTutorLLM` and `ServiceSettings` to support the confirmed Hugging Face vLLM endpoint (`max_model_len=8192`), 2-Stage Post-Think (`postthink_b512g` default with automatic single-model thinking fallback), exact HTTP 400 `max_tokens` clamping, and cold-start retries so that live chatbot queries achieve maximum accuracy without 30% HTTP 400 failures.

**Acceptance Criteria:**
- [ ] `src/service/config.py`를 보강한다:
  - `tutor_llm_api_key` 환경변수 폴백 체인을 `TUTOR_LLM_API_KEY` → `HF_CALL_TOKEN` → `SFT_ENDPOINT_TOKEN` → `HF_TOKEN`으로 확장한다.
  - 신규 설정 필드를 추가한다: `tutor_llm_base_model="qwen3-14b-base"`, `tutor_llm_thinking_mode="postthink_b512g"` (`postthink_b512g` | `adaptive_postthink` | `b512g` | `p0lock` | `endpoint_default`), `tutor_llm_think_budget=512`, `tutor_llm_answer_budget=768`, `tutor_llm_max_model_len=8192`, `tutor_llm_max_context_chars=7200`, `tutor_llm_cold_start_retries=3`, `tutor_llm_timeout_sec=180.0`.
  - `luna_model` 기본값을 `"gpt-5.4-nano"`에서 `"gpt-6-luna"`로 수정한다.
  - `tutor_llm_model="auto"`(또는 미지정)를 허용해 `/v1/models` 자동 모델 해석을 지원한다.
- [ ] `src/service/llm_client.py`에 아래 기능을 구현한다:
  - **vLLM HTTP 400 컨텍스트 파서 & 자동 클램핑:** `"maximum context length is (\d+) tokens"` 및 `"(?:your request has|passed|resulted in)\s+(\d+)\s+(?:input\s+)?tokens"`를 파싱해 컨텍스트 초과 HTTP 400은 스트리밍 폴백(`_STREAM_FALLBACK_STATUS_CODES`)으로 오분류하지 않는다. `avail = max_ctx - in_toks - 32`가 `>= 128`이면 `max_tokens = min(req, avail)`로 클램핑해 재시도하고, `< 128`이면 마지막 user 메시지의 초과 문맥을 안전 축약 후 1회 재시도한다.
  - **HF Cold-Start 재시도:** `HTTP 502/503/504` 또는 일시 연결/타임아웃 오류 시 지수 백오프(테스트 시 짧은 대기 오버라이드 가능)로 최대 `cold_start_retries`회 재시도하며 스트림에 `status` 메타(`warming_up`)를 전달한다.
  - **`/v1/models` 탐색 & 캐싱(`discover_models()`):** `model == "auto"` 시 서빙 모델 ID를 자동 선택하고, `base_model` 노출 여부를 판별한다(엔드포인트 `/v1/models` 실패 시 fail-open으로 설정값 사용).
  - **2-Stage Post-Think (`postthink_b512g` / `adaptive_postthink`) 스트리밍:**
    - `base_model`이 존재할 때: Stage-1(`model=base_model`, `max_tokens=think_budget`, `stop=["</think>"]`, `extra_body={"chat_template_kwargs": {"enable_thinking": True}}`)에서 `thinking_delta` 스트리밍 → `<think>\n{think_body}\n</think>\n\n` 조립 → Stage-2(`model=lora_model`, `messages + [{"role": "assistant", "content": prefix}]`, `extra_body={"continue_final_message": True, "add_generation_prompt": False}`, `max_tokens=answer_budget`, `stream=True`)에서 최종 답변 `delta` 실시간 스트리밍 및 Stage-1+2 `usage` 합산.
    - `base_model`이 없는 단일 모델 서버일 때: `postthink_b512g`/`adaptive_postthink` 요청을 Single-Stage Thinking(`enable_thinking=True` + `ThinkStreamSplitter`)으로 자동 폴백하고 `effective_thinking_mode="b512g_fallback"`, `thinking_fallback_reason="base_model_unavailable"`을 기록한다.
  - `DeterministicMockTutorLLM`도 `thinking_mode` 및 확장 메타(`effective_thinking_mode`, `max_tokens_clamped`, `effective_max_tokens`, `cold_start_retries`)를 동일하게 반환한다.
- [ ] `tests_service/test_hf_endpoint_client.py`에서 ① 실제 HF vLLM 400 에러 문구(`8192` / `7243 input tokens`) 클램핑 재시도, ② `in_toks=8150` 문맥 축약 재시도, ③ `503` Cold-Start 재시도 및 상태 청크, ④ 로컬 Mock Multi-LoRA HTTP 서버 대상 2-Stage Post-Think 스트리밍(`continue_final_message=True`, `usage` 합산)과 단일 모델 서버 자동 폴백, ⑤ `HF_CALL_TOKEN` 폴백 및 `LUNA_MODEL=gpt-6-luna`를 검증한다(`NO_PROXY=127.0.0.1,localhost`).
- [ ] `src/service/` 및 `tests_service/` 모든 주석·docstring이 한국어이며 `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service -v`가 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-009: 오케스트레이터 8192 문맥 예산 정합화, 추론 모드 전환 API, 보안 Minor 2건 보강 및 Langfuse/진단 확장
**Tier:** standard
**Description:** As a FinDart backend operator, I want the orchestrator and FastAPI routes to enforce proactive 8192 context budgets, expose `thinking_mode` selection (PIN-guarded), log thinking/clamping telemetry to Langfuse, and close the two minor rate-limit security gaps identified in the previous audit.

**Acceptance Criteria:**
- [ ] `src/service/schemas.py`를 확장한다:
  - `ThinkingMode` 리터럴(`postthink_b512g`, `adaptive_postthink`, `b512g`, `p0lock`, `endpoint_default`) 및 `ChatRequest.thinking_mode: ThinkingMode | None = None` 추가.
  - `ChatDiagnostics`에 `thinking_mode_requested`, `effective_thinking_mode`, `thinking_fallback_reason`, `max_tokens_clamped`, `effective_max_tokens`, `cold_start_retries` 필드 추가.
  - `HealthReadyResponse`에 `default_thinking_mode`, `tutor_endpoint_host`(스킴+호스트만, 토큰/경로/쿼리 미포함) 필드 추가.
- [ ] `src/service/orchestrator.py`를 보강한다:
  - `adaptive_crag` / `hybrid_no_luna` / `bm25_top3` 문맥 조립 시 `settings.tutor_llm_max_context_chars`(기본 `7200`)를 상한으로 적용해 vLLM 8192 초과 빈도를 선제적으로 억제한다.
  - `adaptive_crag`의 `generation_mode`(`p0lock`/`b512g`) 힌트와 요청 `thinking_mode`를 `TutorLLMClient`에 전달하고, `warming_up` / `thinking` SSE `status` 이벤트를 발행한다.
  - Langfuse `answer_14b` generation 메타데이터에 `effective_thinking_mode`, `thinking_fallback_reason`, `max_tokens_clamped`, `effective_max_tokens`, `cold_start_retries`, `think_tokens`, `answer_tokens`를 기록한다.
- [ ] `src/service/storage.py`와 `src/service/app.py`에서 이전 Evaluator Security Audit Minor 2건을 보강한다:
  - `storage.py`: 액션 스코프(`chat`, `debug_pin`, `feedback`)별 IP 슬라이딩 윈도우 레이트리밋을 지원한다.
  - `app.py`: ① `/api/v1/debug/verify` 및 잘못된 `X-Debug-Pin` 요청에 대해 IP당 분당 시도 제한(기본 5회, 초과 시 `429`)을 적용해 PIN 브루트포스를 차단한다. ② `/api/v1/feedback`에 IP당 분당 제한(기본 30회, 초과 시 `429`)을 적용한다. ③ `DEBUG_PIN` 설정 시 비기본 `thinking_mode` 오버라이드도 `X-Debug-Pin` 검증 대상으로 보호한다.
- [ ] `tests_service/test_service_core.py`, `tests_service/test_orchestrator_stream.py`, `tests_service/test_fastapi_endpoints.py`에 8192 선제 문맥 상한, `thinking_mode` 전달·PIN 보호, Langfuse 메타 기록, PIN 브루트포스 `429`, 피드백 IP 레이트리밋 `429` 회귀 테스트를 추가하고 전수 통과한다.
- [ ] `python3 -m unittest discover -s tests -v`와 `.venv-rag/bin/python -m unittest discover -s tests_service -v`가 통과한다.
- [ ] Typecheck passes (`.venv-rag/bin/python -m compileall -q src scripts tests tests_service`).

---

### US-010: 프론트엔드 점검 모드 추론 모드 셀렉터, 8192 클램핑·2-Stage 진단 배지 및 Cold-Start UX 보강
**Tier:** standard
**Description:** As a presenter using Debug Mode, I want to switch between `postthink_b512g`, `adaptive_postthink`, `b512g`, and `p0lock` live during demos, see real-time warming-up/thinking stages, and inspect effective thinking mode, fallback reasons, and `max_tokens_clamped` flags in the diagnostics drawer.

**Acceptance Criteria:**
- [ ] `web/src/lib/rag-api.ts`에 `ThinkingMode` 타입, `ChatStreamRequest.thinking_mode` 요청 필드, `DiagnosticsPayload` 신규 필드(`thinking_mode_requested`, `effective_thinking_mode`, `thinking_fallback_reason`, `max_tokens_clamped`, `effective_max_tokens`, `cold_start_retries`) 및 `HealthReadyResponse.default_thinking_mode` Zod 스키마를 반영한다.
- [ ] `web/src/components/FindartChatPortal.tsx`에서:
  - 점검 모드 활성화 시 상단 툴바에 **추론 모드 셀렉터**(`2-Stage Post-Think`, `Adaptive Post-Think`, `Single Think`, `직답 p0lock`)를 추가하고 일반 모드에서는 완전히 숨긴다.
  - `status` 이벤트의 `warming_up`(서버 기동 대기) 및 `thinking`(근거 검산 중) 진행 문구를 자연스럽게 표시한다.
- [ ] `web/src/components/DiagnosticsDrawer.tsx`에 `effective_thinking_mode` 배지, 폴백 사유(`thinking_fallback_reason`), `max_tokens_clamped` 경고 배지(클램핑된 `effective_max_tokens` 병기), `cold_start_retries` 횟수를 표시한다.
- [ ] `web/src/lib/rag-api.test.ts`에 `thinking_mode` 직렬화 및 확장 `diagnostics` 파싱 단위 테스트를 추가한다.
- [ ] `npm --prefix web run typecheck && npm --prefix web run build && npm --prefix web test`가 모두 통과한다.
- [ ] Typecheck passes.
- [ ] Build passes.

---

### US-011: HF 엔드포인트 실연동 검증 CLI(`scripts/verify_live_hf_endpoint.py`), `my-cloud` 배포 스크립트 및 문서 최종 완성
**Tier:** standard
**Description:** As a deployer, I want a 1-command live HF endpoint verification CLI (with zero secret leakage), a safe `my-cloud` ARM64 deployment script, and synchronized `.env.example`/docs pre-configured for `https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1` so that live verification and production launch take minutes.

**Acceptance Criteria:**
- [ ] `deployment/.env.example`을 확정 HF 엔드포인트 기준으로 갱신한다(실제 비밀키 0건):
  - `TUTOR_LLM_BASE_URL=https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1`
  - `TUTOR_LLM_MODEL=auto`, `TUTOR_LLM_BASE_MODEL=qwen3-14b-base`, `TUTOR_LLM_THINKING_MODE=postthink_b512g`, `TUTOR_LLM_THINK_BUDGET=512`, `TUTOR_LLM_ANSWER_BUDGET=768`, `TUTOR_LLM_MAX_MODEL_LEN=8192`, `TUTOR_LLM_MAX_CONTEXT_CHARS=7200`, `TUTOR_LLM_TIMEOUT_SEC=180`, `TUTOR_LLM_COLD_START_RETRIES=3`, `LUNA_MODEL=gpt-6-luna`, `HF_CALL_TOKEN` 폴백 안내 포함.
- [ ] `scripts/verify_live_hf_endpoint.py`를 작성한다(한국어 주석·docstring 준수, 비밀키·토큰 출력 절대 금지):
  - `--base-url`(기본 `https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1`), `--env-file`(기본 `.env`), `--mock-local`(단위/오프라인 스모크용) 지원.
  - 4개 체크 실행 후 JSON + 요약 표 출력: ① `/v1/models` 탐색 및 Multi-LoRA 가용 여부, ② `p0lock` 실시간 스트리밍 + `usage`, ③ `postthink_b512g` 2-Stage(또는 단일 모델 폴백) 스트리밍 + `<think>` 누출 0건, ④ 장문 8192 근접 입력의 자동 클램핑 성공 여부.
- [ ] `deployment/deploy_my_cloud.sh`(실행 권한 `+x`, `set -euo pipefail`, `bash -n` 통과)를 작성한다: `--host`(기본 `my-cloud`), `--remote-dir`(기본 `/opt/findart-qa`), `--dry-run` 지원. 원격 `.env`를 덮어쓰지 않고 코드 동기화 → ARM64 Docker Compose 빌드·기동 → `caddy validate && reload` 안내/선택 실행 → `/api/health/ready` 검증을 수행한다.
- [ ] `tests_service/test_live_hf_verifier.py`에서 로컬 Mock Multi-LoRA 및 단일 모델 OpenAI HTTP 서버(`NO_PROXY=127.0.0.1,localhost`)를 상대로 `scripts/verify_live_hf_endpoint.py` 4개 체크 통과, 출력 내 가짜 토큰 문자열 미노출, `bash -n deployment/deploy_my_cloud.sh` 통과를 검증한다.
- [ ] `deployment/README.md`, `README.md`, `docs/architecture.md`를 확정 HF 엔드포인트 URL, `postthink_b512g` 기본 추론·자동 폴백 계약, 8192 클램핑, `verify_live_hf_endpoint.py` 및 `deploy_my_cloud.sh` 사용법으로 동기화한다(상대경로 마크다운 링크 0건 오류).
- [ ] 최종 전수 검증 통과: `python3 -m unittest discover -s tests -v`, `python3 scripts/evaluate.py check-key`, `.venv-rag/bin/python -m unittest discover -s tests_service -v`, `npm --prefix web run typecheck && npm --prefix web run build && npm --prefix web test`.
- [ ] Typecheck passes.
- [ ] Build passes.

---

## 4. Functional Requirements

- **FR-15 (확정 HF 엔드포인트 기본 연동):** `ServiceSettings`는 `TUTOR_LLM_API_KEY` 미설정 시 `HF_CALL_TOKEN` → `SFT_ENDPOINT_TOKEN` → `HF_TOKEN` 순으로 자동 폴백하고, `TUTOR_LLM_MODEL=auto` 시 `/v1/models`에서 서빙 모델 ID를 자동 해석해야 한다.
- **FR-16 (vLLM 8192 컨텍스트 초과 방지 및 HTTP 400 복구):** 오케스트레이터는 기본 문맥 문자 예산(`7,200`자)으로 8192 토큰 초과를 선제 방지하고, 실제 vLLM HTTP 400(`maximum context length is M tokens` / `your request has N input tokens`) 발생 시 스트리밍 폴백으로 오분류하지 않고 가용 `max_tokens` 클램핑 또는 문맥 축약 후 재시도해야 한다.
- **FR-17 (2-Stage Post-Think 기본 실행 및 단일 모델 자동 폴백):** 기본 추론 모드는 팀 합의 `postthink_b512g`이며, 엔드포인트가 `base_model`과 LoRA 모델을 모두 노출하면 Stage-1 Base `<think>` → Stage-2 LoRA `continue_final_message=True` 스트리밍을 수행하고, 단일 모델만 노출하면 Single-Stage Thinking(`enable_thinking=True` + `ThinkStreamSplitter`)으로 자동 폴백하며 진단 메타에 기록해야 한다.
- **FR-18 (HF Cold-Start 회복력):** `HTTP 502/503/504` 또는 일시 연결 오류 시 최대 3회 지수 백오프 재시도와 SSE `warming_up` 상태 알림을 제공하며 기본 타임아웃은 `180s`로 설정한다.
- **FR-19 (설정 정합성 & 보안 보강):** `LUNA_MODEL` 기본값을 `gpt-6-luna`로 통일하고, `/api/v1/debug/verify`(및 오답 `X-Debug-Pin` 요청) IP당 분당 5회 제한, `/api/v1/feedback` IP당 분당 30회 제한, 비기본 `thinking_mode` 오버라이드 PIN 보호를 적용한다.
- **FR-20 (점검 모드 추론 제어 & 진단 시각화):** 점검 모드에서만 추론 모드 셀렉터를 노출하고, `DiagnosticsDrawer`에 `effective_thinking_mode`, 폴백 사유, `max_tokens_clamped`, `cold_start_retries`를 표시한다.
- **FR-21 (실연동 검증 CLI & 배포 스크립트):** `scripts/verify_live_hf_endpoint.py`와 `deployment/deploy_my_cloud.sh`를 제공하며, 어떠한 로그·출력에도 토큰/비밀키를 노출하지 않는다.

---

## 5. Non-Goals (Out of Scope)

- Ralph 자동 루프 안에서 실제 `https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud` 라이브 호출이나 실제 `ssh my-cloud` 원격 배포 실행 (구현·단위검증은 로컬 Mock HTTP 서버와 `--dry-run`으로 결정론적 검증, 실호출·실배포는 루프 완료 후 사용자가 1커맨드로 실행).
- `H5 precision_graph.py` / `tools_v2.py` 자율 도구 에이전트 승격 (`AGENTS.md` 경계 준수).
- 기존 `experimentals/u_10o0o/rag/adaptive_crag/` 미커밋 파일 수정 또는 `main` 직접 머지.

---

## 6. Design Considerations

- 루트 [DESIGN.md](../DESIGN.md)의 FinDart 네이비(`#1d4354`) 및 **일반 모드 / 점검 모드 UX 분리 원칙**을 유지한다.
- 추론 모드 셀렉터(`2-Stage Post-Think` 등)와 `max_tokens_clamped`·`cold_start_retries` 배지는 **점검 모드 ON일 때만** 표시하고, 일반 방문자 화면에는 "공시 근거를 검산하고 있습니다…" / "추론 서버를 깨우고 있습니다…" 같은 자연스러운 한국어 상태 문구만 노출한다.

---

## 7. Technical Considerations

- **실측 HF vLLM 에러 포맷:**
  `HTTP 400: {"error":{"message":"'max_tokens' or 'max_completion_tokens' is too large: 1024. This model's maximum context length is 8192 tokens and your request has 7243 input tokens (1024 > 8192 - 7243). None","type":"BadRequestError","param":null,"code":400}}`
- **PR #26 연장 브랜치 전략:** `ralph/findart-chatbot-demo`(`origin/ralph/findart-chatbot-demo` `de215b9`) 위에 `US-008`~`US-011`을 추가하고 `ralph-finish --pr`로 실행하면 기존 열린 **PR #26**이 자동 업데이트되고 로컬 `main`은 전혀 건드리지 않는다.
- **저장소 규약:** `scripts/verify_live_hf_endpoint.py`, `src/service/*`, `tests_service/*` 모두 한국어 주석·docstring 강제(`tests/test_repo_conventions.py`), `src/`·`scripts/`에서 `experimentals/` import 0건 유지.

---

## 8. Success Metrics

- Mock vLLM 8192 시나리오(입력 7,243 토큰 및 8,150 토큰)에서 `model_call_failed` 0건, 클램핑/축약 복구 성공률 100%.
- 2-Stage Post-Think(Multi-LoRA) 및 단일 모델 자동 폴백 시나리오 모두 `<think>` 본문 누출 0건, 실시간 `delta` 스트리밍 통과.
- PIN 브루트포스 6회째 요청 및 피드백 과다 요청 시 `HTTP 429` 차단 100%.
- `python3 -m unittest discover -s tests -v`, `python3 scripts/evaluate.py check-key`, `.venv-rag/bin/python -m unittest discover -s tests_service -v`, `npm --prefix web run typecheck && npm --prefix web run build && npm --prefix web test` 전수 통과.

---

## 9. Open Questions

1. **실배포 시점 1회 확인 (`scripts/verify_live_hf_endpoint.py` 실행):** `https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud`가 현재 `qwen3-14b-base` + LoRA Multi-LoRA를 동시 노출하는지, 단일 모델만 노출하는지는 루프 완료 후 `verify_live_hf_endpoint.py` 실행 결과로 자동 판별됩니다(어느 쪽이든 코드가 무손실 동작).
2. **`my-cloud` 실배포 시 `KURE-v3` vs `KURE-v2`/`openai` 선택:** `deployment/deploy_my_cloud.sh`로 첫 기동 후 ARM64 2 vCPU 질의 임베딩 지연 실측 결과에 따라 `.env`의 `DENSE_BACKEND`만 확정하면 됩니다.
