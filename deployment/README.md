# FinDart QA 프로덕션 배포 가이드 (`my-cloud` ARM64 단일 컨테이너)

`findart.29232923.xyz` 공시 챗봇 시연 서비스를 `my-cloud` ARM64 서버에 단일 컨테이너(`findart-api`)로 배포하고, 튜터 14B 엔드포인트 확정 직후 5분 내에 전환·검증하는 절차를 정리한다.

## 1. 아키텍처 및 보안 경계

- **단일 컨테이너**: `deployment/Dockerfile.api`가 Stage 1(`node:22-alpine`)에서 `web/dist`를 빌드한 뒤 Stage 2(`python:3.12-slim`)에서 FastAPI + 정적 SPA를 함께 서빙한다.
- **비공개 네트워크**: 호스트 포트를 열지 않고 기존 외부 네트워크 `my-cloud_default`에만 연결하며, `oraeweb-caddy`가 `deployment/Caddyfile.findart.snippet`으로 TLS 종료 및 SSE 무버퍼링(`flush_interval -1`) 역방향 프록시를 담당한다.
- **최소 권한 런타임**: 비루트 UID/GID `10001:10001`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `mem_limit: 7g`, `tmpfs /tmp`.

## 2. 호스트 디렉터리 준비 및 첫 배포 (ARM64)

1. 호스트에 데이터(읽기 전용)와 런타임(SQLite·밀집 임베딩 캐시·HF 캐시) 디렉터리를 준비하고 `10001:10001` 소유권을 부여한다.

```bash
sudo mkdir -p /opt/findart-qa/data/prepared /opt/findart-qa/runtime/dense-cache /opt/findart-qa/runtime/hf-cache
# 로컬에서 준비한 data/prepared/rag_documents.jsonl 등을 /opt/findart-qa/data/prepared/ 로 복사
sudo chown -R 10001:10001 /opt/findart-qa/runtime
sudo chmod -R a+rX /opt/findart-qa/data
```

2. 환경변수 파일을 생성한다.

```bash
cp deployment/.env.example deployment/.env
chmod 600 deployment/.env
# deployment/.env 를 열어 TUTOR_LLM_*, OPENAI_API_KEY, LANGFUSE_*, DEBUG_PIN 등을 입력
```

3. ARM64 이미지를 빌드하고 기동한다.

```bash
docker compose -f deployment/compose.production.yaml up -d --build
docker compose -f deployment/compose.production.yaml ps
docker logs -f findart-api
```

4. `oraeweb-caddy`의 `Caddyfile`에 `deployment/Caddyfile.findart.snippet` 내용을 포함시키고 리로드한다.

```bash
docker exec oraeweb-caddy caddy validate --config /etc/caddy/Caddyfile
docker exec oraeweb-caddy caddy reload --config /etc/caddy/Caddyfile
```

## 3. ARM64 CPU 지연 점검: `KURE-v3` vs `KURE-v2` / `OpenAI Embeddings`

`my-cloud` ARM64 CPU 환경에서 첫 기동 시 `rag_documents.jsonl`(905건)의 밀집 임베딩 캐시가 `DENSE_CACHE_DIR`에 1회 생성된다. 이후 질의당 임베딩 지연을 확인하고 필요 시 아래 기준으로 전환한다.

| 설정 | `.env` 값 | 권장 조건 |
| --- | --- | --- |
| 기본 (`KURE-v3`) | `DENSE_BACKEND=kure`, `DENSE_MODEL=nlpai-lab/KURE-v3` | ARM64 CPU 질의 임베딩 지연이 1.5초 이하일 때 |
| 경량 로컬 (`KURE-v2`) | `DENSE_BACKEND=kure`, `DENSE_MODEL=nlpai-lab/KURE-v2` | `KURE-v3` 지연이 크거나 메모리 여유를 더 확보해야 할 때 |
| 원격 임베딩 (`OpenAI`) | `DENSE_BACKEND=openai`, `DENSE_MODEL=text-embedding-3-small`, 빌드 시 `INSTALL_DENSE_LOCAL=false` | 로컬 임베딩 지연을 제거하고 이미지 크기·RAM을 최소화할 때 |

설정 변경 후 컨테이너를 재기동하면 `DenseChunkStore` 시그니처에 따라 새 캐시가 자동 생성된다.

## 4. 확정 HF vLLM 14B 엔드포인트 실연동·검증 및 원클릭 배포

확정된 팀 Hugging Face vLLM 엔드포인트는 `https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1` 이며, `deployment/.env.example` 에 기본값이 선반영되어 있다.

### 핵심 추론·안정성 계약
- **인증 토큰 폴백 체인**: `TUTOR_LLM_API_KEY` → `HF_CALL_TOKEN` → `SFT_ENDPOINT_TOKEN` → `HF_TOKEN` 순으로 자동 탐색한다.
- **기본 추론 모드 (`postthink_b512g`) 및 자동 폴백**: `/v1/models` 탐색 결과 `qwen3-14b-base`(`TUTOR_LLM_BASE_MODEL`)가 존재하면 Stage-1 Base `<think>`(`max_tokens=512`) → Stage-2 LoRA(`continue_final_message=true`, `max_tokens=768`) 2-Stage Post-Think 스트리밍을 수행하고, 단일 모델만 노출된 경우 단일 모델 thinking(`effective_thinking_mode=b512g_fallback`, `thinking_fallback_reason=base_model_unavailable`)으로 자동 폴백한다.
- **vLLM 8192 컨텍스트 가드 & HTTP 400 자동 클램핑**: 오케스트레이터가 `TUTOR_LLM_MAX_CONTEXT_CHARS=7200` 선제 문맥 상한을 적용하며, 8192 초과 HTTP 400 발생 시 `max_tokens`를 `min(req, max_ctx - in_toks - 32)`로 클램핑해 재시도한다(가용 토큰이 128 미만이면 말미 문맥을 안전 축약 후 1회 재시도).
- **Cold-Start 재시도**: HF 엔드포인트 절전 기동 시 HTTP 502/503/504 또는 일시 연결 오류에 대해 최대 `TUTOR_LLM_COLD_START_RETRIES=3`회 지수 백오프 재시도와 `warming_up` SSE 상태를 전송한다.

### 4-1. 실엔드포인트 1커맨드 검증 (`scripts/verify_live_hf_endpoint.py`)

배포 전후로 `/v1/models`·`p0lock`·`postthink_b512g`(또는 폴백)·8192 클램핑 4대 항목을 비밀 토큰 출력 없이 검증한다.

```bash
# 로컬 모의 Multi-LoRA 서버로 자가 점검 (외부 네트워크 불필요)
python3 scripts/verify_live_hf_endpoint.py --mock-local

# 확정 HF 엔드포인트 실연동 검증 (deployment/.env 또는 HF_CALL_TOKEN 사용)
python3 scripts/verify_live_hf_endpoint.py --env-file deployment/.env
```

### 4-2. `my-cloud` ARM64 원격 배포 스크립트 (`deployment/deploy_my_cloud.sh`)

원격 `deployment/.env`를 덮어쓰지 않고 코드 동기화 → ARM64 Docker Compose 빌드/기동 → 선택적 Caddy 리로드 → `/api/health/ready` 확인을 자동화한다.

```bash
# 실행 예정 명령 사전 확인 (원격 변경 없음)
./deployment/deploy_my_cloud.sh --host my-cloud --remote-dir /opt/findart-qa/app --dry-run

# 실제 배포 (+ 필요 시 --reload-caddy 추가)
./deployment/deploy_my_cloud.sh --host my-cloud --remote-dir /opt/findart-qa/app
```

수동으로 엔드포인트만 교체할 때는 `deployment/.env`에서 아래 핵심 값을 갱신한 뒤 재기동한다.

```dotenv
TUTOR_LLM_PROVIDER=openai_compat
TUTOR_LLM_BASE_URL=https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1
TUTOR_LLM_API_KEY=<hf-call-token>
TUTOR_LLM_MODEL=auto
TUTOR_LLM_BASE_MODEL=qwen3-14b-base
TUTOR_LLM_THINKING_MODE=postthink_b512g
TUTOR_LLM_MAX_MODEL_LEN=8192
TUTOR_LLM_MAX_CONTEXT_CHARS=7200
LUNA_MODEL=gpt-6-luna
```

```bash
docker compose -f deployment/compose.production.yaml up -d --force-recreate
```

재기동 직후 아래 6개 `curl` 명령을 순서대로 실행해 전체 경로를 5분 내에 검증한다.

```bash
BASE_URL="https://findart.29232923.xyz"
DEBUG_PIN="<deployment/.env의 DEBUG_PIN>"

# 1) 준비 상태 확인 (HTTP 200, ready=true, document_count=905, llm_provider=openai_compat)
curl -sf "$BASE_URL/api/health/ready" | python3 -m json.tool

# 2) SPA HTML 및 API 문서 비노출 확인 (200 HTML / 404 docs)
curl -sI "$BASE_URL/" | head -n 5
curl -s -o /dev/null -w "docs_status=%{http_code}\n" "$BASE_URL/docs"

# 3) 디버그 PIN 검증 (오답 403 / 정답 200)
curl -s -o /dev/null -w "wrong_pin=%{http_code}\n" -X POST "$BASE_URL/api/v1/debug/verify" \
  -H "Content-Type: application/json" -d '{"pin":"wrong"}'
curl -sf -X POST "$BASE_URL/api/v1/debug/verify" \
  -H "Content-Type: application/json" -d "{\"pin\":\"$DEBUG_PIN\"}" | python3 -m json.tool

# 4) 실시간 SSE 스트리밍 확인 (status -> sources -> delta -> diagnostics -> done 순서)
curl -N -s -X POST "$BASE_URL/api/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-Debug-Pin: $DEBUG_PIN" \
  -d '{"question":"HMM의 당기 컨테이너 부문 매출액은 얼마인가요?","thread_id":"smoke-check-1","include_diagnostics":true}'

# 5) 온디맨드 공시 원문 조회 (위 sources[0].document_id 입력)
DOC_ID="<sources[0].document_id>"
curl -sf "$BASE_URL/api/v1/docs/$DOC_ID" | head -c 400 && echo

# 6) 피드백 저장 및 Langfuse 점수 기록 확인 (위 done.trace_id 입력)
TRACE_ID="<done.trace_id>"
curl -sf -X POST "$BASE_URL/api/v1/feedback" \
  -H "Content-Type: application/json" \
  -d "{\"trace_id\":\"$TRACE_ID\",\"rating\":\"up\",\"comment\":\"배포 스모크 통과\"}" | python3 -m json.tool
```
