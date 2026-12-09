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

## 4. 튜터 14B 엔드포인트 확정 후 5분 전환·검증 체크리스트

튜터가 OpenAI 호환 14B 엔드포인트를 발급하면 `deployment/.env`에서 아래 4개 값만 교체하고 재기동한다.

```dotenv
TUTOR_LLM_PROVIDER=openai_compat
TUTOR_LLM_BASE_URL=https://<tutor-host>/v1
TUTOR_LLM_API_KEY=<tutor-key>
TUTOR_LLM_MODEL=<tutor-model-id>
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
