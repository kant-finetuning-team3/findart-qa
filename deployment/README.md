# FinDart QA 프로덕션 배포 가이드 (`my-cloud` ARM64 단일 컨테이너)

`findart.29232923.xyz` 공시 챗봇 시연 서비스를 `my-cloud` ARM64 서버에 단일 컨테이너(`findart-api`)로 배포하고, 튜터 14B 엔드포인트 확정 직후 5분 내에 전환·검증하는 절차를 정리한다.

## 1. 아키텍처 및 보안 경계

- **단일 컨테이너**: `deployment/Dockerfile.api`가 Stage 1(`node:22-alpine`)에서 `web/dist`를 빌드한 뒤 Stage 2(`python:3.12-slim`)에서 `uv.lock` 기반(`uv sync --locked --no-dev --extra service`, `INSTALL_DENSE_LOCAL=true` 시 `--extra dense-local` 추가)으로 Python 의존성을 설치하고 `configs/service` YAML 프로파일과 FastAPI + 정적 SPA를 함께 패키징·서빙한다.
- **설정(YAML) · 비밀(`.env`) 완전 분리 및 기동 시 Fail-Fast**:
  - 모든 비민감 설정(엔드포인트 URL, 명시 모델 ID `v14_a1_postthink_dual`, 베이스 모델 `qwen3-14b-base`, 기본 추론 모드 `postthink_b512g`, 8192 예산, `/opt/findart-qa` 경로·`paths.semantic_db_path=/opt/findart-qa/runtime/catalog_v2.sqlite3`, `rag.h5_effort=low`, `docs_enabled=false`, `langfuse_enabled=true`, `require_debug_pin=true`, 재개 가능 Run 버퍼 `run_ttl_sec=600`·`max_buffered_runs=200`·`stream_heartbeat_sec=15.0`)은 2계층 YAML([`configs/service/base.yaml`](../configs/service/base.yaml) + [`configs/service/production.yaml`](../configs/service/production.yaml))로 이미지에 포함된다.
  - `deployment/.env`([`deployment/.env.example`](.env.example))는 `FINDART_ENV=production`과 5종 표준 비밀(`HF_CALL_TOKEN`, `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `DEBUG_PIN`) 총 6키만 관리한다.
  - `compose.production.yaml`은 `FINDART_ENV: production`, `HF_HOME: /opt/findart-qa/runtime/hf-cache`, `env_file: [.env]`만 주입하며, 5종 비밀 중 어느 하나라도 누락되거나 YAML 오타가 있으면 기동 시 `ConfigValidationError`로 즉시 중단(Fail-Fast)된다.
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

2. 비밀 전용 6키 환경변수 파일을 생성한다.

```bash
cp deployment/.env.example deployment/.env
chmod 600 deployment/.env
# deployment/.env 를 열어 HF_CALL_TOKEN, OPENAI_API_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, DEBUG_PIN 5종을 입력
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

`my-cloud` ARM64 CPU 환경에서 첫 기동 시 `rag_documents.jsonl`(905건)의 밀집 임베딩 캐시가 `paths.dense_cache_dir`(`/opt/findart-qa/runtime/dense-cache`)에 1회 생성된다. 이후 질의당 임베딩 지연을 확인하고 필요 시 [`configs/service/production.yaml`](../configs/service/production.yaml)(또는 `base.yaml`)의 `rag` 섹션을 아래 기준으로 전환한 뒤 이미지를 재빌드한다.

| 설정 | `configs/service/production.yaml` (`rag`) | 권장 조건 |
| --- | --- | --- |
| 기본 (`KURE-v3`) | `dense_backend: "kure"`, `dense_model: "nlpai-lab/KURE-v3"` | ARM64 CPU 질의 임베딩 지연이 1.5초 이하일 때 |
| 경량 로컬 (`KURE-v2`) | `dense_backend: "kure"`, `dense_model: "nlpai-lab/KURE-v2"` | `KURE-v3` 지연이 크거나 메모리 여유를 더 확보해야 할 때 |
| 원격 임베딩 (`OpenAI`) | `dense_backend: "openai"`, `dense_model: "text-embedding-3-small"`, 빌드 시 `INSTALL_DENSE_LOCAL=false` | 로컬 임베딩 지연을 제거하고 이미지 크기·RAM을 최소화할 때 |

설정 변경 후 컨테이너를 재빌드·재기동하면 `DenseChunkStore` 시그니처에 따라 새 캐시가 자동 생성된다.

## 4. 확정 HF vLLM 14B 엔드포인트 실연동·검증 및 원클릭 배포

확정된 팀 Hugging Face vLLM 엔드포인트는 `https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1` 이며, [`configs/service/base.yaml`](../configs/service/base.yaml)에 명시 모델(`v14_a1_postthink_dual`) 및 베이스 모델(`qwen3-14b-base`)과 함께 고정되어 있다.

### 핵심 추론·안정성 계약
- **단일 인증 키 (`HF_CALL_TOKEN`) 및 무폴백 계약**: 튜터 14B 엔드포인트 인증은 오직 `HF_CALL_TOKEN`만 사용한다(레거시 별칭 폴백·`model="auto"`·더미 토큰 금지). 누락 시 기동 단계에서 `ConfigValidationError`로 즉시 실패한다.
- **기본 추론 모드 (`postthink_b512g`) 및 자동 폴백**: `/v1/models` 탐색 결과 `qwen3-14b-base`(`llm.base_model`)가 존재하면 Stage-1 Base `<think>`(`max_tokens=512`) → Stage-2 LoRA(`continue_final_message=true`, `max_tokens=768`) 2-Stage Post-Think 스트리밍을 수행하고, 단일 모델만 노출된 경우 단일 모델 thinking(`effective_thinking_mode=b512g_fallback`, `thinking_fallback_reason=base_model_unavailable`)으로 자동 폴백한다. 일반 사용자는 `X-Debug-Pin` 없이 `postthink_b512g`(정밀 분석)와 `p0lock`(빠른 답변)을 전환할 수 있다.
- **vLLM 8192 컨텍스트 가드 & HTTP 400 자동 클램핑**: 오케스트레이터가 `llm.max_context_chars=7200` 선제 문맥 상한을 적용하며, 8192 초과 HTTP 400 발생 시 `max_tokens`를 `min(req, max_ctx - in_toks - 32)`로 클램핑해 재시도한다(가용 토큰이 128 미만이면 말미 문맥을 안전 축약 후 1회 재시도).
- **Cold-Start 재시도**: HF 엔드포인트 절전 기동 시 HTTP 502/503/504 또는 일시 연결 오류에 대해 최대 `llm.cold_start_retries=3`회 지수 백오프 재시도와 `warming_up` SSE 상태를 전송한다.

### 4-1. 실엔드포인트 1커맨드 검증 (`scripts/verify_live_hf_endpoint.py`)

배포 전후로 `/v1/models`·`p0lock`·`postthink_b512g`(또는 폴백)·8192 클램핑 4대 항목을 비밀 토큰 출력 없이 검증한다. `ServiceSettings.load()`로 `configs/service/base.yaml` + `HF_CALL_TOKEN`을 로드한다.

```bash
# 로컬 모의 Multi-LoRA 서버로 자가 점검 (외부 네트워크 불필요)
make verify-hf-mock
# 또는: uv run python scripts/verify_live_hf_endpoint.py --mock-local

# 확정 HF 엔드포인트 실연동 검증 (루트 .env 사용 시 make verify-hf)
uv run python scripts/verify_live_hf_endpoint.py --env-file deployment/.env
```

### 4-2. H5 시맨틱 DB 준비 (`scripts/prepare_semantic_catalog.py`) 및 원격 동기화 (`--sync-semantic-db`)

H5 Precision-Span은 `paths.semantic_db_path`(프로덕션 `/opt/findart-qa/runtime/catalog_v2.sqlite3`)를 외부 API 호출 없이 즉시 로드한다. 파일이 없으면 기동 시 `runtime/`에 결정론적 폴백(`use_llm=False`)으로 자동 생성되어 과금·타임아웃을 방지하지만, LLM 태깅 품질을 운영에 반영하려면 로컬에서 미리 준비해 배포 시 동기화한다.

```bash
# 1) 로컬 시맨틱 DB 준비 (3가지 모드 중 택 1)
# - 무과금·API 호출 0회 결정론적 빌드
uv run python scripts/prepare_semantic_catalog.py --deterministic-only --out runtime/catalog_v2.sqlite3
# - 기존 검증 완료 SQLite를 무과금 복사 및 스키마 검증
uv run python scripts/prepare_semantic_catalog.py --copy-from <existing_catalog_v2.sqlite3> --out runtime/catalog_v2.sqlite3
# - OpenAI 태깅(905건, 중단 시 자동 재개)
uv run python scripts/prepare_semantic_catalog.py --llm --out runtime/catalog_v2.sqlite3
```

### 4-3. `my-cloud` ARM64 원격 배포 스크립트 (`deployment/deploy_my_cloud.sh`)

원격 `deployment/.env`를 덮어쓰지 않고 코드 동기화 → (선택) 시맨틱 DB 동기화 → ARM64 Docker Compose 빌드/기동 → 선택적 Caddy 리로드 → `/api/health/ready` 확인을 자동화한다.

```bash
# 실행 예정 명령 사전 확인 (원격 변경 없음, 시맨틱 DB 동기화 포함)
./deployment/deploy_my_cloud.sh --host my-cloud --remote-dir /opt/findart-qa/app \
  --sync-semantic-db runtime/catalog_v2.sqlite3 --dry-run

# 실제 배포 (+ 필요 시 --sync-semantic-db, --reload-caddy 추가)
./deployment/deploy_my_cloud.sh --host my-cloud --remote-dir /opt/findart-qa/app \
  --sync-semantic-db runtime/catalog_v2.sqlite3
```

수동으로 엔드포인트 URL이나 모델 ID를 교체할 때는 [`configs/service/base.yaml`](../configs/service/base.yaml)(또는 `production.yaml`)의 `llm` 섹션을 갱신해 재빌드하고, 토큰 교체 시에만 `deployment/.env`의 `HF_CALL_TOKEN`을 갱신한 뒤 재기동한다.

```dotenv
FINDART_ENV=production
HF_CALL_TOKEN=<hf-call-token>
OPENAI_API_KEY=<openai-api-key>
LANGFUSE_PUBLIC_KEY=<langfuse-public-key>
LANGFUSE_SECRET_KEY=<langfuse-secret-key>
DEBUG_PIN=<4자 이상 운영 디버그 PIN>
```

```bash
docker compose -f deployment/compose.production.yaml up -d --build --force-recreate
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

# 4) 재개 가능 백그라운드 Run 시작(202) 및 X-Run-Token + after 기반 SSE 스트리밍 확인
RUN_JSON=$(curl -sf -X POST "$BASE_URL/api/v1/chat/runs" \
  -H "Content-Type: application/json" \
  -H "X-Debug-Pin: $DEBUG_PIN" \
  -d '{"question":"HMM의 당기 컨테이너 부문 매출액은 얼마인가요?","thread_id":"smoke-check-1","include_diagnostics":true}')
RUN_ID=$(echo "$RUN_JSON" | python3 -c "import sys, json; print(json.load(sys.stdin)['run_id'])")
RUN_TOKEN=$(echo "$RUN_JSON" | python3 -c "import sys, json; print(json.load(sys.stdin)['run_token'])")
curl -N -s "$BASE_URL/api/v1/chat/runs/$RUN_ID/stream?after=0" \
  -H "X-Run-Token: $RUN_TOKEN"

# (선택) 실행 중 명시적 취소 검증: POST /api/v1/chat/runs/$RUN_ID/cancel (-H "X-Run-Token: $RUN_TOKEN")
# (하위 호환) 단일 스트림 엔드포인트 POST /api/v1/chat/stream 도 동일하게 유지된다.

# 5) 온디맨드 공시 원문 조회 (위 sources[0].document_id 입력)
DOC_ID="<sources[0].document_id>"
curl -sf "$BASE_URL/api/v1/docs/$DOC_ID" | head -c 400 && echo

# 6) 피드백 저장 및 Langfuse 점수 기록 확인 (위 done.trace_id 입력)
TRACE_ID="<done.trace_id>"
curl -sf -X POST "$BASE_URL/api/v1/feedback" \
  -H "Content-Type: application/json" \
  -d "{\"trace_id\":\"$TRACE_ID\",\"rating\":\"up\",\"comment\":\"배포 스모크 통과\"}" | python3 -m json.tool
```
