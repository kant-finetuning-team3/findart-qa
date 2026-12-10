#!/usr/bin/env bash
# my-cloud ARM64 서버에 FinDart QA 단일 컨테이너를 안전하게 동기화·빌드·기동·검증·롤백하는 CD 스크립트.
set -euo pipefail

HOST="my-cloud"
REMOTE_DIR="/opt/findart-qa/app"
REMOTE_RUNTIME_DIR="/opt/findart-qa/runtime"
REMOTE_SEMANTIC_DB_PATH="${REMOTE_RUNTIME_DIR}/catalog_v2.sqlite3"
REMOTE_DENSE_CACHE_DIR="${REMOTE_RUNTIME_DIR}/dense-cache"
SYNC_SEMANTIC_DB=""
SYNC_DENSE_CACHE=""
DRY_RUN=false
RELOAD_CADDY=false
AUTO_ROLLBACK=true
ROLLBACK_ONLY=false
SKIP_EXTERNAL_CHECK=false
HEALTH_URL="https://findart.29232923.xyz/api/health/ready"
HEALTH_RETRIES=36
HEALTH_INTERVAL_SEC=5

usage() {
  cat <<'EOF'
사용법: deployment/deploy_my_cloud.sh [옵션]

옵션:
  --host <ssh-host>         SSH 접속 호스트 (기본값: my-cloud)
  --remote-dir <path>       원격 프로젝트 경로 (기본값: /opt/findart-qa/app)
  --reload-caddy            배포 후 oraeweb-caddy 설정 검증 및 리로드 수행
  --sync-semantic-db <path> 로컬 시맨틱 SQLite를 원격 /opt/findart-qa/runtime/catalog_v2.sqlite3로 동기화
  --sync-dense-cache <dir>  사전 빌드된 밀집 벡터 캐시 디렉터리(manifest.json+vectors.npy)를 원격 dense-cache로 동기화
  --health-url <url>        외부 헬스체크 URL (기본값: https://findart.29232923.xyz/api/health/ready)
  --no-rollback             헬스체크 실패 시 직전 이미지(findart-api:prev) 자동 롤백 비활성화
  --rollback                새 빌드 없이 직전 백업 이미지(findart-api:prev)로 즉시 롤백·재기동
  --skip-external-check     외부 HTTPS 스모크 체크(/api/health/ready, /, /docs=404) 생략
  --dry-run                 실제 원격 변경 없이 실행 예정 명령만 출력
  -h, --help                도움말 출력
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --remote-dir)
      REMOTE_DIR="$2"
      shift 2
      ;;
    --reload-caddy)
      RELOAD_CADDY=true
      shift
      ;;
    --sync-semantic-db)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "오류: --sync-semantic-db 옵션에는 로컬 SQLite 경로가 필요합니다." >&2
        exit 2
      fi
      SYNC_SEMANTIC_DB="$2"
      shift 2
      ;;
    --sync-dense-cache)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "오류: --sync-dense-cache 옵션에는 로컬 벡터 캐시 디렉터리 경로가 필요합니다." >&2
        exit 2
      fi
      SYNC_DENSE_CACHE="$2"
      shift 2
      ;;
    --health-url)
      HEALTH_URL="$2"
      shift 2
      ;;
    --no-rollback)
      AUTO_ROLLBACK=false
      shift
      ;;
    --rollback)
      ROLLBACK_ONLY=true
      shift
      ;;
    --skip-external-check)
      SKIP_EXTERNAL_CHECK=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "알 수 없는 옵션입니다: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_URL="${HEALTH_URL%/api/health/ready}"

RSYNC_ARGS=(
  -az
  --delete
  --exclude=.git/
  --exclude=.venv/
  --exclude=.ruff_cache/
  --exclude=.serena/
  --exclude=__pycache__/
  --exclude=*.pyc
  --exclude=findart_qa.egg-info/
  --exclude=*.tsbuildinfo
  --exclude=data/
  --exclude=runtime/
  --exclude=tasks/
  --exclude=web/node_modules/
  --exclude=web/dist/
  --exclude=scripts/ralph/
  --exclude=.env
  --exclude=deployment/.env
)

run_cmd() {
  if [[ "${DRY_RUN}" == "true" ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

run_external_smoke() {
  if [[ "${SKIP_EXTERNAL_CHECK}" == "true" ]]; then
    echo "==> 외부 HTTPS 스모크 체크 생략 (--skip-external-check)"
    return 0
  fi
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[dry-run] curl -sf --max-time 10 '${HEALTH_URL}'"
    echo "[dry-run] curl -s --max-time 10 -o /dev/null -w '%{http_code}' '${BASE_URL}/'  # expect 200"
    echo "[dry-run] curl -s --max-time 10 -o /dev/null -w '%{http_code}' '${BASE_URL}/docs'  # expect 404"
    return 0
  fi
  if ! command -v curl >/dev/null 2>&1; then
    echo "경고: curl을 찾을 수 없어 외부 HTTPS 스모크 체크를 건너뜁니다." >&2
    return 0
  fi

  echo "==> 외부 HTTPS 스모크 체크: ${BASE_URL}"
  curl -sf --max-time 10 "${HEALTH_URL}" >/dev/null || {
    echo "오류: 외부 /api/health/ready 확인 실패: ${HEALTH_URL}" >&2
    return 1
  }
  local root_code docs_code
  root_code="$(curl -s --max-time 10 -o /dev/null -w '%{http_code}' "${BASE_URL}/")"
  docs_code="$(curl -s --max-time 10 -o /dev/null -w '%{http_code}' "${BASE_URL}/docs")"
  echo "외부 스모크: /api/health/ready=200, /=HTTP ${root_code}, /docs=HTTP ${docs_code}"
  if [[ "${root_code}" != "200" ]]; then
    echo "오류: SPA 루트 응답이 200이 아닙니다 (HTTP ${root_code})" >&2
    return 1
  fi
  if [[ "${docs_code}" != "404" ]]; then
    echo "오류: 프로덕션 /docs 비노출 계약 위반 (HTTP ${docs_code})" >&2
    return 1
  fi
}

if [[ "${ROLLBACK_ONLY}" == "true" ]]; then
  echo "==> [롤백] 원격 findart-api:prev 이미지로 즉시 복원: ${HOST}:${REMOTE_DIR}"
  REMOTE_ROLLBACK_CMD="set -euo pipefail
cd '${REMOTE_DIR}'
if ! docker image inspect findart-api:prev >/dev/null 2>&1; then
  echo '오류: 롤백할 백업 이미지(findart-api:prev)가 없습니다.' >&2
  exit 1
fi
docker tag findart-api:prev findart-api:latest
docker compose -f deployment/compose.production.yaml up -d --no-build --force-recreate
for i in \$(seq 1 ${HEALTH_RETRIES}); do
  if docker exec findart-api python3 -c \"import urllib.request; print(urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8000/api/health/ready', timeout=5).read().decode())\" 2>/dev/null; then
    docker compose -f deployment/compose.production.yaml ps
    exit 0
  fi
  echo \"롤백 기동 대기 중 (\${i}/${HEALTH_RETRIES})...\"
  sleep ${HEALTH_INTERVAL_SEC}
done
echo '오류: 롤백 후에도 /api/health/ready 확인 실패' >&2
docker logs --tail 60 findart-api >&2 || true
exit 1"
  run_cmd ssh "${HOST}" "${REMOTE_ROLLBACK_CMD}"
  run_external_smoke
  echo "==> 롤백 완료"
  exit 0
fi

echo "==> [1/4] 코드 동기화 (원격 deployment/.env 보존): ${HOST}:${REMOTE_DIR}"
run_cmd ssh "${HOST}" "mkdir -p '${REMOTE_DIR}'"
run_cmd rsync "${RSYNC_ARGS[@]}" "${REPO_ROOT}/" "${HOST}:${REMOTE_DIR}/"

if [[ -n "${SYNC_SEMANTIC_DB}" ]]; then
  if [[ ! -f "${SYNC_SEMANTIC_DB}" ]]; then
    echo "오류: 로컬 시맨틱 SQLite 파일을 찾을 수 없습니다: ${SYNC_SEMANTIC_DB}" >&2
    exit 1
  fi
  echo "==> [1.5/4] 시맨틱 SQLite 동기화: ${SYNC_SEMANTIC_DB} -> ${HOST}:${REMOTE_SEMANTIC_DB_PATH}"
  run_cmd ssh "${HOST}" "sudo mkdir -p '${REMOTE_RUNTIME_DIR}'"
  run_cmd rsync -az --rsync-path="sudo rsync" "${SYNC_SEMANTIC_DB}" "${HOST}:${REMOTE_SEMANTIC_DB_PATH}"
  run_cmd ssh "${HOST}" "sudo chown 10001:10001 '${REMOTE_SEMANTIC_DB_PATH}' && sudo chmod 0644 '${REMOTE_SEMANTIC_DB_PATH}'"
fi

if [[ -n "${SYNC_DENSE_CACHE}" ]]; then
  SYNC_DENSE_CACHE_CLEAN="${SYNC_DENSE_CACHE%/}"
  if [[ ! -f "${SYNC_DENSE_CACHE_CLEAN}/manifest.json" || ! -f "${SYNC_DENSE_CACHE_CLEAN}/vectors.npy" ]]; then
    echo "오류: 유효한 벡터 캐시 디렉터리(manifest.json, vectors.npy)가 아닙니다: ${SYNC_DENSE_CACHE}" >&2
    exit 1
  fi
  CACHE_BASENAME="$(basename "${SYNC_DENSE_CACHE_CLEAN}")"
  REMOTE_CACHE_TARGET="${REMOTE_DENSE_CACHE_DIR}/${CACHE_BASENAME}"
  echo "==> [1.6/4] 밀집 벡터 캐시 동기화: ${SYNC_DENSE_CACHE_CLEAN} -> ${HOST}:${REMOTE_CACHE_TARGET}"
  run_cmd ssh "${HOST}" "sudo mkdir -p '${REMOTE_CACHE_TARGET}'"
  run_cmd rsync -az --rsync-path="sudo rsync" "${SYNC_DENSE_CACHE_CLEAN}/" "${HOST}:${REMOTE_CACHE_TARGET}/"
  run_cmd ssh "${HOST}" "sudo chown -R 10001:10001 '${REMOTE_DENSE_CACHE_DIR}'"
fi

echo "==> [2/4] 직전 이미지 백업(findart-api:prev) 및 ARM64 Docker Compose 빌드·기동"
REMOTE_COMPOSE_CMD="set -euo pipefail
cd '${REMOTE_DIR}'
if [[ ! -f deployment/.env ]]; then
  echo '오류: 원격 deployment/.env 파일이 없습니다. deployment/.env.example을 복사해 설정하세요.' >&2
  exit 1
fi
if docker image inspect findart-api:latest >/dev/null 2>&1; then
  docker tag findart-api:latest findart-api:prev
  echo '직전 이미지 백업 완료: findart-api:prev'
fi
docker compose -f deployment/compose.production.yaml up -d --build
docker compose -f deployment/compose.production.yaml ps"
run_cmd ssh "${HOST}" "${REMOTE_COMPOSE_CMD}"

if [[ "${RELOAD_CADDY}" == "true" ]]; then
  echo "==> [3/4] oraeweb-caddy 설정 검증 및 리로드"
  REMOTE_CADDY_CMD="set -euo pipefail
docker exec oraeweb-caddy caddy validate --config /etc/caddy/Caddyfile
docker exec oraeweb-caddy caddy reload --config /etc/caddy/Caddyfile"
  run_cmd ssh "${HOST}" "${REMOTE_CADDY_CMD}"
else
  echo "==> [3/4] Caddy 리로드 생략 (--reload-caddy 미지정)"
fi

echo "==> [4/4] 컨테이너 내부 /api/health/ready 검증 (실패 시 자동 롤백=${AUTO_ROLLBACK})"
REMOTE_HEALTH_CMD="set -euo pipefail
cd '${REMOTE_DIR}'
for i in \$(seq 1 ${HEALTH_RETRIES}); do
  if docker exec findart-api python3 -c \"import urllib.request; print(urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8000/api/health/ready', timeout=5).read().decode())\" 2>/dev/null; then
    docker image prune -f >/dev/null 2>&1 || true
    exit 0
  fi
  echo \"대기 중 (\${i}/${HEALTH_RETRIES})...\"
  sleep ${HEALTH_INTERVAL_SEC}
done
echo '오류: findart-api /api/health/ready 준비 확인 실패' >&2
docker logs --tail 60 findart-api >&2 || true
if [[ '${AUTO_ROLLBACK}' == 'true' ]] && docker image inspect findart-api:prev >/dev/null 2>&1; then
  echo '==> 자동 롤백 시작: findart-api:prev 복원' >&2
  docker tag findart-api:prev findart-api:latest
  docker compose -f deployment/compose.production.yaml up -d --no-build --force-recreate
  for r in \$(seq 1 ${HEALTH_RETRIES}); do
    if docker exec findart-api python3 -c \"import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8000/api/health/ready', timeout=5)\" 2>/dev/null; then
      echo '==> 자동 롤백 복구 완료 (직전 버전 정상 기동)' >&2
      break
    fi
    sleep ${HEALTH_INTERVAL_SEC}
  done
fi
exit 1"
run_cmd ssh "${HOST}" "${REMOTE_HEALTH_CMD}"

run_external_smoke

echo "==> 배포 완료"
