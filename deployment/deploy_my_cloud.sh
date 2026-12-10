#!/usr/bin/env bash
# my-cloud ARM64 서버에 FinDart QA 단일 컨테이너를 안전하게 동기화·빌드·기동·검증하는 배포 스크립트.
set -euo pipefail

HOST="my-cloud"
REMOTE_DIR="/opt/findart-qa/app"
REMOTE_RUNTIME_DIR="/opt/findart-qa/runtime"
REMOTE_SEMANTIC_DB_PATH="${REMOTE_RUNTIME_DIR}/catalog_v2.sqlite3"
SYNC_SEMANTIC_DB=""
DRY_RUN=false
RELOAD_CADDY=false
HEALTH_URL="https://findart.29232923.xyz/api/health/ready"
HEALTH_RETRIES=24
HEALTH_INTERVAL_SEC=5

usage() {
  cat <<'EOF'
사용법: deployment/deploy_my_cloud.sh [옵션]

옵션:
  --host <ssh-host>         SSH 접속 호스트 (기본값: my-cloud)
  --remote-dir <path>       원격 프로젝트 경로 (기본값: /opt/findart-qa/app)
  --reload-caddy            배포 후 oraeweb-caddy 설정 검증 및 리로드 수행
  --sync-semantic-db <path> 로컬 시맨틱 SQLite를 원격 /opt/findart-qa/runtime/catalog_v2.sqlite3로 동기화
  --health-url <url>        외부 헬스체크 URL (기본값: https://findart.29232923.xyz/api/health/ready)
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
    --health-url)
      HEALTH_URL="$2"
      shift 2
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

echo "==> [1/4] 코드 동기화 (원격 deployment/.env 보존): ${HOST}:${REMOTE_DIR}"
run_cmd ssh "${HOST}" "mkdir -p '${REMOTE_DIR}'"
run_cmd rsync "${RSYNC_ARGS[@]}" "${REPO_ROOT}/" "${HOST}:${REMOTE_DIR}/"

if [[ -n "${SYNC_SEMANTIC_DB}" ]]; then
  if [[ ! -f "${SYNC_SEMANTIC_DB}" ]]; then
    echo "오류: 로컬 시맨틱 SQLite 파일을 찾을 수 없습니다: ${SYNC_SEMANTIC_DB}" >&2
    exit 1
  fi
  echo "==> [1.5/4] 시맨틱 SQLite 동기화: ${SYNC_SEMANTIC_DB} -> ${HOST}:${REMOTE_SEMANTIC_DB_PATH}"
  run_cmd ssh "${HOST}" "mkdir -p '${REMOTE_RUNTIME_DIR}'"
  run_cmd rsync -az "${SYNC_SEMANTIC_DB}" "${HOST}:${REMOTE_SEMANTIC_DB_PATH}"
fi

echo "==> [2/4] 원격 deployment/.env 확인 및 ARM64 Docker Compose 빌드·기동"
REMOTE_COMPOSE_CMD="set -euo pipefail
cd '${REMOTE_DIR}'
if [[ ! -f deployment/.env ]]; then
  echo '오류: 원격 deployment/.env 파일이 없습니다. deployment/.env.example을 복사해 설정하세요.' >&2
  exit 1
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

echo "==> [4/4] 컨테이너 내부 및 외부 /api/health/ready 준비 상태 확인"
REMOTE_HEALTH_CMD="set -euo pipefail
for i in \$(seq 1 ${HEALTH_RETRIES}); do
  if docker exec findart-api python3 -c \"import urllib.request; print(urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8000/api/health/ready', timeout=5).read().decode())\" 2>/dev/null; then
    exit 0
  fi
  echo \"대기 중 (\${i}/${HEALTH_RETRIES})...\"
  sleep ${HEALTH_INTERVAL_SEC}
done
echo '오류: findart-api /api/health/ready 준비 확인 실패' >&2
docker logs --tail 60 findart-api >&2 || true
exit 1"
run_cmd ssh "${HOST}" "${REMOTE_HEALTH_CMD}"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[dry-run] curl -sf '${HEALTH_URL}'"
else
  if command -v curl >/dev/null 2>&1; then
    echo "==> 외부 엔드포인트 확인: ${HEALTH_URL}"
    curl -sf "${HEALTH_URL}" >/dev/null && echo "외부 /api/health/ready OK" || echo "경고: 외부 URL 확인 실패(내부 컨테이너는 정상 기동됨)" >&2
  fi
fi

echo "==> 배포 완료"
