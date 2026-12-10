.DEFAULT_GOAL := help
.PHONY: help setup dev dev-mock server server-dev server-mock web-dev web-build lint format test test-e2e check-key check verify-hf verify-hf-mock deploy deploy-fast deploy-dry deploy-rollback

API_PORT ?= 8001
DEPLOY_HOST ?= my-cloud
DEPLOY_ARGS ?=
UVICORN_RELOAD_ARGS := --reload --reload-dir src --reload-dir configs/service --reload-include "*.py" --reload-include "*.yaml"

help: ## 사용 가능한 Make 타깃 목록 출력
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Python(.venv) 및 프론트엔드(web/) 의존성 설치
	uv sync
	npm --prefix web ci

dev: ## 로컬 풀스택 개발 서버 동시 실행 (API :8001 정적서빙 비활성 + Vite HMR :5173)
	@bash -euo pipefail -c ' \
	  API_PID=""; WEB_PID=""; \
	  cleanup() { \
	    if [ -n "$$WEB_PID" ]; then kill -- -"$$WEB_PID" 2>/dev/null || kill "$$WEB_PID" 2>/dev/null || true; fi; \
	    if [ -n "$$API_PID" ]; then kill -- -"$$API_PID" 2>/dev/null || kill "$$API_PID" 2>/dev/null || true; fi; \
	    wait 2>/dev/null || true; \
	  }; \
	  trap cleanup INT TERM EXIT; \
	  echo "[dev] API: http://127.0.0.1:$(API_PORT) (docs: /docs) | Web: http://127.0.0.1:5173"; \
	  setsid env FINDART_ENV=local uv run uvicorn src.service.app:app $(UVICORN_RELOAD_ARGS) --host 127.0.0.1 --port $(API_PORT) & \
	  API_PID=$$!; \
	  setsid env API_PORT=$(API_PORT) npm --prefix web run dev & \
	  WEB_PID=$$!; \
	  wait -n "$$API_PID" "$$WEB_PID"'

dev-mock: ## 오프라인 모의 풀스택 개발 서버 동시 실행 (비밀 0개 API :8001 + Vite HMR :5173)
	@bash -euo pipefail -c ' \
	  API_PID=""; WEB_PID=""; \
	  cleanup() { \
	    if [ -n "$$WEB_PID" ]; then kill -- -"$$WEB_PID" 2>/dev/null || kill "$$WEB_PID" 2>/dev/null || true; fi; \
	    if [ -n "$$API_PID" ]; then kill -- -"$$API_PID" 2>/dev/null || kill "$$API_PID" 2>/dev/null || true; fi; \
	    wait 2>/dev/null || true; \
	  }; \
	  trap cleanup INT TERM EXIT; \
	  echo "[dev-mock] API: http://127.0.0.1:$(API_PORT) (mock) | Web: http://127.0.0.1:5173"; \
	  setsid env FINDART_ENV=test uv run uvicorn src.service.app:app $(UVICORN_RELOAD_ARGS) --host 127.0.0.1 --port $(API_PORT) & \
	  API_PID=$$!; \
	  setsid env API_PORT=$(API_PORT) npm --prefix web run dev & \
	  WEB_PID=$$!; \
	  wait -n "$$API_PID" "$$WEB_PID"'

server: ## 로컬 백엔드 API 서버 실행 (FINDART_ENV=local, 127.0.0.1:8001)
	FINDART_ENV=local uv run uvicorn src.service.app:app --host 127.0.0.1 --port $(API_PORT)

server-dev: ## 로컬 백엔드 API 개발 서버 실행 (--reload, FINDART_ENV=local, 127.0.0.1:8001)
	FINDART_ENV=local uv run uvicorn src.service.app:app $(UVICORN_RELOAD_ARGS) --host 127.0.0.1 --port $(API_PORT)

server-mock: ## 오프라인 모의 LLM 백엔드 서버 실행 (비밀 키 불필요, FINDART_ENV=test, 127.0.0.1:8001)
	FINDART_ENV=test uv run uvicorn src.service.app:app $(UVICORN_RELOAD_ARGS) --host 127.0.0.1 --port $(API_PORT)

web-dev: ## Vite 프론트엔드 개발 서버 실행 (포트 5173, /api -> :8001 프록시)
	API_PORT=$(API_PORT) npm --prefix web run dev

web-build: ## FastAPI 단일 서빙용 프론트엔드(web/dist) 빌드
	npm --prefix web run build

lint: ## Ruff 린트 및 포맷 검사 (src, scripts, tests, tests_service)
	uv run ruff check src scripts tests tests_service
	uv run ruff format --check src scripts tests tests_service

format: ## Ruff 자동 포맷 및 안전 린트 수정 (src, scripts, tests, tests_service)
	uv run ruff check --fix src scripts tests tests_service
	uv run ruff format src scripts tests tests_service

test: ## 전체 테스트 실행 (공용 회귀 + 서비스 + 프론트엔드)
	uv run python -m unittest discover -s tests -v
	uv run python -m unittest discover -s tests_service -v
	npm --prefix web test

test-e2e: web-build ## Playwright 브라우저 E2E 스모크 강제 실행 (FINDART_REQUIRE_E2E=1)
	FINDART_REQUIRE_E2E=1 uv run python -m unittest tests_service/test_e2e_demo_smoke.py -v

check-key: ## 공식 채점표·원천 데이터 무결성 검증 (data/prepared/ 필요)
	uv run python scripts/evaluate.py check-key

check: lint web-build ## 전체 검증 (Ruff 린트·포맷 + 프론트 타입체크·빌드 + 전체 테스트 + 채점표 무결성)
	npm --prefix web run typecheck
	uv run python -m unittest discover -s tests -v
	uv run python -m unittest discover -s tests_service -v
	npm --prefix web test
	@if [ -d data/prepared ]; then \
	  uv run python scripts/evaluate.py check-key; \
	else \
	  echo "[check] data/prepared/ 없음(클린 워크트리/CI) — check-key 생략 (데이터 검증: make check-key)"; \
	fi

verify-hf-mock: ## HF vLLM 4대 검증 CLI (로컬 모의 서버)
	uv run python scripts/verify_live_hf_endpoint.py --mock-local

verify-hf: ## HF vLLM 4대 검증 CLI (실엔드포인트, .env 사용)
	uv run python scripts/verify_live_hf_endpoint.py --env-file .env

deploy: check ## 전체 검증(make check) 통과 후 my-cloud 프로덕션 배포 (자동 롤백·외부 스모크)
	./deployment/deploy_my_cloud.sh --host $(DEPLOY_HOST) $(DEPLOY_ARGS)

deploy-fast: ## 사전 make check 생략하고 my-cloud 즉시 배포
	./deployment/deploy_my_cloud.sh --host $(DEPLOY_HOST) $(DEPLOY_ARGS)

deploy-dry: ## my-cloud 배포 예정 명령 사전 확인 (--dry-run)
	./deployment/deploy_my_cloud.sh --host $(DEPLOY_HOST) $(DEPLOY_ARGS) --dry-run

deploy-rollback: ## my-cloud 직전 백업 이미지(findart-api:prev)로 즉시 롤백
	./deployment/deploy_my_cloud.sh --host $(DEPLOY_HOST) --rollback
