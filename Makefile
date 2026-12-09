.DEFAULT_GOAL := help
.PHONY: help setup server server-dev server-mock web-dev web-build test check verify-hf verify-hf-mock

help: ## 사용 가능한 Make 타깃 목록 출력
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Python(.venv) 및 프론트엔드(web/) 의존성 설치
	uv sync
	npm --prefix web ci

server: ## 로컬 백엔드 서버 실행 (FINDART_ENV=local, 127.0.0.1:8000)
	FINDART_ENV=local uv run uvicorn src.service.app:app

server-dev: ## 로컬 백엔드 개발 서버 실행 (--reload, FINDART_ENV=local)
	FINDART_ENV=local uv run uvicorn src.service.app:app --reload

server-mock: ## 오프라인 모의 LLM 백엔드 서버 실행 (비밀 키 불필요, FINDART_ENV=test)
	FINDART_ENV=test uv run uvicorn src.service.app:app --reload

web-dev: ## Vite 프론트엔드 개발 서버 실행 (포트 5173, /api -> :8000 프록시)
	npm --prefix web run dev

web-build: ## FastAPI 단일 서빙용 프론트엔드(web/dist) 빌드
	npm --prefix web run build

test: ## 전체 테스트 실행 (공용 회귀 + 서비스 + 프론트엔드)
	python3 -m unittest discover -s tests -v
	uv run python -m unittest discover -s tests_service -v
	npm --prefix web test

check: test ## 전체 검증 (테스트 + 채점표 무결성 + 프론트 타입체크·빌드)
	uv run python scripts/evaluate.py check-key
	npm --prefix web run typecheck
	npm --prefix web run build

verify-hf-mock: ## HF vLLM 4대 검증 CLI (로컬 모의 서버)
	uv run python scripts/verify_live_hf_endpoint.py --mock-local

verify-hf: ## HF vLLM 4대 검증 CLI (실엔드포인트, .env 사용)
	uv run python scripts/verify_live_hf_endpoint.py --env-file .env
