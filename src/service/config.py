"""환경변수 기반 FinDart 챗봇 서비스 설정(ServiceSettings) 모듈."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

RagProfileLiteral = Literal["adaptive_crag", "hybrid_no_luna", "bm25_top3"]
TutorProviderLiteral = Literal["openai_compat", "mock"]
DenseBackendLiteral = Literal["kure", "openai", "none"]
ThinkingModeLiteral = Literal[
    "postthink_b512g",
    "adaptive_postthink",
    "b512g",
    "p0lock",
    "endpoint_default",
]

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on", "y"})


def _parse_bool(raw: str | None, default: bool) -> bool:
    """문자열 환경변수를 불리언 값으로 안전하게 변환한다."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE_STRINGS


def _parse_int(raw: str | None, default: int) -> int:
    """문자열 환경변수를 정수로 변환하되 비어 있으면 기본값을 반환한다."""
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _parse_float(raw: str | None, default: float) -> float:
    """문자열 환경변수를 실수로 변환하되 비어 있으면 기본값을 반환한다."""
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _clean_optional(raw: str | None) -> str | None:
    """공백 문자열을 None으로 정규화한다."""
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


class ServiceSettings(BaseModel):
    """FastAPI·RAG·Langfuse·SQLite 백엔드가 공유하는 불변 환경 설정."""

    default_profile: RagProfileLiteral = "adaptive_crag"

    # 튜터 14B OpenAI 호환 엔드포인트 및 모의 공급자 설정
    tutor_llm_provider: TutorProviderLiteral = "mock"
    tutor_llm_base_url: str | None = None
    tutor_llm_api_key: str | None = None
    tutor_llm_model: str = "auto"
    tutor_llm_base_model: str = "qwen3-14b-base"
    tutor_llm_model_version: str = "mock-grounded-v1"
    tutor_llm_thinking_mode: ThinkingModeLiteral = "postthink_b512g"
    tutor_llm_think_budget: int = Field(default=512, ge=1)
    tutor_llm_answer_budget: int = Field(default=768, ge=1)
    tutor_llm_max_model_len: int = Field(default=8192, ge=256)
    tutor_llm_max_context_chars: int = Field(default=7200, ge=500)
    tutor_llm_cold_start_retries: int = Field(default=3, ge=0)
    tutor_llm_timeout_sec: float = Field(default=180.0, gt=0.0)
    tutor_llm_max_concurrency: int = Field(default=2, ge=1)
    tutor_llm_max_tokens: int = Field(default=1024, ge=1)
    tutor_llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    tutor_llm_extra_body_json: str = ""

    # Luna(Stage A/B) 및 원격 임베딩용 OpenAI 설정
    openai_api_key: str | None = None
    luna_model: str = "gpt-6-luna"
    dense_backend: DenseBackendLiteral = "kure"
    dense_model: str = "nlpai-lab/KURE-v3"
    dense_cache_dir: Path | None = None

    # Langfuse 관측성 설정 (미설정 시 fail-open)
    langfuse_enabled: bool = True
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str | None = None
    langfuse_project_id: str | None = None
    langfuse_environment: str = "production"
    langfuse_release: str | None = None

    # 보안·남용 방지·세션 보존 정책
    debug_pin: str | None = None
    daily_chat_limit: int = Field(default=300, ge=0)
    rate_limit_per_min: int = Field(default=20, ge=0)
    debug_pin_rate_limit_per_min: int = Field(default=5, ge=0)
    feedback_rate_limit_per_min: int = Field(default=30, ge=0)
    thread_ttl_hours: int = Field(default=24, ge=1)

    # 파일시스템 및 API 문서 노출 경로
    data_dir: Path = Field(default_factory=lambda: Path("data"))
    runtime_dir: Path = Field(default_factory=lambda: Path("runtime"))
    static_dir: Path = Field(default_factory=lambda: Path("web/dist"))
    rag_config_path: Path | None = None
    docs_enabled: bool = False
    service_version: str = "0.1.0"

    @field_validator("tutor_llm_model", mode="before")
    @classmethod
    def _normalize_tutor_model(cls, value: Any) -> Any:
        """비어 있는 모델 식별자는 /v1/models 자동 해석용 auto로 정규화한다."""
        if value is None:
            return "auto"
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or "auto"
        return value

    @field_validator("debug_pin", "tutor_llm_base_url", "tutor_llm_api_key", "openai_api_key", "langfuse_public_key", "langfuse_secret_key", "langfuse_host", "langfuse_project_id", "langfuse_release", mode="before")
    @classmethod
    def _normalize_optional_str(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _clean_optional(value)
        return value

    @property
    def sqlite_path(self) -> Path:
        """서비스 SQLite DB 파일 기본 경로를 반환한다."""
        return self.runtime_dir / "service.sqlite3"

    @property
    def runs_jsonl_path(self) -> Path:
        """로컬 폴백 실행 로그(runs.jsonl) 파일 경로를 반환한다."""
        return self.runtime_dir / "runs.jsonl"

    @property
    def langfuse_configured(self) -> bool:
        """Langfuse 전송에 필요한 키와 호스트가 모두 설정되었는지 반환한다."""
        return bool(
            self.langfuse_enabled
            and self.langfuse_public_key
            and self.langfuse_secret_key
            and self.langfuse_host
        )

    @property
    def pin_required(self) -> bool:
        """디버그 모드 진입에 PIN 검증이 필요한지 반환한다."""
        return bool(self.debug_pin)

    def parsed_tutor_extra_body(self) -> dict[str, Any]:
        """TUTOR_LLM_EXTRA_BODY_JSON 문자열을 딕셔너리로 파싱한다."""
        raw = self.tutor_llm_extra_body_json.strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise TypeError("TUTOR_LLM_EXTRA_BODY_JSON은 JSON 객체여야 합니다.")
        return parsed

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = False,
    ) -> ServiceSettings:
        """환경변수 매핑에서 ServiceSettings 인스턴스를 생성한다."""
        if load_dotenv_file:
            load_dotenv(override=False)
        source: Mapping[str, str] = os.environ if env is None else env

        def _get(*keys: str) -> str | None:
            for key in keys:
                if key in source:
                    val = source.get(key)
                    if val is not None and val.strip():
                        return val.strip()
            return None

        base_url = _get("TUTOR_LLM_BASE_URL")
        explicit_provider = _get("TUTOR_LLM_PROVIDER")
        if explicit_provider:
            provider = explicit_provider.lower()
        else:
            provider = "openai_compat" if base_url else "mock"

        tutor_model = _get("TUTOR_LLM_MODEL") or "auto"
        tutor_base_model = _get("TUTOR_LLM_BASE_MODEL") or "qwen3-14b-base"
        default_version = (
            tutor_model if provider == "openai_compat" else "mock-grounded-v1"
        )
        tutor_model_version = _get("TUTOR_LLM_MODEL_VERSION") or default_version

        dense_cache_raw = _get("DENSE_CACHE_DIR")
        rag_config_raw = _get("RAG_CONFIG_PATH")

        return cls(
            default_profile=(_get("DEFAULT_PROFILE", "FINDART_DEFAULT_PROFILE") or "adaptive_crag"),  # type: ignore[arg-type]
            tutor_llm_provider=provider,  # type: ignore[arg-type]
            tutor_llm_base_url=base_url,
            tutor_llm_api_key=_get(
                "TUTOR_LLM_API_KEY",
                "HF_CALL_TOKEN",
                "SFT_ENDPOINT_TOKEN",
                "HF_TOKEN",
            ),
            tutor_llm_model=tutor_model,
            tutor_llm_base_model=tutor_base_model,
            tutor_llm_model_version=tutor_model_version,
            tutor_llm_thinking_mode=(_get("TUTOR_LLM_THINKING_MODE") or "postthink_b512g").lower(),  # type: ignore[arg-type]
            tutor_llm_think_budget=_parse_int(_get("TUTOR_LLM_THINK_BUDGET"), 512),
            tutor_llm_answer_budget=_parse_int(_get("TUTOR_LLM_ANSWER_BUDGET"), 768),
            tutor_llm_max_model_len=_parse_int(_get("TUTOR_LLM_MAX_MODEL_LEN"), 8192),
            tutor_llm_max_context_chars=_parse_int(_get("TUTOR_LLM_MAX_CONTEXT_CHARS"), 7200),
            tutor_llm_cold_start_retries=_parse_int(_get("TUTOR_LLM_COLD_START_RETRIES"), 3),
            tutor_llm_timeout_sec=_parse_float(_get("TUTOR_LLM_TIMEOUT_SEC"), 180.0),
            tutor_llm_max_concurrency=_parse_int(_get("TUTOR_LLM_MAX_CONCURRENCY"), 2),
            tutor_llm_max_tokens=_parse_int(_get("TUTOR_LLM_MAX_TOKENS"), 1024),
            tutor_llm_temperature=_parse_float(_get("TUTOR_LLM_TEMPERATURE"), 0.0),
            tutor_llm_extra_body_json=_get("TUTOR_LLM_EXTRA_BODY_JSON") or "",
            openai_api_key=_get("OPENAI_API_KEY"),
            luna_model=_get("LUNA_MODEL") or "gpt-6-luna",
            dense_backend=(_get("DENSE_BACKEND") or "kure").lower(),  # type: ignore[arg-type]
            dense_model=_get("DENSE_MODEL") or "nlpai-lab/KURE-v3",
            dense_cache_dir=Path(dense_cache_raw) if dense_cache_raw else None,
            langfuse_enabled=_parse_bool(_get("LANGFUSE_ENABLED"), True),
            langfuse_public_key=_get("LANGFUSE_PUBLIC_KEY"),
            langfuse_secret_key=_get("LANGFUSE_SECRET_KEY"),
            langfuse_host=_get("LANGFUSE_HOST", "LANGFUSE_BASE_URL"),
            langfuse_project_id=_get("LANGFUSE_PROJECT_ID"),
            langfuse_environment=_get("LANGFUSE_ENVIRONMENT") or "production",
            langfuse_release=_get("LANGFUSE_RELEASE"),
            debug_pin=_get("DEBUG_PIN"),
            daily_chat_limit=_parse_int(_get("DAILY_CHAT_LIMIT"), 300),
            rate_limit_per_min=_parse_int(_get("RATE_LIMIT_PER_MIN"), 20),
            debug_pin_rate_limit_per_min=_parse_int(
                _get("DEBUG_PIN_RATE_LIMIT_PER_MIN"), 5
            ),
            feedback_rate_limit_per_min=_parse_int(
                _get("FEEDBACK_RATE_LIMIT_PER_MIN"), 30
            ),
            thread_ttl_hours=_parse_int(_get("THREAD_TTL_HOURS"), 24),
            data_dir=Path(_get("DATA_DIR") or "data"),
            runtime_dir=Path(_get("RUNTIME_DIR") or "runtime"),
            static_dir=Path(_get("STATIC_DIR") or "web/dist"),
            rag_config_path=Path(rag_config_raw) if rag_config_raw else None,
            docs_enabled=_parse_bool(_get("DOCS_ENABLED"), False),
            service_version=_get("SERVICE_VERSION") or "0.1.0",
        )
