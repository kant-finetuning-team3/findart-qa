"""2계층 YAML 프로파일과 SecretStr 비밀 분리를 강제하는 FinDart 서비스 설정 모듈."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

EnvNameLiteral = Literal["local", "production", "test"]
RagProfileLiteral = Literal["adaptive_crag", "hybrid_no_luna", "bm25_top3"]
TutorProviderLiteral = Literal["openai_compat", "mock"]
DenseBackendLiteral = Literal["kure", "openai", "none"]
DenseDtypeLiteral = Literal["auto", "float32", "bfloat16"]
H5EffortLiteral = Literal["none", "low", "medium", "high", "tiered"]
GatekeeperEffortLiteral = Literal["none", "low", "medium", "high"]
ThinkingModeLiteral = Literal[
    "postthink_b512g",
    "adaptive_postthink",
    "b512g",
    "p0lock",
    "endpoint_default",
]

VALID_ENV_NAMES: frozenset[str] = frozenset({"local", "production", "test"})
CANONICAL_SECRET_KEYS: tuple[str, ...] = (
    "HF_CALL_TOKEN",
    "OPENAI_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "DEBUG_PIN",
)
DEFAULT_CONFIG_DIR: Path = Path(__file__).resolve().parents[2] / "configs" / "service"

_POSTTHINK_MODES: frozenset[str] = frozenset({"postthink_b512g", "adaptive_postthink"})
_SECRET_KWARG_MAP: dict[str, str] = {
    "hf_call_token": "hf_call_token",
    "tutor_llm_api_key": "hf_call_token",
    "openai_api_key": "openai_api_key",
    "langfuse_public_key": "langfuse_public_key",
    "langfuse_secret_key": "langfuse_secret_key",
    "debug_pin": "debug_pin",
}


class ConfigValidationError(ValueError):
    """YAML 설정 오류, 미정의 키 오타 또는 필수 비밀키 누락 시 기동을 중단하는 예외."""


def _clean_optional(raw: str | None) -> str | None:
    """공백 문자열을 None으로 정규화한다."""
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def _validate_cookie_name(value: Any) -> Any:
    """세션 쿠키 이름에 공백이나 빈 문자열이 포함되지 않았는지 검증한다."""
    if isinstance(value, str) and (not value or any(ch.isspace() for ch in value)):
        raise ValueError("session_cookie_name은 비어 있거나 공백을 포함할 수 없습니다.")
    return value


def _normalize_secret(value: Any) -> SecretStr | None:
    """평문 문자열 또는 SecretStr을 공백 제거된 SecretStr | None으로 정규화한다."""
    if value is None:
        return None
    if isinstance(value, SecretStr):
        cleaned = value.get_secret_value().strip()
        return SecretStr(cleaned) if cleaned else None
    if isinstance(value, str):
        cleaned = value.strip()
        return SecretStr(cleaned) if cleaned else None
    return value


def _secret_value(secret: SecretStr | None) -> str | None:
    """SecretStr에서 공백 제거된 평문 문자열을 안전하게 추출한다."""
    if secret is None:
        return None
    cleaned = secret.get_secret_value().strip()
    return cleaned or None


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """두 설정 딕셔너리를 재귀적으로 병합해 새 딕셔너리를 반환한다."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_mapping(path: Path, *, allow_empty: bool) -> dict[str, Any]:
    """YAML 파일을 읽어 최상위 매핑(dict)으로 검증·반환한다."""
    if not path.is_file():
        raise ConfigValidationError(f"서비스 설정 YAML 파일을 찾을 수 없습니다: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigValidationError(
            f"서비스 설정 YAML 파싱에 실패했습니다({path.name}): {exc}"
        ) from exc
    if loaded is None:
        if allow_empty:
            return {}
        raise ConfigValidationError(f"서비스 기본 YAML 파일이 비어 있습니다: {path.name}")
    if not isinstance(loaded, dict):
        raise ConfigValidationError(
            f"서비스 설정 YAML 최상위는 매핑(객체)이어야 합니다: {path.name}"
        )
    return loaded


def _format_validation_error(exc: ValidationError) -> str:
    """Pydantic 검증 오류를 비밀값 노출 없이 필드 경로와 사유 목록으로 요약한다."""
    lines: list[str] = []
    for err in exc.errors(include_url=False, include_input=False):
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "유효하지 않은 설정 값")
        lines.append(f"{loc}: {msg}")
    return "\n- ".join(lines)


class ServiceMetaConfig(BaseModel):
    """YAML `service` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = "0.1.0"
    docs_enabled: bool = False
    serve_static: bool = True
    run_ttl_sec: int = Field(default=600, ge=30, le=86400)
    max_buffered_runs: int = Field(default=200, ge=10, le=5000)
    stream_heartbeat_sec: float = Field(default=15.0, ge=1.0, le=120.0)


ServiceSectionConfig = ServiceMetaConfig


class LLMFileConfig(BaseModel):
    """YAML `llm` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: TutorProviderLiteral = "openai_compat"
    base_url: str | None = None
    model: str = "v14_a1_postthink_dual"
    base_model: str = "qwen3-14b-base"
    model_version: str = "qwen3-14b-postthink-v14"
    thinking_mode: ThinkingModeLiteral = "postthink_b512g"
    think_budget: int = Field(default=512, ge=1)
    answer_budget: int = Field(default=768, ge=1)
    max_model_len: int = Field(default=8192, ge=256)
    max_context_chars: int = Field(default=7200, ge=500)
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_sec: float = Field(default=180.0, gt=0.0)
    cold_start_retries: int = Field(default=3, ge=0)
    max_concurrency: int = Field(default=2, ge=1)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url", mode="before")
    @classmethod
    def _clean_base_url(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _clean_optional(value)
        return value

    @field_validator("model", "base_model", "model_version", mode="before")
    @classmethod
    def _strip_model_str(cls, value: Any) -> Any:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return value


class RAGFileConfig(BaseModel):
    """YAML `rag` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_profile: RagProfileLiteral = "adaptive_crag"
    luna_model: str = "gpt-6-luna"
    dense_backend: DenseBackendLiteral = "kure"
    dense_model: str = "nlpai-lab/KURE-v3"
    dense_dtype: DenseDtypeLiteral = "auto"
    h5_effort: H5EffortLiteral = "low"
    gatekeeper_enabled: bool = True
    gatekeeper_effort: GatekeeperEffortLiteral = "none"


class ObservabilityFileConfig(BaseModel):
    """YAML `observability` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    langfuse_enabled: bool = True
    langfuse_host: str | None = "https://cloud.langfuse.com"
    langfuse_project_id: str | None = None
    langfuse_environment: str = "production"
    langfuse_release: str | None = "0.1.0"

    @field_validator(
        "langfuse_host",
        "langfuse_project_id",
        "langfuse_release",
        mode="before",
    )
    @classmethod
    def _clean_optional_fields(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _clean_optional(value)
        return value


class SecurityFileConfig(BaseModel):
    """YAML `security` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    require_debug_pin: bool = True
    daily_chat_limit: int = Field(default=300, ge=0)
    rate_limit_per_min: int = Field(default=20, ge=0)
    debug_pin_rate_limit_per_min: int = Field(default=5, ge=0)
    feedback_rate_limit_per_min: int = Field(default=30, ge=0)
    thread_ttl_hours: int = Field(default=168, ge=1, le=8760)
    max_threads_per_session: int = Field(default=24, ge=1, le=500)
    session_cookie_name: str = Field(default="findart_sid", min_length=1)
    session_cookie_secure: bool = False

    @field_validator("session_cookie_name", mode="before")
    @classmethod
    def _check_session_cookie_name(cls, value: Any) -> Any:
        return _validate_cookie_name(value)


SecuritySectionConfig = SecurityFileConfig


class PathsFileConfig(BaseModel):
    """YAML `paths` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_dir: Path = Field(default_factory=lambda: Path("data"))
    runtime_dir: Path = Field(default_factory=lambda: Path("runtime"))
    static_dir: Path = Field(default_factory=lambda: Path("web/dist"))
    dense_cache_dir: Path | None = Field(default_factory=lambda: Path("runtime/vectors"))
    semantic_db_path: Path = Field(default_factory=lambda: Path("runtime/catalog_v2.sqlite3"))
    rag_config_path: Path | None = None

    @field_validator("dense_cache_dir", "rag_config_path", mode="before")
    @classmethod
    def _clean_optional_path(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class DocumentsFileConfig(BaseModel):
    """YAML `documents` 섹션의 불변 스키마(Overlay 문서 영속·업로드 파싱 상한)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    overlay_db_path: Path = Field(default_factory=lambda: Path("runtime/overlay_docs.sqlite3"))
    write_enabled: bool = True
    max_custom_docs: int = Field(default=30, ge=0, le=1000)
    max_upload_bytes: int = Field(default=5_242_880, ge=1024, le=52_428_800)
    max_pdf_pages: int = Field(default=100, ge=1, le=2000)

    @field_validator("overlay_db_path", mode="before")
    @classmethod
    def _check_overlay_db_path(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            raise ValueError("overlay_db_path는 비어 있을 수 없습니다.")
        return value


class ServiceFileConfig(BaseModel):
    """2계층 YAML(`base.yaml` + `{env}.yaml`)에서 로드하는 비민감 서비스 설정 모델."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    service: ServiceMetaConfig = Field(default_factory=ServiceMetaConfig)
    llm: LLMFileConfig = Field(default_factory=LLMFileConfig)
    rag: RAGFileConfig = Field(default_factory=RAGFileConfig)
    observability: ObservabilityFileConfig = Field(default_factory=ObservabilityFileConfig)
    security: SecurityFileConfig = Field(default_factory=SecurityFileConfig)
    paths: PathsFileConfig = Field(default_factory=PathsFileConfig)
    documents: DocumentsFileConfig = Field(default_factory=DocumentsFileConfig)

    @classmethod
    def load_base(
        cls,
        *,
        config_dir: Path | str | None = None,
    ) -> ServiceFileConfig:
        """프로파일 오버레이 없이 `base.yaml`만 엄격 검증(`extra='forbid'`)해 로드한다."""
        base_dir = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
        base_data = _load_yaml_mapping(base_dir / "base.yaml", allow_empty=False)
        try:
            return cls.model_validate(base_data)
        except ValidationError as exc:
            summary = _format_validation_error(exc)
            raise ConfigValidationError(
                f"YAML 설정 스키마 검증 실패 (base.yaml):\n- {summary}"
            ) from exc

    @classmethod
    def load(
        cls,
        env_name: str,
        *,
        config_dir: Path | str | None = None,
    ) -> ServiceFileConfig:
        """`base.yaml`과 `{env_name}.yaml`을 deep-merge해 엄격 검증(`extra='forbid'`)한다."""
        normalized_env = env_name.strip().lower()
        if normalized_env not in VALID_ENV_NAMES:
            allowed = ", ".join(sorted(VALID_ENV_NAMES))
            raise ConfigValidationError(
                f"지원하지 않는 FINDART_ENV 값입니다: '{env_name}' (허용값: {allowed})"
            )

        base_dir = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
        base_data = _load_yaml_mapping(base_dir / "base.yaml", allow_empty=False)
        overlay_data = _load_yaml_mapping(base_dir / f"{normalized_env}.yaml", allow_empty=True)
        merged = _deep_merge(base_data, overlay_data)

        try:
            return cls.model_validate(merged)
        except ValidationError as exc:
            summary = _format_validation_error(exc)
            raise ConfigValidationError(
                f"YAML 설정 스키마 검증 실패 (env={normalized_env}):\n- {summary}"
            ) from exc


class ServiceSecrets(BaseModel):
    """환경변수/`.env`에서 단일 정식 키 5종만 `SecretStr`로 보관하는 불변 비밀 모델."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hf_call_token: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    debug_pin: SecretStr | None = None

    @field_validator(
        "hf_call_token",
        "openai_api_key",
        "langfuse_public_key",
        "langfuse_secret_key",
        "debug_pin",
        mode="before",
    )
    @classmethod
    def _coerce_secret(cls, value: Any) -> SecretStr | None:
        return _normalize_secret(value)

    @classmethod
    def from_mapping(cls, env: Mapping[str, str]) -> ServiceSecrets:
        """별칭 폴백 없이 정식 5개 환경변수 키만 추출해 ServiceSecrets를 생성한다."""
        return cls(
            hf_call_token=env.get("HF_CALL_TOKEN"),
            openai_api_key=env.get("OPENAI_API_KEY"),
            langfuse_public_key=env.get("LANGFUSE_PUBLIC_KEY"),
            langfuse_secret_key=env.get("LANGFUSE_SECRET_KEY"),
            debug_pin=env.get("DEBUG_PIN"),
        )

    def get_hf_call_token(self) -> str | None:
        """HF_CALL_TOKEN 평문 값을 반환한다."""
        return _secret_value(self.hf_call_token)

    def get_openai_api_key(self) -> str | None:
        """OPENAI_API_KEY 평문 값을 반환한다."""
        return _secret_value(self.openai_api_key)

    def get_langfuse_public_key(self) -> str | None:
        """LANGFUSE_PUBLIC_KEY 평문 값을 반환한다."""
        return _secret_value(self.langfuse_public_key)

    def get_langfuse_secret_key(self) -> str | None:
        """LANGFUSE_SECRET_KEY 평문 값을 반환한다."""
        return _secret_value(self.langfuse_secret_key)

    def get_debug_pin(self) -> str | None:
        """DEBUG_PIN 평문 값을 반환한다."""
        return _secret_value(self.debug_pin)


def _collect_llm_contract_errors(
    file_cfg: ServiceFileConfig,
    secrets: ServiceSecrets,
    *,
    require_token: bool = True,
) -> list[str]:
    """LLM 엔드포인트 계약(`llm.model`/`base_url`/`base_model` 및 `HF_CALL_TOKEN`) 오류 목록을 수집한다."""
    errors: list[str] = []

    llm_model = (file_cfg.llm.model or "").strip()
    if not llm_model or llm_model.lower() == "auto":
        errors.append("llm.model: 명시적 모델 ID가 필요합니다(공백 및 'auto' 금지).")

    if file_cfg.llm.provider == "openai_compat":
        if require_token and not secrets.get_hf_call_token():
            errors.append(
                "HF_CALL_TOKEN: llm.provider='openai_compat' 프로파일에서 필수 비밀키가 누락되었습니다."
            )
        if not (file_cfg.llm.base_url and file_cfg.llm.base_url.strip()):
            errors.append(
                "llm.base_url: llm.provider='openai_compat' 프로파일에서 엔드포인트 URL이 필수입니다."
            )
        if file_cfg.llm.thinking_mode in _POSTTHINK_MODES:
            base_model = (file_cfg.llm.base_model or "").strip()
            if not base_model or base_model.lower() == "auto":
                errors.append(
                    "llm.base_model: Post-Think 추론 모드에서는 1단계 베이스 모델 ID가 필수입니다."
                )

    return errors


def validate_runtime_contract(
    file_cfg: ServiceFileConfig,
    secrets: ServiceSecrets,
    *,
    env_name: str | None = None,
) -> None:
    """활성 YAML 프로파일과 비밀 키의 교차 계약을 기동 시 즉시 검증(Fail-Fast)한다."""
    errors = _collect_llm_contract_errors(file_cfg, secrets, require_token=True)

    if (
        file_cfg.rag.default_profile == "adaptive_crag" or file_cfg.rag.dense_backend == "openai"
    ) and not secrets.get_openai_api_key():
        errors.append(
            "OPENAI_API_KEY: rag.default_profile='adaptive_crag' 또는 rag.dense_backend='openai'일 때 필수 비밀키가 누락되었습니다."
        )

    if file_cfg.observability.langfuse_enabled:
        if not secrets.get_langfuse_public_key():
            errors.append(
                "LANGFUSE_PUBLIC_KEY: observability.langfuse_enabled=true일 때 필수 비밀키가 누락되었습니다."
            )
        if not secrets.get_langfuse_secret_key():
            errors.append(
                "LANGFUSE_SECRET_KEY: observability.langfuse_enabled=true일 때 필수 비밀키가 누락되었습니다."
            )
        if not (
            file_cfg.observability.langfuse_host and file_cfg.observability.langfuse_host.strip()
        ):
            errors.append(
                "observability.langfuse_host: observability.langfuse_enabled=true일 때 호스트 URL이 필수입니다."
            )

    if file_cfg.security.require_debug_pin:
        pin_text = secrets.get_debug_pin()
        if not pin_text:
            errors.append(
                "DEBUG_PIN: security.require_debug_pin=true일 때 필수 비밀키가 누락되었습니다."
            )
        elif len(pin_text) < 4:
            errors.append(
                "DEBUG_PIN: security.require_debug_pin=true일 때 최소 4자 이상이어야 합니다."
            )

    if errors:
        header = (
            f"서비스 설정 교차 검증 실패 (env={env_name}):"
            if env_name
            else "서비스 설정 교차 검증 실패:"
        )
        raise ConfigValidationError(header + "\n- " + "\n- ".join(errors))


class ServiceSettings(BaseModel):
    """FastAPI·RAG·Langfuse·SQLite 백엔드가 공유하는 불변 통합 서비스 설정."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # 참고: ServiceSettings() 직접 생성 기본값은 단위 테스트·오프라인 모의 실행에서
    # 외부 API 호출이나 비밀 키 없이 안전하게 동작하도록 mock·비보안 기본값을 사용한다
    # (예: tutor_llm_provider='mock', tutor_llm_thinking_mode='postthink_b512g',
    # 디버그 PIN 비활성 require_debug_pin=False, langfuse_host=None, dense_cache_dir=None).
    # 실제 서비스 기동 시에는 반드시 ServiceSettings.load()를 통해 configs/service/base.yaml
    # (운영 기본값: provider='openai_compat', thinking_mode='postthink_b512g',
    # require_debug_pin=True 등)과 환경별 오버레이를 로드해 적용한다.
    env_name: EnvNameLiteral = "local"
    file_config: ServiceFileConfig | None = None
    secrets: ServiceSecrets = Field(default_factory=ServiceSecrets)

    default_profile: RagProfileLiteral = "adaptive_crag"

    # 튜터 14B OpenAI 호환 엔드포인트 및 모의 공급자 설정
    tutor_llm_provider: TutorProviderLiteral = "mock"
    tutor_llm_base_url: str | None = None
    tutor_llm_model: str = "v14_a1_postthink_dual"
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
    tutor_llm_extra_body: dict[str, Any] = Field(default_factory=dict)

    # Luna(Stage A/B), H5 Precision-Span 및 원격 임베딩 설정
    luna_model: str = "gpt-6-luna"
    dense_backend: DenseBackendLiteral = "kure"
    dense_model: str = "nlpai-lab/KURE-v3"
    dense_dtype: DenseDtypeLiteral = "auto"
    dense_cache_dir: Path | None = None
    rag_h5_effort: H5EffortLiteral = "low"
    rag_gatekeeper_enabled: bool = True
    rag_gatekeeper_effort: GatekeeperEffortLiteral = "none"
    semantic_db_path: Path = Field(default_factory=lambda: Path("runtime/catalog_v2.sqlite3"))

    # Langfuse 관측성 설정 (런타임 네트워크 장애 시 fail-open 유지)
    langfuse_enabled: bool = True
    langfuse_host: str | None = None
    langfuse_project_id: str | None = None
    langfuse_environment: str = "production"
    langfuse_release: str | None = None

    # 보안·남용 방지·세션 보존 정책
    require_debug_pin: bool = False
    daily_chat_limit: int = Field(default=300, ge=0)
    rate_limit_per_min: int = Field(default=20, ge=0)
    debug_pin_rate_limit_per_min: int = Field(default=5, ge=0)
    feedback_rate_limit_per_min: int = Field(default=30, ge=0)
    thread_ttl_hours: int = Field(default=168, ge=1, le=8760)
    max_threads_per_session: int = Field(default=24, ge=1, le=500)
    session_cookie_name: str = Field(default="findart_sid", min_length=1)
    session_cookie_secure: bool = False

    # 파일시스템 및 API 문서 노출 경로
    data_dir: Path = Field(default_factory=lambda: Path("data"))
    runtime_dir: Path = Field(default_factory=lambda: Path("runtime"))
    static_dir: Path = Field(default_factory=lambda: Path("web/dist"))
    rag_config_path: Path | None = None
    docs_enabled: bool = False
    serve_static: bool = True
    service_version: str = "0.1.0"

    # 재개 가능 백그라운드 Run 버퍼 및 SSE 하트비트 설정
    run_ttl_sec: int = Field(default=600, ge=30, le=86400)
    max_buffered_runs: int = Field(default=200, ge=10, le=5000)
    stream_heartbeat_sec: float = Field(default=15.0, ge=1.0, le=120.0)

    # Overlay 공시 문서 라이브러리·편집 및 업로드 파싱 설정
    documents: DocumentsFileConfig = Field(default_factory=DocumentsFileConfig)

    @model_validator(mode="before")
    @classmethod
    def _fold_secret_kwargs(cls, data: Any) -> Any:
        """직접 생성자에서 전달된 비밀 인자를 SecretStr 기반 ServiceSecrets로 수렴한다."""
        if not isinstance(data, Mapping):
            return data
        has_flat_secret = any(key in data for key in _SECRET_KWARG_MAP)
        if not has_flat_secret:
            return data

        payload = dict(data)
        existing = payload.get("secrets")
        if isinstance(existing, ServiceSecrets):
            secret_updates: dict[str, Any] = {
                "hf_call_token": existing.hf_call_token,
                "openai_api_key": existing.openai_api_key,
                "langfuse_public_key": existing.langfuse_public_key,
                "langfuse_secret_key": existing.langfuse_secret_key,
                "debug_pin": existing.debug_pin,
            }
        elif isinstance(existing, Mapping):
            secret_updates = dict(existing)
        else:
            secret_updates = {}

        for raw_key, target_key in _SECRET_KWARG_MAP.items():
            if raw_key in payload:
                secret_updates[target_key] = payload.pop(raw_key)

        payload["secrets"] = ServiceSecrets(**secret_updates)
        return payload

    @field_validator("tutor_llm_model", mode="before")
    @classmethod
    def _normalize_tutor_model(cls, value: Any) -> Any:
        """모델 문자열 앞뒤 공백만 정리한다(암묵적 'auto' 치환 금지)."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("session_cookie_name", mode="before")
    @classmethod
    def _check_session_cookie_name(cls, value: Any) -> Any:
        return _validate_cookie_name(value)

    @field_validator(
        "tutor_llm_base_url",
        "langfuse_host",
        "langfuse_project_id",
        "langfuse_release",
        mode="before",
    )
    @classmethod
    def _normalize_optional_str(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _clean_optional(value)
        return value

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> ServiceSettings:
        """비밀 키가 포함된 update도 ServiceSecrets(SecretStr)로 안전하게 복제한다."""
        if not update:
            return super().model_copy(update=None, deep=deep)
        clean_update = dict(update)
        secret_patch: dict[str, Any] = {}
        for raw_key, target_key in _SECRET_KWARG_MAP.items():
            if raw_key in clean_update:
                secret_patch[target_key] = _normalize_secret(clean_update.pop(raw_key))
        if secret_patch:
            base_secrets = clean_update.get("secrets", self.secrets)
            if isinstance(base_secrets, ServiceSecrets):
                clean_update["secrets"] = base_secrets.model_copy(update=secret_patch)
            else:
                clean_update["secrets"] = ServiceSecrets(**secret_patch)
        return super().model_copy(update=clean_update, deep=deep)

    @property
    def tutor_llm_api_key(self) -> str | None:
        """튜터 14B 엔드포인트 인증 토큰(HF_CALL_TOKEN) 평문을 반환한다."""
        return self.secrets.get_hf_call_token()

    @property
    def openai_api_key(self) -> str | None:
        """OpenAI API 키 평문을 반환한다."""
        return self.secrets.get_openai_api_key()

    @property
    def langfuse_public_key(self) -> str | None:
        """Langfuse Public Key 평문을 반환한다."""
        return self.secrets.get_langfuse_public_key()

    @property
    def langfuse_secret_key(self) -> str | None:
        """Langfuse Secret Key 평문을 반환한다."""
        return self.secrets.get_langfuse_secret_key()

    @property
    def debug_pin(self) -> str | None:
        """디버그 모드 PIN 평문을 반환한다."""
        return self.secrets.get_debug_pin()

    @property
    def sqlite_path(self) -> Path:
        """서비스 SQLite DB 파일 기본 경로를 반환한다."""
        return self.runtime_dir / "service.sqlite3"

    @property
    def overlay_db_path(self) -> Path:
        """Overlay 공시 문서 SQLite DB 경로를 반환한다."""
        return self.documents.overlay_db_path

    @property
    def runs_jsonl_path(self) -> Path:
        """로컬 폴백 실행 로그(runs.jsonl) 파일 경로를 반환한다."""
        return self.runtime_dir / "runs.jsonl"

    @property
    def langfuse_configured(self) -> bool:
        """Langfuse 전송에 필요한 키와 호스트가 모두 설정되었는지 반환한다."""
        return bool(
            self.langfuse_enabled
            and self.secrets.langfuse_public_key
            and self.secrets.langfuse_secret_key
            and self.langfuse_host
        )

    @property
    def pin_required(self) -> bool:
        """디버그 모드 진입에 PIN 검증이 필요한지 반환한다."""
        return bool(self.secrets.debug_pin)

    def parsed_tutor_extra_body(self) -> dict[str, Any]:
        """튜터 14B API 추가 요청 본문 딕셔너리를 반환한다."""
        return dict(self.tutor_llm_extra_body)

    @classmethod
    def from_components(
        cls,
        file_cfg: ServiceFileConfig,
        secrets: ServiceSecrets,
        *,
        env_name: EnvNameLiteral = "local",
    ) -> ServiceSettings:
        """검증된 ServiceFileConfig와 ServiceSecrets를 ServiceSettings로 조합한다."""
        return cls(
            env_name=env_name,
            file_config=file_cfg,
            secrets=secrets,
            default_profile=file_cfg.rag.default_profile,
            tutor_llm_provider=file_cfg.llm.provider,
            tutor_llm_base_url=file_cfg.llm.base_url,
            tutor_llm_model=file_cfg.llm.model,
            tutor_llm_base_model=file_cfg.llm.base_model,
            tutor_llm_model_version=file_cfg.llm.model_version,
            tutor_llm_thinking_mode=file_cfg.llm.thinking_mode,
            tutor_llm_think_budget=file_cfg.llm.think_budget,
            tutor_llm_answer_budget=file_cfg.llm.answer_budget,
            tutor_llm_max_model_len=file_cfg.llm.max_model_len,
            tutor_llm_max_context_chars=file_cfg.llm.max_context_chars,
            tutor_llm_cold_start_retries=file_cfg.llm.cold_start_retries,
            tutor_llm_timeout_sec=file_cfg.llm.timeout_sec,
            tutor_llm_max_concurrency=file_cfg.llm.max_concurrency,
            tutor_llm_max_tokens=file_cfg.llm.max_tokens,
            tutor_llm_temperature=file_cfg.llm.temperature,
            tutor_llm_extra_body=dict(file_cfg.llm.extra_body),
            luna_model=file_cfg.rag.luna_model,
            dense_backend=file_cfg.rag.dense_backend,
            dense_model=file_cfg.rag.dense_model,
            dense_dtype=file_cfg.rag.dense_dtype,
            dense_cache_dir=file_cfg.paths.dense_cache_dir,
            rag_h5_effort=file_cfg.rag.h5_effort,
            rag_gatekeeper_enabled=file_cfg.rag.gatekeeper_enabled,
            rag_gatekeeper_effort=file_cfg.rag.gatekeeper_effort,
            semantic_db_path=file_cfg.paths.semantic_db_path,
            langfuse_enabled=file_cfg.observability.langfuse_enabled,
            langfuse_host=file_cfg.observability.langfuse_host,
            langfuse_project_id=file_cfg.observability.langfuse_project_id,
            langfuse_environment=file_cfg.observability.langfuse_environment,
            langfuse_release=file_cfg.observability.langfuse_release,
            require_debug_pin=file_cfg.security.require_debug_pin,
            daily_chat_limit=file_cfg.security.daily_chat_limit,
            rate_limit_per_min=file_cfg.security.rate_limit_per_min,
            debug_pin_rate_limit_per_min=file_cfg.security.debug_pin_rate_limit_per_min,
            feedback_rate_limit_per_min=file_cfg.security.feedback_rate_limit_per_min,
            thread_ttl_hours=file_cfg.security.thread_ttl_hours,
            max_threads_per_session=file_cfg.security.max_threads_per_session,
            session_cookie_name=file_cfg.security.session_cookie_name,
            session_cookie_secure=file_cfg.security.session_cookie_secure,
            data_dir=file_cfg.paths.data_dir,
            runtime_dir=file_cfg.paths.runtime_dir,
            static_dir=file_cfg.paths.static_dir,
            rag_config_path=file_cfg.paths.rag_config_path,
            docs_enabled=file_cfg.service.docs_enabled,
            serve_static=file_cfg.service.serve_static,
            service_version=file_cfg.service.version,
            run_ttl_sec=file_cfg.service.run_ttl_sec,
            max_buffered_runs=file_cfg.service.max_buffered_runs,
            stream_heartbeat_sec=file_cfg.service.stream_heartbeat_sec,
            documents=file_cfg.documents,
        )

    @classmethod
    def load_base(
        cls,
        *,
        config_dir: Path | str | None = None,
    ) -> ServiceFileConfig:
        """프로파일 오버레이 없이 `base.yaml`만 엄격 검증(`extra='forbid'`)해 로드한다."""
        return ServiceFileConfig.load_base(config_dir=config_dir)

    @classmethod
    def load(
        cls,
        env_name: str | None = None,
        *,
        config_dir: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        load_dotenv_file: bool = False,
    ) -> ServiceSettings:
        """2계층 YAML과 5종 비밀 환경변수를 로드하고 기동 시 Fail-Fast 교차 검증을 수행한다."""
        if env is None:
            if load_dotenv_file:
                load_dotenv(override=False)
            source: Mapping[str, str] = os.environ
        else:
            source = env

        if env_name is not None:
            resolved_env = env_name.strip().lower()
        else:
            raw_env = source.get("FINDART_ENV")
            resolved_env = raw_env.strip().lower() if raw_env and raw_env.strip() else "local"

        if resolved_env not in VALID_ENV_NAMES:
            allowed = ", ".join(sorted(VALID_ENV_NAMES))
            raise ConfigValidationError(
                f"지원하지 않는 FINDART_ENV 값입니다: '{resolved_env}' (허용값: {allowed})"
            )

        file_cfg = ServiceFileConfig.load(resolved_env, config_dir=config_dir)
        secrets = ServiceSecrets.from_mapping(source)
        validate_runtime_contract(file_cfg, secrets, env_name=resolved_env)
        return cls.from_components(
            file_cfg,
            secrets,
            env_name=resolved_env,  # type: ignore[arg-type]
        )

    @classmethod
    def load_llm_only(
        cls,
        *,
        config_dir: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        load_dotenv_file: bool = False,
        require_hf_token: bool = True,
    ) -> ServiceSettings:
        """활성 환경 프로파일(OPENAI/Langfuse/DEBUG_PIN)과 무관하게 `base.yaml`과 `HF_CALL_TOKEN`만 검증해 로드한다."""
        if env is None:
            if load_dotenv_file:
                load_dotenv(override=False)
            source: Mapping[str, str] = os.environ
        else:
            source = env

        file_cfg = ServiceFileConfig.load_base(config_dir=config_dir)
        secrets = ServiceSecrets.from_mapping(source)
        errors = _collect_llm_contract_errors(file_cfg, secrets, require_token=require_hf_token)
        if errors:
            raise ConfigValidationError(
                "LLM 엔드포인트 설정 검증 실패 (base.yaml):\n- " + "\n- ".join(errors)
            )
        return cls.from_components(file_cfg, secrets, env_name="local")
