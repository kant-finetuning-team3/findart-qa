"""2계층 YAML 프로파일과 SecretStr 비밀 분리를 강제하는 FinDart 서비스 설정 모듈."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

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
import yaml

EnvNameLiteral = Literal["local", "production", "test"]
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
_TRUE_STRINGS: frozenset[str] = frozenset({"1", "true", "yes", "on", "y"})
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


def _parse_bool(raw: str | None, default: bool) -> bool:
    """문자열 환경변수를 불리언 값으로 안전하게 변환한다(US-002에서 레거시 제거 예정)."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE_STRINGS


def _parse_int(raw: str | None, default: int) -> int:
    """문자열 환경변수를 정수로 변환한다(US-002에서 레거시 제거 예정)."""
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _parse_float(raw: str | None, default: float) -> float:
    """문자열 환경변수를 실수로 변환한다(US-002에서 레거시 제거 예정)."""
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _clean_optional(raw: str | None) -> str | None:
    """공백 문자열을 None으로 정규화한다."""
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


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
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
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


class LLMFileConfig(BaseModel):
    """YAML `llm` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: TutorProviderLiteral = "openai_compat"
    base_url: str | None = None
    model: str = "v14_a1_postthink_dual"
    base_model: str = "qwen3-14b-base"
    model_version: str = "qwen3-14b-postthink-v14"
    thinking_mode: ThinkingModeLiteral = "adaptive_postthink"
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
    thread_ttl_hours: int = Field(default=24, ge=1)


class PathsFileConfig(BaseModel):
    """YAML `paths` 섹션의 불변 스키마."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_dir: Path = Field(default_factory=lambda: Path("data"))
    runtime_dir: Path = Field(default_factory=lambda: Path("runtime"))
    static_dir: Path = Field(default_factory=lambda: Path("web/dist"))
    dense_cache_dir: Path | None = Field(default_factory=lambda: Path("runtime/vectors"))
    rag_config_path: Path | None = None

    @field_validator("dense_cache_dir", "rag_config_path", mode="before")
    @classmethod
    def _clean_optional_path(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class ServiceFileConfig(BaseModel):
    """2계층 YAML(`base.yaml` + `{env}.yaml`)에서 로드하는 비민감 서비스 설정 모델."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    service: ServiceMetaConfig = Field(default_factory=ServiceMetaConfig)
    llm: LLMFileConfig = Field(default_factory=LLMFileConfig)
    rag: RAGFileConfig = Field(default_factory=RAGFileConfig)
    observability: ObservabilityFileConfig = Field(
        default_factory=ObservabilityFileConfig
    )
    security: SecurityFileConfig = Field(default_factory=SecurityFileConfig)
    paths: PathsFileConfig = Field(default_factory=PathsFileConfig)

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
        overlay_data = _load_yaml_mapping(
            base_dir / f"{normalized_env}.yaml", allow_empty=True
        )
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


def validate_runtime_contract(
    file_cfg: ServiceFileConfig,
    secrets: ServiceSecrets,
    *,
    env_name: str | None = None,
) -> None:
    """활성 YAML 프로파일과 비밀 키의 교차 계약을 기동 시 즉시 검증(Fail-Fast)한다."""
    errors: list[str] = []

    llm_model = (file_cfg.llm.model or "").strip()
    if not llm_model or llm_model.lower() == "auto":
        errors.append(
            "llm.model: 명시적 모델 ID가 필요합니다(공백 및 'auto' 금지)."
        )

    if file_cfg.llm.provider == "openai_compat":
        if not secrets.get_hf_call_token():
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

    if (
        file_cfg.rag.default_profile == "adaptive_crag"
        or file_cfg.rag.dense_backend == "openai"
    ):
        if not secrets.get_openai_api_key():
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
            file_cfg.observability.langfuse_host
            and file_cfg.observability.langfuse_host.strip()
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

    model_config = ConfigDict(frozen=True)

    env_name: EnvNameLiteral = "local"
    file_config: ServiceFileConfig | None = None
    secrets: ServiceSecrets = Field(default_factory=ServiceSecrets)

    default_profile: RagProfileLiteral = "adaptive_crag"

    # 튜터 14B OpenAI 호환 엔드포인트 및 모의 공급자 설정
    tutor_llm_provider: TutorProviderLiteral = "mock"
    tutor_llm_base_url: str | None = None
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
    tutor_llm_extra_body: dict[str, Any] = Field(default_factory=dict)
    tutor_llm_extra_body_json: str = ""

    # Luna(Stage A/B) 및 원격 임베딩 설정
    luna_model: str = "gpt-6-luna"
    dense_backend: DenseBackendLiteral = "kure"
    dense_model: str = "nlpai-lab/KURE-v3"
    dense_cache_dir: Path | None = None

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
    thread_ttl_hours: int = Field(default=24, ge=1)

    # 파일시스템 및 API 문서 노출 경로
    data_dir: Path = Field(default_factory=lambda: Path("data"))
    runtime_dir: Path = Field(default_factory=lambda: Path("runtime"))
    static_dir: Path = Field(default_factory=lambda: Path("web/dist"))
    rag_config_path: Path | None = None
    docs_enabled: bool = False
    service_version: str = "0.1.0"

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
        """US-001 호환용: 빈 모델 문자열을 정규화한다(US-002에서 auto 기본값 제거 예정)."""
        if value is None:
            return "auto"
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or "auto"
        return value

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
        if self.tutor_llm_extra_body:
            return dict(self.tutor_llm_extra_body)
        raw = self.tutor_llm_extra_body_json.strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise TypeError("TUTOR_LLM_EXTRA_BODY_JSON은 JSON 객체여야 합니다.")
        return parsed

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
            dense_cache_dir=file_cfg.paths.dense_cache_dir,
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
            data_dir=file_cfg.paths.data_dir,
            runtime_dir=file_cfg.paths.runtime_dir,
            static_dir=file_cfg.paths.static_dir,
            rag_config_path=file_cfg.paths.rag_config_path,
            docs_enabled=file_cfg.service.docs_enabled,
            service_version=file_cfg.service.version,
        )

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
            resolved_env = (
                raw_env.strip().lower() if raw_env and raw_env.strip() else "local"
            )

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
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = False,
    ) -> ServiceSettings:
        """US-001 회귀 호환을 위해 임시 유지하는 레거시 로더(US-002에서 삭제 예정)."""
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
            tutor_llm_max_context_chars=_parse_int(
                _get("TUTOR_LLM_MAX_CONTEXT_CHARS"), 7200
            ),
            tutor_llm_cold_start_retries=_parse_int(
                _get("TUTOR_LLM_COLD_START_RETRIES"), 3
            ),
            tutor_llm_timeout_sec=_parse_float(_get("TUTOR_LLM_TIMEOUT_SEC"), 180.0),
            tutor_llm_max_concurrency=_parse_int(
                _get("TUTOR_LLM_MAX_CONCURRENCY"), 2
            ),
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
