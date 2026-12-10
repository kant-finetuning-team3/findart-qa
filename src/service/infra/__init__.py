"""FinDart 서비스 횡단 인프라(마스킹·트레이싱·SQLite·레이트리밋·감사로그·LLM) 패키지."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.service.infra.llm import (
    ContextOverflowInfo,
    DeterministicMockTutorLLM,
    LLMStreamChunk,
    ModelCallError,
    ModelDiscoveryResult,
    OpenAICompatTutorLLM,
    SplitDelta,
    ThinkStreamSplitter,
    TutorLLMClient,
    build_tutor_llm,
    normalize_openai_error,
    parse_vllm_context_overflow,
    trim_last_user_message,
)
from src.service.infra.masking import contains_pii, mask_pii, mask_pii_payload
from src.service.infra.rate_limit import (
    BudgetDecision,
    RateLimitAndBudgetStore,
    RateLimitDecision,
    extract_client_ip,
)
from src.service.infra.run_log import RunAuditLogger
from src.service.infra.sqlite import SQLiteDatabase, iso_utc
from src.service.infra.tracing import (
    STAGE_OBSERVATION_TYPES,
    ServiceTracer,
    SpanHandle,
    TurnTraceHandle,
    deterministic_trace_id,
)

__all__ = [
    "STAGE_OBSERVATION_TYPES",
    "BudgetDecision",
    "ContextOverflowInfo",
    "DeterministicMockTutorLLM",
    "LLMStreamChunk",
    "ModelCallError",
    "ModelDiscoveryResult",
    "OpenAICompatTutorLLM",
    "RateLimitAndBudgetStore",
    "RateLimitDecision",
    "RunAuditLogger",
    "SQLiteDatabase",
    "ServiceStorage",
    "ServiceTracer",
    "SpanHandle",
    "SplitDelta",
    "ThinkStreamSplitter",
    "TurnTraceHandle",
    "TutorLLMClient",
    "build_tutor_llm",
    "contains_pii",
    "deterministic_trace_id",
    "extract_client_ip",
    "iso_utc",
    "mask_pii",
    "mask_pii_payload",
    "normalize_openai_error",
    "parse_vllm_context_overflow",
    "trim_last_user_message",
]

if TYPE_CHECKING:
    from src.service.infra.storage import ServiceStorage


def __getattr__(name: str) -> Any:
    """도메인 리포지토리를 조합하는 ServiceStorage는 순환 초기화를 피하기 위해 지연 임포트한다."""
    if name == "ServiceStorage":
        from src.service.infra.storage import ServiceStorage

        return ServiceStorage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
