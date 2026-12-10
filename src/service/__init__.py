"""FinDart 공시 챗봇 FastAPI 서비스 코어 패키지."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.service.app import create_app
from src.service.config import (
    ConfigValidationError,
    EnvNameLiteral,
    H5EffortLiteral,
    LLMFileConfig,
    ObservabilityFileConfig,
    PathsFileConfig,
    RAGFileConfig,
    SecurityFileConfig,
    ServiceFileConfig,
    ServiceMetaConfig,
    ServiceSecrets,
    ServiceSectionConfig,
    ServiceSettings,
    ThinkingModeLiteral,
    validate_runtime_contract,
)
from src.service.llm_client import (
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
    parse_vllm_context_overflow,
)
from src.service.masking import contains_pii, mask_pii, mask_pii_payload
from src.service.orchestrator import (
    AVAILABLE_PROFILES,
    FinDartChatOrchestrator,
    SSEEvent,
    SSEEventName,
)
from src.service.run_manager import (
    ChatRunManager,
    RunCapacityError,
    RunEvent,
    RunForbiddenError,
    RunNotFoundError,
)
from src.service.schemas import (
    CandidateTelemetry,
    ChatDiagnostics,
    ChatRequest,
    ChatResponse,
    ChatRunCancelResponse,
    ChatRunCreateResponse,
    ChatStatus,
    CompaniesResponse,
    CompanySummary,
    DebugPinVerifyRequest,
    DebugPinVerifyResponse,
    DocumentOutlineItem,
    DocumentResponse,
    FeedbackRating,
    FeedbackRequest,
    FeedbackResponse,
    HealthReadyResponse,
    HealthResponse,
    LatencyBreakdown,
    RagProfile,
    RunStatus,
    SourceCitation,
    ThinkingMode,
    ThreadDeleteResponse,
    ThreadDiagnosticsResponse,
    ThreadResponse,
    ThreadTurnRecord,
)
from src.service.storage import (
    BudgetDecision,
    RateLimitDecision,
    ServiceStorage,
    extract_client_ip,
)
from src.service.tracing import (
    STAGE_OBSERVATION_TYPES,
    ServiceTracer,
    SpanHandle,
    TurnTraceHandle,
    deterministic_trace_id,
)

__all__ = [
    "AVAILABLE_PROFILES",
    "STAGE_OBSERVATION_TYPES",
    "BudgetDecision",
    "CandidateTelemetry",
    "ChatDiagnostics",
    "ChatRequest",
    "ChatResponse",
    "ChatRunCancelResponse",
    "ChatRunCreateResponse",
    "ChatRunManager",
    "ChatStatus",
    "CompaniesResponse",
    "CompanySummary",
    "ConfigValidationError",
    "ContextOverflowInfo",
    "DebugPinVerifyRequest",
    "DebugPinVerifyResponse",
    "DeterministicMockTutorLLM",
    "DocumentOutlineItem",
    "DocumentResponse",
    "EnvNameLiteral",
    "FeedbackRating",
    "FeedbackRequest",
    "FeedbackResponse",
    "FinDartChatOrchestrator",
    "H5EffortLiteral",
    "HealthReadyResponse",
    "HealthResponse",
    "LLMFileConfig",
    "LLMStreamChunk",
    "LatencyBreakdown",
    "ModelCallError",
    "ModelDiscoveryResult",
    "ObservabilityFileConfig",
    "OpenAICompatTutorLLM",
    "PathsFileConfig",
    "RAGFileConfig",
    "RagProfile",
    "RateLimitDecision",
    "RunCapacityError",
    "RunEvent",
    "RunForbiddenError",
    "RunNotFoundError",
    "RunStatus",
    "SSEEvent",
    "SSEEventName",
    "SecurityFileConfig",
    "ServiceFileConfig",
    "ServiceMetaConfig",
    "ServiceSecrets",
    "ServiceSectionConfig",
    "ServiceSettings",
    "ServiceStorage",
    "ServiceTracer",
    "SourceCitation",
    "SpanHandle",
    "SplitDelta",
    "ThinkStreamSplitter",
    "ThinkingMode",
    "ThinkingModeLiteral",
    "ThreadDeleteResponse",
    "ThreadDiagnosticsResponse",
    "ThreadResponse",
    "ThreadTurnRecord",
    "TurnTraceHandle",
    "TutorLLMClient",
    "app",
    "build_tutor_llm",
    "contains_pii",
    "create_app",
    "deterministic_trace_id",
    "extract_client_ip",
    "mask_pii",
    "mask_pii_payload",
    "parse_vllm_context_overflow",
    "validate_runtime_contract",
]

if TYPE_CHECKING:
    from src.service.app import app


def __getattr__(name: str) -> Any:
    """패키지 수준 `app` 접근 시 `src.service.app.app`으로 지연 위임한다."""
    if name == "app":
        from src.service import app as app_module

        return app_module.app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
