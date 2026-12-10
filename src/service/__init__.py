"""FinDart 공시 챗봇 FastAPI 서비스 코어 패키지."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.service.app import create_app
from src.service.chat import (
    CandidateTelemetry,
    ChatDiagnostics,
    ChatRequest,
    ChatResponse,
    ChatRunCancelResponse,
    ChatRunCreateResponse,
    ChatRunManager,
    ChatStatus,
    LatencyBreakdown,
    RagProfile,
    RunCapacityError,
    RunEvent,
    RunForbiddenError,
    RunNotFoundError,
    RunStatus,
    RunTerminalInfo,
    SourceCitation,
    SSEEvent,
    SSEEventName,
    ThinkingMode,
)
from src.service.chat.orchestrator import (
    AVAILABLE_PROFILES,
    FinDartChatOrchestrator,
)
from src.service.config import (
    ConfigValidationError,
    EnvNameLiteral,
    H5EffortLiteral,
    LLMFileConfig,
    ObservabilityFileConfig,
    PathsFileConfig,
    RAGFileConfig,
    SecurityFileConfig,
    SecuritySectionConfig,
    ServiceFileConfig,
    ServiceMetaConfig,
    ServiceSecrets,
    ServiceSectionConfig,
    ServiceSettings,
    ThinkingModeLiteral,
    validate_runtime_contract,
)
from src.service.documents import (
    CompaniesResponse,
    CompanySummary,
    DocumentOutlineItem,
    DocumentOverlayError,
    DocumentResponse,
    DocumentService,
)
from src.service.feedback import (
    FeedbackRating,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackService,
)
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
    RateLimitDecision,
    extract_client_ip,
)
from src.service.infra.storage import ServiceStorage
from src.service.infra.tracing import (
    STAGE_OBSERVATION_TYPES,
    ServiceTracer,
    SpanHandle,
    TurnTraceHandle,
    deterministic_trace_id,
)
from src.service.system import (
    DebugPinVerifyRequest,
    DebugPinVerifyResponse,
    HealthReadyResponse,
    HealthResponse,
)
from src.service.threads import (
    ThreadDeleteResponse,
    ThreadDiagnosticsResponse,
    ThreadListResponse,
    ThreadResponse,
    ThreadService,
    ThreadSummaryRecord,
    ThreadTurnRecord,
    hash_session_token,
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
    "DocumentOverlayError",
    "DocumentResponse",
    "DocumentService",
    "EnvNameLiteral",
    "FeedbackRating",
    "FeedbackRequest",
    "FeedbackResponse",
    "FeedbackService",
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
    "RunTerminalInfo",
    "SSEEvent",
    "SSEEventName",
    "SecurityFileConfig",
    "SecuritySectionConfig",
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
    "ThreadListResponse",
    "ThreadResponse",
    "ThreadService",
    "ThreadSummaryRecord",
    "ThreadTurnRecord",
    "TurnTraceHandle",
    "TutorLLMClient",
    "app",
    "build_tutor_llm",
    "contains_pii",
    "create_app",
    "deterministic_trace_id",
    "extract_client_ip",
    "hash_session_token",
    "mask_pii",
    "mask_pii_payload",
    "normalize_openai_error",
    "parse_vllm_context_overflow",
    "trim_last_user_message",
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
