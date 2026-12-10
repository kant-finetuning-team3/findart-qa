"""채팅·스트리밍·인용·메모리·검색·사후 근거 귀속·Resumable Run 도메인 패키지."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from src.service.chat.events import (
    RunEvent,
    RunTerminalInfo,
    SSEEvent,
    SSEEventName,
)
from src.service.chat.schemas import (
    CandidateTelemetry,
    ChatDiagnostics,
    ChatRequest,
    ChatResponse,
    ChatRunCancelResponse,
    ChatRunCreateResponse,
    ChatStatus,
    ClarificationOption,
    LatencyBreakdown,
    QueryNotice,
    QueryNoticeKind,
    RagProfile,
    RunStatus,
    SourceCitation,
    ThinkingMode,
)

if TYPE_CHECKING:
    from src.service.chat.attribution import (
        attribute_sources_to_answer,
        enrich_short_no_evidence_answer,
        finalize_answer_attribution,
        is_no_evidence_answer,
    )
    from src.service.chat.citation import build_sources_from_contexts
    from src.service.chat.memory import (
        format_clarify_message,
        format_standalone_query,
        record_bm25_turn_memory,
        sanitize_slot_state_for_snapshot,
        tracked_slots_snapshot,
        update_multiturn_memory,
    )
    from src.service.chat.orchestrator import AVAILABLE_PROFILES, FinDartChatOrchestrator
    from src.service.chat.retrieval import (
        RetrievalStageResult,
        build_chat_diagnostics,
        build_default_rag_cfg,
        load_prepared_documents,
        record_retrieval_trace,
        run_retrieval,
    )
    from src.service.chat.run_manager import (
        ChatRunManager,
        EventStreamFactory,
        RunCapacityError,
        RunEventItem,
        RunForbiddenError,
        RunNotFoundError,
        TerminalCallback,
    )

# 리프 모듈(events, schemas) 독립 import 시 상위 모듈(orchestrator, run_manager 등)이
# 선행 로드되지 않도록 하위 구현 심볼은 __getattr__로 지연 해석한다.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AVAILABLE_PROFILES": ("src.service.chat.orchestrator", "AVAILABLE_PROFILES"),
    "ChatRunManager": ("src.service.chat.run_manager", "ChatRunManager"),
    "EventStreamFactory": ("src.service.chat.run_manager", "EventStreamFactory"),
    "FinDartChatOrchestrator": ("src.service.chat.orchestrator", "FinDartChatOrchestrator"),
    "RetrievalStageResult": ("src.service.chat.retrieval", "RetrievalStageResult"),
    "RunCapacityError": ("src.service.chat.run_manager", "RunCapacityError"),
    "RunEventItem": ("src.service.chat.run_manager", "RunEventItem"),
    "RunForbiddenError": ("src.service.chat.run_manager", "RunForbiddenError"),
    "RunNotFoundError": ("src.service.chat.run_manager", "RunNotFoundError"),
    "TerminalCallback": ("src.service.chat.run_manager", "TerminalCallback"),
    "attribute_sources_to_answer": (
        "src.service.chat.attribution",
        "attribute_sources_to_answer",
    ),
    "build_chat_diagnostics": ("src.service.chat.retrieval", "build_chat_diagnostics"),
    "build_default_rag_cfg": ("src.service.chat.retrieval", "build_default_rag_cfg"),
    "build_sources_from_contexts": (
        "src.service.chat.citation",
        "build_sources_from_contexts",
    ),
    "enrich_short_no_evidence_answer": (
        "src.service.chat.attribution",
        "enrich_short_no_evidence_answer",
    ),
    "finalize_answer_attribution": (
        "src.service.chat.attribution",
        "finalize_answer_attribution",
    ),
    "format_clarify_message": ("src.service.chat.memory", "format_clarify_message"),
    "format_standalone_query": ("src.service.chat.memory", "format_standalone_query"),
    "is_no_evidence_answer": ("src.service.chat.attribution", "is_no_evidence_answer"),
    "load_prepared_documents": ("src.service.chat.retrieval", "load_prepared_documents"),
    "record_bm25_turn_memory": ("src.service.chat.memory", "record_bm25_turn_memory"),
    "record_retrieval_trace": ("src.service.chat.retrieval", "record_retrieval_trace"),
    "run_retrieval": ("src.service.chat.retrieval", "run_retrieval"),
    "sanitize_slot_state_for_snapshot": (
        "src.service.chat.memory",
        "sanitize_slot_state_for_snapshot",
    ),
    "tracked_slots_snapshot": ("src.service.chat.memory", "tracked_slots_snapshot"),
    "update_multiturn_memory": ("src.service.chat.memory", "update_multiturn_memory"),
}

__all__ = [
    "AVAILABLE_PROFILES",
    "CandidateTelemetry",
    "ChatDiagnostics",
    "ChatRequest",
    "ChatResponse",
    "ChatRunCancelResponse",
    "ChatRunCreateResponse",
    "ChatRunManager",
    "ChatStatus",
    "ClarificationOption",
    "EventStreamFactory",
    "FinDartChatOrchestrator",
    "LatencyBreakdown",
    "QueryNotice",
    "QueryNoticeKind",
    "RagProfile",
    "RetrievalStageResult",
    "RunCapacityError",
    "RunEvent",
    "RunEventItem",
    "RunForbiddenError",
    "RunNotFoundError",
    "RunStatus",
    "RunTerminalInfo",
    "SSEEvent",
    "SSEEventName",
    "SourceCitation",
    "TerminalCallback",
    "ThinkingMode",
    "attribute_sources_to_answer",
    "build_chat_diagnostics",
    "build_default_rag_cfg",
    "build_sources_from_contexts",
    "enrich_short_no_evidence_answer",
    "finalize_answer_attribution",
    "format_clarify_message",
    "format_standalone_query",
    "is_no_evidence_answer",
    "load_prepared_documents",
    "record_bm25_turn_memory",
    "record_retrieval_trace",
    "run_retrieval",
    "sanitize_slot_state_for_snapshot",
    "tracked_slots_snapshot",
    "update_multiturn_memory",
]


def __getattr__(name: str) -> Any:
    """패키지 수준의 상위 채팅 심볼을 필요 시점에 지연 임포트한다."""
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        return getattr(importlib.import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
