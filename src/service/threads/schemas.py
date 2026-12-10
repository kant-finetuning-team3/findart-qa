"""익명 세션 스레드·턴·온디맨드 진단 도메인 Pydantic v2 스키마."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.service.chat.schemas import (
    ChatDiagnostics,
    ChatStatus,
    ClarificationOption,
    QueryNotice,
    RagProfile,
    SourceCitation,
)
from src.service.feedback.schemas import FeedbackRating


class ThreadSummaryRecord(BaseModel):
    """세션별 스레드 목록 조회(GET /api/v1/threads)에 노출되는 경량 스레드 요약 레코드."""

    thread_id: str
    title: str = ""
    turn_count: int = 0
    has_running_turn: bool = False
    created_at: str
    updated_at: str
    expires_at: str


class ThreadListResponse(BaseModel):
    """세션 소유 스레드 목록 조회(GET /api/v1/threads) 응답 스키마."""

    threads: list[ThreadSummaryRecord] = Field(default_factory=list)


class ThreadTurnRecord(BaseModel):
    """스레드 조회 API에 노출되는 단일 턴 요약 레코드."""

    turn_id: str = ""
    turn_index: int
    question: str
    answer: str = ""
    status: ChatStatus = "sufficient"
    run_id: str | None = None
    running: bool = False
    cancelled: bool = False
    trace_id: str = ""
    profile: RagProfile = "adaptive_crag"
    sources: list[SourceCitation] = Field(default_factory=list)
    model_version: str | None = None
    latency_ms: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    feedback_rating: FeedbackRating | None = None
    query_notice: QueryNotice | None = None
    clarification_options: list[ClarificationOption] = Field(default_factory=list)
    created_at: str


class ThreadResponse(BaseModel):
    """스레드 상태 조회(GET /api/v1/threads/{thread_id}) 응답 스키마."""

    thread_id: str
    title: str = ""
    slot_state: dict[str, Any] = Field(default_factory=dict)
    turn_history: list[dict[str, Any]] = Field(default_factory=list)
    turn_summaries: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[ThreadTurnRecord] = Field(default_factory=list)
    created_at: str
    updated_at: str
    expires_at: str


class ThreadDeleteResponse(BaseModel):
    """스레드 삭제(DELETE /api/v1/threads/{thread_id}) 응답 스키마."""

    deleted: bool
    thread_id: str


class ThreadDiagnosticsResponse(BaseModel):
    """스레드별 저장된 턴 진단 정보 조회(GET /api/v1/threads/{thread_id}/diagnostics) 응답 스키마."""

    thread_id: str
    diagnostics_by_trace: dict[str, ChatDiagnostics] = Field(default_factory=dict)
    updated_at: str
    expires_at: str


__all__ = [
    "ThreadDeleteResponse",
    "ThreadDiagnosticsResponse",
    "ThreadListResponse",
    "ThreadResponse",
    "ThreadSummaryRecord",
    "ThreadTurnRecord",
]
