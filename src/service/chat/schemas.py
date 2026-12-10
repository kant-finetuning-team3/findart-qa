"""채팅·스트리밍·진단·Resumable Run 도메인 Pydantic v2 스키마."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ChatStatus = Literal[
    "sufficient",
    "general",
    "clarify",
    "evidence_insufficient",
    "model_call_failed",
    "blocked",
]
RagProfile = Literal["adaptive_crag", "hybrid_no_luna", "bm25_top3"]
ThinkingMode = Literal[
    "postthink_b512g",
    "adaptive_postthink",
    "b512g",
    "p0lock",
    "endpoint_default",
]
RunStatus = Literal["running", "completed", "failed", "cancelled"]


class ChatRequest(BaseModel):
    """단일 턴 채팅 및 스트리밍 요청 스키마."""

    question: str = Field(..., min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, max_length=128)
    retry_turn_id: str | None = Field(default=None, max_length=128)
    profile: RagProfile | None = None
    thinking_mode: ThinkingMode | None = None
    include_diagnostics: bool = False
    include_thinking: bool = False

    @field_validator("question", mode="before")
    @classmethod
    def _strip_and_validate_question(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("질문은 문자열이어야 합니다.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("질문은 비어 있을 수 없습니다.")
        return cleaned

    @field_validator("thread_id", "retry_turn_id", mode="before")
    @classmethod
    def _normalize_optional_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("식별자 필드는 문자열이어야 합니다.")
        cleaned = value.strip()
        return cleaned or None


class SourceCitation(BaseModel):
    """답변 근거 공시 출처 및 발췌 메타데이터 스키마."""

    source_id: str | None = None
    rank: int | None = None
    document_id: str
    company: str
    doc_type: str
    title: str
    excerpt: str
    line_span: list[int] = Field(default_factory=list)
    score: float | None = None
    excerpt_index: int | None = None
    excerpt_label: str | None = None


QueryNoticeKind = Literal["corrected", "inherited", "info"]


class QueryNotice(BaseModel):
    """질의 오타 교정·문맥 상속·보류 질문 재개 사실을 본문과 분리해 전달하는 안내 스키마."""

    kind: QueryNoticeKind
    text: str
    original_text: str | None = None
    resolved_label: str | None = None


class ClarificationOption(BaseModel):
    """되묻기·미보유 기업 안내 시 원클릭으로 선택 가능한 후보 선택지 스키마."""

    label: str
    value: str
    description: str | None = None


class CandidateTelemetry(BaseModel):
    """디버그 패널에 노출되는 검색 후보 순위·점수 요약."""

    rank: int
    document_id: str
    company: str = ""
    doc_type: str = ""
    title: str = ""
    rrf_score: float | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    selected: bool = False


class LatencyBreakdown(BaseModel):
    """단계별 처리 지연 시간(ms) 분해 정보."""

    total_ms: float = 0.0
    routing_ms: float | None = None
    retrieval_ms: float | None = None
    luna_ms: float | None = None
    ttft_ms: float | None = None
    generation_ms: float | None = None


class ChatDiagnostics(BaseModel):
    """디버그/인스펙터 모드에서 노출되는 라우팅·검색·CRAG·생성 진단 정보."""

    profile: RagProfile
    routing_action: str | None = None
    tracked_slots: dict[str, Any] = Field(default_factory=dict)
    standalone_query: str | None = None
    candidates: list[CandidateTelemetry] = Field(default_factory=list)
    margin_gap: float | None = None
    adaptive_skip: bool | None = None
    crag_action: str | None = None
    hop_count: int = 0
    fallback_used: bool = False
    fallback_reason: str | None = None
    model_version: str | None = None
    thinking_mode_requested: str | None = None
    effective_thinking_mode: str | None = None
    thinking_fallback_reason: str | None = None
    max_tokens_clamped: bool = False
    effective_max_tokens: int | None = None
    cold_start_retries: int = 0
    latency_breakdown: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    thinking_text: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    trace_id: str | None = None
    langfuse_trace_url: str | None = None


class ChatResponse(BaseModel):
    """docs/architecture.md 계약을 준수하는 최종 채팅 응답 페이로드."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    model_version: str
    latency_ms: float
    trace_id: str
    status: ChatStatus
    thread_id: str
    profile: RagProfile = "adaptive_crag"
    langfuse_trace_url: str | None = None
    thinking: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    query_notice: QueryNotice | None = None
    clarification_options: list[ClarificationOption] = Field(default_factory=list)
    diagnostics: ChatDiagnostics | None = None


class ChatRunCreateResponse(BaseModel):
    """백그라운드 Resumable Run 생성(POST /api/v1/chat/runs) 응답 스키마."""

    run_id: str
    run_token: str
    thread_id: str
    turn_id: str | None = None
    status: RunStatus
    created_at: str


class ChatRunCancelResponse(BaseModel):
    """백그라운드 Resumable Run 중단(POST /api/v1/chat/runs/{run_id}/cancel) 응답 스키마."""

    run_id: str
    status: RunStatus
    cancelled: bool


__all__ = [
    "CandidateTelemetry",
    "ChatDiagnostics",
    "ChatRequest",
    "ChatResponse",
    "ChatRunCancelResponse",
    "ChatRunCreateResponse",
    "ChatStatus",
    "ClarificationOption",
    "LatencyBreakdown",
    "QueryNotice",
    "QueryNoticeKind",
    "RagProfile",
    "RunStatus",
    "SourceCitation",
    "ThinkingMode",
]
