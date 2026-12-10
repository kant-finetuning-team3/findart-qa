"""FinDart FastAPI 서비스 입출력·진단·공시원문·피드백·헬스 Pydantic v2 스키마."""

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
FeedbackRating = Literal["up", "down"]
RunStatus = Literal["running", "completed", "failed", "cancelled"]
DocumentStatus = Literal["published", "withdrawn"]
DocumentMutationAction = Literal[
    "created",
    "updated",
    "status_changed",
    "deleted",
    "restored",
    "reset",
]
DocumentUploadFormat = Literal["md", "txt", "pdf"]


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
    diagnostics: ChatDiagnostics | None = None


class DocumentOutlineItem(BaseModel):
    """온디맨드 공시 원문 뷰어용 섹션 목차 항목."""

    section_id: int
    title: str
    level: int = 1
    start_line: int
    end_line: int


class DocumentResponse(BaseModel):
    """온디맨드 공시 원문 조회(GET /api/v1/docs/{document_id}) 응답 스키마."""

    document_id: str
    company: str
    doc_type: str
    title: str
    text: str
    line_count: int
    outline: list[DocumentOutlineItem] = Field(default_factory=list)
    source_references: list[dict[str, Any]] = Field(default_factory=list)
    status: DocumentStatus = "published"
    version: int = 1
    updated_at: str | None = None
    is_custom: bool = False
    is_modified: bool = False
    summary: str | None = None


class DocumentCatalogItem(BaseModel):
    """공시 문서 목록 조회(GET /api/v1/docs) 단일 항목 요약 스키마."""

    document_id: str
    company: str
    doc_type: str
    title: str
    status: DocumentStatus = "published"
    version: int = 1
    updated_at: str | None = None
    is_custom: bool = False
    is_modified: bool = False
    summary: str = ""
    line_count: int = 0
    section_count: int = 0
    sections: list[str] = Field(default_factory=list)


class DocumentIndexMeta(BaseModel):
    """Base+Overlay 공시 코퍼스 색인 상태 및 증분 변경 통계 스키마."""

    corpus_rev: int = 0
    total_docs: int = 0
    published_docs: int = 0
    withdrawn_docs: int = 0
    base_docs: int = 0
    custom_docs: int = 0
    modified_base_docs: int = 0
    max_custom_docs: int = 30
    last_updated_at: str | None = None


class DocumentCatalogResponse(BaseModel):
    """공시 문서 페이징 목록 조회(GET /api/v1/docs) 응답 스키마."""

    items: list[DocumentCatalogItem] = Field(default_factory=list)
    total: int = 0
    offset: int = 0
    limit: int = 20
    companies: list[str] = Field(default_factory=list)
    doc_types: list[str] = Field(default_factory=list)
    index_meta: DocumentIndexMeta = Field(default_factory=DocumentIndexMeta)
    write_enabled: bool = True
    auth_required: bool = False


class DocumentCreateRequest(BaseModel):
    """신규 공시 문서 등록(POST /api/v1/docs) 요청 스키마."""

    document_id: str | None = Field(default=None, max_length=128)
    company: str = Field(..., min_length=1, max_length=120)
    doc_type: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=240)
    text: str = Field(..., min_length=1, max_length=2_000_000)
    status: DocumentStatus = "published"

    @field_validator("document_id", mode="before")
    @classmethod
    def _normalize_optional_doc_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("문서 식별자는 문자열이어야 합니다.")
        cleaned = value.strip()
        return cleaned or None

    @field_validator("company", "doc_type", "title", "text", mode="before")
    @classmethod
    def _strip_required_fields(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("문서 필드는 문자열이어야 합니다.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("필수 문서 필드는 비어 있을 수 없습니다.")
        return cleaned


class DocumentUpdateRequest(BaseModel):
    """공시 문서 수정(PUT /api/v1/docs/{document_id}) 요청 스키마."""

    company: str | None = Field(default=None, max_length=120)
    doc_type: str | None = Field(default=None, max_length=120)
    title: str | None = Field(default=None, max_length=240)
    text: str | None = Field(default=None, max_length=2_000_000)
    status: DocumentStatus | None = None

    @field_validator("company", "doc_type", "title", "text", mode="before")
    @classmethod
    def _strip_optional_fields(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("문서 필드는 문자열이어야 합니다.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("수정할 문서 필드는 비어 있을 수 없습니다.")
        return cleaned


class DocumentStatusRequest(BaseModel):
    """공시 문서 게시/사용 중단 상태 전환(PATCH /api/v1/docs/{document_id}/status) 요청 스키마."""

    status: DocumentStatus


class DocumentMutationResponse(BaseModel):
    """공시 문서 생성·수정·상태 변경·삭제·복원·초기화 응답 스키마."""

    action: DocumentMutationAction
    document_id: str | None = None
    document: DocumentResponse | None = None
    index_meta: DocumentIndexMeta
    message: str | None = None


class DocumentParseResponse(BaseModel):
    """업로드 파일(.md/.txt/.pdf) 파싱(POST /api/v1/docs/parse) 응답 스키마."""

    filename: str
    format: DocumentUploadFormat
    suggested_title: str
    text: str
    char_count: int
    line_count: int
    page_count: int | None = None
    byte_size: int = 0


class CompanySummary(BaseModel):
    """지원 발행사별 보유 공시 요약."""

    company: str
    doc_count: int
    doc_types: list[str] = Field(default_factory=list)


class CompaniesResponse(BaseModel):
    """발행사 목록 조회(GET /api/v1/companies) 응답 스키마."""

    total_companies: int
    total_documents: int
    companies: list[CompanySummary] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    """사용자 👍/👎 피드백 제출 요청 스키마."""

    trace_id: str = Field(..., min_length=1, max_length=128)
    thread_id: str | None = Field(default=None, max_length=128)
    rating: FeedbackRating
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    """피드백 저장 및 Langfuse 점수 내보내기 결과 스키마."""

    ok: bool = True
    feedback_id: int
    trace_id: str
    rating: FeedbackRating
    langfuse_exported: bool = False


class HealthResponse(BaseModel):
    """준비 상태 점검(GET /api/health/ready) 응답 스키마."""

    status: Literal["ready", "not_ready"]
    ready: bool
    default_profile: RagProfile
    available_profiles: list[RagProfile] = Field(default_factory=list)
    document_count: int = 0
    model_version: str = ""
    llm_provider: str = ""
    default_thinking_mode: ThinkingMode = "postthink_b512g"
    tutor_endpoint_host: str | None = None
    langfuse_enabled: bool = False
    pin_required: bool = False
    daily_chat_used: int = 0
    daily_chat_limit: int = 0
    reason: str | None = None


HealthReadyResponse = HealthResponse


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


class DebugPinVerifyRequest(BaseModel):
    """디버그 모드 PIN 확인 요청 스키마."""

    pin: str = ""


class DebugPinVerifyResponse(BaseModel):
    """디버그 모드 PIN 확인 응답 스키마."""

    ok: bool
    pin_required: bool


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
