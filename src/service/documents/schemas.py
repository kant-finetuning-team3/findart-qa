"""공시 문서 카탈로그·원문·CRUD·업로드 파싱 및 발행사 집계 Pydantic v2 스키마."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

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


__all__ = [
    "CompaniesResponse",
    "CompanySummary",
    "DocumentCatalogItem",
    "DocumentCatalogResponse",
    "DocumentCreateRequest",
    "DocumentIndexMeta",
    "DocumentMutationAction",
    "DocumentMutationResponse",
    "DocumentOutlineItem",
    "DocumentParseResponse",
    "DocumentResponse",
    "DocumentStatus",
    "DocumentStatusRequest",
    "DocumentUpdateRequest",
    "DocumentUploadFormat",
]
