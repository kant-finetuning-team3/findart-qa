"""공시 문서 카탈로그 조회·증분 CRUD·파일 파싱 및 발행사 집계 HTTP 라우터 모듈."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, status

from src.service.dependencies import (
    DocumentServiceDep,
    DocumentWriteGuardDep,
    SettingsDep,
    read_bounded_upload,
)
from src.service.documents.schemas import (
    CompaniesResponse,
    DocumentCatalogResponse,
    DocumentCreateRequest,
    DocumentMutationResponse,
    DocumentParseResponse,
    DocumentResponse,
    DocumentStatusRequest,
    DocumentUpdateRequest,
)

router = APIRouter(tags=["documents"])


@router.get("/api/v1/docs", response_model=DocumentCatalogResponse)
async def list_documents(
    document_service: DocumentServiceDep,
    company: str | None = Query(default=None, max_length=120),
    doc_type: str | None = Query(default=None, max_length=120),
    q: str | None = Query(default=None, max_length=200),
    status_filter: Literal["published", "withdrawn", "all"] | None = Query(
        default=None,
        alias="status",
    ),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
) -> DocumentCatalogResponse:
    """공개 공시 문서 목록을 발행사·공시유형·키워드·상태 필터와 페이지네이션으로 조회한다."""
    return document_service.list_documents(
        company=company,
        doc_type=doc_type,
        q=q,
        status=status_filter,
        offset=offset,
        limit=limit,
    )


@router.post(
    "/api/v1/docs",
    response_model=DocumentMutationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_document(
    payload: DocumentCreateRequest,
    _guard: DocumentWriteGuardDep,
    document_service: DocumentServiceDep,
) -> DocumentMutationResponse:
    """점검 모드 인증 후 신규 공시 문서를 단건 증분 임베딩·등록한다."""
    return await document_service.create_document(payload)


@router.post("/api/v1/docs/parse", response_model=DocumentParseResponse)
async def parse_document_upload(
    request: Request,
    _guard: DocumentWriteGuardDep,
    document_service: DocumentServiceDep,
    settings: SettingsDep,
) -> DocumentParseResponse:
    """점검 모드 인증 후 업로드된 .md/.txt/.pdf 파일을 용량 사전·스트리밍 검사로 안전하게 파싱한다."""
    filename, raw_bytes = await read_bounded_upload(
        request,
        settings.documents.max_upload_bytes,
    )
    return await document_service.parse_uploaded_document(filename, raw_bytes)


@router.post("/api/v1/docs/reset", response_model=DocumentMutationResponse)
async def reset_documents(
    _guard: DocumentWriteGuardDep,
    document_service: DocumentServiceDep,
) -> DocumentMutationResponse:
    """점검 모드 인증 후 모든 Overlay 변경 내역을 초기화하고 기본 공시로 원복한다."""
    return await document_service.reset_documents()


@router.get("/api/v1/docs/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    document_service: DocumentServiceDep,
) -> DocumentResponse:
    """온디맨드 공시 원문 마크다운·메타데이터·섹션 목차를 조회한다."""
    doc = document_service.get_document(document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="공시 문서를 찾을 수 없습니다.",
        )
    return doc


@router.put("/api/v1/docs/{document_id}", response_model=DocumentMutationResponse)
async def update_document(
    document_id: str,
    payload: DocumentUpdateRequest,
    _guard: DocumentWriteGuardDep,
    document_service: DocumentServiceDep,
) -> DocumentMutationResponse:
    """점검 모드 인증 후 기존 공시(Base ID 유지) 또는 신규 공시 본문·메타를 증분 수정한다."""
    return await document_service.update_document(document_id, payload)


@router.patch(
    "/api/v1/docs/{document_id}/status",
    response_model=DocumentMutationResponse,
)
async def set_document_status(
    document_id: str,
    payload: DocumentStatusRequest,
    _guard: DocumentWriteGuardDep,
    document_service: DocumentServiceDep,
) -> DocumentMutationResponse:
    """점검 모드 인증 후 공시 문서의 게시/사용 중단 상태를 즉시 전환한다."""
    return await document_service.set_document_status(document_id, payload.status)


@router.delete("/api/v1/docs/{document_id}", response_model=DocumentMutationResponse)
async def delete_or_restore_document(
    document_id: str,
    _guard: DocumentWriteGuardDep,
    document_service: DocumentServiceDep,
) -> DocumentMutationResponse:
    """점검 모드 인증 후 신규 문서는 영구 삭제하고 수정·중단된 기본 공시는 원본으로 복원한다."""
    return await document_service.delete_or_restore_document(document_id)


@router.get("/api/v1/companies", response_model=CompaniesResponse)
async def list_companies(
    document_service: DocumentServiceDep,
) -> CompaniesResponse:
    """색인된 발행사 목록과 공시 유형별 건수를 반환한다."""
    return document_service.list_companies()


__all__ = ["router"]
