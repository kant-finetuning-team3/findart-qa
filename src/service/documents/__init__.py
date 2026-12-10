"""FinDart 공시 문서 카탈로그·Base+Overlay 증분 엔진·파일 파싱 도메인 패키지."""

from __future__ import annotations

from src.service.documents.engine import OverlayCorpusEngine
from src.service.documents.exceptions import (
    CustomDocumentLimitError,
    DocumentNotFoundError,
    DocumentOverlayError,
    DocumentParseError,
    UnsupportedDocumentFormatError,
    UploadTooLargeError,
)
from src.service.documents.parser import (
    ParsedUploadedDocument,
    UploadedFormat,
    normalize_newlines,
    parse_uploaded_document,
)
from src.service.documents.retrievers import (
    CompiledOverlayDoc,
    OverlayBM25Assembler,
    OverlayCatalogView,
    OverlayHybridRetriever,
    OverlaySearchSnapshot,
    ResolvedDocumentMeta,
)
from src.service.documents.schemas import (
    CompaniesResponse,
    CompanySummary,
    DocumentCatalogItem,
    DocumentCatalogResponse,
    DocumentCreateRequest,
    DocumentIndexMeta,
    DocumentMutationAction,
    DocumentMutationResponse,
    DocumentOutlineItem,
    DocumentParseResponse,
    DocumentResponse,
    DocumentStatus,
    DocumentStatusRequest,
    DocumentUpdateRequest,
    DocumentUploadFormat,
)
from src.service.documents.service import DocumentService
from src.service.documents.store import (
    OverlayChunkRecord,
    OverlayDocRecord,
    OverlayDocumentStore,
)

__all__ = [
    "CompaniesResponse",
    "CompanySummary",
    "CompiledOverlayDoc",
    "CustomDocumentLimitError",
    "DocumentCatalogItem",
    "DocumentCatalogResponse",
    "DocumentCreateRequest",
    "DocumentIndexMeta",
    "DocumentMutationAction",
    "DocumentMutationResponse",
    "DocumentNotFoundError",
    "DocumentOutlineItem",
    "DocumentOverlayError",
    "DocumentParseError",
    "DocumentParseResponse",
    "DocumentResponse",
    "DocumentService",
    "DocumentStatus",
    "DocumentStatusRequest",
    "DocumentUpdateRequest",
    "DocumentUploadFormat",
    "OverlayBM25Assembler",
    "OverlayCatalogView",
    "OverlayChunkRecord",
    "OverlayCorpusEngine",
    "OverlayDocRecord",
    "OverlayDocumentStore",
    "OverlayHybridRetriever",
    "OverlaySearchSnapshot",
    "ParsedUploadedDocument",
    "ResolvedDocumentMeta",
    "UnsupportedDocumentFormatError",
    "UploadTooLargeError",
    "UploadedFormat",
    "normalize_newlines",
    "parse_uploaded_document",
]
