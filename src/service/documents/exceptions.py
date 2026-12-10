"""공시 문서 Overlay 저장·파싱·검증 도메인 예외 정의 모듈."""

from __future__ import annotations


class DocumentOverlayError(ValueError):
    """공시 문서 Overlay 저장·파싱·검증 도메인 기본 예외."""

    status_code: int = 400
    code: str = "document_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class UploadTooLargeError(DocumentOverlayError):
    """업로드 파일 크기가 허용 상한을 초과했을 때 발생하는 예외(HTTP 413)."""

    status_code = 413
    code = "upload_too_large"


class UnsupportedDocumentFormatError(DocumentOverlayError):
    """허용되지 않은 파일 확장자(.md/.txt/.pdf 외) 업로드 시 발생하는 예외."""

    status_code = 400
    code = "unsupported_format"


class DocumentParseError(DocumentOverlayError):
    """텍스트 디코딩 실패, 손상된 PDF, 페이지 초과 또는 빈 본문일 때 발생하는 예외."""

    status_code = 400
    code = "document_parse_error"


class CustomDocumentLimitError(DocumentOverlayError):
    """신규 공시 문서(is_custom=true) 허용 건수 상한 초과 시 발생하는 예외."""

    status_code = 400
    code = "custom_doc_limit_exceeded"


class DocumentNotFoundError(DocumentOverlayError):
    """대상 logical_doc_id 문서를 Base 및 Overlay에서 찾을 수 없을 때 발생하는 예외."""

    status_code = 404
    code = "document_not_found"


__all__ = [
    "CustomDocumentLimitError",
    "DocumentNotFoundError",
    "DocumentOverlayError",
    "DocumentParseError",
    "UnsupportedDocumentFormatError",
    "UploadTooLargeError",
]
