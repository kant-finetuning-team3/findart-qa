"""업로드된 공시 파일(.md/.txt/.pdf) 검증 및 텍스트 추출 파서 모듈."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.service.documents.exceptions import (
    DocumentParseError,
    UnsupportedDocumentFormatError,
    UploadTooLargeError,
)

UploadedFormat = Literal["md", "txt", "pdf"]

_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_ALLOWED_UPLOAD_EXTENSIONS: dict[str, UploadedFormat] = {
    ".md": "md",
    ".txt": "txt",
    ".pdf": "pdf",
}


def normalize_newlines(text: str) -> str:
    """CRLF/CR 줄바꿈을 LF로 정규화한다."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


@dataclass(frozen=True)
class ParsedUploadedDocument:
    """업로드된 .md/.txt/.pdf 파일에서 추출한 공시 초안 결과."""

    filename: str
    format: UploadedFormat
    suggested_title: str
    text: str
    char_count: int
    line_count: int
    page_count: int | None


def parse_uploaded_document(
    filename: str,
    raw_bytes: bytes,
    max_bytes: int = 5_242_880,
    max_pdf_pages: int = 100,
) -> ParsedUploadedDocument:
    """업로드된 .md/.txt/.pdf 바이트를 검증·파싱해 정제된 본문과 메타데이터를 반환한다."""
    if len(raw_bytes) > max_bytes:
        raise UploadTooLargeError(
            f"업로드 파일 크기({len(raw_bytes):,}바이트)가 허용 상한({max_bytes:,}바이트)을 초과했습니다."
        )

    clean_name = (filename or "").strip()
    ext = Path(clean_name).suffix.lower()
    if ext not in _ALLOWED_UPLOAD_EXTENSIONS:
        raise UnsupportedDocumentFormatError(
            f"지원하지 않는 파일 형식입니다({ext or '확장자 없음'}). .md, .txt, .pdf 파일만 지원합니다."
        )
    doc_format = _ALLOWED_UPLOAD_EXTENSIONS[ext]

    page_count: int | None = None
    if doc_format in {"md", "txt"}:
        try:
            decoded = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParseError("UTF-8 인코딩 텍스트 파일만 파싱할 수 있습니다.") from exc
        normalized_text = normalize_newlines(decoded).strip()
    else:
        # pypdf는 PDF 업로드 시점에만 지연 임포트해 코어 기동 비용을 줄인다.
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise DocumentParseError("손상되었거나 읽을 수 없는 PDF 파일입니다.") from exc

        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                raise DocumentParseError("암호화된 PDF 파일은 파싱할 수 없습니다.") from exc
            if not decrypted:
                raise DocumentParseError("암호화된 PDF 파일은 파싱할 수 없습니다.")

        try:
            page_count = len(reader.pages)
        except Exception as exc:
            raise DocumentParseError("PDF 페이지 정보를 읽을 수 없습니다.") from exc

        if page_count <= 0:
            raise DocumentParseError("페이지가 비어 있는 PDF 파일입니다.")
        if page_count > max_pdf_pages:
            raise DocumentParseError(
                f"PDF 페이지 수({page_count}쪽)가 허용 상한({max_pdf_pages}쪽)을 초과했습니다."
            )

        extracted_pages: list[str] = []
        try:
            for page in reader.pages:
                page_text = normalize_newlines(page.extract_text() or "").strip()
                if page_text:
                    extracted_pages.append(page_text)
        except Exception as exc:
            raise DocumentParseError("PDF 텍스트 추출 중 오류가 발생했습니다.") from exc
        normalized_text = "\n\n".join(extracted_pages).strip()

    if not normalized_text:
        raise DocumentParseError("문서에서 추출된 본문 텍스트가 비어 있습니다.")

    # 마크다운 첫 헤더가 있으면 추천 제목으로 우선 사용하고, 없으면 파일명 stem을 사용한다.
    suggested_title = Path(clean_name).stem.strip() or "신규 공시 문서"
    if doc_format == "md":
        for line in normalized_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            match = _MD_HEADING_RE.match(stripped)
            if match and match.group(1).strip():
                suggested_title = match.group(1).strip()[:120]
            break

    return ParsedUploadedDocument(
        filename=clean_name,
        format=doc_format,
        suggested_title=suggested_title,
        text=normalized_text,
        char_count=len(normalized_text),
        line_count=len(normalized_text.splitlines()),
        page_count=page_count,
    )


__all__ = [
    "ParsedUploadedDocument",
    "UploadedFormat",
    "normalize_newlines",
    "parse_uploaded_document",
]
