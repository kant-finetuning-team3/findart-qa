"""Base 불변 + SQLite WAL Overlay 단건 증분 재임베딩 문서 저장소·검색 엔진 및 파일 파싱 모듈."""

from __future__ import annotations

import io
import json
import math
import re
import sqlite3
import threading
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import numpy as np

from src.evaluation.io import require, text_hash
from src.evaluation.reporting import is_stripped_header_artifact
from src.rag.bm25 import (
    DEFAULT_RETRIEVE_K,
    DEFAULT_TOP1_MAX_CHARS,
    DEFAULT_TOP3_MAX_CHARS,
    DEFAULT_TOP3_SHARES,
    PRESET_TOP1_P0,
    PRESET_TOP3_MULTIDOC,
    SUPPORTED_PRESETS,
    BM25RetrieverAssembler,
)
from src.rag.crag.chunking import Chunk, build_chunks
from src.rag.crag.encoders import DenseEncoder
from src.rag.crag.hybrid_retriever import DocCandidate, HybridContextualRetriever
from src.rag.crag.precision_graph import PrecisionSpanWorkflow, PrecisionToolClient
from src.rag.crag.semantic_indexer import (
    DocumentSemanticTag,
    SemanticStructureDB,
    deterministic_fallback_tag,
)
from src.rag.crag.structure_db import (
    ACRONYM_RE,
    VERIFIED_ALIASES,
    FilingStructure,
    StructureCatalog,
    keyboard_similarity,
    tokenize_hybrid_lexical,
)
from src.rag.parsing import (
    allocate_char_budgets,
    detect_filter_company,
    focus_table_preserving_excerpt,
    tokenize_korean_bigram,
)

DocumentStatus = Literal["published", "withdrawn"]
UploadedFormat = Literal["md", "txt", "pdf"]

_CODE_RE = re.compile(r"(?:회사코드|종목코드|기업코드|법인코드)[*\s:：|]*(\d{6})(?!\d)")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_ALLOWED_UPLOAD_EXTENSIONS: dict[str, UploadedFormat] = {
    ".md": "md",
    ".txt": "txt",
    ".pdf": "pdf",
}
_MULTIDOC_USER_GUIDE = (
    "다음은 질문과 관련해 검색된 상위 후보 공시 문서들입니다. "
    "질문의 대상 회사·항목과 일치하는 후보 문서만 근거로 삼아 답하고, "
    "근거가 없으면 문서에 근거가 없다고 답하세요."
)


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


def _utc_now_iso() -> str:
    """현재 UTC 시각을 ISO-8601 문자열로 반환한다."""
    return datetime.now(UTC).isoformat()


def _normalize_newlines(text: str) -> str:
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
        normalized_text = _normalize_newlines(decoded).strip()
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
                page_text = _normalize_newlines(page.extract_text() or "").strip()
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


@dataclass(frozen=True)
class OverlayDocRecord:
    """SQLite `overlay_docs` 테이블에 영속화되는 단일 Overlay 공시 문서 레코드."""

    logical_doc_id: str
    is_custom: bool
    status: DocumentStatus
    company: str
    doc_type: str
    title: str
    text: str
    content_hash: str
    version: int
    updated_at: str
    source_references: tuple[dict[str, Any], ...]

    def to_corpus_doc(self) -> dict[str, Any]:
        """RAG 파싱·검색기 호환 공시 딕셔너리 포맷으로 변환한다."""
        return {
            "document_id": self.logical_doc_id,
            "text": self.text,
            "source_references": [dict(ref) for ref in self.source_references],
        }


@dataclass(frozen=True)
class OverlayChunkRecord:
    """SQLite `overlay_chunks` 테이블에 영속화되는 청크 및 임베딩 벡터 레코드."""

    logical_doc_id: str
    chunk_idx: int
    kind: str
    start_line: int
    end_line: int
    anchor_line: int
    section_id: int
    table_id: int | None
    contextual_text: str
    embedding_blob: bytes | None
    embedding_dim: int

    def to_chunk_json(self) -> str:
        """청크 메타데이터를 JSON 문자열로 직렬화한다."""
        return json.dumps(
            {
                "kind": self.kind,
                "start_line": self.start_line,
                "end_line": self.end_line,
                "anchor_line": self.anchor_line,
                "section_id": self.section_id,
                "table_id": self.table_id,
                "contextual_text": self.contextual_text,
            },
            ensure_ascii=False,
        )

    def to_chunk(self, *, chunk_id: int, doc_idx: int) -> Chunk:
        """검색기용 불변 Chunk 데이터클래스로 복원한다."""
        return Chunk(
            chunk_id=chunk_id,
            doc_idx=doc_idx,
            document_id=self.logical_doc_id,
            kind=self.kind,
            start_line=self.start_line,
            end_line=self.end_line,
            anchor_line=self.anchor_line,
            section_id=self.section_id,
            table_id=self.table_id,
            contextual_text=self.contextual_text,
        )

    @classmethod
    def from_row(
        cls,
        *,
        logical_doc_id: str,
        chunk_idx: int,
        chunk_json: str,
        embedding_blob: bytes | None,
        embedding_dim: int,
    ) -> OverlayChunkRecord:
        """SQLite 행에서 OverlayChunkRecord를 복원한다."""
        payload = json.loads(chunk_json)
        blob = bytes(embedding_blob) if embedding_blob is not None else None
        return cls(
            logical_doc_id=logical_doc_id,
            chunk_idx=int(chunk_idx),
            kind=str(payload["kind"]),
            start_line=int(payload["start_line"]),
            end_line=int(payload["end_line"]),
            anchor_line=int(payload["anchor_line"]),
            section_id=int(payload["section_id"]),
            table_id=(int(payload["table_id"]) if payload.get("table_id") is not None else None),
            contextual_text=str(payload["contextual_text"]),
            embedding_blob=blob,
            embedding_dim=int(embedding_dim or 0),
        )


class OverlayDocumentStore:
    """SQLite WAL 기반 Overlay 공시 문서·청크 임베딩·corpus_rev 영속 저장소."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        """WAL 모드 설정 및 overlay_docs·overlay_chunks·overlay_meta 테이블을 생성한다."""
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA foreign_keys=ON")
            with self._conn:
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS overlay_docs (
                        logical_doc_id TEXT PRIMARY KEY,
                        is_custom INTEGER NOT NULL,
                        status TEXT NOT NULL CHECK(status IN ('published', 'withdrawn')),
                        company TEXT NOT NULL,
                        doc_type TEXT NOT NULL,
                        title TEXT NOT NULL,
                        text TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1,
                        updated_at TEXT NOT NULL,
                        source_references_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS overlay_chunks (
                        logical_doc_id TEXT NOT NULL,
                        chunk_idx INTEGER NOT NULL,
                        chunk_json TEXT NOT NULL,
                        embedding_blob BLOB,
                        embedding_dim INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (logical_doc_id, chunk_idx),
                        FOREIGN KEY (logical_doc_id)
                            REFERENCES overlay_docs(logical_doc_id)
                            ON DELETE CASCADE
                    );
                    CREATE TABLE IF NOT EXISTS overlay_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    """
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO overlay_meta(key, value) VALUES ('corpus_rev', '0')"
                )

    def _row_to_doc(self, row: sqlite3.Row) -> OverlayDocRecord:
        refs_raw = json.loads(str(row["source_references_json"] or "[]"))
        refs = tuple(dict(r) for r in refs_raw if isinstance(r, dict))
        status_raw = str(row["status"])
        status: DocumentStatus = "withdrawn" if status_raw == "withdrawn" else "published"
        return OverlayDocRecord(
            logical_doc_id=str(row["logical_doc_id"]),
            is_custom=bool(row["is_custom"]),
            status=status,
            company=str(row["company"]),
            doc_type=str(row["doc_type"]),
            title=str(row["title"]),
            text=str(row["text"]),
            content_hash=str(row["content_hash"]),
            version=int(row["version"]),
            updated_at=str(row["updated_at"]),
            source_references=refs,
        )

    def _bump_rev_locked(self) -> int:
        """트랜잭션 내부에서 corpus_rev를 1 단조 증가시키고 새 값을 반환한다."""
        row = self._conn.execute(
            "SELECT value FROM overlay_meta WHERE key = 'corpus_rev'"
        ).fetchone()
        current = int(row["value"]) if row is not None else 0
        next_rev = current + 1
        self._conn.execute(
            "INSERT INTO overlay_meta(key, value) VALUES ('corpus_rev', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(next_rev),),
        )
        return next_rev

    def get_corpus_rev(self) -> int:
        """현재 단조 증가 코퍼스 리비전(corpus_rev)을 반환한다."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM overlay_meta WHERE key = 'corpus_rev'"
            ).fetchone()
            return int(row["value"]) if row is not None else 0

    def list_docs(self) -> list[OverlayDocRecord]:
        """저장된 모든 Overlay 문서 레코드를 logical_doc_id 오름차순으로 반환한다."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT logical_doc_id, is_custom, status, company, doc_type, title, text, "
                "content_hash, version, updated_at, source_references_json "
                "FROM overlay_docs ORDER BY logical_doc_id"
            ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def get_doc(self, logical_doc_id: str) -> OverlayDocRecord | None:
        """지정 logical_doc_id의 Overlay 문서 레코드를 조회한다."""
        with self._lock:
            row = self._conn.execute(
                "SELECT logical_doc_id, is_custom, status, company, doc_type, title, text, "
                "content_hash, version, updated_at, source_references_json "
                "FROM overlay_docs WHERE logical_doc_id = ?",
                (logical_doc_id,),
            ).fetchone()
            return self._row_to_doc(row) if row is not None else None

    def count_custom_docs(self) -> int:
        """신규 등록된 사용자 정의(is_custom=1) 공시 문서 건수를 반환한다."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM overlay_docs WHERE is_custom = 1"
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def load_chunks(self, logical_doc_id: str) -> list[OverlayChunkRecord]:
        """지정 Overlay 문서의 청크·임베딩 레코드 목록을 chunk_idx 순으로 반환한다."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT logical_doc_id, chunk_idx, chunk_json, embedding_blob, embedding_dim "
                "FROM overlay_chunks WHERE logical_doc_id = ? ORDER BY chunk_idx",
                (logical_doc_id,),
            ).fetchall()
            return [
                OverlayChunkRecord.from_row(
                    logical_doc_id=str(r["logical_doc_id"]),
                    chunk_idx=int(r["chunk_idx"]),
                    chunk_json=str(r["chunk_json"]),
                    embedding_blob=r["embedding_blob"],
                    embedding_dim=int(r["embedding_dim"]),
                )
                for r in rows
            ]

    def load_all_chunks(self) -> dict[str, list[OverlayChunkRecord]]:
        """모든 Overlay 문서의 청크·임베딩 레코드를 logical_doc_id별로 묶어 반환한다."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT logical_doc_id, chunk_idx, chunk_json, embedding_blob, embedding_dim "
                "FROM overlay_chunks ORDER BY logical_doc_id, chunk_idx"
            ).fetchall()
            grouped: dict[str, list[OverlayChunkRecord]] = defaultdict(list)
            for r in rows:
                did = str(r["logical_doc_id"])
                grouped[did].append(
                    OverlayChunkRecord.from_row(
                        logical_doc_id=did,
                        chunk_idx=int(r["chunk_idx"]),
                        chunk_json=str(r["chunk_json"]),
                        embedding_blob=r["embedding_blob"],
                        embedding_dim=int(r["embedding_dim"]),
                    )
                )
            return dict(grouped)

    def upsert_doc(
        self,
        record: OverlayDocRecord,
        chunks: Sequence[OverlayChunkRecord],
        *,
        bump_rev: bool = True,
    ) -> int:
        """단일 Overlay 문서와 증분 청크·임베딩을 원자적으로 저장하고 새 corpus_rev를 반환한다."""
        refs_json = json.dumps(list(record.source_references), ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO overlay_docs(
                    logical_doc_id, is_custom, status, company, doc_type, title, text,
                    content_hash, version, updated_at, source_references_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(logical_doc_id) DO UPDATE SET
                    is_custom = excluded.is_custom,
                    status = excluded.status,
                    company = excluded.company,
                    doc_type = excluded.doc_type,
                    title = excluded.title,
                    text = excluded.text,
                    content_hash = excluded.content_hash,
                    version = excluded.version,
                    updated_at = excluded.updated_at,
                    source_references_json = excluded.source_references_json
                """,
                (
                    record.logical_doc_id,
                    1 if record.is_custom else 0,
                    record.status,
                    record.company,
                    record.doc_type,
                    record.title,
                    record.text,
                    record.content_hash,
                    int(record.version),
                    record.updated_at,
                    refs_json,
                ),
            )
            self._conn.execute(
                "DELETE FROM overlay_chunks WHERE logical_doc_id = ?",
                (record.logical_doc_id,),
            )
            if chunks:
                self._conn.executemany(
                    "INSERT INTO overlay_chunks("
                    "logical_doc_id, chunk_idx, chunk_json, embedding_blob, embedding_dim"
                    ") VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            record.logical_doc_id,
                            int(ch.chunk_idx),
                            ch.to_chunk_json(),
                            sqlite3.Binary(ch.embedding_blob)
                            if ch.embedding_blob is not None
                            else None,
                            int(ch.embedding_dim),
                        )
                        for ch in chunks
                    ],
                )
            return self._bump_rev_locked() if bump_rev else self.get_corpus_rev()

    def replace_chunks(
        self,
        logical_doc_id: str,
        chunks: Sequence[OverlayChunkRecord],
    ) -> None:
        """차원 불일치 재임베딩 시 문서 버전 변경 없이 청크·임베딩 행만 교체 저장한다."""
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM overlay_chunks WHERE logical_doc_id = ?",
                (logical_doc_id,),
            )
            if chunks:
                self._conn.executemany(
                    "INSERT INTO overlay_chunks("
                    "logical_doc_id, chunk_idx, chunk_json, embedding_blob, embedding_dim"
                    ") VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            logical_doc_id,
                            int(ch.chunk_idx),
                            ch.to_chunk_json(),
                            sqlite3.Binary(ch.embedding_blob)
                            if ch.embedding_blob is not None
                            else None,
                            int(ch.embedding_dim),
                        )
                        for ch in chunks
                    ],
                )

    def delete_doc(self, logical_doc_id: str) -> tuple[bool, int]:
        """지정 Overlay 문서와 연결 청크를 삭제하고 삭제 시 corpus_rev를 증가시킨다."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM overlay_docs WHERE logical_doc_id = ?",
                (logical_doc_id,),
            )
            deleted = cur.rowcount > 0
            rev = self._bump_rev_locked() if deleted else self.get_corpus_rev()
            return deleted, rev

    def reset_all(self) -> int:
        """모든 Overlay 문서·청크를 비우고 Base 905건 원복 후 corpus_rev를 증가시킨다."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM overlay_chunks")
            self._conn.execute("DELETE FROM overlay_docs")
            return self._bump_rev_locked()

    def close(self) -> None:
        """SQLite 연결을 안전하게 닫는다."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True)
class ResolvedDocumentMeta:
    """Base와 Overlay를 합산해 API·목록·원문 조회에 노출하는 정규화 문서 메타데이터."""

    document_id: str
    company: str
    doc_type: str
    title: str
    text: str
    status: DocumentStatus
    version: int
    updated_at: str | None
    is_custom: bool
    is_modified: bool
    summary: str
    line_count: int
    source_references: tuple[dict[str, Any], ...]
    filing: FilingStructure


class _SingleDocSemanticView:
    """단일 Overlay 문서 청킹 시 _format_context_header에 전달할 경량 시맨틱 뷰."""

    def __init__(self, document_id: str, tag: DocumentSemanticTag) -> None:
        self.doc_tags: dict[str, DocumentSemanticTag] = {document_id: tag}
        self.table_summary_map: dict[tuple[str, int], str] = {
            (document_id, tt.table_id): tt.table_summary for tt in tag.table_tags
        }


@dataclass(frozen=True)
class _CompiledOverlayDoc:
    """단건 파싱·청킹·임베딩·토큰화가 완료된 인메모리 Overlay 문서 산출물."""

    record: OverlayDocRecord
    corpus_doc: dict[str, Any]
    filing: FilingStructure
    semantic_tag: DocumentSemanticTag
    chunk_records: tuple[OverlayChunkRecord, ...]
    chunk_vectors: np.ndarray | None
    bm25_tf: Counter[str]
    bm25_len: int
    codes: frozenset[str]
    acronyms: frozenset[str]


class OverlayCatalogView:
    """Base 905건(불변) + 활성 Overlay 문서를 메모리에서 통합 제공하는 StructureCatalog 호환 뷰."""

    def __init__(
        self,
        *,
        docs: list[dict[str, Any]],
        filings: list[FilingStructure],
        doc_codes: Mapping[str, frozenset[str]],
        doc_acronyms: Mapping[str, frozenset[str]],
    ) -> None:
        self.docs: list[dict[str, Any]] = docs
        self.doc_pos: dict[str, int] = {d["document_id"]: idx for idx, d in enumerate(docs)}
        self.filings: list[FilingStructure] = filings
        self.filings_by_id: dict[str, FilingStructure] = {f.document_id: f for f in filings}

        company_set: set[str] = set()
        doc_type_set: set[str] = set()
        codes_map: dict[str, set[str]] = defaultdict(set)
        body_terms: set[str] = set()
        pair_doc_ids: dict[tuple[str, str], set[str]] = defaultdict(set)

        for doc in docs:
            did = doc["document_id"]
            doc_companies: set[str] = set()
            for ref in doc.get("source_references") or []:
                comp = str(ref.get("company", "")).strip()
                dt = str(ref.get("doc_type", "")).strip()
                if comp:
                    company_set.add(comp)
                    doc_companies.add(comp)
                if dt:
                    doc_type_set.add(dt)
                if comp and dt:
                    pair_doc_ids[(comp, dt)].add(did)
            for code in doc_codes.get(did, ()):
                codes_map[code].update(doc_companies)
            body_terms.update(doc_acronyms.get(did, ()))

        self.companies: list[str] = sorted(company_set)
        self.doc_types: list[str] = sorted(doc_type_set)
        self.codes: dict[str, set[str]] = dict(codes_map)
        self.body_terms: set[str] = body_terms
        self.company_doctype_counts: dict[tuple[str, str], int] = {
            pair: len(dids) for pair, dids in pair_doc_ids.items()
        }

    def lookup_company(
        self,
        raw: str,
        *,
        min_similarity: float = 0.65,
        min_margin: float = 0.15,
        adjacent_key_cost: float = 0.45,
    ) -> tuple[list[dict[str, Any]], bool]:
        """오타·약칭 후보 문자열을 활성 발행사 카탈로그와 대조해 순위와 단독 확정 여부를 반환한다."""
        clean = (raw or "").strip()
        if clean in VERIFIED_ALIASES and VERIFIED_ALIASES[clean] in self.companies:
            mapped = VERIFIED_ALIASES[clean]
            return [{"company": mapped, "similarity": 1.0}], True

        ranks = sorted(
            (
                (comp, keyboard_similarity(clean, comp, adjacent_key_cost))
                for comp in self.companies
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if not ranks:
            return [], False
        top = ranks[0]
        margin = top[1] - ranks[1][1] if len(ranks) > 1 else top[1]
        clear = top[1] >= min_similarity and margin >= min_margin
        return (
            [{"company": name, "similarity": round(score, 3)} for name, score in ranks[:3]],
            clear,
        )

    def count_scope(self, company: str | None, doc_type: str | None) -> int:
        """활성 공시 기준 지정 회사·공시유형 조합에 해당하는 고유 문서 수를 반환한다."""
        if company and doc_type:
            return self.company_doctype_counts.get((company, doc_type), 0)
        if company:
            return sum(
                1 for d in self.docs if any(r["company"] == company for r in d["source_references"])
            )
        if doc_type:
            return sum(
                1
                for d in self.docs
                if any(r["doc_type"] == doc_type for r in d["source_references"])
            )
        return len(self.docs)


class OverlayHybridRetriever:
    """불변 Base HybridContextualRetriever와 증분 Overlay 청크·벡터를 병합 검색하는 뷰."""

    def __init__(
        self,
        *,
        base_retriever: HybridContextualRetriever,
        catalog: OverlayCatalogView,
        masked_base_indices: frozenset[int],
        compiled_overlay_docs: Sequence[_CompiledOverlayDoc],
    ) -> None:
        self.base_retriever = base_retriever
        self.catalog = catalog
        self.cfg = base_retriever.cfg
        self.masked_base_indices = masked_base_indices
        self.k1 = base_retriever.k1
        self.b = base_retriever.b
        self.avg_len = base_retriever.avg_len
        self.branch_depth = base_retriever.branch_depth
        self.rrf_constant = base_retriever.rrf_constant
        self.bm25_weight = base_retriever.bm25_weight
        self.dense_weight = base_retriever.dense_weight

        self.overlay_chunks: list[Chunk] = []
        self.overlay_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.overlay_chunk_lens: list[int] = []
        self.overlay_doc_ids_by_chunk: list[str] = []
        self.overlay_doc_refs: dict[str, tuple[dict[str, Any], ...]] = {}

        vec_blocks: list[np.ndarray] = []
        has_dense = base_retriever.dense is not None

        for compiled in compiled_overlay_docs:
            if compiled.record.status != "published":
                continue
            did = compiled.record.logical_doc_id
            doc_idx = catalog.doc_pos[did]
            self.overlay_doc_refs[did] = compiled.record.source_references
            for ch_rec in compiled.chunk_records:
                ov_cid = len(self.overlay_chunks)
                chunk = ch_rec.to_chunk(chunk_id=ov_cid, doc_idx=doc_idx)
                self.overlay_chunks.append(chunk)
                self.overlay_doc_ids_by_chunk.append(did)
                tok_counts = Counter(tokenize_hybrid_lexical(chunk.contextual_text))
                self.overlay_chunk_lens.append(sum(tok_counts.values()))
                for tok, cnt in tok_counts.items():
                    self.overlay_postings[tok].append((ov_cid, cnt))
            if has_dense and compiled.chunk_vectors is not None and len(compiled.chunk_vectors) > 0:
                vec_blocks.append(compiled.chunk_vectors)

        if has_dense and vec_blocks:
            matrix = np.vstack(vec_blocks).astype(np.float32, copy=False)
            self.overlay_vectors: np.ndarray | None = matrix
            self.overlay_norms: np.ndarray | None = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        else:
            self.overlay_vectors = None
            self.overlay_norms = None

        # Base IDF를 그대로 유지하고 Overlay에만 새로 등장한 토큰에 평활화 IDF를 보강한다.
        total_chunks = max(len(base_retriever.chunks) + len(self.overlay_chunks), 1)
        merged_idf = dict(base_retriever.idf_map)
        for tok, hits in self.overlay_postings.items():
            if tok not in merged_idf:
                merged_idf[tok] = math.log(
                    1.0 + (total_chunks - len(hits) + 0.5) / (len(hits) + 0.5)
                )
        self.idf_map: dict[str, float] = merged_idf

    def _eligible_overlay_doc_ids(
        self,
        company: str | None = None,
        doc_type: str | None = None,
    ) -> set[str]:
        if not company and not doc_type:
            return set(self.overlay_doc_refs.keys())
        allowed: set[str] = set()
        for did, refs in self.overlay_doc_refs.items():
            for ref in refs:
                if (not company or ref.get("company") == company) and (
                    not doc_type or ref.get("doc_type") == doc_type
                ):
                    allowed.add(did)
                    break
        return allowed

    def _overlay_bm25_rank(
        self,
        query: str,
        allowed_doc_ids: set[str],
        limit: int,
    ) -> list[tuple[int, float]]:
        if not allowed_doc_ids or not self.overlay_chunks:
            return []
        q_tokens = sorted(set(tokenize_hybrid_lexical(query)))
        scores: dict[int, float] = defaultdict(float)
        for tok in q_tokens:
            hits = self.overlay_postings.get(tok)
            if not hits:
                continue
            idf = self.idf_map.get(tok, 0.0)
            if idf <= 0.0:
                continue
            for ov_cid, tf in hits:
                if self.overlay_doc_ids_by_chunk[ov_cid] not in allowed_doc_ids:
                    continue
                dl = self.overlay_chunk_lens[ov_cid]
                norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_len))
                scores[ov_cid] += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:limit]

    def _overlay_dense_rank(
        self,
        query: str,
        allowed_doc_ids: set[str],
        limit: int,
    ) -> list[tuple[int, float]]:
        if (
            not allowed_doc_ids
            or self.base_retriever.dense is None
            or self.overlay_vectors is None
            or self.overlay_norms is None
            or len(self.overlay_chunks) == 0
        ):
            return []
        q_vec = self.base_retriever.dense.encoder.encode_query(query)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 0.0:
            return []
        allowed_cids = np.asarray(
            [
                idx
                for idx, did in enumerate(self.overlay_doc_ids_by_chunk)
                if did in allowed_doc_ids
            ],
            dtype=np.int32,
        )
        if len(allowed_cids) == 0:
            return []
        products = self.overlay_vectors[allowed_cids] @ q_vec
        denom = self.overlay_norms[allowed_cids] * q_norm
        safe_denom = np.where(denom > 0.0, denom, 1.0)
        cosines = np.where(denom > 0.0, products / safe_denom, 0.0)
        top_n = min(limit, len(allowed_cids))
        order = np.argsort(-cosines, kind="stable")[:top_n]
        return [(int(allowed_cids[i]), float(cosines[i])) for i in order]

    def _resolve_chunk(self, source: str, cid: int) -> Chunk:
        if source == "overlay":
            return self.overlay_chunks[cid]
        base_ch = self.base_retriever.chunks[cid]
        active_doc_idx = self.catalog.doc_pos[base_ch.document_id]
        if active_doc_idx == base_ch.doc_idx:
            return base_ch
        return Chunk(
            chunk_id=base_ch.chunk_id,
            doc_idx=active_doc_idx,
            document_id=base_ch.document_id,
            kind=base_ch.kind,
            start_line=base_ch.start_line,
            end_line=base_ch.end_line,
            anchor_line=base_ch.anchor_line,
            section_id=base_ch.section_id,
            table_id=base_ch.table_id,
            contextual_text=base_ch.contextual_text,
        )

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        doc_type: str | None = None,
        top_k: int | None = None,
        use_company_filter: bool = True,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        mode: str = "rrf",
    ) -> dict[str, Any]:
        """Base(마스킹 적용) + Overlay 청크를 BM25·Dense·RRF로 통합 검색한다."""
        k_out = int(top_k or self.cfg.get("retrieval", {}).get("top_k", 5))
        resolved_company = company
        if resolved_company is None and use_company_filter:
            resolved_company = detect_filter_company(query, self.catalog.companies)

        base_allowed = (
            self.base_retriever.eligible_doc_indices(resolved_company, doc_type)
            - self.masked_base_indices
        )
        overlay_allowed = self._eligible_overlay_doc_ids(resolved_company, doc_type)
        if (
            not base_allowed
            and not overlay_allowed
            and resolved_company is not None
            and company is None
        ):
            resolved_company = None
            base_allowed = (
                self.base_retriever.eligible_doc_indices(None, doc_type) - self.masked_base_indices
            )
            overlay_allowed = self._eligible_overlay_doc_ids(None, doc_type)

        depth = self.branch_depth

        merged_bm25: list[tuple[tuple[str, int], float]] = []
        if mode in {"rrf", "bm25"}:
            if base_allowed:
                for cid, sc in self.base_retriever.bm25_rank_chunks(query, base_allowed, depth):
                    merged_bm25.append((("base", cid), float(sc)))
            if overlay_allowed:
                for cid, sc in self._overlay_bm25_rank(query, overlay_allowed, depth):
                    merged_bm25.append((("overlay", cid), float(sc)))
            merged_bm25.sort(
                key=lambda item: (
                    -item[1],
                    self._resolve_chunk(item[0][0], item[0][1]).document_id,
                    self._resolve_chunk(item[0][0], item[0][1]).start_line,
                )
            )
            merged_bm25 = merged_bm25[:depth]

        merged_dense: list[tuple[tuple[str, int], float]] = []
        if self.base_retriever.dense is not None and mode in {"rrf", "dense"}:
            if base_allowed:
                for cid, sc in self.base_retriever.dense.rank(query, base_allowed, depth):
                    merged_dense.append((("base", cid), float(sc)))
            if overlay_allowed:
                for cid, sc in self._overlay_dense_rank(query, overlay_allowed, depth):
                    merged_dense.append((("overlay", cid), float(sc)))
            merged_dense.sort(
                key=lambda item: (
                    -item[1],
                    self._resolve_chunk(item[0][0], item[0][1]).document_id,
                    self._resolve_chunk(item[0][0], item[0][1]).start_line,
                )
            )
            merged_dense = merged_dense[:depth]

        w_bm25 = self.bm25_weight if bm25_weight is None else float(bm25_weight)
        w_dense = self.dense_weight if dense_weight is None else float(dense_weight)
        if mode == "bm25":
            w_bm25, w_dense = 1.0, 0.0
        elif mode == "dense":
            w_bm25, w_dense = 0.0, 1.0

        rrf_k = self.rrf_constant
        chunk_scores: dict[tuple[str, int], float] = defaultdict(float)
        bm25_rank_map: dict[tuple[str, int], int] = {}
        dense_rank_map: dict[tuple[str, int], int] = {}

        for rank, (key, _) in enumerate(merged_bm25, 1):
            bm25_rank_map[key] = rank
            if w_bm25 > 0:
                chunk_scores[key] += w_bm25 / (rrf_k + rank)

        for rank, (key, _) in enumerate(merged_dense, 1):
            dense_rank_map[key] = rank
            if w_dense > 0:
                chunk_scores[key] += w_dense / (rrf_k + rank)

        resolved_chunks = {key: self._resolve_chunk(key[0], key[1]) for key in chunk_scores}
        sorted_keys = sorted(
            chunk_scores,
            key=lambda key: (
                -chunk_scores[key],
                resolved_chunks[key].document_id,
                resolved_chunks[key].start_line,
            ),
        )

        doc_chunks: dict[str, list[Chunk]] = defaultdict(list)
        doc_best_score: dict[str, float] = {}
        doc_best_bm25: dict[str, int] = {}
        doc_best_dense: dict[str, int] = {}

        for key in sorted_keys:
            ch = resolved_chunks[key]
            did = ch.document_id
            if did not in doc_best_score:
                doc_best_score[did] = chunk_scores[key]
            if key in bm25_rank_map and did not in doc_best_bm25:
                doc_best_bm25[did] = bm25_rank_map[key]
            if key in dense_rank_map and did not in doc_best_dense:
                doc_best_dense[did] = dense_rank_map[key]
            if len(doc_chunks[did]) < 2:
                doc_chunks[did].append(ch)

        ordered_doc_ids = sorted(
            doc_best_score,
            key=lambda did: (-doc_best_score[did], did),
        )

        if len(ordered_doc_ids) >= 2:
            s1 = doc_best_score[ordered_doc_ids[0]]
            s2 = doc_best_score[ordered_doc_ids[1]]
            margin_gap = 0.0 if s1 <= 0 else round(max(0.0, (s1 - s2) / s1), 6)
        elif len(ordered_doc_ids) == 1:
            margin_gap = 1.0
        else:
            margin_gap = 0.0

        bm25_doc_scores: dict[str, float] = {}
        for key, sc in merged_bm25:
            did = self._resolve_chunk(key[0], key[1]).document_id
            if did not in bm25_doc_scores:
                bm25_doc_scores[did] = float(sc)
        dense_doc_scores: dict[str, float] = {}
        for key, sc in merged_dense:
            did = self._resolve_chunk(key[0], key[1]).document_id
            if did not in dense_doc_scores:
                dense_doc_scores[did] = float(sc)

        bm25_sorted = sorted(bm25_doc_scores.values(), reverse=True)
        if len(bm25_sorted) >= 2 and bm25_sorted[0] > 0:
            bm25_margin_gap = round(max(0.0, (bm25_sorted[0] - bm25_sorted[1]) / bm25_sorted[0]), 6)
        elif len(bm25_sorted) == 1 and bm25_sorted[0] > 0:
            bm25_margin_gap = 1.0
        else:
            bm25_margin_gap = 0.0

        bm25_top_doc = (
            self._resolve_chunk(merged_bm25[0][0][0], merged_bm25[0][0][1]).document_id
            if merged_bm25
            else None
        )
        dense_top_doc = (
            self._resolve_chunk(merged_dense[0][0][0], merged_dense[0][0][1]).document_id
            if merged_dense
            else None
        )
        consensus_top1 = (
            bm25_top_doc is not None
            and dense_top_doc is not None
            and bm25_top_doc == dense_top_doc
            and bool(ordered_doc_ids)
            and ordered_doc_ids[0] == bm25_top_doc
        )

        candidates: list[DocCandidate] = []
        for did in ordered_doc_ids[:k_out]:
            d_idx = self.catalog.doc_pos[did]
            doc = self.catalog.docs[d_idx]
            refs = [
                r
                for r in doc["source_references"]
                if (not resolved_company or r["company"] == resolved_company)
                and (not doc_type or r["doc_type"] == doc_type)
            ]
            candidates.append(
                DocCandidate(
                    doc_idx=d_idx,
                    document_id=did,
                    rrf_score=round(doc_best_score[did], 6),
                    bm25_rank=doc_best_bm25.get(did),
                    dense_rank=doc_best_dense.get(did),
                    top_chunks=doc_chunks[did],
                    source_references=refs or list(doc["source_references"]),
                    bm25_score=round(bm25_doc_scores.get(did, 0.0), 6),
                    dense_score=round(dense_doc_scores.get(did, 0.0), 6),
                )
            )

        return {
            "candidates": candidates,
            "retrieved_document_ids": [c.document_id for c in candidates],
            "filter_company": resolved_company,
            "filter_doc_type": doc_type,
            "margin_gap": margin_gap,
            "bm25_margin_gap": bm25_margin_gap,
            "consensus_top1": consensus_top1,
        }


class OverlayBM25Assembler:
    """불변 Base BM25RetrieverAssembler와 활성 Overlay 문서를 통합하는 bm25_top3 검색·조립 뷰."""

    def __init__(
        self,
        *,
        base_bm25: BM25RetrieverAssembler,
        masked_base_ids: frozenset[str],
        compiled_overlay_docs: Sequence[_CompiledOverlayDoc],
        baseline: dict[str, Any],
    ) -> None:
        self.k1 = base_bm25.k1
        self.b = base_bm25.b
        self._baseline = baseline
        self._avgdl = base_bm25._avgdl

        self._doc_ids: list[str] = []
        self._docs: dict[str, dict[str, Any]] = {}
        self._doc_company_labels: dict[str, str] = {}
        self._doc_type_labels: dict[str, str] = {}
        self._doc_titles: dict[str, str] = {}
        self._doc_companies: list[set[str]] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []

        all_companies: set[str] = set()
        overlay_df: Counter[str] = Counter()

        # 마스킹되지 않은 Base 문서의 사전 토큰화 결과를 복사 비용 없이 그대로 재사용한다.
        for base_idx, did in enumerate(base_bm25._doc_ids):
            if did in masked_base_ids:
                continue
            self._doc_ids.append(did)
            self._docs[did] = base_bm25._docs[did]
            self._doc_company_labels[did] = base_bm25._doc_company_labels[did]
            self._doc_type_labels[did] = base_bm25._doc_type_labels[did]
            self._doc_titles[did] = base_bm25._doc_titles[did]
            comp_set = base_bm25._doc_companies[base_idx]
            self._doc_companies.append(comp_set)
            self._term_freqs.append(base_bm25._term_freqs[base_idx])
            self._doc_lens.append(base_bm25._doc_lens[base_idx])
            all_companies.update(comp_set)

        # 활성(published) Overlay 문서를 증분 추가한다.
        for compiled in compiled_overlay_docs:
            if compiled.record.status != "published":
                continue
            did = compiled.record.logical_doc_id
            self._doc_ids.append(did)
            self._docs[did] = compiled.corpus_doc
            self._doc_company_labels[did] = compiled.filing.company_label
            self._doc_type_labels[did] = compiled.filing.doc_types_label
            self._doc_titles[did] = compiled.filing.title
            self._doc_companies.append(set(compiled.filing.company_set))
            self._term_freqs.append(compiled.bm25_tf)
            self._doc_lens.append(compiled.bm25_len)
            all_companies.update(compiled.filing.company_set)
            for tok in compiled.bm25_tf:
                overlay_df[tok] += 1

        n_docs = max(len(self._doc_ids), 1)
        merged_idf = dict(base_bm25.idf_map)
        for tok, freq in overlay_df.items():
            if tok not in merged_idf:
                merged_idf[tok] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        self._idf_map: dict[str, float] = merged_idf
        self._companies: tuple[str, ...] = tuple(sorted(all_companies))

    @property
    def idf_map(self) -> dict[str, float]:
        """색인 코퍼스의 토큰별 IDF 가중치 사전을 반환한다."""
        return self._idf_map

    @property
    def companies(self) -> tuple[str, ...]:
        """활성 코퍼스에 등록된 정렬된 고유 발행사 목록을 반환한다."""
        return self._companies

    def detect_filter_company(self, question: str) -> str | None:
        """활성 발행사 목록 기준으로 질문의 단일 하드 필터 발행사를 판별한다."""
        return detect_filter_company(question, self._companies)

    def _bm25_score(self, doc_idx: int, query_tokens: Sequence[str]) -> float:
        tf_map = self._term_freqs[doc_idx]
        dl = self._doc_lens[doc_idx]
        norm = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
        score = 0.0
        for tok in query_tokens:
            tf = tf_map.get(tok, 0)
            if tf <= 0:
                continue
            idf = self._idf_map.get(tok, 0.0)
            score += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        return score

    def search(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """활성 Base+Overlay 문서에 대해 BM25 순위와 상대 점수 격차를 반환한다."""
        require(top_k > 0, "top_k must be a positive integer")
        if not self._doc_ids:
            return {"results": [], "filter_company": None, "margin_gap": 0.0}

        filter_company = self.detect_filter_company(question) if use_company_filter else None
        if filter_company is not None:
            pool_indices = [
                idx
                for idx, comp_set in enumerate(self._doc_companies)
                if filter_company in comp_set
            ]
            if not pool_indices:
                filter_company = None
                pool_indices = list(range(len(self._doc_ids)))
        else:
            pool_indices = list(range(len(self._doc_ids)))

        query_tokens = tokenize_korean_bigram(question)
        scored = [(self._bm25_score(idx, query_tokens), idx) for idx in pool_indices]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))

        if not scored:
            margin_gap = 0.0
        elif len(scored) == 1:
            margin_gap = 1.0 if scored[0][0] > 0.0 else 0.0
        else:
            s1, s2 = scored[0][0], scored[1][0]
            margin_gap = 0.0 if s1 <= 0.0 else round(max(0.0, (s1 - s2) / s1), 6)

        top_results = [(self._doc_ids[idx], round(score, 6)) for score, idx in scored[:top_k]]
        return {
            "results": top_results,
            "filter_company": filter_company,
            "margin_gap": margin_gap,
        }

    def assemble_top1_p0(
        self,
        question: str,
        *,
        max_chars: int = DEFAULT_TOP1_MAX_CHARS,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """단일문서 P0 호환 프리셋(top1_p0) 입력을 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 1),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        if not retrieved_ids:
            return {
                "preset": PRESET_TOP1_P0,
                "question": question,
                "messages": [],
                "contexts": [],
                "context_sha256": text_hash(""),
                "retrieved_document_ids": [],
                "filter_company": search_out["filter_company"],
                "margin_gap": search_out["margin_gap"],
                "stripped_header_artifact": False,
            }
        top_doc_id = retrieved_ids[0]
        doc = self._docs[top_doc_id]
        company_label = self._doc_company_labels[top_doc_id]
        doc_types_label = self._doc_type_labels[top_doc_id]
        title = self._doc_titles[top_doc_id]

        excerpt = focus_table_preserving_excerpt(
            doc["text"], question, max_chars=max_chars, idf_map=self._idf_map
        )
        context_text = f"문서 제목: {title}\n\n{excerpt}"
        contexts = [{"document_id": top_doc_id, "text": context_text}]
        context_sha256 = text_hash("\n\n".join(ctx["text"] for ctx in contexts))

        prompt_cfg = self._baseline["prompt"]
        raw_user = prompt_cfg["user_template"].format(
            company=company_label,
            doc_type=doc_types_label,
            context=excerpt,
            question=question,
        )
        user_content = raw_user.replace(
            f"문서 제목: {company_label} {doc_types_label}",
            f"문서 제목: {title}",
            1,
        )
        messages = [
            {"role": "system", "content": prompt_cfg["system_prompt"]},
            {"role": "user", "content": user_content},
        ]
        return {
            "preset": PRESET_TOP1_P0,
            "question": question,
            "messages": messages,
            "contexts": contexts,
            "context_sha256": context_sha256,
            "retrieved_document_ids": retrieved_ids,
            "filter_company": search_out["filter_company"],
            "margin_gap": search_out["margin_gap"],
            "stripped_header_artifact": is_stripped_header_artifact(question, contexts),
        }

    def assemble_top3_multidoc(
        self,
        question: str,
        *,
        max_chars: int = DEFAULT_TOP3_MAX_CHARS,
        shares: Sequence[float] = DEFAULT_TOP3_SHARES,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """Top-3 다중 후보 프리셋(top3_multidoc) 입력을 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 3),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        selected_ids = retrieved_ids[:3]
        if not selected_ids:
            return {
                "preset": PRESET_TOP3_MULTIDOC,
                "question": question,
                "messages": [],
                "contexts": [],
                "context_sha256": text_hash(""),
                "retrieved_document_ids": [],
                "filter_company": search_out["filter_company"],
                "margin_gap": search_out["margin_gap"],
                "stripped_header_artifact": False,
            }

        lengths = [len(self._docs[doc_id]["text"]) for doc_id in selected_ids]
        budgets = allocate_char_budgets(lengths, max_chars, shares)

        contexts: list[dict[str, str]] = []
        for rank_idx, (doc_id, budget) in enumerate(zip(selected_ids, budgets, strict=True)):
            doc = self._docs[doc_id]
            title = self._doc_titles[doc_id]
            excerpt = focus_table_preserving_excerpt(
                doc["text"], question, max_chars=budget, idf_map=self._idf_map
            )
            contexts.append(
                {
                    "document_id": doc_id,
                    "text": f"[후보 문서 {rank_idx + 1}] 문서 제목: {title}\n{excerpt}",
                }
            )

        joined_contexts = "\n\n".join(ctx["text"] for ctx in contexts)
        context_sha256 = text_hash(joined_contexts)
        user_content = f"{_MULTIDOC_USER_GUIDE}\n\n{joined_contexts}\n\n질문: {question}"
        messages = [
            {"role": "system", "content": self._baseline["prompt"]["system_prompt"]},
            {"role": "user", "content": user_content},
        ]
        return {
            "preset": PRESET_TOP3_MULTIDOC,
            "question": question,
            "messages": messages,
            "contexts": contexts,
            "context_sha256": context_sha256,
            "retrieved_document_ids": retrieved_ids,
            "filter_company": search_out["filter_company"],
            "margin_gap": search_out["margin_gap"],
            "stripped_header_artifact": is_stripped_header_artifact(question, contexts),
        }

    def assemble(
        self,
        question: str,
        *,
        preset: str = PRESET_TOP1_P0,
        max_chars: int | None = None,
        shares: Sequence[float] = DEFAULT_TOP3_SHARES,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """지정된 프리셋 이름(top1_p0 또는 top3_multidoc)으로 RAG 입력을 조립한다."""
        require(
            preset in SUPPORTED_PRESETS,
            f"지원하지 않는 RAG 프리셋입니다: {preset} (지원: {SUPPORTED_PRESETS})",
        )
        if preset == PRESET_TOP1_P0:
            return self.assemble_top1_p0(
                question,
                max_chars=DEFAULT_TOP1_MAX_CHARS if max_chars is None else max_chars,
                retrieve_k=retrieve_k,
                use_company_filter=use_company_filter,
            )
        return self.assemble_top3_multidoc(
            question,
            max_chars=DEFAULT_TOP3_MAX_CHARS if max_chars is None else max_chars,
            shares=shares,
            retrieve_k=retrieve_k,
            use_company_filter=use_company_filter,
        )


@dataclass(frozen=True)
class OverlaySearchSnapshot:
    """단일 corpus_rev 시점의 불변 통합 검색·카탈로그·워크플로 스냅샷."""

    corpus_rev: int
    catalog: OverlayCatalogView
    sem_db: SemanticStructureDB
    hybrid_retriever: OverlayHybridRetriever
    bm25_assembler: BM25RetrieverAssembler | OverlayBM25Assembler
    workflow: PrecisionSpanWorkflow | None
    active_doc_ids: frozenset[str]
    all_docs_by_id: Mapping[str, ResolvedDocumentMeta]
    base_doc_count: int
    custom_doc_count: int
    modified_base_count: int
    withdrawn_count: int


def _normalize_source_references(
    *,
    company: str,
    doc_type: str,
    existing_refs: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], ...]:
    """발행사·공시유형 변경 시 source_references 계약을 일관되게 정규화한다."""
    clean_company = company.strip()
    clean_doc_type = doc_type.strip()
    first_id = int(existing_refs[0].get("source_doc_id", 0)) if existing_refs else 0
    return (
        {
            "source_doc_id": first_id,
            "company": clean_company,
            "doc_type": clean_doc_type,
        },
    )


class OverlayCorpusEngine:
    """Base 905건 불변 보호 + Overlay 단건 증분 재임베딩 + RLock·스냅샷 교체 통합 엔진."""

    def __init__(
        self,
        *,
        base_catalog: StructureCatalog,
        base_sem_db: SemanticStructureDB,
        base_hybrid: HybridContextualRetriever,
        base_bm25: BM25RetrieverAssembler,
        store: OverlayDocumentStore,
        rag_cfg: dict[str, Any],
        baseline: dict[str, Any],
        tool_client: PrecisionToolClient | None = None,
        max_custom_docs: int = 30,
    ) -> None:
        self.base_catalog = base_catalog
        self.base_sem_db = base_sem_db
        self.base_hybrid = base_hybrid
        self.base_bm25 = base_bm25
        self.store = store
        self.rag_cfg = rag_cfg
        self.baseline = baseline
        self.tool_client = tool_client
        self.max_custom_docs = int(max_custom_docs)

        self._lock = threading.RLock()
        self._base_docs_by_id: dict[str, dict[str, Any]] = {
            d["document_id"]: d for d in base_catalog.docs
        }
        # Base 문서의 종목코드·약어는 초기화 시 1회만 추출해 스냅샷 재구축 비용을 O(1)로 낮춘다.
        self._base_doc_codes: dict[str, frozenset[str]] = {
            d["document_id"]: frozenset(_CODE_RE.findall(d["text"])) for d in base_catalog.docs
        }
        self._base_doc_acronyms: dict[str, frozenset[str]] = {
            d["document_id"]: frozenset(ACRONYM_RE.findall(d["text"])) for d in base_catalog.docs
        }
        self._base_meta_by_id: dict[str, ResolvedDocumentMeta] = {}
        for doc, filing in zip(base_catalog.docs, base_catalog.filings, strict=True):
            did = doc["document_id"]
            tag = base_sem_db.doc_tags.get(did) or deterministic_fallback_tag(filing)
            self._base_meta_by_id[did] = ResolvedDocumentMeta(
                document_id=did,
                company=filing.company_label,
                doc_type=filing.doc_types_label,
                title=filing.title,
                text=filing.raw_text,
                status="published",
                version=1,
                updated_at=None,
                is_custom=False,
                is_modified=False,
                summary=tag.doc_summary,
                line_count=len(filing.raw_lines),
                source_references=tuple(dict(r) for r in (doc.get("source_references") or [])),
                filing=filing,
            )

        self._compiled_overlays: dict[str, _CompiledOverlayDoc] = {}
        self._restore_from_store()
        self._snapshot: OverlaySearchSnapshot = self._build_snapshot_locked(
            corpus_rev=self.store.get_corpus_rev()
        )

    @property
    def snapshot(self) -> OverlaySearchSnapshot:
        """현재 활성화된 불변 검색 스냅샷을 락 없이 원자적으로 반환한다."""
        return self._snapshot

    @property
    def _dense_encoder(self) -> DenseEncoder | None:
        return self.base_hybrid.dense.encoder if self.base_hybrid.dense is not None else None

    @property
    def _expected_dense_dim(self) -> int:
        if self.base_hybrid.dense is None:
            return 0
        if self.base_hybrid.dense.vectors.ndim == 2:
            return int(self.base_hybrid.dense.vectors.shape[1])
        return int(self.rag_cfg.get("dense", {}).get("dimensions", 0))

    def _compile_overlay_doc(
        self,
        record: OverlayDocRecord,
        *,
        persisted_chunks: Sequence[OverlayChunkRecord] | None = None,
    ) -> tuple[_CompiledOverlayDoc, bool]:
        """단일 Overlay 문서를 파싱·청킹·증분 임베딩·0ms 시맨틱 태깅한다.

        반환값의 두 번째 불리언은 영속 저장소의 청크/임베딩을 갱신해야 하는지 여부를 나타낸다.
        """
        corpus_doc = record.to_corpus_doc()
        filing = FilingStructure(corpus_doc)
        if record.title.strip():
            filing.title = record.title.strip()
        semantic_tag = deterministic_fallback_tag(filing)

        title_for_bm25 = filing.title
        indexed_text = f"{title_for_bm25}\n{record.text}" if title_for_bm25 else record.text
        bm25_tokens = tokenize_korean_bigram(indexed_text)
        bm25_tf = Counter(bm25_tokens)
        codes = frozenset(_CODE_RE.findall(record.text))
        acronyms = frozenset(ACRONYM_RE.findall(record.text))

        # withdrawn 문서는 검색 대상이 아니므로 임베딩 비용을 건너뛴다.
        if record.status == "withdrawn":
            compiled = _CompiledOverlayDoc(
                record=record,
                corpus_doc=corpus_doc,
                filing=filing,
                semantic_tag=semantic_tag,
                chunk_records=tuple(persisted_chunks or ()),
                chunk_vectors=None,
                bm25_tf=bm25_tf,
                bm25_len=len(bm25_tokens),
                codes=codes,
                acronyms=acronyms,
            )
            return compiled, False

        encoder = self._dense_encoder
        expected_dim = self._expected_dense_dim

        # 재기동 복원 경로: 저장된 청크와 임베딩 차원이 일치하면 재임베딩을 100% 생략한다.
        if persisted_chunks:
            if encoder is None or expected_dim <= 0:
                compiled = _CompiledOverlayDoc(
                    record=record,
                    corpus_doc=corpus_doc,
                    filing=filing,
                    semantic_tag=semantic_tag,
                    chunk_records=tuple(persisted_chunks),
                    chunk_vectors=None,
                    bm25_tf=bm25_tf,
                    bm25_len=len(bm25_tokens),
                    codes=codes,
                    acronyms=acronyms,
                )
                return compiled, False

            expected_bytes = expected_dim * 4
            blobs_valid = all(
                ch.embedding_blob is not None
                and ch.embedding_dim == expected_dim
                and len(ch.embedding_blob) == expected_bytes
                for ch in persisted_chunks
            )
            if blobs_valid:
                vectors = np.vstack(
                    [
                        np.frombuffer(ch.embedding_blob, dtype=np.float32).copy()  # type: ignore[arg-type]
                        for ch in persisted_chunks
                    ]
                ).astype(np.float32, copy=False)
                compiled = _CompiledOverlayDoc(
                    record=record,
                    corpus_doc=corpus_doc,
                    filing=filing,
                    semantic_tag=semantic_tag,
                    chunk_records=tuple(persisted_chunks),
                    chunk_vectors=vectors,
                    bm25_tf=bm25_tf,
                    bm25_len=len(bm25_tokens),
                    codes=codes,
                    acronyms=acronyms,
                )
                return compiled, False

        # 단건 증분 청킹 및 상주 인코더 임베딩 수행
        single_sem_view = _SingleDocSemanticView(record.logical_doc_id, semantic_tag)
        built_chunks = build_chunks(
            [filing],
            strategy=self.base_hybrid.chunk_strategy,
            cfg=self.rag_cfg.get("chunking", {}),
            sem_db=single_sem_view,
        )

        chunk_vectors: np.ndarray | None = None
        if encoder is not None and built_chunks:
            raw_vecs = encoder.encode_passages([c.contextual_text for c in built_chunks])
            arr = np.asarray(raw_vecs, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            chunk_vectors = arr

        chunk_records: list[OverlayChunkRecord] = []
        for idx, ch in enumerate(built_chunks):
            if chunk_vectors is not None and idx < len(chunk_vectors):
                vec = np.asarray(chunk_vectors[idx], dtype=np.float32)
                blob: bytes | None = vec.tobytes()
                dim = int(vec.shape[0])
            else:
                blob = None
                dim = 0
            chunk_records.append(
                OverlayChunkRecord(
                    logical_doc_id=record.logical_doc_id,
                    chunk_idx=idx,
                    kind=ch.kind,
                    start_line=ch.start_line,
                    end_line=ch.end_line,
                    anchor_line=ch.anchor_line,
                    section_id=ch.section_id,
                    table_id=ch.table_id,
                    contextual_text=ch.contextual_text,
                    embedding_blob=blob,
                    embedding_dim=dim,
                )
            )

        compiled = _CompiledOverlayDoc(
            record=record,
            corpus_doc=corpus_doc,
            filing=filing,
            semantic_tag=semantic_tag,
            chunk_records=tuple(chunk_records),
            chunk_vectors=chunk_vectors,
            bm25_tf=bm25_tf,
            bm25_len=len(bm25_tokens),
            codes=codes,
            acronyms=acronyms,
        )
        return compiled, True

    def _restore_from_store(self) -> None:
        """서버 재기동 시 SQLite에 영속화된 Overlay 문서와 임베딩 BLOB을 무손실 복원한다."""
        all_docs = self.store.list_docs()
        if not all_docs:
            return
        all_chunks = self.store.load_all_chunks()
        for record in all_docs:
            persisted = all_chunks.get(record.logical_doc_id, [])
            compiled, needs_chunk_sync = self._compile_overlay_doc(
                record,
                persisted_chunks=persisted,
            )
            self._compiled_overlays[record.logical_doc_id] = compiled
            if needs_chunk_sync:
                # 임베딩 차원 불일치 또는 누락으로 재임베딩된 경우 새 BLOB만 영속 동기화한다.
                self.store.replace_chunks(record.logical_doc_id, compiled.chunk_records)

    def _build_snapshot_locked(self, *, corpus_rev: int) -> OverlaySearchSnapshot:
        """현재 Base + Overlay 상태로 불변 OverlaySearchSnapshot을 구성한다."""
        masked_base_ids = frozenset(
            did for did in self._compiled_overlays if did in self._base_docs_by_id
        )
        masked_base_indices = frozenset(self.base_catalog.doc_pos[did] for did in masked_base_ids)

        active_docs: list[dict[str, Any]] = []
        active_filings: list[FilingStructure] = []
        merged_tags: dict[str, tuple[DocumentSemanticTag, str]] = {}
        doc_codes: dict[str, frozenset[str]] = {}
        doc_acronyms: dict[str, frozenset[str]] = {}
        all_docs_by_id: dict[str, ResolvedDocumentMeta] = {}

        for doc, filing in zip(self.base_catalog.docs, self.base_catalog.filings, strict=True):
            did = doc["document_id"]
            if did in masked_base_ids:
                continue
            active_docs.append(doc)
            active_filings.append(filing)
            base_tag = self.base_sem_db.tags_by_doc.get(did)
            if base_tag is not None:
                merged_tags[did] = base_tag
            else:
                merged_tags[did] = (deterministic_fallback_tag(filing), "fallback")
            doc_codes[did] = self._base_doc_codes[did]
            doc_acronyms[did] = self._base_doc_acronyms[did]
            all_docs_by_id[did] = self._base_meta_by_id[did]

        compiled_list = [self._compiled_overlays[did] for did in sorted(self._compiled_overlays)]
        custom_count = 0
        modified_base_count = 0
        withdrawn_count = 0

        for compiled in compiled_list:
            rec = compiled.record
            did = rec.logical_doc_id
            if rec.is_custom:
                custom_count += 1
            else:
                modified_base_count += 1
            if rec.status == "withdrawn":
                withdrawn_count += 1
            else:
                active_docs.append(compiled.corpus_doc)
                active_filings.append(compiled.filing)
                merged_tags[did] = (compiled.semantic_tag, "fallback")
                doc_codes[did] = compiled.codes
                doc_acronyms[did] = compiled.acronyms

            all_docs_by_id[did] = ResolvedDocumentMeta(
                document_id=did,
                company=rec.company,
                doc_type=rec.doc_type,
                title=compiled.filing.title,
                text=rec.text,
                status=rec.status,
                version=rec.version,
                updated_at=rec.updated_at,
                is_custom=rec.is_custom,
                is_modified=not rec.is_custom,
                summary=compiled.semantic_tag.doc_summary,
                line_count=len(compiled.filing.raw_lines),
                source_references=rec.source_references,
                filing=compiled.filing,
            )

        catalog_view = OverlayCatalogView(
            docs=active_docs,
            filings=active_filings,
            doc_codes=doc_codes,
            doc_acronyms=doc_acronyms,
        )
        sem_db_view = SemanticStructureDB(
            catalog_view,  # type: ignore[arg-type]
            merged_tags,
            db_path=None,
        )
        hybrid_view = OverlayHybridRetriever(
            base_retriever=self.base_hybrid,
            catalog=catalog_view,
            masked_base_indices=masked_base_indices,
            compiled_overlay_docs=compiled_list,
        )
        bm25_view: BM25RetrieverAssembler | OverlayBM25Assembler = (
            self.base_bm25
            if not compiled_list
            else OverlayBM25Assembler(
                base_bm25=self.base_bm25,
                masked_base_ids=masked_base_ids,
                compiled_overlay_docs=compiled_list,
                baseline=self.baseline,
            )
        )
        workflow_view = (
            PrecisionSpanWorkflow(
                sem_db_view,
                hybrid_view,  # type: ignore[arg-type]
                self.rag_cfg,
                tool_client=self.tool_client,
                corpus_rev=corpus_rev,
            )
            if self.tool_client is not None
            else None
        )

        return OverlaySearchSnapshot(
            corpus_rev=corpus_rev,
            catalog=catalog_view,
            sem_db=sem_db_view,
            hybrid_retriever=hybrid_view,
            bm25_assembler=bm25_view,
            workflow=workflow_view,
            active_doc_ids=frozenset(d["document_id"] for d in active_docs),
            all_docs_by_id=all_docs_by_id,
            base_doc_count=len(self.base_catalog.docs),
            custom_doc_count=custom_count,
            modified_base_count=modified_base_count,
            withdrawn_count=withdrawn_count,
        )

    def create_document(
        self,
        *,
        company: str,
        doc_type: str,
        title: str,
        text: str,
        status: DocumentStatus = "published",
        document_id: str | None = None,
    ) -> tuple[ResolvedDocumentMeta, OverlaySearchSnapshot]:
        """신규 공시 문서를 단건 증분 색인·저장하고 스냅샷을 원자적으로 교체한다."""
        clean_company = (company or "").strip()
        clean_doc_type = (doc_type or "").strip()
        clean_title = (title or "").strip()
        clean_text = _normalize_newlines(text or "").strip()
        if not clean_company:
            raise DocumentOverlayError("발행사명(company)은 필수입니다.")
        if not clean_doc_type:
            raise DocumentOverlayError("공시 유형(doc_type)은 필수입니다.")
        if not clean_title:
            raise DocumentOverlayError("문서 제목(title)은 필수입니다.")
        if not clean_text:
            raise DocumentOverlayError("문서 본문(text)은 비어 있을 수 없습니다.")

        with self._lock:
            current_custom = self.store.count_custom_docs()
            if current_custom >= self.max_custom_docs:
                raise CustomDocumentLimitError(
                    f"신규 공시 문서 등록 상한({self.max_custom_docs}건)에 도달했습니다."
                )

            if document_id is not None:
                logical_id = document_id.strip()
                if not logical_id:
                    raise DocumentOverlayError("document_id가 비어 있습니다.")
                if logical_id in self._base_docs_by_id or logical_id in self._compiled_overlays:
                    raise DocumentOverlayError(f"이미 존재하는 document_id입니다: {logical_id}")
            else:
                logical_id = f"custom-{uuid.uuid4().hex[:16]}"

            record = OverlayDocRecord(
                logical_doc_id=logical_id,
                is_custom=True,
                status=status,
                company=clean_company,
                doc_type=clean_doc_type,
                title=clean_title,
                text=clean_text,
                content_hash=text_hash(clean_text),
                version=1,
                updated_at=_utc_now_iso(),
                source_references=_normalize_source_references(
                    company=clean_company,
                    doc_type=clean_doc_type,
                ),
            )
            compiled, _ = self._compile_overlay_doc(record)
            new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
            self._compiled_overlays[logical_id] = compiled
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot.all_docs_by_id[logical_id], new_snapshot

    def update_document(
        self,
        document_id: str,
        *,
        company: str | None = None,
        doc_type: str | None = None,
        title: str | None = None,
        text: str | None = None,
        status: DocumentStatus | None = None,
    ) -> tuple[ResolvedDocumentMeta, OverlaySearchSnapshot]:
        """기존 Base(logical_doc_id 유지) 또는 Custom 문서를 단건 증분 수정·재임베딩한다."""
        with self._lock:
            existing_overlay = self._compiled_overlays.get(document_id)
            base_meta = self._base_meta_by_id.get(document_id)
            if existing_overlay is None and base_meta is None:
                raise DocumentNotFoundError(f"문서를 찾을 수 없습니다: {document_id}")

            if existing_overlay is not None:
                prev = existing_overlay.record
                is_custom = prev.is_custom
                next_company = (company if company is not None else prev.company).strip()
                next_doc_type = (doc_type if doc_type is not None else prev.doc_type).strip()
                next_title = (title if title is not None else prev.title).strip()
                next_text = _normalize_newlines(text if text is not None else prev.text).strip()
                next_status: DocumentStatus = status if status is not None else prev.status
                next_version = prev.version + 1
                prev_refs = prev.source_references
            else:
                assert base_meta is not None
                is_custom = False
                next_company = (company if company is not None else base_meta.company).strip()
                next_doc_type = (doc_type if doc_type is not None else base_meta.doc_type).strip()
                next_title = (title if title is not None else base_meta.title).strip()
                next_text = _normalize_newlines(
                    text if text is not None else base_meta.text
                ).strip()
                next_status = status if status is not None else base_meta.status
                next_version = base_meta.version + 1
                prev_refs = base_meta.source_references

            if not next_company:
                raise DocumentOverlayError("발행사명(company)은 비어 있을 수 없습니다.")
            if not next_doc_type:
                raise DocumentOverlayError("공시 유형(doc_type)은 비어 있을 수 없습니다.")
            if not next_title:
                raise DocumentOverlayError("문서 제목(title)은 비어 있을 수 없습니다.")
            if not next_text:
                raise DocumentOverlayError("문서 본문(text)은 비어 있을 수 없습니다.")

            if company is None and doc_type is None and prev_refs:
                next_refs = prev_refs
            else:
                next_refs = _normalize_source_references(
                    company=next_company,
                    doc_type=next_doc_type,
                    existing_refs=prev_refs,
                )

            record = OverlayDocRecord(
                logical_doc_id=document_id,
                is_custom=is_custom,
                status=next_status,
                company=next_company,
                doc_type=next_doc_type,
                title=next_title,
                text=next_text,
                content_hash=text_hash(next_text),
                version=next_version,
                updated_at=_utc_now_iso(),
                source_references=next_refs,
            )
            compiled, _ = self._compile_overlay_doc(record)
            new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
            self._compiled_overlays[document_id] = compiled
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot.all_docs_by_id[document_id], new_snapshot

    def set_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
    ) -> tuple[ResolvedDocumentMeta, OverlaySearchSnapshot]:
        """문서 게시/사용 중단 상태('published'|'withdrawn')를 즉시 전환한다."""
        if status not in {"published", "withdrawn"}:
            raise DocumentOverlayError(f"지원하지 않는 문서 상태입니다: {status}")

        with self._lock:
            existing_overlay = self._compiled_overlays.get(document_id)
            base_meta = self._base_meta_by_id.get(document_id)
            if existing_overlay is None and base_meta is None:
                raise DocumentNotFoundError(f"문서를 찾을 수 없습니다: {document_id}")

            if existing_overlay is not None:
                prev = existing_overlay.record
                record = OverlayDocRecord(
                    logical_doc_id=document_id,
                    is_custom=prev.is_custom,
                    status=status,
                    company=prev.company,
                    doc_type=prev.doc_type,
                    title=prev.title,
                    text=prev.text,
                    content_hash=prev.content_hash,
                    version=prev.version + 1,
                    updated_at=_utc_now_iso(),
                    source_references=prev.source_references,
                )
                compiled, _ = self._compile_overlay_doc(
                    record,
                    persisted_chunks=existing_overlay.chunk_records,
                )
                new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
                self._compiled_overlays[document_id] = compiled
            else:
                assert base_meta is not None
                if status == "published":
                    # 미수정 기본 공시에 대한 published 요청은 무손실 멱등 반환한다.
                    return base_meta, self._snapshot
                record = OverlayDocRecord(
                    logical_doc_id=document_id,
                    is_custom=False,
                    status="withdrawn",
                    company=base_meta.company,
                    doc_type=base_meta.doc_type,
                    title=base_meta.title,
                    text=base_meta.text,
                    content_hash=text_hash(base_meta.text),
                    version=base_meta.version + 1,
                    updated_at=_utc_now_iso(),
                    source_references=base_meta.source_references,
                )
                compiled, _ = self._compile_overlay_doc(record)
                new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
                self._compiled_overlays[document_id] = compiled

            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot.all_docs_by_id[document_id], new_snapshot

    def delete_or_restore_document(
        self,
        document_id: str,
    ) -> tuple[Literal["deleted", "restored"], OverlaySearchSnapshot]:
        """신규 문서는 영구 삭제하고, 수정/중단된 원본 문서는 기본 공시로 복원한다."""
        with self._lock:
            existing_overlay = self._compiled_overlays.get(document_id)
            in_base = document_id in self._base_docs_by_id
            if existing_overlay is None:
                if in_base:
                    raise DocumentOverlayError("수정되지 않은 기본 공시 원본은 삭제할 수 없습니다.")
                raise DocumentNotFoundError(f"문서를 찾을 수 없습니다: {document_id}")

            action: Literal["deleted", "restored"] = (
                "deleted" if existing_overlay.record.is_custom else "restored"
            )
            _, new_rev = self.store.delete_doc(document_id)
            self._compiled_overlays.pop(document_id, None)
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return action, new_snapshot

    def reset_all(self) -> OverlaySearchSnapshot:
        """모든 Overlay 변경분을 초기화해 Base 코퍼스 상태로 원복한다."""
        with self._lock:
            new_rev = self.store.reset_all()
            self._compiled_overlays.clear()
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot


__all__ = [
    "CustomDocumentLimitError",
    "DocumentNotFoundError",
    "DocumentOverlayError",
    "DocumentParseError",
    "DocumentStatus",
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
    "parse_uploaded_document",
]
