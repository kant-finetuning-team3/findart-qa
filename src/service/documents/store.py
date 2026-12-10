"""SQLite WAL 기반 Overlay 공시 문서·청크 임베딩·corpus_rev 영속 저장소 모듈."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from src.rag.crag.chunking import Chunk
from src.service.documents.schemas import DocumentStatus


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


__all__ = [
    "OverlayChunkRecord",
    "OverlayDocRecord",
    "OverlayDocumentStore",
]
