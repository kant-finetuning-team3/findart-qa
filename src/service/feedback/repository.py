"""사용자 피드백 저장·조회 SQLite 리포지토리."""

from __future__ import annotations

from typing import Any

from src.service.infra.masking import mask_pii
from src.service.infra.sqlite import SQLiteDatabase, iso_utc


class FeedbackRepository:
    """공유 SQLiteDatabase 위에서 feedback 테이블 저장 및 조회를 담당한다."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def save_feedback(
        self,
        *,
        trace_id: str,
        rating: str,
        thread_id: str | None = None,
        comment: str | None = None,
        langfuse_exported: bool = False,
    ) -> int:
        """사용자 피드백을 PII 마스킹 후 SQLite에 저장하고 PK를 반환한다."""
        now = self._db.now()
        scrubbed_comment = mask_pii(comment) if comment is not None else None
        with self._db.lock:
            cur = self._db.conn.execute(
                """
                INSERT INTO feedback (
                    trace_id, thread_id, rating, comment, langfuse_exported, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    thread_id,
                    rating,
                    scrubbed_comment,
                    1 if langfuse_exported else 0,
                    now,
                ),
            )
            self._db.conn.commit()
            return int(cur.lastrowid or 0)

    def list_feedback(self, trace_id: str | None = None) -> list[dict[str, Any]]:
        """저장된 피드백 목록을 최신순(또는 trace_id 필터)으로 조회한다."""
        with self._db.lock:
            if trace_id is None:
                rows = self._db.conn.execute("SELECT * FROM feedback ORDER BY id ASC").fetchall()
            else:
                rows = self._db.conn.execute(
                    "SELECT * FROM feedback WHERE trace_id = ? ORDER BY id ASC",
                    (trace_id,),
                ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "trace_id": str(r["trace_id"]),
                    "thread_id": r["thread_id"],
                    "rating": str(r["rating"]),
                    "comment": r["comment"],
                    "langfuse_exported": bool(r["langfuse_exported"]),
                    "created_at": iso_utc(float(r["created_at"])),
                }
                for r in rows
            ]
