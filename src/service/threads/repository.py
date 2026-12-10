"""익명 세션 소유 스레드, 정규화 턴 및 온디맨드 진단 SQLite 리포지토리."""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from src.service.infra.masking import mask_pii
from src.service.infra.sqlite import SQLiteDatabase, iso_utc

_DIAGNOSTICS_PRESERVED_KEYS: frozenset[str] = frozenset(
    {"trace_id", "langfuse_trace_url", "document_id"}
)
_DEFAULT_THREAD_TITLE_MAX_LEN = 80
_ORPHAN_INTERRUPTED_ERROR_CODE = "run_interrupted"
_ORPHAN_INTERRUPTED_ERROR_MESSAGE = "응답 생성이 중단되었습니다. 다시 시도해 주세요."


class ThreadAccessDeniedError(PermissionError):
    """익명 세션 소유권 불일치 등 스레드·턴 접근이 거부되었을 때 발생하는 도메인 예외."""


def hash_session_token(raw_token: str) -> str:
    """익명 세션 쿠키 원문 토큰을 SHA-256 16진수 해시 문자열로 변환한다."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _derive_thread_title(question: str, max_len: int = _DEFAULT_THREAD_TITLE_MAX_LEN) -> str:
    """첫 질문 본문에서 공백을 정리해 스레드 목록 표시용 제목을 생성한다."""
    compact = " ".join(question.split()).strip()
    if not compact:
        return ""
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def _parse_epoch(value: Any, fallback: float) -> float:
    """ISO-8601 문자열 또는 숫자 타임스탬프를 float 유닉스 초로 변환한다."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value.strip()).timestamp()
        except ValueError:
            return fallback
    return fallback


def mask_diagnostics_payload(obj: Any) -> Any:
    """식별자 키(trace_id·langfuse_trace_url·document_id)를 보존하며 진단 페이로드의 PII를 마스킹한다."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {
            key: (value if key in _DIAGNOSTICS_PRESERVED_KEYS else mask_diagnostics_payload(value))
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [mask_diagnostics_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(mask_diagnostics_payload(item) for item in obj)
    return obj


class ThreadRepository:
    """공유 SQLiteDatabase 위에서 threads·thread_turns 테이블 CRUD와 TTL/세션 상한을 관리한다."""

    def __init__(
        self,
        db: SQLiteDatabase,
        *,
        thread_ttl_hours: int = 168,
        max_threads_per_session: int = 24,
    ) -> None:
        self._db = db
        self.thread_ttl_seconds = max(1, int(thread_ttl_hours)) * 3600.0
        self.max_threads_per_session = max(1, int(max_threads_per_session))

    def _prune_session_threads_locked(self, owner_token_hash: str, now: float) -> int:
        """만료 스레드와 세션당 최대 상한 초과 최오래된 스레드를 정리한다(호출부 락 보유 전제)."""
        self._db.conn.execute("DELETE FROM threads WHERE expires_at <= ?", (now,))
        rows = self._db.conn.execute(
            """
            SELECT thread_id
            FROM threads
            WHERE owner_token_hash = ?
            ORDER BY updated_at DESC, created_at DESC, thread_id DESC
            """,
            (owner_token_hash,),
        ).fetchall()
        if len(rows) <= self.max_threads_per_session:
            return 0
        excess_ids = [str(r["thread_id"]) for r in rows[self.max_threads_per_session :]]
        self._db.conn.executemany(
            "DELETE FROM threads WHERE thread_id = ?",
            [(tid,) for tid in excess_ids],
        )
        return len(excess_ids)

    def purge_expired_threads(self, now: float | None = None) -> int:
        """TTL이 만료된 스레드 레코드를 일괄 삭제하고 삭제 건수를 반환한다."""
        current = self._db.now() if now is None else now
        with self._db.lock:
            cur = self._db.conn.execute(
                "DELETE FROM threads WHERE expires_at <= ?",
                (current,),
            )
            self._db.conn.commit()
            return int(cur.rowcount)

    def thread_exists(self, thread_id: str) -> bool:
        """만료되지 않은 지정 스레드가 존재하는지 확인한다."""
        now = self._db.now()
        with self._db.lock:
            row = self._db.conn.execute(
                "SELECT expires_at FROM threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return False
            if float(row["expires_at"]) <= now:
                self._db.conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
                self._db.conn.commit()
                return False
            return True

    def is_thread_owned_by(self, thread_id: str, owner_token_hash: str) -> bool:
        """만료되지 않은 지정 스레드가 주어진 세션 해시 소유인지 상수 시간으로 검증한다."""
        now = self._db.now()
        with self._db.lock:
            row = self._db.conn.execute(
                "SELECT owner_token_hash, expires_at FROM threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return False
            if float(row["expires_at"]) <= now:
                self._db.conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
                self._db.conn.commit()
                return False
            return hmac.compare_digest(str(row["owner_token_hash"]), owner_token_hash)

    def list_threads(self, owner_token_hash: str) -> list[dict[str, Any]]:
        """세션 소유 스레드 목록을 턴 본문·진단 컬럼을 조회하지 않고 경량 요약으로 반환한다."""
        now = self._db.now()
        with self._db.lock:
            rows = self._db.conn.execute(
                """
                SELECT
                    t.thread_id,
                    t.title,
                    t.created_at,
                    t.updated_at,
                    t.expires_at,
                    COUNT(tt.turn_id) AS turn_count,
                    COALESCE(MAX(tt.is_running), 0) AS has_running_turn
                FROM threads AS t
                LEFT JOIN thread_turns AS tt ON tt.thread_id = t.thread_id
                WHERE t.owner_token_hash = ? AND t.expires_at > ?
                GROUP BY t.thread_id
                ORDER BY t.updated_at DESC, t.created_at DESC
                """,
                (owner_token_hash, now),
            ).fetchall()
            return [
                {
                    "thread_id": str(row["thread_id"]),
                    "title": str(row["title"] or ""),
                    "turn_count": int(row["turn_count"] or 0),
                    "has_running_turn": bool(row["has_running_turn"]),
                    "created_at": iso_utc(float(row["created_at"])),
                    "updated_at": iso_utc(float(row["updated_at"])),
                    "expires_at": iso_utc(float(row["expires_at"])),
                }
                for row in rows
            ]

    def get_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> dict[str, Any] | None:
        """스레드 상태와 일반 턴 목록을 조회한다(소유자 불일치·만료 시 None, 진단 컬럼 미조회)."""
        now = self._db.now()
        with self._db.lock:
            row = self._db.conn.execute(
                """
                SELECT thread_id, owner_token_hash, title,
                       slot_state_json, turn_history_json, turn_summaries_json,
                       created_at, updated_at, expires_at
                FROM threads
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                self._db.conn.execute(
                    "DELETE FROM threads WHERE thread_id = ?",
                    (thread_id,),
                )
                self._db.conn.commit()
                return None
            if owner_token_hash is not None and not hmac.compare_digest(
                str(row["owner_token_hash"]),
                owner_token_hash,
            ):
                return None

            # 일반 조회에서는 diagnostics_json 컬럼을 SELECT 목록에서 완전히 제외한다.
            turn_rows = self._db.conn.execute(
                """
                SELECT
                    turn_id, turn_index, question, answer, status,
                    run_id, is_running, cancelled, trace_id, profile,
                    sources_json, model_version, latency_ms,
                    error_code, error_message, feedback_rating,
                    query_notice_json, clarification_options_json, created_at
                FROM thread_turns
                WHERE thread_id = ?
                ORDER BY turn_index ASC, created_at ASC
                """,
                (thread_id,),
            ).fetchall()

            turns = [
                {
                    "turn_id": str(t["turn_id"]),
                    "turn_index": int(t["turn_index"]),
                    "question": str(t["question"]),
                    "answer": str(t["answer"]),
                    "status": str(t["status"]),
                    "run_id": t["run_id"],
                    "running": bool(t["is_running"]),
                    "cancelled": bool(t["cancelled"]),
                    "trace_id": str(t["trace_id"] or ""),
                    "profile": str(t["profile"] or "adaptive_crag"),
                    "sources": json.loads(t["sources_json"] or "[]"),
                    "model_version": t["model_version"],
                    "latency_ms": float(t["latency_ms"]) if t["latency_ms"] is not None else None,
                    "error_code": t["error_code"],
                    "error_message": t["error_message"],
                    "feedback_rating": t["feedback_rating"],
                    "query_notice": (
                        json.loads(t["query_notice_json"]) if t["query_notice_json"] else None
                    ),
                    "clarification_options": json.loads(t["clarification_options_json"] or "[]"),
                    "created_at": iso_utc(float(t["created_at"])),
                }
                for t in turn_rows
            ]

            return {
                "thread_id": str(row["thread_id"]),
                "title": str(row["title"] or ""),
                "slot_state": json.loads(row["slot_state_json"]),
                "turn_history": json.loads(row["turn_history_json"]),
                "turn_summaries": json.loads(row["turn_summaries_json"]),
                "turns": turns,
                "created_at": iso_utc(float(row["created_at"])),
                "updated_at": iso_utc(float(row["updated_at"])),
                "expires_at": iso_utc(float(row["expires_at"])),
            }

    def get_thread_diagnostics(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> dict[str, Any] | None:
        """지정 스레드 턴에 저장된 trace_id별 진단 맵만 소유권·TTL 확인 후 반환한다."""
        now = self._db.now()
        with self._db.lock:
            row = self._db.conn.execute(
                """
                SELECT thread_id, owner_token_hash, updated_at, expires_at
                FROM threads
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                self._db.conn.execute(
                    "DELETE FROM threads WHERE thread_id = ?",
                    (thread_id,),
                )
                self._db.conn.commit()
                return None
            if owner_token_hash is not None and not hmac.compare_digest(
                str(row["owner_token_hash"]),
                owner_token_hash,
            ):
                return None

            diag_rows = self._db.conn.execute(
                """
                SELECT trace_id, diagnostics_json
                FROM thread_turns
                WHERE thread_id = ? AND diagnostics_json IS NOT NULL AND trace_id != ''
                ORDER BY turn_index ASC, updated_at ASC
                """,
                (thread_id,),
            ).fetchall()
            diagnostics_by_trace: dict[str, Any] = {}
            for diag_row in diag_rows:
                raw_json = diag_row["diagnostics_json"]
                if not raw_json:
                    continue
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    diagnostics_by_trace[str(diag_row["trace_id"])] = parsed

            return {
                "thread_id": str(row["thread_id"]),
                "diagnostics_by_trace": diagnostics_by_trace,
                "updated_at": iso_utc(float(row["updated_at"])),
                "expires_at": iso_utc(float(row["expires_at"])),
            }

    def start_turn(
        self,
        thread_id: str,
        *,
        owner_token_hash: str,
        question: str,
        turn_id: str | None = None,
        retry_turn_id: str | None = None,
        run_id: str | None = None,
        profile: str = "adaptive_crag",
        trace_id: str = "",
        is_running: bool = True,
        title: str | None = None,
    ) -> dict[str, Any]:
        """신규 턴 생성 또는 retry_turn_id 제자리 UPSERT를 수행하고 세션 상한·슬라이딩 TTL을 갱신한다."""
        now = self._db.now()
        expires_at = now + self.thread_ttl_seconds
        with self._db.lock:
            self._db.conn.execute("DELETE FROM threads WHERE expires_at <= ?", (now,))
            existing_thread = self._db.conn.execute(
                """
                SELECT owner_token_hash, title, created_at
                FROM threads
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()

            if existing_thread is not None:
                if not hmac.compare_digest(
                    str(existing_thread["owner_token_hash"]),
                    owner_token_hash,
                ):
                    raise ThreadAccessDeniedError("요청한 스레드에 대한 세션 소유권이 없습니다.")
                thread_created_at = float(existing_thread["created_at"])
                resolved_title = str(existing_thread["title"] or "")
                if not resolved_title:
                    resolved_title = (
                        title.strip() if title and title.strip() else _derive_thread_title(question)
                    )
                self._db.conn.execute(
                    """
                    UPDATE threads
                    SET title = ?, updated_at = ?, expires_at = ?
                    WHERE thread_id = ?
                    """,
                    (resolved_title, now, expires_at, thread_id),
                )
            else:
                thread_created_at = now
                resolved_title = (
                    title.strip() if title and title.strip() else _derive_thread_title(question)
                )
                self._db.conn.execute(
                    """
                    INSERT INTO threads (
                        thread_id, owner_token_hash, title,
                        slot_state_json, turn_history_json, turn_summaries_json,
                        created_at, updated_at, expires_at
                    )
                    VALUES (?, ?, ?, '{}', '[]', '[]', ?, ?, ?)
                    """,
                    (thread_id, owner_token_hash, resolved_title, now, now, expires_at),
                )
                self._prune_session_threads_locked(owner_token_hash, now)

            target_turn_id = (
                retry_turn_id.strip()
                if retry_turn_id and retry_turn_id.strip()
                else (turn_id.strip() if turn_id and turn_id.strip() else None)
            )
            resolved_turn_id = target_turn_id or f"turn-{uuid.uuid4().hex[:12]}"

            existing_turn = self._db.conn.execute(
                """
                SELECT thread_id, turn_index, created_at
                FROM thread_turns
                WHERE turn_id = ?
                """,
                (resolved_turn_id,),
            ).fetchone()

            if existing_turn is not None:
                if str(existing_turn["thread_id"]) != thread_id:
                    raise ThreadAccessDeniedError(
                        "다른 스레드에 속한 턴은 재시도하거나 덮어쓸 수 없습니다."
                    )
                turn_index = int(existing_turn["turn_index"])
                turn_created_at = float(existing_turn["created_at"])
                self._db.conn.execute(
                    """
                    UPDATE thread_turns
                    SET question = ?,
                        answer = '',
                        status = 'sufficient',
                        run_id = ?,
                        is_running = ?,
                        cancelled = 0,
                        trace_id = ?,
                        profile = ?,
                        sources_json = '[]',
                        model_version = NULL,
                        latency_ms = NULL,
                        error_code = NULL,
                        error_message = NULL,
                        feedback_rating = NULL,
                        diagnostics_json = NULL,
                        query_notice_json = NULL,
                        clarification_options_json = NULL,
                        updated_at = ?
                    WHERE turn_id = ? AND thread_id = ?
                    """,
                    (
                        question,
                        run_id,
                        1 if is_running else 0,
                        trace_id,
                        profile,
                        now,
                        resolved_turn_id,
                        thread_id,
                    ),
                )
            else:
                next_row = self._db.conn.execute(
                    "SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_idx FROM thread_turns WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                turn_index = int(next_row["next_idx"]) if next_row is not None else 1
                turn_created_at = now
                self._db.conn.execute(
                    """
                    INSERT INTO thread_turns (
                        turn_id, thread_id, turn_index, question, answer, status,
                        run_id, is_running, cancelled, trace_id, profile, sources_json,
                        model_version, latency_ms, error_code, error_message,
                        feedback_rating, diagnostics_json,
                        query_notice_json, clarification_options_json,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, '', 'sufficient', ?, ?, 0, ?, ?, '[]', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?)
                    """,
                    (
                        resolved_turn_id,
                        thread_id,
                        turn_index,
                        question,
                        run_id,
                        1 if is_running else 0,
                        trace_id,
                        profile,
                        turn_created_at,
                        now,
                    ),
                )

            self._db.conn.commit()

        return {
            "thread_id": thread_id,
            "turn_id": resolved_turn_id,
            "turn_index": turn_index,
            "run_id": run_id,
            "running": bool(is_running),
            "title": resolved_title,
            "created_at": iso_utc(thread_created_at),
            "turn_created_at": iso_utc(turn_created_at),
            "updated_at": iso_utc(now),
            "expires_at": iso_utc(expires_at),
        }

    def finalize_turn(
        self,
        thread_id: str,
        turn_id: str,
        *,
        owner_token_hash: str | None = None,
        answer: str,
        status: str,
        trace_id: str = "",
        profile: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        model_version: str | None = None,
        latency_ms: float | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        cancelled: bool = False,
        slot_state: dict[str, Any] | None = None,
        turn_history: list[dict[str, Any]] | None = None,
        turn_summaries: list[dict[str, Any]] | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        query_notice: Mapping[str, Any] | None = None,
        clarification_options: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """실행 중 턴을 완료·오류·취소 상태로 마감하고 슬롯·히스토리·선택적 진단을 반영한다."""
        now = self._db.now()
        expires_at = now + self.thread_ttl_seconds
        with self._db.lock:
            thread_row = self._db.conn.execute(
                """
                SELECT owner_token_hash, slot_state_json, turn_history_json, turn_summaries_json
                FROM threads
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            if thread_row is None:
                return None
            if owner_token_hash is not None and not hmac.compare_digest(
                str(thread_row["owner_token_hash"]),
                owner_token_hash,
            ):
                return None

            turn_row = self._db.conn.execute(
                """
                SELECT turn_index, trace_id, profile, sources_json, diagnostics_json, created_at
                FROM thread_turns
                WHERE turn_id = ? AND thread_id = ?
                """,
                (turn_id, thread_id),
            ).fetchone()
            if turn_row is None:
                return None

            resolved_trace_id = trace_id if trace_id else str(turn_row["trace_id"] or "")
            resolved_profile = profile if profile is not None else str(turn_row["profile"])
            resolved_sources_json = (
                json.dumps(sources, ensure_ascii=False)
                if sources is not None
                else str(turn_row["sources_json"] or "[]")
            )
            # 취소된 턴에는 진단·가드레일 메타를 저장하지 않으며, 정상·오류 턴은 PII 마스킹 후 저장한다.
            if cancelled:
                resolved_diag_json: str | None = None
                resolved_notice_json: str | None = None
                resolved_options_json: str | None = None
            else:
                if diagnostics is not None:
                    resolved_diag_json = json.dumps(
                        mask_diagnostics_payload(dict(diagnostics)),
                        ensure_ascii=False,
                    )
                else:
                    resolved_diag_json = turn_row["diagnostics_json"]
                resolved_notice_json = (
                    json.dumps(dict(query_notice), ensure_ascii=False)
                    if query_notice is not None
                    else None
                )
                resolved_options_json = (
                    json.dumps(list(clarification_options), ensure_ascii=False)
                    if clarification_options
                    else None
                )

            self._db.conn.execute(
                """
                UPDATE thread_turns
                SET answer = ?,
                    status = ?,
                    is_running = 0,
                    cancelled = ?,
                    trace_id = ?,
                    profile = ?,
                    sources_json = ?,
                    model_version = ?,
                    latency_ms = ?,
                    error_code = ?,
                    error_message = ?,
                    diagnostics_json = ?,
                    query_notice_json = ?,
                    clarification_options_json = ?,
                    updated_at = ?
                WHERE turn_id = ? AND thread_id = ?
                """,
                (
                    answer,
                    status,
                    1 if cancelled else 0,
                    resolved_trace_id,
                    resolved_profile,
                    resolved_sources_json,
                    model_version,
                    latency_ms,
                    error_code,
                    error_message,
                    resolved_diag_json,
                    resolved_notice_json,
                    resolved_options_json,
                    now,
                    turn_id,
                    thread_id,
                ),
            )

            next_slot_json = (
                json.dumps(slot_state, ensure_ascii=False)
                if slot_state is not None
                else str(thread_row["slot_state_json"])
            )
            next_history_json = (
                json.dumps(turn_history, ensure_ascii=False)
                if turn_history is not None
                else str(thread_row["turn_history_json"])
            )
            next_summaries_json = (
                json.dumps(turn_summaries, ensure_ascii=False)
                if turn_summaries is not None
                else str(thread_row["turn_summaries_json"])
            )
            self._db.conn.execute(
                """
                UPDATE threads
                SET slot_state_json = ?,
                    turn_history_json = ?,
                    turn_summaries_json = ?,
                    updated_at = ?,
                    expires_at = ?
                WHERE thread_id = ?
                """,
                (
                    next_slot_json,
                    next_history_json,
                    next_summaries_json,
                    now,
                    expires_at,
                    thread_id,
                ),
            )
            self._db.conn.commit()

        return {
            "thread_id": thread_id,
            "turn_id": turn_id,
            "turn_index": int(turn_row["turn_index"]),
            "status": status,
            "running": False,
            "cancelled": bool(cancelled),
            "trace_id": resolved_trace_id,
            "updated_at": iso_utc(now),
            "expires_at": iso_utc(expires_at),
        }

    def update_turn_feedback(
        self,
        trace_id: str,
        rating: str,
        *,
        owner_token_hash: str | None = None,
        thread_id: str | None = None,
    ) -> bool:
        """지정 trace_id(및 선택적 소유자·스레드)에 해당하는 턴의 피드백 평가를 갱신한다."""
        if not trace_id:
            return False
        now = self._db.now()
        with self._db.lock:
            clauses = ["trace_id = ?"]
            params: list[Any] = [rating, now, trace_id]
            if thread_id is not None:
                clauses.append("thread_id = ?")
                params.append(thread_id)
            if owner_token_hash is not None:
                clauses.append(
                    "thread_id IN (SELECT thread_id FROM threads WHERE owner_token_hash = ? AND expires_at > ?)"
                )
                params.extend([owner_token_hash, now])
            else:
                clauses.append("thread_id IN (SELECT thread_id FROM threads WHERE expires_at > ?)")
                params.append(now)

            where_sql = " AND ".join(clauses)
            cur = self._db.conn.execute(
                f"UPDATE thread_turns SET feedback_rating = ?, updated_at = ? WHERE {where_sql}",
                params,
            )
            self._db.conn.commit()
            return cur.rowcount > 0

    def reconcile_orphaned_running_turns(
        self,
        thread_id: str,
        active_run_ids: Iterable[str],
    ) -> int:
        """인메모리 활성 Run 목록에 없는 고아 running 턴을 중단 상태로 자동 마감한다."""
        active_set = {rid for rid in active_run_ids if rid}
        now = self._db.now()
        with self._db.lock:
            rows = self._db.conn.execute(
                """
                SELECT turn_id, run_id
                FROM thread_turns
                WHERE thread_id = ? AND is_running = 1
                """,
                (thread_id,),
            ).fetchall()
            orphan_ids = [
                str(r["turn_id"])
                for r in rows
                if not r["run_id"] or str(r["run_id"]) not in active_set
            ]
            if not orphan_ids:
                return 0
            self._db.conn.executemany(
                """
                UPDATE thread_turns
                SET is_running = 0,
                    cancelled = 1,
                    status = 'model_call_failed',
                    error_code = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE turn_id = ? AND thread_id = ?
                """,
                [
                    (
                        _ORPHAN_INTERRUPTED_ERROR_CODE,
                        _ORPHAN_INTERRUPTED_ERROR_MESSAGE,
                        now,
                        tid,
                        thread_id,
                    )
                    for tid in orphan_ids
                ],
            )
            self._db.conn.commit()
            return len(orphan_ids)

    def save_thread(
        self,
        thread_id: str,
        *,
        slot_state: dict[str, Any],
        turn_history: list[dict[str, Any]],
        turn_summaries: list[dict[str, Any]] | None = None,
        turns: list[dict[str, Any]] | None = None,
        turn_diagnostics: Mapping[str, dict[str, Any]] | None = None,
        owner_token_hash: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """하위 호환용 스레드 저장 진입점으로 정규화 threads·thread_turns 테이블에 기록한다."""
        now = self._db.now()
        expires_at = now + self.thread_ttl_seconds
        with self._db.lock:
            self._db.conn.execute("DELETE FROM threads WHERE expires_at <= ?", (now,))
            existing = self._db.conn.execute(
                """
                SELECT owner_token_hash, title, created_at, turn_summaries_json
                FROM threads
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()

            if existing is not None:
                resolved_owner = str(existing["owner_token_hash"])
                if owner_token_hash is not None and not hmac.compare_digest(
                    resolved_owner,
                    owner_token_hash,
                ):
                    raise ThreadAccessDeniedError("요청한 스레드에 대한 세션 소유권이 없습니다.")
                created_at = float(existing["created_at"])
                resolved_title = str(existing["title"] or "")
                summaries_val = (
                    turn_summaries
                    if turn_summaries is not None
                    else json.loads(existing["turn_summaries_json"])
                )
            else:
                resolved_owner = owner_token_hash or ""
                created_at = now
                resolved_title = title.strip() if title and title.strip() else ""
                summaries_val = turn_summaries if turn_summaries is not None else []

            if not resolved_title and turns:
                first_q = str(turns[0].get("question") or "")
                resolved_title = _derive_thread_title(first_q)

            self._db.conn.execute(
                """
                INSERT INTO threads (
                    thread_id, owner_token_hash, title,
                    slot_state_json, turn_history_json, turn_summaries_json,
                    created_at, updated_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    title = excluded.title,
                    slot_state_json = excluded.slot_state_json,
                    turn_history_json = excluded.turn_history_json,
                    turn_summaries_json = excluded.turn_summaries_json,
                    updated_at = excluded.updated_at,
                    expires_at = excluded.expires_at
                """,
                (
                    thread_id,
                    resolved_owner,
                    resolved_title,
                    json.dumps(slot_state, ensure_ascii=False),
                    json.dumps(turn_history, ensure_ascii=False),
                    json.dumps(summaries_val, ensure_ascii=False),
                    created_at,
                    now,
                    expires_at,
                ),
            )
            if existing is None and resolved_owner:
                self._prune_session_threads_locked(resolved_owner, now)

            if turns is not None:
                for idx, turn_item in enumerate(turns, start=1):
                    t_index = int(turn_item.get("turn_index") or idx)
                    t_id = str(turn_item.get("turn_id") or f"{thread_id}:turn-{t_index}")
                    t_trace = str(turn_item.get("trace_id") or "")
                    t_created = _parse_epoch(turn_item.get("created_at"), now)
                    sources_val = turn_item.get("sources") or []
                    notice_val = turn_item.get("query_notice")
                    options_val = turn_item.get("clarification_options")
                    self._db.conn.execute(
                        """
                        INSERT INTO thread_turns (
                            turn_id, thread_id, turn_index, question, answer, status,
                            run_id, is_running, cancelled, trace_id, profile, sources_json,
                            model_version, latency_ms, error_code, error_message,
                            feedback_rating, diagnostics_json,
                            query_notice_json, clarification_options_json,
                            created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
                        ON CONFLICT(turn_id) DO UPDATE SET
                            turn_index = excluded.turn_index,
                            question = excluded.question,
                            answer = excluded.answer,
                            status = excluded.status,
                            run_id = excluded.run_id,
                            is_running = excluded.is_running,
                            cancelled = excluded.cancelled,
                            trace_id = excluded.trace_id,
                            profile = excluded.profile,
                            sources_json = excluded.sources_json,
                            model_version = excluded.model_version,
                            latency_ms = excluded.latency_ms,
                            error_code = excluded.error_code,
                            error_message = excluded.error_message,
                            feedback_rating = excluded.feedback_rating,
                            query_notice_json = excluded.query_notice_json,
                            clarification_options_json = excluded.clarification_options_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            t_id,
                            thread_id,
                            t_index,
                            str(turn_item.get("question") or ""),
                            str(turn_item.get("answer") or ""),
                            str(turn_item.get("status") or "sufficient"),
                            turn_item.get("run_id"),
                            1 if turn_item.get("running") else 0,
                            1 if turn_item.get("cancelled") else 0,
                            t_trace,
                            str(turn_item.get("profile") or "adaptive_crag"),
                            json.dumps(sources_val, ensure_ascii=False),
                            turn_item.get("model_version"),
                            turn_item.get("latency_ms"),
                            turn_item.get("error_code"),
                            turn_item.get("error_message"),
                            turn_item.get("feedback_rating"),
                            json.dumps(notice_val, ensure_ascii=False)
                            if notice_val is not None
                            else None,
                            json.dumps(options_val, ensure_ascii=False) if options_val else None,
                            t_created,
                            now,
                        ),
                    )

            if turn_diagnostics is not None:
                for trace_key, diag_payload in turn_diagnostics.items():
                    if not trace_key or not isinstance(diag_payload, Mapping):
                        continue
                    masked_json = json.dumps(
                        mask_diagnostics_payload(dict(diag_payload)),
                        ensure_ascii=False,
                    )
                    cur = self._db.conn.execute(
                        """
                        UPDATE thread_turns
                        SET diagnostics_json = ?, updated_at = ?
                        WHERE thread_id = ? AND trace_id = ?
                        """,
                        (masked_json, now, thread_id, str(trace_key)),
                    )
                    if cur.rowcount == 0:
                        next_row = self._db.conn.execute(
                            "SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_idx FROM thread_turns WHERE thread_id = ?",
                            (thread_id,),
                        ).fetchone()
                        next_idx = int(next_row["next_idx"]) if next_row is not None else 1
                        diag_turn_id = f"{thread_id}:diag-{trace_key}"
                        self._db.conn.execute(
                            """
                            INSERT INTO thread_turns (
                                turn_id, thread_id, turn_index, question, answer, status,
                                run_id, is_running, cancelled, trace_id, profile, sources_json,
                                diagnostics_json, created_at, updated_at
                            )
                            VALUES (?, ?, ?, '', '', 'sufficient', NULL, 0, 0, ?, 'adaptive_crag', '[]', ?, ?, ?)
                            ON CONFLICT(turn_id) DO UPDATE SET
                                diagnostics_json = excluded.diagnostics_json,
                                updated_at = excluded.updated_at
                            """,
                            (
                                diag_turn_id,
                                thread_id,
                                next_idx,
                                str(trace_key),
                                masked_json,
                                now,
                                now,
                            ),
                        )

            self._db.conn.commit()

        loaded = self.get_thread(thread_id)
        if loaded is not None:
            return loaded
        return {
            "thread_id": thread_id,
            "title": resolved_title,
            "slot_state": slot_state,
            "turn_history": turn_history,
            "turn_summaries": summaries_val,
            "turns": turns or [],
            "created_at": iso_utc(created_at),
            "updated_at": iso_utc(now),
            "expires_at": iso_utc(expires_at),
        }

    def delete_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> bool:
        """지정 스레드(및 ON DELETE CASCADE 자식 턴)를 삭제하고 삭제 여부를 반환한다."""
        with self._db.lock:
            if owner_token_hash is not None:
                cur = self._db.conn.execute(
                    "DELETE FROM threads WHERE thread_id = ? AND owner_token_hash = ?",
                    (thread_id, owner_token_hash),
                )
            else:
                cur = self._db.conn.execute(
                    "DELETE FROM threads WHERE thread_id = ?",
                    (thread_id,),
                )
            self._db.conn.commit()
            return cur.rowcount > 0
