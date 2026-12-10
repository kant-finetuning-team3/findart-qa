"""스레드 안전 정규화 SQLite WAL 저장소(세션 소유 스레드·턴·일일 예산·IP 레이트리밋·피드백·runs.jsonl)."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from src.service.masking import mask_pii, mask_pii_payload

_KST = timezone(timedelta(hours=9))
_DIAGNOSTICS_PRESERVED_KEYS: frozenset[str] = frozenset(
    {"trace_id", "langfuse_trace_url", "document_id"}
)
_DEFAULT_THREAD_TITLE_MAX_LEN = 80
_ORPHAN_INTERRUPTED_ERROR_CODE = "run_interrupted"
_ORPHAN_INTERRUPTED_ERROR_MESSAGE = "응답 생성이 중단되었습니다. 다시 시도해 주세요."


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


def _mask_diagnostics_payload(obj: Any) -> Any:
    """식별자 키(trace_id·langfuse_trace_url·document_id)를 보존하며 진단 페이로드의 PII를 마스킹한다."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {
            key: (value if key in _DIAGNOSTICS_PRESERVED_KEYS else _mask_diagnostics_payload(value))
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [_mask_diagnostics_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_mask_diagnostics_payload(item) for item in obj)
    return obj


@dataclass(frozen=True)
class RateLimitDecision:
    """IP 슬라이딩 윈도우 레이트리밋 판정 결과."""

    allowed: bool
    remaining: int
    limit: int
    retry_after_seconds: int = 0


@dataclass(frozen=True)
class BudgetDecision:
    """일일 채팅 호출 예산 판정 결과."""

    allowed: bool
    used: int
    limit: int
    remaining: int
    day_key: str


def extract_client_ip(
    headers: Mapping[str, str] | None,
    fallback_host: str | None = None,
) -> str:
    """요청 헤더에서 X-Real-IP를 최우선으로 추출하고 없으면 X-Forwarded-For/소켓 주소를 사용한다."""
    if headers:
        lowered = {k.lower(): v for k, v in headers.items()}
        real_ip = lowered.get("x-real-ip", "").strip()
        if real_ip:
            return real_ip
        forwarded = lowered.get("x-forwarded-for", "").strip()
        if forwarded:
            first_hop = forwarded.split(",", 1)[0].strip()
            if first_hop:
                return first_hop
    if fallback_host and fallback_host.strip():
        return fallback_host.strip()
    return "unknown"


def _iso_utc(epoch: float) -> str:
    """유닉스 타임스탬프를 UTC ISO-8601 문자열로 변환한다."""
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat()


def _day_key_kst(epoch: float) -> str:
    """유닉스 타임스탬프를 한국 표준시(KST) 기준 YYYY-MM-DD 날짜 키로 변환한다."""
    return datetime.fromtimestamp(epoch, tz=_KST).strftime("%Y-%m-%d")


class ServiceStorage:
    """WAL 모드 정규화 SQLite(`threads`+`thread_turns`)와 로컬 runs.jsonl 로그를 관리하는 저장소."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        runs_jsonl_path: Path | str | None = None,
        thread_ttl_hours: int = 168,
        max_threads_per_session: int = 24,
        daily_chat_limit: int = 300,
        rate_limit_per_min: int = 20,
        debug_pin_rate_limit_per_min: int = 5,
        feedback_rate_limit_per_min: int = 30,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.runs_jsonl_path = (
            Path(runs_jsonl_path)
            if runs_jsonl_path is not None
            else self.db_path.parent / "runs.jsonl"
        )
        self.thread_ttl_seconds = max(1, int(thread_ttl_hours)) * 3600.0
        self.max_threads_per_session = max(1, int(max_threads_per_session))
        self.daily_chat_limit = max(0, int(daily_chat_limit))
        self.rate_limit_per_min = max(0, int(rate_limit_per_min))
        self.debug_pin_rate_limit_per_min = max(0, int(debug_pin_rate_limit_per_min))
        self.feedback_rate_limit_per_min = max(0, int(feedback_rate_limit_per_min))
        self._scope_limits: dict[str, int] = {
            "chat": self.rate_limit_per_min,
            "debug_pin": self.debug_pin_rate_limit_per_min,
            "feedback": self.feedback_rate_limit_per_min,
        }
        self._clock: Callable[[], float] = clock or time.time
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """WAL 저널 모드·정규화 스레드 테이블 및 무손실 구 스키마 마이그레이션을 수행한다."""
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")

            # 구버전 threads 테이블에 owner_token_hash가 없으면 클린 컷으로 정규화 테이블을 재구성한다.
            # daily_budget·rate_limits·feedback 테이블과 데이터는 그대로 보존한다.
            has_threads_table = (
                self._conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'threads'"
                ).fetchone()
                is not None
            )
            if has_threads_table:
                thread_cols = {
                    str(r["name"])
                    for r in self._conn.execute("PRAGMA table_info(threads)").fetchall()
                }
                if "owner_token_hash" not in thread_cols:
                    self._conn.execute("DROP TABLE IF EXISTS thread_turns")
                    self._conn.execute("DROP TABLE IF EXISTS threads")

            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    thread_id TEXT PRIMARY KEY,
                    owner_token_hash TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    slot_state_json TEXT NOT NULL DEFAULT '{}',
                    turn_history_json TEXT NOT NULL DEFAULT '[]',
                    turn_summaries_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_threads_owner_updated
                    ON threads (owner_token_hash, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_threads_expires_at
                    ON threads (expires_at);

                CREATE TABLE IF NOT EXISTS thread_turns (
                    turn_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'sufficient',
                    run_id TEXT,
                    is_running INTEGER NOT NULL DEFAULT 0,
                    cancelled INTEGER NOT NULL DEFAULT 0,
                    trace_id TEXT NOT NULL DEFAULT '',
                    profile TEXT NOT NULL DEFAULT 'adaptive_crag',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    model_version TEXT,
                    latency_ms REAL,
                    error_code TEXT,
                    error_message TEXT,
                    feedback_rating TEXT,
                    diagnostics_json TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES threads(thread_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_thread_turns_thread_order
                    ON thread_turns (thread_id, turn_index ASC);
                CREATE INDEX IF NOT EXISTS idx_thread_turns_trace_id
                    ON thread_turns (trace_id);

                CREATE TABLE IF NOT EXISTS daily_budget (
                    day_key TEXT PRIMARY KEY,
                    chat_count INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rate_limits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL DEFAULT 'chat',
                    client_ip TEXT NOT NULL,
                    ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_rate_limits_ip_ts
                    ON rate_limits (client_ip, ts);

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    thread_id TEXT,
                    rating TEXT NOT NULL,
                    comment TEXT,
                    langfuse_exported INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_trace_id
                    ON feedback (trace_id);
                """
            )
            # 기존 SQLite DB와의 하위 호환을 위해 rate_limits.scope 컬럼 누락 시 마이그레이션한다.
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(rate_limits)").fetchall()
            }
            if "scope" not in cols:
                self._conn.execute(
                    "ALTER TABLE rate_limits ADD COLUMN scope TEXT NOT NULL DEFAULT 'chat'"
                )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rate_limits_scope_ip_ts "
                "ON rate_limits (scope, client_ip, ts)"
            )
            self._conn.commit()

    def close(self) -> None:
        """SQLite 연결을 안전하게 닫는다."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _prune_session_threads_locked(self, owner_token_hash: str, now: float) -> int:
        """만료 스레드와 세션당 최대 상한 초과 최오래된 스레드를 정리한다(호출부 락 보유 전제)."""
        self._conn.execute("DELETE FROM threads WHERE expires_at <= ?", (now,))
        rows = self._conn.execute(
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
        self._conn.executemany(
            "DELETE FROM threads WHERE thread_id = ?",
            [(tid,) for tid in excess_ids],
        )
        return len(excess_ids)

    def purge_expired_threads(self, now: float | None = None) -> int:
        """TTL이 만료된 스레드 레코드를 일괄 삭제하고 삭제 건수를 반환한다."""
        current = self._clock() if now is None else now
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM threads WHERE expires_at <= ?",
                (current,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def thread_exists(self, thread_id: str) -> bool:
        """만료되지 않은 지정 스레드가 존재하는지 확인한다."""
        now = self._clock()
        with self._lock:
            row = self._conn.execute(
                "SELECT expires_at FROM threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return False
            if float(row["expires_at"]) <= now:
                self._conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
                self._conn.commit()
                return False
            return True

    def is_thread_owned_by(self, thread_id: str, owner_token_hash: str) -> bool:
        """만료되지 않은 지정 스레드가 주어진 세션 해시 소유인지 상수 시간으로 검증한다."""
        now = self._clock()
        with self._lock:
            row = self._conn.execute(
                "SELECT owner_token_hash, expires_at FROM threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return False
            if float(row["expires_at"]) <= now:
                self._conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
                self._conn.commit()
                return False
            return hmac.compare_digest(str(row["owner_token_hash"]), owner_token_hash)

    def list_threads(self, owner_token_hash: str) -> list[dict[str, Any]]:
        """세션 소유 스레드 목록을 턴 본문·진단 컬럼을 조회하지 않고 경량 요약으로 반환한다."""
        now = self._clock()
        with self._lock:
            rows = self._conn.execute(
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
                    "created_at": _iso_utc(float(row["created_at"])),
                    "updated_at": _iso_utc(float(row["updated_at"])),
                    "expires_at": _iso_utc(float(row["expires_at"])),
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
        now = self._clock()
        with self._lock:
            row = self._conn.execute(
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
                self._conn.execute(
                    "DELETE FROM threads WHERE thread_id = ?",
                    (thread_id,),
                )
                self._conn.commit()
                return None
            if owner_token_hash is not None and not hmac.compare_digest(
                str(row["owner_token_hash"]),
                owner_token_hash,
            ):
                return None

            # 일반 조회에서는 diagnostics_json 컬럼을 SELECT 목록에서 완전히 제외한다.
            turn_rows = self._conn.execute(
                """
                SELECT
                    turn_id, turn_index, question, answer, status,
                    run_id, is_running, cancelled, trace_id, profile,
                    sources_json, model_version, latency_ms,
                    error_code, error_message, feedback_rating, created_at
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
                    "created_at": _iso_utc(float(t["created_at"])),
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
                "created_at": _iso_utc(float(row["created_at"])),
                "updated_at": _iso_utc(float(row["updated_at"])),
                "expires_at": _iso_utc(float(row["expires_at"])),
            }

    def get_thread_diagnostics(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> dict[str, Any] | None:
        """지정 스레드 턴에 저장된 trace_id별 진단 맵만 소유권·TTL 확인 후 반환한다."""
        now = self._clock()
        with self._lock:
            row = self._conn.execute(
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
                self._conn.execute(
                    "DELETE FROM threads WHERE thread_id = ?",
                    (thread_id,),
                )
                self._conn.commit()
                return None
            if owner_token_hash is not None and not hmac.compare_digest(
                str(row["owner_token_hash"]),
                owner_token_hash,
            ):
                return None

            diag_rows = self._conn.execute(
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
                "updated_at": _iso_utc(float(row["updated_at"])),
                "expires_at": _iso_utc(float(row["expires_at"])),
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
        now = self._clock()
        expires_at = now + self.thread_ttl_seconds
        with self._lock:
            self._conn.execute("DELETE FROM threads WHERE expires_at <= ?", (now,))
            existing_thread = self._conn.execute(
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
                    raise PermissionError("요청한 스레드에 대한 세션 소유권이 없습니다.")
                thread_created_at = float(existing_thread["created_at"])
                resolved_title = str(existing_thread["title"] or "")
                if not resolved_title:
                    resolved_title = (
                        title.strip() if title and title.strip() else _derive_thread_title(question)
                    )
                self._conn.execute(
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
                self._conn.execute(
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

            existing_turn = self._conn.execute(
                """
                SELECT thread_id, turn_index, created_at
                FROM thread_turns
                WHERE turn_id = ?
                """,
                (resolved_turn_id,),
            ).fetchone()

            if existing_turn is not None:
                if str(existing_turn["thread_id"]) != thread_id:
                    raise PermissionError(
                        "다른 스레드에 속한 턴은 재시도하거나 덮어쓸 수 없습니다."
                    )
                turn_index = int(existing_turn["turn_index"])
                turn_created_at = float(existing_turn["created_at"])
                self._conn.execute(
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
                next_row = self._conn.execute(
                    "SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_idx FROM thread_turns WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                turn_index = int(next_row["next_idx"]) if next_row is not None else 1
                turn_created_at = now
                self._conn.execute(
                    """
                    INSERT INTO thread_turns (
                        turn_id, thread_id, turn_index, question, answer, status,
                        run_id, is_running, cancelled, trace_id, profile, sources_json,
                        model_version, latency_ms, error_code, error_message,
                        feedback_rating, diagnostics_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, '', 'sufficient', ?, ?, 0, ?, ?, '[]', NULL, NULL, NULL, NULL, NULL, NULL, ?, ?)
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

            self._conn.commit()

        return {
            "thread_id": thread_id,
            "turn_id": resolved_turn_id,
            "turn_index": turn_index,
            "run_id": run_id,
            "running": bool(is_running),
            "title": resolved_title,
            "created_at": _iso_utc(thread_created_at),
            "turn_created_at": _iso_utc(turn_created_at),
            "updated_at": _iso_utc(now),
            "expires_at": _iso_utc(expires_at),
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
    ) -> dict[str, Any] | None:
        """실행 중 턴을 완료·오류·취소 상태로 마감하고 슬롯·히스토리·선택적 진단을 반영한다."""
        now = self._clock()
        expires_at = now + self.thread_ttl_seconds
        with self._lock:
            thread_row = self._conn.execute(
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

            turn_row = self._conn.execute(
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
            # 취소된 턴에는 진단을 저장하지 않으며, 정상·오류 턴은 PII 마스킹 후 저장한다.
            if cancelled:
                resolved_diag_json: str | None = None
            elif diagnostics is not None:
                resolved_diag_json = json.dumps(
                    _mask_diagnostics_payload(dict(diagnostics)),
                    ensure_ascii=False,
                )
            else:
                resolved_diag_json = turn_row["diagnostics_json"]

            self._conn.execute(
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
            self._conn.execute(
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
            self._conn.commit()

        return {
            "thread_id": thread_id,
            "turn_id": turn_id,
            "turn_index": int(turn_row["turn_index"]),
            "status": status,
            "running": False,
            "cancelled": bool(cancelled),
            "trace_id": resolved_trace_id,
            "updated_at": _iso_utc(now),
            "expires_at": _iso_utc(expires_at),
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
        now = self._clock()
        with self._lock:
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
            cur = self._conn.execute(
                f"UPDATE thread_turns SET feedback_rating = ?, updated_at = ? WHERE {where_sql}",
                params,
            )
            self._conn.commit()
            return cur.rowcount > 0

    def reconcile_orphaned_running_turns(
        self,
        thread_id: str,
        active_run_ids: Iterable[str],
    ) -> int:
        """인메모리 활성 Run 목록에 없는 고아 running 턴을 중단 상태로 자동 마감한다."""
        active_set = {rid for rid in active_run_ids if rid}
        now = self._clock()
        with self._lock:
            rows = self._conn.execute(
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
            self._conn.executemany(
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
            self._conn.commit()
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
        now = self._clock()
        expires_at = now + self.thread_ttl_seconds
        with self._lock:
            self._conn.execute("DELETE FROM threads WHERE expires_at <= ?", (now,))
            existing = self._conn.execute(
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
                    raise PermissionError("요청한 스레드에 대한 세션 소유권이 없습니다.")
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

            self._conn.execute(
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
                    self._conn.execute(
                        """
                        INSERT INTO thread_turns (
                            turn_id, thread_id, turn_index, question, answer, status,
                            run_id, is_running, cancelled, trace_id, profile, sources_json,
                            model_version, latency_ms, error_code, error_message,
                            feedback_rating, diagnostics_json, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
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
                            t_created,
                            now,
                        ),
                    )

            if turn_diagnostics is not None:
                for trace_key, diag_payload in turn_diagnostics.items():
                    if not trace_key or not isinstance(diag_payload, Mapping):
                        continue
                    masked_json = json.dumps(
                        _mask_diagnostics_payload(dict(diag_payload)),
                        ensure_ascii=False,
                    )
                    cur = self._conn.execute(
                        """
                        UPDATE thread_turns
                        SET diagnostics_json = ?, updated_at = ?
                        WHERE thread_id = ? AND trace_id = ?
                        """,
                        (masked_json, now, thread_id, str(trace_key)),
                    )
                    if cur.rowcount == 0:
                        next_row = self._conn.execute(
                            "SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_idx FROM thread_turns WHERE thread_id = ?",
                            (thread_id,),
                        ).fetchone()
                        next_idx = int(next_row["next_idx"]) if next_row is not None else 1
                        diag_turn_id = f"{thread_id}:diag-{trace_key}"
                        self._conn.execute(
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

            self._conn.commit()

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
            "created_at": _iso_utc(created_at),
            "updated_at": _iso_utc(now),
            "expires_at": _iso_utc(expires_at),
        }

    def delete_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> bool:
        """지정 스레드(및 ON DELETE CASCADE 자식 턴)를 삭제하고 삭제 여부를 반환한다."""
        with self._lock:
            if owner_token_hash is not None:
                cur = self._conn.execute(
                    "DELETE FROM threads WHERE thread_id = ? AND owner_token_hash = ?",
                    (thread_id, owner_token_hash),
                )
            else:
                cur = self._conn.execute(
                    "DELETE FROM threads WHERE thread_id = ?",
                    (thread_id,),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def _resolve_scope_limit(self, scope: str, limit_per_min: int | None) -> int:
        """스코프별 기본 레이트리밋 한도를 반환한다."""
        if limit_per_min is not None:
            return max(0, int(limit_per_min))
        return self._scope_limits.get(scope, self.rate_limit_per_min)

    def check_rate_limit(
        self,
        client_ip: str,
        *,
        scope: str = "chat",
        limit_per_min: int | None = None,
        window_seconds: float = 60.0,
    ) -> RateLimitDecision:
        """타임스탬프를 기록하지 않고 스코프·IP별 슬라이딩 윈도우 잔여 한도만 검사한다."""
        limit = self._resolve_scope_limit(scope, limit_per_min)
        if limit == 0:
            return RateLimitDecision(allowed=True, remaining=0, limit=0, retry_after_seconds=0)

        now = self._clock()
        cutoff = now - window_seconds
        with self._lock:
            self._conn.execute(
                "DELETE FROM rate_limits WHERE scope = ? AND ts <= ?",
                (scope, cutoff),
            )
            rows = self._conn.execute(
                "SELECT ts FROM rate_limits WHERE scope = ? AND client_ip = ? ORDER BY ts ASC",
                (scope, client_ip),
            ).fetchall()
            count = len(rows)
            self._conn.commit()
            if count >= limit:
                oldest_ts = float(rows[0]["ts"])
                retry_after = max(1, math.ceil(oldest_ts + window_seconds - now))
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    limit=limit,
                    retry_after_seconds=retry_after,
                )
            return RateLimitDecision(
                allowed=True,
                remaining=max(0, limit - count),
                limit=limit,
                retry_after_seconds=0,
            )

    def check_and_record_rate_limit(
        self,
        client_ip: str,
        *,
        scope: str = "chat",
        limit_per_min: int | None = None,
        window_seconds: float = 60.0,
    ) -> RateLimitDecision:
        """스코프·IP별 슬라이딩 윈도우 요청 횟수를 검사하고 허용 시 타임스탬프를 기록한다."""
        limit = self._resolve_scope_limit(scope, limit_per_min)
        if limit == 0:
            return RateLimitDecision(allowed=True, remaining=0, limit=0, retry_after_seconds=0)

        now = self._clock()
        cutoff = now - window_seconds
        with self._lock:
            self._conn.execute(
                "DELETE FROM rate_limits WHERE scope = ? AND ts <= ?",
                (scope, cutoff),
            )
            rows = self._conn.execute(
                "SELECT ts FROM rate_limits WHERE scope = ? AND client_ip = ? ORDER BY ts ASC",
                (scope, client_ip),
            ).fetchall()
            count = len(rows)
            if count >= limit:
                oldest_ts = float(rows[0]["ts"])
                retry_after = max(1, math.ceil(oldest_ts + window_seconds - now))
                self._conn.commit()
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    limit=limit,
                    retry_after_seconds=retry_after,
                )

            self._conn.execute(
                "INSERT INTO rate_limits (scope, client_ip, ts) VALUES (?, ?, ?)",
                (scope, client_ip, now),
            )
            self._conn.commit()
            return RateLimitDecision(
                allowed=True,
                remaining=max(0, limit - count - 1),
                limit=limit,
                retry_after_seconds=0,
            )

    def get_daily_budget_usage(self, day_key: str | None = None) -> int:
        """오늘(또는 지정 날짜)의 누적 채팅 호출 횟수를 반환한다."""
        key = day_key or _day_key_kst(self._clock())
        with self._lock:
            row = self._conn.execute(
                "SELECT chat_count FROM daily_budget WHERE day_key = ?",
                (key,),
            ).fetchone()
            return int(row["chat_count"]) if row else 0

    def check_and_consume_daily_budget(
        self,
        *,
        limit: int | None = None,
    ) -> BudgetDecision:
        """일일 채팅 예산을 원자적으로 검사하고 한도 이내일 때만 1건 차감한다."""
        max_limit = self.daily_chat_limit if limit is None else max(0, limit)
        now = self._clock()
        day_key = _day_key_kst(now)

        with self._lock:
            row = self._conn.execute(
                "SELECT chat_count FROM daily_budget WHERE day_key = ?",
                (day_key,),
            ).fetchone()
            used = int(row["chat_count"]) if row else 0

            if max_limit > 0 and used >= max_limit:
                return BudgetDecision(
                    allowed=False,
                    used=used,
                    limit=max_limit,
                    remaining=0,
                    day_key=day_key,
                )

            new_used = used + 1
            self._conn.execute(
                """
                INSERT INTO daily_budget (day_key, chat_count, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(day_key) DO UPDATE SET
                    chat_count = excluded.chat_count,
                    updated_at = excluded.updated_at
                """,
                (day_key, new_used, now),
            )
            self._conn.commit()
            remaining = max(0, max_limit - new_used) if max_limit > 0 else 0
            return BudgetDecision(
                allowed=True,
                used=new_used,
                limit=max_limit,
                remaining=remaining,
                day_key=day_key,
            )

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
        now = self._clock()
        scrubbed_comment = mask_pii(comment) if comment is not None else None
        with self._lock:
            cur = self._conn.execute(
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
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def list_feedback(self, trace_id: str | None = None) -> list[dict[str, Any]]:
        """저장된 피드백 목록을 최신순(또는 trace_id 필터)으로 조회한다."""
        with self._lock:
            if trace_id is None:
                rows = self._conn.execute("SELECT * FROM feedback ORDER BY id ASC").fetchall()
            else:
                rows = self._conn.execute(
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
                    "created_at": _iso_utc(float(r["created_at"])),
                }
                for r in rows
            ]

    def append_run_log(self, record: dict[str, Any]) -> Path:
        """PII를 제거한 실행 요약을 로컬 runs.jsonl 폴백 로그에 안전하게 기록한다."""
        scrubbed = mask_pii_payload(dict(record))
        scrubbed.setdefault("logged_at", _iso_utc(self._clock()))
        line = json.dumps(scrubbed, ensure_ascii=False, default=str)
        with self._lock:
            self.runs_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.runs_jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return self.runs_jsonl_path
