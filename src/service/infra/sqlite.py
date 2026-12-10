"""단일 service.sqlite3 WAL 연결, RLock 동기화 및 스키마 마이그레이션 관리 모듈."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self


def iso_utc(epoch: float) -> str:
    """유닉스 타임스탬프를 UTC ISO-8601 문자열로 변환한다."""
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat()


class SQLiteDatabase:
    """service.sqlite3 단일 WAL 연결·RLock·정규화 스키마 초기화를 소유하는 공용 DB 핸들."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.clock: Callable[[], float] = clock or time.time
        self.lock = threading.RLock()

        self.conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def now(self) -> float:
        """주입된 시계(clock) 기준 현재 유닉스 초를 반환한다."""
        return self.clock()

    def _init_schema(self) -> None:
        """WAL 저널 모드·정규화 스레드 테이블 및 무손실 구 스키마 마이그레이션을 수행한다."""
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA busy_timeout=5000")

            # 구버전 threads 테이블에 owner_token_hash가 없으면 클린 컷으로 정규화 테이블을 재구성한다.
            # daily_budget·rate_limits·feedback 테이블과 데이터는 그대로 보존한다.
            has_threads_table = (
                self.conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'threads'"
                ).fetchone()
                is not None
            )
            if has_threads_table:
                thread_cols = {
                    str(r["name"])
                    for r in self.conn.execute("PRAGMA table_info(threads)").fetchall()
                }
                if "owner_token_hash" not in thread_cols:
                    self.conn.execute("DROP TABLE IF EXISTS thread_turns")
                    self.conn.execute("DROP TABLE IF EXISTS threads")

            self.conn.executescript(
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
                    query_notice_json TEXT,
                    clarification_options_json TEXT,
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
                for r in self.conn.execute("PRAGMA table_info(rate_limits)").fetchall()
            }
            if "scope" not in cols:
                self.conn.execute(
                    "ALTER TABLE rate_limits ADD COLUMN scope TEXT NOT NULL DEFAULT 'chat'"
                )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rate_limits_scope_ip_ts "
                "ON rate_limits (scope, client_ip, ts)"
            )
            # 기존 SQLite DB와의 하위 호환을 위해 thread_turns 가드레일 메타 컬럼 누락 시 무손실 마이그레이션한다.
            turn_cols = {
                str(r["name"])
                for r in self.conn.execute("PRAGMA table_info(thread_turns)").fetchall()
            }
            if "query_notice_json" not in turn_cols:
                self.conn.execute("ALTER TABLE thread_turns ADD COLUMN query_notice_json TEXT")
            if "clarification_options_json" not in turn_cols:
                self.conn.execute(
                    "ALTER TABLE thread_turns ADD COLUMN clarification_options_json TEXT"
                )
            self.conn.commit()

    def close(self) -> None:
        """SQLite 연결을 안전하게 닫는다."""
        with self.lock:
            self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
