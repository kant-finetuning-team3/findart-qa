"""스레드 안전 SQLite WAL 저장소(스레드 TTL·일일 예산·IP 레이트리밋·피드백·runs.jsonl)."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from src.service.masking import mask_pii, mask_pii_payload

_KST = timezone(timedelta(hours=9))
_DIAGNOSTICS_PRESERVED_KEYS: frozenset[str] = frozenset(
    {"trace_id", "langfuse_trace_url", "document_id"}
)


def _mask_diagnostics_payload(obj: Any) -> Any:
    """식별자 키(trace_id·langfuse_trace_url·document_id)를 보존하며 진단 페이로드의 PII를 마스킹한다."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {
            key: (
                value
                if key in _DIAGNOSTICS_PRESERVED_KEYS
                else _mask_diagnostics_payload(value)
            )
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
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _day_key_kst(epoch: float) -> str:
    """유닉스 타임스탬프를 한국 표준시(KST) 기준 YYYY-MM-DD 날짜 키로 변환한다."""
    return datetime.fromtimestamp(epoch, tz=_KST).strftime("%Y-%m-%d")


class ServiceStorage:
    """WAL 모드 SQLite와 로컬 runs.jsonl 폴백 로그를 관리하는 스레드 안전 저장소."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        runs_jsonl_path: Path | str | None = None,
        thread_ttl_hours: int = 24,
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
        """WAL 저널 모드 및 서비스 테이블·인덱스를 초기화한다."""
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    thread_id TEXT PRIMARY KEY,
                    slot_state_json TEXT NOT NULL DEFAULT '{}',
                    turn_history_json TEXT NOT NULL DEFAULT '[]',
                    turn_summaries_json TEXT NOT NULL DEFAULT '[]',
                    turns_json TEXT NOT NULL DEFAULT '[]',
                    turn_diagnostics_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_threads_expires_at
                    ON threads (expires_at);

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
            # 기존 SQLite DB와의 하위 호환을 위해 threads.turn_diagnostics_json 컬럼 누락 시 마이그레이션한다.
            thread_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(threads)").fetchall()
            }
            if "turn_diagnostics_json" not in thread_cols:
                self._conn.execute(
                    "ALTER TABLE threads ADD COLUMN turn_diagnostics_json TEXT NOT NULL DEFAULT '{}'"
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

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        """스레드를 조회하되 TTL이 만료되었으면 즉시 삭제하고 None을 반환한다."""
        now = self._clock()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT thread_id, slot_state_json, turn_history_json,
                       turn_summaries_json, turns_json,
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
            return {
                "thread_id": str(row["thread_id"]),
                "slot_state": json.loads(row["slot_state_json"]),
                "turn_history": json.loads(row["turn_history_json"]),
                "turn_summaries": json.loads(row["turn_summaries_json"]),
                "turns": json.loads(row["turns_json"]),
                "created_at": _iso_utc(float(row["created_at"])),
                "updated_at": _iso_utc(float(row["updated_at"])),
                "expires_at": _iso_utc(float(row["expires_at"])),
            }

    def get_thread_diagnostics(self, thread_id: str) -> dict[str, Any] | None:
        """지정 스레드에 저장된 trace_id별 진단 맵을 TTL 확인 후 반환한다."""
        now = self._clock()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT thread_id, turn_diagnostics_json, updated_at, expires_at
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
            raw_map = json.loads(row["turn_diagnostics_json"] or "{}")
            diagnostics_by_trace = raw_map if isinstance(raw_map, dict) else {}
            return {
                "thread_id": str(row["thread_id"]),
                "diagnostics_by_trace": diagnostics_by_trace,
                "updated_at": _iso_utc(float(row["updated_at"])),
                "expires_at": _iso_utc(float(row["expires_at"])),
            }

    def save_thread(
        self,
        thread_id: str,
        *,
        slot_state: dict[str, Any],
        turn_history: list[dict[str, Any]],
        turn_summaries: list[dict[str, Any]] | None = None,
        turns: list[dict[str, Any]] | None = None,
        turn_diagnostics: Mapping[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """스레드 상태·턴 이력·진단 정보를 저장하고 만료 시각을 TTL만큼 연장한다."""
        now = self._clock()
        expires_at = now + self.thread_ttl_seconds
        with self._lock:
            self._conn.execute("DELETE FROM threads WHERE expires_at <= ?", (now,))
            existing = self._conn.execute(
                """
                SELECT created_at, turn_summaries_json, turns_json, turn_diagnostics_json
                FROM threads
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            created_at = float(existing["created_at"]) if existing else now
            summaries_val = (
                turn_summaries
                if turn_summaries is not None
                else (json.loads(existing["turn_summaries_json"]) if existing else [])
            )
            turns_val = (
                turns
                if turns is not None
                else (json.loads(existing["turns_json"]) if existing else [])
            )
            existing_diag_raw = (
                json.loads(existing["turn_diagnostics_json"] or "{}")
                if existing
                else {}
            )
            merged_diagnostics: dict[str, Any] = (
                dict(existing_diag_raw) if isinstance(existing_diag_raw, dict) else {}
            )
            if turn_diagnostics is not None:
                for trace_key, diag_payload in turn_diagnostics.items():
                    if trace_key and isinstance(diag_payload, Mapping):
                        merged_diagnostics[str(trace_key)] = _mask_diagnostics_payload(
                            dict(diag_payload)
                        )

            self._conn.execute(
                """
                INSERT INTO threads (
                    thread_id, slot_state_json, turn_history_json,
                    turn_summaries_json, turns_json, turn_diagnostics_json,
                    created_at, updated_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    slot_state_json = excluded.slot_state_json,
                    turn_history_json = excluded.turn_history_json,
                    turn_summaries_json = excluded.turn_summaries_json,
                    turns_json = excluded.turns_json,
                    turn_diagnostics_json = excluded.turn_diagnostics_json,
                    updated_at = excluded.updated_at,
                    expires_at = excluded.expires_at
                """,
                (
                    thread_id,
                    json.dumps(slot_state, ensure_ascii=False),
                    json.dumps(turn_history, ensure_ascii=False),
                    json.dumps(summaries_val, ensure_ascii=False),
                    json.dumps(turns_val, ensure_ascii=False),
                    json.dumps(merged_diagnostics, ensure_ascii=False),
                    created_at,
                    now,
                    expires_at,
                ),
            )
            self._conn.commit()

        return {
            "thread_id": thread_id,
            "slot_state": slot_state,
            "turn_history": turn_history,
            "turn_summaries": summaries_val,
            "turns": turns_val,
            "created_at": _iso_utc(created_at),
            "updated_at": _iso_utc(now),
            "expires_at": _iso_utc(expires_at),
        }

    def delete_thread(self, thread_id: str) -> bool:
        """지정 스레드를 삭제하고 기존 레코드 존재 여부를 반환한다."""
        with self._lock:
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
                rows = self._conn.execute(
                    "SELECT * FROM feedback ORDER BY id ASC"
                ).fetchall()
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
