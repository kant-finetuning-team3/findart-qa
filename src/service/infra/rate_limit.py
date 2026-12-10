"""IP 슬라이딩 윈도우 레이트리밋, KST 일일 채팅 예산 저장소 및 클라이언트 IP 추출 모듈."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from src.service.infra.sqlite import SQLiteDatabase

_KST = timezone(timedelta(hours=9))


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


def _day_key_kst(epoch: float) -> str:
    """유닉스 타임스탬프를 한국 표준시(KST) 기준 YYYY-MM-DD 날짜 키로 변환한다."""
    return datetime.fromtimestamp(epoch, tz=_KST).strftime("%Y-%m-%d")


class RateLimitAndBudgetStore:
    """공유 SQLiteDatabase 위에서 스코프별 IP 레이트리밋과 KST 일일 채팅 예산을 관리한다."""

    def __init__(
        self,
        db: SQLiteDatabase,
        *,
        daily_chat_limit: int = 300,
        rate_limit_per_min: int = 20,
        debug_pin_rate_limit_per_min: int = 5,
        feedback_rate_limit_per_min: int = 30,
    ) -> None:
        self._db = db
        self.daily_chat_limit = max(0, int(daily_chat_limit))
        self.rate_limit_per_min = max(0, int(rate_limit_per_min))
        self.debug_pin_rate_limit_per_min = max(0, int(debug_pin_rate_limit_per_min))
        self.feedback_rate_limit_per_min = max(0, int(feedback_rate_limit_per_min))
        self._scope_limits: dict[str, int] = {
            "chat": self.rate_limit_per_min,
            "debug_pin": self.debug_pin_rate_limit_per_min,
            "feedback": self.feedback_rate_limit_per_min,
        }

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

        now = self._db.now()
        cutoff = now - window_seconds
        with self._db.lock:
            self._db.conn.execute(
                "DELETE FROM rate_limits WHERE scope = ? AND ts <= ?",
                (scope, cutoff),
            )
            rows = self._db.conn.execute(
                "SELECT ts FROM rate_limits WHERE scope = ? AND client_ip = ? ORDER BY ts ASC",
                (scope, client_ip),
            ).fetchall()
            count = len(rows)
            self._db.conn.commit()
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

        now = self._db.now()
        cutoff = now - window_seconds
        with self._db.lock:
            self._db.conn.execute(
                "DELETE FROM rate_limits WHERE scope = ? AND ts <= ?",
                (scope, cutoff),
            )
            rows = self._db.conn.execute(
                "SELECT ts FROM rate_limits WHERE scope = ? AND client_ip = ? ORDER BY ts ASC",
                (scope, client_ip),
            ).fetchall()
            count = len(rows)
            if count >= limit:
                oldest_ts = float(rows[0]["ts"])
                retry_after = max(1, math.ceil(oldest_ts + window_seconds - now))
                self._db.conn.commit()
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    limit=limit,
                    retry_after_seconds=retry_after,
                )

            self._db.conn.execute(
                "INSERT INTO rate_limits (scope, client_ip, ts) VALUES (?, ?, ?)",
                (scope, client_ip, now),
            )
            self._db.conn.commit()
            return RateLimitDecision(
                allowed=True,
                remaining=max(0, limit - count - 1),
                limit=limit,
                retry_after_seconds=0,
            )

    def get_daily_budget_usage(self, day_key: str | None = None) -> int:
        """오늘(또는 지정 날짜)의 누적 채팅 호출 횟수를 반환한다."""
        key = day_key or _day_key_kst(self._db.now())
        with self._db.lock:
            row = self._db.conn.execute(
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
        now = self._db.now()
        day_key = _day_key_kst(now)

        with self._db.lock:
            row = self._db.conn.execute(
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
            self._db.conn.execute(
                """
                INSERT INTO daily_budget (day_key, chat_count, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(day_key) DO UPDATE SET
                    chat_count = excluded.chat_count,
                    updated_at = excluded.updated_at
                """,
                (day_key, new_used, now),
            )
            self._db.conn.commit()
            remaining = max(0, max_limit - new_used) if max_limit > 0 else 0
            return BudgetDecision(
                allowed=True,
                used=new_used,
                limit=max_limit,
                remaining=remaining,
                day_key=day_key,
            )
