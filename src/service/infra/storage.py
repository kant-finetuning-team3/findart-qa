"""SQLiteDatabase와 4종 저장소/게이트를 조합하는 하위 호환 복합 저장소 래퍼."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from src.service.feedback.repository import FeedbackRepository
from src.service.infra.rate_limit import (
    BudgetDecision,
    RateLimitAndBudgetStore,
    RateLimitDecision,
    extract_client_ip,
)
from src.service.infra.run_log import RunAuditLogger
from src.service.infra.sqlite import SQLiteDatabase
from src.service.threads.repository import ThreadRepository, hash_session_token

__all__ = [
    "BudgetDecision",
    "RateLimitDecision",
    "ServiceStorage",
    "extract_client_ip",
    "hash_session_token",
]


class ServiceStorage:
    """단일 SQLiteDatabase와 4개 저장소/게이트(threads·feedback·rate_limit·run_logger)를 조합하는 래퍼."""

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
        db: SQLiteDatabase | None = None,
    ) -> None:
        self.db: SQLiteDatabase = db or SQLiteDatabase(db_path, clock=clock)
        self.db_path = self.db.db_path
        self.runs_jsonl_path = (
            Path(runs_jsonl_path)
            if runs_jsonl_path is not None
            else self.db_path.parent / "runs.jsonl"
        )
        self.threads = ThreadRepository(
            self.db,
            thread_ttl_hours=thread_ttl_hours,
            max_threads_per_session=max_threads_per_session,
        )
        self.feedback = FeedbackRepository(self.db)
        self.rate_limit = RateLimitAndBudgetStore(
            self.db,
            daily_chat_limit=daily_chat_limit,
            rate_limit_per_min=rate_limit_per_min,
            debug_pin_rate_limit_per_min=debug_pin_rate_limit_per_min,
            feedback_rate_limit_per_min=feedback_rate_limit_per_min,
        )
        self.run_logger = RunAuditLogger(
            self.runs_jsonl_path,
            clock=self.db.clock,
            lock=self.db.lock,
        )
        self.thread_ttl_seconds = self.threads.thread_ttl_seconds
        self.max_threads_per_session = self.threads.max_threads_per_session
        self.daily_chat_limit = self.rate_limit.daily_chat_limit
        self.rate_limit_per_min = self.rate_limit.rate_limit_per_min
        self.debug_pin_rate_limit_per_min = self.rate_limit.debug_pin_rate_limit_per_min
        self.feedback_rate_limit_per_min = self.rate_limit.feedback_rate_limit_per_min

    @property
    def _conn(self) -> sqlite3.Connection:
        """기존 테스트 하위 호환을 위해 공유 SQLite 연결 핸들을 노출한다."""
        return self.db.conn

    @property
    def _lock(self) -> threading.RLock:
        """기존 테스트 하위 호환을 위해 공유 RLock을 노출한다."""
        return self.db.lock

    def close(self) -> None:
        """SQLite 연결을 안전하게 닫는다."""
        self.db.close()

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
        return self.threads.purge_expired_threads(now=now)

    def thread_exists(self, thread_id: str) -> bool:
        """만료되지 않은 지정 스레드가 존재하는지 확인한다."""
        return self.threads.thread_exists(thread_id)

    def is_thread_owned_by(self, thread_id: str, owner_token_hash: str) -> bool:
        """만료되지 않은 지정 스레드가 주어진 세션 해시 소유인지 상수 시간으로 검증한다."""
        return self.threads.is_thread_owned_by(thread_id, owner_token_hash)

    def list_threads(self, owner_token_hash: str) -> list[dict[str, Any]]:
        """세션 소유 스레드 목록을 턴 본문·진단 컬럼을 조회하지 않고 경량 요약으로 반환한다."""
        return self.threads.list_threads(owner_token_hash)

    def get_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> dict[str, Any] | None:
        """스레드 상태와 일반 턴 목록을 조회한다."""
        return self.threads.get_thread(thread_id, owner_token_hash=owner_token_hash)

    def get_thread_diagnostics(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> dict[str, Any] | None:
        """지정 스레드 턴에 저장된 trace_id별 진단 맵만 소유권·TTL 확인 후 반환한다."""
        return self.threads.get_thread_diagnostics(thread_id, owner_token_hash=owner_token_hash)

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
        """신규 턴 생성 또는 retry_turn_id 제자리 UPSERT를 수행한다."""
        return self.threads.start_turn(
            thread_id,
            owner_token_hash=owner_token_hash,
            question=question,
            turn_id=turn_id,
            retry_turn_id=retry_turn_id,
            run_id=run_id,
            profile=profile,
            trace_id=trace_id,
            is_running=is_running,
            title=title,
        )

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
        """실행 중 턴을 완료·오류·취소 상태로 마감한다."""
        return self.threads.finalize_turn(
            thread_id,
            turn_id,
            owner_token_hash=owner_token_hash,
            answer=answer,
            status=status,
            trace_id=trace_id,
            profile=profile,
            sources=sources,
            model_version=model_version,
            latency_ms=latency_ms,
            error_code=error_code,
            error_message=error_message,
            cancelled=cancelled,
            slot_state=slot_state,
            turn_history=turn_history,
            turn_summaries=turn_summaries,
            diagnostics=diagnostics,
            query_notice=query_notice,
            clarification_options=clarification_options,
        )

    def update_turn_feedback(
        self,
        trace_id: str,
        rating: str,
        *,
        owner_token_hash: str | None = None,
        thread_id: str | None = None,
    ) -> bool:
        """지정 trace_id에 해당하는 턴의 피드백 평가를 갱신한다."""
        return self.threads.update_turn_feedback(
            trace_id,
            rating,
            owner_token_hash=owner_token_hash,
            thread_id=thread_id,
        )

    def reconcile_orphaned_running_turns(
        self,
        thread_id: str,
        active_run_ids: Iterable[str],
    ) -> int:
        """인메모리 활성 Run 목록에 없는 고아 running 턴을 중단 상태로 자동 마감한다."""
        return self.threads.reconcile_orphaned_running_turns(thread_id, active_run_ids)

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
        """하위 호환용 스레드 저장 진입점으로 정규화 테이블에 기록한다."""
        return self.threads.save_thread(
            thread_id,
            slot_state=slot_state,
            turn_history=turn_history,
            turn_summaries=turn_summaries,
            turns=turns,
            turn_diagnostics=turn_diagnostics,
            owner_token_hash=owner_token_hash,
            title=title,
        )

    def delete_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> bool:
        """지정 스레드(및 ON DELETE CASCADE 자식 턴)를 삭제한다."""
        return self.threads.delete_thread(thread_id, owner_token_hash=owner_token_hash)

    def check_rate_limit(
        self,
        client_ip: str,
        *,
        scope: str = "chat",
        limit_per_min: int | None = None,
        window_seconds: float = 60.0,
    ) -> RateLimitDecision:
        """타임스탬프를 기록하지 않고 스코프·IP별 슬라이딩 윈도우 잔여 한도만 검사한다."""
        return self.rate_limit.check_rate_limit(
            client_ip,
            scope=scope,
            limit_per_min=limit_per_min,
            window_seconds=window_seconds,
        )

    def check_and_record_rate_limit(
        self,
        client_ip: str,
        *,
        scope: str = "chat",
        limit_per_min: int | None = None,
        window_seconds: float = 60.0,
    ) -> RateLimitDecision:
        """스코프·IP별 슬라이딩 윈도우 요청 횟수를 검사하고 허용 시 기록한다."""
        return self.rate_limit.check_and_record_rate_limit(
            client_ip,
            scope=scope,
            limit_per_min=limit_per_min,
            window_seconds=window_seconds,
        )

    def get_daily_budget_usage(self, day_key: str | None = None) -> int:
        """오늘(또는 지정 날짜)의 누적 채팅 호출 횟수를 반환한다."""
        return self.rate_limit.get_daily_budget_usage(day_key=day_key)

    def check_and_consume_daily_budget(
        self,
        *,
        limit: int | None = None,
    ) -> BudgetDecision:
        """일일 채팅 예산을 원자적으로 검사하고 한도 이내일 때만 1건 차감한다."""
        return self.rate_limit.check_and_consume_daily_budget(limit=limit)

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
        return self.feedback.save_feedback(
            trace_id=trace_id,
            rating=rating,
            thread_id=thread_id,
            comment=comment,
            langfuse_exported=langfuse_exported,
        )

    def list_feedback(self, trace_id: str | None = None) -> list[dict[str, Any]]:
        """저장된 피드백 목록을 최신순(또는 trace_id 필터)으로 조회한다."""
        return self.feedback.list_feedback(trace_id=trace_id)

    def append_run_log(self, record: dict[str, Any]) -> Path:
        """PII를 제거한 실행 요약을 로컬 runs.jsonl 폴백 로그에 안전하게 기록한다."""
        return self.run_logger.append_run_log(record)
