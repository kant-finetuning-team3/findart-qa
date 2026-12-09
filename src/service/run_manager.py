"""백그라운드 Resumable RAG Run 오케스트레이션, 단조 seq SSE 리플레이, X-Run-Token 검증 및 TTL 청소 모듈."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from src.service.orchestrator import SSEEvent
from src.service.schemas import ChatRunCancelResponse, ChatRunCreateResponse, RunStatus

logger = logging.getLogger(__name__)

RunEventItem = SSEEvent | tuple[str, dict[str, Any]]
EventStreamFactory = Callable[[], AsyncIterator[RunEventItem]]


class RunNotFoundError(LookupError):
    """요청한 run_id가 존재하지 않거나 TTL 만료로 제거되었을 때 발생하는 예외."""


class RunForbiddenError(PermissionError):
    """X-Run-Token 헤더가 누락되었거나 Run의 비밀 토큰과 일치하지 않을 때 발생하는 예외."""


class RunCapacityError(RuntimeError):
    """동시 실행 중인 백그라운드 Run 수가 설정된 상한에 도달했을 때 발생하는 예외."""


async def _close_async_iterator(stream: Any) -> None:
    """비동기 제너레이터 또는 스트림의 정리 메서드를 안전하게 호출한다."""
    aclose = getattr(stream, "aclose", None)
    if callable(aclose):
        try:
            await aclose()
        except Exception as exc:  # noqa: BLE001
            logger.debug("비동기 스트림 aclose 정리 중 예외 무시: %s", exc)
        return
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            maybe_coro = close()
            if inspect.isawaitable(maybe_coro):
                await maybe_coro
        except Exception as exc:  # noqa: BLE001
            logger.debug("비동기 스트림 close 정리 중 예외 무시: %s", exc)


@dataclass(frozen=True, slots=True)
class RunEvent:
    """단조 증가 시퀀스 번호(seq)가 부여된 단일 SSE 이벤트 프레임."""

    seq: int
    event: str
    data: dict[str, Any]

    def to_sse(self) -> str:
        """표준 SSE wire 포맷(id + event + data + 빈 줄)으로 직렬화한다."""
        payload = json.dumps(self.data, ensure_ascii=False)
        return f"id: {self.seq}\nevent: {self.event}\ndata: {payload}\n\n"


@dataclass(slots=True)
class _RunRecord:
    """인메모리 버퍼에 보관되는 개별 백그라운드 Run 상태 레코드."""

    run_id: str
    run_token: str
    thread_id: str
    created_at: str
    created_monotonic: float
    status: RunStatus = "running"
    events: list[RunEvent] = field(default_factory=list)
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: asyncio.Task[None] | None = None
    finished_monotonic: float | None = None
    accumulated_answer: str = ""
    accumulated_sources: list[dict[str, Any]] = field(default_factory=list)
    trace_id: str | None = None
    terminal_emitted: bool = False
    cancel_requested: bool = False


class ChatRunManager:
    """HTTP 스트림과 분리된 백그라운드 Run 실행·리플레이·하트비트·취소·TTL 청소 관리자."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 600.0,
        max_buffered_runs: int = 200,
        max_concurrent_runs: int = 32,
        heartbeat_seconds: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._max_buffered_runs = int(max_buffered_runs)
        self._max_concurrent_runs = int(max_concurrent_runs)
        self._heartbeat_seconds = float(heartbeat_seconds)
        self._clock = clock
        self._runs: dict[str, _RunRecord] = {}

    async def start_run(
        self,
        event_factory: EventStreamFactory,
        *,
        thread_id: str | None = None,
    ) -> ChatRunCreateResponse:
        """독립 asyncio.Task로 백그라운드 Run을 시작하고 run_id·run_token을 발급한다."""
        self._evict_expired()

        active_count = sum(
            1 for record in self._runs.values() if record.status == "running"
        )
        if active_count >= self._max_concurrent_runs:
            logger.warning(
                "동시 실행 Run 상한 도달 (active=%d, limit=%d)",
                active_count,
                self._max_concurrent_runs,
            )
            raise RunCapacityError(
                "현재 요청이 몰려 처리가 지연되고 있습니다. 잠시 후 다시 질문해 주세요."
            )

        run_id = f"run_{secrets.token_urlsafe(18)}"
        run_token = secrets.token_urlsafe(24)
        resolved_thread_id = thread_id or f"thread-{secrets.token_hex(6)}"
        created_at = datetime.now(UTC).isoformat()

        record = _RunRecord(
            run_id=run_id,
            run_token=run_token,
            thread_id=resolved_thread_id,
            created_at=created_at,
            created_monotonic=self._clock(),
        )
        self._runs[run_id] = record
        self._evict_overflow()
        record.task = asyncio.create_task(
            self._execute_run(record, event_factory),
            name=f"findart-run-{run_id}",
        )

        return ChatRunCreateResponse(
            run_id=record.run_id,
            run_token=record.run_token,
            thread_id=record.thread_id,
            status=record.status,
            created_at=record.created_at,
        )

    def subscribe(
        self,
        run_id: str,
        *,
        run_token: str | None,
        after: int = 0,
    ) -> AsyncIterator[str]:
        """X-Run-Token 검증 후 seq > after 리플레이와 실시간 SSE 스트림(유휴 ping 포함)을 반환한다."""
        record = self._get_authorized_record(run_id, run_token=run_token)
        start_after = max(0, int(after))

        async def _stream() -> AsyncIterator[str]:
            cursor = start_after
            while True:
                pending: list[RunEvent] = []
                send_ping = False
                async with record.condition:
                    if cursor < len(record.events):
                        pending = list(record.events[cursor:])
                    elif record.status != "running":
                        return
                    else:
                        try:
                            await asyncio.wait_for(
                                record.condition.wait(),
                                timeout=self._heartbeat_seconds,
                            )
                        except TimeoutError:
                            send_ping = record.status == "running"

                if pending:
                    for ev in pending:
                        cursor = ev.seq
                        yield ev.to_sse()
                elif send_ping:
                    # 하트비트 코멘트는 seq를 증가시키지 않고 프록시 유휴 끊김만 방지한다.
                    yield ": ping\n\n"

        return _stream()

    async def cancel_run(
        self,
        run_id: str,
        *,
        run_token: str | None,
    ) -> ChatRunCancelResponse:
        """X-Run-Token 검증 후 실행 중인 Run 태스크를 멱등하게 취소하고 cancelled 이벤트를 발행한다."""
        record = self._get_authorized_record(run_id, run_token=run_token)
        if record.status != "running":
            return ChatRunCancelResponse(
                run_id=record.run_id,
                status=record.status,
                cancelled=False,
            )

        was_initiator = not record.cancel_requested
        record.cancel_requested = True

        task = record.task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        if record.status == "running":
            await self._finalize_cancelled(record)

        self._evict_expired()
        self._evict_overflow()

        return ChatRunCancelResponse(
            run_id=record.run_id,
            status=record.status,
            cancelled=was_initiator and record.status == "cancelled",
        )

    async def shutdown(self) -> None:
        """서비스 종료 시 실행 중인 모든 백그라운드 Run 태스크를 일괄 취소·정리한다."""
        active_tasks: list[asyncio.Task[None]] = []
        active_records: list[_RunRecord] = []
        for record in list(self._runs.values()):
            if record.task is not None and not record.task.done():
                record.cancel_requested = True
                record.task.cancel()
                active_tasks.append(record.task)
                active_records.append(record)

        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)

        for record in active_records:
            if record.status == "running":
                await self._finalize_cancelled(record)

    def _get_authorized_record(
        self,
        run_id: str,
        *,
        run_token: str | None,
    ) -> _RunRecord:
        """만료 Run 청소 후 run_id 존재 여부와 상수 시간 X-Run-Token 일치를 검증한다."""
        self._evict_expired()
        record = self._runs.get(run_id)
        if record is None:
            raise RunNotFoundError(
                "이전 응답 연결이 만료되었거나 찾을 수 없습니다."
            )
        if not run_token or not hmac.compare_digest(record.run_token, run_token):
            raise RunForbiddenError("응답 연결 인증에 실패했습니다.")
        return record

    async def _finalize_cancelled(self, record: _RunRecord) -> None:
        """취소 완료 상태와 누적된 부분 답변·출처를 담은 cancelled 터미널 이벤트를 브로드캐스트한다."""
        async with record.condition:
            if not record.terminal_emitted:
                ev = RunEvent(
                    seq=len(record.events) + 1,
                    event="cancelled",
                    data={
                        "run_id": record.run_id,
                        "thread_id": record.thread_id,
                        "trace_id": record.trace_id,
                        "status": "cancelled",
                        "answer": record.accumulated_answer,
                        "sources": list(record.accumulated_sources),
                    },
                )
                record.events.append(ev)
                record.terminal_emitted = True
            record.status = "cancelled"
            if record.finished_monotonic is None:
                record.finished_monotonic = self._clock()
            record.condition.notify_all()

    async def _execute_run(
        self,
        record: _RunRecord,
        event_factory: EventStreamFactory,
    ) -> None:
        """백그라운드 태스크에서 이벤트 스트림을 끝까지 소비하며 버퍼링·브로드캐스트한다."""
        stream = event_factory()
        try:
            async for item in stream:
                if isinstance(item, SSEEvent):
                    event_name = str(item.event)
                    data = dict(item.data)
                else:
                    raw_name, raw_data = item
                    event_name = str(raw_name)
                    data = dict(raw_data)

                # 취소 시 부분 답변·출처·추적 ID를 보존할 수 있도록 스트림 메타데이터를 누적한다.
                if event_name == "delta":
                    chunk = data.get("delta")
                    if not isinstance(chunk, str):
                        chunk = data.get("text")
                    if isinstance(chunk, str):
                        record.accumulated_answer += chunk
                elif event_name == "sources":
                    raw_sources = data.get("sources")
                    if isinstance(raw_sources, list):
                        record.accumulated_sources = [
                            dict(src) for src in raw_sources if isinstance(src, dict)
                        ]
                elif event_name == "status":
                    raw_trace_id = data.get("trace_id")
                    if isinstance(raw_trace_id, str) and raw_trace_id:
                        record.trace_id = raw_trace_id

                async with record.condition:
                    ev = RunEvent(
                        seq=len(record.events) + 1,
                        event=event_name,
                        data=data,
                    )
                    record.events.append(ev)
                    if event_name == "done":
                        record.status = "completed"
                        record.terminal_emitted = True
                    elif event_name == "error":
                        record.status = "failed"
                        record.terminal_emitted = True
                    elif event_name == "cancelled":
                        record.status = "cancelled"
                        record.terminal_emitted = True
                    record.condition.notify_all()

            async with record.condition:
                if record.status == "running":
                    record.status = "completed"
                if record.finished_monotonic is None:
                    record.finished_monotonic = self._clock()
                record.condition.notify_all()
        except asyncio.CancelledError:
            await _close_async_iterator(stream)
            await self._finalize_cancelled(record)
            raise
        except Exception:  # noqa: BLE001
            logger.exception(
                "백그라운드 응답 실행 중 예기치 않은 오류 (run_id=%s, thread_id=%s)",
                record.run_id,
                record.thread_id,
            )
            async with record.condition:
                if not record.terminal_emitted:
                    err_msg = (
                        "일시적인 서버 오류로 답변을 생성하지 못했습니다. "
                        "잠시 후 '다시 답변'을 눌러 다시 시도해 주세요."
                    )
                    ev = RunEvent(
                        seq=len(record.events) + 1,
                        event="error",
                        data={
                            "thread_id": record.thread_id,
                            "trace_id": record.trace_id,
                            "status": "model_call_failed",
                            "error_code": "internal_error",
                            "error_message": err_msg,
                            "message": err_msg,
                        },
                    )
                    record.events.append(ev)
                    record.terminal_emitted = True
                record.status = "failed"
                if record.finished_monotonic is None:
                    record.finished_monotonic = self._clock()
                record.condition.notify_all()
        finally:
            await _close_async_iterator(stream)
            self._evict_expired()
            self._evict_overflow()

    def _evict_expired(self) -> None:
        """완료·실패·취소 후 TTL이 경과한 Run 레코드를 메모리에서 제거한다."""
        now = self._clock()
        expired_ids = [
            run_id
            for run_id, record in self._runs.items()
            if record.status != "running"
            and record.finished_monotonic is not None
            and (now - record.finished_monotonic) >= self._ttl_seconds
        ]
        for run_id in expired_ids:
            self._runs.pop(run_id, None)

    def _evict_overflow(self) -> None:
        """버퍼 상한 초과 시 가장 오래전에 종료된 Run부터 순서대로 제거한다."""
        if len(self._runs) <= self._max_buffered_runs:
            return
        finished = sorted(
            (record for record in self._runs.values() if record.status != "running"),
            key=lambda r: (
                r.finished_monotonic
                if r.finished_monotonic is not None
                else r.created_monotonic,
                r.created_monotonic,
            ),
        )
        overflow = len(self._runs) - self._max_buffered_runs
        for record in finished[:overflow]:
            self._runs.pop(record.run_id, None)
