"""채팅 SSE 스트림 및 백그라운드 Run 이벤트 리프 데이터 타입 모듈.

상위 서비스(orchestrator·run_manager·app)에 의존하지 않는 리프 모듈로 유지해
순환 참조를 구조적으로 차단한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from src.service.chat.schemas import RunStatus

SSEEventName = Literal[
    "status",
    "sources",
    "thinking_delta",
    "delta",
    "diagnostics",
    "done",
    "error",
    "cancelled",
]


@dataclass(frozen=True)
class SSEEvent:
    """FastAPI SSE 응답과 테스트가 공유하는 구조화 스트림 이벤트."""

    event: SSEEventName
    data: dict[str, Any]

    def to_sse_wire(self) -> str:
        """표준 text/event-stream 포맷(event + data + 빈 줄)으로 직렬화한다."""
        payload = json.dumps(self.data, ensure_ascii=False)
        return f"event: {self.event}\ndata: {payload}\n\n"


@dataclass(frozen=True, slots=True)
class RunTerminalInfo:
    """백그라운드 Run 종료 시 on_terminal 콜백으로 전달되는 마감 요약 정보."""

    run_id: str
    thread_id: str
    turn_id: str | None
    owner_token_hash: str | None
    status: RunStatus
    answer: str
    sources: list[dict[str, Any]]
    trace_id: str | None
    error_code: str | None = None
    error_message: str | None = None
    unhandled_error: bool = False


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


__all__ = [
    "RunEvent",
    "RunTerminalInfo",
    "SSEEvent",
    "SSEEventName",
]
