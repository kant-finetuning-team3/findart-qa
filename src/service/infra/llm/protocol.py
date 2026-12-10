"""튜터 LLM 비동기 스트리밍 프로토콜, 청크 이벤트, 예외 및 모델 탐색 결과 계약."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from src.service.config import ThinkingModeLiteral


class ModelCallError(RuntimeError):
    """튜터 14B 엔드포인트 호출 실패를 서비스 공통 규격으로 정규화한 예외."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "model_call_failed",
        status_code: int | None = None,
        retryable: bool = False,
        internal_detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.internal_detail = internal_detail


@dataclass(frozen=True)
class ModelDiscoveryResult:
    """엔드포인트 /v1/models 탐색 결과(모델 목록, 해석된 주 모델, Base 모델 가용 여부)."""

    available_models: tuple[str, ...]
    resolved_model: str
    base_model: str | None
    base_model_available: bool
    discovery_succeeded: bool
    error: str | None = None


@dataclass(frozen=True)
class LLMStreamChunk:
    """튜터 LLM 스트리밍 클라이언트가 오케스트레이터로 전달하는 정규화 이벤트 조각."""

    kind: Literal["thinking_delta", "delta", "usage", "status", "meta"]
    text: str = ""
    usage: dict[str, int] | None = None
    status: str | None = None
    metadata: dict[str, Any] | None = None


@runtime_checkable
class TutorLLMClient(Protocol):
    """튜터 14B 원격 클라이언트와 모의 공급자가 공유하는 비동기 스트리밍 프로토콜."""

    model_version: str
    provider_name: str

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        thinking_mode: ThinkingModeLiteral | None = None,
        generation_mode_hint: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """메시지 목록을 받아 thinking_delta/delta/usage/status/meta 조각을 비동기 스트리밍한다."""
        ...

    async def close(self) -> None:
        """클라이언트가 보유한 HTTP 연결 등의 자원을 정리한다."""
        ...
