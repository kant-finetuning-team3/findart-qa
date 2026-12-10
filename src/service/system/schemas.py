"""시스템 헬스체크 및 디버그 PIN 검증 Pydantic v2 스키마."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.service.chat.schemas import RagProfile, ThinkingMode


class HealthResponse(BaseModel):
    """준비 상태 점검(GET /api/health/ready) 응답 스키마."""

    status: Literal["ready", "not_ready"]
    ready: bool
    default_profile: RagProfile
    available_profiles: list[RagProfile] = Field(default_factory=list)
    document_count: int = 0
    model_version: str = ""
    llm_provider: str = ""
    default_thinking_mode: ThinkingMode = "postthink_b512g"
    tutor_endpoint_host: str | None = None
    langfuse_enabled: bool = False
    pin_required: bool = False
    daily_chat_used: int = 0
    daily_chat_limit: int = 0
    reason: str | None = None


HealthReadyResponse = HealthResponse


class DebugPinVerifyRequest(BaseModel):
    """디버그 모드 PIN 확인 요청 스키마."""

    pin: str = ""


class DebugPinVerifyResponse(BaseModel):
    """디버그 모드 PIN 확인 응답 스키마."""

    ok: bool
    pin_required: bool


__all__ = [
    "DebugPinVerifyRequest",
    "DebugPinVerifyResponse",
    "HealthReadyResponse",
    "HealthResponse",
]
