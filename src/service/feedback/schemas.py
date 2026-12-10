"""사용자 피드백 도메인 Pydantic v2 스키마."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FeedbackRating = Literal["up", "down"]


class FeedbackRequest(BaseModel):
    """사용자 👍/👎 피드백 제출 요청 스키마."""

    trace_id: str = Field(..., min_length=1, max_length=128)
    thread_id: str | None = Field(default=None, max_length=128)
    rating: FeedbackRating
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    """피드백 저장 및 Langfuse 점수 내보내기 결과 스키마."""

    ok: bool = True
    feedback_id: int
    trace_id: str
    rating: FeedbackRating
    langfuse_exported: bool = False


__all__ = [
    "FeedbackRating",
    "FeedbackRequest",
    "FeedbackResponse",
]
