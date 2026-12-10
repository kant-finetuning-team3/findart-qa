"""사용자 피드백 제출 HTTP 라우터 모듈."""

from __future__ import annotations

from fastapi import APIRouter

from src.service.dependencies import (
    FeedbackRateLimitDep,
    FeedbackServiceDep,
    OwnerHashDep,
)
from src.service.feedback.schemas import FeedbackRequest, FeedbackResponse

router = APIRouter(tags=["feedback"])


@router.post("/api/v1/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    payload: FeedbackRequest,
    _rate_limit: FeedbackRateLimitDep,
    feedback_service: FeedbackServiceDep,
    owner_hash: OwnerHashDep,
) -> FeedbackResponse:
    """사용자 👍/👎 피드백을 IP 레이트리밋 검증 후 저장하고 Langfuse 점수로 내보낸다."""
    return feedback_service.record_feedback(
        payload,
        owner_token_hash=owner_hash,
    )


__all__ = ["router"]
