"""사용자 피드백 저장, Langfuse 점수 내보내기 및 턴 평점 동기화 도메인 서비스."""

from __future__ import annotations

from src.service.feedback.repository import FeedbackRepository
from src.service.feedback.schemas import FeedbackRequest, FeedbackResponse
from src.service.infra.tracing import ServiceTracer
from src.service.threads.repository import ThreadRepository


class FeedbackService:
    """피드백을 Langfuse·SQLite 피드백 테이블·소유 스레드 턴에 일관 반영하는 도메인 서비스."""

    def __init__(
        self,
        feedback_repo: FeedbackRepository,
        thread_repo: ThreadRepository,
        tracer: ServiceTracer,
    ) -> None:
        self._feedback_repo = feedback_repo
        self._thread_repo = thread_repo
        self._tracer = tracer

    def record_feedback(
        self,
        request: FeedbackRequest,
        *,
        owner_token_hash: str | None = None,
    ) -> FeedbackResponse:
        """사용자 피드백을 Langfuse 점수로 내보내고 SQLite 피드백 테이블 및 소유 턴에 반영한다."""
        exported = self._tracer.record_feedback(
            trace_id=request.trace_id,
            rating=request.rating,
            comment=request.comment,
            thread_id=request.thread_id,
        )
        feedback_id = self._feedback_repo.save_feedback(
            trace_id=request.trace_id,
            thread_id=request.thread_id,
            rating=request.rating,
            comment=request.comment,
            langfuse_exported=exported,
        )
        if owner_token_hash is not None:
            self._thread_repo.update_turn_feedback(
                request.trace_id,
                request.rating,
                owner_token_hash=owner_token_hash,
                thread_id=request.thread_id,
            )
        return FeedbackResponse(
            ok=True,
            feedback_id=feedback_id,
            trace_id=request.trace_id,
            rating=request.rating,
            langfuse_exported=exported,
        )


__all__ = ["FeedbackService"]
