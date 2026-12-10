"""공시 질의응답(단건·SSE 스트리밍·백그라운드 Resumable Run) HTTP 라우터 모듈."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Header, Query, Request, Response, status
from fastapi.responses import StreamingResponse

from src.service.chat.schemas import (
    ChatRequest,
    ChatResponse,
    ChatRunCancelResponse,
    ChatRunCreateResponse,
)
from src.service.dependencies import (
    OrchestratorDep,
    OwnerHashDep,
    ReadyContainerDep,
    RunManagerDep,
    SettingsDep,
    ThreadServiceDep,
    attach_session_cookie,
    enforce_chat_guards,
    resolve_or_issue_session,
)

router = APIRouter(tags=["chat"])

_SSE_STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def parse_last_event_id(raw_value: str | None) -> int:
    """Last-Event-ID 헤더에서 0 이상의 정수 시퀀스 번호를 안전하게 파싱한다."""
    if raw_value is None:
        return 0
    cleaned = raw_value.strip()
    if not cleaned:
        return 0
    try:
        parsed = int(cleaned)
    except ValueError:
        return 0
    return max(0, parsed)


def _bind_thread_id(payload: ChatRequest) -> tuple[str, ChatRequest]:
    """요청에 thread_id가 없으면 서버 생성 ID를 부여하고 사본 페이로드를 반환한다."""
    resolved_thread_id = payload.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
    if payload.thread_id == resolved_thread_id:
        return resolved_thread_id, payload
    return resolved_thread_id, payload.model_copy(update={"thread_id": resolved_thread_id})


@router.post("/api/v1/chat", response_model=ChatResponse)
async def chat_once(
    payload: ChatRequest,
    request: Request,
    response: Response,
    container: ReadyContainerDep,
    orchestrator: OrchestratorDep,
    settings: SettingsDep,
) -> ChatResponse:
    """단건 비스트리밍 공시 질의응답을 처리하고 익명 세션 쿠키를 지연 발급·갱신한다."""
    enforce_chat_guards(request, payload, container)
    raw_token, owner_hash = resolve_or_issue_session(request, settings)
    _, run_payload = _bind_thread_id(payload)
    result = await orchestrator.chat(run_payload, owner_token_hash=owner_hash)
    attach_session_cookie(response, raw_token, settings)
    return result


@router.post("/api/v1/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    container: ReadyContainerDep,
    orchestrator: OrchestratorDep,
    thread_service: ThreadServiceDep,
    settings: SettingsDep,
) -> StreamingResponse:
    """실시간 SSE(text/event-stream) 공시 질의응답 스트림을 반환하고 세션 쿠키를 발급·갱신한다."""
    enforce_chat_guards(request, payload, container)
    raw_token, owner_hash = resolve_or_issue_session(request, settings)
    resolved_thread_id, run_payload = _bind_thread_id(payload)
    started_turn = thread_service.start_turn(
        resolved_thread_id,
        owner_token_hash=owner_hash,
        question=run_payload.question,
        retry_turn_id=run_payload.retry_turn_id,
        profile=run_payload.profile or settings.default_profile,
        is_running=True,
    )
    turn_id = str(started_turn["turn_id"])

    async def _event_generator() -> AsyncIterator[str]:
        async for event in orchestrator.stream_chat(
            run_payload,
            owner_token_hash=owner_hash,
            turn_id=turn_id,
        ):
            yield event.to_sse_wire()

    streaming_resp = StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers=dict(_SSE_STREAM_HEADERS),
    )
    attach_session_cookie(streaming_resp, raw_token, settings)
    return streaming_resp


@router.post(
    "/api/v1/chat/runs",
    response_model=ChatRunCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_chat_run(
    payload: ChatRequest,
    request: Request,
    response: Response,
    container: ReadyContainerDep,
    orchestrator: OrchestratorDep,
    run_manager: RunManagerDep,
    thread_service: ThreadServiceDep,
    settings: SettingsDep,
) -> ChatRunCreateResponse:
    """소유권·가드 검증 후 즉시 DB running 턴을 기록하고 백그라운드 Resumable Run을 시작한다."""
    enforce_chat_guards(request, payload, container)
    run_manager.ensure_capacity()

    raw_token, owner_hash = resolve_or_issue_session(request, settings)
    resolved_thread_id, run_payload = _bind_thread_id(payload)
    run_id = run_manager.allocate_run_id()
    started_turn = thread_service.start_turn(
        resolved_thread_id,
        owner_token_hash=owner_hash,
        question=run_payload.question,
        retry_turn_id=run_payload.retry_turn_id,
        run_id=run_id,
        profile=run_payload.profile or settings.default_profile,
        is_running=True,
    )
    turn_id = str(started_turn["turn_id"])

    created = await run_manager.start_run(
        lambda: orchestrator.stream_chat(
            run_payload,
            owner_token_hash=owner_hash,
            turn_id=turn_id,
            run_id=run_id,
        ),
        thread_id=resolved_thread_id,
        turn_id=turn_id,
        owner_token_hash=owner_hash,
        on_terminal=orchestrator.finalize_run_terminal,
        run_id=run_id,
    )
    attach_session_cookie(response, raw_token, settings)
    return created


@router.get("/api/v1/chat/runs/{run_id}/stream")
async def stream_chat_run(
    run_id: str,
    run_manager: RunManagerDep,
    owner_hash: OwnerHashDep,
    after: int = Query(default=0, ge=0),
    x_run_token: str | None = Header(default=None, alias="X-Run-Token"),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    """세션 쿠키 또는 X-Run-Token 검증 후 after/Last-Event-ID 기준 무손실 SSE 스트림을 반환한다."""
    effective_after = max(after, parse_last_event_id(last_event_id))
    stream = run_manager.subscribe(
        run_id,
        run_token=x_run_token,
        owner_token_hash=owner_hash,
        after=effective_after,
    )
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers=dict(_SSE_STREAM_HEADERS),
    )


@router.post(
    "/api/v1/chat/runs/{run_id}/cancel",
    response_model=ChatRunCancelResponse,
)
async def cancel_chat_run(
    run_id: str,
    run_manager: RunManagerDep,
    owner_hash: OwnerHashDep,
    x_run_token: str | None = Header(default=None, alias="X-Run-Token"),
) -> ChatRunCancelResponse:
    """세션 쿠키 또는 X-Run-Token 검증 후 실행 중인 백그라운드 Run을 멱등하게 중단한다."""
    return await run_manager.cancel_run(
        run_id,
        run_token=x_run_token,
        owner_token_hash=owner_hash,
    )


__all__ = [
    "parse_last_event_id",
    "router",
]
