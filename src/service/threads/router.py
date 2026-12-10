"""익명 세션 스레드 목록·상세·온디맨드 진단 조회 및 삭제 HTTP 라우터 모듈."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from src.service.dependencies import (
    OwnerHashDep,
    ReadyContainerDep,
    RunManagerDep,
    SessionTokenDep,
    SettingsDep,
    ThreadServiceDep,
    attach_session_cookie,
    enforce_debug_pin_guard,
)
from src.service.threads.repository import hash_session_token
from src.service.threads.schemas import (
    ThreadDeleteResponse,
    ThreadDiagnosticsResponse,
    ThreadListResponse,
    ThreadResponse,
)

router = APIRouter(tags=["threads"])


@router.get("/api/v1/threads", response_model=ThreadListResponse)
async def list_threads(
    response: Response,
    thread_service: ThreadServiceDep,
    raw_token: SessionTokenDep,
    settings: SettingsDep,
) -> ThreadListResponse:
    """현재 익명 세션이 소유한 스레드 경량 목록을 조회한다(무쿠키 시 쿠키·DB 쓰기 없이 빈 목록 반환)."""
    if raw_token is None:
        return ThreadListResponse(threads=[])
    owner_hash = hash_session_token(raw_token)
    result = thread_service.list_threads(owner_hash)
    attach_session_cookie(response, raw_token, settings)
    return result


@router.get("/api/v1/threads/{thread_id}", response_model=ThreadResponse)
async def get_thread(
    thread_id: str,
    response: Response,
    thread_service: ThreadServiceDep,
    run_manager: RunManagerDep,
    raw_token: SessionTokenDep,
    settings: SettingsDep,
) -> ThreadResponse:
    """세션 소유권을 검증하고 고아 running 턴을 정리한 뒤 지정 스레드의 상세 이력을 조회한다."""
    if raw_token is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="대화 스레드를 찾을 수 없습니다.",
        )
    owner_hash = hash_session_token(raw_token)
    active_run_ids = run_manager.active_run_ids_for_thread(thread_id)
    thread = thread_service.get_thread(
        thread_id,
        owner_token_hash=owner_hash,
        active_run_ids=active_run_ids,
    )
    if thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="대화 스레드를 찾을 수 없습니다.",
        )
    attach_session_cookie(response, raw_token, settings)
    return thread


@router.get(
    "/api/v1/threads/{thread_id}/diagnostics",
    response_model=ThreadDiagnosticsResponse,
)
async def get_thread_diagnostics(
    thread_id: str,
    request: Request,
    container: ReadyContainerDep,
    thread_service: ThreadServiceDep,
    owner_hash: OwnerHashDep,
) -> JSONResponse:
    """세션 소유권과 점검 모드 PIN 이중 검증 후 스레드별 저장된 턴 진단 정보를 온디맨드 조회한다."""
    if owner_hash is None or not thread_service.is_owned_by(thread_id, owner_hash):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="대화 스레드를 찾을 수 없습니다.",
        )
    enforce_debug_pin_guard(request, container)
    diagnostics = thread_service.get_thread_diagnostics(
        thread_id,
        owner_token_hash=owner_hash,
    )
    if diagnostics is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="대화 스레드를 찾을 수 없습니다.",
        )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=diagnostics.model_dump(),
        headers={"Cache-Control": "no-store"},
    )


@router.delete(
    "/api/v1/threads/{thread_id}",
    response_model=ThreadDeleteResponse,
)
async def delete_thread(
    thread_id: str,
    thread_service: ThreadServiceDep,
    run_manager: RunManagerDep,
    owner_hash: OwnerHashDep,
) -> ThreadDeleteResponse:
    """세션 소유권을 검증한 뒤 활성 Run을 취소하고 서버 측 대화 이력을 CASCADE 삭제한다."""
    if owner_hash is None or not thread_service.is_owned_by(thread_id, owner_hash):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="대화 스레드를 찾을 수 없습니다.",
        )
    await run_manager.cancel_thread_runs(
        thread_id,
        owner_token_hash=owner_hash,
    )
    deleted = thread_service.delete_thread(thread_id, owner_token_hash=owner_hash)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="대화 스레드를 찾을 수 없습니다.",
        )
    return ThreadDeleteResponse(deleted=True, thread_id=thread_id)


__all__ = ["router"]
