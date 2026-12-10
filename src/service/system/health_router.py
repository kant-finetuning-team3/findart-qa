"""서비스 준비 상태 헬스체크(/api/health/ready) 및 디버그 PIN 검증(/api/v1/debug/verify) 라우터 모듈."""

from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse

from src.service.chat.orchestrator import AVAILABLE_PROFILES
from src.service.dependencies import OptionalContainerDep, SettingsDep, verify_pin
from src.service.infra.rate_limit import extract_client_ip
from src.service.system.schemas import (
    DebugPinVerifyRequest,
    DebugPinVerifyResponse,
    HealthResponse,
)

router = APIRouter(tags=["system"])


def sanitize_endpoint_host(base_url: str | None) -> str | None:
    """엔드포인트 URL에서 인증정보·경로·쿼리를 제거하고 scheme+host만 안전하게 반환한다."""
    if not base_url or not base_url.strip():
        return None
    parsed = urlsplit(base_url.strip())
    if not parsed.scheme or not parsed.hostname:
        return None
    host = f"{parsed.hostname}:{parsed.port}" if parsed.port is not None else parsed.hostname
    return f"{parsed.scheme}://{host}"


@router.get("/api/health/ready", response_model=HealthResponse)
async def health_ready(
    settings: SettingsDep,
    container: OptionalContainerDep,
) -> JSONResponse:
    """코퍼스·검색기 준비 상태를 점검하여 200 ready 또는 503 not_ready를 반환한다."""
    is_ready = bool(container is not None and container.is_ready)
    daily_used = container.rate_limiter.get_daily_budget_usage() if container is not None else 0
    reason: str | None = None
    if not is_ready:
        reason = (
            container.resolve_unready_reason(default_message="서비스가 아직 초기화되지 않았습니다.")
            if container is not None
            else "서비스가 아직 초기화되지 않았습니다."
        )
    body = HealthResponse(
        status="ready" if is_ready else "not_ready",
        ready=is_ready,
        default_profile=settings.default_profile,
        available_profiles=(
            container.orchestrator.available_profiles
            if container is not None
            else list(AVAILABLE_PROFILES)
        ),
        document_count=container.orchestrator.document_count if container is not None else 0,
        model_version=(
            container.llm_client.model_version
            if container is not None
            else settings.tutor_llm_model_version
        ),
        llm_provider=settings.tutor_llm_provider,
        default_thinking_mode=settings.tutor_llm_thinking_mode,
        tutor_endpoint_host=sanitize_endpoint_host(settings.tutor_llm_base_url),
        langfuse_enabled=(
            bool(container.tracer.enabled)
            if container is not None
            else settings.langfuse_configured
        ),
        pin_required=settings.pin_required,
        daily_chat_used=daily_used,
        daily_chat_limit=settings.daily_chat_limit,
        reason=reason,
    )
    return JSONResponse(
        status_code=(status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE),
        content=body.model_dump(),
    )


@router.post(
    "/api/v1/debug/verify",
    response_model=DebugPinVerifyResponse,
)
async def verify_debug_pin(
    payload: DebugPinVerifyRequest,
    request: Request,
    settings: SettingsDep,
    container: OptionalContainerDep,
) -> JSONResponse:
    """디버그 모드 PIN 유효성을 검증한다."""
    expected_pin = settings.secrets.get_debug_pin()
    if not settings.pin_required or expected_pin is None:
        body = DebugPinVerifyResponse(ok=True, pin_required=False)
        return JSONResponse(status_code=status.HTTP_200_OK, content=body.model_dump())

    if container is not None:
        client_host = request.client.host if request.client is not None else None
        client_ip = extract_client_ip(request.headers, client_host)
        pin_rl = container.rate_limiter.check_and_record_rate_limit(client_ip, scope="debug_pin")
        if not pin_rl.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="점검 모드 비밀번호 시도 횟수가 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                headers={"Retry-After": str(pin_rl.retry_after_seconds)},
            )

    candidate_pin = payload.pin or request.headers.get("x-debug-pin", "")
    if verify_pin(candidate_pin, expected_pin):
        body = DebugPinVerifyResponse(ok=True, pin_required=True)
        return JSONResponse(status_code=status.HTTP_200_OK, content=body.model_dump())

    body = DebugPinVerifyResponse(ok=False, pin_required=True)
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content=body.model_dump(),
    )


__all__ = [
    "router",
    "sanitize_endpoint_host",
]
