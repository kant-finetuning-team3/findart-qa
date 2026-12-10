"""FastAPI Annotated/Depends 서비스 주입, 익명 세션 쿠키, PIN/쓰기/채팅/피드백 가드 및 업로드 검증 모듈."""

from __future__ import annotations

import hmac
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response, status
from starlette.datastructures import UploadFile

from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.chat.run_manager import ChatRunManager
from src.service.chat.schemas import ChatRequest
from src.service.config import ServiceSettings
from src.service.container import ServiceContainer
from src.service.documents.service import DocumentService
from src.service.feedback.service import FeedbackService
from src.service.infra.rate_limit import extract_client_ip
from src.service.threads.repository import hash_session_token
from src.service.threads.service import ThreadService

PUBLIC_THINKING_PRESETS: frozenset[str] = frozenset({"postthink_b512g", "p0lock"})
MULTIPART_OVERHEAD_BYTES = 4096
UPLOAD_READ_CHUNK_BYTES = 65_536


def verify_pin(provided: str | None, expected: str) -> bool:
    """상수 시간 비교로 디버그 PIN 일치 여부를 판정한다."""
    return hmac.compare_digest((provided or "").strip(), expected)


def requires_debug_pin(payload: ChatRequest, settings: ServiceSettings) -> bool:
    """요청이 디버그 진단·사고과정 노출 또는 비기본 RAG 프로필·비공개 추론 모드 전환을 요구하는지 판정한다."""
    if payload.include_diagnostics or payload.include_thinking:
        return True
    if payload.profile is not None and payload.profile != settings.default_profile:
        return True
    if payload.thinking_mode is None:
        return False
    if payload.thinking_mode == settings.tutor_llm_thinking_mode:
        return False
    return payload.thinking_mode not in PUBLIC_THINKING_PRESETS


def get_optional_container(request: Request) -> ServiceContainer | None:
    """애플리케이션 상태에 바인딩된 ServiceContainer를 반환한다(미조립 시 None)."""
    return getattr(request.app.state, "container", None)


def get_settings(request: Request) -> ServiceSettings:
    """현재 애플리케이션의 ServiceSettings 인스턴스를 반환한다."""
    container = get_optional_container(request)
    if container is not None:
        return container.settings
    return request.app.state.settings


def get_container(request: Request) -> ServiceContainer:
    """애플리케이션의 ServiceContainer를 반환하고 미조립 시 HTTP 503을 발생시킨다."""
    container = get_optional_container(request)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="서비스가 아직 준비되지 않았습니다.",
        )
    return container


def get_ready_container(request: Request) -> ServiceContainer:
    """코퍼스·검색 인덱스 초기화가 완료된 ServiceContainer를 반환하고 미준비 시 503을 발생시킨다."""
    container = get_optional_container(request)
    if container is None or not container.is_ready:
        reason = (
            container.resolve_unready_reason(default_message="서비스가 아직 준비되지 않았습니다.")
            if container is not None
            else "서비스가 아직 준비되지 않았습니다."
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=reason,
        )
    return container


OptionalContainerDep = Annotated[ServiceContainer | None, Depends(get_optional_container)]
SettingsDep = Annotated[ServiceSettings, Depends(get_settings)]
ContainerDep = Annotated[ServiceContainer, Depends(get_container)]
ReadyContainerDep = Annotated[ServiceContainer, Depends(get_ready_container)]


def get_orchestrator(container: ReadyContainerDep) -> FinDartChatOrchestrator:
    """초기화 완료된 채팅 오케스트레이터를 주입한다."""
    return container.orchestrator


def get_run_manager(request: Request) -> ChatRunManager:
    """백그라운드 Resumable Run 관리자 인스턴스를 주입한다."""
    container = get_optional_container(request)
    if container is not None:
        return container.run_manager
    return request.app.state.run_manager


def get_document_service(container: ReadyContainerDep) -> DocumentService:
    """초기화 완료된 공시 문서 도메인 서비스를 주입한다."""
    return container.document_service


def get_thread_service(container: ReadyContainerDep) -> ThreadService:
    """초기화 완료된 스레드 도메인 서비스를 주입한다."""
    return container.thread_service


def get_feedback_service(container: ReadyContainerDep) -> FeedbackService:
    """초기화 완료된 피드백 도메인 서비스를 주입한다."""
    return container.feedback_service


OrchestratorDep = Annotated[FinDartChatOrchestrator, Depends(get_orchestrator)]
RunManagerDep = Annotated[ChatRunManager, Depends(get_run_manager)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
ThreadServiceDep = Annotated[ThreadService, Depends(get_thread_service)]
FeedbackServiceDep = Annotated[FeedbackService, Depends(get_feedback_service)]


def extract_session_token(request: Request, settings: ServiceSettings) -> str | None:
    """요청 쿠키에서 공백을 제거한 익명 세션 원문 토큰을 추출한다."""
    raw = request.cookies.get(settings.session_cookie_name)
    if not raw:
        return None
    cleaned = raw.strip()
    return cleaned or None


def extract_owner_hash(request: Request, settings: ServiceSettings) -> str | None:
    """요청 쿠키의 익명 세션 토큰을 SHA-256 해시로 변환해 반환한다."""
    raw = extract_session_token(request, settings)
    return hash_session_token(raw) if raw is not None else None


def resolve_or_issue_session(request: Request, settings: ServiceSettings) -> tuple[str, str]:
    """기존 세션 쿠키를 재사용하거나 없으면 새 익명 토큰을 지연 발급해 (원문, 해시)를 반환한다."""
    existing = extract_session_token(request, settings)
    raw_token = existing if existing is not None else secrets.token_urlsafe(32)
    return raw_token, hash_session_token(raw_token)


def attach_session_cookie(response: Response, raw_token: str, settings: ServiceSettings) -> None:
    """익명 HttpOnly; SameSite=Lax 세션 쿠키와 슬라이딩 Max-Age를 응답에 첨부한다."""
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_token,
        max_age=settings.thread_ttl_hours * 3600,
        path="/",
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
    )


def get_session_token(request: Request, settings: SettingsDep) -> str | None:
    """현재 요청의 익명 세션 원문 토큰을 의존성으로 추출한다."""
    return extract_session_token(request, settings)


def get_owner_hash(request: Request, settings: SettingsDep) -> str | None:
    """현재 요청의 익명 세션 소유자 해시를 의존성으로 추출한다."""
    return extract_owner_hash(request, settings)


SessionTokenDep = Annotated[str | None, Depends(get_session_token)]
OwnerHashDep = Annotated[str | None, Depends(get_owner_hash)]


def enforce_debug_pin_guard(request: Request, container: ServiceContainer) -> None:
    """DEBUG_PIN이 설정된 경우 IP별 debug_pin 레이트리밋과 X-Debug-Pin 헤더 일치를 검증한다."""
    expected_pin = container.settings.secrets.get_debug_pin()
    if not expected_pin:
        return
    client_host = request.client.host if request.client is not None else None
    client_ip = extract_client_ip(request.headers, client_host)
    pin_lock = container.rate_limiter.check_rate_limit(client_ip, scope="debug_pin")
    if not pin_lock.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="점검 모드 비밀번호 시도 횟수가 너무 많습니다. 잠시 후 다시 시도해 주세요.",
            headers={"Retry-After": str(pin_lock.retry_after_seconds)},
        )
    provided_pin = request.headers.get("x-debug-pin")
    if not verify_pin(provided_pin, expected_pin):
        pin_rl = container.rate_limiter.check_and_record_rate_limit(client_ip, scope="debug_pin")
        if not pin_rl.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="점검 모드 비밀번호 시도 횟수가 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                headers={"Retry-After": str(pin_rl.retry_after_seconds)},
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="점검 모드 비밀번호 인증이 필요합니다.",
        )


def require_debug_pin(request: Request, container: ReadyContainerDep) -> None:
    """점검 모드 PIN 인증을 강제하는 FastAPI 의존성 가드."""
    enforce_debug_pin_guard(request, container)


def require_document_write_access(request: Request, container: ReadyContainerDep) -> None:
    """문서 쓰기 활성화 여부와 DEBUG_PIN(레이트리밋 포함) 인증을 순차 검증하는 FastAPI 가드."""
    if not container.settings.documents.write_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="현재 환경에서는 공시 문서 편집 기능이 비활성화되어 있습니다.",
        )
    if container.settings.require_debug_pin and not container.settings.secrets.get_debug_pin():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="점검 모드 비밀번호 인증이 필요합니다.",
        )
    enforce_debug_pin_guard(request, container)


def enforce_chat_guards(
    request: Request,
    payload: ChatRequest,
    container: ReadyContainerDep,
) -> None:
    """기존 스레드 소유권 선검증, 디버그 PIN, IP 슬라이딩 레이트리밋, 일일 채팅 예산을 순차 검증한다."""
    owner_hash = extract_owner_hash(request, container.settings)
    container.thread_service.assert_write_access(payload.thread_id, owner_hash)

    client_host = request.client.host if request.client is not None else None
    client_ip = extract_client_ip(request.headers, client_host)

    if requires_debug_pin(payload, container.settings):
        enforce_debug_pin_guard(request, container)

    rl_decision = container.rate_limiter.check_and_record_rate_limit(client_ip, scope="chat")
    if not rl_decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
            headers={"Retry-After": str(rl_decision.retry_after_seconds)},
        )

    budget_decision = container.rate_limiter.check_and_consume_daily_budget()
    if not budget_decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="오늘의 시연 질문 한도에 도달했습니다. 내일 다시 이용해 주세요.",
        )


def enforce_feedback_rate_limit(request: Request, container: ReadyContainerDep) -> None:
    """피드백 제출 요청의 IP별 슬라이딩 윈도우 레이트리밋을 검증하는 FastAPI 가드."""
    client_host = request.client.host if request.client is not None else None
    client_ip = extract_client_ip(request.headers, client_host)
    rl_decision = container.rate_limiter.check_and_record_rate_limit(client_ip, scope="feedback")
    if not rl_decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="피드백 요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
            headers={"Retry-After": str(rl_decision.retry_after_seconds)},
        )


DebugPinGuardDep = Annotated[None, Depends(require_debug_pin)]
DocumentWriteGuardDep = Annotated[None, Depends(require_document_write_access)]
FeedbackRateLimitDep = Annotated[None, Depends(enforce_feedback_rate_limit)]


async def read_bounded_upload(request: Request, max_bytes: int) -> tuple[str, bytes]:
    """Content-Length 사전 검사와 청크 스트리밍으로 허용 용량 이내의 업로드 파일(이름, 바이트)을 읽는다."""
    # 전체 요청 본문을 메모리에 적재하기 전에 Content-Length 헤더로 초과 업로드를 즉시 거절한다.
    raw_content_length = request.headers.get("content-length")
    if raw_content_length is not None:
        try:
            content_length = int(raw_content_length.strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="유효하지 않은 Content-Length 헤더입니다.",
            ) from exc
        if content_length < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="유효하지 않은 Content-Length 헤더입니다.",
            )
        if content_length > max_bytes + MULTIPART_OVERHEAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"업로드 파일 크기({content_length:,}바이트)가 허용 상한"
                    f"({max_bytes:,}바이트)을 초과했습니다."
                ),
            )

    try:
        form = await request.form()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="multipart/form-data 형식의 파일 업로드 요청이 필요합니다.",
        ) from exc

    try:
        uploaded = form.get("file")
        if not isinstance(uploaded, UploadFile):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="업로드할 파일(file) 필드가 누락되었습니다.",
            )
        filename = uploaded.filename or ""
        chunks: list[bytes] = []
        total_read = 0
        chunk_size = min(UPLOAD_READ_CHUNK_BYTES, max_bytes + 1)
        while True:
            chunk = await uploaded.read(chunk_size)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"업로드 파일 크기가 허용 상한({max_bytes:,}바이트)을 초과했습니다.",
                )
            chunks.append(chunk)
        return filename, b"".join(chunks)
    finally:
        await form.close()


__all__ = [
    "MULTIPART_OVERHEAD_BYTES",
    "PUBLIC_THINKING_PRESETS",
    "UPLOAD_READ_CHUNK_BYTES",
    "ContainerDep",
    "DebugPinGuardDep",
    "DocumentServiceDep",
    "DocumentWriteGuardDep",
    "FeedbackRateLimitDep",
    "FeedbackServiceDep",
    "OptionalContainerDep",
    "OrchestratorDep",
    "OwnerHashDep",
    "ReadyContainerDep",
    "RunManagerDep",
    "SessionTokenDep",
    "SettingsDep",
    "ThreadServiceDep",
    "attach_session_cookie",
    "enforce_chat_guards",
    "enforce_debug_pin_guard",
    "enforce_feedback_rate_limit",
    "extract_owner_hash",
    "extract_session_token",
    "get_container",
    "get_document_service",
    "get_feedback_service",
    "get_optional_container",
    "get_orchestrator",
    "get_owner_hash",
    "get_ready_container",
    "get_run_manager",
    "get_session_token",
    "get_settings",
    "get_thread_service",
    "read_bounded_upload",
    "require_debug_pin",
    "require_document_write_access",
    "requires_debug_pin",
    "resolve_or_issue_session",
    "verify_pin",
]
