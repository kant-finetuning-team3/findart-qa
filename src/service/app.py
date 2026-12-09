"""FinDart 공시 챗봇 FastAPI HTTP/SSE 서버, 온디맨드 공시 원문 API, 디버그 PIN 가드 및 정적 SPA 서빙 모듈."""

from __future__ import annotations

import asyncio
import hmac
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from src.service.config import ServiceSettings
from src.service.orchestrator import AVAILABLE_PROFILES, FinDartChatOrchestrator
from src.service.run_manager import (
    ChatRunManager,
    RunCapacityError,
    RunForbiddenError,
    RunNotFoundError,
)
from src.service.schemas import (
    ChatRequest,
    ChatResponse,
    ChatRunCancelResponse,
    ChatRunCreateResponse,
    CompaniesResponse,
    DebugPinVerifyRequest,
    DebugPinVerifyResponse,
    DocumentResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ThreadDeleteResponse,
    ThreadDiagnosticsResponse,
    ThreadResponse,
)
from src.service.storage import extract_client_ip

logger = logging.getLogger(__name__)

_RESERVED_SPA_PREFIXES = ("api", "docs", "redoc", "openapi.json")
_INITIALIZING_REASON = (
    "공시 코퍼스·검색 인덱스를 초기화하고 있습니다. 잠시 후 다시 시도해 주세요."
)
_INIT_FAILED_REASON = (
    "공시 코퍼스 초기화에 실패해 서비스를 준비하지 못했습니다. 잠시 후 다시 시도해 주세요."
)


def _verify_pin(provided: str | None, expected: str) -> bool:
    """상수 시간 비교로 디버그 PIN 일치 여부를 판정한다."""
    return hmac.compare_digest((provided or "").strip(), expected)


def _sanitize_endpoint_host(base_url: str | None) -> str | None:
    """엔드포인트 URL에서 인증정보·경로·쿼리를 제거하고 scheme+host만 안전하게 반환한다."""
    if not base_url or not base_url.strip():
        return None
    parsed = urlsplit(base_url.strip())
    if not parsed.scheme or not parsed.hostname:
        return None
    host = f"{parsed.hostname}:{parsed.port}" if parsed.port is not None else parsed.hostname
    return f"{parsed.scheme}://{host}"


def _requires_debug_pin(payload: ChatRequest, settings: ServiceSettings) -> bool:
    """요청이 디버그 진단·사고과정 노출 또는 비기본 RAG 프로필·추론 모드 전환을 요구하는지 판정한다."""
    if payload.include_diagnostics or payload.include_thinking:
        return True
    if payload.profile is not None and payload.profile != settings.default_profile:
        return True
    return (
        payload.thinking_mode is not None
        and payload.thinking_mode != settings.tutor_llm_thinking_mode
    )


def _resolve_safe_file(base_dir: Path, relative_path: str) -> Path | None:
    """경로 순회 공격을 차단하며 base_dir 내부의 실제 파일 경로만 반환한다."""
    cleaned = relative_path.lstrip("/")
    if not cleaned:
        return None
    parts = Path(cleaned).parts
    if any(part in {"", ".", ".."} for part in parts):
        return None
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / cleaned).resolve()
    if not candidate.is_relative_to(base_resolved):
        return None
    if not candidate.is_file():
        return None
    return candidate


def _is_reserved_path(path_value: str) -> bool:
    """SPA 폴백으로 가로채면 안 되는 API·문서 경로인지 검사한다."""
    normalized = path_value.strip("/")
    if not normalized:
        return False
    first_segment = normalized.split("/", 1)[0]
    return first_segment in _RESERVED_SPA_PREFIXES


def _parse_last_event_id(raw_value: str | None) -> int:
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


def create_app(
    settings: ServiceSettings | None = None,
    orchestrator: FinDartChatOrchestrator | None = None,
    run_manager: ChatRunManager | None = None,
    auto_initialize: bool = True,
    background_initialize: bool = False,
) -> FastAPI:
    """FinDart 챗봇 FastAPI 애플리케이션 인스턴스를 생성한다."""
    resolved_settings = settings or ServiceSettings.load(load_dotenv_file=True)
    resolved_run_manager = run_manager or ChatRunManager(
        ttl_seconds=resolved_settings.run_ttl_sec,
        max_buffered_runs=resolved_settings.max_buffered_runs,
        heartbeat_seconds=resolved_settings.stream_heartbeat_sec,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """서버 시작 시 코퍼스·검색기를 초기화하고 종료 시 리소스를 안전하게 해제한다."""
        orch: FinDartChatOrchestrator | None = application.state.orchestrator
        if orch is None:
            orch = FinDartChatOrchestrator(resolved_settings)
            application.state.orchestrator = orch

        init_task: asyncio.Task[None] | None = None

        async def _run_initialize() -> None:
            try:
                await orch.initialize_async()
                logger.info(
                    "공시 코퍼스·검색 인덱스 초기화 완료 (문서 %d건)",
                    orch.document_count,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error("서비스 코퍼스 초기화 실패(fail-closed 유지): %s", exc)

        if auto_initialize and not orch.is_ready:
            if background_initialize:
                logger.info(
                    "백그라운드에서 공시 코퍼스·검색 인덱스 초기화를 시작합니다."
                )
                init_task = asyncio.create_task(
                    _run_initialize(),
                    name="findart-orchestrator-init",
                )
                application.state.init_task = init_task
            else:
                await _run_initialize()
        try:
            yield
        finally:
            if init_task is not None and not init_task.done():
                init_task.cancel()
                with suppress(asyncio.CancelledError):
                    await init_task
            application.state.init_task = None
            current_run_manager: ChatRunManager | None = application.state.run_manager
            if current_run_manager is not None:
                await current_run_manager.shutdown()
            current_orch: FinDartChatOrchestrator | None = application.state.orchestrator
            if current_orch is not None:
                await current_orch.shutdown()

    application = FastAPI(
        title="FinDart QA API",
        version=resolved_settings.service_version,
        docs_url="/docs" if resolved_settings.docs_enabled else None,
        redoc_url="/redoc" if resolved_settings.docs_enabled else None,
        openapi_url="/openapi.json" if resolved_settings.docs_enabled else None,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.orchestrator = orchestrator
    application.state.run_manager = resolved_run_manager
    application.state.background_initialize = background_initialize
    application.state.init_task = None

    def _resolve_unready_reason(
        orch: FinDartChatOrchestrator | None,
        *,
        default_message: str,
    ) -> str:
        """미준비 상태에서 내부 경로·예외 원문을 노출하지 않는 안전한 한국어 사유를 반환한다."""
        if orch is not None and orch.init_error:
            return _INIT_FAILED_REASON
        active_init: asyncio.Task[None] | None = application.state.init_task
        if active_init is not None and not active_init.done():
            return _INITIALIZING_REASON
        return default_message

    def _get_ready_orchestrator() -> FinDartChatOrchestrator:
        """초기화가 완료된 오케스트레이터를 반환하고 미준비 시 503 오류를 발생시킨다."""
        orch: FinDartChatOrchestrator | None = application.state.orchestrator
        if orch is None or not orch.is_ready:
            reason = _resolve_unready_reason(
                orch,
                default_message="서비스가 아직 준비되지 않았습니다.",
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=reason,
            )
        return orch

    def _enforce_debug_pin_guard(
        request: Request,
        orch: FinDartChatOrchestrator,
    ) -> None:
        """DEBUG_PIN이 설정된 경우 IP별 debug_pin 레이트리밋과 X-Debug-Pin 헤더 일치를 검증한다."""
        expected_pin = resolved_settings.secrets.get_debug_pin()
        if not expected_pin:
            return
        client_host = request.client.host if request.client is not None else None
        client_ip = extract_client_ip(request.headers, client_host)
        pin_lock = orch.storage.check_rate_limit(client_ip, scope="debug_pin")
        if not pin_lock.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="점검 모드 비밀번호 시도 횟수가 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                headers={"Retry-After": str(pin_lock.retry_after_seconds)},
            )
        provided_pin = request.headers.get("x-debug-pin")
        if not _verify_pin(provided_pin, expected_pin):
            pin_rl = orch.storage.check_and_record_rate_limit(
                client_ip, scope="debug_pin"
            )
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

    def _enforce_chat_guards(
        request: Request,
        payload: ChatRequest,
        orch: FinDartChatOrchestrator,
    ) -> None:
        """디버그 PIN(오입력 레이트리밋 포함), IP 슬라이딩 레이트리밋, 일일 채팅 예산을 순차 검증한다."""
        client_host = request.client.host if request.client is not None else None
        client_ip = extract_client_ip(request.headers, client_host)

        if _requires_debug_pin(payload, resolved_settings):
            _enforce_debug_pin_guard(request, orch)

        rl_decision = orch.storage.check_and_record_rate_limit(client_ip, scope="chat")
        if not rl_decision.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                headers={"Retry-After": str(rl_decision.retry_after_seconds)},
            )

        budget_decision = orch.storage.check_and_consume_daily_budget()
        if not budget_decision.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="오늘의 시연 질문 한도에 도달했습니다. 내일 다시 이용해 주세요.",
            )

    @application.get("/api/health/ready", response_model=HealthResponse)
    async def health_ready() -> JSONResponse:
        """코퍼스·검색기 준비 상태를 점검하여 200 ready 또는 503 not_ready를 반환한다."""
        orch: FinDartChatOrchestrator | None = application.state.orchestrator
        is_ready = bool(orch is not None and orch.is_ready)
        daily_used = (
            orch.storage.get_daily_budget_usage() if orch is not None else 0
        )
        reason: str | None = None
        if not is_ready:
            reason = _resolve_unready_reason(
                orch,
                default_message="서비스가 아직 초기화되지 않았습니다.",
            )
        body = HealthResponse(
            status="ready" if is_ready else "not_ready",
            ready=is_ready,
            default_profile=resolved_settings.default_profile,
            available_profiles=(
                orch.available_profiles
                if orch is not None
                else list(AVAILABLE_PROFILES)
            ),
            document_count=orch.document_count if orch is not None else 0,
            model_version=(
                orch.llm_client.model_version
                if orch is not None
                else resolved_settings.tutor_llm_model_version
            ),
            llm_provider=resolved_settings.tutor_llm_provider,
            default_thinking_mode=resolved_settings.tutor_llm_thinking_mode,
            tutor_endpoint_host=_sanitize_endpoint_host(
                resolved_settings.tutor_llm_base_url
            ),
            langfuse_enabled=(
                bool(orch.tracer.enabled)
                if orch is not None
                else resolved_settings.langfuse_configured
            ),
            pin_required=resolved_settings.pin_required,
            daily_chat_used=daily_used,
            daily_chat_limit=resolved_settings.daily_chat_limit,
            reason=reason,
        )
        return JSONResponse(
            status_code=(
                status.HTTP_200_OK
                if is_ready
                else status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            content=body.model_dump(),
        )

    @application.post("/api/v1/chat", response_model=ChatResponse)
    async def chat_once(
        payload: ChatRequest,
        request: Request,
    ) -> ChatResponse:
        """단건 비스트리밍 공시 질의응답을 처리한다."""
        orch = _get_ready_orchestrator()
        _enforce_chat_guards(request, payload, orch)
        return await orch.chat(payload)

    @application.post("/api/v1/chat/stream")
    async def chat_stream(
        payload: ChatRequest,
        request: Request,
    ) -> StreamingResponse:
        """실시간 SSE(text/event-stream) 공시 질의응답 스트림을 반환한다."""
        orch = _get_ready_orchestrator()
        _enforce_chat_guards(request, payload, orch)

        async def _event_generator() -> AsyncIterator[str]:
            async for event in orch.stream_chat(payload):
                yield event.to_sse_wire()

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post(
        "/api/v1/chat/runs",
        response_model=ChatRunCreateResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_chat_run(
        payload: ChatRequest,
        request: Request,
    ) -> ChatRunCreateResponse:
        """가드를 1회 검증한 뒤 백그라운드 Resumable Run을 시작하고 run_id·run_token을 발급한다."""
        orch = _get_ready_orchestrator()
        _enforce_chat_guards(request, payload, orch)
        resolved_thread_id = payload.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        run_payload = (
            payload
            if payload.thread_id == resolved_thread_id
            else payload.model_copy(update={"thread_id": resolved_thread_id})
        )
        try:
            return await resolved_run_manager.start_run(
                lambda: orch.stream_chat(run_payload),
                thread_id=resolved_thread_id,
            )
        except RunCapacityError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
            ) from exc

    @application.get("/api/v1/chat/runs/{run_id}/stream")
    async def stream_chat_run(
        run_id: str,
        after: int = Query(default=0, ge=0),
        x_run_token: str | None = Header(default=None, alias="X-Run-Token"),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ) -> StreamingResponse:
        """X-Run-Token 검증 후 after/Last-Event-ID 기준 무손실 SSE 리플레이·실시간 스트림을 반환한다."""
        effective_after = max(after, _parse_last_event_id(last_event_id))
        try:
            stream = resolved_run_manager.subscribe(
                run_id,
                run_token=x_run_token,
                after=effective_after,
            )
        except RunNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except RunForbiddenError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc

        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post(
        "/api/v1/chat/runs/{run_id}/cancel",
        response_model=ChatRunCancelResponse,
    )
    async def cancel_chat_run(
        run_id: str,
        x_run_token: str | None = Header(default=None, alias="X-Run-Token"),
    ) -> ChatRunCancelResponse:
        """X-Run-Token 검증 후 실행 중인 백그라운드 Run을 멱등하게 중단한다."""
        try:
            return await resolved_run_manager.cancel_run(
                run_id,
                run_token=x_run_token,
            )
        except RunNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except RunForbiddenError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc

    @application.get("/api/v1/docs/{document_id}", response_model=DocumentResponse)
    async def get_document(document_id: str) -> DocumentResponse:
        """온디맨드 공시 원문 마크다운·메타데이터·섹션 목차를 조회한다."""
        orch = _get_ready_orchestrator()
        doc = orch.get_document(document_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="공시 문서를 찾을 수 없습니다.",
            )
        return doc

    @application.get("/api/v1/companies", response_model=CompaniesResponse)
    async def list_companies() -> CompaniesResponse:
        """색인된 발행사 목록과 공시 유형별 건수를 반환한다."""
        orch = _get_ready_orchestrator()
        return orch.list_companies()

    @application.post("/api/v1/feedback", response_model=FeedbackResponse)
    async def submit_feedback(
        payload: FeedbackRequest,
        request: Request,
    ) -> FeedbackResponse:
        """사용자 👍/👎 피드백을 IP 레이트리밋 검증 후 저장하고 Langfuse 점수로 내보낸다."""
        orch = _get_ready_orchestrator()
        client_host = request.client.host if request.client is not None else None
        client_ip = extract_client_ip(request.headers, client_host)
        rl_decision = orch.storage.check_and_record_rate_limit(
            client_ip, scope="feedback"
        )
        if not rl_decision.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="피드백 요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                headers={"Retry-After": str(rl_decision.retry_after_seconds)},
            )
        return orch.record_feedback(payload)

    @application.get("/api/v1/threads/{thread_id}", response_model=ThreadResponse)
    async def get_thread(thread_id: str) -> ThreadResponse:
        """지정 스레드의 슬롯 상태와 멀티턴 이력을 조회한다."""
        orch = _get_ready_orchestrator()
        thread = orch.get_thread(thread_id)
        if thread is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="대화 스레드를 찾을 수 없습니다.",
            )
        return thread

    @application.get(
        "/api/v1/threads/{thread_id}/diagnostics",
        response_model=ThreadDiagnosticsResponse,
    )
    async def get_thread_diagnostics(
        thread_id: str,
        request: Request,
    ) -> JSONResponse:
        """점검 모드 인증 후 스레드별 저장된 턴 진단 정보를 온디맨드 일괄 조회한다."""
        orch = _get_ready_orchestrator()
        _enforce_debug_pin_guard(request, orch)
        diagnostics = orch.get_thread_diagnostics(thread_id)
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

    @application.delete(
        "/api/v1/threads/{thread_id}",
        response_model=ThreadDeleteResponse,
    )
    async def delete_thread(thread_id: str) -> ThreadDeleteResponse:
        """지정 스레드의 서버 측 대화 이력을 삭제한다."""
        orch = _get_ready_orchestrator()
        deleted = orch.delete_thread(thread_id)
        return ThreadDeleteResponse(deleted=deleted, thread_id=thread_id)

    @application.post(
        "/api/v1/debug/verify",
        response_model=DebugPinVerifyResponse,
    )
    async def verify_debug_pin(
        payload: DebugPinVerifyRequest,
        request: Request,
    ) -> JSONResponse:
        """디버그 모드 PIN 유효성을 검증한다."""
        expected_pin = resolved_settings.secrets.get_debug_pin()
        if not resolved_settings.pin_required or expected_pin is None:
            body = DebugPinVerifyResponse(ok=True, pin_required=False)
            return JSONResponse(status_code=status.HTTP_200_OK, content=body.model_dump())

        orch: FinDartChatOrchestrator | None = application.state.orchestrator
        if orch is not None:
            client_host = request.client.host if request.client is not None else None
            client_ip = extract_client_ip(request.headers, client_host)
            pin_rl = orch.storage.check_and_record_rate_limit(
                client_ip, scope="debug_pin"
            )
            if not pin_rl.allowed:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="점검 모드 비밀번호 시도 횟수가 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                    headers={"Retry-After": str(pin_rl.retry_after_seconds)},
                )

        candidate_pin = payload.pin or request.headers.get("x-debug-pin", "")
        if _verify_pin(candidate_pin, expected_pin):
            body = DebugPinVerifyResponse(ok=True, pin_required=True)
            return JSONResponse(status_code=status.HTTP_200_OK, content=body.model_dump())

        body = DebugPinVerifyResponse(ok=False, pin_required=True)
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content=body.model_dump(),
        )

    # serve_static=True이고 STATIC_DIR(web/dist)이 존재할 때만 정적 해시 자산 및 SPA index.html 폴백을 등록한다.
    static_dir = Path(resolved_settings.static_dir)
    index_html = static_dir / "index.html"
    assets_dir = static_dir / "assets"
    if resolved_settings.serve_static and static_dir.is_dir() and index_html.is_file():

        @application.get("/assets/{asset_path:path}", include_in_schema=False)
        async def serve_static_asset(asset_path: str) -> FileResponse:
            """Vite 빌드 해시 자산을 장기 immutable 캐시 헤더와 함께 서빙한다."""
            target = _resolve_safe_file(assets_dir, asset_path)
            if target is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="정적 자산을 찾을 수 없습니다.",
                )
            return FileResponse(
                target,
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            )

        @application.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> Any:
            """정적 파일 또는 SPA 진입점(index.html)을 서빙하되 API·문서 예약 경로는 404로 차단한다."""
            if _is_reserved_path(full_path):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="요청한 경로를 찾을 수 없습니다.",
                )
            if full_path:
                static_file = _resolve_safe_file(static_dir, full_path)
                if static_file is not None:
                    return FileResponse(
                        static_file,
                        headers={"Cache-Control": "public, max-age=3600"},
                    )
            return FileResponse(
                index_html,
                headers={"Cache-Control": "no-cache"},
            )
    elif not resolved_settings.serve_static:

        @application.get("/", include_in_schema=False)
        async def api_dev_root() -> dict[str, Any]:
            """정적 SPA 서빙이 비활성화된 로컬 개발 모드에서 API·프론트엔드 접속 주소를 안내한다."""
            return {
                "service": "findart-qa-api",
                "env": resolved_settings.env_name,
                "serve_static": False,
                "frontend_dev_url": "http://127.0.0.1:5173",
                "docs_url": "/docs" if resolved_settings.docs_enabled else None,
                "health_url": "/api/health/ready",
            }

    return application


_default_app: FastAPI | None = None

if TYPE_CHECKING:
    app: FastAPI


def __getattr__(name: str) -> Any:
    """모듈 수준 `app` 접근 시 실서버용 백그라운드 초기화 앱을 지연 생성한다."""
    if name == "app":
        global _default_app
        if _default_app is None:
            _default_app = create_app(background_initialize=True)
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
