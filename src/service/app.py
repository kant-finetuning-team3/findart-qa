"""FinDart 공시 챗봇 FastAPI 애플리케이션 팩토리, 수명주기 및 중앙 예외 핸들러 진입점."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.chat.router import router as chat_router
from src.service.chat.run_manager import (
    ChatRunManager,
    RunCapacityError,
    RunForbiddenError,
    RunNotFoundError,
)
from src.service.config import ServiceSettings
from src.service.container import ServiceContainer, build_run_manager
from src.service.documents.exceptions import DocumentOverlayError
from src.service.documents.router import router as documents_router
from src.service.feedback.router import router as feedback_router
from src.service.system.health_router import router as health_router
from src.service.system.static_router import build_static_router
from src.service.threads.repository import ThreadAccessDeniedError
from src.service.threads.router import router as threads_router

_DOMAIN_ROUTERS = (health_router, chat_router, documents_router, threads_router, feedback_router)
_ERROR_MAP: tuple[tuple[type[Exception], int, str | None], ...] = (
    (RunNotFoundError, status.HTTP_404_NOT_FOUND, None),
    (RunForbiddenError, status.HTTP_403_FORBIDDEN, None),
    (RunCapacityError, status.HTTP_429_TOO_MANY_REQUESTS, None),
    (ThreadAccessDeniedError, status.HTTP_404_NOT_FOUND, "대화 스레드를 찾을 수 없습니다."),
)


def _handle_document_overlay_error(_request: Request, exc: Exception) -> JSONResponse:
    """공시 Overlay 도메인 예외를 각 예외의 HTTP 상태 코드와 메시지로 변환한다."""
    assert isinstance(exc, DocumentOverlayError)
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


def _make_error_handler(
    code: int, fixed_detail: str | None = None
) -> Callable[[Request, Exception], JSONResponse]:
    """지정 HTTP 상태 코드와 메시지로 도메인 예외를 변환하는 중앙 핸들러를 생성한다."""

    def _handle(_request: Request, exc: Exception) -> JSONResponse:
        detail = fixed_detail if fixed_detail is not None else str(exc)
        return JSONResponse(status_code=code, content={"detail": detail})

    return _handle


def _build_lifespan(
    settings: ServiceSettings,
    run_manager: ChatRunManager,
    auto_initialize: bool,
    background_initialize: bool,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """서버 기동 시 컨테이너 조립·초기화 및 종료 시 안전 해제를 수행하는 lifespan을 생성한다."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active: ServiceContainer | None = application.state.container
        if active is None:
            active = ServiceContainer.build(settings=settings, run_manager=run_manager)
            application.state.container = active
            application.state.settings = active.settings
            application.state.orchestrator = active.orchestrator
            application.state.run_manager = active.run_manager
        if auto_initialize and not active.is_ready:
            application.state.init_task = await active.start_initialization(
                background=background_initialize,
            )
        try:
            yield
        finally:
            if (current := application.state.container) is not None:
                await current.shutdown()
            application.state.init_task = None

    return lifespan


def create_app(
    settings: ServiceSettings | None = None,
    orchestrator: FinDartChatOrchestrator | None = None,
    run_manager: ChatRunManager | None = None,
    *,
    container: ServiceContainer | None = None,
    auto_initialize: bool = True,
    background_initialize: bool = False,
) -> FastAPI:
    """FinDart 챗봇 FastAPI 애플리케이션 인스턴스를 생성하고 라우터·예외 핸들러를 조립한다."""
    resolved_container: ServiceContainer | None = container
    if resolved_container is not None:
        resolved_settings = resolved_container.settings
        resolved_run_manager = resolved_container.run_manager
    elif orchestrator is not None:
        resolved_settings = settings or orchestrator.settings
        resolved_container = ServiceContainer.build(
            settings=resolved_settings, orchestrator=orchestrator, run_manager=run_manager
        )
        resolved_run_manager = resolved_container.run_manager
    else:
        resolved_settings = settings or ServiceSettings.load(load_dotenv_file=True)
        resolved_run_manager = run_manager or build_run_manager(resolved_settings)

    application = FastAPI(
        title="FinDart QA API",
        version=resolved_settings.service_version,
        docs_url="/docs" if resolved_settings.docs_enabled else None,
        redoc_url="/redoc" if resolved_settings.docs_enabled else None,
        openapi_url="/openapi.json" if resolved_settings.docs_enabled else None,
        lifespan=_build_lifespan(
            resolved_settings, resolved_run_manager, auto_initialize, background_initialize
        ),
    )
    application.state.settings = resolved_settings
    application.state.container = resolved_container
    application.state.orchestrator = resolved_container.orchestrator if resolved_container else None
    application.state.run_manager = resolved_run_manager
    application.state.background_initialize = background_initialize
    application.state.init_task = None

    application.add_exception_handler(DocumentOverlayError, _handle_document_overlay_error)
    for exc_type, http_status, fixed_detail in _ERROR_MAP:
        application.add_exception_handler(exc_type, _make_error_handler(http_status, fixed_detail))
    for api_router in _DOMAIN_ROUTERS:
        application.include_router(api_router)
    if (static_router := build_static_router(resolved_settings)) is not None:
        application.include_router(static_router)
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
