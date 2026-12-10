"""FinDart 서비스 App-scoped Provider 조립 및 수명주기 통합 Composition Root 모듈."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.chat.run_manager import ChatRunManager
from src.service.config import ServiceSettings
from src.service.documents.service import DocumentService
from src.service.feedback.service import FeedbackService
from src.service.infra.llm import TutorLLMClient, build_tutor_llm
from src.service.infra.rate_limit import RateLimitAndBudgetStore
from src.service.infra.run_log import RunAuditLogger
from src.service.infra.sqlite import SQLiteDatabase
from src.service.infra.storage import ServiceStorage
from src.service.infra.tracing import ServiceTracer
from src.service.threads.service import ThreadService

logger = logging.getLogger(__name__)

INITIALIZING_REASON = "공시 코퍼스·검색 인덱스를 초기화하고 있습니다. 잠시 후 다시 시도해 주세요."
INIT_FAILED_REASON = (
    "공시 코퍼스 초기화에 실패해 서비스를 준비하지 못했습니다. 잠시 후 다시 시도해 주세요."
)


def build_run_manager(settings: ServiceSettings) -> ChatRunManager:
    """설정의 TTL·버퍼 상한·하트비트 주기를 반영한 ChatRunManager를 생성한다."""
    return ChatRunManager(
        ttl_seconds=settings.run_ttl_sec,
        max_buffered_runs=settings.max_buffered_runs,
        heartbeat_seconds=settings.stream_heartbeat_sec,
    )


@dataclass
class ServiceContainer:
    """모든 App-scoped 인프라·도메인 서비스를 조립하고 초기화·종료 수명주기를 일원화하는 컨테이너."""

    settings: ServiceSettings
    storage: ServiceStorage
    db: SQLiteDatabase
    rate_limiter: RateLimitAndBudgetStore
    run_logger: RunAuditLogger
    llm_client: TutorLLMClient
    tracer: ServiceTracer
    orchestrator: FinDartChatOrchestrator
    run_manager: ChatRunManager
    document_service: DocumentService
    thread_service: ThreadService
    feedback_service: FeedbackService
    _init_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)

    @classmethod
    def build(
        cls,
        settings: ServiceSettings | None = None,
        *,
        orchestrator: FinDartChatOrchestrator | None = None,
        run_manager: ChatRunManager | None = None,
        storage: ServiceStorage | None = None,
        llm_client: TutorLLMClient | None = None,
        tracer: ServiceTracer | None = None,
        docs: dict[str, dict[str, Any]] | Iterable[dict[str, Any]] | None = None,
        use_dense: bool | None = None,
    ) -> ServiceContainer:
        """설정과 선택적 주입 의존성으로 전체 App-scoped Provider 그래프를 조립한다."""
        if settings is not None:
            resolved_settings = settings
        elif orchestrator is not None:
            resolved_settings = orchestrator.settings
        else:
            resolved_settings = ServiceSettings.load(load_dotenv_file=True)

        if orchestrator is not None:
            resolved_orchestrator = orchestrator
            resolved_storage = storage or orchestrator.storage
            resolved_tracer = tracer or orchestrator.tracer
            resolved_llm_client = llm_client or orchestrator.llm_client
        else:
            resolved_storage = storage or ServiceStorage(
                resolved_settings.sqlite_path,
                runs_jsonl_path=resolved_settings.runs_jsonl_path,
                thread_ttl_hours=resolved_settings.thread_ttl_hours,
                max_threads_per_session=resolved_settings.max_threads_per_session,
                daily_chat_limit=resolved_settings.daily_chat_limit,
                rate_limit_per_min=resolved_settings.rate_limit_per_min,
                debug_pin_rate_limit_per_min=resolved_settings.debug_pin_rate_limit_per_min,
                feedback_rate_limit_per_min=resolved_settings.feedback_rate_limit_per_min,
            )
            resolved_tracer = tracer or ServiceTracer(resolved_settings)
            resolved_llm_client = llm_client or build_tutor_llm(resolved_settings)
            resolved_orchestrator = FinDartChatOrchestrator(
                resolved_settings,
                docs=docs,
                storage=resolved_storage,
                tracer=resolved_tracer,
                llm_client=resolved_llm_client,
                use_dense=use_dense,
            )

        resolved_run_manager = run_manager or build_run_manager(resolved_settings)

        # DocumentService는 오케스트레이터 초기화 전에도 안전하게 조립하고,
        # 문서 변경 시 오케스트레이터의 공개 스냅샷 뷰를 자동 동기화한다.
        document_service = DocumentService(
            resolved_settings,
            engine_provider=lambda: resolved_orchestrator.overlay_engine,
            catalog_provider=lambda: resolved_orchestrator.catalog,
            on_snapshot_updated=resolved_orchestrator.sync_snapshot_views,
        )
        thread_service = ThreadService(resolved_storage.threads)
        feedback_service = FeedbackService(
            resolved_storage.feedback,
            resolved_storage.threads,
            resolved_tracer,
        )

        return cls(
            settings=resolved_settings,
            storage=resolved_storage,
            db=resolved_storage.db,
            rate_limiter=resolved_storage.rate_limit,
            run_logger=resolved_storage.run_logger,
            llm_client=resolved_llm_client,
            tracer=resolved_tracer,
            orchestrator=resolved_orchestrator,
            run_manager=resolved_run_manager,
            document_service=document_service,
            thread_service=thread_service,
            feedback_service=feedback_service,
        )

    @property
    def is_ready(self) -> bool:
        """코퍼스·검색 인덱스 초기화가 완료되어 트래픽을 수용할 수 있는지 반환한다."""
        return self.orchestrator.is_ready

    @property
    def init_error(self) -> str | None:
        """마지막 초기화 실패 오류 문자열을 반환한다."""
        return self.orchestrator.init_error

    @property
    def init_task(self) -> asyncio.Task[None] | None:
        """백그라운드 초기화가 진행 중일 때 해당 asyncio 태스크 핸들을 반환한다."""
        return self._init_task

    def resolve_unready_reason(
        self,
        *,
        default_message: str = "서비스가 아직 준비되지 않았습니다.",
    ) -> str:
        """미준비 상태에서 내부 경로·예외 원문을 노출하지 않는 안전한 한국어 사유를 반환한다."""
        if self.init_error:
            return INIT_FAILED_REASON
        if self._init_task is not None and not self._init_task.done():
            return INITIALIZING_REASON
        return default_message

    async def initialize_async(self) -> None:
        """공시 코퍼스·검색 인덱스·Overlay 엔진을 비동기 스레드에서 초기화한다."""
        if self.is_ready:
            return
        await self.orchestrator.initialize_async()
        logger.info(
            "공시 코퍼스·검색 인덱스 초기화 완료 (문서 %d건)",
            self.orchestrator.document_count,
        )

    async def start_initialization(
        self,
        *,
        background: bool = False,
    ) -> asyncio.Task[None] | None:
        """fail-closed 정책으로 코퍼스 초기화를 동기 또는 백그라운드 태스크로 기동한다."""
        if self.is_ready:
            return None

        async def _run_fail_closed() -> None:
            try:
                await self.initialize_async()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("서비스 코퍼스 초기화 실패(fail-closed 유지): %s", exc)

        if background:
            logger.info("백그라운드에서 공시 코퍼스·검색 인덱스 초기화를 시작합니다.")
            self._init_task = asyncio.create_task(
                _run_fail_closed(),
                name="findart-orchestrator-init",
            )
            return self._init_task

        await _run_fail_closed()
        return None

    async def shutdown(self) -> None:
        """초기화 태스크·활성 Run·LLM·트레이서·OverlayStore·SQLite를 순서대로 안전 종료한다."""
        if self._init_task is not None and not self._init_task.done():
            self._init_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._init_task
        self._init_task = None

        await self.run_manager.shutdown()
        await self.orchestrator.shutdown()
        if self.llm_client is not self.orchestrator.llm_client:
            with suppress(Exception):
                await self.llm_client.close()
        if self.tracer is not self.orchestrator.tracer:
            self.tracer.shutdown()
        if self.storage is not self.orchestrator.storage:
            self.storage.close()


__all__ = [
    "INITIALIZING_REASON",
    "INIT_FAILED_REASON",
    "ServiceContainer",
    "build_run_manager",
]
