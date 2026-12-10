"""3프로필(adaptive_crag, hybrid_no_luna, bm25_top3) 채팅 오케스트레이터 및 실시간 SSE 스트리밍 엔진."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.baseline import load_baseline
from src.rag import BM25RetrieverAssembler
from src.rag.crag.encoders import DenseEncoder
from src.rag.crag.hybrid_retriever import HybridContextualRetriever
from src.rag.crag.precision_graph import PrecisionSpanWorkflow, PrecisionToolClient
from src.rag.crag.query_gatekeeper import QueryGatekeeperClient
from src.rag.crag.semantic_indexer import SemanticStructureDB
from src.rag.crag.structure_db import StructureCatalog
from src.service.chat.attribution import finalize_answer_attribution
from src.service.chat.events import RunTerminalInfo, SSEEvent, SSEEventName
from src.service.chat.memory import format_answer_preview
from src.service.chat.retrieval import (
    EVIDENCE_INSUFFICIENT_MSG,
    RetrievalStageResult,
    build_chat_diagnostics,
    build_default_rag_cfg,
    load_prepared_documents,
    record_retrieval_trace,
    run_retrieval,
)
from src.service.chat.schemas import (
    ChatDiagnostics,
    ChatRequest,
    ChatResponse,
    ChatStatus,
    RagProfile,
)
from src.service.config import ServiceSettings
from src.service.documents import (
    OverlayBM25Assembler,
    OverlayCatalogView,
    OverlayCorpusEngine,
    OverlayDocumentStore,
    OverlayHybridRetriever,
    OverlaySearchSnapshot,
)
from src.service.infra.llm import ModelCallError, TutorLLMClient, build_tutor_llm
from src.service.infra.storage import ServiceStorage
from src.service.infra.tracing import ServiceTracer, TurnTraceHandle

logger = logging.getLogger(__name__)

AVAILABLE_PROFILES: tuple[RagProfile, ...] = ("adaptive_crag", "hybrid_no_luna", "bm25_top3")
_INTERNAL_ERROR_MESSAGE = (
    "일시적인 서버 오류로 답변을 생성하지 못했습니다. "
    "잠시 후 '다시 답변'을 눌러 다시 시도해 주세요."
)
_STAGE_STATUS_MESSAGES = {
    "warming_up": "추론 서버를 깨우고 있습니다…",
    "thinking": "공시 근거를 검산하고 있습니다…",
}


def _elapsed_ms(t0: float) -> float:
    """시작 시각 t0(perf_counter) 이후 경과 밀리초를 소수 둘째 자리로 반올림해 반환한다."""
    return round((time.perf_counter() - t0) * 1000.0, 2)


@dataclass
class _TurnContext:
    """단일 채팅 턴 스트리밍 동안 공유되는 요청·추적·진행 상태 컨텍스트."""

    request: ChatRequest
    thread_id: str
    profile: RagProfile
    requested_thinking_mode: str
    owner_token_hash: str | None
    trace: TurnTraceHandle
    t_start: float
    turn_id: str | None = None
    finalized: bool = False
    answer_parts: list[str] = field(default_factory=list)
    thinking_parts: list[str] = field(default_factory=list)
    current_sources: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    llm_meta: dict[str, Any] = field(default_factory=dict)
    ttft_ms: float | None = None
    generation_ms: float | None = 0.0

    @property
    def emit_thinking(self) -> bool:
        """클라이언트에 thinking_delta·thinking 필드를 노출할지 반환한다."""
        return self.request.include_thinking or self.request.include_diagnostics

    @property
    def thinking_text(self) -> str | None:
        """누적된 사고과정 원문을 반환한다."""
        return "".join(self.thinking_parts) or None

    def elapsed_ms(self) -> float:
        """턴 시작 이후 경과 밀리초를 반올림해 반환한다."""
        return _elapsed_ms(self.t_start)

    def status_event(self, stage_name: str, message: str) -> SSEEvent:
        """현재 턴 컨텍스트 메타를 채운 status SSE 이벤트를 생성한다."""
        return SSEEvent(
            event="status",
            data={
                "stage": stage_name,
                "message": message,
                "thread_id": self.thread_id,
                "trace_id": self.trace.trace_id,
                "profile": self.profile,
            },
        )


def _llm_span_metadata(llm_meta: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """14B 생성 스팬에 기록할 공통 LLM 메타데이터 사전을 구성한다."""
    return {
        "effective_thinking_mode": llm_meta.get("effective_thinking_mode"),
        "thinking_fallback_reason": llm_meta.get("thinking_fallback_reason"),
        "max_tokens_clamped": bool(llm_meta.get("max_tokens_clamped", False)),
        "effective_max_tokens": llm_meta.get("effective_max_tokens"),
        "cold_start_retries": int(llm_meta.get("cold_start_retries", 0)),
        "think_tokens": int(llm_meta.get("think_tokens", 0)),
        "answer_tokens": int(llm_meta.get("answer_tokens", 0)),
        **extra,
    }


class FinDartChatOrchestrator:
    """3개 RAG 프로필 전환, SQLite 멀티턴 메모리, Langfuse 중첩 추적, 실시간 SSE 스트리밍 오케스트레이터."""

    def __init__(
        self,
        settings: ServiceSettings,
        *,
        docs: dict[str, dict[str, Any]] | Iterable[dict[str, Any]] | None = None,
        storage: ServiceStorage | None = None,
        tracer: ServiceTracer | None = None,
        llm_client: TutorLLMClient | None = None,
        tool_client: PrecisionToolClient | None = None,
        gatekeeper_client: QueryGatekeeperClient | None = None,
        semantic_db: SemanticStructureDB | None = None,
        dense_encoder: DenseEncoder | None = None,
        rag_cfg: dict[str, Any] | None = None,
        use_dense: bool | None = None,
    ) -> None:
        self.settings = settings
        self._explicit_docs = docs
        self._explicit_tool_client = tool_client
        self._explicit_gatekeeper_client = gatekeeper_client
        self._explicit_semantic_db = semantic_db
        self._explicit_dense_encoder = dense_encoder
        self._explicit_use_dense = use_dense
        self.rag_cfg: dict[str, Any] = (
            dict(rag_cfg) if rag_cfg is not None else build_default_rag_cfg(settings)
        )
        self.storage: ServiceStorage = storage or ServiceStorage(
            settings.sqlite_path,
            runs_jsonl_path=settings.runs_jsonl_path,
            thread_ttl_hours=settings.thread_ttl_hours,
            max_threads_per_session=settings.max_threads_per_session,
            daily_chat_limit=settings.daily_chat_limit,
            rate_limit_per_min=settings.rate_limit_per_min,
            debug_pin_rate_limit_per_min=settings.debug_pin_rate_limit_per_min,
            feedback_rate_limit_per_min=settings.feedback_rate_limit_per_min,
        )
        self.tracer: ServiceTracer = tracer or ServiceTracer(settings)
        self.llm_client: TutorLLMClient = llm_client or build_tutor_llm(settings)

        self.catalog: StructureCatalog | OverlayCatalogView | None = None
        self.sem_db: SemanticStructureDB | None = None
        self.bm25_assembler: BM25RetrieverAssembler | OverlayBM25Assembler | None = None
        self.hybrid_retriever: HybridContextualRetriever | OverlayHybridRetriever | None = None
        self.tool_client: PrecisionToolClient | None = None
        self.gatekeeper_client: QueryGatekeeperClient | None = None
        self.workflow: PrecisionSpanWorkflow | None = None
        self._overlay_store: OverlayDocumentStore | None = None
        self.overlay_engine: OverlayCorpusEngine | None = None
        self._baseline: dict[str, Any] = load_baseline()

        self._ready = False
        self._init_error: str | None = None
        self._init_lock = threading.Lock()
        self._thread_locks_guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}

    @property
    def is_ready(self) -> bool:
        """코퍼스·검색기·그래프 초기화가 완료되어 요청을 처리할 수 있는지 반환한다."""
        return self._ready

    @property
    def init_error(self) -> str | None:
        """초기화 실패 시 마지막 오류 메시지를 반환한다."""
        return self._init_error

    @property
    def document_count(self) -> int:
        """현재 활성(published) 공시 문서 총 건수를 반환한다."""
        if self.overlay_engine is not None:
            return len(self.overlay_engine.snapshot.active_doc_ids)
        return len(self.catalog.docs) if self.catalog is not None else 0

    @property
    def corpus_rev(self) -> int:
        """현재 Base+Overlay 코퍼스 단조 증가 리비전(corpus_rev)을 반환한다."""
        return self.overlay_engine.snapshot.corpus_rev if self.overlay_engine is not None else 0

    @property
    def available_profiles(self) -> list[RagProfile]:
        """현재 서비스에서 전환 가능한 RAG 프로필 목록을 반환한다."""
        return list(AVAILABLE_PROFILES)

    def _get_thread_lock(self, thread_id: str) -> threading.Lock:
        """동일 thread_id의 동시 상태 갱신을 직렬화하기 위한 스레드별 락을 반환한다."""
        with self._thread_locks_guard:
            lock = self._thread_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._thread_locks[thread_id] = lock
            return lock

    def _resolve_runtime_relative_path(self, raw_path: Path) -> Path:
        """runtime_dir 오버라이드 시 상대 경로 runtime/... 파일을 해당 런타임 디렉터리로 격리 해석한다."""
        if (
            not raw_path.is_absolute()
            and self.settings.runtime_dir != Path("runtime")
            and raw_path.parts
            and raw_path.parts[0] == "runtime"
        ):
            return self.settings.runtime_dir / Path(*raw_path.parts[1:])
        return raw_path

    def sync_snapshot_views(self, snapshot: OverlaySearchSnapshot) -> None:
        """불변 OverlaySearchSnapshot 뷰 참조를 오케스트레이터 공개 속성에 동기화한다."""
        self.catalog = snapshot.catalog
        self.sem_db = snapshot.sem_db
        self.hybrid_retriever = snapshot.hybrid_retriever
        self.bm25_assembler = snapshot.bm25_assembler
        self.workflow = snapshot.workflow

    def initialize(self) -> None:
        """공시 코퍼스, 시맨틱 구조 DB, BM25·하이브리드 검색기, Overlay 엔진 및 H5 워크플로를 초기화한다."""
        with self._init_lock:
            if self._ready:
                return
            try:
                if self._explicit_docs is not None:
                    raw_docs = self._explicit_docs
                    doc_list = list(raw_docs.values() if isinstance(raw_docs, dict) else raw_docs)
                else:
                    doc_list = load_prepared_documents(self.settings.data_dir)

                base_catalog = StructureCatalog(doc_list)
                base_sem_db = self._explicit_semantic_db or SemanticStructureDB.load_for_runtime(
                    base_catalog,
                    self._resolve_runtime_relative_path(Path(self.settings.semantic_db_path)),
                )
                base_bm25 = BM25RetrieverAssembler(
                    {doc["document_id"]: doc for doc in doc_list}, baseline=self._baseline
                )
                use_dense = (
                    self._explicit_use_dense
                    if self._explicit_use_dense is not None
                    else (
                        self._explicit_dense_encoder is not None
                        or self.settings.dense_backend != "none"
                    )
                )
                openai_api_key = self.settings.secrets.get_openai_api_key()
                base_hybrid = HybridContextualRetriever(
                    base_catalog,
                    self.rag_cfg,
                    chunk_strategy="blocks",
                    vector_cache_dir=self.settings.dense_cache_dir
                    or (self.settings.runtime_dir / "vectors"),
                    use_dense=use_dense,
                    dense_encoder=self._explicit_dense_encoder,
                    dense_api_key=openai_api_key,
                )
                self.tool_client = self._explicit_tool_client or (
                    PrecisionToolClient(
                        model=self.settings.luna_model,
                        cache_dir=self.settings.runtime_dir / "h5_tool_cache",
                        api_key=openai_api_key,
                    )
                    if openai_api_key
                    else None
                )
                self.gatekeeper_client = self._explicit_gatekeeper_client or (
                    QueryGatekeeperClient(
                        model=self.settings.luna_model,
                        cache_dir=self.settings.runtime_dir / "gatekeeper_cache",
                        api_key=openai_api_key,
                    )
                    if (self.settings.rag_gatekeeper_enabled and openai_api_key)
                    else None
                )
                overlay_store = OverlayDocumentStore(
                    self._resolve_runtime_relative_path(Path(self.settings.overlay_db_path))
                )
                self._overlay_store = overlay_store
                self.overlay_engine = OverlayCorpusEngine(
                    base_catalog=base_catalog,
                    base_sem_db=base_sem_db,
                    base_hybrid=base_hybrid,
                    base_bm25=base_bm25,
                    store=overlay_store,
                    rag_cfg=self.rag_cfg,
                    baseline=self._baseline,
                    tool_client=self.tool_client,
                    max_custom_docs=self.settings.documents.max_custom_docs,
                )
                self.sync_snapshot_views(self.overlay_engine.snapshot)
                self._ready = True
                self._init_error = None
            except Exception as exc:
                if self._overlay_store is not None:
                    with suppress(Exception):
                        self._overlay_store.close()
                    self._overlay_store = None
                self.overlay_engine = None
                self._ready = False
                self._init_error = str(exc)
                logger.exception("FinDartChatOrchestrator 초기화 실패")
                raise

    async def initialize_async(self) -> None:
        """블로킹 코퍼스·인덱스 초기화를 이벤트 루프 외부 스레드에서 실행한다."""
        await asyncio.to_thread(self.initialize)

    async def shutdown(self) -> None:
        """LLM 클라이언트, Langfuse 트레이서, SQLite 및 Overlay 저장소를 안전하게 종료한다."""
        with suppress(Exception):
            await self.llm_client.close()
        self.tracer.shutdown()
        if self._overlay_store is not None:
            with suppress(Exception):
                self._overlay_store.close()
            self._overlay_store = None
        self.storage.close()

    def _run_retrieval_sync(
        self,
        *,
        question: str,
        thread_id: str,
        profile: RagProfile,
        stored_thread: dict[str, Any] | None,
    ) -> RetrievalStageResult:
        """현재 불변 스냅샷 기준으로 선택된 RAG 프로필 검색·조립 파이프라인을 실행한다."""
        snap = self.overlay_engine.snapshot if self.overlay_engine is not None else None
        catalog, hybrid, bm25, workflow = (
            (snap.catalog, snap.hybrid_retriever, snap.bm25_assembler, snap.workflow)
            if snap is not None
            else (self.catalog, self.hybrid_retriever, self.bm25_assembler, self.workflow)
        )
        assert catalog is not None and hybrid is not None and bm25 is not None
        return run_retrieval(
            question=question,
            thread_id=thread_id,
            profile=profile,
            stored_thread=stored_thread,
            settings=self.settings,
            rag_cfg=self.rag_cfg,
            baseline=self._baseline,
            thread_lock=self._get_thread_lock(thread_id),
            catalog=catalog,
            hybrid_retriever=hybrid,
            bm25_assembler=bm25,
            workflow=workflow,
            gatekeeper_client=self.gatekeeper_client,
            snapshot=snap,
        )

    def _persist_turn_and_log(
        self,
        ctx: _TurnContext,
        stage: RetrievalStageResult,
        *,
        answer: str,
        status: ChatStatus,
        latency_ms: float,
        diagnostics: ChatDiagnostics,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """정규화 thread_turns 턴을 마감 저장하고 로컬 runs.jsonl 폴백 로그를 남긴다."""
        assert ctx.turn_id is not None
        turn_summaries_to_save: list[dict[str, Any]] | None = None
        if error_code is None:
            turn_summaries_to_save = [dict(item) for item in stage.updated_turn_summaries]
            # 최종 sufficient 답변이 확정된 턴에만 PII 마스킹된 answer_preview를 부착해 다음 턴 문맥 오염을 방지한다.
            if status == "sufficient" and answer.strip() and turn_summaries_to_save:
                preview = format_answer_preview(answer, max_chars=160)
                if preview:
                    turn_summaries_to_save[-1]["answer_preview"] = preview
        self.storage.finalize_turn(
            ctx.thread_id,
            ctx.turn_id,
            owner_token_hash=ctx.owner_token_hash,
            answer=answer,
            status=status,
            trace_id=ctx.trace.trace_id,
            profile=stage.profile,
            sources=[src.model_dump() for src in stage.sources],
            model_version=self.llm_client.model_version,
            latency_ms=latency_ms,
            error_code=error_code,
            error_message=error_message,
            cancelled=False,
            slot_state=stage.updated_slot_state if error_code is None else None,
            turn_history=stage.updated_turn_history if error_code is None else None,
            turn_summaries=turn_summaries_to_save,
            diagnostics=diagnostics.model_dump(),
            query_notice=(
                stage.query_notice.model_dump()
                if (error_code is None and stage.query_notice is not None)
                else None
            ),
            clarification_options=(
                [opt.model_dump() for opt in stage.clarification_options]
                if error_code is None
                else []
            ),
        )
        self.storage.append_run_log(
            {
                "trace_id": ctx.trace.trace_id,
                "thread_id": ctx.thread_id,
                "turn_id": ctx.turn_id,
                "profile": stage.profile,
                "status": status,
                "question": ctx.request.question,
                "answer_chars": len(answer),
                "source_ids": [s.document_id for s in stage.sources],
                "model_version": self.llm_client.model_version,
                "latency_ms": latency_ms,
                "fallback_used": stage.fallback_used,
                "error_code": error_code,
            }
        )

    def _abort_ctx_turn(self, ctx: _TurnContext, *, cancelled: bool, total_ms: float) -> None:
        """진행 중 컨텍스트가 미마감 상태일 때 취소/오류 턴을 안전 마감한다."""
        if ctx.turn_id is None or ctx.finalized:
            return
        with suppress(Exception):
            self.storage.finalize_turn(
                ctx.thread_id,
                ctx.turn_id,
                owner_token_hash=ctx.owner_token_hash,
                answer="".join(ctx.answer_parts),
                status="sufficient" if cancelled else "model_call_failed",
                trace_id=ctx.trace.trace_id,
                profile=ctx.profile,
                sources=ctx.current_sources,
                model_version=self.llm_client.model_version,
                latency_ms=total_ms,
                error_code=None if cancelled else "internal_error",
                error_message=None if cancelled else _INTERNAL_ERROR_MESSAGE,
                cancelled=cancelled,
            )
            ctx.finalized = True

    def finalize_run_terminal(self, info: RunTerminalInfo) -> None:
        """백그라운드 Run이 취소 또는 미처리 예외로 종료 시 미마감 DB 턴을 안전하게 마감한다."""
        if not info.turn_id or info.status not in {"cancelled", "failed"}:
            return
        if info.status == "failed" and not info.unhandled_error:
            return
        thread_data = self.storage.get_thread(
            info.thread_id, owner_token_hash=info.owner_token_hash
        )
        turns = (thread_data or {}).get("turns") or []
        target = next((t for t in turns if t.get("turn_id") == info.turn_id), None)
        if target is None or not target.get("running"):
            return
        cancelled = info.status == "cancelled"
        self.storage.finalize_turn(
            info.thread_id,
            info.turn_id,
            owner_token_hash=info.owner_token_hash,
            answer=info.answer,
            status="sufficient" if cancelled else "model_call_failed",
            trace_id=info.trace_id or "",
            sources=info.sources,
            model_version=self.llm_client.model_version,
            error_code=None if cancelled else (info.error_code or "internal_error"),
            error_message=None if cancelled else info.error_message,
            cancelled=cancelled,
        )

    async def _complete_turn(
        self,
        ctx: _TurnContext,
        stage: RetrievalStageResult,
        *,
        answer: str,
        final_status: ChatStatus,
        error: ModelCallError | None = None,
        extra_trace_metadata: dict[str, Any] | None = None,
    ) -> list[SSEEvent]:
        """진단 조립, DB 턴 마감·로그 기록, Langfuse 종료 및 최종 SSE 이벤트 목록을 생성한다."""
        total_ms = ctx.elapsed_ms()
        err_code = error.code if error else None
        err_msg = error.message if error else None
        thinking_text = ctx.thinking_text
        persisted_diag = build_chat_diagnostics(
            stage=stage,
            model_version=self.llm_client.model_version,
            total_ms=total_ms,
            ttft_ms=ctx.ttft_ms,
            generation_ms=ctx.generation_ms,
            thinking_text=thinking_text,
            usage=ctx.usage,
            trace_id=ctx.trace.trace_id,
            langfuse_trace_url=ctx.trace.langfuse_trace_url,
            llm_meta=ctx.llm_meta or None,
            thinking_mode_requested=ctx.requested_thinking_mode,
        )
        diagnostics = persisted_diag if ctx.request.include_diagnostics else None
        await asyncio.to_thread(
            self._persist_turn_and_log,
            ctx,
            stage,
            answer=answer,
            status=final_status,
            latency_ms=total_ms,
            diagnostics=persisted_diag,
            error_code=err_code,
            error_message=err_msg,
        )
        ctx.finalized = True
        trace_output = {"error": err_msg, "error_code": err_code} if error else {"answer": answer}
        trace_meta = (
            {
                "error_code": err_code,
                "status_code": error.status_code,
                "error_detail": error.internal_detail,
                "latency_ms": total_ms,
            }
            if error
            else {
                "latency_ms": total_ms,
                "profile": ctx.profile,
                **(extra_trace_metadata or {}),
            }
        )
        ctx.trace.finish(
            output=trace_output,
            status=final_status,
            level="ERROR" if error else None,
            status_message=(error.internal_detail or err_msg) if error else None,
            metadata=trace_meta,
        )
        terminal_event: SSEEventName = "error" if error else "done"

        response = ChatResponse(
            answer=answer,
            sources=stage.sources,
            model_version=self.llm_client.model_version,
            latency_ms=total_ms,
            trace_id=ctx.trace.trace_id,
            status=final_status,
            thread_id=ctx.thread_id,
            profile=ctx.profile,
            langfuse_trace_url=ctx.trace.langfuse_trace_url,
            thinking=thinking_text if (ctx.emit_thinking and thinking_text) else None,
            error_code=err_code,
            error_message=err_msg,
            query_notice=stage.query_notice if not error else None,
            clarification_options=list(stage.clarification_options) if not error else [],
            diagnostics=diagnostics,
        )
        events = (
            [SSEEvent(event="diagnostics", data=diagnostics.model_dump())] if diagnostics else []
        )
        events.append(SSEEvent(event=terminal_event, data=response.model_dump()))
        return events

    async def stream_chat(
        self,
        request: ChatRequest,
        *,
        owner_token_hash: str | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[SSEEvent]:
        """단일 턴 채팅을 status -> sources -> thinking_delta -> delta -> diagnostics -> done|error 순으로 스트리밍한다."""
        if not self._ready:
            raise RuntimeError("FinDartChatOrchestrator가 아직 초기화되지 않았습니다.")

        profile: RagProfile = request.profile or self.settings.default_profile
        thread_id = request.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        trace = self.tracer.start_turn_trace(
            thread_id=thread_id,
            question=request.question,
            profile=profile,
            metadata={"model_version": self.llm_client.model_version},
        )
        ctx = _TurnContext(
            request=request,
            thread_id=thread_id,
            profile=profile,
            requested_thinking_mode=request.thinking_mode or self.settings.tutor_llm_thinking_mode,
            owner_token_hash=owner_token_hash,
            trace=trace,
            t_start=time.perf_counter(),
            turn_id=turn_id,
        )

        try:
            if ctx.turn_id is None:
                started = await asyncio.to_thread(
                    self.storage.start_turn,
                    thread_id,
                    owner_token_hash=owner_token_hash or "",
                    question=request.question,
                    retry_turn_id=request.retry_turn_id,
                    run_id=run_id,
                    profile=profile,
                    trace_id=trace.trace_id,
                    is_running=True,
                )
                ctx.turn_id = str(started["turn_id"])

            # 1) status 이벤트: 검색·라우팅 시작 알림
            yield ctx.status_event("retrieving", "질문을 분석하고 관련 공시를 검색하고 있습니다.")

            stored_thread = await asyncio.to_thread(
                self.storage.get_thread, thread_id, owner_token_hash=owner_token_hash
            )
            stage = await asyncio.to_thread(
                self._run_retrieval_sync,
                question=request.question,
                thread_id=thread_id,
                profile=profile,
                stored_thread=stored_thread,
            )
            ctx.current_sources = [src.model_dump() for src in stage.sources]
            record_retrieval_trace(
                trace,
                question=request.question,
                profile=profile,
                stage=stage,
                luna_model=self.settings.luna_model,
            )

            # 2) sources 이벤트: 검색된 근거 출처 목록 전달
            yield SSEEvent(event="sources", data={"sources": ctx.current_sources})

            # 3) general / clarify / evidence_insufficient 단락 분기 (14B 호출 없음)
            if stage.status != "ready":
                answer_text = stage.short_circuit_message or EVIDENCE_INSUFFICIENT_MSG
                yield SSEEvent(event="delta", data={"delta": answer_text})
                for ev in await self._complete_turn(
                    ctx, stage, answer=answer_text, final_status=stage.status
                ):
                    yield ev
                return

            # 4) 14B 실시간 토큰 스트리밍
            t_gen_start = time.perf_counter()
            with trace.span(
                "answer_14b",
                as_type="generation",
                input={"messages": stage.messages},
                model=self.llm_client.model_version,
                metadata={
                    "provider": self.llm_client.provider_name,
                    "thinking_mode_requested": ctx.requested_thinking_mode,
                },
            ) as gen_span:
                try:
                    async with aclosing(
                        self.llm_client.stream_chat(
                            stage.messages,
                            thinking_mode=request.thinking_mode,
                            generation_mode_hint=stage.generation_mode,
                        )
                    ) as llm_stream:
                        async for chunk in llm_stream:
                            if chunk.kind == "status":
                                stage_name = chunk.status or "generating"
                                msg = chunk.text or _STAGE_STATUS_MESSAGES.get(
                                    stage_name, "답변을 생성하고 있습니다."
                                )
                                yield ctx.status_event(stage_name, msg)
                            elif chunk.kind == "thinking_delta" and chunk.text:
                                ctx.thinking_parts.append(chunk.text)
                                if ctx.emit_thinking:
                                    yield SSEEvent(
                                        event="thinking_delta", data={"delta": chunk.text}
                                    )
                            elif chunk.kind == "delta" and chunk.text:
                                if ctx.ttft_ms is None:
                                    ctx.ttft_ms = _elapsed_ms(t_gen_start)
                                ctx.answer_parts.append(chunk.text)
                                yield SSEEvent(event="delta", data={"delta": chunk.text})
                            elif chunk.kind == "usage" and chunk.usage:
                                ctx.usage = dict(chunk.usage)
                            elif chunk.kind == "meta" and chunk.metadata:
                                ctx.llm_meta.update(chunk.metadata)
                except (asyncio.CancelledError, GeneratorExit):
                    gen_span.update(
                        output="".join(ctx.answer_parts),
                        status_message="cancelled",
                        metadata={
                            "cancelled": True,
                            "ttft_ms": ctx.ttft_ms,
                            "generation_ms": _elapsed_ms(t_gen_start),
                        },
                    )
                    raise
                except Exception as exc:
                    if isinstance(exc, ModelCallError):
                        err = exc
                    else:
                        logger.exception("오케스트레이터 답변 생성 중 예기치 않은 오류")
                        err = ModelCallError(
                            _INTERNAL_ERROR_MESSAGE, code="internal_error", internal_detail=str(exc)
                        )
                    ctx.generation_ms = _elapsed_ms(t_gen_start)
                    gen_span.update(
                        level="ERROR",
                        status_message=err.internal_detail or err.message,
                        metadata=_llm_span_metadata(
                            ctx.llm_meta,
                            error_code=err.code,
                            status_code=err.status_code,
                            error_detail=err.internal_detail,
                        ),
                    )
                    for ev in await self._complete_turn(
                        ctx,
                        stage,
                        answer="".join(ctx.answer_parts),
                        final_status="model_call_failed",
                        error=err,
                    ):
                        yield ev
                    return

                ctx.generation_ms = _elapsed_ms(t_gen_start)
                full_answer = "".join(ctx.answer_parts)
                gen_span.update(
                    output=full_answer,
                    usage_details=ctx.usage or None,
                    metadata=_llm_span_metadata(
                        ctx.llm_meta,
                        ttft_ms=ctx.ttft_ms,
                        generation_ms=ctx.generation_ms,
                        thinking_mode_requested=(
                            ctx.llm_meta.get("thinking_mode_requested")
                            or ctx.requested_thinking_mode
                        ),
                    ),
                )

            # 5) 14B 답변 완료 후 근거 부재 사후 보정 또는 결정론적 사후 근거 귀속 수행
            final_status, suffix, final_sources = finalize_answer_attribution(
                stage.standalone_query or request.question,
                full_answer,
                stage.sources,
                thinking=ctx.thinking_text,
            )
            if suffix:
                ctx.answer_parts.append(suffix)
                full_answer = "".join(ctx.answer_parts)
                yield SSEEvent(event="delta", data={"delta": suffix})

            stage.sources = final_sources
            ctx.current_sources = [src.model_dump() for src in final_sources]
            selected_doc_ids = {src.document_id for src in final_sources}
            stage.candidates = [
                cand.model_copy(update={"selected": cand.document_id in selected_doc_ids})
                for cand in stage.candidates
            ]

            for ev in await self._complete_turn(
                ctx,
                stage,
                answer=full_answer,
                final_status=final_status,
                extra_trace_metadata={"source_count": len(final_sources)},
            ):
                yield ev
        except (asyncio.CancelledError, GeneratorExit):
            # 명시적 중단 시 부분 답변·출처를 cancelled=True로 보존하되 슬롯·히스토리·진단은 오염시키지 않는다.
            total_ms = ctx.elapsed_ms()
            self._abort_ctx_turn(ctx, cancelled=True, total_ms=total_ms)
            trace.finish(
                output={"answer": "".join(ctx.answer_parts), "cancelled": True},
                status="cancelled",
                status_message="cancelled",
                metadata={"latency_ms": total_ms, "profile": profile, "cancelled": True},
            )
            raise
        except Exception:
            self._abort_ctx_turn(ctx, cancelled=False, total_ms=ctx.elapsed_ms())
            raise
        finally:
            trace.finish()

    async def chat(
        self,
        request: ChatRequest,
        *,
        owner_token_hash: str | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> ChatResponse:
        """단건 비스트리밍 채팅 요청을 stream_chat 파이프라인으로 실행하고 최종 ChatResponse를 반환한다."""
        final_payload: dict[str, Any] | None = None
        async for ev in self.stream_chat(
            request, owner_token_hash=owner_token_hash, turn_id=turn_id, run_id=run_id
        ):
            if ev.event in {"done", "error"}:
                final_payload = ev.data
        if final_payload is None:
            raise RuntimeError("스트림이 done 또는 error 이벤트 없이 종료되었습니다.")
        return ChatResponse.model_validate(final_payload)


__all__ = ["AVAILABLE_PROFILES", "FinDartChatOrchestrator"]
