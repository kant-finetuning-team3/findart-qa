"""3프로필(adaptive_crag, hybrid_no_luna, bm25_top3) RAG 오케스트레이터 및 실시간 SSE 스트리밍 엔진."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import aclosing, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.baseline import load_baseline
from src.evaluation.io import require, rows, text_hash, unique
from src.rag import BM25RetrieverAssembler
from src.rag.crag.assembler import assemble_multidoc_payload
from src.rag.crag.encoders import DenseEncoder
from src.rag.crag.hybrid_retriever import DocCandidate, HybridContextualRetriever
from src.rag.crag.precision_graph import PrecisionSpanWorkflow, PrecisionToolClient
from src.rag.crag.routing_v2 import classify_general_utterance, route_query
from src.rag.crag.semantic_indexer import SemanticStructureDB
from src.rag.crag.structure_db import FilingStructure, StructureCatalog, is_table_divider
from src.rag.parsing import is_heading_line, is_unit_line
from src.service.attribution import (
    attribute_sources_to_answer,
    enrich_short_no_evidence_answer,
    is_no_evidence_answer,
)
from src.service.config import ServiceSettings
from src.service.document_overlay import (
    OverlayBM25Assembler,
    OverlayCatalogView,
    OverlayCorpusEngine,
    OverlayDocumentStore,
    OverlayHybridRetriever,
    OverlaySearchSnapshot,
    ResolvedDocumentMeta,
)
from src.service.document_overlay import (
    parse_uploaded_document as parse_uploaded_document_bytes,
)
from src.service.llm_client import ModelCallError, TutorLLMClient, build_tutor_llm
from src.service.schemas import (
    CandidateTelemetry,
    ChatDiagnostics,
    ChatRequest,
    ChatResponse,
    ChatStatus,
    CompaniesResponse,
    CompanySummary,
    DocumentCatalogItem,
    DocumentCatalogResponse,
    DocumentCreateRequest,
    DocumentIndexMeta,
    DocumentMutationResponse,
    DocumentOutlineItem,
    DocumentParseResponse,
    DocumentResponse,
    DocumentStatus,
    DocumentUpdateRequest,
    FeedbackRequest,
    FeedbackResponse,
    LatencyBreakdown,
    RagProfile,
    SourceCitation,
    ThreadDiagnosticsResponse,
    ThreadListResponse,
    ThreadResponse,
    ThreadSummaryRecord,
)
from src.service.storage import ServiceStorage
from src.service.tracing import ServiceTracer

if TYPE_CHECKING:
    from src.service.run_manager import RunTerminalInfo

logger = logging.getLogger(__name__)

SSEEventName = Literal[
    "status",
    "sources",
    "thinking_delta",
    "delta",
    "diagnostics",
    "done",
    "error",
    "cancelled",
]

AVAILABLE_PROFILES: tuple[RagProfile, ...] = (
    "adaptive_crag",
    "hybrid_no_luna",
    "bm25_top3",
)

_EVIDENCE_INSUFFICIENT_MSG = (
    "제공된 공시 문서에서 질문에 답할 수 있는 근거를 찾지 못했습니다. "
    "발행사명, 공시 유형 또는 조회할 항목·기간을 구체적으로 입력해 주세요."
)
_DEFAULT_GENERAL_MSG = (
    "안녕하세요! 한국 기업공시(DART) 분석 도우미 FinDart입니다. "
    "기업명과 확인하고 싶은 공시 항목을 알려주시면 공시 원문을 찾아 근거와 함께 답변해 드립니다."
)
_REDISPLAY_GUIDE = (
    "다음은 직전 대화에서 조회한 공시 근거입니다. "
    "사용자의 재정리 요청에 맞춰 제공된 근거만 사용해 답변하세요."
)


@dataclass(frozen=True)
class SSEEvent:
    """FastAPI SSE 응답과 테스트가 공유하는 구조화 스트림 이벤트."""

    event: SSEEventName
    data: dict[str, Any]

    def to_sse_wire(self) -> str:
        """표준 text/event-stream 포맷(event + data + 빈 줄)으로 직렬화한다."""
        payload = json.dumps(self.data, ensure_ascii=False)
        return f"event: {self.event}\ndata: {payload}\n\n"


@dataclass
class _RetrievalStageResult:
    """스레드 풀에서 완료된 라우팅·검색·CRAG·조립 단계의 내부 결과 컨테이너."""

    profile: RagProfile
    status: Literal["ready", "general", "clarify", "evidence_insufficient"]
    messages: list[dict[str, str]]
    sources: list[SourceCitation]
    candidates: list[CandidateTelemetry]
    short_circuit_message: str | None
    routing_plan: dict[str, Any]
    standalone_query: str
    margin_gap: float | None
    adaptive_skip: bool | None
    crag_action: str | None
    hop_count: int
    fallback_used: bool
    fallback_reason: str | None
    retrieval_ms: float
    luna_ms: float | None
    luna_stage_a: dict[str, Any] | None
    luna_stage_b: dict[str, Any] | None
    updated_slot_state: dict[str, Any]
    updated_turn_history: list[dict[str, Any]]
    updated_turn_summaries: list[dict[str, Any]]
    generation_mode: str | None = None


def _utc_now_iso() -> str:
    """현재 UTC 시각을 ISO-8601 문자열로 반환한다."""
    return datetime.now(UTC).isoformat()


def _build_default_rag_cfg(settings: ServiceSettings) -> dict[str, Any]:
    """ServiceSettings 기반 기본 Adaptive-CRAG 설정 사전을 구성한다."""
    cfg: dict[str, Any] = {
        "dense": {
            "backend": settings.dense_backend,
            "model": settings.dense_model,
            "revision": (
                "73d5e710bc0b1f324a60746922cbad6d38f480d4"
                if "kure-v3" in settings.dense_model.lower()
                else None
            ),
            "dimensions": (
                2048
                if "kure-v3" in settings.dense_model.lower()
                else (1536 if settings.dense_backend == "openai" else 1024)
            ),
            "max_tokens": 512,
            "batch_size": 16,
            "passage_prefix": ("passage: " if "kure-v3" in settings.dense_model.lower() else ""),
            "query_prefix": ("query: " if "kure-v3" in settings.dense_model.lower() else ""),
        },
        "chunking": {
            "block_lines": 8,
            "stride": 4,
            "section_max_chars": 1500,
            "table_max_chars": 1800,
            "table_row_window": 14,
            "table_row_stride": 10,
        },
        "retrieval": {
            "bm25_k1": 1.2,
            "bm25_b": 0.9,
            "branch_depth": 50,
            "rrf_constant": 60,
            "bm25_weight": 0.5,
            "dense_weight": 0.5,
            "top_k": 5,
            "use_company_filter": True,
        },
        "assembly": {
            "top1_max_chars": min(5200, settings.tutor_llm_max_context_chars),
            "top3_max_chars": min(10800, settings.tutor_llm_max_context_chars),
            "top3_shares": [0.48, 0.30, 0.22],
            "max_doc_chars": min(5200, settings.tutor_llm_max_context_chars),
            "preview_chars": 1800,
            "context_documents": 3,
        },
        "resolution": {
            "min_similarity": 0.65,
            "min_margin": 0.15,
            "adjacent_key_cost": 0.45,
        },
        "luna": {
            "model": settings.luna_model,
            "default_effort": settings.rag_h5_effort,
            "max_output_tokens": 1400,
            "adaptive_skip_margin": 0.18,
        },
        "crag": {
            "max_hops": 1,
            "max_steps": 3,
            "span_policy": "balanced",
            "default_mode": "service",
        },
    }
    if settings.rag_config_path and settings.rag_config_path.is_file():
        loaded = json.loads(settings.rag_config_path.read_text(encoding="utf-8"))
        for key, value in loaded.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key] = {**cfg[key], **value}
            else:
                cfg[key] = value
    # 외부 RAG 설정 파일이 로드되더라도 8192 선제 문맥 상한을 초과하지 않도록 강제 클램핑한다.
    max_ctx = settings.tutor_llm_max_context_chars
    asm = cfg.setdefault("assembly", {})
    asm["top3_max_chars"] = min(int(asm.get("top3_max_chars", max_ctx)), max_ctx)
    asm["top1_max_chars"] = min(int(asm.get("top1_max_chars", 5200)), max_ctx)
    asm["max_doc_chars"] = min(int(asm.get("max_doc_chars", 5200)), max_ctx)
    return cfg


def _load_prepared_documents(data_dir: Path) -> list[dict[str, Any]]:
    """data/prepared/rag_documents.jsonl을 로드하고 SHA-256 무결성을 검증한다."""
    rag_path = data_dir / "prepared" / "rag_documents.jsonl"
    require(rag_path.is_file(), f"공시 코퍼스 파일을 찾을 수 없습니다: {rag_path}")
    doc_map = unique(rows(rag_path), "document_id")
    for doc_id, doc in doc_map.items():
        require(
            text_hash(doc["text"]) == doc_id,
            f"공시 문서 해시 무결성 불일치: {doc_id}",
        )
    return list(doc_map.values())


def _infer_line_span(filing: FilingStructure, excerpt: str) -> list[int]:
    """발췌 문자열의 첫·마지막 비공백 줄을 원문에서 찾아 1-based [start, end] 범위를 계산한다."""
    excerpt_lines = [ln.strip() for ln in excerpt.splitlines() if ln.strip()]
    if not excerpt_lines or not filing.raw_lines:
        return []
    first_target = excerpt_lines[0]
    last_target = excerpt_lines[-1]
    start_line: int | None = None
    end_line: int | None = None
    for idx, raw_line in enumerate(filing.raw_lines, 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if start_line is None and stripped == first_target:
            start_line = idx
        if stripped == last_target:
            end_line = idx
    if start_line is not None and end_line is not None and end_line >= start_line:
        return [start_line, end_line]
    if start_line is not None:
        return [start_line, start_line]
    return [1, min(len(filing.raw_lines), max(1, len(excerpt_lines)))]


def _split_contiguous_line_spans(
    full_lines: Sequence[int],
    max_gap: int = 5,
) -> list[tuple[int, int]]:
    """정렬된 1-based 줄 번호 목록에서 인접 간격이 max_gap 초과인 비연속 구간을 분리한다."""
    ordered = sorted({int(line) for line in full_lines if int(line) >= 1})
    if not ordered:
        return []
    spans: list[tuple[int, int]] = []
    start = ordered[0]
    prev = ordered[0]
    for line in ordered[1:]:
        if line - prev > max_gap:
            spans.append((start, prev))
            start = line
        prev = line
    spans.append((start, prev))
    return spans


def _collect_structural_line_indices(filing: FilingStructure) -> set[int]:
    """공시 원문에서 소제목 시작·조상 헤더·단위·기준줄·표 머리글에 해당하는 0-based 줄 집합을 수집한다."""
    structural: set[int] = set()
    for sec in filing.sections:
        if sec.title.strip() not in {"본문", "서문"}:
            structural.add(sec.start_line)
    for ancestors in filing.line_section_ancestors:
        structural.update(ancestors)
    structural.update(filing.doc_unit_lines)
    structural.update(filing.scope_lines)
    for tbl in filing.tables:
        structural.update(tbl.header_lines)
    return structural


def _is_structural_only_span(
    filing: FilingStructure,
    start_line: int,
    end_line: int,
    *,
    structural_lines: set[int],
) -> bool:
    """1-based [start_line, end_line] 구간이 순수 구조 헤더·단위·기준줄·표 구분선만으로 이루어졌는지 판별한다."""
    s_idx = max(0, int(start_line) - 1)
    e_idx = min(len(filing.raw_lines), int(end_line))
    if s_idx >= e_idx:
        return True
    for idx in range(s_idx, e_idx):
        raw = filing.raw_lines[idx]
        stripped = raw.strip()
        if not stripped:
            continue
        if (
            idx in structural_lines
            or is_heading_line(stripped)
            or is_unit_line(stripped)
            or is_table_divider(raw)
        ):
            continue
        return False
    return True


def _extract_span_excerpt(
    filing: FilingStructure | None,
    start_line: int,
    end_line: int,
    *,
    fallback_excerpt: str = "",
) -> str:
    """공시 원문에서 1-based [start_line, end_line] 구간의 순수 발췌 문자열을 추출한다."""
    if filing is None or not filing.raw_lines:
        return fallback_excerpt
    s = max(1, int(start_line))
    e = min(len(filing.raw_lines), int(end_line))
    if s > e:
        return fallback_excerpt
    extracted = "\n".join(filing.raw_lines[s - 1 : e]).strip()
    return extracted or fallback_excerpt


def _build_excerpt_label(
    filing: FilingStructure | None,
    start_line: int,
    end_line: int,
) -> str:
    """발췌 구간에 대응하는 직전 소제목 및 행 범위 요약 라벨을 생성한다."""
    range_label = f"{start_line}~{end_line}행" if start_line != end_line else f"{start_line}행"
    if filing is not None and 0 <= start_line - 1 < len(filing.raw_lines):
        sec_id = filing.line_to_section.get(start_line - 1)
        if sec_id is not None and 0 <= sec_id < len(filing.sections):
            sec_title = filing.sections[sec_id].title.strip()
            if sec_title and sec_title not in {"본문", "서문"}:
                short_title = sec_title[:24].rstrip() + "…" if len(sec_title) > 24 else sec_title
                return f"{short_title} ({range_label})"
    return range_label


def _strip_context_header(context_text: str) -> str:
    """'[후보 문서 k] 문서 제목: ...' 또는 '문서 제목: ...' 헤더 줄을 제거한 순수 발췌를 반환한다."""
    lines = context_text.splitlines()
    if lines and ("문서 제목:" in lines[0]):
        return "\n".join(lines[1:]).lstrip("\n")
    return context_text


def _format_clarify_message(
    plan: dict[str, Any],
    clarify_message: str | None,
) -> str:
    """라우팅 또는 Luna Stage A/B의 되묻기 사유를 사용자 친화적 한국어 안내로 포맷한다."""
    action = plan.get("action")
    if action == "confirm" and plan.get("company"):
        return f"'{plan['company']}' 공시 기준으로 확인했습니다. 어떤 지표나 항목을 조회할까요?"

    base = (clarify_message or plan.get("reason") or "").strip()
    candidates = plan.get("candidates") or []
    cand_names: list[str] = []
    for item in candidates:
        if isinstance(item, str) and item.strip():
            cand_names.append(item.strip())
        elif isinstance(item, dict) and item.get("company"):
            cand_names.append(str(item["company"]))
    cand_names = list(dict.fromkeys(cand_names))[:5]

    if cand_names:
        joined = ", ".join(cand_names)
        prefix = f"{base} " if base else ""
        return f"{prefix}어느 발행사의 공시를 조회할까요? ({joined})"
    if base:
        return base
    return "조회할 발행사명 또는 공시 항목을 조금 더 구체적으로 알려주세요."


def _tracked_slots_snapshot(slot_state: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """디버그 패널에 표시할 핵심 추적 슬롯 요약을 추출한다."""
    active_plan = slot_state.get("plan") if isinstance(slot_state.get("plan"), dict) else {}
    company = plan.get("company") or active_plan.get("company")
    doc_type = plan.get("doc_type") or active_plan.get("doc_type")
    snapshot: dict[str, Any] = {}
    if company:
        snapshot["company"] = company
    if doc_type:
        snapshot["doc_type"] = doc_type
    if slot_state.get("last_query"):
        snapshot["last_query"] = slot_state["last_query"]
    if slot_state.get("pending_confirmation"):
        snapshot["pending_confirmation"] = slot_state["pending_confirmation"]
    if slot_state.get("awaiting_metric"):
        snapshot["awaiting_metric"] = True
    return snapshot


def _update_multiturn_memory(
    *,
    slot_in: dict[str, Any],
    hist_in: list[dict[str, Any]],
    sum_in: list[dict[str, Any]],
    question: str,
    standalone_query: str,
    plan: dict[str, Any],
    raw_status: str,
    contexts: list[dict[str, Any]],
    retrieved_ids: list[str],
    corpus_rev: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """단일 턴 라우팅·검색 결과를 SQLite 저장용 멀티턴 슬롯·이력·요약으로 갱신한다."""
    slot_state = dict(slot_in)
    turn_history = list(hist_in)
    turn_summaries = list(sum_in)
    action = str(plan.get("action") or raw_status)

    if raw_status == "general":
        # 일상 대화·비공시 잡담 턴은 기존 멀티턴 활성 발행사·대기 슬롯·직전 발췌를 오염시키지 않는다.
        turn_no = len(turn_history) + 1
        turn_history.append(
            {
                "turn": turn_no,
                "question": question,
                "standalone_query": standalone_query,
                "contexts": [],
            }
        )
        turn_summaries.append(
            {
                "turn": turn_no,
                "question": question[:80],
                "company": None,
                "action": "general",
                "doc_ids": [],
            }
        )
        return slot_state, turn_history, turn_summaries

    if plan.get("company"):
        slot_state["plan"] = dict(plan)

    if raw_status in {"confirm", "clarify_metric"}:
        slot_state["awaiting_metric"] = True
        slot_state.pop("pending_confirmation", None)
    elif raw_status == "clarify":
        if plan.get("suggestion"):
            slot_state["pending_confirmation"] = plan["suggestion"]
        slot_state["awaiting_metric"] = False
    else:
        slot_state["awaiting_metric"] = False
        slot_state.pop("pending_confirmation", None)

    slot_state["last_query"] = question
    if corpus_rev is not None:
        slot_state["corpus_rev"] = int(corpus_rev)
    if contexts:
        slot_state["last_contexts"] = contexts
    if retrieved_ids:
        slot_state["last_retrieved_ids"] = list(retrieved_ids)

    turn_no = len(turn_history) + 1
    turn_history.append(
        {
            "turn": turn_no,
            "question": question,
            "standalone_query": standalone_query,
            "contexts": contexts,
        }
    )
    turn_summaries.append(
        {
            "turn": turn_no,
            "question": question[:80],
            "company": plan.get("company"),
            "action": action,
            "doc_ids": [str(c.get("document_id", ""))[:10] for c in contexts],
        }
    )
    return slot_state, turn_history, turn_summaries


def _sanitize_slot_state_for_snapshot(
    slot_in: dict[str, Any],
    snapshot: OverlaySearchSnapshot,
) -> dict[str, Any]:
    """문서 변경(corpus_rev 변화) 또는 사용 중단·삭제 시 기존 스레드의 stale slot_state 오염을 방지한다."""
    slot_state = dict(slot_in)
    if not slot_state:
        return slot_state

    active_ids = snapshot.active_doc_ids
    active_companies = set(snapshot.catalog.companies)
    active_doc_types = set(snapshot.catalog.doc_types)
    prev_rev = slot_state.get("corpus_rev")
    rev_changed = prev_rev != snapshot.corpus_rev

    if rev_changed:
        # 코퍼스 리비전이 변경되면 직전 발췌 캐시를 비워 편집 전·중단된 본문 재표시를 차단한다.
        slot_state.pop("last_contexts", None)
        slot_state.pop("last_retrieved_ids", None)
    else:
        raw_contexts = slot_state.get("last_contexts")
        if isinstance(raw_contexts, list):
            filtered_contexts = [
                ctx
                for ctx in raw_contexts
                if isinstance(ctx, dict) and str(ctx.get("document_id", "")) in active_ids
            ]
            if filtered_contexts:
                slot_state["last_contexts"] = filtered_contexts
            else:
                slot_state.pop("last_contexts", None)

        raw_ids = slot_state.get("last_retrieved_ids")
        if isinstance(raw_ids, list):
            filtered_ids = [str(did) for did in raw_ids if str(did) in active_ids]
            if filtered_ids:
                slot_state["last_retrieved_ids"] = filtered_ids
            else:
                slot_state.pop("last_retrieved_ids", None)

    raw_plan = slot_state.get("plan")
    if isinstance(raw_plan, dict):
        plan_copy = dict(raw_plan)
        plan_company = plan_copy.get("company")
        plan_doc_type = plan_copy.get("doc_type")
        if plan_company and str(plan_company) not in active_companies:
            slot_state.pop("plan", None)
            slot_state.pop("awaiting_metric", None)
            slot_state.pop("pending_confirmation", None)
        else:
            if (plan_doc_type and str(plan_doc_type) not in active_doc_types) or (
                plan_company
                and plan_doc_type
                and snapshot.catalog.count_scope(str(plan_company), str(plan_doc_type)) == 0
            ):
                plan_copy["doc_type"] = None
            slot_state["plan"] = plan_copy

    pending = slot_state.get("pending_confirmation")
    if pending and str(pending) not in active_companies:
        slot_state.pop("pending_confirmation", None)

    return slot_state


def _format_standalone_query(question: str, plan: dict[str, Any]) -> str:
    """후속 질의에서 상속된 발행사명을 결합한 진단용 독립 질의 문자열을 생성한다."""
    company = plan.get("company")
    if company and plan.get("followup") and str(company) not in question:
        return f"{company} {question}"
    return question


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
        semantic_db: SemanticStructureDB | None = None,
        dense_encoder: DenseEncoder | None = None,
        rag_cfg: dict[str, Any] | None = None,
        use_dense: bool | None = None,
    ) -> None:
        self.settings = settings
        self._explicit_docs = docs
        self._explicit_tool_client = tool_client
        self._explicit_semantic_db = semantic_db
        self._explicit_dense_encoder = dense_encoder
        self._explicit_use_dense = use_dense
        self.rag_cfg: dict[str, Any] = (
            dict(rag_cfg) if rag_cfg is not None else _build_default_rag_cfg(settings)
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
        if self.overlay_engine is None:
            return 0
        return self.overlay_engine.snapshot.corpus_rev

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

    def _resolve_semantic_db_path(self) -> Path:
        """runtime_dir 오버라이드 시 상대 경로 시맨틱 DB를 해당 런타임 디렉터리로 격리 해석한다."""
        return self._resolve_runtime_relative_path(Path(self.settings.semantic_db_path))

    def _resolve_overlay_db_path(self) -> Path:
        """runtime_dir 오버라이드 시 상대 경로 Overlay SQLite DB를 해당 런타임 디렉터리로 격리 해석한다."""
        return self._resolve_runtime_relative_path(Path(self.settings.overlay_db_path))

    def _sync_snapshot_views(self, snapshot: OverlaySearchSnapshot) -> None:
        """불변 OverlaySearchSnapshot 뷰 참조를 오케스트레이터 공개 속성에 동기화한다."""
        self.catalog = snapshot.catalog
        self.sem_db = snapshot.sem_db
        self.hybrid_retriever = snapshot.hybrid_retriever
        self.bm25_assembler = snapshot.bm25_assembler
        self.workflow = snapshot.workflow

    def _require_overlay_engine(self) -> OverlayCorpusEngine:
        """초기화된 OverlayCorpusEngine 인스턴스를 반환하고 미준비 시 RuntimeError를 발생시킨다."""
        if self.overlay_engine is None:
            raise RuntimeError("FinDartChatOrchestrator가 아직 초기화되지 않았습니다.")
        return self.overlay_engine

    def initialize(self) -> None:
        """공시 코퍼스, 시맨틱 구조 DB, BM25·하이브리드 검색기, Overlay 엔진 및 H5 워크플로를 초기화한다."""
        with self._init_lock:
            if self._ready:
                return
            try:
                if self._explicit_docs is not None:
                    doc_list = (
                        list(self._explicit_docs.values())
                        if isinstance(self._explicit_docs, dict)
                        else list(self._explicit_docs)
                    )
                else:
                    doc_list = _load_prepared_documents(self.settings.data_dir)

                docs_by_id = {doc["document_id"]: doc for doc in doc_list}
                base_catalog = StructureCatalog(doc_list)
                if self._explicit_semantic_db is not None:
                    base_sem_db = self._explicit_semantic_db
                else:
                    sem_db_path = self._resolve_semantic_db_path()
                    base_sem_db = SemanticStructureDB.load_for_runtime(base_catalog, sem_db_path)

                base_bm25 = BM25RetrieverAssembler(docs_by_id, baseline=self._baseline)

                use_dense = (
                    self._explicit_use_dense
                    if self._explicit_use_dense is not None
                    else (
                        self._explicit_dense_encoder is not None
                        or self.settings.dense_backend != "none"
                    )
                )
                vector_cache_dir = self.settings.dense_cache_dir or (
                    self.settings.runtime_dir / "vectors"
                )
                openai_api_key = self.settings.secrets.get_openai_api_key()
                base_hybrid = HybridContextualRetriever(
                    base_catalog,
                    self.rag_cfg,
                    chunk_strategy="blocks",
                    vector_cache_dir=vector_cache_dir,
                    use_dense=use_dense,
                    dense_encoder=self._explicit_dense_encoder,
                    dense_api_key=openai_api_key,
                )

                if self._explicit_tool_client is not None:
                    self.tool_client = self._explicit_tool_client
                elif openai_api_key:
                    self.tool_client = PrecisionToolClient(
                        model=self.settings.luna_model,
                        cache_dir=self.settings.runtime_dir / "h5_tool_cache",
                        api_key=openai_api_key,
                    )
                else:
                    self.tool_client = None

                overlay_store = OverlayDocumentStore(self._resolve_overlay_db_path())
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
                self._sync_snapshot_views(self.overlay_engine.snapshot)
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
        try:
            await self.llm_client.close()
        except Exception as exc:
            logger.debug("LLM 클라이언트 종료 무시: %s", exc)
        self.tracer.shutdown()
        if self._overlay_store is not None:
            try:
                self._overlay_store.close()
            except Exception as exc:
                logger.debug("Overlay 저장소 종료 무시: %s", exc)
            self._overlay_store = None
        self.storage.close()

    def _build_sources_from_contexts(
        self,
        contexts: list[dict[str, Any]],
        score_map: dict[str, float],
        *,
        catalog: StructureCatalog | OverlayCatalogView | None = None,
    ) -> list[SourceCitation]:
        """조립된 문맥 목록을 API 표준 SourceCitation 목록으로 변환한다."""
        active_catalog = catalog or self.catalog
        assert active_catalog is not None
        sources: list[SourceCitation] = []
        next_rank = 1
        for ctx in contexts:
            doc_id = str(ctx["document_id"])
            filing = active_catalog.filings_by_id.get(doc_id)
            raw_excerpt = (
                str(ctx["excerpt"])
                if ctx.get("excerpt") is not None
                else _strip_context_header(str(ctx.get("text", "")))
            )
            company = filing.company_label if filing else "미상"
            doc_type = filing.doc_types_label if filing else ""
            title = filing.title if filing else doc_id
            score = score_map.get(doc_id)

            full_lines = ctx.get("full_source_lines") or []
            raw_spans = _split_contiguous_line_spans(full_lines, max_gap=5) if full_lines else []
            if len(raw_spans) >= 2 and filing is not None:
                # 1~2줄 단독 조상 소제목·단위·기준줄·표 구분선 조각의 독립 SourceCitation 분리를 차단한다.
                structural_lines = _collect_structural_line_indices(filing)
                non_structural_spans = [
                    span
                    for span in raw_spans
                    if not _is_structural_only_span(
                        filing,
                        span[0],
                        span[1],
                        structural_lines=structural_lines,
                    )
                ]
                spans = non_structural_spans or raw_spans
            else:
                spans = raw_spans

            if len(spans) >= 2:
                # 동일 문서 내 비연속 발췌 구간을 번호가 부여된 개별 출처로 분리한다.
                for excerpt_idx, (start_line, end_line) in enumerate(spans, 1):
                    sources.append(
                        SourceCitation(
                            source_id=f"S{next_rank}",
                            rank=next_rank,
                            document_id=doc_id,
                            company=company,
                            doc_type=doc_type,
                            title=title,
                            excerpt=_extract_span_excerpt(
                                filing,
                                start_line,
                                end_line,
                                fallback_excerpt=raw_excerpt,
                            ),
                            line_span=[start_line, end_line],
                            score=score,
                            excerpt_index=excerpt_idx,
                            excerpt_label=_build_excerpt_label(filing, start_line, end_line),
                        )
                    )
                    next_rank += 1
            else:
                if spans:
                    line_span = [spans[0][0], spans[0][1]]
                elif filing is not None:
                    line_span = _infer_line_span(filing, raw_excerpt)
                else:
                    line_span = []

                sources.append(
                    SourceCitation(
                        source_id=f"S{next_rank}",
                        rank=next_rank,
                        document_id=doc_id,
                        company=company,
                        doc_type=doc_type,
                        title=title,
                        excerpt=raw_excerpt,
                        line_span=line_span,
                        score=score,
                    )
                )
                next_rank += 1
        return sources

    def _build_candidates_telemetry(
        self,
        candidates: list[DocCandidate],
        selected_ids: set[str],
        *,
        catalog: StructureCatalog | OverlayCatalogView | None = None,
    ) -> list[CandidateTelemetry]:
        """하이브리드 검색 후보 목록을 디버그 패널용 CandidateTelemetry로 변환한다."""
        active_catalog = catalog or self.catalog
        assert active_catalog is not None
        items: list[CandidateTelemetry] = []
        for rank, cand in enumerate(candidates, 1):
            filing = active_catalog.filings_by_id.get(cand.document_id)
            items.append(
                CandidateTelemetry(
                    rank=rank,
                    document_id=cand.document_id,
                    company=filing.company_label if filing else "",
                    doc_type=filing.doc_types_label if filing else "",
                    title=filing.title if filing else cand.document_id,
                    rrf_score=cand.rrf_score,
                    bm25_rank=cand.bm25_rank,
                    dense_rank=cand.dense_rank,
                    selected=cand.document_id in selected_ids,
                )
            )
        return items

    def _run_hybrid_no_luna_internal(
        self,
        *,
        question: str,
        slot_in: dict[str, Any],
        snapshot: OverlaySearchSnapshot | None = None,
    ) -> dict[str, Any]:
        """외부 LLM 호출 없이 라우팅·하이브리드 RRF 검색·다중 문서 조립을 결정론적으로 실행한다."""
        active_catalog = snapshot.catalog if snapshot is not None else self.catalog
        active_hybrid = snapshot.hybrid_retriever if snapshot is not None else self.hybrid_retriever
        assert active_catalog is not None
        assert active_hybrid is not None

        plan = route_query(
            question,
            slot_in,
            active_catalog,
            self.rag_cfg,
            mode="service",
        )
        action = str(plan.get("action") or "search")
        if action in {
            "general",
            "confirm",
            "redisplay",
            "zero_catalog",
            "clarify",
            "clarify_metric",
        }:
            return {
                "question": question,
                "status": action,
                "routing_plan": plan,
                "search_result": {},
                "generation_mode": "p0lock",
                "committed": None,
                "fallback_triggered": False,
                "final_payload": {
                    "question": question,
                    "messages": [],
                    "contexts": [],
                    "retrieved_document_ids": [],
                    "clarify_message": plan.get("reason"),
                },
                "telemetry": {},
            }

        max_ctx_chars = self.settings.tutor_llm_max_context_chars
        ret_cfg = self.rag_cfg.get("retrieval", {})
        asm_cfg = self.rag_cfg.get("assembly", {})
        total_budget = min(int(asm_cfg.get("top3_max_chars", max_ctx_chars)), max_ctx_chars)
        max_doc_chars = min(int(asm_cfg.get("max_doc_chars", 5200)), total_budget)
        raw_shares = asm_cfg.get("top3_shares", (0.48, 0.30, 0.22))
        shares = tuple(float(v) for v in raw_shares)

        sr = active_hybrid.search(
            question,
            company=plan.get("company"),
            doc_type=plan.get("doc_type"),
            top_k=int(ret_cfg.get("top_k", 5)),
            use_company_filter=bool(ret_cfg.get("use_company_filter", True)),
        )
        candidates: list[DocCandidate] = list(sr.get("candidates") or [])
        payload = assemble_multidoc_payload(
            candidates,
            active_catalog,
            question,
            top_n=int(asm_cfg.get("context_documents", 3)),
            total_budget=total_budget,
            shares=shares,
            max_doc_chars=max_doc_chars,
            idf_map=active_hybrid.idf_map,
            baseline=self._baseline,
            retrieved_document_ids=sr.get("retrieved_document_ids"),
        )
        return {
            "question": question,
            "status": "ok",
            "routing_plan": plan,
            "search_result": sr,
            "generation_mode": "b512g",
            "committed": None,
            "fallback_triggered": False,
            "final_payload": payload,
            "telemetry": {},
        }

    def _run_workflow_profile_sync(
        self,
        *,
        question: str,
        thread_id: str,
        profile: RagProfile,
        stored_thread: dict[str, Any] | None,
    ) -> _RetrievalStageResult:
        """adaptive_crag(H5 Precision-Span) 또는 hybrid_no_luna 프로필을 동기 실행한다."""
        snapshot = self.overlay_engine.snapshot if self.overlay_engine is not None else None
        active_catalog = snapshot.catalog if snapshot is not None else self.catalog
        active_hybrid = snapshot.hybrid_retriever if snapshot is not None else self.hybrid_retriever
        active_workflow = snapshot.workflow if snapshot is not None else self.workflow
        assert active_catalog is not None
        assert active_hybrid is not None

        t0 = time.perf_counter()
        use_h5 = profile == "adaptive_crag" and active_workflow is not None
        max_ctx_chars = self.settings.tutor_llm_max_context_chars
        asm_cfg = self.rag_cfg.get("assembly", {})
        crag_cfg = self.rag_cfg.get("crag", {})
        h5_run_options: dict[str, Any] = {
            "effort": self.settings.rag_h5_effort,
            "max_steps": int(crag_cfg.get("max_steps", 3)),
            "span_policy": str(crag_cfg.get("span_policy", "balanced")),
            "abstain_on_insufficient": True,
            "single_doc_max_chars": min(3600, max_ctx_chars),
            "multi_doc_total_chars": min(5400, max_ctx_chars),
            "multi_doc_per_doc_cap": min(2600, max_ctx_chars),
            "preview_chars": int(asm_cfg.get("preview_chars", 1200)),
        }

        fallback_used = False
        fallback_reason: str | None = None
        raw_slot_in = dict((stored_thread or {}).get("slot_state") or {})
        slot_in = (
            _sanitize_slot_state_for_snapshot(raw_slot_in, snapshot)
            if snapshot is not None
            else raw_slot_in
        )
        hist_in = list((stored_thread or {}).get("turn_history") or [])
        sum_in = list((stored_thread or {}).get("turn_summaries") or [])

        thread_lock = self._get_thread_lock(thread_id)
        with thread_lock:
            if use_h5:
                assert active_workflow is not None
                try:
                    out = active_workflow.run_question(
                        question,
                        mode="service",
                        run_options=h5_run_options,
                        thread_id=thread_id,
                        slot_state=dict(slot_in),
                    )
                except Exception as exc:
                    # H5 그래프 내부 예기치 않은 오류 시 hybrid_no_luna 경로로 무손실 폴백한다.
                    logger.warning(
                        "adaptive_crag H5 실행 예외로 hybrid_no_luna 무손실 폴백: %s", exc
                    )
                    fallback_used = True
                    fallback_reason = f"graph_fallback:{type(exc).__name__}"
                    out = self._run_hybrid_no_luna_internal(
                        question=question,
                        slot_in=slot_in,
                        snapshot=snapshot,
                    )
            else:
                out = self._run_hybrid_no_luna_internal(
                    question=question,
                    slot_in=slot_in,
                    snapshot=snapshot,
                )

        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        telem = dict(out.get("telemetry") or {})
        if out.get("fallback_triggered") or telem.get("fallback_error"):
            fallback_used = True
            fallback_reason = str(telem.get("fallback_error") or "h5_tool_fallback")

        luna_latency_val = telem.get("luna_latency_ms")
        luna_ms = (
            float(luna_latency_val)
            if luna_latency_val is not None and float(luna_latency_val) > 0.0
            else None
        )

        plan = dict(out.get("routing_plan") or {})
        raw_status = str(out.get("status", "ok"))
        payload = dict(out.get("final_payload") or {})
        contexts = list(payload.get("contexts") or [])
        messages = list(payload.get("messages") or [])
        if raw_status == "redisplay" and not contexts and slot_in.get("last_contexts"):
            contexts = list(slot_in["last_contexts"])

        sr = dict(out.get("search_result") or {})
        candidates: list[DocCandidate] = list(sr.get("candidates") or [])
        score_map = {c.document_id: c.rrf_score for c in candidates}
        sources = self._build_sources_from_contexts(contexts, score_map, catalog=active_catalog)
        selected_ids = {s.document_id for s in sources}
        cand_telemetry = self._build_candidates_telemetry(
            candidates,
            selected_ids,
            catalog=active_catalog,
        )

        standalone_query = _format_standalone_query(question, plan)
        retrieved_ids = list(
            payload.get("retrieved_document_ids") or sr.get("retrieved_document_ids") or []
        )
        updated_slot_state, updated_turn_history, updated_turn_summaries = _update_multiturn_memory(
            slot_in=slot_in,
            hist_in=hist_in,
            sum_in=sum_in,
            question=question,
            standalone_query=standalone_query,
            plan=plan,
            raw_status=raw_status,
            contexts=contexts,
            retrieved_ids=retrieved_ids,
            corpus_rev=(snapshot.corpus_rev if snapshot is not None else None),
        )

        tools_used = [str(t) for t in (telem.get("tools_used") or [])]
        steps = int(telem.get("steps") or 0)
        hop_count = max(0, steps - 1) if steps > 0 else 0
        adaptive_skip: bool | None = None
        if use_h5 and raw_status == "ok" and candidates:
            adaptive_skip = steps == 1 and not tools_used and not fallback_used

        crag_action: str | None = None
        if raw_status == "abstain":
            crag_action = "abstain"
        elif use_h5:
            if fallback_used:
                crag_action = "fallback"
            elif tools_used:
                crag_action = "precision_tools:" + ",".join(dict.fromkeys(tools_used))
            elif out.get("committed") is not None:
                crag_action = "commit_evidence"

        # H5 텔레메트리를 Langfuse 관찰 스팬 호환 구조로 요약한다.
        h5_stage_meta: dict[str, Any] | None = None
        if use_h5 and int(telem.get("luna_calls") or 0) > 0:
            h5_stage_meta = {
                "parsed": out.get("committed"),
                "meta": {
                    "model": self.settings.luna_model,
                    "input_tokens": int(telem.get("input_tokens") or 0),
                    "output_tokens": int(telem.get("output_tokens") or 0),
                    "reasoning_tokens": int(telem.get("reasoning_tokens") or 0),
                    "steps": steps,
                    "tools_used": tools_used,
                    "abstained": bool(telem.get("abstained", False)),
                },
            }

        # 비검색/일상대화/재표시/기권(abstain)/근거부족 단락 분기를 서비스 표준 상태로 매핑한다.
        if raw_status == "general":
            msg = str(payload.get("clarify_message") or plan.get("reason") or _DEFAULT_GENERAL_MSG)
            general_candidates = [c.model_copy(update={"selected": False}) for c in cand_telemetry]
            return _RetrievalStageResult(
                profile=profile,
                status="general",
                messages=[],
                sources=[],
                candidates=general_candidates,
                short_circuit_message=msg,
                routing_plan=plan,
                standalone_query=standalone_query,
                margin_gap=sr.get("margin_gap"),
                adaptive_skip=adaptive_skip,
                crag_action="out_of_scope" if telem.get("out_of_scope") else crag_action,
                hop_count=hop_count,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                retrieval_ms=retrieval_ms,
                luna_ms=luna_ms,
                luna_stage_a=None,
                luna_stage_b=h5_stage_meta,
                updated_slot_state=updated_slot_state,
                updated_turn_history=updated_turn_history,
                updated_turn_summaries=updated_turn_summaries,
            )

        if raw_status in {"clarify", "clarify_metric", "confirm"}:
            return _RetrievalStageResult(
                profile=profile,
                status="clarify",
                messages=[],
                sources=[],
                candidates=cand_telemetry,
                short_circuit_message=_format_clarify_message(plan, payload.get("clarify_message")),
                routing_plan=plan,
                standalone_query=standalone_query,
                margin_gap=sr.get("margin_gap"),
                adaptive_skip=adaptive_skip,
                crag_action=crag_action,
                hop_count=hop_count,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                retrieval_ms=retrieval_ms,
                luna_ms=luna_ms,
                luna_stage_a=None,
                luna_stage_b=h5_stage_meta,
                updated_slot_state=updated_slot_state,
                updated_turn_history=updated_turn_history,
                updated_turn_summaries=updated_turn_summaries,
            )

        if raw_status in {"zero_catalog", "abstain"}:
            msg = str(
                payload.get("clarify_message") or plan.get("reason") or _EVIDENCE_INSUFFICIENT_MSG
            )
            return _RetrievalStageResult(
                profile=profile,
                status="evidence_insufficient",
                messages=[],
                sources=[],
                candidates=cand_telemetry,
                short_circuit_message=msg,
                routing_plan=plan,
                standalone_query=standalone_query,
                margin_gap=sr.get("margin_gap"),
                adaptive_skip=adaptive_skip,
                crag_action=crag_action,
                hop_count=hop_count,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                retrieval_ms=retrieval_ms,
                luna_ms=luna_ms,
                luna_stage_a=None,
                luna_stage_b=h5_stage_meta,
                updated_slot_state=updated_slot_state,
                updated_turn_history=updated_turn_history,
                updated_turn_summaries=updated_turn_summaries,
            )

        if raw_status == "redisplay" and contexts and not messages:
            joined = "\n\n".join(str(c.get("text", "")) for c in contexts)
            if len(joined) > max_ctx_chars:
                joined = joined[:max_ctx_chars]
            messages = [
                {"role": "system", "content": self._baseline["prompt"]["system_prompt"]},
                {
                    "role": "user",
                    "content": f"{_REDISPLAY_GUIDE}\n\n{joined}\n\n질문: {question}",
                },
            ]

        raw_gen_mode = out.get("generation_mode")
        generation_mode = str(raw_gen_mode) if raw_gen_mode else None

        if not contexts or not messages:
            unselected_candidates = [
                c.model_copy(update={"selected": False}) for c in cand_telemetry
            ]
            return _RetrievalStageResult(
                profile=profile,
                status="evidence_insufficient",
                messages=[],
                sources=[],
                candidates=unselected_candidates,
                short_circuit_message=_EVIDENCE_INSUFFICIENT_MSG,
                routing_plan=plan,
                standalone_query=standalone_query,
                margin_gap=sr.get("margin_gap"),
                adaptive_skip=adaptive_skip,
                crag_action=crag_action,
                hop_count=hop_count,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                retrieval_ms=retrieval_ms,
                luna_ms=luna_ms,
                luna_stage_a=None,
                luna_stage_b=h5_stage_meta,
                updated_slot_state=updated_slot_state,
                updated_turn_history=updated_turn_history,
                updated_turn_summaries=updated_turn_summaries,
            )

        return _RetrievalStageResult(
            profile=profile,
            status="ready",
            messages=messages,
            sources=sources,
            candidates=cand_telemetry,
            short_circuit_message=None,
            routing_plan=plan,
            standalone_query=standalone_query,
            margin_gap=sr.get("margin_gap"),
            adaptive_skip=adaptive_skip,
            crag_action=crag_action,
            hop_count=hop_count,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            retrieval_ms=retrieval_ms,
            luna_ms=luna_ms,
            luna_stage_a=None,
            luna_stage_b=h5_stage_meta,
            updated_slot_state=updated_slot_state,
            updated_turn_history=updated_turn_history,
            updated_turn_summaries=updated_turn_summaries,
            generation_mode=generation_mode,
        )

    def _run_bm25_top3_sync(
        self,
        *,
        question: str,
        stored_thread: dict[str, Any] | None,
    ) -> _RetrievalStageResult:
        """BM25RetrieverAssembler/OverlayBM25Assembler의 assemble_top3_multidoc 프로필을 동기 실행한다."""
        snapshot = self.overlay_engine.snapshot if self.overlay_engine is not None else None
        active_bm25 = snapshot.bm25_assembler if snapshot is not None else self.bm25_assembler
        active_catalog = snapshot.catalog if snapshot is not None else self.catalog
        assert active_bm25 is not None
        assert active_catalog is not None

        t0 = time.perf_counter()
        raw_slot_state = dict((stored_thread or {}).get("slot_state") or {})
        slot_state = (
            _sanitize_slot_state_for_snapshot(raw_slot_state, snapshot)
            if snapshot is not None
            else raw_slot_state
        )
        turn_history = list((stored_thread or {}).get("turn_history") or [])
        turn_summaries = list((stored_thread or {}).get("turn_summaries") or [])

        # bm25_top3 프로필에서도 순수 일상 발화는 검색·14B 호출 없이 status='general'로 단락하고 기존 slot_state를 보존한다.
        general = classify_general_utterance(
            question,
            active_catalog,  # type: ignore[arg-type]
            has_pending_confirmation=bool(slot_state.get("pending_confirmation")),
        )
        if general is not None:
            general_intent, reply_message = general
            general_plan: dict[str, Any] = {
                "action": "general",
                "company": None,
                "origin": None,
                "doc_type": None,
                "user_confirmed": False,
                "general_intent": general_intent,
                "reason": reply_message,
            }
            turn_no = len(turn_history) + 1
            turn_history.append(
                {
                    "turn": turn_no,
                    "question": question,
                    "standalone_query": question,
                    "contexts": [],
                }
            )
            turn_summaries.append(
                {
                    "turn": turn_no,
                    "question": question[:80],
                    "company": None,
                    "action": "general",
                    "doc_ids": [],
                }
            )
            retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return _RetrievalStageResult(
                profile="bm25_top3",
                status="general",
                messages=[],
                sources=[],
                candidates=[],
                short_circuit_message=reply_message,
                routing_plan=general_plan,
                standalone_query=question,
                margin_gap=None,
                adaptive_skip=None,
                crag_action=None,
                hop_count=0,
                fallback_used=False,
                fallback_reason=None,
                retrieval_ms=retrieval_ms,
                luna_ms=None,
                luna_stage_a=None,
                luna_stage_b=None,
                updated_slot_state=slot_state,
                updated_turn_history=turn_history,
                updated_turn_summaries=turn_summaries,
            )

        search_out = active_bm25.search(question, top_k=5, use_company_filter=True)
        assembled = active_bm25.assemble_top3_multidoc(
            question,
            max_chars=self.settings.tutor_llm_max_context_chars,
            retrieve_k=5,
            use_company_filter=True,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ranked_pairs: list[tuple[str, float]] = list(search_out.get("results") or [])
        score_map = {doc_id: float(score) for doc_id, score in ranked_pairs}
        top_score = ranked_pairs[0][1] if ranked_pairs else 0.0

        contexts = list(assembled.get("contexts") or [])
        messages = list(assembled.get("messages") or [])
        sources = self._build_sources_from_contexts(contexts, score_map, catalog=active_catalog)
        selected_ids = {s.document_id for s in sources}

        cand_telemetry: list[CandidateTelemetry] = []
        for rank, (doc_id, score) in enumerate(ranked_pairs, 1):
            filing = active_catalog.filings_by_id.get(doc_id)
            cand_telemetry.append(
                CandidateTelemetry(
                    rank=rank,
                    document_id=doc_id,
                    company=filing.company_label if filing else "",
                    doc_type=filing.doc_types_label if filing else "",
                    title=filing.title if filing else doc_id,
                    rrf_score=float(score),
                    bm25_rank=rank,
                    dense_rank=None,
                    selected=doc_id in selected_ids,
                )
            )

        filter_company = assembled.get("filter_company")
        plan: dict[str, Any] = {
            "action": "search",
            "company": filter_company,
            "origin": "explicit" if filter_company else None,
            "doc_type": None,
            "user_confirmed": bool(filter_company),
        }

        if filter_company:
            slot_state["plan"] = plan
        slot_state["last_query"] = question
        if snapshot is not None:
            slot_state["corpus_rev"] = snapshot.corpus_rev
        slot_state["last_contexts"] = contexts
        slot_state["last_retrieved_ids"] = list(assembled.get("retrieved_document_ids") or [])

        turn_no = len(turn_history) + 1
        turn_history.append(
            {
                "turn": turn_no,
                "question": question,
                "standalone_query": question,
                "contexts": contexts,
            }
        )
        turn_summaries.append(
            {
                "turn": turn_no,
                "question": question[:80],
                "company": filter_company,
                "action": "search",
                "doc_ids": [c["document_id"][:10] for c in contexts],
            }
        )

        if top_score <= 0.0 or not contexts or not messages:
            return _RetrievalStageResult(
                profile="bm25_top3",
                status="evidence_insufficient",
                messages=[],
                sources=[],
                candidates=cand_telemetry,
                short_circuit_message=_EVIDENCE_INSUFFICIENT_MSG,
                routing_plan=plan,
                standalone_query=question,
                margin_gap=assembled.get("margin_gap"),
                adaptive_skip=None,
                crag_action=None,
                hop_count=0,
                fallback_used=False,
                fallback_reason=None,
                retrieval_ms=retrieval_ms,
                luna_ms=None,
                luna_stage_a=None,
                luna_stage_b=None,
                updated_slot_state=slot_state,
                updated_turn_history=turn_history,
                updated_turn_summaries=turn_summaries,
            )

        return _RetrievalStageResult(
            profile="bm25_top3",
            status="ready",
            messages=messages,
            sources=sources,
            candidates=cand_telemetry,
            short_circuit_message=None,
            routing_plan=plan,
            standalone_query=question,
            margin_gap=assembled.get("margin_gap"),
            adaptive_skip=None,
            crag_action=None,
            hop_count=0,
            fallback_used=False,
            fallback_reason=None,
            retrieval_ms=retrieval_ms,
            luna_ms=None,
            luna_stage_a=None,
            luna_stage_b=None,
            updated_slot_state=slot_state,
            updated_turn_history=turn_history,
            updated_turn_summaries=turn_summaries,
        )

    def _run_retrieval_sync(
        self,
        *,
        question: str,
        thread_id: str,
        profile: RagProfile,
        stored_thread: dict[str, Any] | None,
    ) -> _RetrievalStageResult:
        """선택된 프로필에 따라 동기 검색·조립 파이프라인을 디스패치한다."""
        if profile == "bm25_top3":
            return self._run_bm25_top3_sync(
                question=question,
                stored_thread=stored_thread,
            )
        return self._run_workflow_profile_sync(
            question=question,
            thread_id=thread_id,
            profile=profile,
            stored_thread=stored_thread,
        )

    def _build_diagnostics(
        self,
        *,
        stage: _RetrievalStageResult,
        total_ms: float,
        ttft_ms: float | None,
        generation_ms: float | None,
        thinking_text: str | None,
        usage: dict[str, int],
        trace_id: str,
        langfuse_trace_url: str | None,
        llm_meta: dict[str, Any] | None = None,
        thinking_mode_requested: str | None = None,
    ) -> ChatDiagnostics:
        """디버그/인스펙터 패널에 전달할 ChatDiagnostics 페이로드를 생성한다."""
        meta = llm_meta or {}
        eff_max_tokens = meta.get("effective_max_tokens")
        return ChatDiagnostics(
            profile=stage.profile,
            routing_action=stage.routing_plan.get("action"),
            tracked_slots=_tracked_slots_snapshot(stage.updated_slot_state, stage.routing_plan),
            standalone_query=stage.standalone_query,
            candidates=stage.candidates,
            margin_gap=stage.margin_gap,
            adaptive_skip=stage.adaptive_skip,
            crag_action=stage.crag_action,
            hop_count=stage.hop_count,
            fallback_used=stage.fallback_used,
            fallback_reason=stage.fallback_reason,
            model_version=self.llm_client.model_version,
            thinking_mode_requested=(
                str(meta["thinking_mode_requested"])
                if meta.get("thinking_mode_requested")
                else thinking_mode_requested
            ),
            effective_thinking_mode=(
                str(meta["effective_thinking_mode"])
                if meta.get("effective_thinking_mode")
                else None
            ),
            thinking_fallback_reason=(
                str(meta["thinking_fallback_reason"])
                if meta.get("thinking_fallback_reason")
                else None
            ),
            max_tokens_clamped=bool(meta.get("max_tokens_clamped", False)),
            effective_max_tokens=(int(eff_max_tokens) if eff_max_tokens is not None else None),
            cold_start_retries=int(meta.get("cold_start_retries", 0)),
            latency_breakdown=LatencyBreakdown(
                total_ms=total_ms,
                retrieval_ms=stage.retrieval_ms,
                luna_ms=stage.luna_ms,
                ttft_ms=ttft_ms,
                generation_ms=generation_ms,
            ),
            thinking_text=thinking_text or None,
            usage=dict(usage),
            trace_id=trace_id,
            langfuse_trace_url=langfuse_trace_url,
        )

    def _persist_turn_and_log(
        self,
        *,
        thread_id: str,
        turn_id: str,
        owner_token_hash: str | None,
        stage: _RetrievalStageResult,
        question: str,
        answer: str,
        status: ChatStatus,
        trace_id: str,
        latency_ms: float,
        error_code: str | None = None,
        error_message: str | None = None,
        diagnostics: ChatDiagnostics | None = None,
    ) -> None:
        """정규화 thread_turns 턴을 마감 저장하고 로컬 runs.jsonl 폴백 로그를 남긴다."""
        self.storage.finalize_turn(
            thread_id,
            turn_id,
            owner_token_hash=owner_token_hash,
            answer=answer,
            status=status,
            trace_id=trace_id,
            profile=stage.profile,
            sources=[src.model_dump() for src in stage.sources],
            model_version=self.llm_client.model_version,
            latency_ms=latency_ms,
            error_code=error_code,
            error_message=error_message,
            cancelled=False,
            slot_state=stage.updated_slot_state,
            turn_history=stage.updated_turn_history,
            turn_summaries=stage.updated_turn_summaries,
            diagnostics=diagnostics.model_dump() if diagnostics is not None else None,
        )
        self.storage.append_run_log(
            {
                "trace_id": trace_id,
                "thread_id": thread_id,
                "turn_id": turn_id,
                "profile": stage.profile,
                "status": status,
                "question": question,
                "answer_chars": len(answer),
                "source_ids": [s.document_id for s in stage.sources],
                "model_version": self.llm_client.model_version,
                "latency_ms": latency_ms,
                "fallback_used": stage.fallback_used,
                "error_code": error_code,
            }
        )

    def finalize_run_terminal(self, info: RunTerminalInfo) -> None:
        """백그라운드 Run이 취소 또는 미처리 예외로 종료 시 미마감 DB 턴을 안전하게 마감한다."""
        if not info.turn_id:
            return
        if info.status not in {"cancelled", "failed"}:
            return
        if info.status == "failed" and not info.unhandled_error:
            return
        thread_data = self.storage.get_thread(
            info.thread_id,
            owner_token_hash=info.owner_token_hash,
        )
        if thread_data is None:
            return
        target_turn = next(
            (t for t in (thread_data.get("turns") or []) if t.get("turn_id") == info.turn_id),
            None,
        )
        if target_turn is None or not target_turn.get("running"):
            return
        if info.status == "cancelled":
            self.storage.finalize_turn(
                info.thread_id,
                info.turn_id,
                owner_token_hash=info.owner_token_hash,
                answer=info.answer,
                status="sufficient",
                trace_id=info.trace_id or "",
                sources=info.sources,
                model_version=self.llm_client.model_version,
                cancelled=True,
                slot_state=None,
                turn_history=None,
                turn_summaries=None,
                diagnostics=None,
            )
        else:
            self.storage.finalize_turn(
                info.thread_id,
                info.turn_id,
                owner_token_hash=info.owner_token_hash,
                answer=info.answer,
                status="model_call_failed",
                trace_id=info.trace_id or "",
                sources=info.sources,
                model_version=self.llm_client.model_version,
                error_code=info.error_code or "internal_error",
                error_message=info.error_message,
                cancelled=False,
                slot_state=None,
                turn_history=None,
                turn_summaries=None,
                diagnostics=None,
            )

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

        t_start = time.perf_counter()
        profile: RagProfile = request.profile or self.settings.default_profile
        requested_thinking_mode = request.thinking_mode or self.settings.tutor_llm_thinking_mode
        thread_id = request.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        resolved_owner_hash = owner_token_hash or ""

        trace = self.tracer.start_turn_trace(
            thread_id=thread_id,
            question=request.question,
            profile=profile,
            metadata={"model_version": self.llm_client.model_version},
        )
        trace_id = trace.trace_id
        trace_url = trace.langfuse_trace_url
        answer_parts: list[str] = []
        current_sources: list[dict[str, Any]] = []
        active_turn_id = turn_id
        turn_finalized = False

        try:
            if active_turn_id is None:
                started = await asyncio.to_thread(
                    self.storage.start_turn,
                    thread_id,
                    owner_token_hash=resolved_owner_hash,
                    question=request.question,
                    retry_turn_id=request.retry_turn_id,
                    run_id=run_id,
                    profile=profile,
                    trace_id=trace_id,
                    is_running=True,
                )
                active_turn_id = str(started["turn_id"])

            # 1) status 이벤트: 검색·라우팅 시작 알림
            yield SSEEvent(
                event="status",
                data={
                    "stage": "retrieving",
                    "message": "질문을 분석하고 관련 공시를 검색하고 있습니다.",
                    "thread_id": thread_id,
                    "trace_id": trace_id,
                    "profile": profile,
                },
            )

            stored_thread = await asyncio.to_thread(
                self.storage.get_thread,
                thread_id,
                owner_token_hash=owner_token_hash,
            )
            stage = await asyncio.to_thread(
                self._run_retrieval_sync,
                question=request.question,
                thread_id=thread_id,
                profile=profile,
                stored_thread=stored_thread,
            )
            current_sources = [src.model_dump() for src in stage.sources]

            # Langfuse 중첩 단계 기록 (route_and_rewrite -> luna_stage_a -> retrieve -> crag_prune_and_assemble -> luna_stage_b)
            trace.record_stage(
                "route_and_rewrite",
                input={"question": request.question, "profile": profile},
                output={
                    "action": stage.routing_plan.get("action"),
                    "company": stage.routing_plan.get("company"),
                    "doc_type": stage.routing_plan.get("doc_type"),
                    "standalone_query": stage.standalone_query,
                },
            )
            if stage.luna_stage_a is not None:
                stage_a_meta = stage.luna_stage_a.get("meta") or {}
                trace.record_stage(
                    "luna_stage_a",
                    input={"question": request.question},
                    output=stage.luna_stage_a.get("parsed"),
                    model=stage_a_meta.get("model", self.settings.luna_model),
                    usage_details={
                        "input": int(stage_a_meta.get("input_tokens", 0)),
                        "output": int(stage_a_meta.get("output_tokens", 0)),
                    },
                )
            trace.record_stage(
                "retrieve",
                input={"standalone_query": stage.standalone_query, "profile": profile},
                output={
                    "candidate_ids": [c.document_id for c in stage.candidates],
                    "margin_gap": stage.margin_gap,
                },
                metadata={"retrieval_ms": stage.retrieval_ms},
            )
            trace.record_stage(
                "crag_prune_and_assemble",
                input={"candidate_count": len(stage.candidates)},
                output={
                    "status": stage.status,
                    "selected_ids": [s.document_id for s in stage.sources],
                    "adaptive_skip": stage.adaptive_skip,
                    "crag_action": stage.crag_action,
                    "fallback_used": stage.fallback_used,
                    "fallback_reason": stage.fallback_reason,
                },
            )
            if stage.luna_stage_b is not None:
                stage_b_meta = stage.luna_stage_b.get("meta") or {}
                trace.record_stage(
                    "luna_stage_b",
                    input={"candidate_count": len(stage.candidates)},
                    output=stage.luna_stage_b.get("parsed"),
                    model=stage_b_meta.get("model", self.settings.luna_model),
                    usage_details={
                        "input": int(stage_b_meta.get("input_tokens", 0)),
                        "output": int(stage_b_meta.get("output_tokens", 0)),
                    },
                )

            # 2) sources 이벤트: 검색된 근거 출처 목록 전달
            yield SSEEvent(
                event="sources",
                data={"sources": [src.model_dump() for src in stage.sources]},
            )

            # 3) general / clarify / evidence_insufficient 단락 분기 (14B 호출 없음)
            if stage.status != "ready":
                final_status: ChatStatus = stage.status
                answer_text = stage.short_circuit_message or _EVIDENCE_INSUFFICIENT_MSG
                yield SSEEvent(event="delta", data={"delta": answer_text})

                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                persisted_diagnostics = self._build_diagnostics(
                    stage=stage,
                    total_ms=total_ms,
                    ttft_ms=None,
                    generation_ms=0.0,
                    thinking_text=None,
                    usage={},
                    trace_id=trace_id,
                    langfuse_trace_url=trace_url,
                    thinking_mode_requested=requested_thinking_mode,
                )
                diagnostics = persisted_diagnostics if request.include_diagnostics else None
                if diagnostics is not None:
                    yield SSEEvent(
                        event="diagnostics",
                        data=diagnostics.model_dump(),
                    )

                response = ChatResponse(
                    answer=answer_text,
                    sources=stage.sources,
                    model_version=self.llm_client.model_version,
                    latency_ms=total_ms,
                    trace_id=trace_id,
                    status=final_status,
                    thread_id=thread_id,
                    profile=profile,
                    langfuse_trace_url=trace_url,
                    diagnostics=diagnostics,
                )
                await asyncio.to_thread(
                    self._persist_turn_and_log,
                    thread_id=thread_id,
                    turn_id=active_turn_id,
                    owner_token_hash=owner_token_hash,
                    stage=stage,
                    question=request.question,
                    answer=answer_text,
                    status=final_status,
                    trace_id=trace_id,
                    latency_ms=total_ms,
                    diagnostics=persisted_diagnostics,
                )
                turn_finalized = True
                trace.finish(
                    output={"answer": answer_text},
                    status=final_status,
                    metadata={"latency_ms": total_ms, "profile": profile},
                )
                yield SSEEvent(event="done", data=response.model_dump())
                return

            # 4) 14B 실시간 토큰 스트리밍
            emit_thinking = request.include_thinking or request.include_diagnostics
            thinking_parts: list[str] = []
            usage: dict[str, int] = {}
            llm_meta: dict[str, Any] = {}
            t_gen_start = time.perf_counter()
            ttft_ms: float | None = None

            with trace.span(
                "answer_14b",
                as_type="generation",
                input={"messages": stage.messages},
                model=self.llm_client.model_version,
                metadata={
                    "provider": self.llm_client.provider_name,
                    "thinking_mode_requested": requested_thinking_mode,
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
                                status_msg = chunk.text or (
                                    "추론 서버를 깨우고 있습니다…"
                                    if stage_name == "warming_up"
                                    else (
                                        "공시 근거를 검산하고 있습니다…"
                                        if stage_name == "thinking"
                                        else "답변을 생성하고 있습니다."
                                    )
                                )
                                yield SSEEvent(
                                    event="status",
                                    data={
                                        "stage": stage_name,
                                        "message": status_msg,
                                        "thread_id": thread_id,
                                        "trace_id": trace_id,
                                        "profile": profile,
                                    },
                                )
                            elif chunk.kind == "thinking_delta" and chunk.text:
                                thinking_parts.append(chunk.text)
                                if emit_thinking:
                                    yield SSEEvent(
                                        event="thinking_delta",
                                        data={"delta": chunk.text},
                                    )
                            elif chunk.kind == "delta" and chunk.text:
                                if ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
                                answer_parts.append(chunk.text)
                                yield SSEEvent(event="delta", data={"delta": chunk.text})
                            elif chunk.kind == "usage" and chunk.usage:
                                usage = dict(chunk.usage)
                            elif chunk.kind == "meta" and chunk.metadata:
                                llm_meta.update(chunk.metadata)
                except (asyncio.CancelledError, GeneratorExit):
                    generation_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
                    gen_span.update(
                        output="".join(answer_parts),
                        status_message="cancelled",
                        metadata={
                            "cancelled": True,
                            "ttft_ms": ttft_ms,
                            "generation_ms": generation_ms,
                        },
                    )
                    raise
                except Exception as exc:
                    if isinstance(exc, ModelCallError):
                        err = exc
                    else:
                        logger.exception("오케스트레이터 답변 생성 중 예기치 않은 오류")
                        err = ModelCallError(
                            "일시적인 서버 오류로 답변을 생성하지 못했습니다. "
                            "잠시 후 '다시 답변'을 눌러 다시 시도해 주세요.",
                            code="internal_error",
                            internal_detail=str(exc),
                        )
                    generation_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
                    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                    internal_status_msg = err.internal_detail or err.message
                    gen_span.update(
                        level="ERROR",
                        status_message=internal_status_msg,
                        metadata={
                            "error_code": err.code,
                            "status_code": err.status_code,
                            "error_detail": err.internal_detail,
                            "effective_thinking_mode": llm_meta.get("effective_thinking_mode"),
                            "thinking_fallback_reason": llm_meta.get("thinking_fallback_reason"),
                            "max_tokens_clamped": bool(llm_meta.get("max_tokens_clamped", False)),
                            "effective_max_tokens": llm_meta.get("effective_max_tokens"),
                            "cold_start_retries": int(llm_meta.get("cold_start_retries", 0)),
                            "think_tokens": int(llm_meta.get("think_tokens", 0)),
                            "answer_tokens": int(llm_meta.get("answer_tokens", 0)),
                        },
                    )
                    persisted_diagnostics = self._build_diagnostics(
                        stage=stage,
                        total_ms=total_ms,
                        ttft_ms=ttft_ms,
                        generation_ms=generation_ms,
                        thinking_text="".join(thinking_parts) or None,
                        usage=usage,
                        trace_id=trace_id,
                        langfuse_trace_url=trace_url,
                        llm_meta=llm_meta,
                        thinking_mode_requested=requested_thinking_mode,
                    )
                    diagnostics = persisted_diagnostics if request.include_diagnostics else None
                    await asyncio.to_thread(
                        self._persist_turn_and_log,
                        thread_id=thread_id,
                        turn_id=active_turn_id,
                        owner_token_hash=owner_token_hash,
                        stage=stage,
                        question=request.question,
                        answer="".join(answer_parts),
                        status="model_call_failed",
                        trace_id=trace_id,
                        latency_ms=total_ms,
                        error_code=err.code,
                        error_message=err.message,
                        diagnostics=persisted_diagnostics,
                    )
                    turn_finalized = True
                    trace.finish(
                        output={"error": err.message, "error_code": err.code},
                        status="model_call_failed",
                        level="ERROR",
                        status_message=internal_status_msg,
                        metadata={
                            "error_code": err.code,
                            "status_code": err.status_code,
                            "error_detail": err.internal_detail,
                            "latency_ms": total_ms,
                        },
                    )
                    if diagnostics is not None:
                        yield SSEEvent(
                            event="diagnostics",
                            data=diagnostics.model_dump(),
                        )
                    error_response = ChatResponse(
                        answer="".join(answer_parts),
                        sources=stage.sources,
                        model_version=self.llm_client.model_version,
                        latency_ms=total_ms,
                        trace_id=trace_id,
                        status="model_call_failed",
                        thread_id=thread_id,
                        profile=profile,
                        langfuse_trace_url=trace_url,
                        thinking=(
                            "".join(thinking_parts) if (emit_thinking and thinking_parts) else None
                        ),
                        error_code=err.code,
                        error_message=err.message,
                        diagnostics=diagnostics,
                    )
                    yield SSEEvent(event="error", data=error_response.model_dump())
                    return

                generation_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
                full_answer = "".join(answer_parts)
                full_thinking = "".join(thinking_parts)
                gen_span.update(
                    output=full_answer,
                    usage_details=usage or None,
                    metadata={
                        "ttft_ms": ttft_ms,
                        "generation_ms": generation_ms,
                        "thinking_mode_requested": llm_meta.get("thinking_mode_requested")
                        or requested_thinking_mode,
                        "effective_thinking_mode": llm_meta.get("effective_thinking_mode"),
                        "thinking_fallback_reason": llm_meta.get("thinking_fallback_reason"),
                        "max_tokens_clamped": bool(llm_meta.get("max_tokens_clamped", False)),
                        "effective_max_tokens": llm_meta.get("effective_max_tokens"),
                        "cold_start_retries": int(llm_meta.get("cold_start_retries", 0)),
                        "think_tokens": int(llm_meta.get("think_tokens", 0)),
                        "answer_tokens": int(llm_meta.get("answer_tokens", 0)),
                    },
                )

            # 5) 14B 답변 완료 후 근거 부재 사후 보정 또는 결정론적 사후 근거 귀속 수행
            final_status: ChatStatus = "sufficient"
            if is_no_evidence_answer(full_answer):
                enriched_answer = enrich_short_no_evidence_answer(full_answer)
                if enriched_answer != full_answer:
                    if enriched_answer.startswith(full_answer):
                        suffix = enriched_answer[len(full_answer) :]
                    else:
                        suffix = f"\n\n{enriched_answer}"
                    answer_parts.append(suffix)
                    full_answer = "".join(answer_parts)
                    yield SSEEvent(event="delta", data={"delta": suffix})
                final_status = "evidence_insufficient"
                final_sources: list[SourceCitation] = []
            else:
                final_sources = attribute_sources_to_answer(
                    request.question,
                    full_answer,
                    stage.sources,
                    thinking=full_thinking or None,
                )

            stage.sources = final_sources
            current_sources = [src.model_dump() for src in final_sources]
            selected_doc_ids = {src.document_id for src in final_sources}
            stage.candidates = [
                cand.model_copy(update={"selected": cand.document_id in selected_doc_ids})
                for cand in stage.candidates
            ]

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            persisted_diagnostics = self._build_diagnostics(
                stage=stage,
                total_ms=total_ms,
                ttft_ms=ttft_ms,
                generation_ms=generation_ms,
                thinking_text=full_thinking or None,
                usage=usage,
                trace_id=trace_id,
                langfuse_trace_url=trace_url,
                llm_meta=llm_meta,
                thinking_mode_requested=requested_thinking_mode,
            )
            diagnostics = persisted_diagnostics if request.include_diagnostics else None
            if diagnostics is not None:
                yield SSEEvent(
                    event="diagnostics",
                    data=diagnostics.model_dump(),
                )

            response = ChatResponse(
                answer=full_answer,
                sources=final_sources,
                model_version=self.llm_client.model_version,
                latency_ms=total_ms,
                trace_id=trace_id,
                status=final_status,
                thread_id=thread_id,
                profile=profile,
                langfuse_trace_url=trace_url,
                thinking=full_thinking if (emit_thinking and full_thinking) else None,
                diagnostics=diagnostics,
            )
            await asyncio.to_thread(
                self._persist_turn_and_log,
                thread_id=thread_id,
                turn_id=active_turn_id,
                owner_token_hash=owner_token_hash,
                stage=stage,
                question=request.question,
                answer=full_answer,
                status=final_status,
                trace_id=trace_id,
                latency_ms=total_ms,
                diagnostics=persisted_diagnostics,
            )
            turn_finalized = True
            trace.finish(
                output={"answer": full_answer},
                status=final_status,
                metadata={
                    "latency_ms": total_ms,
                    "profile": profile,
                    "source_count": len(final_sources),
                },
            )
            yield SSEEvent(event="done", data=response.model_dump())
        except (asyncio.CancelledError, GeneratorExit):
            # 명시적 중단 시 부분 답변·출처를 cancelled=True로 보존하되 슬롯·히스토리·진단은 오염시키지 않는다.
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            partial_answer = "".join(answer_parts)
            if active_turn_id is not None and not turn_finalized:
                try:
                    self.storage.finalize_turn(
                        thread_id,
                        active_turn_id,
                        owner_token_hash=owner_token_hash,
                        answer=partial_answer,
                        status="sufficient",
                        trace_id=trace_id,
                        profile=profile,
                        sources=current_sources,
                        model_version=self.llm_client.model_version,
                        latency_ms=total_ms,
                        cancelled=True,
                        slot_state=None,
                        turn_history=None,
                        turn_summaries=None,
                        diagnostics=None,
                    )
                    turn_finalized = True
                except Exception as finalize_exc:
                    logger.debug("취소 턴 DB 마감 중 예외 무시: %s", finalize_exc)
            trace.finish(
                output={"answer": partial_answer, "cancelled": True},
                status="cancelled",
                status_message="cancelled",
                metadata={
                    "latency_ms": total_ms,
                    "profile": profile,
                    "cancelled": True,
                },
            )
            raise
        except Exception:
            if active_turn_id is not None and not turn_finalized:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                try:
                    self.storage.finalize_turn(
                        thread_id,
                        active_turn_id,
                        owner_token_hash=owner_token_hash,
                        answer="".join(answer_parts),
                        status="model_call_failed",
                        trace_id=trace_id,
                        profile=profile,
                        sources=current_sources,
                        model_version=self.llm_client.model_version,
                        latency_ms=total_ms,
                        error_code="internal_error",
                        error_message=(
                            "일시적인 서버 오류로 답변을 생성하지 못했습니다. "
                            "잠시 후 '다시 답변'을 눌러 다시 시도해 주세요."
                        ),
                        cancelled=False,
                        slot_state=None,
                        turn_history=None,
                        turn_summaries=None,
                        diagnostics=None,
                    )
                    turn_finalized = True
                except Exception as finalize_exc:
                    logger.debug("예외 턴 DB 마감 중 예외 무시: %s", finalize_exc)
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
            request,
            owner_token_hash=owner_token_hash,
            turn_id=turn_id,
            run_id=run_id,
        ):
            if ev.event in {"done", "error"}:
                final_payload = ev.data
        if final_payload is None:
            raise RuntimeError("스트림이 done 또는 error 이벤트 없이 종료되었습니다.")
        return ChatResponse.model_validate(final_payload)

    def _build_index_meta(self, snapshot: OverlaySearchSnapshot) -> DocumentIndexMeta:
        """현재 OverlaySearchSnapshot 기준 코퍼스 통계 및 corpus_rev 메타데이터를 구성한다."""
        latest_updated = max(
            (m.updated_at for m in snapshot.all_docs_by_id.values() if m.updated_at),
            default=None,
        )
        return DocumentIndexMeta(
            corpus_rev=snapshot.corpus_rev,
            total_docs=len(snapshot.all_docs_by_id),
            published_docs=len(snapshot.active_doc_ids),
            withdrawn_docs=snapshot.withdrawn_count,
            base_docs=snapshot.base_doc_count,
            custom_docs=snapshot.custom_doc_count,
            modified_base_docs=snapshot.modified_base_count,
            max_custom_docs=self.settings.documents.max_custom_docs,
            last_updated_at=latest_updated,
        )

    @staticmethod
    def _meta_to_document_response(meta: ResolvedDocumentMeta) -> DocumentResponse:
        """ResolvedDocumentMeta를 확장된 단건 공시 원문 DocumentResponse로 변환한다."""
        outline = [
            DocumentOutlineItem(
                section_id=sec.section_id,
                title=sec.title,
                level=sec.level,
                start_line=sec.start_line + 1,
                end_line=sec.end_line,
            )
            for sec in meta.filing.sections
        ]
        return DocumentResponse(
            document_id=meta.document_id,
            company=meta.company,
            doc_type=meta.doc_type,
            title=meta.title,
            text=meta.text,
            line_count=meta.line_count,
            outline=outline,
            source_references=[dict(ref) for ref in meta.source_references],
            status=meta.status,
            version=meta.version,
            updated_at=meta.updated_at,
            is_custom=meta.is_custom,
            is_modified=meta.is_modified,
            summary=meta.summary,
        )

    @staticmethod
    def _meta_to_catalog_item(meta: ResolvedDocumentMeta) -> DocumentCatalogItem:
        """ResolvedDocumentMeta를 목록 조회용 경량 DocumentCatalogItem으로 변환한다."""
        sections = [sec.title.strip() for sec in meta.filing.sections if sec.title.strip()]
        return DocumentCatalogItem(
            document_id=meta.document_id,
            company=meta.company,
            doc_type=meta.doc_type,
            title=meta.title,
            status=meta.status,
            version=meta.version,
            updated_at=meta.updated_at,
            is_custom=meta.is_custom,
            is_modified=meta.is_modified,
            summary=meta.summary,
            line_count=meta.line_count,
            section_count=len(meta.filing.sections),
            sections=sections[:12],
        )

    def list_documents(
        self,
        *,
        company: str | None = None,
        doc_type: str | None = None,
        q: str | None = None,
        status: DocumentStatus | Literal["all"] | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> DocumentCatalogResponse:
        """발행사·공시유형·키워드·상태 필터와 페이지네이션으로 공시 문서 목록을 조회한다."""
        engine = self._require_overlay_engine()
        snapshot = engine.snapshot
        effective_status: Literal["published", "withdrawn", "all"] = status or "published"

        # 필터 드롭다운 선택지는 상태 범위 내 전체 공시 기준으로 집계한다.
        status_pool: list[ResolvedDocumentMeta] = []
        companies_set: set[str] = set()
        doc_types_set: set[str] = set()
        for meta in snapshot.all_docs_by_id.values():
            if effective_status != "all" and meta.status != effective_status:
                continue
            status_pool.append(meta)
            if meta.company:
                companies_set.add(meta.company)
            if meta.doc_type:
                doc_types_set.add(meta.doc_type)
            for ref in meta.source_references:
                ref_comp = str(ref.get("company", "")).strip()
                ref_dt = str(ref.get("doc_type", "")).strip()
                if ref_comp:
                    companies_set.add(ref_comp)
                if ref_dt:
                    doc_types_set.add(ref_dt)

        clean_company = (company or "").strip().lower()
        clean_doc_type = (doc_type or "").strip().lower()
        query_terms = [tok.lower() for tok in (q or "").split() if tok.strip()]

        filtered: list[ResolvedDocumentMeta] = []
        for meta in status_pool:
            if clean_company:
                comp_candidates = {meta.company.lower()}
                for ref in meta.source_references:
                    rc = str(ref.get("company", "")).strip().lower()
                    if rc:
                        comp_candidates.add(rc)
                if clean_company not in comp_candidates:
                    continue

            if clean_doc_type:
                dt_candidates = {meta.doc_type.lower()}
                for ref in meta.source_references:
                    rd = str(ref.get("doc_type", "")).strip().lower()
                    if rd:
                        dt_candidates.add(rd)
                if clean_doc_type not in dt_candidates:
                    continue

            if query_terms:
                haystack = "\n".join(
                    (
                        meta.document_id,
                        meta.company,
                        meta.doc_type,
                        meta.title,
                        meta.summary,
                        meta.text,
                    )
                ).lower()
                if not all(term in haystack for term in query_terms):
                    continue

            filtered.append(meta)

        # 신규·수정 Overlay 문서를 최신순으로 상단에 배치하고, 미수정 Base 공시는 발행사·유형·제목순으로 정렬한다.
        overlay_docs = [m for m in filtered if m.is_custom or m.is_modified]
        base_docs = [m for m in filtered if not (m.is_custom or m.is_modified)]
        overlay_docs.sort(
            key=lambda m: (m.updated_at or "", m.document_id),
            reverse=True,
        )
        base_docs.sort(key=lambda m: (m.company, m.doc_type, m.title, m.document_id))
        ordered = overlay_docs + base_docs

        safe_offset = max(0, int(offset))
        safe_limit = max(1, min(100, int(limit)))
        page = ordered[safe_offset : safe_offset + safe_limit]

        return DocumentCatalogResponse(
            items=[self._meta_to_catalog_item(m) for m in page],
            total=len(ordered),
            offset=safe_offset,
            limit=safe_limit,
            companies=sorted(companies_set),
            doc_types=sorted(doc_types_set),
            index_meta=self._build_index_meta(snapshot),
            write_enabled=self.settings.documents.write_enabled,
            auth_required=self.settings.pin_required,
        )

    def get_document(self, document_id: str) -> DocumentResponse | None:
        """Overlay 본문·메타를 반영한 단건 공시 원문을 조회한다(withdrawn 상태도 열람 가능)."""
        if self.overlay_engine is not None:
            meta = self.overlay_engine.snapshot.all_docs_by_id.get(document_id)
            if meta is None:
                return None
            return self._meta_to_document_response(meta)
        if self.catalog is None:
            return None
        filing = self.catalog.filings_by_id.get(document_id)
        if filing is None:
            return None
        doc_raw = next(
            (d for d in self.catalog.docs if d["document_id"] == document_id),
            None,
        )
        outline = [
            DocumentOutlineItem(
                section_id=sec.section_id,
                title=sec.title,
                level=sec.level,
                start_line=sec.start_line + 1,
                end_line=sec.end_line,
            )
            for sec in filing.sections
        ]
        return DocumentResponse(
            document_id=filing.document_id,
            company=filing.company_label,
            doc_type=filing.doc_types_label,
            title=filing.title,
            text=filing.raw_text,
            line_count=len(filing.raw_lines),
            outline=outline,
            source_references=list((doc_raw or {}).get("source_references") or []),
        )

    def list_companies(self) -> CompaniesResponse:
        """현재 활성(published) 공시 문서 기준으로 발행사별 공시 건수 및 공시유형 요약을 집계한다."""
        active_catalog = (
            self.overlay_engine.snapshot.catalog
            if self.overlay_engine is not None
            else self.catalog
        )
        if active_catalog is None:
            return CompaniesResponse(total_companies=0, total_documents=0, companies=[])
        doc_sets: dict[str, set[str]] = defaultdict(set)
        type_sets: dict[str, set[str]] = defaultdict(set)
        for doc in active_catalog.docs:
            did = doc["document_id"]
            for ref in doc.get("source_references") or []:
                comp = str(ref.get("company", "")).strip()
                dt = str(ref.get("doc_type", "")).strip()
                if comp:
                    doc_sets[comp].add(did)
                    if dt:
                        type_sets[comp].add(dt)
        summaries = [
            CompanySummary(
                company=comp,
                doc_count=len(doc_sets[comp]),
                doc_types=sorted(type_sets[comp]),
            )
            for comp in sorted(doc_sets)
        ]
        return CompaniesResponse(
            total_companies=len(summaries),
            total_documents=len(active_catalog.docs),
            companies=summaries,
        )

    def _create_document_sync(self, payload: DocumentCreateRequest) -> DocumentMutationResponse:
        """신규 공시 문서 단건 증분 색인·저장을 동기 실행한다."""
        engine = self._require_overlay_engine()
        meta, new_snapshot = engine.create_document(
            company=payload.company,
            doc_type=payload.doc_type,
            title=payload.title,
            text=payload.text,
            status=payload.status,
            document_id=payload.document_id,
        )
        self._sync_snapshot_views(new_snapshot)
        return DocumentMutationResponse(
            action="created",
            document_id=meta.document_id,
            document=self._meta_to_document_response(meta),
            index_meta=self._build_index_meta(new_snapshot),
            message="신규 공시 문서를 등록하고 검색 인덱스에 반영했습니다.",
        )

    async def create_document(self, payload: DocumentCreateRequest) -> DocumentMutationResponse:
        """신규 공시 문서 단건 증분 임베딩·저장을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._create_document_sync, payload)

    def _update_document_sync(
        self,
        document_id: str,
        payload: DocumentUpdateRequest,
    ) -> DocumentMutationResponse:
        """기존 Base(ID 유지) 또는 신규 공시 문서 수정 및 단건 재임베딩을 동기 실행한다."""
        engine = self._require_overlay_engine()
        meta, new_snapshot = engine.update_document(
            document_id,
            company=payload.company,
            doc_type=payload.doc_type,
            title=payload.title,
            text=payload.text,
            status=payload.status,
        )
        self._sync_snapshot_views(new_snapshot)
        return DocumentMutationResponse(
            action="updated",
            document_id=meta.document_id,
            document=self._meta_to_document_response(meta),
            index_meta=self._build_index_meta(new_snapshot),
            message="공시 문서를 수정하고 검색 인덱스에 즉시 반영했습니다.",
        )

    async def update_document(
        self,
        document_id: str,
        payload: DocumentUpdateRequest,
    ) -> DocumentMutationResponse:
        """공시 문서 수정·단건 재임베딩을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._update_document_sync, document_id, payload)

    def _set_document_status_sync(
        self,
        document_id: str,
        status: DocumentStatus,
    ) -> DocumentMutationResponse:
        """문서 게시/사용 중단 상태 전환을 동기 실행한다."""
        engine = self._require_overlay_engine()
        meta, new_snapshot = engine.set_document_status(document_id, status)
        self._sync_snapshot_views(new_snapshot)
        message = (
            "공시 문서를 다시 게시 상태로 전환했습니다."
            if status == "published"
            else "공시 문서를 사용 중단 처리해 검색 대상에서 제외했습니다."
        )
        return DocumentMutationResponse(
            action="status_changed",
            document_id=meta.document_id,
            document=self._meta_to_document_response(meta),
            index_meta=self._build_index_meta(new_snapshot),
            message=message,
        )

    async def set_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
    ) -> DocumentMutationResponse:
        """문서 게시/사용 중단 상태 전환을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._set_document_status_sync, document_id, status)

    def _delete_or_restore_document_sync(self, document_id: str) -> DocumentMutationResponse:
        """신규 문서는 영구 삭제하고, 수정·중단된 기본 공시는 원본으로 복원한다."""
        engine = self._require_overlay_engine()
        action, new_snapshot = engine.delete_or_restore_document(document_id)
        self._sync_snapshot_views(new_snapshot)
        restored_doc: DocumentResponse | None = None
        if action == "restored":
            restored_meta = new_snapshot.all_docs_by_id.get(document_id)
            if restored_meta is not None:
                restored_doc = self._meta_to_document_response(restored_meta)
        message = (
            "신규 공시 문서를 삭제했습니다."
            if action == "deleted"
            else "기본 공시 원본 상태로 복원했습니다."
        )
        return DocumentMutationResponse(
            action=action,
            document_id=document_id,
            document=restored_doc,
            index_meta=self._build_index_meta(new_snapshot),
            message=message,
        )

    async def delete_or_restore_document(self, document_id: str) -> DocumentMutationResponse:
        """단건 문서 삭제 또는 기본 공시 원본 복원을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._delete_or_restore_document_sync, document_id)

    def _reset_documents_sync(self) -> DocumentMutationResponse:
        """모든 Overlay 변경 내역을 초기화하고 Base 코퍼스 상태로 원복한다."""
        engine = self._require_overlay_engine()
        new_snapshot = engine.reset_all()
        self._sync_snapshot_views(new_snapshot)
        return DocumentMutationResponse(
            action="reset",
            document_id=None,
            document=None,
            index_meta=self._build_index_meta(new_snapshot),
            message="모든 변경 내역을 초기화하고 기본 공시로 복원했습니다.",
        )

    async def reset_documents(self) -> DocumentMutationResponse:
        """전체 Overlay 초기화·기본 공시 복원을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._reset_documents_sync)

    async def parse_uploaded_document(
        self,
        filename: str,
        raw_bytes: bytes,
    ) -> DocumentParseResponse:
        """업로드된 .md/.txt/.pdf 파일 파싱을 스레드 풀에서 비동기 실행한다."""
        parsed = await asyncio.to_thread(
            parse_uploaded_document_bytes,
            filename,
            raw_bytes,
            self.settings.documents.max_upload_bytes,
            self.settings.documents.max_pdf_pages,
        )
        return DocumentParseResponse(
            filename=parsed.filename,
            format=parsed.format,
            suggested_title=parsed.suggested_title,
            text=parsed.text,
            char_count=parsed.char_count,
            line_count=parsed.line_count,
            page_count=parsed.page_count,
            byte_size=len(raw_bytes),
        )

    def list_threads(self, owner_token_hash: str) -> ThreadListResponse:
        """세션 해시가 소유한 스레드 경량 요약 목록을 SQLite에서 조회한다."""
        items = self.storage.list_threads(owner_token_hash)
        return ThreadListResponse(
            threads=[ThreadSummaryRecord.model_validate(item) for item in items]
        )

    def get_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
        active_run_ids: Iterable[str] | None = None,
    ) -> ThreadResponse | None:
        """세션 소유권을 검증하고 필요 시 고아 running 턴을 정리한 뒤 스레드 상태를 조회한다."""
        if owner_token_hash is not None and not self.storage.is_thread_owned_by(
            thread_id,
            owner_token_hash,
        ):
            return None
        if active_run_ids is not None:
            self.storage.reconcile_orphaned_running_turns(thread_id, active_run_ids)
        data = self.storage.get_thread(thread_id, owner_token_hash=owner_token_hash)
        if data is None:
            return None
        return ThreadResponse.model_validate(data)

    def get_thread_diagnostics(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> ThreadDiagnosticsResponse | None:
        """SQLite에서 지정 스레드의 trace_id별 진단 정보를 소유권 확인 후 안전하게 반환한다."""
        data = self.storage.get_thread_diagnostics(thread_id, owner_token_hash=owner_token_hash)
        if data is None:
            return None
        validated: dict[str, ChatDiagnostics] = {}
        raw_map = data.get("diagnostics_by_trace") or {}
        if isinstance(raw_map, dict):
            for trace_key, raw_diag in raw_map.items():
                try:
                    validated[str(trace_key)] = ChatDiagnostics.model_validate(raw_diag)
                except Exception as exc:
                    logger.warning(
                        "저장된 턴 진단 검증 실패로 항목을 건너뜁니다 (thread_id=%s, trace_id=%s): %s",
                        thread_id,
                        trace_key,
                        exc,
                    )
        return ThreadDiagnosticsResponse(
            thread_id=str(data["thread_id"]),
            diagnostics_by_trace=validated,
            updated_at=str(data["updated_at"]),
            expires_at=str(data["expires_at"]),
        )

    def delete_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> bool:
        """SQLite에서 소유권이 일치하는 지정 스레드를 삭제한다."""
        return self.storage.delete_thread(thread_id, owner_token_hash=owner_token_hash)

    def record_feedback(
        self,
        request: FeedbackRequest,
        *,
        owner_token_hash: str | None = None,
    ) -> FeedbackResponse:
        """사용자 피드백을 Langfuse 점수로 내보내고 SQLite 피드백 테이블 및 소유 턴에 반영한다."""
        exported = self.tracer.record_feedback(
            trace_id=request.trace_id,
            rating=request.rating,
            comment=request.comment,
            thread_id=request.thread_id,
        )
        feedback_id = self.storage.save_feedback(
            trace_id=request.trace_id,
            thread_id=request.thread_id,
            rating=request.rating,
            comment=request.comment,
            langfuse_exported=exported,
        )
        if owner_token_hash is not None:
            self.storage.update_turn_feedback(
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
