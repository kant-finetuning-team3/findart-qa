"""3프로필(adaptive_crag, hybrid_no_luna, bm25_top3) RAG 검색·CRAG·조립 디스패처 및 코퍼스 로더 모듈."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.evaluation.io import require, rows, text_hash, unique
from src.rag import BM25RetrieverAssembler
from src.rag.crag.assembler import assemble_multidoc_payload
from src.rag.crag.hybrid_retriever import DocCandidate, HybridContextualRetriever
from src.rag.crag.precision_graph import PrecisionSpanWorkflow
from src.rag.crag.query_gatekeeper import GatekeeperDecision, QueryGatekeeperClient
from src.rag.crag.routing_v2 import classify_general_utterance, route_query
from src.rag.crag.structure_db import StructureCatalog
from src.rag.parsing import build_p0_multidoc_user_content
from src.service.chat.citation import build_sources_from_contexts, strip_context_header
from src.service.chat.memory import (
    format_clarify_message,
    format_standalone_query,
    record_bm25_turn_memory,
    sanitize_slot_state_for_snapshot,
    tracked_slots_snapshot,
    update_multiturn_memory,
)
from src.service.chat.schemas import (
    CandidateTelemetry,
    ChatDiagnostics,
    ClarificationOption,
    LatencyBreakdown,
    QueryNotice,
    RagProfile,
    SourceCitation,
)
from src.service.config import ServiceSettings
from src.service.documents.retrievers import (
    OverlayBM25Assembler,
    OverlayCatalogView,
    OverlayHybridRetriever,
    OverlaySearchSnapshot,
)
from src.service.infra.tracing import TurnTraceHandle

logger = logging.getLogger(__name__)

EVIDENCE_INSUFFICIENT_MSG = (
    "제공된 공시 문서에서 질문에 답할 수 있는 근거를 찾지 못했습니다. "
    "발행사명, 공시 유형 또는 조회할 항목·기간을 구체적으로 입력해 주세요."
)
DEFAULT_GENERAL_MSG = (
    "안녕하세요! 한국 기업공시(DART) 분석 도우미 FinDart입니다. "
    "기업명과 확인하고 싶은 공시 항목을 알려주시면 공시 원문을 찾아 근거와 함께 답변해 드립니다."
)
REDISPLAY_GUIDE = (
    "다음은 직전 대화에서 조회한 공시 근거입니다. "
    "사용자의 재정리 요청에 맞춰 제공된 근거만 사용해 답변하세요."
)


@dataclass(kw_only=True)
class RetrievalStageResult:
    """스레드 풀에서 완료된 라우팅·검색·CRAG·조립 단계의 내부 결과 컨테이너."""

    profile: RagProfile
    status: Literal["ready", "general", "clarify", "evidence_insufficient"]
    routing_plan: dict[str, Any]
    standalone_query: str
    retrieval_ms: float
    updated_slot_state: dict[str, Any]
    updated_turn_history: list[dict[str, Any]]
    updated_turn_summaries: list[dict[str, Any]]
    messages: list[dict[str, str]] = field(default_factory=list)
    sources: list[SourceCitation] = field(default_factory=list)
    candidates: list[CandidateTelemetry] = field(default_factory=list)
    short_circuit_message: str | None = None
    margin_gap: float | None = None
    adaptive_skip: bool | None = None
    crag_action: str | None = None
    hop_count: int = 0
    fallback_used: bool = False
    fallback_reason: str | None = None
    routing_ms: float | None = None
    luna_ms: float | None = None
    luna_stage_a: dict[str, Any] | None = None
    luna_stage_b: dict[str, Any] | None = None
    generation_mode: str | None = None
    query_notice: QueryNotice | None = None
    clarification_options: list[ClarificationOption] = field(default_factory=list)


def build_default_rag_cfg(settings: ServiceSettings) -> dict[str, Any]:
    """ServiceSettings 기반 기본 Adaptive-CRAG 설정 사전을 구성한다."""
    is_kure = "kure-v3" in settings.dense_model.lower()
    dense_dim = 2048 if is_kure else (1536 if settings.dense_backend == "openai" else 1024)
    max_ctx = settings.tutor_llm_max_context_chars
    cfg: dict[str, Any] = {
        "dense": {
            "backend": settings.dense_backend,
            "model": settings.dense_model,
            "dtype": settings.dense_dtype,
            "revision": "73d5e710bc0b1f324a60746922cbad6d38f480d4" if is_kure else None,
            "dimensions": dense_dim,
            "max_tokens": 512,
            "batch_size": 16,
            "passage_prefix": "passage: " if is_kure else "",
            "query_prefix": "query: " if is_kure else "",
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
            "top1_max_chars": min(5200, max_ctx),
            "top3_max_chars": min(10800, max_ctx),
            "top3_shares": [0.48, 0.30, 0.22],
            "max_doc_chars": min(5200, max_ctx),
            "preview_chars": 1800,
            "context_documents": 3,
        },
        "resolution": {"min_similarity": 0.65, "min_margin": 0.15, "adjacent_key_cost": 0.45},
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
            cfg[key] = (
                {**cfg[key], **value}
                if isinstance(value, dict) and isinstance(cfg.get(key), dict)
                else value
            )
    # 외부 RAG 설정 파일이 로드되더라도 8192 선제 문맥 상한을 초과하지 않도록 강제 클램핑한다.
    asm = cfg.setdefault("assembly", {})
    asm["top3_max_chars"] = min(int(asm.get("top3_max_chars", max_ctx)), max_ctx)
    asm["top1_max_chars"] = min(int(asm.get("top1_max_chars", 5200)), max_ctx)
    asm["max_doc_chars"] = min(int(asm.get("max_doc_chars", 5200)), max_ctx)
    return cfg


def load_prepared_documents(data_dir: Path) -> list[dict[str, Any]]:
    """data/prepared/rag_documents.jsonl을 로드하고 SHA-256 무결성을 검증한다."""
    rag_path = data_dir / "prepared" / "rag_documents.jsonl"
    require(rag_path.is_file(), f"공시 코퍼스 파일을 찾을 수 없습니다: {rag_path}")
    doc_map = unique(rows(rag_path), "document_id")
    for doc_id, doc in doc_map.items():
        require(text_hash(doc["text"]) == doc_id, f"공시 문서 해시 무결성 불일치: {doc_id}")
    return list(doc_map.values())


def _make_candidate_telemetry(
    rank: int,
    document_id: str,
    catalog: StructureCatalog | OverlayCatalogView,
    *,
    rrf_score: float,
    bm25_rank: int | None,
    dense_rank: int | None,
    selected: bool,
) -> CandidateTelemetry:
    """단일 검색 후보 메타데이터를 CandidateTelemetry로 변환한다."""
    filing = catalog.filings_by_id.get(document_id)
    return CandidateTelemetry(
        rank=rank,
        document_id=document_id,
        company=filing.company_label if filing else "",
        doc_type=filing.doc_types_label if filing else "",
        title=filing.title if filing else document_id,
        rrf_score=rrf_score,
        bm25_rank=bm25_rank,
        dense_rank=dense_rank,
        selected=selected,
    )


def build_candidates_telemetry(
    candidates: list[DocCandidate],
    selected_ids: set[str],
    catalog: StructureCatalog | OverlayCatalogView,
) -> list[CandidateTelemetry]:
    """하이브리드 검색 후보 목록을 디버그 패널용 CandidateTelemetry로 변환한다."""
    return [
        _make_candidate_telemetry(
            rank,
            cand.document_id,
            catalog,
            rrf_score=cand.rrf_score,
            bm25_rank=cand.bm25_rank,
            dense_rank=cand.dense_rank,
            selected=cand.document_id in selected_ids,
        )
        for rank, cand in enumerate(candidates, 1)
    ]


_SHORT_CIRCUIT_ACTIONS = frozenset(
    {"general", "confirm", "redisplay", "zero_catalog", "clarify", "clarify_metric"}
)
MAX_CLARIFICATION_OPTIONS = 12


def _extract_company_candidates(raw_candidates: Any) -> list[str]:
    """후보 목록(문자열 또는 dict 리스트)에서 중복 없는 발행사명 문자열을 추출한다."""
    if not isinstance(raw_candidates, (list, tuple)):
        return []
    names: list[str] = []
    for item in raw_candidates:
        if isinstance(item, str) and item.strip():
            names.append(item.strip())
        elif isinstance(item, dict) and item.get("company"):
            names.append(str(item["company"]).strip())
    return list(dict.fromkeys(n for n in names if n))


def _build_clarification_options(
    companies: Sequence[str] | None,
    catalog: StructureCatalog | OverlayCatalogView,
    *,
    fallback_to_catalog: bool = True,
) -> list[ClarificationOption]:
    """카탈로그 화이트리스트 기준으로 최대 12개의 원클릭 되묻기 후보 칩 목록을 생성한다."""
    catalog_companies = [c for c in catalog.companies if isinstance(c, str) and c.strip()]
    allowed = set(catalog_companies)
    raw = [c.strip() for c in (companies or ()) if isinstance(c, str) and c.strip() in allowed]
    ordered = list(dict.fromkeys(raw))
    if not ordered and fallback_to_catalog:
        ordered = list(dict.fromkeys(catalog_companies))
    return [
        ClarificationOption(label=comp, value=comp) for comp in ordered[:MAX_CLARIFICATION_OPTIONS]
    ]


def _build_resumed_query_notice(company: str, pending_question: str | None) -> QueryNotice:
    """보류 질문 자동 재개 시 본문과 분리해 노출할 QueryNotice(info)를 생성한다."""
    pq = (pending_question or "").strip()
    if pq:
        text = f"이전 질문('{pq}')을 '{company}' 기준으로 이어서 조회했습니다."
    else:
        text = f"'{company}' 기준으로 이어서 조회했습니다."
    return QueryNotice(
        kind="info",
        text=text,
        original_text=pq or None,
        resolved_label=company,
    )


def _format_unsupported_company_message(
    decision: GatekeeperDecision,
    available_companies: list[str],
) -> str:
    """미보유 기업 안내 문구에 현재 조회 가능한 지원 기업 요약을 결정론적으로 포함한다."""
    base = (decision.user_message or "").strip()
    name = (decision.unsupported_company_name or "").strip()
    if not base:
        base = (
            f"현재 FinDart에는 '{name}'의 공시 문서가 등록되어 있지 않습니다."
            if name
            else "요청하신 기업의 공시 문서가 현재 등록되어 있지 않습니다."
        )
    if not available_companies:
        return base
    preview = available_companies[:10]
    summary = ", ".join(preview)
    if len(available_companies) > 10:
        summary = f"{summary} 외 {len(available_companies) - 10}개사"
    if any(comp in base for comp in preview[:3]):
        return base
    return f"{base}\n\n현재 조회 가능한 기업({len(available_companies)}개사): {summary}"


def _apply_gatekeeper_decision(
    *,
    question: str,
    decision: GatekeeperDecision,
    l1_plan: dict[str, Any],
    catalog: StructureCatalog | OverlayCatalogView,
    pending_question: str | None = None,
    active_company: str | None = None,
) -> tuple[
    dict[str, Any],
    str,
    QueryNotice | None,
    list[ClarificationOption],
    dict[str, Any] | None,
]:
    """전단 Gatekeeper 7종 판정을 서비스 라우팅 계획·정규화 질의·안내·단락 페이로드로 변환한다."""
    available_companies = [c for c in catalog.companies if isinstance(c, str) and c.strip()]
    doc_type = l1_plan.get("doc_type")
    needs_history_check = bool(l1_plan.get("needs_history_check"))
    preserved_pq = (pending_question or "").strip() or None

    if decision.decision == "resume_pending" and decision.company:
        company = decision.company
        effective_pq = (decision.pending_question or "").strip() or preserved_pq
        effective_q = (decision.normalized_query or "").strip() or (
            f"{company} {effective_pq}" if effective_pq else f"{company} {question}"
        )
        plan = {
            "action": "search",
            "company": company,
            "raw": (decision.matched_span or "").strip() or None,
            "origin": "gatekeeper_resume",
            "doc_type": doc_type,
            "user_confirmed": True,
            "resumed_from_pending": True,
            "pending_question": effective_pq,
            "normalized_query": effective_q,
            "needs_history_check": needs_history_check,
            "reason": decision.reason,
        }
        notice = _build_resumed_query_notice(company, effective_pq)
        return plan, effective_q, notice, [], None

    if decision.decision == "resolve" and decision.company:
        company = decision.company
        effective_q = (decision.normalized_query or "").strip() or question
        original = (decision.matched_span or "").strip() or None
        notice_text = (
            f"'{original}'을(를) '{company}'(으)로 보정해 조회했습니다."
            if original and original != company
            else f"'{company}' 기준으로 보정해 조회했습니다."
        )
        plan = {
            "action": "search",
            "company": company,
            "raw": original,
            "origin": "gatekeeper_resolve",
            "doc_type": doc_type,
            "user_confirmed": True,
            "normalized_query": effective_q,
            "needs_history_check": needs_history_check,
            "reason": decision.reason,
        }
        notice = QueryNotice(
            kind="corrected",
            text=notice_text,
            original_text=original,
            resolved_label=company,
        )
        return plan, effective_q, notice, [], None

    if decision.decision == "inherit_active" and decision.company:
        company = decision.company
        simple_prefixed = f"{company} {question}".strip()
        effective_q = (decision.normalized_query or "").strip() or simple_prefixed
        # 타사 전환이거나 전환된 발행사에 해당 공시 유형이 없으면 직전 회사의 doc_type 필터를 해제한다.
        effective_doc_type = doc_type
        if effective_doc_type and (
            (active_company and company != active_company)
            or catalog.count_scope(company, effective_doc_type) == 0
        ):
            effective_doc_type = None
        plan = {
            "action": "search",
            "company": company,
            "raw": None,
            "origin": "gatekeeper_inherit",
            "doc_type": effective_doc_type,
            "user_confirmed": True,
            "followup": True,
            "normalized_query": effective_q,
            "needs_history_check": needs_history_check,
            "reason": decision.reason,
        }
        # 단순 회사명 접두 결합을 넘어 직전 주제·시점이 복원되거나 타사 전환으로 재작성된 경우 조회 기준을 투명하게 안내한다.
        is_context_rewritten = " ".join(effective_q.split()) not in {
            " ".join(simple_prefixed.split()),
            " ".join(question.split()),
        }
        if is_context_rewritten:
            notice = QueryNotice(
                kind="inherited",
                text=f"이전 대화 맥락을 반영해 '{effective_q}' 기준으로 조회했습니다.",
                original_text=question,
                resolved_label=company,
            )
        else:
            notice = QueryNotice(
                kind="inherited",
                text=f"직전 대화의 '{company}' 기준으로 이어서 조회했습니다.",
                original_text=None,
                resolved_label=company,
            )
        return plan, effective_q, notice, [], None

    if decision.decision == "search_all":
        plan = {
            "action": "search",
            "company": None,
            "raw": None,
            "origin": "gatekeeper_search_all",
            "doc_type": doc_type,
            "user_confirmed": False,
            "needs_history_check": needs_history_check,
            "reason": decision.reason,
        }
        return plan, question, None, [], None

    if decision.decision == "clarify":
        options = _build_clarification_options(
            decision.candidates,
            catalog,
            fallback_to_catalog=True,
        )
        pending_cands = [opt.value for opt in options]
        msg = (decision.user_message or "").strip() or decision.reason
        plan = {
            "action": "clarify",
            "company": None,
            "raw": decision.matched_span,
            "origin": "gatekeeper_clarify",
            "doc_type": None,
            "user_confirmed": False,
            "candidates": pending_cands,
            "pending_candidates": pending_cands,
            "pending_question": (decision.pending_question or "").strip()
            or preserved_pq
            or question,
            "suggestion": pending_cands[0] if len(pending_cands) == 1 else None,
            "reason": msg,
        }
        short_out = {
            "question": question,
            "status": "clarify",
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
                "clarify_message": msg,
            },
            "telemetry": {},
        }
        return plan, question, None, options, short_out

    if decision.decision == "unsupported_company":
        options = _build_clarification_options(
            decision.candidates,
            catalog,
            fallback_to_catalog=True,
        )
        pending_cands = [opt.value for opt in options]
        msg = _format_unsupported_company_message(decision, available_companies)
        plan = {
            "action": "unsupported_company",
            "company": None,
            "raw": decision.matched_span or decision.unsupported_company_name,
            "unsupported_company_name": decision.unsupported_company_name,
            "origin": "gatekeeper_unsupported",
            "doc_type": None,
            "user_confirmed": False,
            "candidates": pending_cands,
            "pending_candidates": pending_cands,
            "pending_question": (decision.pending_question or "").strip() or preserved_pq or None,
            "reason": msg,
        }
        short_out = {
            "question": question,
            "status": "unsupported_company",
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
                "clarify_message": msg,
            },
            "telemetry": {},
        }
        return plan, question, None, options, short_out

    # out_of_scope: 검색·H5·14B 실행 없이 즉시 general 단락(기존 슬롯 보존)
    msg = (decision.user_message or "").strip() or DEFAULT_GENERAL_MSG
    plan = {
        "action": "general",
        "company": None,
        "raw": None,
        "origin": "gatekeeper_out_of_scope",
        "doc_type": None,
        "user_confirmed": False,
        "general_intent": "out_of_scope",
        "reason": msg,
    }
    short_out = {
        "question": question,
        "status": "general",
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
            "clarify_message": msg,
        },
        "telemetry": {"out_of_scope": True},
    }
    return plan, question, None, [], short_out


def run_hybrid_no_luna(
    *,
    question: str,
    slot_in: dict[str, Any],
    catalog: StructureCatalog | OverlayCatalogView,
    hybrid_retriever: HybridContextualRetriever | OverlayHybridRetriever,
    rag_cfg: dict[str, Any],
    baseline: dict[str, Any],
    max_context_chars: int,
) -> dict[str, Any]:
    """외부 LLM 호출 없이 라우팅·하이브리드 RRF 검색·다중 문서 조립을 결정론적으로 실행한다."""
    plan = route_query(question, slot_in, catalog, rag_cfg, mode="service")
    action = str(plan.get("action") or "search")
    if action in _SHORT_CIRCUIT_ACTIONS:
        if action == "clarify" and _extract_company_candidates(plan.get("candidates")):
            prev_pq = (slot_in.get("pending_question") or "").strip() or None
            plan.setdefault("pending_question", prev_pq or question)
        sr: dict[str, Any] = {}
        gen_mode = "p0lock"
        status_out = action
        payload: dict[str, Any] = {
            "question": question,
            "messages": [],
            "contexts": [],
            "retrieved_document_ids": [],
            "clarify_message": plan.get("reason"),
        }
    else:
        search_q = str(plan.get("normalized_query") or question)
        ret_cfg = rag_cfg.get("retrieval", {})
        asm_cfg = rag_cfg.get("assembly", {})
        total_budget = min(int(asm_cfg.get("top3_max_chars", max_context_chars)), max_context_chars)
        max_doc_chars = min(int(asm_cfg.get("max_doc_chars", 5200)), total_budget)
        shares = tuple(float(v) for v in asm_cfg.get("top3_shares", (0.48, 0.30, 0.22)))
        sr = hybrid_retriever.search(
            search_q,
            company=plan.get("company"),
            doc_type=plan.get("doc_type"),
            top_k=int(ret_cfg.get("top_k", 5)),
            use_company_filter=bool(ret_cfg.get("use_company_filter", True)),
        )
        candidates: list[DocCandidate] = list(sr.get("candidates") or [])
        payload = assemble_multidoc_payload(
            candidates,
            catalog,
            search_q,
            top_n=int(asm_cfg.get("context_documents", 3)),
            total_budget=total_budget,
            shares=shares,
            max_doc_chars=max_doc_chars,
            idf_map=hybrid_retriever.idf_map,
            baseline=baseline,
            retrieved_document_ids=sr.get("retrieved_document_ids"),
            service_mode=True,
        )
        gen_mode = "b512g"
        status_out = "ok"

    return {
        "question": question,
        "status": status_out,
        "routing_plan": plan,
        "search_result": sr,
        "generation_mode": gen_mode,
        "committed": None,
        "fallback_triggered": False,
        "final_payload": payload,
        "telemetry": {},
    }


def run_workflow_profile(
    *,
    question: str,
    thread_id: str,
    profile: RagProfile,
    stored_thread: dict[str, Any] | None,
    settings: ServiceSettings,
    rag_cfg: dict[str, Any],
    baseline: dict[str, Any],
    thread_lock: threading.Lock,
    catalog: StructureCatalog | OverlayCatalogView,
    hybrid_retriever: HybridContextualRetriever | OverlayHybridRetriever,
    workflow: PrecisionSpanWorkflow | None,
    gatekeeper_client: QueryGatekeeperClient | None = None,
    snapshot: OverlaySearchSnapshot | None = None,
) -> RetrievalStageResult:
    """adaptive_crag(H5 Precision-Span) 또는 hybrid_no_luna 프로필을 동기 실행한다."""
    t0 = time.perf_counter()
    use_h5 = profile == "adaptive_crag" and workflow is not None
    max_ctx_chars = settings.tutor_llm_max_context_chars
    asm_cfg = rag_cfg.get("assembly", {})
    crag_cfg = rag_cfg.get("crag", {})
    h5_run_options: dict[str, Any] = {
        "effort": settings.rag_h5_effort,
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
    routing_ms: float | None = None
    query_notice: QueryNotice | None = None
    clarification_options: list[ClarificationOption] = []
    luna_stage_a_meta: dict[str, Any] | None = None

    raw_slot_in = dict((stored_thread or {}).get("slot_state") or {})
    slot_in = sanitize_slot_state_for_snapshot(raw_slot_in, snapshot) if snapshot else raw_slot_in
    hist_in = list((stored_thread or {}).get("turn_history") or [])
    sum_in = list((stored_thread or {}).get("turn_summaries") or [])

    def _run_fallback_hybrid() -> dict[str, Any]:
        return run_hybrid_no_luna(
            question=question,
            slot_in=slot_in,
            catalog=catalog,
            hybrid_retriever=hybrid_retriever,
            rag_cfg=rag_cfg,
            baseline=baseline,
            max_context_chars=max_ctx_chars,
        )

    with thread_lock:
        if use_h5:
            assert workflow is not None
            effective_question = question
            precomputed_plan: dict[str, Any] | None = None
            short_circuit_out: dict[str, Any] | None = None
            gatekeeper_enabled = bool(settings.rag_gatekeeper_enabled)

            l1_plan = route_query(
                question,
                slot_in,
                catalog,  # type: ignore[arg-type]
                rag_cfg,
                mode="service",
                defer_unresolved=gatekeeper_enabled,
            )
            if l1_plan.get("action") == "needs_gatekeeper":
                t_gk = time.perf_counter()
                active_plan = slot_in.get("plan")
                active_company = (
                    str(active_plan.get("company"))
                    if isinstance(active_plan, dict) and active_plan.get("company")
                    else None
                )
                pending_confirmation = (
                    str(slot_in.get("pending_confirmation")).strip()
                    if slot_in.get("pending_confirmation")
                    else None
                )
                raw_pending_cands = slot_in.get("pending_candidates")
                pending_candidates = (
                    [str(c).strip() for c in raw_pending_cands if isinstance(c, str) and c.strip()]
                    if isinstance(raw_pending_cands, list)
                    else None
                )
                pending_question = (
                    str(slot_in.get("pending_question")).strip()
                    if slot_in.get("pending_question")
                    else None
                )
                last_clarify_message = (
                    str(slot_in.get("last_clarify_message")).strip()
                    if slot_in.get("last_clarify_message")
                    else None
                )
                corpus_rev = (
                    snapshot.corpus_rev
                    if snapshot is not None
                    else int(getattr(workflow, "corpus_rev", 0))
                )
                if gatekeeper_client is None:
                    fallback_used = True
                    fallback_reason = "gatekeeper_fallback:missing_api_key"
                    precomputed_plan = route_query(
                        question,
                        slot_in,
                        catalog,  # type: ignore[arg-type]
                        rag_cfg,
                        mode="service",
                        defer_unresolved=False,
                    )
                    routing_ms = round((time.perf_counter() - t_gk) * 1000.0, 2)
                else:
                    try:
                        gk_decision, gk_meta = gatekeeper_client.evaluate(
                            question=question,
                            available_companies=list(catalog.companies),
                            active_company=active_company,
                            recent_turn_summaries=sum_in[-6:],
                            pending_confirmation=pending_confirmation,
                            pending_candidates=pending_candidates,
                            pending_question=pending_question,
                            last_clarify_message=last_clarify_message,
                            corpus_rev=corpus_rev,
                            reasoning_effort=settings.rag_gatekeeper_effort,
                        )
                        routing_ms = round((time.perf_counter() - t_gk) * 1000.0, 2)
                        luna_stage_a_meta = {
                            "parsed": gk_decision.model_dump(),
                            "meta": {
                                "model": gk_meta.get("model", settings.luna_model),
                                "reasoning_effort": gk_meta.get(
                                    "reasoning_effort", settings.rag_gatekeeper_effort
                                ),
                                "latency_ms": routing_ms,
                                "cache_hit": bool(gk_meta.get("cache_hit", False)),
                                "corpus_rev": int(gk_meta.get("corpus_rev", corpus_rev)),
                                "companies_hash": gk_meta.get("companies_hash"),
                                "decision": gk_decision.decision,
                                "confidence": gk_decision.confidence,
                                "company": gk_decision.company,
                                "resumed_from_pending": gk_decision.decision == "resume_pending",
                                "input_tokens": int(gk_meta.get("input_tokens") or 0),
                                "output_tokens": int(gk_meta.get("output_tokens") or 0),
                                "reasoning_tokens": int(gk_meta.get("reasoning_tokens") or 0),
                            },
                        }
                        (
                            precomputed_plan,
                            effective_question,
                            query_notice,
                            clarification_options,
                            short_circuit_out,
                        ) = _apply_gatekeeper_decision(
                            question=question,
                            decision=gk_decision,
                            l1_plan=l1_plan,
                            catalog=catalog,
                            pending_question=pending_question,
                            active_company=active_company,
                        )
                    except Exception as exc:
                        routing_ms = round((time.perf_counter() - t_gk) * 1000.0, 2)
                        logger.warning(
                            "전단 Query Gatekeeper 실행 예외로 기존 규칙 라우터 무손실 폴백 (%s): %s",
                            type(exc).__name__,
                            exc,
                        )
                        fallback_used = True
                        fallback_reason = f"gatekeeper_fallback:{type(exc).__name__}"
                        precomputed_plan = route_query(
                            question,
                            slot_in,
                            catalog,  # type: ignore[arg-type]
                            rag_cfg,
                            mode="service",
                            defer_unresolved=False,
                        )
            else:
                precomputed_plan = l1_plan

            if precomputed_plan is not None and short_circuit_out is None:
                if effective_question == question and precomputed_plan.get("normalized_query"):
                    effective_question = str(precomputed_plan["normalized_query"])
                if (
                    query_notice is None
                    and precomputed_plan.get("resumed_from_pending")
                    and precomputed_plan.get("company")
                ):
                    query_notice = _build_resumed_query_notice(
                        str(precomputed_plan["company"]),
                        precomputed_plan.get("pending_question"),
                    )

            if (
                precomputed_plan is not None
                and precomputed_plan.get("action") == "clarify"
                and not clarification_options
            ):
                rule_cands = _extract_company_candidates(precomputed_plan.get("candidates"))
                if rule_cands:
                    clarification_options = _build_clarification_options(
                        rule_cands, catalog, fallback_to_catalog=False
                    )
                    prev_pq = (slot_in.get("pending_question") or "").strip() or None
                    precomputed_plan.setdefault("pending_question", prev_pq or question)

            if short_circuit_out is not None:
                out = short_circuit_out
            else:
                try:
                    out = workflow.run_question(
                        effective_question,
                        mode="service",
                        run_options=h5_run_options,
                        thread_id=thread_id,
                        slot_state=dict(slot_in),
                        precomputed_plan=precomputed_plan,
                    )
                except Exception as exc:
                    # H5 그래프 내부 예기치 않은 오류 시 hybrid_no_luna 경로로 무손실 폴백한다.
                    logger.warning(
                        "adaptive_crag H5 실행 예외로 hybrid_no_luna 무손실 폴백: %s", exc
                    )
                    fallback_used = True
                    fallback_reason = f"graph_fallback:{type(exc).__name__}"
                    out = _run_fallback_hybrid()
        else:
            out = _run_fallback_hybrid()
            non_luna_plan = dict(out.get("routing_plan") or {})
            if non_luna_plan.get("resumed_from_pending") and non_luna_plan.get("company"):
                query_notice = _build_resumed_query_notice(
                    str(non_luna_plan["company"]),
                    non_luna_plan.get("pending_question"),
                )
            if out.get("status") == "clarify":
                rule_cands = _extract_company_candidates(non_luna_plan.get("candidates"))
                if rule_cands:
                    clarification_options = _build_clarification_options(
                        rule_cands, catalog, fallback_to_catalog=False
                    )

    retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if routing_ms is not None and routing_ms > retrieval_ms:
        retrieval_ms = routing_ms
    telem = dict(out.get("telemetry") or {})
    if out.get("fallback_triggered") or telem.get("fallback_error"):
        fallback_used = True
        fallback_reason = str(telem.get("fallback_error") or "h5_tool_fallback")

    luna_val = telem.get("luna_latency_ms")
    luna_ms = float(luna_val) if luna_val is not None and float(luna_val) > 0.0 else None

    plan = dict(out.get("routing_plan") or {})
    raw_status = str(out.get("status", "ok"))
    payload = dict(out.get("final_payload") or {})
    committed = out.get("committed") if isinstance(out.get("committed"), dict) else None
    if (
        raw_status == "clarify"
        and committed is not None
        and committed.get("sufficiency") == "ambiguous_clarify"
        and not plan.get("company")
        and not str(plan.get("pending_question") or "").strip()
    ):
        plan["pending_question"] = question

    resolved_clarify_message: str | None = None
    if raw_status in {"clarify", "clarify_metric", "confirm"}:
        resolved_clarify_message = format_clarify_message(plan, payload.get("clarify_message"))
    elif raw_status == "unsupported_company":
        resolved_clarify_message = str(
            payload.get("clarify_message") or plan.get("reason") or EVIDENCE_INSUFFICIENT_MSG
        )

    contexts = list(payload.get("contexts") or [])
    messages = list(payload.get("messages") or [])
    if raw_status == "redisplay" and not contexts and slot_in.get("last_contexts"):
        contexts = list(slot_in["last_contexts"])

    sr = dict(out.get("search_result") or {})
    candidates: list[DocCandidate] = list(sr.get("candidates") or [])
    score_map = {c.document_id: c.rrf_score for c in candidates}
    sources = build_sources_from_contexts(contexts, score_map, catalog)
    selected_ids = {s.document_id for s in sources}
    cand_telemetry = build_candidates_telemetry(candidates, selected_ids, catalog)

    standalone_query = format_standalone_query(question, plan)
    retrieved_ids = list(
        payload.get("retrieved_document_ids") or sr.get("retrieved_document_ids") or []
    )
    updated_slot_state, updated_turn_history, updated_turn_summaries = update_multiturn_memory(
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
        clarify_message=resolved_clarify_message,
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
                "model": settings.luna_model,
                "input_tokens": int(telem.get("input_tokens") or 0),
                "output_tokens": int(telem.get("output_tokens") or 0),
                "reasoning_tokens": int(telem.get("reasoning_tokens") or 0),
                "steps": steps,
                "tools_used": tools_used,
                "abstained": bool(telem.get("abstained", False)),
            },
        }

    base_result: dict[str, Any] = {
        "profile": profile,
        "routing_plan": plan,
        "standalone_query": standalone_query,
        "margin_gap": sr.get("margin_gap"),
        "adaptive_skip": adaptive_skip,
        "crag_action": crag_action,
        "hop_count": hop_count,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "routing_ms": routing_ms,
        "retrieval_ms": retrieval_ms,
        "luna_ms": luna_ms,
        "luna_stage_a": luna_stage_a_meta,
        "luna_stage_b": h5_stage_meta,
        "query_notice": query_notice,
        "clarification_options": clarification_options,
        "updated_slot_state": updated_slot_state,
        "updated_turn_history": updated_turn_history,
        "updated_turn_summaries": updated_turn_summaries,
    }

    def _finish(
        status: Literal["ready", "general", "clarify", "evidence_insufficient"],
        **overrides: Any,
    ) -> RetrievalStageResult:
        return RetrievalStageResult(
            status=status,
            **{**base_result, "candidates": cand_telemetry, **overrides},
        )

    # 비검색/일상대화/재표시/미보유기업/기권(abstain)/근거부족 단락 분기를 서비스 표준 상태로 매핑한다.
    unselected = [c.model_copy(update={"selected": False}) for c in cand_telemetry]
    if raw_status == "general":
        msg = str(payload.get("clarify_message") or plan.get("reason") or DEFAULT_GENERAL_MSG)
        return _finish(
            "general",
            candidates=unselected,
            short_circuit_message=msg,
            crag_action="out_of_scope" if telem.get("out_of_scope") else crag_action,
            query_notice=None,
            clarification_options=[],
        )
    if raw_status == "unsupported_company":
        msg = resolved_clarify_message or EVIDENCE_INSUFFICIENT_MSG
        return _finish(
            "evidence_insufficient",
            candidates=unselected,
            short_circuit_message=msg,
            crag_action="unsupported_company",
            query_notice=None,
            clarification_options=clarification_options,
        )
    if raw_status in {"clarify", "clarify_metric", "confirm"}:
        resolved_options = clarification_options
        if raw_status == "clarify" and not resolved_options:
            cand_names = _extract_company_candidates(plan.get("candidates"))
            if cand_names:
                resolved_options = _build_clarification_options(
                    cand_names, catalog, fallback_to_catalog=False
                )
        return _finish(
            "clarify",
            short_circuit_message=resolved_clarify_message,
            query_notice=None,
            clarification_options=resolved_options if raw_status == "clarify" else [],
        )
    if raw_status in {"zero_catalog", "abstain"}:
        msg = str(payload.get("clarify_message") or plan.get("reason") or EVIDENCE_INSUFFICIENT_MSG)
        return _finish(
            "evidence_insufficient",
            short_circuit_message=msg,
            query_notice=None,
            clarification_options=[],
        )
    if raw_status == "redisplay" and contexts and not messages:
        # 직전 조회 근거를 SFT P0 구조로 정렬해 재정리 요청에서 메타 반향을 방지한다.
        redisplay_items: list[tuple[str, str]] = []
        remaining = max_ctx_chars
        for ctx in contexts:
            if remaining <= 0:
                break
            doc_id = str(ctx.get("document_id") or "")
            filing = catalog.filings_by_id.get(doc_id)
            title = filing.title if filing else ""
            raw_excerpt = (
                str(ctx["excerpt"])
                if ctx.get("excerpt") is not None
                else strip_context_header(str(ctx.get("text", "")))
            )
            snippet = raw_excerpt[:remaining]
            if snippet:
                redisplay_items.append((title, snippet))
                remaining -= len(snippet)
        messages = [
            {"role": "system", "content": baseline["prompt"]["system_prompt"]},
            {
                "role": "user",
                "content": build_p0_multidoc_user_content(redisplay_items, question),
            },
        ]
    generation_mode = str(out["generation_mode"]) if out.get("generation_mode") else None
    if not contexts or not messages:
        return _finish(
            "evidence_insufficient",
            candidates=unselected,
            short_circuit_message=EVIDENCE_INSUFFICIENT_MSG,
        )
    return _finish("ready", messages=messages, sources=sources, generation_mode=generation_mode)


def run_bm25_top3(
    *,
    question: str,
    stored_thread: dict[str, Any] | None,
    max_context_chars: int,
    bm25_assembler: BM25RetrieverAssembler | OverlayBM25Assembler,
    catalog: StructureCatalog | OverlayCatalogView,
    snapshot: OverlaySearchSnapshot | None = None,
) -> RetrievalStageResult:
    """BM25RetrieverAssembler/OverlayBM25Assembler의 assemble_top3_multidoc 프로필을 동기 실행한다."""
    t0 = time.perf_counter()
    raw_slot = dict((stored_thread or {}).get("slot_state") or {})
    slot_state = sanitize_slot_state_for_snapshot(raw_slot, snapshot) if snapshot else raw_slot
    turn_history = list((stored_thread or {}).get("turn_history") or [])
    turn_summaries = list((stored_thread or {}).get("turn_summaries") or [])

    # bm25_top3 프로필에서도 순수 일상 발화는 검색·14B 호출 없이 status='general'로 단락하고 기존 slot_state를 보존한다.
    general = classify_general_utterance(
        question,
        catalog,  # type: ignore[arg-type]
        has_pending_confirmation=bool(
            slot_state.get("pending_confirmation")
            or slot_state.get("pending_question")
            or slot_state.get("last_clarify_message")
        ),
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
        slot_state, turn_history, turn_summaries = update_multiturn_memory(
            slot_in=slot_state,
            hist_in=turn_history,
            sum_in=turn_summaries,
            question=question,
            standalone_query=question,
            plan=general_plan,
            raw_status="general",
            contexts=[],
            retrieved_ids=[],
        )
        return RetrievalStageResult(
            profile="bm25_top3",
            status="general",
            short_circuit_message=reply_message,
            routing_plan=general_plan,
            standalone_query=question,
            retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            updated_slot_state=slot_state,
            updated_turn_history=turn_history,
            updated_turn_summaries=turn_summaries,
        )

    # bm25_top3도 외부 Luna 호출 없이 Layer 1 공백 정규화·pending_question 재개 개선을 공유한다.
    l1_plan = route_query(
        question,
        slot_state,
        catalog,  # type: ignore[arg-type]
        {"resolution": {}},
        mode="service",
        defer_unresolved=False,
    )
    effective_q = question
    query_notice: QueryNotice | None = None
    if l1_plan.get("resumed_from_pending") and l1_plan.get("normalized_query"):
        effective_q = str(l1_plan["normalized_query"])
        if l1_plan.get("company"):
            query_notice = _build_resumed_query_notice(
                str(l1_plan["company"]),
                l1_plan.get("pending_question"),
            )
    elif l1_plan.get("action") == "search" and l1_plan.get("normalized_query"):
        effective_q = str(l1_plan["normalized_query"])

    search_out = bm25_assembler.search(effective_q, top_k=5, use_company_filter=True)
    assembled = bm25_assembler.assemble_top3_multidoc(
        effective_q,
        max_chars=max_context_chars,
        retrieve_k=5,
        use_company_filter=True,
        service_mode=True,
    )
    retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    ranked_pairs: list[tuple[str, float]] = list(search_out.get("results") or [])
    score_map = {doc_id: float(score) for doc_id, score in ranked_pairs}
    top_score = ranked_pairs[0][1] if ranked_pairs else 0.0

    contexts = list(assembled.get("contexts") or [])
    messages = list(assembled.get("messages") or [])
    sources = build_sources_from_contexts(contexts, score_map, catalog)
    selected_ids = {s.document_id for s in sources}

    cand_telemetry = [
        _make_candidate_telemetry(
            rank,
            doc_id,
            catalog,
            rrf_score=float(score),
            bm25_rank=rank,
            dense_rank=None,
            selected=doc_id in selected_ids,
        )
        for rank, (doc_id, score) in enumerate(ranked_pairs, 1)
    ]

    filter_company = assembled.get("filter_company")
    plan: dict[str, Any] = {
        "action": "search",
        "company": filter_company,
        "origin": "explicit" if filter_company else None,
        "doc_type": None,
        "user_confirmed": bool(filter_company),
    }
    slot_state, turn_history, turn_summaries = record_bm25_turn_memory(
        slot_in=slot_state,
        hist_in=turn_history,
        sum_in=turn_summaries,
        question=question,
        plan=plan,
        contexts=contexts,
        retrieved_ids=list(assembled.get("retrieved_document_ids") or []),
        corpus_rev=(snapshot.corpus_rev if snapshot is not None else None),
        standalone_query=effective_q,
    )

    insufficient = top_score <= 0.0 or not contexts or not messages
    return RetrievalStageResult(
        profile="bm25_top3",
        status="evidence_insufficient" if insufficient else "ready",
        messages=[] if insufficient else messages,
        sources=[] if insufficient else sources,
        candidates=cand_telemetry,
        short_circuit_message=EVIDENCE_INSUFFICIENT_MSG if insufficient else None,
        routing_plan=plan,
        standalone_query=effective_q,
        margin_gap=assembled.get("margin_gap"),
        retrieval_ms=retrieval_ms,
        query_notice=None if insufficient else query_notice,
        updated_slot_state=slot_state,
        updated_turn_history=turn_history,
        updated_turn_summaries=turn_summaries,
    )


def run_retrieval(
    *,
    question: str,
    thread_id: str,
    profile: RagProfile,
    stored_thread: dict[str, Any] | None,
    settings: ServiceSettings,
    rag_cfg: dict[str, Any],
    baseline: dict[str, Any],
    thread_lock: threading.Lock,
    catalog: StructureCatalog | OverlayCatalogView,
    hybrid_retriever: HybridContextualRetriever | OverlayHybridRetriever,
    bm25_assembler: BM25RetrieverAssembler | OverlayBM25Assembler,
    workflow: PrecisionSpanWorkflow | None,
    gatekeeper_client: QueryGatekeeperClient | None = None,
    snapshot: OverlaySearchSnapshot | None = None,
) -> RetrievalStageResult:
    """선택된 프로필에 따라 동기 검색·CRAG·조립 파이프라인을 디스패치한다."""
    if profile == "bm25_top3":
        return run_bm25_top3(
            question=question,
            stored_thread=stored_thread,
            max_context_chars=settings.tutor_llm_max_context_chars,
            bm25_assembler=bm25_assembler,
            catalog=catalog,
            snapshot=snapshot,
        )
    return run_workflow_profile(
        question=question,
        thread_id=thread_id,
        profile=profile,
        stored_thread=stored_thread,
        settings=settings,
        rag_cfg=rag_cfg,
        baseline=baseline,
        thread_lock=thread_lock,
        catalog=catalog,
        hybrid_retriever=hybrid_retriever,
        workflow=workflow,
        gatekeeper_client=gatekeeper_client,
        snapshot=snapshot,
    )


def build_chat_diagnostics(
    *,
    stage: RetrievalStageResult,
    model_version: str,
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
    """검색 단계 결과와 LLM 실행 메타데이터를 디버그/인스펙터용 ChatDiagnostics로 조립한다."""
    meta = llm_meta or {}
    req_mode = meta.get("thinking_mode_requested") or thinking_mode_requested
    eff_max = meta.get("effective_max_tokens")
    eff_mode = meta.get("effective_thinking_mode")
    fb_reason = meta.get("thinking_fallback_reason")
    return ChatDiagnostics(
        profile=stage.profile,
        routing_action=stage.routing_plan.get("action"),
        tracked_slots=tracked_slots_snapshot(stage.updated_slot_state, stage.routing_plan),
        standalone_query=stage.standalone_query,
        candidates=stage.candidates,
        margin_gap=stage.margin_gap,
        adaptive_skip=stage.adaptive_skip,
        crag_action=stage.crag_action,
        hop_count=stage.hop_count,
        fallback_used=stage.fallback_used,
        fallback_reason=stage.fallback_reason,
        model_version=model_version,
        thinking_mode_requested=str(req_mode) if req_mode else None,
        effective_thinking_mode=str(eff_mode) if eff_mode else None,
        thinking_fallback_reason=str(fb_reason) if fb_reason else None,
        max_tokens_clamped=bool(meta.get("max_tokens_clamped", False)),
        effective_max_tokens=int(eff_max) if eff_max is not None else None,
        cold_start_retries=int(meta.get("cold_start_retries", 0)),
        latency_breakdown=LatencyBreakdown(
            total_ms=total_ms,
            routing_ms=stage.routing_ms,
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


def _record_luna_stage(
    trace: TurnTraceHandle,
    name: str,
    data: dict[str, Any] | None,
    stage_input: dict[str, Any],
    luna_model: str,
) -> None:
    """Luna Stage A/B 결과가 존재할 때 Langfuse 관찰 스팬을 기록한다."""
    if data is None:
        return
    meta = data.get("meta") or {}
    stage_meta = {k: v for k, v in meta.items() if k != "model"}
    trace.record_stage(
        name,
        input=stage_input,
        output=data.get("parsed"),
        metadata=stage_meta or None,
        model=meta.get("model", luna_model),
        usage_details={
            "input": int(meta.get("input_tokens", 0)),
            "output": int(meta.get("output_tokens", 0)),
        },
    )


def record_retrieval_trace(
    trace: TurnTraceHandle,
    *,
    question: str,
    profile: RagProfile,
    stage: RetrievalStageResult,
    luna_model: str,
) -> None:
    """Langfuse 중첩 단계(route_and_rewrite -> luna_stage_a -> retrieve -> crag -> luna_stage_b)를 기록한다."""
    trace.record_stage(
        "route_and_rewrite",
        input={"question": question, "profile": profile},
        output={
            "action": stage.routing_plan.get("action"),
            "company": stage.routing_plan.get("company"),
            "doc_type": stage.routing_plan.get("doc_type"),
            "standalone_query": stage.standalone_query,
        },
    )
    _record_luna_stage(
        trace, "luna_stage_a", stage.luna_stage_a, {"question": question}, luna_model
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
    _record_luna_stage(
        trace,
        "luna_stage_b",
        stage.luna_stage_b,
        {"candidate_count": len(stage.candidates)},
        luna_model,
    )


__all__ = [
    "DEFAULT_GENERAL_MSG",
    "EVIDENCE_INSUFFICIENT_MSG",
    "REDISPLAY_GUIDE",
    "RetrievalStageResult",
    "build_candidates_telemetry",
    "build_chat_diagnostics",
    "build_default_rag_cfg",
    "load_prepared_documents",
    "record_retrieval_trace",
    "run_bm25_top3",
    "run_hybrid_no_luna",
    "run_retrieval",
    "run_workflow_profile",
]
