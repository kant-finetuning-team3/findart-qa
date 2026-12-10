"""LangGraph 기반 Bounded Adaptive-CRAG 및 슬롯 우선 멀티턴 오케스트레이션 그래프."""

from __future__ import annotations

import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from experimentals.u_10o0o.rag.adaptive_crag.assembler import (
    assemble_multidoc_payload,
    assemble_small_to_big_excerpt,
    expand_document_context,
)
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
    DocCandidate,
    HybridContextualRetriever,
)
from src.rag.crag.luna_client import (
    LunaClient,
    StageBSelection,
)
from experimentals.u_10o0o.rag.adaptive_crag.routing_v2 import route_query
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import StructureCatalog

_COMPLEX_QUERY_RE = re.compile(
    r"(?:비중|비율|증감|차이|대비|비교|원인|이유|모두|각각|연결.*별도|별도.*연결)"
)


class RAGGraphState(TypedDict, total=False):
    """LangGraph 상태 머신에서 노드 간 공유되는 턴·스레드 상태."""

    question: str
    thread_id: str
    mode: str
    run_options: dict[str, Any]

    # 스레드 지속 슬롯 및 턴 이력
    slot_state: dict[str, Any]
    turn_history: list[dict[str, Any]]
    turn_summaries: list[dict[str, Any]]

    # 턴 내부 실행 상태
    routing_plan: dict[str, Any]
    standalone_query: str
    extra_history_loaded: list[dict[str, Any]]
    search_result: dict[str, Any]
    candidates_preview: list[dict[str, Any]]
    luna_stage_a: dict[str, Any] | None
    luna_stage_b: dict[str, Any] | None
    selected_candidates: list[DocCandidate]
    selection_overrides: dict[str, dict[str, Any]]
    hop_count: int
    crag_action: str | None
    generation_mode: str

    # 최종 출력 및 텔레메트리
    status: str
    clarify_message: str | None
    final_payload: dict[str, Any]
    telemetry: dict[str, Any]


def _build_candidates_preview(
    candidates: list[DocCandidate],
    catalog: StructureCatalog,
    query: str,
    *,
    preview_chars: int = 1800,
    idf_map: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Luna Stage-B 입력 토큰을 억제하기 위해 후보별 경량 목차와 질의 밀집 발췌만 구성한다."""
    previews: list[dict[str, Any]] = []
    for rank, cand in enumerate(candidates, 1):
        filing = catalog.filings_by_id[cand.document_id]
        excerpt, lines = assemble_small_to_big_excerpt(
            filing, query, cand.top_chunks, preview_chars, idf_map=idf_map
        )
        previews.append(
            {
                "rank": rank,
                "doc_id": cand.document_id,
                "title": filing.title,
                "bm25_rank": cand.bm25_rank,
                "dense_rank": cand.dense_rank,
                "rrf_score": cand.rrf_score,
                "outline": filing.compact_outline(max_items=8),
                "preview_lines": [lines[0], lines[-1]] if lines else [],
                "preview_text": excerpt,
            }
        )
    return previews


def _resolve_effort(effort_policy: str, margin_gap: float, question: str) -> str:
    """설정된 effort 정책('none'|'low'|'medium'|'tiered')에 따라 추론 강도를 결정한다."""
    if effort_policy != "tiered":
        return effort_policy
    if margin_gap < 0.08 or _COMPLEX_QUERY_RE.search(question):
        return "low"
    return "none"


class AdaptiveCRAGWorkflow:
    """H1~H4 실험 및 서비스 통합을 지원하는 LangGraph Bounded Adaptive-CRAG 실행기."""

    def __init__(
        self,
        catalog: StructureCatalog,
        retriever: HybridContextualRetriever,
        cfg: dict[str, Any],
        *,
        luna: LunaClient | None = None,
    ) -> None:
        self.catalog = catalog
        self.retriever = retriever
        self.cfg = cfg
        self.luna = luna
        self.threads: dict[str, dict[str, Any]] = {}
        self.graph = self._compile_graph()

    def _get_thread_memory(self, thread_id: str) -> dict[str, Any]:
        if thread_id not in self.threads:
            self.threads[thread_id] = {
                "slot_state": {},
                "turn_history": [],
                "turn_summaries": [],
            }
        return self.threads[thread_id]

    def _compile_graph(self) -> Any:
        wf = StateGraph(RAGGraphState)
        wf.add_node("route", self._node_route)
        wf.add_node("stage_a_rewrite", self._node_stage_a)
        wf.add_node("retrieve", self._node_retrieve)
        wf.add_node("stage_b_select", self._node_stage_b)
        wf.add_node("struct_expand", self._node_struct_expand)
        wf.add_node("requery", self._node_requery)
        wf.add_node("assemble", self._node_assemble)
        wf.add_node("finalize_non_search", self._node_finalize_non_search)

        wf.set_entry_point("route")
        wf.add_conditional_edges(
            "route",
            self._after_route,
            {
                "non_search": "finalize_non_search",
                "stage_a": "stage_a_rewrite",
                "retrieve": "retrieve",
            },
        )
        wf.add_conditional_edges(
            "stage_a_rewrite",
            self._after_stage_a,
            {
                "non_search": "finalize_non_search",
                "retrieve": "retrieve",
            },
        )
        wf.add_conditional_edges(
            "retrieve",
            self._after_retrieve,
            {
                "stage_b": "stage_b_select",
                "assemble": "assemble",
            },
        )
        wf.add_conditional_edges(
            "stage_b_select",
            self._after_stage_b,
            {
                "struct_expand": "struct_expand",
                "requery": "requery",
                "clarify": "finalize_non_search",
                "assemble": "assemble",
            },
        )
        wf.add_edge("struct_expand", "assemble")
        wf.add_edge("requery", "assemble")
        wf.add_edge("assemble", END)
        wf.add_edge("finalize_non_search", END)
        return wf.compile()

    def _node_route(self, state: RAGGraphState) -> dict[str, Any]:
        mode = state.get("mode", self.cfg.get("crag", {}).get("default_mode", "batch_eval"))
        plan = route_query(
            state["question"],
            state.get("slot_state") or {},
            self.catalog,
            self.cfg,
            mode=mode,
        )
        return {
            "routing_plan": plan,
            "standalone_query": state["question"],
            "extra_history_loaded": [],
            "selection_overrides": {},
            "hop_count": 0,
            "crag_action": None,
            "luna_stage_a": None,
            "luna_stage_b": None,
            "clarify_message": plan.get("reason"),
            "telemetry": {
                "luna_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "luna_latency_ms": 0.0,
            },
        }

    def _after_route(self, state: RAGGraphState) -> str:
        plan = state["routing_plan"]
        action = plan["action"]
        if action in {"confirm", "redisplay", "zero_catalog", "clarify", "clarify_metric"}:
            return "non_search"

        opts = state.get("run_options") or {}
        use_stage_a = bool(opts.get("use_stage_a", False)) and self.luna is not None
        need_rewrite = bool(
            plan.get("followup")
            or plan.get("needs_history_check")
            or plan.get("origin") in {"catalog", "history"}
        )
        if use_stage_a and need_rewrite:
            return "stage_a"
        return "retrieve"

    def _node_stage_a(self, state: RAGGraphState) -> dict[str, Any]:
        assert self.luna is not None
        opts = state.get("run_options") or {}
        effort = str(opts.get("stage_a_effort", "none"))
        plan = state["routing_plan"]
        slot_summary = {
            "company": plan.get("company"),
            "raw_input": plan.get("raw"),
            "origin": plan.get("origin"),
            "user_confirmed": plan.get("user_confirmed"),
            "doc_type": plan.get("doc_type"),
            "previous_query": (state.get("slot_state") or {}).get("last_query"),
        }
        try:
            parsed, meta = self.luna.plan_multiturn(
                question=state["question"],
                slot_state=slot_summary,
                turn_summaries=state.get("turn_summaries") or [],
                reasoning_effort=effort,
            )
        except Exception as exc:
            telem = dict(state.get("telemetry") or {})
            telem["luna_fallback_error"] = f"stage_a:{type(exc).__name__}"
            return {
                "routing_plan": plan,
                "standalone_query": state["question"],
                "extra_history_loaded": [],
                "luna_stage_a": None,
                "telemetry": telem,
            }

        telem = dict(state.get("telemetry") or {})
        telem["luna_calls"] = telem.get("luna_calls", 0) + 1
        telem["input_tokens"] = telem.get("input_tokens", 0) + meta.get("input_tokens", 0)
        telem["output_tokens"] = telem.get("output_tokens", 0) + meta.get("output_tokens", 0)
        telem["reasoning_tokens"] = telem.get("reasoning_tokens", 0) + meta.get(
            "reasoning_tokens", 0
        )
        telem["luna_latency_ms"] = round(
            telem.get("luna_latency_ms", 0.0) + meta.get("latency_ms", 0.0), 2
        )

        # 온디맨드 이전 턴 원문 로드 (모델 누락 시 명시적 N턴 표기 폴백 포함)
        extra_hist: list[dict[str, Any]] = []
        history = state.get("turn_history") or []
        requested_turns = list(parsed.history_turns_needed)
        if not requested_turns and (
            parsed.action == "history_expand" or plan.get("action") == "history_expand"
        ):
            explicit_turns = [int(m) for m in re.findall(r"(\d+)\s*턴", state["question"])]
            requested_turns = explicit_turns or ([1] if history else [])

        if (
            parsed.action == "history_expand" or plan.get("action") == "history_expand"
        ) and requested_turns:
            for turn_no in requested_turns:
                if 1 <= turn_no <= len(history):
                    h = history[turn_no - 1]
                    extra_hist.append(
                        {
                            "turn": turn_no,
                            "question": h["question"],
                            "contexts": [
                                {"document_id": c["document_id"], "text": c["text"][:1600]}
                                for c in h.get("contexts", [])[:2]
                            ],
                        }
                    )

        updated_plan = dict(plan)
        if parsed.action == "redisplay":
            updated_plan["action"] = "redisplay"
        elif parsed.action == "clarify" and plan.get("origin") not in {"catalog", "history"}:
            # 카탈로그·이력에서 단독 근접 후보로 확정된 오타 보정은 Stage A에서 되묻기로 막지 않는다.
            updated_plan["action"] = "clarify"
        elif parsed.action == "history_expand" or extra_hist:
            updated_plan["action"] = "history_expand"

        return {
            "routing_plan": updated_plan,
            "standalone_query": parsed.standalone_query or state["question"],
            "extra_history_loaded": extra_hist,
            "luna_stage_a": {"parsed": parsed.model_dump(), "meta": meta},
            "clarify_message": parsed.clarify_message or plan.get("reason"),
            "telemetry": telem,
        }

    def _after_stage_a(self, state: RAGGraphState) -> str:
        action = state["routing_plan"]["action"]
        if action in {"redisplay", "clarify"} and state.get("mode", "batch_eval") == "service":
            return "non_search"
        if action == "redisplay" and (state.get("slot_state") or {}).get("last_contexts"):
            return "non_search"
        return "retrieve"

    def _node_retrieve(self, state: RAGGraphState) -> dict[str, Any]:
        plan = state["routing_plan"]
        query = state.get("standalone_query") or state["question"]
        opts = state.get("run_options") or {}
        sr = self.retriever.search(
            query,
            company=plan.get("company"),
            doc_type=plan.get("doc_type"),
            use_company_filter=bool(opts.get("use_company_filter", True)),
            mode=str(opts.get("retrieval_mode", "rrf")),
        )
        preview_chars = int(
            opts.get("preview_chars", self.cfg.get("assembly", {}).get("preview_chars", 1800))
        )
        previews = _build_candidates_preview(
            sr["candidates"],
            self.catalog,
            query,
            preview_chars=preview_chars,
            idf_map=self.retriever.idf_map,
        )
        return {
            "search_result": sr,
            "candidates_preview": previews,
            "selected_candidates": sr["candidates"],
        }

    def _after_retrieve(self, state: RAGGraphState) -> str:
        opts = state.get("run_options") or {}
        if not opts.get("use_luna", False) or self.luna is None:
            return "assemble"
        if not state["candidates_preview"]:
            return "assemble"

        adaptive_skip = bool(opts.get("adaptive_skip", False))
        skip_margin = float(
            opts.get(
                "adaptive_skip_margin", self.cfg.get("luna", {}).get("adaptive_skip_margin", 0.18)
            )
        )
        plan = state["routing_plan"]
        sr = state["search_result"]
        if (
            adaptive_skip
            and plan.get("origin") in {"explicit", "code", "alias"}
            and sr.get("consensus_top1", False)
            and sr.get("bm25_margin_gap", 0.0) >= skip_margin
            and not state.get("extra_history_loaded")
        ):
            return "assemble"
        return "stage_b"

    def _node_stage_b(self, state: RAGGraphState) -> dict[str, Any]:
        assert self.luna is not None
        opts = state.get("run_options") or {}
        strategy = str(opts.get("luna_strategy", "prune"))
        effort_policy = str(
            opts.get("effort", self.cfg.get("luna", {}).get("default_effort", "low"))
        )
        sr = state["search_result"]
        query = state.get("standalone_query") or state["question"]
        effort = _resolve_effort(
            effort_policy, sr.get("bm25_margin_gap", sr.get("margin_gap", 0.0)), query
        )
        mode = state.get("mode", "batch_eval")

        try:
            parsed, meta = self.luna.select_and_judge(
                question=query,
                candidates_preview=state["candidates_preview"],
                strategy=strategy,
                mode=mode,
                reasoning_effort=effort,
                extra_history=state.get("extra_history_loaded") or None,
            )
        except Exception as exc:
            # 외부 API 콘텐츠 필터(400) 또는 일시 오류 시 H1 후보를 무손실 폴백 유지한다.
            telem = dict(state.get("telemetry") or {})
            telem["luna_fallback_error"] = f"stage_b:{type(exc).__name__}"
            return {
                "luna_stage_b": None,
                "selected_candidates": list(sr["candidates"]),
                "selection_overrides": {},
                "generation_mode": "b512g",
                "clarify_message": None,
                "telemetry": telem,
            }
        assert isinstance(parsed, StageBSelection)

        telem = dict(state.get("telemetry") or {})
        telem["luna_calls"] = telem.get("luna_calls", 0) + 1
        telem["input_tokens"] = telem.get("input_tokens", 0) + meta.get("input_tokens", 0)
        telem["output_tokens"] = telem.get("output_tokens", 0) + meta.get("output_tokens", 0)
        telem["reasoning_tokens"] = telem.get("reasoning_tokens", 0) + meta.get(
            "reasoning_tokens", 0
        )
        telem["luna_latency_ms"] = round(
            telem.get("luna_latency_ms", 0.0) + meta.get("latency_ms", 0.0), 2
        )

        allow_section_trim = bool(opts.get("allow_section_trim", True))
        by_id = {c.document_id: c for c in sr["candidates"]}
        selected: list[DocCandidate] = []
        overrides: dict[str, dict[str, Any]] = {}
        for spec in parsed.selected_docs:
            if spec.doc_id in by_id and spec.doc_id not in {c.document_id for c in selected}:
                selected.append(by_id[spec.doc_id])
                if allow_section_trim and spec.keep_mode == "sections_only":
                    overrides[spec.doc_id] = {
                        "section_ids": spec.section_ids,
                        "table_ids": spec.table_ids,
                    }

        # Pruner 안전 폴백: need_requery나 서비스 되묻기가 아닌데 빈 선택이 나오면 H1 상위 후보를 유지한다.
        if not selected and parsed.sufficiency not in {"need_requery", "ambiguous_clarify"}:
            selected = list(sr["candidates"])

        # Pruner Rank-1 보호 가드: 회사명이 확정됐거나 BM25·Dense 1순위가 일치하면 1순위 문서를 실수로 버리지 못하게 보호한다.
        plan_origin = state["routing_plan"].get("origin")
        if (
            strategy == "prune"
            and sr["candidates"]
            and parsed.sufficiency not in {"need_requery", "ambiguous_clarify"}
            and (sr.get("consensus_top1", False) or plan_origin in {"explicit", "code", "alias"})
        ):
            top1 = sr["candidates"][0]
            if top1.document_id not in {c.document_id for c in selected}:
                top_n = int(
                    opts.get("top_n", self.cfg.get("assembly", {}).get("context_documents", 3))
                )
                if len(selected) >= top_n:
                    selected = selected[: max(top_n - 1, 1)] + [top1]
                else:
                    selected.append(top1)

        return {
            "luna_stage_b": {"parsed": parsed.model_dump(), "meta": meta},
            "selected_candidates": selected,
            "selection_overrides": overrides,
            "generation_mode": parsed.generation_mode,
            "clarify_message": parsed.clarify_message,
            "telemetry": telem,
        }

    def _after_stage_b(self, state: RAGGraphState) -> str:
        opts = state.get("run_options") or {}
        enable_crag = bool(opts.get("enable_crag", True))
        max_hops = int(opts.get("max_hops", self.cfg.get("crag", {}).get("max_hops", 1)))
        stage_b = (state.get("luna_stage_b") or {}).get("parsed") or {}
        suff = stage_b.get("sufficiency", "sufficient")
        hops = int(state.get("hop_count", 0))

        if (
            suff == "ambiguous_clarify"
            and state.get("mode", "batch_eval") == "service"
            and state["routing_plan"].get("origin") not in {"catalog", "history"}
        ):
            return "clarify"
        if enable_crag and hops < max_hops:
            if suff == "need_struct_expand" and stage_b.get("expand_requests"):
                return "struct_expand"
            if suff == "need_requery" and stage_b.get("rewritten_query"):
                return "requery"
        return "assemble"

    def _node_struct_expand(self, state: RAGGraphState) -> dict[str, Any]:
        stage_b = (state.get("luna_stage_b") or {}).get("parsed") or {}
        requests = stage_b.get("expand_requests") or []
        query = state.get("standalone_query") or state["question"]
        overrides = dict(state.get("selection_overrides") or {})
        by_id = {c.document_id: c for c in state["selected_candidates"]}
        all_by_id = {c.document_id: c for c in state["search_result"]["candidates"]}

        expanded_docs: list[DocCandidate] = list(state["selected_candidates"])
        for req in requests[:2]:
            did = req["doc_id"]
            if did not in all_by_id:
                continue
            if did not in by_id:
                expanded_docs.append(all_by_id[did])
                by_id[did] = all_by_id[did]
            filing = self.catalog.filings_by_id[did]
            cand = by_id[did]
            _, cur_lines = assemble_small_to_big_excerpt(
                filing, query, cand.top_chunks, 2400, idf_map=self.retriever.idf_map
            )
            _, new_lines = expand_document_context(
                filing,
                cur_lines,
                action=req["action"],
                target_id=req.get("target_id"),
                query=query,
                max_chars=5200,
            )
            # 확장된 줄이 속한 section_id와 table_id를 오버라이드에 반영한다.
            sids = sorted({filing.line_to_section.get(li - 1, 0) for li in new_lines})
            tids = sorted(
                {
                    filing.line_to_table[li - 1].table_id
                    for li in new_lines
                    if (li - 1) in filing.line_to_table
                }
            )
            overrides[did] = {"section_ids": sids, "table_ids": tids}

        return {
            "selected_candidates": expanded_docs,
            "selection_overrides": overrides,
            "hop_count": state.get("hop_count", 0) + 1,
            "crag_action": "struct_expand",
        }

    def _node_requery(self, state: RAGGraphState) -> dict[str, Any]:
        stage_b = (state.get("luna_stage_b") or {}).get("parsed") or {}
        new_query = stage_b.get("rewritten_query") or state["standalone_query"]
        plan = state["routing_plan"]
        # 재검색 시에는 추정 회사 필터를 완화할 수 있게 해 빗나간 후보를 복구한다.
        keep_company = plan.get("company") if plan.get("user_confirmed") else None
        sr2 = self.retriever.search(
            new_query,
            company=keep_company,
            doc_type=plan.get("doc_type"),
            use_company_filter=keep_company is not None,
        )
        merged: list[DocCandidate] = []
        seen: set[str] = set()
        for c in sr2["candidates"] + state["search_result"]["candidates"]:
            if c.document_id not in seen:
                seen.add(c.document_id)
                merged.append(c)

        return {
            "standalone_query": new_query,
            "search_result": {
                **sr2,
                "retrieved_document_ids": [c.document_id for c in merged[:5]],
            },
            "selected_candidates": merged[:3],
            "hop_count": state.get("hop_count", 0) + 1,
            "crag_action": "requery",
        }

    def _node_assemble(self, state: RAGGraphState) -> dict[str, Any]:
        opts = state.get("run_options") or {}
        asm_cfg = self.cfg.get("assembly", {})
        top_n = int(opts.get("top_n", asm_cfg.get("context_documents", 3)))
        total_budget = int(opts.get("total_budget", asm_cfg.get("top3_max_chars", 10800)))
        max_doc_chars = int(opts.get("max_doc_chars", asm_cfg.get("max_doc_chars", 5200)))
        shares = tuple(asm_cfg.get("top3_shares", (0.48, 0.30, 0.22)))
        if top_n == 2:
            shares = (0.55, 0.45)

        sr = state["search_result"]
        selected = state.get("selected_candidates") or sr["candidates"]
        query = state.get("standalone_query") or state["question"]
        payload = assemble_multidoc_payload(
            selected,
            self.catalog,
            query,
            top_n=top_n,
            total_budget=total_budget,
            shares=shares,
            max_doc_chars=max_doc_chars,
            idf_map=self.retriever.idf_map,
            selection_overrides=state.get("selection_overrides"),
            retrieved_document_ids=sr["retrieved_document_ids"],
        )

        # 온디맨드 로드된 이전 턴 이력이 있으면 문맥 참고 메시지에 덧붙인다.
        extra_hist = state.get("extra_history_loaded") or []
        if extra_hist and payload.get("messages"):
            hist_text = "\n\n".join(
                f"[이전 턴 {h['turn']} 참고] 질문: {h['question']}\n"
                + "\n".join(c["text"] for c in h["contexts"])
                for h in extra_hist
            )
            payload["messages"][-1]["content"] = (
                f"{hist_text}\n\n{payload['messages'][-1]['content']}"
            )

        slot_state = dict(state.get("slot_state") or {})
        plan = state["routing_plan"]
        slot_state["plan"] = plan
        slot_state["last_query"] = query
        slot_state["last_contexts"] = payload["contexts"]
        slot_state["last_retrieved_ids"] = sr["retrieved_document_ids"]
        slot_state["awaiting_metric"] = False
        if plan.get("company") and not plan.get("user_confirmed"):
            slot_state["pending_confirmation"] = plan["company"]
        elif plan.get("user_confirmed"):
            slot_state["pending_confirmation"] = None

        return {
            "status": "ok",
            "generation_mode": state.get("generation_mode", "b512g"),
            "final_payload": payload,
            "slot_state": slot_state,
        }

    def _node_finalize_non_search(self, state: RAGGraphState) -> dict[str, Any]:
        plan = state["routing_plan"]
        action = plan["action"]
        slot_state = dict(state.get("slot_state") or {})
        contexts: list[dict[str, Any]] = []
        retrieved_ids: list[str] = []

        if action == "confirm":
            confirmed_comp = plan["company"]
            prev_plan = dict(slot_state.get("plan") or {})
            prev_plan["company"] = confirmed_comp
            prev_plan["user_confirmed"] = True
            prev_plan["origin"] = "confirmed"
            slot_state["plan"] = prev_plan
            slot_state["pending_confirmation"] = None
        elif action == "redisplay":
            contexts = list(slot_state.get("last_contexts") or [])
            retrieved_ids = list(slot_state.get("last_retrieved_ids") or [])
        elif action == "clarify_metric":
            slot_state["plan"] = plan
            slot_state["awaiting_metric"] = True
            if plan.get("company") and not plan.get("user_confirmed"):
                slot_state["pending_confirmation"] = plan["company"]

        return {
            "status": action,
            "generation_mode": "p0lock",
            "final_payload": {
                "question": state["question"],
                "messages": [],
                "contexts": contexts,
                "retrieved_document_ids": retrieved_ids,
                "clarify_message": state.get("clarify_message"),
            },
            "slot_state": slot_state,
        }

    def run_turn(
        self,
        question: str,
        *,
        thread_id: str = "default",
        mode: str = "batch_eval",
        run_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """단일 질의 또는 멀티턴 스레드의 1턴을 실행하고 결과와 텔레메트리를 반환한다."""
        t0 = time.perf_counter()
        if mode == "batch_eval":
            mem = {"slot_state": {}, "turn_history": [], "turn_summaries": []}
        else:
            mem = self._get_thread_memory(thread_id)

        out = self.graph.invoke(
            {
                "question": question,
                "thread_id": thread_id,
                "mode": mode,
                "run_options": run_options or {},
                "slot_state": dict(mem["slot_state"]),
                "turn_history": list(mem["turn_history"]),
                "turn_summaries": list(mem["turn_summaries"]),
            }
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if mode != "batch_eval":
            mem["slot_state"] = out.get("slot_state") or mem["slot_state"]
            turn_no = len(mem["turn_history"]) + 1
            payload = out.get("final_payload") or {}
            mem["turn_history"].append(
                {
                    "turn": turn_no,
                    "question": question,
                    "standalone_query": out.get("standalone_query", question),
                    "contexts": payload.get("contexts", []),
                }
            )
            plan = out.get("routing_plan") or {}
            mem["turn_summaries"].append(
                {
                    "turn": turn_no,
                    "question": question[:80],
                    "company": plan.get("company"),
                    "action": plan.get("action"),
                    "doc_ids": [c["document_id"][:10] for c in payload.get("contexts", [])],
                }
            )

        telem = dict(out.get("telemetry") or {})
        telem["total_latency_ms"] = total_ms
        return {
            "question": question,
            "status": out.get("status", "ok"),
            "routing_plan": out.get("routing_plan"),
            "standalone_query": out.get("standalone_query", question),
            "extra_history_loaded": out.get("extra_history_loaded", []),
            "search_result": out.get("search_result"),
            "luna_stage_a": out.get("luna_stage_a"),
            "luna_stage_b": out.get("luna_stage_b"),
            "crag_action": out.get("crag_action"),
            "hop_count": out.get("hop_count", 0),
            "generation_mode": out.get("generation_mode", "b512g"),
            "final_payload": out.get("final_payload", {}),
            "telemetry": telem,
        }
