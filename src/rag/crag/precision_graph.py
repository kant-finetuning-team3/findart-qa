"""통제형 4종 도구 기반 Precision-Span LangGraph 워크플로 모듈(H5)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from src.evaluation import is_loopback_url
from src.rag.crag.hybrid_retriever import HybridContextualRetriever
from src.rag.crag.routing_v2 import route_query
from src.rag.crag.semantic_indexer import SemanticStructureDB
from src.rag.crag.span_assembler import (
    assemble_precision_payload,
    format_focused_numbered_preview,
)
from src.rag.crag.tools_v2 import (
    PrecisionToolExecutor,
    build_precision_tool_schemas,
)

_PRECISION_SYSTEM_INSTRUCTIONS = (
    "당신은 한국어 기업공시(FinDart) 정밀 근거 발췌 오케스트레이터입니다. "
    "목표는 후단 14B 답변 모델이 혼동하지 않도록 무관한 문서·절 노이즈는 제거하되, "
    "질문의 모든 항목(수치·기간·단위·조건·각주·설명)을 빠짐없이 답할 수 있는 정확한 1-based 원문 줄 범위(line_ranges)를 commit_evidence로 확정하는 것입니다.\n"
    "작업 규칙:\n"
    "1) 초기 입력에 Top-5 문서의 시맨틱 요약·표 목록과 Top-3 문서의 줄 번호 미리보기([Lxxx])가 제공됩니다.\n"
    "2) 미리보기 안에 질문의 모든 세부 항목(예: 복수 기간, 나열 항목, 이유/원인, 각주)이 온전히 보이면 "
    "추가 도구 호출 없이 즉시 commit_evidence를 호출하세요(Fast-Path).\n"
    "3) 다음 경우에는 성급히 commit_evidence 하지 말고 반드시 도구를 먼저 호출해 확인하세요:\n"
    "   - 미리보기가 표나 문단 중간에서 끝났거나 질문의 세부 항목 일부가 미리보기 바깥 줄에 있을 때 -> read_lines(doc_id, start_line, end_line)\n"
    "   - Rank 4~5 문서의 시맨틱 요약·표가 질문과 더 잘 맞아 보일 때 -> read_lines로 해당 표/절 확인\n"
    "   - 특정 기간·회사·주제에 맞는 다른 공시·표 위치를 찾을 때 -> query_struct_db 또는 search_hybrid\n"
    "   * 여러 구간을 읽을 때는 한 턴에 read_lines를 병렬 호출하세요.\n"
    "4) commit_evidence 작성 기준 (정밀도·회수율 균형):\n"
    "   - 표와 관련된 질문은 표 전체 또는 핵심 행+직전 단위줄+직후 각주·설명 문단까지 넉넉히(예: 시작~끝 줄 전체) 지정하세요. 한두 줄만 좁게 자르지 마세요.\n"
    "   - confidence='high' (1개 문서만 전달): 질문의 대상 회사와 고유 지표/사건이 단 1개 문서에서만 확실히 충족되고, 다른 후보 문서는 명백히 무관할 때만 사용하세요.\n"
    "   - confidence='medium' 또는 'low' (2~3개 문서 각각의 핵심 줄만 발췌): 질문에 회사명이 생략되었거나, 회계정책·일반 사업내용처럼 2~3개 후보 문서 모두 답이 될 수 있을 때는 절대 1개만 찍지 말고 유력한 2~3개 문서 각각의 핵심 line_ranges를 모두 담으세요.\n"
    "   - generation_mode는 단순 단일 수치·사실 조회면 'p0lock', 비율·증감 계산·비교·다중 항목 나열·원인 서술이면 'b512g'로 지정하세요."
)

# 서비스 모드 전용 비공시 잡담 판별 지침(batch_eval의 _PRECISION_SYSTEM_INSTRUCTIONS는 절대 불변)
_PRECISION_SERVICE_OUT_OF_SCOPE_ADDENDUM = (
    "\n5) 서비스 모드 전용 비공시 잡담 판별(out_of_scope):\n"
    "   - 질문이 기업 공시·재무·사업·지배구조와 무관한 일반 일상 대화나 잡담(예: 날씨, 식사, 코딩, 일반 상식, 농담 등)이면 "
    "추가 도구 호출 없이 즉시 commit_evidence(evidences=[], confidence='high', sufficiency='out_of_scope', "
    "generation_mode='p0lock', clarify_message='<친절한 한국어 공시 도우미 안내 문장>')를 호출하세요.\n"
    "   - 단, 특정 기업·공시·재무·경영 항목에 관한 질문인데 보유 문서에 근거가 없는 경우에는 "
    "절대 'out_of_scope'를 사용하지 말고 기존대로 sufficiency='insufficient'를 사용하세요."
)
_PRECISION_SERVICE_SYSTEM_INSTRUCTIONS = (
    _PRECISION_SYSTEM_INSTRUCTIONS + _PRECISION_SERVICE_OUT_OF_SCOPE_ADDENDUM
)
_DEFAULT_OUT_OF_SCOPE_MESSAGE = (
    "저는 한국 기업공시(DART) 분석 도우미 FinDart입니다. 공시나 재무 관련 질문에 답변해 드릴 수 있어요. "
    "확인하고 싶은 기업명과 공시 항목(예: 매출액, 영업이익, 배당 현황 등)을 알려주시면 원문을 찾아 안내해 드리겠습니다."
)

logger = logging.getLogger(__name__)

# 서버 경고 로그에서 인증 토큰이 평문으로 노출되지 않도록 마스킹하는 패턴
_SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+\S+|(?:hf_|sk-|pk-lf-|sk-lf-)[A-Za-z0-9_\-*]+)",
    re.IGNORECASE,
)


def _mask_secret_tokens(text: str, *, max_chars: int = 400) -> str:
    """예외 메시지에서 인증 토큰 패턴을 <REDACTED>로 마스킹하고 길이를 제한한다."""
    compact = " ".join((text or "").split())
    masked = _SECRET_TOKEN_RE.sub("<REDACTED>", compact)
    if len(masked) > max_chars:
        return masked[:max_chars].rstrip() + "…"
    return masked


def _compact_json(obj: Any) -> str:
    """캐시 해시 생성을 위해 공백 없이 정렬된 JSON 문자열을 반환한다."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class PrecisionState(TypedDict, total=False):
    """Precision-Span Tool-Assisted LangGraph 상태."""

    question: str
    thread_id: str
    mode: str
    run_options: dict[str, Any]
    slot_state: dict[str, Any]
    corpus_rev: int
    precomputed_plan: dict[str, Any] | None

    routing_plan: dict[str, Any]
    search_result: dict[str, Any]
    history: list[dict[str, Any]]
    step: int
    max_steps: int
    pending_tool_calls: list[dict[str, Any]]
    committed: dict[str, Any] | None
    fallback_triggered: bool

    status: str
    generation_mode: str
    final_payload: dict[str, Any]
    telemetry: dict[str, Any]


class PrecisionToolClient:
    """OpenAI Responses API(gpt-6-luna) Function Calling 및 단계별 원자 캐시 클라이언트."""

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        cache_dir: Path | None = None,
        max_output_tokens: int = 1400,
        api_key: str | None = None,
        base_url: str | None = None,
        transport: Any | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_output_tokens = int(max_output_tokens)
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        self._client = None
        self._lock = threading.Lock()
        self._transport = transport
        self.tools = build_precision_tool_schemas()
        self.service_tools = build_precision_tool_schemas(include_out_of_scope=True)

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                import httpx
                from openai import OpenAI

                key = self._api_key or os.environ.get("OPENAI_API_KEY")
                if not key:
                    raise RuntimeError("OPENAI_API_KEY가 필요합니다.")
                client_kwargs: dict[str, Any] = {"api_key": key}
                resolved_base_url = self._base_url
                if resolved_base_url:
                    resolved_base_url_str = str(resolved_base_url)
                    client_kwargs["base_url"] = resolved_base_url_str
                    if is_loopback_url(resolved_base_url_str):
                        # 로컬 루프백 서버 호출은 시스템 HTTP_PROXY 영향을 받지 않도록 우회한다.
                        client_kwargs["http_client"] = httpx.Client(trust_env=False)
                self._client = OpenAI(**client_kwargs)
            return self._client

    def call_step(
        self,
        *,
        history: list[dict[str, Any]],
        reasoning_effort: str,
        force_commit: bool = False,
        use_cache: bool = True,
        corpus_rev: int = 0,
        service_mode: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """단일 도구 추론 스텝을 호출해 출력 항목 목록과 지연·토큰 텔레메트리를 반환한다."""
        tool_choice: Any = (
            {"type": "function", "name": "commit_evidence"} if force_commit else "required"
        )
        token_limit = (
            max(self.max_output_tokens, 2400)
            if reasoning_effort in {"medium", "high"}
            else self.max_output_tokens
        )
        # service_mode=False(batch_eval)에서는 prec-v2 캐시 키·프롬프트·4종 도구 스키마를 100% 불변 유지한다.
        cache_version = "prec-v2-svc" if service_mode else "prec-v2"
        instructions = (
            _PRECISION_SERVICE_SYSTEM_INSTRUCTIONS
            if service_mode
            else _PRECISION_SYSTEM_INSTRUCTIONS
        )
        active_tools = self.service_tools if service_mode else self.tools
        prompt_cache_key = (
            "findart-precision-tools-svc-v1" if service_mode else "findart-precision-tools-v1"
        )
        req_sig = {
            "v": cache_version,
            "corpus_rev": int(corpus_rev),
            "model": self.model,
            "effort": reasoning_effort,
            "instructions": instructions,
            "history": history,
            "tool_choice": tool_choice,
            "tools": active_tools,
            "max_output_tokens": token_limit,
        }
        cache_file = None
        if use_cache and self.cache_dir is not None:
            digest = hashlib.sha256(_compact_json(req_sig).encode("utf-8")).hexdigest()
            cache_file = self.cache_dir / f"{digest}.json"
            if cache_file.is_file():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                return cached["output_items"], {**cached["meta"], "cache_hit": True}

        t0 = time.perf_counter()
        if self._transport is not None:
            output_items, usage = self._transport(
                history=history,
                reasoning_effort=reasoning_effort,
                force_commit=force_commit,
                tools=active_tools,
            )
        else:
            client = self._get_client()
            kwargs: dict[str, Any] = {
                "model": self.model,
                "instructions": instructions,
                "input": history,
                "tools": active_tools,
                "tool_choice": tool_choice,
                "parallel_tool_calls": not force_commit,
                "store": False,
                "max_output_tokens": token_limit,
                "prompt_cache_key": prompt_cache_key,
            }
            if reasoning_effort:
                kwargs["reasoning"] = {"effort": reasoning_effort}
            if reasoning_effort and reasoning_effort != "none":
                kwargs["include"] = ["reasoning.encrypted_content"]

            resp = client.responses.create(**kwargs)
            output_items = [item.model_dump(exclude_none=True) for item in (resp.output or ())]
            usage_obj = getattr(resp, "usage", None)
            usage = {
                "input_tokens": getattr(usage_obj, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage_obj, "output_tokens", 0) or 0,
                "reasoning_tokens": getattr(
                    getattr(usage_obj, "output_tokens_details", None),
                    "reasoning_tokens",
                    0,
                )
                or 0,
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        meta = {
            "model": self.model,
            "reasoning_effort": reasoning_effort,
            "latency_ms": elapsed_ms,
            "cache_hit": False,
            **usage,
        }
        if cache_file is not None:
            with TemporaryDirectory(dir=cache_file.parent, prefix=".prec-") as tmp:
                tmp_file = Path(tmp) / cache_file.name
                tmp_file.write_text(
                    json.dumps(
                        {"output_items": output_items, "meta": meta},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                tmp_file.replace(cache_file)
        return output_items, meta


class PrecisionSpanWorkflow:
    """통제형 4종 도구 기반 Precision-Span LangGraph 실행기(H5)."""

    def __init__(
        self,
        sem_db: SemanticStructureDB,
        retriever: HybridContextualRetriever,
        cfg: dict[str, Any],
        *,
        tool_client: PrecisionToolClient,
        corpus_rev: int = 0,
    ) -> None:
        self.sem_db = sem_db
        self.catalog = sem_db.catalog
        self.retriever = retriever
        self.cfg = cfg
        self.tool_client = tool_client
        self.corpus_rev = int(corpus_rev)
        self._executors: dict[str, PrecisionToolExecutor] = {}
        self._exec_lock = threading.Lock()
        self.graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        wf = StateGraph(PrecisionState)
        wf.add_node("route", self._node_route)
        wf.add_node("initial_search", self._node_initial_search)
        wf.add_node("orchestrate_step", self._node_orchestrate_step)
        wf.add_node("execute_tools", self._node_execute_tools)
        wf.add_node("assemble_span", self._node_assemble_span)
        wf.add_node("finalize_non_search", self._node_finalize_non_search)

        wf.set_entry_point("route")
        wf.add_conditional_edges(
            "route",
            self._after_route,
            {"non_search": "finalize_non_search", "search": "initial_search"},
        )
        wf.add_edge("initial_search", "orchestrate_step")
        wf.add_conditional_edges(
            "orchestrate_step",
            self._after_orchestrate,
            {"tools": "execute_tools", "assemble": "assemble_span"},
        )
        wf.add_edge("execute_tools", "orchestrate_step")
        wf.add_edge("assemble_span", END)
        wf.add_edge("finalize_non_search", END)
        return wf.compile()

    def _node_route(self, state: PrecisionState) -> dict[str, Any]:
        precomputed = state.get("precomputed_plan")
        if isinstance(precomputed, dict) and precomputed:
            plan = dict(precomputed)
        else:
            mode = state.get("mode", "batch_eval")
            plan = route_query(
                state["question"],
                state.get("slot_state") or {},
                self.catalog,
                self.cfg,
                mode=mode,
            )
        opts = state.get("run_options") or {}
        max_steps = max(1, min(int(opts.get("max_steps", 3)), 3))
        return {
            "routing_plan": plan,
            "step": 0,
            "max_steps": max_steps,
            "history": [],
            "pending_tool_calls": [],
            "committed": None,
            "fallback_triggered": False,
            "telemetry": {
                "steps": 0,
                "luna_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "luna_latency_ms": 0.0,
                "uncached_luna_latency_ms": 0.0,
                "tools_used": [],
            },
        }

    def _after_route(self, state: PrecisionState) -> str:
        action = state["routing_plan"]["action"]
        if action in {
            "general",
            "confirm",
            "redisplay",
            "zero_catalog",
            "clarify",
            "clarify_metric",
        }:
            return "non_search"
        return "search"

    def _node_initial_search(self, state: PrecisionState) -> dict[str, Any]:
        plan = state["routing_plan"]
        q = state["question"]
        opts = state.get("run_options") or {}
        preview_chars = int(opts.get("preview_chars", 1200))

        sr = self.retriever.search(
            q,
            company=plan.get("company"),
            doc_type=plan.get("doc_type"),
            top_k=5,
            use_company_filter=True,
        )
        executor = PrecisionToolExecutor(
            self.sem_db,
            self.retriever,
            initial_candidates=sr["candidates"],
            query=q,
            strict_company=plan.get("company") if plan.get("user_confirmed") else None,
            strict_doc_type=plan.get("doc_type"),
        )
        exec_key = f"{state.get('thread_id', 'default')}:{threading.get_ident()}"
        with self._exec_lock:
            self._executors[exec_key] = executor

        # 초기 Fast-Path 패킷: Top-5 시맨틱 카드 + Top-3 줄 번호 미리보기
        top_cards = []
        for rank, cand in enumerate(sr["candidates"], 1):
            card = self.sem_db.get_doc_card(cand.document_id)
            entry: dict[str, Any] = {
                "rank": rank,
                "bm25_rank": cand.bm25_rank,
                "dense_rank": cand.dense_rank,
                **card,
            }
            if rank <= 3:
                filing = self.catalog.filings_by_id[cand.document_id]
                entry["numbered_preview"] = format_focused_numbered_preview(
                    filing,
                    q,
                    cand.top_chunks,
                    max_chars=preview_chars,
                    idf_map=self.retriever.idf_map,
                )
            top_cards.append(entry)

        init_payload = {
            "question": q,
            "eval_mode": state.get("mode", "batch_eval"),
            "filter_company": sr["filter_company"],
            "initial_candidates": top_cards,
        }
        return {
            "search_result": sr,
            "history": [
                {
                    "role": "user",
                    "content": json.dumps(init_payload, ensure_ascii=False),
                }
            ],
        }

    def _resolve_step_effort(self, effort_policy: str, next_step: int) -> str:
        """스텝별 추론 강도 정책('none'|'low'|'tiered')을 해석한다."""
        if effort_policy == "tiered":
            return "none" if next_step == 1 else "low"
        return effort_policy

    def _node_orchestrate_step(self, state: PrecisionState) -> dict[str, Any]:
        opts = state.get("run_options") or {}
        next_step = int(state.get("step", 0)) + 1
        max_steps = int(state.get("max_steps", 3))
        force_commit = next_step >= max_steps
        effort_policy = str(opts.get("effort", "none"))
        effort = self._resolve_step_effort(effort_policy, next_step)

        history = list(state.get("history") or [])
        telem = dict(state.get("telemetry") or {})

        service_mode = state.get("mode", "batch_eval") == "service"
        try:
            output_items, meta = self.tool_client.call_step(
                history=history,
                reasoning_effort=effort,
                force_commit=force_commit,
                corpus_rev=int(state.get("corpus_rev", self.corpus_rev)),
                service_mode=service_mode,
            )
        except Exception as exc:
            # 운영자가 API 인증 오류·타임아웃 폴백을 즉시 인지할 수 있도록 토큰 마스킹 경고 로그를 남긴다.
            logger.warning(
                "H5 Luna 호출 실패로 검색 폴백 전환 (mode=%s, step=%d, error=%s): %s",
                state.get("mode", "batch_eval"),
                next_step,
                type(exc).__name__,
                _mask_secret_tokens(str(exc)),
            )
            telem["fallback_error"] = type(exc).__name__
            return {
                "step": next_step,
                "fallback_triggered": True,
                "pending_tool_calls": [],
                "telemetry": telem,
            }

        telem["steps"] = next_step
        telem["luna_calls"] = telem.get("luna_calls", 0) + 1
        telem["input_tokens"] = telem.get("input_tokens", 0) + meta.get("input_tokens", 0)
        telem["output_tokens"] = telem.get("output_tokens", 0) + meta.get("output_tokens", 0)
        telem["reasoning_tokens"] = telem.get("reasoning_tokens", 0) + meta.get(
            "reasoning_tokens", 0
        )
        telem["luna_latency_ms"] = round(
            telem.get("luna_latency_ms", 0.0) + meta.get("latency_ms", 0.0), 2
        )
        # 캐시 적중 여부와 무관하게 실제 API 호출 기준 지연시간도 누적 기록한다.
        telem["uncached_luna_latency_ms"] = round(
            telem.get("uncached_luna_latency_ms", 0.0) + meta.get("latency_ms", 0.0), 2
        )

        # Responses API 다음 턴 입력에 반환된 reasoning·function_call 항목을 보존한다.
        next_history = list(history)
        tool_calls: list[dict[str, Any]] = []
        committed: dict[str, Any] | None = None

        for item in output_items:
            item_type = item.get("type")
            if item_type in {"reasoning", "function_call"}:
                clean_item = {k: v for k, v in item.items() if k != "status"}
                next_history.append(clean_item)
            if item_type == "function_call":
                fname = item.get("name", "")
                raw_args = item.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    )
                except Exception:
                    parsed_args = {}
                if fname == "commit_evidence":
                    committed = parsed_args
                else:
                    tool_calls.append(
                        {
                            "call_id": item.get("call_id", ""),
                            "name": fname,
                            "args": parsed_args,
                        }
                    )

        if committed is not None:
            return {
                "step": next_step,
                "history": next_history,
                "committed": committed,
                "pending_tool_calls": [],
                "telemetry": telem,
            }

        if not tool_calls or force_commit:
            return {
                "step": next_step,
                "history": next_history,
                "fallback_triggered": True,
                "pending_tool_calls": [],
                "telemetry": telem,
            }

        return {
            "step": next_step,
            "history": next_history,
            "pending_tool_calls": tool_calls,
            "telemetry": telem,
        }

    def _after_orchestrate(self, state: PrecisionState) -> str:
        if state.get("committed") is not None or state.get("fallback_triggered"):
            return "assemble"
        if state.get("pending_tool_calls") and state.get("step", 0) < state.get("max_steps", 3):
            return "tools"
        return "assemble"

    def _node_execute_tools(self, state: PrecisionState) -> dict[str, Any]:
        exec_key = f"{state.get('thread_id', 'default')}:{threading.get_ident()}"
        with self._exec_lock:
            executor = self._executors[exec_key]

        next_history = list(state.get("history") or [])
        telem = dict(state.get("telemetry") or {})
        tools_used = list(telem.get("tools_used") or [])

        for tc in state.get("pending_tool_calls") or ():
            result = executor.execute(tc["name"], tc["args"])
            tools_used.append(tc["name"])
            next_history.append(
                {
                    "type": "function_call_output",
                    "call_id": tc["call_id"],
                    "output": json.dumps(result, ensure_ascii=False),
                }
            )
        telem["tools_used"] = tools_used
        return {
            "history": next_history,
            "pending_tool_calls": [],
            "telemetry": telem,
        }

    def _node_assemble_span(self, state: PrecisionState) -> dict[str, Any]:
        exec_key = f"{state.get('thread_id', 'default')}:{threading.get_ident()}"
        with self._exec_lock:
            executor = self._executors.pop(exec_key, None)

        sr = state["search_result"]
        all_ret_ids = (
            executor.all_retrieved_ids[:5] if executor is not None else sr["retrieved_document_ids"]
        )
        committed = state.get("committed")
        opts = state.get("run_options") or {}
        service_mode = state.get("mode", "batch_eval") == "service"
        span_policy = str(opts.get("span_policy", "balanced"))
        single_cap = int(opts.get("single_doc_max_chars", 3600))
        multi_total = int(opts.get("multi_doc_total_chars", 5400))
        multi_per = int(opts.get("multi_doc_per_doc_cap", 2600))

        evidences: list[dict[str, Any]] = []
        confidence = "medium"
        gen_mode = "b512g"

        if committed and not state.get("fallback_triggered"):
            confidence = str(committed.get("confidence") or "medium")
            gen_mode = str(committed.get("generation_mode") or "b512g")
            for ev in committed.get("evidences") or ():
                ranges = [
                    [int(r["start_line"]), int(r["end_line"])]
                    for r in (ev.get("line_ranges") or ())
                    if "start_line" in r and "end_line" in r
                ]
                evidences.append(
                    {
                        "doc_id": ev.get("doc_id"),
                        "line_ranges": ranges,
                        "reason": ev.get("reason", ""),
                    }
                )
            # 회사 미지정 + 검색 비합의 상태에서 복수 근거가 제출됐는데 high로 과신한 경우 medium으로 보정한다.
            if (
                confidence == "high"
                and len(evidences) >= 2
                and (sr.get("filter_company") is None or not sr.get("consensus_top1", False))
            ):
                confidence = "medium"

            # balanced 정책: Luna 1위 선택이 검색기 1순위와 불일치하거나(Rank 2~5 선택),
            # BM25-Dense 비합의 + 낮은 점수 격차(<0.08)일 때만 검색 1·2위 보조 후보를 유지한다.
            # 단, service 모드에서 확정 회사 필터와 일치하는 단일 문서가 high 확신도·sufficient·명시적 line_ranges로
            # 확정된 경우 불필요한 medium 다중 문서 강등을 방지해 단일 P0 문맥을 보존한다(batch_eval 불변).
            if span_policy == "balanced" and len(evidences) == 1 and sr["candidates"]:
                chosen_did = evidences[0].get("doc_id")
                top1_did = sr["candidates"][0].document_id
                confirmed_co = sr.get("filter_company")
                luna_high_single_ok = (
                    service_mode
                    and confidence == "high"
                    and committed.get("sufficiency") == "sufficient"
                    and bool(evidences[0].get("line_ranges"))
                    and bool(confirmed_co)
                    and chosen_did in self.catalog.filings_by_id
                    and confirmed_co in self.catalog.filings_by_id[chosen_did].company_set
                )
                strong_consensus = chosen_did == top1_did and (
                    sr.get("consensus_top1", False) or sr.get("bm25_margin_gap", 0.0) >= 0.08
                )
                if not strong_consensus and not luna_high_single_ok:
                    confidence = "medium"
                    for cand in sr["candidates"][:3]:
                        if cand.document_id == chosen_did:
                            continue
                        # 확정된 회사 필터가 있으면 타사 보조 문서를 절대 혼입하지 않는다.
                        if confirmed_co:
                            c_cos = self.catalog.filings_by_id[cand.document_id].company_set
                            if confirmed_co not in c_cos:
                                continue
                        evidences.append(
                            {
                                "doc_id": cand.document_id,
                                "line_ranges": [],
                                "reason": "검색 경합 보조 후보",
                            }
                        )
                        if len(evidences) >= 2:
                            break
            # 커밋된 문서가 최상위에 오도록 retrieved_document_ids를 보강한다.
            for ev in reversed(evidences):
                did = ev.get("doc_id")
                if did and did in self.catalog.filings_by_id:
                    if did in all_ret_ids:
                        all_ret_ids.remove(did)
                    all_ret_ids.insert(0, did)
            all_ret_ids = all_ret_ids[:5]

        # 서비스 모드에서 비공시 일반 잡담(out_of_scope)으로 판별되면 안내 응답으로 단락 처리한다.
        if (
            committed
            and not state.get("fallback_triggered")
            and committed.get("sufficiency") == "out_of_scope"
            and state.get("mode", "batch_eval") == "service"
        ):
            telem = dict(state.get("telemetry") or {})
            telem["confidence"] = str(committed.get("confidence") or "high")
            telem["committed_docs"] = 0
            telem["out_of_scope"] = True
            return {
                "status": "general",
                "generation_mode": "p0lock",
                "final_payload": {
                    "question": state["question"],
                    "messages": [],
                    "contexts": [],
                    "retrieved_document_ids": [],
                    "clarify_message": committed.get("clarify_message")
                    or _DEFAULT_OUT_OF_SCOPE_MESSAGE,
                },
                "telemetry": telem,
            }

        # 서비스 모드에서 근거 부족(insufficient) 판정 시 저관련 문서를 14B에 강제 주입하지 않고 기권한다.
        if (
            committed
            and committed.get("sufficiency") == "insufficient"
            and state.get("mode", "batch_eval") == "service"
            and bool(opts.get("abstain_on_insufficient", True))
        ):
            telem = dict(state.get("telemetry") or {})
            telem["confidence"] = "low"
            telem["committed_docs"] = 0
            telem["abstained"] = True
            return {
                "status": "abstain",
                "generation_mode": "p0lock",
                "final_payload": {
                    "question": state["question"],
                    "messages": [],
                    "contexts": [],
                    "retrieved_document_ids": all_ret_ids,
                    "clarify_message": committed.get("clarify_message")
                    or "보유한 공시 문서에서 질문에 직접 답할 수 있는 근거를 찾지 못했습니다.",
                },
                "telemetry": telem,
            }

        # 서비스 모드에서 모호성 되묻기 요청 시(배치 모드는 폴백 진행)
        if (
            committed
            and committed.get("sufficiency") == "ambiguous_clarify"
            and state.get("mode", "batch_eval") == "service"
            and state["routing_plan"].get("origin") not in {"catalog", "history"}
        ):
            return {
                "status": "clarify",
                "generation_mode": "p0lock",
                "final_payload": {
                    "question": state["question"],
                    "messages": [],
                    "contexts": [],
                    "retrieved_document_ids": all_ret_ids,
                    "clarify_message": committed.get("clarify_message"),
                },
            }

        fallback_cands = list(sr["candidates"])
        if executor is not None:
            for did, cand in executor.observed_docs.items():
                if cand is not None and did not in {c.document_id for c in fallback_cands}:
                    fallback_cands.append(cand)

        payload = assemble_precision_payload(
            evidences,
            self.catalog,
            state["question"],
            confidence=confidence,
            fallback_candidates=fallback_cands,
            retrieved_document_ids=all_ret_ids,
            idf_map=self.retriever.idf_map,
            single_doc_max_chars=single_cap,
            multi_doc_total_chars=multi_total,
            multi_doc_per_doc_cap=multi_per,
            span_policy=span_policy,
            service_mode=service_mode,
        )
        telem = dict(state.get("telemetry") or {})
        telem["confidence"] = confidence
        telem["committed_docs"] = len(payload["contexts"])
        return {
            "status": "ok",
            "generation_mode": gen_mode,
            "final_payload": payload,
            "telemetry": telem,
        }

    def _node_finalize_non_search(self, state: PrecisionState) -> dict[str, Any]:
        plan = state["routing_plan"]
        return {
            "status": plan["action"],
            "generation_mode": "p0lock",
            "final_payload": {
                "question": state["question"],
                "messages": [],
                "contexts": [],
                "retrieved_document_ids": [],
                "clarify_message": plan.get("reason"),
            },
        }

    def run_question(
        self,
        question: str,
        *,
        mode: str = "batch_eval",
        run_options: dict[str, Any] | None = None,
        thread_id: str = "batch",
        slot_state: dict[str, Any] | None = None,
        corpus_rev: int | None = None,
        precomputed_plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """단일 질문을 Precision-Span Tool-Assisted LangGraph로 실행한다."""
        t0 = time.perf_counter()
        resolved_opts = run_options or {}
        resolved_rev = int(
            corpus_rev
            if corpus_rev is not None
            else resolved_opts.get("corpus_rev", self.corpus_rev)
        )
        out = self.graph.invoke(
            {
                "question": question,
                "thread_id": thread_id,
                "mode": mode,
                "run_options": resolved_opts,
                "slot_state": slot_state or {},
                "corpus_rev": resolved_rev,
                "precomputed_plan": dict(precomputed_plan) if precomputed_plan else None,
            }
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        telem = dict(out.get("telemetry") or {})
        telem["total_latency_ms"] = total_ms
        return {
            "question": question,
            "status": out.get("status", "ok"),
            "routing_plan": out.get("routing_plan"),
            "search_result": out.get("search_result") or {},
            "generation_mode": out.get("generation_mode", "b512g"),
            "committed": out.get("committed"),
            "fallback_triggered": out.get("fallback_triggered", False),
            "final_payload": out.get("final_payload", {}),
            "telemetry": telem,
        }
