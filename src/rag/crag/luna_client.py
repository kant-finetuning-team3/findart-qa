"""OpenAI Responses API(gpt-6-luna) 기반 구조화 질의 재작성·발췌 선별·CRAG 판정 클라이언트."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_url(url: str) -> bool:
    """URL 호스트가 로컬 루프백(127.0.0.1/localhost/::1)인지 판별한다."""
    host = (urlparse(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


class StageAPlan(BaseModel):
    """멀티턴 후속 질의 재작성 및 온디맨드 이력 요청 스키마."""

    standalone_query: str = Field(description="검색기에 그대로 입력할 독립된 한국어 검색 질문")
    action: Literal["search", "redisplay", "history_expand", "clarify"] = Field(
        description="수행할 다음 동작"
    )
    history_turns_needed: list[int] = Field(
        default_factory=list,
        description="이전 대화가 꼭 필요할 때 불러올 1-based 턴 번호 목록",
    )
    company_hint: str | None = Field(
        default=None, description="문맥에서 확정·추정된 발행사명 또는 null"
    )
    search_hints: list[str] = Field(
        default_factory=list, description="계정명·부문·기간 등 추가 검색 단서"
    )
    clarify_message: str | None = Field(
        default=None, description="action이 clarify일 때 사용자에게 보낼 짧은 확인 질문"
    )


class SelectedDocSpec(BaseModel):
    """후보 문서 중 최종 답변 모델에 전달할 유효 문서 및 절·표 범위."""

    doc_id: str = Field(description="유지할 후보 문서의 document_id")
    keep_mode: Literal["full_focused", "sections_only"] = Field(
        description="full_focused는 질의 밀집 표보존 발췌, sections_only는 지정 절·표만 추출"
    )
    section_ids: list[int] = Field(
        default_factory=list, description="유지할 section_id 목록(빈 목록이면 자동 발췌)"
    )
    table_ids: list[int] = Field(
        default_factory=list, description="유지할 table_id 목록(빈 목록이면 자동 발췌)"
    )
    reason: str = Field(description="선택 또는 유지 사유 한 줄 요약")


class ExpandRequest(BaseModel):
    """근거가 부분 부족할 때 SQLite 구조 DB에 1-Hop 보강을 요청하는 명세."""

    doc_id: str = Field(description="보강 대상 문서 document_id")
    action: Literal[
        "expand_table_totals",
        "expand_footnotes",
        "expand_adjacent_section",
        "expand_full_doc",
    ] = Field(description="결정론적 구조 확장 연산")
    target_id: int | None = Field(
        default=None, description="대상 table_id 또는 section_id (미지정 시 null)"
    )


class StageBSelection(BaseModel):
    """후보 선별(Pruner/Selector), CRAG 충분성 판정 및 14B 추론 모드 결정 스키마."""

    selected_docs: list[SelectedDocSpec] = Field(
        default_factory=list,
        description="답변 모델에 전달할 1~3개 유효 문서 목록",
    )
    sufficiency: Literal[
        "sufficient",
        "need_struct_expand",
        "need_requery",
        "ambiguous_clarify",
        "insufficient",
    ] = Field(description="현재 후보 문맥의 근거 충분성 판정")
    expand_requests: list[ExpandRequest] = Field(
        default_factory=list,
        description="sufficiency가 need_struct_expand일 때 실행할 최대 1-Hop 구조 확장 목록",
    )
    rewritten_query: str | None = Field(
        default=None,
        description="sufficiency가 need_requery일 때 사용할 재검색 질의문",
    )
    generation_mode: Literal["p0lock", "b512g"] = Field(
        default="b512g",
        description="단순 단일 수치·사실 조회는 p0lock(저지연), 계산·비교·다중항목 나열은 b512g(고정확)",
    )
    clarify_message: str | None = Field(
        default=None,
        description="ambiguous_clarify일 때 사용자에게 되물을 짧은 문장",
    )


_STAGE_A_INSTRUCTIONS = (
    "당신은 FinDart 한국어 공시 QA 시스템의 멀티턴 질의 계획기입니다. "
    "직전 대화 슬롯(회사, 지표, 기간, 연결/별도, 턴 요약 목록)과 현재 사용자 질문을 읽고 "
    "독립된 검색 질문(standalone_query)과 다음 동작을 JSON으로 반환하세요. "
    "1) 단순 재표시 요청이면 action='redisplay'. "
    "2) 사용자가 '1턴', '아까', '이전 턴' 등을 언급하며 과거 턴의 원문·수치 비교를 요구하면 "
    "반드시 action='history_expand'와 함께 turn_summaries에서 해당하는 1-based 턴 번호를 history_turns_needed에 넣으세요. "
    "3) slot_state의 origin이 'catalog' 또는 'history'이고 company가 이미 추정되어 있으면 "
    "오타 보정(예: HNN→HMM)으로 간주하고 clarify로 막지 말고 action='search'로 검색 질의를 작성하세요. "
    "4) 원문에 없는 회사·연도를 임의로 지어내지 마세요."
)

_STAGE_B_SELECTOR_INSTRUCTIONS = (
    "당신은 FinDart 공시 RAG의 정밀 후보 선별기 겸 근거 충분성 판정기입니다. "
    "질문과 상위 후보 공시 문서들의 목차·표 스키마·발췌 미리보기를 보고: "
    "1) 질문의 실제 대상 회사·항목·기간과 일치하는 유효 문서 1~2개(최대 3개)를 selected_docs에 담고, "
    "필요 시 section_ids/table_ids를 지정해 불필요한 절 노이즈를 제거하세요. "
    "2) 근거가 이미 충분하면 sufficient, 같은 문서 내 합계행·각주·인접절·전문이 더 필요하면 need_struct_expand, "
    "후보들이 빗나가 다른 키워드/필터 완화 재검색이 필요하면 need_requery와 rewritten_query를 반환하세요. "
    "3) 배치 평가나 일반 주제 질의에서 회사명이 없더라도 본문 내용으로 답을 찾을 수 있으면 성급히 ambiguous_clarify로 막지 말고 가장 유력한 문서를 선택하세요. "
    "4) generation_mode는 단순 단일 수치·사실 조회면 p0lock, 비율 계산·증감 비교·다중 항목/표 나열·원인 서술이면 b512g로 설정하세요."
)

_STAGE_B_PRUNER_INSTRUCTIONS = (
    "당신은 FinDart 공시 RAG의 보수적 오검색 제거기(Negative Pruner) 겸 근거 판정기입니다. "
    "최종 답변 모델(14B)의 회수율 손실을 막기 위해, 정답 가능성이 조금이라도 있는 후보 문서는 버리지 말고 유지하세요. "
    "1) 명백히 다른 회사의 무관한 공시(타사 오검색)만 selected_docs에서 제외하고, 불확실하면 상위 2~3개 후보를 유지하세요. "
    "2) 문서 길이가 길고 정답이 특정 절/표에 집중된 것이 분명할 때만 section_ids/table_ids를 지정하고, 조금이라도 겹치면 full_focused를 유지하세요. "
    "3) 같은 표의 합계행·각주·인접절·전문 보강이 필요하면 need_struct_expand를, 전체 후보가 모두 빗나갔으면 need_requery를 반환하세요. "
    "4) generation_mode는 단순 단일 조회면 p0lock, 계산·비교·다중 항목/서술형이면 b512g로 설정하세요."
)


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class LunaClient:
    """OpenAI Responses API(gpt-6-luna) 호출, Structured Output 파싱 및 원자적 디스크 캐시."""

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        cache_dir: Path | None = None,
        max_output_tokens: int = 1200,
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
        self._client_lock = threading.Lock()
        self._transport = transport

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                import httpx
                from openai import OpenAI

                key = self._api_key or os.environ.get("OPENAI_API_KEY")
                if not key:
                    raise RuntimeError(
                        "OPENAI_API_KEY가 설정되지 않아 gpt-6-luna를 호출할 수 없습니다."
                    )
                client_kwargs: dict[str, Any] = {"api_key": key}
                resolved_base_url = self._base_url or os.environ.get("OPENAI_BASE_URL")
                if resolved_base_url:
                    resolved_base_url_str = str(resolved_base_url)
                    client_kwargs["base_url"] = resolved_base_url_str
                    if _is_loopback_url(resolved_base_url_str):
                        # 로컬 루프백 서버 호출은 시스템 HTTP_PROXY 영향을 받지 않도록 trust_env=False를 적용한다.
                        client_kwargs["http_client"] = httpx.Client(trust_env=False)
                self._client = OpenAI(**client_kwargs)
            return self._client

    def _cache_path(self, key_payload: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(_compact_json(key_payload).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _call_structured(
        self,
        *,
        stage: str,
        instructions: str,
        payload: dict[str, Any],
        schema_cls: type[BaseModel],
        reasoning_effort: str,
        use_cache: bool = True,
    ) -> tuple[BaseModel, dict[str, Any]]:
        """Responses API를 호출해 지정 Pydantic 스키마로 검증된 응답과 사용량/지연 메타를 반환한다."""
        try:
            from openai.lib._pydantic import to_strict_json_schema

            schema_dict = to_strict_json_schema(schema_cls)
        except Exception:
            schema_dict = schema_cls.model_json_schema()
            self._enforce_strict_schema(schema_dict)

        req_body = {
            "stage": stage,
            "model": self.model,
            "reasoning_effort": reasoning_effort,
            "instructions": instructions,
            "payload": payload,
            "schema": schema_dict,
            "max_output_tokens": self.max_output_tokens,
        }
        cache_file = self._cache_path(req_body) if use_cache else None
        if cache_file is not None and cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            parsed = schema_cls.model_validate(cached["parsed"])
            meta = {**cached["meta"], "cache_hit": True}
            return parsed, meta

        input_text = json.dumps(payload, ensure_ascii=False)
        t0 = time.perf_counter()
        if self._transport is not None:
            raw_json, usage = self._transport(
                model=self.model,
                reasoning_effort=reasoning_effort,
                instructions=instructions,
                input_text=input_text,
                schema_name=schema_cls.__name__,
                schema=schema_dict,
            )
        else:
            client = self._get_client()
            token_limit = (
                max(self.max_output_tokens, 2400)
                if reasoning_effort in {"medium", "high"}
                else self.max_output_tokens
            )
            kwargs: dict[str, Any] = {
                "model": self.model,
                "instructions": instructions,
                "input": input_text,
                "store": False,
                "max_output_tokens": token_limit,
                "prompt_cache_key": f"findart-{stage}-v1",
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": schema_cls.__name__,
                        "strict": True,
                        "schema": schema_dict,
                    }
                },
            }
            if reasoning_effort:
                kwargs["reasoning"] = {"effort": reasoning_effort}
            resp = client.responses.create(**kwargs)
            raw_json = resp.output_text
            # 추론 토큰 과다로 JSON이 잘린 경우 추론 강도를 한 단계 낮춰 1회 재시도한다.
            if getattr(resp, "status", "completed") != "completed" or not raw_json:
                if reasoning_effort in {"medium", "high"}:
                    kwargs["reasoning"] = {"effort": "low"}
                    kwargs["max_output_tokens"] = max(token_limit, 2400)
                    resp = client.responses.create(**kwargs)
                    raw_json = resp.output_text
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
        try:
            parsed = schema_cls.model_validate_json(
                raw_json if isinstance(raw_json, str) else json.dumps(raw_json)
            )
        except Exception:
            if self._transport is None and reasoning_effort != "none":
                # 비정상 절단 시 none 추론으로 1회 안전 재호출한다.
                return self._call_structured(
                    stage=stage,
                    instructions=instructions,
                    payload=payload,
                    schema_cls=schema_cls,
                    reasoning_effort="none",
                    use_cache=use_cache,
                )
            raise
        meta = {
            "model": self.model,
            "reasoning_effort": reasoning_effort,
            "latency_ms": elapsed_ms,
            "cache_hit": False,
            **usage,
        }
        if cache_file is not None:
            with TemporaryDirectory(dir=cache_file.parent, prefix=".luna-") as tmp:
                tmp_file = Path(tmp) / cache_file.name
                tmp_file.write_text(
                    json.dumps(
                        {"parsed": parsed.model_dump(), "meta": meta},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                tmp_file.replace(cache_file)
        return parsed, meta

    @staticmethod
    def _enforce_strict_schema(node: Any) -> None:
        """Pydantic 생성 JSON 스키마를 OpenAI strict mode 요구사항에 맞게 재귀 보정한다."""
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                props = node.get("properties") or {}
                node["required"] = list(props.keys())
            for val in node.values():
                LunaClient._enforce_strict_schema(val)
        elif isinstance(node, list):
            for item in node:
                LunaClient._enforce_strict_schema(item)

    def plan_multiturn(
        self,
        *,
        question: str,
        slot_state: dict[str, Any],
        turn_summaries: list[dict[str, Any]],
        reasoning_effort: str = "none",
    ) -> tuple[StageAPlan, dict[str, Any]]:
        """Stage A: 멀티턴 후속 질문의 독립 질의 재작성 및 온디맨드 이력 요청을 수행한다."""
        payload = {
            "current_question": question,
            "slot_state": slot_state,
            "turn_summaries": turn_summaries[-8:],
        }
        parsed, meta = self._call_structured(
            stage="stage_a_multiturn",
            instructions=_STAGE_A_INSTRUCTIONS,
            payload=payload,
            schema_cls=StageAPlan,
            reasoning_effort=reasoning_effort,
        )
        assert isinstance(parsed, StageAPlan)
        return parsed, meta

    def select_and_judge(
        self,
        *,
        question: str,
        candidates_preview: list[dict[str, Any]],
        strategy: str = "prune",
        mode: str = "batch_eval",
        reasoning_effort: str = "low",
        extra_history: list[dict[str, Any]] | None = None,
    ) -> tuple[StageBSelection, dict[str, Any]]:
        """Stage B: 후보 선별(prune 또는 select), CRAG 충분성 판정 및 추론 모드를 1회 호출로 결정한다."""
        instructions = (
            _STAGE_B_PRUNER_INSTRUCTIONS
            if strategy == "prune"
            else _STAGE_B_SELECTOR_INSTRUCTIONS
        )
        payload: dict[str, Any] = {
            "question": question,
            "eval_mode": mode,
            "candidates": candidates_preview,
        }
        if extra_history:
            payload["referenced_history_turns"] = extra_history
        parsed, meta = self._call_structured(
            stage=f"stage_b_{strategy}",
            instructions=instructions,
            payload=payload,
            schema_cls=StageBSelection,
            reasoning_effort=reasoning_effort,
        )
        assert isinstance(parsed, StageBSelection)
        return parsed, meta
