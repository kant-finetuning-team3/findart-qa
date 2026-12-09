"""방어적 OpenAI 호환 튜터 14B 스트리밍 클라이언트, 8192 컨텍스트 가드, 2-Stage Post-Think 및 결정론적 모의 공급자."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
import openai
from openai import AsyncOpenAI

from src.postthink import format_stage2_think_prefix, strip_think_tags
from src.service.config import ServiceSettings, ThinkingModeLiteral

logger = logging.getLogger(__name__)

_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"
_STREAM_FALLBACK_STATUS_CODES = frozenset({400, 404, 405, 422, 501})
_COLD_START_STATUS_CODES = frozenset({502, 503, 504})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_url(url: str) -> bool:
    """URL 호스트가 로컬 루프백(127.0.0.1/localhost/::1)인지 판별한다."""
    host = (urlparse(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS
_CONTEXT_SAFETY_MARGIN = 32
_MIN_CLAMPED_MAX_TOKENS = 128

_VLLM_MAX_CTX_RE = re.compile(r"maximum context length is (\d+) tokens", re.IGNORECASE)
_VLLM_INPUT_TOKS_RE = re.compile(
    r"(?:your request has|passed|resulted in)\s+(\d+)\s+(?:input\s+)?tokens",
    re.IGNORECASE,
)
_VLLM_MESSAGES_TOKS_RE = re.compile(r"\((\d+)\s+in the messages", re.IGNORECASE)
_SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+\S+|(?:hf_|sk-|pk-lf-|sk-lf-)[A-Za-z0-9_\-]+)",
    re.IGNORECASE,
)


def _summarize_upstream_detail(exc: Exception, *, max_chars: int = 500) -> str:
    """업스트림 예외에서 서버 로그·추적용 상세 사유를 추출하고 토큰 패턴을 마스킹한다."""
    raw = _extract_error_text(exc)
    compact = " ".join(raw.split())
    masked = _SECRET_TOKEN_RE.sub("<REDACTED>", compact)
    if len(masked) > max_chars:
        return masked[:max_chars].rstrip() + "…"
    return masked


class ModelCallError(RuntimeError):
    """튜터 14B 엔드포인트 호출 실패를 서비스 공통 규격으로 정규화한 예외."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "model_call_failed",
        status_code: int | None = None,
        retryable: bool = False,
        internal_detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.internal_detail = internal_detail


class SplitDelta(NamedTuple):
    """ThinkStreamSplitter가 단일 청크에서 분리한 추론(thinking)과 답변(delta) 조각."""

    thinking_delta: str
    delta: str


@dataclass(frozen=True)
class ContextOverflowInfo:
    """vLLM HTTP 400 컨텍스트 초과 오류에서 파싱한 최대 길이와 입력 토큰 수."""

    max_context_tokens: int
    input_tokens: int

    @property
    def available_tokens(self) -> int:
        """안전 여유(32 토큰)를 제외한 가용 출력 토큰 수를 반환한다."""
        return self.max_context_tokens - self.input_tokens - _CONTEXT_SAFETY_MARGIN


@dataclass(frozen=True)
class ModelDiscoveryResult:
    """엔드포인트 /v1/models 탐색 결과(모델 목록, 해석된 주 모델, Base 모델 가용 여부)."""

    available_models: tuple[str, ...]
    resolved_model: str
    base_model: str | None
    base_model_available: bool
    discovery_succeeded: bool
    error: str | None = None


def _extract_error_text(error_or_text: Exception | str) -> str:
    """예외 객체(OpenAI APIStatusError 등)나 문자열에서 오류 상세 문구를 모두 수집한다."""
    if isinstance(error_or_text, str):
        return error_or_text
    parts: list[str] = [str(error_or_text)]
    msg = getattr(error_or_text, "message", None)
    if isinstance(msg, str) and msg:
        parts.append(msg)
    body = getattr(error_or_text, "body", None)
    if isinstance(body, dict):
        err_inner = body.get("error")
        if isinstance(err_inner, dict) and isinstance(err_inner.get("message"), str):
            parts.append(err_inner["message"])
        elif isinstance(body.get("message"), str):
            parts.append(body["message"])
        parts.append(str(body))
    elif isinstance(body, str) and body:
        parts.append(body)
    resp = getattr(error_or_text, "response", None)
    if resp is not None:
        try:
            resp_text = getattr(resp, "text", None)
        except (AttributeError, UnicodeDecodeError, httpx.HTTPError):
            resp_text = None
        if isinstance(resp_text, str) and resp_text:
            parts.append(resp_text)
    return "\n".join(parts)


def parse_vllm_context_overflow(
    error_or_text: Exception | str,
) -> ContextOverflowInfo | None:
    """vLLM 컨텍스트 길이 초과 오류 문구에서 최대 컨텍스트와 입력 토큰 수를 파싱한다."""
    text = _extract_error_text(error_or_text)
    max_match = _VLLM_MAX_CTX_RE.search(text)
    if max_match is None:
        return None
    in_match = _VLLM_INPUT_TOKS_RE.search(text) or _VLLM_MESSAGES_TOKS_RE.search(text)
    if in_match is None:
        return None
    max_ctx = int(max_match.group(1))
    in_toks = int(in_match.group(1))
    if max_ctx <= 0 or in_toks <= 0:
        return None
    return ContextOverflowInfo(max_context_tokens=max_ctx, input_tokens=in_toks)


def _is_cold_start_error(exc: Exception) -> tuple[bool, int | None]:
    """HF Cold-Start 재시도 대상 오류(502/503/504 또는 일시 연결/타임아웃)인지 판별한다."""
    if isinstance(exc, openai.APIStatusError):
        code = int(exc.status_code)
        return code in _COLD_START_STATUS_CODES, code
    if isinstance(
        exc,
        (
            openai.APIConnectionError,
            openai.APITimeoutError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
        ),
    ):
        return True, None
    return False, None


def _pending_tag_prefix_len(text: str, tag: str) -> int:
    """문자열 말미가 대상 태그의 미완성 접두사와 일치하는 최대 길이를 반환한다."""
    lowered = text.lower()
    max_len = min(len(lowered), len(tag) - 1)
    for size in range(max_len, 0, -1):
        if lowered.endswith(tag[:size]):
            return size
    return 0


class ThinkStreamSplitter:
    """임의 청크 경계(1글자 분할 포함)에서 <think>...</think>를 태그 누출 없이 분리하는 상태 머신."""

    def __init__(self, *, strip_initial_post_think_newlines: bool = True) -> None:
        self._in_think = False
        self._closed_think = False
        self._buf = ""
        self._answer_emitted = False
        self._trim_after_think = False
        self._strip_initial_post_think_newlines = strip_initial_post_think_newlines

    @property
    def in_think(self) -> bool:
        """현재 스트림 위치가 <think> 블록 내부인지 반환한다."""
        return self._in_think

    @property
    def closed_think(self) -> bool:
        """스트림에서 닫는 </think> 태그를 한 번 이상 통과했는지 반환한다."""
        return self._closed_think

    def _emit_answer(self, target: list[str], text: str) -> None:
        """최종 답변 버퍼에 조각을 추가하며 직전 </think> 직후 선행 줄바꿈을 정리한다."""
        if not text:
            return
        if self._trim_after_think:
            text = text.lstrip("\r\n")
            if not text:
                return
            self._trim_after_think = False
        self._answer_emitted = True
        target.append(text)

    def feed(self, chunk: str) -> SplitDelta:
        """도착한 텍스트 청크를 처리해 즉시 안전하게 내보낼 thinking_delta와 delta를 반환한다."""
        if not chunk:
            return SplitDelta("", "")
        self._buf += chunk
        think_parts: list[str] = []
        ans_parts: list[str] = []

        while self._buf:
            lowered = self._buf.lower()
            if not self._in_think:
                idx = lowered.find(_OPEN_THINK)
                if idx != -1:
                    self._emit_answer(ans_parts, self._buf[:idx])
                    self._buf = self._buf[idx + len(_OPEN_THINK) :]
                    self._in_think = True
                    self._trim_after_think = False
                    continue
                keep = _pending_tag_prefix_len(self._buf, _OPEN_THINK)
                safe = self._buf[:-keep] if keep else self._buf
                self._buf = self._buf[-keep:] if keep else ""
                self._emit_answer(ans_parts, safe)
                break

            idx = lowered.find(_CLOSE_THINK)
            if idx != -1:
                if idx > 0:
                    think_parts.append(self._buf[:idx])
                self._buf = self._buf[idx + len(_CLOSE_THINK) :]
                self._in_think = False
                self._closed_think = True
                if self._strip_initial_post_think_newlines and not self._answer_emitted:
                    self._trim_after_think = True
                continue
            keep = _pending_tag_prefix_len(self._buf, _CLOSE_THINK)
            safe = self._buf[:-keep] if keep else self._buf
            self._buf = self._buf[-keep:] if keep else ""
            if safe:
                think_parts.append(safe)
            break

        return SplitDelta("".join(think_parts), "".join(ans_parts))

    def flush(self) -> SplitDelta:
        """스트림 종료 시 남은 버퍼를 현재 모드(추론/답변)에 맞게 안전하게 배출한다."""
        rem = self._buf
        self._buf = ""
        if not rem:
            return SplitDelta("", "")
        if self._in_think:
            return SplitDelta(rem, "")
        ans_parts: list[str] = []
        self._emit_answer(ans_parts, rem)
        return SplitDelta("", "".join(ans_parts))


@dataclass(frozen=True)
class LLMStreamChunk:
    """튜터 LLM 스트리밍 클라이언트가 오케스트레이터로 전달하는 정규화 이벤트 조각."""

    kind: Literal["thinking_delta", "delta", "usage", "status", "meta"]
    text: str = ""
    usage: dict[str, int] | None = None
    status: str | None = None
    metadata: dict[str, Any] | None = None


@runtime_checkable
class TutorLLMClient(Protocol):
    """튜터 14B 원격 클라이언트와 모의 공급자가 공유하는 비동기 스트리밍 프로토콜."""

    model_version: str
    provider_name: str

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        thinking_mode: ThinkingModeLiteral | None = None,
        generation_mode_hint: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """메시지 목록을 받아 thinking_delta/delta/usage/status/meta 조각을 비동기 스트리밍한다."""
        ...

    async def close(self) -> None:
        """클라이언트가 보유한 HTTP 연결 등의 자원을 정리한다."""
        ...


def _extract_usage_dict(usage_obj: Any) -> dict[str, int] | None:
    """OpenAI 응답의 usage 객체에서 입력·출력·전체 토큰 수를 추출한다."""
    if usage_obj is None:
        return None
    prompt_tokens = getattr(usage_obj, "prompt_tokens", None)
    completion_tokens = getattr(usage_obj, "completion_tokens", None)
    total_tokens = getattr(usage_obj, "total_tokens", None)
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None
    inp = int(prompt_tokens or 0)
    out = int(completion_tokens or 0)
    tot = int(total_tokens if total_tokens is not None else (inp + out))
    return {"input": inp, "output": out, "total": tot}


def _normalize_openai_error(exc: Exception) -> ModelCallError:
    """OpenAI SDK·httpx 예외를 사용자 안전 메시지와 서버 추적용 상세 사유로 분리 정규화한다."""
    if isinstance(exc, ModelCallError):
        return exc
    detail = _summarize_upstream_detail(exc)
    if isinstance(exc, openai.APITimeoutError):
        logger.warning("원격 LLM 응답 시간 초과: %s", detail)
        return ModelCallError(
            "답변 생성 시간이 초과되었습니다. 잠시 후 '다시 답변'을 눌러 다시 시도해 주세요.",
            code="timeout",
            status_code=None,
            retryable=True,
            internal_detail=detail,
        )
    if isinstance(exc, openai.APIConnectionError):
        logger.warning("원격 LLM 연결 실패: %s", detail)
        return ModelCallError(
            "답변 서버와 일시적으로 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.",
            code="connection_error",
            status_code=None,
            retryable=True,
            internal_detail=detail,
        )
    if isinstance(exc, openai.APIStatusError):
        status = int(exc.status_code)
        retryable = status in {429, 500, 502, 503, 504}
        if status == 429:
            code = "http_429"
            user_message = (
                "현재 요청이 몰려 답변 생성이 지연되고 있습니다. 잠시 후 다시 시도해 주세요."
            )
        elif status == 400 and parse_vllm_context_overflow(exc) is not None:
            code = "context_overflow"
            user_message = (
                "참고할 공시 내용이 너무 길어 답변을 생성하지 못했습니다. "
                "질문을 더 구체적으로 나누어 다시 질문해 주세요."
            )
        else:
            code = f"http_{status}"
            user_message = (
                "일시적인 서버 오류로 답변을 생성하지 못했습니다. "
                "잠시 후 '다시 답변'을 눌러 다시 시도해 주세요."
            )
        logger.warning(
            "원격 LLM HTTP 오류 (code=%s, status=%d): %s",
            code,
            status,
            detail,
        )
        return ModelCallError(
            user_message,
            code=code,
            status_code=status,
            retryable=retryable,
            internal_detail=detail,
        )
    if isinstance(exc, (openai.APIError, httpx.HTTPError)):
        logger.warning("원격 LLM 통신 오류: %s", detail)
        return ModelCallError(
            "답변 서버와의 통신 중 일시적인 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
            code="api_error",
            status_code=None,
            retryable=True,
            internal_detail=detail,
        )
    logger.warning("원격 LLM 호출 중 예기치 않은 오류: %s", detail)
    return ModelCallError(
        "일시적인 서버 오류로 답변을 생성하지 못했습니다. 잠시 후 '다시 답변'을 눌러 다시 시도해 주세요.",
        code="model_call_failed",
        status_code=None,
        retryable=False,
        internal_detail=detail,
    )


def _merge_extra_body(
    base: dict[str, Any],
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """중첩된 chat_template_kwargs를 보존하며 extra_body 딕셔너리를 안전하게 병합한다."""
    merged: dict[str, Any] = {}
    for key, val in base.items():
        merged[key] = dict(val) if isinstance(val, dict) else val
    if override:
        for key, val in override.items():
            if key == "chat_template_kwargs" and isinstance(val, dict):
                existing = merged.get("chat_template_kwargs")
                nested = dict(existing) if isinstance(existing, dict) else {}
                nested.update(val)
                merged["chat_template_kwargs"] = nested
            elif isinstance(val, dict):
                merged[key] = dict(val)
            else:
                merged[key] = val
    return merged


_TITLE_LINE_RE = re.compile(r"(?:\[후보 문서 \d+\]\s*)?문서 제목:\s*(.+)")
_QUESTION_TAIL_RE = re.compile(r"질문:\s*(.+)\Z", re.DOTALL)


def _trim_last_user_message(
    messages: list[dict[str, str]],
    *,
    max_ctx: int,
    in_toks: int,
    target_output_tokens: int,
) -> tuple[list[dict[str, str]], bool]:
    """컨텍스트 초과 시 마지막 user 메시지의 꼬리 문맥만 안전하게 축약하고 질문 부분은 보존한다."""
    copied = [dict(m) for m in messages]
    user_idx: int | None = None
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") == "user":
            user_idx = idx
            break
    if user_idx is None:
        return copied, False

    content = copied[user_idx].get("content", "")
    if len(content) < 80:
        return copied, False

    q_match = _QUESTION_TAIL_RE.search(content)
    if q_match is not None:
        context_part = content[: q_match.start()].rstrip()
        question_tail = content[q_match.start() :]
    else:
        context_part = content
        question_tail = ""

    if len(context_part) < 60:
        return copied, False

    target_in = max(256, max_ctx - target_output_tokens - 64)
    keep_ratio = max(0.25, min(0.85, target_in / max(1, in_toks)))
    excess_toks = max(256, in_toks - target_in)
    char_budget = max(200, len(context_part) - int(excess_toks * 3))
    keep_chars = min(int(len(context_part) * keep_ratio), char_budget)
    keep_chars = max(min(200, len(context_part) - 1), min(keep_chars, len(context_part) - 1))

    trimmed_body = (
        context_part[:keep_chars].rstrip()
        + "\n...(컨텍스트 길이 한도로 일부 문맥 생략)..."
    )
    copied[user_idx]["content"] = (
        f"{trimmed_body}\n\n{question_tail}" if question_tail else trimmed_body
    )
    return copied, True


@dataclass
class _StageState:
    """단일 LLM 호출 단계의 토큰 사용량·클램핑·재시도·수집 사고 텍스트를 추적하는 내부 상태."""

    effective_max_tokens: int
    effective_messages: list[dict[str, str]]
    clamped: bool = False
    cold_start_retries: int = 0
    usage: dict[str, int] | None = None
    think_parts: list[str] = field(default_factory=list)


class OpenAICompatTutorLLM:
    """AsyncOpenAI 기반 방어적 14B 스트리밍 클라이언트(8192 클램핑·Cold-Start 재시도·2-Stage Post-Think)."""

    provider_name = "openai_compat"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        base_model: str | None = "qwen3-14b-base",
        model_version: str | None = None,
        thinking_mode: ThinkingModeLiteral = "postthink_b512g",
        think_budget: int = 512,
        answer_budget: int = 768,
        max_model_len: int = 8192,
        cold_start_retries: int = 3,
        cold_start_base_delay_sec: float = 2.0,
        models_cache_ttl_sec: float = 300.0,
        timeout_sec: float = 180.0,
        max_concurrency: int = 2,
        default_max_tokens: int = 1024,
        default_temperature: float = 0.0,
        extra_body: dict[str, Any] | None = None,
        max_retries: int = 0,
        client: AsyncOpenAI | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if not base_url or not base_url.strip():
            raise ValueError("OpenAICompatTutorLLM에는 base_url이 필요합니다.")
        cleaned_api_key = (api_key or "").strip() if isinstance(api_key, str) else ""
        if not cleaned_api_key:
            raise ValueError(
                "OpenAICompatTutorLLM에는 비어 있지 않은 api_key(HF_CALL_TOKEN)가 필요합니다."
            )
        cleaned_model = (model or "").strip() if isinstance(model, str) else ""
        if not cleaned_model or cleaned_model.lower() == "auto":
            raise ValueError(
                "OpenAICompatTutorLLM에는 명시적 model ID가 필요합니다(공백 및 'auto' 금지)."
            )
        self.base_url = base_url.strip()
        self.api_key = cleaned_api_key
        self.model = cleaned_model
        self.base_model = (base_model or "").strip() or None
        self.model_version = model_version or self.model
        self.thinking_mode: ThinkingModeLiteral = thinking_mode
        self.think_budget = max(1, int(think_budget))
        self.answer_budget = max(1, int(answer_budget))
        self.max_model_len = max(256, int(max_model_len))
        self.cold_start_retries = max(0, int(cold_start_retries))
        self.cold_start_base_delay_sec = max(0.0, float(cold_start_base_delay_sec))
        self.models_cache_ttl_sec = max(0.0, float(models_cache_ttl_sec))
        self.timeout_sec = float(timeout_sec)
        self.max_concurrency = max(1, int(max_concurrency))
        self.default_max_tokens = max(1, int(default_max_tokens))
        self.default_temperature = float(default_temperature)
        self.extra_body: dict[str, Any] = _merge_extra_body(dict(extra_body or {}))
        self.max_retries = max(0, int(max_retries))
        self._sleep: Callable[[float], Awaitable[None]] = sleep_fn or asyncio.sleep

        self._injected_client = client
        self._client: AsyncOpenAI | None = client
        self._owned_http_client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._discovery_lock: asyncio.Lock | None = None
        self._discovery_lock_loop: asyncio.AbstractEventLoop | None = None
        self._discovery_cache: ModelDiscoveryResult | None = None
        self._discovery_expires_at: float = 0.0

    def _get_semaphore(self) -> asyncio.Semaphore:
        """현재 실행 중인 이벤트 루프에 바인딩된 동시성 제한 세마포어를 반환한다."""
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    def _get_discovery_lock(self) -> asyncio.Lock:
        """현재 이벤트 루프에 바인딩된 /v1/models 탐색 캐시 잠금을 반환한다."""
        loop = asyncio.get_running_loop()
        if self._discovery_lock is None or self._discovery_lock_loop is not loop:
            self._discovery_lock = asyncio.Lock()
            self._discovery_lock_loop = loop
        return self._discovery_lock

    def _get_client(self) -> AsyncOpenAI:
        """현재 이벤트 루프에서 안전하게 사용할 AsyncOpenAI 클라이언트를 반환한다."""
        if self._injected_client is not None:
            return self._injected_client
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            # 로컬 루프백 서버 호출은 시스템 HTTP_PROXY 영향을 받지 않도록 trust_env=False로 생성한다.
            http_client = (
                httpx.AsyncClient(timeout=self.timeout_sec, trust_env=False)
                if _is_loopback_url(self.base_url)
                else None
            )
            self._owned_http_client = http_client
            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_sec,
                max_retries=self.max_retries,
                http_client=http_client,
            )
            self._client_loop = loop
        return self._client

    async def discover_models(
        self,
        *,
        force_refresh: bool = False,
    ) -> ModelDiscoveryResult:
        """/v1/models를 캐시 탐색하여 헬스·CLI 점검 및 2-Stage용 base_model 가용 여부를 확인한다."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._discovery_cache is not None
            and now < self._discovery_expires_at
        ):
            return self._discovery_cache

        async with self._get_discovery_lock():
            now = time.monotonic()
            if (
                not force_refresh
                and self._discovery_cache is not None
                and now < self._discovery_expires_at
            ):
                return self._discovery_cache

            client = self._get_client()
            try:
                page = await client.models.list()
                raw_data = getattr(page, "data", None) or []
                model_ids = tuple(
                    str(item.id).strip()
                    for item in raw_data
                    if getattr(item, "id", None) and str(item.id).strip()
                )
            except Exception as exc:  # noqa: BLE001
                # /v1/models 조회 실패 시 명시된 모델 ID를 유지하며 일시 오류는 캐시하지 않는다.
                is_transient, _ = _is_cold_start_error(exc)
                fallback = ModelDiscoveryResult(
                    available_models=(),
                    resolved_model=self.model,
                    base_model=self.base_model,
                    base_model_available=False,
                    discovery_succeeded=False,
                    error=str(exc),
                )
                if not is_transient and self.models_cache_ttl_sec > 0.0:
                    self._discovery_cache = fallback
                    self._discovery_expires_at = time.monotonic() + self.models_cache_ttl_sec
                return fallback

            configured_base = self.base_model
            resolved_model = self.model
            base_available = bool(
                configured_base
                and configured_base in model_ids
                and configured_base != resolved_model
            )
            result = ModelDiscoveryResult(
                available_models=model_ids,
                resolved_model=resolved_model,
                base_model=configured_base,
                base_model_available=base_available,
                discovery_succeeded=True,
                error=None,
            )
            if self.models_cache_ttl_sec > 0.0:
                self._discovery_cache = result
                self._discovery_expires_at = time.monotonic() + self.models_cache_ttl_sec
            return result

    def _build_request_kwargs(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        stream: bool,
        max_tokens: int,
        temperature: float | None,
        extra_body: dict[str, Any] | None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Chat Completions API 호출 파라미터를 구성한다."""
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": (
                self.default_temperature if temperature is None else float(temperature)
            ),
            "max_tokens": int(max_tokens),
            "stream": stream,
        }
        if stop:
            kwargs["stop"] = list(stop)
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    async def _stream_single_stage(
        self,
        client: AsyncOpenAI,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float | None,
        extra_body: dict[str, Any] | None,
        stop: list[str] | None,
        stage_role: Literal["stage1_think", "stage2_answer", "single"],
        state: _StageState,
    ) -> AsyncIterator[LLMStreamChunk]:
        """단일 Chat Completions 호출에 vLLM 400 클램핑, Cold-Start 재시도, 비스트리밍 폴백을 적용한다."""
        cur_messages = [dict(m) for m in messages]
        state.effective_messages = cur_messages
        cur_max_tokens = max(1, int(max_tokens))
        state.effective_max_tokens = cur_max_tokens
        use_streaming = True
        trimmed_once = False
        context_retries = 0
        cold_retries = 0

        while True:
            kwargs = self._build_request_kwargs(
                cur_messages,
                model=model,
                stream=use_streaming,
                max_tokens=cur_max_tokens,
                temperature=temperature,
                extra_body=extra_body,
                stop=stop,
            )
            splitter = ThinkStreamSplitter()
            emitted_any = False
            stage_usage: dict[str, int] | None = None

            try:
                if use_streaming:
                    stream = await client.chat.completions.create(**kwargs)
                    try:
                        async for chunk in stream:
                            chunk_usage = _extract_usage_dict(getattr(chunk, "usage", None))
                            if chunk_usage is not None:
                                stage_usage = chunk_usage

                            choices = getattr(chunk, "choices", None) or []
                            if not choices:
                                continue
                            delta = getattr(choices[0], "delta", None)
                            if delta is None:
                                continue

                            reasoning = getattr(delta, "reasoning_content", None) or getattr(
                                delta, "reasoning", None
                            )
                            if isinstance(reasoning, str) and reasoning:
                                emitted_any = True
                                if stage_role == "stage1_think":
                                    state.think_parts.append(reasoning)
                                yield LLMStreamChunk(kind="thinking_delta", text=reasoning)

                            content = getattr(delta, "content", None)
                            if isinstance(content, str) and content:
                                if stage_role == "stage1_think":
                                    was_closed = splitter.closed_think
                                    split = splitter.feed(content)
                                    piece = split.thinking_delta + (
                                        "" if (was_closed or splitter.closed_think) else split.delta
                                    )
                                    if piece:
                                        emitted_any = True
                                        state.think_parts.append(piece)
                                        yield LLMStreamChunk(
                                            kind="thinking_delta", text=piece
                                        )
                                else:
                                    split = splitter.feed(content)
                                    if split.thinking_delta:
                                        emitted_any = True
                                        yield LLMStreamChunk(
                                            kind="thinking_delta", text=split.thinking_delta
                                        )
                                    if split.delta:
                                        emitted_any = True
                                        yield LLMStreamChunk(kind="delta", text=split.delta)
                    finally:
                        # 취소·중단 시에도 원격 HTTP 스트림 연결을 즉시 닫아 소켓 누수를 방지한다.
                        close_fn = getattr(stream, "close", None) or getattr(
                            stream, "aclose", None
                        )
                        if callable(close_fn):
                            try:
                                maybe_coro = close_fn()
                                if inspect.isawaitable(maybe_coro):
                                    await maybe_coro
                            except Exception as exc:  # noqa: BLE001
                                logger.debug("원격 LLM 스트림 종료 중 예외 무시: %s", exc)

                    tail = splitter.flush()
                    if stage_role == "stage1_think":
                        tail_piece = tail.thinking_delta + (
                            "" if splitter.closed_think else tail.delta
                        )
                        if tail_piece:
                            emitted_any = True
                            state.think_parts.append(tail_piece)
                            yield LLMStreamChunk(
                                kind="thinking_delta", text=tail_piece
                            )
                    else:
                        if tail.thinking_delta:
                            emitted_any = True
                            yield LLMStreamChunk(
                                kind="thinking_delta", text=tail.thinking_delta
                            )
                        if tail.delta:
                            emitted_any = True
                            yield LLMStreamChunk(kind="delta", text=tail.delta)

                    if not emitted_any and stage_role != "stage1_think":
                        use_streaming = False
                        continue
                    state.usage = stage_usage
                    return

                # 비스트리밍(stream=False) 폴백 경로
                resp = await client.chat.completions.create(**kwargs)
                choices = getattr(resp, "choices", None) or []
                if not choices:
                    logger.warning("원격 LLM 응답에 choices 항목이 비어 있습니다.")
                    raise ModelCallError(
                        "답변을 생성하지 못했습니다. 잠시 후 '다시 답변'을 눌러 다시 시도해 주세요.",
                        code="empty_response",
                        retryable=True,
                        internal_detail="empty_choices",
                    )
                msg = choices[0].message
                reasoning = getattr(msg, "reasoning_content", None) or getattr(
                    msg, "reasoning", None
                )
                if isinstance(reasoning, str) and reasoning:
                    if stage_role == "stage1_think":
                        state.think_parts.append(reasoning)
                    yield LLMStreamChunk(kind="thinking_delta", text=reasoning)

                content = getattr(msg, "content", None) or ""
                split = splitter.feed(content)
                tail = splitter.flush()
                if stage_role == "stage1_think":
                    full_think = split.thinking_delta + tail.thinking_delta
                    if not full_think and not splitter.closed_think:
                        full_think = split.delta + tail.delta
                    if full_think:
                        state.think_parts.append(full_think)
                        yield LLMStreamChunk(kind="thinking_delta", text=full_think)
                else:
                    full_think = split.thinking_delta + tail.thinking_delta
                    full_answer = split.delta + tail.delta
                    if full_think:
                        yield LLMStreamChunk(kind="thinking_delta", text=full_think)
                    if full_answer:
                        yield LLMStreamChunk(kind="delta", text=full_answer)

                state.usage = _extract_usage_dict(getattr(resp, "usage", None))
                return

            except openai.APIStatusError as exc:
                # 1) vLLM HTTP 400 컨텍스트 초과: 스트리밍 폴백이 아닌 클램핑/문맥 축약으로 복구한다.
                if not emitted_any and int(exc.status_code) == 400:
                    overflow = parse_vllm_context_overflow(exc)
                    if overflow is not None:
                        if context_retries >= 2:
                            raise _normalize_openai_error(exc) from exc
                        avail = overflow.available_tokens
                        if avail >= _MIN_CLAMPED_MAX_TOKENS:
                            clamped = min(cur_max_tokens, avail)
                            if clamped == cur_max_tokens:
                                clamped = max(_MIN_CLAMPED_MAX_TOKENS, avail - 1)
                            cur_max_tokens = clamped
                            state.clamped = True
                            state.effective_max_tokens = cur_max_tokens
                            context_retries += 1
                            continue
                        if trimmed_once:
                            raise _normalize_openai_error(exc) from exc
                        target_out = min(cur_max_tokens, 512)
                        trimmed_msgs, did_trim = _trim_last_user_message(
                            cur_messages,
                            max_ctx=overflow.max_context_tokens,
                            in_toks=overflow.input_tokens,
                            target_output_tokens=target_out,
                        )
                        if not did_trim:
                            raise _normalize_openai_error(exc) from exc
                        cur_messages = trimmed_msgs
                        state.effective_messages = cur_messages
                        cur_max_tokens = max(_MIN_CLAMPED_MAX_TOKENS, target_out)
                        state.clamped = True
                        state.effective_max_tokens = cur_max_tokens
                        trimmed_once = True
                        context_retries += 1
                        continue

                # 2) HF Cold-Start HTTP 502/503/504 지수 백오프 재시도
                is_cs, status_code = _is_cold_start_error(exc)
                if not emitted_any and is_cs and cold_retries < self.cold_start_retries:
                    cold_retries += 1
                    state.cold_start_retries += 1
                    delay = min(
                        30.0,
                        self.cold_start_base_delay_sec * (2 ** (cold_retries - 1)),
                    )
                    yield LLMStreamChunk(
                        kind="status",
                        status="warming_up",
                        text=(
                            f"추론 서버를 깨우고 있습니다… "
                            f"({cold_retries}/{self.cold_start_retries})"
                        ),
                        metadata={
                            "attempt": cold_retries,
                            "max_retries": self.cold_start_retries,
                            "retry_in_sec": delay,
                            "status_code": status_code,
                        },
                    )
                    await self._sleep(delay)
                    continue

                # 3) 스트리밍 미지원 상태 코드에 한해 stream=False로 1회 폴백한다.
                if (
                    not emitted_any
                    and use_streaming
                    and int(exc.status_code) in _STREAM_FALLBACK_STATUS_CODES
                ):
                    use_streaming = False
                    continue

                raise _normalize_openai_error(exc) from exc

            except Exception as exc:
                is_cs, status_code = _is_cold_start_error(exc)
                if not emitted_any and is_cs and cold_retries < self.cold_start_retries:
                    cold_retries += 1
                    state.cold_start_retries += 1
                    delay = min(
                        30.0,
                        self.cold_start_base_delay_sec * (2 ** (cold_retries - 1)),
                    )
                    yield LLMStreamChunk(
                        kind="status",
                        status="warming_up",
                        text=(
                            f"추론 서버를 깨우고 있습니다… "
                            f"({cold_retries}/{self.cold_start_retries})"
                        ),
                        metadata={
                            "attempt": cold_retries,
                            "max_retries": self.cold_start_retries,
                            "retry_in_sec": delay,
                            "status_code": status_code,
                        },
                    )
                    await self._sleep(delay)
                    continue
                raise _normalize_openai_error(exc) from exc

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        thinking_mode: ThinkingModeLiteral | None = None,
        generation_mode_hint: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """2-Stage Post-Think 또는 단일 모델 추론을 자동 판별하여 토큰·상태·메타를 스트리밍한다."""
        async with self._get_semaphore():
            client = self._get_client()
            explicit_mode_override = thinking_mode is not None
            requested_mode: ThinkingModeLiteral = thinking_mode or self.thinking_mode

            needs_discovery = requested_mode in {
                "postthink_b512g",
                "adaptive_postthink",
            }
            resolved_model = self.model
            if needs_discovery:
                discovery = await self.discover_models()
                base_model = discovery.base_model
                base_available = discovery.base_model_available
            else:
                base_model = self.base_model
                base_available = False

            # adaptive_postthink는 라우터 힌트가 p0lock이면 직답으로 단축하고 그 외에는 2-Stage를 시도한다.
            effective_plan = requested_mode
            if requested_mode == "adaptive_postthink":
                effective_plan = (
                    "p0lock" if generation_mode_hint == "p0lock" else "postthink_b512g"
                )

            # 2-Stage Post-Think 실행 경로 (Multi-LoRA에서 base_model 가용 시)
            if effective_plan == "postthink_b512g" and base_available and base_model:
                yield LLMStreamChunk(
                    kind="status",
                    status="thinking",
                    text="공시 근거를 검산하고 있습니다…",
                )
                s1_extra = _merge_extra_body(
                    self.extra_body,
                    _merge_extra_body(
                        dict(extra_body or {}),
                        {"chat_template_kwargs": {"enable_thinking": True}},
                    ),
                )
                s1_state = _StageState(
                    effective_max_tokens=self.think_budget,
                    effective_messages=[dict(m) for m in messages],
                )
                async with aclosing(
                    self._stream_single_stage(
                        client,
                        model=base_model,
                        messages=messages,
                        max_tokens=self.think_budget,
                        temperature=temperature,
                        extra_body=s1_extra,
                        stop=["</think>"],
                        stage_role="stage1_think",
                        state=s1_state,
                    )
                ) as s1_stream:
                    async for chunk in s1_stream:
                        yield chunk

                think_body = strip_think_tags("".join(s1_state.think_parts))
                assistant_prefix = format_stage2_think_prefix(think_body)
                s2_messages = [
                    *s1_state.effective_messages,
                    {"role": "assistant", "content": assistant_prefix},
                ]
                s2_max_tokens = (
                    self.answer_budget if max_tokens is None else max(1, int(max_tokens))
                )
                s2_extra = _merge_extra_body(
                    self.extra_body,
                    _merge_extra_body(
                        dict(extra_body or {}),
                        {
                            "continue_final_message": True,
                            "add_generation_prompt": False,
                        },
                    ),
                )
                s2_state = _StageState(
                    effective_max_tokens=s2_max_tokens,
                    effective_messages=s2_messages,
                )
                async with aclosing(
                    self._stream_single_stage(
                        client,
                        model=resolved_model,
                        messages=s2_messages,
                        max_tokens=s2_max_tokens,
                        temperature=temperature,
                        extra_body=s2_extra,
                        stop=None,
                        stage_role="stage2_answer",
                        state=s2_state,
                    )
                ) as s2_stream:
                    async for chunk in s2_stream:
                        yield chunk

                think_tokens = (s1_state.usage or {}).get("output", 0)
                answer_tokens = (s2_state.usage or {}).get("output", 0)
                if s1_state.usage is not None or s2_state.usage is not None:
                    total_in = (s1_state.usage or {}).get("input", 0) + (
                        s2_state.usage or {}
                    ).get("input", 0)
                    total_out = think_tokens + answer_tokens
                    total_all = (s1_state.usage or {}).get("total", 0) + (
                        s2_state.usage or {}
                    ).get("total", 0)
                    if total_all == 0 and (total_in + total_out) > 0:
                        total_all = total_in + total_out
                    yield LLMStreamChunk(
                        kind="usage",
                        usage={
                            "input": total_in,
                            "output": total_out,
                            "total": total_all,
                        },
                    )

                yield LLMStreamChunk(
                    kind="meta",
                    metadata={
                        "thinking_mode_requested": requested_mode,
                        "effective_thinking_mode": "postthink_b512g",
                        "thinking_fallback_reason": None,
                        "max_tokens_clamped": s1_state.clamped or s2_state.clamped,
                        "effective_max_tokens": s2_state.effective_max_tokens,
                        "cold_start_retries": (
                            s1_state.cold_start_retries + s2_state.cold_start_retries
                        ),
                        "resolved_model": resolved_model,
                        "think_tokens": think_tokens,
                        "answer_tokens": answer_tokens,
                    },
                )
                return

            # 단일 단계 실행 경로 (postthink 폴백, b512g, p0lock, endpoint_default)
            fallback_reason: str | None = None
            mode_enable_thinking: bool | None = None
            if effective_plan == "postthink_b512g":
                effective_mode = "b512g_fallback"
                fallback_reason = "base_model_unavailable"
                mode_enable_thinking = True
            elif effective_plan == "b512g":
                effective_mode = "b512g"
                mode_enable_thinking = True
            elif effective_plan == "p0lock":
                effective_mode = "p0lock"
                mode_enable_thinking = False
            else:
                effective_mode = "endpoint_default"
                mode_enable_thinking = None

            single_extra = _merge_extra_body(self.extra_body, extra_body)
            if mode_enable_thinking is not None:
                ctk_existing = single_extra.get("chat_template_kwargs")
                has_explicit_setting = isinstance(ctk_existing, dict) and (
                    "enable_thinking" in ctk_existing
                )
                if explicit_mode_override or not has_explicit_setting:
                    nested_ctk = dict(ctk_existing) if isinstance(ctk_existing, dict) else {}
                    nested_ctk["enable_thinking"] = mode_enable_thinking
                    single_extra["chat_template_kwargs"] = nested_ctk

            if mode_enable_thinking:
                yield LLMStreamChunk(
                    kind="status",
                    status="thinking",
                    text="공시 근거를 검산하고 있습니다…",
                )

            req_max_tokens = (
                self.default_max_tokens if max_tokens is None else max(1, int(max_tokens))
            )
            single_state = _StageState(
                effective_max_tokens=req_max_tokens,
                effective_messages=[dict(m) for m in messages],
            )
            async with aclosing(
                self._stream_single_stage(
                    client,
                    model=resolved_model,
                    messages=messages,
                    max_tokens=req_max_tokens,
                    temperature=temperature,
                    extra_body=single_extra or None,
                    stop=None,
                    stage_role="single",
                    state=single_state,
                )
            ) as single_stream:
                async for chunk in single_stream:
                    yield chunk

            if single_state.usage is not None:
                yield LLMStreamChunk(kind="usage", usage=single_state.usage)

            out_tokens = (single_state.usage or {}).get("output", 0)
            yield LLMStreamChunk(
                kind="meta",
                metadata={
                    "thinking_mode_requested": requested_mode,
                    "effective_thinking_mode": effective_mode,
                    "thinking_fallback_reason": fallback_reason,
                    "max_tokens_clamped": single_state.clamped,
                    "effective_max_tokens": single_state.effective_max_tokens,
                    "cold_start_retries": single_state.cold_start_retries,
                    "resolved_model": resolved_model,
                    "think_tokens": 0,
                    "answer_tokens": out_tokens,
                },
            )

    async def close(self) -> None:
        """내부 AsyncOpenAI 및 httpx 클라이언트를 안전하게 종료한다."""
        if self._injected_client is not None:
            return
        http_client = self._owned_http_client
        self._owned_http_client = None
        if self._client is not None:
            client = self._client
            self._client = None
            self._client_loop = None
            try:
                await client.close()
            except RuntimeError:
                # 이미 종료된 이전 이벤트 루프에 묶인 클라이언트는 조용히 정리한다.
                pass
        if http_client is not None and not http_client.is_closed:
            try:
                await http_client.aclose()
            except RuntimeError:
                # 이미 종료된 이전 이벤트 루프의 전송 자원은 조용히 정리한다.
                pass


class DeterministicMockTutorLLM:
    """오프라인 및 엔드포인트 확정 전 시연·회귀 검증용 근거 기반 결정론적 스트리밍 모의 공급자."""

    provider_name = "mock"

    def __init__(
        self,
        *,
        model_version: str = "mock-grounded-v1",
        emit_thinking: bool = False,
        thinking_mode: ThinkingModeLiteral = "postthink_b512g",
        default_max_tokens: int = 1024,
        think_budget: int = 512,
        answer_budget: int = 768,
        chunk_size: int = 18,
        chunk_delay_sec: float = 0.0,
    ) -> None:
        self.model_version = model_version
        self.emit_thinking = emit_thinking
        self.thinking_mode: ThinkingModeLiteral = thinking_mode
        self.default_max_tokens = max(1, int(default_max_tokens))
        self.think_budget = max(1, int(think_budget))
        self.answer_budget = max(1, int(answer_budget))
        self.chunk_size = max(1, int(chunk_size))
        self.chunk_delay_sec = max(0.0, float(chunk_delay_sec))

    @staticmethod
    def _extract_grounded_parts(
        messages: list[dict[str, str]],
    ) -> tuple[str, list[str], list[str]]:
        """프롬프트 메시지에서 질문, 검색된 문서 제목, 핵심 근거 줄을 추출한다."""
        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = msg.get("content", "")
                break

        q_match = _QUESTION_TAIL_RE.search(user_text)
        question = q_match.group(1).strip() if q_match else user_text.strip()[:120]
        body = user_text[: q_match.start()].strip() if q_match else user_text

        titles = [m.group(1).strip() for m in _TITLE_LINE_RE.finditer(body)]
        q_terms = [tok for tok in re.findall(r"[가-힣A-Za-z0-9]{2,}", question)]

        candidate_lines: list[str] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("다음은 질문과 관련해"):
                continue
            if line.startswith(("[후보 문서", "문서 제목:")):
                continue
            if re.fullmatch(r"\|[\s\-:|]+\|?", line):
                continue
            candidate_lines.append(line)

        scored = sorted(
            candidate_lines,
            key=lambda ln: (
                sum(1 for term in q_terms if term.lower() in ln.lower()),
                1 if re.search(r"\d", ln) else 0,
            ),
            reverse=True,
        )
        evidence_lines = scored[:3]
        return question, titles, evidence_lines

    def _compose_raw_response(
        self,
        messages: list[dict[str, str]],
        *,
        include_think: bool,
    ) -> tuple[str, str]:
        """검색 문맥에 근거한 결정론적 한국어 답변과 선택적 사고 본문을 생성한다."""
        question, titles, evidence_lines = self._extract_grounded_parts(messages)
        primary_title = titles[0] if titles else "검색된 공시 문서"
        lines: list[str] = [f"**{primary_title}** 기준으로 확인한 핵심 내용입니다."]
        if evidence_lines:
            for item in evidence_lines:
                lines.append(f"- {item}")
        else:
            lines.append("제공된 공시 지문에서 일치하는 세부 수치를 찾지 못했습니다.")
        answer = "\n".join(lines)

        if include_think:
            think = (
                f"질문 '{question[:60]}'에 대해 '{primary_title}'의 관련 표와 본문 줄 "
                f"{len(evidence_lines)}건을 대조해 답변을 구성했습니다."
            )
            return think, f"<think>{think}</think>\n\n{answer}"
        return "", answer

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        thinking_mode: ThinkingModeLiteral | None = None,
        generation_mode_hint: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """결정론적 근거 답변을 ThinkStreamSplitter로 통과시켜 다중 청크 스트리밍한다."""
        _ = (temperature, extra_body)
        requested_mode: ThinkingModeLiteral = thinking_mode or self.thinking_mode
        if requested_mode == "adaptive_postthink":
            effective_mode = (
                "p0lock" if generation_mode_hint == "p0lock" else "postthink_b512g"
            )
        else:
            effective_mode = requested_mode

        if thinking_mode is not None:
            include_think = effective_mode in {"postthink_b512g", "b512g"} or (
                effective_mode == "endpoint_default" and self.emit_thinking
            )
        else:
            include_think = self.emit_thinking and effective_mode != "p0lock"

        if include_think:
            yield LLMStreamChunk(
                kind="status",
                status="thinking",
                text="공시 근거를 검산하고 있습니다…",
            )

        think_text, raw = self._compose_raw_response(messages, include_think=include_think)
        splitter = ThinkStreamSplitter()

        for pos in range(0, len(raw), self.chunk_size):
            piece = raw[pos : pos + self.chunk_size]
            split = splitter.feed(piece)
            if split.thinking_delta:
                yield LLMStreamChunk(kind="thinking_delta", text=split.thinking_delta)
            if split.delta:
                yield LLMStreamChunk(kind="delta", text=split.delta)
            if self.chunk_delay_sec > 0.0:
                await asyncio.sleep(self.chunk_delay_sec)

        tail = splitter.flush()
        if tail.thinking_delta:
            yield LLMStreamChunk(kind="thinking_delta", text=tail.thinking_delta)
        if tail.delta:
            yield LLMStreamChunk(kind="delta", text=tail.delta)

        input_est = max(1, sum(len(m.get("content", "")) for m in messages) // 4)
        think_est = max(1, len(think_text) // 4) if think_text else 0
        output_est = max(1, len(raw) // 4)
        answer_est = max(1, output_est - think_est)
        yield LLMStreamChunk(
            kind="usage",
            usage={
                "input": input_est,
                "output": output_est,
                "total": input_est + output_est,
            },
        )
        effective_max_tokens = (
            int(max_tokens)
            if max_tokens is not None
            else (
                self.answer_budget
                if effective_mode == "postthink_b512g"
                else self.default_max_tokens
            )
        )
        yield LLMStreamChunk(
            kind="meta",
            metadata={
                "thinking_mode_requested": requested_mode,
                "effective_thinking_mode": effective_mode,
                "thinking_fallback_reason": None,
                "max_tokens_clamped": False,
                "effective_max_tokens": effective_max_tokens,
                "cold_start_retries": 0,
                "resolved_model": self.model_version,
                "think_tokens": think_est,
                "answer_tokens": answer_est,
            },
        )

    async def close(self) -> None:
        """모의 공급자는 해제할 외부 자원이 없다."""
        return


def build_tutor_llm(
    settings: ServiceSettings,
    *,
    client: AsyncOpenAI | None = None,
    emit_mock_thinking: bool = False,
) -> TutorLLMClient:
    """ServiceSettings에 따라 OpenAICompatTutorLLM 또는 DeterministicMockTutorLLM을 생성한다."""
    if settings.tutor_llm_provider == "openai_compat":
        if not settings.tutor_llm_base_url:
            raise ValueError(
                "llm.provider='openai_compat' 설정에는 tutor_llm_base_url이 필요합니다."
            )
        return OpenAICompatTutorLLM(
            base_url=settings.tutor_llm_base_url,
            api_key=settings.secrets.get_hf_call_token() or "",
            model=settings.tutor_llm_model,
            base_model=settings.tutor_llm_base_model,
            model_version=settings.tutor_llm_model_version,
            thinking_mode=settings.tutor_llm_thinking_mode,
            think_budget=settings.tutor_llm_think_budget,
            answer_budget=settings.tutor_llm_answer_budget,
            max_model_len=settings.tutor_llm_max_model_len,
            cold_start_retries=settings.tutor_llm_cold_start_retries,
            timeout_sec=settings.tutor_llm_timeout_sec,
            max_concurrency=settings.tutor_llm_max_concurrency,
            default_max_tokens=settings.tutor_llm_max_tokens,
            default_temperature=settings.tutor_llm_temperature,
            extra_body=settings.parsed_tutor_extra_body(),
            client=client,
        )
    return DeterministicMockTutorLLM(
        model_version=settings.tutor_llm_model_version,
        emit_thinking=emit_mock_thinking,
        thinking_mode=settings.tutor_llm_thinking_mode,
        default_max_tokens=settings.tutor_llm_max_tokens,
        think_budget=settings.tutor_llm_think_budget,
        answer_budget=settings.tutor_llm_answer_budget,
    )
