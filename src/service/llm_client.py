"""방어적 OpenAI 호환 튜터 14B 스트리밍 클라이언트, <think> 분할기 및 결정론적 모의 공급자."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable

import httpx
import openai
from openai import AsyncOpenAI

from src.service.config import ServiceSettings

_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"
_STREAM_FALLBACK_STATUS_CODES = frozenset({400, 404, 405, 422, 501})


class ModelCallError(RuntimeError):
    """튜터 14B 엔드포인트 호출 실패를 서비스 공통 규격으로 정규화한 예외."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "model_call_failed",
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


class SplitDelta(NamedTuple):
    """ThinkStreamSplitter가 단일 청크에서 분리한 추론(thinking)과 답변(delta) 조각."""

    thinking_delta: str
    delta: str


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
        self._buf = ""
        self._answer_emitted = False
        self._trim_after_think = False
        self._strip_initial_post_think_newlines = strip_initial_post_think_newlines

    @property
    def in_think(self) -> bool:
        """현재 스트림 위치가 <think> 블록 내부인지 반환한다."""
        return self._in_think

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

    kind: Literal["thinking_delta", "delta", "usage"]
    text: str = ""
    usage: dict[str, int] | None = None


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
    ) -> AsyncIterator[LLMStreamChunk]:
        """메시지 목록을 받아 thinking_delta/delta/usage 조각을 비동기 스트리밍한다."""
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
    """OpenAI SDK 및 httpx 예외를 일관된 ModelCallError로 변환한다."""
    if isinstance(exc, ModelCallError):
        return exc
    if isinstance(exc, openai.APITimeoutError):
        return ModelCallError(
            f"튜터 모델 응답 시간이 초과되었습니다: {exc}",
            code="timeout",
            status_code=None,
            retryable=True,
        )
    if isinstance(exc, openai.APIConnectionError):
        return ModelCallError(
            f"튜터 모델 엔드포인트 연결에 실패했습니다: {exc}",
            code="connection_error",
            status_code=None,
            retryable=True,
        )
    if isinstance(exc, openai.APIStatusError):
        status = int(exc.status_code)
        retryable = status in {429, 500, 502, 503, 504}
        return ModelCallError(
            f"튜터 모델 엔드포인트가 HTTP {status} 오류를 반환했습니다.",
            code=f"http_{status}",
            status_code=status,
            retryable=retryable,
        )
    if isinstance(exc, (openai.APIError, httpx.HTTPError)):
        return ModelCallError(
            f"튜터 모델 호출 중 통신 오류가 발생했습니다: {exc}",
            code="api_error",
            status_code=None,
            retryable=True,
        )
    return ModelCallError(
        f"튜터 모델 호출 중 예기치 않은 오류가 발생했습니다: {exc}",
        code="model_call_failed",
        status_code=None,
        retryable=False,
    )


class OpenAICompatTutorLLM:
    """AsyncOpenAI 기반 방어적 14B 스트리밍 클라이언트(동시성 제한·stream=False 폴백·오류 정규화)."""

    provider_name = "openai_compat"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        model_version: str | None = None,
        timeout_sec: float = 90.0,
        max_concurrency: int = 2,
        default_max_tokens: int = 1024,
        default_temperature: float = 0.0,
        extra_body: dict[str, Any] | None = None,
        max_retries: int = 0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        if not base_url or not base_url.strip():
            raise ValueError("OpenAICompatTutorLLM에는 base_url이 필요합니다.")
        self.base_url = base_url.strip()
        self.api_key = (api_key or "").strip() or "not-needed"
        self.model = model
        self.model_version = model_version or model
        self.timeout_sec = float(timeout_sec)
        self.max_concurrency = max(1, int(max_concurrency))
        self.default_max_tokens = max(1, int(default_max_tokens))
        self.default_temperature = float(default_temperature)
        self.extra_body: dict[str, Any] = dict(extra_body or {})
        self.max_retries = max(0, int(max_retries))

        self._injected_client = client
        self._client: AsyncOpenAI | None = client
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        """현재 실행 중인 이벤트 루프에 바인딩된 동시성 제한 세마포어를 반환한다."""
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    def _get_client(self) -> AsyncOpenAI:
        """현재 이벤트 루프에서 안전하게 사용할 AsyncOpenAI 클라이언트를 반환한다."""
        if self._injected_client is not None:
            return self._injected_client
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_sec,
                max_retries=self.max_retries,
            )
            self._client_loop = loop
        return self._client

    def _build_request_kwargs(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool,
        max_tokens: int | None,
        temperature: float | None,
        extra_body: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Chat Completions API 호출 파라미터를 구성한다."""
        merged_extra = dict(self.extra_body)
        if extra_body:
            merged_extra.update(extra_body)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": (
                self.default_temperature if temperature is None else float(temperature)
            ),
            "max_tokens": (
                self.default_max_tokens if max_tokens is None else int(max_tokens)
            ),
            "stream": stream,
        }
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        if merged_extra:
            kwargs["extra_body"] = merged_extra
        return kwargs

    async def _fallback_non_streaming(
        self,
        client: AsyncOpenAI,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None,
        temperature: float | None,
        extra_body: dict[str, Any] | None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """스트리밍 미지원 엔드포인트에 대해 stream=False로 안전하게 폴백한다."""
        kwargs = self._build_request_kwargs(
            messages,
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        try:
            resp = await client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise _normalize_openai_error(exc) from exc

        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise ModelCallError(
                "튜터 모델 응답에 생성 결과가 비어 있습니다.",
                code="empty_response",
            )
        msg = choices[0].message
        reasoning = getattr(msg, "reasoning_content", None) or getattr(
            msg, "reasoning", None
        )
        if isinstance(reasoning, str) and reasoning:
            yield LLMStreamChunk(kind="thinking_delta", text=reasoning)

        content = getattr(msg, "content", None) or ""
        splitter = ThinkStreamSplitter()
        split = splitter.feed(content)
        tail = splitter.flush()
        full_think = split.thinking_delta + tail.thinking_delta
        full_answer = split.delta + tail.delta

        if full_think:
            yield LLMStreamChunk(kind="thinking_delta", text=full_think)
        if full_answer:
            yield LLMStreamChunk(kind="delta", text=full_answer)

        usage = _extract_usage_dict(getattr(resp, "usage", None))
        if usage is not None:
            yield LLMStreamChunk(kind="usage", usage=usage)

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """stream=True(include_usage)를 우선 호출하고 미지원 오류 시 stream=False로 폴백한다."""
        async with self._get_semaphore():
            client = self._get_client()
            stream_kwargs = self._build_request_kwargs(
                messages,
                stream=True,
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body=extra_body,
            )
            splitter = ThinkStreamSplitter()
            emitted_any = False
            fallback_needed = False
            usage: dict[str, int] | None = None

            try:
                stream = await client.chat.completions.create(**stream_kwargs)
                async for chunk in stream:
                    chunk_usage = _extract_usage_dict(getattr(chunk, "usage", None))
                    if chunk_usage is not None:
                        usage = chunk_usage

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
                        yield LLMStreamChunk(kind="thinking_delta", text=reasoning)

                    content = getattr(delta, "content", None)
                    if isinstance(content, str) and content:
                        split = splitter.feed(content)
                        if split.thinking_delta:
                            emitted_any = True
                            yield LLMStreamChunk(
                                kind="thinking_delta", text=split.thinking_delta
                            )
                        if split.delta:
                            emitted_any = True
                            yield LLMStreamChunk(kind="delta", text=split.delta)

                tail = splitter.flush()
                if tail.thinking_delta:
                    emitted_any = True
                    yield LLMStreamChunk(
                        kind="thinking_delta", text=tail.thinking_delta
                    )
                if tail.delta:
                    emitted_any = True
                    yield LLMStreamChunk(kind="delta", text=tail.delta)

                if not emitted_any:
                    fallback_needed = True
                elif usage is not None:
                    yield LLMStreamChunk(kind="usage", usage=usage)
            except openai.APIStatusError as exc:
                if not emitted_any and exc.status_code in _STREAM_FALLBACK_STATUS_CODES:
                    fallback_needed = True
                else:
                    raise _normalize_openai_error(exc) from exc
            except Exception as exc:
                raise _normalize_openai_error(exc) from exc

            if fallback_needed:
                async for item in self._fallback_non_streaming(
                    client,
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    extra_body=extra_body,
                ):
                    yield item

    async def close(self) -> None:
        """내부 AsyncOpenAI 클라이언트를 안전하게 종료한다."""
        if self._injected_client is not None:
            return
        if self._client is not None:
            client = self._client
            self._client = None
            self._client_loop = None
            try:
                await client.close()
            except RuntimeError:
                # 이미 종료된 이전 이벤트 루프에 묶인 클라이언트는 조용히 정리한다.
                pass


_TITLE_LINE_RE = re.compile(r"(?:\[후보 문서 \d+\]\s*)?문서 제목:\s*(.+)")
_QUESTION_TAIL_RE = re.compile(r"질문:\s*(.+)\Z", re.DOTALL)


class DeterministicMockTutorLLM:
    """오프라인 및 엔드포인트 확정 전 시연·회귀 검증용 근거 기반 결정론적 스트리밍 모의 공급자."""

    provider_name = "mock"

    def __init__(
        self,
        *,
        model_version: str = "mock-grounded-v1",
        emit_thinking: bool = False,
        chunk_size: int = 18,
        chunk_delay_sec: float = 0.0,
    ) -> None:
        self.model_version = model_version
        self.emit_thinking = emit_thinking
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

    def _compose_raw_response(self, messages: list[dict[str, str]]) -> str:
        """검색 문맥에 근거한 결정론적 한국어 답변(선택적 <think> 포함)을 생성한다."""
        question, titles, evidence_lines = self._extract_grounded_parts(messages)
        primary_title = titles[0] if titles else "검색된 공시 문서"
        lines: list[str] = [f"**{primary_title}** 기준으로 확인한 핵심 내용입니다."]
        if evidence_lines:
            for item in evidence_lines:
                lines.append(f"- {item}")
        else:
            lines.append("제공된 공시 지문에서 일치하는 세부 수치를 찾지 못했습니다.")
        answer = "\n".join(lines)

        if self.emit_thinking:
            think = (
                f"질문 '{question[:60]}'에 대해 '{primary_title}'의 관련 표와 본문 줄 "
                f"{len(evidence_lines)}건을 대조해 답변을 구성했습니다."
            )
            return f"<think>{think}</think>\n\n{answer}"
        return answer

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """결정론적 근거 답변을 ThinkStreamSplitter로 통과시켜 다중 청크 스트리밍한다."""
        _ = (max_tokens, temperature, extra_body)
        raw = self._compose_raw_response(messages)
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
        output_est = max(1, len(raw) // 4)
        yield LLMStreamChunk(
            kind="usage",
            usage={
                "input": input_est,
                "output": output_est,
                "total": input_est + output_est,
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
    if settings.tutor_llm_provider == "openai_compat" and settings.tutor_llm_base_url:
        return OpenAICompatTutorLLM(
            base_url=settings.tutor_llm_base_url,
            api_key=settings.tutor_llm_api_key,
            model=settings.tutor_llm_model,
            model_version=settings.tutor_llm_model_version,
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
    )
