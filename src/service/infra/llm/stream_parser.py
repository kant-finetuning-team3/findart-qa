"""<think> 스트림 분할기, vLLM 컨텍스트 초과 파서, 문맥 축약 및 OpenAI 오류 정규화 모듈."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import NamedTuple

import httpx
import openai

from src.service.infra.llm.protocol import ModelCallError

logger = logging.getLogger(__name__)

_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"
_CONTEXT_SAFETY_MARGIN = 32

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
_QUESTION_TAIL_RE = re.compile(r"질문:\s*(.+)\Z", re.DOTALL)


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


def _summarize_upstream_detail(exc: Exception, *, max_chars: int = 500) -> str:
    """업스트림 예외에서 서버 로그·추적용 상세 사유를 추출하고 토큰 패턴을 마스킹한다."""
    raw = _extract_error_text(exc)
    compact = " ".join(raw.split())
    masked = _SECRET_TOKEN_RE.sub("<REDACTED>", compact)
    if len(masked) > max_chars:
        return masked[:max_chars].rstrip() + "…"
    return masked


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


def normalize_openai_error(exc: Exception) -> ModelCallError:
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


def trim_last_user_message(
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
        context_part[:keep_chars].rstrip() + "\n...(컨텍스트 길이 한도로 일부 문맥 생략)..."
    )
    copied[user_idx]["content"] = (
        f"{trimmed_body}\n\n{question_tail}" if question_tail else trimmed_body
    )
    return copied, True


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
