"""오프라인 시연·회귀 검증용 결정론적 모의 튜터 LLM 공급자 및 클라이언트 팩토리."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from src.service.config import ServiceSettings, ThinkingModeLiteral
from src.service.infra.llm.openai_compat import OpenAICompatTutorLLM
from src.service.infra.llm.protocol import LLMStreamChunk, TutorLLMClient
from src.service.infra.llm.stream_parser import ThinkStreamSplitter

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
            effective_mode = "p0lock" if generation_mode_hint == "p0lock" else "postthink_b512g"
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
