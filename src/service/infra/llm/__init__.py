"""튜터 14B 스트리밍 LLM 클라이언트·파서·모의 공급자 공개 패키지."""

from __future__ import annotations

from src.service.infra.llm.mock import DeterministicMockTutorLLM, build_tutor_llm
from src.service.infra.llm.openai_compat import OpenAICompatTutorLLM
from src.service.infra.llm.protocol import (
    LLMStreamChunk,
    ModelCallError,
    ModelDiscoveryResult,
    TutorLLMClient,
)
from src.service.infra.llm.stream_parser import (
    ContextOverflowInfo,
    SplitDelta,
    ThinkStreamSplitter,
    normalize_openai_error,
    parse_vllm_context_overflow,
    trim_last_user_message,
)

__all__ = [
    "ContextOverflowInfo",
    "DeterministicMockTutorLLM",
    "LLMStreamChunk",
    "ModelCallError",
    "ModelDiscoveryResult",
    "OpenAICompatTutorLLM",
    "SplitDelta",
    "ThinkStreamSplitter",
    "TutorLLMClient",
    "build_tutor_llm",
    "normalize_openai_error",
    "parse_vllm_context_overflow",
    "trim_last_user_message",
]
