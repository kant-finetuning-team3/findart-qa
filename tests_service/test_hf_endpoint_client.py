"""HF vLLM 8192 컨텍스트 가드, HTTP 400 클램핑, Cold-Start 재시도 및 2-Stage Post-Think 스트리밍 검증."""

from __future__ import annotations

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Self

from src.service.config import ConfigValidationError, ServiceSettings
from src.service.llm_client import (
    DeterministicMockTutorLLM,
    LLMStreamChunk,
    ModelCallError,
    OpenAICompatTutorLLM,
    build_tutor_llm,
    parse_vllm_context_overflow,
)


class _MockHFVLLMServer:
    """Multi-LoRA, 단일 모델, HTTP 400 8192 초과 및 HTTP 503 Cold-Start를 모사하는 로컬 HTTP 서버."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        models_status: int = 200,
        scripted_responses: list[dict[str, Any]] | None = None,
    ) -> None:
        self.models = models if models is not None else ["qwen3-14b-base", "findart-v14-lora"]
        self.models_status = models_status
        self.scripted_responses = list(scripted_responses or [])
        self.models_hits = 0
        self.chat_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        """모의 서버의 OpenAI 호환 v1 기본 URL을 반환한다."""
        assert self._server is not None
        host, port = self._server.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}/v1"

    def __enter__(self) -> Self:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _send_sse(
                self,
                *,
                model: str,
                chunks: list[dict[str, Any]],
                usage: dict[str, int] | None = None,
            ) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for idx, delta_obj in enumerate(chunks):
                    frame = {
                        "id": f"chatcmpl-hf-{idx}",
                        "object": "chat.completion.chunk",
                        "created": 1770000000,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta_obj,
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                if usage is not None:
                    usage_frame = {
                        "id": "chatcmpl-hf-usage",
                        "object": "chat.completion.chunk",
                        "created": 1770000000,
                        "model": model,
                        "choices": [],
                        "usage": usage,
                    }
                    self.wfile.write(
                        f"data: {json.dumps(usage_frame, ensure_ascii=False)}\n\n".encode()
                    )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/v1/models":
                    with parent._lock:
                        parent.models_hits += 1
                    if parent.models_status != 200:
                        self._send_json(
                            parent.models_status,
                            {"error": {"message": "models endpoint unavailable"}},
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {"id": mid, "object": "model", "owned_by": "hf"}
                                for mid in parent.models
                            ],
                        },
                    )
                    return
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw)
                with parent._lock:
                    parent.chat_requests.append(body)
                    scripted = (
                        parent.scripted_responses.pop(0) if parent.scripted_responses else None
                    )

                model_name = str(body.get("model", "unknown"))
                if scripted is not None:
                    kind = scripted.get("kind", "sse")
                    if kind == "error":
                        self._send_json(
                            int(scripted["status"]),
                            scripted["payload"],
                        )
                        return
                    if kind == "sse":
                        self._send_sse(
                            model=model_name,
                            chunks=list(scripted["chunks"]),
                            usage=scripted.get("usage"),
                        )
                        return

                # 기본 동적 응답: Multi-LoRA Stage-1 / Stage-2 또는 단일 모델 응답을 자동 분기한다.
                if body.get("continue_final_message"):
                    self._send_sse(
                        model=model_name,
                        chunks=[
                            {"role": "assistant", "content": "HMM의 당기 컨테이너 매출액은 "},
                            {"content": "10,147,727백만원입니다."},
                        ],
                        usage={"prompt_tokens": 220, "completion_tokens": 28, "total_tokens": 248},
                    )
                    return
                if model_name == "qwen3-14b-base" and body.get("stop") == ["</think>"]:
                    self._send_sse(
                        model=model_name,
                        chunks=[
                            {"role": "assistant", "content": "<thi"},
                            {
                                "content": "nk>\n표 단위는 백만원이며 컨테이너 행 수치는 10,147,727이다."
                            },
                        ],
                        usage={"prompt_tokens": 180, "completion_tokens": 35, "total_tokens": 215},
                    )
                    return
                self._send_sse(
                    model=model_name,
                    chunks=[
                        {"role": "assistant", "content": "<think>단일 모델 사고"},
                        {"content": "</think>\n\n단일 모델 최종 답변입니다."},
                    ],
                    usage={"prompt_tokens": 150, "completion_tokens": 25, "total_tokens": 175},
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


async def _collect_chunks(
    client: OpenAICompatTutorLLM | DeterministicMockTutorLLM,
    messages: list[dict[str, str]],
    **kwargs: Any,
) -> list[LLMStreamChunk]:
    """비동기 스트림에서 모든 LLMStreamChunk를 수집한 뒤 클라이언트를 닫는다."""
    chunks: list[LLMStreamChunk] = []
    try:
        async for chunk in client.stream_chat(messages, **kwargs):
            chunks.append(chunk)
    finally:
        await client.close()
    return chunks


class HFEndpointConfigTest(unittest.TestCase):
    """ServiceSettings.load()의 단일 HF_CALL_TOKEN 계약, 8192·Post-Think 기본값 및 LUNA_MODEL 기본값을 검증한다."""

    def test_hf_single_canonical_key_and_yaml_defaults(self) -> None:
        local_cfg = ServiceSettings.load(
            "local",
            env={
                "HF_CALL_TOKEN": "tok-call",
                "OPENAI_API_KEY": "sk-openai-test",
                "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
                "LANGFUSE_SECRET_KEY": "sk-lf-test",
            },
        )
        self.assertEqual(local_cfg.luna_model, "gpt-6-luna")
        self.assertEqual(local_cfg.tutor_llm_model, "v14_a1_postthink_dual")
        self.assertEqual(local_cfg.tutor_llm_base_model, "qwen3-14b-base")
        self.assertEqual(local_cfg.tutor_llm_thinking_mode, "adaptive_postthink")
        self.assertEqual(local_cfg.tutor_llm_think_budget, 512)
        self.assertEqual(local_cfg.tutor_llm_answer_budget, 768)
        self.assertEqual(local_cfg.tutor_llm_max_model_len, 8192)
        self.assertEqual(local_cfg.tutor_llm_max_context_chars, 7200)
        self.assertEqual(local_cfg.tutor_llm_cold_start_retries, 3)
        self.assertEqual(local_cfg.tutor_llm_timeout_sec, 180.0)
        self.assertEqual(local_cfg.tutor_llm_api_key, "tok-call")

        # 레거시 별칭 키는 폴백으로 허용되지 않고 HF_CALL_TOKEN 누락 오류로 즉시 실패해야 한다.
        with self.assertRaises(ConfigValidationError) as ctx:
            ServiceSettings.load(
                "local",
                env={
                    "TUTOR_LLM_API_KEY": "tok-primary",
                    "SFT_ENDPOINT_TOKEN": "tok-sft",
                    "HF_TOKEN": "tok-hf",
                    "OPENAI_API_KEY": "sk-openai-test",
                },
            )
        self.assertIn("HF_CALL_TOKEN", str(ctx.exception))


class HFEndpointClientTest(unittest.TestCase):
    """HF vLLM 400 클램핑, 문맥 축약, Cold-Start 재시도, 2-Stage Post-Think 및 폴백을 검증한다."""

    def test_vllm_400_parser_patterns(self) -> None:
        exact_msg = (
            "'max_tokens' or 'max_completion_tokens' is too large: 1024. "
            "This model's maximum context length is 8192 tokens and your request has "
            "7243 input tokens (1024 > 8192 - 7243). None"
        )
        parsed = parse_vllm_context_overflow(exact_msg)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.max_context_tokens, 8192)
        self.assertEqual(parsed.input_tokens, 7243)
        self.assertEqual(parsed.available_tokens, 917)

        alt_passed = parse_vllm_context_overflow(
            "This model's maximum context length is 8192 tokens. However, you passed 8150 input tokens."
        )
        self.assertIsNotNone(alt_passed)
        assert alt_passed is not None
        self.assertEqual(alt_passed.input_tokens, 8150)

        alt_resulted = parse_vllm_context_overflow(
            "This model's maximum context length is 8192 tokens. However, your messages resulted in 8160 tokens."
        )
        self.assertIsNotNone(alt_resulted)
        assert alt_resulted is not None
        self.assertEqual(alt_resulted.input_tokens, 8160)

        self.assertIsNone(parse_vllm_context_overflow("streaming not supported by backend"))

    def test_exact_hf_vllm_400_clamps_max_tokens_and_retries_streaming(self) -> None:
        vllm_error = {
            "error": {
                "message": (
                    "'max_tokens' or 'max_completion_tokens' is too large: 1024. "
                    "This model's maximum context length is 8192 tokens and your request has "
                    "7243 input tokens (1024 > 8192 - 7243). None"
                ),
                "type": "BadRequestError",
                "param": None,
                "code": 400,
            }
        }
        with _MockHFVLLMServer(
            models=["findart-v14-merged"],
            scripted_responses=[
                {"kind": "error", "status": 400, "payload": vllm_error},
                {
                    "kind": "sse",
                    "chunks": [{"role": "assistant", "content": "클램핑 재시도 성공 답변입니다."}],
                    "usage": {"prompt_tokens": 7243, "completion_tokens": 42, "total_tokens": 7285},
                },
            ],
        ) as srv:
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="hf-test-token",
                model="findart-v14-merged",
                thinking_mode="p0lock",
                default_max_tokens=1024,
            )
            chunks = asyncio.run(
                _collect_chunks(client, [{"role": "user", "content": "장문 공시 질문"}])
            )

            answer = "".join(c.text for c in chunks if c.kind == "delta")
            self.assertEqual(answer, "클램핑 재시도 성공 답변입니다.")
            # 컨텍스트 초과 400은 stream=False 폴백으로 오분류되지 않고 stream=True로 max_tokens=917 재시도되어야 한다.
            self.assertEqual(len(srv.chat_requests), 2)
            self.assertTrue(srv.chat_requests[0]["stream"])
            self.assertEqual(srv.chat_requests[0]["max_tokens"], 1024)
            self.assertTrue(srv.chat_requests[1]["stream"])
            self.assertEqual(srv.chat_requests[1]["max_tokens"], 917)

            meta_chunks = [c.metadata for c in chunks if c.kind == "meta" and c.metadata]
            self.assertEqual(len(meta_chunks), 1)
            meta = meta_chunks[0]
            self.assertTrue(meta["max_tokens_clamped"])
            self.assertEqual(meta["effective_max_tokens"], 917)

    def test_input_overflow_8150_trims_user_context_and_retries_once(self) -> None:
        overflow_error = {
            "error": {
                "message": (
                    "This model's maximum context length is 8192 tokens and your request has "
                    "8150 input tokens."
                ),
                "type": "BadRequestError",
                "code": 400,
            }
        }
        long_context = "공시 본문 상세 표 데이터 행입니다.\n" * 600
        user_prompt = f"{long_context}\n질문: HMM의 2024년 컨테이너 매출액은?"

        with _MockHFVLLMServer(
            models=["findart-v14-merged"],
            scripted_responses=[
                {"kind": "error", "status": 400, "payload": overflow_error},
                {
                    "kind": "sse",
                    "chunks": [{"role": "assistant", "content": "축약 재시도 성공 답변"}],
                    "usage": {"prompt_tokens": 6800, "completion_tokens": 20, "total_tokens": 6820},
                },
            ],
        ) as srv:
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="hf-test-token",
                model="findart-v14-merged",
                thinking_mode="p0lock",
                default_max_tokens=1024,
            )
            original_messages = [{"role": "user", "content": user_prompt}]
            chunks = asyncio.run(_collect_chunks(client, original_messages))

            answer = "".join(c.text for c in chunks if c.kind == "delta")
            self.assertEqual(answer, "축약 재시도 성공 답변")
            self.assertEqual(len(srv.chat_requests), 2)
            first_content = srv.chat_requests[0]["messages"][-1]["content"]
            second_content = srv.chat_requests[1]["messages"][-1]["content"]
            self.assertLess(len(second_content), len(first_content))
            # 꼬리의 질문 블록은 축약 후에도 반드시 보존되어야 한다.
            self.assertIn("질문: HMM의 2024년 컨테이너 매출액은?", second_content)
            # 호출자 원본 메시지는 변형되지 않아야 한다.
            self.assertEqual(original_messages[0]["content"], user_prompt)

            meta = [c.metadata for c in chunks if c.kind == "meta" and c.metadata][-1]
            self.assertTrue(meta["max_tokens_clamped"])

    def test_cold_start_503_retries_with_backoff_and_warming_up_status(self) -> None:
        sleeps: list[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        err_503 = {"error": {"message": "Model is loading, please retry"}}
        with _MockHFVLLMServer(
            models=["findart-v14-merged"],
            scripted_responses=[
                {"kind": "error", "status": 502, "payload": err_503},
                {"kind": "error", "status": 503, "payload": err_503},
                {
                    "kind": "sse",
                    "chunks": [{"role": "assistant", "content": "기동 완료 후 답변"}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102},
                },
            ],
        ) as srv:
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="hf-test-token",
                model="findart-v14-merged",
                thinking_mode="p0lock",
                cold_start_retries=3,
                cold_start_base_delay_sec=1.5,
                sleep_fn=_fake_sleep,
            )
            chunks = asyncio.run(
                _collect_chunks(client, [{"role": "user", "content": "콜드 스타트 테스트"}])
            )

            warming_events = [c for c in chunks if c.kind == "status" and c.status == "warming_up"]
            self.assertEqual(len(warming_events), 2)
            self.assertEqual(sleeps, [1.5, 3.0])
            self.assertEqual(
                "".join(c.text for c in chunks if c.kind == "delta"), "기동 완료 후 답변"
            )

            meta = [c.metadata for c in chunks if c.kind == "meta" and c.metadata][-1]
            self.assertEqual(meta["cold_start_retries"], 2)

        # 재시도 한도를 초과하면 retryable ModelCallError(503)를 발생시켜야 한다.
        sleeps_fail: list[float] = []

        async def _fake_sleep_fail(delay: float) -> None:
            sleeps_fail.append(delay)

        with _MockHFVLLMServer(
            models=["findart-v14-merged"],
            scripted_responses=[
                {"kind": "error", "status": 503, "payload": err_503},
                {"kind": "error", "status": 503, "payload": err_503},
            ],
        ) as srv:
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="hf-test-token",
                model="findart-v14-merged",
                thinking_mode="p0lock",
                cold_start_retries=1,
                cold_start_base_delay_sec=1.0,
                sleep_fn=_fake_sleep_fail,
            )
            with self.assertRaises(ModelCallError) as ctx:
                asyncio.run(_collect_chunks(client, [{"role": "user", "content": "계속 503"}]))
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertTrue(ctx.exception.retryable)
            self.assertEqual(sleeps_fail, [1.0])

    def test_multi_lora_2stage_postthink_streaming_usage_sum_and_model_cache(self) -> None:
        with _MockHFVLLMServer(models=["qwen3-14b-base", "findart-v14-lora"]) as srv:
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="hf-test-token",
                model="findart-v14-lora",
                base_model="qwen3-14b-base",
                thinking_mode="postthink_b512g",
                think_budget=512,
                answer_budget=768,
            )

            async def _run_twice() -> tuple[list[LLMStreamChunk], list[LLMStreamChunk]]:
                try:
                    c1 = [
                        ch
                        async for ch in client.stream_chat(
                            [{"role": "user", "content": "HMM 컨테이너 매출액은?"}]
                        )
                    ]
                    # 두 번째 호출에서 adaptive_postthink + generation_mode_hint="p0lock" 직답 분기도 확인한다.
                    c2 = [
                        ch
                        async for ch in client.stream_chat(
                            [{"role": "user", "content": "단순 정의 질문"}],
                            thinking_mode="adaptive_postthink",
                            generation_mode_hint="p0lock",
                        )
                    ]
                    return c1, c2
                finally:
                    await client.close()

            chunks_2stage, chunks_adaptive_p0 = asyncio.run(_run_twice())

            # /v1/models 탐색 결과가 캐시되어 2회 호출 동안 1번만 조회되었는지 확인한다.
            self.assertEqual(srv.models_hits, 1)

            # 1차 호출: Stage-1(base_model) + Stage-2(lora_model, continue_final_message=True)
            self.assertEqual(len(srv.chat_requests), 3)
            s1_req, s2_req, p0_req = srv.chat_requests
            self.assertEqual(s1_req["model"], "qwen3-14b-base")
            self.assertEqual(s1_req["max_tokens"], 512)
            self.assertEqual(s1_req["stop"], ["</think>"])
            self.assertEqual(s1_req["chat_template_kwargs"], {"enable_thinking": True})

            self.assertEqual(s2_req["model"], "findart-v14-lora")
            self.assertEqual(s2_req["max_tokens"], 768)
            self.assertTrue(s2_req["stream"])
            self.assertTrue(s2_req["continue_final_message"])
            self.assertFalse(s2_req["add_generation_prompt"])
            assistant_prefix = s2_req["messages"][-1]
            self.assertEqual(assistant_prefix["role"], "assistant")
            self.assertEqual(
                assistant_prefix["content"],
                "<think>\n표 단위는 백만원이며 컨테이너 행 수치는 10,147,727이다.\n</think>\n\n",
            )

            thinking_text = "".join(c.text for c in chunks_2stage if c.kind == "thinking_delta")
            answer_text = "".join(c.text for c in chunks_2stage if c.kind == "delta")
            self.assertIn("10,147,727", thinking_text)
            self.assertEqual(answer_text, "HMM의 당기 컨테이너 매출액은 10,147,727백만원입니다.")
            self.assertNotIn("<think>", answer_text)
            self.assertNotIn("</think>", answer_text)

            usage_chunks = [c.usage for c in chunks_2stage if c.kind == "usage" and c.usage]
            self.assertEqual(len(usage_chunks), 1)
            self.assertEqual(
                usage_chunks[0],
                {"input": 400, "output": 63, "total": 463},
            )

            meta = [c.metadata for c in chunks_2stage if c.kind == "meta" and c.metadata][-1]
            self.assertEqual(meta["thinking_mode_requested"], "postthink_b512g")
            self.assertEqual(meta["effective_thinking_mode"], "postthink_b512g")
            self.assertIsNone(meta["thinking_fallback_reason"])
            self.assertEqual(meta["think_tokens"], 35)
            self.assertEqual(meta["answer_tokens"], 28)
            self.assertFalse(meta["max_tokens_clamped"])
            self.assertEqual(meta["effective_max_tokens"], 768)

            # 2차 호출: adaptive_postthink + p0lock 힌트는 단일 LoRA 직답(enable_thinking=False)으로 실행된다.
            self.assertEqual(p0_req["model"], "findart-v14-lora")
            self.assertEqual(p0_req["chat_template_kwargs"], {"enable_thinking": False})
            meta_p0 = [c.metadata for c in chunks_adaptive_p0 if c.kind == "meta" and c.metadata][
                -1
            ]
            self.assertEqual(meta_p0["effective_thinking_mode"], "p0lock")

    def test_single_model_server_falls_back_to_b512g_fallback(self) -> None:
        with _MockHFVLLMServer(models=["findart-v14-merged"]) as srv:
            settings = ServiceSettings.load("test", env={}).model_copy(
                update={
                    "tutor_llm_provider": "openai_compat",
                    "tutor_llm_base_url": srv.base_url,
                    "tutor_llm_api_key": "hf-fallback-token",
                    "tutor_llm_model": "findart-v14-merged",
                    "tutor_llm_base_model": "qwen3-14b-base",
                    "tutor_llm_thinking_mode": "postthink_b512g",
                }
            )
            client = build_tutor_llm(settings)
            self.assertIsInstance(client, OpenAICompatTutorLLM)
            assert isinstance(client, OpenAICompatTutorLLM)
            chunks = asyncio.run(
                _collect_chunks(client, [{"role": "user", "content": "단일 모델 폴백 확인"}])
            )

            self.assertEqual(len(srv.chat_requests), 1)
            sent = srv.chat_requests[0]
            self.assertEqual(sent["model"], "findart-v14-merged")
            self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": True})

            thinking_text = "".join(c.text for c in chunks if c.kind == "thinking_delta")
            answer_text = "".join(c.text for c in chunks if c.kind == "delta")
            self.assertEqual(thinking_text, "단일 모델 사고")
            self.assertEqual(answer_text, "단일 모델 최종 답변입니다.")
            self.assertNotIn("<think>", answer_text)

            meta = [c.metadata for c in chunks if c.kind == "meta" and c.metadata][-1]
            self.assertEqual(meta["effective_thinking_mode"], "b512g_fallback")
            self.assertEqual(meta["thinking_fallback_reason"], "base_model_unavailable")

    def test_discover_models_fails_open_when_models_endpoint_returns_404(self) -> None:
        with _MockHFVLLMServer(models=[], models_status=404) as srv:
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="hf-test-token",
                model="configured-model-id",
                base_model="qwen3-14b-base",
                thinking_mode="postthink_b512g",
            )
            chunks = asyncio.run(
                _collect_chunks(client, [{"role": "user", "content": "fail-open 검증"}])
            )
            self.assertEqual(len(srv.chat_requests), 1)
            self.assertEqual(srv.chat_requests[0]["model"], "configured-model-id")
            meta = [c.metadata for c in chunks if c.kind == "meta" and c.metadata][-1]
            self.assertEqual(meta["effective_thinking_mode"], "b512g_fallback")
            self.assertEqual(meta["thinking_fallback_reason"], "base_model_unavailable")

    def test_deterministic_mock_tutor_supports_thinking_mode_and_meta(self) -> None:
        mock_llm = DeterministicMockTutorLLM(
            model_version="mock-postthink-v1",
            emit_thinking=True,
            thinking_mode="postthink_b512g",
            answer_budget=768,
        )
        msg = [
            {
                "role": "user",
                "content": "문서 제목: HMM 사업보고서\n컨테이너 매출액 10,147,727백만원\n질문: HMM 컨테이너 매출액은?",
            }
        ]
        chunks_think = asyncio.run(_collect_chunks(mock_llm, msg, thinking_mode="postthink_b512g"))
        self.assertTrue(any(c.kind == "thinking_delta" for c in chunks_think))
        meta_think = [c.metadata for c in chunks_think if c.kind == "meta" and c.metadata][-1]
        self.assertEqual(meta_think["effective_thinking_mode"], "postthink_b512g")
        self.assertFalse(meta_think["max_tokens_clamped"])
        self.assertEqual(meta_think["effective_max_tokens"], 768)
        self.assertEqual(meta_think["cold_start_retries"], 0)

        chunks_p0 = asyncio.run(_collect_chunks(mock_llm, msg, thinking_mode="p0lock"))
        self.assertFalse(any(c.kind == "thinking_delta" for c in chunks_p0))
        meta_p0 = [c.metadata for c in chunks_p0 if c.kind == "meta" and c.metadata][-1]
        self.assertEqual(meta_p0["effective_thinking_mode"], "p0lock")
        self.assertEqual(meta_p0["cold_start_retries"], 0)

    def test_openai_compat_rejects_empty_api_key_and_auto_or_blank_model(self) -> None:
        """OpenAICompatTutorLLM은 빈 api_key와 'auto'/공백 model을 즉시 거부해야 한다."""
        for bad_key in (None, "", "   "):
            with self.assertRaises(ValueError):
                OpenAICompatTutorLLM(
                    base_url="http://127.0.0.1:8000/v1",
                    api_key=bad_key,  # type: ignore[arg-type]
                    model="v14_a1_postthink_dual",
                )

        for bad_model in ("auto", "AUTO", "", "   "):
            with self.assertRaises(ValueError):
                OpenAICompatTutorLLM(
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="hf-test-token",
                    model=bad_model,
                )

        # build_tutor_llm 역시 openai_compat에서 빈 키·auto 모델·누락 base_url을 거부해야 한다.
        base_test = ServiceSettings.load("test", env={})
        with self.assertRaises(ValueError):
            build_tutor_llm(
                base_test.model_copy(
                    update={
                        "tutor_llm_provider": "openai_compat",
                        "tutor_llm_base_url": "http://127.0.0.1:8000/v1",
                        "tutor_llm_api_key": None,
                        "tutor_llm_model": "v14_a1_postthink_dual",
                    }
                )
            )
        with self.assertRaises(ValueError):
            build_tutor_llm(
                base_test.model_copy(
                    update={
                        "tutor_llm_provider": "openai_compat",
                        "tutor_llm_base_url": "http://127.0.0.1:8000/v1",
                        "tutor_llm_api_key": "hf-test-token",
                        "tutor_llm_model": "auto",
                    }
                )
            )

    def test_error_normalization_hides_upstream_http_status_and_raw_exception_details(
        self,
    ) -> None:
        """업스트림 HTTP 400·5xx·타임아웃 예외가 사용자 메시지에 내부 코드·원문·토큰을 노출하지 않아야 한다."""
        import httpx
        import openai

        from src.service.llm_client import _normalize_openai_error

        req = httpx.Request(
            "POST", "https://example.endpoints.huggingface.cloud/v1/chat/completions"
        )

        # 1. 일반 업스트림 HTTP 400(파라미터 오류 등) -> 내부 상세는 internal_detail에만 남고 사용자 문구는 안전해야 한다.
        resp_400 = httpx.Response(400, request=req)
        exc_400 = openai.BadRequestError(
            "invalid continue_final_message with Bearer hf_secret_token_999",
            response=resp_400,
            body={"error": {"message": "invalid continue_final_message"}},
        )
        err_400 = _normalize_openai_error(exc_400)
        self.assertEqual(err_400.code, "http_400")
        self.assertEqual(err_400.status_code, 400)
        self.assertNotIn("HTTP 400", err_400.message)
        self.assertNotIn("튜터 모델", err_400.message)
        self.assertNotIn("continue_final_message", err_400.message)
        self.assertIn("다시 답변", err_400.message)
        self.assertIn("continue_final_message", err_400.internal_detail or "")
        self.assertNotIn("hf_secret_token_999", err_400.internal_detail or "")

        # 2. vLLM 컨텍스트 길이 초과 HTTP 400 -> context_overflow 코드와 구체적 질문 안내로 정규화되어야 한다.
        exc_ctx = openai.BadRequestError(
            "This model's maximum context length is 8192 tokens. However, your request has 9100 input tokens.",
            response=resp_400,
            body=None,
        )
        err_ctx = _normalize_openai_error(exc_ctx)
        self.assertEqual(err_ctx.code, "context_overflow")
        self.assertEqual(err_ctx.status_code, 400)
        self.assertNotIn("HTTP 400", err_ctx.message)
        self.assertIn("공시 내용", err_ctx.message)

        # 3. 타임아웃·연결·예기치 않은 예외는 원시 예외 문자열을 사용자 문구에 포함하면 안 된다.
        err_timeout = _normalize_openai_error(openai.APITimeoutError(request=req))
        self.assertEqual(err_timeout.code, "timeout")
        self.assertTrue(err_timeout.retryable)
        self.assertNotIn("튜터 모델", err_timeout.message)

        err_generic = _normalize_openai_error(RuntimeError("internal_secret_boom_1234"))
        self.assertEqual(err_generic.code, "model_call_failed")
        self.assertNotIn("internal_secret_boom_1234", err_generic.message)
        self.assertIn("internal_secret_boom_1234", err_generic.internal_detail or "")


if __name__ == "__main__":
    unittest.main()
