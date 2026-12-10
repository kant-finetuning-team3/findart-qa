"""Resumable RAG Run 프로토콜(ChatRunManager, 2-Step Runs API, X-Run-Token, 취소·세마포어 해제) 회귀 테스트."""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import httpx
from pydantic import ValidationError

from src.service.app import create_app
from src.service.config import (
    ServiceFileConfig,
    ServiceMetaConfig,
    ServiceSectionConfig,
    ServiceSettings,
)
from src.service.llm_client import (
    DeterministicMockTutorLLM,
    LLMStreamChunk,
    OpenAICompatTutorLLM,
)
from src.service.orchestrator import FinDartChatOrchestrator
from src.service.run_manager import ChatRunManager
from src.service.schemas import (
    ChatRunCancelResponse,
    ChatRunCreateResponse,
    RunStatus,
)


def _sample_docs() -> list[dict[str, Any]]:
    """재개 가능 스트림 검증용 합성 공시 문서를 반환한다."""
    hmm_text = (
        "## 1. 영업실적 요약\n"
        "(단위 : 백만원, %)\n"
        "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 |\n"
        "| --- | --- | ---: | ---: |\n"
        "| 컨테이너 | 연결 | 10,147,727 | 8,200,000 |\n"
        "| 합계 | | 11,700,224 | 8,400,969 |\n"
    )
    return [
        {
            "document_id": "doc_hmm_resumable_1",
            "text": hmm_text,
            "source_references": [
                {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        }
    ]


def _parse_sse_frames(raw_body: str) -> list[tuple[int | None, str, dict[str, Any]]]:
    """id/event/data SSE 프레임 목록을 파싱한다(코멘트 ping 프레임 제외)."""
    frames: list[tuple[int | None, str, dict[str, Any]]] = []
    for block in raw_body.split("\n\n"):
        if not block.strip():
            continue
        seq: int | None = None
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("id:"):
                seq = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            frames.append((seq, event_name, json.loads("\n".join(data_lines))))
    return frames


async def _asgi_stream_until_delta(
    app: Any,
    *,
    path: str,
    headers: dict[str, str],
) -> tuple[int, dict[str, str], list[tuple[int | None, str, dict[str, Any]]]]:
    """ASGI 프로토콜로 SSE 스트림을 청크 단위로 수신하다 첫 delta 이후 http.disconnect를 시뮬레이션한다."""
    disconnect_event = asyncio.Event()
    status_code = 0
    resp_headers: dict[str, str] = {}
    body_buf = ""
    captured: list[tuple[int | None, str, dict[str, Any]]] = []

    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 54321),
        "server": ("test", 80),
    }

    async def receive() -> dict[str, Any]:
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code, body_buf, captured
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            resp_headers.update(
                {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            )
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"").decode("utf-8", errors="replace")
            if chunk:
                body_buf += chunk
                parsed = _parse_sse_frames(body_buf)
                if any(ev == "delta" for _, ev, _ in parsed):
                    captured = parsed
                    disconnect_event.set()

    await asyncio.wait_for(app(scope, receive, send), timeout=5.0)
    return status_code, resp_headers, captured


class _GatedMockTutorLLM(DeterministicMockTutorLLM):
    """첫 청크 발행 뒤 외부 이벤트 해제까지 대기하는 테스트용 모의 튜터 LLM."""

    def __init__(
        self,
        *,
        gate: asyncio.Event,
        first_chunk_emitted: asyncio.Event,
        emit_thinking: bool = True,
    ) -> None:
        super().__init__(
            model_version="mock-resumable-v1",
            emit_thinking=emit_thinking,
            thinking_mode="postthink_b512g",
            chunk_size=16,
        )
        self._gate = gate
        self._first_chunk_emitted = first_chunk_emitted

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        thinking_mode: Any = None,
        generation_mode_hint: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """첫 delta 청크 발행 후 게이트가 열릴 때까지 일시 정지한다."""
        gated_once = False
        async for chunk in super().stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
            thinking_mode=thinking_mode,
            generation_mode_hint=generation_mode_hint,
        ):
            yield chunk
            if chunk.kind == "delta" and not gated_once:
                gated_once = True
                self._first_chunk_emitted.set()
                await self._gate.wait()


class _FakeOpenAIStream:
    """첫 청크 이후 차단되며 close 호출을 기록하는 가짜 OpenAI 스트림."""

    def __init__(
        self,
        *,
        block_event: asyncio.Event | None,
        first_chunk_sent: asyncio.Event | None,
        chunks: list[str],
    ) -> None:
        self._block_event = block_event
        self._first_chunk_sent = first_chunk_sent
        self._chunks = chunks
        self.closed = False

    async def close(self) -> None:
        """스트림 명시적 종료를 기록한다."""
        self.closed = True

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        for idx, piece in enumerate(self._chunks):
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(delta=SimpleNamespace(content=piece, reasoning_content=None))
                ],
                usage=None,
            )
            if idx == 0 and self._first_chunk_sent is not None:
                self._first_chunk_sent.set()
            if idx == 0 and self._block_event is not None:
                await self._block_event.wait()


class _FakeOpenAIClient:
    """첫 호출은 스트리밍 중 차단되고 두 번째 호출은 즉시 완료되는 가짜 AsyncOpenAI 클라이언트."""

    def __init__(
        self,
        *,
        block_event: asyncio.Event,
        first_chunk_sent: asyncio.Event,
    ) -> None:
        self._block_event = block_event
        self._first_chunk_sent = first_chunk_sent
        self.call_count = 0
        self.streams: list[_FakeOpenAIStream] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_completion))

    async def _create_completion(self, **kwargs: Any) -> Any:
        _ = kwargs
        self.call_count += 1
        if self.call_count == 1:
            stream = _FakeOpenAIStream(
                block_event=self._block_event,
                first_chunk_sent=self._first_chunk_sent,
                chunks=["HMM 당기 매출액은 ", "11,700,224백만원입니다."],
            )
        else:
            stream = _FakeOpenAIStream(
                block_event=None,
                first_chunk_sent=None,
                chunks=["후속 요청 정상 응답: 10,147,727백만원입니다."],
            )
        self.streams.append(stream)
        return stream


class _RecordingRootSpan:
    """Langfuse 루트 스팬의 update·end 호출을 기록하는 더미 객체."""

    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []
        self.ended = False
        self.child_spans: list[_RecordingRootSpan] = []

    def start_observation(self, **kwargs: Any) -> _RecordingRootSpan:
        _ = kwargs
        child = _RecordingRootSpan()
        self.child_spans.append(child)
        return child

    def update(self, **kwargs: Any) -> None:
        self.updates.append(dict(kwargs))

    def end(self) -> None:
        self.ended = True


class _FakeLangfuseClient:
    """서비스 트레이서의 루트 스팬 생성·flush를 기록하는 더미 Langfuse 클라이언트."""

    def __init__(self) -> None:
        self.root_spans: list[_RecordingRootSpan] = []
        self.flush_count = 0

    def start_observation(self, **kwargs: Any) -> _RecordingRootSpan:
        _ = kwargs
        span = _RecordingRootSpan()
        self.root_spans.append(span)
        return span

    def flush(self) -> None:
        self.flush_count += 1


class ResumableConfigAndSchemaTests(unittest.TestCase):
    """YAML service 섹션 확장 및 Resumable Run Pydantic 스키마 계약을 검증한다."""

    def test_base_yaml_and_settings_include_resumable_run_defaults(self) -> None:
        """base.yaml과 ServiceSettings가 run_ttl_sec/max_buffered_runs/stream_heartbeat_sec 기본값을 제공해야 한다."""
        self.assertIs(ServiceSectionConfig, ServiceMetaConfig)

        base_cfg = ServiceFileConfig.load_base()
        self.assertEqual(base_cfg.service.run_ttl_sec, 600)
        self.assertEqual(base_cfg.service.max_buffered_runs, 200)
        self.assertEqual(base_cfg.service.stream_heartbeat_sec, 15.0)

        settings = ServiceSettings.load("test", env={})
        self.assertEqual(settings.run_ttl_sec, 600)
        self.assertEqual(settings.max_buffered_runs, 200)
        self.assertEqual(settings.stream_heartbeat_sec, 15.0)

    def test_service_section_config_preserves_forbid_frozen_and_bounds(self) -> None:
        """ServiceSectionConfig는 extra='forbid', frozen=True 및 범위 제약을 유지해야 한다."""
        cfg = ServiceSectionConfig(
            run_ttl_sec=120,
            max_buffered_runs=50,
            stream_heartbeat_sec=5.0,
        )
        with self.assertRaises(ValidationError):
            cfg.run_ttl_sec = 999  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            ServiceSectionConfig(unknown_key=1)  # type: ignore[call-arg]
        with self.assertRaises(ValidationError):
            ServiceSectionConfig(run_ttl_sec=10)
        with self.assertRaises(ValidationError):
            ServiceSectionConfig(max_buffered_runs=5)
        with self.assertRaises(ValidationError):
            ServiceSectionConfig(stream_heartbeat_sec=0.2)

    def test_run_response_schemas_validate(self) -> None:
        """ChatRunCreateResponse와 ChatRunCancelResponse가 RunStatus 계약으로 직렬화되어야 한다."""
        status_val: RunStatus = "running"
        created = ChatRunCreateResponse(
            run_id="run_abc123",
            run_token="tok_secret",
            thread_id="thread-1",
            status=status_val,
            created_at="2026-12-09T00:00:00+00:00",
        )
        cancelled = ChatRunCancelResponse(
            run_id="run_abc123",
            status="cancelled",
            cancelled=True,
        )
        self.assertEqual(created.status, "running")
        self.assertTrue(cancelled.cancelled)


class ResumableRunsIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """2-Step Resumable Runs API, 재구독, 보안 가드, TTL, 취소 및 세마포어 해제를 검증한다."""

    def _build_settings(
        self,
        tmp_dir: Path,
        **overrides: Any,
    ) -> ServiceSettings:
        """임시 런타임 경로 기반 테스트 설정을 생성한다."""
        base: dict[str, Any] = {
            "default_profile": "bm25_top3",
            "tutor_llm_provider": "mock",
            "dense_backend": "none",
            "langfuse_enabled": False,
            "runtime_dir": tmp_dir / "runtime",
            "static_dir": tmp_dir / "nonexistent_dist",
            "docs_enabled": False,
            "daily_chat_limit": 100,
            "rate_limit_per_min": 50,
            "run_ttl_sec": 600,
            "max_buffered_runs": 200,
            "stream_heartbeat_sec": 15.0,
        }
        base.update(overrides)
        return ServiceSettings.load("test", env={}).model_copy(update=base)

    async def test_disconnect_and_resume_via_after_and_last_event_id_persists_sqlite(
        self,
    ) -> None:
        """중간 연결 종료 후에도 백그라운드 실행이 완료되어 SQLite 저장 및 after/Last-Event-ID 무손실 재구독이 동작해야 한다."""
        with TemporaryDirectory() as tmp:
            gate = asyncio.Event()
            first_chunk_emitted = asyncio.Event()
            settings = self._build_settings(Path(tmp))
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                llm_client=_GatedMockTutorLLM(
                    gate=gate,
                    first_chunk_emitted=first_chunk_emitted,
                    emit_thinking=True,
                ),
                use_dense=False,
            )
            await orch.initialize_async()
            run_manager = ChatRunManager(
                ttl_seconds=600.0,
                max_buffered_runs=200,
                heartbeat_seconds=15.0,
            )
            app = create_app(
                settings=settings,
                orchestrator=orch,
                run_manager=run_manager,
                auto_initialize=False,
            )
            try:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    create_resp = await client.post(
                        "/api/v1/chat/runs",
                        json={
                            "question": "HMM 컨테이너 당기 매출액은 얼마인가요?",
                            "include_thinking": True,
                            "include_diagnostics": True,
                        },
                    )
                    self.assertEqual(create_resp.status_code, 202)
                    set_cookie = create_resp.headers.get("set-cookie", "").lower()
                    self.assertIn(f"{settings.session_cookie_name}=", set_cookie)
                    self.assertIn("httponly", set_cookie)
                    self.assertIn("samesite=lax", set_cookie)
                    created = create_resp.json()
                    run_id = created["run_id"]
                    run_token = created["run_token"]
                    thread_id = created["thread_id"]
                    turn_id = created.get("turn_id")
                    self.assertTrue(run_id.startswith("run_"))
                    self.assertTrue(len(run_token) >= 20)
                    self.assertTrue(turn_id)
                    self.assertEqual(created["status"], "running")

                    # 시작 즉시 DB에 is_running=1 턴이 기록되어야 한다.
                    running_thread_resp = await client.get(f"/api/v1/threads/{thread_id}")
                    self.assertEqual(running_thread_resp.status_code, 200)
                    running_turns = running_thread_resp.json()["turns"]
                    self.assertEqual(len(running_turns), 1)
                    self.assertEqual(running_turns[0]["turn_id"], turn_id)
                    self.assertEqual(running_turns[0]["run_id"], run_id)
                    self.assertTrue(running_turns[0]["running"])

                    # 1차 구독: 첫 delta까지 수신한 뒤 클라이언트 연결 종료(http.disconnect)를 시뮬레이션한다.
                    (
                        stream_status,
                        stream_headers,
                        first_part_frames,
                    ) = await _asgi_stream_until_delta(
                        app,
                        path=f"/api/v1/chat/runs/{run_id}/stream",
                        headers={"X-Run-Token": run_token},
                    )
                    self.assertEqual(stream_status, 200)
                    self.assertEqual(stream_headers.get("x-accel-buffering"), "no")
                    self.assertTrue(first_part_frames)
                    last_seq = first_part_frames[-1][0]
                    assert last_seq is not None

                    # 클라이언트가 떠난 뒤 게이트를 열어 백그라운드 태스크가 끝까지 실행되게 한다.
                    gate.set()
                    for _ in range(100):
                        thread_resp = await client.get(f"/api/v1/threads/{thread_id}")
                        if thread_resp.status_code == 200:
                            turns_now = thread_resp.json().get("turns") or []
                            if turns_now and not turns_now[0].get("running"):
                                break
                        await asyncio.sleep(0.02)
                    self.assertEqual(thread_resp.status_code, 200)
                    thread_body = thread_resp.json()
                    self.assertEqual(len(thread_body["turns"]), 1)
                    self.assertFalse(thread_body["turns"][0]["running"])
                    self.assertEqual(thread_body["turns"][0]["status"], "sufficient")

                    # 2차 구독: after=<last_seq>로 나머지 프레임만 누락·중복 없이 재구독한다.
                    resume_after = await client.get(
                        f"/api/v1/chat/runs/{run_id}/stream",
                        params={"after": last_seq},
                        headers={"X-Run-Token": run_token},
                    )
                    self.assertEqual(resume_after.status_code, 200)
                    tail_after = _parse_sse_frames(resume_after.text)
                    self.assertTrue(tail_after)
                    self.assertEqual(tail_after[0][0], last_seq + 1)
                    self.assertEqual(tail_after[-1][1], "done")

                    combined = first_part_frames + tail_after
                    seqs = [seq for seq, _, _ in combined]
                    self.assertEqual(seqs, list(range(1, len(combined) + 1)))

                    event_names = [name for _, name, _ in combined]
                    self.assertIn("sources", event_names)
                    self.assertIn("thinking_delta", event_names)
                    self.assertIn("delta", event_names)
                    self.assertIn("diagnostics", event_names)
                    self.assertEqual(event_names[-1], "done")
                    self.assertLess(
                        event_names.index("sources"),
                        event_names.index("delta"),
                    )
                    self.assertLess(
                        event_names.index("delta"),
                        event_names.index("diagnostics"),
                    )

                    done_payload = combined[-1][2]
                    self.assertEqual(
                        done_payload["answer"],
                        thread_body["turns"][0]["answer"],
                    )

                    # 3차 구독: Last-Event-ID 헤더 및 after 혼합 시 더 큰 유효 정수 기준 replay를 검증한다.
                    resume_header = await client.get(
                        f"/api/v1/chat/runs/{run_id}/stream",
                        params={"after": 1},
                        headers={
                            "X-Run-Token": run_token,
                            "Last-Event-ID": str(last_seq),
                        },
                    )
                    self.assertEqual(resume_header.status_code, 200)
                    tail_header = _parse_sse_frames(resume_header.text)
                    self.assertEqual(
                        [s for s, _, _ in tail_header],
                        [s for s, _, _ in tail_after],
                    )
            finally:
                await run_manager.shutdown()
                await orch.shutdown()

    async def test_debug_mode_run_resumes_without_pin_and_charges_budget_once(
        self,
    ) -> None:
        """디버그 PIN으로 시작한 Run은 재구독 시 PIN 없이 X-Run-Token만으로 이어받고 예산은 1회만 차감되어야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp),
                debug_pin="778899",
                require_debug_pin=True,
                daily_chat_limit=5,
            )
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                llm_client=DeterministicMockTutorLLM(
                    model_version="mock-debug-v1",
                    emit_thinking=True,
                    thinking_mode="postthink_b512g",
                    chunk_size=18,
                ),
                use_dense=False,
            )
            await orch.initialize_async()
            run_manager = ChatRunManager()
            app = create_app(
                settings=settings,
                orchestrator=orch,
                run_manager=run_manager,
                auto_initialize=False,
            )
            try:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    # PIN 누락 시 403 거부
                    denied = await client.post(
                        "/api/v1/chat/runs",
                        json={
                            "question": "HMM 당기 매출액은?",
                            "include_diagnostics": True,
                            "include_thinking": True,
                        },
                    )
                    self.assertEqual(denied.status_code, 403)
                    self.assertEqual(orch.storage.get_daily_budget_usage(), 0)

                    # 올바른 PIN으로 Run 시작 -> 일일 예산 1회만 차감
                    started = await client.post(
                        "/api/v1/chat/runs",
                        headers={"X-Debug-Pin": "778899"},
                        json={
                            "question": "HMM 당기 매출액은?",
                            "include_diagnostics": True,
                            "include_thinking": True,
                        },
                    )
                    self.assertEqual(started.status_code, 202)
                    data = started.json()
                    self.assertEqual(orch.storage.get_daily_budget_usage(), 1)

                    # PIN 없이 X-Run-Token만으로 1차·2차 구독
                    first_stream = await client.get(
                        f"/api/v1/chat/runs/{data['run_id']}/stream",
                        headers={"X-Run-Token": data["run_token"]},
                    )
                    self.assertEqual(first_stream.status_code, 200)
                    frames = _parse_sse_frames(first_stream.text)
                    event_names = [ev for _, ev, _ in frames]
                    self.assertIn("thinking_delta", event_names)
                    self.assertIn("diagnostics", event_names)
                    self.assertEqual(event_names[-1], "done")

                    second_stream = await client.get(
                        f"/api/v1/chat/runs/{data['run_id']}/stream",
                        params={"after": 1},
                        headers={"X-Run-Token": data["run_token"]},
                    )
                    self.assertEqual(second_stream.status_code, 200)
                    # 재구독 후에도 일일 예산은 여전히 1회 차감 유지
                    self.assertEqual(orch.storage.get_daily_budget_usage(), 1)
            finally:
                await run_manager.shutdown()
                await orch.shutdown()

    async def test_token_guards_not_found_ttl_eviction_and_heartbeat(self) -> None:
        """X-Run-Token 누락/위조 403, 미존재·TTL 만료 404 및 유휴 heartbeat(: ping)를 검증한다."""
        with TemporaryDirectory() as tmp:
            now = [1000.0]
            settings = self._build_settings(Path(tmp))
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                llm_client=DeterministicMockTutorLLM(chunk_size=32),
                use_dense=False,
            )
            await orch.initialize_async()
            run_manager = ChatRunManager(
                ttl_seconds=30.0,
                max_buffered_runs=10,
                heartbeat_seconds=0.05,
                clock=lambda: now[0],
            )
            app = create_app(
                settings=settings,
                orchestrator=orch,
                run_manager=run_manager,
                auto_initialize=False,
            )
            try:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    # 존재하지 않는 Run -> 404
                    missing_stream = await client.get(
                        "/api/v1/chat/runs/run_missing/stream",
                        headers={"X-Run-Token": "any"},
                    )
                    self.assertEqual(missing_stream.status_code, 404)
                    missing_cancel = await client.post(
                        "/api/v1/chat/runs/run_missing/cancel",
                        headers={"X-Run-Token": "any"},
                    )
                    self.assertEqual(missing_cancel.status_code, 404)

                    created = (
                        await client.post(
                            "/api/v1/chat/runs",
                            json={"question": "HMM 합계 매출액은?"},
                        )
                    ).json()
                    run_id = created["run_id"]
                    run_token = created["run_token"]

                    # 타 세션/무쿠키 클라이언트의 토큰 누락·위조 -> 403
                    async with httpx.AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as outsider:
                        no_token = await outsider.get(f"/api/v1/chat/runs/{run_id}/stream")
                        self.assertEqual(no_token.status_code, 403)
                        bad_token = await outsider.get(
                            f"/api/v1/chat/runs/{run_id}/stream",
                            headers={"X-Run-Token": "forged_token"},
                        )
                        self.assertEqual(bad_token.status_code, 403)
                        bad_cancel = await outsider.post(
                            f"/api/v1/chat/runs/{run_id}/cancel",
                            headers={"X-Run-Token": "forged_token"},
                        )
                        self.assertEqual(bad_cancel.status_code, 403)

                    # 소유 세션 쿠키 단독(무 X-Run-Token) 구독 및 기존 X-Run-Token 구독 모두 200 허용
                    cookie_only_stream = await client.get(f"/api/v1/chat/runs/{run_id}/stream")
                    self.assertEqual(cookie_only_stream.status_code, 200)
                    ok_stream = await client.get(
                        f"/api/v1/chat/runs/{run_id}/stream",
                        headers={"X-Run-Token": run_token},
                    )
                    self.assertEqual(ok_stream.status_code, 200)

                    # TTL 경과 후 자동 청소 -> 404
                    now[0] += 35.0
                    expired = await client.get(
                        f"/api/v1/chat/runs/{run_id}/stream",
                        headers={"X-Run-Token": run_token},
                    )
                    self.assertEqual(expired.status_code, 404)

                # Heartbeat 단위 검증: 유휴 상태일 때 seq 증가 없이 ': ping\n\n' 전송
                hold = asyncio.Event()

                async def _slow_stream() -> AsyncIterator[tuple[str, dict[str, Any]]]:
                    yield ("status", {"stage": "retrieving"})
                    await hold.wait()
                    yield ("done", {"answer": "완료"})

                hb_run = await run_manager.start_run(_slow_stream, thread_id="thread-hb")
                sub = run_manager.subscribe(hb_run.run_id, run_token=hb_run.run_token, after=0)
                first_wire = await anext(sub)
                self.assertTrue(first_wire.startswith("id: 1\n"))
                ping_wire = await anext(sub)
                self.assertEqual(ping_wire, ": ping\n\n")
                hold.set()
                done_wire = await anext(sub)
                self.assertTrue(done_wire.startswith("id: 2\n"))
            finally:
                await run_manager.shutdown()
                await orch.shutdown()

    async def test_explicit_cancel_releases_semaphore_immediately_and_is_idempotent(
        self,
    ) -> None:
        """명시적 cancel 호출 시 max_concurrency=1 세마포어 슬롯이 즉시 해제되고 Langfuse가 cancelled로 마감되며 SQLite에 미저장되어야 한다."""
        with TemporaryDirectory() as tmp:
            block_event = asyncio.Event()
            first_chunk_sent = asyncio.Event()
            fake_openai = _FakeOpenAIClient(
                block_event=block_event,
                first_chunk_sent=first_chunk_sent,
            )
            llm_client = OpenAICompatTutorLLM(
                base_url="http://127.0.0.1:9999/v1",
                api_key="test-key",
                model="test-model",
                model_version="test-openai-v1",
                thinking_mode="p0lock",
                max_concurrency=1,
                client=fake_openai,  # type: ignore[arg-type]
            )
            settings = self._build_settings(
                Path(tmp),
                langfuse_enabled=True,
                langfuse_host="https://cloud.langfuse.com",
                langfuse_public_key="pk-test",
                langfuse_secret_key="sk-test",
            )
            fake_lf = _FakeLangfuseClient()
            from src.service.tracing import ServiceTracer

            tracer = ServiceTracer(settings, client=fake_lf)
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                llm_client=llm_client,
                tracer=tracer,
                use_dense=False,
            )
            await orch.initialize_async()
            run_manager = ChatRunManager()
            app = create_app(
                settings=settings,
                orchestrator=orch,
                run_manager=run_manager,
                auto_initialize=False,
            )
            try:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    run1 = (
                        await client.post(
                            "/api/v1/chat/runs",
                            json={"question": "HMM 당기 매출액은?"},
                        )
                    ).json()
                    await asyncio.wait_for(first_chunk_sent.wait(), timeout=5.0)
                    # 세마포어 슬롯 1/1이 점유된 상태에서 부분 delta가 버퍼에 기록될 때까지 짧게 양보한다.
                    await asyncio.sleep(0.02)

                    cancel_resp = await client.post(
                        f"/api/v1/chat/runs/{run1['run_id']}/cancel",
                        headers={"X-Run-Token": run1["run_token"]},
                    )
                    self.assertEqual(cancel_resp.status_code, 200)
                    self.assertEqual(
                        cancel_resp.json(),
                        {
                            "run_id": run1["run_id"],
                            "status": "cancelled",
                            "cancelled": True,
                        },
                    )

                    # 2회차 호출은 멱등하게 cancelled=False 반환
                    cancel_again = await client.post(
                        f"/api/v1/chat/runs/{run1['run_id']}/cancel",
                        headers={"X-Run-Token": run1["run_token"]},
                    )
                    self.assertEqual(cancel_again.status_code, 200)
                    self.assertEqual(
                        cancel_again.json(),
                        {
                            "run_id": run1["run_id"],
                            "status": "cancelled",
                            "cancelled": False,
                        },
                    )

                    # 원본 OpenAI 스트림 종료 및 cancelled 터미널 이벤트 확인
                    self.assertTrue(fake_openai.streams[0].closed)
                    replay = await client.get(
                        f"/api/v1/chat/runs/{run1['run_id']}/stream",
                        headers={"X-Run-Token": run1["run_token"]},
                    )
                    self.assertEqual(replay.status_code, 200)
                    frames = _parse_sse_frames(replay.text)
                    self.assertEqual(frames[-1][1], "cancelled")
                    cancelled_payload = frames[-1][2]
                    self.assertEqual(cancelled_payload["status"], "cancelled")
                    self.assertIn("HMM 당기 매출액은", cancelled_payload["answer"])
                    self.assertIsInstance(cancelled_payload.get("sources"), list)
                    self.assertGreaterEqual(len(cancelled_payload["sources"]), 1)

                    # 취소된 턴은 DB에 부분 답변·출처가 cancelled=True로 보존되되 슬롯·히스토리·진단은 오염되지 않아야 한다.
                    thread_check = await client.get(f"/api/v1/threads/{run1['thread_id']}")
                    self.assertEqual(thread_check.status_code, 200)
                    cancelled_thread = thread_check.json()
                    self.assertEqual(len(cancelled_thread["turns"]), 1)
                    cancelled_turn = cancelled_thread["turns"][0]
                    self.assertFalse(cancelled_turn["running"])
                    self.assertTrue(cancelled_turn["cancelled"])
                    self.assertIn("HMM 당기 매출액은", cancelled_turn["answer"])
                    self.assertGreaterEqual(len(cancelled_turn["sources"]), 1)
                    self.assertEqual(cancelled_thread["slot_state"], {})
                    self.assertEqual(cancelled_thread["turn_history"], [])

                    diag_check = await client.get(
                        f"/api/v1/threads/{run1['thread_id']}/diagnostics"
                    )
                    self.assertEqual(diag_check.status_code, 200)
                    self.assertEqual(diag_check.json()["diagnostics_by_trace"], {})

                    # Langfuse 루트 스팬이 status="cancelled"로 안전하게 마감되었는지 확인한다.
                    self.assertGreaterEqual(len(fake_lf.root_spans), 1)
                    root_span = fake_lf.root_spans[0]
                    self.assertTrue(root_span.ended)
                    self.assertTrue(
                        any(
                            upd.get("metadata", {}).get("status") == "cancelled"
                            for upd in root_span.updates
                        )
                    )

                    # max_concurrency=1 세마포어 슬롯이 즉시 해제되어 후속 요청이 막히지 않고 완료되어야 한다.
                    run2 = (
                        await client.post(
                            "/api/v1/chat/runs",
                            json={"question": "HMM 컨테이너 당기 매출액은?"},
                        )
                    ).json()
                    run2_stream = await asyncio.wait_for(
                        client.get(
                            f"/api/v1/chat/runs/{run2['run_id']}/stream",
                            headers={"X-Run-Token": run2["run_token"]},
                        ),
                        timeout=5.0,
                    )
                    self.assertEqual(run2_stream.status_code, 200)
                    run2_frames = _parse_sse_frames(run2_stream.text)
                    self.assertEqual(run2_frames[-1][1], "done")
                    self.assertIn("후속 요청 정상 응답", run2_frames[-1][2]["answer"])
            finally:
                await run_manager.shutdown()
                await orch.shutdown()

    async def test_max_buffered_runs_overflow_eviction_and_shutdown_cleanup(self) -> None:
        """max_buffered_runs 초과 시 오래된 완료 Run부터 청소되고 shutdown 시 활성 태스크가 취소되어야 한다."""
        now = [100.0]
        manager = ChatRunManager(
            ttl_seconds=600.0,
            max_buffered_runs=2,
            heartbeat_seconds=15.0,
            clock=lambda: now[0],
        )

        async def _quick_done() -> AsyncIterator[tuple[str, dict[str, Any]]]:
            yield ("done", {"answer": "ok"})

        r1 = await manager.start_run(_quick_done, thread_id="thr-1")
        await asyncio.sleep(0.01)
        now[0] += 1.0
        r2 = await manager.start_run(_quick_done, thread_id="thr-2")
        await asyncio.sleep(0.01)
        now[0] += 1.0
        r3 = await manager.start_run(_quick_done, thread_id="thr-3")
        await asyncio.sleep(0.01)

        # 최대 2건 보관 정책에 따라 가장 오래된 r1은 제거되고 r2·r3는 유지된다.
        from src.service.run_manager import RunNotFoundError

        with self.assertRaises(RunNotFoundError):
            manager.subscribe(r1.run_id, run_token=r1.run_token)
        r2_stream = manager.subscribe(r2.run_id, run_token=r2.run_token)
        self.assertIn("event: done", await anext(r2_stream))
        r3_stream = manager.subscribe(r3.run_id, run_token=r3.run_token)
        self.assertIn("event: done", await anext(r3_stream))

        # 실행 중 태스크가 남아 있을 때 shutdown()이 깔끔히 취소·정리해야 한다.
        blocked = asyncio.Event()

        async def _hang() -> AsyncIterator[tuple[str, dict[str, Any]]]:
            yield ("status", {"stage": "retrieving"})
            await blocked.wait()

        r4 = await manager.start_run(_hang, thread_id="thr-4")
        await asyncio.sleep(0.01)
        await manager.shutdown()
        r4_stream = manager.subscribe(r4.run_id, run_token=r4.run_token)
        frames = [wire async for wire in r4_stream]
        self.assertTrue(any("event: cancelled" in wire for wire in frames))

    async def test_unhandled_stream_exception_emits_sanitized_internal_error(self) -> None:
        """백그라운드 스트림 미처리 예외가 원시 예외 문자열을 클라이언트로 노출하면 안 된다."""
        manager = ChatRunManager(ttl_seconds=60.0, max_buffered_runs=10)

        async def _boom() -> AsyncIterator[tuple[str, dict[str, Any]]]:
            yield ("status", {"stage": "retrieving"})
            raise RuntimeError("secret_internal_stack_path_/opt/findart")

        created = await manager.start_run(_boom, thread_id="thr-boom")
        stream = manager.subscribe(created.run_id, run_token=created.run_token)
        wires = [wire async for wire in stream]
        error_wires = [w for w in wires if "event: error" in w]
        self.assertEqual(len(error_wires), 1)
        self.assertIn('"error_code": "internal_error"', error_wires[0])
        self.assertNotIn("secret_internal_stack_path", error_wires[0])
        self.assertIn("다시 답변", error_wires[0])

    async def test_cookie_only_cancel_retry_in_place_delete_active_and_restart_orphan_reconcile(
        self,
    ) -> None:
        """쿠키 단독 Run 재개·취소, retry_turn_id 제자리 갱신, 삭제 시 활성 Run 취소, 서버 재기동 고아 running 턴 정리를 검증한다."""
        with TemporaryDirectory() as tmp:
            gate = asyncio.Event()
            first_chunk_emitted = asyncio.Event()
            settings = self._build_settings(Path(tmp))
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                llm_client=_GatedMockTutorLLM(
                    gate=gate,
                    first_chunk_emitted=first_chunk_emitted,
                    emit_thinking=False,
                ),
                use_dense=False,
            )
            await orch.initialize_async()
            run_manager = ChatRunManager()
            app = create_app(
                settings=settings,
                orchestrator=orch,
                run_manager=run_manager,
                auto_initialize=False,
            )
            saved_cookies: dict[str, str] = {}
            orphan_thread_id = ""
            orphan_turn_id = ""
            try:
                transport = httpx.ASGITransport(app=app)
                async with (
                    httpx.AsyncClient(transport=transport, base_url="http://test") as client_a,
                    httpx.AsyncClient(transport=transport, base_url="http://test") as client_b,
                ):
                    # 1) 첫 Run 생성 및 첫 delta 대기 -> 쿠키 단독 취소
                    r1_resp = await client_a.post(
                        "/api/v1/chat/runs",
                        json={"question": "HMM 컨테이너 당기 매출액은?"},
                    )
                    self.assertEqual(r1_resp.status_code, 202)
                    r1 = r1_resp.json()
                    self.assertTrue(r1["turn_id"])
                    await asyncio.wait_for(first_chunk_emitted.wait(), timeout=5.0)
                    self.assertTrue(run_manager.is_run_active(r1["run_id"]))
                    self.assertEqual(
                        run_manager.active_run_ids_for_thread(r1["thread_id"]),
                        {r1["run_id"]},
                    )

                    # 타 세션 클라이언트는 쿠키 단독으로도 취소/구독 불가(403)
                    b_stream = await client_b.get(f"/api/v1/chat/runs/{r1['run_id']}/stream")
                    self.assertEqual(b_stream.status_code, 403)
                    b_cancel = await client_b.post(f"/api/v1/chat/runs/{r1['run_id']}/cancel")
                    self.assertEqual(b_cancel.status_code, 403)

                    # 소유 세션 쿠키 단독(무 X-Run-Token) 취소 성공
                    cancel_res = await client_a.post(f"/api/v1/chat/runs/{r1['run_id']}/cancel")
                    self.assertEqual(cancel_res.status_code, 200)
                    self.assertTrue(cancel_res.json()["cancelled"])
                    self.assertFalse(run_manager.is_run_active(r1["run_id"]))

                    # 2) retry_turn_id로 동일 턴 제자리 재시도 (게이트 해제 상태에서 완료)
                    gate.set()
                    r2_resp = await client_a.post(
                        "/api/v1/chat/runs",
                        json={
                            "question": "HMM 컨테이너 당기 매출액은?",
                            "thread_id": r1["thread_id"],
                            "retry_turn_id": r1["turn_id"],
                        },
                    )
                    self.assertEqual(r2_resp.status_code, 202)
                    r2 = r2_resp.json()
                    self.assertEqual(r2["thread_id"], r1["thread_id"])
                    self.assertEqual(r2["turn_id"], r1["turn_id"])

                    # 쿠키 단독 스트림 구독으로 완료까지 수신
                    r2_stream = await client_a.get(f"/api/v1/chat/runs/{r2['run_id']}/stream")
                    self.assertEqual(r2_stream.status_code, 200)
                    r2_frames = _parse_sse_frames(r2_stream.text)
                    self.assertEqual(r2_frames[-1][1], "done")

                    thread_after_retry = (
                        await client_a.get(f"/api/v1/threads/{r1['thread_id']}")
                    ).json()
                    self.assertEqual(len(thread_after_retry["turns"]), 1)
                    retried_turn = thread_after_retry["turns"][0]
                    self.assertEqual(retried_turn["turn_id"], r1["turn_id"])
                    self.assertEqual(retried_turn["turn_index"], 1)
                    self.assertFalse(retried_turn["running"])
                    self.assertFalse(retried_turn["cancelled"])
                    self.assertEqual(retried_turn["status"], "sufficient")
                    self.assertEqual(retried_turn["model_version"], "mock-resumable-v1")
                    self.assertIsNotNone(retried_turn["latency_ms"])

                    # 3) 실행 중인 스레드 삭제 시 활성 Run 취소 + DB 삭제 확인
                    gate.clear()
                    first_chunk_emitted.clear()
                    r3 = (
                        await client_a.post(
                            "/api/v1/chat/runs",
                            json={"question": "HMM 합계 매출액은?"},
                        )
                    ).json()
                    await asyncio.wait_for(first_chunk_emitted.wait(), timeout=5.0)
                    self.assertTrue(run_manager.is_run_active(r3["run_id"]))
                    del_res = await client_a.delete(f"/api/v1/threads/{r3['thread_id']}")
                    self.assertEqual(del_res.status_code, 200)
                    self.assertFalse(run_manager.is_run_active(r3["run_id"]))
                    self.assertEqual(
                        (await client_a.get(f"/api/v1/threads/{r3['thread_id']}")).status_code,
                        404,
                    )

                    # 4) 서버 재기동 고아 running 턴 시뮬레이션용 스레드 생성
                    saved_cookies = dict(client_a.cookies)
                    owner_cookie = saved_cookies[settings.session_cookie_name]
                    from src.service.storage import hash_session_token

                    orphan_started = orch.storage.start_turn(
                        "thr-restart-orphan",
                        owner_token_hash=hash_session_token(owner_cookie),
                        question="재기동 전 진행 중 질문",
                        run_id="run_crashed_before_restart",
                        is_running=True,
                    )
                    orphan_thread_id = orphan_started["thread_id"]
                    orphan_turn_id = orphan_started["turn_id"]
            finally:
                await run_manager.shutdown()
                await orch.shutdown()

            # 동일 SQLite DB 위에 새 오케스트레이터·새 ChatRunManager로 서버 재기동 시뮬레이션
            orch2 = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                llm_client=DeterministicMockTutorLLM(chunk_size=16),
                use_dense=False,
            )
            await orch2.initialize_async()
            run_manager2 = ChatRunManager()
            app2 = create_app(
                settings=settings,
                orchestrator=orch2,
                run_manager=run_manager2,
                auto_initialize=False,
            )
            try:
                transport2 = httpx.ASGITransport(app=app2)
                async with httpx.AsyncClient(
                    transport=transport2,
                    base_url="http://test",
                    cookies=saved_cookies,
                ) as client_restarted:
                    reconciled_resp = await client_restarted.get(
                        f"/api/v1/threads/{orphan_thread_id}"
                    )
                    self.assertEqual(reconciled_resp.status_code, 200)
                    turns = reconciled_resp.json()["turns"]
                    self.assertEqual(len(turns), 1)
                    self.assertEqual(turns[0]["turn_id"], orphan_turn_id)
                    self.assertFalse(turns[0]["running"])
                    self.assertTrue(turns[0]["cancelled"])
                    self.assertEqual(turns[0]["status"], "model_call_failed")
                    self.assertEqual(turns[0]["error_code"], "run_interrupted")
            finally:
                await run_manager2.shutdown()
                await orch2.shutdown()


if __name__ == "__main__":
    unittest.main()
