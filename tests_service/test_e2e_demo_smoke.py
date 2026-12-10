"""FinDart 공시 챗봇 풀스택 E2E 스모크 테스트."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any, Self
from unittest.mock import patch

import httpx
import uvicorn
from fastapi.testclient import TestClient

from src.service.app import create_app
from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.config import ServiceSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIST_DIR = REPO_ROOT / "web" / "dist"


def _sample_e2e_docs() -> list[dict[str, Any]]:
    """풀스택 2턴 스트리밍·온디맨드 원문 조회 검증용 합성 공시 문서를 반환한다."""
    hmm_text = (
        "## 1. 영업실적 요약\n"
        "(단위 : 백만원, %)\n"
        "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 |\n"
        "| --- | --- | ---: | ---: |\n"
        "| 컨테이너 | 연결 | 10,147,727 | 8,200,000 |\n"
        "| 벌크 | 연결 | 1,337,434 | 1,007,669 |\n"
        "| 합계 | | 11,700,224 | 8,400,969 |\n"
    )
    kia_text = "## 1. 생산실적\n기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.\n"
    return [
        {
            "document_id": "doc_hmm_e2e_1",
            "text": hmm_text,
            "source_references": [
                {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_kia_e2e_2",
            "text": kia_text,
            "source_references": [
                {"source_doc_id": 3001, "company": "기아", "doc_type": "사업보고서"}
            ],
        },
    ]


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """SSE 응답 본문을 (event, data) 목록으로 파싱한다."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _parse_sse_frames_with_id(raw_body: str) -> list[tuple[int | None, str, dict[str, Any]]]:
    """SSE 응답 본문을 (seq_id, event, data) 목록으로 파싱한다."""
    frames: list[tuple[int | None, str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        seq_id: int | None = None
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("id:"):
                raw_id = line.split(":", 1)[1].strip()
                if raw_id.isdigit():
                    seq_id = int(raw_id)
            elif line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            frames.append((seq_id, event_name, json.loads("\n".join(data_lines))))
    return frames


class _LocalMockTutorServer:
    """로컬에서 OpenAI 호환 /v1/chat/completions SSE 스트림을 제공하는 모의 튜터 서버."""

    def __init__(self, chunk_delay_sec: float = 0.0) -> None:
        self.chunk_delay_sec = chunk_delay_sec
        self.hold_event: threading.Event | None = None
        self.received_bodies: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        """모의 튜터 서버의 OpenAI 호환 기본 URL을 반환한다."""
        assert self._server is not None
        host, port = self._server.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}/v1"

    def __enter__(self) -> Self:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw)
                parent.received_bodies.append(body)

                messages = body.get("messages") or []
                user_text = str(messages[-1].get("content", "")) if messages else ""
                if "오래테크" in user_text and "8,888" in user_text:
                    if "1,234" in user_text:
                        chunks = [
                            "<think>오래테크 공시 영업이익 및 신규 수주 확인</think>",
                            "오래테크의 2025년 연결 영업이익은 8,888억원이며, ",
                            "신규 수주액은 1,234억원입니다.",
                        ]
                    else:
                        chunks = [
                            "<think>오래테크 공시 영업이익 확인</think>",
                            "오래테크의 2025년 연결 영업이익은 8,888억원입니다.",
                        ]
                elif "배당성향" in user_text:
                    chunks = [
                        "<think>공시 본문에 배당성향 수치가 없음</think>",
                        "문서에 근거가 없습니다.",
                    ]
                elif "LG전자" in user_text:
                    chunks = [
                        "<think>LG전자 사업보고서 연결 매출 확인</think>",
                        "LG전자의 2024년 연결 매출액은 ",
                        "87,728,182백만원입니다.",
                    ]
                elif "삼성전자" in user_text:
                    chunks = [
                        "<think>삼성전자 사업보고서 연결 매출 확인</think>",
                        "삼성전자의 2024년 연결 매출액은 ",
                        "300,870,903백만원입니다.",
                    ]
                elif "생산실적" in user_text:
                    chunks = [
                        "<think>기아 사업보고서 생산실적 확인</think>",
                        "기아의 2024년 글로벌 총 생산실적은 ",
                        "2,792,385대입니다.",
                    ]
                elif "합계 매출액" in user_text:
                    chunks = [
                        "<thi",
                        "nk>HMM 합계 행 확인</think>",
                        "HMM의 당기 합계 매출액은 ",
                        "11,700,224백만원입니다.",
                    ]
                else:
                    chunks = [
                        "<think>컨테이너 연결 매출 확인</th",
                        "ink>HMM의 당기 컨테이너 매출액은 ",
                        "10,147,727백만원입니다.",
                    ]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for idx, token in enumerate(chunks):
                    if parent.chunk_delay_sec > 0:
                        time.sleep(parent.chunk_delay_sec)
                    payload = {
                        "id": f"chatcmpl-e2e-{idx}",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": body.get("model", "mock-14b"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": token},
                                "finish_reason": None,
                            }
                        ],
                    }
                    try:
                        self.wfile.write(
                            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
                        )
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    if idx == 0 and parent.hold_event is not None:
                        # 취소 테스트 시 첫 청크 이후 명시적 해제 전까지 스트림 종료를 결정론적으로 지연한다.
                        parent.hold_event.wait(timeout=5.0)
                done_payload = {
                    "id": "chatcmpl-e2e-final",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": body.get("model", "mock-14b"),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
                }
                try:
                    self.wfile.write(
                        f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n".encode()
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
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


def _playwright_available() -> bool:
    """현재 파이썬 환경에서 Playwright 모듈 사용 가능 여부를 확인한다."""
    if importlib.util.find_spec("playwright") is None:
        return False
    return importlib.util.find_spec("playwright.sync_api") is not None


def _is_e2e_required() -> bool:
    """FINDART_REQUIRE_E2E 환경변수가 명시적 강제 모드로 설정되었는지 확인한다."""
    raw = os.environ.get("FINDART_REQUIRE_E2E", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _ensure_playwright_or_skip(test_case: unittest.TestCase, reason: str) -> None:
    """Playwright 미설치 시 FINDART_REQUIRE_E2E 설정에 따라 명시적 실패 또는 건너뛰기를 수행한다."""
    if _playwright_available():
        return
    if _is_e2e_required():
        test_case.fail(
            f"FINDART_REQUIRE_E2E=1 모드에서 Playwright가 필요합니다({reason}). "
            "설치 방법: `uv sync --extra e2e && uv run playwright install chromium`"
        )
    test_case.skipTest(reason)


def _launch_chromium_or_skip(test_case: unittest.TestCase, playwright_ctx: Any) -> Any:
    """Chromium을 실행하며 브라우저 바이너리 미설치 시 FINDART_REQUIRE_E2E에 따라 실패 또는 건너뛴다."""
    try:
        return playwright_ctx.chromium.launch(headless=True)
    except Exception as exc:
        if "Executable doesn't exist" not in str(exc):
            raise
        if _is_e2e_required():
            test_case.fail(
                "FINDART_REQUIRE_E2E=1 모드에서 Playwright Chromium 브라우저 바이너리가 필요합니다. "
                "설치 방법: `uv run playwright install chromium`"
            )
        test_case.skipTest(
            "Playwright Chromium 브라우저 바이너리가 설치되지 않아 브라우저 스모크를 건너뜁니다."
        )


def _pick_free_port() -> int:
    """로컬 루프백에서 사용 가능한 임시 TCP 포트를 할당한다."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class E2EDemoSmokeTests(unittest.TestCase):
    """SPA·FastAPI·로컬 모의 튜터 14B 서버의 풀스택 E2E 동작을 검증한다."""

    def _build_app(
        self,
        tmp_dir: Path,
        tutor_base_url: str,
        *,
        static_dir: Path | None = None,
        require_debug_pin: bool = False,
        debug_pin: str | None = "2026",
        docs: list[dict[str, Any]] | None = None,
        gatekeeper_client: Any | None = None,
        tool_client: Any | None = None,
    ) -> Any:
        """로컬 모의 튜터 서버와 정적 SPA 디렉터리에 연결된 FastAPI 앱을 생성한다."""
        settings = ServiceSettings.load("test", env={}).model_copy(
            update={
                "default_profile": "adaptive_crag",
                "tutor_llm_provider": "openai_compat",
                "tutor_llm_base_url": tutor_base_url,
                "tutor_llm_api_key": "test-tutor-key",
                "tutor_llm_model": "qwen3-14b-e2e-mock",
                "tutor_llm_model_version": "qwen3-14b-e2e-mock",
                "dense_backend": "none",
                "langfuse_enabled": False,
                "require_debug_pin": require_debug_pin,
                "debug_pin": debug_pin,
                "runtime_dir": tmp_dir / "runtime",
                "static_dir": static_dir if static_dir is not None else WEB_DIST_DIR,
                "docs_enabled": False,
                "daily_chat_limit": 50,
                "rate_limit_per_min": 30,
            }
        )
        orchestrator = FinDartChatOrchestrator(
            settings,
            docs=docs if docs is not None else _sample_e2e_docs(),
            tool_client=tool_client,
            gatekeeper_client=gatekeeper_client,
        )
        return create_app(settings=settings, orchestrator=orchestrator, auto_initialize=True)

    def test_fullstack_spa_health_2turn_sse_docs_and_feedback(self) -> None:
        """합성 dist/ 기반 SPA 서빙, 헬스체크, 2턴 SSE 스트리밍, 온디맨드 공시 원문 및 피드백을 검증한다."""
        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            tmp_dir = Path(tmp_raw)
            synthetic_dist = tmp_dir / "dist"
            (synthetic_dist / "assets").mkdir(parents=True, exist_ok=True)
            (synthetic_dist / "index.html").write_text(
                '<!doctype html><html><body><div id="root"></div>'
                '<script type="module" src="/assets/app.js"></script></body></html>',
                encoding="utf-8",
            )
            (synthetic_dist / "assets" / "app.js").write_text(
                'console.log("findart-synthetic-spa");\n',
                encoding="utf-8",
            )
            app = self._build_app(tmp_dir, mock_tutor.base_url, static_dir=synthetic_dist)
            with TestClient(app) as client:
                # 1. SPA HTML 및 해시 자산 immutable 캐시 검증
                spa_res = client.get("/")
                self.assertEqual(spa_res.status_code, 200)
                self.assertIn("text/html", spa_res.headers.get("content-type", ""))
                self.assertIn('id="root"', spa_res.text)

                asset_match = re.search(r"/assets/[A-Za-z0-9._-]+\.js", spa_res.text)
                self.assertIsNotNone(asset_match)
                assert asset_match is not None
                asset_res = client.get(asset_match.group(0))
                self.assertEqual(asset_res.status_code, 200)
                self.assertIn("immutable", asset_res.headers.get("cache-control", ""))

                # 2. /api/health/ready 200 ready 검증
                health_res = client.get("/api/health/ready")
                self.assertEqual(health_res.status_code, 200)
                health = health_res.json()
                self.assertEqual(health["status"], "ready")
                self.assertTrue(health["ready"])
                self.assertEqual(health["document_count"], 2)
                self.assertEqual(health["llm_provider"], "openai_compat")
                self.assertTrue(health["pin_required"])

                # 3. 1턴 SSE 스트리밍 (디버그 진단 + thinking 분리 검증)
                thread_id = "e2e-thread-hmm"
                turn1_res = client.post(
                    "/api/v1/chat/stream",
                    headers={"X-Debug-Pin": "2026"},
                    json={
                        "question": "HMM의 당기 컨테이너 매출액은 얼마인가요?",
                        "thread_id": thread_id,
                        "include_diagnostics": True,
                        "include_thinking": True,
                    },
                )
                self.assertEqual(turn1_res.status_code, 200)
                self.assertEqual(turn1_res.headers.get("x-accel-buffering"), "no")
                turn1_events = _parse_sse_events(turn1_res.text)
                event_names = [name for name, _ in turn1_events]
                self.assertEqual(event_names[0], "status")
                self.assertIn("sources", event_names)
                self.assertIn("thinking_delta", event_names)
                self.assertIn("delta", event_names)
                self.assertIn("diagnostics", event_names)
                self.assertEqual(event_names[-1], "done")
                self.assertLess(event_names.index("status"), event_names.index("sources"))

                turn1_done = dict(turn1_events)["done"]
                self.assertEqual(turn1_done["status"], "sufficient")
                self.assertIn("10,147,727", turn1_done["answer"])
                self.assertNotIn("<think>", turn1_done["answer"])
                self.assertNotIn("</think>", turn1_done["answer"])
                turn1_sources = dict(turn1_events)["sources"]["sources"]
                self.assertGreaterEqual(len(turn1_sources), 1)
                first_doc_id = turn1_sources[0]["document_id"]
                self.assertEqual(first_doc_id, "doc_hmm_e2e_1")

                # 4. 2턴 후속 질의 SSE 스트리밍 (멀티턴 슬롯·스레드 유지 검증)
                turn2_res = client.post(
                    "/api/v1/chat/stream",
                    json={
                        "question": "그럼 합계 매출액은 얼마인가요?",
                        "thread_id": thread_id,
                    },
                )
                self.assertEqual(turn2_res.status_code, 200)
                turn2_events = _parse_sse_events(turn2_res.text)
                turn2_done = dict(turn2_events)["done"]
                self.assertEqual(turn2_done["status"], "sufficient")
                self.assertIn("11,700,224", turn2_done["answer"])
                self.assertEqual(len(mock_tutor.received_bodies), 2)

                thread_res = client.get(f"/api/v1/threads/{thread_id}")
                self.assertEqual(thread_res.status_code, 200)
                thread_body = thread_res.json()
                self.assertEqual(len(thread_body["turns"]), 2)
                self.assertEqual(thread_body["slot_state"].get("plan", {}).get("company"), "HMM")

                # 5. 온디맨드 공시 원문 조회 (/api/v1/docs/{id})
                doc_res = client.get(f"/api/v1/docs/{first_doc_id}")
                self.assertEqual(doc_res.status_code, 200)
                doc_body = doc_res.json()
                self.assertEqual(doc_body["document_id"], first_doc_id)
                self.assertEqual(doc_body["company"], "HMM")
                self.assertIn("10,147,727", doc_body["text"])
                self.assertGreaterEqual(len(doc_body["outline"]), 1)

                # 6. 사용자 피드백 저장 (/api/v1/feedback)
                fb_res = client.post(
                    "/api/v1/feedback",
                    json={
                        "trace_id": turn1_done["trace_id"],
                        "rating": "up",
                        "comment": "E2E 스모크 확인",
                    },
                )
                self.assertEqual(fb_res.status_code, 200)
                self.assertTrue(fb_res.json()["ok"])

    def test_fullstack_general_no_evidence_and_source_attribution_regression(self) -> None:
        """일상 인사 단락, 14B 근거 부재 사후 보정 및 다중 후보 중 실제 참고 출처 축소 노출을 풀스택 SSE로 검증한다."""
        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            app = self._build_app(Path(tmp_raw), mock_tutor.base_url)
            with TestClient(app) as client:
                # 1. 일상 인사: status='general', sources=[], 14B 미호출
                general_res = client.post(
                    "/api/v1/chat/stream",
                    json={
                        "question": "안녕하세요",
                        "thread_id": "e2e-thread-general",
                    },
                )
                self.assertEqual(general_res.status_code, 200)
                general_events = _parse_sse_events(general_res.text)
                general_done = dict(general_events)["done"]
                self.assertEqual(general_done["status"], "general")
                self.assertEqual(general_done["sources"], [])
                self.assertTrue(general_done["answer"].strip())
                self.assertEqual(len(mock_tutor.received_bodies), 0)

                # 2. 14B 근거 부재 답변: status='evidence_insufficient', sources=[], 안내 보강
                no_ev_res = client.post(
                    "/api/v1/chat/stream",
                    json={
                        "question": "HMM의 2024년 배당성향은 얼마인가요?",
                        "thread_id": "e2e-thread-no-evidence",
                    },
                )
                self.assertEqual(no_ev_res.status_code, 200)
                no_ev_events = _parse_sse_events(no_ev_res.text)
                no_ev_done = dict(no_ev_events)["done"]
                no_ev_deltas = "".join(
                    payload.get("delta", "")
                    for event_name, payload in no_ev_events
                    if event_name == "delta"
                )
                self.assertEqual(len(mock_tutor.received_bodies), 1)
                self.assertEqual(no_ev_done["status"], "evidence_insufficient")
                self.assertEqual(no_ev_done["sources"], [])
                self.assertIn("문서에 근거가 없습니다.", no_ev_done["answer"])
                self.assertGreater(len(no_ev_done["answer"]), len("문서에 근거가 없습니다."))
                self.assertEqual(no_ev_deltas, no_ev_done["answer"])

                # 3. 다중 후보 중 실제 참고 출처 축소 노출 (초기 2건 -> 최종 기아 1건)
                attr_res = client.post(
                    "/api/v1/chat/stream",
                    headers={"X-Debug-Pin": "2026"},
                    json={
                        "question": "HMM과 기아의 2024년 사업보고서 생산실적은 얼마인가요?",
                        "thread_id": "e2e-thread-attribution",
                        "profile": "bm25_top3",
                    },
                )
                self.assertEqual(attr_res.status_code, 200)
                attr_events = _parse_sse_events(attr_res.text)
                attr_map = dict(attr_events)
                initial_sources = attr_map["sources"]["sources"]
                final_done = attr_map["done"]
                final_sources = final_done["sources"]
                self.assertEqual(len(mock_tutor.received_bodies), 2)
                self.assertEqual(final_done["status"], "sufficient")
                self.assertIn("2,792,385", final_done["answer"])
                self.assertGreaterEqual(len(initial_sources), 2)
                self.assertEqual(
                    {src["document_id"] for src in initial_sources},
                    {"doc_hmm_e2e_1", "doc_kia_e2e_2"},
                )
                self.assertEqual(len(final_sources), 1)
                self.assertEqual(final_sources[0]["document_id"], "doc_kia_e2e_2")
                self.assertEqual(final_sources[0]["source_id"], "S1")
                self.assertEqual(final_sources[0]["rank"], 1)

    def test_fullstack_resumable_run_disconnect_resume_cancel_and_sqlite_fallback(self) -> None:
        """재개 가능 Runs API의 중간 끊김·after 재개·명시적 중단·만료 시 SQLite 스레드 복구를 E2E 검증한다."""
        with (
            TemporaryDirectory() as tmp_raw,
            _LocalMockTutorServer(chunk_delay_sec=0.06) as mock_tutor,
        ):
            tmp_dir = Path(tmp_raw)
            app = self._build_app(tmp_dir, mock_tutor.base_url)
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()

            run_id = ""
            run_token = ""
            thread_id = ""
            session_cookie_name = "findart_sid"
            session_cookie_value = ""
            done_trace_id = ""
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with httpx.Client(
                    base_url=f"http://127.0.0.1:{port}",
                    trust_env=False,
                    timeout=15.0,
                ) as client:
                    # 0. 무쿠키 스레드 목록 조회는 DB 쓰기·쿠키 발급 없이 빈 배열을 반환해야 한다.
                    empty_list_res = client.get("/api/v1/threads")
                    self.assertEqual(empty_list_res.status_code, 200)
                    self.assertEqual(empty_list_res.json()["threads"], [])
                    self.assertNotIn(session_cookie_name, client.cookies)

                    # 1. 백그라운드 Run 시작 (202 Accepted, 익명 세션 쿠키 지연 발급 + 서버 thread_id/turn_id 발급)
                    start_res = client.post(
                        "/api/v1/chat/runs",
                        json={
                            "question": "HMM의 당기 컨테이너 매출액은 얼마인가요?",
                        },
                    )
                    self.assertEqual(start_res.status_code, 202)
                    started = start_res.json()
                    run_id = started["run_id"]
                    run_token = started["run_token"]
                    thread_id = started["thread_id"]
                    self.assertTrue(bool(thread_id))
                    self.assertTrue(bool(started.get("turn_id")))
                    self.assertEqual(started["status"], "running")
                    session_cookie_value = client.cookies.get(session_cookie_name, "")
                    self.assertTrue(
                        bool(session_cookie_value), "익명 세션 쿠키가 발급되어야 합니다."
                    )

                    # 2. 스트림을 일부만 수신한 뒤 연결을 강제 종료(새로고침 시뮬레이션, 쿠키 단독 인증)
                    part1_frames: list[tuple[int | None, str, dict[str, Any]]] = []
                    with client.stream(
                        "GET",
                        f"/api/v1/chat/runs/{run_id}/stream",
                        params={"after": 0},
                    ) as stream_res:
                        self.assertEqual(stream_res.status_code, 200)
                        buffer_lines: list[str] = []
                        for line in stream_res.iter_lines():
                            if line == "":
                                if buffer_lines:
                                    parsed = _parse_sse_frames_with_id("\n".join(buffer_lines))
                                    part1_frames.extend(parsed)
                                    buffer_lines = []
                                    if len(part1_frames) >= 2:
                                        break
                            else:
                                buffer_lines.append(line)

                    self.assertGreaterEqual(len(part1_frames), 2)
                    last_seq = part1_frames[-1][0]
                    self.assertIsNotNone(last_seq)
                    assert last_seq is not None

                    # 3. after=last_seq로 쿠키 단독 재구독해 누락·중복 없이 완료까지 수신
                    resume_res = client.get(
                        f"/api/v1/chat/runs/{run_id}/stream",
                        params={"after": last_seq},
                    )
                    self.assertEqual(resume_res.status_code, 200)
                    part2_frames = _parse_sse_frames_with_id(resume_res.text)
                    self.assertGreaterEqual(len(part2_frames), 1)
                    self.assertEqual(part2_frames[-1][1], "done")

                    all_frames = part1_frames + part2_frames
                    all_seqs = [seq for seq, _, _ in all_frames]
                    self.assertEqual(all_seqs, list(range(1, len(all_frames) + 1)))

                    done_payload = part2_frames[-1][2]
                    done_trace_id = done_payload["trace_id"]
                    self.assertEqual(done_payload["status"], "sufficient")
                    self.assertIn("10,147,727", done_payload["answer"])

                    # 4. SQLite 스레드 목록·상세에 완료 턴이 정확히 영속화되었는지 확인
                    list_res = client.get("/api/v1/threads")
                    self.assertEqual(list_res.status_code, 200)
                    listed_ids = [item["thread_id"] for item in list_res.json()["threads"]]
                    self.assertIn(thread_id, listed_ids)

                    thread_res = client.get(f"/api/v1/threads/{thread_id}")
                    self.assertEqual(thread_res.status_code, 200)
                    thread_body = thread_res.json()
                    self.assertEqual(len(thread_body["turns"]), 1)
                    self.assertEqual(thread_body["turns"][0]["trace_id"], done_trace_id)
                    self.assertIn("10,147,727", thread_body["turns"][0]["answer"])

                    # 5. 명시적 취소 엔드포인트 및 cancelled 터미널 이벤트 검증 (X-Run-Token 하위 호환 병행 확인)
                    cancel_gate = threading.Event()
                    mock_tutor.hold_event = cancel_gate
                    try:
                        cancel_start = client.post(
                            "/api/v1/chat/runs",
                            json={
                                "question": "HMM의 합계 매출액은 얼마인가요?",
                            },
                        )
                        self.assertEqual(cancel_start.status_code, 202)
                        cancel_data = cancel_start.json()
                        cancel_res = client.post(
                            f"/api/v1/chat/runs/{cancel_data['run_id']}/cancel",
                            headers={"X-Run-Token": cancel_data["run_token"]},
                        )
                        self.assertEqual(cancel_res.status_code, 200)
                        self.assertEqual(cancel_res.json()["status"], "cancelled")
                        self.assertTrue(cancel_res.json()["cancelled"])
                    finally:
                        cancel_gate.set()
                        mock_tutor.hold_event = None

                    cancel_stream = client.get(
                        f"/api/v1/chat/runs/{cancel_data['run_id']}/stream",
                        params={"after": 0},
                        headers={"X-Run-Token": cancel_data["run_token"]},
                    )
                    self.assertEqual(cancel_stream.status_code, 200)
                    cancel_frames = _parse_sse_frames_with_id(cancel_stream.text)
                    self.assertTrue(any(ev == "cancelled" for _, ev, _ in cancel_frames))
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

            # 6. 서버 재기동(인메모리 버퍼 만료) 후 무쿠키·타 세션 404 격리 및 동일 쿠키 SQLite 복구 검증
            restarted_app = self._build_app(tmp_dir, mock_tutor.base_url)
            with TestClient(restarted_app) as restarted_client:
                # 6-1. 무쿠키 요청은 빈 목록 및 404 fail-closed 격리
                self.assertEqual(restarted_client.get("/api/v1/threads").json()["threads"], [])
                self.assertEqual(
                    restarted_client.get(f"/api/v1/threads/{thread_id}").status_code, 404
                )
                self.assertEqual(
                    restarted_client.delete(f"/api/v1/threads/{thread_id}").status_code, 404
                )

                # 6-2. 타 세션 쿠키 발급 후 원 소유자 스레드 조회·삭제 404 격리
                other_chat = restarted_client.post(
                    "/api/v1/chat",
                    json={"question": "기아의 2024년 글로벌 총 생산실적은 얼마인가요?"},
                )
                self.assertEqual(other_chat.status_code, 200)
                self.assertNotEqual(
                    restarted_client.cookies.get(session_cookie_name), session_cookie_value
                )
                self.assertEqual(
                    restarted_client.get(f"/api/v1/threads/{thread_id}").status_code, 404
                )
                self.assertEqual(
                    restarted_client.delete(f"/api/v1/threads/{thread_id}").status_code, 404
                )

                # 6-3. 동일 세션 쿠키로 전환 시 만료 Run 404 → SQLite 스레드 목록·상세 정상 복구
                restarted_client.cookies.clear()
                restarted_client.cookies.set(session_cookie_name, session_cookie_value)
                expired_res = restarted_client.get(
                    f"/api/v1/chat/runs/{run_id}/stream",
                    params={"after": 0},
                    headers={"X-Run-Token": run_token},
                )
                self.assertEqual(expired_res.status_code, 404)

                owner_list = restarted_client.get("/api/v1/threads")
                self.assertEqual(owner_list.status_code, 200)
                self.assertIn(
                    thread_id,
                    [item["thread_id"] for item in owner_list.json()["threads"]],
                )

                fallback_thread = restarted_client.get(f"/api/v1/threads/{thread_id}")
                self.assertEqual(fallback_thread.status_code, 200)
                recovered = fallback_thread.json()
                self.assertEqual(len(recovered["turns"]), 1)
                self.assertEqual(recovered["turns"][0]["trace_id"], done_trace_id)
                self.assertIn("10,147,727", recovered["turns"][0]["answer"])

    def test_playwright_reload_during_stream_recovery_smoke(self) -> None:
        """Playwright Chromium으로 스트리밍 도중 브라우저 새로고침 시 답변 자동 재개 복구를 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 새로고침 재개 브라우저 스모크를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        with (
            TemporaryDirectory() as tmp_raw,
            _LocalMockTutorServer(chunk_delay_sec=0.15) as mock_tutor,
        ):
            app = self._build_app(Path(tmp_raw), mock_tutor.base_url)
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        page.on("pageerror", lambda err: page_errors.append(str(err)))
                        # 구 localStorage 키가 남아 있어도 부팅 시 자동 정리되는지 함께 검증한다.
                        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
                        page.evaluate(
                            """() => {
                                window.localStorage.setItem('findart:chat:threads:v1', '[{"id":"legacy"}]');
                                window.localStorage.setItem('findart:chat:active-thread:v1', 'legacy');
                            }"""
                        )
                        page.reload(wait_until="networkidle")
                        self.assertIsNone(
                            page.evaluate(
                                "() => window.localStorage.getItem('findart:chat:threads:v1')"
                            )
                        )
                        self.assertIsNone(
                            page.evaluate(
                                "() => window.localStorage.getItem('findart:chat:active-thread:v1')"
                            )
                        )

                        question = "HMM의 당기 컨테이너 매출액은 얼마인가요?"
                        textarea = page.locator("textarea").first
                        textarea.fill(question)
                        textarea.press("Enter")

                        # 서버 발급 thread_id가 URL ?thread=<id>에 반영될 때까지 대기한다.
                        page.wait_for_function(
                            """() => {
                                const tid = new URLSearchParams(window.location.search).get('thread');
                                return Boolean(tid && !tid.startsWith('pending-thread-'));
                            }""",
                            timeout=5000,
                        )
                        active_thread_id = page.evaluate(
                            "() => new URLSearchParams(window.location.search).get('thread')"
                        )
                        self.assertTrue(bool(active_thread_id))

                        # localStorage에 대화·runToken이 0건임을 확인한다.
                        storage_dump = page.evaluate(
                            """() => Object.fromEntries(
                                Object.keys(window.localStorage).map((k) => [k, window.localStorage.getItem(k)])
                            )"""
                        )
                        self.assertNotIn("findart:chat:threads:v1", storage_dump)
                        self.assertNotIn("findart:chat:active-thread:v1", storage_dump)
                        serialized_storage = json.dumps(storage_dump, ensure_ascii=False)
                        self.assertNotIn("runToken", serialized_storage)
                        self.assertNotIn("run_token", serialized_storage)
                        self.assertNotIn(question, serialized_storage)

                        # 스트리밍 도중 페이지를 새로고침하고 쿠키 단독 자동 재개로 답변 완료를 확인한다.
                        page.reload(wait_until="domcontentloaded")
                        page.wait_for_function(
                            "() => document.body.innerText.includes('10,147,727')",
                            timeout=10000,
                        )
                        self.assertEqual(
                            page.evaluate(
                                "() => new URLSearchParams(window.location.search).get('thread')"
                            ),
                            active_thread_id,
                        )

                        # 피드백 기록 후 새로고침해도 목록·답변·피드백 상태가 DB에서 유지되어야 한다.
                        page.get_by_role("button", name="도움됨").first.click()
                        page.wait_for_function(
                            "() => document.body.innerText.includes('도움됨 기록됨')",
                            timeout=5000,
                        )
                        page.reload(wait_until="networkidle")
                        page.wait_for_function(
                            """() => {
                                const text = document.body.innerText;
                                return text.includes('10,147,727') && text.includes('도움됨 기록됨');
                            }""",
                            timeout=10000,
                        )
                        sidebar_items = page.locator("ul[aria-label='이전 대화 목록'] li")
                        self.assertGreaterEqual(sidebar_items.count(), 1)

                        # 사이드바에서 대화를 삭제하면 URL과 목록에 즉시 반영되고 새로고침 후에도 유지된다.
                        page.get_by_role("button", name=re.compile(r"대화 삭제$")).first.click()
                        page.wait_for_function(
                            """() => {
                                const tid = new URLSearchParams(window.location.search).get('thread');
                                return !tid && document.querySelectorAll("ul[aria-label='이전 대화 목록'] li").length === 0;
                            }""",
                            timeout=5000,
                        )
                        page.reload(wait_until="networkidle")
                        self.assertEqual(
                            page.locator("ul[aria-label='이전 대화 목록'] li").count(), 0
                        )

                        self.assertEqual(console_errors, [], f"콘솔 오류 발생: {console_errors}")
                        self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                        page.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_desktop_and_mobile_viewport_smoke(self) -> None:
        """Playwright Chromium이 사용 가능할 때 데스크톱/모바일 뷰포트 오버플로우와 콘솔 오류 0건을 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 헤드리스 브라우저 스모크를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            app = self._build_app(Path(tmp_raw), mock_tutor.base_url)
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        for width, height in [(1440, 900), (390, 844)]:
                            page = browser.new_page(viewport={"width": width, "height": height})
                            console_errors: list[str] = []
                            page_errors: list[str] = []
                            page.on(
                                "console",
                                lambda msg, errs=console_errors: (
                                    errs.append(msg.text) if msg.type == "error" else None
                                ),
                            )
                            page.on(
                                "pageerror",
                                lambda err, errs=page_errors: errs.append(str(err)),
                            )
                            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
                            overflow = page.evaluate(
                                "() => document.documentElement.scrollWidth > window.innerWidth"
                            )
                            self.assertFalse(
                                overflow, f"뷰포트 {width}x{height}에서 가로 오버플로우 발생"
                            )
                            if width == 1440:
                                # 대화 0건 초기 진입 시 데스크톱 사이드바는 닫혀 있고,
                                # 수동으로 열어도 구 점선 안내 문구는 노출되지 않아야 한다.
                                self.assertEqual(
                                    page.locator('aside[aria-label="이전 대화 사이드바"]').count(),
                                    0,
                                )
                                page.get_by_role(
                                    "button", name="이전 대화 목록 열기 또는 닫기"
                                ).click()
                                page.locator('aside[aria-label="이전 대화 사이드바"]').wait_for(
                                    state="visible", timeout=5000
                                )
                                empty_sidebar_text = page.locator(
                                    'aside[aria-label="이전 대화 사이드바"]'
                                ).inner_text()
                                self.assertNotIn(
                                    "질문하면 이곳에 대화 기록이 자동으로 쌓입니다",
                                    empty_sidebar_text,
                                )
                                self.assertNotIn("저장된 대화가 없습니다", empty_sidebar_text)
                                self.assertNotIn("이전 대화 (0)", empty_sidebar_text)
                                self.assertIn("새 대화 시작", empty_sidebar_text)
                            if width == 390:
                                header_metrics = page.evaluate(
                                    """() => {
                                        const logo = document.querySelector('header button[aria-label="FinDart 새 대화"]');
                                        const nav = document.querySelector('header nav[aria-label="포털 메뉴"]');
                                        if (!logo || !nav) return null;
                                        const logoRect = logo.getBoundingClientRect();
                                        const navRect = nav.getBoundingClientRect();
                                        const navBtnHeights = Array.from(nav.querySelectorAll('button'))
                                            .filter((btn) => btn.getBoundingClientRect().width > 0)
                                            .map((btn) => Math.round(btn.getBoundingClientRect().height));
                                        return {
                                            logoLeft: logoRect.left,
                                            logoRight: logoRect.right,
                                            navLeft: navRect.left,
                                            navRight: navRect.right,
                                            navBtnHeights,
                                            innerWidth: window.innerWidth,
                                        };
                                    }"""
                                )
                                self.assertIsNotNone(
                                    header_metrics,
                                    "모바일(390x844) 헤더 로고 또는 포털 메뉴 nav를 찾을 수 없습니다.",
                                )
                                assert header_metrics is not None
                                self.assertLessEqual(
                                    header_metrics["logoRight"],
                                    header_metrics["navLeft"],
                                    f"모바일(390x844) 헤더 로고와 nav가 겹칩니다: {header_metrics}",
                                )
                                self.assertLessEqual(
                                    header_metrics["navRight"],
                                    header_metrics["innerWidth"] + 1,
                                    f"모바일(390x844) 헤더 nav가 뷰포트를 벗어납니다: {header_metrics}",
                                )
                                self.assertEqual(
                                    len(set(header_metrics["navBtnHeights"])),
                                    1,
                                    f"모바일 헤더 버튼 높이가 일치하지 않습니다: {header_metrics}",
                                )
                            self.assertEqual(
                                console_errors, [], f"콘솔 오류 발생: {console_errors}"
                            )
                            self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                            page.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_normal_mode_then_debug_mode_hydrates_diagnostics_smoke(
        self,
    ) -> None:
        """Playwright로 일반 모드 질문 완료 후 점검 모드 PIN 인증 시 과거 턴 진단이 자동 채워지는지 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 점검 모드 온디맨드 Hydration 브라우저 스모크를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            app = self._build_app(Path(tmp_raw), mock_tutor.base_url)
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        page.on("pageerror", lambda err: page_errors.append(str(err)))
                        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

                        # 0. 대화 0건 초기 상태: 데스크톱 사이드바 자동 닫힘 확인
                        desktop_sidebar = page.locator('aside[aria-label="이전 대화 사이드바"]')
                        self.assertEqual(desktop_sidebar.count(), 0)

                        # 1. 일반 모드(점검 모드 OFF)에서 질문 전송 및 완료 대기
                        textarea = page.locator("textarea").first
                        textarea.fill("HMM의 당기 컨테이너 매출액은 얼마인가요?")
                        textarea.press("Enter")
                        page.wait_for_function(
                            "() => document.body.innerText.includes('10,147,727')",
                            timeout=10000,
                        )
                        # 첫 대화 완료 시 데스크톱 사이드바가 자동 오픈되고,
                        # 일반 모드에서는 상태 배지('근거 충족')와 점검 진단 드로어가 비노출되어야 한다.
                        desktop_sidebar.wait_for(state="visible", timeout=5000)
                        self.assertEqual(
                            page.locator('section[aria-label="점검 진단 정보"]').count(), 0
                        )
                        self.assertNotIn(
                            "근거 충족",
                            page.locator('main[aria-label="대화 내용"]').inner_text(),
                        )

                        # 2. 점검 모드 클릭 → PIN(2026) 입력 후 활성화
                        page.get_by_role("button", name="점검 모드").click()
                        page.locator("#findart-debug-pin").fill("2026")
                        page.get_by_role("button", name="활성화").click()

                        # 3. 점검 모드 DiagnosticsDrawer 요약 헤더에 상태 배지('근거 충족') 노출 및 온디맨드 Hydration 확인
                        diag_section = page.locator('section[aria-label="점검 진단 정보"]').first
                        diag_section.wait_for(state="visible", timeout=10000)
                        self.assertIn("근거 충족", diag_section.inner_text())
                        self.assertEqual(
                            diag_section.locator('[data-answer-status="answered"]').count(), 1
                        )
                        page.get_by_role("button", name=re.compile("진단 정보")).first.click()
                        page.wait_for_function(
                            """() => {
                                const text = document.body.innerText;
                                return text.includes('search') && text.includes('Top-k 검색 후보');
                            }""",
                            timeout=10000,
                        )

                        # 4. 헤더 FinDart 로고 클릭 시 새 대화(빈 화면, URL thread 파라미터 제거)로 전환
                        page.get_by_role("button", name="FinDart 새 대화").click()
                        page.wait_for_function(
                            """() => {
                                const tid = new URLSearchParams(window.location.search).get('thread');
                                const items = document.querySelectorAll('ol[aria-label="메시지 목록"] > li');
                                return !tid && items.length === 0;
                            }""",
                            timeout=5000,
                        )
                        self.assertEqual(console_errors, [], f"콘솔 오류 발생: {console_errors}")
                        self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                        page.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_document_studio_public_and_debug_manage_e2e(self) -> None:
        """Playwright로 공개 공시 탐색·reload 복원·DEBUG_PIN 잠금 해제·등록/편집·채팅 반영·원복·뷰포트 오버플로를 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 공시 문서 스튜디오 브라우저 E2E를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            # configs/service/test.yaml 기본(require_debug_pin=false)과 별도로 PIN 강제 픽스처를 구성한다.
            app = self._build_app(
                Path(tmp_raw),
                mock_tutor.base_url,
                require_debug_pin=True,
                debug_pin="2026",
            )
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        page.on("pageerror", lambda err: page_errors.append(str(err)))

                        # 1. 공개 모드: 공시 문서 탭 이동, ?view=docs 반영 및 편집 버튼 비노출 확인
                        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
                        page.get_by_role("button", name="공시 문서").click()
                        page.wait_for_function(
                            """() => {
                                const view = new URLSearchParams(window.location.search).get('view');
                                return view === 'docs' && document.body.innerText.includes('수록 공시 문서');
                            }""",
                            timeout=10000,
                        )
                        page.wait_for_function(
                            "() => document.body.innerText.includes('HMM') && document.body.innerText.includes('기아')",
                            timeout=10000,
                        )
                        self.assertEqual(page.get_by_role("button", name="새 공시 등록").count(), 0)
                        self.assertEqual(
                            page.get_by_role("button", name="편집", exact=True).count(), 0
                        )
                        self.assertEqual(
                            page.get_by_role("button", name="기본 공시 복원").count(), 0
                        )
                        self.assertEqual(
                            page.get_by_role("button", name="편집 잠금 해제").count(), 1
                        )

                        # 2. 발행사 필터 및 키워드 검색 필터 검증
                        company_select = page.get_by_label("발행사 필터")
                        company_select.select_option("기아")
                        page.wait_for_function(
                            """() => {
                                const rows = document.querySelectorAll('tbody tr');
                                return rows.length === 1 && rows[0].innerText.includes('기아');
                            }""",
                            timeout=10000,
                        )
                        company_select.select_option("전체")
                        page.wait_for_function(
                            "() => document.querySelectorAll('tbody tr').length === 2",
                            timeout=10000,
                        )

                        search_input = page.get_by_label("등록 문서 검색")
                        search_input.fill("HMM")
                        page.wait_for_function(
                            """() => {
                                const rows = document.querySelectorAll('tbody tr');
                                return rows.length === 1 && rows[0].innerText.includes('HMM');
                            }""",
                            timeout=10000,
                        )
                        search_input.fill("")
                        page.wait_for_function(
                            "() => document.querySelectorAll('tbody tr').length === 2",
                            timeout=10000,
                        )

                        # 3. 원문 열람 → ?view=docs&doc=<id> reload 복원 → '이 공시로 질문하기' 전환
                        page.locator("tbody th button", has_text="HMM").first.click()
                        page.wait_for_function(
                            """() => {
                                const params = new URLSearchParams(window.location.search);
                                return params.get('view') === 'docs'
                                    && params.get('doc') === 'doc_hmm_e2e_1'
                                    && document.body.innerText.includes('10,147,727');
                            }""",
                            timeout=10000,
                        )
                        page.reload(wait_until="networkidle")
                        page.wait_for_function(
                            """() => {
                                const params = new URLSearchParams(window.location.search);
                                return params.get('view') === 'docs'
                                    && params.get('doc') === 'doc_hmm_e2e_1'
                                    && document.body.innerText.includes('10,147,727');
                            }""",
                            timeout=10000,
                        )
                        page.get_by_role("button", name="이 공시로 질문하기").click()
                        page.wait_for_function(
                            """() => {
                                const params = new URLSearchParams(window.location.search);
                                return params.get('view') !== 'docs'
                                    && document.body.innerText.includes('10,147,727');
                            }""",
                            timeout=10000,
                        )

                        # 4. 점검 모드 DebugPinDialog 잠금 해제 → 신규 공시 등록 → 편집
                        page.get_by_role("button", name="공시 문서").click()
                        page.wait_for_function(
                            "() => document.body.innerText.includes('수록 공시 문서')",
                            timeout=10000,
                        )
                        page.get_by_role("button", name="편집 잠금 해제").click()
                        page.locator("#findart-debug-pin").fill("9999")
                        page.get_by_role("button", name="활성화").click()
                        page.wait_for_function(
                            "() => document.body.innerText.includes('PIN') || document.body.innerText.includes('일치')",
                            timeout=5000,
                        )
                        page.locator("#findart-debug-pin").fill("2026")
                        page.get_by_role("button", name="활성화").click()
                        page.get_by_role("button", name="새 공시 등록").wait_for(
                            state="visible", timeout=10000
                        )

                        # 4-1. 신규 공시 등록
                        page.get_by_role("button", name="새 공시 등록").click()
                        page.get_by_label("공시 제목").fill("오래테크 2025년 사업보고서")
                        page.get_by_label(re.compile(r"^발행사")).fill("오래테크")
                        page.locator("#rag-md-editor").fill(
                            "## 1. 영업실적\n오래테크의 2025년 연결 영업이익은 8,888억원입니다."
                        )
                        page.get_by_role("button", name="저장 및 반영").click()
                        page.wait_for_function(
                            "() => document.body.innerText.includes('8,888억원')",
                            timeout=10000,
                        )

                        # 4-2. 등록된 신규 공시 편집 후 반영 확인
                        page.get_by_role("button", name="본문 편집").click()
                        page.locator("#rag-md-editor").fill(
                            "## 1. 영업실적\n"
                            "오래테크의 2025년 연결 영업이익은 8,888억원입니다.\n"
                            "2025년 신규 수주액은 1,234억원입니다."
                        )
                        page.get_by_role("button", name="저장 및 반영").click()
                        page.wait_for_function(
                            "() => document.body.innerText.includes('1,234억원')",
                            timeout=10000,
                        )

                        # 5. 채팅 화면 전환 후 신규·편집 공시 즉시 검색 및 출처 확인
                        page.get_by_role("button", name="질문 화면으로").click()
                        page.wait_for_function(
                            "() => new URLSearchParams(window.location.search).get('view') !== 'docs'",
                            timeout=5000,
                        )
                        textarea = page.locator("textarea").first
                        textarea.fill("오래테크의 2025년 연결 영업이익과 신규 수주액은 얼마인가요?")
                        textarea.press("Enter")
                        page.wait_for_function(
                            """() => {
                                const text = document.body.innerText;
                                return text.includes('8,888억원')
                                    && text.includes('1,234억원')
                                    && text.includes('오래테크');
                            }""",
                            timeout=10000,
                        )
                        # 출처 영역에 등록된 오래테크 공시 제목이 연결되었는지 확인한다.
                        self.assertGreaterEqual(
                            page.get_by_role("button", name=re.compile("오래테크")).count(),
                            1,
                            "신규 공시 출처 버튼이 채팅 응답에 표시되어야 합니다.",
                        )

                        # 6. 기본 공시 복원 실행 및 원복 확인
                        page.get_by_role("button", name="공시 문서").click()
                        page.wait_for_function(
                            "() => document.body.innerText.includes('오래테크 2025년 사업보고서')",
                            timeout=10000,
                        )
                        page.get_by_role("button", name="기본 공시 복원").click()
                        page.get_by_role("button", name="복원 실행").click()
                        page.wait_for_function(
                            """() => {
                                const rows = document.querySelectorAll('tbody tr');
                                const text = document.body.innerText;
                                return rows.length === 2
                                    && !text.includes('오래테크 2025년 사업보고서')
                                    && text.includes('HMM')
                                    && text.includes('기아');
                            }""",
                            timeout=10000,
                        )

                        # 7. 데스크톱 및 모바일 뷰포트에서 문서 목록·상세 가로 오버플로 0건 검증
                        for width, height in [(1440, 900), (390, 844)]:
                            vp_page = browser.new_page(viewport={"width": width, "height": height})
                            vp_console_errors: list[str] = []
                            vp_page_errors: list[str] = []
                            vp_page.on(
                                "console",
                                lambda msg, errs=vp_console_errors: (
                                    errs.append(msg.text) if msg.type == "error" else None
                                ),
                            )
                            vp_page.on(
                                "pageerror",
                                lambda err, errs=vp_page_errors: errs.append(str(err)),
                            )
                            for target_url in [
                                f"http://127.0.0.1:{port}/?view=docs",
                                f"http://127.0.0.1:{port}/?view=docs&doc=doc_hmm_e2e_1",
                            ]:
                                vp_page.goto(target_url, wait_until="networkidle")
                                overflow = vp_page.evaluate(
                                    "() => document.documentElement.scrollWidth > window.innerWidth"
                                )
                                self.assertFalse(
                                    overflow,
                                    f"뷰포트 {width}x{height} ({target_url})에서 가로 오버플로 발생",
                                )
                            self.assertEqual(
                                vp_console_errors, [], f"콘솔 오류 발생: {vp_console_errors}"
                            )
                            self.assertEqual(
                                vp_page_errors, [], f"페이지 예외 발생: {vp_page_errors}"
                            )
                            vp_page.close()

                        # 오답 PIN 테스트 시 발생한 403 네트워크 콘솔 오류를 제외하고 치명 오류가 없는지 확인한다.
                        unexpected_console = [
                            msg
                            for msg in console_errors
                            if "403" not in msg and "Forbidden" not in msg
                        ]
                        self.assertEqual(
                            unexpected_console, [], f"콘솔 오류 발생: {unexpected_console}"
                        )
                        self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                        page.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_document_studio_ui_polish_regression_e2e(self) -> None:
        """Playwright로 문서 관리 UI 폴리싱 핵심 회귀(점검 바 격리·행 편집 직접 진입·취소 알림 초기화·넓은 표 비겹침·모바일 전 경로 오버플로 0건)를 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 문서 관리 UI 폴리싱 회귀 브라우저 E2E를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        wide_table_markdown = (
            "## 1. 연결 재무제표 주요 항목 추이\n"
            "(단위 : 백만원)\n"
            "| 사업부문 및 세부항목 | 제1기 매출액 | 제2기 매출액 | 제3기 매출액 | 제4기 매출액 | "
            "제5기 매출액 | 제6기 매출액 | 제7기 매출액 | 제8기 영업이익 | 전년동기대비 증감률(%) | 비고 및 주석 |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n"
            "| 컨테이너 해운 부문 연결 실적 | 8,200,000 | 9,100,000 | 9,850,000 | 10,147,727 | "
            "10,450,000 | 11,120,000 | 11,700,224 | 2,340,110 | +12.4% | 운임 지수 및 선복량 확대 반영 |\n"
            "| 벌크 해운 부문 연결 실적 | 1,007,669 | 1,120,400 | 1,210,800 | 1,337,434 | "
            "1,410,200 | 1,488,900 | 1,552,100 | 310,450 | +4.2% | 장기운송계약(CVC) 신규 투입 |\n"
        )
        wide_docs = [
            *_sample_e2e_docs(),
            {
                "document_id": "doc_wide_table_e2e_3",
                "text": wide_table_markdown,
                "source_references": [
                    {"source_doc_id": 4001, "company": "현대글로비스", "doc_type": "사업보고서"}
                ],
            },
        ]

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            app = self._build_app(
                Path(tmp_raw),
                mock_tutor.base_url,
                require_debug_pin=True,
                debug_pin="2026",
                docs=wide_docs,
            )
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        # 1. 데스크톱(1440x900) 회귀 검증
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        page.on("pageerror", lambda err: page_errors.append(str(err)))

                        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

                        # 1-1. 점검 모드 활성화: 채팅 화면에는 프로파일/추론 모드 바가 노출되고,
                        #      문서 화면으로 전환하면 프로파일/추론 모드 바가 비노출되어야 한다.
                        page.get_by_role("button", name="점검 모드").click()
                        page.locator("#findart-debug-pin").fill("2026")
                        page.get_by_role("button", name="활성화").click()
                        page.get_by_label("RAG 프로파일 선택").wait_for(
                            state="visible", timeout=10000
                        )
                        page.get_by_label("추론 모드 선택").wait_for(state="visible", timeout=10000)

                        page.get_by_role("button", name="공시 문서").click()
                        page.wait_for_function(
                            """() => {
                                const view = new URLSearchParams(window.location.search).get('view');
                                return view === 'docs' && document.body.innerText.includes('수록 공시 문서');
                            }""",
                            timeout=10000,
                        )
                        self.assertEqual(page.get_by_label("RAG 프로파일 선택").count(), 0)
                        self.assertEqual(page.get_by_label("추론 모드 선택").count(), 0)

                        # 1-2. 목록 행 '편집' 클릭 시 상세가 아닌 편집 화면으로 직접 진입해야 한다.
                        page.locator("tbody tr").first.get_by_role(
                            "button", name="편집", exact=True
                        ).click()
                        page.locator("#rag-md-editor").wait_for(state="visible", timeout=10000)
                        self.assertEqual(
                            page.get_by_role("heading", name="공시 문서 편집").count(), 1
                        )
                        # 목록으로 복귀
                        page.get_by_role("button", name="목록으로").click()
                        page.wait_for_function(
                            "() => document.querySelectorAll('tbody tr').length >= 3",
                            timeout=10000,
                        )

                        # 1-3. 신규 공시 등록에서 빈 제목 제출 오류 후 '취소' 시 목록에 [role='alert']가 남지 않아야 한다.
                        page.get_by_role("button", name="새 공시 등록").click()
                        page.get_by_label("공시 제목").fill("")
                        page.get_by_role("button", name="저장 및 반영").click()
                        page.locator('[role="alert"]').first.wait_for(state="visible", timeout=5000)
                        page.get_by_role("button", name="취소", exact=True).click()
                        page.wait_for_function(
                            "() => document.querySelectorAll('tbody tr').length >= 3",
                            timeout=10000,
                        )
                        self.assertEqual(page.locator('[role="alert"]').count(), 0)

                        # 1-4. 넓은 표 공시 상세에서 표가 우측 '문서 정보' aside와 겹치지 않고
                        #      문서 전체 가로 오버플로(scrollWidth <= innerWidth)를 유지해야 한다.
                        page.goto(
                            f"http://127.0.0.1:{port}/?view=docs&doc=doc_wide_table_e2e_3",
                            wait_until="networkidle",
                        )
                        page.wait_for_function(
                            "() => document.querySelector('article table') && document.querySelector('aside')",
                            timeout=10000,
                        )
                        layout_metrics = page.evaluate(
                            """() => {
                                const table = document.querySelector('article table');
                                const wrapper = table ? table.parentElement : null;
                                const article = document.querySelector('article');
                                const aside = Array.from(document.querySelectorAll('aside')).find(
                                    (el) => el.innerText.includes('문서 정보')
                                );
                                const wrapperRect = wrapper ? wrapper.getBoundingClientRect() : null;
                                const articleRect = article ? article.getBoundingClientRect() : null;
                                const asideRect = aside ? aside.getBoundingClientRect() : null;
                                return {
                                    docScrollWidth: document.documentElement.scrollWidth,
                                    innerWidth: window.innerWidth,
                                    wrapperScrollWidth: wrapper ? wrapper.scrollWidth : 0,
                                    wrapperClientWidth: wrapper ? wrapper.clientWidth : 0,
                                    wrapperRight: wrapperRect ? wrapperRect.right : 0,
                                    articleRight: articleRect ? articleRect.right : 0,
                                    asideLeft: asideRect ? asideRect.left : 0,
                                    hasAside: Boolean(asideRect),
                                };
                            }"""
                        )
                        self.assertTrue(
                            layout_metrics["hasAside"],
                            f"'문서 정보' aside를 찾을 수 없습니다: {layout_metrics}",
                        )
                        self.assertLessEqual(
                            layout_metrics["docScrollWidth"],
                            layout_metrics["innerWidth"],
                            f"데스크톱 넓은 표 상세에서 가로 오버플로 발생: {layout_metrics}",
                        )
                        self.assertGreater(
                            layout_metrics["wrapperScrollWidth"],
                            layout_metrics["wrapperClientWidth"],
                            f"테스트 표가 내부 가로 스크롤을 유발할 만큼 넓어야 합니다: {layout_metrics}",
                        )
                        self.assertLessEqual(
                            layout_metrics["wrapperRight"],
                            layout_metrics["asideLeft"] + 1,
                            f"넓은 표 래퍼가 우측 '문서 정보' aside와 겹칩니다: {layout_metrics}",
                        )
                        self.assertLessEqual(
                            layout_metrics["articleRight"],
                            layout_metrics["asideLeft"] + 1,
                            f"본문 article이 우측 '문서 정보' aside와 겹칩니다: {layout_metrics}",
                        )

                        self.assertEqual(console_errors, [], f"콘솔 오류 발생: {console_errors}")
                        self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                        page.close()

                        # 2. 모바일(390x844) 문서 목록(카드 뷰)·상세·편집(원문 편집/미리보기 탭) 전 경로
                        #    가로 오버플로 0건 검증
                        mobile_page = browser.new_page(viewport={"width": 390, "height": 844})
                        mobile_console_errors: list[str] = []
                        mobile_page_errors: list[str] = []
                        mobile_page.on(
                            "console",
                            lambda msg: (
                                mobile_console_errors.append(msg.text)
                                if msg.type == "error"
                                else None
                            ),
                        )
                        mobile_page.on("pageerror", lambda err: mobile_page_errors.append(str(err)))

                        def assert_mobile_no_overflow(stage: str) -> None:
                            metrics = mobile_page.evaluate(
                                """() => ({
                                    scrollWidth: document.documentElement.scrollWidth,
                                    innerWidth: window.innerWidth,
                                })"""
                            )
                            self.assertLessEqual(
                                metrics["scrollWidth"],
                                metrics["innerWidth"],
                                f"모바일(390x844) {stage}에서 가로 오버플로 발생: {metrics}",
                            )

                        # 2-1. 모바일 문서 목록(카드 뷰)
                        mobile_page.goto(
                            f"http://127.0.0.1:{port}/?view=docs", wait_until="networkidle"
                        )
                        mobile_page.wait_for_function(
                            "() => document.body.innerText.includes('현대글로비스')",
                            timeout=10000,
                        )
                        # 데스크톱 테이블은 숨겨지고 모바일 카드 뷰가 노출되는지 확인
                        self.assertFalse(mobile_page.locator("table").first.is_visible())
                        assert_mobile_no_overflow("문서 목록(카드 뷰)")

                        # 2-2. 모바일 넓은 표 공시 상세
                        mobile_page.goto(
                            f"http://127.0.0.1:{port}/?view=docs&doc=doc_wide_table_e2e_3",
                            wait_until="networkidle",
                        )
                        mobile_page.wait_for_function(
                            "() => document.querySelector('article table') !== null",
                            timeout=10000,
                        )
                        assert_mobile_no_overflow("문서 상세")

                        # 2-3. 모바일 편집 잠금 해제 후 편집 화면(원문 편집 탭 / 미리보기 탭)
                        mobile_page.get_by_role("button", name="편집 잠금 해제").click()
                        mobile_page.locator("#findart-debug-pin").fill("2026")
                        mobile_page.get_by_role("button", name="활성화").click()
                        mobile_page.get_by_role("button", name="본문 편집").wait_for(
                            state="visible", timeout=10000
                        )
                        mobile_page.get_by_role("button", name="본문 편집").click()
                        mobile_page.locator("#rag-md-editor").wait_for(
                            state="visible", timeout=10000
                        )

                        edit_tab = mobile_page.get_by_role("tab", name="원문 편집")
                        preview_tab = mobile_page.get_by_role("tab", name="미리보기")
                        edit_tab.wait_for(state="visible", timeout=5000)
                        self.assertEqual(edit_tab.get_attribute("aria-selected"), "true")
                        assert_mobile_no_overflow("편집(원문 편집 탭)")

                        preview_tab.click()
                        self.assertEqual(preview_tab.get_attribute("aria-selected"), "true")
                        mobile_page.wait_for_function(
                            "() => document.body.innerText.includes('연결 재무제표 주요 항목 추이')",
                            timeout=5000,
                        )
                        assert_mobile_no_overflow("편집(미리보기 탭)")

                        self.assertEqual(
                            mobile_console_errors,
                            [],
                            f"모바일 콘솔 오류 발생: {mobile_console_errors}",
                        )
                        self.assertEqual(
                            mobile_page_errors,
                            [],
                            f"모바일 페이지 예외 발생: {mobile_page_errors}",
                        )
                        mobile_page.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_scroll_to_latest_button_sync_smoke(self) -> None:
        """Playwright로 진단 정보 펼침·접힘과 긴→짧은 스레드 전환 시 '최신 답변' 버튼이 고착되지 않는지 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 최신 답변 버튼 스크롤 동기화 브라우저 스모크를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            app = self._build_app(Path(tmp_raw), mock_tutor.base_url)
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        # 1턴 짧은 대화는 스크롤이 없지만, 진단 정보 펼침·다중 턴에서는 오버플로가 생기는 데스크톱 뷰포트
                        page = browser.new_page(viewport={"width": 1440, "height": 760})
                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        page.on("pageerror", lambda err: page_errors.append(str(err)))
                        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

                        scroll_btn = page.get_by_role("button", name="최신 답변")

                        # 1. 짧은 1턴 스레드 생성 → 스크롤 불가 상태에서 '최신 답변' 버튼 미노출
                        textarea = page.locator("textarea").first
                        textarea.fill("HMM의 당기 컨테이너 매출액은 얼마인가요?")
                        textarea.press("Enter")
                        page.wait_for_function(
                            "() => document.body.innerText.includes('10,147,727')",
                            timeout=10000,
                        )
                        short_metrics = page.evaluate(
                            """() => {
                                const m = document.querySelector('main[aria-label="대화 내용"]');
                                return {
                                    scrollHeight: m.scrollHeight,
                                    clientHeight: m.clientHeight,
                                    scrollTop: m.scrollTop,
                                };
                            }"""
                        )
                        self.assertLessEqual(
                            short_metrics["scrollHeight"] - short_metrics["clientHeight"],
                            2,
                            f"짧은 1턴 스레드에 예상치 못한 오버플로 발생: {short_metrics}",
                        )
                        self.assertEqual(scroll_btn.count(), 0)

                        # 2. 점검 모드 활성화 → 진단 정보 펼침(오버플로 > 160px) 시 자동 노출, 접힘 시 즉시 숨김
                        page.get_by_role("button", name="점검 모드").click()
                        page.locator("#findart-debug-pin").fill("2026")
                        page.get_by_role("button", name="활성화").click()
                        diag_toggle = page.get_by_role("button", name=re.compile("진단 정보")).first
                        diag_toggle.wait_for(state="visible", timeout=10000)
                        self.assertEqual(scroll_btn.count(), 0)

                        diag_toggle.click()
                        page.wait_for_function(
                            """() => {
                                const text = document.body.innerText;
                                const m = document.querySelector('main[aria-label="대화 내용"]');
                                return (
                                    text.includes('Top-k 검색 후보') &&
                                    m &&
                                    m.scrollHeight - m.scrollTop - m.clientHeight > 160
                                );
                            }""",
                            timeout=10000,
                        )
                        scroll_btn.wait_for(state="visible", timeout=5000)

                        # 스크롤 가능한 상태에서 '최신 답변' 클릭 시 하단 이동 후 버튼이 자연스럽게 숨겨진다.
                        scroll_btn.click()
                        scroll_btn.wait_for(state="hidden", timeout=5000)

                        # 다시 상단(scrollTop === 0)으로 올려 버튼을 띄운 뒤, 진단 정보를 접으면 onScroll 없이도 즉시 사라져야 한다.
                        page.evaluate(
                            """() => {
                                const m = document.querySelector('main[aria-label="대화 내용"]');
                                m.scrollTop = 0;
                            }"""
                        )
                        scroll_btn.wait_for(state="visible", timeout=5000)
                        diag_toggle.click()
                        scroll_btn.wait_for(state="hidden", timeout=5000)

                        # 3. 두 번째 긴 스레드에서 상단 스크롤로 버튼 노출 → 첫 번째 짧은 스레드 전환 시 버튼 잔존 금지
                        page.get_by_role("button", name="새 대화 시작").click()
                        for idx in range(3):
                            box = page.locator("textarea").first
                            box.fill(
                                f"긴 스레드 검증 질문 {idx + 1}: HMM의 당기 컨테이너 매출액은?"
                            )
                            box.press("Enter")
                            page.wait_for_function(
                                f"""() => {{
                                    const items = document.querySelectorAll('ol[aria-label="메시지 목록"] > li');
                                    const running = document.querySelector('p[role="status"]');
                                    return items.length >= {idx + 1} && !running;
                                }}""",
                                timeout=10000,
                            )

                        page.evaluate(
                            """() => {
                                const m = document.querySelector('main[aria-label="대화 내용"]');
                                m.scrollTop = 0;
                            }"""
                        )
                        scroll_btn.wait_for(state="visible", timeout=5000)

                        # 첫 번째 짧은 스레드로 전환
                        page.locator(
                            "aside button", has_text="HMM의 당기 컨테이너 매출액은 얼마인가요?"
                        ).first.click()
                        page.wait_for_function(
                            """() => {
                                const items = document.querySelectorAll('ol[aria-label="메시지 목록"] > li');
                                return items.length === 1;
                            }""",
                            timeout=10000,
                        )
                        scroll_btn.wait_for(state="hidden", timeout=5000)

                        self.assertEqual(console_errors, [], f"콘솔 오류 발생: {console_errors}")
                        self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                        page.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_theme_mode_toggle_and_dark_layout_smoke(self) -> None:
        """Playwright로 OS 다크/라이트 자동 추종, 헤더 ThemeToggle 3옵션 전환·영속화, 다크 뷰포트 무오버플로 및 localStorage 격리를 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 테마 전환·다크 모드 브라우저 스모크를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            app = self._build_app(Path(tmp_raw), mock_tutor.base_url)
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:

                        def read_theme_state(target_page: Any) -> dict[str, Any]:
                            return target_page.evaluate(
                                """() => ({
                                    hasDark: document.documentElement.classList.contains('dark'),
                                    mode: document.documentElement.dataset.themeMode ?? null,
                                    resolved: document.documentElement.dataset.resolvedTheme ?? null,
                                    colorScheme: document.documentElement.style.colorScheme || '',
                                    stored: window.localStorage.getItem('kit-theme-mode'),
                                })"""
                            )

                        def attach_error_collectors(
                            target_page: Any,
                        ) -> tuple[list[str], list[str]]:
                            c_errors: list[str] = []
                            p_errors: list[str] = []
                            target_page.on(
                                "console",
                                lambda msg: (
                                    c_errors.append(msg.text) if msg.type == "error" else None
                                ),
                            )
                            target_page.on("pageerror", lambda err: p_errors.append(str(err)))
                            return c_errors, p_errors

                        # 1. OS prefers-color-scheme: light 기본 자동 추종 검증
                        light_ctx = browser.new_context(
                            color_scheme="light",
                            viewport={"width": 1440, "height": 1080},
                        )
                        try:
                            light_page = light_ctx.new_page()
                            light_console, light_page_errors = attach_error_collectors(light_page)
                            light_page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
                            self.assertEqual(
                                read_theme_state(light_page),
                                {
                                    "hasDark": False,
                                    "mode": "system",
                                    "resolved": "light",
                                    "colorScheme": "light",
                                    "stored": None,
                                },
                            )
                            self.assertEqual(light_console, [], f"콘솔 오류: {light_console}")
                            self.assertEqual(
                                light_page_errors, [], f"페이지 예외: {light_page_errors}"
                            )
                        finally:
                            light_ctx.close()

                        # 2. OS prefers-color-scheme: dark 자동 추종 + 실시간 전환 + ThemeToggle 3옵션·reload 영속화
                        dark_ctx = browser.new_context(
                            color_scheme="dark",
                            viewport={"width": 1440, "height": 1080},
                        )
                        try:
                            page = dark_ctx.new_page()
                            console_errors, page_errors = attach_error_collectors(page)
                            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

                            # 2-1. 초기 진입: OS 다크 추종
                            self.assertEqual(
                                read_theme_state(page),
                                {
                                    "hasDark": True,
                                    "mode": "system",
                                    "resolved": "dark",
                                    "colorScheme": "dark",
                                    "stored": None,
                                },
                            )

                            # 2-2. OS 실시간 변경(dark -> light -> dark) 추종
                            page.emulate_media(color_scheme="light")
                            page.wait_for_function(
                                "() => !document.documentElement.classList.contains('dark') "
                                "&& document.documentElement.dataset.resolvedTheme === 'light'",
                                timeout=5000,
                            )
                            self.assertEqual(read_theme_state(page)["mode"], "system")

                            page.emulate_media(color_scheme="dark")
                            page.wait_for_function(
                                "() => document.documentElement.classList.contains('dark') "
                                "&& document.documentElement.dataset.resolvedTheme === 'dark'",
                                timeout=5000,
                            )

                            # 2-3. 헤더 ThemeToggle 팝오버 3옵션 확인 및 '라이트' 선택 + reload 영속화
                            trigger = page.get_by_role(
                                "button", name=re.compile(r"^화면 테마 변경")
                            )
                            trigger.click()
                            menu = page.get_by_role("menu", name="화면 테마 선택")
                            menu.wait_for(state="visible", timeout=5000)
                            self.assertEqual(
                                menu.get_by_role("menuitemradio", name="시스템 설정").get_attribute(
                                    "aria-checked"
                                ),
                                "true",
                            )
                            menu.get_by_role("menuitemradio", name="라이트").click()
                            menu.wait_for(state="hidden", timeout=5000)
                            self.assertEqual(
                                read_theme_state(page),
                                {
                                    "hasDark": False,
                                    "mode": "light",
                                    "resolved": "light",
                                    "colorScheme": "light",
                                    "stored": "light",
                                },
                            )
                            page.reload(wait_until="networkidle")
                            self.assertEqual(
                                read_theme_state(page),
                                {
                                    "hasDark": False,
                                    "mode": "light",
                                    "resolved": "light",
                                    "colorScheme": "light",
                                    "stored": "light",
                                },
                            )

                            # 2-4. OS light 상태에서 '다크' 선택 + reload 영속화
                            page.emulate_media(color_scheme="light")
                            trigger.click()
                            menu.wait_for(state="visible", timeout=5000)
                            self.assertEqual(
                                menu.get_by_role("menuitemradio", name="라이트").get_attribute(
                                    "aria-checked"
                                ),
                                "true",
                            )
                            menu.get_by_role("menuitemradio", name="다크").click()
                            menu.wait_for(state="hidden", timeout=5000)
                            self.assertEqual(
                                read_theme_state(page),
                                {
                                    "hasDark": True,
                                    "mode": "dark",
                                    "resolved": "dark",
                                    "colorScheme": "dark",
                                    "stored": "dark",
                                },
                            )
                            page.reload(wait_until="networkidle")
                            self.assertEqual(
                                read_theme_state(page),
                                {
                                    "hasDark": True,
                                    "mode": "dark",
                                    "resolved": "dark",
                                    "colorScheme": "dark",
                                    "stored": "dark",
                                },
                            )

                            # 2-5. 다크 모드에서 질문 1턴 실행 후 기존 대화/runToken localStorage 비저장 유지 검증
                            question = "HMM의 당기 컨테이너 매출액은 얼마인가요?"
                            textarea = page.locator("textarea").first
                            textarea.fill(question)
                            textarea.press("Enter")
                            page.wait_for_function(
                                "() => document.body.innerText.includes('10,147,727')",
                                timeout=10000,
                            )
                            storage_dump = page.evaluate(
                                """() => Object.fromEntries(
                                    Object.keys(window.localStorage).map((k) => [k, window.localStorage.getItem(k)])
                                )"""
                            )
                            self.assertEqual(storage_dump, {"kit-theme-mode": "dark"})
                            self.assertNotIn("findart:chat:threads:v1", storage_dump)
                            self.assertNotIn("findart:chat:active-thread:v1", storage_dump)
                            serialized_storage = json.dumps(storage_dump, ensure_ascii=False)
                            self.assertNotIn("runToken", serialized_storage)
                            self.assertNotIn("run_token", serialized_storage)
                            self.assertNotIn(question, serialized_storage)

                            # 2-6. 다크 모드 데스크톱(1440x1080) 채팅·공시 문서 가로 오버플로 0건 검증
                            for target_url in [
                                f"http://127.0.0.1:{port}/",
                                f"http://127.0.0.1:{port}/?view=docs",
                                f"http://127.0.0.1:{port}/?view=docs&doc=doc_hmm_e2e_1",
                            ]:
                                page.goto(target_url, wait_until="networkidle")
                                self.assertTrue(read_theme_state(page)["hasDark"])
                                overflow = page.evaluate(
                                    "() => document.documentElement.scrollWidth > window.innerWidth"
                                )
                                self.assertFalse(
                                    overflow,
                                    f"다크 모드 1440x1080 ({target_url})에서 가로 오버플로 발생",
                                )

                            # 2-7. '시스템 설정' 복귀 시 현재 OS(light) 즉시 추종 확인
                            trigger.click()
                            menu.wait_for(state="visible", timeout=5000)
                            self.assertEqual(
                                menu.get_by_role("menuitemradio", name="다크").get_attribute(
                                    "aria-checked"
                                ),
                                "true",
                            )
                            menu.get_by_role("menuitemradio", name="시스템 설정").click()
                            menu.wait_for(state="hidden", timeout=5000)
                            self.assertEqual(
                                read_theme_state(page),
                                {
                                    "hasDark": False,
                                    "mode": "system",
                                    "resolved": "light",
                                    "colorScheme": "light",
                                    "stored": "system",
                                },
                            )

                            self.assertEqual(
                                console_errors, [], f"콘솔 오류 발생: {console_errors}"
                            )
                            self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                        finally:
                            dark_ctx.close()

                        # 3. 다크 모드 모바일(390x844) 채팅·공시 문서 무오버플로 및 콘솔 오류 0건 검증
                        mobile_dark_ctx = browser.new_context(
                            color_scheme="dark",
                            viewport={"width": 390, "height": 844},
                        )
                        try:
                            mobile_page = mobile_dark_ctx.new_page()
                            mobile_console, mobile_page_errors = attach_error_collectors(
                                mobile_page
                            )
                            for target_url in [
                                f"http://127.0.0.1:{port}/",
                                f"http://127.0.0.1:{port}/?view=docs",
                            ]:
                                mobile_page.goto(target_url, wait_until="networkidle")
                                self.assertTrue(read_theme_state(mobile_page)["hasDark"])
                                overflow = mobile_page.evaluate(
                                    "() => document.documentElement.scrollWidth > window.innerWidth"
                                )
                                self.assertFalse(
                                    overflow,
                                    f"다크 모드 390x844 ({target_url})에서 가로 오버플로 발생",
                                )
                            self.assertEqual(
                                mobile_console, [], f"모바일 콘솔 오류 발생: {mobile_console}"
                            )
                            self.assertEqual(
                                mobile_page_errors,
                                [],
                                f"모바일 페이지 예외 발생: {mobile_page_errors}",
                            )
                        finally:
                            mobile_dark_ctx.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_query_guardrails_clarify_typo_unsupported_smoke(self) -> None:
        """모킹된 Gatekeeper 기반 되묻기 칩 2턴 재개, 오타 교정 queryNotice 복원, 미보유 기업 칩 노출을 Playwright로 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 질의 가드레일 브라우저 스모크를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        from src.rag.crag.precision_graph import PrecisionToolClient
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient

        guardrail_docs = [
            *_sample_e2e_docs(),
            {
                "document_id": "doc_samsung_e2e_3",
                "text": (
                    "## 1. 연결 재무제표 요약\n"
                    "(단위 : 백만원)\n"
                    "| 항목 | 2024년 |\n"
                    "| --- | ---: |\n"
                    "| 매출액 | 300,870,903 |\n"
                ),
                "source_references": [
                    {"source_doc_id": 4001, "company": "삼성전자", "doc_type": "사업보고서"}
                ],
            },
        ]

        def _mock_gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
            payload = json.loads(kwargs["input_text"])
            q = str(payload.get("question", ""))
            if q == "매출 알려줘":
                out = {
                    "decision": "clarify",
                    "confidence": "high",
                    "company": None,
                    "candidates": ["HMM", "기아", "삼성전자"],
                    "matched_span": None,
                    "unsupported_company_name": None,
                    "normalized_query": None,
                    "pending_question": "매출 알려줘",
                    "user_message": "어느 기업의 매출을 조회할까요?",
                    "reason": "회사명 누락 되묻기",
                }
            elif "심숭전자" in q:
                out = {
                    "decision": "resolve",
                    "confidence": "high",
                    "company": "삼성전자",
                    "candidates": ["삼성전자"],
                    "matched_span": "심숭전자",
                    "unsupported_company_name": None,
                    "normalized_query": "삼성전자 매출 알려줘",
                    "pending_question": None,
                    "user_message": None,
                    "reason": "삼성전자 오타 자동 교정",
                }
            elif "네이버" in q:
                out = {
                    "decision": "unsupported_company",
                    "confidence": "high",
                    "company": None,
                    "candidates": [],
                    "matched_span": "네이버",
                    "unsupported_company_name": "네이버",
                    "normalized_query": None,
                    "pending_question": "매출 알려줘",
                    "user_message": "현재 FinDart에는 '네이버' 공시 문서가 등록되어 있지 않습니다.",
                    "reason": "미보유 실존 기업",
                }
            else:
                out = {
                    "decision": "search_all",
                    "confidence": "high",
                    "company": None,
                    "candidates": [],
                    "matched_span": None,
                    "unsupported_company_name": None,
                    "normalized_query": None,
                    "pending_question": None,
                    "user_message": None,
                    "reason": "기본 전체 검색",
                }
            return json.dumps(out, ensure_ascii=False), {
                "input_tokens": 80,
                "output_tokens": 30,
                "reasoning_tokens": 0,
            }

        def _mock_h5_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
            payload = json.loads(kwargs["history"][0]["content"])
            top_doc_id = payload["initial_candidates"][0]["doc_id"]
            return (
                [
                    {
                        "type": "function_call",
                        "call_id": "call_h5_e2e",
                        "name": "commit_evidence",
                        "arguments": json.dumps(
                            {
                                "evidences": [
                                    {
                                        "doc_id": top_doc_id,
                                        "line_ranges": [{"start_line": 1, "end_line": 8}],
                                        "reason": "핵심 공시 근거",
                                    }
                                ],
                                "confidence": "high",
                                "sufficiency": "sufficient",
                                "generation_mode": "p0lock",
                                "clarify_message": None,
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                {"input_tokens": 100, "output_tokens": 35, "reasoning_tokens": 0},
            )

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            tmp_dir = Path(tmp_raw)
            gk_client = QueryGatekeeperClient(
                model="gpt-6-luna",
                cache_dir=tmp_dir / "gk_cache",
                transport=_mock_gk_transport,
            )
            tool_client = PrecisionToolClient(
                model="gpt-6-luna",
                cache_dir=tmp_dir / "h5_cache",
                transport=_mock_h5_transport,
            )
            app = self._build_app(
                tmp_dir,
                mock_tutor.base_url,
                docs=guardrail_docs,
                gatekeeper_client=gk_client,
                tool_client=tool_client,
            )
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        page.on("pageerror", lambda err: page_errors.append(str(err)))

                        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

                        # 1. '매출 알려줘' 되묻기 -> 후보 칩 클릭 -> 2턴 자동 재개
                        textarea = page.locator("textarea").first
                        textarea.fill("매출 알려줘")
                        textarea.press("Enter")

                        chips_group = page.locator("[data-rag-clarification-options]")
                        chips_group.wait_for(state="visible", timeout=10000)
                        page.wait_for_function(
                            "() => document.body.innerText.includes('어느 기업의 매출을 조회할까요?')",
                            timeout=10000,
                        )
                        hmm_chip = chips_group.get_by_role("button", name="HMM")
                        hmm_chip.wait_for(state="visible", timeout=5000)
                        hmm_chip.click()

                        page.wait_for_function(
                            "() => document.body.innerText.includes('10,147,727')",
                            timeout=10000,
                        )
                        # 2턴 완료 후 과거 1턴의 되묻기 칩은 더 이상 표시되지 않아야 한다.
                        self.assertEqual(
                            page.locator("[data-rag-clarification-options]").count(), 0
                        )

                        # 2. '심숭전자 매출 알려줘' 자동 교정 -> queryNotice 표시 및 새로고침 복원
                        textarea.fill("심숭전자 매출 알려줘")
                        textarea.press("Enter")

                        notice_bar = page.locator('[data-rag-query-notice="corrected"]')
                        notice_bar.wait_for(state="visible", timeout=10000)
                        self.assertIn("삼성전자", notice_bar.inner_text())
                        page.wait_for_function(
                            "() => document.body.innerText.includes('300,870,903')",
                            timeout=10000,
                        )

                        # 새로고침 후 SQLite 스레드에서 queryNotice와 답변이 그대로 복원되는지 확인
                        page.reload(wait_until="networkidle")
                        reloaded_notice = page.locator('[data-rag-query-notice="corrected"]')
                        reloaded_notice.wait_for(state="visible", timeout=10000)
                        self.assertIn("삼성전자", reloaded_notice.inner_text())
                        page.wait_for_function(
                            "() => document.body.innerText.includes('300,870,903')",
                            timeout=10000,
                        )

                        # 3. '네이버 매출 알려줘' 미보유 기업 안내 및 지원 기업 후보 칩 노출
                        textarea = page.locator("textarea").first
                        textarea.fill("네이버 매출 알려줘")
                        textarea.press("Enter")

                        unsupported_chips = page.locator("[data-rag-clarification-options]")
                        unsupported_chips.wait_for(state="visible", timeout=10000)
                        page.wait_for_function(
                            "() => document.body.innerText.includes('네이버') "
                            "&& document.body.innerText.includes('등록되어 있지 않습니다')",
                            timeout=10000,
                        )
                        self.assertGreaterEqual(unsupported_chips.get_by_role("button").count(), 2)

                        self.assertEqual(console_errors, [], f"콘솔 오류 발생: {console_errors}")
                        self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_playwright_gatekeeper_natural_confirm_and_correction_smoke(self) -> None:
        """모킹된 Gatekeeper 기반 자연어 확인('어 맞아')·정정('아니 LG전자로') 멀티턴 재개를 Playwright로 검증한다."""
        _ensure_playwright_or_skip(
            self,
            "Playwright 파이썬 패키지가 설치되지 않아 자연어 확인·정정 브라우저 스모크를 건너뜁니다.",
        )
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        from src.rag.crag.precision_graph import PrecisionToolClient
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient

        multiturn_docs = [
            *_sample_e2e_docs(),
            {
                "document_id": "doc_samsung_e2e_3",
                "text": (
                    "## 1. 연결 재무제표 요약\n"
                    "(단위 : 백만원)\n"
                    "| 항목 | 2024년 |\n"
                    "| --- | ---: |\n"
                    "| 매출액 | 300,870,903 |\n"
                ),
                "source_references": [
                    {"source_doc_id": 4001, "company": "삼성전자", "doc_type": "사업보고서"}
                ],
            },
            {
                "document_id": "doc_lge_e2e_4",
                "text": (
                    "## 1. 연결 재무제표 요약\n"
                    "(단위 : 백만원)\n"
                    "| 항목 | 2024년 |\n"
                    "| --- | ---: |\n"
                    "| 매출액 | 87,728,182 |\n"
                ),
                "source_references": [
                    {"source_doc_id": 5001, "company": "LG전자", "doc_type": "사업보고서"}
                ],
            },
        ]

        gk_payloads: list[dict[str, Any]] = []

        def _mock_gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
            payload = json.loads(kwargs["input_text"])
            gk_payloads.append(payload)
            q = str(payload.get("question", ""))
            pending_q = str(payload.get("pending_question") or "")
            if q == "매출 알려줘":
                out = {
                    "decision": "clarify",
                    "confidence": "high",
                    "company": None,
                    "candidates": ["삼성전자", "LG전자"],
                    "matched_span": None,
                    "unsupported_company_name": None,
                    "normalized_query": None,
                    "pending_question": "매출 알려줘",
                    "user_message": "‘삼성전자’의 매출을 조회할까요? 다른 기업이라면 말씀해 주세요.",
                    "reason": "회사명 누락 되묻기",
                }
            elif q == "어 맞아" and pending_q:
                out = {
                    "decision": "resume_pending",
                    "confidence": "high",
                    "company": "삼성전자",
                    "candidates": ["삼성전자"],
                    "matched_span": None,
                    "unsupported_company_name": None,
                    "normalized_query": f"삼성전자 {pending_q}",
                    "pending_question": None,
                    "user_message": None,
                    "reason": "직전 되묻기 확인으로 삼성전자 보류 질문 재개",
                }
            elif q == "아니 LG전자로" and pending_q:
                out = {
                    "decision": "resume_pending",
                    "confidence": "high",
                    "company": "LG전자",
                    "candidates": ["LG전자"],
                    "matched_span": "LG전자",
                    "unsupported_company_name": None,
                    "normalized_query": f"LG전자 {pending_q}",
                    "pending_question": None,
                    "user_message": None,
                    "reason": "부정 정정으로 LG전자 보류 질문 재개",
                }
            else:
                out = {
                    "decision": "search_all",
                    "confidence": "high",
                    "company": None,
                    "candidates": [],
                    "matched_span": None,
                    "unsupported_company_name": None,
                    "normalized_query": None,
                    "pending_question": None,
                    "user_message": None,
                    "reason": "기본 전체 검색",
                }
            return json.dumps(out, ensure_ascii=False), {
                "input_tokens": 80,
                "output_tokens": 30,
                "reasoning_tokens": 0,
            }

        def _mock_h5_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
            payload = json.loads(kwargs["history"][0]["content"])
            top_doc_id = payload["initial_candidates"][0]["doc_id"]
            return (
                [
                    {
                        "type": "function_call",
                        "call_id": "call_h5_e2e_resume",
                        "name": "commit_evidence",
                        "arguments": json.dumps(
                            {
                                "evidences": [
                                    {
                                        "doc_id": top_doc_id,
                                        "line_ranges": [{"start_line": 1, "end_line": 8}],
                                        "reason": "핵심 공시 근거",
                                    }
                                ],
                                "confidence": "high",
                                "sufficiency": "sufficient",
                                "generation_mode": "p0lock",
                                "clarify_message": None,
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                {"input_tokens": 100, "output_tokens": 35, "reasoning_tokens": 0},
            )

        with TemporaryDirectory() as tmp_raw, _LocalMockTutorServer() as mock_tutor:
            tmp_dir = Path(tmp_raw)
            gk_client = QueryGatekeeperClient(
                model="gpt-6-luna",
                cache_dir=tmp_dir / "gk_cache",
                transport=_mock_gk_transport,
            )
            tool_client = PrecisionToolClient(
                model="gpt-6-luna",
                cache_dir=tmp_dir / "h5_cache",
                transport=_mock_h5_transport,
            )
            app = self._build_app(
                tmp_dir,
                mock_tutor.base_url,
                docs=multiturn_docs,
                gatekeeper_client=gk_client,
                tool_client=tool_client,
            )
            port = _pick_free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, daemon=True)
            server_thread.start()
            try:
                deadline = time.time() + 10.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "uvicorn 테스트 서버 기동 시간 초과")

                with sync_playwright() as p:
                    browser = _launch_chromium_or_skip(self, p)
                    try:
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        page.on("pageerror", lambda err: page_errors.append(str(err)))

                        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

                        # 1. 되묻기 후 후보 칩을 누르지 않고 '어 맞아' 직접 입력 -> resume_pending 자동 재개
                        textarea = page.locator("textarea").first
                        textarea.fill("매출 알려줘")
                        textarea.press("Enter")

                        chips_group = page.locator("[data-rag-clarification-options]")
                        chips_group.wait_for(state="visible", timeout=10000)
                        page.wait_for_function(
                            "() => document.body.innerText.includes('삼성전자')",
                            timeout=10000,
                        )

                        textarea.fill("어 맞아")
                        textarea.press("Enter")

                        info_notice = page.locator('[data-rag-query-notice="info"]')
                        info_notice.wait_for(state="visible", timeout=10000)
                        self.assertIn("삼성전자", info_notice.inner_text())
                        page.wait_for_function(
                            "() => document.body.innerText.includes('300,870,903')",
                            timeout=10000,
                        )
                        # 자연어 후속 입력 완료 후 과거 1턴의 후보 칩은 자동 숨김되어야 한다.
                        self.assertEqual(
                            page.locator("[data-rag-clarification-options]").count(), 0
                        )

                        # 새로고침 후 SQLite 스레드에서 queryNotice(info)와 답변이 복원되고 과거 칩은 숨김 유지
                        page.reload(wait_until="networkidle")
                        reloaded_info = page.locator('[data-rag-query-notice="info"]')
                        reloaded_info.wait_for(state="visible", timeout=10000)
                        self.assertIn("삼성전자", reloaded_info.inner_text())
                        page.wait_for_function(
                            "() => document.body.innerText.includes('300,870,903')",
                            timeout=10000,
                        )
                        self.assertEqual(
                            page.locator("[data-rag-clarification-options]").count(), 0
                        )

                        confirm_payloads = [
                            p_item for p_item in gk_payloads if p_item.get("question") == "어 맞아"
                        ]
                        self.assertEqual(len(confirm_payloads), 1)
                        self.assertEqual(confirm_payloads[0].get("pending_question"), "매출 알려줘")
                        self.assertIn(
                            "삼성전자",
                            str(confirm_payloads[0].get("last_clarify_message") or ""),
                        )

                        # 2. 새 대화에서 되묻기 후 '아니 LG전자로' 정정 입력 -> LG전자 기준 자동 재개
                        page.get_by_role("button", name="FinDart 새 대화").click()
                        page.wait_for_function(
                            "() => !new URLSearchParams(window.location.search).has('thread')",
                            timeout=5000,
                        )

                        textarea = page.locator("textarea").first
                        textarea.fill("매출 알려줘")
                        textarea.press("Enter")

                        chips_group = page.locator("[data-rag-clarification-options]")
                        chips_group.wait_for(state="visible", timeout=10000)

                        textarea.fill("아니 LG전자로")
                        textarea.press("Enter")

                        lge_notice = page.locator('[data-rag-query-notice="info"]')
                        lge_notice.wait_for(state="visible", timeout=10000)
                        self.assertIn("LG전자", lge_notice.inner_text())
                        page.wait_for_function(
                            "() => document.body.innerText.includes('87,728,182')",
                            timeout=10000,
                        )
                        self.assertEqual(
                            page.locator("[data-rag-clarification-options]").count(), 0
                        )

                        self.assertEqual(console_errors, [], f"콘솔 오류 발생: {console_errors}")
                        self.assertEqual(page_errors, [], f"페이지 예외 발생: {page_errors}")
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                server_thread.join(timeout=5.0)

    def test_findart_require_e2e_fails_explicitly_when_playwright_absent(self) -> None:
        """FINDART_REQUIRE_E2E=1이고 Playwright가 미설치이면 설치 안내와 함께 명시적으로 실패해야 한다."""
        with (
            patch.dict(os.environ, {"FINDART_REQUIRE_E2E": "1"}, clear=False),
            patch.object(
                __import__(__name__, fromlist=["_playwright_available"]),
                "_playwright_available",
                return_value=False,
            ),
            self.assertRaises(AssertionError) as ctx,
        ):
            _ensure_playwright_or_skip(self, "Playwright 미설치 테스트")
        msg = str(ctx.exception)
        self.assertIn("FINDART_REQUIRE_E2E=1", msg)
        self.assertIn("playwright install chromium", msg)

    def test_findart_require_e2e_skips_gracefully_when_unset(self) -> None:
        """FINDART_REQUIRE_E2E가 미설정이고 Playwright가 미설치이면 기존처럼 안전하게 건너뛰어야 한다."""
        env_without = {k: v for k, v in os.environ.items() if k != "FINDART_REQUIRE_E2E"}
        with (
            patch.dict(os.environ, env_without, clear=True),
            patch.object(
                __import__(__name__, fromlist=["_playwright_available"]),
                "_playwright_available",
                return_value=False,
            ),
            self.assertRaises(unittest.SkipTest) as ctx,
        ):
            _ensure_playwright_or_skip(self, "Playwright 미설치 건너뛰기 테스트")
        self.assertIn("건너뛰기", str(ctx.exception))

    def test_launch_chromium_or_skip_handles_missing_browser_binary(self) -> None:
        """Chromium 바이너리 미설치 시 FINDART_REQUIRE_E2E에 따라 실패 또는 건너뛰어야 한다."""

        class _MissingBinaryChromium:
            def launch(self, *, headless: bool = True) -> Any:
                raise RuntimeError(
                    "BrowserType.launch: Executable doesn't exist at /tmp/chrome-headless-shell"
                )

        class _FakePlaywright:
            chromium = _MissingBinaryChromium()

        env_without = {k: v for k, v in os.environ.items() if k != "FINDART_REQUIRE_E2E"}
        with (
            patch.dict(os.environ, env_without, clear=True),
            self.assertRaises(unittest.SkipTest) as skip_ctx,
        ):
            _launch_chromium_or_skip(self, _FakePlaywright())
        self.assertIn("건너뜁니다", str(skip_ctx.exception))

        with (
            patch.dict(os.environ, {"FINDART_REQUIRE_E2E": "1"}, clear=False),
            self.assertRaises(AssertionError) as fail_ctx,
        ):
            _launch_chromium_or_skip(self, _FakePlaywright())
        self.assertIn("FINDART_REQUIRE_E2E=1", str(fail_ctx.exception))
        self.assertIn("playwright install chromium", str(fail_ctx.exception))


if __name__ == "__main__":
    unittest.main()
