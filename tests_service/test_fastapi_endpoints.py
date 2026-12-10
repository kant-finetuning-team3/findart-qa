"""FastAPI HTTP/SSE 엔드포인트, 온디맨드 원문 API, 디버그 PIN 가드, 레이트리밋·예산 및 정적 SPA 서빙 회귀 테스트."""

from __future__ import annotations

import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.service.app as app_module
from src.service.app import create_app
from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.config import ServiceSettings
from src.service.infra.llm import DeterministicMockTutorLLM


def _sample_docs() -> list[dict[str, Any]]:
    """엔드포인트 검증용 합성 공시 문서 목록을 반환한다."""
    hmm_text = (
        "## 1. 영업실적 요약\n"
        "(단위 : 백만원, %)\n"
        "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 |\n"
        "| --- | --- | ---: | ---: |\n"
        "| 컨테이너 | 연결 | 10,147,727 | 8,200,000 |\n"
        "| 합계 | | 11,700,224 | 8,400,969 |\n"
    )
    kia_text = "## 1. 생산실적\n기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.\n"
    return [
        {
            "document_id": "doc_hmm_1",
            "text": hmm_text,
            "source_references": [
                {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_kia_2",
            "text": kia_text,
            "source_references": [
                {"source_doc_id": 3001, "company": "기아", "doc_type": "사업보고서"}
            ],
        },
    ]


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """text/event-stream 응답 본문을 (event, data) 튜플 목록으로 파싱한다."""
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


class FastAPIEndpointsTests(unittest.TestCase):
    """FastAPI 앱 팩토리, 라우트, 보안 가드 및 정적 SPA 서빙을 검증한다."""

    def _build_settings(
        self,
        tmp_dir: Path,
        **overrides: Any,
    ) -> ServiceSettings:
        """임시 런타임·정적 경로 기반 테스트용 ServiceSettings를 생성한다."""
        base: dict[str, Any] = {
            "default_profile": "adaptive_crag",
            "tutor_llm_provider": "mock",
            "dense_backend": "none",
            "langfuse_enabled": False,
            "runtime_dir": tmp_dir / "runtime",
            "static_dir": tmp_dir / "nonexistent_dist",
            "docs_enabled": False,
            "daily_chat_limit": 100,
            "rate_limit_per_min": 50,
        }
        base.update(overrides)
        return ServiceSettings.load("test", env={}).model_copy(update=base)

    def _build_orchestrator(
        self,
        settings: ServiceSettings,
    ) -> FinDartChatOrchestrator:
        """오프라인 합성 코퍼스 기반 테스트 오케스트레이터를 생성한다."""
        return FinDartChatOrchestrator(
            settings,
            docs=_sample_docs(),
            llm_client=DeterministicMockTutorLLM(
                model_version="mock-fastapi-v1",
                chunk_size=12,
            ),
            use_dense=False,
        )

    def test_module_app_is_fastapi_instance(self) -> None:
        """FINDART_ENV=test 환경에서 모듈 수준 app 접근 시 FastAPI 인스턴스로 지연 생성되어야 한다."""
        prev_app = app_module._default_app
        app_module._default_app = None
        try:
            with patch.dict(os.environ, {"FINDART_ENV": "test"}, clear=False):
                self.assertIsInstance(app_module.app, FastAPI)
                self.assertTrue(app_module.app.state.background_initialize)
        finally:
            app_module._default_app = prev_app

    def test_background_initialize_exposes_503_while_loading_then_200_ready(self) -> None:
        """background_initialize=True는 즉시 기동해 로딩 중 503을 반환하고 완료 후 200 ready로 전환해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp))
            orch = self._build_orchestrator(settings)
            started = threading.Event()
            release = threading.Event()
            orig_initialize = orch.initialize

            def _gated_initialize() -> None:
                started.set()
                release.wait(timeout=5.0)
                orig_initialize()

            orch.initialize = _gated_initialize  # type: ignore[method-assign]
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
                background_initialize=True,
            )
            try:
                with TestClient(app) as client:
                    self.assertTrue(started.wait(timeout=2.0))

                    # 초기화 진행 중에도 HTTP 응답(503 not_ready)이 즉시 반환되어야 한다.
                    health_loading = client.get("/api/health/ready")
                    self.assertEqual(health_loading.status_code, 503)
                    loading_body = health_loading.json()
                    self.assertEqual(loading_body["status"], "not_ready")
                    self.assertFalse(loading_body["ready"])
                    self.assertIn("초기화", loading_body["reason"])

                    run_loading = client.post(
                        "/api/v1/chat/runs",
                        json={"question": "HMM 매출액"},
                    )
                    self.assertEqual(run_loading.status_code, 503)
                    self.assertIn("초기화", run_loading.json()["detail"])

                    release.set()
                    deadline = time.monotonic() + 5.0
                    ready_resp = None
                    while time.monotonic() < deadline:
                        cand = client.get("/api/health/ready")
                        if cand.status_code == 200:
                            ready_resp = cand
                            break
                        time.sleep(0.02)

                    self.assertIsNotNone(
                        ready_resp, "백그라운드 초기화 완료 후 200 ready가 되어야 한다"
                    )
                    assert ready_resp is not None
                    ready_body = ready_resp.json()
                    self.assertEqual(ready_body["status"], "ready")
                    self.assertTrue(ready_body["ready"])
                    self.assertEqual(ready_body["document_count"], 2)
            finally:
                release.set()

    def test_background_initialize_fail_closed_503_when_init_raises(self) -> None:
        """백그라운드 초기화가 실패하더라도 서버는 크래시 없이 fail-closed 503을 유지해야 한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            settings = self._build_settings(
                tmp_path,
                data_dir=tmp_path / "missing_data",
            )
            orch = FinDartChatOrchestrator(settings, use_dense=False)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
                background_initialize=True,
            )
            with TestClient(app) as client:
                deadline = time.monotonic() + 5.0
                final_body: dict[str, Any] = {}
                while time.monotonic() < deadline:
                    resp = client.get("/api/health/ready")
                    self.assertEqual(resp.status_code, 503)
                    final_body = resp.json()
                    if "코퍼스" in (final_body.get("reason") or ""):
                        break
                    time.sleep(0.02)
                self.assertEqual(final_body["status"], "not_ready")
                self.assertFalse(final_body["ready"])
                self.assertIn("코퍼스", final_body["reason"])
                self.assertNotIn("missing_data", final_body["reason"])
                self.assertNotIn("/tmp/", final_body["reason"])

    def test_health_ready_fail_closed_503_when_not_initialized(self) -> None:
        """초기화되지 않은 상태에서는 /api/health/ready가 503 not_ready를 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp))
            orch = self._build_orchestrator(settings)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=False,
            )
            with TestClient(app) as client:
                resp = client.get("/api/health/ready")
                self.assertEqual(resp.status_code, 503)
                body = resp.json()
                self.assertEqual(body["status"], "not_ready")
                self.assertFalse(body["ready"])
                self.assertTrue(body["reason"])

                # 준비되지 않은 상태에서 채팅 요청도 503으로 차단되어야 한다.
                chat_resp = client.post("/api/v1/chat", json={"question": "HMM 매출액"})
                self.assertEqual(chat_resp.status_code, 503)

    def test_health_ready_fail_closed_when_init_raises(self) -> None:
        """lifespan 초기화가 실패하더라도 서버는 크래시 없이 503 not_ready를 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            settings = self._build_settings(
                tmp_path,
                data_dir=tmp_path / "missing_data",
            )
            orch = FinDartChatOrchestrator(settings, use_dense=False)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
            )
            with TestClient(app) as client:
                resp = client.get("/api/health/ready")
                self.assertEqual(resp.status_code, 503)
                body = resp.json()
                self.assertEqual(body["status"], "not_ready")
                self.assertFalse(body["ready"])
                self.assertIn("코퍼스", body["reason"])
                self.assertNotIn("missing_data", body["reason"])
                self.assertNotIn("/tmp/", body["reason"])

    def test_core_routes_chat_stream_docs_companies_feedback_threads(self) -> None:
        """헬스, 채팅, SSE 스트리밍, 문서 조회, 발행사 목록, 피드백, 스레드 조회/삭제가 모두 동작해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp))
            orch = self._build_orchestrator(settings)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
            )
            with TestClient(app) as client:
                # 1. 준비 상태 점검 (200 ready)
                health = client.get("/api/health/ready")
                self.assertEqual(health.status_code, 200)
                h_body = health.json()
                self.assertEqual(h_body["status"], "ready")
                self.assertTrue(h_body["ready"])
                self.assertEqual(h_body["document_count"], 2)
                self.assertEqual(h_body["default_profile"], "adaptive_crag")
                self.assertFalse(h_body["pin_required"])

                # 2. 발행사 목록 조회
                companies = client.get("/api/v1/companies")
                self.assertEqual(companies.status_code, 200)
                c_body = companies.json()
                self.assertEqual(c_body["total_companies"], 2)
                self.assertEqual(c_body["total_documents"], 2)
                names = [item["company"] for item in c_body["companies"]]
                self.assertEqual(names, ["HMM", "기아"])

                # 3. 온디맨드 공시 원문 조회 (200 및 404)
                doc_ok = client.get("/api/v1/docs/doc_hmm_1")
                self.assertEqual(doc_ok.status_code, 200)
                d_body = doc_ok.json()
                self.assertEqual(d_body["document_id"], "doc_hmm_1")
                self.assertEqual(d_body["company"], "HMM")
                self.assertIn("10,147,727", d_body["text"])
                self.assertGreaterEqual(len(d_body["outline"]), 1)

                doc_missing = client.get("/api/v1/docs/nonexistent_doc")
                self.assertEqual(doc_missing.status_code, 404)

                # 4. 단건 채팅 API
                chat_resp = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 당기 매출액 알려줘", "thread_id": "t-api-1"},
                )
                self.assertEqual(chat_resp.status_code, 200)
                chat_body = chat_resp.json()
                self.assertEqual(chat_body["status"], "sufficient")
                self.assertEqual(chat_body["thread_id"], "t-api-1")
                self.assertTrue(chat_body["trace_id"])
                self.assertTrue(chat_body["sources"])

                # 5. SSE 스트리밍 API (헤더 및 이벤트 순서 검증)
                stream_resp = client.post(
                    "/api/v1/chat/stream",
                    json={"question": "기아 2024년 생산실적 알려줘", "thread_id": "t-api-2"},
                )
                self.assertEqual(stream_resp.status_code, 200)
                self.assertIn("text/event-stream", stream_resp.headers["content-type"])
                self.assertEqual(stream_resp.headers.get("cache-control"), "no-cache")
                self.assertEqual(stream_resp.headers.get("x-accel-buffering"), "no")

                events = _parse_sse_events(stream_resp.text)
                event_names = [name for name, _ in events]
                self.assertEqual(event_names[0], "status")
                self.assertIn("sources", event_names)
                self.assertIn("delta", event_names)
                self.assertEqual(event_names[-1], "done")
                self.assertLess(
                    event_names.index("status"),
                    event_names.index("sources"),
                )
                self.assertLess(
                    event_names.index("sources"),
                    event_names.index("delta"),
                )
                done_payload = events[-1][1]
                self.assertEqual(done_payload["status"], "sufficient")
                self.assertEqual(done_payload["thread_id"], "t-api-2")

                # 6. 피드백 제출
                fb_resp = client.post(
                    "/api/v1/feedback",
                    json={
                        "trace_id": chat_body["trace_id"],
                        "thread_id": "t-api-1",
                        "rating": "up",
                        "comment": "정확한 표 수치입니다.",
                    },
                )
                self.assertEqual(fb_resp.status_code, 200)
                fb_body = fb_resp.json()
                self.assertTrue(fb_body["ok"])
                self.assertEqual(fb_body["rating"], "up")
                self.assertGreaterEqual(fb_body["feedback_id"], 1)

                # 7. 스레드 조회 및 삭제
                th_get = client.get("/api/v1/threads/t-api-1")
                self.assertEqual(th_get.status_code, 200)
                self.assertEqual(th_get.json()["thread_id"], "t-api-1")
                self.assertEqual(len(th_get.json()["turns"]), 1)

                th_del = client.delete("/api/v1/threads/t-api-1")
                self.assertEqual(th_del.status_code, 200)
                self.assertTrue(th_del.json()["deleted"])

                th_after = client.get("/api/v1/threads/t-api-1")
                self.assertEqual(th_after.status_code, 404)

    def test_debug_pin_guard_and_verify_endpoint(self) -> None:
        """DEBUG_PIN이 설정되면 디버그 검증 및 진단·비기본 프로필 요청에 X-Debug-Pin이 강제되어야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp), debug_pin="secret-2026")
            orch = self._build_orchestrator(settings)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
            )
            with TestClient(app) as client:
                # 1. PIN 검증 엔드포인트 (오류 403 / 성공 200)
                bad_verify = client.post("/api/v1/debug/verify", json={"pin": "wrong"})
                self.assertEqual(bad_verify.status_code, 403)
                self.assertFalse(bad_verify.json()["ok"])
                self.assertTrue(bad_verify.json()["pin_required"])

                ok_verify = client.post(
                    "/api/v1/debug/verify",
                    json={"pin": "secret-2026"},
                )
                self.assertEqual(ok_verify.status_code, 200)
                self.assertTrue(ok_verify.json()["ok"])
                self.assertTrue(ok_verify.json()["pin_required"])

                # 2. 일반 사용자 요청은 PIN 없이 성공
                normal = client.post("/api/v1/chat", json={"question": "HMM 매출액"})
                self.assertEqual(normal.status_code, 200)
                self.assertIsNone(normal.json()["diagnostics"])

                # 3. include_diagnostics 또는 비기본 프로필은 PIN 누락/오류 시 403
                no_pin_diag = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 매출액", "include_diagnostics": True},
                )
                self.assertEqual(no_pin_diag.status_code, 403)

                wrong_pin_profile = client.post(
                    "/api/v1/chat/stream",
                    json={"question": "HMM 매출액", "profile": "bm25_top3"},
                    headers={"X-Debug-Pin": "nope"},
                )
                self.assertEqual(wrong_pin_profile.status_code, 403)

                # 4. 올바른 X-Debug-Pin 제공 시 200 및 diagnostics 포함
                ok_diag = client.post(
                    "/api/v1/chat",
                    json={
                        "question": "HMM 매출액",
                        "profile": "bm25_top3",
                        "include_diagnostics": True,
                    },
                    headers={"X-Debug-Pin": "secret-2026"},
                )
                self.assertEqual(ok_diag.status_code, 200)
                body = ok_diag.json()
                self.assertEqual(body["profile"], "bm25_top3")
                self.assertIsNotNone(body["diagnostics"])

    def test_debug_verify_without_pin_configured(self) -> None:
        """DEBUG_PIN이 비어 있으면 /api/v1/debug/verify가 pin_required=False로 200을 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp), debug_pin=None)
            orch = self._build_orchestrator(settings)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
            )
            with TestClient(app) as client:
                resp = client.post("/api/v1/debug/verify", json={"pin": ""})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json(), {"ok": True, "pin_required": False})

    def test_rate_limit_and_daily_budget_return_429(self) -> None:
        """IP 레이트리밋과 일일 예산 초과 시 HTTP 429를 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            # 1. IP 레이트리밋 검증 (X-Real-IP별 분리)
            settings_rl = self._build_settings(
                Path(tmp) / "rl",
                rate_limit_per_min=2,
                daily_chat_limit=100,
            )
            app_rl = create_app(
                settings=settings_rl,
                orchestrator=self._build_orchestrator(settings_rl),
                auto_initialize=True,
            )
            with TestClient(app_rl) as client:
                headers_a = {"X-Real-IP": "203.0.113.10"}
                headers_b = {"X-Real-IP": "203.0.113.20"}
                self.assertEqual(
                    client.post(
                        "/api/v1/chat", json={"question": "HMM 매출액"}, headers=headers_a
                    ).status_code,
                    200,
                )
                self.assertEqual(
                    client.post(
                        "/api/v1/chat/stream", json={"question": "HMM 매출액"}, headers=headers_a
                    ).status_code,
                    200,
                )
                limited = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 매출액"},
                    headers=headers_a,
                )
                self.assertEqual(limited.status_code, 429)
                self.assertIn("retry-after", limited.headers)

                # 다른 IP는 영향받지 않아야 한다.
                other_ip = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 매출액"},
                    headers=headers_b,
                )
                self.assertEqual(other_ip.status_code, 200)

            # 2. 일일 예산 초과 검증
            settings_budget = self._build_settings(
                Path(tmp) / "budget",
                rate_limit_per_min=50,
                daily_chat_limit=1,
            )
            app_budget = create_app(
                settings=settings_budget,
                orchestrator=self._build_orchestrator(settings_budget),
                auto_initialize=True,
            )
            with TestClient(app_budget) as client:
                first = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 매출액"},
                    headers={"X-Real-IP": "198.51.100.1"},
                )
                self.assertEqual(first.status_code, 200)
                second = client.post(
                    "/api/v1/chat/stream",
                    json={"question": "HMM 매출액"},
                    headers={"X-Real-IP": "198.51.100.2"},
                )
                self.assertEqual(second.status_code, 429)

    def test_docs_disabled_by_default_and_static_spa_fallback(self) -> None:
        """DOCS_ENABLED=False일 때 /docs·/openapi.json이 404이고 STATIC_DIR 자산·SPA 폴백이 동작해야 한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dist_dir = tmp_path / "dist"
            assets_dir = dist_dir / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            (dist_dir / "index.html").write_text(
                "<!doctype html><html><body><div id='root'>FinDart SPA</div></body></html>",
                encoding="utf-8",
            )
            (assets_dir / "app-abc123.js").write_text(
                "console.log('findart');",
                encoding="utf-8",
            )

            settings = self._build_settings(
                tmp_path,
                static_dir=dist_dir,
                docs_enabled=False,
            )
            orch = self._build_orchestrator(settings)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
            )
            with TestClient(app) as client:
                # OpenAPI/Swagger 비활성화 (SPA 폴백으로 덮이지 않고 404 반환)
                self.assertEqual(client.get("/docs").status_code, 404)
                self.assertEqual(client.get("/redoc").status_code, 404)
                self.assertEqual(client.get("/openapi.json").status_code, 404)
                self.assertEqual(client.get("/api/nonexistent").status_code, 404)

                # 정적 해시 자산은 immutable 캐시 헤더로 서빙
                asset_resp = client.get("/assets/app-abc123.js")
                self.assertEqual(asset_resp.status_code, 200)
                self.assertIn("immutable", asset_resp.headers.get("cache-control", ""))
                self.assertIn("findart", asset_resp.text)

                # 존재하지 않는 자산 및 인코딩된 경로 순회 시도는 404
                self.assertEqual(client.get("/assets/missing.js").status_code, 404)
                self.assertEqual(
                    client.get("/assets/%2e%2e/index.html").status_code,
                    404,
                )

                # 루트 및 클라이언트 라우트는 index.html로 SPA 폴백
                root_resp = client.get("/")
                self.assertEqual(root_resp.status_code, 200)
                self.assertIn("FinDart SPA", root_resp.text)

                spa_resp = client.get("/threads/demo-123")
                self.assertEqual(spa_resp.status_code, 200)
                self.assertIn("FinDart SPA", spa_resp.text)

    def test_serve_static_false_disables_spa_even_when_dist_exists(self) -> None:
        """serve_static=False일 때는 web/dist가 존재해도 정적 SPA를 서빙하지 않고 개발 안내 JSON만 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dist_dir = tmp_path / "dist"
            assets_dir = dist_dir / "assets"
            assets_dir.mkdir(parents=True)
            (dist_dir / "index.html").write_text(
                "<!doctype html><html><body>FinDart SPA</body></html>",
                encoding="utf-8",
            )
            (assets_dir / "app-abc123.js").write_text(
                "console.log('findart');",
                encoding="utf-8",
            )

            settings = self._build_settings(
                tmp_path,
                static_dir=dist_dir,
                docs_enabled=True,
                serve_static=False,
            )
            orch = self._build_orchestrator(settings)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
            )
            with TestClient(app) as client:
                root_resp = client.get("/")
                self.assertEqual(root_resp.status_code, 200)
                body = root_resp.json()
                self.assertFalse(body["serve_static"])
                self.assertEqual(body["frontend_dev_url"], "http://127.0.0.1:5173")
                self.assertEqual(body["docs_url"], "/docs")
                self.assertEqual(client.get("/assets/app-abc123.js").status_code, 404)
                self.assertEqual(client.get("/threads/demo-123").status_code, 404)
                self.assertEqual(client.get("/api/health/ready").status_code, 200)

    def test_docs_enabled_true_exposes_openapi(self) -> None:
        """DOCS_ENABLED=True일 때 /openapi.json과 /docs가 200을 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp), docs_enabled=True)
            orch = self._build_orchestrator(settings)
            app = create_app(
                settings=settings,
                orchestrator=orch,
                auto_initialize=True,
            )
            with TestClient(app) as client:
                self.assertEqual(client.get("/openapi.json").status_code, 200)
                self.assertEqual(client.get("/docs").status_code, 200)

    def test_health_ready_exposes_default_thinking_mode_and_sanitized_host(self) -> None:
        """/api/health/ready는 default_thinking_mode와 토큰·쿼리가 제거된 tutor_endpoint_host를 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp),
                tutor_llm_base_url="https://user:secret@6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1?api_key=leak",
                tutor_llm_thinking_mode="postthink_b512g",
            )
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)
            with TestClient(app) as client:
                resp = client.get("/api/health/ready")
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["default_thinking_mode"], "postthink_b512g")
                self.assertEqual(
                    body["tutor_endpoint_host"],
                    "https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud",
                )
                self.assertNotIn("secret", body["tutor_endpoint_host"])
                self.assertNotIn("leak", body["tutor_endpoint_host"])

    def test_thinking_mode_override_pin_guard_and_pin_brute_force_429(self) -> None:
        """공개 안전 프리셋(postthink_b512g/p0lock)은 PIN 없이 허용하고, 비공개 모드·비기본 프로필·디버그 필드는 PIN 및 429 레이트리밋으로 보호해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp),
                debug_pin="7788",
                tutor_llm_thinking_mode="postthink_b512g",
                debug_pin_rate_limit_per_min=5,
                rate_limit_per_min=50,
            )
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)
            with TestClient(app) as client:
                # 1) 기본 프로필 + 디버그 비활성화 조건에서 공개 안전 프리셋 2종은 PIN 없이 허용된다.
                for preset in ("postthink_b512g", "p0lock"):
                    ok_public = client.post(
                        "/api/v1/chat",
                        json={"question": "HMM 매출액", "thinking_mode": preset},
                        headers={"X-Real-IP": "198.51.100.10"},
                    )
                    self.assertEqual(ok_public.status_code, 200, preset)
                    self.assertIsNone(ok_public.json()["diagnostics"])

                # 2) 비공개 추론 모드 3종은 PIN 없이 403으로 차단되고, 유효 PIN으로는 200이어야 한다.
                for private_mode in ("adaptive_postthink", "b512g", "endpoint_default"):
                    denied = client.post(
                        "/api/v1/chat",
                        json={"question": "HMM 매출액", "thinking_mode": private_mode},
                        headers={"X-Real-IP": f"198.51.100.{private_mode}"},
                    )
                    self.assertEqual(denied.status_code, 403, private_mode)

                    allowed = client.post(
                        "/api/v1/chat",
                        json={
                            "question": "HMM 매출액",
                            "thinking_mode": private_mode,
                            "include_diagnostics": True,
                        },
                        headers={"X-Real-IP": "198.51.100.12", "X-Debug-Pin": "7788"},
                    )
                    self.assertEqual(allowed.status_code, 200, private_mode)
                    self.assertEqual(
                        allowed.json()["diagnostics"]["thinking_mode_requested"],
                        private_mode,
                    )

                # 3) 공개 프리셋(p0lock)이라도 디버그 필드 또는 비기본 프로필과 결합하면 PIN 없이 403이어야 한다.
                for blocked_body in (
                    {
                        "question": "HMM 매출액",
                        "thinking_mode": "p0lock",
                        "include_diagnostics": True,
                    },
                    {
                        "question": "HMM 매출액",
                        "thinking_mode": "p0lock",
                        "include_thinking": True,
                    },
                    {
                        "question": "HMM 매출액",
                        "thinking_mode": "p0lock",
                        "profile": "bm25_top3",
                    },
                    {
                        "question": "HMM 매출액",
                        "thinking_mode": "p0lock",
                        "profile": "hybrid_no_luna",
                    },
                ):
                    blocked = client.post(
                        "/api/v1/chat",
                        json=blocked_body,
                        headers={"X-Real-IP": "198.51.100.13"},
                    )
                    self.assertEqual(blocked.status_code, 403, blocked_body)

                allowed_p0_diag = client.post(
                    "/api/v1/chat",
                    json={
                        "question": "HMM 매출액",
                        "thinking_mode": "p0lock",
                        "include_diagnostics": True,
                    },
                    headers={"X-Real-IP": "198.51.100.12", "X-Debug-Pin": "7788"},
                )
                self.assertEqual(allowed_p0_diag.status_code, 200)
                self.assertEqual(
                    allowed_p0_diag.json()["diagnostics"]["effective_thinking_mode"], "p0lock"
                )

                # 4) /api/v1/debug/verify 브루트포스 5회 초과 시 6회차는 HTTP 429
                attacker_ip = {"X-Real-IP": "198.51.100.99"}
                for _ in range(5):
                    r = client.post(
                        "/api/v1/debug/verify",
                        json={"pin": "0000"},
                        headers=attacker_ip,
                    )
                    self.assertEqual(r.status_code, 403)
                throttled_verify = client.post(
                    "/api/v1/debug/verify",
                    json={"pin": "7788"},
                    headers=attacker_ip,
                )
                self.assertEqual(throttled_verify.status_code, 429)
                self.assertIn("retry-after", throttled_verify.headers)

                # 5) 채팅 X-Debug-Pin 오입력 5회 초과 시 6회차는 HTTP 429
                chat_attacker = {"X-Real-IP": "198.51.100.100", "X-Debug-Pin": "1111"}
                for _ in range(5):
                    r = client.post(
                        "/api/v1/chat",
                        json={"question": "HMM 매출액", "include_diagnostics": True},
                        headers=chat_attacker,
                    )
                    self.assertEqual(r.status_code, 403)
                throttled_chat_pin = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 매출액", "include_diagnostics": True},
                    headers={"X-Real-IP": "198.51.100.100", "X-Debug-Pin": "7788"},
                )
                self.assertEqual(throttled_chat_pin.status_code, 429)
                self.assertIn("retry-after", throttled_chat_pin.headers)

    def test_feedback_endpoint_ip_rate_limit_returns_429(self) -> None:
        """/api/v1/feedback은 IP별 한도 초과 시 HTTP 429를 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp),
                feedback_rate_limit_per_min=3,
            )
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)
            with TestClient(app) as client:
                headers = {"X-Real-IP": "203.0.113.55"}
                for idx in range(3):
                    resp = client.post(
                        "/api/v1/feedback",
                        json={"trace_id": f"trace-{idx}", "rating": "up"},
                        headers=headers,
                    )
                    self.assertEqual(resp.status_code, 200)

                limited = client.post(
                    "/api/v1/feedback",
                    json={"trace_id": "trace-3", "rating": "down"},
                    headers=headers,
                )
                self.assertEqual(limited.status_code, 429)
                self.assertIn("retry-after", limited.headers)

                # 다른 IP는 영향받지 않아야 한다.
                other = client.post(
                    "/api/v1/feedback",
                    json={"trace_id": "trace-other", "rating": "up"},
                    headers={"X-Real-IP": "203.0.113.56"},
                )
                self.assertEqual(other.status_code, 200)

    def test_thread_diagnostics_endpoint_pin_guard_rate_limit_and_no_store(
        self,
    ) -> None:
        """GET /api/v1/threads/{thread_id}/diagnostics는 X-Debug-Pin·레이트리밋·Cache-Control: no-store·예산 미차감을 준수해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp) / "with-pin",
                debug_pin="secret-2026",
                daily_chat_limit=5,
                debug_pin_rate_limit_per_min=5,
                rate_limit_per_min=50,
            )
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)
            with TestClient(app) as client:
                # 1) 일반 모드 질문 1건(PIN 없음, include_diagnostics=False) 실행
                normal_res = client.post(
                    "/api/v1/chat",
                    json={
                        "question": "HMM 기타 부문 매출액은?",
                        "thread_id": "thr-ondemand-1",
                        "include_diagnostics": False,
                    },
                    headers={"X-Real-IP": "198.51.100.20"},
                )
                self.assertEqual(normal_res.status_code, 200)
                normal_body = normal_res.json()
                self.assertIsNone(normal_body["diagnostics"])
                trace_id = normal_body["trace_id"]

                # 2) 비인증 GET /api/v1/threads/{thread_id}에는 진단 데이터가 노출되지 않아야 한다.
                public_thread = client.get("/api/v1/threads/thr-ondemand-1")
                self.assertEqual(public_thread.status_code, 200)
                self.assertNotIn("diagnostics_by_trace", public_thread.json())
                self.assertNotIn("turn_diagnostics", public_thread.json())

                # 3) PIN 누락·오입력 시 403, 5회 초과 오입력 시 429 + Retry-After
                no_pin = client.get(
                    "/api/v1/threads/thr-ondemand-1/diagnostics",
                    headers={"X-Real-IP": "198.51.100.21"},
                )
                self.assertEqual(no_pin.status_code, 403)

                attacker_ip = {"X-Real-IP": "198.51.100.22", "X-Debug-Pin": "wrong"}
                for _ in range(5):
                    bad = client.get(
                        "/api/v1/threads/thr-ondemand-1/diagnostics",
                        headers=attacker_ip,
                    )
                    self.assertEqual(bad.status_code, 403)
                throttled = client.get(
                    "/api/v1/threads/thr-ondemand-1/diagnostics",
                    headers={"X-Real-IP": "198.51.100.22", "X-Debug-Pin": "secret-2026"},
                )
                self.assertEqual(throttled.status_code, 429)
                self.assertIn("retry-after", throttled.headers)

                # 4) 유효한 X-Debug-Pin 시 200 + Cache-Control: no-store + 저장된 진단 반환 및 예산 미차감
                ok_diag = client.get(
                    "/api/v1/threads/thr-ondemand-1/diagnostics",
                    headers={"X-Real-IP": "198.51.100.23", "X-Debug-Pin": "secret-2026"},
                )
                self.assertEqual(ok_diag.status_code, 200)
                self.assertEqual(ok_diag.headers.get("cache-control"), "no-store")
                diag_body = ok_diag.json()
                self.assertEqual(diag_body["thread_id"], "thr-ondemand-1")
                self.assertIn(trace_id, diag_body["diagnostics_by_trace"])
                saved_diag = diag_body["diagnostics_by_trace"][trace_id]
                self.assertEqual(saved_diag["routing_action"], "search")
                self.assertIsNotNone(saved_diag["latency_breakdown"]["retrieval_ms"])
                self.assertEqual(orch.storage.get_daily_budget_usage(), 1)

                # 5) 미존재 또는 삭제된 스레드는 404 반환
                missing = client.get(
                    "/api/v1/threads/non-existent/diagnostics",
                    headers={"X-Real-IP": "198.51.100.23", "X-Debug-Pin": "secret-2026"},
                )
                self.assertEqual(missing.status_code, 404)

                client.delete("/api/v1/threads/thr-ondemand-1")
                after_del = client.get(
                    "/api/v1/threads/thr-ondemand-1/diagnostics",
                    headers={"X-Real-IP": "198.51.100.23", "X-Debug-Pin": "secret-2026"},
                )
                self.assertEqual(after_del.status_code, 404)

            # 6) DEBUG_PIN 미설정 환경에서는 헤더 없이도 200을 반환해야 한다.
            settings_no_pin = self._build_settings(Path(tmp) / "no-pin", debug_pin=None)
            orch_no_pin = self._build_orchestrator(settings_no_pin)
            app_no_pin = create_app(
                settings=settings_no_pin, orchestrator=orch_no_pin, auto_initialize=True
            )
            with TestClient(app_no_pin) as client_no_pin:
                chat_res = client_no_pin.post(
                    "/api/v1/chat",
                    json={"question": "HMM 매출액", "thread_id": "thr-nopin-1"},
                )
                self.assertEqual(chat_res.status_code, 200)
                t_id = chat_res.json()["trace_id"]
                diag_res = client_no_pin.get("/api/v1/threads/thr-nopin-1/diagnostics")
                self.assertEqual(diag_res.status_code, 200)
                self.assertEqual(diag_res.headers.get("cache-control"), "no-store")
                self.assertIn(t_id, diag_res.json()["diagnostics_by_trace"])

    def test_anonymous_session_cookie_lazy_issuance_and_thread_ownership_isolation(self) -> None:
        """무쿠키 목록 조회는 쿠키·DB 쓰기 없이 []를 반환하고, 첫 질문 시 지연 발급된 세션 쿠키로 전 스레드 경로를 격리해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp),
                debug_pin="pin-9999",
                daily_chat_limit=5,
                rate_limit_per_min=50,
            )
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)
            with TestClient(app) as client_a, TestClient(app) as client_b, TestClient(app) as anon:
                # 1) 무쿠키 GET /api/v1/threads -> [] 반환, Set-Cookie 미발급, DB 스레드 0건
                empty_list = anon.get("/api/v1/threads")
                self.assertEqual(empty_list.status_code, 200)
                self.assertEqual(empty_list.json(), {"threads": []})
                self.assertNotIn("set-cookie", empty_list.headers)
                row_count = orch.storage._conn.execute("SELECT COUNT(*) FROM threads").fetchone()[0]
                self.assertEqual(row_count, 0)

                # 2) 세션 A 첫 질문 시 HttpOnly; SameSite=Lax 쿠키 지연 발급 + 서버 thread_id 생성
                res_a = client_a.post(
                    "/api/v1/chat",
                    json={"question": "HMM 당기 매출액 알려줘"},
                    headers={"X-Real-IP": "198.51.100.1"},
                )
                self.assertEqual(res_a.status_code, 200)
                set_cookie = res_a.headers.get("set-cookie", "")
                self.assertIn(f"{settings.session_cookie_name}=", set_cookie)
                self.assertIn("httponly", set_cookie.lower())
                self.assertIn("samesite=lax", set_cookie.lower())
                self.assertIn(f"max-age={settings.thread_ttl_hours * 3600}", set_cookie.lower())
                self.assertNotIn("; secure", set_cookie.lower())

                body_a = res_a.json()
                thread_a = body_a["thread_id"]
                trace_a = body_a["trace_id"]
                self.assertTrue(thread_a)
                self.assertEqual(orch.storage.get_daily_budget_usage(), 1)

                # 3) 세션 A 목록 조회 시 1건 반환 + 슬라이딩 Set-Cookie 갱신
                list_a = client_a.get("/api/v1/threads")
                self.assertEqual(list_a.status_code, 200)
                self.assertIn("set-cookie", list_a.headers)
                threads_a = list_a.json()["threads"]
                self.assertEqual(len(threads_a), 1)
                self.assertEqual(threads_a[0]["thread_id"], thread_a)
                self.assertEqual(threads_a[0]["turn_count"], 1)
                self.assertFalse(threads_a[0]["has_running_turn"])
                self.assertIn("HMM", threads_a[0]["title"])

                # 4) 세션 A 피드백 제출 시 thread_turns.feedback_rating 동기화
                fb_a = client_a.post(
                    "/api/v1/feedback",
                    json={"trace_id": trace_a, "thread_id": thread_a, "rating": "up"},
                    headers={"X-Real-IP": "198.51.100.1"},
                )
                self.assertEqual(fb_a.status_code, 200)
                detail_a = client_a.get(f"/api/v1/threads/{thread_a}")
                self.assertEqual(detail_a.status_code, 200)
                self.assertEqual(detail_a.json()["turns"][0]["feedback_rating"], "up")

                # 5) 세션 B가 별도 대화 생성해 쿠키를 획득
                res_b = client_b.post(
                    "/api/v1/chat",
                    json={"question": "기아 2024년 생산실적 알려줘"},
                    headers={"X-Real-IP": "198.51.100.2"},
                )
                self.assertEqual(res_b.status_code, 200)
                thread_b = res_b.json()["thread_id"]
                self.assertNotEqual(thread_a, thread_b)
                budget_before_attack = orch.storage.get_daily_budget_usage()

                # 6) 무쿠키(anon) 및 타 세션(client_b)의 스레드 조회·삭제·진단·이어쓰기 모두 404 차단 + 예산 미차감
                for outsider in (anon, client_b):
                    self.assertEqual(outsider.get(f"/api/v1/threads/{thread_a}").status_code, 404)
                    self.assertEqual(
                        outsider.delete(f"/api/v1/threads/{thread_a}").status_code, 404
                    )
                    self.assertEqual(
                        outsider.get(
                            f"/api/v1/threads/{thread_a}/diagnostics",
                            headers={"X-Debug-Pin": "pin-9999"},
                        ).status_code,
                        404,
                    )
                    self.assertEqual(
                        outsider.post(
                            "/api/v1/chat",
                            json={"question": "탈취 시도", "thread_id": thread_a},
                            headers={"X-Real-IP": "198.51.100.3"},
                        ).status_code,
                        404,
                    )
                    self.assertEqual(
                        outsider.post(
                            "/api/v1/chat/stream",
                            json={"question": "탈취 시도", "thread_id": thread_a},
                            headers={"X-Real-IP": "198.51.100.3"},
                        ).status_code,
                        404,
                    )
                    self.assertEqual(
                        outsider.post(
                            "/api/v1/chat/runs",
                            json={"question": "탈취 시도", "thread_id": thread_a},
                            headers={"X-Real-IP": "198.51.100.3"},
                        ).status_code,
                        404,
                    )
                self.assertEqual(orch.storage.get_daily_budget_usage(), budget_before_attack)

                # 타 세션·무쿠키 피드백은 세션 A 턴의 feedback_rating을 덮어쓰지 않아야 한다.
                client_b.post(
                    "/api/v1/feedback",
                    json={"trace_id": trace_a, "thread_id": thread_a, "rating": "down"},
                    headers={"X-Real-IP": "198.51.100.2"},
                )
                self.assertEqual(
                    client_a.get(f"/api/v1/threads/{thread_a}").json()["turns"][0][
                        "feedback_rating"
                    ],
                    "up",
                )

                # 세션 B 목록에는 세션 B 스레드만 노출되어야 한다.
                list_b = client_b.get("/api/v1/threads").json()["threads"]
                self.assertEqual([item["thread_id"] for item in list_b], [thread_b])

                # 세션 A가 본인 스레드를 삭제하면 목록과 상세에서 사라져야 한다.
                del_a = client_a.delete(f"/api/v1/threads/{thread_a}")
                self.assertEqual(del_a.status_code, 200)
                self.assertTrue(del_a.json()["deleted"])
                self.assertEqual(client_a.get(f"/api/v1/threads/{thread_a}").status_code, 404)
                self.assertEqual(client_a.get("/api/v1/threads").json()["threads"], [])

    def test_session_cookie_secure_flag_honors_setting(self) -> None:
        """session_cookie_secure=True 설정 시 Set-Cookie 헤더에 Secure 속성이 포함되어야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp), session_cookie_secure=True)
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)
            with TestClient(app) as client:
                resp = client.post("/api/v1/chat", json={"question": "HMM 매출액"})
                self.assertEqual(resp.status_code, 200)
                set_cookie = resp.headers.get("set-cookie", "").lower()
                self.assertIn("secure", set_cookie)
                self.assertIn("httponly", set_cookie)
                self.assertIn("samesite=lax", set_cookie)

    def test_sqlite_migration_and_thread_guardrail_fields_roundtrip(self) -> None:
        """구 SQLite DB 무손실 ALTER TABLE 마이그레이션 및 GET /threads/{id}의 query_notice·clarification_options 복원을 검증한다."""
        import sqlite3

        from src.rag.crag.precision_graph import PrecisionToolClient
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runtime_dir = tmp_path / "runtime"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            db_path = runtime_dir / "service.sqlite3"

            # 1) 구 스키마(query_notice_json, clarification_options_json 없음) DB 사전 생성
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE threads (
                    thread_id TEXT PRIMARY KEY,
                    owner_token_hash TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    slot_state_json TEXT NOT NULL DEFAULT '{}',
                    turn_history_json TEXT NOT NULL DEFAULT '[]',
                    turn_summaries_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE TABLE thread_turns (
                    turn_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'sufficient',
                    run_id TEXT,
                    is_running INTEGER NOT NULL DEFAULT 0,
                    cancelled INTEGER NOT NULL DEFAULT 0,
                    trace_id TEXT NOT NULL DEFAULT '',
                    profile TEXT NOT NULL DEFAULT 'adaptive_crag',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    model_version TEXT,
                    latency_ms REAL,
                    error_code TEXT,
                    error_message TEXT,
                    feedback_rating TEXT,
                    diagnostics_json TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                INSERT INTO threads VALUES (
                    'legacy-thr', 'legacy-owner', '구 스레드', '{}', '[]', '[]',
                    1700000000.0, 1700000000.0, 9999999999.0
                );
                INSERT INTO thread_turns VALUES (
                    'legacy-turn-1', 'legacy-thr', 1, 'HMM 매출액', '10조원', 'sufficient',
                    NULL, 0, 0, 'trace-legacy', 'adaptive_crag', '[]', 'mock', 120.0,
                    NULL, NULL, NULL, NULL, 1700000000.0, 1700000000.0
                );
                """
            )
            conn.commit()
            conn.close()

            def _gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
                payload = json.loads(kwargs["input_text"])
                if payload["question"] == "매출 알려줘":
                    out = {
                        "decision": "clarify",
                        "confidence": "high",
                        "company": None,
                        "candidates": ["HMM", "기아"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": "매출 알려줘",
                        "user_message": "어느 기업의 매출을 조회할까요?",
                        "reason": "회사 누락",
                    }
                else:
                    out = {
                        "decision": "resolve",
                        "confidence": "high",
                        "company": "기아",
                        "candidates": ["기아"],
                        "matched_span": "기야",
                        "unsupported_company_name": None,
                        "normalized_query": "기아 2024년 글로벌 총 생산실적",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "오타 교정",
                    }
                return json.dumps(out, ensure_ascii=False), {
                    "input_tokens": 50,
                    "output_tokens": 20,
                    "reasoning_tokens": 0,
                }

            def _h5_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
                payload = json.loads(kwargs["history"][0]["content"])
                doc_id = payload["initial_candidates"][0]["doc_id"]
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": doc_id,
                                            "line_ranges": [{"start_line": 1, "end_line": 6}],
                                            "reason": "근거",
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
                    {"input_tokens": 80, "output_tokens": 20, "reasoning_tokens": 0},
                )

            settings = self._build_settings(tmp_path).model_copy(
                update={"rag_gatekeeper_enabled": True}
            )
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                tool_client=PrecisionToolClient(model="gpt-6-luna", transport=_h5_transport),
                gatekeeper_client=QueryGatekeeperClient(
                    model="gpt-6-luna", transport=_gk_transport
                ),
                llm_client=DeterministicMockTutorLLM(model_version="mock-ep-v1"),
                use_dense=False,
            )
            orch.initialize()

            # 구 DB 데이터가 무손실 유지되고 신규 컬럼이 추가되어야 한다.
            legacy_loaded = orch.storage.get_thread("legacy-thr", owner_token_hash="legacy-owner")
            self.assertIsNotNone(legacy_loaded)
            assert legacy_loaded is not None
            self.assertEqual(legacy_loaded["turns"][0]["answer"], "10조원")
            self.assertIsNone(legacy_loaded["turns"][0]["query_notice"])
            self.assertEqual(legacy_loaded["turns"][0]["clarification_options"], [])

            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)
            with TestClient(app) as client:
                # 2) SSE /api/v1/chat/stream으로 clarify -> clarification_options 반환 & GET /threads/{id} 복원
                with client.stream(
                    "POST",
                    "/api/v1/chat/stream",
                    json={"question": "매출 알려줘", "profile": "adaptive_crag"},
                ) as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    raw_sse = "".join(stream_resp.iter_text())
                parsed_events = _parse_sse_events(raw_sse)
                done_clarify = next(ev[1] for ev in parsed_events if ev[0] == "done")
                thread_id = done_clarify["thread_id"]
                self.assertEqual(done_clarify["status"], "clarify")
                self.assertEqual(
                    [o["value"] for o in done_clarify["clarification_options"]],
                    ["HMM", "기아"],
                )

                # 3) 같은 스레드에서 오타 교정 질의 -> query_notice 반환 & GET /threads/{id} 복원
                resp_corr = client.post(
                    "/api/v1/chat",
                    json={
                        "question": "기야 2024년 글로벌 총 생산실적",
                        "thread_id": thread_id,
                        "profile": "adaptive_crag",
                    },
                )
                self.assertEqual(resp_corr.status_code, 200)
                corr_body = resp_corr.json()
                self.assertEqual(corr_body["status"], "sufficient")
                self.assertEqual(corr_body["query_notice"]["kind"], "corrected")
                self.assertEqual(corr_body["query_notice"]["resolved_label"], "기아")

                # 4) GET /api/v1/threads/{thread_id} 새로고침 복원 확인
                thr_resp = client.get(f"/api/v1/threads/{thread_id}")
                self.assertEqual(thr_resp.status_code, 200)
                turns = thr_resp.json()["turns"]
                self.assertEqual(len(turns), 2)
                self.assertEqual(
                    [o["value"] for o in turns[0]["clarification_options"]],
                    ["HMM", "기아"],
                )
                self.assertIsNone(turns[0]["query_notice"])
                self.assertEqual(turns[1]["question"], "기야 2024년 글로벌 총 생산실적")
                self.assertEqual(turns[1]["query_notice"]["kind"], "corrected")
                self.assertEqual(turns[1]["clarification_options"], [])

                # 5) 취소된 턴은 기존 슬롯·이력·진단·가드레일 메타를 오염시키지 않아야 한다.
                before_slot = thr_resp.json()["slot_state"]
                owner_hash = orch.storage._conn.execute(
                    "SELECT owner_token_hash FROM threads WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()["owner_token_hash"]
                started_cancel = orch.storage.start_turn(
                    thread_id,
                    owner_token_hash=owner_hash,
                    question="중단될 질문",
                    profile="adaptive_crag",
                    is_running=True,
                )
                orch.storage.finalize_turn(
                    thread_id,
                    started_cancel["turn_id"],
                    owner_token_hash=owner_hash,
                    answer="부분",
                    status="sufficient",
                    cancelled=True,
                )
                after_cancel = client.get(f"/api/v1/threads/{thread_id}").json()
                self.assertEqual(after_cancel["slot_state"], before_slot)
                self.assertIsNone(after_cancel["turns"][2]["query_notice"])
                self.assertEqual(after_cancel["turns"][2]["clarification_options"], [])

    def test_multiturn_resume_pending_sqlite_roundtrip_and_fallback(self) -> None:
        """FastAPI 엔드포인트에서 clarify -> '어 맞아'/'아니 LG전자로' resume_pending SQLite 영속화·취소 비오염·장애 폴백을 검증한다."""
        from src.rag.crag.precision_graph import PrecisionToolClient
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient

        docs = [
            *_sample_docs(),
            {
                "document_id": "doc_lge_3",
                "text": "## 1. 가전 실적\nLG전자의 2024년 연결 영업이익은 3조 4,197억원이다.\n",
                "source_references": [
                    {"source_doc_id": 4001, "company": "LG전자", "doc_type": "사업보고서"}
                ],
            },
        ]

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fail_flag = {"raise": False}
            gk_payloads: list[dict[str, Any]] = []

            def _gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
                if fail_flag["raise"]:
                    raise RuntimeError("gatekeeper unavailable")
                payload = json.loads(kwargs["input_text"])
                gk_payloads.append(payload)
                q = payload["question"]
                pq = payload.get("pending_question")
                if q == "매출 알려줘":
                    out = {
                        "decision": "clarify",
                        "confidence": "medium",
                        "company": None,
                        "candidates": ["HMM"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": "매출 알려줘",
                        "user_message": "'HMM' 매출을 조회할까요?",
                        "reason": "확인 필요",
                    }
                elif q == "어 맞아":
                    out = {
                        "decision": "resume_pending",
                        "confidence": "high",
                        "company": "HMM",
                        "candidates": ["HMM"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": f"HMM {pq}",
                        "pending_question": pq,
                        "user_message": None,
                        "reason": "자연어 긍정 확인",
                    }
                elif q == "아니 LG전자로":
                    out = {
                        "decision": "resume_pending",
                        "confidence": "high",
                        "company": "LG전자",
                        "candidates": ["LG전자"],
                        "matched_span": "LG전자",
                        "unsupported_company_name": None,
                        "normalized_query": f"LG전자 {pq}",
                        "pending_question": pq,
                        "user_message": None,
                        "reason": "대상 정정",
                    }
                else:
                    out = {
                        "decision": "clarify",
                        "confidence": "low",
                        "company": None,
                        "candidates": ["HMM", "기아", "LG전자"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": q,
                        "user_message": "조회할 기업을 선택해 주세요.",
                        "reason": "모호함",
                    }
                return json.dumps(out, ensure_ascii=False), {
                    "input_tokens": 60,
                    "output_tokens": 25,
                    "reasoning_tokens": 0,
                }

            def _h5_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
                payload = json.loads(kwargs["history"][0]["content"])
                doc_id = payload["initial_candidates"][0]["doc_id"]
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": doc_id,
                                            "line_ranges": [{"start_line": 1, "end_line": 6}],
                                            "reason": "근거",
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
                    {"input_tokens": 70, "output_tokens": 20, "reasoning_tokens": 0},
                )

            settings = self._build_settings(tmp_path, rag_gatekeeper_enabled=True)
            orch = FinDartChatOrchestrator(
                settings,
                docs=docs,
                tool_client=PrecisionToolClient(model="gpt-6-luna", transport=_h5_transport),
                gatekeeper_client=QueryGatekeeperClient(
                    model="gpt-6-luna",
                    cache_dir=tmp_path / "gk_cache",
                    transport=_gk_transport,
                ),
                llm_client=DeterministicMockTutorLLM(model_version="mock-ep-v2"),
                use_dense=False,
            )
            orch.initialize()
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)

            with TestClient(app) as client:
                # 1) clarify -> SQLite slot_state에 last_clarify_message·pending_* 영속화
                r1 = client.post(
                    "/api/v1/chat",
                    json={"question": "매출 알려줘", "profile": "adaptive_crag"},
                )
                self.assertEqual(r1.status_code, 200)
                b1 = r1.json()
                tid1 = b1["thread_id"]
                self.assertEqual(b1["status"], "clarify")

                t1_detail = client.get(f"/api/v1/threads/{tid1}").json()
                self.assertEqual(
                    t1_detail["slot_state"].get("last_clarify_message"),
                    "'HMM' 매출을 조회할까요?",
                )
                self.assertEqual(t1_detail["slot_state"].get("pending_question"), "매출 알려줘")

                # 2) "어 맞아" -> resume_pending -> query_notice(info) + GET /threads/{id} 복원 및 슬롯 정리
                r2 = client.post(
                    "/api/v1/chat",
                    json={"question": "어 맞아", "thread_id": tid1, "profile": "adaptive_crag"},
                )
                self.assertEqual(r2.status_code, 200)
                b2 = r2.json()
                self.assertEqual(b2["status"], "sufficient")
                self.assertEqual(b2["query_notice"]["kind"], "info")
                self.assertEqual(b2["query_notice"]["resolved_label"], "HMM")
                self.assertEqual(
                    gk_payloads[-1]["last_clarify_message"], "'HMM' 매출을 조회할까요?"
                )

                t1_after = client.get(f"/api/v1/threads/{tid1}").json()
                self.assertNotIn("last_clarify_message", t1_after["slot_state"])
                self.assertNotIn("pending_question", t1_after["slot_state"])
                self.assertEqual(t1_after["turns"][1]["query_notice"]["kind"], "info")

                # 3) 새 스레드에서 clarify -> 취소 턴 비오염 -> "아니 LG전자로" 정정 재개
                r3 = client.post(
                    "/api/v1/chat",
                    json={"question": "매출 알려줘", "profile": "adaptive_crag"},
                )
                tid2 = r3.json()["thread_id"]
                slot_before_cancel = client.get(f"/api/v1/threads/{tid2}").json()["slot_state"]
                owner_hash = orch.storage._conn.execute(
                    "SELECT owner_token_hash FROM threads WHERE thread_id = ?",
                    (tid2,),
                ).fetchone()["owner_token_hash"]
                started = orch.storage.start_turn(
                    tid2,
                    owner_token_hash=owner_hash,
                    question="중단 요청",
                    profile="adaptive_crag",
                    is_running=True,
                )
                orch.storage.finalize_turn(
                    tid2,
                    started["turn_id"],
                    owner_token_hash=owner_hash,
                    answer="",
                    status="sufficient",
                    cancelled=True,
                )
                self.assertEqual(
                    client.get(f"/api/v1/threads/{tid2}").json()["slot_state"],
                    slot_before_cancel,
                )

                r4 = client.post(
                    "/api/v1/chat",
                    json={
                        "question": "아니 LG전자로",
                        "thread_id": tid2,
                        "profile": "adaptive_crag",
                    },
                )
                self.assertEqual(r4.status_code, 200)
                b4 = r4.json()
                self.assertEqual(b4["status"], "sufficient")
                self.assertEqual(b4["query_notice"]["kind"], "info")
                self.assertEqual(b4["query_notice"]["resolved_label"], "LG전자")

                # 4) Gatekeeper 장애 시 defer_unresolved=False 규칙 폴백 무손실
                r5 = client.post(
                    "/api/v1/chat",
                    json={"question": "매출 알려줘", "profile": "adaptive_crag"},
                )
                tid3 = r5.json()["thread_id"]
                fail_flag["raise"] = True
                r6 = client.post(
                    "/api/v1/chat",
                    json={
                        "question": "네",
                        "thread_id": tid3,
                        "profile": "adaptive_crag",
                    },
                )
                self.assertEqual(r6.status_code, 200)
                b6 = r6.json()
                self.assertEqual(b6["status"], "sufficient")
                self.assertEqual(b6["query_notice"]["kind"], "info")
                self.assertEqual(b6["query_notice"]["resolved_label"], "HMM")

    def test_multiturn_context_rewrite_chat_runs_and_threads_roundtrip(self) -> None:
        """/api/v1/chat 및 /api/v1/chat/runs + GET /api/v1/threads/{id} 3턴 연쇄 문맥 재작성·영속화·diagnostics 비노출을 검증한다."""
        from src.rag.crag.precision_graph import PrecisionToolClient
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient

        docs = [
            *_sample_docs(),
            {
                "document_id": "doc_lge_rewrite_3",
                "text": (
                    "## 1. 연결 손익 요약\n"
                    "LG전자의 2024년 연결 매출액은 87조 7,282억원이며, 2023년 연결 매출액은 84조 2,278억원이다.\n"
                ),
                "source_references": [
                    {"source_doc_id": 4001, "company": "LG전자", "doc_type": "사업보고서"}
                ],
            },
        ]

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gk_payloads: list[dict[str, Any]] = []
            h5_queries: list[str] = []

            def _gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
                payload = json.loads(kwargs["input_text"])
                gk_payloads.append(payload)
                q = payload["question"]
                if q == "전년도는?":
                    out = {
                        "decision": "inherit_active",
                        "confidence": "high",
                        "company": "HMM",
                        "candidates": ["HMM"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": "HMM 2023년 매출액은?",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "직전 HMM 2024년 매출액 주제와 기준 연도(2023년) 복원",
                    }
                elif q == "그럼 LG전자는?":
                    out = {
                        "decision": "inherit_active",
                        "confidence": "high",
                        "company": "LG전자",
                        "candidates": ["LG전자"],
                        "matched_span": "LG전자",
                        "unsupported_company_name": None,
                        "normalized_query": "LG전자 2023년 매출액은?",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "타사 전환 후속으로 직전 2023년 매출액 주제 결합",
                    }
                else:
                    raise AssertionError(f"예상치 못한 Gatekeeper 호출: {q}")
                return json.dumps(out, ensure_ascii=False), {
                    "input_tokens": 70,
                    "output_tokens": 30,
                    "reasoning_tokens": 0,
                }

            def _h5_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
                payload = json.loads(kwargs["history"][0]["content"])
                h5_queries.append(str(payload.get("question", "")))
                doc_id = payload["initial_candidates"][0]["doc_id"]
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": doc_id,
                                            "line_ranges": [{"start_line": 1, "end_line": 6}],
                                            "reason": "근거",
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
                    {"input_tokens": 70, "output_tokens": 20, "reasoning_tokens": 0},
                )

            settings = self._build_settings(tmp_path, rag_gatekeeper_enabled=True)
            orch = FinDartChatOrchestrator(
                settings,
                docs=docs,
                tool_client=PrecisionToolClient(model="gpt-6-luna", transport=_h5_transport),
                gatekeeper_client=QueryGatekeeperClient(
                    model="gpt-6-luna",
                    cache_dir=tmp_path / "gk_cache",
                    transport=_gk_transport,
                ),
                llm_client=DeterministicMockTutorLLM(model_version="mock-rewrite-v1"),
                use_dense=False,
            )
            orch.initialize()
            app = create_app(settings=settings, orchestrator=orch, auto_initialize=True)

            with TestClient(app) as client:
                # 1턴(/api/v1/chat): 명시 회사+연도+지표 -> Layer 1 Fast-Path(Gatekeeper 미호출)
                r1 = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 2024년 매출액은?", "profile": "adaptive_crag"},
                )
                self.assertEqual(r1.status_code, 200)
                b1 = r1.json()
                tid = b1["thread_id"]
                self.assertEqual(b1["status"], "sufficient")
                self.assertIsNone(b1["query_notice"])
                self.assertIsNone(b1["diagnostics"])
                self.assertEqual(len(gk_payloads), 0)
                self.assertEqual(h5_queries[-1], "HMM 2024년 매출액은?")

                # 2턴(/api/v1/chat): 동일 회사 상대 시점 후속 -> standalone_query·answer_preview 전달 및 inherited 안내
                r2 = client.post(
                    "/api/v1/chat",
                    json={
                        "question": "전년도는?",
                        "thread_id": tid,
                        "profile": "adaptive_crag",
                    },
                )
                self.assertEqual(r2.status_code, 200)
                b2 = r2.json()
                self.assertEqual(b2["status"], "sufficient")
                self.assertIsNone(b2["diagnostics"])
                self.assertIsNotNone(b2["query_notice"])
                self.assertEqual(b2["query_notice"]["kind"], "inherited")
                self.assertEqual(b2["query_notice"]["resolved_label"], "HMM")
                self.assertEqual(b2["query_notice"]["original_text"], "전년도는?")
                self.assertIn("HMM 2023년 매출액은?", b2["query_notice"]["text"])
                self.assertEqual(h5_queries[-1], "HMM 2023년 매출액은?")

                self.assertEqual(len(gk_payloads), 1)
                turn1_summary = gk_payloads[0]["recent_turn_summaries"][-1]
                self.assertEqual(turn1_summary["standalone_query"], "HMM 2024년 매출액은?")
                self.assertTrue(turn1_summary.get("answer_preview"))

                # 3턴(/api/v1/chat/runs + stream): 타사 짧은 전환 후속 -> 3턴 연쇄 문맥 반영 및 Runs SSE 검증
                r3_start = client.post(
                    "/api/v1/chat/runs",
                    json={
                        "question": "그럼 LG전자는?",
                        "thread_id": tid,
                        "profile": "adaptive_crag",
                    },
                )
                self.assertEqual(r3_start.status_code, 202)
                run_meta = r3_start.json()
                self.assertEqual(run_meta["thread_id"], tid)

                r3_stream = client.get(
                    f"/api/v1/chat/runs/{run_meta['run_id']}/stream",
                    headers={"X-Run-Token": run_meta["run_token"]},
                )
                self.assertEqual(r3_stream.status_code, 200)
                events = _parse_sse_events(r3_stream.text)
                event_names = [name for name, _ in events]
                self.assertIn("done", event_names)
                self.assertNotIn("diagnostics", event_names)
                done_payload = next(data for name, data in reversed(events) if name == "done")
                self.assertEqual(done_payload["status"], "sufficient")
                self.assertIsNotNone(done_payload["query_notice"])
                self.assertEqual(done_payload["query_notice"]["kind"], "inherited")
                self.assertEqual(done_payload["query_notice"]["resolved_label"], "LG전자")
                self.assertIn("LG전자 2023년 매출액은?", done_payload["query_notice"]["text"])
                self.assertEqual(h5_queries[-1], "LG전자 2023년 매출액은?")

                self.assertEqual(len(gk_payloads), 2)
                gk3_summaries = gk_payloads[1]["recent_turn_summaries"]
                self.assertEqual(
                    [item["standalone_query"] for item in gk3_summaries],
                    ["HMM 2024년 매출액은?", "HMM 2023년 매출액은?"],
                )
                self.assertTrue(all(item.get("answer_preview") for item in gk3_summaries))

                # 최종 GET /api/v1/threads/{thread_id}: query_notice·turn_summaries 영속화 및 diagnostics 비노출
                thread_resp = client.get(f"/api/v1/threads/{tid}")
                self.assertEqual(thread_resp.status_code, 200)
                detail = thread_resp.json()
                self.assertNotIn("diagnostics_by_trace", detail)
                self.assertNotIn("turn_diagnostics", detail)
                self.assertEqual(len(detail["turns"]), 3)
                for turn in detail["turns"]:
                    self.assertNotIn("diagnostics", turn)

                self.assertIsNone(detail["turns"][0]["query_notice"])
                self.assertEqual(detail["turns"][1]["query_notice"]["kind"], "inherited")
                self.assertEqual(detail["turns"][1]["query_notice"]["resolved_label"], "HMM")
                self.assertIn("HMM 2023년 매출액은?", detail["turns"][1]["query_notice"]["text"])
                self.assertEqual(detail["turns"][2]["query_notice"]["kind"], "inherited")
                self.assertEqual(detail["turns"][2]["query_notice"]["resolved_label"], "LG전자")
                self.assertIn("LG전자 2023년 매출액은?", detail["turns"][2]["query_notice"]["text"])

                slot_state = detail["slot_state"]
                self.assertEqual(slot_state["plan"]["company"], "LG전자")

                owner_hash = orch.storage._conn.execute(
                    "SELECT owner_token_hash FROM threads WHERE thread_id = ?",
                    (tid,),
                ).fetchone()["owner_token_hash"]
                persisted_state = orch.storage.get_thread(tid, owner_token_hash=owner_hash)
                self.assertIsNotNone(persisted_state)
                assert persisted_state is not None
                saved_summaries = persisted_state["turn_summaries"]
                self.assertEqual(
                    [item["standalone_query"] for item in saved_summaries],
                    [
                        "HMM 2024년 매출액은?",
                        "HMM 2023년 매출액은?",
                        "LG전자 2023년 매출액은?",
                    ],
                )
                self.assertTrue(all(item.get("answer_preview") for item in saved_summaries))


if __name__ == "__main__":
    unittest.main()
