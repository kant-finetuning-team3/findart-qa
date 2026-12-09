"""FastAPI HTTP/SSE 엔드포인트, 온디맨드 원문 API, 디버그 PIN 가드, 레이트리밋·예산 및 정적 SPA 서빙 회귀 테스트."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.service.app import app as module_app
from src.service.app import create_app
from src.service.config import ServiceSettings
from src.service.llm_client import DeterministicMockTutorLLM
from src.service.orchestrator import FinDartChatOrchestrator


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
    kia_text = (
        "## 1. 생산실적\n"
        "기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.\n"
    )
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
        return ServiceSettings(**base)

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
        """모듈 수준 app 인스턴스가 FastAPI 타입으로 노출되어야 한다."""
        self.assertIsInstance(module_app, FastAPI)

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
                    client.post("/api/v1/chat", json={"question": "HMM 매출액"}, headers=headers_a).status_code,
                    200,
                )
                self.assertEqual(
                    client.post("/api/v1/chat/stream", json={"question": "HMM 매출액"}, headers=headers_a).status_code,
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


if __name__ == "__main__":
    unittest.main()
