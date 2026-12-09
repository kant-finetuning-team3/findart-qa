"""서비스 코어(config, schemas, storage, masking, tracing) 단위 회귀 테스트."""

from __future__ import annotations

import json
import sqlite3
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import ValidationError

from src.service import (
    ChatDiagnostics,
    ChatRequest,
    ChatResponse,
    DocumentResponse,
    FeedbackRequest,
    HealthResponse,
    ServiceSettings,
    ServiceStorage,
    ServiceTracer,
    SourceCitation,
    ThreadResponse,
    deterministic_trace_id,
    extract_client_ip,
    mask_pii,
    mask_pii_payload,
)


class _FakeClock:
    """TTL·슬라이딩 윈도우·일일 예산 테스트용 결정적 시계."""

    def __init__(self, initial: float = 1_770_000_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ServiceConfigTest(unittest.TestCase):
    """2계층 YAML 프로파일과 SecretStr 기반 ServiceSettings 로더 검증."""

    def test_defaults_and_profile_loading(self) -> None:
        test_settings = ServiceSettings.load("test", env={})
        self.assertEqual(test_settings.default_profile, "bm25_top3")
        self.assertEqual(test_settings.tutor_llm_provider, "mock")
        self.assertEqual(test_settings.dense_backend, "none")
        self.assertEqual(test_settings.thread_ttl_hours, 24)
        self.assertFalse(test_settings.docs_enabled)
        self.assertFalse(test_settings.langfuse_configured)
        self.assertEqual(
            test_settings.sqlite_path,
            test_settings.runtime_dir / "service.sqlite3",
        )

        custom = ServiceSettings.load(
            "local",
            env={
                "HF_CALL_TOKEN": "hf-local-token",
                "OPENAI_API_KEY": "sk-openai",
                "LANGFUSE_PUBLIC_KEY": "pk-lf",
                "LANGFUSE_SECRET_KEY": "sk-lf",
                "DEBUG_PIN": "9988",
            },
        ).model_copy(
            update={
                "default_profile": "hybrid_no_luna",
                "tutor_llm_base_url": "http://127.0.0.1:8080/v1",
                "tutor_llm_model": "findart-qwen3-14b",
                "tutor_llm_model_version": "v14_a1_postthink_dual",
                "tutor_llm_extra_body": {
                    "chat_template_kwargs": {"enable_thinking": False}
                },
                "dense_backend": "openai",
                "langfuse_enabled": True,
                "langfuse_host": "https://lf.example.com",
                "langfuse_project_id": "proj-findart",
                "daily_chat_limit": 120,
                "rate_limit_per_min": 15,
                "thread_ttl_hours": 12,
                "data_dir": Path("/tmp/findart-data"),
                "runtime_dir": Path("/tmp/findart-runtime"),
                "static_dir": Path("/tmp/findart-static"),
            }
        )
        self.assertEqual(custom.default_profile, "hybrid_no_luna")
        self.assertEqual(custom.tutor_llm_provider, "openai_compat")
        self.assertEqual(custom.tutor_llm_base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(custom.tutor_llm_api_key, "hf-local-token")
        self.assertEqual(custom.tutor_llm_model_version, "v14_a1_postthink_dual")
        self.assertEqual(
            custom.parsed_tutor_extra_body(),
            {"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertEqual(custom.openai_api_key, "sk-openai")
        self.assertEqual(custom.dense_backend, "openai")
        self.assertTrue(custom.langfuse_configured)
        self.assertEqual(custom.langfuse_project_id, "proj-findart")
        self.assertEqual(custom.debug_pin, "9988")
        self.assertEqual(custom.daily_chat_limit, 120)
        self.assertEqual(custom.rate_limit_per_min, 15)
        self.assertEqual(custom.thread_ttl_hours, 12)
        self.assertEqual(custom.data_dir, Path("/tmp/findart-data"))
        self.assertEqual(custom.runtime_dir, Path("/tmp/findart-runtime"))
        self.assertEqual(custom.static_dir, Path("/tmp/findart-static"))
        self.assertTrue(custom.docs_enabled)


class ServiceSchemasTest(unittest.TestCase):
    """Pydantic v2 서비스 입출력 스키마 계약 검증."""

    def test_chat_response_and_status_enum_contract(self) -> None:
        source = SourceCitation(
            source_id="S1",
            rank=1,
            document_id="doc_hmm_1",
            company="HMM",
            doc_type="사업보고서",
            title="HMM 사업보고서",
            excerpt="컨테이너 매출액은 10,147,727백만원이다.",
            line_span=[10, 22],
            score=0.87,
        )
        for status in (
            "sufficient",
            "clarify",
            "evidence_insufficient",
            "model_call_failed",
            "blocked",
        ):
            resp = ChatResponse(
                answer="테스트 답변",
                sources=[source],
                model_version="v14_a1_postthink_dual",
                latency_ms=412.5,
                trace_id="a" * 32,
                status=status,
                thread_id="thread-1",
            )
            self.assertEqual(resp.status, status)
            self.assertEqual(resp.sources[0].document_id, "doc_hmm_1")
            self.assertEqual(resp.sources[0].line_span, [10, 22])

        with self.assertRaises(ValidationError):
            ChatResponse(
                answer="오류",
                sources=[],
                model_version="m1",
                latency_ms=1.0,
                trace_id="a" * 32,
                status="unknown_status",  # type: ignore[arg-type]
                thread_id="thread-1",
            )

    def test_request_and_auxiliary_contracts(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(question="   ")

        req = ChatRequest(question="  HMM 매출액 알려줘  ", profile="bm25_top3")
        self.assertEqual(req.question, "HMM 매출액 알려줘")
        self.assertEqual(req.profile, "bm25_top3")

        diag = ChatDiagnostics(
            profile="adaptive_crag",
            routing_action="search",
            tracked_slots={"company": "HMM"},
            standalone_query="HMM 2024년 매출액",
            margin_gap=0.14,
            adaptive_skip=True,
            crag_action="skip",
        )
        self.assertEqual(diag.profile, "adaptive_crag")

        doc = DocumentResponse(
            document_id="doc_hmm_1",
            company="HMM",
            doc_type="사업보고서",
            title="HMM 사업보고서",
            text="# 제목\n본문",
            line_count=2,
        )
        self.assertEqual(doc.line_count, 2)

        fb = FeedbackRequest(trace_id="b" * 32, rating="up", comment="정확합니다")
        self.assertEqual(fb.rating, "up")

        health = HealthResponse(
            status="ready",
            ready=True,
            default_profile="adaptive_crag",
            available_profiles=["adaptive_crag", "hybrid_no_luna", "bm25_top3"],
            document_count=905,
        )
        self.assertTrue(health.ready)

        thread = ThreadResponse(
            thread_id="t1",
            created_at="2026-12-09T00:00:00+00:00",
            updated_at="2026-12-09T00:00:00+00:00",
            expires_at="2026-12-10T00:00:00+00:00",
        )
        self.assertEqual(thread.thread_id, "t1")


class KoreanPiiMaskingTest(unittest.TestCase):
    """한국어 조사 결합을 포함한 개인정보 마스킹 정규식 검증."""

    def test_masks_korean_particle_attached_pii(self) -> None:
        sample = (
            "주민번호 900101-1234567로 조회하고, 미하이픈 9203152345678입니다. "
            "연락처는 010-1234-5678로 주시고 회사전화 02-345-6789에 남겨주세요. "
            "이메일은 investor.kim+1@findart.co.kr으로 회신, "
            "카드는 1234-5678-9012-3456으로 결제, "
            "계좌는 110-123-456789로 입금 부탁드립니다."
        )
        masked = mask_pii(sample)
        self.assertNotIn("900101-1234567", masked)
        self.assertNotIn("9203152345678", masked)
        self.assertNotIn("010-1234-5678", masked)
        self.assertNotIn("02-345-6789", masked)
        self.assertNotIn("investor.kim+1@findart.co.kr", masked)
        self.assertNotIn("1234-5678-9012-3456", masked)
        self.assertNotIn("110-123-456789", masked)

        self.assertIn("[RRN]로", masked)
        self.assertIn("[RRN]입니다", masked)
        self.assertIn("[PHONE]로", masked)
        self.assertIn("[PHONE]에", masked)
        self.assertIn("[EMAIL]으로", masked)
        self.assertIn("[CARD]으로", masked)
        self.assertIn("[ACCOUNT]로", masked)

    def test_preserves_financial_disclosure_numbers_and_dates(self) -> None:
        disclosure = (
            "기준일 2024-03-31 현재 HMM 컨테이너 매출액은 10,147,727백만원이며 "
            "전기 8,200,000백만원 대비 23.75% 증가, 321단 낸드 양산."
        )
        self.assertEqual(mask_pii(disclosure), disclosure)

    def test_masks_nested_payload(self) -> None:
        payload = {
            "question": "내 번호 010-9999-8888로 보내줘",
            "nested": ["900101-1234567로 확인", {"email": "a@b.com에서"}],
            "count": 42,
        }
        scrubbed = mask_pii_payload(payload)
        self.assertEqual(scrubbed["question"], "내 번호 [PHONE]로 보내줘")
        self.assertEqual(scrubbed["nested"][0], "[RRN]로 확인")
        self.assertEqual(scrubbed["nested"][1]["email"], "[EMAIL]에서")
        self.assertEqual(scrubbed["count"], 42)


class ServiceStorageTest(unittest.TestCase):
    """SQLite WAL 스레드 TTL·일일 예산·IP 레이트리밋·피드백·runs.jsonl 검증."""

    def test_wal_mode_and_thread_ttl_expiration(self) -> None:
        clock = _FakeClock()
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime" / "service.sqlite3"
            storage = ServiceStorage(db_path, thread_ttl_hours=24, clock=clock)
            try:
                # SQLite WAL 모드 활성화 확인
                with sqlite3.connect(db_path) as conn:
                    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")

                storage.save_thread(
                    "thread-1",
                    slot_state={"company": "HMM"},
                    turn_history=[{"turn": 1, "question": "HMM 매출액"}],
                )
                loaded = storage.get_thread("thread-1")
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded["slot_state"]["company"], "HMM")

                # 23시간 59분 경과 시 유지
                clock.advance(24 * 3600 - 60)
                self.assertIsNotNone(storage.get_thread("thread-1"))

                # 24시간 경과 후 만료 및 정리
                clock.advance(120)
                self.assertIsNone(storage.get_thread("thread-1"))
                self.assertFalse(storage.delete_thread("thread-1"))
            finally:
                storage.close()

    def test_daily_budget_cutoff_and_next_day_reset(self) -> None:
        clock = _FakeClock()
        with TemporaryDirectory() as tmp:
            storage = ServiceStorage(
                Path(tmp) / "service.sqlite3",
                daily_chat_limit=2,
                clock=clock,
            )
            try:
                d1 = storage.check_and_consume_daily_budget()
                d2 = storage.check_and_consume_daily_budget()
                d3 = storage.check_and_consume_daily_budget()
                self.assertTrue(d1.allowed)
                self.assertTrue(d2.allowed)
                self.assertFalse(d3.allowed)
                self.assertEqual(d3.used, 2)
                self.assertEqual(d3.remaining, 0)

                # 다음 날로 이동하면 일일 예산 초기화
                clock.advance(24 * 3600 + 5)
                d4 = storage.check_and_consume_daily_budget()
                self.assertTrue(d4.allowed)
                self.assertEqual(d4.used, 1)
            finally:
                storage.close()

    def test_ip_sliding_window_rate_limit_and_x_real_ip(self) -> None:
        self.assertEqual(
            extract_client_ip(
                {"X-Real-IP": "203.0.113.10", "X-Forwarded-For": "198.51.100.1"},
                "127.0.0.1",
            ),
            "203.0.113.10",
        )
        self.assertEqual(
            extract_client_ip({"x-forwarded-for": "198.51.100.2, 10.0.0.1"}, "127.0.0.1"),
            "198.51.100.2",
        )
        self.assertEqual(extract_client_ip({}, "127.0.0.1"), "127.0.0.1")

        clock = _FakeClock()
        with TemporaryDirectory() as tmp:
            storage = ServiceStorage(
                Path(tmp) / "service.sqlite3",
                rate_limit_per_min=2,
                clock=clock,
            )
            try:
                r1 = storage.check_and_record_rate_limit("203.0.113.10")
                clock.advance(10)
                r2 = storage.check_and_record_rate_limit("203.0.113.10")
                r3 = storage.check_and_record_rate_limit("203.0.113.10")
                other_ip = storage.check_and_record_rate_limit("203.0.113.20")

                self.assertTrue(r1.allowed)
                self.assertTrue(r2.allowed)
                self.assertFalse(r3.allowed)
                self.assertGreaterEqual(r3.retry_after_seconds, 1)
                self.assertTrue(other_ip.allowed)

                # 첫 요청 기준 60초 경과 시 슬라이딩 윈도우 해제
                clock.advance(51)
                r4 = storage.check_and_record_rate_limit("203.0.113.10")
                self.assertTrue(r4.allowed)
            finally:
                storage.close()

    def test_feedback_runs_jsonl_and_thread_safety(self) -> None:
        with TemporaryDirectory() as tmp:
            runs_path = Path(tmp) / "runs.jsonl"
            storage = ServiceStorage(
                Path(tmp) / "service.sqlite3",
                runs_jsonl_path=runs_path,
                daily_chat_limit=50,
            )
            try:
                fb_id = storage.save_feedback(
                    trace_id="c" * 32,
                    thread_id="t-1",
                    rating="up",
                    comment="900101-1234567로 확인 감사",
                    langfuse_exported=True,
                )
                self.assertGreater(fb_id, 0)
                rows = storage.list_feedback(trace_id="c" * 32)
                self.assertEqual(len(rows), 1)
                self.assertIn("[RRN]로", rows[0]["comment"])

                storage.append_run_log(
                    {
                        "trace_id": "c" * 32,
                        "question": "010-1234-5678로 연락줘",
                        "status": "sufficient",
                    }
                )
                lines = runs_path.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 1)
                logged = json.loads(lines[0])
                self.assertEqual(logged["question"], "[PHONE]로 연락줘")

                # 동시 접근 시 스레드 안전성 검증
                errors: list[Exception] = []

                def _worker(idx: int) -> None:
                    try:
                        storage.check_and_consume_daily_budget()
                        storage.save_thread(
                            f"t-conc-{idx}",
                            slot_state={"company": "삼성전자"},
                            turn_history=[],
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)

                threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
                self.assertEqual(errors, [])
                self.assertEqual(storage.get_daily_budget_usage(), 8)
            finally:
                storage.close()

    def test_thread_diagnostics_migration_merge_pii_masking_and_ttl(self) -> None:
        """구버전 threads 테이블 자동 마이그레이션, 병합 저장, 식별자 보존 PII 마스킹, 비인증 격리 및 TTL 만료를 검증한다."""
        clock = _FakeClock()
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.sqlite3"
            # turn_diagnostics_json 컬럼이 없는 구버전 threads 스키마를 먼저 생성한다.
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE threads (
                        thread_id TEXT PRIMARY KEY,
                        slot_state_json TEXT NOT NULL DEFAULT '{}',
                        turn_history_json TEXT NOT NULL DEFAULT '[]',
                        turn_summaries_json TEXT NOT NULL DEFAULT '[]',
                        turns_json TEXT NOT NULL DEFAULT '[]',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        expires_at REAL NOT NULL
                    );
                    """
                )

            storage = ServiceStorage(db_path, thread_ttl_hours=24, clock=clock)
            try:
                # 1) 자동 마이그레이션으로 컬럼이 추가되었는지 확인한다.
                with sqlite3.connect(db_path) as conn:
                    cols = {
                        str(r[1])
                        for r in conn.execute("PRAGMA table_info(threads)").fetchall()
                    }
                self.assertIn("turn_diagnostics_json", cols)

                trace_id_1 = "1234567890123456abcdef1234567890"
                doc_id_1 = "9876543210987654fedcba9876543210"
                trace_url_1 = f"https://us.cloud.langfuse.com/trace/{trace_id_1}"
                diag_1 = {
                    "profile": "adaptive_crag",
                    "routing_action": "search",
                    "standalone_query": "연락처 010-1234-5678로 HMM 매출액 알려줘",
                    "tracked_slots": {
                        "company": "HMM",
                        "last_query": "user@example.com에서 질문",
                    },
                    "candidates": [
                        {
                            "rank": 1,
                            "document_id": doc_id_1,
                            "company": "HMM",
                            "doc_type": "사업보고서",
                            "title": "HMM 사업보고서",
                            "rrf_score": 0.016,
                            "bm25_rank": 1,
                            "dense_rank": None,
                            "selected": True,
                        }
                    ],
                    "thinking_text": "주민번호 900101-1234567는 제외하고 매출액만 확인",
                    "trace_id": trace_id_1,
                    "langfuse_trace_url": trace_url_1,
                }
                storage.save_thread(
                    "thr-diag-1",
                    slot_state={"company": "HMM"},
                    turn_history=[{"turn": 1}],
                    turn_diagnostics={trace_id_1: diag_1},
                )

                # 2) 비인증 get_thread()에는 진단 데이터가 노출되지 않아야 한다.
                public_thread = storage.get_thread("thr-diag-1")
                self.assertIsNotNone(public_thread)
                assert public_thread is not None
                self.assertNotIn("turn_diagnostics", public_thread)
                self.assertNotIn("diagnostics_by_trace", public_thread)

                # 3) 전용 조회 메서드는 식별자를 보존하고 자유 텍스트 PII만 마스킹해 반환한다.
                loaded_1 = storage.get_thread_diagnostics("thr-diag-1")
                self.assertIsNotNone(loaded_1)
                assert loaded_1 is not None
                saved_1 = loaded_1["diagnostics_by_trace"][trace_id_1]
                self.assertEqual(saved_1["trace_id"], trace_id_1)
                self.assertEqual(saved_1["langfuse_trace_url"], trace_url_1)
                self.assertEqual(saved_1["candidates"][0]["document_id"], doc_id_1)
                self.assertIn("[PHONE]로", saved_1["standalone_query"])
                self.assertNotIn("010-1234-5678", saved_1["standalone_query"])
                self.assertIn("[EMAIL]에서", saved_1["tracked_slots"]["last_query"])
                self.assertIn("[RRN]는", saved_1["thinking_text"])

                # 4) 후속 턴 병합 및 turn_diagnostics=None 저장 시 기존 진단이 보존되어야 한다.
                trace_id_2 = "b" * 32
                storage.save_thread(
                    "thr-diag-1",
                    slot_state={"company": "HMM"},
                    turn_history=[{"turn": 1}, {"turn": 2}],
                    turn_diagnostics={
                        trace_id_2: {"profile": "bm25_top3", "trace_id": trace_id_2}
                    },
                )
                storage.save_thread(
                    "thr-diag-1",
                    slot_state={"company": "HMM"},
                    turn_history=[{"turn": 1}, {"turn": 2}],
                )
                loaded_2 = storage.get_thread_diagnostics("thr-diag-1")
                self.assertIsNotNone(loaded_2)
                assert loaded_2 is not None
                self.assertEqual(
                    set(loaded_2["diagnostics_by_trace"].keys()),
                    {trace_id_1, trace_id_2},
                )

                # 5) 24시간 TTL 만료 시 None 반환 및 레코드가 삭제되어야 한다.
                clock.advance(24 * 3600 + 10)
                self.assertIsNone(storage.get_thread_diagnostics("thr-diag-1"))
                self.assertIsNone(storage.get_thread("thr-diag-1"))
            finally:
                storage.close()


class ServiceTracerTest(unittest.TestCase):
    """Fail-open 중첩 Langfuse 트레이서·딥링크·점수 기록·PII 스크러빙 검증."""

    def test_deterministic_trace_id_matches_langfuse_sdk(self) -> None:
        tid1 = deterministic_trace_id("findart:thread-1:1")
        tid2 = deterministic_trace_id("findart:thread-1:1")
        sdk_tid = Langfuse.create_trace_id(seed="findart:thread-1:1")
        self.assertEqual(len(tid1), 32)
        self.assertEqual(tid1, tid2)
        self.assertEqual(tid1, sdk_tid)

    def test_fail_open_when_unconfigured_or_broken_client(self) -> None:
        # 미설정 상태에서도 예외 없이 동작해야 한다.
        unconfigured = ServiceTracer(
            ServiceSettings.load("test", env={}).model_copy(
                update={"langfuse_host": None}
            )
        )
        self.assertFalse(unconfigured.enabled)
        self.assertIsNone(unconfigured.langfuse_trace_url("a" * 32))
        with unconfigured.start_turn_trace(
            thread_id="t1",
            question="900101-1234567로 조회",
            profile="adaptive_crag",
            trace_seed="findart:t1:1",
        ) as trace:
            with trace.span("route_and_rewrite", input={"q": "test"}) as sp:
                sp.update(output={"action": "search"})
            trace.record_stage("retrieve", input={"q": "test"}, output={"hits": 3})
            trace.finish(output={"answer": "응답"}, status="sufficient")
        self.assertFalse(unconfigured.record_feedback(trace_id=trace.trace_id, rating="up"))

        # Langfuse 클라이언트가 모든 호출에서 예외를 던져도 전파되면 안 된다.
        broken_client = MagicMock()
        broken_client.start_observation.side_effect = RuntimeError("langfuse down")
        broken_client.create_score.side_effect = RuntimeError("score failed")
        broken_client.get_trace_url.side_effect = RuntimeError("url failed")
        broken_client.flush.side_effect = RuntimeError("flush failed")

        settings = ServiceSettings.load("test", env={}).model_copy(
            update={
                "langfuse_enabled": True,
                "langfuse_public_key": "pk-test",
                "langfuse_secret_key": "sk-test",
                "langfuse_host": "https://lf.example.com",
            }
        )
        broken_tracer = ServiceTracer(settings, client=broken_client)
        self.assertEqual(
            broken_tracer.langfuse_trace_url("a" * 32),
            f"https://lf.example.com/trace/{'a' * 32}",
        )
        with broken_tracer.start_turn_trace(
            thread_id="t-err",
            question="질문",
            profile="adaptive_crag",
        ) as trace:
            trace.record_stage("answer_14b", input="in", output="out", model="qwen3-14b")
            trace.finish(output="done", status="sufficient")
        self.assertFalse(
            broken_tracer.record_feedback(
                trace_id=trace.trace_id, rating="down", comment="오류"
            )
        )

    def test_nested_spans_in_memory_langfuse_and_deeplink_and_feedback(self) -> None:
        exporter = InMemorySpanExporter()
        lf_client = Langfuse(
            public_key="pk-test",
            secret_key="sk-test",
            host="https://lf.example.com",
            span_exporter=exporter,
        )
        lf_client.create_score = MagicMock()
        settings = ServiceSettings.load("test", env={}).model_copy(
            update={
                "langfuse_enabled": True,
                "langfuse_public_key": "pk-test",
                "langfuse_secret_key": "sk-test",
                "langfuse_host": "https://lf.example.com",
                "langfuse_project_id": "proj-123",
            }
        )
        tracer = ServiceTracer(settings, client=lf_client)
        try:
            with tracer.start_turn_trace(
                thread_id="session-42",
                question="900101-1234567로 HMM 매출 알려줘",
                profile="adaptive_crag",
                trace_seed="findart:session-42:1",
            ) as trace:
                self.assertEqual(
                    trace.langfuse_trace_url,
                    f"https://lf.example.com/project/proj-123/traces/{trace.trace_id}",
                )
                trace.record_stage(
                    "route_and_rewrite",
                    input={"question": "900101-1234567로 HMM 매출 알려줘"},
                    output={"action": "search", "standalone_query": "HMM 매출액"},
                )
                trace.record_stage(
                    "luna_stage_a",
                    input={"query": "HMM 매출액"},
                    output={"company_hint": "HMM"},
                    model="gpt-5.4-nano",
                )
                trace.record_stage(
                    "retrieve",
                    input={"query": "HMM 매출액"},
                    output={"top_docs": ["doc_hmm_1"]},
                )
                trace.record_stage(
                    "crag_prune_and_assemble",
                    input={"candidates": 3},
                    output={"crag_action": "skip"},
                )
                trace.record_stage(
                    "luna_stage_b",
                    input={"preview_docs": 3},
                    output={"selected": ["doc_hmm_1"]},
                    model="gpt-5.4-nano",
                )
                with trace.span(
                    "answer_14b",
                    as_type="generation",
                    input={"context": "연락처 010-1234-5678로 문의"},
                    model="v14_a1_postthink_dual",
                ) as gen:
                    gen.update(
                        output="HMM 매출액은 10,147,727백만원입니다.",
                        usage_details={"input": 120, "output": 24},
                    )
                trace.finish(
                    output={"answer": "HMM 매출액은 10,147,727백만원입니다."},
                    status="sufficient",
                )

            exported = tracer.record_feedback(
                trace_id=trace.trace_id,
                thread_id="session-42",
                rating="up",
                comment="이메일 user@example.com으로 보냄",
            )
            self.assertTrue(exported)
            lf_client.create_score.assert_called_once()
            score_kwargs = lf_client.create_score.call_args.kwargs
            self.assertEqual(score_kwargs["trace_id"], trace.trace_id)
            self.assertEqual(score_kwargs["value"], 1.0)
            self.assertIn("[EMAIL]으로", score_kwargs["comment"])
            self.assertNotIn("user@example.com", score_kwargs["comment"])

            spans = exporter.get_finished_spans()
            names = [s.name for s in spans]
            for expected in (
                "findart-chat",
                "route_and_rewrite",
                "luna_stage_a",
                "retrieve",
                "crag_prune_and_assemble",
                "luna_stage_b",
                "answer_14b",
            ):
                self.assertIn(expected, names)

            # 모든 span이 동일 trace_id와 session.id를 공유하고 자식은 루트 하위여야 한다.
            root_span = next(s for s in spans if s.name == "findart-chat")
            root_span_id = root_span.context.span_id
            for sp in spans:
                self.assertEqual(format(sp.context.trace_id, "032x"), trace.trace_id)
                self.assertEqual(sp.attributes.get("session.id"), "session-42")
                if sp.name != "findart-chat":
                    self.assertIsNotNone(sp.parent)
                    assert sp.parent is not None
                    self.assertEqual(sp.parent.span_id, root_span_id)

            # PII가 OTel span 속성에 원문으로 남지 않고 마스킹되었는지 확인한다.
            decoded_values: list[str] = []
            for sp in spans:
                for val in (sp.attributes or {}).values():
                    if isinstance(val, str):
                        try:
                            parsed = json.loads(val)
                            decoded_values.append(
                                json.dumps(parsed, ensure_ascii=False)
                            )
                        except json.JSONDecodeError:
                            decoded_values.append(val)
                    else:
                        decoded_values.append(str(val))
            combined = "\n".join(decoded_values)
            self.assertNotIn("900101-1234567", combined)
            self.assertNotIn("010-1234-5678", combined)
            self.assertIn("[RRN]로", combined)
            self.assertIn("[PHONE]로", combined)
        finally:
            tracer.shutdown()


class ServiceV2ContractsAndScopedRateLimitTest(unittest.TestCase):
    """추론 모드 스키마 확장 및 스코프별 IP 레이트리밋 격리를 검증한다."""

    def test_thinking_mode_diagnostics_and_health_schema_fields(self) -> None:
        req = ChatRequest(
            question="HMM 매출액은?",
            thinking_mode="adaptive_postthink",
        )
        self.assertEqual(req.thinking_mode, "adaptive_postthink")

        with self.assertRaises(ValidationError):
            ChatRequest(question="HMM 매출액은?", thinking_mode="invalid_mode")  # type: ignore[arg-type]

        diag = ChatDiagnostics(
            profile="adaptive_crag",
            thinking_mode_requested="postthink_b512g",
            effective_thinking_mode="b512g_fallback",
            thinking_fallback_reason="base_model_unavailable",
            max_tokens_clamped=True,
            effective_max_tokens=512,
            cold_start_retries=2,
        )
        self.assertEqual(diag.thinking_mode_requested, "postthink_b512g")
        self.assertEqual(diag.effective_thinking_mode, "b512g_fallback")
        self.assertEqual(diag.thinking_fallback_reason, "base_model_unavailable")
        self.assertTrue(diag.max_tokens_clamped)
        self.assertEqual(diag.effective_max_tokens, 512)
        self.assertEqual(diag.cold_start_retries, 2)

        health = HealthResponse(
            status="ready",
            ready=True,
            default_profile="adaptive_crag",
            default_thinking_mode="postthink_b512g",
            tutor_endpoint_host="https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud",
        )
        self.assertEqual(health.default_thinking_mode, "postthink_b512g")
        self.assertEqual(
            health.tutor_endpoint_host,
            "https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud",
        )

    def test_scoped_rate_limits_isolate_chat_debug_pin_and_feedback(self) -> None:
        clock = _FakeClock()
        with TemporaryDirectory() as tmp:
            storage = ServiceStorage(
                Path(tmp) / "scoped.sqlite3",
                rate_limit_per_min=2,
                debug_pin_rate_limit_per_min=2,
                feedback_rate_limit_per_min=3,
                clock=clock,
            )
            try:
                ip = "203.0.113.77"
                # debug_pin 한도(2회)를 소진해도 chat·feedback 스코프는 영향받지 않아야 한다.
                self.assertTrue(
                    storage.check_and_record_rate_limit(ip, scope="debug_pin").allowed
                )
                self.assertTrue(
                    storage.check_and_record_rate_limit(ip, scope="debug_pin").allowed
                )
                blocked_pin = storage.check_and_record_rate_limit(ip, scope="debug_pin")
                self.assertFalse(blocked_pin.allowed)
                self.assertGreaterEqual(blocked_pin.retry_after_seconds, 1)

                # chat 스코프는 여전히 2회 허용되어야 한다.
                self.assertTrue(
                    storage.check_and_record_rate_limit(ip, scope="chat").allowed
                )
                self.assertTrue(
                    storage.check_and_record_rate_limit(ip, scope="chat").allowed
                )
                self.assertFalse(
                    storage.check_and_record_rate_limit(ip, scope="chat").allowed
                )

                # feedback 스코프는 독립적으로 3회 허용 후 4회차에 차단되어야 한다.
                for _ in range(3):
                    self.assertTrue(
                        storage.check_and_record_rate_limit(ip, scope="feedback").allowed
                    )
                self.assertFalse(
                    storage.check_and_record_rate_limit(ip, scope="feedback").allowed
                )

                # 61초 경과 후 모든 스코프가 복구되어야 한다.
                clock.advance(61.0)
                self.assertTrue(
                    storage.check_and_record_rate_limit(ip, scope="debug_pin").allowed
                )
                self.assertTrue(
                    storage.check_and_record_rate_limit(ip, scope="feedback").allowed
                )
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
