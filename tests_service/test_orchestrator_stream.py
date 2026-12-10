"""TutorLLMClient, ThinkStreamSplitter, 3프로필 오케스트레이터 및 실시간 SSE 스트리밍 회귀 테스트."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any, Self
from unittest.mock import patch

import numpy as np

from src.rag import BM25RetrieverAssembler
from src.rag.crag.precision_graph import PrecisionToolClient
from src.service.chat.citation import build_sources_from_contexts
from src.service.chat.events import SSEEvent
from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.chat.schemas import ChatRequest, ChatResponse, SourceCitation
from src.service.config import ServiceSettings
from src.service.feedback import FeedbackService
from src.service.infra.llm import (
    DeterministicMockTutorLLM,
    ModelCallError,
    OpenAICompatTutorLLM,
    ThinkStreamSplitter,
)
from src.service.threads import ThreadService


def _sample_docs() -> list[dict[str, Any]]:
    """멀티턴·모호성·3프로필 검증용 합성 공시 문서 코퍼스를 반환한다."""
    hmm_text = (
        "## 1. 영업실적 요약\n"
        "(단위 : 백만원, %)\n"
        "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 | 비고 |\n"
        "| --- | --- | ---: | ---: | --- |\n"
        "| 컨테이너<br>운송 | 연결 | 10,147,727 | 8,200,000 | 주력(*1) |\n"
        "| | 기타 | 215,063 | 193,300 | (*2) |\n"
        "| 합계 | | 11,700,224 | 8,400,969 | |\n"
        "(*1) 정기선 운송 포함\n"
        "(*2) 터미널운영 및 임대사업 포함"
    )
    skt_text = "## 1. 무선통신 매출\nSK텔레콤의 당기 연결 영업수익은 17조 9,406억원이다."
    skh_text = "## 1. 메모리 사업\nSK하이닉스의 당기 HBM 매출 비중은 40%를 상회하였다."
    kia_text = "## 1. 생산실적\n기아의 2024년 글로벌 총 생산실적은 2,792,385대이다."
    return [
        {
            "document_id": "doc_hmm_1",
            "text": hmm_text,
            "source_references": [
                {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_skt_2",
            "text": skt_text,
            "source_references": [
                {"source_doc_id": 3001, "company": "SK텔레콤", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_skh_3",
            "text": skh_text,
            "source_references": [
                {"source_doc_id": 4001, "company": "SK하이닉스", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_kia_4",
            "text": kia_text,
            "source_references": [
                {"source_doc_id": 5001, "company": "기아", "doc_type": "사업보고서"}
            ],
        },
    ]


class _MockDenseEncoder:
    """네트워크 없이 결정론적으로 동작하는 테스트용 밀집 임베딩 인코더."""

    model_name = "mock-dense"
    dimensions = 8
    dtype = "float32"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        if "HMM" in text or "컨테이너" in text or "기타" in text or "매출액" in text:
            vec[0] = 1.0
        if "SK텔레콤" in text or "무선통신" in text:
            vec[1] = 1.0
        if "SK하이닉스" in text or "HBM" in text:
            vec[2] = 1.0
        if "기아" in text or "생산실적" in text:
            vec[3] = 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[7] = 1.0
        return vec / np.linalg.norm(vec)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 목록을 정규화된 2차원 float32 행렬로 변환한다."""
        return np.vstack([self._embed(t) for t in texts]).astype(np.float32, copy=False)

    def encode_query(self, query: str) -> np.ndarray:
        """단일 질의를 정규화된 1차원 float32 벡터로 변환한다."""
        return self._embed(query)


def _test_rag_cfg() -> dict[str, Any]:
    """테스트용 경량 Adaptive-CRAG 설정 사전을 생성한다."""
    return {
        "dense": {
            "backend": "kure",
            "model": "mock-dense",
            "revision": "rev-test",
            "dimensions": 8,
            "max_tokens": 512,
            "batch_size": 4,
        },
        "chunking": {"section_max_chars": 800, "table_max_chars": 1500},
        "retrieval": {
            "bm25_k1": 1.2,
            "bm25_b": 0.9,
            "branch_depth": 10,
            "rrf_constant": 60,
            "bm25_weight": 0.5,
            "dense_weight": 0.5,
            "top_k": 3,
            "use_company_filter": True,
        },
        "assembly": {
            "top1_max_chars": 5200,
            "top3_max_chars": 10800,
            "top3_shares": [0.48, 0.30, 0.22],
            "max_doc_chars": 5200,
            "preview_chars": 1200,
            "context_documents": 3,
        },
        "resolution": {
            "min_similarity": 0.65,
            "min_margin": 0.15,
            "adjacent_key_cost": 0.45,
        },
        "luna": {
            "model": "gpt-5.4-nano",
            "default_effort": "low",
            "max_output_tokens": 800,
            "adaptive_skip_margin": 0.18,
        },
        "crag": {"max_hops": 1, "default_mode": "service"},
    }


def _assert_strict_sse_order(
    testcase: unittest.TestCase,
    events: list[SSEEvent],
    *,
    expect_error: bool = False,
) -> None:
    """SSE 이벤트가 status(retrieving) -> sources -> status(warming_up|thinking)/thinking_delta -> delta -> diagnostics -> done|error 순서를 지키는지 검증한다."""
    order_map = {
        "sources": 1,
        "thinking_delta": 2,
        "delta": 3,
        "diagnostics": 4,
        "done": 5,
        "error": 5,
    }

    def _event_rank(ev: SSEEvent) -> int:
        if ev.event == "status":
            stage = ev.data.get("stage")
            if stage in {"warming_up", "thinking", "generating"}:
                return 2
            return 0
        return order_map[ev.event]

    names = [ev.event for ev in events]
    testcase.assertGreaterEqual(len(names), 3)
    testcase.assertEqual(names[0], "status")
    testcase.assertIn("sources", names)
    ranks = [_event_rank(ev) for ev in events]
    testcase.assertEqual(ranks, sorted(ranks), f"SSE 순서 위반: {names}")
    if expect_error:
        testcase.assertEqual(names[-1], "error")
        testcase.assertNotIn("done", names)
    else:
        testcase.assertEqual(names[-1], "done")
        testcase.assertNotIn("error", names)


class ThinkStreamSplitterTest(unittest.TestCase):
    """ThinkStreamSplitter의 경계 분할 및 태그 누출 방지 동작을 검증한다."""

    def test_single_chunk_and_one_char_splits(self) -> None:
        raw = "<think>단계 1: 표 확인\n단계 2: 단위 확인</think>\n\nHMM 기타 매출액은 215,063백만원입니다."
        # 1) 단일 청크 처리
        s1 = ThinkStreamSplitter()
        t1, a1 = s1.feed(raw)
        ft1, fa1 = s1.flush()
        self.assertEqual(t1 + ft1, "단계 1: 표 확인\n단계 2: 단위 확인")
        self.assertEqual(a1 + fa1, "HMM 기타 매출액은 215,063백만원입니다.")

        # 2) 1글자 단위 스트리밍 분할 처리
        s2 = ThinkStreamSplitter()
        think_buf: list[str] = []
        ans_buf: list[str] = []
        for ch in raw:
            td, ad = s2.feed(ch)
            think_buf.append(td)
            ans_buf.append(ad)
        td, ad = s2.flush()
        think_buf.append(td)
        ans_buf.append(ad)
        thinking = "".join(think_buf)
        answer = "".join(ans_buf)
        self.assertEqual(thinking, "단계 1: 표 확인\n단계 2: 단위 확인")
        self.assertEqual(answer, "HMM 기타 매출액은 215,063백만원입니다.")
        self.assertNotIn("<think>", answer)
        self.assertNotIn("</think>", answer)
        self.assertNotIn("<think>", thinking)
        self.assertNotIn("</think>", thinking)

    def test_arbitrary_boundaries_and_false_tag_prefixes(self) -> None:
        chunks = [
            "비율 < 10%이며 <th",
            " 헤더는 일반 텍스트이고 <th",
            "ink>내부 <th",
            " 추론</th",
            "ink>\n\n최종 결과는 > 5%입니다.",
        ]
        splitter = ThinkStreamSplitter()
        t_parts: list[str] = []
        a_parts: list[str] = []
        for chunk in chunks:
            td, ad = splitter.feed(chunk)
            t_parts.append(td)
            a_parts.append(ad)
        td, ad = splitter.flush()
        t_parts.append(td)
        a_parts.append(ad)
        self.assertEqual("".join(t_parts), "내부 <th 추론")
        self.assertEqual(
            "".join(a_parts),
            "비율 < 10%이며 <th 헤더는 일반 텍스트이고 \n\n최종 결과는 > 5%입니다.",
        )

    def test_unclosed_think_block_never_leaks_into_answer(self) -> None:
        splitter = ThinkStreamSplitter()
        t_parts: list[str] = []
        a_parts: list[str] = []
        for ch in "<think>중단된 추론</thi":
            td, ad = splitter.feed(ch)
            t_parts.append(td)
            a_parts.append(ad)
        td, ad = splitter.flush()
        t_parts.append(td)
        a_parts.append(ad)
        self.assertEqual("".join(t_parts), "중단된 추론</thi")
        self.assertEqual("".join(a_parts), "")


class OrchestratorProfilesAndMultiturnTest(unittest.TestCase):
    """3개 RAG 프로필, 멀티턴 SQLite 슬롯 유지, clarify/evidence_insufficient 단락 분기를 검증한다."""

    def _build_orchestrator(
        self,
        runtime_dir: Path,
        *,
        tool_client: PrecisionToolClient | None = None,
        llm_client: Any | None = None,
        rag_h5_effort: str = "low",
        max_context_chars: int = 7200,
    ) -> FinDartChatOrchestrator:
        settings = ServiceSettings.load("test", env={}).model_copy(
            update={
                "runtime_dir": runtime_dir,
                "tutor_llm_provider": "mock",
                "tutor_llm_model_version": "mock-grounded-v1",
                "tutor_llm_max_context_chars": max_context_chars,
                "rag_h5_effort": rag_h5_effort,
                "langfuse_enabled": False,
            }
        )
        orch = FinDartChatOrchestrator(
            settings,
            docs=_sample_docs(),
            tool_client=tool_client,
            llm_client=llm_client or DeterministicMockTutorLLM(emit_thinking=True),
            dense_encoder=_MockDenseEncoder(),
            rag_cfg=_test_rag_cfg(),
            use_dense=True,
        )
        orch.initialize()
        return orch

    def test_all_three_profiles_and_h5_lossless_fallback(self) -> None:
        with TemporaryDirectory() as tmp:
            runtime_dir = Path(tmp) / "runtime"
            tool_calls: list[dict[str, Any]] = []

            def _fake_h5_transport(
                *,
                history: list[dict[str, Any]],
                reasoning_effort: str,
                force_commit: bool,
                tools: list[dict[str, Any]],
            ) -> tuple[list[dict[str, Any]], dict[str, int]]:
                tool_calls.append(
                    {
                        "effort": reasoning_effort,
                        "force_commit": force_commit,
                        "tool_count": len(tools),
                    }
                )
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_commit_1",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": "doc_hmm_1",
                                            "line_ranges": [{"start_line": 1, "end_line": 9}],
                                            "reason": "HMM 매출 표 및 각주 포함",
                                        }
                                    ],
                                    "confidence": "high",
                                    "sufficiency": "sufficient",
                                    "generation_mode": "b512g",
                                    "clarify_message": None,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    {"input_tokens": 180, "output_tokens": 45, "reasoning_tokens": 12},
                )

            tool_client = PrecisionToolClient(model="gpt-6-luna", transport=_fake_h5_transport)
            orch = self._build_orchestrator(
                runtime_dir,
                tool_client=tool_client,
                rag_h5_effort="low",
            )
            try:
                # 1) adaptive_crag 프로필: H5 PrecisionSpanWorkflow(effort='low') + diagnostics + thinking_delta 검증
                async def _collect(req: ChatRequest) -> list[SSEEvent]:
                    return [ev async for ev in orch.stream_chat(req)]

                ev_crag = asyncio.run(
                    _collect(
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                            include_thinking=True,
                        )
                    )
                )
                _assert_strict_sse_order(self, ev_crag)
                done_crag = ChatResponse.model_validate(ev_crag[-1].data)
                self.assertEqual(done_crag.status, "sufficient")
                self.assertEqual(done_crag.profile, "adaptive_crag")
                self.assertEqual(done_crag.sources[0].document_id, "doc_hmm_1")
                self.assertGreater(len(done_crag.sources[0].line_span), 0)
                self.assertNotIn("<think>", done_crag.answer)
                self.assertTrue(any(ev.event == "thinking_delta" for ev in ev_crag))
                self.assertTrue(any(ev.event == "diagnostics" for ev in ev_crag))
                self.assertEqual(len(tool_calls), 1)
                self.assertEqual(tool_calls[0]["effort"], "low")
                self.assertIsNotNone(orch.sem_db)
                self.assertTrue((runtime_dir / "test_catalog_v2.sqlite3").is_file())

                # 2) hybrid_no_luna 프로필: H5 도구(Luna) 호출 0회 검증
                before_calls = len(tool_calls)
                ev_hybrid = asyncio.run(
                    _collect(
                        ChatRequest(
                            question="기아 2024년 글로벌 생산실적은?",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                        )
                    )
                )
                _assert_strict_sse_order(self, ev_hybrid)
                self.assertEqual(len(tool_calls), before_calls)
                done_hybrid = ChatResponse.model_validate(ev_hybrid[-1].data)
                self.assertEqual(done_hybrid.status, "sufficient")
                self.assertEqual(done_hybrid.profile, "hybrid_no_luna")
                self.assertEqual(done_hybrid.sources[0].document_id, "doc_kia_4")

                # 3) bm25_top3 프로필: src/rag/ assemble_top3_multidoc 호출 검증
                with patch.object(
                    BM25RetrieverAssembler,
                    "assemble_top3_multidoc",
                    wraps=orch.bm25_assembler.assemble_top3_multidoc,
                ) as spy_bm25:
                    ev_bm25 = asyncio.run(
                        _collect(
                            ChatRequest(
                                question="SK하이닉스 HBM 매출 비중은?",
                                profile="bm25_top3",
                                include_diagnostics=True,
                            )
                        )
                    )
                    spy_bm25.assert_called_once()
                _assert_strict_sse_order(self, ev_bm25)
                done_bm25 = ChatResponse.model_validate(ev_bm25[-1].data)
                self.assertEqual(done_bm25.status, "sufficient")
                self.assertEqual(done_bm25.profile, "bm25_top3")
                self.assertEqual(done_bm25.sources[0].document_id, "doc_skh_3")

                # 4) adaptive_crag에서 H5 도구 예외 시 무손실 폴백 및 fallback_used=True 검증
                def _failing_transport(
                    **kwargs: Any,
                ) -> tuple[list[dict[str, Any]], dict[str, int]]:
                    raise RuntimeError("h5 tool temporary outage")

                broken_client = PrecisionToolClient(
                    model="gpt-6-luna", transport=_failing_transport
                )
                orch_fb = self._build_orchestrator(
                    Path(tmp) / "runtime_fb",
                    tool_client=broken_client,
                )
                try:
                    ev_fb = asyncio.run(
                        _collect_from(
                            orch_fb,
                            ChatRequest(
                                question="컨테이너 운송과 기타 매출액을 비교해줘",
                                profile="adaptive_crag",
                                include_diagnostics=True,
                            ),
                        )
                    )
                    _assert_strict_sse_order(self, ev_fb)
                    done_fb = ChatResponse.model_validate(ev_fb[-1].data)
                    self.assertEqual(done_fb.status, "sufficient")
                    self.assertIsNotNone(done_fb.diagnostics)
                    assert done_fb.diagnostics is not None
                    self.assertTrue(done_fb.diagnostics.fallback_used)
                    self.assertIn("RuntimeError", done_fb.diagnostics.fallback_reason or "")
                finally:
                    asyncio.run(orch_fb.shutdown())
            finally:
                asyncio.run(orch.shutdown())

    def test_h5_abstain_short_circuits_to_evidence_insufficient_without_14b_call(self) -> None:
        """H5가 sufficiency='insufficient'(raw_status='abstain')를 반환하면 14B 호출 없이 evidence_insufficient로 단락해야 한다."""
        with TemporaryDirectory() as tmp:
            runtime_dir = Path(tmp) / "runtime"
            spy_llm = _CountingMockLLM()

            def _abstain_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_abstain",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [],
                                    "confidence": "low",
                                    "sufficiency": "insufficient",
                                    "generation_mode": "p0lock",
                                    "clarify_message": "제공된 공시 문서에 2030년 우주선 매출 근거가 없습니다.",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    {"input_tokens": 120, "output_tokens": 30, "reasoning_tokens": 0},
                )

            orch = self._build_orchestrator(
                runtime_dir,
                tool_client=PrecisionToolClient(model="gpt-6-luna", transport=_abstain_transport),
                llm_client=spy_llm,
            )
            try:
                events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 2030년 우주선 매출액은?",
                            thread_id="thread-h5-abstain",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        ),
                    )
                )
                _assert_strict_sse_order(self, events)
                done = ChatResponse.model_validate(events[-1].data)
                self.assertEqual(done.status, "evidence_insufficient")
                self.assertEqual(done.sources, [])
                self.assertIn("우주선 매출 근거가 없습니다", done.answer)
                self.assertEqual(spy_llm.call_count, 0)
                self.assertIsNotNone(done.diagnostics)
                assert done.diagnostics is not None
                self.assertEqual(done.diagnostics.crag_action, "abstain")
                self.assertGreater(len(done.diagnostics.candidates), 0)
            finally:
                asyncio.run(orch.shutdown())

    def test_two_turn_sqlite_slot_persistence_and_short_circuits(self) -> None:
        with TemporaryDirectory() as tmp:
            runtime_dir = Path(tmp) / "runtime"
            spy_llm = _CountingMockLLM()

            # 1턴 실행 후 오케스트레이터를 새로 생성해도 SQLite에서 슬롯이 복원되는지 검증한다.
            orch1 = self._build_orchestrator(runtime_dir, llm_client=spy_llm)
            try:
                resp1 = asyncio.run(
                    orch1.chat(
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            thread_id="thread-sql-1",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp1.status, "sufficient")
                self.assertEqual(resp1.sources[0].document_id, "doc_hmm_1")
                self.assertEqual(spy_llm.call_count, 1)

                stored = orch1.storage.get_thread("thread-sql-1")
                self.assertIsNotNone(stored)
                assert stored is not None
                self.assertEqual(stored["slot_state"]["plan"]["company"], "HMM")
                self.assertEqual(len(stored["turn_history"]), 1)
            finally:
                asyncio.run(orch1.shutdown())

            # 새 오케스트레이터 인스턴스가 동일 SQLite에서 2턴 후속 질의의 HMM 슬롯을 이어받는다.
            orch2 = self._build_orchestrator(runtime_dir, llm_client=spy_llm)
            try:
                resp2 = asyncio.run(
                    orch2.chat(
                        ChatRequest(
                            question="그럼 전기 매출액은?",
                            thread_id="thread-sql-1",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp2.status, "sufficient")
                self.assertEqual(resp2.sources[0].document_id, "doc_hmm_1")
                self.assertIsNotNone(resp2.diagnostics)
                assert resp2.diagnostics is not None
                self.assertEqual(resp2.diagnostics.tracked_slots.get("company"), "HMM")
                self.assertEqual(spy_llm.call_count, 2)

                # 모호한 접두어('SK')는 14B 호출 없이 clarify 단락 분기해야 한다.
                calls_before = spy_llm.call_count
                ev_clarify = asyncio.run(
                    _collect_from(
                        orch2,
                        ChatRequest(
                            question="SK 매출액 알려줘",
                            thread_id="thread-clarify",
                            profile="adaptive_crag",
                        ),
                    )
                )
                _assert_strict_sse_order(self, ev_clarify)
                done_clarify = ChatResponse.model_validate(ev_clarify[-1].data)
                self.assertEqual(done_clarify.status, "clarify")
                self.assertIsNone(done_clarify.diagnostics)
                self.assertEqual(done_clarify.sources, [])
                self.assertEqual(spy_llm.call_count, calls_before)
                thread_svc2 = ThreadService(orch2.storage.threads)
                clarify_diags = thread_svc2.get_thread_diagnostics("thread-clarify")
                self.assertIsNotNone(clarify_diags)
                assert clarify_diags is not None
                self.assertIn(done_clarify.trace_id, clarify_diags.diagnostics_by_trace)

                # 색인에 0건인 공시유형 한정 요청은 14B 호출 없이 evidence_insufficient 단락 분기해야 한다.
                ev_insuff = asyncio.run(
                    _collect_from(
                        orch2,
                        ChatRequest(
                            question="HMM 투자설명서에서만 매출액 알려줘",
                            thread_id="thread-insuff",
                            profile="adaptive_crag",
                        ),
                    )
                )
                _assert_strict_sse_order(self, ev_insuff)
                done_insuff = ChatResponse.model_validate(ev_insuff[-1].data)
                self.assertEqual(done_insuff.status, "evidence_insufficient")
                self.assertIsNone(done_insuff.diagnostics)
                self.assertEqual(done_insuff.sources, [])
                self.assertEqual(spy_llm.call_count, calls_before)
                insuff_diags = thread_svc2.get_thread_diagnostics("thread-insuff")
                self.assertIsNotNone(insuff_diags)
                assert insuff_diags is not None
                self.assertIn(done_insuff.trace_id, insuff_diags.diagnostics_by_trace)

                # bm25_top3에서도 어휘 일치 점수가 0이면 14B 호출 없이 evidence_insufficient를 반환해야 한다.
                ev_bm25_insuff = asyncio.run(
                    _collect_from(
                        orch2,
                        ChatRequest(
                            question="zzzzqqqqxxxx 존재하지않는키워드",
                            thread_id="thread-bm25-insuff",
                            profile="bm25_top3",
                        ),
                    )
                )
                _assert_strict_sse_order(self, ev_bm25_insuff)
                done_bm25_insuff = ChatResponse.model_validate(ev_bm25_insuff[-1].data)
                self.assertEqual(done_bm25_insuff.status, "evidence_insufficient")
                self.assertIsNone(done_bm25_insuff.diagnostics)
                self.assertEqual(spy_llm.call_count, calls_before)
                bm25_insuff_diags = thread_svc2.get_thread_diagnostics("thread-bm25-insuff")
                self.assertIsNotNone(bm25_insuff_diags)
                assert bm25_insuff_diags is not None
                self.assertIn(done_bm25_insuff.trace_id, bm25_insuff_diags.diagnostics_by_trace)

                # 저장된 진단 맵에 손상된 항목이 섞여 있어도 유효한 항목은 fail-open으로 반환해야 한다.
                orch2.storage.save_thread(
                    "thread-bm25-insuff",
                    slot_state={},
                    turn_history=[],
                    turn_diagnostics={"corrupt-trace": {"profile": "invalid_profile"}},
                )
                recovered_diags = thread_svc2.get_thread_diagnostics("thread-bm25-insuff")
                self.assertIsNotNone(recovered_diags)
                assert recovered_diags is not None
                self.assertIn(done_bm25_insuff.trace_id, recovered_diags.diagnostics_by_trace)
                self.assertNotIn("corrupt-trace", recovered_diags.diagnostics_by_trace)
            finally:
                asyncio.run(orch2.shutdown())


class _CountingMockLLM(DeterministicMockTutorLLM):
    """호출 횟수를 집계해 clarify/evidence_insufficient 단락 분기를 검증하는 모의 LLM."""

    def __init__(self) -> None:
        super().__init__(model_version="mock-counting-v1", emit_thinking=False)
        self.call_count = 0

    async def stream_chat(self, messages: list[dict[str, str]], **kwargs: Any):
        """호출 횟수를 증가시킨 뒤 부모 모의 스트림을 위임한다."""
        self.call_count += 1
        async for chunk in super().stream_chat(messages, **kwargs):
            yield chunk


async def _collect_from(
    orch: FinDartChatOrchestrator,
    req: ChatRequest,
) -> list[SSEEvent]:
    """오케스트레이터 스트림 이벤트를 리스트로 수집하는 테스트 헬퍼."""
    return [ev async for ev in orch.stream_chat(req)]


class _MockOpenAIServer:
    """로컬 OpenAI 호환 /v1/chat/completions 테스트 서버(stream=True, stream=False 폴백, HTTP 500)."""

    def __init__(self, mode: str, *, delay_sec: float = 0.0) -> None:
        self.mode = mode
        self.delay_sec = delay_sec
        self.requests: list[dict[str, Any]] = []
        self.active_count = 0
        self.max_concurrent_observed = 0
        self._state_lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                with parent._state_lock:
                    parent.active_count += 1
                    parent.max_concurrent_observed = max(
                        parent.max_concurrent_observed, parent.active_count
                    )
                try:
                    if parent.delay_sec > 0.0:
                        time.sleep(parent.delay_sec)
                    self._handle_post()
                finally:
                    with parent._state_lock:
                        parent.active_count -= 1

            def _handle_post(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw_body) if raw_body else {}
                parent.requests.append(body)

                if parent.mode == "error_500":
                    payload = json.dumps(
                        {"error": {"message": "upstream gpu oom", "type": "server_error"}}
                    ).encode()
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if parent.mode == "fallback_non_stream" and body.get("stream"):
                    payload = json.dumps(
                        {
                            "error": {
                                "message": "streaming not supported by backend",
                                "type": "invalid_request_error",
                            }
                        }
                    ).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if not body.get("stream"):
                    resp_obj = {
                        "id": "chatcmpl-nonstream-1",
                        "object": "chat.completion",
                        "created": 1770000000,
                        "model": body.get("model", "qwen3-14b"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "<think>비스트리밍 추론</think>\n\n비스트리밍 폴백 답변: 215,063백만원",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 55,
                            "completion_tokens": 18,
                            "total_tokens": 73,
                        },
                    }
                    payload = json.dumps(resp_obj, ensure_ascii=False).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                # stream=True SSE 응답 (태그 경계를 임의로 분할 전송)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                pieces = [
                    "<th",
                    "ink>표 단위는 백만원</th",
                    "ink>\n\nHMM 기타 매출액은 ",
                    "215,063백만원입니다.",
                ]
                for idx, piece in enumerate(pieces):
                    chunk = {
                        "id": "chatcmpl-stream-1",
                        "object": "chat.completion.chunk",
                        "created": 1770000000,
                        "model": body.get("model", "qwen3-14b"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": piece}
                                if idx == 0
                                else {"content": piece},
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()

                usage_chunk = {
                    "id": "chatcmpl-stream-1",
                    "object": "chat.completion.chunk",
                    "created": 1770000000,
                    "model": body.get("model", "qwen3-14b"),
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 80,
                        "completion_tokens": 22,
                        "total_tokens": 102,
                    },
                }
                self.wfile.write(
                    f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n".encode()
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class LiveMockOpenAICompatServerTest(unittest.TestCase):
    """로컬 OpenAI 호환 모의 HTTP 서버 대상 stream=True, stream=False 폴백, HTTP 500 검증."""

    def _make_orchestrator(
        self,
        runtime_dir: Path,
        base_url: str,
    ) -> FinDartChatOrchestrator:
        settings = ServiceSettings.load("test", env={}).model_copy(
            update={
                "runtime_dir": runtime_dir,
                "tutor_llm_provider": "openai_compat",
                "tutor_llm_base_url": base_url,
                "tutor_llm_api_key": "sk-local-test",
                "tutor_llm_model": "findart-qwen3-14b",
                "tutor_llm_model_version": "v14_a1_postthink_dual",
                "tutor_llm_extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                "langfuse_enabled": False,
            }
        )
        orch = FinDartChatOrchestrator(
            settings,
            docs=_sample_docs(),
            dense_encoder=_MockDenseEncoder(),
            rag_cfg=_test_rag_cfg(),
            use_dense=True,
        )
        orch.initialize()
        return orch

    def test_live_stream_true_separates_think_and_reports_usage(self) -> None:
        with _MockOpenAIServer("stream") as srv, TemporaryDirectory() as tmp:
            orch = self._make_orchestrator(Path(tmp) / "runtime", srv.base_url)
            try:
                events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                            include_thinking=True,
                        ),
                    )
                )
                _assert_strict_sse_order(self, events)
                thinking_chunks = [
                    ev.data["delta"] for ev in events if ev.event == "thinking_delta"
                ]
                delta_chunks = [ev.data["delta"] for ev in events if ev.event == "delta"]
                done = ChatResponse.model_validate(events[-1].data)

                self.assertEqual("".join(thinking_chunks), "표 단위는 백만원")
                self.assertEqual("".join(delta_chunks), "HMM 기타 매출액은 215,063백만원입니다.")
                self.assertEqual(done.status, "sufficient")
                self.assertEqual(done.answer, "HMM 기타 매출액은 215,063백만원입니다.")
                self.assertEqual(done.model_version, "v14_a1_postthink_dual")
                self.assertIsNotNone(done.diagnostics)
                assert done.diagnostics is not None
                self.assertEqual(done.diagnostics.usage.get("input"), 80)
                self.assertEqual(done.diagnostics.usage.get("output"), 22)

                # stream_options.include_usage와 extra_body가 실제 HTTP 본문에 전달되었는지 확인한다.
                self.assertEqual(len(srv.requests), 1)
                sent = srv.requests[0]
                self.assertTrue(sent.get("stream"))
                self.assertEqual(sent.get("stream_options"), {"include_usage": True})
                self.assertEqual(sent.get("chat_template_kwargs"), {"enable_thinking": False})

                # 일반 모드(include_thinking=False, include_diagnostics=False)에서는 thinking_delta 미노출 및 태그 무누출 확인
                normal_events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            thread_id="thr-normal-persist",
                            profile="hybrid_no_luna",
                            include_diagnostics=False,
                            include_thinking=False,
                        ),
                    )
                )
                _assert_strict_sse_order(self, normal_events)
                self.assertFalse(any(ev.event == "thinking_delta" for ev in normal_events))
                self.assertFalse(any(ev.event == "diagnostics" for ev in normal_events))
                normal_done = ChatResponse.model_validate(normal_events[-1].data)
                self.assertEqual(normal_done.answer, "HMM 기타 매출액은 215,063백만원입니다.")
                self.assertIsNone(normal_done.thinking)
                self.assertIsNone(normal_done.diagnostics)
                self.assertNotIn("<think>", normal_done.answer)

                # 일반 모드 응답에는 비노출이지만 SQLite에는 전체 진단과 <think> 원문이 저장되어야 한다.
                persisted = ThreadService(orch.storage.threads).get_thread_diagnostics(
                    "thr-normal-persist"
                )
                self.assertIsNotNone(persisted)
                assert persisted is not None
                self.assertIn(normal_done.trace_id, persisted.diagnostics_by_trace)
                saved_diag = persisted.diagnostics_by_trace[normal_done.trace_id]
                self.assertEqual(saved_diag.profile, "hybrid_no_luna")
                self.assertEqual(saved_diag.routing_action, "search")
                self.assertIsNotNone(saved_diag.latency_breakdown.retrieval_ms)
                self.assertIsNotNone(saved_diag.latency_breakdown.ttft_ms)
                self.assertGreater(len(saved_diag.candidates), 0)
                self.assertEqual(saved_diag.thinking_text, "표 단위는 백만원")
                self.assertEqual(
                    saved_diag.effective_thinking_mode,
                    done.diagnostics.effective_thinking_mode,
                )
            finally:
                asyncio.run(orch.shutdown())

    def test_live_semaphore_limits_concurrency(self) -> None:
        with _MockOpenAIServer("stream", delay_sec=0.08) as srv:
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="sk-local-test",
                model="findart-qwen3-14b",
                max_concurrency=1,
            )

            async def _run_two() -> None:
                async def _one() -> str:
                    parts: list[str] = []
                    async for ch in client.stream_chat(
                        [{"role": "user", "content": "동시성 확인"}]
                    ):
                        if ch.kind == "delta":
                            parts.append(ch.text)
                    return "".join(parts)

                try:
                    r1, r2 = await asyncio.gather(_one(), _one())
                    self.assertIn("215,063", r1)
                    self.assertIn("215,063", r2)
                finally:
                    await client.close()

            asyncio.run(_run_two())
            self.assertEqual(srv.max_concurrent_observed, 1)

    def test_live_stream_false_fallback_when_streaming_rejected(self) -> None:
        with _MockOpenAIServer("fallback_non_stream") as srv, TemporaryDirectory() as tmp:
            orch = self._make_orchestrator(Path(tmp) / "runtime", srv.base_url)
            try:
                events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                            include_thinking=True,
                        ),
                    )
                )
                _assert_strict_sse_order(self, events)
                done = ChatResponse.model_validate(events[-1].data)
                self.assertEqual(done.status, "sufficient")
                self.assertEqual(done.answer, "비스트리밍 폴백 답변: 215,063백만원")
                self.assertEqual(done.thinking, "비스트리밍 추론")
                self.assertNotIn("<think>", done.answer)

                # 1차 stream=True(400) 후 2차 stream=False(200) 폴백 호출을 확인한다.
                self.assertEqual(len(srv.requests), 2)
                self.assertTrue(srv.requests[0].get("stream"))
                self.assertFalse(srv.requests[1].get("stream"))
            finally:
                asyncio.run(orch.shutdown())

    def test_live_http_500_maps_to_model_call_failed(self) -> None:
        with _MockOpenAIServer("error_500") as srv, TemporaryDirectory() as tmp:
            # 1) OpenAICompatTutorLLM 직접 호출 시 ModelCallError로 정규화되는지 확인한다.
            client = OpenAICompatTutorLLM(
                base_url=srv.base_url,
                api_key="sk-local-test",
                model="findart-qwen3-14b",
                model_version="v14_a1_postthink_dual",
            )

            async def _drain() -> None:
                try:
                    async for _ in client.stream_chat([{"role": "user", "content": "테스트"}]):
                        pass
                finally:
                    await client.close()

            with self.assertRaises(ModelCallError) as ctx:
                asyncio.run(_drain())
            self.assertEqual(ctx.exception.status_code, 500)

            # 2) 오케스트레이터 SSE 스트림과 단건 chat()이 status=model_call_failed를 반환하는지 확인한다.
            orch = self._make_orchestrator(Path(tmp) / "runtime", srv.base_url)
            try:
                events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                        ),
                    )
                )
                _assert_strict_sse_order(self, events, expect_error=True)
                err = events[-1].data
                self.assertEqual(err["status"], "model_call_failed")
                self.assertGreater(len(err["sources"]), 0)
                self.assertTrue(bool(err["trace_id"]))

                resp = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            thread_id="thr-normal-error-persist",
                            profile="hybrid_no_luna",
                            include_diagnostics=False,
                            include_thinking=False,
                        )
                    )
                )
                self.assertEqual(resp.status, "model_call_failed")
                self.assertIsNone(resp.diagnostics)
                self.assertEqual(resp.sources[0].document_id, "doc_hmm_1")

                # 일반 모드 오류 턴도 응답에는 diagnostics가 없지만 SQLite에는 저장되어야 한다.
                err_persisted = ThreadService(orch.storage.threads).get_thread_diagnostics(
                    "thr-normal-error-persist"
                )
                self.assertIsNotNone(err_persisted)
                assert err_persisted is not None
                self.assertIn(resp.trace_id, err_persisted.diagnostics_by_trace)
                self.assertEqual(
                    err_persisted.diagnostics_by_trace[resp.trace_id].routing_action,
                    "search",
                )
            finally:
                asyncio.run(orch.shutdown())


class OrchestratorContextBudgetAndTelemetryTest(unittest.TestCase):
    """8192 선제 문맥 상한, thinking_mode 전달, SSE 상태 이벤트 및 Langfuse 메타데이터를 검증한다."""

    def test_proactive_context_cap_enforced_across_all_three_profiles(self) -> None:
        long_body = "\n".join(
            f"| 항목{i} | 연결 | {100000 + i:,} | {90000 + i:,} | 비고{i} |" for i in range(250)
        )
        long_docs = [
            {
                "document_id": "doc_hmm_long_1",
                "text": (
                    "## 1. 영업실적 요약\n"
                    "(단위 : 백만원)\n"
                    "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 | 비고 |\n"
                    "| --- | --- | ---: | ---: | --- |\n"
                    f"{long_body}\n"
                ),
                "source_references": [
                    {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
                ],
            },
            {
                "document_id": "doc_hmm_long_2",
                "text": (f"## 2. 지역별 매출\n{long_body}\n"),
                "source_references": [
                    {"source_doc_id": 2002, "company": "HMM", "doc_type": "분기보고서"}
                ],
            },
        ]
        captured_messages: dict[str, list[dict[str, str]]] = {}

        class _CapturingLLM(DeterministicMockTutorLLM):
            async def stream_chat(
                self,
                messages: list[dict[str, str]],
                **kwargs: Any,
            ):
                captured_messages["last"] = messages
                async for ch in super().stream_chat(messages, **kwargs):
                    yield ch

        with TemporaryDirectory() as tmp:
            settings = ServiceSettings.load("test", env={}).model_copy(
                update={
                    "runtime_dir": Path(tmp) / "runtime",
                    "dense_backend": "none",
                    "langfuse_enabled": False,
                    "tutor_llm_max_context_chars": 1200,
                }
            )
            orch = FinDartChatOrchestrator(
                settings,
                docs=long_docs,
                llm_client=_CapturingLLM(model_version="mock-cap-v1"),
                use_dense=False,
            )
            orch.initialize()
            try:
                for profile in ("adaptive_crag", "hybrid_no_luna", "bm25_top3"):
                    captured_messages.clear()
                    resp = asyncio.run(
                        orch.chat(
                            ChatRequest(
                                question="HMM 당기 매출액은?",
                                profile=profile,  # type: ignore[arg-type]
                            )
                        )
                    )
                    self.assertEqual(resp.status, "sufficient", profile)
                    user_msg = captured_messages["last"][-1]["content"]
                    # 원문 전체(>12,000자)가 아니라 선제 상한(1200자 + 헤더·가이드 여유) 내로 축약되어야 한다.
                    self.assertLess(
                        len(user_msg),
                        2200,
                        f"{profile} 문맥 길이 초과: {len(user_msg)}",
                    )
            finally:
                asyncio.run(orch.shutdown())

    def test_thinking_mode_forwarding_status_events_and_langfuse_metadata(self) -> None:
        from langfuse import Langfuse
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        from src.service.infra.llm import LLMStreamChunk
        from src.service.infra.tracing import ServiceTracer

        recorded_calls: list[dict[str, Any]] = []

        class _TelemetryMockLLM:
            model_version = "mock-telemetry-v1"
            provider_name = "mock"

            async def stream_chat(
                self,
                messages: list[dict[str, str]],
                *,
                max_tokens: int | None = None,
                temperature: float | None = None,
                extra_body: dict[str, Any] | None = None,
                thinking_mode: Any = None,
                generation_mode_hint: str | None = None,
            ):
                recorded_calls.append(
                    {
                        "thinking_mode": thinking_mode,
                        "generation_mode_hint": generation_mode_hint,
                    }
                )
                yield LLMStreamChunk(
                    kind="status",
                    status="warming_up",
                    text="추론 서버를 깨우고 있습니다…",
                )
                yield LLMStreamChunk(
                    kind="status",
                    status="thinking",
                    text="공시 근거를 검산하고 있습니다…",
                )
                yield LLMStreamChunk(kind="thinking_delta", text="표 수치 검산 완료")
                yield LLMStreamChunk(kind="delta", text="HMM 기타 매출액은 215,063백만원입니다.")
                yield LLMStreamChunk(
                    kind="usage",
                    usage={"input": 320, "output": 85, "total": 405},
                )
                yield LLMStreamChunk(
                    kind="meta",
                    metadata={
                        "thinking_mode_requested": thinking_mode or "postthink_b512g",
                        "effective_thinking_mode": "b512g_fallback",
                        "thinking_fallback_reason": "base_model_unavailable",
                        "max_tokens_clamped": True,
                        "effective_max_tokens": 640,
                        "cold_start_retries": 1,
                        "think_tokens": 45,
                        "answer_tokens": 40,
                    },
                )

            async def close(self) -> None:
                return

        exporter = InMemorySpanExporter()
        with TemporaryDirectory() as tmp:
            settings = ServiceSettings.load("test", env={}).model_copy(
                update={
                    "runtime_dir": Path(tmp) / "runtime",
                    "dense_backend": "none",
                    "langfuse_enabled": True,
                    "langfuse_public_key": "pk-test-telemetry-us009",
                    "langfuse_secret_key": "sk-test-telemetry-us009",
                    "langfuse_host": "https://lf.example.com",
                }
            )
            lf_client = Langfuse(
                public_key="pk-test-telemetry-us009",
                secret_key="sk-test-telemetry-us009",
                host="https://lf.example.com",
                tracing_enabled=True,
                span_exporter=exporter,
            )
            tracer = ServiceTracer(settings, client=lf_client)
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                tracer=tracer,
                llm_client=_TelemetryMockLLM(),
                use_dense=False,
            )
            orch.initialize()
            try:
                events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            profile="adaptive_crag",
                            thinking_mode="adaptive_postthink",
                            include_diagnostics=True,
                            include_thinking=True,
                        ),
                    )
                )
                status_stages = [ev.data.get("stage") for ev in events if ev.event == "status"]
                self.assertIn("retrieving", status_stages)
                self.assertIn("warming_up", status_stages)
                self.assertIn("thinking", status_stages)

                self.assertEqual(len(recorded_calls), 1)
                self.assertEqual(recorded_calls[0]["thinking_mode"], "adaptive_postthink")
                self.assertIn(recorded_calls[0]["generation_mode_hint"], {"b512g", "p0lock"})

                done = ChatResponse.model_validate(events[-1].data)
                self.assertIsNotNone(done.diagnostics)
                assert done.diagnostics is not None
                self.assertEqual(done.diagnostics.thinking_mode_requested, "adaptive_postthink")
                self.assertEqual(done.diagnostics.effective_thinking_mode, "b512g_fallback")
                self.assertEqual(
                    done.diagnostics.thinking_fallback_reason, "base_model_unavailable"
                )
                self.assertTrue(done.diagnostics.max_tokens_clamped)
                self.assertEqual(done.diagnostics.effective_max_tokens, 640)
                self.assertEqual(done.diagnostics.cold_start_retries, 1)

                # Langfuse answer_14b span 메타데이터에 추론·클램핑·토큰 필드가 기록되어야 한다.
                lf_client.flush()
                spans = exporter.get_finished_spans()
                ans_span = next(s for s in spans if s.name == "answer_14b")
                attrs_blob = json.dumps(dict(ans_span.attributes or {}), ensure_ascii=False)
                for key in (
                    "effective_thinking_mode",
                    "thinking_fallback_reason",
                    "max_tokens_clamped",
                    "effective_max_tokens",
                    "cold_start_retries",
                    "think_tokens",
                    "answer_tokens",
                ):
                    self.assertIn(key, attrs_blob)
                self.assertIn("b512g_fallback", attrs_blob)
                self.assertIn("base_model_unavailable", attrs_blob)
            finally:
                asyncio.run(orch.shutdown())


class NonContiguousExcerptSplittingTest(unittest.TestCase):
    """동일 공시 문서 내 비연속 발췌 구간 분리, SSE 직렬화 및 소유자 격리를 공개 API 경로로 검증한다."""

    def test_h5_span_assembler_disjoint_ranges_split_citations_and_respect_max_context_chars(
        self,
    ) -> None:
        """H5 span_assembler의 비연속 line_ranges·단일 후속 문서 발췌가 공개 스트림에서 다중 SourceCitation 분리, SSE 직렬화 및 max_context_chars 가드와 연동되어야 한다."""
        # balanced 단문 전문 보존(<=3000자)을 넘도록 220행 장문 합성 문서를 구성한다.
        lines: list[str] = []
        for idx in range(1, 221):
            if idx == 4:
                lines.append("## 1. 영업실적 요약")
            elif 5 <= idx <= 12:
                lines.append(f"상단 재무표 항목 {idx}행: 매출액 {idx * 100}백만원 세부 실적 기록")
            elif idx == 179:
                lines.append("## 2. 주석 및 각주")
            elif 180 <= idx <= 195:
                lines.append(f"하단 각주 설명 {idx}행: 연결 기준 주석 내용 상세 설명")
            else:
                lines.append(f"일반 공시 본문 {idx}행: " + ("세부 사업 현황 설명 " * 4))
        long_doc = {
            "document_id": "doc_long_hmm_h5",
            "text": "\n".join(lines),
            "source_references": [
                {"source_doc_id": 9002, "company": "HMM", "doc_type": "사업보고서"}
            ],
        }
        other_doc = _sample_docs()[1]

        def _disjoint_span_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
            return (
                [
                    {
                        "type": "function_call",
                        "call_id": "call_multi_span",
                        "name": "commit_evidence",
                        "arguments": json.dumps(
                            {
                                "evidences": [
                                    {
                                        "doc_id": "doc_long_hmm_h5",
                                        "line_ranges": [
                                            {"start_line": 5, "end_line": 12},
                                            {"start_line": 180, "end_line": 190},
                                        ],
                                        "reason": "상단 실적과 하단 각주 구간 결합",
                                    },
                                    {
                                        "doc_id": other_doc["document_id"],
                                        "line_ranges": [
                                            {"start_line": 1, "end_line": 2},
                                        ],
                                        "reason": "단일 연속 구간 후속 문서 비교",
                                    },
                                ],
                                "confidence": "high",
                                "sufficiency": "sufficient",
                                "generation_mode": "b512g",
                                "clarify_message": None,
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                {"input_tokens": 200, "output_tokens": 45, "reasoning_tokens": 0},
            )

        captured_messages: list[list[dict[str, str]]] = []

        class _CapturingLLM(DeterministicMockTutorLLM):
            async def stream_chat(self, messages: list[dict[str, str]], **kwargs: Any):
                captured_messages.append(messages)
                from src.service.infra.llm import LLMStreamChunk

                # 3개 발췌(HMM 상단 표, HMM 하단 각주, SK텔레콤 영업수익)를 모두 근거로 인용하는 다중 문서 응답
                yield LLMStreamChunk(
                    kind="delta",
                    text=(
                        "HMM 상단 재무표 항목 5행의 매출액은 500백만원이며, "
                        "하단 각주 설명 180행에 연결 기준 주석 내용이 기재되어 있습니다. "
                        "비교 대상인 SK텔레콤의 당기 연결 영업수익은 17조 9,406억원입니다."
                    ),
                )

        with TemporaryDirectory() as tmp:
            settings = ServiceSettings.load("test", env={}).model_copy(
                update={
                    "runtime_dir": Path(tmp) / "runtime",
                    "dense_backend": "none",
                    "langfuse_enabled": False,
                    "tutor_llm_max_context_chars": 1500,
                }
            )
            orch = FinDartChatOrchestrator(
                settings,
                docs=[long_doc, other_doc],
                tool_client=PrecisionToolClient(
                    model="gpt-6-luna", transport=_disjoint_span_transport
                ),
                llm_client=_CapturingLLM(emit_thinking=False),
                use_dense=False,
            )
            orch.initialize()
            try:
                events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 상단 재무표 항목과 하단 각주 설명을 알려줘",
                            profile="adaptive_crag",
                        ),
                    )
                )
                _assert_strict_sse_order(self, events)
                resp = ChatResponse.model_validate(events[-1].data)
                self.assertEqual(resp.status, "sufficient")
                self.assertEqual(len(resp.sources), 3)

                s1, s2, s3 = resp.sources
                self.assertEqual(s1.source_id, "S1")
                self.assertEqual(s1.rank, 1)
                self.assertEqual(s1.document_id, "doc_long_hmm_h5")
                self.assertEqual(s1.excerpt_index, 1)
                self.assertIsNotNone(s1.excerpt_label)
                self.assertIn("상단 재무표 항목", s1.excerpt)
                self.assertNotIn("하단 각주 설명", s1.excerpt)

                self.assertEqual(s2.source_id, "S2")
                self.assertEqual(s2.rank, 2)
                self.assertEqual(s2.document_id, "doc_long_hmm_h5")
                self.assertEqual(s2.excerpt_index, 2)
                self.assertIsNotNone(s2.excerpt_label)
                self.assertLess(s1.line_span[1], s2.line_span[0])
                self.assertIn("하단 각주 설명", s2.excerpt)
                self.assertNotIn("상단 재무표 항목", s2.excerpt)

                # 단일 연속 구간 후속 문서는 excerpt_index/label 없이 rank가 연속되어야 한다.
                self.assertEqual(s3.source_id, "S3")
                self.assertEqual(s3.rank, 3)
                self.assertEqual(s3.document_id, other_doc["document_id"])
                self.assertIsNone(s3.excerpt_index)
                self.assertIsNone(s3.excerpt_label)

                # SSE sources 이벤트 wire 직렬화·역직렬화 계약 검증
                sources_ev = next(ev for ev in events if ev.event == "sources")
                wire = sources_ev.to_sse_wire()
                self.assertTrue(wire.startswith("event: sources\ndata: "))
                parsed_payload = json.loads(wire.splitlines()[1].removeprefix("data: "))
                roundtripped = [
                    SourceCitation.model_validate(item) for item in parsed_payload["sources"]
                ]
                self.assertEqual(len(roundtripped), 3)
                self.assertEqual(roundtripped[0].excerpt_index, 1)
                self.assertEqual(roundtripped[1].excerpt_index, 2)
                self.assertIsNone(roundtripped[2].excerpt_index)

                self.assertEqual(len(captured_messages), 1)
                user_msg = captured_messages[0][-1]["content"]
                self.assertLess(len(user_msg), 2200)
            finally:
                asyncio.run(orch.shutdown())

    def test_owner_isolation_retry_turn_feedback_sync_and_orphan_reconcile(self) -> None:
        """오케스트레이터의 owner_token_hash 격리, retry_turn_id 제자리 갱신, 피드백 동기화, 고아 running 턴 정리를 검증한다."""
        from src.service.feedback.schemas import FeedbackRequest
        from src.service.threads.repository import hash_session_token

        owner_a = hash_session_token("orch-session-a")
        owner_b = hash_session_token("orch-session-b")
        with TemporaryDirectory() as tmp:
            settings = ServiceSettings.load("test", env={}).model_copy(
                update={
                    "runtime_dir": Path(tmp) / "runtime",
                    "dense_backend": "none",
                    "langfuse_enabled": False,
                }
            )
            orch = FinDartChatOrchestrator(
                settings,
                docs=_sample_docs(),
                llm_client=DeterministicMockTutorLLM(
                    model_version="mock-orch-ssot-v1",
                    emit_thinking=False,
                ),
                use_dense=False,
            )
            orch.initialize()
            try:
                resp1 = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            thread_id="thr-orch-1",
                            profile="bm25_top3",
                        ),
                        owner_token_hash=owner_a,
                    )
                )
                self.assertEqual(resp1.status, "sufficient")

                thread_svc = ThreadService(orch.storage.threads)
                feedback_svc = FeedbackService(
                    orch.storage.feedback, orch.storage.threads, orch.tracer
                )

                # 세션별 목록·단건 조회 격리
                list_a = thread_svc.list_threads(owner_a)
                list_b = thread_svc.list_threads(owner_b)
                self.assertEqual(len(list_a.threads), 1)
                self.assertEqual(list_a.threads[0].thread_id, "thr-orch-1")
                self.assertEqual(list_b.threads, [])
                self.assertIsNone(thread_svc.get_thread("thr-orch-1", owner_token_hash=owner_b))
                self.assertIsNone(
                    thread_svc.get_thread_diagnostics("thr-orch-1", owner_token_hash=owner_b)
                )
                self.assertFalse(thread_svc.delete_thread("thr-orch-1", owner_token_hash=owner_b))

                # 피드백 동기화 및 타 세션 보호
                feedback_svc.record_feedback(
                    FeedbackRequest(
                        trace_id=resp1.trace_id,
                        thread_id="thr-orch-1",
                        rating="up",
                    ),
                    owner_token_hash=owner_a,
                )
                feedback_svc.record_feedback(
                    FeedbackRequest(
                        trace_id=resp1.trace_id,
                        thread_id="thr-orch-1",
                        rating="down",
                    ),
                    owner_token_hash=owner_b,
                )
                thread_a = thread_svc.get_thread("thr-orch-1", owner_token_hash=owner_a)
                assert thread_a is not None
                self.assertEqual(len(thread_a.turns), 1)
                first_turn_id = thread_a.turns[0].turn_id
                self.assertTrue(first_turn_id)
                self.assertEqual(thread_a.turns[0].feedback_rating, "up")
                self.assertEqual(thread_a.turns[0].model_version, "mock-orch-ssot-v1")
                self.assertIsNotNone(thread_a.turns[0].latency_ms)

                # retry_turn_id 제자리 갱신: 턴 수가 늘어나지 않고 동일 turn_id를 덮어쓴다.
                resp_retry = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HMM 합계 매출액은?",
                            thread_id="thr-orch-1",
                            retry_turn_id=first_turn_id,
                            profile="bm25_top3",
                        ),
                        owner_token_hash=owner_a,
                    )
                )
                self.assertEqual(resp_retry.status, "sufficient")
                thread_retried = thread_svc.get_thread("thr-orch-1", owner_token_hash=owner_a)
                assert thread_retried is not None
                self.assertEqual(len(thread_retried.turns), 1)
                self.assertEqual(thread_retried.turns[0].turn_id, first_turn_id)
                self.assertEqual(thread_retried.turns[0].question, "HMM 합계 매출액은?")
                self.assertIsNone(thread_retried.turns[0].feedback_rating)

                # 고아 running 턴 정리: 타 세션 조회는 건드리지 않고 소유 세션 조회 시 자동 정리
                started_orphan = orch.storage.start_turn(
                    "thr-orch-1",
                    owner_token_hash=owner_a,
                    question="중단된 질문",
                    run_id="run_stale_1",
                    is_running=True,
                )
                self.assertIsNone(
                    thread_svc.get_thread(
                        "thr-orch-1",
                        owner_token_hash=owner_b,
                        active_run_ids=set(),
                    )
                )
                # 타 세션 조회로 인해 고아 턴이 조기 변경되지 않아야 한다.
                raw_before = orch.storage.get_thread("thr-orch-1", owner_token_hash=owner_a)
                assert raw_before is not None
                orphan_raw = next(
                    t for t in raw_before["turns"] if t["turn_id"] == started_orphan["turn_id"]
                )
                self.assertTrue(orphan_raw["running"])

                reconciled = thread_svc.get_thread(
                    "thr-orch-1",
                    owner_token_hash=owner_a,
                    active_run_ids=set(),
                )
                assert reconciled is not None
                orphan_done = next(
                    t for t in reconciled.turns if t.turn_id == started_orphan["turn_id"]
                )
                self.assertFalse(orphan_done.running)
                self.assertTrue(orphan_done.cancelled)
                self.assertEqual(orphan_done.error_code, "run_interrupted")
            finally:
                asyncio.run(orch.shutdown())


class _StaticAnswerMockLLM:
    """고정 답변(및 선택적 thinking)을 스트리밍하는 오케스트레이터 사후 귀속 검증용 모의 LLM."""

    provider_name = "mock"
    model_version = "mock-static-attr-v1"

    def __init__(self, answer: str, *, thinking: str = "") -> None:
        self.answer = answer
        self.thinking = thinking
        self.call_count = 0

    async def stream_chat(self, messages: list[dict[str, str]], **kwargs: Any):
        from src.service.infra.llm import LLMStreamChunk

        _ = (messages, kwargs)
        self.call_count += 1
        if self.thinking:
            yield LLMStreamChunk(kind="thinking_delta", text=self.thinking)
        yield LLMStreamChunk(kind="delta", text=self.answer)

    async def close(self) -> None:
        return


class OrchestratorGeneralAndAttributionTest(unittest.TestCase):
    """3프로파일 일상 대화 단락, 근거 부재 사후 보정, 사후 근거 귀속 및 헤더 조각 분리 차단을 검증한다."""

    def _build_orch(
        self,
        runtime_dir: Path,
        *,
        docs: list[dict[str, Any]] | None = None,
        tool_client: PrecisionToolClient | None = None,
        llm_client: Any | None = None,
    ) -> FinDartChatOrchestrator:
        settings = ServiceSettings.load("test", env={}).model_copy(
            update={
                "runtime_dir": runtime_dir,
                "tutor_llm_provider": "mock",
                "tutor_llm_model_version": "mock-attr-v1",
                "langfuse_enabled": False,
            }
        )
        orch = FinDartChatOrchestrator(
            settings,
            docs=docs if docs is not None else _sample_docs(),
            tool_client=tool_client,
            llm_client=llm_client or DeterministicMockTutorLLM(emit_thinking=False),
            dense_encoder=_MockDenseEncoder(),
            rag_cfg=_test_rag_cfg(),
            use_dense=True,
        )
        orch.initialize()
        return orch

    def test_general_utterance_short_circuits_all_three_profiles_and_preserves_slot_state(
        self,
    ) -> None:
        """3개 프로필 모두에서 일상 대화는 status='general', sources=[], 14B 미호출로 단락되고 기존 slot_state를 보존해야 한다."""
        with TemporaryDirectory() as tmp:
            spy_llm = _CountingMockLLM()
            orch = self._build_orch(Path(tmp) / "runtime", llm_client=spy_llm)
            try:
                # 1) 먼저 HMM 슬롯을 활성화한다.
                first = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            thread_id="thr-general-slot",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(first.status, "sufficient")
                self.assertEqual(spy_llm.call_count, 1)

                # 2) 3프로파일 모두에서 일상 인사·감사가 14B 호출 없이 general로 단락되며 기존 HMM 슬롯을 오염시키지 않아야 한다.
                for idx, profile in enumerate(("adaptive_crag", "hybrid_no_luna", "bm25_top3")):
                    calls_before = spy_llm.call_count
                    utterance = (
                        "안녕하세요!"
                        if idx == 0
                        else ("고마워요" if idx == 1 else "뭐 할 수 있어?")
                    )
                    events = asyncio.run(
                        _collect_from(
                            orch,
                            ChatRequest(
                                question=utterance,
                                thread_id="thr-general-slot",
                                profile=profile,  # type: ignore[arg-type]
                                include_diagnostics=True,
                            ),
                        )
                    )
                    _assert_strict_sse_order(self, events)
                    done = ChatResponse.model_validate(events[-1].data)
                    self.assertEqual(done.status, "general", profile)
                    self.assertEqual(done.sources, [], profile)
                    self.assertEqual(spy_llm.call_count, calls_before, profile)
                    self.assertIsNotNone(done.diagnostics)
                    assert done.diagnostics is not None
                    self.assertEqual(done.diagnostics.routing_action, "general", profile)
                    self.assertEqual(done.diagnostics.tracked_slots.get("company"), "HMM", profile)

                # 3) 직전 HMM 슬롯이 보존되어 후속 질의가 정상 상속되어야 한다.
                followup = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="그럼 전기 매출액은?",
                            thread_id="thr-general-slot",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(followup.status, "sufficient")
                self.assertIsNotNone(followup.diagnostics)
                assert followup.diagnostics is not None
                self.assertEqual(followup.diagnostics.tracked_slots.get("company"), "HMM")
                self.assertEqual(followup.sources[0].document_id, "doc_hmm_1")
            finally:
                asyncio.run(orch.shutdown())

    def test_no_evidence_post_correction_and_partial_answer_preservation(self) -> None:
        """14B 근거 부재 단답은 evidence_insufficient·sources=[]·보강 delta 일치로 보정되고 부분 답변은 sufficient를 유지해야 한다."""
        with TemporaryDirectory() as tmp:
            # (a) 순수 근거 부재 단답 사후 보정
            no_ev_llm = _StaticAnswerMockLLM("문서에 근거가 없습니다.")
            orch = self._build_orch(Path(tmp) / "runtime_noev", llm_client=no_ev_llm)
            try:
                events = asyncio.run(
                    _collect_from(
                        orch,
                        ChatRequest(
                            question="HMM 컨테이너 당기 매출액은?",
                            thread_id="thr-noev",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                        ),
                    )
                )
                _assert_strict_sse_order(self, events)
                delta_text = "".join(ev.data["delta"] for ev in events if ev.event == "delta")
                done = ChatResponse.model_validate(events[-1].data)
                self.assertEqual(done.status, "evidence_insufficient")
                self.assertEqual(done.sources, [])
                self.assertEqual(delta_text, done.answer)
                self.assertTrue(done.answer.startswith("문서에 근거가 없습니다."))
                self.assertIn("발행사명", done.answer)
                self.assertIsNotNone(done.diagnostics)
                assert done.diagnostics is not None
                self.assertTrue(all(not c.selected for c in done.diagnostics.candidates))

                # SQLite 영속 턴도 보정된 status와 빈 sources로 저장되어야 한다.
                stored_thread = ThreadService(orch.storage.threads).get_thread("thr-noev")
                assert stored_thread is not None
                self.assertEqual(stored_thread.turns[-1].status, "evidence_insufficient")
                self.assertEqual(stored_thread.turns[-1].sources, [])
            finally:
                asyncio.run(orch.shutdown())

            # (b) 실제 사실 포함 부분 답변은 sufficient와 해당 출처를 보존
            partial_llm = _StaticAnswerMockLLM(
                "HMM의 기타 부문 당기 매출액은 215,063백만원입니다. "
                "다만 영업이익 세부 내역은 제공된 문서에서 확인할 수 없습니다."
            )
            orch2 = self._build_orch(Path(tmp) / "runtime_partial", llm_client=partial_llm)
            try:
                resp = asyncio.run(
                    orch2.chat(
                        ChatRequest(
                            question="HMM 기타 부문 매출액과 영업이익은?",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp.status, "sufficient")
                self.assertEqual([s.document_id for s in resp.sources], ["doc_hmm_1"])
                self.assertIsNotNone(resp.diagnostics)
                assert resp.diagnostics is not None
                selected_cands = [c.document_id for c in resp.diagnostics.candidates if c.selected]
                self.assertEqual(selected_cands, ["doc_hmm_1"])
            finally:
                asyncio.run(orch2.shutdown())

    def test_multi_candidate_attribution_single_vs_comparison_and_diagnostics_sync(self) -> None:
        """다중 후보 중 실제 참고 1문서만 선별하거나 비교 답변의 2문서를 유지하고 diagnostics.candidates[].selected를 동기화해야 한다."""
        with TemporaryDirectory() as tmp:
            # 1) 다중 후보(hybrid_no_luna 3문서) 중 답변이 기아 수치만 인용 -> doc_kia_4 1문서만 채택
            single_llm = _StaticAnswerMockLLM(
                "기아의 2024년 글로벌 총 생산실적은 2,792,385대입니다."
            )
            orch1 = self._build_orch(Path(tmp) / "runtime_single", llm_client=single_llm)
            try:
                resp1 = asyncio.run(
                    orch1.chat(
                        ChatRequest(
                            question="생산실적과 매출액을 알려줘",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp1.status, "sufficient")
                self.assertEqual([s.document_id for s in resp1.sources], ["doc_kia_4"])
                self.assertEqual(resp1.sources[0].source_id, "S1")
                self.assertEqual(resp1.sources[0].rank, 1)
                self.assertIsNotNone(resp1.diagnostics)
                assert resp1.diagnostics is not None
                self.assertGreaterEqual(len(resp1.diagnostics.candidates), 2)
                selected_ids = {c.document_id for c in resp1.diagnostics.candidates if c.selected}
                self.assertEqual(selected_ids, {"doc_kia_4"})
            finally:
                asyncio.run(orch1.shutdown())

            # 2) 복수 기업 비교 답변 -> 실제 참고 2문서(HMM, 기아) 유지 및 미참고 문서 제외
            compare_llm = _StaticAnswerMockLLM(
                "HMM의 기타 부문 당기 매출액은 215,063백만원이며, "
                "기아의 2024년 글로벌 총 생산실적은 2,792,385대입니다."
            )
            orch2 = self._build_orch(Path(tmp) / "runtime_compare", llm_client=compare_llm)
            try:
                resp2 = asyncio.run(
                    orch2.chat(
                        ChatRequest(
                            question="HMM과 기아 실적을 비교해줘",
                            profile="hybrid_no_luna",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp2.status, "sufficient")
                self.assertEqual({s.document_id for s in resp2.sources}, {"doc_hmm_1", "doc_kia_4"})
                self.assertEqual([s.source_id for s in resp2.sources], ["S1", "S2"])
                self.assertIsNotNone(resp2.diagnostics)
                assert resp2.diagnostics is not None
                selected_ids2 = {c.document_id for c in resp2.diagnostics.candidates if c.selected}
                self.assertEqual(selected_ids2, {"doc_hmm_1", "doc_kia_4"})
            finally:
                asyncio.run(orch2.shutdown())

    def test_structural_header_fragment_filtering_and_single_doc_excerpt_selection(self) -> None:
        """단독 1~2줄 조상 헤더·단위·기준줄 조각의 독립 카드 분리를 차단하고 동일 문서 내 실제 참고 발췌만 유지해야 한다."""
        lines: list[str] = []
        for idx in range(1, 141):
            if idx == 1:
                lines.append("# HMM 사업보고서")
            elif idx == 2:
                lines.append("(단위 : 백만원)")
            elif idx == 10:
                lines.append("## 1. 영업실적 요약")
            elif idx == 21:
                lines.append("연결재무제표 기준")
            elif 45 <= idx <= 49:
                lines.append(
                    f"영업실적 본문 {idx}행: 기타 부문 당기 매출액은 215,063백만원이며 터미널운영 포함"
                )
            elif idx == 110:
                lines.append("## 2. 연구개발 현황")
            elif 112 <= idx <= 116:
                lines.append(f"연구개발 본문 {idx}행: 자율운항 선박 연구개발비는 12,400백만원이다")
            else:
                lines.append(f"일반 공시 설명 {idx}행: 세부 현황 기록")
        long_doc = {
            "document_id": "doc_hmm_struct",
            "text": "\n".join(lines),
            "source_references": [
                {"source_doc_id": 9101, "company": "HMM", "doc_type": "사업보고서"}
            ],
        }

        def _multi_span_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
            return (
                [
                    {
                        "type": "function_call",
                        "call_id": "call_struct_1",
                        "name": "commit_evidence",
                        "arguments": json.dumps(
                            {
                                "evidences": [
                                    {
                                        "doc_id": "doc_hmm_struct",
                                        "line_ranges": [
                                            {"start_line": 45, "end_line": 49},
                                            {"start_line": 112, "end_line": 116},
                                        ],
                                        "reason": "영업실적과 연구개발 두 구간",
                                    }
                                ],
                                "confidence": "high",
                                "sufficiency": "sufficient",
                                "generation_mode": "b512g",
                                "clarify_message": None,
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                {"input_tokens": 120, "output_tokens": 30, "reasoning_tokens": 0},
            )

        with TemporaryDirectory() as tmp:
            # 1) _build_sources_from_contexts에서 1~2줄 단독 헤더·단위·기준줄 조각이 독립 카드로 분리되지 않아야 한다.
            only_sales_llm = _StaticAnswerMockLLM(
                "HMM 기타 부문 당기 매출액은 215,063백만원이며 터미널운영이 포함됩니다."
            )
            orch = self._build_orch(
                Path(tmp) / "runtime_struct",
                docs=[long_doc],
                tool_client=PrecisionToolClient(
                    model="gpt-6-luna", transport=_multi_span_transport
                ),
                llm_client=only_sales_llm,
            )
            try:
                full_lines_with_headers = [
                    1,
                    2,
                    10,
                    21,
                    45,
                    46,
                    47,
                    48,
                    49,
                    110,
                    112,
                    113,
                    114,
                    115,
                    116,
                ]
                # 1) build_sources_from_contexts에서 1~2줄 단독 헤더·단위·기준줄 조각이 독립 카드로 분리되지 않아야 한다.
                assert orch.catalog is not None
                built = build_sources_from_contexts(
                    [
                        {
                            "document_id": "doc_hmm_struct",
                            "excerpt": "원본 발췌",
                            "full_source_lines": full_lines_with_headers,
                        }
                    ],
                    {"doc_hmm_struct": 0.9},
                    orch.catalog,
                )
                # 헤더·단위·기준줄(1~2, 10, 21)은 독립 카드로 분리되지 않고 실제 본문 2구간만 생성되어야 한다.
                self.assertEqual(len(built), 2)
                self.assertEqual(built[0].line_span, [45, 49])
                self.assertEqual(built[1].line_span, [110, 116])
                # 전체가 구조 줄뿐인 극단 문서는 원본 폴백을 유지해야 한다.
                all_structural_built = build_sources_from_contexts(
                    [
                        {
                            "document_id": "doc_hmm_struct",
                            "excerpt": "# HMM 사업보고서\n(단위 : 백만원)",
                            "full_source_lines": [1, 2, 10],
                        }
                    ],
                    {"doc_hmm_struct": 0.5},
                    orch.catalog,
                )
                self.assertEqual(len(all_structural_built), 2)
                # 배치 평가용 full_source_lines 리스트는 원형 보존
                self.assertEqual(full_lines_with_headers[:4], [1, 2, 10, 21])

                # 2) 전체 스트림에서 14B가 45~49행(매출액)만 인용하면 112~116행(연구개발)은 사후 귀속에서 제외되고 excerpt_index=None으로 정리된다.
                resp = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HMM 기타 부문 당기 매출액은?",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(resp.status, "sufficient")
                self.assertEqual(len(resp.sources), 1)
                self.assertLessEqual(resp.sources[0].line_span[0], 45)
                self.assertGreaterEqual(resp.sources[0].line_span[1], 49)
                self.assertLess(resp.sources[0].line_span[1], 100)
                self.assertIn("215,063", resp.sources[0].excerpt)
                self.assertNotIn("12,400", resp.sources[0].excerpt)
                self.assertIsNone(resp.sources[0].excerpt_index)
                self.assertEqual(resp.sources[0].source_id, "S1")
            finally:
                asyncio.run(orch.shutdown())

    def test_luna_out_of_scope_and_empty_messages_force_empty_sources(self) -> None:
        """Luna 2차 out_of_scope는 general·sources=[]·slot 보존으로 단락하고, messages 누락 예외 분기는 sources=[]를 보장해야 한다."""
        with TemporaryDirectory() as tmp:
            spy_llm = _CountingMockLLM()

            def _oos_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_oos_1",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [],
                                    "confidence": "high",
                                    "sufficiency": "out_of_scope",
                                    "generation_mode": "p0lock",
                                    "clarify_message": "기업 공시와 무관한 일상 질문입니다. 궁금한 기업과 공시 항목을 알려주세요.",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    {"input_tokens": 100, "output_tokens": 25, "reasoning_tokens": 0},
                )

            orch = self._build_orch(
                Path(tmp) / "runtime_oos",
                tool_client=PrecisionToolClient(model="gpt-6-luna", transport=_oos_transport),
                llm_client=spy_llm,
            )
            try:
                resp = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="오늘 점심 뭐 먹을까 추천해줘",
                            thread_id="thr-oos",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp.status, "general")
                self.assertEqual(resp.sources, [])
                self.assertEqual(spy_llm.call_count, 0)
                self.assertIsNotNone(resp.diagnostics)
                assert resp.diagnostics is not None
                self.assertEqual(resp.diagnostics.crag_action, "out_of_scope")
                self.assertTrue(all(not c.selected for c in resp.diagnostics.candidates))

                # contexts는 있으나 messages가 비어 있는 비정상 조립 폴백 시에도 sources=[]를 보장해야 한다.
                with patch(
                    "src.service.chat.retrieval.run_hybrid_no_luna",
                    return_value={
                        "question": "HMM 매출",
                        "status": "ok",
                        "routing_plan": {"action": "search", "company": "HMM"},
                        "search_result": {},
                        "generation_mode": "b512g",
                        "committed": None,
                        "fallback_triggered": False,
                        "final_payload": {
                            "question": "HMM 매출",
                            "messages": [],
                            "contexts": [{"document_id": "doc_hmm_1", "excerpt": "매출액 215,063"}],
                            "retrieved_document_ids": ["doc_hmm_1"],
                        },
                        "telemetry": {},
                    },
                ):
                    empty_msg_resp = asyncio.run(
                        orch.chat(
                            ChatRequest(
                                question="HMM 매출",
                                profile="hybrid_no_luna",
                            )
                        )
                    )
                self.assertEqual(empty_msg_resp.status, "evidence_insufficient")
                self.assertEqual(empty_msg_resp.sources, [])
            finally:
                asyncio.run(orch.shutdown())


class OrchestratorQueryGatekeeperIntegrationTest(unittest.TestCase):
    """전단 Luna Gatekeeper 6종 판정, pending_question 재개, 폴백, 비-Luna 격리 및 진단을 검증한다."""

    def _build_orch(
        self,
        runtime_dir: Path,
        *,
        tool_client: PrecisionToolClient | None = None,
        gatekeeper_client: Any | None = None,
        llm_client: Any | None = None,
        tracer: Any | None = None,
        gatekeeper_enabled: bool = True,
    ) -> FinDartChatOrchestrator:
        settings = ServiceSettings.load("test", env={}).model_copy(
            update={
                "runtime_dir": runtime_dir,
                "tutor_llm_provider": "mock",
                "tutor_llm_model_version": "mock-grounded-v1",
                "rag_h5_effort": "low",
                "rag_gatekeeper_enabled": gatekeeper_enabled,
                "rag_gatekeeper_effort": "none",
                "langfuse_enabled": False,
            }
        )
        orch = FinDartChatOrchestrator(
            settings,
            docs=_sample_docs(),
            tool_client=tool_client,
            gatekeeper_client=gatekeeper_client,
            llm_client=llm_client or DeterministicMockTutorLLM(emit_thinking=False),
            tracer=tracer,
            dense_encoder=_MockDenseEncoder(),
            rag_cfg=_test_rag_cfg(),
            use_dense=True,
        )
        orch.initialize()
        return orch

    def _make_h5_commit_client(self, calls: list[dict[str, Any]]) -> PrecisionToolClient:
        def _transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
            calls.append(kwargs)
            payload = json.loads(kwargs["history"][0]["content"])
            top_doc_id = payload["initial_candidates"][0]["doc_id"]
            return (
                [
                    {
                        "type": "function_call",
                        "call_id": f"call_h5_{len(calls)}",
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
                {"input_tokens": 120, "output_tokens": 40, "reasoning_tokens": 0},
            )

        return PrecisionToolClient(model="gpt-6-luna", transport=_transport)

    def test_gatekeeper_six_decisions_pending_resume_and_diagnostics(self) -> None:
        """Gatekeeper 6종 분기, pending_question 2턴 재개, routing_ms 및 luna_stage_a 기록을 검증한다."""
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient

        with TemporaryDirectory() as tmp:
            h5_calls: list[dict[str, Any]] = []
            gk_calls: list[dict[str, Any]] = []
            recorded_stages: list[dict[str, Any]] = []
            spy_llm = _CountingMockLLM()

            class _SpyTraceHandle:
                def __init__(self, trace_id: str) -> None:
                    self.trace_id = trace_id
                    self.langfuse_trace_url = None

                def record_stage(self, name: str, **kwargs: Any) -> None:
                    recorded_stages.append({"name": name, **kwargs})

                def span(self, name: str, **kwargs: Any) -> Any:
                    class _NoopSpan:
                        def __enter__(self_inner) -> _NoopSpan:
                            return self_inner

                        def __exit__(self_inner, *exc: Any) -> None:
                            return None

                        def update(self_inner, **u_kwargs: Any) -> None:
                            return None

                    return _NoopSpan()

                def finish(self, **kwargs: Any) -> None:
                    return None

            class _SpyTracer:
                def start_turn_trace(self, **kwargs: Any) -> _SpyTraceHandle:
                    return _SpyTraceHandle(f"{len(recorded_stages) + 1:032x}")

                def shutdown(self) -> None:
                    return None

            def _gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
                payload = json.loads(kwargs["input_text"])
                gk_calls.append(payload)
                q = payload["question"]
                if "SK 히히닉스" in q:
                    out = {
                        "decision": "resolve",
                        "confidence": "high",
                        "company": "SK하이닉스",
                        "candidates": ["SK하이닉스"],
                        "matched_span": "SK 히히닉스",
                        "unsupported_company_name": None,
                        "normalized_query": "SK하이닉스 HBM 매출 비중",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "SK하이닉스 오타 교정",
                    }
                elif q == "영업이익은?":
                    out = {
                        "decision": "inherit_active",
                        "confidence": "high",
                        "company": "SK하이닉스",
                        "candidates": [],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": "SK하이닉스 영업이익은?",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "직전 활성 회사 SK하이닉스 상속",
                    }
                elif "HBM3E" in q:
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
                        "reason": "고유 제품 키워드 전체 검색",
                    }
                elif q == "매출 알려줘":
                    out = {
                        "decision": "clarify",
                        "confidence": "high",
                        "company": None,
                        "candidates": ["HMM", "SK하이닉스", "기아"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": "매출 알려줘",
                        "user_message": "어느 기업의 매출을 조회할까요?",
                        "reason": "첫 턴 회사명 누락",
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
                        "decision": "out_of_scope",
                        "confidence": "high",
                        "company": None,
                        "candidates": [],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": None,
                        "user_message": "기업 공시와 무관한 질문입니다. 공시 항목을 물어봐 주세요.",
                        "reason": "일반 잡담",
                    }
                return json.dumps(out, ensure_ascii=False), {
                    "input_tokens": 90,
                    "output_tokens": 35,
                    "reasoning_tokens": 0,
                }

            gk_client = QueryGatekeeperClient(
                model="gpt-6-luna",
                cache_dir=Path(tmp) / "gk_cache",
                transport=_gk_transport,
            )
            orch = self._build_orch(
                Path(tmp) / "runtime",
                tool_client=self._make_h5_commit_client(h5_calls),
                gatekeeper_client=gk_client,
                llm_client=spy_llm,
                tracer=_SpyTracer(),
            )
            try:
                # 1) resolve: 오타 교정 -> query_notice(corrected), 순수 answer, 원문 question DB 보존, routing_ms & luna_stage_a
                resp_resolve = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="SK 히히닉스 HBM 매출 비중",
                            thread_id="thr-gk-1",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp_resolve.status, "sufficient")
                self.assertIsNotNone(resp_resolve.query_notice)
                assert resp_resolve.query_notice is not None
                self.assertEqual(resp_resolve.query_notice.kind, "corrected")
                self.assertEqual(resp_resolve.query_notice.original_text, "SK 히히닉스")
                self.assertEqual(resp_resolve.query_notice.resolved_label, "SK하이닉스")
                self.assertNotIn("보정해", resp_resolve.answer)
                self.assertIsNotNone(resp_resolve.diagnostics)
                assert resp_resolve.diagnostics is not None
                bd = resp_resolve.diagnostics.latency_breakdown
                self.assertIsNotNone(bd.routing_ms)
                assert bd.routing_ms is not None and bd.retrieval_ms is not None
                self.assertGreaterEqual(bd.routing_ms, 0.0)
                self.assertLessEqual(bd.routing_ms, bd.retrieval_ms)
                # H5에 전달된 질문은 정규화된 normalized_query여야 한다.
                h5_input = json.loads(h5_calls[-1]["history"][0]["content"])
                self.assertEqual(h5_input["question"], "SK하이닉스 HBM 매출 비중")
                # DB에는 사용자 원문 질문과 query_notice가 그대로 보존되어야 한다.
                saved_thread = orch.storage.get_thread("thr-gk-1")
                self.assertIsNotNone(saved_thread)
                assert saved_thread is not None
                self.assertEqual(saved_thread["turns"][0]["question"], "SK 히히닉스 HBM 매출 비중")
                self.assertEqual(
                    saved_thread["turns"][0]["query_notice"]["resolved_label"], "SK하이닉스"
                )
                # Langfuse luna_stage_a 스팬 기록 검증
                stage_a = [s for s in recorded_stages if s["name"] == "luna_stage_a"]
                self.assertGreaterEqual(len(stage_a), 1)
                self.assertEqual(stage_a[-1]["output"]["decision"], "resolve")
                self.assertEqual(stage_a[-1]["usage_details"]["input"], 90)
                self.assertEqual(stage_a[-1]["usage_details"]["output"], 35)

                # 2) inherit_active: 직전 활성 회사(SK하이닉스) 상속
                resp_inherit = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="영업이익은?",
                            thread_id="thr-gk-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(resp_inherit.status, "sufficient")
                self.assertIsNotNone(resp_inherit.query_notice)
                assert resp_inherit.query_notice is not None
                self.assertEqual(resp_inherit.query_notice.kind, "inherited")
                self.assertEqual(resp_inherit.query_notice.resolved_label, "SK하이닉스")

                # 3) out_of_scope: 검색·H5·14B 미실행 즉시 general 단락 + 직전 활성 회사 슬롯 보존
                h5_before_oos = len(h5_calls)
                llm_before_oos = spy_llm.call_count
                resp_oos = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="오늘 점심 뭐 먹을까?",
                            thread_id="thr-gk-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(resp_oos.status, "general")
                self.assertEqual(resp_oos.sources, [])
                self.assertEqual(len(h5_calls), h5_before_oos)
                self.assertEqual(spy_llm.call_count, llm_before_oos)
                slot_after_oos = orch.storage.get_thread("thr-gk-1")
                assert slot_after_oos is not None
                self.assertEqual(slot_after_oos["slot_state"]["plan"]["company"], "SK하이닉스")

                # 4) search_all: 고유 키워드 전체 검색
                resp_all = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HBM3E 매출 비중",
                            thread_id="thr-gk-all",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(resp_all.status, "sufficient")
                self.assertIsNone(resp_all.query_notice)

                # 5) clarify -> pending_question 저장 + clarification_options -> 2턴 회사 선택 시 Gatekeeper 0콜 자동 재개
                llm_before_clarify = spy_llm.call_count
                resp_clarify = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="매출 알려줘",
                            thread_id="thr-gk-clarify",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(resp_clarify.status, "clarify")
                self.assertEqual(spy_llm.call_count, llm_before_clarify)
                self.assertEqual(
                    [opt.value for opt in resp_clarify.clarification_options],
                    ["HMM", "SK하이닉스", "기아"],
                )
                thr_clarify = orch.storage.get_thread("thr-gk-clarify")
                assert thr_clarify is not None
                self.assertEqual(thr_clarify["slot_state"].get("pending_question"), "매출 알려줘")
                self.assertEqual(
                    thr_clarify["slot_state"].get("pending_candidates"),
                    ["HMM", "SK하이닉스", "기아"],
                )

                gk_before_resume = len(gk_calls)
                resp_resumed = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HMM",
                            thread_id="thr-gk-clarify",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(len(gk_calls), gk_before_resume)
                self.assertEqual(resp_resumed.status, "sufficient")
                self.assertEqual(resp_resumed.sources[0].document_id, "doc_hmm_1")
                thr_after_resume = orch.storage.get_thread("thr-gk-clarify")
                assert thr_after_resume is not None
                self.assertNotIn("pending_question", thr_after_resume["slot_state"])
                self.assertNotIn("pending_candidates", thr_after_resume["slot_state"])

                # 6) unsupported_company -> evidence_insufficient + 지원 기업 요약 + clarification_options + 정제 pending_question -> 2턴 재개
                llm_before_unsup = spy_llm.call_count
                resp_unsup = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="네이버 매출 알려줘",
                            thread_id="thr-gk-unsup",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(resp_unsup.status, "evidence_insufficient")
                self.assertEqual(spy_llm.call_count, llm_before_unsup)
                self.assertIn("네이버", resp_unsup.answer)
                self.assertIn("HMM", resp_unsup.answer)
                self.assertGreaterEqual(len(resp_unsup.clarification_options), 4)
                self.assertLessEqual(len(resp_unsup.clarification_options), 12)
                thr_unsup = orch.storage.get_thread("thr-gk-unsup")
                assert thr_unsup is not None
                self.assertEqual(thr_unsup["slot_state"].get("pending_question"), "매출 알려줘")

                gk_before_unsup_resume = len(gk_calls)
                resp_unsup_resume = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="기아",
                            thread_id="thr-gk-unsup",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(len(gk_calls), gk_before_unsup_resume)
                self.assertEqual(resp_unsup_resume.status, "sufficient")
                self.assertEqual(resp_unsup_resume.sources[0].document_id, "doc_kia_4")
            finally:
                asyncio.run(orch.shutdown())

    def test_gatekeeper_fallback_non_luna_isolation_and_stale_slot_sanitize(self) -> None:
        """Gatekeeper 장애/키 부재 폴백, hybrid_no_luna/bm25_top3 Luna 0회+Layer1 공유, stale 대기 슬롯 정화를 검증한다."""
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient
        from src.service.chat.memory import sanitize_slot_state_for_snapshot

        with TemporaryDirectory() as tmp:
            h5_calls: list[dict[str, Any]] = []
            gk_call_count = 0

            def _failing_gk(**kwargs: Any) -> tuple[str, dict[str, int]]:
                nonlocal gk_call_count
                gk_call_count += 1
                raise TimeoutError("gatekeeper timeout")

            # 1) Gatekeeper 예외 시 기존 규칙 라우터 무손실 폴백
            orch_fail = self._build_orch(
                Path(tmp) / "runtime_fail",
                tool_client=self._make_h5_commit_client(h5_calls),
                gatekeeper_client=QueryGatekeeperClient(model="gpt-6-luna", transport=_failing_gk),
            )
            try:
                resp_fb = asyncio.run(
                    orch_fail.chat(
                        ChatRequest(
                            question="SK 매출액 알려줘",
                            thread_id="thr-gk-fb",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp_fb.status, "clarify")
                self.assertIsNotNone(resp_fb.diagnostics)
                assert resp_fb.diagnostics is not None
                self.assertTrue(resp_fb.diagnostics.fallback_used)
                self.assertIn(
                    "gatekeeper_fallback:TimeoutError", resp_fb.diagnostics.fallback_reason or ""
                )
                self.assertEqual(
                    sorted(opt.value for opt in resp_fb.clarification_options),
                    ["SK텔레콤", "SK하이닉스"],
                )

                # 2) hybrid_no_luna / bm25_top3는 외부 Luna(Gatekeeper/H5) 0회 계약 + Layer 1 공백 정규화 공유
                gk_before = gk_call_count
                h5_before = len(h5_calls)
                for prof in ("hybrid_no_luna", "bm25_top3"):
                    resp_non_luna = asyncio.run(
                        orch_fail.chat(
                            ChatRequest(
                                question="SK 하이닉스 HBM 매출 비중",
                                thread_id=f"thr-{prof}",
                                profile=prof,
                            )
                        )
                    )
                    self.assertEqual(resp_non_luna.status, "sufficient")
                    self.assertEqual(resp_non_luna.sources[0].document_id, "doc_skh_3")
                # 미확정 질의에서도 hybrid_no_luna / bm25_top3는 Gatekeeper를 절대 호출하지 않아야 한다.
                asyncio.run(
                    orch_fail.chat(
                        ChatRequest(
                            question="매출 알려줘",
                            thread_id="thr-hybrid-no-gk",
                            profile="hybrid_no_luna",
                        )
                    )
                )
                asyncio.run(
                    orch_fail.chat(
                        ChatRequest(
                            question="매출 알려줘",
                            thread_id="thr-bm25-no-gk",
                            profile="bm25_top3",
                        )
                    )
                )
                self.assertEqual(gk_call_count, gk_before)
                self.assertEqual(len(h5_calls), h5_before)

                # 3) sanitize_slot_state_for_snapshot: 삭제/미존재 기업 후보 제거 및 전부 소실 시 대기 상태 정화
                assert orch_fail.overlay_engine is not None
                snap = orch_fail.overlay_engine.snapshot
                sanitized_partial = sanitize_slot_state_for_snapshot(
                    {
                        "corpus_rev": snap.corpus_rev,
                        "pending_question": "매출 알려줘",
                        "pending_candidates": ["삭제기업", "HMM"],
                        "pending_confirmation": "삭제기업",
                    },
                    snap,
                )
                self.assertEqual(sanitized_partial.get("pending_candidates"), ["HMM"])
                self.assertEqual(sanitized_partial.get("pending_question"), "매출 알려줘")
                self.assertNotIn("pending_confirmation", sanitized_partial)

                sanitized_empty = sanitize_slot_state_for_snapshot(
                    {
                        "corpus_rev": snap.corpus_rev,
                        "pending_question": "매출 알려줘",
                        "pending_candidates": ["삭제기업A", "삭제기업B"],
                        "pending_confirmation": "삭제기업A",
                    },
                    snap,
                )
                self.assertNotIn("pending_candidates", sanitized_empty)
                self.assertNotIn("pending_question", sanitized_empty)
                self.assertNotIn("pending_confirmation", sanitized_empty)
            finally:
                asyncio.run(orch_fail.shutdown())

            # 4) API 키 부재(gatekeeper_client=None) + gatekeeper_enabled=True 시 규칙 폴백 기록
            orch_nokey = self._build_orch(
                Path(tmp) / "runtime_nokey",
                tool_client=self._make_h5_commit_client(h5_calls),
                gatekeeper_client=None,
                gatekeeper_enabled=True,
            )
            try:
                resp_nokey = asyncio.run(
                    orch_nokey.chat(
                        ChatRequest(
                            question="SK 매출액 알려줘",
                            thread_id="thr-gk-nokey",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(resp_nokey.status, "clarify")
                self.assertIsNotNone(resp_nokey.diagnostics)
                assert resp_nokey.diagnostics is not None
                self.assertTrue(resp_nokey.diagnostics.fallback_used)
                self.assertEqual(
                    resp_nokey.diagnostics.fallback_reason, "gatekeeper_fallback:missing_api_key"
                )
            finally:
                asyncio.run(orch_nokey.shutdown())

    def test_gatekeeper_multiturn_resume_pending_h5_ambiguous_and_memory_lifecycle(self) -> None:
        """자연어 확인·선택·정정 resume_pending, H5 ambiguous_clarify 연결, last_clarify_message 수명주기 및 취소·오류 비오염을 검증한다."""
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient
        from src.service.chat.memory import (
            record_bm25_turn_memory,
            sanitize_slot_state_for_snapshot,
            update_multiturn_memory,
        )

        docs = [
            *_sample_docs(),
            {
                "document_id": "doc_lge_5",
                "text": "## 1. 생활가전 실적\nLG전자의 2024년 연결 영업이익은 3조 4,197억원이다.",
                "source_references": [
                    {"source_doc_id": 6001, "company": "LG전자", "doc_type": "사업보고서"}
                ],
            },
        ]

        with TemporaryDirectory() as tmp:
            h5_calls: list[dict[str, Any]] = []
            gk_calls: list[dict[str, Any]] = []
            recorded_stages: list[dict[str, Any]] = []
            h5_ambiguous_once = {"trigger": True}
            spy_llm = _CountingMockLLM()

            class _SpyTraceHandle:
                def __init__(self, trace_id: str) -> None:
                    self.trace_id = trace_id
                    self.langfuse_trace_url = None

                def record_stage(self, name: str, **kwargs: Any) -> None:
                    recorded_stages.append({"name": name, **kwargs})

                def span(self, name: str, **kwargs: Any) -> Any:
                    class _NoopSpan:
                        def __enter__(self_inner) -> _NoopSpan:
                            return self_inner

                        def __exit__(self_inner, *exc: Any) -> None:
                            return None

                        def update(self_inner, **u_kwargs: Any) -> None:
                            return None

                    return _NoopSpan()

                def finish(self, **kwargs: Any) -> None:
                    return None

            class _SpyTracer:
                def start_turn_trace(self, **kwargs: Any) -> _SpyTraceHandle:
                    return _SpyTraceHandle(f"{len(recorded_stages) + 1:032x}")

                def shutdown(self) -> None:
                    return None

            long_clarify = "'SK하이닉스' 공시의 HBM 매출 비중을 조회할까요? " + ("안내" * 170)

            def _gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
                payload = json.loads(kwargs["input_text"])
                gk_calls.append(payload)
                q = payload["question"]
                pq = payload.get("pending_question")
                pcands = payload.get("pending_candidates") or []
                pconf = payload.get("pending_confirmation")
                last_cm = payload.get("last_clarify_message") or ""

                if q == "HBM 비중 알려줘":
                    out = {
                        "decision": "clarify",
                        "confidence": "medium",
                        "company": None,
                        "candidates": ["SK하이닉스"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": "HBM 비중 알려줘",
                        "user_message": long_clarify,
                        "reason": "단일 후보 확인 필요",
                    }
                elif q == "매출 알려줘":
                    out = {
                        "decision": "clarify",
                        "confidence": "high",
                        "company": None,
                        "candidates": ["HMM", "SK하이닉스", "LG전자"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": "매출 알려줘",
                        "user_message": "어느 기업의 매출을 조회할까요?",
                        "reason": "회사 누락",
                    }
                elif q == "2024년 실적 알려줘":
                    out = {
                        "decision": "clarify",
                        "confidence": "high",
                        "company": None,
                        "candidates": ["SK하이닉스", "LG전자"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": "2024년 실적 알려줘",
                        "user_message": "SK하이닉스와 LG전자 중 어느 기업을 조회할까요?",
                        "reason": "복수 후보",
                    }
                elif q == "아니 그거 말고":
                    out = {
                        "decision": "clarify",
                        "confidence": "medium",
                        "company": None,
                        "candidates": ["SK하이닉스", "LG전자"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": None,
                        "user_message": "조회할 기업명을 다시 알려주세요.",
                        "reason": "부정 응답으로 재확인 필요",
                    }
                elif q == "어 맞아" and pconf == "SK하이닉스":
                    out = {
                        "decision": "resume_pending",
                        "confidence": "high",
                        "company": "SK하이닉스",
                        "candidates": ["SK하이닉스"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": f"SK하이닉스 {pq}",
                        "pending_question": pq,
                        "user_message": None,
                        "reason": "단일 후보 긍정 확인",
                    }
                elif q == "첫 번째 걸로" and pcands:
                    first = pcands[0]
                    out = {
                        "decision": "resume_pending",
                        "confidence": "high",
                        "company": first,
                        "candidates": [first],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": f"{first} {pq}",
                        "pending_question": pq,
                        "user_message": None,
                        "reason": "첫 번째 후보 선택",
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
                        "reason": "대상 기업 LG전자 정정",
                    }
                elif q == "반도체 실적 요약해줘":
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
                        "reason": "H5 전체 검색 위임",
                    }
                elif q == "어 맞아" and "SK하이닉스" in last_cm:
                    out = {
                        "decision": "resume_pending",
                        "confidence": "high",
                        "company": "SK하이닉스",
                        "candidates": ["SK하이닉스"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": f"SK하이닉스 {pq}",
                        "pending_question": pq,
                        "user_message": None,
                        "reason": "H5 되묻기 긍정 확인 재개",
                    }
                else:
                    raise AssertionError(f"예상하지 못한 Gatekeeper payload: {payload}")
                return json.dumps(out, ensure_ascii=False), {
                    "input_tokens": 95,
                    "output_tokens": 30,
                    "reasoning_tokens": 0,
                }

            def _h5_transport(**kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
                h5_calls.append(kwargs)
                payload = json.loads(kwargs["history"][0]["content"])
                q_in = payload["question"]
                if q_in == "반도체 실적 요약해줘" and h5_ambiguous_once["trigger"]:
                    h5_ambiguous_once["trigger"] = False
                    return (
                        [
                            {
                                "type": "function_call",
                                "call_id": "call_ambig",
                                "name": "commit_evidence",
                                "arguments": json.dumps(
                                    {
                                        "evidences": [],
                                        "confidence": "low",
                                        "sufficiency": "ambiguous_clarify",
                                        "generation_mode": "p0lock",
                                        "clarify_message": "SK하이닉스 공시를 말씀하신 건가요?",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        {"input_tokens": 80, "output_tokens": 25, "reasoning_tokens": 0},
                    )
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
                                            "reason": "테스트 근거",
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
                    {"input_tokens": 90, "output_tokens": 25, "reasoning_tokens": 0},
                )

            gk_client = QueryGatekeeperClient(
                model="gpt-6-luna",
                cache_dir=Path(tmp) / "gk_cache",
                transport=_gk_transport,
            )
            settings = ServiceSettings.load("test", env={}).model_copy(
                update={
                    "default_profile": "adaptive_crag",
                    "tutor_llm_provider": "mock",
                    "dense_backend": "kure",
                    "langfuse_enabled": False,
                    "runtime_dir": Path(tmp) / "runtime",
                    "rag_gatekeeper_enabled": True,
                }
            )
            orch = FinDartChatOrchestrator(
                settings,
                docs=docs,
                tool_client=PrecisionToolClient(model="gpt-6-luna", transport=_h5_transport),
                gatekeeper_client=gk_client,
                llm_client=spy_llm,
                tracer=_SpyTracer(),
                dense_encoder=_MockDenseEncoder(),
                rag_cfg=_test_rag_cfg(),
            )
            orch.initialize()
            try:
                # 1) clarify -> last_clarify_message(최대 300자) 영속화 & tracked_slots 노출 -> general 비오염 -> "어 맞아" resume_pending
                r1 = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="HBM 비중 알려줘",
                            thread_id="thr-mt-1",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(r1.status, "clarify")
                thr1 = orch.storage.get_thread("thr-mt-1")
                assert thr1 is not None and r1.diagnostics is not None
                saved_cm = thr1["slot_state"].get("last_clarify_message")
                self.assertIsNotNone(saved_cm)
                self.assertLessEqual(len(saved_cm), 300)
                self.assertEqual(r1.diagnostics.tracked_slots.get("last_clarify_message"), saved_cm)

                # 일상 잡담은 보류 슬롯과 last_clarify_message를 오염시키지 않아야 한다.
                r_gen = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="안녕하세요",
                            thread_id="thr-mt-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r_gen.status, "general")
                thr1_after_gen = orch.storage.get_thread("thr-mt-1")
                assert thr1_after_gen is not None
                self.assertEqual(thr1_after_gen["slot_state"].get("last_clarify_message"), saved_cm)
                self.assertEqual(
                    thr1_after_gen["slot_state"].get("pending_question"), "HBM 비중 알려줘"
                )

                gk_before_confirm = len(gk_calls)
                r2 = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="어 맞아",
                            thread_id="thr-mt-1",
                            profile="adaptive_crag",
                            include_diagnostics=True,
                        )
                    )
                )
                self.assertEqual(len(gk_calls), gk_before_confirm + 1)
                self.assertEqual(gk_calls[-1]["pending_confirmation"], "SK하이닉스")
                self.assertEqual(gk_calls[-1]["pending_candidates"], ["SK하이닉스"])
                self.assertEqual(gk_calls[-1]["pending_question"], "HBM 비중 알려줘")
                self.assertEqual(gk_calls[-1]["last_clarify_message"], saved_cm)
                self.assertEqual(r2.status, "sufficient")
                self.assertIsNotNone(r2.query_notice)
                assert r2.query_notice is not None
                self.assertEqual(r2.query_notice.kind, "info")
                self.assertEqual(r2.query_notice.resolved_label, "SK하이닉스")
                self.assertEqual(r2.sources[0].document_id, "doc_skh_3")
                # Langfuse luna_stage_a 스팬 메타 기록 검증
                stage_a = [s for s in recorded_stages if s["name"] == "luna_stage_a"]
                self.assertEqual(stage_a[-1]["output"]["decision"], "resume_pending")
                self.assertTrue(stage_a[-1]["metadata"].get("resumed_from_pending"))
                # 완료 후 보류 슬롯 및 last_clarify_message 정리 검증
                thr1_done = orch.storage.get_thread("thr-mt-1")
                assert thr1_done is not None
                for key in (
                    "pending_confirmation",
                    "pending_candidates",
                    "pending_question",
                    "last_clarify_message",
                ):
                    self.assertNotIn(key, thr1_done["slot_state"])

                # 2) clarify(복수 후보) -> "첫 번째 걸로" -> resume_pending(HMM)
                asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="매출 알려줘",
                            thread_id="thr-mt-2",
                            profile="adaptive_crag",
                        )
                    )
                )
                r_first = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="첫 번째 걸로",
                            thread_id="thr-mt-2",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r_first.status, "sufficient")
                self.assertIsNotNone(r_first.query_notice)
                assert r_first.query_notice is not None
                self.assertEqual(r_first.query_notice.kind, "info")
                self.assertEqual(r_first.query_notice.resolved_label, "HMM")
                self.assertEqual(r_first.sources[0].document_id, "doc_hmm_1")

                # 3) 연쇄 clarify pending_question 보존 + 부정 정정("아니 LG전자로") Gatekeeper 1콜 vs 칩 클릭 0콜
                asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="2024년 실적 알려줘",
                            thread_id="thr-mt-3",
                            profile="adaptive_crag",
                        )
                    )
                )
                r_chain = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="아니 그거 말고",
                            thread_id="thr-mt-3",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r_chain.status, "clarify")
                thr3_chain = orch.storage.get_thread("thr-mt-3")
                assert thr3_chain is not None
                self.assertEqual(
                    thr3_chain["slot_state"].get("pending_question"), "2024년 실적 알려줘"
                )

                gk_before_corr = len(gk_calls)
                r_corr = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="아니 LG전자로",
                            thread_id="thr-mt-3",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(len(gk_calls), gk_before_corr + 1)
                self.assertEqual(r_corr.status, "sufficient")
                self.assertIsNotNone(r_corr.query_notice)
                assert r_corr.query_notice is not None
                self.assertEqual(r_corr.query_notice.kind, "info")
                self.assertEqual(r_corr.query_notice.resolved_label, "LG전자")
                self.assertEqual(r_corr.sources[0].document_id, "doc_lge_5")

                # 대조: 칩 클릭(단독 회사명)은 Gatekeeper 0콜
                asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="2024년 실적 알려줘",
                            thread_id="thr-mt-chip",
                            profile="adaptive_crag",
                        )
                    )
                )
                gk_before_chip = len(gk_calls)
                r_chip = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="LG전자",
                            thread_id="thr-mt-chip",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(len(gk_calls), gk_before_chip)
                self.assertEqual(r_chip.status, "sufficient")
                self.assertEqual(r_chip.sources[0].document_id, "doc_lge_5")

                # 4) 후단 H5 ambiguous_clarify -> pending_question 보강 + last_clarify_message 저장 -> 다음 턴 "어 맞아" 재현
                r_h5_clarify = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="반도체 실적 요약해줘",
                            thread_id="thr-mt-h5",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r_h5_clarify.status, "clarify")
                self.assertIn("SK하이닉스", r_h5_clarify.answer)
                thr_h5 = orch.storage.get_thread("thr-mt-h5")
                assert thr_h5 is not None
                self.assertEqual(
                    thr_h5["slot_state"].get("pending_question"), "반도체 실적 요약해줘"
                )
                self.assertEqual(
                    thr_h5["slot_state"].get("last_clarify_message"),
                    "SK하이닉스 공시를 말씀하신 건가요?",
                )

                gk_before_h5_yes = len(gk_calls)
                r_h5_yes = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="어 맞아",
                            thread_id="thr-mt-h5",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(len(gk_calls), gk_before_h5_yes + 1)
                self.assertEqual(gk_calls[-1]["pending_question"], "반도체 실적 요약해줘")
                self.assertEqual(
                    gk_calls[-1]["last_clarify_message"], "SK하이닉스 공시를 말씀하신 건가요?"
                )
                self.assertEqual(r_h5_yes.status, "sufficient")
                self.assertIsNotNone(r_h5_yes.query_notice)
                assert r_h5_yes.query_notice is not None
                self.assertEqual(r_h5_yes.query_notice.kind, "info")
                self.assertEqual(r_h5_yes.sources[0].document_id, "doc_skh_3")

                # 5) sanitize_slot_state_for_snapshot / record_bm25_turn_memory / update_multiturn_memory 정화 검증
                assert orch.overlay_engine is not None
                snap = orch.overlay_engine.snapshot
                sanitized_dead = sanitize_slot_state_for_snapshot(
                    {
                        "corpus_rev": snap.corpus_rev,
                        "pending_question": "매출 알려줘",
                        "pending_candidates": ["삭제기업A"],
                        "pending_confirmation": "삭제기업A",
                        "last_clarify_message": "삭제기업A를 말씀하신 건가요?",
                    },
                    snap,
                )
                self.assertNotIn("last_clarify_message", sanitized_dead)
                bm25_slot, _, _ = record_bm25_turn_memory(
                    slot_in={"last_clarify_message": "이전 되묻기", "pending_question": "매출"},
                    hist_in=[],
                    sum_in=[],
                    question="HMM 매출",
                    plan={"action": "search", "company": "HMM"},
                    contexts=[],
                    retrieved_ids=[],
                )
                self.assertNotIn("last_clarify_message", bm25_slot)
                chained_slot, _, _ = update_multiturn_memory(
                    slot_in={"pending_question": "2024년 매출 알려줘"},
                    hist_in=[],
                    sum_in=[],
                    question="아니 다른 거",
                    standalone_query="아니 다른 거",
                    plan={"action": "clarify", "candidates": ["HMM"]},
                    raw_status="clarify",
                    contexts=[],
                    retrieved_ids=[],
                    clarify_message="어느 기업을 조회할까요?",
                )
                self.assertEqual(chained_slot.get("pending_question"), "2024년 매출 알려줘")
                self.assertEqual(
                    chained_slot.get("last_clarify_message"), "어느 기업을 조회할까요?"
                )

                # 6) LLM 오류(ModelCallError) 턴은 직전 보류 슬롯을 오염시키지 않아야 한다.
                asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="매출 알려줘",
                            thread_id="thr-mt-err",
                            profile="adaptive_crag",
                        )
                    )
                )
                before_err_thread = orch.storage.get_thread("thr-mt-err")
                assert before_err_thread is not None
                before_err_slot = dict(before_err_thread["slot_state"])

                class _FailingLLM(DeterministicMockTutorLLM):
                    async def stream_chat(self, *args: Any, **kwargs: Any) -> Any:
                        raise ModelCallError("서버 오류", code="model_call_failed", status_code=500)
                        yield  # pragma: no cover

                orig_llm = orch.llm_client
                orch.llm_client = _FailingLLM()
                try:
                    r_err = asyncio.run(
                        orch.chat(
                            ChatRequest(
                                question="첫 번째 걸로",
                                thread_id="thr-mt-err",
                                profile="adaptive_crag",
                            )
                        )
                    )
                    self.assertEqual(r_err.status, "model_call_failed")
                finally:
                    orch.llm_client = orig_llm
                after_err_thread = orch.storage.get_thread("thr-mt-err")
                assert after_err_thread is not None
                self.assertEqual(after_err_thread["slot_state"], before_err_slot)
            finally:
                asyncio.run(orch.shutdown())

    def test_multiturn_three_turn_chain_answer_preview_and_inherited_query_notice(self) -> None:
        """3턴 연쇄 문맥 전달, sufficient 한정 answer_preview PII 마스킹·영속화, 비충족/오류/일상 턴 비오염, query_notice(inherited)를 검증한다."""
        from src.rag.crag.query_gatekeeper import QueryGatekeeperClient
        from src.service.infra.llm import LLMStreamChunk

        docs = [
            {
                "document_id": "doc_sec_rev",
                "text": (
                    "## 1. 연결 매출액\n"
                    "삼성전자의 2024년(제56기) 연결 매출액은 300조 8,709억원, "
                    "2023년(제55기)은 258조 9,355억원, 2022년(제54기)은 302조 2,314억원이다."
                ),
                "source_references": [
                    {"source_doc_id": 7001, "company": "삼성전자", "doc_type": "사업보고서"}
                ],
            },
            {
                "document_id": "doc_skh_rev",
                "text": "## 1. 연결 매출액\nSK하이닉스의 2024년 연결 매출액은 66조 1,930억원이다.",
                "source_references": [
                    {"source_doc_id": 7002, "company": "SK하이닉스", "doc_type": "사업보고서"}
                ],
            },
        ]

        with TemporaryDirectory() as tmp:
            gk_payloads: list[dict[str, Any]] = []
            h5_calls: list[dict[str, Any]] = []
            answer_queue: list[str] = [
                "**삼성전자** 2024년 매출은 300조 8,709억원입니다.\n문의: 010-9876-5432, ir@samsung.com",
                "삼성전자 2023년(전년도) 매출은 258조 9,355억원입니다.",
                "삼성전자 2022년(제54기) 매출은 302조 2,314억원입니다.",
                "SK하이닉스 2024년 매출은 66조 1,930억원입니다.",
            ]

            class _QueuedLLM(DeterministicMockTutorLLM):
                async def stream_chat(
                    self,
                    messages: list[dict[str, str]],
                    *,
                    thinking_mode: str | None = None,
                    generation_mode_hint: str | None = None,
                ) -> Any:
                    text = answer_queue.pop(0)
                    yield LLMStreamChunk(kind="delta", text=text)
                    yield LLMStreamChunk(
                        kind="usage", usage={"prompt_tokens": 10, "completion_tokens": 20}
                    )

            def _gk_transport(**kwargs: Any) -> tuple[str, dict[str, int]]:
                payload = json.loads(kwargs["input_text"])
                gk_payloads.append(payload)
                q = payload["question"]
                if q == "전년도는?":
                    out = {
                        "decision": "inherit_active",
                        "confidence": "high",
                        "company": "삼성전자",
                        "candidates": [],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": "삼성전자 전년도(2023년) 매출은?",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "동일 회사 상대 시점 후속 질의 문맥 복원",
                    }
                elif q == "그 전 해는?":
                    out = {
                        "decision": "inherit_active",
                        "confidence": "high",
                        "company": "삼성전자",
                        "candidates": [],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": "삼성전자 2022년 매출은?",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "3턴 연쇄 이전 연도 매출 복원",
                    }
                elif q == "그럼 SK하이닉스는?":
                    out = {
                        "decision": "inherit_active",
                        "confidence": "high",
                        "company": "SK하이닉스",
                        "candidates": [],
                        "matched_span": "SK하이닉스",
                        "unsupported_company_name": None,
                        "normalized_query": "SK하이닉스 매출은?",
                        "pending_question": None,
                        "user_message": None,
                        "reason": "타사 전환 후속 질의에 직전 지표(매출) 결합",
                    }
                else:
                    out = {
                        "decision": "clarify",
                        "confidence": "low",
                        "company": None,
                        "candidates": ["삼성전자", "SK하이닉스"],
                        "matched_span": None,
                        "unsupported_company_name": None,
                        "normalized_query": None,
                        "pending_question": q,
                        "user_message": "어느 발행사의 공시를 조회할까요?",
                        "reason": "발행사 미특정",
                    }
                return json.dumps(out, ensure_ascii=False), {
                    "input_tokens": 50,
                    "output_tokens": 25,
                    "reasoning_tokens": 0,
                }

            gk_client = QueryGatekeeperClient(
                model="gpt-5-nano",
                cache_dir=Path(tmp) / "gk_cache",
                transport=_gk_transport,
            )
            tool_client = self._make_h5_commit_client(h5_calls)
            settings = ServiceSettings.model_validate(
                {
                    "default_profile": "adaptive_crag",
                    "tutor_llm_provider": "mock",
                    "dense_backend": "kure",
                    "langfuse_enabled": False,
                    "runtime_dir": Path(tmp) / "runtime",
                    "rag_gatekeeper_enabled": True,
                }
            )
            orch = FinDartChatOrchestrator(
                settings,
                docs=docs,
                llm_client=_QueuedLLM(),
                tool_client=tool_client,
                gatekeeper_client=gk_client,
                dense_encoder=_MockDenseEncoder(),
                rag_cfg=_test_rag_cfg(),
            )
            orch.initialize()
            try:
                # 1턴: "삼성전자 매출은?" -> sufficient 완료 후 standalone_query + PII 마스킹된 answer_preview 영속화
                r1 = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="삼성전자 매출은?",
                            thread_id="thr-chain-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r1.status, "sufficient")
                t1 = orch.storage.get_thread("thr-chain-1")
                assert t1 is not None
                self.assertEqual(len(t1["turn_summaries"]), 1)
                self.assertEqual(t1["turn_summaries"][0]["standalone_query"], "삼성전자 매출은?")
                p1 = t1["turn_summaries"][0].get("answer_preview")
                self.assertIsNotNone(p1)
                assert isinstance(p1, str)
                self.assertIn("2024년", p1)
                self.assertNotIn("010-9876-5432", p1)
                self.assertNotIn("ir@samsung.com", p1)
                self.assertIn("[PHONE]", p1)
                self.assertIn("[EMAIL]", p1)
                self.assertNotIn("\n", p1)
                self.assertNotIn("**", p1)
                self.assertLessEqual(len(p1), 160)

                # 2턴: "전년도는?" -> Gatekeeper에 1턴 standalone_query·answer_preview 전달 + 투명 query_notice(inherited)
                r2 = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="전년도는?",
                            thread_id="thr-chain-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r2.status, "sufficient")
                self.assertEqual(len(gk_payloads), 1)
                self.assertEqual(
                    gk_payloads[0]["recent_turn_summaries"][0]["standalone_query"],
                    "삼성전자 매출은?",
                )
                self.assertEqual(gk_payloads[0]["recent_turn_summaries"][0]["answer_preview"], p1)
                self.assertIsNotNone(r2.query_notice)
                assert r2.query_notice is not None
                self.assertEqual(r2.query_notice.kind, "inherited")
                self.assertEqual(
                    r2.query_notice.text,
                    "이전 대화 맥락을 반영해 '삼성전자 전년도(2023년) 매출은?' 기준으로 조회했습니다.",
                )
                self.assertEqual(r2.query_notice.original_text, "전년도는?")
                self.assertEqual(r2.query_notice.resolved_label, "삼성전자")

                # 3턴: "그 전 해는?" -> 1·2턴 연쇄 standalone_query·answer_preview 모두 Gatekeeper에 전달
                r3 = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="그 전 해는?",
                            thread_id="thr-chain-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r3.status, "sufficient")
                self.assertEqual(len(gk_payloads), 2)
                self.assertEqual(len(gk_payloads[1]["recent_turn_summaries"]), 2)
                self.assertEqual(
                    gk_payloads[1]["recent_turn_summaries"][1]["standalone_query"],
                    "삼성전자 전년도(2023년) 매출은?",
                )
                self.assertIn("258조", gk_payloads[1]["recent_turn_summaries"][1]["answer_preview"])

                # 4턴: "그럼 SK하이닉스는?" -> 타사 전환 + 직전 지표 상속 투명 query_notice(inherited)
                r4 = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="그럼 SK하이닉스는?",
                            thread_id="thr-chain-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r4.status, "sufficient")
                self.assertIsNotNone(r4.query_notice)
                assert r4.query_notice is not None
                self.assertEqual(r4.query_notice.kind, "inherited")
                self.assertEqual(
                    r4.query_notice.text,
                    "이전 대화 맥락을 반영해 'SK하이닉스 매출은?' 기준으로 조회했습니다.",
                )
                self.assertEqual(r4.query_notice.original_text, "그럼 SK하이닉스는?")
                self.assertEqual(r4.query_notice.resolved_label, "SK하이닉스")

                # 5) 비충족·일상·되묻기·오류 턴에는 answer_preview를 기록하지 않는다.
                r_gen = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="안녕하세요",
                            thread_id="thr-chain-1",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r_gen.status, "general")
                t_after_gen = orch.storage.get_thread("thr-chain-1")
                assert t_after_gen is not None
                self.assertNotIn("answer_preview", t_after_gen["turn_summaries"][-1])

                r_clarify = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="매출 알려줘",
                            thread_id="thr-non-suff",
                            profile="adaptive_crag",
                        )
                    )
                )
                self.assertEqual(r_clarify.status, "clarify")
                t_clarify = orch.storage.get_thread("thr-non-suff")
                assert t_clarify is not None
                self.assertNotIn("answer_preview", t_clarify["turn_summaries"][-1])

                class _FailingLLM(DeterministicMockTutorLLM):
                    async def stream_chat(self, *args: Any, **kwargs: Any) -> Any:
                        raise ModelCallError("서버 오류", code="model_call_failed", status_code=500)
                        yield  # pragma: no cover

                orig_llm = orch.llm_client
                orch.llm_client = _FailingLLM()
                try:
                    r_err = asyncio.run(
                        orch.chat(
                            ChatRequest(
                                question="삼성전자 매출은?",
                                thread_id="thr-non-suff",
                                profile="adaptive_crag",
                            )
                        )
                    )
                    self.assertEqual(r_err.status, "model_call_failed")
                finally:
                    orch.llm_client = orig_llm
                t_after_err = orch.storage.get_thread("thr-non-suff")
                assert t_after_err is not None
                self.assertEqual(len(t_after_err["turn_summaries"]), 1)
                self.assertNotIn("answer_preview", t_after_err["turn_summaries"][-1])

                # evidence_insufficient 턴(bm25_top3 미매칭)에도 answer_preview 미부착
                r_insuff = asyncio.run(
                    orch.chat(
                        ChatRequest(
                            question="존재하지않는초희귀토큰xyz999",
                            thread_id="thr-non-suff",
                            profile="bm25_top3",
                        )
                    )
                )
                self.assertEqual(r_insuff.status, "evidence_insufficient")
                t_insuff = orch.storage.get_thread("thr-non-suff")
                assert t_insuff is not None
                self.assertNotIn("answer_preview", t_insuff["turn_summaries"][-1])

                # 취소(CancelledError) 턴도 turn_summaries에 answer_preview를 부착하지 않는다.
                summaries_before_cancel = list(t_insuff["turn_summaries"])

                class _CancellingLLM(DeterministicMockTutorLLM):
                    async def stream_chat(self, *args: Any, **kwargs: Any) -> Any:
                        yield LLMStreamChunk(kind="delta", text="부분 답변")
                        raise asyncio.CancelledError()

                orch.llm_client = _CancellingLLM()
                try:

                    async def _consume_until_cancel() -> None:
                        async for _ in orch.stream_chat(
                            ChatRequest(
                                question="삼성전자 매출은?",
                                thread_id="thr-non-suff",
                                profile="adaptive_crag",
                            )
                        ):
                            pass

                    with self.assertRaises(asyncio.CancelledError):
                        asyncio.run(_consume_until_cancel())
                finally:
                    orch.llm_client = orig_llm
                t_after_cancel = orch.storage.get_thread("thr-non-suff")
                assert t_after_cancel is not None
                self.assertEqual(t_after_cancel["turn_summaries"], summaries_before_cancel)
            finally:
                asyncio.run(orch.shutdown())


if __name__ == "__main__":
    unittest.main()
