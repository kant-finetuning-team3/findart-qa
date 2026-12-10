"""승격된 공용 H5 Precision-Span (v6+v7) CRAG 코어 단위 회귀 테스트."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import numpy as np

from src.rag.crag import (
    DenseEncoder,
    DocCandidate,
    DocumentSemanticTag,
    HybridContextualRetriever,
    PrecisionSpanWorkflow,
    PrecisionToolClient,
    SemanticStructureDB,
    SemanticTagger,
    StructureCatalog,
    TableSemanticTag,
    assemble_line_span_excerpt,
    assemble_multidoc_payload,
    assemble_precision_payload,
    assemble_small_to_big_excerpt,
    build_precision_tool_schemas,
    classify_general_utterance,
    deterministic_fallback_tag,
    route_query,
)


def _sample_docs() -> list[dict]:
    """H5 Precision-Span 검증용 합성 공시 문서 목록을 반환한다."""
    hmm_text = "\n".join(
        [
            "## 1. 사업부문별 매출액",
            "(단위 : 백만원, %)",
            "| 사업부문 | 당기 매출액 | 당기 비중 | 전기 매출액 |",
            "| --- | ---: | ---: | ---: |",
            "| 컨테이너 | 10,147,727 | 86.73 | 6,964,576 |",
            "| 벌크 | 1,337,434 | 11.43 | 1,243,093 |",
            "| 기타(*) | 215,063 | 1.84 | 193,300 |",
            "| 합계 | 11,700,224 | 100.00 | 8,400,969 |",
            "(*) 터미널운영사업 및 임대사업 포함",
            "## 2. 기타 무관한 장문 설명",
            "이 문단은 선박 연료유 가격 변동과 무관한 일반 관리 규정 안내입니다." * 10,
        ]
    )
    other_text = "\n".join(
        [
            "## 1. 타사 실적",
            "(단위 : 억원)",
            "| 구분 | 2024년 |",
            "| --- | ---: |",
            "| 반도체 | 300,000 |",
        ]
    )
    return [
        {
            "document_id": "doc_hmm",
            "text": hmm_text,
            "source_references": [
                {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_other",
            "text": other_text,
            "source_references": [
                {"source_doc_id": 5001, "company": "삼성전자", "doc_type": "사업보고서"}
            ],
        },
    ]


class _FakeDenseEncoder:
    """외부 네트워크 없이 DenseEncoder 프로토콜을 만족하는 결정론적 테스트 인코더."""

    model_name = "fake-dense"
    dimensions = 8
    dtype = "float32"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(8, dtype=np.float32)
        if "기타" in text or "컨테이너" in text or "HMM" in text:
            vec[0] = 1.0
        if "반도체" in text or "삼성전자" in text:
            vec[1] = 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[2] = 1.0
        return vec / np.linalg.norm(vec)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 목록을 정규화된 2차원 float32 행렬로 변환한다."""
        return np.vstack([self._embed(t) for t in texts]).astype(np.float32, copy=False)

    def encode_query(self, query: str) -> np.ndarray:
        """단일 질의를 정규화된 1차원 float32 벡터로 변환한다."""
        return self._embed(query)


class H5PrecisionCragTest(unittest.TestCase):
    """공용 src/rag/crag H5 Precision-Span (v6+v7) 승격 계약을 검증한다."""

    def _build_env(self, tmp_dir: Path):
        docs = _sample_docs()
        catalog = StructureCatalog(docs)
        tags = {
            "doc_hmm": (
                DocumentSemanticTag(
                    doc_summary="HMM 사업부문별 당기·전기 매출액 및 비중 현황",
                    periods=["2024", "당기", "전기"],
                    scopes=["연결"],
                    entities=["컨테이너", "벌크", "기타", "터미널운영"],
                    table_tags=[
                        TableSemanticTag(
                            table_id=0,
                            table_summary="사업부문별 당기·전기 매출액 및 비중(백만원)",
                        )
                    ],
                ),
                "llm",
            ),
            "doc_other": (deterministic_fallback_tag(catalog.filings[1]), "fallback"),
        }
        sem_db = SemanticStructureDB(catalog, tags)
        cfg = {
            "dense": {
                "backend": "kure",
                "model": "fake-dense",
                "revision": "1",
                "dimensions": 8,
                "max_tokens": 512,
                "batch_size": 4,
            },
            "chunking": {"block_lines": 6, "stride": 3},
            "retrieval": {
                "bm25_k1": 1.2,
                "bm25_b": 0.9,
                "branch_depth": 10,
                "rrf_constant": 60,
                "bm25_weight": 0.5,
                "dense_weight": 0.5,
                "top_k": 5,
            },
            "resolution": {
                "min_similarity": 0.65,
                "min_margin": 0.15,
                "adjacent_key_cost": 0.45,
            },
        }
        enc = _FakeDenseEncoder()
        self.assertIsInstance(enc, DenseEncoder)
        retriever = HybridContextualRetriever(
            catalog,
            cfg,
            chunk_strategy="blocks",
            vector_cache_dir=tmp_dir / "vectors",
            use_dense=True,
            dense_encoder=enc,
            sem_db=sem_db,
        )
        return catalog, sem_db, retriever, cfg

    def test_h5_public_exports_present(self):
        """H5 공개 심볼이 src.rag.crag에서 모두 export되어야 한다."""
        import src.rag.crag as crag_pkg

        for sym in (
            "PrecisionSpanWorkflow",
            "PrecisionToolClient",
            "PrecisionToolExecutor",
            "SemanticStructureDB",
            "SemanticTagger",
            "assemble_line_span_excerpt",
            "assemble_precision_payload",
            "build_dense_encoder",
        ):
            self.assertIn(sym, crag_pkg.__all__)
            self.assertTrue(hasattr(crag_pkg, sym))

    def test_long_range_inherited_unit_line_and_scope_lines_preserved_in_excerpt(self):
        """표 직전 5줄 바깥 단위줄(inherited_unit_line)과 문서 상단 연결/별도 기준줄(scope_lines)이 자동 상속되어야 한다."""
        doc_text = "\n".join(
            [
                "## 1. 요약 연결재무제표 현황",
                "(단위 : 백만원)",
                "당사는 글로벌 사업 확장으로 매출이 성장하였습니다.",
                "## 가. 부문별 주요 실적",
                "아래는 당기 부문별 세부 현황입니다.",
                "매출은 국내 및 해외 법인 합산으로 집계되었습니다.",
                "세부 사업 부문 구성은 전년과 동일합니다.",
                "특이 사항은 주석을 참고하시기 바랍니다.",
                "| 부문 | 제56기 | 제55기 |",
                "| --- | --- | --- |",
                "| 반도체 | 12,340 | 10,120 |",
                "| 가전 | 5,670 | 5,400 |",
            ]
        )
        catalog = StructureCatalog(
            [
                {
                    "document_id": "doc_unit_inherit",
                    "text": doc_text,
                    "source_references": [
                        {"source_doc_id": 77, "company": "삼성전자", "doc_type": "사업보고서"}
                    ],
                }
            ]
        )
        filing = catalog.filings_by_id["doc_unit_inherit"]
        self.assertEqual(len(filing.tables), 1)
        # 직전 5줄 바깥의 공통 단위줄이 unit_line을 덮어쓰지 않고 inherited_unit_line으로 상속되어야 한다.
        self.assertIsNone(filing.tables[0].unit_line)
        self.assertEqual(filing.tables[0].inherited_unit_line, 1)
        self.assertIn(0, filing.scope_lines)
        self.assertIn(1, filing.doc_unit_lines)
        # 동일 마크다운 '##' 헤더여도 한국어 번호 위계(1. < 가.)로 상위·하위 조상 경로가 유지되어야 한다.
        self.assertEqual(filing.line_section_ancestors[10], (0, 3))

        excerpt, _ = assemble_line_span_excerpt(
            filing,
            [[9, 12]],
            "삼성전자 반도체 제56기 매출은?",
            max_chars=1200,
            span_policy="balanced",
        )
        self.assertIn("(단위 : 백만원)", excerpt)
        self.assertIn("연결재무제표", excerpt)

    def test_routing_avoids_process_node_false_positive_and_retriever_exposes_raw_scores(self):
        """공정어(1bnm 등) 오탐 방지 및 DocCandidate 원시 bm25_score/dense_score 노출을 검증한다."""
        with TemporaryDirectory() as tmp:
            catalog, _, retriever, cfg = self._build_env(Path(tmp))
            plan = route_query(
                "1bnm LPDDR5X의 동작 속도와 전력 효율은?",
                {},
                catalog,
                cfg,
                mode="batch_eval",
            )
            self.assertIsNone(plan.get("company"))

            sr = retriever.search("HMM 2024년 컨테이너 매출액", top_k=3)
            self.assertTrue(sr["candidates"])
            c0 = sr["candidates"][0]
            self.assertGreater(c0.bm25_score, 0.0)
            self.assertGreater(c0.dense_score, 0.0)

    def test_assembler_scattered_table_row_harvest_and_single_doc_rollover_cap(self):
        """대형 표 분산 일치 행 수확과 1~2문서 축소 시 7,000자 캡 롤오버를 검증한다."""
        rows = ["| 번호 | 항목 | 설명 |", "| --- | --- | --- |"]
        for i in range(1, 45):
            if i == 2:
                rows.append("| 2 | SRS 3.0 개선 | 제81기 전방 충돌 방지 및 운전 편의성 향상 |")
            elif i == 42:
                rows.append("| 42 | LFA 2 개선 | 제80기 차선 유지 보조 및 횡방향 제어 성능 향상 |")
            else:
                rows.append(f"| {i} | 일반항목{i} | " + ("일반공정관리내용" * 15) + " |")
        doc_text = "\n".join(rows)
        catalog = StructureCatalog(
            [
                {
                    "document_id": "doc_kia",
                    "text": doc_text,
                    "source_references": [
                        {"source_doc_id": 10, "company": "기아", "doc_type": "사업보고서"}
                    ],
                }
            ]
        )
        filing = catalog.filings_by_id["doc_kia"]
        ex, _ = assemble_small_to_big_excerpt(
            filing,
            "제81기 SRS 3.0과 제80기 LFA 2 개선 사항 비교",
            [],
            max_chars=2400,
        )
        self.assertIn("SRS 3.0 개선", ex)
        self.assertIn("LFA 2 개선", ex)

        cand = DocCandidate(
            doc_idx=0,
            document_id="doc_kia",
            rrf_score=1.0,
            bm25_rank=1,
            dense_rank=1,
            top_chunks=[],
            source_references=[{"source_doc_id": 10, "company": "기아", "doc_type": "사업보고서"}],
        )
        payload = assemble_multidoc_payload(
            [cand],
            catalog,
            "SRS 3.0과 LFA 2 비교",
            top_n=3,
            total_budget=10800,
            max_doc_chars=5200,
        )
        self.assertIn("LFA 2 개선", payload["contexts"][0]["text"])
        self.assertGreater(len(payload["contexts"][0]["excerpt"]), 5200)

    def test_service_abstain_gate_blocks_insufficient_without_affecting_batch_eval(self):
        """service+abstain_on_insufficient=True 시 status='abstain'·contexts=[] 단락, batch_eval 미차단을 검증한다."""
        with TemporaryDirectory() as tmp:
            _, sem_db, retriever, cfg = self._build_env(Path(tmp))

            def insuff_transport(*, history, reasoning_effort, force_commit, tools):
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_insuff",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [],
                                    "confidence": "low",
                                    "sufficiency": "insufficient",
                                    "generation_mode": "p0lock",
                                    "clarify_message": None,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    {"input_tokens": 100, "output_tokens": 20, "reasoning_tokens": 0},
                )

            wf = PrecisionSpanWorkflow(
                sem_db,
                retriever,
                cfg,
                tool_client=PrecisionToolClient(transport=insuff_transport),
            )

            # 1) service 모드(기본 abstain_on_insufficient=True) -> 단락 기권
            out_svc = wf.run_question(
                "HMM 2030년 우주선 매출은 얼마인가?",
                mode="service",
                run_options={
                    "effort": "low",
                    "max_steps": 2,
                    "span_policy": "balanced",
                    "abstain_on_insufficient": True,
                },
            )
            self.assertEqual(out_svc["status"], "abstain")
            self.assertEqual(out_svc["final_payload"]["contexts"], [])
            self.assertTrue(out_svc["final_payload"].get("clarify_message"))
            self.assertTrue(out_svc["telemetry"].get("abstained"))

            # 2) batch_eval 모드 -> 기존 폴백 경로 미차단
            out_batch = wf.run_question(
                "HMM 2024년 해운 매출액은?",
                mode="batch_eval",
                run_options={"effort": "low", "max_steps": 2, "span_policy": "balanced"},
            )
            self.assertEqual(out_batch["status"], "ok")
            self.assertTrue(out_batch["final_payload"]["contexts"])

    def test_precision_workflow_fast_path_and_multistep_tool_loop(self):
        """PrecisionSpanWorkflow의 Fast-Path 1스텝 및 read_lines+query_struct_db 다단계 루프를 검증한다."""
        with TemporaryDirectory() as tmp:
            _, sem_db, retriever, cfg = self._build_env(Path(tmp))
            step_counter = {"n": 0}

            def multistep_transport(*, history, reasoning_effort, force_commit, tools):
                step_counter["n"] += 1
                if step_counter["n"] == 1:
                    return (
                        [
                            {
                                "type": "function_call",
                                "call_id": "r1",
                                "name": "read_lines",
                                "arguments": json.dumps(
                                    {"doc_id": "doc_hmm", "start_line": 1, "end_line": 9}
                                ),
                            },
                            {
                                "type": "function_call",
                                "call_id": "q1",
                                "name": "query_struct_db",
                                "arguments": json.dumps(
                                    {
                                        "company": "HMM",
                                        "period": None,
                                        "keyword": "터미널운영",
                                        "doc_ids": None,
                                    }
                                ),
                            },
                        ],
                        {"input_tokens": 400, "output_tokens": 50, "reasoning_tokens": 0},
                    )
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "c2",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": "doc_hmm",
                                            "line_ranges": [{"start_line": 7, "end_line": 9}],
                                            "reason": "기타·합계·각주 확인",
                                        }
                                    ],
                                    "confidence": "high",
                                    "sufficiency": "sufficient",
                                    "generation_mode": "b512g",
                                    "clarify_message": None,
                                }
                            ),
                        }
                    ],
                    {"input_tokens": 700, "output_tokens": 60, "reasoning_tokens": 15},
                )

            wf = PrecisionSpanWorkflow(
                sem_db,
                retriever,
                cfg,
                tool_client=PrecisionToolClient(transport=multistep_transport),
            )
            out = wf.run_question(
                "HMM 전기 기타 매출 비중 계산해줘",
                mode="service",
                run_options={"effort": "tiered", "max_steps": 3, "span_policy": "ultra_tight"},
            )
            self.assertEqual(out["status"], "ok")
            self.assertEqual(out["generation_mode"], "b512g")
            self.assertEqual(out["telemetry"]["steps"], 2)
            self.assertEqual(out["telemetry"]["tools_used"], ["read_lines", "query_struct_db"])
            self.assertEqual(len(out["final_payload"]["contexts"]), 1)
            ctx_text = out["final_payload"]["contexts"][0]["text"]
            self.assertIn("터미널운영사업", ctx_text)
            self.assertNotIn("선박 연료유", ctx_text)

    def test_precision_client_and_semantic_tagger_loopback_hygiene(self):
        """PrecisionToolClient와 SemanticTagger는 루프백 base_url에서 trust_env=False httpx.Client를 주입해야 한다."""
        captured: list[dict] = []

        class _FakeOpenAI:
            def __init__(self, **kwargs):
                captured.append(dict(kwargs))

        real_httpx_client = httpx.Client
        with (
            patch("openai.OpenAI", side_effect=_FakeOpenAI),
            patch("httpx.Client", wraps=real_httpx_client),
        ):
            # 루프백 base_url 지정 시 trust_env=False httpx.Client가 주입되어야 한다.
            c_loop = PrecisionToolClient(api_key="sk-test", base_url="http://127.0.0.1:8000/v1")
            c_loop._get_client()
            http_c1 = captured[-1].get("http_client")
            self.assertIsNotNone(http_c1)
            self.assertFalse(getattr(http_c1, "_trust_env", True))
            http_c1.close()

            tagger_loop = SemanticTagger(api_key="sk-test", base_url="http://localhost:8000/v1")
            tagger_loop._get_client()
            http_c2 = captured[-1].get("http_client")
            self.assertIsNotNone(http_c2)
            self.assertFalse(getattr(http_c2, "_trust_env", True))
            http_c2.close()

    def test_assemble_precision_payload_high_confidence_keeps_single_doc(self):
        """high 확신도 단일 회사 질문은 타사 후보 노이즈를 제거하고 1개 문서만 유지해야 한다."""
        with TemporaryDirectory() as tmp:
            catalog, _, _, _ = self._build_env(Path(tmp))
            payload = assemble_precision_payload(
                [
                    {"doc_id": "doc_hmm", "line_ranges": [[7, 7]], "reason": "정답"},
                    {"doc_id": "doc_other", "line_ranges": [[5, 5]], "reason": "타사"},
                ],
                catalog,
                "HMM 전기 기타 매출 비중은?",
                confidence="high",
            )
            self.assertEqual(len(payload["contexts"]), 1)
            self.assertEqual(payload["contexts"][0]["document_id"], "doc_hmm")

    def test_service_general_utterance_routing_guards_and_pending_confirmation(self):
        """service 모드 순수 인사·감사·도움말 단락, 도메인 복합 질의 통과, pending_confirmation 우선을 검증한다."""
        with TemporaryDirectory() as tmp:
            catalog, sem_db, retriever, cfg = self._build_env(Path(tmp))

            # 1) 순수 인사·감사·도움말은 service 모드에서만 action='general' 단락
            for utterance, expected_kind in (
                ("안녕하세요", "greeting"),
                ("감사합니다!", "thanks"),
                ("뭐 할 수 있어?", "help"),
                ("사용법 알려줘", "help"),
            ):
                classified = classify_general_utterance(utterance, catalog)
                self.assertIsNotNone(classified, f"일반 발화 분류 누락: {utterance}")
                assert classified is not None
                self.assertEqual(classified[0], expected_kind)
                self.assertTrue(classified[1].strip())

                plan = route_query(utterance, {}, catalog, cfg, mode="service")
                self.assertEqual(plan["action"], "general")
                self.assertTrue(plan.get("reason"))

            # 2) 발행사·검증 약칭·6자리 종목코드·공시유형·재무 키워드 동반 복합 질의는 절대 단락 금지
            for domain_query in (
                "안녕하세요 HMM 매출액 알려줘",
                "안녕, 삼전 배당 알려줘",
                "안녕하세요 005930 실적 알려줘",
                "고마워요, 사업보고서도 확인해줘",
                "안녕하세요 당기 영업이익 얼마예요?",
            ):
                self.assertIsNone(
                    classify_general_utterance(domain_query, catalog),
                    f"도메인 질의가 일반 발화로 오분류됨: {domain_query}",
                )
                plan = route_query(domain_query, {}, catalog, cfg, mode="service")
                self.assertNotEqual(plan["action"], "general")

            # 3) pending_confirmation 확인 응답은 단락하지 않고 confirm 경로 우선 유지
            for reply in ("네", "맞아요"):
                self.assertIsNone(
                    classify_general_utterance(reply, catalog, has_pending_confirmation=True)
                )
                plan = route_query(
                    reply,
                    {"pending_confirmation": "HMM"},
                    catalog,
                    cfg,
                    mode="service",
                )
                self.assertEqual(plan["action"], "confirm")
                self.assertEqual(plan["company"], "HMM")

            # 4) PrecisionSpanWorkflow에서 순수 인사는 Luna 호출 없이 즉시 general 단락
            called = {"n": 0}

            def _should_not_call(*, history, reasoning_effort, force_commit, tools):
                called["n"] += 1
                raise AssertionError("순수 일상 발화에서 Luna가 호출되면 안 됩니다.")

            wf = PrecisionSpanWorkflow(
                sem_db,
                retriever,
                cfg,
                tool_client=PrecisionToolClient(transport=_should_not_call),
            )
            out = wf.run_question("안녕하세요", mode="service")
            self.assertEqual(out["status"], "general")
            self.assertEqual(out["final_payload"]["contexts"], [])
            self.assertTrue(out["final_payload"].get("clarify_message"))
            self.assertEqual(called["n"], 0)
            self.assertEqual(out["telemetry"]["luna_calls"], 0)

    def test_service_luna_out_of_scope_short_circuit_and_batch_eval_invariance(self):
        """service 모드 Luna out_of_scope 단락과 batch_eval 스키마·캐시·동작 불변성을 검증한다."""
        # 1) 도구 스키마 불변성 검증
        base_schemas = build_precision_tool_schemas()
        explicit_false_schemas = build_precision_tool_schemas(include_out_of_scope=False)
        svc_schemas = build_precision_tool_schemas(include_out_of_scope=True)

        self.assertEqual(
            json.dumps(base_schemas, ensure_ascii=False, sort_keys=True),
            json.dumps(explicit_false_schemas, ensure_ascii=False, sort_keys=True),
        )
        base_commit = next(t for t in base_schemas if t["name"] == "commit_evidence")
        svc_commit = next(t for t in svc_schemas if t["name"] == "commit_evidence")
        self.assertEqual(
            base_commit["parameters"]["properties"]["sufficiency"]["enum"],
            ["sufficient", "partial", "insufficient", "ambiguous_clarify"],
        )
        self.assertEqual(
            svc_commit["parameters"]["properties"]["sufficiency"]["enum"],
            ["sufficient", "partial", "insufficient", "ambiguous_clarify", "out_of_scope"],
        )

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            catalog, sem_db, retriever, cfg = self._build_env(tmp_path)

            # 2) batch_eval 모드에서는 순수 인사도 general 단락 금지
            batch_plan = route_query("안녕하세요", {}, catalog, cfg, mode="batch_eval")
            self.assertNotEqual(batch_plan["action"], "general")

            # 3) service 모드에서는 out_of_scope 도구 스키마 전달 + status='general' 단락
            seen_enums: list[list[str]] = []

            def _oos_transport(*, history, reasoning_effort, force_commit, tools):
                commit_tool = next(t for t in tools if t["name"] == "commit_evidence")
                seen_enums.append(
                    list(commit_tool["parameters"]["properties"]["sufficiency"]["enum"])
                )
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_oos",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [],
                                    "confidence": "high",
                                    "sufficiency": "out_of_scope",
                                    "generation_mode": "p0lock",
                                    "clarify_message": "저는 기업공시 분석 도우미입니다. 궁금한 기업 공시를 물어봐 주세요.",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    {"input_tokens": 90, "output_tokens": 25, "reasoning_tokens": 0},
                )

            cache_dir = tmp_path / "prec_cache"
            client = PrecisionToolClient(cache_dir=cache_dir, transport=_oos_transport)
            wf = PrecisionSpanWorkflow(sem_db, retriever, cfg, tool_client=client)

            out_svc = wf.run_question(
                "오늘 점심 메뉴 뭐 먹을까?",
                mode="service",
                run_options={"effort": "low", "max_steps": 2},
            )
            self.assertEqual(out_svc["status"], "general")
            self.assertEqual(out_svc["final_payload"]["contexts"], [])
            self.assertIn("기업공시 분석 도우미", out_svc["final_payload"]["clarify_message"])
            self.assertIn("out_of_scope", seen_enums[-1])

            # 4) batch_eval 모드는 prec-v2 캐시·기본 4종 스키마 불변 및 out_of_scope 미단락
            out_batch = wf.run_question(
                "오늘 점심 메뉴 뭐 먹을까?",
                mode="batch_eval",
                run_options={"effort": "low", "max_steps": 2},
            )
            self.assertEqual(out_batch["status"], "ok")
            self.assertNotIn("out_of_scope", seen_enums[-1])

            # 5) 동일 history로 service_mode=False vs True 호출 시 캐시 파일이 분리되어야 한다.
            sample_history = [{"role": "user", "content": "cache-isolation-check"}]
            client.call_step(
                history=sample_history,
                reasoning_effort="none",
                service_mode=False,
            )
            files_after_batch = set(cache_dir.glob("*.json"))
            client.call_step(
                history=sample_history,
                reasoning_effort="none",
                service_mode=True,
            )
            files_after_service = set(cache_dir.glob("*.json"))
            self.assertEqual(len(files_after_service - files_after_batch), 1)

    def test_luna_fallback_logs_secret_masked_warning_and_preserves_fallback(self):
        """Luna API 호출 예외 폴백 시 인증 토큰 패턴이 마스킹된 logger.warning이 기록되어야 한다."""
        with TemporaryDirectory() as tmp:
            _, sem_db, retriever, cfg = self._build_env(Path(tmp))

            def _failing_transport(*, history, reasoning_effort, force_commit, tools):
                raise RuntimeError(
                    "AuthenticationError: invalid sk-proj-topsecret999111 "
                    "and Bearer bearer_secret_token_888 and hf_secret_token_777"
                )

            wf = PrecisionSpanWorkflow(
                sem_db,
                retriever,
                cfg,
                tool_client=PrecisionToolClient(transport=_failing_transport),
            )
            with self.assertLogs("src.rag.crag.precision_graph", level="WARNING") as cm:
                out = wf.run_question(
                    "HMM 당기 매출액은?",
                    mode="service",
                    run_options={"effort": "low", "max_steps": 2},
                )

            self.assertTrue(out["fallback_triggered"])
            self.assertEqual(out["status"], "ok")
            self.assertTrue(out["final_payload"]["contexts"])
            joined_logs = "\n".join(cm.output)
            self.assertIn("RuntimeError", joined_logs)
            self.assertIn("<REDACTED>", joined_logs)
            self.assertNotIn("sk-proj-topsecret999111", joined_logs)
            self.assertNotIn("bearer_secret_token_888", joined_logs)
            self.assertNotIn("hf_secret_token_777", joined_logs)

    def test_service_mode_multidoc_p0_alignment_and_high_confidence_single_doc_preservation(
        self,
    ) -> None:
        """service 모드 멀티문서 P0 정렬과 확정 회사 high 단일 문서 보존, batch_eval 불변성을 검증한다."""
        sk_income = "\n".join(
            [
                "## 1. 연결포괄손익계산서",
                "(단위: 백만원)",
                "| 과목 | 제77기 | 제76기 |",
                "| --- | ---: | ---: |",
                "| 매출액 | 66,192,960 | 32,765,719 |",
                "| 영업이익 | 23,467,319 | -7,730,313 |",
            ]
        )
        sk_biz = "\n".join(
            [
                "## 1. 주요 제품 등의 현황",
                "SK하이닉스 매출 및 주요 제품 매출액 현황입니다.",
                "| 사업부문 | 매출액 |",
                "| --- | ---: |",
                "| 반도체 | 66,192,960 |",
            ]
        )
        docs = [
            {
                "document_id": "doc_sk_biz",
                "text": sk_biz,
                "source_references": [
                    {"source_doc_id": 101, "company": "SK하이닉스", "doc_type": "사업보고서"}
                ],
            },
            {
                "document_id": "doc_sk_income",
                "text": sk_income,
                "source_references": [
                    {
                        "source_doc_id": 102,
                        "company": "SK하이닉스",
                        "doc_type": "주주총회소집공고",
                    }
                ],
            },
        ]
        with TemporaryDirectory() as tmp:
            catalog = StructureCatalog(docs)
            tags = {
                f.document_id: (deterministic_fallback_tag(f), "fallback") for f in catalog.filings
            }
            sem_db = SemanticStructureDB(catalog, tags)
            cfg = {
                "dense": {"backend": "none", "model": "fake-dense", "dimensions": 8},
                "chunking": {"block_lines": 6, "stride": 3},
                "retrieval": {
                    "bm25_k1": 1.2,
                    "bm25_b": 0.9,
                    "branch_depth": 10,
                    "rrf_constant": 60,
                    "bm25_weight": 0.5,
                    "dense_weight": 0.5,
                    "top_k": 5,
                },
                "resolution": {
                    "min_similarity": 0.65,
                    "min_margin": 0.15,
                    "adjacent_key_cost": 0.45,
                },
            }
            retriever = HybridContextualRetriever(
                catalog,
                cfg,
                chunk_strategy="blocks",
                vector_cache_dir=Path(tmp) / "vectors",
                use_dense=False,
                sem_db=sem_db,
            )

            # 1) assemble_precision_payload / assemble_multidoc_payload의 service_mode 분기 검증
            evs = [
                {"doc_id": "doc_sk_income", "line_ranges": [[1, 6]], "reason": "손익계산서"},
                {"doc_id": "doc_sk_biz", "line_ranges": [[1, 5]], "reason": "사업보고서"},
            ]
            batch_prec = assemble_precision_payload(
                evs, catalog, "SK하이닉스 매출 알려줘", confidence="medium", service_mode=False
            )
            svc_prec = assemble_precision_payload(
                evs, catalog, "SK하이닉스 매출 알려줘", confidence="medium", service_mode=True
            )
            self.assertIn("후보 공시 근거들입니다", batch_prec["messages"][1]["content"])
            self.assertEqual(batch_prec["context_sha256"], svc_prec["context_sha256"])
            svc_user = svc_prec["messages"][1]["content"]
            self.assertTrue(svc_user.startswith("문서 제목: "))
            self.assertIn("\n\n본문:\n[문서 1] ", svc_user)
            self.assertIn("\n\n질문: SK하이닉스 매출 알려줘", svc_user)
            self.assertNotIn("후보 공시", svc_user)
            self.assertNotIn("대상 회사·항목", svc_user)

            sr = retriever.search("SK하이닉스 매출 알려줘", company="SK하이닉스", top_k=5)
            batch_multi = assemble_multidoc_payload(
                sr["candidates"], catalog, "SK하이닉스 매출 알려줘", top_n=2, service_mode=False
            )
            svc_multi = assemble_multidoc_payload(
                sr["candidates"], catalog, "SK하이닉스 매출 알려줘", top_n=2, service_mode=True
            )
            self.assertIn("후보 공시 문서들입니다", batch_multi["messages"][1]["content"])
            self.assertEqual(batch_multi["context_sha256"], svc_multi["context_sha256"])
            self.assertNotIn("후보 공시", svc_multi["messages"][1]["content"])
            self.assertIn("\n\n본문:\n[문서 1] ", svc_multi["messages"][1]["content"])

            # 2) 검색 1위(doc_sk_biz)와 다른 문서(doc_sk_income)를 Luna가 high+sufficient+line_ranges로 확정
            #    -> service 모드는 단일 P0 문맥 보존, batch_eval 모드는 기존 2문서 balanced 보강 불변 유지
            def _pick_second_high(*, history, reasoning_effort, force_commit, tools):
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "c_high",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": "doc_sk_income",
                                            "line_ranges": [{"start_line": 1, "end_line": 6}],
                                            "reason": "연결포괄손익계산서 매출액 확인",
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

            wf = PrecisionSpanWorkflow(
                sem_db,
                retriever,
                cfg,
                tool_client=PrecisionToolClient(transport=_pick_second_high),
            )
            out_svc = wf.run_question(
                "SK하이닉스 매출 알려줘",
                mode="service",
                run_options={"effort": "low", "max_steps": 2, "span_policy": "balanced"},
            )
            self.assertEqual(len(out_svc["final_payload"]["contexts"]), 1)
            self.assertEqual(
                out_svc["final_payload"]["contexts"][0]["document_id"], "doc_sk_income"
            )
            self.assertIn("\n\n본문:\n", out_svc["final_payload"]["messages"][1]["content"])

            # batch_eval 모드는 기존 balanced 보조 후보 2문서 동작을 그대로 유지한다.
            out_batch = wf.run_question(
                "SK하이닉스 매출 알려줘",
                mode="batch_eval",
                run_options={"effort": "low", "max_steps": 2, "span_policy": "balanced"},
            )
            self.assertEqual(len(out_batch["final_payload"]["contexts"]), 2)
            self.assertIn(
                "후보 공시 근거들입니다", out_batch["final_payload"]["messages"][1]["content"]
            )

            # service 모드라도 confidence='medium'이면 보조 후보를 유지하고 P0 정렬 멀티문서 포맷을 쓴다.
            def _pick_second_medium(*, history, reasoning_effort, force_commit, tools):
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "c_med",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": "doc_sk_income",
                                            "line_ranges": [{"start_line": 1, "end_line": 6}],
                                            "reason": "후보 확인",
                                        }
                                    ],
                                    "confidence": "medium",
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

            wf_med = PrecisionSpanWorkflow(
                sem_db,
                retriever,
                cfg,
                tool_client=PrecisionToolClient(transport=_pick_second_medium),
            )
            out_svc_med = wf_med.run_question(
                "SK하이닉스 매출 알려줘",
                mode="service",
                run_options={"effort": "low", "max_steps": 2, "span_policy": "balanced"},
            )
            self.assertEqual(len(out_svc_med["final_payload"]["contexts"]), 2)
            med_user = out_svc_med["final_payload"]["messages"][1]["content"]
            self.assertIn("\n\n본문:\n[문서 1] ", med_user)
            self.assertNotIn("후보 공시", med_user)


if __name__ == "__main__":
    unittest.main()
