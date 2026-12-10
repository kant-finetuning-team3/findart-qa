"""Phase 1~2(semantic_indexer·span_assembler·tools_v2·precision_graph) 단위 회귀 테스트."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import unittest

import numpy as np

from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.precision_graph import (
    PrecisionSpanWorkflow,
    PrecisionToolClient,
)
from experimentals.u_10o0o.rag.adaptive_crag.run_sft_endpoint_eval import (
    call_chat_endpoint,
)
from experimentals.u_10o0o.rag.adaptive_crag.semantic_indexer import (
    DocumentSemanticTag,
    SemanticStructureDB,
    TableSemanticTag,
    deterministic_fallback_tag,
)
from experimentals.u_10o0o.rag.adaptive_crag.span_assembler import (
    assemble_line_span_excerpt,
    assemble_precision_payload,
)
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import StructureCatalog


def _docs() -> list[dict]:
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


class _FakeEnc:
    """테스트용 결정론적 인코더."""

    dtype = "float32"

    def _v(self, text: str) -> np.ndarray:
        v = np.zeros(8, dtype=np.float32)
        if "기타" in text or "컨테이너" in text or "HMM" in text:
            v[0] = 1.0
        if "반도체" in text or "삼성전자" in text:
            v[1] = 1.0
        if float(np.linalg.norm(v)) == 0.0:
            v[2] = 1.0
        return v / np.linalg.norm(v)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._v(t) for t in texts])

    def encode_query(self, query: str) -> np.ndarray:
        return self._v(query)


class PrecisionSpanTest(unittest.TestCase):
    def _build_env(self):
        docs = _docs()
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
                "model": "fake",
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
        ret = HybridContextualRetriever(
            catalog,
            cfg,
            chunk_strategy="blocks",
            use_dense=True,
            dense_encoder=_FakeEnc(),
            sem_db=sem_db,
        )
        return catalog, sem_db, ret, cfg

    def test_semantic_db_query_filters_by_company_and_keyword(self):
        _, sem_db, _, _ = self._build_env()
        hits = sem_db.query(company="HMM", keyword="터미널운영", limit=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_id"], "doc_hmm")
        self.assertEqual(
            hits[0]["tables"][0]["summary"],
            "사업부문별 당기·전기 매출액 및 비중(백만원)",
        )

    def test_line_span_excerpt_attaches_table_invariants_and_strips_filler(self):
        catalog, _, _, _ = self._build_env()
        filing = catalog.filings_by_id["doc_hmm"]
        # 7번째 줄(기타 행)만 지정해도 단위·표머리글·합계행·각주가 자동 부착되고 무관한 2절은 제외되어야 한다.
        excerpt, lines = assemble_line_span_excerpt(
            filing,
            [[7, 7]],
            "전기 기타 매출 비중은?",
            max_chars=1200,
            span_policy="ultra_tight",
        )
        self.assertIn("단위 : 백만원", excerpt)
        self.assertIn("| 사업부문 |", excerpt)
        self.assertIn("11,700,224", excerpt)
        self.assertIn("터미널운영사업", excerpt)
        self.assertNotIn("선박 연료유", excerpt)
        self.assertIn(7, lines)

    def test_confidence_high_keeps_single_doc_zero_noise(self):
        catalog, _, _, _ = self._build_env()
        payload = assemble_precision_payload(
            [
                {"doc_id": "doc_hmm", "line_ranges": [[7, 7]], "reason": "정답"},
                {"doc_id": "doc_other", "line_ranges": [[5, 5]], "reason": "후보"},
            ],
            catalog,
            "HMM 전기 기타 매출 비중은?",
            confidence="high",
        )
        self.assertEqual(len(payload["contexts"]), 1)
        self.assertEqual(payload["contexts"][0]["document_id"], "doc_hmm")

    def test_precision_graph_fast_path_and_multistep_tool_loop(self):
        catalog, sem_db, ret, cfg = self._build_env()

        # 시나리오 1: Fast-Path 1스텝 즉시 커밋
        def fast_transport(**kwargs):
            return [
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "commit_evidence",
                    "arguments": json.dumps(
                        {
                            "evidences": [
                                {
                                    "doc_id": "doc_hmm",
                                    "line_ranges": [{"start_line": 7, "end_line": 7}],
                                    "reason": "기타 행 직접 확인",
                                }
                            ],
                            "confidence": "high",
                            "sufficiency": "sufficient",
                            "generation_mode": "p0lock",
                            "clarify_message": None,
                        }
                    ),
                }
            ], {"input_tokens": 500, "output_tokens": 50, "reasoning_tokens": 0}

        wf_fast = PrecisionSpanWorkflow(
            sem_db, ret, cfg, tool_client=PrecisionToolClient(transport=fast_transport)
        )
        out1 = wf_fast.run_question(
            "HMM의 당기 기타 매출 비중은?",
            run_options={"effort": "none", "span_policy": "ultra_tight"},
        )
        self.assertEqual(out1["telemetry"]["steps"], 1)
        self.assertEqual(len(out1["final_payload"]["contexts"]), 1)
        self.assertEqual(out1["generation_mode"], "p0lock")
        self.assertNotIn("선박 연료유", out1["final_payload"]["contexts"][0]["text"])

        # 시나리오 2: 2스텝(Step 1: read_lines + query_struct_db 병렬 -> Step 2: commit_evidence)
        step_counter = {"n": 0}

        def multistep_transport(**kwargs):
            step_counter["n"] += 1
            if step_counter["n"] == 1:
                return [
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
                                "keyword": "기타",
                                "doc_ids": None,
                            }
                        ),
                    },
                ], {"input_tokens": 500, "output_tokens": 60, "reasoning_tokens": 0}
            return [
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
                                    "reason": "기타·합계·각주 확인 완료",
                                }
                            ],
                            "confidence": "high",
                            "sufficiency": "sufficient",
                            "generation_mode": "b512g",
                            "clarify_message": None,
                        }
                    ),
                }
            ], {"input_tokens": 800, "output_tokens": 55, "reasoning_tokens": 20}

        wf_multi = PrecisionSpanWorkflow(
            sem_db,
            ret,
            cfg,
            tool_client=PrecisionToolClient(transport=multistep_transport),
        )
        out2 = wf_multi.run_question(
            "HMM 전기 기타 매출 비중 계산해줘",
            run_options={"effort": "tiered", "max_steps": 3},
        )
        self.assertEqual(out2["telemetry"]["steps"], 2)
        self.assertEqual(out2["telemetry"]["tools_used"], ["read_lines", "query_struct_db"])
        self.assertIn("11,700,224", out2["final_payload"]["contexts"][0]["text"])
        self.assertIn("터미널운영사업", out2["final_payload"]["contexts"][0]["text"])

    def test_sft_endpoint_client_handles_adaptive_thinking_and_strips_think(self):
        received: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append(body)
                resp = {
                    "choices": [
                        {
                            "message": {
                                "content": "<think>\n검산 중\n</think>\n\n전기 비중은 2.30%입니다."
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 18},
                }
                encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, fmt, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            r_fast = call_chat_endpoint(
                endpoint=url,
                model="team03-v14",
                messages=[{"role": "user", "content": "질문"}],
                max_tokens=256,
                temperature=0.0,
                thinking_mode="adaptive",
                item_gen_mode="p0lock",
            )
            r_think = call_chat_endpoint(
                endpoint=url,
                model="team03-v14",
                messages=[{"role": "user", "content": "질문"}],
                max_tokens=512,
                temperature=0.0,
                thinking_mode="adaptive",
                item_gen_mode="b512g",
            )
            self.assertEqual(r_fast["status"], "ok")
            self.assertEqual(r_fast["answer"], "전기 비중은 2.30%입니다.")
            self.assertEqual(received[0]["chat_template_kwargs"]["enable_thinking"], False)
            self.assertEqual(received[1]["chat_template_kwargs"]["enable_thinking"], True)
        finally:
            server.shutdown()
            server.server_close()

    def test_korean_dart_heading_hierarchy_and_footnote_parent_table_invariants(self):
        # 결함 1·2 회귀: 같은 ### 레벨의 '3. 한국서부발전(주)' > '라. 생산설비의 현황' 계층과 표 하단 각주->부모표 연동을 검증한다.
        text = "\n".join(
            [
                "### 3. 한국서부발전(주)",
                "### 가. 생산능력",
                "요약 내용",
                "### 라. 생산설비의 현황",
                "(단위 : 백만원)",
                "| 자산 항목 | 기말 장부가액 |",
                "| --- | ---: |",
                "| 기계장치(*) | 5,120,000 |",
                "| 합계 | 9,800,000 |",
                "",
                "(*) 차감 항목으로 구입전력비 조정액이 반영됨.",
            ]
        )
        catalog = StructureCatalog(
            [
                {
                    "document_id": "doc_kepco",
                    "text": text,
                    "source_references": [
                        {
                            "source_doc_id": 9001,
                            "company": "한국전력",
                            "doc_type": "사업보고서",
                        }
                    ],
                }
            ]
        )
        filing = catalog.filings_by_id["doc_kepco"]
        # 기계장치 행(8행) 발췌 시 상위 회사 소제목(1행)과 하위 절(4행)이 모두 보존되어야 한다.
        excerpt_row, _ = assemble_line_span_excerpt(
            filing,
            [[8, 8]],
            "한국서부발전 기계장치 기말 장부가액은?",
            max_chars=800,
            span_policy="ultra_tight",
        )
        self.assertIn("### 3. 한국서부발전(주)", excerpt_row)
        self.assertIn("### 라. 생산설비의 현황", excerpt_row)

        # 표 바깥 각주 줄(11행)만 커밋되어도 바로 위 표의 단위(5행)·표머리글(6행)이 자동 부착되어야 한다.
        excerpt_fn, _ = assemble_line_span_excerpt(
            filing,
            [[11, 11]],
            "차감 항목으로 반영된 내역은?",
            max_chars=800,
            span_policy="ultra_tight",
        )
        self.assertIn("(단위 : 백만원)", excerpt_fn)
        self.assertIn("| 자산 항목 | 기말 장부가액 |", excerpt_fn)
        self.assertIn("구입전력비 조정액", excerpt_fn)

    def test_long_cell_small_table_keeps_query_row_and_large_table_harvests_matching_rows(
        self,
    ):
        # 결함 3 회귀: 행 수는 적지만 셀이 길어 예산을 초과하는 표에서 뒤쪽 질의 일치 행이 앞단 절단으로 사라지지 않아야 한다.
        big_filler = "무관한일반설명문장" * 120
        small_long_doc = "\n".join(
            [
                "| 구분 | 제품 | 상세 설명 |",
                "| --- | --- | --- |",
                f"| 메모리 | 일반DRAM | {big_filler} |",
                "| 메모리 | 모바일DRAM | 1bnm LPDDR5X 동작속도 10.7Gbps 및 SOCAMM LPCAMM 확장 계획 |",
                f"| 메모리 | 기타 | {big_filler} |",
            ]
        )
        # 결함 4 회귀: 30행 초과 대형 표에서 앞쪽 행만 커밋되어도 같은 표 뒤쪽의 질의 핵심어 일치 행을 자동 수확해야 한다.
        roster_lines = [
            "| 순번 | 성명 | 직급 | 담당업무 |",
            "| --- | --- | --- | --- |",
        ]
        for i in range(1, 36):
            if i in (3, 30, 34):
                roster_lines.append(f"| {i} | 임원{i} | 상무 | Mobile eXperience 개발실 담당임원 |")
            else:
                roster_lines.append(f"| {i} | 임원{i} | 상무 | 글로벌마케팅 일반지원 |")
        large_table_doc = "\n".join(roster_lines)

        catalog = StructureCatalog(
            [
                {
                    "document_id": "doc_small_long",
                    "text": small_long_doc,
                    "source_references": [
                        {
                            "source_doc_id": 1,
                            "company": "SK하이닉스",
                            "doc_type": "사업보고서",
                        }
                    ],
                },
                {
                    "document_id": "doc_roster",
                    "text": large_table_doc,
                    "source_references": [
                        {
                            "source_doc_id": 2,
                            "company": "삼성전자",
                            "doc_type": "사업보고서",
                        }
                    ],
                },
            ]
        )
        ex1, _ = assemble_line_span_excerpt(
            catalog.filings_by_id["doc_small_long"],
            [[1, 4]],
            "1bnm LPDDR5X 동작속도와 SOCAMM LPCAMM 계획은?",
            max_chars=900,
            span_policy="balanced",
        )
        self.assertIn("| 구분 | 제품 | 상세 설명 |", ex1)
        self.assertIn("1bnm LPDDR5X", ex1)
        self.assertIn("SOCAMM", ex1)

        ex2, _ = assemble_line_span_excerpt(
            catalog.filings_by_id["doc_roster"],
            [[1, 6]],
            "Mobile eXperience 개발실 담당 상무는 몇 명인가?",
            max_chars=1800,
            span_policy="balanced",
        )
        self.assertIn("임원3", ex2)
        self.assertIn("임원30", ex2)
        self.assertIn("임원34", ex2)

    def test_digit_prefixed_process_term_is_not_misrouted_as_company_typo(self):
        # 1bnm 같은 숫자 접두 공정명이 'bnm'->HMM 오타로 오분류되지 않아야 한다.
        from experimentals.u_10o0o.rag.adaptive_crag.routing_v2 import route_query

        catalog, _, _, cfg = self._build_env()
        plan = route_query(
            "1bnm LPDDR5X의 동작 속도와 전력 효율은?",
            {},
            catalog,
            cfg,
            mode="batch_eval",
        )
        self.assertIsNone(plan.get("company"))

    def test_h3_multidoc_rollover_and_scattered_table_row_harvest(self):
        # 1~2문서로 축소 시 7,000자까지 캡이 열리고, 대형 표에서 멀리 떨어진 질의 일치 행이 확보되어야 한다.
        from experimentals.u_10o0o.rag.adaptive_crag.assembler import (
            assemble_multidoc_payload,
            assemble_small_to_big_excerpt,
        )
        from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
            DocCandidate,
        )

        rows = ["| 번호 | 항목 | 설명 |", "| --- | --- | --- |"]
        for i in range(1, 45):
            if i == 2:
                rows.append("| 2 | SRS 3.0 개선 | 제81기 전방 충돌 방지 및 운전 편의성 향상 |")
            elif i == 42:
                rows.append("| 42 | LFA 2 개선 | 제80기 차선 유지 보조 및 횡방향 제어 성능 향상 |")
            else:
                rows.append(f"| {i} | 일반항목{i} | " + ("일반공정관리내용" * 15) + " |")
        doc_text = "\n".join(rows)
        self.assertGreater(len(doc_text), 5200)
        catalog = StructureCatalog(
            [
                {
                    "document_id": "doc_kia",
                    "text": doc_text,
                    "source_references": [
                        {
                            "source_doc_id": 10,
                            "company": "기아",
                            "doc_type": "사업보고서",
                        }
                    ],
                }
            ]
        )
        filing = catalog.filings_by_id["doc_kia"]
        # 1) 예산이 문서보다 작아도(2,400자) 멀리 떨어진 SRS 3.0(4행)과 LFA 2(44행)를 함께 확보해야 한다.
        ex, _ = assemble_small_to_big_excerpt(
            filing,
            "제81기 SRS 3.0과 제80기 LFA 2 개선 사항 비교",
            [],
            max_chars=2400,
        )
        self.assertIn("SRS 3.0 개선", ex)
        self.assertIn("LFA 2 개선", ex)

        # 2) 1문서 단독 전달 시 max_doc_chars=5200이어도 7,000자 미만 문서는 전문 보존되어야 한다.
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

    def test_same_company_exact_norm_credit_and_zero_false_positive(self):
        # 동일 회사 대체 공시에 100% 정규화 원문이 있으면 인정하되, 타사 또는 이름 다른 행은 엄격히 거절한다.
        from experimentals.u_10o0o.rag.adaptive_crag.run_precision_sweep import (
            _eval_same_company_exact_norm,
        )

        docs = {
            "d_gold": {
                "document_id": "d_gold",
                "text": "헤더\n| 1068 | 한상욱 | 상무 | Mobile eXperience 개발실 |",
                "source_references": [
                    {
                        "source_doc_id": 1,
                        "company": "삼성전자",
                        "doc_type": "주주총회소집공고",
                    }
                ],
            },
            "d_alt_same_co": {
                "document_id": "d_alt_same_co",
                "text": "제목\n| 1068 | 한상욱 | 상무 | Mobile<br>eXperience 개발실 |",
                "source_references": [
                    {
                        "source_doc_id": 2,
                        "company": "삼성전자",
                        "doc_type": "사업보고서",
                    }
                ],
            },
            "d_diff_officer": {
                "document_id": "d_diff_officer",
                "text": "제목\n| 1055 | 최호석 | 상무 | Mobile eXperience 개발실 |",
                "source_references": [
                    {
                        "source_doc_id": 3,
                        "company": "삼성전자",
                        "doc_type": "사업보고서",
                    }
                ],
            },
            "d_other_co": {
                "document_id": "d_other_co",
                "text": "제목\n| 1068 | 한상욱 | 상무 | Mobile eXperience 개발실 |",
                "source_references": [
                    {"source_doc_id": 4, "company": "LG전자", "doc_type": "사업보고서"}
                ],
            },
        }
        item = {"document_id": "d_gold", "evidence_lines": [2]}

        r_alt = _eval_same_company_exact_norm(
            item,
            docs,
            [{"document_id": "d_alt_same_co", "text": docs["d_alt_same_co"]["text"]}],
        )
        self.assertTrue(r_alt["eff_all_lines"])
        self.assertTrue(r_alt["alt_source_hit"])

        r_diff = _eval_same_company_exact_norm(
            item,
            docs,
            [{"document_id": "d_diff_officer", "text": docs["d_diff_officer"]["text"]}],
        )
        self.assertFalse(r_diff["eff_all_lines"])

        r_other = _eval_same_company_exact_norm(
            item,
            docs,
            [{"document_id": "d_other_co", "text": docs["d_other_co"]["text"]}],
        )
        self.assertFalse(r_other["eff_all_lines"])

    def test_empty_first_cell_table_row_attaches_period_parent_row(self):
        # 거래기간 등 _GROUP_COL_RE 외 열에서도 첫 셀이 비어 있는 행을 발췌하면 직전 비공백 기간행(1/4·2/4 분기)이 붙어야 한다.
        lines = [
            "| 거래기간 | 계약명 | 매입금액 |",
            "| --- | --- | ---: |",
            "| 1/4 분기 | 기타 매출 | 4 |",
        ]
        for i in range(1, 14):
            lines.append(f"|  | 일반용역{i} | {i * 10} |")
        lines.append("|  | 주부식대 및 식당 용역 | 8,067 |")
        lines.append("| 2/4 분기 | 기타 매출 | 4 |")
        for i in range(15, 29):
            lines.append(f"|  | 일반용역{i} | {i * 10} |")
        lines.append("|  | 주부식대 및 식당 용역 | 30,278 |")
        catalog = StructureCatalog(
            [
                {
                    "document_id": "doc_quarter",
                    "text": "\n".join(lines),
                    "source_references": [
                        {"source_doc_id": 7951, "company": "삼성전자", "doc_type": "특수관계인거래"}
                    ],
                }
            ]
        )
        ex, _ = assemble_line_span_excerpt(
            catalog.filings_by_id["doc_quarter"],
            [[17, 17], [32, 32]],
            "1/4 분기와 2/4 분기 간 주부식대 및 식당 용역 최대 거래금액 변화는?",
            max_chars=1200,
            span_policy="ultra_tight",
        )
        self.assertIn("1/4 분기", ex)
        self.assertIn("2/4 분기", ex)
        self.assertIn("8,067", ex)
        self.assertIn("30,278", ex)

    def test_postthink_stage1_checklist_only_injects_into_stage1_not_stage2(self):
        # 2-Stage Post-Think에서 stage1_guide='checklist'는 Stage-1(Base)에만 주입되고 Stage-2(LoRA)는 원문 P0를 유지해야 한다.
        received: list[dict] = []

        class _TwoStageHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append(body)
                if len(received) == 1:
                    content = "<think>\n검산 완료: 4.99%"
                else:
                    content = "감소율은 4.99%입니다."
                resp = {
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
                enc = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(enc)))
                self.end_headers()
                self.wfile.write(enc)

            def log_message(self, fmt, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), _TwoStageHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
            res = call_chat_endpoint(
                endpoint=url,
                model="v14_a1_postthink_dual",
                base_model="qwen3-14b-base",
                messages=[
                    {"role": "system", "content": "기본 P0 시스템 프롬프트"},
                    {"role": "user", "content": "질문 본문"},
                ],
                max_tokens=1024,
                temperature=0.0,
                thinking_mode="postthink_b512g",
                item_gen_mode="b512g",
                think_budget=896,
                answer_budget=768,
                stage1_guide="checklist",
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(len(received), 2)
            # Stage-1: Base 모델 + think_budget=896 + 체크리스트 포함
            self.assertEqual(received[0]["model"], "qwen3-14b-base")
            self.assertEqual(received[0]["max_tokens"], 896)
            self.assertIn("체크리스트", received[0]["messages"][0]["content"])
            # Stage-2: LoRA 모델 + 순수 P0 시스템 프롬프트 유지 + continue_final_message
            self.assertEqual(received[1]["model"], "v14_a1_postthink_dual")
            self.assertEqual(received[1]["messages"][0]["content"], "기본 P0 시스템 프롬프트")
            self.assertTrue(received[1].get("continue_final_message"))
        finally:
            server.shutdown()
            server.server_close()

    def test_table_inherits_section_and_doc_top_unit_and_scope_lines(self):
        # 표 직전 5줄 바깥의 동일 상위 절 또는 문서 상단 단위줄과 연결/별도 기준줄이 발췌에 자동 상속되어야 한다.
        doc_text = "\n".join(
            [
                "## 1. 요약 연결재무제표 현황",
                "(단위 : 백만원)",
                "당사는 글로벌 사업 확장으로 매출이 성장하였습니다.",
                "### 가. 부문별 주요 실적",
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
                        {
                            "source_doc_id": 77,
                            "company": "삼성전자",
                            "doc_type": "사업보고서",
                        }
                    ],
                }
            ]
        )
        filing = catalog.filings_by_id["doc_unit_inherit"]
        self.assertEqual(len(filing.tables), 1)
        # 5줄 바깥(L002)의 공통 단위줄이 임베딩 캐시를 깨지 않고 inherited_unit_line으로 자동 상속되어야 한다.
        self.assertIsNone(filing.tables[0].unit_line)
        self.assertEqual(filing.tables[0].inherited_unit_line, 1)
        # 발췌 구간이 표 본문(L009~L012)만 지정해도 원문 단위줄과 연결재무제표 기준줄이 함께 보존되어야 한다.
        ex, _ = assemble_line_span_excerpt(
            filing,
            [[9, 12]],
            "삼성전자 반도체 제56기 매출은?",
            max_chars=1200,
            span_policy="balanced",
        )
        self.assertIn("(단위 : 백만원)", ex)
        self.assertIn("연결재무제표", ex)

    def test_hybrid_retriever_exposes_raw_bm25_and_dense_scores(self):
        # DocCandidate가 순위 외에 원시 bm25_score와 dense_score를 함께 노출해야 한다.
        _, _, retriever, _ = self._build_env()
        sr = retriever.search("HMM 2024년 해운 매출액", top_k=3)
        self.assertTrue(sr["candidates"])
        c0 = sr["candidates"][0]
        self.assertTrue(hasattr(c0, "bm25_score"))
        self.assertTrue(hasattr(c0, "dense_score"))
        self.assertGreater(c0.bm25_score, 0.0)

    def test_insufficient_gate_only_abstains_in_service_mode_not_batch_eval(self):
        # batch_eval 모드에서는 기권 게이트가 회수 파이프라인을 차단하지 않고 기존 폴백을 유지해야 한다.
        catalog, sem_db, retriever, cfg = self._build_env()

        def fake_transport(*, history, reasoning_effort, force_commit, tools):
            return (
                [
                    {
                        "type": "function_call",
                        "call_id": "call_insuff_batch",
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
            tool_client=PrecisionToolClient(transport=fake_transport),
        )
        out = wf.run_question(
            "HMM 2024년 해운 매출액은?",
            mode="batch_eval",
            run_options={"effort": "low", "max_steps": 2, "span_policy": "balanced"},
        )
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["final_payload"]["contexts"])

    def test_insufficient_evidence_triggers_abstention_gate_in_service_mode(self):
        # service 모드에서 Luna가 sufficiency='insufficient'를 반환하면 저관련 문서를 14B에 넣지 않고 기권해야 한다.
        catalog, sem_db, retriever, cfg = self._build_env()

        def fake_transport(*, history, reasoning_effort, force_commit, tools):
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
            tool_client=PrecisionToolClient(transport=fake_transport),
        )
        out = wf.run_question(
            "HMM 2030년 우주선 매출은 얼마인가?",
            mode="service",
            run_options={"effort": "low", "max_steps": 2, "span_policy": "balanced"},
        )
        self.assertEqual(out["status"], "abstain")
        self.assertEqual(out["final_payload"]["contexts"], [])
        self.assertTrue(out["final_payload"].get("clarify_message"))

    def test_write_run_metadata_writes_standard_run_json(self):
        """실험 결과 디렉터리에 공용 표준 메타데이터(run.json)가 저장되는지 검증한다."""
        from tempfile import TemporaryDirectory

        from experimentals.u_10o0o.rag.adaptive_crag.run_retrieval_sweep import (
            write_run_metadata,
        )
        from src.evaluation import digest

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "step_demo"
            meta_path = write_run_metadata(
                out_dir,
                run_id="demo-run",
                split="dev",
                ids=[101, 202],
                config={"dataset": "axis_a"},
                extra={"script": "run_precision_sweep.py"},
            )
            self.assertEqual(meta_path, out_dir / "run.json")
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(data["run_id"], "demo-run")
            self.assertEqual(data["split"], "dev")
            self.assertEqual(data["ids_sha256"], digest([101, 202]))
            self.assertEqual(data["config"], {"dataset": "axis_a"})
            self.assertEqual(data["script"], "run_precision_sweep.py")
            self.assertIn("created_at", data)
            self.assertIn("code_commit", data)

    def test_post_chat_once_bypasses_http_proxy_for_loopback(self):
        """실제 HTTP_PROXY가 설정되어 있어도 루프백 엔드포인트 호출이 프록시를 우회하는지 검증한다."""
        import os
        from unittest.mock import patch

        from experimentals.u_10o0o.rag.adaptive_crag.run_sft_endpoint_eval import (
            _post_chat_once,
        )

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(
                os.environ,
                {"HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1"},
                clear=False,
            ):
                data, err, code = _post_chat_once(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {"model": "dummy", "messages": []},
                    {"Content-Type": "application/json"},
                    timeout=5.0,
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        self.assertIsNone(err)
        self.assertEqual(code, 200)
        self.assertEqual(data, {"ok": True})

    def test_precision_tool_client_uses_trust_env_false_for_loopback_base_url(self):
        """PrecisionToolClient가 루프백 base_url에서 trust_env=False httpx.Client를 사용하는지 검증한다."""
        from unittest.mock import patch

        captured: dict[str, object] = {}

        def _fake_openai(**kwargs: object) -> object:
            captured.update(kwargs)
            return object()

        client = PrecisionToolClient(
            api_key="test-key",
            base_url="http://127.0.0.1:8000/v1",
        )
        with patch("openai.OpenAI", side_effect=_fake_openai):
            _ = client._get_client()

        self.assertEqual(captured.get("base_url"), "http://127.0.0.1:8000/v1")
        http_client = captured.get("http_client")
        self.assertIsNotNone(http_client)
        self.assertFalse(getattr(http_client, "_trust_env", True))
        if hasattr(http_client, "close"):
            http_client.close()

    def test_experiments_config_excludes_leaked_legacy_dev_ids(self):
        """experiments.json에서 누수 있는 legacy_dev_ids_path가 제거되고 무누수 Dev IDs만 남았는지 검증한다."""
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "experiments.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertNotIn("legacy_dev_ids_path", cfg)
        self.assertTrue(str(cfg["dev_ids_path"]).endswith("dev_v2_120_ids.json"))


if __name__ == "__main__":
    unittest.main()
