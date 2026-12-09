"""Phase 1~2(semantic_indexer·span_assembler·tools_v2·precision_graph) 단위 회귀 테스트."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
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
            "dense": {"model": "fake", "revision": "1", "dimensions": 8, "max_tokens": 512, "batch_size": 4},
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
            "resolution": {"min_similarity": 0.65, "min_margin": 0.15, "adjacent_key_cost": 0.45},
        }
        ret = HybridContextualRetriever(
            catalog, cfg, chunk_strategy="blocks", use_dense=True, dense_encoder=_FakeEnc(), sem_db=sem_db
        )
        return catalog, sem_db, ret, cfg

    def test_semantic_db_query_filters_by_company_and_keyword(self):
        _, sem_db, _, _ = self._build_env()
        hits = sem_db.query(company="HMM", keyword="터미널운영", limit=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_id"], "doc_hmm")
        self.assertEqual(hits[0]["tables"][0]["summary"], "사업부문별 당기·전기 매출액 및 비중(백만원)")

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
                            {"company": "HMM", "period": None, "keyword": "기타", "doc_ids": None}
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
            sem_db, ret, cfg, tool_client=PrecisionToolClient(transport=multistep_transport)
        )
        out2 = wf_multi.run_question(
            "HMM 전기 기타 매출 비중 계산해줘", run_options={"effort": "tiered", "max_steps": 3}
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


if __name__ == "__main__":
    unittest.main()
