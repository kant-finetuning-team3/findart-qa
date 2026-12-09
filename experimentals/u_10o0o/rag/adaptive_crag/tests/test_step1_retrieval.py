"""Step 1(structure_db·chunking·hybrid_retriever·assembler) 단위 회귀 테스트."""

from __future__ import annotations

import unittest

import numpy as np

from experimentals.u_10o0o.rag.adaptive_crag.assembler import (
    assemble_multidoc_payload,
    assemble_small_to_big_excerpt,
    expand_document_context,
)
from experimentals.u_10o0o.rag.adaptive_crag.chunking import build_chunks
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import HybridContextualRetriever
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    normalize_line_for_search,
    tokenize_hybrid_lexical,
)


def _sample_docs() -> list[dict]:
    doc1_text = "\n".join(
        [
            "## 1. 영업실적 요약",
            "(단위 : 백만원, %)",
            "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 | 비고 |",
            "| --- | --- | ---: | ---: | --- |",
            "| 컨테이너<br>운송 | 연결 | 10,147,727 | 8,200,000 | 주력(*1) |",
            "| | 기타 | 215,063 | 193,300 | (*2) |",
            "| 합계 | | 11,700,224 | 8,400,969 | |",
            "(*1) 정기선 운송 포함",
            "(*2) 터미널운영 및 임대사업 포함",
        ]
    )
    doc2_text = "\n".join(
        [
            "## 1. 반도체 부문",
            "(단위 : 억원)",
            "| 구분 | 2024년 | 2023년 |",
            "| --- | ---: | ---: |",
            "| DS | 111,100 | 66,590 |",
            "| DX | 174,890 | 169,990 |",
            "| 합계 | 300,870 | 258,935 |",
            "## 2. 연구개발",
            "당기 연구개발비는 34조원이며 321단 낸드 양산을 추진 중이다.",
        ]
    )
    return [
        {
            "document_id": "doc_hmm_1",
            "text": doc1_text,
            "source_references": [
                {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_sec_2",
            "text": doc2_text,
            "source_references": [
                {"source_doc_id": 5001, "company": "삼성전자", "doc_type": "사업보고서"}
            ],
        },
    ]


class _FakeEncoder:
    """GPU 없이 Dense 경로를 검증하기 위한 결정론적 모의 인코더."""

    dtype = "float32"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(8, dtype=np.float32)
        if "컨테이너" in text or "기타" in text or "HMM" in text:
            vec[0] = 1.0
        if "낸드" in text or "반도체" in text or "삼성전자" in text:
            vec[1] = 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[2] = 1.0
        return vec / np.linalg.norm(vec)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts])

    def encode_query(self, query: str) -> np.ndarray:
        return self._embed(query)


class Step1RetrievalTest(unittest.TestCase):
    def test_br_normalization_preserves_lines_and_strips_br_token(self):
        line = "| 컨테이너<br>운송 | 연결 |"
        self.assertEqual(normalize_line_for_search(line), "| 컨테이너 운송 | 연결 |")
        toks = tokenize_hybrid_lexical(line)
        self.assertNotIn("br", toks)
        self.assertIn("컨테", toks)

    def test_structure_parses_unit_totals_groups_and_footnotes(self):
        docs = _sample_docs()
        filing = FilingStructure(docs[0])
        self.assertEqual(len(filing.tables), 1)
        tbl = filing.tables[0]
        self.assertEqual(tbl.unit_line, 1)
        self.assertIn(6, tbl.total_rows)
        self.assertIn(5, tbl.footnote_links)
        self.assertEqual(tbl.footnote_links[5], (8,))
        self.assertIn(5, tbl.row_groups)
        self.assertEqual(tbl.row_groups[5], 4)

    def test_atomic_chunking_keeps_table_with_header_and_unit(self):
        docs = _sample_docs()
        catalog = StructureCatalog(docs)
        chunks = build_chunks(
            catalog.filings,
            strategy="atomic",
            cfg={"section_max_chars": 300, "table_max_chars": 1800},
        )
        table_chunks = [c for c in chunks if c.kind == "table" and c.document_id == "doc_hmm_1"]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("단위 : 백만원", table_chunks[0].contextual_text)
        self.assertIn("터미널운영", table_chunks[0].contextual_text)

    def test_small_to_big_excerpt_preserves_total_and_footnote_under_tight_budget(self):
        docs = _sample_docs()
        catalog = StructureCatalog(docs)
        filing = catalog.filings[0]
        chunks = build_chunks(catalog.filings, strategy="blocks", cfg={"block_lines": 4, "stride": 2})
        # 예산이 전체 문서보다 약간 작아도 기타행·합계행·단위·각주가 함께 보존되어야 한다.
        excerpt, full_lines = assemble_small_to_big_excerpt(
            filing,
            "전기 기타 매출 비중은?",
            [c for c in chunks if c.document_id == "doc_hmm_1"][-1:],
            max_chars=240,
        )
        self.assertIn("단위 : 백만원", excerpt)
        self.assertIn("합계", excerpt)
        self.assertTrue(any(ln in full_lines for ln in (6, 7)))

    def test_expand_document_context_adds_adjacent_section_and_totals(self):
        docs = _sample_docs()
        filing = FilingStructure(docs[1])
        expanded, _ = expand_document_context(
            filing,
            [5],
            action="expand_table_totals",
            query="합계",
            max_chars=800,
        )
        self.assertIn("합계", expanded)
        self.assertIn("단위 : 억원", expanded)

        adj, _ = expand_document_context(
            filing,
            [5],
            action="expand_adjacent_section",
            max_chars=800,
        )
        self.assertIn("321단 낸드", adj)

    def test_hybrid_retriever_rrf_and_multidoc_payload(self):
        docs = _sample_docs()
        catalog = StructureCatalog(docs)
        cfg = {
            "dense": {
                "model": "fake",
                "revision": "1",
                "dimensions": 8,
                "max_tokens": 512,
                "batch_size": 2,
            },
            "chunking": {"block_lines": 4, "stride": 2},
            "retrieval": {
                "bm25_k1": 1.2,
                "bm25_b": 0.9,
                "branch_depth": 10,
                "rrf_constant": 60,
                "bm25_weight": 0.5,
                "dense_weight": 0.5,
                "top_k": 5,
            },
        }
        retriever = HybridContextualRetriever(
            catalog,
            cfg,
            chunk_strategy="atomic",
            use_dense=True,
            dense_encoder=_FakeEncoder(),
        )
        out = retriever.search("기타 사업부문 전기 매출 비중")
        self.assertEqual(out["retrieved_document_ids"][0], "doc_hmm_1")
        payload = assemble_multidoc_payload(
            out["candidates"], catalog, "기타 사업부문 전기 매출 비중", top_n=2
        )
        self.assertIn("문서 제목: HMM 사업보고서", payload["contexts"][0]["text"])
        self.assertTrue(payload["context_sha256"])


if __name__ == "__main__":
    unittest.main()
