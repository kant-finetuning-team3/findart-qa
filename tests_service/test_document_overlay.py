"""Base 불변 + SQLite WAL Overlay 증분 저장소·검색 엔진·corpus_rev 캐시 무효화·파일 파싱 검증."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.baseline import load_baseline
from src.rag.bm25 import BM25RetrieverAssembler
from src.rag.crag.hybrid_retriever import HybridContextualRetriever
from src.rag.crag.precision_graph import PrecisionToolClient
from src.rag.crag.semantic_indexer import SemanticStructureDB, deterministic_fallback_tag
from src.rag.crag.structure_db import StructureCatalog
from src.service.config import ServiceSettings
from src.service.documents import (
    CustomDocumentLimitError,
    DocumentCreateRequest,
    DocumentOverlayError,
    DocumentParseError,
    DocumentService,
    DocumentUpdateRequest,
    OverlayCorpusEngine,
    OverlayDocumentStore,
    OverlaySearchSnapshot,
    UnsupportedDocumentFormatError,
    UploadTooLargeError,
    parse_uploaded_document,
)


def _sha256_file(path: Path) -> str:
    """파일 내용의 SHA-256 16진수 해시를 계산한다."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_sample_pdf_bytes(page_texts: list[str]) -> bytes:
    """외부 의존성 없이 pypdf로 추출 가능한 텍스트 페이지를 가진 최소 유효 PDF 바이트를 생성한다."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        page[NameObject("/Resources")] = resources
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _base_sample_docs() -> list[dict]:
    """Base 905건 불변 코퍼스를 모사하는 결정론적 테스트 공시 2건을 생성한다."""
    return [
        {
            "document_id": "base_doc_hmm",
            "text": "\n".join(
                [
                    "## 1. 사업부문별 매출 현황",
                    "(단위 : 백만원)",
                    "| 부문 | 당기 매출액 |",
                    "| --- | ---: |",
                    "| 컨테이너 | 10,147,727 |",
                    "| 벌크 | 1,337,434 |",
                ]
            ),
            "source_references": [
                {"source_doc_id": 1001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "base_doc_samsung",
            "text": "\n".join(
                [
                    "## 1. 반도체 부문 실적",
                    "(단위 : 억원)",
                    "| 부문 | 2024년 매출 |",
                    "| --- | ---: |",
                    "| DS반도체 | 300,000 |",
                ]
            ),
            "source_references": [
                {"source_doc_id": 2001, "company": "삼성전자", "doc_type": "사업보고서"}
            ],
        },
    ]


class _CountingDenseEncoder:
    """호출 횟수와 입력 청크 수를 기록하는 결정론적 테스트용 DenseEncoder."""

    dtype = "float32"

    def __init__(self, dimensions: int = 8) -> None:
        self.dimensions = int(dimensions)
        self.passage_calls: list[int] = []
        self.query_calls: int = 0

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        if "컨테이너" in text or "HMM" in text:
            vec[0] = 1.0
        if "반도체" in text or "삼성전자" in text:
            vec[1] = 1.0
        if "퀀텀배터리" in text or "네오에너지" in text:
            vec[2] = 1.0
        if "수소선박" in text:
            vec[3] = 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[-1] = 1.0
        return (vec / np.linalg.norm(vec)).astype(np.float32, copy=False)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 배치 임베딩 호출 수와 청크 건수를 기록하고 정규화 벡터 행렬을 반환한다."""
        self.passage_calls.append(len(texts))
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        return np.vstack([self._embed(t) for t in texts]).astype(np.float32, copy=False)

    def encode_query(self, query: str) -> np.ndarray:
        """질의 벡터를 반환한다."""
        self.query_calls += 1
        return self._embed(query)


def _make_rag_cfg(dimensions: int = 8) -> dict:
    """테스트용 하이브리드·청킹·라우팅 설정 사전을 반환한다."""
    return {
        "dense": {
            "backend": "kure",
            "model": f"fake-dense-{dimensions}",
            "revision": "v1",
            "dimensions": dimensions,
            "max_tokens": 512,
            "batch_size": 8,
        },
        "chunking": {"block_lines": 6, "stride": 3},
        "retrieval": {
            "bm25_k1": 1.2,
            "bm25_b": 0.9,
            "branch_depth": 20,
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


def _make_commit_transport(call_log: list[dict]):
    """첫 번째 후보 문서를 commit_evidence로 즉시 확정하는 모의 H5 transport를 반환한다."""

    def _transport(*, history, reasoning_effort, force_commit, tools):
        call_log.append({"effort": reasoning_effort, "history_len": len(history)})
        init_payload = json.loads(history[0]["content"])
        candidates = init_payload.get("initial_candidates") or []
        evidences = []
        if candidates:
            top = candidates[0]
            evidences.append(
                {
                    "doc_id": top["doc_id"],
                    "line_ranges": [{"start_line": 1, "end_line": min(6, top["total_lines"])}],
                    "reason": "상위 후보 채택",
                }
            )
        return (
            [
                {
                    "type": "function_call",
                    "call_id": f"commit_{len(call_log)}",
                    "name": "commit_evidence",
                    "arguments": json.dumps(
                        {
                            "evidences": evidences,
                            "confidence": "high" if evidences else "low",
                            "sufficiency": "sufficient" if evidences else "insufficient",
                            "generation_mode": "p0lock",
                            "clarify_message": None,
                        },
                        ensure_ascii=False,
                    ),
                }
            ],
            {"input_tokens": 120, "output_tokens": 30, "reasoning_tokens": 0},
        )

    return _transport


class DocumentOverlayEngineTest(unittest.TestCase):
    """Base 불변 + Overlay 증분 임베딩, 3프로파일 반영, 캐시 무효화, 영속 복원, 파싱 상한을 검증한다."""

    def _build_engine(
        self,
        tmp_dir: Path,
        *,
        dimensions: int = 8,
        max_custom_docs: int = 30,
        tool_client: PrecisionToolClient | None = None,
    ) -> tuple[OverlayCorpusEngine, _CountingDenseEncoder, Path]:
        docs = _base_sample_docs()
        catalog = StructureCatalog(docs)
        tags = {f.document_id: (deterministic_fallback_tag(f), "fallback") for f in catalog.filings}
        sem_db = SemanticStructureDB(catalog, tags, db_path=None)
        baseline = load_baseline()
        bm25 = BM25RetrieverAssembler(docs, baseline=baseline)
        cfg = _make_rag_cfg(dimensions=dimensions)
        encoder = _CountingDenseEncoder(dimensions=dimensions)
        vec_dir = tmp_dir / f"vectors_{dimensions}"
        hybrid = HybridContextualRetriever(
            catalog,
            cfg,
            chunk_strategy="blocks",
            vector_cache_dir=vec_dir,
            use_dense=True,
            dense_encoder=encoder,
            sem_db=sem_db,
        )
        vec_files = list(vec_dir.rglob("vectors.npy"))
        self.assertEqual(len(vec_files), 1)
        store = OverlayDocumentStore(tmp_dir / "overlay_docs.sqlite3")
        engine = OverlayCorpusEngine(
            base_catalog=catalog,
            base_sem_db=sem_db,
            base_hybrid=hybrid,
            base_bm25=bm25,
            store=store,
            rag_cfg=cfg,
            baseline=baseline,
            tool_client=tool_client,
            max_custom_docs=max_custom_docs,
        )
        return engine, encoder, vec_files[0]

    def test_single_doc_incremental_embedding_keeps_base_vectors_immutable_across_three_profiles(
        self,
    ) -> None:
        """문서 1건 추가·수정 시 Base vectors.npy 미수정, 단건 증분 임베딩, 3프로파일 즉시 반영을 검증한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            h5_calls: list[dict] = []
            tool_client = PrecisionToolClient(
                cache_dir=tmp_path / "h5_tool_cache",
                transport=_make_commit_transport(h5_calls),
            )
            engine, encoder, base_vec_path = self._build_engine(
                tmp_path,
                tool_client=tool_client,
            )
            try:
                base_sha_before = _sha256_file(base_vec_path)
                encoder.passage_calls.clear()

                # 1) 신규 공시 1건 등록 -> 해당 1건 청크만 증분 임베딩되어야 한다.
                created_meta, snap1 = engine.create_document(
                    company="네오에너지",
                    doc_type="주요사항보고서",
                    title="네오에너지 2026년 퀀텀배터리 투자 공시",
                    text=(
                        "## 1. 신규 투자 내역\n"
                        "(단위 : 억원)\n"
                        "| 프로젝트 | 투자금액 |\n"
                        "| --- | ---: |\n"
                        "| 퀀텀배터리 1공장 | 4,500 |"
                    ),
                )
                self.assertEqual(len(encoder.passage_calls), 1)
                self.assertGreaterEqual(encoder.passage_calls[0], 1)
                self.assertEqual(_sha256_file(base_vec_path), base_sha_before)
                self.assertTrue(created_meta.is_custom)
                self.assertEqual(snap1.corpus_rev, 1)

                # 3개 프로파일 모두에서 신규 문서가 즉시 검색되어야 한다.
                # (a) hybrid_no_luna
                hyb_res = snap1.hybrid_retriever.search(
                    "네오에너지 퀀텀배터리 투자금액은?", top_k=3
                )
                self.assertEqual(hyb_res["retrieved_document_ids"][0], created_meta.document_id)
                # (b) bm25_top3
                bm25_res = snap1.bm25_assembler.assemble_top3_multidoc(
                    "네오에너지 퀀텀배터리 투자금액은?"
                )
                self.assertEqual(bm25_res["retrieved_document_ids"][0], created_meta.document_id)
                self.assertIn("4,500", bm25_res["contexts"][0]["text"])
                # (c) adaptive_crag (H5 PrecisionSpanWorkflow)
                assert snap1.workflow is not None
                h5_res = snap1.workflow.run_question(
                    "네오에너지 퀀텀배터리 투자금액은?",
                    mode="service",
                    run_options={"effort": "none", "max_steps": 2},
                )
                self.assertEqual(h5_res["status"], "ok")
                self.assertEqual(
                    h5_res["final_payload"]["contexts"][0]["document_id"],
                    created_meta.document_id,
                )

                # 2) Base 문서 1건 수정 -> 기존 logical_doc_id 유지, 구 텍스트 마스킹, 신 텍스트 즉시 반영
                encoder.passage_calls.clear()
                updated_meta, snap2 = engine.update_document(
                    "base_doc_hmm",
                    text=(
                        "## 1. 정정 사업부문 매출\n"
                        "(단위 : 백만원)\n"
                        "| 부문 | 당기 매출액 |\n"
                        "| --- | ---: |\n"
                        "| 수소선박 | 9,999,000 |"
                    ),
                )
                self.assertEqual(updated_meta.document_id, "base_doc_hmm")
                self.assertTrue(updated_meta.is_modified)
                self.assertFalse(updated_meta.is_custom)
                self.assertEqual(len(encoder.passage_calls), 1)
                self.assertEqual(_sha256_file(base_vec_path), base_sha_before)
                self.assertEqual(snap2.corpus_rev, 2)

                hyb_after = snap2.hybrid_retriever.search("HMM 수소선박 매출액은?", top_k=3)
                self.assertEqual(hyb_after["retrieved_document_ids"][0], "base_doc_hmm")
                bm25_after = snap2.bm25_assembler.assemble_top3_multidoc("HMM 수소선박 매출액은?")
                self.assertEqual(bm25_after["retrieved_document_ids"][0], "base_doc_hmm")
                self.assertIn("9,999,000", bm25_after["contexts"][0]["text"])
                # 덮어쓰인 구 Base 문구(10,147,727)는 더 이상 노출되지 않아야 한다.
                self.assertNotIn("10,147,727", bm25_after["contexts"][0]["text"])
            finally:
                engine.store.close()

    def test_withdrawn_excludes_from_all_profiles_and_restore_reset_work(self) -> None:
        """withdrawn 문서는 3프로파일·시맨틱 DB에서 제외되고 복원·reset 시 원복되어야 한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tool_client = PrecisionToolClient(
                cache_dir=tmp_path / "h5_tool_cache",
                transport=_make_commit_transport([]),
            )
            engine, _, _ = self._build_engine(tmp_path, tool_client=tool_client)
            try:
                # Base HMM 문서를 withdrawn 처리
                meta_w, snap_w = engine.set_document_status("base_doc_hmm", "withdrawn")
                self.assertEqual(meta_w.status, "withdrawn")
                self.assertNotIn("base_doc_hmm", snap_w.active_doc_ids)
                self.assertNotIn("base_doc_hmm", snap_w.catalog.filings_by_id)
                self.assertIn("base_doc_hmm", snap_w.all_docs_by_id)

                # 3프로파일 + sem_db 모두에서 withdrawn 문서가 제외되어야 한다.
                hyb_w = snap_w.hybrid_retriever.search("HMM 컨테이너 매출액", top_k=5)
                self.assertNotIn("base_doc_hmm", hyb_w["retrieved_document_ids"])
                bm25_w = snap_w.bm25_assembler.search("HMM 컨테이너 매출액", top_k=5)
                self.assertNotIn("base_doc_hmm", [did for did, _ in bm25_w["results"]])
                sem_cards = snap_w.sem_db.query(company="HMM", keyword="컨테이너")
                self.assertEqual(sem_cards, [])
                assert snap_w.workflow is not None
                h5_w = snap_w.workflow.run_question(
                    "HMM 컨테이너 매출액은?",
                    mode="service",
                    run_options={"effort": "none", "max_steps": 2},
                )
                self.assertNotIn(
                    "base_doc_hmm",
                    h5_w["final_payload"].get("retrieved_document_ids") or [],
                )

                # 재게시(published) -> 즉시 재검색 가능
                meta_p, snap_p = engine.set_document_status("base_doc_hmm", "published")
                self.assertEqual(meta_p.status, "published")
                self.assertIn("base_doc_hmm", snap_p.active_doc_ids)
                hyb_p = snap_p.hybrid_retriever.search("HMM 컨테이너 매출액", top_k=3)
                self.assertEqual(hyb_p["retrieved_document_ids"][0], "base_doc_hmm")

                # 수정본 단건 복원 + 신규 문서 단건 삭제 + 전체 reset
                engine.update_document("base_doc_hmm", text="## 정정\n임시 수정 본문")
                custom_meta, _ = engine.create_document(
                    company="알파테크",
                    doc_type="분기보고서",
                    title="알파테크 분기보고서",
                    text="## 매출\n알파테크 매출 100억원",
                )
                action_restore, snap_restored = engine.delete_or_restore_document("base_doc_hmm")
                self.assertEqual(action_restore, "restored")
                self.assertIn("10,147,727", snap_restored.all_docs_by_id["base_doc_hmm"].text)
                self.assertFalse(snap_restored.all_docs_by_id["base_doc_hmm"].is_modified)

                # 미수정 기본 공시 삭제 시도는 거부되어야 한다.
                with self.assertRaises(DocumentOverlayError):
                    engine.delete_or_restore_document("base_doc_hmm")

                action_del, snap_del = engine.delete_or_restore_document(custom_meta.document_id)
                self.assertEqual(action_del, "deleted")
                self.assertNotIn(custom_meta.document_id, snap_del.all_docs_by_id)

                # reset_all은 모든 Overlay를 비우고 corpus_rev를 단조 증가시켜야 한다.
                prev_rev = snap_del.corpus_rev
                engine.create_document(
                    company="베타바이오",
                    doc_type="사업보고서",
                    title="베타바이오 사업보고서",
                    text="## 신약\n임상 3상 완료",
                )
                snap_reset = engine.reset_all()
                self.assertGreater(snap_reset.corpus_rev, prev_rev)
                self.assertEqual(snap_reset.custom_doc_count, 0)
                self.assertEqual(snap_reset.modified_base_count, 0)
                self.assertEqual(snap_reset.withdrawn_count, 0)
            finally:
                engine.store.close()

    def test_corpus_rev_invalidates_h5_tool_cache_immediately(self) -> None:
        """문서 변경으로 corpus_rev가 증가하면 PrecisionToolClient 캐시가 즉시 무효화되어야 한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            direct_calls: list[int] = []

            def _simple_transport(*, history, reasoning_effort, force_commit, tools):
                direct_calls.append(len(direct_calls) + 1)
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": f"c_{len(direct_calls)}",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [],
                                    "confidence": "high",
                                    "sufficiency": "sufficient",
                                    "generation_mode": "p0lock",
                                    "clarify_message": None,
                                }
                            ),
                        }
                    ],
                    {"input_tokens": 10, "output_tokens": 5, "reasoning_tokens": 0},
                )

            client = PrecisionToolClient(
                cache_dir=tmp_path / "h5_tool_cache",
                transport=_simple_transport,
            )
            sample_history = [{"role": "user", "content": "동일한 질문 입력"}]

            # corpus_rev=0 첫 호출(미스) -> 두 번째 호출(히트)
            _, m1 = client.call_step(history=sample_history, reasoning_effort="none", corpus_rev=0)
            _, m2 = client.call_step(history=sample_history, reasoning_effort="none", corpus_rev=0)
            self.assertFalse(m1["cache_hit"])
            self.assertTrue(m2["cache_hit"])
            self.assertEqual(len(direct_calls), 1)

            # corpus_rev=1 변경 -> 동일 history여도 즉시 캐시 미스 발생
            _, m3 = client.call_step(history=sample_history, reasoning_effort="none", corpus_rev=1)
            self.assertFalse(m3["cache_hit"])
            self.assertEqual(len(direct_calls), 2)

            # 워크플로 통합 경로에서도 문서 변경 시 즉시 캐시 미스 확인
            wf_calls: list[dict] = []
            wf_client = PrecisionToolClient(
                cache_dir=tmp_path / "h5_wf_cache",
                transport=_make_commit_transport(wf_calls),
            )
            engine, _, _ = self._build_engine(tmp_path, tool_client=wf_client)
            try:
                assert engine.snapshot.workflow is not None
                engine.snapshot.workflow.run_question(
                    "삼성전자 반도체 매출액은?",
                    mode="service",
                    run_options={"effort": "none", "max_steps": 2},
                )
                engine.snapshot.workflow.run_question(
                    "삼성전자 반도체 매출액은?",
                    mode="service",
                    run_options={"effort": "none", "max_steps": 2},
                )
                self.assertEqual(len(wf_calls), 1)

                # 다른 문서를 변경해 corpus_rev 증가 -> 동일 질문도 즉시 새 리비전으로 재호출
                engine.set_document_status("base_doc_hmm", "withdrawn")
                assert engine.snapshot.workflow is not None
                engine.snapshot.workflow.run_question(
                    "삼성전자 반도체 매출액은?",
                    mode="service",
                    run_options={"effort": "none", "max_steps": 2},
                )
                self.assertEqual(len(wf_calls), 2)
            finally:
                engine.store.close()

    def test_restart_restores_overlay_without_reembedding_and_reembeds_on_dim_mismatch(
        self,
    ) -> None:
        """재기동 시 차원이 일치하면 재임베딩 0회로 복원하고, 차원 불일치 시 자동 재임베딩해야 한다."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            engine1, _, _ = self._build_engine(tmp_path, dimensions=8)
            created, _ = engine1.create_document(
                company="네오에너지",
                doc_type="사업보고서",
                title="네오에너지 사업보고서",
                text="## 1. 핵심 사업\n퀀텀배터리 양산 매출 1,200억원",
            )
            engine1.set_document_status("base_doc_samsung", "withdrawn")
            rev_before = engine1.snapshot.corpus_rev
            engine1.store.close()

            # 1) 동일 차원(8)으로 재기동 -> Base 초기화 외 Overlay 재임베딩 0회여야 한다.
            docs = _base_sample_docs()
            catalog2 = StructureCatalog(docs)
            tags2 = {
                f.document_id: (deterministic_fallback_tag(f), "fallback") for f in catalog2.filings
            }
            sem_db2 = SemanticStructureDB(catalog2, tags2, db_path=None)
            baseline = load_baseline()
            bm25_2 = BM25RetrieverAssembler(docs, baseline=baseline)
            cfg8 = _make_rag_cfg(dimensions=8)
            enc2 = _CountingDenseEncoder(dimensions=8)
            hybrid2 = HybridContextualRetriever(
                catalog2,
                cfg8,
                chunk_strategy="blocks",
                vector_cache_dir=tmp_path / "vectors_8",
                use_dense=True,
                dense_encoder=enc2,
                sem_db=sem_db2,
            )
            enc2.passage_calls.clear()
            store2 = OverlayDocumentStore(tmp_path / "overlay_docs.sqlite3")
            engine2 = OverlayCorpusEngine(
                base_catalog=catalog2,
                base_sem_db=sem_db2,
                base_hybrid=hybrid2,
                base_bm25=bm25_2,
                store=store2,
                rag_cfg=cfg8,
                baseline=baseline,
            )
            try:
                self.assertEqual(enc2.passage_calls, [])
                self.assertEqual(engine2.snapshot.corpus_rev, rev_before)
                self.assertIn(created.document_id, engine2.snapshot.active_doc_ids)
                self.assertNotIn("base_doc_samsung", engine2.snapshot.active_doc_ids)
                res2 = engine2.snapshot.hybrid_retriever.search("네오에너지 퀀텀배터리", top_k=3)
                self.assertEqual(res2["retrieved_document_ids"][0], created.document_id)
            finally:
                engine2.store.close()

            # 2) 다른 차원(12)으로 재기동 -> Overlay 문서만 자동 재임베딩되고 SQLite BLOB이 갱신되어야 한다.
            cfg12 = _make_rag_cfg(dimensions=12)
            enc3 = _CountingDenseEncoder(dimensions=12)
            hybrid3 = HybridContextualRetriever(
                catalog2,
                cfg12,
                chunk_strategy="blocks",
                vector_cache_dir=tmp_path / "vectors_12",
                use_dense=True,
                dense_encoder=enc3,
                sem_db=sem_db2,
            )
            enc3.passage_calls.clear()
            store3 = OverlayDocumentStore(tmp_path / "overlay_docs.sqlite3")
            engine3 = OverlayCorpusEngine(
                base_catalog=catalog2,
                base_sem_db=sem_db2,
                base_hybrid=hybrid3,
                base_bm25=bm25_2,
                store=store3,
                rag_cfg=cfg12,
                baseline=baseline,
            )
            try:
                self.assertEqual(len(enc3.passage_calls), 1)
                reembedded_chunks = store3.load_chunks(created.document_id)
                self.assertTrue(reembedded_chunks)
                self.assertTrue(all(ch.embedding_dim == 12 for ch in reembedded_chunks))
                res3 = engine3.snapshot.hybrid_retriever.search("네오에너지 퀀텀배터리", top_k=3)
                self.assertEqual(res3["retrieved_document_ids"][0], created.document_id)
            finally:
                engine3.store.close()

    def test_custom_doc_limit_30_enforced(self) -> None:
        """신규 등록 문서가 max_custom_docs(30건) 상한을 초과하면 CustomDocumentLimitError가 발생해야 한다."""
        with TemporaryDirectory() as tmp:
            engine, _, _ = self._build_engine(Path(tmp), max_custom_docs=30)
            try:
                for idx in range(30):
                    engine.create_document(
                        company=f"테스트사{idx:02d}",
                        doc_type="주요사항보고서",
                        title=f"테스트 공시 {idx:02d}",
                        text=f"## 개요\n테스트사{idx:02d} 신규 공시 본문 {idx}",
                    )
                self.assertEqual(engine.snapshot.custom_doc_count, 30)

                with self.assertRaises(CustomDocumentLimitError) as ctx:
                    engine.create_document(
                        company="초과기업",
                        doc_type="주요사항보고서",
                        title="31번째 공시",
                        text="## 초과\n등록 불가 본문",
                    )
                self.assertEqual(ctx.exception.status_code, 400)
            finally:
                engine.store.close()

    def test_parse_uploaded_document_formats_and_limits(self) -> None:
        """.md/.txt/.pdf 파싱 성공과 용량·PDF 페이지 상한·손상·미지원·빈 본문 차단을 검증한다."""
        # .md 첫 헤더 제목 추출
        md_parsed = parse_uploaded_document(
            "report.md",
            "# 삼성전자 2026년 1분기 공시\n\n매출액은 70조원입니다.".encode(),
        )
        self.assertEqual(md_parsed.format, "md")
        self.assertEqual(md_parsed.suggested_title, "삼성전자 2026년 1분기 공시")
        self.assertIn("70조원", md_parsed.text)
        self.assertIsNone(md_parsed.page_count)

        # .txt UTF-8 BOM 포함 파싱
        txt_parsed = parse_uploaded_document(
            "hmm_notice.txt",
            "\ufeffHMM 컨테이너 운임 공시 본문".encode(),
        )
        self.assertEqual(txt_parsed.format, "txt")
        self.assertEqual(txt_parsed.suggested_title, "hmm_notice")
        self.assertIn("HMM 컨테이너", txt_parsed.text)

        # .pdf 정상 추출
        pdf_bytes = _make_sample_pdf_bytes(["FinDart Filing Page 1", "Revenue 12345 KRW"])
        pdf_parsed = parse_uploaded_document("filing_2026.pdf", pdf_bytes, max_pdf_pages=10)
        self.assertEqual(pdf_parsed.format, "pdf")
        self.assertEqual(pdf_parsed.page_count, 2)
        self.assertIn("FinDart Filing Page 1", pdf_parsed.text)
        self.assertIn("Revenue 12345 KRW", pdf_parsed.text)

        # 용량 초과 -> 413 UploadTooLargeError
        with self.assertRaises(UploadTooLargeError) as ctx_size:
            parse_uploaded_document("big.txt", b"a" * 2048, max_bytes=1024)
        self.assertEqual(ctx_size.exception.status_code, 413)

        # PDF 페이지 상한 초과 -> DocumentParseError
        many_pages_pdf = _make_sample_pdf_bytes([f"Page {i}" for i in range(5)])
        with self.assertRaises(DocumentParseError):
            parse_uploaded_document("many.pdf", many_pages_pdf, max_pdf_pages=3)

        # 손상 PDF -> DocumentParseError
        with self.assertRaises(DocumentParseError):
            parse_uploaded_document("corrupt.pdf", b"%PDF-1.4\nnot-a-valid-pdf")

        # 미지원 확장자 -> UnsupportedDocumentFormatError
        with self.assertRaises(UnsupportedDocumentFormatError):
            parse_uploaded_document("archive.docx", b"binary")

        # 빈 본문 -> DocumentParseError
        with self.assertRaises(DocumentParseError):
            parse_uploaded_document("empty.md", b"   \n\t  ")

    def test_concurrent_reads_during_mutations_are_snapshot_safe(self) -> None:
        """RLock 직렬화 쓰기와 불변 스냅샷 교체 중 동시 검색 읽기가 예외 없이 일관성을 유지해야 한다."""
        with TemporaryDirectory() as tmp:
            engine, _, _ = self._build_engine(Path(tmp))
            errors: list[Exception] = []
            stop_flag = threading.Event()

            def _reader() -> None:
                try:
                    while not stop_flag.is_set():
                        snap = engine.snapshot
                        hyb = snap.hybrid_retriever.search("HMM 컨테이너 매출", top_k=3)
                        bm25 = snap.bm25_assembler.search("삼성전자 반도체", top_k=3)
                        for did in hyb["retrieved_document_ids"]:
                            assert did in snap.catalog.filings_by_id
                        for did, _ in bm25["results"]:
                            assert did in snap.active_doc_ids
                except Exception as exc:  # pragma: no cover - 실패 탐지용
                    errors.append(exc)

            readers = [threading.Thread(target=_reader) for _ in range(3)]
            for th in readers:
                th.start()
            try:
                for idx in range(6):
                    meta, _ = engine.create_document(
                        company=f"동시성기업{idx}",
                        doc_type="사업보고서",
                        title=f"동시성 테스트 {idx}",
                        text=f"## 요약\n동시성기업{idx} 매출 {idx + 1}00억원",
                    )
                    engine.update_document(
                        meta.document_id,
                        text=f"## 정정\n동시성기업{idx} 정정 매출 {idx + 2}00억원",
                    )
                    engine.set_document_status(meta.document_id, "withdrawn")
                    engine.delete_or_restore_document(meta.document_id)
            finally:
                stop_flag.set()
                for th in readers:
                    th.join(timeout=5.0)
                engine.store.close()

            self.assertEqual(errors, [])

    def test_document_service_crud_and_snapshot_callback(self) -> None:
        """DocumentService가 필터·집계·비동기 CRUD 및 on_snapshot_updated 콜백을 일관되게 처리해야 한다."""
        with TemporaryDirectory() as tmp:
            engine, _, _ = self._build_engine(Path(tmp))
            received_revs: list[int] = []

            def _on_snapshot(snapshot: OverlaySearchSnapshot) -> None:
                received_revs.append(snapshot.corpus_rev)

            settings = ServiceSettings(runtime_dir=Path(tmp))
            service = DocumentService(
                settings,
                overlay_engine=engine,
                on_snapshot_updated=_on_snapshot,
            )
            try:
                catalog = service.list_documents(company="HMM")
                self.assertEqual(catalog.total, 1)
                self.assertEqual(catalog.items[0].document_id, "base_doc_hmm")

                companies = service.list_companies()
                self.assertEqual(companies.total_companies, 2)

                async def _run_mutations() -> None:
                    created = await service.create_document(
                        DocumentCreateRequest(
                            company="신규발행사",
                            doc_type="사업보고서",
                            title="신규발행사 2025 사업보고서",
                            text="## 1. 실적\n신규발행사 영업이익 500억원",
                        )
                    )
                    self.assertEqual(created.action, "created")
                    assert created.document_id is not None
                    doc_id = created.document_id

                    updated = await service.update_document(
                        doc_id,
                        DocumentUpdateRequest(text="## 1. 실적 정정\n신규발행사 영업이익 550억원"),
                    )
                    self.assertEqual(updated.action, "updated")
                    self.assertEqual(updated.document.version if updated.document else 0, 2)

                    withdrawn = await service.set_document_status(doc_id, "withdrawn")
                    self.assertEqual(withdrawn.action, "status_changed")
                    self.assertEqual(service.list_documents(status="withdrawn").total, 1)

                    deleted = await service.delete_or_restore_document(doc_id)
                    self.assertEqual(deleted.action, "deleted")

                    parsed = await service.parse_uploaded_document(
                        "sample.md",
                        "# 테스트 공시\n본문 내용".encode(),
                    )
                    self.assertEqual(parsed.suggested_title, "테스트 공시")

                    reset_res = await service.reset_documents()
                    self.assertEqual(reset_res.action, "reset")

                asyncio.run(_run_mutations())
                # create, update, set_status, delete, reset 총 5회 스냅샷 콜백 호출
                self.assertEqual(len(received_revs), 5)
                self.assertEqual(received_revs, sorted(received_revs))
            finally:
                engine.store.close()


if __name__ == "__main__":
    unittest.main()
