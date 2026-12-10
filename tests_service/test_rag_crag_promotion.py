"""승격된 공용 src/rag/crag 패키지 및 교체형 DenseEncoder 단위 회귀 테스트."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np

from src.rag.crag import (
    DenseEncoder,
    FilingStructure,
    HybridContextualRetriever,
    KureEncoder,
    LunaClient,
    OpenAIDenseEncoder,
    PrecisionSpanWorkflow,
    PrecisionToolClient,
    SemanticStructureDB,
    StructureCatalog,
    assemble_small_to_big_excerpt,
    build_dense_encoder,
    route_query,
)
from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.config import ServiceSettings


def _sample_docs() -> list[dict]:
    """구조 파싱·하이브리드 검색·멀티턴 라우팅 검증용 합성 공시 문서 목록을 반환한다."""
    hmm_text = "\n".join(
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
    sec_text = "\n".join(
        [
            "## 1. 반도체 부문",
            "(단위 : 억원)",
            "| 구분 | 2024년 | 2023년 |",
            "| --- | ---: | ---: |",
            "| DS | 111,100 | 66,590 |",
            "| 합계 | 300,870 | 258,935 |",
            "## 2. 연구개발",
            "삼성전자 당기 연구개발비는 34조원이며 321단 낸드 양산을 추진 중이다.",
        ]
    )
    kia_text = "\n".join(
        [
            "## 1. 생산실적",
            "기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.",
        ]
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
            "document_id": "doc_sec_2",
            "text": sec_text,
            "source_references": [
                {"source_doc_id": 5001, "company": "삼성전자", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_kia_3",
            "text": kia_text,
            "source_references": [
                {"source_doc_id": 184001, "company": "기아", "doc_type": "사업보고서"}
            ],
        },
    ]


class _MockDenseEncoder:
    """외부 네트워크나 GPU 없이 DenseEncoder 프로토콜을 만족하는 결정론적 모의 인코더."""

    model_name = "mock-dense"
    dimensions = 8
    dtype = "float32"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        if "컨테이너" in text or "기타" in text or "HMM" in text:
            vec[0] = 1.0
        if "낸드" in text or "반도체" in text or "삼성전자" in text:
            vec[1] = 1.0
        if "기아" in text or "생산실적" in text:
            vec[2] = 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[7] = 1.0
        return vec / np.linalg.norm(vec)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 목록을 정규화된 2차원 float32 임베딩 행렬로 변환한다."""
        return np.vstack([self._embed(t) for t in texts]).astype(np.float32, copy=False)

    def encode_query(self, query: str) -> np.ndarray:
        """단일 질의를 정규화된 1차원 float32 임베딩 벡터로 변환한다."""
        return self._embed(query)


class RagCragPromotionTest(unittest.TestCase):
    """src/rag/crag 승격 핵심 모듈 및 교체형 DenseEncoder 동작을 검증한다."""

    def _make_cfg(self, *, backend: str = "kure") -> dict:
        return {
            "dense": {
                "backend": backend,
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
                "model": "gpt-6-luna",
                "default_effort": "low",
                "max_output_tokens": 800,
                "adaptive_skip_margin": 0.18,
            },
            "crag": {"max_hops": 1, "default_mode": "service"},
        }

    def test_structure_parsing_and_table_preserving_excerpt(self):
        """공시 표 단위·합계행·각주 구조 파싱과 좁은 예산 내 표 보존 발췌를 검증한다."""
        docs = _sample_docs()
        filing = FilingStructure(docs[0])
        self.assertEqual(len(filing.tables), 1)
        tbl = filing.tables[0]
        self.assertEqual(tbl.unit_line, 1)
        self.assertIn(6, tbl.total_rows)
        self.assertIn(5, tbl.footnote_links)
        self.assertEqual(tbl.footnote_links[5], (8,))

        excerpt, line_nos = assemble_small_to_big_excerpt(
            filing,
            "HMM 기타 부문 매출액과 각주는?",
            hit_chunks=[],
            max_chars=420,
        )
        self.assertGreater(len(line_nos), 0)
        self.assertIn("(단위 : 백만원, %)", excerpt)
        self.assertIn("합계", excerpt)
        self.assertIn("(*2)", excerpt)

    def test_hybrid_rrf_retrieval_and_multiturn_routing_slots(self):
        """하이브리드 RRF 검색과 멀티턴 슬롯 유지·후속 질의 확장 동작을 검증한다."""
        docs = _sample_docs()
        catalog = StructureCatalog(docs)
        cfg = self._make_cfg()
        encoder = _MockDenseEncoder()
        self.assertIsInstance(encoder, DenseEncoder)

        with TemporaryDirectory() as tmp:
            retriever = HybridContextualRetriever(
                catalog,
                cfg,
                chunk_strategy="atomic",
                vector_cache_dir=Path(tmp),
                use_dense=True,
                dense_encoder=encoder,
            )
            res = retriever.search("삼성전자 321단 낸드 연구개발비는?", top_k=3)
            self.assertEqual(res["retrieved_document_ids"][0], "doc_sec_2")
            self.assertEqual(res["filter_company"], "삼성전자")

            # 1턴 라우팅 후 2턴 생략 질의에서 직전 발행사 슬롯이 유지되는지 검증한다.
            r1 = route_query(
                "HMM 기타 부문 매출액은?",
                {},
                catalog,
                cfg,
                mode="service",
            )
            self.assertEqual(r1["action"], "search")
            self.assertEqual(r1["company"], "HMM")

            r2 = route_query(
                "그럼 전기 매출액은?",
                {"plan": r1},
                catalog,
                cfg,
                mode="service",
            )
            self.assertEqual(r2["action"], "search")
            self.assertEqual(r2["company"], "HMM")

            # 서비스 모드 H5 PrecisionSpanWorkflow가 멀티턴 슬롯을 이어받아 컨텍스트를 조립하는지 검증한다.
            sem_db = SemanticStructureDB.load_for_runtime(
                catalog, Path(tmp) / "promo_catalog_v2.sqlite3"
            )

            def _commit_kia(**kwargs):
                return (
                    [
                        {
                            "type": "function_call",
                            "call_id": "call_promo_kia",
                            "name": "commit_evidence",
                            "arguments": json.dumps(
                                {
                                    "evidences": [
                                        {
                                            "doc_id": "doc_kia_3",
                                            "line_ranges": [{"start_line": 1, "end_line": 2}],
                                            "reason": "기아 생산실적",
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

            wf = PrecisionSpanWorkflow(
                sem_db,
                retriever,
                cfg,
                tool_client=PrecisionToolClient(transport=_commit_kia),
            )
            out1 = wf.run_question(
                "기아 2024년 생산실적은?",
                thread_id="t-promo-1",
                mode="service",
                run_options={"effort": "none", "max_steps": 2, "span_policy": "balanced"},
            )
            self.assertEqual(out1["status"], "ok")
            self.assertIn("doc_kia_3", out1["search_result"]["retrieved_document_ids"])
            self.assertTrue(
                any("2,792,385대" in c["excerpt"] for c in out1["final_payload"]["contexts"])
            )

            out2 = wf.run_question(
                "그 회사 공시 다시 보여줘",
                thread_id="t-promo-1",
                mode="service",
                slot_state={"plan": out1["routing_plan"]},
                run_options={"effort": "none", "max_steps": 2, "span_policy": "balanced"},
            )
            self.assertEqual(out2["routing_plan"]["company"], "기아")

    def test_pluggable_dense_encoders_kure_and_openai_with_mocks(self):
        """KureEncoder(v3/v2/v1), OpenAIDenseEncoder, build_dense_encoder 팩토리를 모의로 검증한다."""
        # 1) OpenAIDenseEncoder: 모의 클라이언트로 배치 분할·L2 정규화·질의 캐시를 검증한다.
        fake_client = MagicMock()

        def _fake_create(*, model: str, input: list[str], **kwargs):
            data = [
                SimpleNamespace(index=i, embedding=[3.0, 4.0, 0.0, 0.0]) for i in range(len(input))
            ]
            return SimpleNamespace(data=data)

        fake_client.embeddings.create.side_effect = _fake_create
        openai_cfg = {
            "backend": "openai",
            "model": "text-embedding-3-small",
            "dimensions": 4,
            "batch_size": 2,
        }
        oa_enc = build_dense_encoder(openai_cfg, client=fake_client)
        self.assertIsInstance(oa_enc, OpenAIDenseEncoder)
        self.assertIsInstance(oa_enc, DenseEncoder)

        vecs = oa_enc.encode_passages(["문장1", "문장2", "문장3"])
        self.assertEqual(vecs.shape, (3, 4))
        self.assertEqual(vecs.dtype, np.float32)
        np.testing.assert_allclose(vecs[0], np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32))
        self.assertEqual(fake_client.embeddings.create.call_count, 2)

        q1 = oa_enc.encode_query("매출액")
        q2 = oa_enc.encode_query("매출액")
        np.testing.assert_allclose(q1, q2)
        # 동일 질의는 lru_cache로 재호출되지 않아야 한다.
        self.assertEqual(fake_client.embeddings.create.call_count, 3)

        # 2) KureEncoder: KURE-v3/v2/v1 설정을 모의 SentenceTransformer로 검증한다.
        fake_st_cls = MagicMock()
        fake_model = MagicMock()
        fake_model.get_embedding_dimension.return_value = 4
        fake_model.encode.side_effect = lambda texts, **kwargs: np.tile(
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1)
        )
        fake_st_cls.return_value = fake_model

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            float32="torch.float32",
            bfloat16="torch.bfloat16",
        )
        fake_st_mod = SimpleNamespace(SentenceTransformer=fake_st_cls)

        with patch.dict(
            sys.modules,
            {"torch": fake_torch, "sentence_transformers": fake_st_mod},
        ):
            for model_id, rev in (
                ("nlpai-lab/KURE-v3", "73d5e710bc0b1f324a60746922cbad6d38f480d4"),
                ("nlpai-lab/KURE-v2", None),
                ("nlpai-lab/KURE-v1", None),
            ):
                kure_cfg = {
                    "backend": "kure",
                    "model": model_id,
                    "revision": rev,
                    "dimensions": 4,
                    "max_tokens": 512,
                    "batch_size": 2,
                }
                k_enc = build_dense_encoder(kure_cfg, device="cpu")
                self.assertIsInstance(k_enc, KureEncoder)
                self.assertIsInstance(k_enc, DenseEncoder)
                p_vecs = k_enc.encode_passages(["공시 지문"])
                self.assertEqual(p_vecs.shape, (1, 4))
                q_vec = k_enc.encode_query("공시 질의")
                self.assertEqual(q_vec.shape, (4,))

        # 3) 알 수 없는 백엔드는 ValueError를 발생시켜야 한다.
        with self.assertRaises(ValueError):
            build_dense_encoder({"backend": "unknown_backend", "model": "x", "dimensions": 4})

    def test_kure_encoder_respects_explicit_cpu_dtype_and_rejects_invalid(self):
        """KureEncoder는 CPU에서도 명시적 dtype(bfloat16)을 존중하고 미지원 dtype은 거부해야 한다."""
        fake_st_cls = MagicMock()
        fake_model = MagicMock()
        fake_model.get_embedding_dimension.return_value = 4
        fake_st_cls.return_value = fake_model

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            float32="torch.float32",
            bfloat16="torch.bfloat16",
        )
        fake_st_mod = SimpleNamespace(SentenceTransformer=fake_st_cls)

        with patch.dict(
            sys.modules,
            {"torch": fake_torch, "sentence_transformers": fake_st_mod},
        ):
            enc_bf16 = build_dense_encoder(
                {
                    "backend": "kure",
                    "model": "nlpai-lab/KURE-v3",
                    "dimensions": 4,
                    "dtype": "bfloat16",
                },
                device="cpu",
            )
            self.assertEqual(enc_bf16.dtype, "bfloat16")
            _, kwargs = fake_st_cls.call_args
            self.assertEqual(kwargs["model_kwargs"], {"dtype": "torch.bfloat16"})

            enc_auto = build_dense_encoder(
                {
                    "backend": "kure",
                    "model": "nlpai-lab/KURE-v3",
                    "dimensions": 4,
                    "dtype": "auto",
                },
                device="cpu",
            )
            self.assertEqual(enc_auto.dtype, "float32")

            with self.assertRaises(ValueError):
                build_dense_encoder(
                    {
                        "backend": "kure",
                        "model": "nlpai-lab/KURE-v3",
                        "dimensions": 4,
                        "dtype": "fp8",
                    },
                    device="cpu",
                )

    def test_explicit_dense_api_key_forwarding_without_ambient_env(self):
        """환경변수 OPENAI_API_KEY가 없어도 오케스트레이터와 검색기가 명시적 dense_api_key를 전달해야 한다."""
        docs = _sample_docs()
        captured_kwargs: list[dict] = []

        class _FakeOpenAI:
            def __init__(self, **kwargs):
                captured_kwargs.append(dict(kwargs))
                self.embeddings = SimpleNamespace(create=self._create_embeddings)

            @staticmethod
            def _create_embeddings(*, model: str, input: list[str], **kwargs):
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(index=i, embedding=[1.0, 0.0, 0.0, 0.0])
                        for i in range(len(input))
                    ]
                )

        fake_openai_mod = SimpleNamespace(OpenAI=_FakeOpenAI)
        clean_env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}

        with TemporaryDirectory() as tmp:
            runtime_dir = Path(tmp) / "runtime"
            settings = ServiceSettings(
                env_name="test",
                tutor_llm_provider="mock",
                default_profile="hybrid_no_luna",
                dense_backend="openai",
                dense_model="text-embedding-3-small",
                dense_cache_dir=runtime_dir / "vectors",
                runtime_dir=runtime_dir,
                langfuse_enabled=False,
                openai_api_key="sk-explicit-service-key-999",
            )
            cfg = self._make_cfg(backend="openai")
            cfg["dense"]["model"] = "text-embedding-3-small"
            cfg["dense"]["dimensions"] = 4

            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch.dict(sys.modules, {"openai": fake_openai_mod}),
            ):
                orchestrator = FinDartChatOrchestrator(
                    settings,
                    docs=docs,
                    rag_cfg=cfg,
                    use_dense=True,
                )
                orchestrator.initialize()
                self.assertTrue(orchestrator.is_ready)
                self.assertEqual(len(captured_kwargs), 1)
                self.assertEqual(
                    captured_kwargs[0].get("api_key"),
                    "sk-explicit-service-key-999",
                )

    def test_loopback_base_url_enforces_trust_env_false(self):
        """OpenAIDenseEncoder와 LunaClient는 루프백 호스트에서만 httpx.Client(trust_env=False)를 적용해야 한다."""
        captured_kwargs: list[dict] = []

        class _FakeOpenAI:
            def __init__(self, **kwargs):
                captured_kwargs.append(dict(kwargs))

        fake_openai_mod = SimpleNamespace(OpenAI=_FakeOpenAI)
        dense_cfg = {
            "backend": "openai",
            "model": "text-embedding-3-small",
            "dimensions": 4,
        }

        real_httpx_client = httpx.Client

        with (
            patch.dict(sys.modules, {"openai": fake_openai_mod}),
            patch("httpx.Client", wraps=real_httpx_client) as mock_httpx_client,
        ):
            for loopback_url in (
                "http://127.0.0.1:8000/v1",
                "http://localhost:8000/v1",
                "http://[::1]:8000/v1",
            ):
                captured_kwargs.clear()
                mock_httpx_client.reset_mock()

                OpenAIDenseEncoder(
                    dense_cfg,
                    api_key="sk-loopback-test",
                    base_url=loopback_url,
                )
                self.assertEqual(len(captured_kwargs), 1)
                self.assertIn("http_client", captured_kwargs[0])
                self.assertIsInstance(captured_kwargs[0]["http_client"], real_httpx_client)
                self.assertEqual(mock_httpx_client.call_count, 1)
                self.assertIs(mock_httpx_client.call_args.kwargs.get("trust_env"), False)
                captured_kwargs[0]["http_client"].close()

                captured_kwargs.clear()
                mock_httpx_client.reset_mock()

                luna = LunaClient(
                    api_key="sk-loopback-test",
                    base_url=loopback_url,
                )
                luna._get_client()
                self.assertEqual(len(captured_kwargs), 1)
                self.assertIn("http_client", captured_kwargs[0])
                self.assertIsInstance(captured_kwargs[0]["http_client"], real_httpx_client)
                self.assertEqual(mock_httpx_client.call_count, 1)
                self.assertIs(mock_httpx_client.call_args.kwargs.get("trust_env"), False)
                captured_kwargs[0]["http_client"].close()

            # 외부 원격 호스트에는 강제 http_client를 주입하지 않는다.
            captured_kwargs.clear()
            mock_httpx_client.reset_mock()
            OpenAIDenseEncoder(
                dense_cfg,
                api_key="sk-remote-test",
                base_url="https://api.openai.com/v1",
            )
            LunaClient(
                api_key="sk-remote-test",
                base_url="https://api.openai.com/v1",
            )._get_client()
            self.assertEqual(len(captured_kwargs), 2)
            self.assertNotIn("http_client", captured_kwargs[0])
            self.assertNotIn("http_client", captured_kwargs[1])
            self.assertEqual(mock_httpx_client.call_count, 0)

    def test_build_dense_encoder_ignores_dense_backend_env(self):
        """build_dense_encoder는 비표준 DENSE_BACKEND 환경변수를 무시하고 명시 인자·dense_cfg만 사용한다."""
        fake_st_cls = MagicMock()
        fake_model = MagicMock()
        fake_model.get_embedding_dimension.return_value = 4
        fake_st_cls.return_value = fake_model

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            float32="torch.float32",
            bfloat16="torch.bfloat16",
        )
        fake_st_mod = SimpleNamespace(SentenceTransformer=fake_st_cls)

        with (
            patch.dict(os.environ, {"DENSE_BACKEND": "openai"}),
            patch.dict(sys.modules, {"torch": fake_torch, "sentence_transformers": fake_st_mod}),
        ):
            enc = build_dense_encoder({"model": "nlpai-lab/KURE-v3", "dimensions": 4}, device="cpu")
            self.assertIsInstance(enc, KureEncoder)

    def test_service_package_reexports_thread_diagnostics_response(self):
        """src.service 패키지는 ThreadDiagnosticsResponse를 import 및 __all__로 공개 재노출해야 한다."""
        import src.service as service_pkg
        from src.service.threads.schemas import ThreadDiagnosticsResponse

        self.assertIn("ThreadDiagnosticsResponse", service_pkg.__all__)
        self.assertIs(
            getattr(service_pkg, "ThreadDiagnosticsResponse", None), ThreadDiagnosticsResponse
        )


if __name__ == "__main__":
    unittest.main()
