"""Step 2·3·4(routing_v2·luna_client·graph LangGraph 워크플로) 단위 회귀 테스트."""

from __future__ import annotations

import json
import unittest

import numpy as np

from experimentals.u_10o0o.rag.adaptive_crag.graph import AdaptiveCRAGWorkflow
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import HybridContextualRetriever
from src.rag.crag.luna_client import LunaClient
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import StructureCatalog


def _build_fixture_docs() -> list[dict]:
    hmm_text = "\n".join(
        [
            "## 1. 사업부문별 매출액",
            "(단위 : 백만원, %)",
            "| 사업부문 | 당기 매출액 | 당기 비중 | 전기 매출액 |",
            "| --- | ---: | ---: | ---: |",
            "| 컨테이너 | 10,147,727 | 86.73% | 8,200,000 |",
            "| 기타 | 215,063 | 1.84% | 193,300 |",
            "| 합계 | 11,700,224 | 100.00% | 8,400,969 |",
            "(*1) 기타 부문에는 터미널운영 및 임대사업이 포함됨",
        ]
    )
    kia_text = "\n".join(
        [
            "## 1. 2024년 생산실적",
            "기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.",
        ]
    )
    hmc_text = "\n".join(
        [
            "## 1. 해외 생산법인",
            "HMMA/HMGMA의 2024년 미국 현지 생산능력은 연 37만대 수준이다.",
        ]
    )
    skt_text = "\n".join(
        [
            "## 1. 연결 매출",
            "SK텔레콤의 2024년 연결 매출액은 17조 9,406억원이다.",
        ]
    )
    skh_text = "\n".join(
        [
            "## 1. 메모리 실적",
            "SK하이닉스의 2024년 HBM 매출 비중이 확대되었다.",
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
            "document_id": "doc_kia",
            "text": kia_text,
            "source_references": [
                {"source_doc_id": 184001, "company": "기아", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_hmc",
            "text": hmc_text,
            "source_references": [
                {"source_doc_id": 325001, "company": "현대자동차", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_skt",
            "text": skt_text,
            "source_references": [
                {"source_doc_id": 4001, "company": "SK텔레콤", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_skh",
            "text": skh_text,
            "source_references": [
                {"source_doc_id": 5001, "company": "SK하이닉스", "doc_type": "사업보고서"}
            ],
        },
    ]


class _DeterministicEncoder:
    """테스트용 고정 임베딩 생성기."""

    dtype = "float32"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(8, dtype=np.float32)
        for idx, kw in enumerate(("기타", "기아", "HMMA", "SK텔레콤", "SK하이닉스")):
            if kw in text:
                v[idx] = 1.0
        if float(np.linalg.norm(v)) == 0.0:
            v[7] = 1.0
        return v / np.linalg.norm(v)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])

    def encode_query(self, query: str) -> np.ndarray:
        return self._vec(query)


class Step2GraphTest(unittest.TestCase):
    def _make_cfg(self) -> dict:
        return {
            "dense": {
                "model": "fake",
                "revision": "1",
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
                "top_k": 5,
            },
            "assembly": {
                "top3_max_chars": 10800,
                "max_doc_chars": 5200,
                "preview_chars": 1200,
                "context_documents": 3,
            },
            "resolution": {"min_similarity": 0.65, "min_margin": 0.15, "adjacent_key_cost": 0.45},
            "luna": {"model": "gpt-6-luna", "default_effort": "low", "adaptive_skip_margin": 0.10},
            "crag": {"max_hops": 1, "default_mode": "service"},
        }

    def test_multiturn_routing_typo_confirm_history_expand_and_zero_catalog(self):
        docs = _build_fixture_docs()
        catalog = StructureCatalog(docs)
        cfg = self._make_cfg()
        ret = HybridContextualRetriever(
            catalog,
            cfg,
            chunk_strategy="atomic",
            use_dense=True,
            dense_encoder=_DeterministicEncoder(),
        )

        calls: list[dict] = []

        def fake_transport(**kwargs):
            calls.append(kwargs)
            name = kwargs["schema_name"]
            payload = json.loads(kwargs["input_text"])
            if name == "StageAPlan":
                q = payload["current_question"]
                if "1턴" in q:
                    return json.dumps(
                        {
                            "standalone_query": "HMM 당기 및 전기 기타 사업부문 매출 비중",
                            "action": "history_expand",
                            "history_turns_needed": [1],
                            "company_hint": "HMM",
                            "search_hints": ["기타", "합계"],
                            "clarify_message": None,
                        }
                    ), {"input_tokens": 100, "output_tokens": 30, "reasoning_tokens": 0}
                return json.dumps(
                    {
                        "standalone_query": "HMM 당기 기타 사업부문 매출 비중은?",
                        "action": "search",
                        "history_turns_needed": [],
                        "company_hint": "HMM",
                        "search_hints": ["기타"],
                        "clarify_message": None,
                    }
                ), {"input_tokens": 80, "output_tokens": 25, "reasoning_tokens": 0}

            cands = payload["candidates"]
            return json.dumps(
                {
                    "selected_docs": [
                        {
                            "doc_id": cands[0]["doc_id"],
                            "keep_mode": "full_focused",
                            "section_ids": [],
                            "table_ids": [],
                            "reason": "대상 회사 및 표 일치",
                        }
                    ],
                    "sufficiency": "sufficient",
                    "expand_requests": [],
                    "rewritten_query": None,
                    "generation_mode": "b512g",
                    "clarify_message": None,
                }
            ), {"input_tokens": 200, "output_tokens": 40, "reasoning_tokens": 10}

        luna = LunaClient(transport=fake_transport)
        wf = AdaptiveCRAGWorkflow(catalog, ret, cfg, luna=luna)

        # 1턴: 오타(HNN) -> HMM 추정 검색
        r1 = wf.run_turn(
            "HNN의 당기 기타 사업부문 매출 비중은?",
            thread_id="t1",
            mode="service",
            run_options={"use_luna": True, "use_stage_a": True},
        )
        self.assertEqual(r1["routing_plan"]["company"], "HMM")
        self.assertEqual(r1["routing_plan"]["raw"], "HNN")
        self.assertFalse(r1["routing_plan"]["user_confirmed"])
        self.assertEqual(r1["final_payload"]["contexts"][0]["document_id"], "doc_hmm")

        # 2턴: 재표시 -> 검색/Luna 0회 재사용
        prev_calls = len(calls)
        r2 = wf.run_turn("방금 답을 표로 다시 보여줘.", thread_id="t1", mode="service")
        self.assertEqual(r2["status"], "redisplay")
        self.assertEqual(len(calls), prev_calls)

        # 3턴: 확인
        r3 = wf.run_turn("응, HMM 맞아.", thread_id="t1", mode="service")
        self.assertEqual(r3["status"], "confirm")
        self.assertTrue(wf.threads["t1"]["slot_state"]["plan"]["user_confirmed"])

        # 4턴: 1턴 이력 온디맨드 확장
        r4 = wf.run_turn(
            "그럼 1턴에서 봤던 당기 비중과 비교해서 정리해 줘.",
            thread_id="t1",
            mode="service",
            run_options={"use_luna": True, "use_stage_a": True},
        )
        self.assertEqual(len(r4["extra_history_loaded"]), 1)
        self.assertEqual(r4["extra_history_loaded"][0]["turn"], 1)
        self.assertIn("[이전 턴 1 참고]", r4["final_payload"]["messages"][-1]["content"])

        # 5턴: 명시 출처 0건 카탈로그 차단
        r5 = wf.run_turn("HMM이 제출한 투자설명서에서만 찾아줘.", thread_id="t2", mode="service")
        self.assertEqual(r5["status"], "zero_catalog")

        # 6턴: 모호한 SK (서비스 모드 -> clarify, 배치 모드 -> search 폴백)
        r6_svc = wf.run_turn("SK의 2024년 매출은?", thread_id="t3", mode="service")
        self.assertEqual(r6_svc["status"], "clarify")
        r6_batch = wf.run_turn("SK의 2024년 매출은?", mode="batch_eval")
        self.assertEqual(r6_batch["status"], "ok")
        self.assertTrue(r6_batch["final_payload"]["contexts"])

    def test_crag_1hop_struct_expand_and_requery_bounds(self):
        docs = _build_fixture_docs()
        catalog = StructureCatalog(docs)
        cfg = self._make_cfg()
        ret = HybridContextualRetriever(
            catalog,
            cfg,
            chunk_strategy="atomic",
            use_dense=True,
            dense_encoder=_DeterministicEncoder(),
        )

        def expand_transport(**kwargs):
            payload = json.loads(kwargs["input_text"])
            cands = payload["candidates"]
            q = payload["question"]
            if "모호" in q:
                return json.dumps(
                    {
                        "selected_docs": [],
                        "sufficiency": "need_requery",
                        "expand_requests": [],
                        "rewritten_query": "기아 2024년 글로벌 생산실적",
                        "generation_mode": "p0lock",
                        "clarify_message": None,
                    }
                ), {"input_tokens": 120, "output_tokens": 30, "reasoning_tokens": 0}
            return json.dumps(
                {
                    "selected_docs": [
                        {
                            "doc_id": cands[0]["doc_id"],
                            "keep_mode": "full_focused",
                            "section_ids": [],
                            "table_ids": [],
                            "reason": "표 확인",
                        }
                    ],
                    "sufficiency": "need_struct_expand",
                    "expand_requests": [
                        {
                            "doc_id": cands[0]["doc_id"],
                            "action": "expand_table_totals",
                            "target_id": 0,
                        }
                    ],
                    "rewritten_query": None,
                    "generation_mode": "b512g",
                    "clarify_message": None,
                }
            ), {"input_tokens": 150, "output_tokens": 35, "reasoning_tokens": 5}

        wf = AdaptiveCRAGWorkflow(catalog, ret, cfg, luna=LunaClient(transport=expand_transport))

        out_exp = wf.run_turn(
            "HMM의 기타 비중은?",
            mode="batch_eval",
            run_options={"use_luna": True, "enable_crag": True},
        )
        self.assertEqual(out_exp["hop_count"], 1)
        self.assertEqual(out_exp["crag_action"], "struct_expand")
        self.assertIn("11,700,224", out_exp["final_payload"]["contexts"][0]["text"])

        out_req = wf.run_turn(
            "모호한 생산 숫자",
            mode="batch_eval",
            run_options={"use_luna": True, "enable_crag": True},
        )
        self.assertEqual(out_req["hop_count"], 1)
        self.assertEqual(out_req["crag_action"], "requery")
        self.assertEqual(out_req["final_payload"]["contexts"][0]["document_id"], "doc_kia")


if __name__ == "__main__":
    unittest.main()
