"""FinDart RAG 6종 및 확인 질문 파이프라인 단위·규약 검증 테스트."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PACKAGE_PARENT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(PACKAGE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.aux_llm import AuxLLMClient  # noqa: E402
from rag.chunkers import NaiveChunker, StructureAwareChunker  # noqa: E402
from rag.config import ARTIFACTS_DIR, DocumentRecord  # noqa: E402
from rag.corpus_loader import load_isolated_train_dev  # noqa: E402
from rag.pipelines import (  # noqa: E402
    ChunkStore,
    run_m0_single_turn,
    run_m1_clarify_rule,
    run_m2_clarify_llm,
    run_r0_bm25,
    run_r3_contextual_parent_child,
    run_r4_query_transform,
    run_r5_crag_langgraph,
)
from rag.retrievers import (  # noqa: E402
    apply_soft_entity_boost,
    assemble_contexts,
    extract_subject_company,
)
from src.evaluation.constants import DEFAULT_CONFIG_DIR  # noqa: E402
from src.evaluation.io import text_hash  # noqa: E402
from src.evaluation.packet import packet  # noqa: E402


def _make_sample_docs() -> dict[str, DocumentRecord]:
    # 1) 본문에 회사명이 없고 표 위 3줄에 단위가 있으며 2단 서브헤더를 가진 대형 표 문서
    rows = "\n".join(
        f"| 항목{i:02d} | {100 + i} | {200 + i} | {300 + i} |"
        for i in range(1, 55)
    )
    text_hyundai = (
        "### 가. 주요 시설 현황\n\n"
        "세부 투자 내역은 아래 표를 참조하시기 바랍니다.\n"
        "(단위: 백만원)\n\n"
        "| 구분 | 2024년 | 2023년 | 합계 |\n"
        "| --- | ---: | ---: | ---: |\n"
        "| | 기초 | 기말 | 총계 |\n"
        f"{rows}\n"
    )
    doc_h_id = text_hash(text_hyundai)

    # 2) 거래 상대방(현대글로비스)과 본사(HMM)가 다른 공시 문서
    text_hmm = (
        "### 나. 장기 운송 계약\n\n"
        "당사(HMM)는 현대글로비스와 체결한 전용선 계약을 통해 철광석을 운송합니다.\n"
        "계약기간은 2024년 1월부터 10년이며 총 계약금액은 5,000억원입니다.\n"
    )
    doc_hmm_id = text_hash(text_hmm)

    # 3) SK텔레콤 / SK하이닉스 모호성 테스트용 문서
    text_skt = "2024년 연결기준 사업부문별 매출액은 유무선 통신 17조원입니다."
    doc_skt_id = text_hash(text_skt)
    text_hynix = "2024년 연결기준 사업부문별 매출액은 반도체 메모리 66조원입니다."
    doc_hynix_id = text_hash(text_hynix)

    return {
        doc_h_id: DocumentRecord(
            document_id=doc_h_id,
            text=text_hyundai,
            company="현대자동차",
            doc_type="사업보고서",
            doc_types=("사업보고서",),
            source_doc_ids=(101,),
            source_references=({"source_doc_id": 101, "company": "현대자동차", "doc_type": "사업보고서"},),
        ),
        doc_hmm_id: DocumentRecord(
            document_id=doc_hmm_id,
            text=text_hmm,
            company="HMM",
            doc_type="사업보고서",
            doc_types=("사업보고서",),
            source_doc_ids=(102,),
            source_references=({"source_doc_id": 102, "company": "HMM", "doc_type": "사업보고서"},),
        ),
        doc_skt_id: DocumentRecord(
            document_id=doc_skt_id,
            text=text_skt,
            company="SK텔레콤",
            doc_type="사업보고서",
            doc_types=("사업보고서",),
            source_doc_ids=(103,),
            source_references=({"source_doc_id": 103, "company": "SK텔레콤", "doc_type": "사업보고서"},),
        ),
        doc_hynix_id: DocumentRecord(
            document_id=doc_hynix_id,
            text=text_hynix,
            company="SK하이닉스",
            doc_type="사업보고서",
            doc_types=("사업보고서",),
            source_doc_ids=(104,),
            source_references=({"source_doc_id": 104, "company": "SK하이닉스", "doc_type": "사업보고서"},),
        ),
    }


class RagPipelineTest(unittest.TestCase):
    def test_dev100_has_zero_leakage(self) -> None:
        ids_path = ARTIFACTS_DIR / "dev100_ids.json"
        self.assertTrue(ids_path.exists(), "dev100_ids.json 파일이 필요합니다")
        dev100_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        self.assertEqual(len(dev100_ids), 100)

        isolated, _ = load_isolated_train_dev(include_calibration=True)
        isolated.assert_no_leakage(train_ids=[], dev_ids=dev100_ids)

        sets_dir = DEFAULT_CONFIG_DIR / "sets"
        for protected_name in ("test.json", "test-200.json", "sft-test-200.json", "calibration.json"):
            protected_ids = set(json.loads((sets_dir / protected_name).read_text(encoding="utf-8")))
            self.assertTrue(
                set(dev100_ids).isdisjoint(protected_ids),
                f"{protected_name} 와 Dev 100 사이에 문항 ID 겹침 발생",
            )

    def test_structure_aware_chunker_replicates_headers_and_units(self) -> None:
        docs = _make_sample_docs()
        hyundai_doc = next(d for d in docs.values() if d.company == "현대자동차")
        chunker = StructureAwareChunker(max_chunk_chars=900, atomic_table_max_chars=1200)
        chunks = chunker.chunk_document(hyundai_doc)

        table_chunks = [c for c in chunks if c.kind == "table"]
        self.assertGreaterEqual(len(table_chunks), 2, "대형 표가 여러 청크로 분할되어야 합니다")
        for tc in table_chunks:
            self.assertIn("회사명: 현대자동차", tc.raw_text)
            self.assertIn("공시종류: 사업보고서", tc.raw_text)
            self.assertIn("단위: 백만원", tc.raw_text)
            self.assertIn("| 구분 | 2024년 | 2023년 | 합계 |", tc.raw_text)
            self.assertIn("| | 기초 | 기말 | 총계 |", tc.raw_text)

    def test_soft_entity_boost_preserves_counterparty_docs(self) -> None:
        docs = _make_sample_docs()
        hmm_doc = next(d for d in docs.values() if d.company == "HMM")
        skt_doc = next(d for d in docs.values() if d.company == "SK텔레콤")

        chunker = StructureAwareChunker()
        hmm_chunk = chunker.chunk_document(hmm_doc)[0]
        skt_chunk = chunker.chunk_document(skt_doc)[0]

        from rag.config import RetrievedItem

        q = "현대글로비스와 체결한 전용선 계약기간은?"
        entity = extract_subject_company(q)
        boosted = apply_soft_entity_boost(
            [
                RetrievedItem(chunk=hmm_chunk, score=0.90),
                RetrievedItem(chunk=skt_chunk, score=0.10),
            ],
            entity,
            boost_weight=0.15,
        )
        # 거래 상대방(HMM 공시)이 하드 필터로 탈락하지 않고 1위를 유지해야 한다.
        self.assertEqual(boosted[0].chunk.company, "HMM")

    def test_pipelines_r0_to_r5_and_clarification_flow(self) -> None:
        docs = _make_sample_docs()
        naive_store = ChunkStore.build(
            "naive", docs, NaiveChunker(chunk_chars=900, overlap=100), use_kiwi=False, enable_dense=False
        )
        struct_store = ChunkStore.build(
            "struct", docs, StructureAwareChunker(max_chunk_chars=900, atomic_table_max_chars=1200), use_kiwi=False, enable_dense=False
        )
        aux = AuxLLMClient(backend="heuristic")

        out_r0 = run_r0_bm25(1, "현대글로비스와 체결한 전용선 계약기간은?", naive_store, docs)
        self.assertEqual(out_r0.contexts[0].document_id, out_r0.retrieved_document_ids[0])

        out_r3 = run_r3_contextual_parent_child(
            2, "주요 시설 현황 표에서 항목01의 2024년 수치는?", struct_store, docs
        )
        self.assertIn("단위: 백만원", out_r3.contexts[0].text)

        out_r4 = run_r4_query_transform(
            3, "전용선 계약기간 및 계약금액은?", struct_store, docs, aux_llm=aux
        )
        self.assertTrue(len(out_r4.contexts) >= 1)

        # R5 LangGraph: 1-hop sufficient 경로와 2-hop rewrite 경로 모두 점검한다.
        out_r5_1hop = run_r5_crag_langgraph(
            4, "전용선 계약기간은?", struct_store, docs, aux_llm=aux
        )
        self.assertEqual(out_r5_1hop.evidence_status, "sufficient")
        self.assertEqual(out_r5_1hop.crag_attempts, 1)

        # 낮은 점수를 강제해 2차 재검색 루프가 실제로 도는지 확인한다.
        out_r5_2hop = run_r5_crag_langgraph(
            5,
            "전용선 계약기간은?",
            struct_store,
            docs,
            aux_llm=aux,
            rerank_fn=lambda pairs: [0.05] * len(pairs),
        )
        self.assertEqual(out_r5_2hop.crag_attempts, 2)
        self.assertTrue(len(out_r5_2hop.rewritten_queries) >= 1)

        # M0 / M1 / M2 확인 질문 + 2턴 시뮬레이션 점검
        base_sk = run_r3_contextual_parent_child(
            6,
            "SK 2024년 연결기준 매출액은?",
            struct_store,
            docs,
            rerank_fn=lambda pairs: [0.5] * len(pairs),
        )
        m0 = run_m0_single_turn(base_sk)
        m1 = run_m1_clarify_rule(base_sk, "SK하이닉스", struct_store, docs)
        m2 = run_m2_clarify_llm(base_sk, "SK하이닉스", struct_store, docs, aux_llm=aux)

        self.assertFalse(m0.clarification_triggered)
        self.assertTrue(m1.clarification_triggered)
        self.assertTrue(m2.clarification_triggered)
        hynix_id = next(d.document_id for d in docs.values() if d.company == "SK하이닉스")
        self.assertEqual(m1.contexts[0].document_id, hynix_id)
        self.assertEqual(m2.contexts[0].document_id, hynix_id)

    def test_korean_comments_and_docstrings_in_rag_dir(self) -> None:
        from tests.test_repo_conventions import _find_english_comments

        rag_root = PACKAGE_PARENT / "rag"
        offenders: list[str] = []
        for py_file in sorted(rag_root.rglob("*.py")):
            offenders.extend(_find_english_comments(py_file))
        self.assertEqual(
            offenders,
            [],
            f"영문 전용 주석/docstring 발견: {offenders}",
        )

    def test_rag_output_compatible_with_evaluate_packet(self) -> None:
        # dev100_key.json이 존재할 때 M0 출력 포맷이 공식 packet(mode='rag')를 통과하는지 확인한다.
        key_path = ROOT / "data/experiments/chanyeongg3-design/rag/dev100_key.json"
        if not key_path.exists():
            self.skipTest("dev100_key.json이 아직 생성되지 않았습니다")
        key = json.loads(key_path.read_text(encoding="utf-8"))
        first_item = key["items"][0]
        qid = first_item["question_id"]
        doc_id = first_item["document_id"]

        tmp_pred = ROOT / "data/experiments/chanyeongg3-design/rag/_test_packet_pred.jsonl"
        ctx_text = "테스트용 문맥 본문입니다."
        row = {
            "question_id": qid,
            "run": "unit_test_rag",
            "status": "ok",
            "answer": "테스트 답변입니다.",
            "contexts": [{"document_id": doc_id, "text": ctx_text}],
            "context_sha256": text_hash(ctx_text),
            "retrieved_document_ids": [doc_id],
            "finish_reason": "stop",
            "generated_tokens": 10,
            "max_new_tokens": 1024,
        }
        tmp_pred.parent.mkdir(parents=True, exist_ok=True)
        tmp_pred.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            pack = packet(key, ROOT / "data/prepared", tmp_pred, mode="rag")
            self.assertEqual(pack["protocol"]["mode"], "rag")
            self.assertTrue(len(pack["cases"]) >= 1)
        finally:
            if tmp_pred.exists():
                tmp_pred.unlink()


if __name__ == "__main__":
    unittest.main()
