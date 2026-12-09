"""v14 RAG 다중 후보 판별 + Post-Think 무압축 정제셋·예산 가드레일 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v14_rag_postthink import (  # noqa: E402
    BM25MultiDocAssembler,
    V14_DEFAULT_SUITE,
    clean_uncompressed_target,
    focus_table_preserving_excerpt,
    is_stripped_header_artifact,
)
from src.evaluation import text_hash  # noqa: E402
from src.evaluation.packet import input_contexts  # noqa: E402


class V14RagPostThinkTests(unittest.TestCase):
    """v14 데이터 정제·다중 공시 문맥 조립·평가 패킷 호환성·예산 잠금을 검증한다."""

    def test_quarantine_stripped_header_artifacts(self) -> None:
        """HF 헤더 절단으로 정답 도출이 불가능해진 H2·청크·초단문 표제 문항만 정확히 격리해야 한다."""
        self.assertTrue(
            is_stripped_header_artifact(
                "이 문서는 전체 문서의 몇 번째 청크에 해당하는가?",
                "**[종속회사 및 해외지점의 영업계획, 전략 등 향후 전망]**",
            )
        )
        self.assertTrue(
            is_stripped_header_artifact(
                "해당 청크가 포함된 대제목 (H2) 과 소제목은 각각 무엇인가?",
                "**[종속회사 및 해외지점의 영업계획, 전략 등 향후 전망]**",
            )
        )
        self.assertTrue(
            is_stripped_header_artifact(
                "본 보고서를 제출한 회사는 어디인가?",
                "기업지배구조보고서 신고서",
            )
        )
        self.assertFalse(
            is_stripped_header_artifact(
                "중요한 시설투자 중 향후 투자액이 가장 큰 사업과 그 규모는 무엇인가?",
                "(단위: 백만원)\n| 사업명 | 향후 투자액 |\n| --- | --- |\n| 서울인천 사옥 | 24,603 |\n"
                + ("본문 보충 설명 줄입니다.\n" * 6),
            )
        )

    def test_uncompressed_clean_preserves_completeness_and_strips_prefix(self) -> None:
        """비근거 회사명·공시명 서두는 제거하되 다중 불릿 항목과 핵심 수치·%p 단위는 압축 없이 보존해야 한다."""
        raw_ans = (
            "삼성전자 기업지배구조보고서공시에 따르면 사외이사 참석 현황은 다음과 같습니다.\n"
            "- 유명희 이사: 100.0% (+2.5%p 증가, 8회 전부 참석)\n"
            "- 조혜경 이사: 100.0% (8회 전부 참석)\n"
            "- 이사회 총 개최 횟수: 8회 (결산 4회, 수시 4회)\n"
            "출처: 삼성전자 2024년 기업지배구조보고서"
        )
        ctx = (
            "| 성명 | 참석률 | 개최횟수 |\n| --- | --- | --- |\n"
            "| 유명희 | 100.0% (+2.5%p) | 8회 (결산 4회, 수시 4회) |\n"
            "| 조혜경 | 100.0% | 8회 |"
        )
        cleaned = clean_uncompressed_target(raw_ans, company="삼성전자", context=ctx)
        self.assertNotIn("삼성전자", cleaned[:45])
        self.assertNotIn("출처:", cleaned)
        for token in ("유명희", "조혜경", "100.0%", "+2.5%p", "결산 4회", "수시 4회"):
            self.assertIn(token, cleaned)

    def test_table_header_preservation_and_rag_packet_compatibility(self) -> None:
        """긴 표 중간을 발췌할 때 단위와 표 머리글을 보존하고 공식 RAG 평가 패킷 검증을 통과해야 한다."""
        filler = "\n".join(f"| 일반항목{i} | 100 | 200 |" for i in range(1, 45))
        long_doc = (
            "### 마. 영업실적\n"
            "(단위 : 백만원)\n"
            "| 구분 | 제24기 | 제23기 |\n"
            "| --- | --- | --- |\n"
            f"{filler}\n"
            "| 대손상각비 | 882,132 | 1,513,261 |\n"
            "| 충당금적립전이익 | 5,310,000 | 5,950,000 |\n"
        )
        exc = focus_table_preserving_excerpt(
            long_doc,
            "제23기~제24기 대손상각비 변동 추이와 충당금적립전이익은?",
            max_chars=420,
        )
        self.assertLessEqual(len(exc), 420)
        self.assertIn("단위", exc)
        self.assertIn("| 구분 | 제24기 | 제23기 |", exc)
        self.assertIn("882,132", exc)

        sample_docs = [
            {
                "document_id": "doc_kb",
                "text": long_doc,
                "source_references": [
                    {"source_doc_id": 160005, "company": "국민은행", "doc_type": "사업보고서"}
                ],
            },
            {
                "document_id": "doc_lge",
                "text": "당사의 제24기 연구개발비는 4,200,000백만원입니다.",
                "source_references": [
                    {"source_doc_id": 72005, "company": "LG전자", "doc_type": "사업보고서"}
                ],
            },
        ]
        assembler = BM25MultiDocAssembler(sample_docs, top_k=2, total_char_budget=900)
        bundle = assembler.assemble(
            "제23기~제24기 대손상각비 변동 추이와 충당금적립전이익은?"
        )
        self.assertEqual(len(bundle["contexts"]), 2)
        self.assertIn("[후보 문서 1] 문서 제목: 국민은행 사업보고서", bundle["contexts"][0]["text"])
        pred_record = {
            "contexts": [
                {"document_id": c["document_id"], "text": c["text"]}
                for c in bundle["contexts"]
            ],
            "context_sha256": text_hash(
                "\n\n".join(c["text"] for c in bundle["contexts"])
            ),
        }
        verified = input_contexts(
            pred_record,
            "rag",
            {"document_id": "doc_kb"},
            {d["document_id"]: d for d in sample_docs},
        )
        self.assertEqual(len(verified), 2)
        self.assertEqual(verified[0]["document_id"], "doc_kb")

    def test_v14_suite_config_budget_and_team_locks(self) -> None:
        """v14 스위트 설정이 r<=16, batch_size=1 및 $5 미만 하드 예산 상한을 준수해야 한다."""
        suite = json.loads(V14_DEFAULT_SUITE.read_text(encoding="utf-8"))
        budget = suite["budget_guard"]
        self.assertLessEqual(float(budget["hard_cap_usd"]), 4.5)
        self.assertLess(float(budget["hard_cap_usd"]), 5.0)
        for cand in suite["sft_candidates"]:
            tr = cand["training"]
            self.assertLessEqual(int(tr["r"]), 16)
            self.assertEqual(int(tr["per_device_train_batch_size"]), 1)


if __name__ == "__main__":
    unittest.main()
