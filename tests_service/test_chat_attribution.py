"""결정론적 사후 근거 귀속 및 근거 부재 감지·보정(src/service/chat/attribution.py) 단위 테스트."""

from __future__ import annotations

import unittest

from src.service.chat.attribution import (
    attribute_sources_to_answer,
    enrich_short_no_evidence_answer,
    is_no_evidence_answer,
)
from src.service.chat.schemas import ChatResponse, SourceCitation


def _make_source(
    *,
    source_id: str,
    rank: int,
    document_id: str,
    company: str,
    doc_type: str = "사업보고서",
    title: str | None = None,
    excerpt: str,
    line_span: list[int] | None = None,
    excerpt_index: int | None = None,
    excerpt_label: str | None = None,
) -> SourceCitation:
    """테스트용 SourceCitation 픽스처를 생성한다."""
    return SourceCitation(
        source_id=source_id,
        rank=rank,
        document_id=document_id,
        company=company,
        doc_type=doc_type,
        title=title or f"{company} {doc_type}",
        excerpt=excerpt,
        line_span=line_span or [1, 5],
        score=1.0 / rank,
        excerpt_index=excerpt_index,
        excerpt_label=excerpt_label,
    )


class ChatStatusSchemaTest(unittest.TestCase):
    """ChatStatus에 'general' 상태가 정식 허용되는지 검증한다."""

    def test_chat_response_accepts_general_status(self) -> None:
        resp = ChatResponse(
            answer="안녕하세요! FinDart입니다.",
            sources=[],
            model_version="mock-v1",
            latency_ms=3.2,
            trace_id="trace-general-1",
            status="general",
            thread_id="thread-general-1",
        )
        self.assertEqual(resp.status, "general")
        self.assertEqual(resp.sources, [])


class NoEvidenceDetectionTest(unittest.TestCase):
    """근거 부재 감지(is_no_evidence_answer) 및 단답 보강(enrich_short_no_evidence_answer)을 검증한다."""

    def test_detects_pure_no_evidence_answers(self) -> None:
        cases = [
            "문서에 근거가 없습니다.",
            "제공된 문서에 근거가 없습니다.",
            "제공된 공시 문서에서 해당 내용을 확인할 수 없습니다.",
            "문서에 해당 정보가 기재되어 있지 않습니다.",
            "제공된 공시 자료에는 관련 내용이 포함되어 있지 않아 답변할 수 없습니다.",
            "제공된 문서에는 해당 수치가 포함되어 있지 않습니다.",
            "본문에 관련 내용이 언급되어 있지 않습니다.",
            "공시 자료에는 해당 항목이 명시되지 않았습니다.",
            "해당 내용은 기재되어 있지 않습니다.",
            "요청하신 정보는 나와 있지 않습니다.",
            "죄송하지만 제공된 문서에서 요청하신 수치를 찾을 수 없습니다.",
            "문서에 근거가 없습니다. 발행사명이나 기간을 구체적으로 알려주세요.",
        ]
        for answer in cases:
            with self.subTest(answer=answer):
                self.assertTrue(is_no_evidence_answer(answer))

    def test_preserves_disclosure_based_negative_factual_answers(self) -> None:
        # 맨 '없습니다'/'없어' 및 문서 주어 없는 '포함/기재되지 않' 단독 매칭 금지:
        # 공시 기반 부정형 사실 답변은 False 보존
        cases = [
            "당기 중 중단영업손익은 없습니다.",
            "별도 제한은 없습니다.",
            "당기 중 신규로 체결된 주요 소송 사건은 없습니다.",
            "보고서 작성 기준일 현재 우선주 발행 내역은 없습니다.",
            "해당 기간 중 배당 실적은 없습니다.",
            "2024년 말 기준 우발부채는 존재하지 않습니다.",
            "자기주식은 의결권 행사 대상에 포함되지 않습니다.",
            "해당 금액에는 부가가치세가 포함되어 있지 않습니다.",
            "연결대상 종속기업에 A사는 포함되어 있지 않습니다.",
            "최대주주 변동 내역은 기재되어 있지 않습니다.",
            "해당 항목은 배당 대상에 포함되지 않습니다.",
            "",
        ]
        for answer in cases:
            with self.subTest(answer=answer):
                self.assertFalse(is_no_evidence_answer(answer))

    def test_preserves_partial_factual_answers(self) -> None:
        # 앞부분에 실제 공시 사실·수치가 포함된 부분 답변은 False 보존
        cases = [
            "HMM의 당기 매출액은 10,147,727백만원입니다. 다만 영업이익 세부 내역은 제공된 문서에서 확인할 수 없습니다.",
            "HMM 기타 부문 매출액은 215,063백만원이며, 순이익은 문서에 기재되어 있지 않습니다.",
            "기아의 2024년 글로벌 생산실적은 2,792,385대이나, 지역별 세부 판매량은 제공된 자료에서 확인할 수 없습니다.",
        ]
        for answer in cases:
            with self.subTest(answer=answer):
                self.assertFalse(is_no_evidence_answer(answer))

    def test_enrich_short_no_evidence_answer_only_when_short(self) -> None:
        short = "문서에 근거가 없습니다."
        enriched = enrich_short_no_evidence_answer(short)
        self.assertTrue(enriched.startswith(short))
        self.assertGreater(len(enriched), len(short))
        self.assertIn("발행사명", enriched)
        self.assertIn("공시 유형", enriched)

        # 이미 충분한 안내가 포함된 응답은 중복 보강하지 않는다.
        detailed = (
            "제공된 공시 문서에서 질문에 답할 수 있는 근거를 찾지 못했습니다. "
            "발행사명, 공시 유형 또는 조회할 항목·기간을 구체적으로 입력해 주세요."
        )
        self.assertEqual(enrich_short_no_evidence_answer(detailed), detailed)


class SourceAttributionTest(unittest.TestCase):
    """P0 불변 결정론적 사후 근거 귀속(attribute_sources_to_answer)의 문서·발췌 단위 선별을 검증한다."""

    def test_selects_single_referenced_document_from_multiple_candidates(self) -> None:
        sources = [
            _make_source(
                source_id="S1",
                rank=1,
                document_id="doc_skt",
                company="SK텔레콤",
                excerpt="## 1. 무선통신 매출\nSK텔레콤의 당기 연결 영업수익은 17조 9,406억원이다.",
            ),
            _make_source(
                source_id="S2",
                rank=2,
                document_id="doc_hmm",
                company="HMM",
                excerpt=(
                    "## 1. 영업실적 요약\n"
                    "(단위 : 백만원)\n"
                    "| 컨테이너 운송 | 연결 | 10,147,727 | 8,200,000 |\n"
                    "| 기타 | 연결 | 215,063 | 193,300 |"
                ),
            ),
            _make_source(
                source_id="S3",
                rank=3,
                document_id="doc_kia",
                company="기아",
                excerpt="## 1. 생산실적\n기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.",
            ),
        ]
        selected = attribute_sources_to_answer(
            question="HMM 기타 부문 당기 매출액은?",
            answer="HMM의 기타 부문 당기 매출액은 215,063백만원입니다.",
            sources=sources,
        )
        self.assertEqual([s.document_id for s in selected], ["doc_hmm"])
        self.assertEqual(selected[0].source_id, "S1")
        self.assertEqual(selected[0].rank, 1)
        self.assertIsNone(selected[0].excerpt_index)

    def test_keeps_both_documents_for_multi_company_comparison_and_drops_unused(self) -> None:
        sources = [
            _make_source(
                source_id="S1",
                rank=1,
                document_id="doc_hmm",
                company="HMM",
                excerpt="HMM 컨테이너 운송 당기 매출액은 10,147,727백만원, 기타는 215,063백만원이다.",
            ),
            _make_source(
                source_id="S2",
                rank=2,
                document_id="doc_skt",
                company="SK텔레콤",
                excerpt="SK텔레콤 무선통신 당기 영업수익은 17조 9,406억원이다.",
            ),
            _make_source(
                source_id="S3",
                rank=3,
                document_id="doc_kia",
                company="기아",
                excerpt="기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.",
            ),
        ]
        selected = attribute_sources_to_answer(
            question="HMM 기타 매출액과 기아 글로벌 생산실적을 함께 알려줘",
            answer=(
                "HMM의 기타 부문 매출액은 215,063백만원이며, "
                "기아의 2024년 글로벌 총 생산실적은 2,792,385대입니다."
            ),
            sources=sources,
        )
        self.assertEqual({s.document_id for s in selected}, {"doc_hmm", "doc_kia"})
        self.assertEqual([s.source_id for s in selected], ["S1", "S2"])
        self.assertEqual([s.rank for s in selected], [1, 2])

    def test_selects_only_referenced_excerpts_within_same_document_and_reindexes(self) -> None:
        sources = [
            _make_source(
                source_id="S1",
                rank=1,
                document_id="doc_hmm",
                company="HMM",
                excerpt="연구개발 비용은 12,400백만원이며 자율운항 선박 특허를 출원했다.",
                line_span=[10, 18],
                excerpt_index=1,
                excerpt_label="연구개발 (10~18행)",
            ),
            _make_source(
                source_id="S2",
                rank=2,
                document_id="doc_hmm",
                company="HMM",
                excerpt="기타 부문 당기 매출액은 215,063백만원이며 터미널운영 및 임대사업을 포함한다.",
                line_span=[45, 52],
                excerpt_index=2,
                excerpt_label="영업실적 (45~52행)",
            ),
            _make_source(
                source_id="S3",
                rank=3,
                document_id="doc_hmm",
                company="HMM",
                excerpt="사채 발행 잔액은 720,000백만원이며 만기는 2027년이다.",
                line_span=[120, 128],
                excerpt_index=3,
                excerpt_label="사채 현황 (120~128행)",
            ),
        ]
        # 1개 발췌만 참고 -> excerpt_index는 None으로 정리
        single = attribute_sources_to_answer(
            question="HMM 기타 부문 매출액은?",
            answer="HMM 기타 부문 당기 매출액은 215,063백만원이며 터미널운영 및 임대사업이 포함됩니다.",
            sources=sources,
        )
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0].line_span, [45, 52])
        self.assertEqual(single[0].source_id, "S1")
        self.assertEqual(single[0].rank, 1)
        self.assertIsNone(single[0].excerpt_index)

        # 2개 발췌 참고 -> excerpt_index가 1, 2로 순차 재정렬
        two = attribute_sources_to_answer(
            question="HMM 기타 매출액과 사채 발행 잔액은?",
            answer=(
                "HMM 기타 부문 당기 매출액은 215,063백만원이며, "
                "사채 발행 잔액은 720,000백만원(만기 2027년)입니다."
            ),
            sources=sources,
        )
        self.assertEqual(len(two), 2)
        self.assertEqual([s.line_span for s in two], [[45, 52], [120, 128]])
        self.assertEqual([s.source_id for s in two], ["S1", "S2"])
        self.assertEqual([s.rank for s in two], [1, 2])
        self.assertEqual([s.excerpt_index for s in two], [1, 2])

    def test_uses_thinking_as_auxiliary_signal_and_falls_back_to_rank1_when_all_zero(self) -> None:
        sources = [
            _make_source(
                source_id="S1",
                rank=1,
                document_id="doc_a",
                company="알파전자",
                excerpt="알파전자 이사회 결의 내역 500억원",
            ),
            _make_source(
                source_id="S2",
                rank=2,
                document_id="doc_b",
                company="베타바이오",
                excerpt="베타바이오 임상시험 투자 987억원",
            ),
        ]
        # 본문 점수가 0이고 thinking도 없으면 1순위 1건만 안전 보존
        fallback = attribute_sources_to_answer(
            question="요약해줘",
            answer="제시된 기준에 따라 정상 처리되었습니다.",
            sources=sources,
        )
        self.assertEqual([s.document_id for s in fallback], ["doc_a"])
        self.assertEqual(fallback[0].source_id, "S1")
        self.assertEqual(fallback[0].rank, 1)

        # 본문이 모호하지만 내부 thinking에 고유 수치·발행사가 명시된 경우 보조 신호로 선별
        via_think = attribute_sources_to_answer(
            question="요약해줘",
            answer="확인된 기준대로 반영되었습니다.",
            sources=sources,
            thinking="베타바이오 임상시험 투자 987억원 공시 내용을 바탕으로 정리한다.",
        )
        self.assertEqual([s.document_id for s in via_think], ["doc_b"])
        self.assertEqual(via_think[0].source_id, "S1")
        self.assertEqual(via_think[0].rank, 1)

        # 빈 출처 입력은 빈 리스트 반환
        self.assertEqual(attribute_sources_to_answer("질문", "답변", []), [])


if __name__ == "__main__":
    unittest.main()
