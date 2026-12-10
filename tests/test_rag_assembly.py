"""공용 RAG 문맥 조립기(src/rag/)의 검색·발췌·프리셋·패킷 통합 계약을 검증한다."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.baseline import load_baseline
from src.evaluation import packet, text_hash, verify_packet
from src.rag import (
    DEFAULT_TOP1_MAX_CHARS,
    DEFAULT_TOP3_MAX_CHARS,
    BM25RetrieverAssembler,
    assemble_top1_p0,
    assemble_top3_multidoc,
    build_p0_multidoc_user_content,
    detect_filter_company,
    focus_table_preserving_excerpt,
    format_document_title,
    strip_particle,
    tokenize_korean_bigram,
)


def _make_doc(
    doc_id: str,
    text: str,
    refs: list[dict[str, object]],
) -> dict[str, object]:
    """테스트용 공시 문서 레코드를 생성한다."""
    return {
        "document_id": doc_id,
        "text": text,
        "source_references": refs,
    }


class RagAssemblyTest(unittest.TestCase):
    """공용 RAG 검색·표 발췌·프리셋 조립 및 패킷 검증 테스트."""

    def test_strip_particle_and_bigram_tokenization(self) -> None:
        """한국어 조사 제거 후 2글자 바이그램 토큰화가 동작하는지 확인한다."""
        self.assertEqual(strip_particle("매출액은"), "매출액")
        self.assertEqual(strip_particle("한국서부발전에서"), "한국서부발전")
        # 어간이 2글자 미만으로 줄어들면 조사를 제거하지 않는다.
        self.assertEqual(strip_particle("가은"), "가은")

        tokens = tokenize_korean_bigram("삼성전자의 2024년 매출액은?")
        self.assertIn("삼성", tokens)
        self.assertIn("전자", tokens)
        self.assertIn("매출", tokens)
        self.assertIn("출액", tokens)
        self.assertNotIn("액은", tokens)

    def test_multiple_doc_types_sorted_and_slash_joined(self) -> None:
        """동일 문서의 복수 공시유형이 중복 제거·정렬 후 슬래시로 병기되는지 검증한다."""
        doc = _make_doc(
            "doc_multi",
            "당기 영업이익은 1,250억원이다.",
            [
                {"source_doc_id": 10, "company": "삼성전자", "doc_type": "사업보고서"},
                {"source_doc_id": 11, "company": "삼성전자", "doc_type": "분기보고서"},
                {"source_doc_id": 12, "company": "삼성전자", "doc_type": "사업보고서"},
            ],
        )
        self.assertEqual(
            format_document_title(doc),
            "삼성전자 분기보고서 / 사업보고서",
        )

        assembler = BM25RetrieverAssembler([doc])
        assembled = assemble_top1_p0(assembler, "삼성전자 분기보고서 영업이익은?")
        expected_header = "문서 제목: 삼성전자 분기보고서 / 사업보고서"
        self.assertTrue(assembled["contexts"][0]["text"].startswith(expected_header))
        self.assertIn(expected_header, assembled["messages"][1]["content"])

    def test_detect_filter_company_boundaries_and_counterparty_exclusions(self) -> None:
        """영문 단어 경계 보호, 복수 기업·부분문자열 처리, 거래상대방 문맥 제외를 검증한다."""
        companies = ["HMM", "SK", "SK하이닉스", "삼성전자", "현대건설", "카카오뱅크"]

        # 단일 발행사 정상 탐지 및 부분문자열 중 최장 일치 우선 확인
        self.assertEqual(
            detect_filter_company("HMM의 2024년 영업이익은 얼마인가?", companies),
            "HMM",
        )
        self.assertEqual(
            detect_filter_company("SK하이닉스의 HBM 매출 비중은?", companies),
            "SK하이닉스",
        )

        # 영문 단어 경계 위반 오탐 차단 확인
        self.assertIsNone(detect_filter_company("이 공시의 PHMM 지표는 얼마인가?", companies))
        self.assertIsNone(detect_filter_company("HMMX 프로젝트의 투자 금액은?", companies))

        # 복수 발행사 언급 시 하드 필터 해제 확인
        self.assertIsNone(
            detect_filter_company("삼성전자와 현대건설의 매출을 비교하시오.", companies)
        )
        self.assertIsNone(detect_filter_company("SK와 SK하이닉스의 배당 정책 비교", companies))

        # 거래상대방·최대주주·투자대상·컨소시엄·지분취득 문맥 하드 필터 제외 확인
        counterparty_queries = [
            "최대주주인 삼성전자의 지분 변동 내역은?",
            "거래상대방인 현대건설과의 도급 계약 금액은?",
            "거래상대방은 현대건설이며 계약 기간은?",
            "투자대상인 카카오뱅크의 공정가치 평가액은?",
            "HMM 그룹 컨소시엄 인수 우선협상 조건은?",
            "현대건설 지분 취득 목적은 무엇인가?",
            "현대건설 지분 추가 매입 규모는 얼마인가?",
            "현대건설 지분 매각 대금은 얼마인가?",
        ]
        for query in counterparty_queries:
            with self.subTest(query=query):
                self.assertIsNone(detect_filter_company(query, companies))

        # 발행사 본인이 공시 제출 주체로 명시된 경우는 필터를 유지한다.
        self.assertEqual(
            detect_filter_company("현대건설이 제출한 공시에서 지분 취득 목적은?", companies),
            "현대건설",
        )

    def test_focus_table_preserving_excerpt_keeps_heading_unit_header_and_footnote(
        self,
    ) -> None:
        """예산 초과 시 소제목, 단위 줄, 표 머리글·구분선, 표 하단 각주를 함께 보존하는지 검증한다."""
        short_text = "짧은 본문은 그대로 유지된다."
        self.assertEqual(
            focus_table_preserving_excerpt(short_text, "짧은 본문", max_chars=200),
            short_text,
        )

        filler_rows = [
            f"| 일반품목{i:02d} | {100 + i} | {110 + i} | 비고없음 |" for i in range(1, 22)
        ]
        lines = [
            "1. 사업의 개요",
            "당사는 다양한 산업용 소재를 제조하고 판매하는 전문 기업입니다. " * 4,
            "가. 부문별 매출 현황",
            "(단위: 백만원)",
            "| 구분 | 2023년 | 2024년 | 비고 |",
            "| --- | --- | --- | --- |",
            *filler_rows,
            "| 특수반도체소재 | 4,100 | 5,250 | 핵심성장 |",
            "※ 별도 재무제표 기준, 자체결산 수치로 감사 결과에 따라 변동 가능",
            "2. 향후 계획",
            "신규 설비 투자를 검토하고 있습니다.",
        ]
        long_text = "\n".join(lines)
        max_chars = 360
        self.assertGreater(len(long_text), max_chars)

        excerpt = focus_table_preserving_excerpt(
            long_text,
            "구분별 2023년 2024년 특수반도체소재 매출액과 비고는 얼마인가?",
            max_chars=max_chars,
        )
        self.assertLessEqual(len(excerpt), max_chars)
        self.assertIn("가. 부문별 매출 현황", excerpt)
        self.assertIn("(단위: 백만원)", excerpt)
        self.assertIn("| 구분 | 2023년 | 2024년 | 비고 |", excerpt)
        self.assertIn("| --- | --- | --- | --- |", excerpt)
        self.assertIn("| 특수반도체소재 | 4,100 | 5,250 | 핵심성장 |", excerpt)
        self.assertIn("※ 별도 재무제표 기준", excerpt)

    def test_focus_excerpt_handles_markdown_headings_and_single_long_line(self) -> None:
        """마크다운·괄호 소제목, 주석 각주, 줄바꿈 없는 초장문 처리를 검증한다."""
        lines = [
            "## 주요 재무지표",
            "**(1) 분기별 실적**",
            "(단위: 천원)",
            "| 항목 | 1분기 | 2분기 |",
            "| --- | --- | --- |",
            *[f"| 기타항목{i} | {i * 10} | {i * 20} |" for i in range(15)],
            "| 핵심수익지표 | 880 | 990 |",
            "주1) 연결 재무제표 기준",
        ]
        text = "\n".join(lines)
        excerpt = focus_table_preserving_excerpt(text, "핵심수익지표 2분기 금액", max_chars=260)
        self.assertLessEqual(len(excerpt), 260)
        self.assertIn("**(1) 분기별 실적**", excerpt)
        self.assertIn("(단위: 천원)", excerpt)
        self.assertIn("| 항목 | 1분기 | 2분기 |", excerpt)
        self.assertIn("| 핵심수익지표 | 880 | 990 |", excerpt)
        self.assertIn("주1) 연결 재무제표 기준", excerpt)

        # 줄바꿈이 없는 초장문도 예산 이내로 안전하게 절단한다.
        single_line = "가나다라마바사" * 100
        clipped = focus_table_preserving_excerpt(single_line, "가나다", max_chars=50)
        self.assertEqual(len(clipped), 50)

    def test_top1_p0_and_top3_multidoc_presets_and_budget_rollover(self) -> None:
        """top1_p0과 top3_multidoc 프리셋 구조, 잔여 예산 이월, margin_gap을 검증한다."""
        doc1_body = "가. 배당 정책\n" + (
            "보통주 현금배당 총액은 500억원이며 중간배당을 시행한다.\n" * 6
        )
        doc2_body = "배당 관련 짧은 요약 문구 120원."
        doc3_body = "나. 자사주 취득\n" + ("자기주식 취득 및 배당 재원 계획 안내.\n" * 40)
        docs = {
            "d1": _make_doc(
                "d1",
                doc1_body,
                [{"source_doc_id": 1, "company": "가나다전자", "doc_type": "사업보고서"}],
            ),
            "d2": _make_doc(
                "d2",
                doc2_body,
                [{"source_doc_id": 2, "company": "다라마화학", "doc_type": "분기보고서"}],
            ),
            "d3": _make_doc(
                "d3",
                doc3_body,
                [{"source_doc_id": 3, "company": "바사아물산", "doc_type": "주요사항보고서"}],
            ),
        }
        assembler = BM25RetrieverAssembler(docs)
        baseline = load_baseline()

        # top1_p0 검증
        res1 = assemble_top1_p0(assembler, "보통주 현금배당 총액은 얼마인가?")
        self.assertEqual(res1["preset"], "top1_p0")
        self.assertEqual(len(res1["contexts"]), 1)
        self.assertEqual(res1["contexts"][0]["document_id"], "d1")
        self.assertEqual(res1["retrieved_document_ids"][0], "d1")
        self.assertGreater(res1["margin_gap"], 0.0)
        self.assertLessEqual(res1["margin_gap"], 1.0)
        self.assertEqual(res1["messages"][0]["content"], baseline["prompt"]["system_prompt"])
        self.assertTrue(
            res1["contexts"][0]["text"].startswith("문서 제목: 가나다전자 사업보고서\n\n")
        )
        self.assertEqual(res1["context_sha256"], text_hash(res1["contexts"][0]["text"]))
        self.assertFalse(res1["stripped_header_artifact"])
        self.assertEqual(DEFAULT_TOP1_MAX_CHARS, 5200)
        self.assertEqual(DEFAULT_TOP3_MAX_CHARS, 10800)

        # top3_multidoc 잔여 예산 이월 검증 (총 예산 600자에서 짧은 d1·d2 여분이 긴 d3로 이월)
        res3 = assemble_top3_multidoc(
            assembler,
            "배당 정책 및 자기주식 취득 계획은?",
            max_chars=600,
        )
        self.assertEqual(res3["preset"], "top3_multidoc")
        self.assertEqual(len(res3["contexts"]), 3)
        for idx, ctx in enumerate(res3["contexts"], start=1):
            self.assertTrue(ctx["text"].startswith(f"[후보 문서 {idx}] 문서 제목: "))
        self.assertEqual(
            res3["context_sha256"],
            text_hash("\n\n".join(ctx["text"] for ctx in res3["contexts"])),
        )
        # 기본 비중(0.22 * 600 = 132자)보다 이월된 예산으로 긴 문서(d3) 발췌가 더 길어야 한다.
        d3_ctx = next(c for c in res3["contexts"] if c["document_id"] == "d3")
        d3_body_only = d3_ctx["text"].split("\n", 1)[1]
        self.assertGreater(len(d3_body_only), 150)

        # 원천 H2·청크 아티팩트 문항 탐지 반영 확인
        artifact_res = assemble_top1_p0(assembler, "이 청크의 대제목(H2)은 무엇인가?")
        self.assertTrue(artifact_res["stripped_header_artifact"])

    def test_assembled_records_pass_evaluation_packet_and_verify_packet(self) -> None:
        """top1_p0과 top3_multidoc 조립 결과가 mode='rag' packet 및 verify_packet을 통과하는지 검증한다."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_1 = (
                "보통주 현금배당 기준 안내.\n기말 현금배당금은 500원, 중간배당금은 500원이다."
            )
            source_2 = "우선주 전환 비율 안내.\n전환 비율은 1대 1이다."
            doc_id_1 = text_hash(source_1)
            doc_id_2 = text_hash(source_2)

            docs_list = [
                _make_doc(
                    doc_id_1,
                    source_1,
                    [
                        {"source_doc_id": 101, "company": "한빛전자", "doc_type": "사업보고서"},
                        {"source_doc_id": 102, "company": "한빛전자", "doc_type": "분기보고서"},
                    ],
                ),
                _make_doc(
                    doc_id_2,
                    source_2,
                    [{"source_doc_id": 201, "company": "청명소재", "doc_type": "주요사항보고서"}],
                ),
            ]
            question = "한빛전자의 보통주 기말 및 중간 현금배당금은 얼마인가?"
            qa_rows = [
                {
                    "question_id": 1,
                    "question": question,
                    "company": "한빛전자",
                    "doc_type": "사업보고서",
                    "source_doc_id": 101,
                    "expected_document_ids": [doc_id_1],
                }
            ]

            (root / "rag_documents.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in docs_list),
                encoding="utf-8",
            )
            for fname in ("qa_train_dev_candidates.jsonl", "qa_test_candidates.jsonl"):
                (root / fname).write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in qa_rows),
                    encoding="utf-8",
                )

            key = {
                "version": "fixture",
                "split": "dev",
                "items": [
                    {
                        "question_id": 1,
                        "document_id": doc_id_1,
                        "reviewed_by": "합성 테스트",
                        "facts": [
                            {
                                "id": "f1",
                                "expect": "보통주 현금배당금 합계 1,000원",
                                "number": {"value": "1000", "unit": "원"},
                            }
                        ],
                        "evidence_lines": [2],
                    }
                ],
            }

            assembler = BM25RetrieverAssembler(docs_list)
            for preset in ("top1_p0", "top3_multidoc"):
                with self.subTest(preset=preset):
                    assembled = assembler.assemble(question, preset=preset)
                    pred_row = {
                        "question_id": 1,
                        "status": "ok",
                        "question": question,
                        "answer": "한빛전자 보통주 현금배당금은 기말 500원, 중간 500원으로 합계 1,000원입니다.",
                        "contexts": assembled["contexts"],
                        "context_sha256": assembled["context_sha256"],
                        "retrieved_document_ids": assembled["retrieved_document_ids"],
                    }
                    preds_path = root / f"predictions_{preset}.jsonl"
                    preds_path.write_text(
                        json.dumps(pred_row, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

                    pack = packet(key, root, preds_path, mode="rag")
                    verify_packet(pack)

                    case = pack["cases"][0]
                    self.assertTrue(case["expected_document"]["in_contexts"])
                    self.assertTrue(case["expected_document"]["retrieved"])
                    self.assertIn(
                        "한빛전자 분기보고서 / 사업보고서", case["task"]["contexts"][0]["text"]
                    )

    def test_service_mode_top3_multidoc_uses_p0_aligned_prompt_while_preserving_batch_eval(
        self,
    ) -> None:
        """service_mode=True는 메타 가이드 없는 P0 정렬 포맷을 쓰고 batch_eval 기본값은 불변이어야 한다."""
        docs = {
            "d1": _make_doc(
                "d1",
                "제77기 매출액은 66,192,960백만원이다.",
                [{"source_doc_id": 1, "company": "SK하이닉스", "doc_type": "주주총회소집공고"}],
            ),
            "d2": _make_doc(
                "d2",
                "반도체 부문 매출액은 66,192,960백만원이다.",
                [{"source_doc_id": 2, "company": "SK하이닉스", "doc_type": "사업보고서"}],
            ),
        }
        assembler = BM25RetrieverAssembler(docs)
        batch_res = assemble_top3_multidoc(assembler, "SK하이닉스 매출 알려줘")
        svc_res = assemble_top3_multidoc(assembler, "SK하이닉스 매출 알려줘", service_mode=True)

        # batch_eval 기본값은 기존 메타 가이드와 context_sha256을 그대로 보존한다.
        self.assertIn("후보 공시 문서들입니다", batch_res["messages"][1]["content"])
        self.assertEqual(batch_res["context_sha256"], svc_res["context_sha256"])

        # service_mode=True는 메타 판정 반향을 유발하는 지시문 없이 P0 구조를 유지한다.
        svc_user = svc_res["messages"][1]["content"]
        self.assertTrue(svc_user.startswith("문서 제목: "))
        self.assertIn("\n\n본문:\n[문서 1] ", svc_user)
        self.assertIn("\n\n질문: SK하이닉스 매출 알려줘", svc_user)
        self.assertNotIn("후보 공시", svc_user)
        self.assertNotIn("대상 회사·항목", svc_user)

        # 단일 문서 입력 시 build_p0_multidoc_user_content는 단일 P0 포맷을 반환한다.
        single_user = build_p0_multidoc_user_content(
            [("SK하이닉스 주주총회소집공고", "매출액 66,192,960백만원")],
            "SK하이닉스 매출 알려줘",
        )
        self.assertEqual(
            single_user,
            "문서 제목: SK하이닉스 주주총회소집공고\n\n본문:\n매출액 66,192,960백만원\n\n질문: SK하이닉스 매출 알려줘",
        )


if __name__ == "__main__":
    unittest.main()
