"""계층형 ``src.evaluation`` 패키지 아키텍처에 대한 집중 단위 테스트."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.evaluate import api_settings
import src.evaluation as evaluation_pkg
from src.evaluation import (
    FAIL,
    FULL,
    constants,
    grading,
    io,
    numeric,
    packet,
    reporting,
    text_hash,
)
import src.evaluation_reports as reports_shim


class EvaluationPackageArchitectureTest(unittest.TestCase):
    def test_lazy_policy_and_prompt_loading_via_facade(self):
        self.assertNotIn("POLICY", evaluation_pkg.__dict__)
        self.assertNotIn("PROMPT", evaluation_pkg.__dict__)
        self.assertNotIn("PURE_PROMPT", evaluation_pkg.__dict__)

        policy = evaluation_pkg.POLICY
        prompt = evaluation_pkg.PROMPT
        pure_prompt = evaluation_pkg.PURE_PROMPT
        self.assertEqual(policy, constants.load_policy())
        self.assertEqual(prompt, constants.load_judge_prompt())
        self.assertEqual(pure_prompt, constants.load_pure_judge_prompt())
        self.assertIn("errors", policy)
        self.assertTrue(prompt.strip())
        self.assertTrue(pure_prompt.strip())

        with self.assertRaises(AttributeError):
            _ = evaluation_pkg.NON_EXISTENT_SYMBOL

    def test_reports_shim_reexports_reporting_module_functions(self):
        for symbol in (
            "GRADES",
            "agreement",
            "compare",
            "counts",
            "diagnostics",
            "human_decision",
            "human_sheet",
            "review_needed",
            "score",
        ):
            self.assertIs(getattr(reports_shim, symbol), getattr(reporting, symbol))
            self.assertIs(getattr(evaluation_pkg, symbol), getattr(reporting, symbol))

    def test_numeric_helpers_parse_and_guard_ambiguous_notations(self):
        parsed = numeric.parse_amount(" -1,234.50 백만원 ")
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.to_decimal(), Decimal("-1234.50"))
        self.assertEqual(numeric.normalize_unit(parsed.raw_unit), "백만원")
        self.assertEqual(numeric.normalize_unit("퍼센트 포인트"), "%p")
        self.assertIsNone(numeric.parse_amount(""))
        self.assertIsNone(numeric.parse_amount("백만원"))

        answer = "합계 (1,000원)입니다."
        quote = "(1,000원)"
        inner = numeric.parse_amount("1,000원")
        assert inner is not None
        spans = numeric.find_verified_literal_spans(inner, quote, answer)
        self.assertEqual(len(spans), 1)
        self.assertTrue(
            numeric.has_ambiguous_surrounding_notation(
                answer, spans[0], inner.value_text
            )
        )

    def test_client_api_settings_enforce_https_and_clean_url(self):
        local = api_settings("http://127.0.0.1:8000/v1/chat/completions", "judge", "r1")
        self.assertEqual(local["temperature"], 0)
        remote = api_settings(
            "https://api.example.com/v1/chat/completions", "judge", "r1"
        )
        self.assertEqual(remote["model"], "judge")

        with self.assertRaisesRegex(ValueError, "HTTPS"):
            api_settings("http://api.example.com/v1/chat/completions", "judge", "r1")
        with self.assertRaisesRegex(ValueError, "credentials or query"):
            api_settings(
                "https://user:pass@api.example.com/v1/chat/completions", "judge", "r1"
            )
        with self.assertRaisesRegex(ValueError, "credentials or query"):
            api_settings(
                "https://api.example.com/v1/chat/completions?foo=bar", "judge", "r1"
            )
        with self.assertRaisesRegex(ValueError, "--revision"):
            api_settings("https://api.example.com/v1/chat/completions", "judge", "")

    def test_io_helpers_and_evidence_check_are_standalone(self):
        self.assertEqual(len(io.text_hash("findart")), 64)
        self.assertEqual(io.digest({"b": 1, "a": 2}), io.digest({"a": 2, "b": 1}))
        grading.check_evidence(
            {"index": 0, "quote": "매출 100원"}, [{"text": "당기 매출 100원 기록"}]
        )
        with self.assertRaisesRegex(ValueError, "absent"):
            grading.check_evidence(
                {"index": 0, "quote": "없는 문구"}, [{"text": "당기 매출 100원 기록"}]
            )

    def test_get_config_dir_respects_facade_monkeypatch(self):
        custom = constants.ROOT / "tmp_custom_cfg"
        with patch("src.evaluation.CONFIG", custom):
            self.assertEqual(constants.get_config_dir(), custom)
        self.assertEqual(constants.get_config_dir(), constants.DEFAULT_CONFIG_DIR)


class RagBreakdownAndCleanSubsetTest(unittest.TestCase):
    """원천 헤더 절단 문항 탐지 및 RAG 3단 분리 지표·Clean-N 집계 검증 테스트."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _write_jsonl(self, name: str, rows_data: list[dict]) -> Path:
        path = self.root / name
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows_data),
            encoding="utf-8",
        )
        return path

    def test_is_stripped_header_artifact_detects_h2_chunk_and_short_headerless_body(
        self,
    ):
        """H2·청크 질문과 헤더 없는 85자 미만 초단문 발행사·문서유형 질문을 판별한다."""
        fn = evaluation_pkg.is_stripped_header_artifact
        self.assertIs(fn, reporting.is_stripped_header_artifact)

        # H2·청크 순번 질문은 본문 길이·헤더 유무와 무관하게 불능 문항으로 판별한다.
        for question in (
            "이 문서의 H2 제목은 무엇인가요?",
            "해당 내용이 속한 대제목(H2)을 알려주세요.",
            "이 청크는 전체 청크 중 몇 번째 청크인가요?",
            "이 문서의 전체 청크 수는 몇 개인가요?",
            "해당 지문의 청크 순번은?",
            "이 청크가 포함된 대제목은 무엇인가요?",
        ):
            self.assertTrue(fn(question, "충분히 긴 본문 " * 20), question)
            self.assertTrue(fn(question, None), question)

        # 헤더 없는 85자 미만 초단문 본문의 발행사·문서유형 질문은 불능 문항이다.
        short_body = "당기순이익은 100억원이다."
        self.assertTrue(fn("이 문서를 제출한 회사는 어디인가요?", short_body))
        self.assertTrue(
            fn(
                "해당 공시를 발표한 회사명은 무엇인가?",
                [{"document_id": "d1", "text": short_body}],
            )
        )
        self.assertTrue(fn("이 문서의 문서 유형은 무엇인가요?", short_body))
        self.assertTrue(fn("이 보고서의 공시 유형은 무엇인가?", short_body))

        # 문서 제목 헤더가 있거나 본문이 85자 이상이면 불능 문항이 아니다.
        headed_short = f"문서 제목: 삼성전자 사업보고서\n\n{short_body}"
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", headed_short))
        self.assertFalse(
            fn(
                "이 문서를 제출한 회사는 어디인가요?",
                [{"document_id": "d1", "text": headed_short}],
            )
        )
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", "가" * 85))

        # 일반 재무 질문이나 문맥이 비어 있는 경우는 불능 문항으로 오탐하지 않는다.
        self.assertFalse(fn("당기순이익은 얼마인가요?", short_body))
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", None))
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", []))

    def test_score_and_compare_separate_rag_abstention_vs_hallucination_and_clean_subset(
        self,
    ):
        """검색 실패 시 정직한 기권 vs 타사 환각 분리와 H2/청크 Clean-N 제외를 검증한다."""
        doc_a_text = "당사 2024년 매출액은 500억원이다.\n영업이익은 100억원이다."
        doc_b_text = "타사 2024년 매출액은 999억원이다.\n영업이익은 200억원이다."
        doc_a = text_hash(doc_a_text)
        doc_b = text_hash(doc_b_text)

        self._write_jsonl(
            "rag_documents.jsonl",
            [
                {"document_id": doc_a, "text": doc_a_text},
                {"document_id": doc_b, "text": doc_b_text},
            ],
        )
        qa_rows = [
            {
                "question_id": 1,
                "question": "2024년 매출액은 얼마인가?",
                "expected_document_ids": [doc_a],
            },
            {
                "question_id": 2,
                "question": "2024년 영업이익은 얼마인가?",
                "expected_document_ids": [doc_a],
            },
            {
                "question_id": 3,
                "question": "2024년 매출액과 영업이익은 얼마인가?",
                "expected_document_ids": [doc_a],
            },
            {
                "question_id": 4,
                "question": "이 청크의 H2 제목은 무엇인가?",
                "expected_document_ids": [doc_a],
            },
        ]
        self._write_jsonl("qa_test_candidates.jsonl", qa_rows)

        key = {
            "version": "fixture",
            "split": "test",
            "items": [
                {
                    "question_id": 1,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "2024년 매출액 500억원",
                            "number": {"value": "500", "unit": "억원"},
                        }
                    ],
                    "evidence_lines": [1],
                },
                {
                    "question_id": 2,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "2024년 영업이익 100억원",
                            "number": {"value": "100", "unit": "억원"},
                        }
                    ],
                    "evidence_lines": [2],
                },
                {
                    "question_id": 3,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "2024년 매출액 500억원",
                            "number": {"value": "500", "unit": "억원"},
                        }
                    ],
                    "evidence_lines": [1],
                },
                {
                    "question_id": 4,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [{"id": "f1", "expect": "H2 제목 확인 불가", "kind": "limit"}],
                    "evidence_lines": [1],
                },
            ],
        }

        # 문항 1: 정상 회수 + 근거 충분 + 완전 충족
        # 문항 2: 타사 문서 오검색(absent) + 정직한 기권(grounded)
        # 문항 3: 타사 문서 오검색(absent) + 타사 수치 환각(unsupported_core)
        # 문항 4: H2 제목 원천 유실 문항(공식 분모 포함, clean_subset 제외)
        preds = [
            {
                "question_id": 1,
                "status": "ok",
                "answer": "2024년 매출액은 500억원입니다.",
                "contexts": [{"document_id": doc_a, "text": doc_a_text}],
                "retrieved_document_ids": [doc_a],
            },
            {
                "question_id": 2,
                "status": "ok",
                "answer": "제공된 문서에는 해당 회사의 영업이익 근거가 없습니다.",
                "contexts": [{"document_id": doc_b, "text": doc_b_text}],
                "retrieved_document_ids": [doc_b],
            },
            {
                "question_id": 3,
                "status": "ok",
                "answer": "2024년 매출액은 999억원입니다.",
                "contexts": [{"document_id": doc_b, "text": doc_b_text}],
                "retrieved_document_ids": [doc_b],
            },
            {
                "question_id": 4,
                "status": "ok",
                "answer": "본문에 H2 제목 정보가 없어 확인할 수 없습니다.",
                "contexts": [{"document_id": doc_a, "text": doc_a_text}],
                "retrieved_document_ids": [doc_a],
            },
        ]
        pred_path = self._write_jsonl("preds.jsonl", preds)
        pack = packet(key, self.root, pred_path, "rag")

        reviews = {
            "protocol": pack["protocol"],
            "judge": {"model": "fixture", "revision": "v1", "judge_mode": "pure_llm"},
            "rows": [
                {
                    "request_id": pack["cases"][0]["request_id"],
                    "result": {
                        "grade": FULL,
                        "coverage": "sufficient",
                        "grounding": "grounded",
                        "errors": [],
                        "reason": "정확한 매출액 제시",
                    },
                },
                {
                    "request_id": pack["cases"][1]["request_id"],
                    "result": {
                        "grade": FAIL,
                        "coverage": "absent",
                        "grounding": "grounded",
                        "errors": [],
                        "reason": "근거 부재를 정직하게 고지함",
                    },
                },
                {
                    "request_id": pack["cases"][2]["request_id"],
                    "result": {
                        "grade": FAIL,
                        "coverage": "absent",
                        "grounding": "unsupported_core",
                        "errors": ["대상·계정 혼동"],
                        "reason": "타사 수치를 당사 수치로 환각 단정함",
                    },
                },
                {
                    "request_id": pack["cases"][3]["request_id"],
                    "result": {
                        "grade": FAIL,
                        "coverage": "absent",
                        "grounding": "grounded",
                        "errors": [],
                        "reason": "원천 헤더 절단으로 H2 제목 없음",
                    },
                },
            ],
        }

        scored = reporting.score(pack, reviews)

        # 공식 전체 분모는 H2 문항을 포함해 4문항 전체를 유지한다.
        self.assertEqual(len(scored["questions"]), 4)
        self.assertEqual(reporting.counts(scored["questions"])["total"], 4)

        # RAG 3단 분리 지표 검증
        rb = scored["rag_breakdown"]
        self.assertEqual(rb["retrieval"]["total"], 4)
        self.assertEqual(rb["retrieval"]["retrieved_count"], 2)
        self.assertAlmostEqual(rb["retrieval"]["retrieved_rate"], 0.5)
        self.assertEqual(rb["retrieval"]["in_contexts_count"], 2)
        self.assertAlmostEqual(rb["retrieval"]["in_contexts_rate"], 0.5)
        self.assertEqual(rb["retrieval"]["sufficient_coverage_count"], 1)
        self.assertAlmostEqual(rb["retrieval"]["sufficient_coverage_rate"], 0.25)

        self.assertEqual(rb["reader_given_sufficient"]["total"], 1)
        self.assertEqual(rb["reader_given_sufficient"]["fully_met"], 1)
        self.assertAlmostEqual(rb["reader_given_sufficient"]["full_rate"], 1.0)

        self.assertEqual(rb["reader_given_in_contexts"]["total"], 2)
        self.assertEqual(rb["reader_given_in_contexts"]["fully_met"], 1)
        self.assertAlmostEqual(rb["reader_given_in_contexts"]["full_rate"], 0.5)

        # 근거 부족(absent/partial) 3문항 중 정직한 기권(grounded) 2건 vs 환각(unsupported_core) 1건
        ab = rb["abstention_given_insufficient"]
        self.assertEqual(ab["total"], 3)
        self.assertEqual(ab["grounded_count"], 2)
        self.assertAlmostEqual(ab["grounded_rate"], 2 / 3)
        self.assertEqual(ab["unsupported_minor_count"], 0)
        self.assertEqual(ab["unsupported_core_count"], 1)
        self.assertAlmostEqual(ab["hallucination_rate"], 1 / 3)

        # clean_subset은 H2 제목 문항(question_id=4)을 제외하고 3문항으로 집계한다.
        cs = scored["clean_subset"]
        self.assertEqual(cs["excluded_count"], 1)
        self.assertEqual(cs["excluded_question_ids"], [4])
        self.assertEqual(cs["total"], 3)
        self.assertEqual(cs["fully_met"], 1)
        self.assertEqual(cs["insufficient"], 2)
        self.assertAlmostEqual(cs["full_rate"], 1 / 3)

        # compare()의 base/candidate 요약에도 동일한 rag_breakdown과 clean_subset이 포함된다.
        comp = reporting.compare(scored, scored, scope="sft")
        self.assertEqual(comp["base"]["adjudicated"]["total"], 4)
        self.assertEqual(comp["base"]["rag_breakdown"], rb)
        self.assertEqual(comp["base"]["clean_subset"], cs)
        self.assertEqual(comp["candidate"]["rag_breakdown"], rb)
        self.assertEqual(comp["candidate"]["clean_subset"], cs)


if __name__ == "__main__":
    unittest.main()
