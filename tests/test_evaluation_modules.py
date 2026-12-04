"""계층형 ``src.evaluation`` 패키지 아키텍처에 대한 집중 단위 테스트."""

from __future__ import annotations

from decimal import Decimal
import unittest
from unittest.mock import patch

from scripts.evaluate import api_settings
import src.evaluation as evaluation_pkg
from src.evaluation import constants, grading, io, numeric, reporting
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


if __name__ == "__main__":
    unittest.main()
