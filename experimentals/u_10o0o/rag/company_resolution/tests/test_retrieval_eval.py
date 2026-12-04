import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import Models
from retrieve_eval import step
from retrieval import Index
from run import HERE, read
from score_retrieval import dev_case, unscoped_diagnostic


CFG = read(HERE / "config.yaml")


def doc(name, text):
    return {
        "document_id": name,
        "text": text,
        "source_references": [
            {"company": name, "doc_type": "사업보고서", "source_doc_id": 1}
        ],
    }


class RetrievalOnlyTests(unittest.TestCase):
    def test_no_ollama_even_during_model_initialization(self):
        with (
            TemporaryDirectory() as tmp,
            patch("models.urlopen", side_effect=AssertionError("unexpected HTTP")),
        ):
            models = Models(CFG, Path(tmp), retrieval_only=True)
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                models.call("local", "http://127.0.0.1:11434/api/chat", {})

    def test_live_path_needs_only_planner_and_preserves_state_without_an_answer(self):
        class Planner:
            def planner(self, q, p, topic, doc_type):
                return {
                    "decision": "accept",
                    "company": p["company"] or "",
                    "query": q,
                }, {"model": "test"}

        idx = Index([doc("HMM", "매출 비중"), doc("기아", "생산")], CFG["retrieval"])
        state = {}
        first = step(
            1, "t", "HNN의 매출은?", state, "catalog-first-turn", idx, Planner(), CFG
        )
        repeat = step(
            2,
            "t",
            "방금 답을 표로 다시 보여줘.",
            state,
            "catalog-first-turn",
            idx,
            Planner(),
            CFG,
        )
        self.assertEqual(first["interpretation"]["company"], "HMM")
        self.assertNotIn("answer", first)
        self.assertEqual(
            (repeat["contexts"], repeat["planner"]), (first["contexts"], None)
        )

    def test_equal_text_on_another_line_is_not_a_gold_line_hit(self):
        source = doc("d", "같은 값\n같은 값")
        row = {
            "question": "금액",
            "status": "ok",
            "retrieved_document_ids": ["d"],
            "contexts": [
                {"document_id": "d", "text": "같은 값", "full_source_lines": [2]}
            ],
        }
        item = {"document_id": "d", "question_id": 1, "evidence_lines": [1]}
        case = dev_case(row, item, {"question": "금액", "company": "d"}, {"d": source})
        self.assertEqual((case["in_contexts"], case["delivered_lines"]), (True, 0))

    def test_clipped_source_line_does_not_count_as_fully_delivered(self):
        source = doc("d", "가" * 200 + "\n" + "나" * 200)
        idx = Index([source], {**CFG["retrieval"], "chars_per_document": 80})
        text, full = idx.excerpt(0, 0)
        self.assertEqual(len(text), 80)
        self.assertFalse(full)

    def test_explicit_source_restriction_excluded_from_broad_search_diagnostic(self):
        row = {
            "question": "HNN이 낸 공시에서만",
            "interpretation": {"action": "clarify"},
            "planner": {"model": "test"},
        }
        rows, attempted = unscoped_diagnostic([row], CFG, [doc("HMM", "매출 비중")])
        self.assertEqual(rows, [row])
        self.assertFalse(attempted)


if __name__ == "__main__":
    unittest.main()
