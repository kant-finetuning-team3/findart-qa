import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import compact
from score_selection import best_available, check_selection
from selection_eval import FINISH, URL, choose, digest, ranges, request_for


def frozen_item():
    base = {
        "document_id": "p",
        "block_start": 1,
        "source_references": [],
        "text": "기본",
        "full_source_lines": [1],
    }
    alternate = {**base, "text": "기본\n추가", "full_source_lines": [1, 2]}
    return {
        "question_id": 10,
        "question": "근거는?",
        "retrieved_document_ids": ["p"],
        "body": {
            "instructions": "근거를 고른다.",
            "tool_choice": "required",
            "input": [
                {
                    "type": "function_call_output",
                    "output": compact({"candidates": [{"source_id": "S1"}]}),
                }
            ],
        },
        "known": {"S1": base, "S2": alternate},
        "alternates": [
            {"source_id": "S2", "same_filing_as": "S1", "excerpt": alternate["text"]}
        ],
    }


class SelectionExperimentTests(unittest.TestCase):
    def test_source_options_and_instruction_are_independent_and_do_not_mutate_the_frozen_input(
        self,
    ):
        item = frozen_item()
        original = compact(item)
        control, sources = request_for(item, "control")
        dual, both = request_for(item, "dual")
        selection, _ = request_for(item, "selection")
        combined, _ = request_for(item, "combined")
        self.assertEqual(set(sources), {"S1"})
        self.assertEqual(set(both), {"S1", "S2"})
        self.assertEqual(control["input"], selection["input"])
        self.assertEqual(dual["input"], combined["input"])
        self.assertEqual(control["instructions"], dual["instructions"])
        self.assertEqual(selection["instructions"], combined["instructions"])
        self.assertNotEqual(control["instructions"], selection["instructions"])
        self.assertEqual(compact(item), original)
        self.assertEqual(control["tool_choice"]["name"], FINISH["name"])

    def test_output_cap_is_recorded_as_an_empty_result_of_a_real_call(self):
        item = frozen_item()
        model = Mock()
        model.call.return_value = (
            {
                "id": "resp_cap",
                "status": "incomplete",
                "usage": {"output_tokens": 1800},
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            {"id": "request"},
        )
        row = choose(item, "combined", model, None)
        self.assertEqual(
            (row["status"], row["decision"], row["contexts"]),
            ("error", "output_limit", []),
        )
        self.assertEqual(row["calls"][0]["response_id"], "resp_cap")
        self.assertEqual(model.call.call_count, 1)

    def test_scoring_checks_the_prompt_signature_and_limits_the_ceiling_to_offered_excerpts(
        self,
    ):
        item = frozen_item()
        body, _ = request_for(item, "dual")
        key = {"document_id": "p", "evidence_lines": [1, 2]}
        self.assertEqual([best_available(item, key, b) for b in (False, True)], [1, 2])
        self.assertEqual(ranges([1, 2, 5]), [[1, 2], [5, 5]])
        row = {
            "calls": [{"id": digest(compact(["rag-tools", URL, body, None]).encode())}],
            "ids": ["S2"],
            "retrieved_document_ids": ["p"],
            "contexts": [item["known"]["S2"]],
        }
        cfg = {"context_documents": 2, "chars_per_document": 1600}
        docs = {"p": {"text": "기본\n추가"}}
        self.assertTrue(check_selection(row, item, cfg, "dual", docs))
        with self.assertRaisesRegex(ValueError, "condition"):
            check_selection(row, item, cfg, "combined", docs)


if __name__ == "__main__":
    unittest.main()
