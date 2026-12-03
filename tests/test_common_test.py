"""Keep the downloadable QA rows and shared scoring IDs on the same frozen Test panel."""
import unittest

from scripts.prepare_findart import common_test_question_ids
from src.evaluation import CONFIG, default_ids, load


class CommonTestSelectionTest(unittest.TestCase):
    def test_preparation_reproduces_frozen_ids_from_official_pool(self):
        candidates = default_ids("test")
        frozen = load(CONFIG / "sets/test-200.json")
        self.assertEqual(len(frozen), 200)
        self.assertEqual(frozen, sorted(set(frozen)))
        self.assertTrue(set(frozen) <= set(candidates))
        self.assertTrue(set(frozen).isdisjoint(default_ids("dev")))
        self.assertEqual(common_test_question_ids(reversed(candidates)), frozen)


class SftTestSelectionTest(unittest.TestCase):
    def test_sft_manifest_is_a_separate_official_test_subset(self):
        frozen = load(CONFIG / "sets/sft-test-200.json")
        selected = set(frozen)
        self.assertEqual(len(frozen), 200)
        self.assertEqual(frozen, sorted(selected))
        self.assertTrue(selected <= set(default_ids("test")))
        self.assertTrue(selected.isdisjoint(default_ids("dev")))
        self.assertTrue(selected.isdisjoint(load(CONFIG / "sets/test-200.json")))
