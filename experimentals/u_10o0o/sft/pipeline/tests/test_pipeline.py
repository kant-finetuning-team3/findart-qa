"""차기 SFT 데이터셋 빌더 및 설정 Lock 오프라인 테스트."""

from pathlib import Path
import sys
import unittest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
ROOT = PIPELINE_DIR.parents[3]
for p in (str(ROOT), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_dataset import assemble_sft_records, sample_by_group_cap  # noqa: E402
from curate_dataset import (  # noqa: E402
    min_fact_token_recall,
    passes_numeric_contract,
    synthesize_answer_from_facts,
)
from src.baseline import load_baseline  # noqa: E402
from src.corpus import IsolatedCorpus, disclosure_groups, load_train_dev_corpus  # noqa: E402
from src.evaluation import load, text_hash  # noqa: E402


class PipelineTests(unittest.TestCase):
    def _toy_corpus(self):
        docs = {}
        qa = {}
        for i in range(1, 8):
            text = f"doc-{i}"
            did = text_hash(text)
            # 1..3 -> 그룹 10, 4 -> 그룹 20, 5..6 -> 그룹 30(dev), 7 -> 보호 대상 test 그룹 99.
            sid = 10 if i <= 3 else (20 if i == 4 else (30 if i <= 6 else 99))
            docs[did] = {
                "document_id": did,
                "text": text,
                "source_references": [{"source_doc_id": sid}],
            }
            qa[i] = {
                "question_id": i,
                "question": f"Q{i}",
                "expected_document_ids": [did],
                "source_doc_id": sid,
                "company": "Co",
                "doc_type": "사업보고서",
            }
        groups = disclosure_groups(docs)
        return IsolatedCorpus(
            qa=qa,
            docs=docs,
            groups=groups,
            test_ids=frozenset({7}),
            protected_groups=frozenset({99}),
        )

    def test_sample_by_group_cap_and_leakage_isolation(self):
        corpus = self._toy_corpus()
        baseline = load_baseline()
        sampled = sample_by_group_cap(
            [1, 2, 3, 4], corpus, limit=4, max_per_group=2, seed=42
        )
        self.assertEqual(sum(1 for q in sampled if corpus.group(q) == 10), 2)

        normal = {
            q: {
                "answer": f"ans-{q}",
                "target_error": "정상 대조",
                "source_kind": "p0_pass",
            }
            for q in (1, 2, 3)
        }
        # 문항 6은 dev_ids=[5]와 공시 그룹 30을 공유하므로 학습 풀에서 자동 제외되어야 한다.
        errors = {
            q: {
                "answer": f"ans-{q}",
                "target_error": "계산·방향 오류",
                "source_kind": "rewritten",
            }
            for q in (4, 6)
        }
        train, dev = assemble_sft_records(
            normal,
            errors,
            dev_ids=[5],
            corpus=corpus,
            baseline=baseline,
            max_per_group=2,
        )
        self.assertEqual(len(dev), 1)
        self.assertEqual(dev[0]["context_sha256"], dev[0]["document_id"])
        train_ids = {r["question_id"] for r in train}
        self.assertIn(4, train_ids)
        self.assertNotIn(6, train_ids)
        self.assertEqual(sum(1 for r in train if r["group_id"] == 10), 2)

        with self.assertRaisesRegex(ValueError, "Test"):
            assemble_sft_records(
                normal, errors, dev_ids=[7], corpus=corpus, baseline=baseline
            )

    def test_v4_config_respects_team_locks(self):
        cfg = load(PIPELINE_DIR / "configs/v4_scaled.json")
        self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
        self.assertLessEqual(cfg["lora"]["r"], 16)
        self.assertEqual(cfg["data"]["max_seq_length"], 8192)
        self.assertEqual(cfg["training"]["lr_scheduler_type"], "cosine")

    def test_curate_helpers_and_frozen_dev_isolation(self):
        facts = [
            {
                "id": "f1",
                "expect": "2024년 매출은 44조 6,216억원이다.",
                "number": {"value": "446216", "unit": "억원"},
            },
            {
                "id": "f2",
                "expect": "비중 차이는 75.30%p다.",
                "number": {"value": "75.30", "unit": "%p"},
            },
            {
                "id": "f3",
                "expect": "영업이익률은 약 3.90%다.",
                "number": {"value": "3.898", "unit": "%", "round_places": [2]},
            },
        ]
        synthesized = synthesize_answer_from_facts(facts)
        self.assertTrue(passes_numeric_contract(facts, synthesized))
        self.assertFalse(
            passes_numeric_contract([facts[1]], "비중 차이는 75.30%입니다.")
        )
        self.assertGreaterEqual(min_fact_token_recall(facts, synthesized), 0.9)

        # 고정 Dev ID 120건은 Test·Calibration 보호 그룹과 겹치지 않아야 한다.
        dev_ids = load(PIPELINE_DIR / "configs/dev_ids.json")
        self.assertEqual(len(dev_ids), 120)
        corpus = load_train_dev_corpus()
        corpus.assert_no_leakage([], dev_ids)
