"""공용 코퍼스 격리 및 기준선 설정 유틸리티 단위 테스트."""

import json
import tempfile
import unittest
from pathlib import Path

from src.baseline import (
    build_oracle_messages,
    load_baseline,
    validate_preference_pair,
    validate_run_manifest,
)
from src.corpus import IsolatedCorpus, disclosure_groups, load_train_dev_corpus
from src.evaluation import text_hash


def _write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )


class SharedUtilsTest(unittest.TestCase):
    def test_disclosure_groups_merge_transitively(self):
        docs = {
            "d1": {
                "text": "A",
                "source_references": [{"source_doc_id": 10}, {"source_doc_id": 20}],
            },
            "d2": {
                "text": "B",
                "source_references": [{"source_doc_id": 20}, {"source_doc_id": 30}],
            },
            "d3": {"text": "C", "source_references": [{"source_doc_id": 40}]},
        }
        groups = disclosure_groups(docs)
        self.assertEqual(groups[10], 10)
        self.assertEqual(groups[20], 10)
        self.assertEqual(groups[30], 10)
        self.assertEqual(groups[40], 40)

    def test_load_train_dev_corpus_blocks_test_and_calibration_leakage(self):
        t_a, t_b, t_c = "text-a", "text-b", "text-test"
        docs = [
            {
                "document_id": text_hash(t_a),
                "text": t_a,
                "source_references": [{"source_doc_id": 100}, {"source_doc_id": 101}],
            },
            {
                "document_id": text_hash(t_b),
                "text": t_b,
                "source_references": [{"source_doc_id": 200}],
            },
            {
                "document_id": text_hash(t_c),
                "text": t_c,
                "source_references": [{"source_doc_id": 101}, {"source_doc_id": 300}],
            },
        ]
        dev_qa = [
            {
                "question_id": 1,
                "question": "Q1",
                "expected_document_ids": [text_hash(t_a)],
                "source_doc_id": 100,
                "company": "A",
                "doc_type": "사업보고서",
            },
            {
                "question_id": 2,
                "question": "Q2",
                "expected_document_ids": [text_hash(t_b)],
                "source_doc_id": 200,
                "company": "B",
                "doc_type": "분기보고서",
            },
        ]
        test_qa = [
            {
                "question_id": 9,
                "question": "QT",
                "expected_document_ids": [text_hash(t_c)],
                "source_doc_id": 300,
                "company": "C",
                "doc_type": "사업보고서",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            _write_jsonl(prepared / "rag_documents.jsonl", docs)
            _write_jsonl(prepared / "qa_train_dev_candidates.jsonl", dev_qa)
            _write_jsonl(prepared / "qa_test_candidates.jsonl", test_qa)
            ic = load_train_dev_corpus(prepared=prepared, include_calibration=False)

        self.assertIsInstance(ic, IsolatedCorpus)
        # source_doc_id 100은 101을 통해 테스트 문서 300과 전이 연결되므로 문항 2만 사용 가능하다.
        self.assertEqual(ic.eligible_ids(), [2])
        ic.assert_no_leakage([2], [])
        with self.assertRaisesRegex(ValueError, "protected groups"):
            ic.assert_no_leakage([1], [2])

    def test_baseline_message_builder_and_validators(self):
        cfg = load_baseline()
        self.assertEqual(cfg["prompt_id"], "P0")
        qa_row = {
            "question_id": 1,
            "question": "매출은?",
            "expected_document_ids": ["doc1"],
            "company": "테스트",
            "doc_type": "사업보고서",
        }
        docs = {"doc1": {"text": "매출액 100억원"}}
        msgs = build_oracle_messages(qa_row, docs, baseline=cfg)
        self.assertEqual(msgs[0]["content"], cfg["prompt"]["system_prompt"])
        self.assertIn("테스트 사업보고서", msgs[1]["content"])
        self.assertIn("매출액 100억원", msgs[1]["content"])

        manifest = {
            "run_id": "test_run",
            "base_model": cfg["model"],
            "revision": cfg["revision"],
            "adapter_path": "adapter/",
            "prompt_id": "P0",
            "generation": cfg["generation"],
            "train_ids": [1, 2],
            "dev_ids": [3],
            "leakage_checked": True,
        }
        validate_run_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "leakage_checked"):
            validate_run_manifest({**manifest, "leakage_checked": False})
        # train_ids와 dev_ids 중복은 기본 호출에서도 항상 차단한다.
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_run_manifest({**manifest, "train_ids": [1, 2], "dev_ids": [2, 3]})
        # 선택적 금지 문항 ID 검증(Test/Calibration 격리)
        validate_run_manifest(manifest, forbidden_question_ids={99, 100})
        with self.assertRaisesRegex(ValueError, "forbidden question IDs"):
            validate_run_manifest(manifest, forbidden_question_ids={2})
        # 선택적 SFT 기준선 Lock 검증(v1.json 일치 및 r<=16, batch_size==1 검증)
        validate_run_manifest(
            {
                **manifest,
                "lora": {"r": 16},
                "training": {"per_device_train_batch_size": 1},
            },
            enforce_baseline_lock=True,
            baseline_cfg=cfg,
        )
        with self.assertRaisesRegex(ValueError, "SFT baseline lock"):
            validate_run_manifest(
                {**manifest, "prompt_id": "P1"},
                enforce_baseline_lock=True,
                baseline_cfg=cfg,
            )
        with self.assertRaisesRegex(ValueError, "SFT baseline lock"):
            validate_run_manifest(
                {
                    **manifest,
                    "generation": {**cfg["generation"], "thinking": True},
                },
                enforce_baseline_lock=True,
                baseline_cfg=cfg,
            )
        with self.assertRaisesRegex(ValueError, "LoRA rank r"):
            validate_run_manifest(
                {**manifest, "lora": {"r": 32}},
                enforce_baseline_lock=True,
                baseline_cfg=cfg,
            )
        with self.assertRaisesRegex(ValueError, "per_device_train_batch_size"):
            validate_run_manifest(
                {**manifest, "training": {"per_device_train_batch_size": 2}},
                enforce_baseline_lock=True,
                baseline_cfg=cfg,
            )

        pair = {
            "pair_id": "p01",
            "question_id": 1,
            "document_id": "doc1",
            "split": "train",
            "target_error": "계산·방향 오류",
            "prompt": "Q",
            "chosen": "Good",
            "rejected": "Bad",
        }
        validate_preference_pair(pair, forbidden_doc_ids={"doc_test"}, forbidden_question_ids={99})
        with self.assertRaisesRegex(ValueError, "forbidden Test document"):
            validate_preference_pair(pair, forbidden_doc_ids={"doc1"})
        with self.assertRaisesRegex(ValueError, "forbidden Test question"):
            validate_preference_pair(pair, forbidden_question_ids={1})
