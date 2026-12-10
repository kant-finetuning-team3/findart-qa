import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid import HybridIndex, reciprocal_ranks
from luna_tools import FINISH, SEARCH, search_with_luna, selected_evidence
from retrieval import Index
from run import HERE, read, remember, retrieve, turn

CFG = read(HERE / "config.yaml")


def doc(ident, company, text, kind="사업보고서"):
    return {
        "document_id": ident,
        "text": text,
        "source_references": [
            {"company": company, "doc_type": kind, "source_doc_id": len(ident)}
        ],
    }


def fixture_index():
    docs = [
        doc("A", "HMM", "매출 표\n당기 매출"),
        doc("BB", "HMM", "해상 운송 수익"),
        doc("CCC", "기아", "매출 생산"),
        doc("DDDD", "HMM", "계약 공시", "계약"),
    ]

    def factory(index, config, directory, device):
        dense = Mock()
        dense.rank.side_effect = lambda q, allowed, n: [
            i for i in (2, 1, 3, 0) if index.blocks[i].doc in allowed
        ][:n]
        return dense

    return HybridIndex(
        docs, CFG, None, None, compare_ranks=True, encoder_factory=factory
    )


class HybridTests(unittest.TestCase):
    def test_rrf_overlap_deduplicates_and_uses_one_based_weighted_ranks(self):
        order, scores = reciprocal_ranks([1, 2, 1], [2, 3], CFG["hybrid"], lambda i: i)
        self.assertEqual(order, [2, 1, 3])
        self.assertAlmostEqual(scores[2], 0.5 / 62 + 0.5 / 61)
        self.assertAlmostEqual(scores[1], 0.5 / 61)
        self.assertEqual(
            reciprocal_ranks([3], [2], CFG["hybrid"], lambda i: i)[0], [2, 3]
        )

    def test_both_lists_respect_scope_and_allow_vector_only_sources(self):
        idx = fixture_index()
        hits, paired = idx.search_evidence("매출", "HMM", "사업보고서")
        self.assertEqual({c["document_id"] for c in hits}, {"A", "BB"})
        self.assertEqual(paired["bm25"]["retrieved_document_ids"], ["A"])
        self.assertEqual(paired["dense"]["retrieved_document_ids"], ["BB", "A"])
        self.assertEqual(
            next(c for c in hits if c["document_id"] == "BB")["bm25_rank"], None
        )
        self.assertEqual(idx.search_evidence("매출", "기아", "계약")[0], [])

    def test_repeated_parent_collapses_after_block_fusion(self):
        docs = [doc("a", "은행", "\n".join(["금액"] * 12)), doc("b", "은행", "다른 표")]
        idx = Index(docs, CFG["retrieval"])
        fused, _ = reciprocal_ranks([0, 3], [1, 3], CFG["hybrid"], lambda i: i)
        self.assertEqual(idx.distinct_blocks(fused), [3, 0])

    def test_real_function_protocol_returns_only_observed_selected_evidence(self):
        idx = fixture_index()
        models = Mock(config=CFG)
        models.answer.return_value = (
            "원문 [1]",
            {
                "id": "L",
                "finish_reason": "stop",
                "generated_tokens": 4,
                "max_new_tokens": 360,
            },
        )
        log = []

        def fake(model, history, tools, force):
            i = len(log)
            log.append(list(history))
            args = (
                {"query": "매출"}
                if i == 0
                else {
                    "status": "sufficient",
                    "source_ids": ["invented" if i == 1 else "S2"],
                }
            )
            call = {
                "type": "function_call",
                "name": SEARCH["name"] if i == 0 else FINISH["name"],
                "call_id": str(i),
                "arguments": json.dumps(args),
            }
            return [call], call, {"name": call["name"], "call_id": str(i)}

        with patch("luna_tools.native_call", side_effect=fake):
            r = turn("HNN의 매출은?", {}, "catalog-first-turn", idx, models, CFG)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["contexts"][0]["document_id"], "BB")
        self.assertEqual(log[1][-1]["type"], "function_call_output")
        self.assertEqual(log[1][-1]["call_id"], "0")
        self.assertIn("error", json.loads(log[2][-1]["output"]))
        self.assertFalse(
            models.answer.call_args.args[0]["interpretation"]["user_confirmed"]
        )
        self.assertEqual(
            models.answer.call_args.args[0]["evidence"][0]["text"],
            r["contexts"][0]["text"],
        )
        self.assertEqual(r["planner"]["calls"][-1]["source_ids"], ["S2"])

    def test_invalid_finish_never_selects_a_new_or_duplicate_parent(self):
        known = {"S1": {"document_id": "d"}, "S2": {"document_id": "d"}}
        for ids in (["unknown"], ["S1", "S1"], ["S1", "S2"], []):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                selected_evidence({"status": "sufficient", "source_ids": ids}, known, 2)
        self.assertEqual(
            selected_evidence({"status": "insufficient", "source_ids": []}, known, 2),
            [],
        )

    def test_luna_observes_the_complete_excerpt_and_can_return_partial_evidence(self):
        # The requested row sits in the middle of a table that used to be clipped in the tool observation.
        passage = "앞부분 " * 100 + "\n| 전기 생산실적 | 235 |\n" + "뒷부분 " * 100
        index = fixture_index()
        hit = dict(index.search_evidence("매출", "HMM", None)[0][0], text=passage)
        index.search_evidence = Mock(return_value=([hit], {}))
        models = Mock(config=CFG)
        history = []

        def api_response(name, args, call_id):
            return {
                "model": CFG["planner"]["model"],
                "status": "completed",
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_" + call_id,
                        "encrypted_content": "opaque",
                        "summary": [],
                    },
                    {
                        "type": "function_call",
                        "name": name,
                        "call_id": call_id,
                        "arguments": json.dumps(args),
                    },
                ],
            }

        def call_api(name, url, body, key):
            self.assertEqual(name, "rag-tools")
            self.assertEqual(body["reasoning"]["effort"], "medium")
            self.assertEqual(body["tool_choice"], "required")
            history.append(list(body["input"]))
            if len(history) == 1:
                return api_response(
                    "search_evidence", {"query": "전기 생산실적"}, "c1"
                ), {}
            return api_response(
                "finish_retrieval", {"status": "partial", "source_ids": ["S1"]}, "c2"
            ), {}

        models.call.side_effect = call_api
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}):
            query, ids, selected, trace = search_with_luna(
                "전기 생산실적과 내년 계획은?",
                {"company": "HMM"},
                None,
                None,
                None,
                index,
                models,
            )
        self.assertEqual(query, "전기 생산실적")
        self.assertEqual(history[1][-3]["type"], "reasoning")
        self.assertEqual(history[1][-2]["call_id"], history[1][-1]["call_id"])
        observed = json.loads(history[1][-1]["output"])["candidates"][0]
        self.assertEqual(observed["excerpt"], passage)
        self.assertEqual(
            (selected, ids, trace["status"]), ([hit], [hit["document_id"]], "partial")
        )

    def test_exhausted_invalid_calls_do_not_trigger_local_answer(self):
        models = Mock(config=CFG)

        def fake(model, history, tools, finish):
            call = {
                "type": "function_call",
                "name": FINISH["name"],
                "call_id": str(len(history)),
                "arguments": '{"status":"sufficient","source_ids":["never-seen"]}',
            }
            return [call], call, {}

        with patch("luna_tools.native_call", side_effect=fake):
            r = turn("HMM 매출", {}, "catalog-first-turn", fixture_index(), models, CFG)
        self.assertEqual((r["status"], r["contexts"]), ("error", []))
        models.answer.assert_not_called()

    def test_premature_clarification_is_followed_by_search_and_a_grounded_period_calculation(
        self,
    ):
        index = fixture_index()
        table = "| 부문 | 전기 매출액 |\n| --- | --- |\n| 기타 | 10 |\n| 합계 | 40 |"
        hit = dict(index.search_evidence("매출", "HMM", None)[0][0], text=table)
        index.search_evidence = Mock(return_value=([hit], {}))
        calls = [
            ("finish_retrieval", {"status": "needs_clarification", "source_ids": []}),
            ("search_evidence", {"query": "HMM 전기 기타 매출 비중"}),
            ("finish_retrieval", {"status": "sufficient", "source_ids": ["S1"]}),
        ]
        requests = []

        def fake(model, history, available, force):
            name, arguments = calls[len(requests)]
            requests.append(([t["name"] for t in available], list(history)))
            call = {
                "name": name,
                "type": "function_call",
                "call_id": str(len(requests)),
                "arguments": json.dumps(arguments),
            }
            return [call], call, {}

        with patch("luna_tools.native_call", side_effect=fake):
            _, _, selected, trace = search_with_luna(
                "전기 기타 매출 비중은?",
                {"company": "HMM", "raw": "HNN"},
                None,
                None,
                None,
                index,
                Mock(config=CFG),
            )
        self.assertEqual(requests[1][0], ["search_evidence"])
        observation = json.loads(requests[2][1][-1]["output"])
        self.assertEqual(
            observation["candidates"][0]["table_calculations"],
            [
                {
                    "row": "기타",
                    "column": "전기 매출액",
                    "formula": "10 / 40 × 100 = 25.00%",
                }
            ],
        )
        self.assertEqual((selected, trace["status"]), ([hit], "sufficient"))

    def test_bare_issuer_and_topic_followup_carry_the_earlier_request_in_the_same_thread(
        self,
    ):
        index, models, state = fixture_index(), Mock(config=CFG), {}
        models.planner.return_value = (
            {"decision": "accept", "company": "HMM", "query": "HMM"},
            {},
        )
        bare = retrieve("HNN", state, "catalog-first-turn", index, models, CFG)
        self.assertEqual(bare["interpretation"]["needs"], "topic")
        remember(state, bare)
        requests = []

        def fake(model, history, available, finish):
            request = json.loads(history[0]["content"])
            requests.append(request)
            action = SEARCH["name"] if len(history) == 1 else FINISH["name"]
            args = (
                {"query": "매출"}
                if action == SEARCH["name"]
                else {"status": "sufficient", "source_ids": ["S1"]}
            )
            call = {
                "name": action,
                "type": "function_call",
                "call_id": str(len(requests)),
                "arguments": json.dumps(args),
            }
            return [call], call, {}

        with patch("luna_tools.native_call", side_effect=fake):
            result = retrieve(
                "당기 매출은?", state, "catalog-first-turn", index, models, CFG
            )
            retrieve("당기 매출은?", {}, "catalog-first-turn", index, models, CFG)
        self.assertEqual(
            requests[0]["previous_turn"],
            {
                "user_input": "HNN",
                "company": "HMM",
                "user_confirmed": False,
                "asked_user_for": "topic",
            },
        )
        self.assertEqual(result["interpretation"]["company"], "HMM")
        self.assertFalse(result["interpretation"]["user_confirmed"])
        self.assertNotIn("previous_turn", requests[-1])

    @unittest.skipUnless(
        importlib.util.find_spec("numpy"), "dense snapshot requires hybrid dependencies"
    )
    def test_vector_snapshot_alignment_integrity_reuse_and_filtered_cosine(self):
        import numpy as np
        from dense import DenseBlocks

        cfg = {**CFG["hybrid"], "dimensions": 2}
        enc = Mock(dtype="float32")
        enc.encode.return_value = np.array([[1, 0], [0, 1]], dtype=np.float32)
        enc.query.return_value = np.array([0, 1], dtype=np.float32)
        docs = [doc("a", "A", "금액"), doc("b", "B", "생산")]
        with (
            TemporaryDirectory() as tmp,
            patch("dense.KoreanEncoder", return_value=enc),
        ):
            idx = Index(docs, CFG["retrieval"])
            store = DenseBlocks(idx, cfg, Path(tmp))
            self.assertEqual(store.rank("수익", {0, 1}, 2), [1, 0])
            self.assertEqual(store.rank("수익", {0}, 2), [0])
            same = DenseBlocks(idx, cfg, Path(tmp))
            self.assertEqual(enc.encode.call_count, 1)
            other = DenseBlocks(Index(docs[::-1], CFG["retrieval"]), cfg, Path(tmp))
            self.assertNotEqual(
                same.manifest["signature"]["alignment"],
                other.manifest["signature"]["alignment"],
            )
            file = next(
                x
                for x in Path(tmp).glob("*/manifest.json")
                if json.loads(x.read_text()) == same.manifest
            )
            bad = dict(same.manifest, sha256="wrong")
            file.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "Invalid dense snapshot"):
                DenseBlocks(idx, cfg, Path(tmp))

    @unittest.skipUnless(
        importlib.util.find_spec("numpy"), "dense snapshot requires hybrid dependencies"
    )
    def test_cosine_corrects_encoder_rounding_before_ranking(self):
        import numpy as np
        from dense import DenseBlocks

        cfg = {**CFG["hybrid"], "dimensions": 2}
        encoder = Mock(dtype="bfloat16")
        # The longer vector has the higher dot product, while the shorter one is exactly parallel to the query.
        encoder.encode.return_value = np.array(
            [[1.001, 0.03], [0.999, 0]], dtype=np.float32
        )
        encoder.query.return_value = np.array([1, 0], dtype=np.float32)
        with (
            TemporaryDirectory() as tmp,
            patch("dense.KoreanEncoder", return_value=encoder),
        ):
            index = Index(
                [doc("a", "A", "보고"), doc("b", "B", "서류")], CFG["retrieval"]
            )
            vectors = DenseBlocks(index, cfg, Path(tmp))
            self.assertEqual(vectors.rank("생산", {0, 1}, 2), [1, 0])


if __name__ == "__main__":
    unittest.main()
