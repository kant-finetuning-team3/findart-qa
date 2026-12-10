import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_dialogues import checks
from retrieval import Catalog, Index
from routing import previous_topic, route
from run import HERE, contains_share, matching_notes, ratio_evidence, read, turn
from decimal import Decimal


def doc(name, text):
    return {
        "document_id": name,
        "text": text,
        "source_references": [
            {"company": name, "doc_type": "사업보고서", "source_doc_id": 1}
        ],
    }


CFG = read(HERE / "config.yaml")
DOCS = [
    doc("HMM", "매출 표"),
    doc("LG전자", "종목코드: 066570"),
    doc("삼성전자", "반도체"),
    doc("현대자동차", "HMMA/HMGMA 미국공장"),
    doc("SK텔레콤", "통신"),
    doc("SK하이닉스", "반도체"),
    doc("기아", "생산"),
]
CATALOG = Catalog(DOCS)


def resolve(question, arm="catalog-first-turn", state=None):
    return route(question, state or {}, CATALOG, CFG["resolution"], arm)


class ResolutionTests(unittest.TestCase):
    def test_first_turn_and_history_control(self):
        q = "HNN의 당기 매출은?"
        self.assertEqual(resolve(q, "history-only")["action"], "clarify")
        self.assertEqual(resolve(q)["company"], "HMM")
        self.assertFalse(resolve(q)["user_confirmed"])
        previous = {"plan": resolve("HMM의 매출은?")}
        self.assertEqual(resolve(q, "history-only", previous)["origin"], "history")

    def test_codes_and_body_terms(self):
        self.assertEqual(resolve("종목코드 066570의 실적")["company"], "LG전자")
        self.assertEqual(resolve("종목코드 123456의 실적")["action"], "clarify")
        self.assertEqual(resolve("HMM(종목코드 066570)의 실적")["action"], "clarify")
        q = resolve(
            "HMMA/HMGMA의 생산능력은?", state={"plan": resolve("HMM의 매출은?")}
        )
        self.assertEqual((q["action"], q["company"]), ("search", None))

    def test_confirmation_scope_uncertainty_and_correction(self):
        for q in (
            "SK의 매출은?",
            "HXX의 실적",
            "HNN이 낸 공시에서만 알려줘",
            "그럼 전기는?",
        ):
            with self.subTest(question=q):
                self.assertEqual(resolve(q)["action"], "clarify")
        old = {"plan": resolve("HNN의 매출은?"), "query": "HMM의 당기 매출"}
        self.assertTrue(resolve("응, HMM 맞아.", state=old)["user_confirmed"])
        self.assertEqual(
            resolve("네, 맞아요", state={"pending_confirmation": "HMM"})["company"],
            "HMM",
        )
        different = resolve("아니, 기아였어.", state=old)
        self.assertEqual(
            previous_topic("아니, 기아였어.", different, old), "기아의 당기 매출"
        )
        self.assertIsNone(previous_topic("아니, 기아였어. 생산실적은?", different, old))

    def test_format_only_and_new_facts(self):
        state = {"plan": resolve("HNN의 당기 비중"), "contexts": ["evidence"]}
        self.assertEqual(
            resolve("방금 답을 표로 다시 보여줘.", state=state)["action"], "redisplay"
        )
        self.assertEqual(
            resolve("그럼 전기까지 넣어 표로 보여줘", state=state)["action"], "search"
        )

    def test_similarity_is_catalog_derived(self):
        self.assertEqual(resolve("삼성젼자의 실적")["company"], "삼성전자")
        other = Catalog([doc("HAN", ""), doc("HAM", "")])
        _, clear = other.lookup("HAX", CFG["resolution"])
        self.assertFalse(clear)

    def test_sqlite_retains_colliding_source_ids_and_ambiguous_codes(self):
        docs = [doc("가은행", "종목코드: 123456"), doc("나은행", "종목코드: 123456")]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.sqlite3"
            catalog = Catalog(docs, path)
            with sqlite3.connect(path) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM source WHERE source_doc_id=1"
                    ).fetchone(),
                    (2,),
                )
            self.assertEqual(catalog.codes["123456"], {"가은행", "나은행"})
            p = route(
                "종목코드 123456의 실적",
                {},
                catalog,
                CFG["resolution"],
                "catalog-first-turn",
            )
            self.assertEqual(p["action"], "clarify")

    def test_ratio_must_use_same_table_period_and_matching_label(self):
        table = "| 부문 | 전기 매출액 (원) | 당기 매출액 (원) |\n|--|--|--|\n| 기타 | 3 | 50 |\n| 합계 | 12 | 100 |"
        result = ratio_evidence("전기 기타 비중", [{"text": table}])
        self.assertEqual(result[0]["formula"], "3 / 12 × 100 = 25.00%")
        self.assertFalse(
            ratio_evidence(
                "전기 기타 비중", [{"text": table.replace("| 합계", "\n…\n| 합계")}]
            )
        )
        self.assertFalse(ratio_evidence("전기 보험 비중", [{"text": table}]))

    def test_final_model_receives_unconfirmed_interpretation_and_actual_evidence(self):
        class Spy:
            def planner(self, question, plan, topic, doc_type):
                self.planner_input = (question, plan, topic, doc_type)
                return {"decision": "accept", "query": "HMM 매출", "company": "HMM"}, {}

            def answer(self, payload):
                self.input = payload
                return "매출 표 [1]", {
                    "finish_reason": "stop",
                    "generated_tokens": 3,
                    "max_new_tokens": 360,
                }

        spy = Spy()
        index = Index(DOCS, CFG["retrieval"])
        row = turn("HNN의 매출은?", {}, "catalog-first-turn", index, spy, CFG)
        self.assertEqual(spy.planner_input[0], "HNN의 매출은?")
        self.assertEqual(spy.input["interpretation"]["company"], "HMM")
        self.assertFalse(spy.input["interpretation"]["user_confirmed"])
        self.assertEqual(
            [c["text"] for c in row["contexts"]],
            [c["text"] for c in spy.input["evidence"]],
        )
        self.assertIn("HNN", row["answer"])
        self.assertNotIn("매출 표", str(spy.planner_input))

    def test_bare_issuer_keeps_qualification_until_a_metric_arrives(self):
        class Spy:
            def planner(self, question, p, topic, doc_type):
                return {
                    "decision": "accept",
                    "query": "HMM 매출",
                    "company": p["company"],
                }, {}

            def answer(self, payload):
                return "확인할 지표는 무엇인가요?", {
                    "finish_reason": "stop",
                    "generated_tokens": 6,
                    "max_new_tokens": 360,
                }

        state = {}
        index = Index(DOCS, CFG["retrieval"])
        first = turn("HNN", state, "catalog-first-turn", index, Spy(), CFG)
        self.assertEqual(
            (first["interpretation"]["needs"], first["contexts"]), ("topic", [])
        )
        follow = turn("매출을 알려줘.", state, "catalog-first-turn", index, Spy(), CFG)
        self.assertEqual(follow["interpretation"]["company"], "HMM")
        self.assertFalse(follow["interpretation"]["user_confirmed"])

    def test_note_is_linked_to_the_asked_row_and_single_ratio_is_checked(self):
        table = "| 구분 | 전기 매출액 |\n|--|--|\n| 기타(*) | 4 |\n| 합계 | 10 |\n\n(*) 임대와 창고를 포함한다."
        contexts = [{"text": table}]
        notes = matching_notes("기타는 무엇을 포함하나?", "기타 사업", contexts)
        self.assertEqual(
            notes, [{"citation": 1, "text": "(*) 임대와 창고를 포함한다."}]
        )
        self.assertFalse(matching_notes("기타 매출은?", "기타 매출", contexts))
        self.assertFalse(matching_notes("어떤 사업을 포함하나?", "건설 매출", contexts))
        self.assertTrue(contains_share("계산한 결과는 40% [1]", Decimal("40.00")))
        self.assertFalse(contains_share("12% 또는 40%", Decimal("40.00")))

    def test_conflicting_percentage_gets_one_local_revision(self):
        class Spy:
            def planner(self, question, p, topic, doc_type):
                return {
                    "decision": "accept",
                    "query": question,
                    "company": p["company"],
                }, {}

            def answer(self, payload):
                result = (
                    "전기 40% [1]" if "revision_request" in payload else "전기 12% [1]"
                )
                return result, {
                    "id": result,
                    "finish_reason": "stop",
                    "generated_tokens": 6,
                    "max_new_tokens": 360,
                }

        table = "| 구분 | 전기 매출액 |\n|--|--|\n| 기타 | 4 |\n| 합계 | 10 |"
        index = Index([doc("HMM", table)], CFG["retrieval"])
        row = turn(
            "HMM의 전기 기타 비중은?", {}, "catalog-first-turn", index, Spy(), CFG
        )
        self.assertEqual(row["answer"], "전기 40% [1]")
        self.assertEqual(row["revision_of"], "전기 12% [1]")

    def test_redisplay_retains_verified_notes_even_if_the_model_shortens_them(self):
        class Spy:
            def answer(self, payload):
                return "| 금액 | 4 | [1]", {
                    "finish_reason": "stop",
                    "generated_tokens": 6,
                    "max_new_tokens": 360,
                }

        note = {"citation": 1, "text": "(*) 기타에는 임대와 창고가 포함된다."}
        state = {
            "plan": resolve("HNN의 매출은?"),
            "contexts": [{**DOCS[0], "text": note["text"]}],
            "ids": ["HMM"],
            "query": "기타 매출",
            "answer": note["text"],
            "notes": [note],
        }
        row = turn(
            "방금 답을 표로 다시 보여줘.",
            state,
            "catalog-first-turn",
            Index(DOCS, CFG["retrieval"]),
            Spy(),
            CFG,
        )
        self.assertIn(note["text"], row["answer"])
        self.assertEqual(row["cited_notes"], [note])

    def test_grading_requires_citation_to_right_input(self):
        row = {
            "interpretation": resolve("HMM 실적"),
            "answer": "매출 [2]",
            "contexts": [{"source_references": DOCS[0]["source_references"]}],
        }
        result = checks(row, {"action": "search", "company": "HMM", "source": 1}, None)
        self.assertFalse(result["cited_source"])
        self.assertFalse(result["citation_indexes"])


if __name__ == "__main__":
    unittest.main()
