import json
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid import HybridIndex
from luna_tools import search_with_luna
from routing import route
from run import HERE, read, remember, retrieve, turn
from score_retrieval import evidence_availability
from structure import Filing

CFG = read(HERE / "config.yaml")


def filing(ident, company, kind, text):
    return {
        "document_id": ident,
        "text": text,
        "source_references": [
            {"company": company, "doc_type": kind, "source_doc_id": 42}
        ],
    }


def index_for(docs, catalog=None):
    def encoder(index, *_):
        dense = Mock()
        dense.rank.side_effect = lambda query, parents, limit: [
            i for i, block in enumerate(index.blocks) if block.doc in parents
        ][:limit]
        return dense

    return HybridIndex(docs, CFG, catalog, None, encoder_factory=encoder)


class StructureTests(unittest.TestCase):
    def test_bound_row_has_the_original_group_period_unit_and_matching_note(self):
        raw = [
            "### 부문 실적",
            "(단위 : 억원, %)",
            "| 사업부문 | 구분 | 제23기 | | 제22기 | |",
            "|---|---|---|---|---|---|",
            "| | | 금액 | 비율 | 금액 | 비율 |",
            "| H&A | 매출 | 500 | 10 | 400 | 8 |",
            "| | 영업이익(*) | 40 | 5 | 30 | 4 |",
            "(*) 기타 항목 포함",
            "(주2) 다른 항목 설명",
            "### 별도 표",
            "| 구분 | 제24기 |",
            "|---|---|",
            "| HE | 110 |",
        ]
        f = Filing("\n".join(raw))
        t = f.tables[0]
        self.assertEqual(t.columns[3], ("제23기", "비율"))
        self.assertEqual(t.columns[4], ("제22기", "금액"))
        self.assertEqual(t.groups[6], 5)
        self.assertEqual(set(f.dependencies(6)), {0, 1, 2, 3, 4, 5, 7})
        self.assertNotIn(1, f.dependencies(12))
        text, numbers = f.assemble("H&A 제23기 영업이익", 6, 195, directed=True)
        self.assertTrue({1, 2, 3, 4, 5, 6, 7, 8} <= set(numbers))
        self.assertTrue(all(raw[n - 1].strip() in text for n in numbers))
        self.assertLessEqual(len(text), 195)
        with TemporaryDirectory() as tmp:
            database = Path(tmp) / "catalog.sqlite3"
            index_for([filing("one", "LG전자", "사업보고서", "\n".join(raw))], database)
            with sqlite3.connect(database) as db:
                row = db.execute(
                    "SELECT column_paths, unit_line FROM filing_table WHERE first_line=3"
                ).fetchone()
                self.assertEqual(
                    (json.loads(row[0])[3], row[1]), (["제23기", "비율"], 2)
                )
                self.assertEqual(
                    db.execute("SELECT row_line,group_line FROM row_group").fetchall(),
                    [(7, 6)],
                )

    def test_a_table_fragment_cannot_supply_invented_headings_or_cross_parent_rows(
        self,
    ):
        f = Filing(
            "| | 25 |\n| | 80 |\n\n### 다음 절\n| 분류 | 금액 |\n|---|---|\n| A | 12 |"
        )
        self.assertEqual(
            (f.tables[0].headers, f.tables[0].groups, f.tables[0].columns), ((), {}, ())
        )
        self.assertFalse(f.dependencies(1))
        self.assertEqual(Filing("| 제목 |\n|---|\n| 20 |").tables[0].headers, ())

    def test_one_excerpt_can_include_distant_prose_sections_within_its_original_budget(
        self,
    ):
        raw = ["### 주요 원재료", "원재료는 구리와 수지다."] + [
            "다른 설명 " * 22 for _ in range(12)
        ]
        raw += ["### 생산지역", "생산지역은 태국과 한국이다."]
        f = Filing("\n".join(raw))
        text, numbers = f.assemble("원재료와 생산지역은?", 1, 100)
        self.assertTrue({1, 2, 15, 16} <= set(numbers))
        self.assertIn("…", text)
        self.assertLessEqual(len(text), 100)

    def test_availability_distinguishes_an_observed_reread_from_a_missing_candidate(
        self,
    ):
        key = {i: {"document_id": "p", "evidence_lines": [1, 2]} for i in range(4)}
        hit = {"document_id": "p", "full_source_lines": [1]}
        complete = {**hit, "full_source_lines": [1, 2]}
        rows = []
        for i in key:
            observed = [] if i == 3 else [hit]
            planner = {
                "status": "partial",
                "reads": [complete] if i < 2 else [],
                "searches": [
                    {"ranks": observed, "paired": {"rrf": {"contexts": observed}}}
                ],
            }
            rows.append(
                {
                    "question_id": i,
                    "contexts": [complete] if i == 0 else [],
                    "planner": planner,
                }
            )
        outcome = evidence_availability(
            rows, key, {"p": {"text": "제목\n| 금액 | 2 |"}}
        )
        self.assertEqual(
            outcome["stages"],
            {
                "delivered_all": 1,
                "complete_candidate_not_selected": 1,
                "incomplete_candidate": 1,
                "parent_missing": 1,
            },
        )
        self.assertEqual(outcome["read_calls"], 2)

    def test_tool_can_reread_only_an_observed_parent_and_finish_on_the_new_excerpt(
        self,
    ):
        text = "\n".join(
            ["### 국내 매출", "국내 매출 총액은 120억원이다."]
            + [("본사 공시 부속 설명 " * 10) + str(i) for i in range(50)]
            + ["### 해외 실적", "해외 반품충당금 특약은 별도 계약서 기준이다."]
        )
        idx = index_for([filing("A", "HMM", "사업보고서", text)])
        sequence = [
            ("search_evidence", {"query": "HMM 국내 매출"}),
            (
                "read_evidence",
                {"source_id": "invented", "focus": "특약", "start_line": 54},
            ),
            (
                "read_evidence",
                {"source_id": "S1", "focus": "해외 반품충당금 특약", "start_line": 54},
            ),
            (
                "finish_retrieval",
                {"status": "partial", "source_ids": ["S2"], "missing": ["적용일"]},
            ),
        ]
        observations = []

        def fake(model, history, available, force):
            name, args = sequence[len(observations)]
            self.assertIn(name, [t["name"] for t in available])
            observations.append(list(history))
            call = {
                "name": name,
                "type": "function_call",
                "arguments": json.dumps(args),
                "call_id": str(len(observations)),
            }
            return [call], call, {"name": name}

        with patch("luna_tools.native_call", side_effect=fake):
            _, _, contexts, trace = search_with_luna(
                "HMM 국내 매출과 해외 특약",
                {"company": "HMM"},
                None,
                None,
                None,
                idx,
                Mock(config=CFG),
            )
        self.assertIn("error", json.loads(observations[2][-1]["output"]))
        self.assertEqual(trace["reads"][0]["from"], "S1")
        self.assertEqual(trace["missing"], ["적용일"])
        self.assertIn(54, contexts[0]["full_source_lines"])
        self.assertIn("반품충당금", contexts[0]["text"])
        self.assertEqual(contexts[0]["document_id"], "A")

    def test_identical_text_at_different_lines_gets_a_separate_source_id(self):
        idx = index_for([filing("A", "HMM", "사업보고서", "기준일\n중간 설명\n기준일")])
        hit = {
            "document_id": "A",
            "text": "기준일",
            "source_references": idx.docs[0]["source_references"],
            "block_start": 1,
            "full_source_lines": [1],
            "bm25_rank": 1,
            "dense_rank": 1,
            "rrf_score": 0.1,
        }
        reread = {**hit, "full_source_lines": [3]}
        steps = iter(
            [
                ("search_evidence", {"query": "기준일"}),
                (
                    "read_evidence",
                    {"source_id": "S1", "focus": "두 번째 기준일", "start_line": None},
                ),
                (
                    "finish_retrieval",
                    {"status": "sufficient", "source_ids": ["S2"], "missing": []},
                ),
            ]
        )

        def next_call(*_):
            name, args = next(steps)
            call = {
                "type": "function_call",
                "name": name,
                "arguments": json.dumps(args),
                "call_id": name,
            }
            return [call], call, {"name": name}

        with (
            patch.object(idx, "search_evidence", return_value=([hit], {})),
            patch.object(idx, "read_evidence", return_value=reread),
            patch("luna_tools.native_call", side_effect=next_call),
        ):
            _, _, contexts, trace = search_with_luna(
                "두 번째 기준일",
                {"company": "HMM"},
                None,
                None,
                None,
                idx,
                Mock(config=CFG),
            )
        self.assertEqual(contexts[0]["full_source_lines"], [3])
        self.assertEqual(trace["reads"][0]["source_id"], "S2")

    def test_followup_carries_type_replaces_company_and_respects_explicit_new_scope(
        self,
    ):
        idx = index_for(
            [
                filing("A", "LG전자", "사업보고서", "매출"),
                filing("B", "기아", "사업보고서", "실적"),
                filing("C", "LG전자", "투자설명서", "기간"),
            ]
        )
        saw = []

        def capture(q, p, topic, doc_type, source_type, index, models, **kwargs):
            saw.append((p["company"], source_type, topic))
            return q, [], [], {"status": "partial"}

        state = {}
        with patch("luna_tools.search_with_luna", side_effect=capture):
            for q in (
                "LG전자 사업보고서에서만 2024년 연결 매출을 찾아줘.",
                "그럼 기아는?",
                "그럼 전기는?",
                "그럼 전체 공시에서 찾아줘.",
            ):
                result = retrieve(q, state, "catalog-first-turn", idx, None, CFG)
                remember(state, result)
        self.assertEqual(
            [t[:2] for t in saw],
            [
                ("LG전자", "사업보고서"),
                ("기아", "사업보고서"),
                ("기아", "사업보고서"),
                ("기아", None),
            ],
        )
        self.assertIn("2024년 연결 매출", saw[1][2])
        self.assertNotIn("LG전자", saw[1][2])
        self.assertEqual(
            route(
                "기아 지분 추가 취득에 따른 변화는?",
                {},
                idx.catalog,
                CFG["resolution"],
                "catalog-first-turn",
            )["company"],
            None,
        )
        row = turn(
            "기아가 제출한 투자설명서에서만 찾아줘",
            {},
            "catalog-first-turn",
            idx,
            None,
            CFG,
        )
        self.assertEqual(
            (row["interpretation"]["action"], row["local"], row["contexts"]),
            ("empty_scope", None, []),
        )
        self.assertIn("0개", row["answer"])
