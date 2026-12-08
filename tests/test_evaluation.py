from contextlib import redirect_stderr
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from unittest.mock import patch

from scripts.evaluate import main
from src.evaluation import (
    CATALOG,
    FAIL,
    FULL,
    PARTIAL,
    check_catalog,
    check_key,
    corpus,
    default_ids,
    generation_meta,
    grade,
    load,
    packet,
    save_new,
    select_key,
    text_hash,
)
from src.evaluation_reports import compare, human_sheet, score


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = "배당 기준은 보통주다.\n기말 500원, 중간 500원"
        self.doc = text_hash(self.source)
        self.question = "보통주 현금배당금 합계는 얼마인가?"
        self.qa = [
            {
                "question_id": i,
                "question": self.question,
                "expected_document_ids": [self.doc],
            }
            for i in range(1, 22)
        ]
        self.write_rows(
            "rag_documents.jsonl", [{"document_id": self.doc, "text": self.source}]
        )
        for f in ("qa_test_candidates.jsonl", "qa_train_dev_candidates.jsonl"):
            self.write_rows(f, self.qa)
        self.item = {
            "question_id": 1,
            "document_id": self.doc,
            "reviewed_by": "synthetic fixture",
            "facts": [
                {
                    "id": "f1",
                    "expect": "보통주 현금배당금 합계",
                    "number": {"value": "1000", "unit": "원"},
                }
            ],
            "evidence_lines": [2],
        }
        self.key = {"version": "fixture", "split": "test", "items": [self.item]}
        self.ctx = [{"document_id": self.doc, "text": self.source}]
        self.ans = "배당 합계 1,000원입니다."
        self.judge = {"model": "fixture", "revision": "v1"}

    def write_rows(self, name, values):
        path = self.root / name
        path.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values)
        )
        return path

    def pred(self, answer=None, **kwargs):
        return {
            "question_id": 1,
            "status": "ok",
            "answer": self.ans if answer is None else answer,
            "contexts": self.ctx,
            **kwargs,
        }

    def pack(self, preds=None, key=None):
        return packet(
            key or self.key,
            self.root,
            self.write_rows(
                "responses.jsonl", preds if preds is not None else [self.pred()]
            ),
            "rag",
        )

    def result(self, answer=None, number="1,000원", **kwargs):
        return {
            "facts": [
                {
                    "id": "f1",
                    "verdict": "pass",
                    "answer_quote": answer or self.ans,
                    "number_quote": number,
                    "evidence": {"index": 0, "quote": "기말 500원, 중간 500원"},
                }
            ],
            "coverage": "sufficient",
            "grounding": "grounded",
            "extra_error": "none",
            "errors": [],
            "reason": "The fixture claim matches the two amounts.",
            **kwargs,
        }

    def reviews(self, p, answers):
        return {
            "protocol": p["protocol"],
            "judge": self.judge,
            "rows": [
                {"request_id": c["request_id"], "result": v}
                for c, v in zip(p["cases"], answers)
                if v is not None
            ],
        }

    def test_shipped_catalog_membership_and_414_exception(self):
        catalog = load(CATALOG)
        dev, test, calibration = (
            set(default_ids(s)) for s in ("dev", "test", "calibration")
        )
        indexed = {r["question_id"]: r for r in catalog["items"]}
        self.assertEqual((len(dev), len(test), len(calibration)), (12016, 1299, 57))
        self.assertTrue(dev.isdisjoint(test))
        self.assertLessEqual(calibration, dev)
        self.assertEqual(dev | test, indexed.keys())
        self.assertEqual(len(catalog["items"]), len(indexed))
        self.assertIn(414, calibration)
        official = indexed[414]
        self.assertTrue(official["facts"][0]["number"]["allow_unit_omission"])
        source = "2024년 하반기 BDI\n| 월 | 7월 | 8월 | 9월 | 10월 | 11월 | 12월 |\n| BDI | 1925 | 1716 | 1965 | 1667 | 1540 | 1099 |"
        doc = text_hash(source)
        item = {**official, "document_id": doc, "evidence_lines": [1, 2, 3]}
        self.write_rows(
            "qa_train_dev_candidates.jsonl",
            [
                {
                    "question_id": 414,
                    "question": official["question"],
                    "expected_document_ids": [doc],
                }
            ],
        )
        self.write_rows("rag_documents.jsonl", [{"document_id": doc, "text": source}])
        for split in ("dev", "calibration"):
            key = select_key(
                {"version": "fixture", "items": [item]}, self.root, split, [414]
            )
            for literal, expected in [
                ("1,099", FULL),
                ("1,099포인트", FULL),
                ("1,099원", FAIL),
                ("1,098", FAIL),
            ]:
                with self.subTest(split=split, literal=literal):
                    answer = f"2024년 12월 BDI 지수는 {literal}입니다."
                    row = self.pred(
                        answer,
                        question_id=414,
                        contexts=[{"document_id": doc, "text": source}],
                    )
                    case = self.pack([row], key)["cases"][0]
                    decision = self.result(answer, literal)
                    decision["facts"][0]["evidence"]["quote"] = source
                    if literal == "1,099":
                        decision["facts"][0]["verdict"] = "unit_missing"
                        decision["errors"] = ["단위·환산 오류"]
                    result = grade(case, decision)
                    self.assertEqual(result["grade"], expected)
                    if literal == "1,099":
                        self.assertEqual(result["errors"], [])
                        self.assertEqual(result["detail"]["errors"], ["단위·환산 오류"])

    def test_catalog_validation_and_split_selection_through_cli(self):
        source = "Test 전용 지문\n금액 1,000원"
        other_doc = text_hash(source)
        other = {**self.item, "document_id": other_doc, "question_id": 3}
        fourth = {**other, "question_id": 4}
        self.write_rows(
            "rag_documents.jsonl",
            [
                {"document_id": self.doc, "text": self.source},
                {"document_id": other_doc, "text": source},
            ],
        )
        self.write_rows("qa_train_dev_candidates.jsonl", self.qa[:2])
        self.write_rows(
            "qa_test_candidates.jsonl",
            [
                {
                    "question_id": i,
                    "question": "Test 금액?",
                    "expected_document_ids": [other_doc],
                }
                for i in (3, 4)
            ],
        )
        catalog = {
            "version": "fixture",
            "items": [self.item, {**self.item, "question_id": 2}, other, fourth],
        }
        catalog_path = self.root / "common.json"
        save_new(catalog_path, catalog)
        sets = self.root / "sets"
        sets.mkdir()
        for name, ids in (
            ("train-dev", [1, 2]),
            ("test", [3, 4]),
            ("test-200", [3]),
            ("calibration", [1]),
        ):
            save_new(sets / f"{name}.json", ids)
        with (
            patch("src.evaluation.CONFIG", self.root),
            patch("scripts.evaluate.CATALOG", catalog_path),
        ):
            main(["check-key", "--prepared", str(self.root)])
            with self.assertRaisesRegex(ValueError, "cover both pools"):
                check_catalog({**catalog, "items": catalog["items"][:-1]}, self.root)
            keys = {}
            for split in ("dev", "test", "calibration"):
                target = self.root / f"{split}.json"
                main(
                    [
                        "select-key",
                        "--prepared",
                        str(self.root),
                        "--split",
                        split,
                        "--out",
                        str(target),
                    ]
                )
                keys[split] = load(target)
            self.assertEqual([i["question_id"] for i in keys["dev"]["items"]], [1, 2])
            self.assertEqual(keys["test"]["items"], [other])
            full_test = self.root / "full-test.json"
            main(
                [
                    "select-key",
                    "--split",
                    "test",
                    "--prepared",
                    str(self.root),
                    "--ids",
                    str(sets / "test.json"),
                    "--out",
                    str(full_test),
                ]
            )
            self.assertEqual(load(full_test)["items"], [other, fourth])
            self.assertEqual(keys["dev"]["items"][0], keys["calibration"]["items"][0])
            ids = self.root / "ids.json"
            for bad in ([3], [], [1, 1], [True], [999]):
                ids.write_text(json.dumps(bad))
                out = self.root / "invalid.json"
                with (
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as failure,
                ):
                    main(
                        [
                            "select-key",
                            "--prepared",
                            str(self.root),
                            "--split",
                            "dev",
                            "--ids",
                            str(ids),
                            "--out",
                            str(out),
                        ]
                    )
                self.assertEqual(failure.exception.code, 1)
                self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "outside"):
                select_key(catalog, self.root, "calibration", [2])
            self.assertEqual(select_key(catalog, self.root, "dev", [2, 1]), keys["dev"])
            other["notes"] = "Only an unselected Test rule changed"
            self.assertEqual(select_key(catalog, self.root, "dev", [1, 2]), keys["dev"])
            with self.assertRaisesRegex(ValueError, "select-key"):
                self.pack(key=catalog)

    def test_automatic_completion_and_optional_review(self):
        self.item["reviewed_by"] = ""
        p = self.pack()
        ready = score(p, self.reviews(p, [self.result()]))
        report = compare(ready, ready)
        self.assertFalse(ready["key_checked"])
        self.assertTrue(ready["automatic_complete"])
        self.assertEqual(report["human_pairs"], 0)
        self.assertTrue(report["final_ready"])
        self.assertEqual(report["review_needed"], {"count": 0, "question_ids": []})
        historic = {**ready, "protocol": {**ready["protocol"], "scoring_version": 1}}
        with self.assertRaisesRegex(ValueError, "rescore both"):
            compare(historic, historic)
        held = score(p, self.reviews(p, [self.result(coverage="review")]))
        self.assertTrue(held["automatic_complete"])
        self.assertEqual(held["review_needed"]["question_ids"], [1])
        self.assertFalse(compare(held, ready)["final_ready"])
        missing = score(p, self.reviews(p, [None]))
        self.assertFalse(missing["automatic_complete"])
        self.assertEqual(missing["review_needed"]["count"], 1)
        sheet = human_sheet(p, [1])
        sheet[0].update(
            reviewed_by="reviewer",
            reason="Source checked",
            grade=FULL,
            coverage="sufficient",
            grounding="grounded",
            evidence=[{"index": 0, "quote": "500원"}],
        )
        corrected = score(p, self.reviews(p, [self.result(coverage="review")]), sheet)
        self.assertIsNone(corrected["questions"][0]["auto"]["grade"])
        self.assertEqual(corrected["questions"][0]["human"]["reason"], "Source checked")
        self.assertEqual(corrected["review_needed"]["count"], 0)
        self.assertTrue(compare(corrected, ready)["final_ready"])

    def test_separate_post_review_sheets_preserve_earlier_corrections(self):
        self.key["items"].append({**self.item, "question_id": 2})
        p = self.pack([self.pred(), self.pred(question_id=2)])
        save_new(self.root / "packet.json", p)
        save_new(
            self.root / "auto.json", self.reviews(p, [self.result(), self.result()])
        )
        args = [
            "score",
            "--packet",
            str(self.root / "packet.json"),
            "--reviews",
            str(self.root / "auto.json"),
        ]
        for qid in (1, 2):
            sheet = human_sheet(p, [qid])
            sheet[0].update(
                grade=PARTIAL,
                grounding="grounded",
                coverage="sufficient",
                reason=f"Correction {qid}",
                reviewed_by="reviewer",
            )
            path = self.root / f"human-{qid}.json"
            save_new(path, sheet)
            args.extend(["--human", str(path)])
        target = self.root / "corrected.json"
        main([*args, "--out", str(target)])
        for row in load(target)["questions"]:
            self.assertEqual((row["auto"]["grade"], row["grade"]), (FULL, PARTIAL))
            self.assertEqual(row["human"]["reason"], f"Correction {row['question_id']}")

    def test_save_new_preserves_existing_result_and_cleans_up_failed_writes(self):
        target = self.root / "results" / "score.json"
        save_new(target, {"grade": FULL})
        with self.assertRaises(FileExistsError):
            save_new(target, {"grade": FAIL})
        with self.assertRaises(ValueError):
            save_new(target.with_name("invalid.json"), {"value": float("nan")})
        self.assertEqual(load(target), {"grade": FULL})
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_amount_equivalences_and_separate_unit(self):
        cases = [
            ("배당 1천원", "1천원", FULL),
            ("배당 1000", "1000", PARTIAL),
            ("배당 1,000백만원", "1,000백만원", FAIL),
            ("배당 1,001원", "1,001원", FAIL),
        ]
        for answer, lit, expected in cases:
            with self.subTest(answer=answer):
                c = self.pack([self.pred(answer)])["cases"][0]
                self.assertEqual(grade(c, self.result(answer, lit))["grade"], expected)
        a = "금액(원) 합계 1000"
        c = self.pack([self.pred(a)])["cases"][0]
        r = self.result(a, "1000")
        r["facts"][0].update(unit_basis="answer", unit_quote="금액(원)", unit="원")
        self.assertEqual(grade(c, r)["grade"], FULL)
        a = "1000"
        c = self.pack([self.pred(a)])["cases"][0]
        c["task"]["question"] = "합계를 원 단위로 답하세요."
        r = self.result(a, a)
        r["facts"][0].update(unit_basis="question", unit_quote="원 단위", unit="원")
        self.assertEqual(grade(c, r)["grade"], FULL)

    def test_percent_points_and_rounding(self):
        number = self.item["facts"][0]["number"]
        number.update(unit="%p", value="75.30")
        c = self.pack([self.pred("75.30%")])["cases"][0]
        self.assertEqual(grade(c, self.result("75.30%", "75.30%"))["grade"], FAIL)
        number.update(unit="%", value="76.725", round_places=[2])
        for ans, expected in (("76.73%", FULL), ("76.72%", FAIL), ("77%", FAIL)):
            with self.subTest(ans=ans):
                c = self.pack([self.pred(ans)])["cases"][0]
                self.assertEqual(grade(c, self.result(ans, ans))["grade"], expected)

    def test_cannot_drop_sign_digits_or_suffix(self):
        for answer, quoted in (
            ("-1000원", "1000원"),
            ("11,000원", "1,000원"),
            ("1000원", "1000"),
            ("1000%p", "1000%"),
        ):
            with self.subTest(answer=answer):
                c = self.pack([self.pred(answer)])["cases"][0]
                self.assertIsNone(grade(c, self.result(quoted, quoted))["grade"])

    def test_completion_and_token_budget(self):
        self.assertEqual(
            generation_meta({"finish_reason": "stop", "at_limit": True})[
                "length_signal"
            ],
            "other_reason",
        )
        self.assertEqual(generation_meta({})["length_signal"], "unknown")
        p = self.pack(
            [
                self.pred(
                    finish_reason="length",
                    generation={"max_tokens": 256},
                    usage={"completion_tokens": 256},
                )
            ]
        )
        r = score(p, self.reviews(p, [self.result()]))["questions"][0]
        self.assertEqual(r["grade"], FULL)
        self.assertIn("출력 한도 종료", r["diagnostics"])
        p = self.pack([self.pred(at_limit=True, budget=256, generated_tokens=256)])
        res = self.result()
        res["facts"][0].update(verdict="missing", answer_quote="", evidence=None)
        r = score(p, self.reviews(p, [res]))["questions"][0]
        self.assertEqual(r["grade"], FAIL)
        self.assertEqual(r["generation"]["length_signal"], "at_cap_only")

    def test_alternate_source_and_no_evidence_are_distinct(self):
        alt = [{"document_id": "another", "text": self.source}]
        p = self.pack([self.pred(contexts=alt, retrieved_document_ids=["another"])])
        r = score(p, self.reviews(p, [self.result()]))["questions"][0]
        self.assertEqual(
            (r["grade"], r["expected_document"]),
            (FULL, {"in_contexts": False, "retrieved": False}),
        )
        self.assertNotIn("검색·문맥 근거 부족", r["diagnostics"])
        p = self.pack([self.pred("지문에서 확인할 수 없습니다.", contexts=[])])
        res = self.result(coverage="absent")
        res["facts"][0].update(verdict="missing", answer_quote="", evidence=None)
        r = score(p, self.reviews(p, [res]))["questions"][0]
        self.assertEqual((r["grade"], r["grounding"]), (FAIL, "grounded"))
        self.assertIn("검색·문맥 근거 부족", r["diagnostics"])
        self.assertNotIn("생성 답변 검토", r["diagnostics"])

    def test_limit_question_allows_supported_abstention(self):
        self.item["facts"] = [
            {"id": "f1", "kind": "limit", "expect": "발췌문으로 회사명을 알 수 없음"}
        ]
        p = self.pack([self.pred("회사명 확인 불가", contexts=[])])
        res = self.result("회사명 확인 불가")
        res["facts"][0]["evidence"] = None
        self.assertEqual(grade(p["cases"][0], res)["grade"], FULL)

    def test_actual_evidence_and_changed_answers(self):
        p = self.pack()
        res = self.result()
        res["facts"][0]["evidence"]["quote"] = "invented evidence"
        auto = self.reviews(p, [res])
        r = score(p, auto)["questions"][0]
        self.assertIsNone(r["grade"])
        self.assertIn("judge_error", r)
        p["cases"][0]["task"]["answer"] = "modified"
        with self.assertRaises(ValueError):
            score(p, auto)

    def test_human_calibration_and_whole_denominator(self):
        self.key["items"].extend(
            [{**self.item, "question_id": 2}, {**self.item, "question_id": 3}]
        )
        p = self.pack([self.pred(), self.pred("", question_id=2)])
        rv = self.reviews(p, [self.result()])
        sheet = human_sheet(p, [1, 2, 3])
        self.assertEqual(len(sheet), 1)
        self.assertIsNone(score(p, rv, sheet)["questions"][0]["human"])
        sheet[0].update(
            reviewed_by="synthetic reviewer",
            grade=FAIL,
            coverage="sufficient",
            grounding="grounded",
            reason="deliberate disagreement for regression",
        )
        scored = score(p, rv, sheet)
        self.assertEqual(scored["agreement"]["auto_full_human_fail"], 1)
        summary = compare(scored, scored)
        a = summary["base"]
        self.assertEqual(
            (
                a["adjudicated"]["total"],
                a["automatic"]["fully_met"],
                a["adjudicated"]["fully_met"],
                a["adjudicated"]["execution_failures"],
                a["human_panel"]["total"],
            ),
            (3, 1, 0, 2, 1),
        )
        self.assertFalse(summary["automatic_complete"])
        self.assertEqual(summary["review_needed"]["count"], 0)
        self.assertTrue(
            summary["final_ready"]
        )  # 생성 실패 문항도 이미 전체 분모에 포함된다.
        with self.assertRaises(ValueError):
            score(p, rv, [{**sheet[0], "request_id": "stale"}])

    def test_paired_same_inputs_or_explicit_pipeline(self):
        a = self.pack()
        other = self.pack(
            [self.pred(contexts=[{"document_id": "alternative", "text": self.source}])]
        )
        base = score(a, self.reviews(a, [self.result()]))
        cand = score(other, self.reviews(other, [self.result()]))
        with self.assertRaisesRegex(ValueError, "ordered actual inputs"):
            compare(base, cand)
        self.assertEqual(compare(base, cand, "pipeline")["different_context_ids"], [1])
        for max_tokens in (256, 1024):
            p = self.pack([self.pred(max_tokens=max_tokens)])
            if max_tokens == 256:
                base = score(p, self.reviews(p, [self.result()]))
            else:
                with self.assertRaisesRegex(ValueError, "budgets"):
                    compare(base, score(p, self.reviews(p, [self.result()])))
        with self.assertRaises(ValueError):
            compare(base, {**base, "judge": {**self.judge, "revision": "other"}})

    def test_human_overrides_and_four_pair_buckets(self):
        self.key["items"] = [{**self.item, "question_id": i} for i in range(1, 22)]
        p = self.pack([self.pred(question_id=i) for i in range(1, 22)])
        rv = self.reviews(p, [self.result()] * 21)
        sheets = []
        for k in range(2):
            sheet = human_sheet(p)
            for i, row in enumerate(sheet):
                label = (FULL, FAIL, FULL, FAIL)[(i if k == 0 else i // 2) % 4]
                row.update(
                    grade=label,
                    coverage="sufficient",
                    grounding="grounded",
                    reason="test",
                    reviewed_by="unittest",
                    evidence=[{"index": 0, "quote": "500원"}],
                )
            sheets.append(sheet)
        report = compare(*(score(p, rv, sheet) for sheet in sheets))
        self.assertTrue(report["final_ready"])
        self.assertTrue(
            all(
                report["pairs"][k]
                for k in ("both", "candidate_only", "base_only", "neither")
            )
        )

    def test_key_template_and_oracle_provenance(self):
        path = self.root / "draft.json"
        ids = self.root / "ids.json"
        ids.write_text("[1, 2]")
        main(
            [
                "make-key",
                "--prepared",
                str(self.root),
                "--split",
                "test",
                "--ids",
                str(ids),
                "--version",
                "v1",
                "--out",
                str(path),
            ]
        )
        draft = load(path)
        self.assertEqual([i["question_id"] for i in draft["items"]], [1, 2])
        self.assertIn(self.doc, draft["source_lines"])
        with self.assertRaises(ValueError):
            check_key(draft, *corpus(self.root, "test"))
        self.item["reviewed_by"] = ""
        with self.assertRaises(ValueError):
            check_key(self.key, *corpus(self.root, "test"), require_reviewed=True)
        path = self.write_rows(
            "pred.jsonl",
            [
                {
                    "question_id": 1,
                    "status": "ok",
                    "answer": self.ans,
                    "document_ids": [self.doc],
                    "context_sha256": self.doc,
                }
            ],
        )
        self.assertEqual(
            packet(self.key, self.root, path, "oracle")["cases"][0]["task"]["contexts"],
            self.ctx,
        )
        with self.assertRaisesRegex(ValueError, "RAG needs"):
            packet(self.key, self.root, path, "rag")

    def test_qa_only_requests_one_counterexample(self):
        self.item["facts"] = [
            {"id": "f1", "expect": "8개월 재직자 중 본부장 외 직위가 있는지"}
        ]
        passage = "같은 기준일의 임원표 | 직원 가 | 담당 | 8개월"
        answer = "담당도 포함됩니다."
        p = self.pack(
            [self.pred(answer, contexts=[{"text": passage, "document_id": "other"}])]
        )
        res = self.result(answer)
        res["facts"][0]["evidence"]["quote"] = "담당 | 8개월"
        c = p["cases"][0]
        self.assertEqual(grade(c, res)["grade"], FULL)
        res["coverage"] = (
            "review"  # 공시 기준일 또는 모집단 대응을 확정할 수 없는 경우.
        )
        self.assertIsNone(grade(c, res)["grade"])
        res.update(
            coverage="sufficient", extra_error="core", grounding="unsupported_core"
        )
        self.assertEqual(grade(c, res)["grade"], FAIL)

    def test_raw_candidate_vs_trimmed_context(self):
        p = self.pack(
            [
                self.pred(
                    "확인 불가",
                    contexts=[{"document_id": self.doc, "text": "배당 기준"}],
                    retrieved_document_ids=[self.doc],
                )
            ]
        )
        res = self.result(coverage="absent")
        res["facts"][0].update(verdict="missing", answer_quote="", evidence=None)
        r = score(p, self.reviews(p, [res]))["questions"][0]
        self.assertEqual(
            r["expected_document"], {"retrieved": True, "in_contexts": True}
        )
        self.assertEqual((r["coverage"], r["grounding"]), ("absent", "grounded"))
        self.assertIn("검색·문맥 근거 부족", r["diagnostics"])

    def test_unsupported_magnitude_and_inherited_unit(self):
        r = self.result("1000", "1000")
        r["facts"][0].update(unit_basis="answer", unit_quote="원", unit="원")
        c = self.pack([self.pred("단위 백만원, 합계 1000")])["cases"][0]
        self.assertIsNone(grade(c, r)["grade"])
        for a, literal in (("1억 1000원", "1000원"), ("(1000원)", "1000원")):
            c = self.pack([self.pred(a)])["cases"][0]
            self.assertIsNone(grade(c, self.result(a, literal))["grade"])
        c = self.pack([self.pred("1000달러")])["cases"][0]
        self.assertEqual(grade(c, self.result("1000달러", "1000달러"))["grade"], FAIL)

    def test_same_input_coverage_disagreement_is_listed_once(self):
        p = self.pack()
        r1 = self.result()
        r2 = self.result(coverage="partial")
        r2["facts"][0].update(verdict="missing", answer_quote="", evidence=None)
        base = score(p, self.reviews(p, [r1]))
        other = score(p, self.reviews(p, [r2]))
        report = compare(base, other)
        self.assertEqual(report["coverage_disagreements"], [1])
        self.assertTrue(report["automatic_complete"])
        self.assertEqual(report["review_needed"], {"count": 1, "question_ids": [1]})
        self.assertFalse(report["final_ready"])

    def test_human_only_and_packet_integrity(self):
        p = self.pack()
        sheet = human_sheet(p)
        sheet[0].update(
            grade=PARTIAL,
            reason="fixture",
            reviewed_by="unittest",
            grounding="grounded",
            coverage="sufficient",
        )
        r = score(p, overrides=sheet)
        self.assertEqual(r["judge"]["kind"], "human_only")
        self.assertEqual(r["questions"][0]["grade"], PARTIAL)
        p["cases"][0]["generation"]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            score(p, overrides=sheet)

    def test_cli_mock_judge_cache_and_blinding(self):
        expected = self.result()
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                calls.append(json.loads(payload["messages"][-1]["content"]))
                reply = json.dumps(
                    {"choices": [{"message": {"content": json.dumps(expected)}}]}
                ).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(reply)

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            p = self.pack()
            path = self.root / "packet.json"
            path.write_text(json.dumps(p))
            args = [
                "judge",
                "--packet",
                str(path),
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                "--model",
                "dummy",
                "--revision",
                "mock-v1",
                "--cache",
                str(self.root / "cache"),
            ]
            with patch.dict(
                os.environ,
                {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
            ):
                for i in (1, 2):
                    main(args + ["--out", str(self.root / f"r{i}.json")])
            self.assertEqual(len(calls), 1)
            self.assertEqual(
                set(calls[0]),
                {
                    "question",
                    "source_scope",
                    "context_sources",
                    "key",
                    "gold_evidence",
                    "contexts",
                    "answer",
                    "allowed_errors",
                },
            )
            self.assertEqual(
                score(p, load(self.root / "r2.json"))["questions"][0]["grade"], FULL
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
