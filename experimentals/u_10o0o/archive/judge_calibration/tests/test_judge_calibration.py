"""실험용 순수 LLM Judge, 보정 지표, 층화 추출 및 추론 파이프라인 테스트."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

TRACK_DIR = Path(__file__).resolve().parents[1]
ROOT = TRACK_DIR.parents[2]
for p in (str(ROOT), str(TRACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from calibrate_judge import (  # noqa: E402
    cohens_kappa,
    compare_calibration_reports,
    evaluate_calibration,
    load_calibration_panel,
    main as calibrate_main,
    split_anchors_and_eval_panel,
)
from pure_judge import (  # noqa: E402
    grade_pure_llm,
    load_pure_judge_prompt,
    render_calibrated_prompt,
)
from infer_p0 import format_prediction_row, load_pending_prompts, run_inference  # noqa: E402
from select_subset import select_calibration_subset  # noqa: E402
from src.evaluation import (  # noqa: E402
    CATALOG,
    FAIL,
    FULL,
    PARTIAL,
    default_ids,
    load,
    packet,
    save_new,
    text_hash,
)


class JudgeCalibrationTrackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

        self.source = "배당 기준은 보통주다.\n기말 500원, 중간 500원"
        self.doc = text_hash(self.source)
        self.question = "보통주 현금배당금 합계는 얼마인가?"
        self.qa = [
            {
                "question_id": qid,
                "question": self.question,
                "expected_document_ids": [self.doc],
            }
            for qid in range(1, 5)
        ]
        self.write_rows(
            "rag_documents.jsonl", [{"document_id": self.doc, "text": self.source}]
        )
        self.write_rows("qa_train_dev_candidates.jsonl", self.qa)
        self.write_rows("qa_test_candidates.jsonl", [])

        self.key = {
            "version": "cal-v1",
            "split": "calibration",
            "items": [
                {
                    "question_id": qid,
                    "document_id": self.doc,
                    "reviewed_by": "human_calibrator",
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "보통주 현금배당금 합계 1,000원",
                            "number": {"value": "1000", "unit": "원"},
                        }
                    ],
                    "evidence_lines": [2],
                }
                for qid in range(1, 5)
            ],
        }

    def write_rows(self, name: str, values: list[dict]) -> Path:
        path = self.root / name
        path.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values),
            encoding="utf-8",
        )
        return path

    def sample_panel(self) -> list[dict]:
        return [
            {
                "question_id": 1,
                "question": self.question,
                "answer": "보통주 현금배당금 합계는 1천원입니다.",
                "key": self.key["items"][0],
                "anchor": True,
                "human": {
                    "grade": FULL,
                    "coverage": "sufficient",
                    "grounding": "grounded",
                    "errors": [],
                    "reason": "1천원은 1,000원과 동일 금액 환산이다.",
                    "reviewed_by": "calibrator_a",
                },
            },
            {
                "question_id": 2,
                "question": self.question,
                "answer": "배당 합계는 1,000입니다.",
                "key": self.key["items"][1],
                "human": {
                    "grade": PARTIAL,
                    "coverage": "sufficient",
                    "grounding": "grounded",
                    "errors": ["단위·환산 오류"],
                    "reason": "수치는 맞지만 원 단위를 생략했다.",
                    "reviewed_by": "calibrator_a",
                },
            },
            {
                "question_id": 3,
                "question": self.question,
                "answer": "배당 합계는 1,000백만원입니다.",
                "key": self.key["items"][2],
                "anchor": True,
                "human": {
                    "grade": FAIL,
                    "coverage": "sufficient",
                    "grounding": "grounded",
                    "errors": ["단위·환산 오류"],
                    "reason": "단위 배수가 100만 배 틀렸다.",
                    "reviewed_by": "calibrator_a",
                },
            },
            {
                "question_id": 4,
                "question": self.question,
                "answer": "총액은 1,000원입니다.",
                "key": self.key["items"][3],
                "human": {
                    "grade": FULL,
                    "coverage": "sufficient",
                    "grounding": "grounded",
                    "errors": [],
                    "reason": "정확한 수치와 단위를 제시했다.",
                    "reviewed_by": "calibrator_a",
                },
            },
        ]

    def test_pure_llm_grades_without_regex_or_substring_micromanagement(self):
        preds = [
            {
                "question_id": 1,
                "status": "ok",
                "answer": "천 원입니다.",
                "document_ids": [self.doc],
                "context_sha256": self.doc,
            }
        ]
        small_key = {**self.key, "items": [self.key["items"][0]]}
        pack = packet(
            small_key, self.root, self.write_rows("preds.jsonl", preds), "oracle"
        )

        decision = {
            "grade": FULL,
            "fact_verdicts": {"f1": "pass"},
            "coverage": "sufficient",
            "grounding": "grounded",
            "errors": [],
            "reason": "의미상 1,000원과 정확히 일치한다.",
        }
        graded = grade_pure_llm(pack["cases"][0], decision)
        self.assertEqual(graded["grade"], FULL)
        self.assertEqual(graded["fact_verdicts"], {"f1": "pass"})
        self.assertIsNone(
            grade_pure_llm(pack["cases"][0], {**decision, "coverage": "review"})[
                "grade"
            ]
        )

    def test_kappa_gate_disjoint_anchor_split_and_comparison(self):
        self.assertAlmostEqual(
            cohens_kappa([FULL, PARTIAL, FAIL], [FULL, PARTIAL, FAIL]), 1.0
        )
        self.assertAlmostEqual(
            cohens_kappa(
                [FULL, PARTIAL, FAIL], [FULL, PARTIAL, FAIL], quadratic_weighted=True
            ),
            1.0,
        )

        panel_path = self.write_rows("panel.jsonl", self.sample_panel())
        panel = load_calibration_panel(panel_path)
        anchors, holdout = split_anchors_and_eval_panel(panel, limit=2, max_per_grade=1)
        self.assertEqual(
            {a["question_id"] for a in anchors} & {h["question_id"] for h in holdout},
            set(),
        )

        rendered = render_calibrated_prompt(load_pure_judge_prompt(), anchors)
        self.assertIn("Calibration Anchors", rendered)

        good_auto = [
            {"question_id": 1, "grade": FULL, "detail": {"reason": "ok"}},
            {"question_id": 2, "grade": PARTIAL, "detail": {"reason": "unit omitted"}},
            {"question_id": 3, "grade": FAIL, "detail": {"reason": "wrong unit scale"}},
            {"question_id": 4, "grade": FULL, "detail": {"reason": "ok"}},
        ]
        good = evaluate_calibration(panel, good_auto)
        self.assertTrue(good["gate"]["passed"])
        self.assertEqual(good["critical_false_passes"], 0)

        bad_auto = [
            good_auto[0],
            good_auto[1],
            {"question_id": 3, "grade": FULL, "detail": {"reason": "miss"}},
            good_auto[3],
        ]
        bad = evaluate_calibration(panel, bad_auto)
        self.assertFalse(bad["gate"]["passed"])
        self.assertEqual(bad["critical_false_passes"], 1)
        self.assertTrue(compare_calibration_reports(bad, good)["candidate_gate_passed"])

    def test_end_to_end_experimental_cli_with_holdout_split(self):
        panel = self.sample_panel()
        panel_path = self.write_rows("panel.jsonl", panel)
        preds = [
            {
                "question_id": row["question_id"],
                "status": "ok",
                "answer": row["answer"],
                "document_ids": [self.doc],
                "context_sha256": self.doc,
            }
            for row in panel
        ]
        pack = packet(
            self.key, self.root, self.write_rows("preds.jsonl", preds), "oracle"
        )
        packet_path = self.root / "cal.packet.json"
        save_new(packet_path, pack)

        anchors_path = self.root / "anchors.json"
        eval_panel_path = self.root / "eval_panel.json"
        calibrate_main(
            [
                "split-anchors",
                "--panel",
                str(panel_path),
                "--anchors-out",
                str(anchors_path),
                "--eval-out",
                str(eval_panel_path),
                "--limit",
                "2",
                "--max-per-grade",
                "1",
            ]
        )

        decisions = {
            row["question_id"]: {
                "grade": row["human"]["grade"],
                "fact_verdicts": {
                    "f1": "pass"
                    if row["human"]["grade"] == FULL
                    else (
                        "unit_missing" if row["human"]["grade"] == PARTIAL else "wrong"
                    )
                },
                "coverage": row["human"]["coverage"],
                "grounding": row["human"]["grounding"],
                "errors": row["human"]["errors"],
                "reason": row["human"]["reason"],
            }
            for row in panel
        }
        seen_prompts: list[str] = []

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen_prompts.append(body["messages"][0]["content"])
                task_payload = json.loads(body["messages"][1]["content"])
                qid = next(
                    r["question_id"]
                    for r in panel
                    if r["answer"] == task_payload["answer"]
                )
                reply = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        decisions[qid], ensure_ascii=False
                                    )
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(reply)

        server = HTTPServer(("127.0.0.1", 0), MockHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            judge_out = self.root / "pure.judge.json"
            score_out = self.root / "pure.score.json"
            report_out = self.root / "cal_report.json"

            calibrate_main(
                [
                    "judge-and-score",
                    "--packet",
                    str(packet_path),
                    "--endpoint",
                    f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    "--model",
                    "pure-mock",
                    "--revision",
                    "v1",
                    "--anchors",
                    str(anchors_path),
                    "--cache",
                    str(self.root / "cache"),
                    "--judge-out",
                    str(judge_out),
                    "--score-out",
                    str(score_out),
                ]
            )
            self.assertEqual(len(seen_prompts), 4)
            self.assertIn("Calibration Anchors", seen_prompts[0])

            calibrate_main(
                [
                    "evaluate",
                    "--panel",
                    str(eval_panel_path),
                    "--score",
                    str(score_out),
                    "--strict-gate",
                    "--out",
                    str(report_out),
                ]
            )
            report = load(report_out)
            self.assertTrue(report["gate"]["passed"])
            self.assertEqual(
                report["total"], 2
            )  # Hold-out 검증 문항으로만 엄격히 채점되는지 확인한다.
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_stratified_calibration_subset_includes_all_numeric_and_limit_items(self):
        catalog = load(CATALOG)
        cal_ids = default_ids("calibration")
        subset = select_calibration_subset(catalog, cal_ids, size=30, seed=42)
        self.assertEqual(len(subset), 30)
        self.assertEqual(subset, sorted(set(subset)))
        self.assertTrue(set(subset) <= set(cal_ids))

        indexed = {item["question_id"]: item for item in catalog["items"]}
        expected_priority = {
            qid
            for qid in cal_ids
            if any(
                "number" in fact or fact.get("kind") == "limit"
                for fact in indexed[qid]["facts"]
            )
        }
        self.assertTrue(expected_priority <= set(subset))

    def test_infer_p0_dry_run_resume_and_prediction_schema(self):
        prompts = [
            {
                "question_id": 1,
                "question": self.question,
                "document_ids": [self.doc],
                "context_sha256": self.doc,
                "messages": [{"role": "user", "content": "q1"}],
            },
            {
                "question_id": 2,
                "question": self.question,
                "document_ids": [self.doc],
                "context_sha256": self.doc,
                "messages": [{"role": "user", "content": "q2"}],
            },
        ]
        prompts_path = self.write_rows("oracle-prompts.jsonl", prompts)
        out_path = self.root / "preds.jsonl"

        pred_one = format_prediction_row(
            prompts[0],
            answer="1,000원입니다.",
            generated_tokens=6,
            max_new_tokens=1024,
            finish_reason="stop",
            run_id="cal_smoke",
        )
        out_path.write_text(
            json.dumps(pred_one, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        pending, completed = load_pending_prompts(prompts_path, out_path, resume=True)
        self.assertEqual(completed, {1})
        self.assertEqual([row["question_id"] for row in pending], [2])

        summary = run_inference(
            prompts_path=prompts_path,
            out_path=out_path,
            run_id="cal_smoke",
            resume=True,
            dry_run=True,
        )
        self.assertTrue(summary["dry_run"])
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["pending"], 1)

        # 생성된 예측 행이 공식 packet(..., mode="oracle")에 바로 수용되는지 확인한다.
        small_key = {**self.key, "items": [self.key["items"][0]]}
        pack = packet(small_key, self.root, out_path, "oracle")
        self.assertEqual(pack["cases"][0]["question_id"], 1)


if __name__ == "__main__":
    unittest.main()
