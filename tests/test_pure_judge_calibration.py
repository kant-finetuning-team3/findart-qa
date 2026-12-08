"""공용 순수 LLM Judge, 보정 앵커 설정 및 CLI 보정 게이트 회귀 테스트."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from scripts.evaluate import main as evaluate_main
from src.evaluation import (
    FAIL,
    FULL,
    PARTIAL,
    compare,
    default_ids,
    grade_pure_llm,
    load,
    load_calibration_anchors,
    load_calibration_policy,
    load_pure_judge_prompt,
    packet,
    render_calibrated_prompt,
    save_new,
    score,
    text_hash,
)


class SharedPureJudgeCalibrationTest(unittest.TestCase):
    """공용 계층으로 승격된 pure_llm 채점 및 Calibration 계약을 검증한다."""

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
            "version": "cal-shared-v1",
            "split": "calibration",
            "items": [
                {
                    "question_id": qid,
                    "document_id": self.doc,
                    "reviewed_by": "shared_verifier",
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

    def test_shipped_calibration_configs_and_no_test_leakage(self):
        anchors = load_calibration_anchors()
        policy = load_calibration_policy()
        prompt = load_pure_judge_prompt()

        self.assertEqual(len(anchors), 6)
        cal_pool = set(default_ids("calibration"))
        test_pool = set(default_ids("test"))
        self.assertEqual(len(cal_pool), 57)
        anchor_ids = {item["question_id"] for item in anchors}
        self.assertIn(38, anchor_ids)
        self.assertIn(13714, anchor_ids)
        self.assertNotIn(8717, anchor_ids)
        self.assertTrue(anchor_ids <= cal_pool)
        self.assertTrue(anchor_ids.isdisjoint(test_pool))

        # 6개 앵커의 등급 균형(완전 2, 부분 2, 미흡 2)을 검증한다.
        grade_counts = {grade: 0 for grade in (FULL, PARTIAL, FAIL)}
        for item in anchors:
            grade_counts[item["human"]["grade"]] += 1
        self.assertEqual(grade_counts, {FULL: 2, PARTIAL: 2, FAIL: 2})

        # 13714번 앵커가 answer-key.json의 facts/notes 및 지정 판정 메타데이터와 일치하는지 검증한다.
        anchor_13714 = next(item for item in anchors if item["question_id"] == 13714)
        self.assertEqual(anchor_13714["human"]["grade"], FAIL)
        self.assertEqual(anchor_13714["human"]["coverage"], "sufficient")
        self.assertEqual(anchor_13714["human"]["grounding"], "grounded")
        self.assertEqual(anchor_13714["human"]["errors"], ["대상·계정 혼동"])
        answer_key = load(
            Path(__file__).resolve().parents[1]
            / "configs/evaluation/v1/answer-key.json"
        )
        key_13714 = next(
            item for item in answer_key["items"] if item["question_id"] == 13714
        )
        self.assertEqual(anchor_13714["key"]["facts"], key_13714["facts"])
        self.assertEqual(anchor_13714["key"]["notes"], key_13714["notes"])

        # 보강된 pure_judge.md의 입력 필드 및 메타데이터·타사 오검색 채점 규칙 키워드를 검증한다.
        self.assertIn("thresholds", policy)
        self.assertIn("fact_verdicts", prompt)
        for keyword in (
            "source_scope",
            "context_sources",
            "source_references",
            "대상·계정 혼동",
            "absent",
            "grounded",
            "unsupported_core",
            "H2",
        ):
            self.assertIn(keyword, prompt)

        rendered = render_calibrated_prompt(prompt, anchors)
        self.assertIn("Calibration Anchors", rendered)
        self.assertIn("13714", rendered)
        self.assertNotIn("8717", rendered)

    def test_score_and_compare_isolate_hybrid_and_pure_llm_modes(self):
        preds = [
            {
                "question_id": 1,
                "status": "ok",
                "answer": "보통주 배당금 합계는 1천원입니다.",
                "document_ids": [self.doc],
                "context_sha256": self.doc,
            }
        ]
        small_key = {**self.key, "items": [self.key["items"][0]]}
        pack = packet(
            small_key, self.root, self.write_rows("preds.jsonl", preds), "oracle"
        )
        rid = pack["cases"][0]["request_id"]

        pure_decision = {
            "grade": FULL,
            "fact_verdicts": {"f1": "pass"},
            "coverage": "sufficient",
            "grounding": "grounded",
            "errors": [],
            "reason": "1천원은 1,000원과 동일 금액 환산이다.",
        }
        self.assertEqual(grade_pure_llm(pack["cases"][0], pure_decision)["grade"], FULL)

        pure_reviews = {
            "protocol": pack["protocol"],
            "judge": {"model": "pure-j", "revision": "r1", "judge_mode": "pure_llm"},
            "rows": [{"question_id": 1, "request_id": rid, "result": pure_decision}],
        }
        pure_scored = score(pack, pure_reviews)
        self.assertEqual(pure_scored["questions"][0]["grade"], FULL)
        self.assertEqual(pure_scored["judge"]["judge_mode"], "pure_llm")

        hybrid_scored = score(
            pack,
            {
                "protocol": pack["protocol"],
                "judge": {"model": "pure-j", "revision": "r1"},
                "rows": [
                    {
                        "question_id": 1,
                        "request_id": rid,
                        "result": {
                            "facts": [
                                {
                                    "id": "f1",
                                    "verdict": "pass",
                                    "answer_quote": "1천원",
                                    "number_quote": "1천원",
                                    "evidence": {
                                        "index": 0,
                                        "quote": "기말 500원, 중간 500원",
                                    },
                                }
                            ],
                            "coverage": "sufficient",
                            "grounding": "grounded",
                            "extra_error": "none",
                            "errors": [],
                            "reason": "일치",
                        },
                    }
                ],
            },
        )
        # hybrid 결과와 pure_llm 결과는 Judge 설정 불일치로 혼합 비교할 수 없어야 한다.
        with self.assertRaisesRegex(ValueError, "same key, mode, judge"):
            compare(hybrid_scored, pure_scored)

        with self.assertRaisesRegex(ValueError, "Unknown judge mode"):
            score(
                pack,
                {
                    "protocol": pack["protocol"],
                    "judge": {
                        "model": "pure-j",
                        "revision": "r1",
                        "judge_mode": "invalid_mode",
                    },
                    "rows": [],
                },
            )

    def test_shared_cli_split_anchors_pure_judge_score_and_calibrate_gate(self):
        panel = [
            {
                "question_id": 1,
                "question": self.question,
                "answer": "합계는 1천원입니다.",
                "key": self.key["items"][0],
                "anchor": True,
                "human": {
                    "grade": FULL,
                    "coverage": "sufficient",
                    "grounding": "grounded",
                    "errors": [],
                    "reason": "동일 금액 환산",
                    "reviewed_by": "reviewer",
                },
            },
            {
                "question_id": 2,
                "question": self.question,
                "answer": "합계는 1,000입니다.",
                "key": self.key["items"][1],
                "human": {
                    "grade": PARTIAL,
                    "coverage": "sufficient",
                    "grounding": "grounded",
                    "errors": ["단위·환산 오류"],
                    "reason": "단위 누락",
                    "reviewed_by": "reviewer",
                },
            },
            {
                "question_id": 3,
                "question": self.question,
                "answer": "합계는 1,000백만원입니다.",
                "key": self.key["items"][2],
                "anchor": True,
                "human": {
                    "grade": FAIL,
                    "coverage": "sufficient",
                    "grounding": "grounded",
                    "errors": ["단위·환산 오류"],
                    "reason": "단위 배수 오류",
                    "reviewed_by": "reviewer",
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
                    "reason": "수치·단위 정확",
                    "reviewed_by": "reviewer",
                },
            },
        ]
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

        anchors_out = self.root / "anchors.json"
        eval_out = self.root / "eval.json"
        with redirect_stdout(io.StringIO()):
            evaluate_main(
                [
                    "split-anchors",
                    "--panel",
                    str(panel_path),
                    "--anchors-out",
                    str(anchors_out),
                    "--eval-out",
                    str(eval_out),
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
            endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            judge_out = self.root / "pure.judge.json"
            score_out = self.root / "pure.score.json"
            cal_out = self.root / "cal.report.json"

            with (
                patch.dict(
                    os.environ,
                    {
                        "NO_PROXY": "127.0.0.1,localhost",
                        "no_proxy": "127.0.0.1,localhost",
                    },
                ),
                redirect_stdout(io.StringIO()),
            ):
                evaluate_main(
                    [
                        "judge",
                        "--packet",
                        str(packet_path),
                        "--judge-mode",
                        "pure_llm",
                        "--anchors",
                        str(anchors_out),
                        "--endpoint",
                        endpoint,
                        "--model",
                        "pure-mock",
                        "--revision",
                        "v1",
                        "--cache",
                        str(self.root / "cache"),
                        "--out",
                        str(judge_out),
                    ]
                )
                # 기본 앵커(configs/evaluation/v1/calibration-anchors.json) 자동 결합 및 --no-anchors 동작을 검증한다.
                evaluate_main(
                    [
                        "judge",
                        "--packet",
                        str(packet_path),
                        "--judge-mode",
                        "pure_llm",
                        "--endpoint",
                        endpoint,
                        "--model",
                        "pure-mock",
                        "--revision",
                        "v1",
                        "--cache",
                        str(self.root / "cache"),
                        "--out",
                        str(self.root / "pure.default.judge.json"),
                    ]
                )
                evaluate_main(
                    [
                        "judge",
                        "--packet",
                        str(packet_path),
                        "--judge-mode",
                        "pure_llm",
                        "--no-anchors",
                        "--endpoint",
                        endpoint,
                        "--model",
                        "pure-mock",
                        "--revision",
                        "v1",
                        "--cache",
                        str(self.root / "cache"),
                        "--out",
                        str(self.root / "pure.zero.judge.json"),
                    ]
                )

            self.assertIn("Calibration Anchors", seen_prompts[0])
            self.assertIn(
                "86.73%", seen_prompts[4]
            )  # 기본 6-앵커(qid=38 포함) 자동 로드 확인
            self.assertNotIn("Calibration Anchors", seen_prompts[8])

            with (
                patch.dict(
                    os.environ,
                    {
                        "NO_PROXY": "127.0.0.1,localhost",
                        "no_proxy": "127.0.0.1,localhost",
                    },
                ),
                redirect_stdout(io.StringIO()),
            ):
                evaluate_main(
                    [
                        "score",
                        "--packet",
                        str(packet_path),
                        "--reviews",
                        str(judge_out),
                        "--out",
                        str(score_out),
                    ]
                )
                evaluate_main(
                    [
                        "calibrate",
                        "--panel",
                        str(eval_out),
                        "--score",
                        str(score_out),
                        "--strict-gate",
                        "--out",
                        str(cal_out),
                    ]
                )
            report = load(cal_out)
            self.assertTrue(report["gate"]["passed"])
            self.assertEqual(report["total"], 2)

            bad_score = load(score_out)
            bad_score["questions"][3]["grade"] = FAIL
            bad_score["questions"][3]["auto"]["grade"] = FAIL
            bad_score_path = self.root / "bad.score.json"
            save_new(bad_score_path, bad_score)
            with (
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as failure,
            ):
                evaluate_main(
                    [
                        "calibrate",
                        "--panel",
                        str(eval_out),
                        "--score",
                        str(bad_score_path),
                        "--strict-gate",
                        "--out",
                        str(self.root / "bad.cal.report.json"),
                    ]
                )
            self.assertEqual(failure.exception.code, 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
