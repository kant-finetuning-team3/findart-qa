from contextlib import redirect_stdout
from hashlib import sha256
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import eval_sft_dev100 as mod


def make_score_row(qid: int, grade: str, errors: list[str], reason: str = "근거") -> dict:
    return {
        "question_id": qid,
        "grade": grade,
        "auto": {"grade": grade, "errors": errors, "detail": {"errors": errors, "reason": reason}},
    }


def make_pred_row(
    qid: int,
    answer: str = "정상 답변",
    sha: str = "sha_a",
    status: str = "ok",
    finish_reason: str = "stop",
    input_tokens: int = 1500,
    generated_tokens: int = 20,
) -> dict:
    return {
        "question_id": qid,
        "question": f"질문 {qid}",
        "status": status,
        "answer": answer,
        "answer_sha256": sha256(answer.encode("utf-8")).hexdigest(),
        "context_sha256": sha,
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "max_new_tokens": 1024,
        "finish_reason": finish_reason,
    }


class TestEvalSftDev100(unittest.TestCase):
    def test_extract_precheck_and_compare_with_tag_transitions(self) -> None:
        with TemporaryDirectory() as td:
            d = Path(td)
            ids_path = d / "ids.json"
            mod.write_json(ids_path, [1, 2, 3, 4])

            proto = {"key": "k1", "policy": "p1", "judge_prompt": "j1", "scoring_version": 2, "mode": "oracle"}
            judge = {"model": "same-judge", "revision": "v1", "temperature": 0}

            # 1) extract-base 검증
            raw_score = {
                "protocol": proto,
                "judge": judge,
                "questions": [
                    make_score_row(1, "완전 충족", []),
                    make_score_row(2, "완전 충족", []),
                    make_score_row(3, "미흡", ["계산·방향 오류"]),
                    make_score_row(4, "부분 충족", ["요구 항목 누락"]),
                    make_score_row(99, "미흡", ["기타"]),
                ],
            }
            mod.write_json(d / "pre_dev_score.json", raw_score)
            mod.write_jsonl(
                d / "all_preds.jsonl",
                [
                    make_pred_row(1, answer="원본1", sha="s1", input_tokens=1200, generated_tokens=30),
                    make_pred_row(2, answer="원본2", sha="s2", input_tokens=2500, generated_tokens=40),
                    make_pred_row(3, answer="원본3", sha="s3", input_tokens=4500, generated_tokens=50),
                    make_pred_row(4, answer="원본4", sha="s4", input_tokens=1800, generated_tokens=60),
                    make_pred_row(99, sha="s99"),
                ],
            )
            rc = mod.main([
                "extract-base",
                "--ids", str(ids_path),
                "--score", str(d / "pre_dev_score.json"),
                "--preds", str(d / "all_preds.jsonl"),
                "--out-dir", str(d / "out"),
            ])
            self.assertEqual(rc, 0)
            base_score_path = d / "out" / "base_p0_dev100_score.json"
            base_pred_path = d / "out" / "base_p0_dev100_predictions.jsonl"
            self.assertEqual(len(mod.read_json(base_score_path)["questions"]), 4)

            # 2) precheck (중복 + <think> 누출 + train_summary)
            mod.write_jsonl(
                d / "exp_preds.jsonl",
                [
                    make_pred_row(1, answer="", status="empty", sha="s1"),
                    make_pred_row(1, answer="복구된 정상 답변", status="ok", sha="s1", generated_tokens=35),
                    make_pred_row(2, answer="<think>누출</think>답변", sha="s2", generated_tokens=45),
                    make_pred_row(3, answer="개선 답변", sha="s3", generated_tokens=55),
                    make_pred_row(4, answer="여전히 부족", sha="s4", finish_reason="length", generated_tokens=1024),
                ],
            )
            mod.write_json(
                d / "train_summary.json",
                {
                    "global_step": 96,
                    "training_loss": 0.25,
                    "log_history": [
                        {"step": 5, "epoch": 0.5, "loss": 0.5, "grad_norm": 1.2},
                        {"step": 64, "epoch": 2.0, "loss": 0.2, "grad_norm": 0.8},
                    ],
                },
            )
            clean_path = d / "exp_clean.jsonl"
            rc = mod.main([
                "precheck",
                "--ids", str(ids_path),
                "--preds", str(d / "exp_preds.jsonl"),
                "--base-preds", str(base_pred_path),
                "--train-summary", str(d / "train_summary.json"),
                "--out-clean", str(clean_path),
            ])
            self.assertEqual(rc, 0)
            cleaned = mod.read_jsonl(clean_path)
            self.assertEqual([r["question_id"] for r in cleaned], [1, 2, 3, 4])
            self.assertEqual(cleaned[0]["answer"], "복구된 정상 답변")

            # 3) compare (개선 1, 회귀 1, 고착 1, 유지 1 + 오류 태그 순전이)
            exp_score = {
                "protocol": proto,
                "judge": judge,
                "questions": [
                    make_score_row(1, "완전 충족", []),
                    make_score_row(2, "미흡", ["지문 밖 주장"]),
                    make_score_row(3, "완전 충족", []),
                    make_score_row(4, "부분 충족", ["요구 항목 누락"]),
                ],
            }
            mod.write_json(d / "exp_score.json", exp_score)
            out_md = d / "report.md"
            out_json = d / "report.json"
            rc = mod.main([
                "compare",
                "--ids", str(ids_path),
                "--base-score", str(base_score_path),
                "--exp-score", str(d / "exp_score.json"),
                "--base-preds", str(base_pred_path),
                "--exp-preds", str(clean_path),
                "--out-md", str(out_md),
                "--out-json", str(out_json),
                "--regression-limit", "0",
            ])
            self.assertEqual(rc, 0)
            res = mod.read_json(out_json)
            self.assertEqual(res["judge_mismatches"], [])
            self.assertEqual(res["matrix_2x2"]["improved"], [3])
            self.assertEqual(res["matrix_2x2"]["regressed"], [2])
            self.assertEqual(res["matrix_2x2"]["stuck"], [4])
            self.assertEqual(res["matrix_2x2"]["kept"], [1])
            self.assertEqual(res["error_tags"]["계산·방향 오류"]["resolved"], 1)
            self.assertEqual(res["error_tags"]["지문 밖 주장"]["introduced"], 1)
            self.assertEqual(res["error_tags"]["요구 항목 누락"]["persisted"], 1)
            self.assertTrue(res["rollback_recommended"])
            self.assertIn("ROLLBACK 권고", out_md.read_text(encoding="utf-8"))

    def test_precheck_fails_on_sha_mismatch(self) -> None:
        with TemporaryDirectory() as td:
            d = Path(td)
            mod.write_json(d / "ids.json", [1])
            mod.write_jsonl(d / "base.jsonl", [make_pred_row(1, sha="good")])
            mod.write_jsonl(d / "exp.jsonl", [make_pred_row(1, sha="bad")])
            rc = mod.main([
                "precheck",
                "--ids", str(d / "ids.json"),
                "--preds", str(d / "exp.jsonl"),
                "--base-preds", str(d / "base.jsonl"),
            ])
            self.assertEqual(rc, 1)

    def test_precheck_warns_on_identical_answers_to_base(self) -> None:
        with TemporaryDirectory() as td:
            d = Path(td)
            mod.write_json(d / "ids.json", [1, 2])
            rows = [make_pred_row(1, answer="같은답1", sha="s1"), make_pred_row(2, answer="같은답2", sha="s2")]
            mod.write_jsonl(d / "base.jsonl", rows)
            mod.write_jsonl(d / "exp.jsonl", rows)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mod.main([
                    "precheck",
                    "--ids", str(d / "ids.json"),
                    "--preds", str(d / "exp.jsonl"),
                    "--base-preds", str(d / "base.jsonl"),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("LoRA 미반영/침묵 실패 의심", buf.getvalue())

    def test_judge_mismatch_and_pending_review_separation(self) -> None:
        with TemporaryDirectory() as td:
            d = Path(td)
            ids_path = d / "ids.json"
            mod.write_json(ids_path, [1, 2])
            mod.write_jsonl(d / "base_p.jsonl", [make_pred_row(1, sha="s1"), make_pred_row(2, sha="s2")])
            mod.write_jsonl(d / "exp_p.jsonl", [make_pred_row(1, answer="수정1", sha="s1"), make_pred_row(2, answer="수정2", sha="s2")])
            mod.write_json(
                d / "base_s.json",
                {
                    "protocol": {"mode": "oracle"},
                    "judge": {"model": "antigravity-self-judge", "revision": "v1", "temperature": 0},
                    "questions": [
                        make_score_row(1, "완전 충족", []),
                        make_score_row(2, "미흡", ["단위·환산 오류"]),
                    ],
                },
            )
            mod.write_json(
                d / "exp_s.json",
                {
                    "protocol": {"mode": "oracle"},
                    "judge": {"model": "claude-code-judge", "revision": "v1", "temperature": 0},
                    "review_needed": {"count": 1, "question_ids": [1]},
                    "questions": [
                        make_score_row(1, "보류", []),
                        make_score_row(2, "완전 충족", []),
                    ],
                },
            )
            out_md = d / "rep.md"
            out_json = d / "rep.json"
            rc = mod.main([
                "compare",
                "--ids", str(ids_path),
                "--base-score", str(d / "base_s.json"),
                "--exp-score", str(d / "exp_s.json"),
                "--base-preds", str(d / "base_p.jsonl"),
                "--exp-preds", str(d / "exp_p.jsonl"),
                "--out-md", str(out_md),
                "--out-json", str(out_json),
                "--regression-limit", "0",
            ])
            self.assertEqual(rc, 0)
            res = mod.read_json(out_json)
            self.assertTrue(any("judge.model" in m for m in res["judge_mismatches"]))
            self.assertEqual(res["matrix_2x2"]["regressed"], [])
            self.assertEqual(res["matrix_2x2"]["pending_from_pass"], [1])
            self.assertEqual(res["worst_case_regressed"], 1)
            self.assertFalse(res["rollback_recommended"])
            self.assertTrue(res["worst_case_rollback"])
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("WARNING: Judge/Protocol Mismatch", md_txt)
            self.assertIn("PROVISIONAL: 보류 1건 포함", md_txt)


if __name__ == "__main__":
    unittest.main()