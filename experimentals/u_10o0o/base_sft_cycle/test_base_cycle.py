"""Focused checks for restart safety and evidence-linked reviews (no GPU required)."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import base_cycle as cycle
from make_smoke_notebook import make_notebook


class BaseCycleTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        root = Path(self.scratch.name)
        self.prepared = root / "prepared"
        self.prepared.mkdir()
        self.out = root / "run"
        self.docs = self.prepared / "rag_documents.jsonl"
        self.qa = self.prepared / "qa_train_dev_candidates.jsonl"
        self.doc = "공시 표 2025년 매출 7억원"
        self.key = cycle.digest(self.doc)
        self.write_rows(self.docs, [{"document_id": self.key, "text": self.doc}])
        self.rows = [{"question_id": i, "question": f"질문 {i}", "expected_document_ids": [self.key],
                      "reference_answers": ["생성기에 제공하지 않는 참고답안"]} for i in (1, 2, 3)]
        self.write_rows(self.qa, self.rows)
        self.pool = cycle.load_pool(self.prepared)
        self.rubric = Path(__file__).with_name("rubric_v1.json")
        self.config = {"revision": "fixture-v1"}

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    @staticmethod
    def answer(qid, question, context):
        return {"status": "ok", "answer": f"{qid} · {question} · {context}", "at_limit": False}

    def generate(self, **kw):
        return cycle.run_batch(self.out, self.pool, self.config, self.answer, **kw)

    def exported(self, name):
        cycle.export_run(self.out)
        return [json.loads(line) for line in (self.out / (name + ".jsonl")).read_text().splitlines()]

    def review(self, qid):
        rec = next(row for row in self.exported("predictions") if row["question_id"] == qid)
        return dict(question_id=qid, answer_sha256=rec["answer_sha256"], grade="완전 충족",
                    primary_error=None, reason="원문에 기재된 금액과 일치한다.", evidence=["매출 7억원"])

    def test_pool_and_generation_inputs(self):
        self.rows[1]["question"] = "질문  1"
        self.write_rows(self.qa, self.rows)
        pool = cycle.load_pool(self.prepared)
        self.assertEqual(pool.inputs["duplicate_question_texts"], 1)
        seen = []
        def inspect(qid, question, context):
            seen.append((qid, question, context))
            return self.answer(qid, question, context)
        cycle.run_batch(self.out, pool, self.config, inspect)
        self.assertEqual(seen, [(r["question_id"], r["question"], self.doc) for r in self.rows])
        self.assertEqual(pool.inputs["qa_sha256"], cycle.file_hash(self.qa))
        for broken in ([self.rows[0], self.rows[0]], [dict(self.rows[0], expected_document_ids=["absent"])]):
            self.write_rows(self.qa, broken)
            with self.assertRaises(ValueError):
                cycle.load_pool(self.prepared)
        self.write_rows(self.docs, [{"document_id": self.key, "text": self.doc + "x"}])
        with self.assertRaises(ValueError):
            cycle.load_pool(self.prepared)

    def test_process_death_and_resume(self):
        # The child exits inside the second uncommitted inference transaction.
        child = """
import os, sys
import base_cycle as cycle
def generate(qid, question, context):
    if qid == 2:
        os._exit(37)
    return {"status":"ok", "answer":question}
cycle.run_batch(sys.argv[2], cycle.load_pool(sys.argv[1]), {"revision":"fixture-v1"}, generate)
"""
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent))
        result = subprocess.run([sys.executable, "-c", child, str(self.prepared), str(self.out)], env=env)
        self.assertEqual(result.returncode, 37)
        first = self.exported("predictions")
        self.assertEqual([r["question_id"] for r in first], [1])
        self.assertEqual(self.generate(), dict(targets=3, generated=2, skipped=1, failed=0, completed=3))
        self.assertEqual(first[0], self.exported("predictions")[0])
        self.assertEqual(self.generate()["generated"], 0)
        db = sqlite3.connect(self.out / "cycle.sqlite3")
        try:
            self.assertEqual(db.execute("pragma integrity_check").fetchone(), ("ok",))
        finally:
            db.close()

    def test_resume_manifest_and_budget(self):
        self.assertEqual(self.generate(max_new=1)["completed"], 1)
        original = self.exported("predictions")
        with self.assertRaises(ValueError):
            cycle.run_batch(self.out, self.pool, {"revision": "changed"}, self.answer)
        with self.assertRaises(ValueError):
            self.generate(question_ids=[1, 2])
        self.rows[1]["question"] += " 수정"
        self.write_rows(self.qa, self.rows)
        changed = cycle.load_pool(self.prepared)
        with self.assertRaises(ValueError):
            cycle.run_batch(self.out, changed, self.config, self.answer)
        self.assertEqual(self.exported("predictions"), original)
        self.assertEqual(self.generate(max_new=1)["generated"], 1)
        self.assertEqual(self.generate()["completed"], 3)

    def test_failed_rows_and_keyboard_interrupt(self):
        outcomes = {1: {"status": "empty", "answer": ""}, 2: {"status": "over_budget"}}
        def generate(qid, question, context):
            if qid == 3:
                raise KeyboardInterrupt("fixture")
            return outcomes[qid]
        with self.assertRaises(KeyboardInterrupt):
            cycle.run_batch(self.out, self.pool, self.config, generate)
        events = self.exported("events")
        self.assertEqual([e["question_id"] for e in events if e["event"] == "generation_failed"], [1, 2])
        self.assertEqual([e["question_id"] for e in events if e["event"] == "interrupted"], [3])
        self.assertEqual(self.exported("predictions"), [])
        self.assertEqual(self.exported("grades"), [])
        self.assertEqual(self.generate()["generated"], 3)

    def test_concurrent_resume_generates_once(self):
        called = []
        def counting(qid, question, context):
            called.append(qid)
            return self.answer(qid, question, context)
        def worker():
            return cycle.run_batch(self.out, self.pool, self.config, counting)
        with ThreadPoolExecutor(max_workers=2) as executor:
            a, b = [f.result() for f in [executor.submit(worker), executor.submit(worker)]]
        self.assertEqual(sorted(called), [1, 2, 3])
        self.assertEqual(a["generated"] + b["generated"], 3)

    def test_reviews_atomic_immutable_and_versioned(self):
        self.generate()
        one, two = self.review(1), self.review(2)
        def submit(rows, rubric=None):
            return cycle.save_reviews(self.out, self.pool, rubric or self.rubric, "judge-v1", rows)
        for bad in (dict(two, evidence=["근거 외부에 있는 내용"]), dict(two, answer_sha256="stale"),
                    dict(two, grade="부분 충족"), dict(two, secondary_errors=["기타"])):
            with self.assertRaises(ValueError):
                submit([one, bad])
            self.assertEqual(self.exported("grades"), [])
        self.assertEqual(submit([one, two]), 2)
        self.assertEqual(submit([one, two]), 0)
        with self.assertRaises(ValueError):
            submit([dict(one, reason="동일 판본 덮어쓰기")])
        path = self.out.parent / "rubric2.json"
        updated = json.loads(self.rubric.read_text())
        updated["version"] = "v2"
        path.write_text(json.dumps(updated, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(submit([one], path), 1)
        self.assertEqual(len(self.exported("grades")), 3)

    def test_portable_notebook_matches_sources_and_preserves_outputs(self):
        import base64, hashlib, zlib
        dest = self.out.with_suffix(".ipynb")
        make_notebook(dest)
        cells = json.loads(dest.read_text())["cells"]
        source = {cell["id"]: "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"}
        for name, body in source.items():
            compile(body, f"<{name}>", "exec")
        captures = {}
        def capture(relative, checksum, compressed):
            raw = zlib.decompress(base64.b64decode(compressed))
            self.assertEqual(hashlib.sha256(raw).hexdigest(), checksum)
            captures[relative] = raw
        stage_calls = source["stage-code"][source["stage-code"].index("\nstage("):]
        exec(stage_calls, {"stage": capture})
        self.assertEqual(captures["findart_stage1/base_cycle.py"], Path(cycle.__file__).read_bytes())
        self.assertEqual(captures["findart_stage1/rubric_v1.json"], self.rubric.read_bytes())
        with self.assertRaises(FileExistsError):
            make_notebook(dest)


    def test_gpu_gate_runs_before_install_and_model(self):
        from unittest.mock import patch
        dest = self.out.with_suffix(".ipynb")
        make_notebook(dest)
        cells = json.loads(dest.read_text())["cells"]
        self.assertEqual([c["id"] for c in cells[:3]], ["intro", "device", "install"])
        gate = "".join(cells[1]["source"])
        with patch("subprocess.check_output", return_value="NVIDIA A100-SXM4-40GB"), patch("builtins.print"):
            with self.assertRaises(RuntimeError):
                exec(gate, {})
        with patch("subprocess.check_output", return_value="NVIDIA L4"), patch("builtins.print"):
            exec(gate, {})

    def test_checkpoint_restore_integrity_and_existing_grades(self):
        import base64, hashlib, zlib
        from restore_checkpoint import restore_checkpoint
        cycle.run_batch(self.out, self.pool, {"gpu": "fixture"}, self.answer)
        original = (self.out / "cycle.sqlite3").read_bytes()
        sha = hashlib.sha256(original).hexdigest()
        packed = base64.b64encode(zlib.compress(original)).decode()
        nb = self.out.with_suffix(".ipynb")
        def save_notebook(checksum):
            out = {"output_type": "stream", "name": "stdout", "text": [f"CYCLE_SNAPSHOT final {checksum} {packed}\n"]}
            nb.write_text(json.dumps({"cells": [{"id": "resume", "outputs": [out]}]}))
        dest = self.out.parent / "restored" / self.out.name
        save_notebook("bad-digest")
        with self.assertRaises(ValueError):
            restore_checkpoint(nb, dest)
        self.assertFalse((dest / "cycle.sqlite3").exists())
        save_notebook(sha)
        with self.assertRaises(ValueError):
            restore_checkpoint(nb, self.out.parent / "wrong-run")
        self.assertEqual(restore_checkpoint(nb, dest)["completed"], 3)
        self.assertEqual(restore_checkpoint(nb, dest)["sha256"], sha)
        cycle.save_reviews(dest, self.pool, self.rubric, "judge", [self.review(1)])
        graded = (dest / "cycle.sqlite3").read_bytes()
        with self.assertRaises(FileExistsError):
            restore_checkpoint(nb, dest)
        self.assertEqual((dest / "cycle.sqlite3").read_bytes(), graded)


if __name__ == "__main__":
    unittest.main()
