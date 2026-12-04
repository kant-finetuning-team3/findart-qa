"""Offline regressions for full Test selection and carrying an accepted Dev config between rounds."""

import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]


def stage(notebook, directory, overrides=None):
    cells = {
        c["id"]: "".join(c["source"])
        for c in json.loads(notebook.read_bytes())["cells"]
    }
    namespace = {}
    for name in ("settings", "policies", "stage"):
        exec(
            compile(cells[name].replace("/content", str(directory)), name, "exec"),
            namespace,
        )
        if name == "settings":
            namespace.update(overrides or {})
    return namespace


class TestExperimentWorkflow(unittest.TestCase):
    test_notebook = LAB / "baseline_inference/baseline.ipynb"
    dev_notebook = LAB / "dev_tuning/dev_tuning.ipynb"

    def test_dev_accepts_l4_and_a100_before_install(self):
        notebook = json.loads(self.dev_notebook.read_bytes())
        self.assertEqual(notebook["metadata"]["accelerator"], "GPU")
        self.assertNotIn("gpuType", notebook["metadata"].get("colab", {}))
        cell = next(cell for cell in notebook["cells"] if cell["id"] == "install")
        preflight, _ = "".join(cell["source"]).split("!pip install ", 1)

        for name in ("NVIDIA L4", "NVIDIA A100-SXM4-40GB", "NVIDIA A100 80GB PCIe"):
            with (
                self.subTest(gpu=name),
                patch("subprocess.check_output", return_value=name + "\n"),
            ):
                exec(preflight, {})
        for name in ("Tesla T4", "NVIDIA L40S"):
            with (
                self.subTest(gpu=name),
                patch("subprocess.check_output", return_value=name),
            ):
                with self.assertRaisesRegex(RuntimeError, "L4 또는 A100"):
                    exec(preflight, {})
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "L4 또는 A100"):
                exec(preflight, {})

    def test_test_uses_full_pool_and_dev_uses_one_seeded_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            test = stage(self.test_notebook, root)
            with patch("secrets.randbits", side_effect=[42, 135]) as draw:
                dev = stage(self.dev_notebook, root)
                following = stage(self.dev_notebook, root)
                self.assertEqual(draw.call_count, 2)
            replay = stage(self.dev_notebook, root, {"DEV_SEED": 135})
        pool = list(range(1, 1300))
        self.assertEqual(test["qa_filename"], "qa_test_candidates.jsonl")
        self.assertEqual(test["select_ids"](pool), pool)
        self.assertEqual(list(test["policies"]), ["init"])
        self.assertEqual(dev["qa_filename"], "qa_train_dev_candidates.jsonl")
        self.assertEqual(
            dev["select_ids"](pool),
            sorted(random.Random(42).sample(pool, dev["DEV_SIZE"])),
        )
        self.assertEqual(following["sample_metadata"]["dev_seed"], 135)
        self.assertNotEqual(dev["select_ids"](pool), following["select_ids"](pool))
        self.assertEqual(following["select_ids"](pool), replay["select_ids"](pool))
        self.assertEqual(dev["policies"]["baseline"], test["policies"]["init"])
        self.assertFalse(dev["policies"]["candidate"]["generation"]["do_sample"])

    def test_final_uses_team_200_even_if_dev_selected_init(self):
        repo = LAB.parents[2]
        sets = repo / "configs/evaluation/v1/sets"
        pool = json.loads((sets / "test.json").read_bytes())
        expected = json.loads((sets / "test-200.json").read_bytes())
        notebook = json.loads(self.test_notebook.read_bytes())
        source = next(
            "".join(c["source"])
            for c in notebook["cells"]
            if c["id"] == "preparation-source"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            init = stage(self.test_notebook, root)
            self.assertEqual(init["select_ids"](pool), pool)
            script = init["TOOLS_ROOT"] / "scripts/prepare_findart.py"
            script.write_text(source.split("\n", 1)[1], encoding="utf-8")
            for prompt in (init["INIT"]["system_prompt"], "다른 Dev 프롬프트"):
                with self.subTest(prompt=prompt):
                    record = dict(
                        init["INIT"],
                        system_prompt=prompt,
                        split="dev",
                        mode="oracle",
                        model=init["MODEL_ID"],
                        revision=init["MODEL_REVISION"],
                    )
                    record["run"] = (
                        "dev_" + init["sha_text"](init["canonical"](record))[:16]
                    )
                    winner = root / "winner.json"
                    winner.write_text(json.dumps(record), encoding="utf-8")
                    final = stage(
                        self.test_notebook, root, {"FINAL_BASELINE_FILE": winner}
                    )
                    self.assertEqual(list(final["policies"]), ["final"])
                    self.assertEqual(final["select_ids"](pool), expected)

    def test_accepted_dev_config_becomes_next_baseline_and_only_final_test_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dev = stage(self.dev_notebook, root)
            winner = dev["policies"]["candidate"]
            record = dict(
                winner,
                split="dev",
                mode="oracle",
                model=dev["MODEL_ID"],
                revision=dev["MODEL_REVISION"],
            )
            record["run"] = "dev_" + dev["sha_text"](dev["canonical"](record))[:16]
            path = root / "current_baseline.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            next_round = stage(
                self.dev_notebook,
                root,
                {
                    "CURRENT_BASELINE_FILE": path,
                    "CANDIDATE_PROMPT": "다음 후보",
                    "CANDIDATE_GENERATION": {},
                },
            )
            final = stage(self.test_notebook, root, {"FINAL_BASELINE_FILE": path})
            self.assertEqual(next_round["policies"]["baseline"], winner)
            self.assertEqual(
                next_round["policies"]["candidate"]["generation"], winner["generation"]
            )
            self.assertEqual(final["policies"], {"final": winner})
            self.assertEqual(final["selected_dev_run"], record)
            record["system_prompt"] = "선택 후 변경"
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                stage(self.test_notebook, root, {"FINAL_BASELINE_FILE": path})


if __name__ == "__main__":
    unittest.main()
