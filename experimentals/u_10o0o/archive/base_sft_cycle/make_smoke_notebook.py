"""Build an offline-portable VS Code/Colab smoke notebook from this checkout."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def cell(kind, source, cell_id):
    item = dict(
        cell_type=kind,
        id=cell_id,
        metadata={},
        source=source.strip().splitlines(keepends=True),
    )
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def make_notebook(destination, expected_gpu="L4"):
    baseline = HERE.parent / "base_model_call"
    files = {
        "findart_stage1/base_cycle.py": HERE / "base_cycle.py",
        "findart_stage1/rubric_v1.json": HERE / "rubric_v1.json",
        "findart_baseline/prompt_sweep.py": baseline / "prompt_sweep.py",
        "findart_baseline/config.yaml": baseline / "config.yaml",
        "scripts/prepare_findart.py": ROOT / "scripts" / "prepare_findart.py",
    }
    stage = [
        "import base64, hashlib, json, zlib",
        "from pathlib import Path",
        "",
        "def stage(relative, checksum, compressed):",
        "    raw = zlib.decompress(base64.b64decode(compressed))",
        "    assert hashlib.sha256(raw).hexdigest() == checksum, relative",
        "    path = Path('/content') / relative",
        "    path.parent.mkdir(parents=True, exist_ok=True)",
        "    path.write_bytes(raw)",
    ]
    for name, path in files.items():
        raw = path.read_bytes()
        data = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
        stage.extend(["", f"stage({name!r}, {hashlib.sha256(raw).hexdigest()!r}, ("])
        stage.extend("    " + repr(line) for line in textwrap.wrap(data, 100))
        stage.append("))")
    cells = [
        cell(
            "markdown",
            f"# FinDart Base 실행기 검증\n{expected_gpu}에서 6개 문항을 처리한다. 2건 완료 시 중단 → 4건 재개 → 완료된 6건 재호출 검사. 체크포인트 출력이 포함된 노트북을 저장하면 로컬에서 복원할 수 있다.",
            "intro",
        ),
        cell(
            "code",
            f"""
import subprocess

EXPECTED_GPU = {expected_gpu!r}
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip()
print("실제 GPU", gpu, "요청 GPU", EXPECTED_GPU, flush=True)
if EXPECTED_GPU not in gpu:
    raise RuntimeError("GPU가 요청과 다릅니다. 모델을 로드하기 전에 Colab 런타임을 확인하세요.")
""",
            "device",
        ),
        cell(
            "code",
            """
import importlib.metadata
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("unsloth") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "unsloth==2026.11.13"])
print("Unsloth", importlib.metadata.version("unsloth"), flush=True)
""",
            "install",
        ),
        cell("code", "\n".join(stage), "stage-code"),
        cell(
            "code",
            """
import sys, runpy
sys.path.insert(0, "/content/findart_stage1")
import base_cycle as cycle

prepared = Path("/content/data/prepared")
if not all((prepared / f).is_file() for f in ("rag_documents.jsonl", "qa_train_dev_candidates.jsonl")):
    runpy.run_path("/content/scripts/prepare_findart.py", run_name="__main__")
pool = cycle.load_pool(prepared)
assert pool.inputs["questions"] == 12_016
assert pool.inputs["qa_sha256"] == "bdbeaf08729a806354c0e1b22d258bbb36c6a70f7243462de59dfa4769560a00"
print("POOL_READY", pool.inputs, flush=True)
""",
            "inputs",
        ),
        cell(
            "code",
            """
from unsloth import FastLanguageModel
import torch
import yaml

cfg = yaml.safe_load(Path("/content/findart_baseline/config.yaml").read_text())
print("GPU", torch.cuda.get_device_name(), flush=True)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=cfg["model"], revision=cfg["revision"], max_seq_length=cfg["settings"]["sequence_budget"],
    load_in_4bit=True, dtype=torch.bfloat16,
)
FastLanguageModel.for_inference(model)
backend, generate = cycle.colab_backend(model, tokenizer, "/content/findart_baseline")
print("MODEL_READY", backend["revision"], backend["gpu"], backend["versions"], flush=True)
""",
            "model",
        ),
        cell(
            "code",
            """
import sqlite3
out = Path("/content/findart_runs/base_cycle_smoke_v1")
ids = [38, 247, 414, 535, 566, 1240]

def predictions():
    cycle.export_run(out)
    return {r["question_id"]: r for r in map(json.loads, (out / "predictions.jsonl").read_text().splitlines())}

def snapshot(label):
    # Database connections are closed by the runner and the exporter.
    raw = (out / "cycle.sqlite3").read_bytes()
    print("CYCLE_SNAPSHOT", label, hashlib.sha256(raw).hexdigest(),
          base64.b64encode(zlib.compress(raw, 9)).decode("ascii"), flush=True)

def interrupt_before_third(qid, question, context):
    if qid == ids[2]:
        raise KeyboardInterrupt("controlled interruption after two completed questions")
    return generate(qid, question, context)

before = predictions() if (out / "cycle.sqlite3").is_file() else {}
if len(before) < 2:
    try:
        cycle.run_batch(out, pool, backend, interrupt_before_third, question_ids=ids)
    except KeyboardInterrupt:
        if set(predictions()) != set(ids[:2]):
            raise
    before = predictions()
assert set(ids[:2]).issubset(before)
if len(before) == 2:
    print("PARTIAL_VERIFIED", sorted(before), flush=True)
    snapshot("partial")
""",
            "partial",
        ),
        cell(
            "code",
            """
resumed = cycle.run_batch(out, pool, backend, generate, question_ids=ids)
after = predictions()
assert resumed["generated"] == len(ids) - len(before)
assert len(after) == len(ids) and all(before[q] == after[q] for q in before)
print("RESUMED", resumed, flush=True)
finished = cycle.run_batch(out, pool, backend, generate, question_ids=ids)
assert finished["generated"] == 0 and finished["skipped"] == len(ids) and after == predictions()
print("NOOP_VERIFIED", finished, flush=True)
snapshot("final")
""",
            "resume",
        ),
    ]
    notebook = dict(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        nbformat=4,
        nbformat_minor=5,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=1)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination",
        type=Path,
        help="a new .ipynb file (existing files are preserved)",
    )
    parser.add_argument(
        "--expect-gpu",
        choices=["L4", "A100"],
        default="L4",
        help="check before installing or loading",
    )
    args = parser.parse_args()
    make_notebook(args.destination, args.expect_gpu)
