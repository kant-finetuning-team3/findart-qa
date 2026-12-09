"""test-200 3개 조합의 공식 채점 패킷을 만들고 Opus 채점용 샤드·지시서를 생성한다."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data/experiments/chanyeongg3-design/rag_v14"
PRED_DIR = DATA_DIR / "predictions_test200"
JUDGE_DIR = DATA_DIR / "judge_test200"
KEY_PATH = DATA_DIR / "test200_key.json"
ARMS = (
    "base_test200_wide_top3_p0lock",
    "v14_test200_wide_top3_p0lock",
    "v14_test200_wide_top3_b512g",
)
SHARD_SIZE = 50
PY = sys.executable


def _run(args: list[str]) -> None:
    """저장소 루트에서 공식 CLI를 실행하고 실패하면 중단한다."""
    subprocess.run([PY, *args], cwd=ROOT, check=True)


def main() -> None:
    """키 선택 → 패킷화 → 50건 단위 샤드와 지시서 생성."""
    if not KEY_PATH.exists():
        _run(["scripts/evaluate.py", "select-key", "--split", "test", "--out", str(KEY_PATH)])
    _run(["scripts/evaluate.py", "check-key", "--key", str(KEY_PATH)])

    for sub in ("inputs", "results", "specs"):
        (JUDGE_DIR / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(DATA_DIR / "judge_clean/system_prompt.md", JUDGE_DIR / "system_prompt.md")

    shard_names: list[str] = []
    for arm in ARMS:
        packet = PRED_DIR / f"packet_{arm}.json"
        _run(
            [
                "scripts/evaluate.py", "prepare", "--mode", "rag", "--key", str(KEY_PATH),
                "--predictions", str(PRED_DIR / f"predictions_{arm}.jsonl"), "--out", str(packet),
            ]
        )
        cases = json.loads(packet.read_text(encoding="utf-8"))["cases"]
        for part, start in enumerate(range(0, len(cases), SHARD_SIZE), start=1):
            chunk = cases[start : start + SHARD_SIZE]
            name = f"{arm}__p{part}"
            in_path = JUDGE_DIR / "inputs" / f"{name}.jsonl"
            out_path = JUDGE_DIR / "results" / f"{name}.jsonl"
            with in_path.open("w", encoding="utf-8") as fh:
                for c in chunk:
                    fh.write(
                        json.dumps(
                            {"question_id": c["question_id"], "request_id": c["request_id"], "payload": c["task"]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            val = (
                "import json, sys; sys.path.insert(0, r'%s'); from src import evaluation as ev; "
                "pack=json.loads(open(r'%s', encoding='utf-8').read()); "
                "cases={int(c['question_id']):c for c in pack['cases']}; "
                "rows=[json.loads(l) for l in open(r'%s', encoding='utf-8') if l.strip()]; "
                "assert len(rows)==%d, len(rows); "
                "[ev.grade_pure_llm(cases[r['question_id']], r['result']) for r in rows]; "
                "print('VALIDATED', len(rows))"
            ) % (ROOT, packet, out_path, len(chunk))
            spec = (
                "You are a strict FinDart QA Judge (`pure_llm` 6-anchor).\n"
                f"Read `{JUDGE_DIR / 'system_prompt.md'}` carefully and follow every rule, JSON schema, and anchor example in it.\n\n"
                "Task:\n"
                f"1. Read all {len(chunk)} items from `{in_path}` (each line has `question_id`, `request_id`, `payload`).\n"
                f"2. For EVERY item, evaluate the `payload` according to `system_prompt.md` and write one JSON line to `{out_path}` with exact keys:\n"
                '   `{"question_id": <int>, "request_id": "<str>", "result": <judge_result_dict>}`\n'
                '   - CRITICAL: Every `answer_quote` MUST be an exact substring of `payload["answer"]` (or `""` if not stated).\n'
                '   - CRITICAL: Every non-null `evidence` MUST match an exact substring/line in `payload["contexts"]`.\n'
                f"   - Write all {len(chunk)} lines in UTF-8 without skipping any item.\n"
                "3. Grade each item independently on its own merits. Do not look at any other file in this directory except the input file and system_prompt.md.\n"
                f"4. Validate with: `{PY} -c \"{val}\"` and fix errors until it prints `VALIDATED {len(chunk)}`.\n"
                "5. Finish with a concise Korean summary of the grade counts only.\n"
            )
            (JUDGE_DIR / "specs" / f"spec_{name}.md").write_text(spec, encoding="utf-8")
            shard_names.append(name)
    (JUDGE_DIR / "shards.json").write_text(json.dumps(shard_names, indent=2), encoding="utf-8")
    print(f"샤드 {len(shard_names)}개 생성 -> {JUDGE_DIR / 'specs'}")


if __name__ == "__main__":
    main()
