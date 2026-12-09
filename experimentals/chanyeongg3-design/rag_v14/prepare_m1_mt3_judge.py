"""M1_hybrid(120건) 및 MT3(75턴) 채점용 4분할 샤드·지시서 생성 스크립트."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    """packet_v14_m1_hybrid.json과 packet_v14_mt3.json을 4개 채점 샤드로 분할한다."""
    jdir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_m1_mt3"
    for sub in ("inputs", "results", "specs"):
        (jdir / sub).mkdir(parents=True, exist_ok=True)

    sys_prompt = ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_clean/system_prompt.md"
    shutil.copy2(sys_prompt, jdir / "system_prompt.md")

    pdir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3"
    shards = [
        ("m1_part1", pdir / "packet_v14_m1_hybrid.json", 0, 60),
        ("m1_part2", pdir / "packet_v14_m1_hybrid.json", 60, 120),
        ("mt3_part1", pdir / "packet_v14_mt3.json", 0, 38),
        ("mt3_part2", pdir / "packet_v14_mt3.json", 38, 75),
    ]
    py_exe = r"C:\Users\chany\.venvs\findart-rag\Scripts\python.exe"

    for name, pack_path, start, end in shards:
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        sub_cases = pack["cases"][start:end]
        in_path = jdir / "inputs" / f"{name}.jsonl"
        out_path = jdir / "results" / f"{name}.jsonl"
        spec_path = jdir / "specs" / f"spec_{name}.md"
        with in_path.open("w", encoding="utf-8") as f:
            for c in sub_cases:
                f.write(
                    json.dumps(
                        {
                            "question_id": c["question_id"],
                            "request_id": c["request_id"],
                            "payload": c["task"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        n = len(sub_cases)
        val_cmd = (
            f'& "{py_exe}" -c "import json, sys; sys.path.insert(0, r\'{ROOT}\'); '
            f"from src import evaluation as ev; "
            f"pack=json.loads(open(r'{pack_path}', encoding='utf-8').read()); "
            f"cases={{int(c['question_id']):c for c in pack['cases']}}; "
            f"rows=[json.loads(l) for l in open(r'{out_path}', encoding='utf-8') if l.strip()]; "
            f"assert len(rows)=={n}; "
            f"[ev.grade_pure_llm(cases[r['question_id']], r['result']) for r in rows]; "
            f'print(\'VALIDATED\', len(rows))"'
        )
        spec_text = (
            "You are a strict FinDart QA Judge (`pure_llm` 6-anchor).\n"
            f"Read `{jdir / 'system_prompt.md'}` carefully and follow every rule, JSON schema, and anchor example in it.\n\n"
            "Task:\n"
            f"1. Read all {n} items from `{in_path}` (each line has `question_id`, `request_id`, `payload`).\n"
            f"2. For EVERY item, evaluate the `payload` according to `system_prompt.md` and write one JSON line to `{out_path}` with exact keys:\n"
            '   `{"question_id": <int>, "request_id": "<str>", "result": <judge_result_dict>}`\n'
            '   - CRITICAL: Every `answer_quote` MUST be an exact substring of `payload["answer"]` (or `""` if not stated).\n'
            '   - CRITICAL: Every non-null `evidence` MUST match an exact substring/line in `payload["contexts"]`.\n'
            f"   - Write all {n} lines in UTF-8 without skipping any item.\n"
            f"3. Validate your output file `{out_path}` in PowerShell by running:\n"
            f"   `{val_cmd}`\n"
            f"   Fix any validation error until it prints `VALIDATED {n}`.\n"
            "4. Finish with a concise Korean summary and call `worker_done` (do not ask unnecessary questions).\n"
        )
        spec_path.write_text(spec_text, encoding="utf-8")
        print(f"{name}: {n} items -> {spec_path}")


if __name__ == "__main__":
    main()
