"""Hard Filter 변경 11건 예측 병합 및 Claude Code 채점 입력 생성 스크립트."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    """11건 신규 예측 + 109건 기존 wide_top3 예측을 병합하고 11건 채점 샤드를 만든다."""
    old_pred_path = ROOT / "data/experiments/chanyeongg3-design/rag_v14/predictions_wide_top3/predictions_v14_m1_wide_top3_b512g.jsonl"
    new_11_path = Path(r"C:\Users\chany\Downloads\predictions_v14_hardfilter_11_b512g.jsonl")
    out_dir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/predictions_wide_top3_hf"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_pred_path = out_dir / "predictions_v14_m1_wide_top3_hardfilter_b512g.jsonl"

    old_rows = [json.loads(l) for l in old_pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_11 = {int(r["question_id"]): r for r in map(json.loads, new_11_path.read_text(encoding="utf-8").splitlines()) if r}

    merged = [new_11[int(r["question_id"])] if int(r["question_id"]) in new_11 else r for r in old_rows]
    merged_pred_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")
    print(f"Merged {len(merged)} predictions -> {merged_pred_path}")

    pack_path = out_dir / "packet_v14_m1_wide_top3_hardfilter.json"
    if not pack_path.exists():
        return

    jdir = ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_wide_top3_hf"
    for sub in ("inputs", "results", "specs"):
        (jdir / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "data/experiments/chanyeongg3-design/rag_v14/judge_clean/system_prompt.md", jdir / "system_prompt.md")

    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    target_ids = set(new_11.keys())
    sub = [c for c in pack["cases"] if int(c["question_id"]) in target_ids]
    in_p = jdir / "inputs/hf_11.jsonl"
    out_p = jdir / "results/hf_11.jsonl"
    spec_p = jdir / "specs/spec_hf_11.md"
    in_p.write_text(
        "\n".join(
            json.dumps({"question_id": c["question_id"], "request_id": c["request_id"], "payload": c["task"]}, ensure_ascii=False)
            for c in sub
        ) + "\n",
        encoding="utf-8",
    )
    py_exe = r"C:\Users\chany\.venvs\findart-rag\Scripts\python.exe"
    val_cmd = (
        f'& "{py_exe}" -c "import json, sys; sys.path.insert(0, r\'{ROOT}\'); '
        f"from src import evaluation as ev; "
        f"pack=json.loads(open(r'{pack_path}', encoding='utf-8').read()); "
        f"cases={{int(c['question_id']):c for c in pack['cases']}}; "
        f"rows=[json.loads(l) for l in open(r'{out_p}', encoding='utf-8') if l.strip()]; "
        f"assert len(rows)=={len(sub)}; "
        f"[ev.grade_pure_llm(cases[r['question_id']], r['result']) for r in rows]; "
        f'print(\'VALIDATED\', len(rows))"'
    )
    spec_p.write_text(
        "You are a strict FinDart QA Judge (`pure_llm` 6-anchor).\n"
        f"Read `{jdir / 'system_prompt.md'}` carefully and follow every rule, JSON schema, and anchor example in it.\n\n"
        "Task:\n"
        f"1. Read all {len(sub)} items from `{in_p}` (each line has `question_id`, `request_id`, `payload`).\n"
        f"2. For EVERY item, evaluate `payload` and write one JSON line to `{out_p}` with exact keys:\n"
        '   `{"question_id": <int>, "request_id": "<str>", "result": <judge_result_dict>}`\n'
        '   - CRITICAL: Every `answer_quote` MUST be an exact substring of `payload["answer"]` (or `""` if not stated).\n'
        '   - CRITICAL: Every non-null `evidence` MUST match an exact substring/line in `payload["contexts"]`.\n'
        f"3. Validate `{out_p}` in PowerShell:\n   `{val_cmd}`\n"
        "4. Finish with a concise Korean summary and call `worker_done`.\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(sub)}-item judge spec: {spec_p}")


if __name__ == "__main__":
    main()
