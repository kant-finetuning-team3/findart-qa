"""보정용 30문항 층화 ID, 공식 채점 키 및 P0 Oracle 프롬프트 입력을 생성한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

TRACK_DIR = Path(__file__).resolve().parent
ROOT = TRACK_DIR.parents[2]
for p in (str(ROOT), str(TRACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.evaluation import (  # noqa: E402
    CATALOG,
    corpus,
    default_ids,
    load,
    save_new,
    select_calibration_subset,
    select_key,
    text_hash,
)

DEFAULT_CONFIG_PATH = TRACK_DIR / "configs/calibration_v1.json"


def build_calibration_setup(
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    prepared: str | Path = ROOT / "data/prepared",
    out_dir: str | Path | None = None,
    size: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """층화된 cal-ids.json, 공식 cal-key.json 및 oracle-prompts.jsonl을 생성해 저장한다."""
    cfg = load(config_path)
    target_dir = Path(out_dir) if out_dir is not None else ROOT / cfg["output_dir"]
    sample_size = cfg["sample_size"] if size is None else size
    sample_seed = cfg["seed"] if seed is None else seed

    catalog = load(CATALOG)
    cal_ids = default_ids("calibration")
    selected_ids = select_calibration_subset(
        catalog, cal_ids, size=sample_size, seed=sample_seed
    )
    frozen_key = select_key(catalog, prepared, "calibration", selected_ids)

    target_dir.mkdir(parents=True, exist_ok=True)
    ids_path = target_dir / "cal-ids.json"
    key_path = target_dir / "cal-key.json"
    prompts_path = target_dir / "oracle-prompts.jsonl"

    for artifact in (ids_path, key_path):
        if artifact.exists():
            artifact.unlink()
    save_new(ids_path, selected_ids)
    save_new(key_path, frozen_key)

    qa, docs = corpus(prepared, "calibration")
    baseline_cfg = load_baseline()
    with prompts_path.open("w", encoding="utf-8") as stream:
        for qid in selected_ids:
            row = qa[qid]
            doc_ids = row["expected_document_ids"]
            ctx_text = "\n\n".join(docs[doc_id]["text"] for doc_id in doc_ids)
            record = {
                "question_id": qid,
                "question": row["question"],
                "document_ids": doc_ids,
                "context_sha256": text_hash(ctx_text),
                "messages": build_oracle_messages(row, docs, baseline_cfg),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "output_dir": str(target_dir),
        "count": len(selected_ids),
        "ids_path": str(ids_path),
        "key_path": str(key_path),
        "prompts_path": str(prompts_path),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--size", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    summary = build_calibration_setup(
        config_path=args.config,
        prepared=args.prepared,
        out_dir=args.out_dir,
        size=args.size,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
