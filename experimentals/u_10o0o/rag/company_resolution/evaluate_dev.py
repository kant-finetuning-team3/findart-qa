"""Blind local Judge adapter for the repository's unmodified Dev evaluation protocol."""

import argparse
import json
import sys
from pathlib import Path

from models import Models, OLLAMA
from run import DEFAULT_OUT, FIXTURES, HERE, ROOT, read

sys.path.insert(0, str(ROOT))
from src.evaluation import (
    CATALOG,
    POLICY,
    PROMPT,
    grade,
    packet,
    save_new,
    select_key,
    verify_packet,
)
from src.evaluation_reports import compare, score


def save(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(
                f"Different evaluation already exists in {path}. Use a fresh --out."
            )
    else:
        save_new(path, value)


def judge(pack, models):
    verify_packet(pack)
    model = models.config["answer"]["model"]
    opts = {"temperature": 0, "seed": 17, "num_ctx": 8192, "num_predict": 1600}
    rows = []
    for case in pack["cases"]:
        if case["status"] != "ok":
            continue
        messages = [
            {"role": "system", "content": PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {"allowed_errors": POLICY["errors"], **case["task"]},
                    ensure_ascii=False,
                ),
            },
        ]
        row = {"question_id": case["question_id"], "request_id": case["request_id"]}
        for attempt in range(2):
            body = {
                "model": model,
                "messages": messages,
                "options": opts,
                "stream": False,
                "think": False,
                "format": "json",
                "keep_alive": "30m",
            }
            try:
                result, _ = models.call("local", OLLAMA + "/api/chat", body)
            except (OSError, RuntimeError) as error:
                row["error"] = type(error).__name__
                break
            raw = result["message"]["content"]
            try:
                decision = json.loads(raw)
                grade(case, decision)
                row["result"] = decision
                break
            except (
                KeyError,
                ValueError,
                TypeError,
                AttributeError,
                IndexError,
            ) as error:
                if attempt == 1:
                    row["error"] = str(error)
                else:
                    messages.extend(
                        [
                            {"role": "assistant", "content": raw},
                            {
                                "role": "user",
                                "content": f"공통 채점기 형식 검사 오류 ({error}). 원문을 대조해 JSON을 다시 작성하세요.",
                            },
                        ]
                    )
        rows.append(row)
        print(
            f"Judge {row['question_id']} {'validated' if 'result' in row else 'pending'}",
            flush=True,
        )
    return {
        "protocol": pack["protocol"],
        "rows": rows,
        "judge": {
            "model": model,
            "revision": models.revision,
            "endpoint": OLLAMA + "/api/chat",
            "options": opts,
            "think": False,
            "format": "json",
            "validation_retries": 1,
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = cli.parse_args()
    cfg = read(HERE / "config.yaml")
    models = Models(cfg, args.out / "model-cache")
    prepared = ROOT / "data/prepared"
    key = select_key(read(CATALOG), prepared, "dev", read(FIXTURES / "dev-ids.json"))
    save(args.out / "dev-key.json", key)
    scores = []
    for arm in cfg["arms"]:
        pack = packet(key, prepared, args.out / f"{arm}-dev.jsonl", "rag")
        save(args.out / f"{arm}-packet.json", pack)
        reviews = judge(pack, models)
        save(args.out / f"{arm}-reviews.json", reviews)
        result = score(pack, reviews)
        save(args.out / f"{arm}-score.json", result)
        scores.append(result)
    report = compare(*scores, scope="pipeline")
    save(args.out / "dev-comparison.json", report)
    print(report["candidate"]["adjudicated"])


if __name__ == "__main__":
    main()
