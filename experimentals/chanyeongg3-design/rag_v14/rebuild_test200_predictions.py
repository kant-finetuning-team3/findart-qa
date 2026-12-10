"""Colab 출력(base64+gzip)으로 옮긴 test-200 답변을 입력 파일의 지문과 합쳐 공식 predictions.jsonl로 복원한다."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data/experiments/chanyeongg3-design/rag_v14"
INPUTS = DATA_DIR / "inputs_test200/test200.m1_hybrid_wide_top3.inputs.jsonl"
OUT_DIR = DATA_DIR / "predictions_test200"
EXPECTED_ARMS = (
    "base_test200_wide_top3_p0lock",
    "v14_test200_wide_top3_p0lock",
    "v14_test200_wide_top3_b512g",
)
_BLOCK_RE = re.compile(
    r"@@BEGIN arm=(?P<arm>\S+) rows=(?P<rows>\d+) sha256=(?P<sha>[0-9a-f]{64})\s*(?P<body>.*?)@@END arm=(?P=arm)",
    re.S,
)


def parse_page_text(text: str) -> dict[str, list[dict]]:
    """Colab 페이지 텍스트에서 팔(arm)별 슬림 답변 행을 복호화하고 SHA-256·행 수를 검증한다."""
    out: dict[str, list[dict]] = {}
    for m in _BLOCK_RE.finditer(text):
        raw = gzip.decompress(base64.b64decode("".join(m["body"].split())))
        if hashlib.sha256(raw).hexdigest() != m["sha"]:
            raise SystemExit(f"{m['arm']}: SHA-256 불일치(전송 손상)")
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        if len(rows) != int(m["rows"]):
            raise SystemExit(f"{m['arm']}: 행 수 불일치 {len(rows)} != {m['rows']}")
        out[m["arm"]] = rows
    return out


def rebuild(arm: str, slim_rows: list[dict], inputs: dict[int, dict]) -> list[dict]:
    """슬림 답변에 입력의 지문을 붙여 공식 RAG predictions 행으로 만들고 context_sha256을 대조한다."""
    full: list[dict] = []
    for s in sorted(slim_rows, key=lambda r: int(r["question_id"])):
        qid = int(s["question_id"])
        src = inputs[qid]
        ctx_sha = hashlib.sha256("\n\n".join(str(c["text"]) for c in src["contexts"]).encode("utf-8")).hexdigest()
        if ctx_sha != src["context_sha256"]:
            raise SystemExit(f"{arm} {qid}: 입력 지문 해시 불일치")
        row = dict(s)
        row.update(
            {
                "question": src["question"],
                "contexts": src["contexts"],
                "context_sha256": ctx_sha,
                "retrieved_document_ids": src.get("retrieved_document_ids", []),
            }
        )
        full.append(row)
    return full


def main() -> None:
    """페이지 텍스트 파일을 읽어 3개 조합의 predictions를 저장한다. 200건 미만이면 중단한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--page-text", type=Path, required=True)
    args = ap.parse_args()
    text = args.page_text.read_text(encoding="utf-8", errors="replace")
    parsed = parse_page_text(text)
    missing = [a for a in EXPECTED_ARMS if a not in parsed]
    if missing:
        raise SystemExit(f"전송 블록 누락: {missing}")
    inputs = {int(json.loads(l)["question_id"]): json.loads(l) for l in INPUTS.read_text(encoding="utf-8").splitlines() if l.strip()}
    if len(inputs) != 200:
        raise SystemExit(f"입력 문항 수 이상: {len(inputs)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for arm in EXPECTED_ARMS:
        rows = rebuild(arm, parsed[arm], inputs)
        if {int(r["question_id"]) for r in rows} != set(inputs):
            raise SystemExit(f"{arm}: 200문항 전체가 아닙니다 ({len(rows)}행)")
        path = OUT_DIR / f"predictions_{arm}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        trunc = sum(1 for r in rows if r.get("finish_reason") == "length")
        print(f"{arm}: {len(rows)}행 저장 (답변 잘림 {trunc}건) -> {path.name}")


if __name__ == "__main__":
    sys.exit(main())
