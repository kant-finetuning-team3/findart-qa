"""동결 지문 + 추론 결과 → evaluate.py prepare 입력(eval_in.jsonl) 변환 (기존 dev100_*_eval_in.jsonl 형식 재현)."""
import json, sys
frozen_p, pred_p, run, out_p = sys.argv[1:5]
fr = {r["question_id"]: r for r in map(json.loads, open(frozen_p, encoding="utf-8"))}
rows = []
for p in map(json.loads, open(pred_p, encoding="utf-8")):
    f = fr[p["question_id"]]
    row = {
        "question_id": p["question_id"],
        "status": p["status"],
        "run": run,
        "answer": p["answer"],
        "contexts": [{"document_id": s["document_id"], "text": s["excerpt"]} for s in f["sources"]],
        "retrieved_document_ids": [s["document_id"] for s in f["sources"]],
    }
    for k in ("finish_reason", "generated_tokens", "max_new_tokens"):
        if p.get(k) is not None:
            row[k] = p[k]
    rows.append(row)
assert sorted(r["question_id"] for r in rows) == sorted(fr), "동결 파일과 추론 결과의 문항 불일치"
with open(out_p, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("eval_in", len(rows), "->", out_p)
