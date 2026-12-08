"""두 조건 패킷 → 블라인드 짝 채점 묶음 생성 (같은 문항의 두 답을 같은 묶음에 익명·무작위 순서로)."""
import os
from pathlib import Path
# 작업 폴더(kant_project_4) 루트: KANT_WS 환경 변수가 없으면 이 파일 위치에서 계산한다.
WS = Path(os.environ.get("KANT_WS") or Path(__file__).resolve().parents[5])
import json, random, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(WS / "findart-qa"))
from src.evaluation.calibration import render_calibrated_prompt
from src.evaluation.constants import load_policy

out = Path(sys.argv[1]); arms = {"b3400": sys.argv[2], "b6000": sys.argv[3]}
out.mkdir(parents=True, exist_ok=True)
anchors = json.load(open(str(WS / "findart-qa/configs/evaluation/v1/calibration-anchors.json"), encoding="utf-8"))
(out / "judge_prompt.md").write_text(render_calibrated_prompt(anchors=anchors), encoding="utf-8")
errors = load_policy()["errors"]
cases = {a: {c["question_id"]: c for c in json.load(open(p, encoding="utf-8"))["cases"]} for a, p in arms.items()}
qids = sorted(cases["b3400"]); assert qids == sorted(cases["b6000"]) and len(qids) == 100
rng = random.Random(2026)
judge_key = lambda t: hashlib.sha256(json.dumps([t["contexts"], t["answer"]], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
items, mapping = {}, {}
for q in qids:
    for a in ("b3400", "b6000"):
        c = cases[a][q]; k = judge_key(c["task"])
        if k not in items:
            t = c["task"]
            items[k] = {"question_id_hidden": q, "payload": {
                "question": t["question"], "key": t["key"], "contexts": t["contexts"],
                "gold_evidence": t["gold_evidence"], "answer": t["answer"], "allowed_errors": errors}}
        mapping.setdefault(k, []).append({"arm": a, "question_id": q, "request_id": c["request_id"]})
keys = list(items); rng.shuffle(keys)
ids = {k: f"J{n:03d}" for n, k in enumerate(keys, 1)}
shuffled_q = qids[:]; rng.shuffle(shuffled_q)
batch_of_q = {q: i // 10 for i, q in enumerate(shuffled_q)}
batches = [[] for _ in range(10)]
for k in keys:
    batches[batch_of_q[items[k]["question_id_hidden"]]].append({"item_id": ids[k], **items[k]["payload"]})
for i, b in enumerate(batches):
    rng.shuffle(b)
    (out / f"blind_batch_{i}.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
json.dump({ids[k]: v for k, v in mapping.items()}, open(out / "blind_map.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
same = sum(1 for v in mapping.values() if len(v) == 2)
print("unique items", len(items), "| shared(identical) pairs", same, "| batch sizes", [len(b) for b in batches])
