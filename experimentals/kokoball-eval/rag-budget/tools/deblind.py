"""블라인드 판정 → 조건별 pure_llm reviews 파일 (evaluate.py score 입력)."""
import os
from pathlib import Path
# 작업 폴더(kant_project_4) 루트: KANT_WS 환경 변수가 없으면 이 파일 위치에서 계산한다.
WS = Path(os.environ.get("KANT_WS") or Path(__file__).resolve().parents[5])
import json, sys
from pathlib import Path
# 사용: deblind.py <블라인드 폴더> <조건A>=<packet.json> <조건B>=<packet.json> [Judge 표기]
d = Path(sys.argv[1]); packets = dict(a.split("=", 1) for a in sys.argv[2:4])
judge_model = sys.argv[4] if len(sys.argv) > 4 else "claude-opus-5-5-self-judge"
GR = {"완전 충족", "부분 충족", "미흡", None}
COV = {"sufficient", "partial", "absent", "review"}; GND = {"grounded", "unsupported_minor", "unsupported_core", "review"}
FV = {"pass", "missing", "wrong", "unit_missing", "review"}
policy = json.load(open(str(WS / "findart-qa/configs/evaluation/v1/policy.json"), encoding="utf-8"))["errors"]
mp = json.load(open(d / "blind_map.json", encoding="utf-8"))
batch_items = {}
for b in sorted(d.glob("blind_batch_*.json")):
    for it in json.load(open(b, encoding="utf-8")):
        batch_items[it["item_id"]] = it
res = {}
for f in sorted(d.glob("blind_reviews_*.json")):
    for r in json.load(open(f, encoding="utf-8")):
        iid, out = r["item_id"], r["result"]
        it = batch_items[iid]
        assert out["grade"] in GR and out["coverage"] in COV and out["grounding"] in GND, (iid, out)
        assert set(out["fact_verdicts"]) == {x["id"] for x in it["key"]["facts"]}, (iid, "fact ids")
        assert all(v in FV for v in out["fact_verdicts"].values()), iid
        assert all(e in policy for e in out["errors"]), (iid, out["errors"])
        assert iid not in res, ("중복 판정", iid)
        res[iid] = {k: out[k] for k in ("grade", "fact_verdicts", "coverage", "grounding", "errors", "reason")}
missing = set(mp) - set(res); assert not missing, ("판정 누락", sorted(missing))
for arm, pk in packets.items():
    p = json.load(open(pk, encoding="utf-8"))
    rows = [{"question_id": e["question_id"], "request_id": e["request_id"], "result": res[iid]}
            for iid, ents in mp.items() for e in ents if e["arm"] == arm]
    assert len(rows) == len(p["cases"]), (arm, "문항 수 불일치")
    rev = {"protocol": p["protocol"], "judge": {"model": judge_model, "revision": "v1", "temperature": 0, "judge_mode": "pure_llm"},
           "rows": sorted(rows, key=lambda r: r["question_id"])}
    json.dump(rev, open(d / f"{arm}_pure_reviews.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("reviews ok:", len(res), "items")
