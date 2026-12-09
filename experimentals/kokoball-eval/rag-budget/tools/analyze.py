"""score.json 두 개 → 사전 기준 판정·전이·오류 태그·Judge 일치·대조군 집계 (읽기 전용 분석)."""
import os
from pathlib import Path
# 작업 폴더(kant_project_4) 루트: KANT_WS 환경 변수가 없으면 이 파일 위치에서 계산한다.
WS = Path(os.environ.get("KANT_WS") or Path(__file__).resolve().parents[5])
import json, collections
from pathlib import Path
E = Path(str(WS / "student-fastapi/step5_eval")); D = E / "dev100_budget_scoring"
grade = lambda s: {x["question_id"]: (x.get("grade") or (x.get("auto") or {}).get("grade")) for x in s["questions"]}
errs = lambda s: {x["question_id"]: (x.get("auto") or {}).get("errors", []) for x in s["questions"]}
sa, sb = (json.load(open(D / f"{a}_score.json", encoding="utf-8")) for a in ("b3400", "b6000"))
ga, gb = grade(sa), grade(sb); ok = lambda g: g == "완전 충족"
cnt = lambda g: collections.Counter(g.values())
print("b3400", dict(cnt(ga)), "| b6000", dict(cnt(gb)))
imp = sorted(q for q in ga if not ok(ga[q]) and ok(gb[q])); reg = sorted(q for q in ga if ok(ga[q]) and not ok(gb[q]))
print("완전 충족", sum(map(ok, ga.values())), "->", sum(map(ok, gb.values())), "| 개선", len(imp), imp, "| 회귀", len(reg), reg)
fo = {r["question_id"]: r for r in map(json.loads, open(E / "dev_fw_top2_off_frozen.jsonl", encoding="utf-8"))}
fn = {r["question_id"]: r for r in map(json.loads, open(E / "dev_fw_top2_off_b6000_frozen.jsonl", encoding="utf-8"))}
hit = [q for q in ga if fo[q]["gold_hit"]]
print("gold_hit 70 중 완전:", sum(ok(ga[q]) for q in hit), "->", sum(ok(gb[q]) for q in hit), "| miss 30 중:", sum(ok(ga[q]) for q in ga if q not in hit), "->", sum(ok(gb[q]) for q in ga if q not in hit))
tgt = [411, 984, 1684, 2440, 5623, 7814, 11875, 12228, 14362]; dis = [5038, 5683, 8798]
print("목표 9건:", [(q, ga[q], gb[q]) for q in tgt]); print("방해문서 3건:", [(q, ga[q], gb[q]) for q in dis])
ea, eb = collections.Counter(t for v in errs(sa).values() for t in v), collections.Counter(t for v in errs(sb).values() for t in v)
print("오류 태그:", {t: (ea[t], eb[t]) for t in sorted(set(ea) | set(eb))})
old = json.load(open(E / "dev100_scoring/dev100_top2_score.json", encoding="utf-8")); go = grade(old)
agree = sum(go[q] == ga[q] for q in ga); agree_full = sum(ok(go[q]) == ok(ga[q]) for q in ga)
print("Judge 일치(antigravity vs 이번, b3400 동일 답): 3등급", agree, "/100 · 완전여부", agree_full, "/100 · antigravity 완전", sum(map(ok, go.values())))
po = {r["question_id"]: r for r in map(json.loads, open(E / "dev100_top2_off_exp2.jsonl", encoding="utf-8"))}
pn = {r["question_id"]: r for r in map(json.loads, open(E / "dev100_top2_off_b6000_exp2.jsonl", encoding="utf-8"))}
ctrl = [q for q in fo if fo[q]["context_sha256"] == fn[q]["context_sha256"]]
print("대조군 13:", [(q, po[q]["answer"] == pn[q]["answer"], ga[q], gb[q]) for q in ctrl])
lat = sorted(r["latency_ms"] for r in pn.values()); lat_nc = sorted(r["latency_ms"] for q, r in pn.items() if q != 380)
print("P95 전체 %.1fs · 콜드스타트(380) 제외 %.1fs" % (lat[int(len(lat) * .95)] / 1000, lat_nc[int(len(lat_nc) * .95)] / 1000))
