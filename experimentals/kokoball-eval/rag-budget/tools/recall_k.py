import os
from pathlib import Path
# 작업 폴더(kant_project_4) 루트: KANT_WS 환경 변수가 없으면 이 파일 위치에서 계산한다.
WS = Path(os.environ.get("KANT_WS") or Path(__file__).resolve().parents[5])
# Dev 100 기준 BM25 recall@k, 회사명 유무별 적중, top1/top2 정답 전이·적응형 k 오프라인 시뮬레이션 (읽기 전용 분석)
import json, sys
from pathlib import Path
ROOT = Path(str(WS / "student-fastapi"))
sys.path.insert(0, str(ROOT))
import rag_pipeline as rp
docs = [json.loads(l) for l in rp.DEFAULT_DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
idx = rp.BM25Index(docs)
cat = rp.Catalog(docs)
E = ROOT / "step5_eval"
fr = {r["question_id"]: r for r in map(json.loads, open(E/"dev_fw_top1_off_frozen.jsonl", encoding="utf-8"))}
def ranks(r):
    plan = rp.routing.route(r["question"], {}, cat, rp.RESOLUTION_CFG, "catalog-first-turn")
    comp = plan.get("company") if plan["action"] == "search" else None
    elig = {i for i,d in enumerate(docs) if not comp or any(x["company"]==comp for x in d["source_references"])}
    ranked, mg = idx.score(r["question"], elig)
    ids = [docs[i]["document_id"] for i,_ in ranked]
    gold = set(r["expected_document_ids"])
    pos = next((k+1 for k,d in enumerate(ids) if d in gold), None)
    return pos, comp, mg
res = {q: ranks(r) for q, r in fr.items()}
n = len(res)
for k in (1,2,3,4,5,10):
    print(f"recall@{k}: {sum(1 for p,_,_ in res.values() if p and p<=k)}/{n}")
wc = [v for v in res.values() if v[1]]; nc = [v for v in res.values() if not v[1]]
print("company resolved:", len(wc), "hit@1", sum(1 for p,_,_ in wc if p==1), "| unresolved:", len(nc), "hit@1", sum(1 for p,_,_ in nc if p==1), "hit@2", sum(1 for p,_,_ in nc if p and p<=2))
def grades(fn):
    s = json.load(open(E/"dev100_scoring"/fn, encoding="utf-8"))
    return {x["question_id"]: (x.get("final") or x.get("auto") or {}).get("grade") for x in s["questions"]}
g1, g2 = grades("dev100_top1_score.json"), grades("dev100_top2_score.json")
ok = lambda g: g == "완전 충족"
print("top1", sum(map(ok, g1.values())), "top2", sum(map(ok, g2.values())), "oracle-max", sum(1 for q in g1 if ok(g1[q]) or ok(g2[q])))
for t in (0.02, 0.05, 0.1, 0.2, 0.3):
    sc = sum(ok(g1[q]) if res[q][2] >= t else ok(g2[q]) for q in g1)
    print(f"adaptive k (margin>={t}->top1 else top2): {sc}")

# Oracle(정답 지문 전체) Exp 2 대비: gold_hit 문항에서 RAG가 잃는 몫 분해
K = Path(str(WS / "findart-qa/experimentals/kokoball-eval"))
so = json.load(open(K/"sft-exp2/exp2_dev100_pure_score.json", encoding="utf-8"))
go = {x["question_id"]: (x.get("final") or x.get("auto") or {}).get("grade") for x in so["questions"]}
assert set(go) == set(g1), "Dev 100 문항 집합 불일치"
fr2 = {r["question_id"]: r for r in map(json.loads, open(E/"dev_fw_top2_off_frozen.jsonl", encoding="utf-8"))}
print("oracle exp2:", sum(map(ok, go.values())))
for name, fz, gg in (("top1", fr, g1), ("top2", fr2, g2)):
    hit = [q for q in gg if fz[q]["gold_hit"]]
    miss = [q for q in gg if not fz[q]["gold_hit"]]
    print(name, "hit", len(hit), "oracle pass", sum(ok(go[q]) for q in hit), "rag pass", sum(ok(gg[q]) for q in hit),
          "| oracle-pass->rag-fail", sum(ok(go[q]) and not ok(gg[q]) for q in hit), "rag-pass/oracle-fail", sum(ok(gg[q]) and not ok(go[q]) for q in hit),
          "| miss", len(miss), "oracle pass in miss", sum(ok(go[q]) for q in miss))
# 긴 문서(정답 문서가 FW로 잘린 경우) 손실
pred = {json.loads(l)["question_id"]: json.loads(l) for l in open(K/"sft-exp2/exp2_dev100_predictions.jsonl", encoding="utf-8")}
k0 = next(iter(pred.values())); print("pred keys", sorted(k for k in k0 if k not in ("answer","context"))[:20])
print("--- oracle-pass -> rag(top2)-fail 상세 ---")
for q in sorted(g2):
    if fr2[q]["gold_hit"] and ok(go[q]) and not ok(g2[q]):
        src = [s.get("document_id") for s in fr2[q]["sources"]]
        gold = fr2[q]["expected_document_ids"]
        pos = [i+1 for i,d in enumerate(src) if d in gold]
        print(q, "oracle_in_tok", pred[q]["input_tokens"], "rag_in_tok", fr2[q]["input_tokens"], "gold@S", pos, "top1 pass", ok(g1[q]), "grade", g2[q])
lens = lambda qs: (sum(1 for q in qs if pred[q]["input_tokens"]>2300), len(qs))
print("gold doc >2.3k tok among top2-hit:", lens([q for q in g2 if fr2[q]["gold_hit"]]))
