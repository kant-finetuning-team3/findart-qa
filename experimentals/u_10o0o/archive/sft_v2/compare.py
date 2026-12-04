"""Paired semantic scores, preserved correct answers and gold-target likelihood, with measured denominators."""
import json
import math
import zipfile
from collections import Counter
from statistics import mean
from prepare import OUT, read
from ratings import bank
from restore import atomic_json


def paired(base,candidate,ids,grades,view):
    pairs=[];held=[];missing=[]
    for q in ids:
        a=base.get(q);b=candidate.get(q)
        if a is None or b is None:
            missing.append(q);continue
        l=grades.get((q,a["answer_sha256"]));r=grades.get((q,b["answer_sha256"]))
        if l is None or r is None:
            missing.append(q);continue
        g,h=l[view],r[view]
        if "보류" in (g,h):
            held.append(q);continue
        pairs.append((q,g,h))
    full="완전 충족"
    gain=[q for q,g,h in pairs if g!=full and h==full]
    loss=[q for q,g,h in pairs if g==full and h!=full]
    n=len(gain)+len(loss)
    sign=min(1.0,2*sum(math.comb(n,k) for k in range(min(len(gain),len(loss))+1))/2**n) if n else None
    return dict(expected=len(ids),graded_pairs=len(pairs),ungraded=len(missing),held=held,
                baseline_full=sum(g==full for q,g,h in pairs),candidate_full=sum(h==full for q,g,h in pairs),
                retained=sum(g==h==full for q,g,h in pairs),newly_full=gain,lost_full=loss,
                candidate_poor=sum(h=="미흡" for q,g,h in pairs),two_sided_exact_mcnemar=sign,
                transitions=dict(Counter(g+" → "+h for q,g,h in pairs)))


def main():
    folder=OUT/"restored"
    if not (folder/"p0.predictions.json").is_file():return
    with zipfile.ZipFile(OUT/"inputs-v2.zip") as z:p=json.loads(z.read("pools.json"))
    panels=dict(original_train46=[q for q in p["clean47"] if q!=3117],diagnostic54=p["diagnostic31"]+p["probe_dev"],
                general66=p["general_dev"])
    grades=bank()
    obs=read(folder/"observations.json")
    stages={f.name.removesuffix(".predictions.json"):{r["question_id"]:r for r in read(f)} for f in folder.glob("*.predictions.json")}
    gold={r["question_id"]:r for r in obs["gold"] if r["stage"]=="p0"}
    results={}
    for stage,records in stages.items():
        vs=[r for r in obs["gold"] if r["stage"]==stage and r["question_id"] in gold]
        summary={}
        if vs:
            weights=sum(r["n_tokens"] for r in vs)
            assert all(r["teacher_sha256"]==gold[r["question_id"]]["teacher_sha256"] and r["n_tokens"]==gold[r["question_id"]]["n_tokens"] for r in vs)
            summary["gold"]=dict(paired=len(vs),tokens=weights,lower_nll=sum(r["mean_nll"]<gold[r["question_id"]]["mean_nll"] for r in vs),
                p0_nll=sum(gold[r["question_id"]]["mean_nll"]*r["n_tokens"] for r in vs)/weights,
                candidate_nll=sum(r["mean_nll"]*r["n_tokens"] for r in vs)/weights)
        summary["free_generation"]={n:{view:paired(stages["p0"],records,ids,grades,view) for view in ("key","scope")} for n,ids in panels.items()}
        results[stage]=summary
    atomic_json(folder/"paired-results.json",results)
    for s,v in results.items():
        print(s,v.get("gold"),{k:(l["key"]["candidate_full"],l["key"]["graded_pairs"]) for k,l in v["free_generation"].items()})


if __name__=="__main__":main()
