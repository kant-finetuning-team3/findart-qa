"""Build a blinded deduplicated worklist, keeping exact prior answer judgments and both rubric views."""
import argparse
import csv
import json
import re
from collections import Counter,defaultdict
from pathlib import Path
from prepare import BASE, EXP, HERE, OUT, read, rows, sha
from restore import atomic_json

LABELS=("미흡","부분 충족","완전 충족","보류")


def bank():
    grades={}
    for r in read(OUT/"probe-assessments.json"):
        grades[(r["question_id"],r["answer_sha256"])]=dict(key=r["rubric_grade"],scope=r["task_grade"],reason=r["rationale"],tags=r["errors"],source="원문 58 직접 판정")
    for r in read(OUT/"legacy-scope-comparison.json")["cases"]:
        for i,d in enumerate(r["response_sha256"]):
            grades[r["question_id"],d]=dict(key=r["shared_key"][i],scope=r["question_scope"][i],reason="기존 31개 원문 직접 비교 원장",tags=[],source="기존 Dev 직접 판정")
    file=HERE/"generated-reviews.tsv"
    if file.exists():
        with file.open() as f:
            for r in csv.DictReader(f,delimiter="\t"):
                k=int(r["question_id"]),r["answer_sha256"]
                assert len(k[1])==64 and r["key"] in LABELS and r["scope"] in LABELS and r["reason"]
                assert k not in grades or (grades[k]["key"],grades[k]["scope"])==(r["key"],r["scope"]),k
                grades[k]=dict(key=r["key"],scope=r["scope"],reason=r["reason"],tags=list(filter(None,r["tags"].split(","))),source="본 실험 직접 판정")
    return grades


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list",choices=["clean47","diagnostic31","probe_dev","general_dev","extra89","probe_train"])
    parser.add_argument("--stage")
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--limit",type=int,default=8)
    args=parser.parse_args()
    keys={r["question_id"]:r for r in read(OUT/"evaluation-key.json")}
    grades=bank(); grouped=defaultdict(dict);summary={}
    for p in sorted((OUT/"restored").glob("*.predictions.json")):
        stage=p.name.removesuffix(".predictions.json")
        if args.stage and stage!=args.stage:continue
        count=defaultdict(Counter)
        for r in read(p):
            q=r["question_id"]
            if not isinstance(q,int):continue
            k=keys[q];sig=r["answer_sha256"]
            label=grades.get((q,sig)); role=k["subset"]
            if q==3117:role="replacement_train"
            totals=count[role];totals["generated"]+=1
            if label:
                totals["graded"]+=1;totals["key_"+label["key"]]+=1;totals["scope_"+label["scope"]]+=1
            elif args.list==role:
                grouped[q][sig]=r["answer"]
        summary[stage]={k:dict(v) for k,v in count.items()}
    if args.list:
        ordered=sorted(grouped, key=lambda q:sha(str(q).encode()))
        for q in ordered[args.offset:args.offset+args.limit]:
            k=keys[q];print(q,k["question"],"KEY", " ".join(f["expect"] for f in k["official_facts"]))
            for sig,answer in sorted(grouped[q].items()):
                print("A",sig[:12],answer)
        print("remaining distinct questions",len(ordered))
    else:
        atomic_json(OUT/"restored/semantic-progress.json",summary)
        print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":main()
