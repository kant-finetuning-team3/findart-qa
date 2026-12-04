"""Audit the blind split, raw references and previously observed error coverage without inference."""
import json
import re
import zipfile
from collections import Counter
from prepare import BASE, Corpus, EXP, HERE, OUT, ROOT, read, save_once


def shingles(text):
    words=re.findall(r"[가-힣a-z]+|\d+",text.casefold())
    return {tuple(words[i:i+5]) for i in range(max(1,len(words)-4))}


def main():
    c=Corpus()
    split=read(OUT/"split.json")
    key=read(OUT/"evaluation-key.json")
    train={r["document_id"]:r["question_id"] for r in key if r.get("teacher_sha256")}
    dev={r["document_id"]:r["question_id"] for r in key if not r.get("teacher_sha256")}
    sig={i:shingles(c.docs[i]["text"]) for i in train.keys() | dev.keys()}
    near=[]
    for a,qa in train.items():
        for b,qb in dev.items():
            left,right=sig[a],sig[b]
            if min(len(left),len(right))/max(len(left),len(right))<.65:continue
            overlap=len(left & right)
            similarity=overlap/(len(left)+len(right)-overlap)
            if similarity>=.65:near.append(dict(train=qa,dev=qb,jaccard=similarity))
    obs=read(OUT/"probe-assessments.json")
    def coverage(ids):
        use=[r for r in obs if r["question_id"] in ids]
        return dict(primary=dict(Counter(r["primary"] for r in use)), planned=dict(Counter(r["planned"] for r in use)),
                    errors=dict(Counter(t for r in use for t in r["errors"])),grades=dict(Counter(r["task_grade"] for r in use)))
    official={r["question_id"]:r for r in read(ROOT/"configs/evaluation/v1/answer-key.json")["items"]}
    with zipfile.ZipFile(BASE/"inputs.zip") as z:old=json.loads(z.read("train.json"))
    facts=[];exact=[]
    for r in old:
        q=r["question_id"]
        if r["answer"]==" ".join(f["expect"] for f in official[q]["facts"]):facts.append(q)
        if any(r["answer"]==a["answer"] for a in c.qa[q]["reference_answers"]):exact.append(q)
    save_once(OUT/"split-audit.json",dict(near_duplicates_threshold=.65,method="Jaccard of 5-token lexical shingles retaining digit runs",
        distinct_document_pairs=len(train)*len(dev),near_duplicates=near,probe_train=coverage(split["probe_train"]),
        probe_dev=coverage(split["probe_dev"]), legacy_facts_identical=facts,legacy_raw_reference_identical=exact))
    print("document pairs",len(train)*len(dev),"above threshold",len(near),"old fact joins",len(facts),"raw matches",len(exact))


if __name__=="__main__":
    main()
