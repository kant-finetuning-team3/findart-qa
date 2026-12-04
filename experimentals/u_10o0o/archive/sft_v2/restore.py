"""Restore checked Colab outputs into WSL and summarize measured coverage and gold likelihood."""
import argparse
import base64
import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import mean
from build import prompt_hash
from prepare import HERE, OUT, read, save_once, sha

KINDS = ("prediction","gold","loss","checkpoint","runtime","reuse")


def copy_verified(archive):
    dest = OUT/"colab-results"
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names)!=(set(manifest)|{"manifest.json"}):
            raise ValueError("Archive member list and declared file list disagree")
        temp=Path(tempfile.mkdtemp(prefix="verify-colab-",dir=OUT))
        try:
            for name, expected in manifest.items():
                rel=PurePosixPath(name)
                if rel.is_absolute() or ".." in rel.parts or "\\" in name:raise ValueError(name)
                p=temp/rel
                p.parent.mkdir(exist_ok=True,parents=True)
                with z.open(name) as src,p.open("xb") as f:shutil.copyfileobj(src,f)
                with p.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
                if actual!=expected:raise ValueError("Member hash differs: "+name)
            # Archives are content-addressed, including intermediate backups.
            bundle_hash=sha(z.read("manifest.json"))
            target=dest/bundle_hash
            dest.mkdir(exist_ok=True)
            if not target.exists(): temp.rename(target)
            save_once(target/"verified-manifest.json",manifest)
            return target
        finally:
            if temp.exists():shutil.rmtree(temp)


def messages(path):
    for cell in read(path)["cells"]:
        for out in cell.get("outputs",[]):
            txt=out.get("text",[])
            if isinstance(txt,list):txt="".join(txt)
            for line in txt.splitlines():
                if not line.startswith("SFTV2 "):continue
                _,kind,expected,data=line.split(" ",3)
                if kind not in KINDS:continue
                raw=zlib.decompress(base64.b64decode(data,validate=True))
                if sha(raw)!=expected:raise ValueError("Notebook row hash differs")
                for row in json.loads(raw):yield kind,row


def key_of(kind,r):
    if kind in ("prediction","gold"):return (r["stage"],str(r["question_id"]))
    if kind in ("loss","checkpoint"):return (r["stage"],str(r["step"]))
    return (r["stage"],"meta")


def summarize(book, raw, out):
    pools=raw["pools"]; teachers=raw["legacy-teachers"]
    cache={(r["stage"],str(r["question_id"])):r for r in read(OUT/"historical-cache.json")}
    pred=dict(book["prediction"])
    for k,r in cache.items():
        if k not in pred and book["reuse"].get((k[0],"meta"),{}).get("all_matched"):pred[k]=r
    gold=defaultdict(list)
    for (stage,q),r in book["gold"].items():gold[stage].append(r)
    orig=[q for q in pools["clean47"] if q!=3117]
    sets={"original_train46":orig,"diagnostic31":pools["diagnostic31"],"probe_dev23":pools["probe_dev"],
          "general66":pools["general_dev"],"extra_train89":pools["extra89"],"probe_train35":pools["probe_train"],
          "augmented9":pools["augmented9"]}
    report={}
    for stage in sorted({s for s,q in pred}|set(gold)):
        data=gold[stage]
        weight=sum(r["n_tokens"] for r in data)
        fixed_loss=dict(items=len(data),tokens=weight,mean_per_question=mean(r["mean_nll"] for r in data),
                        mean_per_token=sum(r["mean_nll"]*r["n_tokens"] for r in data)/weight) if data else {}
        literal=[pred[stage,str(q)]["answer"]==teachers[str(q)] for q in orig if (stage,str(q)) in pred]
        report[stage]=dict(gold_original=fixed_loss,literal_train=dict(matches=sum(literal),compared=len(literal)),
            predictions_by_subset={s:sum((stage,str(q)) in pred for q in ids) for s,ids in sets.items()})
    atomic_json(out/"coverage.json",report)
    for s in {stage for stage,q in pred}:
        selected=[r for (stage,q),r in pred.items() if stage==s]
        atomic_json(out/f"{s}.predictions.json",selected)
    return report


def atomic_json(path, val):
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf-8",delete=False) as f:
        json.dump(val,f,ensure_ascii=False,indent=2);f.write("\n")
    os.replace(f.name,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs="+",type=Path,help="Colab results ZIP or the locally saved executed .ipynb")
    args=parser.parse_args()
    out=OUT/"restored";out.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT/"inputs-v2.zip") as z:
        raw={n:json.loads(z.read(n+".json")) for n in ("config","prompts","legacy-teachers","pools")}
    prompts={str(r["question_id"]):r for r in raw["prompts"]}
    book={k:{} for k in KINDS}
    existing=out/"observations.json"
    if existing.exists():
        for kind,obs in read(existing).items():
            for r in obs:book[kind][key_of(kind,r)]=r
    def ingest(kind,r):
        key=key_of(kind,r)
        if kind=="prediction":
            q=prompts[key[1]]
            assert sha(r["answer"].encode())==r["answer_sha256"]
            assert r["document_id"]==q["document_id"] and r["prompt_sha256"]==prompt_hash(q["messages"])
        if kind=="gold":
            assert sha(raw["legacy-teachers"][key[1]].encode())==r["teacher_sha256"]
            assert math.isfinite(r["mean_nll"]) and r["n_tokens"]>0
        if kind=="runtime":
            assert r["teacher_policy_sha256"]==sha((HERE/"key-aligned.tsv").read_bytes())
            assert r["input_sha256"]==read(OUT/"input-manifest.json")["sha256"] and r["revision"]==raw["config"]["revision"]
        if key in book[kind] and book[kind][key]!=r:
            if kind=="runtime" and all(r[k]==book[kind][key][k] for k in r if k!="free_bytes_at_start"):return
            raise ValueError(f"Conflicting result for {kind} {key}")
        book[kind][key]=r
    for path in args.files:
        if path.suffix==".zip":
            restored=copy_verified(path)
            for kind in KINDS:
                file=restored/f"{kind}.jsonl"
                if file.exists():
                    for line in file.read_text().splitlines():
                        if line:ingest(kind,json.loads(line))
        elif path.suffix==".ipynb":
            for kind,r in messages(path):ingest(kind,r)
        else:parser.error("Expected an executed .ipynb or Colab .zip")
    if not any(book.values()):
        print("No measured GPU observations in the supplied artifacts.")
        return
    atomic_json(existing,{k:list(v.values()) for k,v in book.items()})
    print(json.dumps(summarize(book,raw,out),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
