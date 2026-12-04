"""Aggregate complete pilot batches without charging the same batch once per row."""

from itertools import combinations
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_runs(directory, sample):
    expected = {r["question_id"]: r["input_tokens"] for r in sample["rows"]}
    runs = {}
    for folder in sorted(directory.glob(sample["study"] + "_*_b*")):
        if not folder.is_dir():
            continue
        rows = {r["question_id"]:r for f in sorted((folder/"rows").glob("*.json"))
                for r in [json.loads(f.read_text())]}
        if not rows:
            continue
        for q, row in rows.items():
            if (q not in expected or row["input_tokens"]!=expected[q] or q not in row["batch_ids"]
                    or row["seed"] != 42+q or row['answer_sha256']!=hashlib.sha256(row['answer'].encode()).hexdigest()):
                raise ValueError(f"Unexpected row in {folder.name} for {q}")
        runs[folder.name] = rows
    return runs


def metrics(rows, rate):
    groups = {}
    for q,row in rows.items():
        key=(row["boot"],tuple(row["batch_ids"]))
        values=(row["batch_seconds"],row["peak_allocated_bytes"],row["peak_reserved_bytes"])
        if key in groups and groups[key]!=values:
            raise ValueError("Conflicting timing rows in the same batch")
        groups[key]=values
    for _,ids in groups:
        if not set(ids).issubset(rows):
            raise ValueError("Partial batch in the saved measurements")
    seconds=sum(v[0] for v in groups.values())
    count=len(rows)
    tokens=sum(r["generated_tokens"] for r in rows.values())
    cu=sum(v[0]*(rate[boot] if isinstance(rate, dict) else rate) for (boot, _),v in groups.items())/3600
    return dict(completed=count, groups=len(groups), seconds=round(seconds,3), output_tokens=tokens,
                questions_per_hour=round(count*3600/seconds,2), output_tokens_per_second=round(tokens/seconds,2),
                compute_units=round(cu,6), cu_per_question=round(cu/count,7),
                peak_allocated_gib=round(max(v[1] for v in groups.values())/(1024**3),2),
                peak_reserved_gib=round(max(v[2] for v in groups.values())/(1024**3),2),
                flagged_output=sum(any(mark in r['answer'] for mark in ("\ufffd","<think>","</think>")) for r in rows.values()),
                capped=sum(r['at_limit'] for r in rows.values()), complete_answers=sum(bool(r['answer'].strip()) for r in rows.values()))


def summarize(directory, rates=None):
    sample=json.loads((HERE/"sample.json").read_text())
    runs=read_runs(directory,sample)
    observed = {} if rates is not None else json.loads((directory/"session_rates.json").read_text())
    rate_by_boot = {boot: item["cu_per_hour"] for boot,item in observed.items()}
    results={}
    for run,rows in runs.items():
        gpu=run.rsplit("_",2)[1]
        results[run]=metrics(rows,rates[gpu] if rates is not None else rate_by_boot)
    pairs={}
    for a,b in combinations(runs,2):
        matched=runs[a].keys() & runs[b].keys()
        pairs[a+"__"+b]=dict(paired=len(matched),equal_answers=sum(runs[a][q]["answer_sha256"]==runs[b][q]["answer_sha256"] for q in matched))
    return dict(rates=rates if rates is not None else observed, runs=results, pairs=pairs)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--l4-cu-hour",type=float)
    cli.add_argument("--a100-cu-hour",type=float)
    args=cli.parse_args()
    if (args.l4_cu_hour is None) != (args.a100_cu_hour is None):
        cli.error("Supply both hourly rates, or use the observed session_rates.json")
    rates = None if args.l4_cu_hour is None else dict(l4=args.l4_cu_hour,a100=args.a100_cu_hour)
    print(json.dumps(summarize(args.directory,rates),ensure_ascii=False,indent=2))
