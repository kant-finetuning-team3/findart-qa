"""Create and collect a Colab pilot notebook from the fixed sample and local checkout."""

import argparse
import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import textwrap
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_smoke_notebook import cell, make_notebook


def embedded(path, dest, preserve=False):
    raw = Path(path).read_bytes()
    data = base64.b64encode(zlib.compress(raw, 8)).decode()
    call = f"stage({dest!r}, {hashlib.sha256(raw).hexdigest()!r}, (\n"
    call += "\n".join("    "+repr(line) for line in textwrap.wrap(data,100)) + "\n))"
    if preserve:
        return f"if not (Path('/content') / {dest!r}).exists():\n" + textwrap.indent(call, "    ")
    return call


def build(output, gpu, first_twelve=False, checkpoint=None, diagnostics=False):
    with TemporaryDirectory() as tmp:
        skeleton = Path(tmp)/"base.ipynb"
        make_notebook(skeleton,gpu)
        nb = json.loads(skeleton.read_text())
    cells = []
    for item in nb["cells"]:
        name = item["id"]
        if name in ("partial","resume"):
            continue
        source = "".join(item["source"])
        if name=="intro":
            source=f"# FinDart 48문항 GPU 파일럿\n요청 장치 {gpu}. 준비 시간은 각 셀에서, 생성 시간은 동기화한 배치 단위로 측정한다."
        elif name=="device":
            source = ("from time import perf_counter\nfrom pathlib import Path\nimport json\n"
                      "started=perf_counter()\nboot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()\n"
                      "setup_times={}\n" + source +
                      "\nprint('P48_DEVICE',json.dumps(dict(gpu=gpu,boot=boot,system_ram=next(l.strip() for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemTotal')))),flush=True)")
        elif name in ("install","inputs","model"):
            source="phase_start=perf_counter()\n"+source+f"\nsetup_times[{name!r}]=round(perf_counter()-phase_start,3)"
        if name=="stage-code":
            source += "\n"+embedded(HERE/"pilot.py","findart_stage1/pilot.py")
            source += "\n"+embedded(HERE/"sample.json","findart_stage1/pilot_sample.json")
            if checkpoint:
                restore_name=checked_manifest(checkpoint)["run"]
                if restore_name!=f"base_gpu_pilot48_v1_{gpu.lower()}_b1":
                    raise ValueError("The checkpoint belongs to a different GPU or batch")
                source += "\n"+embedded(checkpoint,"findart_runs/"+restore_name+"/cycle.sqlite3",True)
        cells.append(cell(item["cell_type"],source,name))
    cells.append(cell("code", """
import gc
import pilot
root=Path('/content/findart_runs')
sample=json.loads(Path('/content/findart_stage1/pilot_sample.json').read_text())
setup_times['to_model_ready']=round(perf_counter()-started,3)
print('P48_SETUP',json.dumps(dict(boot=boot,gpu=backend['gpu'],timings=setup_times,versions=backend['versions'])),flush=True)
failed_arms=set()
""","setup"))
    arms = (1,) if first_twelve else (1,2,4)
    for size in arms:
        cells.append(cell("code",f"""
try:
    pilot.warm(model,tokenizer,pool,backend,generate,{size},boot)
except torch.OutOfMemoryError as err:
    print('P48_WARM_OOM', {size}, str(err)[:400],flush=True)
    failed_arms.add({size})
gc.collect()
torch.cuda.empty_cache()
""",f"warm-{size}"))
        for through in ((12,) if first_twelve else (12,24,36,48)):
            cells.append(cell("code",f"""
if {size} not in failed_arms:
    try:
        pilot.run_until(root,model,tokenizer,pool,backend,sample,{size},{through},boot)
    except torch.OutOfMemoryError:
        failed_arms.add({size})
gc.collect()
torch.cuda.empty_cache()
""",f"batch-{size}-{through}"))
    if diagnostics:
        source = embedded(HERE/"diagnose_batch.py","findart_stage1/diagnose_batch.py")
        source += "\nfrom diagnose_batch import diagnose\ndiagnose(model,tokenizer,pool,backend,boot)"
        cells.append(cell("code",source,"diagnose"))
    nb["cells"]=cells
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as stream:
        json.dump(nb,stream,ensure_ascii=False,indent=1)


def checked_manifest(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
            raise ValueError("Invalid checkpoint")
        return json.loads(db.execute("SELECT settings FROM run WHERE id=1").fetchone()[0])


def unpack(checksum, data):
    raw=zlib.decompress(base64.b64decode(data,validate=True))
    if hashlib.sha256(raw).hexdigest()!=checksum:
        raise ValueError("Incomplete notebook output")
    return raw


def keep(path, raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        if path.read_bytes()!=raw:
            raise ValueError(f"Conflicting saved output {path}")
        return
    with TemporaryDirectory(dir=path.parent) as tmp:
        src=Path(tmp)/"record"
        src.write_bytes(raw)
        try:
            os.link(src,path)
        except FileExistsError:
            if path.read_bytes()!=raw:
                raise ValueError(f"Concurrent output differs at {path}")


def collect(notebook, directory):
    notebook,directory=Path(notebook),Path(directory)
    nb=json.loads(notebook.read_text(encoding="utf-8"))
    sample=json.loads((HERE/"sample.json").read_text())
    valid_names={f"{sample['study']}_{g}_b{b}" for g in ("a100","l4") for b in (1,2,4)}
    valid_ids={r["question_id"] for r in sample["rows"]}
    events, counts=[], {}
    for c in nb["cells"]:
        for output in c.get("outputs",[]):
            if output.get("output_type")=='error':
                events.append(dict(cell=c['id'],error=output.get('ename'),message=output.get('evalue','')[:500]))
                continue
            if output.get("output_type")!="stream" or output.get("name")!="stdout":
                continue
            for line in "".join(output["text"]).splitlines():
                if not line.startswith("P48_"):
                    continue
                tag,_,tail=line.partition(" ")
                if tag not in ("P48_CHECK","P48_ROWS"):
                    events.append(dict(cell=c["id"],tag=tag,message=tail))
                    continue
                parts=tail.split()
                name=parts[0]
                if name not in valid_names:
                    raise ValueError(f"Unexpected run {name}")
                dest=directory/name
                checksum,data=parts[-2:]
                raw=unpack(checksum,data)
                if tag=="P48_ROWS":
                    for row in json.loads(raw):
                        q=row["question_id"]
                        if q not in valid_ids or hashlib.sha256(row['answer'].encode()).hexdigest()!=row['answer_sha256']:
                            raise ValueError("Invalid exported answer")
                        keep(dest/"rows"/f"{q}.json",json.dumps(row,ensure_ascii=False,sort_keys=True).encode())
                else:
                    count=int(parts[1])
                    path=dest/"checkpoints"/f"{count:02d}-{checksum[:12]}.sqlite3"
                    keep(path,raw)
                    m=checked_manifest(path)
                    if (m["run"]!=name or m["question_ids"]!=[r["question_id"] for r in sample["rows"]]
                            or m["pool"]["qa_sha256"]!=sample["qa_sha256"]):
                        raise ValueError("Checkpoint does not match the fixed sample")
                    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
                        if db.execute("SELECT count(*) FROM predictions").fetchone()[0]!=count:
                            raise ValueError("Unexpected checkpoint count")
                    counts[name]=max(count,counts.get(name,0))
    log=directory/"notebook_logs"/(notebook.stem+".json")
    log.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=log.parent) as tmp:
        stage=Path(tmp)/"log"
        stage.write_text(json.dumps(events,ensure_ascii=False,indent=2)+"\n")
        stage.replace(log)
    return counts,events


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_subparsers(dest="action",required=True)
    new=command.add_parser("build")
    new.add_argument("notebook",type=Path)
    new.add_argument("--gpu",choices=["A100","L4"],required=True)
    new.add_argument("--first-twelve",action="store_true")
    new.add_argument("--checkpoint",type=Path)
    new.add_argument("--diagnose",action="store_true",help="measure short-batch output after the timed runs")
    get=command.add_parser("collect")
    get.add_argument("notebook",type=Path)
    get.add_argument("directory",type=Path)
    args=parser.parse_args()
    if args.action=="build":
        build(args.notebook,args.gpu,args.first_twelve,args.checkpoint,args.diagnose)
    else:
        counts,events=collect(args.notebook,args.directory)
        print(counts)
        for event in events:
            if "error" in event or event.get("tag") in ("P48_SETUP","P48_WARM","P48_OOM","P48_END"):
                print(event)
