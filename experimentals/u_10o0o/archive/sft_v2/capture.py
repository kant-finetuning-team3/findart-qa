"""Copy this experiment's live VS Code notebook backup into WSL, without changing the open editor."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import unquote
from prepare import HERE, OUT


def snapshot(path, expected_sources, target):
    try:
        with path.open("rb") as f:
            if path.suffix!=".ipynb":
                header=f.readline(8192)
                if not header.endswith(b"\n") or str(target) not in unquote(header.decode()):
                    raise ValueError("The editor backup does not belong to this notebook")
            raw=f.read()
        nb=json.loads(raw)
    except (FileNotFoundError,json.JSONDecodeError):
        return None
    if [c["source"] for c in nb["cells"]]!=expected_sources:return None
    outputs=sum(len(c.get("outputs",[])) for c in nb["cells"])
    if not outputs:return None
    events=[];errors=[]
    for cell in nb["cells"]:
        for o in cell.get("outputs",[]):
            if o.get("output_type")=="error":errors.append((o.get("ename"),o.get("evalue","")[:280]))
            for line in "".join(o.get("text",[])).splitlines():
                if line.startswith(("SFTV2 ","SFTV2_PHASE ","SFTV2_BACKUP ")):events.append(line)
    return raw,events,errors


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--notebook",type=Path,default=OUT/"run_comparison_colab.ipynb",
                     help="Executed comparison or reboot-resume notebook to mirror into WSL")
    cli.add_argument("--editor-backup",type=Path,help="Exact VS Code unsaved notebook backup for this file")
    cli.add_argument("--watch",action="store_true")
    args=cli.parse_args()
    target=args.notebook.resolve()
    sources=[c["source"] for c in json.loads(target.read_text())["cells"]]
    live_name="colab-live.ipynb" if target.name=="run_comparison_colab.ipynb" else target.stem+"-live.ipynb"
    live=OUT/live_name
    candidates=[target]
    if args.editor_backup:candidates.append(args.editor_backup)
    last=None
    while True:
        best=None
        for p in [*candidates,live]:
            result=snapshot(p,sources,target)
            if result:
                raw,events,errors=result
                # Preserve the fullest complete copy if an editor temporarily drops from view.
                rank=(sum(line.startswith("SFTV2_BACKUP ") for line in events),len(events),len(raw))
                if best is None or rank>best[0]:best=(rank,raw,events,errors)
        if best:
            _,raw,events,errors=best
            digest=hashlib.sha256(raw).hexdigest()
            if digest!=last:
                with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as f:
                    f.write(raw);temp=Path(f.name)
                os.replace(temp,live)
                cmd=[sys.executable,str(HERE/"restore.py"),str(live)]
                subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
                last=digest
                phase=next((line for line in reversed(events) if line.startswith("SFTV2_PHASE ")),"")
                print(len(events),"verified output blocks",phase,"GPU errors",errors,flush=True)
            if errors or any(e.startswith("SFTV2_BACKUP ") for e in events):break
        if not args.watch:break
        time.sleep(18)


if __name__=="__main__":main()
