"""Bind completed original question panels to the team's versioned scoring protocol."""
import argparse
import json
import sys
import zipfile
from pathlib import Path
from prepare import OUT, PREPARED, ROOT, read, save_once
sys.path.insert(0,str(ROOT))
from src.evaluation import CATALOG, packet, select_key, verify_packet


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("panel",choices=["original46","diagnostic54","general66","additional89","probe35","replacement1"])
    args=parser.parse_args()
    with zipfile.ZipFile(OUT/"inputs-v2.zip") as z:
        pools=json.loads(z.read("pools.json"))
        generation=json.loads(z.read("config.json"))["generation"]
    panels=dict(original46=[q for q in pools["clean47"] if q!=3117],diagnostic54=pools["diagnostic31"]+pools["probe_dev"],
                general66=pools["general_dev"],additional89=pools["extra89"],probe35=pools["probe_train"],
                replacement1=[q for q in pools["clean47"] if q==3117])
    ids=panels[args.panel]
    records=read(OUT/"restored"/f"{args.stage}.predictions.json")
    selected=[r for r in records if r["question_id"] in ids]
    assert len(selected)==len(ids) and {r["question_id"] for r in selected}==set(ids), "Panel still incomplete"
    folder=OUT/"grading"/args.panel
    folder.mkdir(parents=True,exist_ok=True)
    key=select_key(read(CATALOG),PREPARED,"dev",ids)
    save_once(folder/"official-key.json",key)
    predictions=folder/f"{args.stage}.jsonl"
    lines=[]
    for r in selected:
        row=dict(question_id=r["question_id"],status="ok",answer=r["answer"],answer_sha256=r["answer_sha256"],
                 context_sha256=r["document_id"],document_ids=[r["document_id"]],input_tokens=r["input_tokens"],
                 generated_tokens=r["generated_tokens"],max_new_tokens=generation["max_new_tokens"],finish_reason=r["finish_reason"])
        lines.append(json.dumps(row,ensure_ascii=False))
    payload="\n".join(lines)+"\n"
    if predictions.exists():assert predictions.read_text()==payload
    else:
        with predictions.open("x") as f:f.write(payload)
    pack=packet(key,PREPARED,predictions,"oracle")
    verify_packet(pack)
    save_once(folder/f"{args.stage}.packet.json",pack)
    print("Verified official packet",args.stage,args.panel,len(ids))


if __name__=="__main__":
    main()
