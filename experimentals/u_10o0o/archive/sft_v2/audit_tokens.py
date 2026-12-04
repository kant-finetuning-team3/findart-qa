"""Recreate token supervision on CPU using the tokenizer shipped in the actual adapter ZIP."""
import csv
import json
import struct
import zipfile
from collections import Counter
from statistics import mean
from jinja2 import Environment
from tokenizers import Tokenizer
from prepare import BASE, EXP, HERE, OUT, read, rows, save_once, sha


def main():
    archive = BASE.with_suffix(".zip")
    with zipfile.ZipFile(archive) as z:
        def member(name):
            value = z.read(name)
            assert sha(value) == read(BASE / "sha256.json")[name]
            return value
        tok = Tokenizer.from_str(member("adapter-epoch1/tokenizer.json").decode())
        template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(member("adapter-epoch1/chat_template.jinja").decode())
        attn_weights = []
        for epoch in (1,2):
            data = member(f"adapter-epoch{epoch}/adapter_model.safetensors")
            length, = struct.unpack("<Q",data[:8])
            offset = 8 + length
            header = json.loads(data[8:offset])
            tensors = {}
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                tensor = memoryview(data)[offset+start:offset+end]
                tensors[name] = sha(tensor)
            attn_weights.append(tensors)
            del tensor, data
        assert attn_weights[0].keys() == attn_weights[1].keys()
    eos = tok.token_to_id("<|im_end|>")
    assert eos is not None
    def tokens(r, answer=None):
        prefix = template.render(messages=r["messages"], add_generation_prompt=True, enable_thinking=False)
        prompt = tok.encode(prefix).ids
        rec = dict(question_id=r["question_id"], prompt=len(prompt))
        if answer is not None:
            target = tok.encode(answer,add_special_tokens=False).ids + [eos]
            whole = template.render(messages=r["messages"]+[dict(role="assistant",content=answer)],
                                    add_generation_prompt=False, enable_thinking=False).removesuffix("\n")
            assert prompt + target == tok.encode(whole).ids, r["question_id"]
            assert tok.decode(target[:-1],skip_special_tokens=False) == answer, r["question_id"]
            rec.update(supervised=len(target), total=len(prompt)+len(target), teacher_sha256=sha(answer.encode()))
        return rec
    with zipfile.ZipFile(BASE/"inputs.zip") as z:
        old = json.loads(z.read("train.json"))
        baseline = json.loads(z.read("baseline.json"))
    source = {r["question_id"]:r["teacher_answer"] for r in rows(EXP/"sft_original_v3/train_provenance.jsonl")}
    assert all(source[r["question_id"]]==r["answer"] for r in old)
    records = [tokens(r,r["answer"]) for r in old]
    with zipfile.ZipFile(OUT/"inputs-v2.zip") as z:
        prompts, teachers, pools = [json.loads(z.read(f"{s}.json")) for s in ("prompts","teachers","pools")]
    new = [tokens(r,teachers.get(str(r["question_id"]))) for r in prompts]
    max_in = baseline["generation"]["sequence_budget"]-baseline["generation"]["max_new_tokens"]
    issues = [r for r in new if r["prompt"]>max_in or r.get("total",0)>baseline["generation"]["sequence_budget"]]
    totals = {s:sum(r["supervised"] for r in new if r["question_id"] in pools[s]) for s in ("clean47","augmented9","probe_train","extra89")}
    losses = [mean(r["loss"] for r in rows(BASE/f"epoch{i}.loss.jsonl")) for i in (1,2)]
    result = dict(legacy=dict(rows=records, train_examples=len(records), supervised_per_epoch=sum(r["supervised"] for r in records),
                              max_length=max(r["total"] for r in records), average_step_train_loss=losses,
                              different_adapter_tensors=sum(a!=attn_weights[1][k] for k,a in attn_weights[0].items()),
                              adapter_tensors=len(attn_weights[0])),
                  current=dict(rows=new, supervision_per_subset=totals, max_input=max(r["prompt"] for r in new),
                               max_train=max(r.get("total",0) for r in new), length_issues=issues))
    save_once(OUT/"token-audit.json",result)
    for k,v in result.items():print(k,{a:b for a,b in v.items() if a!="rows"})
    assert not issues
    with (HERE/"key-aligned.tsv").open() as f:
        edits={r["question_id"]:r for r in csv.DictReader(f,delimiter="\t")}
    qkey={str(r["question_id"]):r for r in read(OUT/"evaluation-key.json")}
    docs={r["document_id"]:r["text"].splitlines() for r in rows(HERE.parents[3]/"data/prepared/rag_documents.jsonl") if r["document_id"] in {qkey[q]["document_id"] for q in edits}}
    for q,edit in edits.items():
        doc=docs[qkey[q]["document_id"]]
        assert all(0<int(n)<=len(doc) for n in edit["evidence_lines"].split(",") if n)
    aligned={**teachers, **{q:r["answer"] for q,r in edits.items()}}
    aligned_rows=[tokens(r,aligned[str(r["question_id"])]) for r in prompts if str(r["question_id"]) in aligned]
    aligned_totals={s:sum(r["supervised"] for r in aligned_rows if r["question_id"] in pools[s]) for s in totals}
    assert all(r["total"]<=baseline["generation"]["sequence_budget"] for r in aligned_rows)
    save_once(OUT/"aligned-token-audit.json",dict(teacher_policy_sha256=sha((HERE/"key-aligned.tsv").read_bytes()),rows=aligned_rows,
              supervision_per_subset=aligned_totals,total=sum(aligned_totals.values())))
    print("Official-key-compatible targets",aligned_totals, "total",sum(aligned_totals.values()))


if __name__ == "__main__":
    main()
