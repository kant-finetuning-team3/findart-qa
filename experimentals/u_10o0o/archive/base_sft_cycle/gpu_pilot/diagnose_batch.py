"""Check first tokens of a suspect batch without changing measured pilot rows."""

import json
from pathlib import Path
from time import perf_counter

import torch
import pilot


def diagnose(model, tokenizer, pool, backend, boot):
    cfg = dict(backend["generation"], max_new_tokens=32)
    short = dict(backend, generation=cfg)
    before = perf_counter()
    for label, ids in [
        ("short-single", [8717]), ("other-single", [6682]),
        ("equal-short", [8717, 8717]), ("equal-other", [6682, 6682]),
        ("mixed", [8717, 6682]), ("reversed", [6682, 8717]), ("mixed-repeat", [8717, 6682]),
        ("regular-pair", [6322, 13920]),
    ]:
        tokenizer.padding_side="left"
        texts=[]
        for q in ids:
            messages=[{"role":"system","content":backend["prompt"]},
                      {"role":"user","content":f"공시 지문\n{pool.context(q)}\n\n질문\n{pool.questions[q][0]}"}]
            texts.append(tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                                       enable_thinking=cfg["thinking"]))
        inp=tokenizer(texts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            first=model.generate(**inp,max_new_tokens=1,do_sample=False,temperature=1.0,top_p=1.0,top_k=0,
                                 pad_token_id=tokenizer.pad_token_id,return_dict_in_generate=True,output_scores=True)
        scores=first.scores[0].float()
        first_tokens=first.sequences[:,-1].tolist()
        records=pilot.infer(model,tokenizer,pool,short,ids)
        result=dict(case=label,ids=ids,device=backend["gpu"],boot=boot,
                    input_lengths=inp.attention_mask.sum(1).tolist(),
                    padding=[inp.input_ids.shape[1]-int(n) for n in inp.attention_mask.sum(1).tolist()],
                    greedy_first=first_tokens,greedy_decoded=[tokenizer.decode([i]) for i in first_tokens],
                    nan_count=torch.isnan(scores).sum(1).tolist(),
                    samples={q:dict(sha32=r["token_sha256"],prefix=r["answer"][:180]) for q,r in records.items()})
        print("P48_DIAG",json.dumps(result,ensure_ascii=False),flush=True)
    device = "a100" if "A100" in backend["gpu"] else "l4"
    prefix = "base_gpu_pilot48_v1_" + device + "_b"
    runs = Path("/content/findart_runs")
    single = pilot.committed(runs/(prefix+"1"))
    flagged = {}
    for size in (2,4):
        for q, row in pilot.committed(runs/(prefix+str(size))).items():
            if any(mark in row["answer"] for mark in ("\ufffd","<think>","</think>")):
                flagged.setdefault(q, []).append(size)
    for q, affected in sorted(flagged.items()):
        row = pilot.measure(model,tokenizer,pool,backend,[q])[q]
        print("P48_RETRY",json.dumps(dict(question_id=q, affected_batch=affected, gpu=backend["gpu"], boot=boot,
                    seconds=row["batch_seconds"],tokens=row["generated_tokens"],
                    matches_timed_single=row["answer"]==single[q]["answer"],
                    still_flagged=any(t in row["answer"] for t in ("\ufffd","<think>","</think>")),
                    answer_sha256=pilot.cycle.digest(row["answer"])),ensure_ascii=False),flush=True)
    print("P48_DIAG_SECONDS",round(perf_counter()-before,3),flush=True)
