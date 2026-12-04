"""Measure fixed FinDart batches and emit checked, portable Colab checkpoints."""

from pathlib import Path
from time import perf_counter
import base64
import hashlib
import json
import sqlite3
import zlib

import base_cycle as cycle


def pack(raw):
    return hashlib.sha256(raw).hexdigest(), base64.b64encode(zlib.compress(raw, 6)).decode("ascii")


def committed(directory):
    path = Path(directory) / "cycle.sqlite3"
    if not path.exists():
        return {}
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {qid: json.loads(row) for qid, row in db.execute("SELECT qid,record FROM predictions")}
    finally:
        db.close()


class RowSampler:
    """Sample from the same temperature/top-k/top-p distribution with a generator per row."""

    def __init__(self, qids, settings, device):
        import torch
        from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
        self.rngs = [torch.Generator(device=device).manual_seed(settings["seed_base"] + q) for q in qids]
        self.warpers = [TemperatureLogitsWarper(settings["temperature"]), TopKLogitsWarper(settings["top_k"]),
                        TopPLogitsWarper(settings["top_p"])]

    def __call__(self, input_ids, scores):
        import torch
        warped = scores.float()
        for warper in self.warpers:
            warped = warper(input_ids, warped)
        probs = torch.softmax(warped, dim=-1)
        selected = torch.stack([torch.multinomial(row, 1, generator=rng) for row, rng in zip(probs, self.rngs)])
        # generate()'s argmax only delivers our sampled token. It does not draw again.
        return torch.full_like(scores, -float("inf")).scatter_(1, selected, 0)


def infer(model, tokenizer, pool, backend, qids):
    import torch
    from transformers import LogitsProcessorList

    cfg = backend["generation"]
    tokenizer.padding_side = "left"
    texts = []
    for q in qids:
        question = pool.questions[q][0]
        messages = [{"role": "system", "content": backend["prompt"]},
                    {"role": "user", "content": f"공시 지문\n{pool.context(q)}\n\n질문\n{question}"}]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=cfg["thinking"]))
    inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    lengths = inputs.attention_mask.sum(dim=1).tolist()
    width = inputs.input_ids.shape[1]
    if width + cfg["max_new_tokens"] > cfg["sequence_budget"]:
        raise ValueError("A pilot item does not have the full configured output budget")
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    sampler = RowSampler(qids, cfg, model.device)
    with torch.inference_mode():
        pred = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"],
                              do_sample=False, temperature=1.0, top_k=0, top_p=1.0,
                              pad_token_id=tokenizer.pad_token_id, logits_processor=LogitsProcessorList([sampler]))
    records = {}
    for qid, length, tokens in zip(qids, lengths, pred[:, width:].tolist()):
        stop = next((i + 1 for i, token in enumerate(tokens) if token in eos), None)
        if stop is not None:
            tokens = tokens[:stop]
        answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        records[qid] = dict(status="ok" if answer else "empty", input_tokens=length, generated_tokens=len(tokens),
                            budget=cfg["max_new_tokens"], at_limit=stop is None and len(tokens)==cfg["max_new_tokens"],
                            token_sha256=cycle.digest(cycle.encoded(tokens)), answer=answer,
                            seed=cfg["seed_base"]+qid)
    return records


def measure(model, tokenizer, pool, backend, qids):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rows = infer(model, tokenizer, pool, backend, qids)
    torch.cuda.synchronize()
    stats = dict(batch_seconds=round(perf_counter() - start, 5), batch_ids=list(qids),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved())
    for row in rows.values():
        row.update(stats)
    return rows


def warm(model, tokenizer, pool, backend, original, size, boot):
    import torch
    ids = [38, 247, 414, 535][:size]
    rows = measure(model, tokenizer, pool, backend, ids)
    item = rows[ids[0]]
    info = dict(boot=boot, gpu=backend["gpu"], batch=size, batch_seconds=item["batch_seconds"])
    if size == 1:
        original_result = original(ids[0], pool.questions[ids[0]][0], pool.context(ids[0]))
        info["legacy_answer_equal"] = item["answer"] == original_result.get("answer")
        info["legacy_tokens"] = original_result.get("generated_tokens")
        info["pilot_tokens"] = item["generated_tokens"]
    print("P48_WARM", cycle.encoded(info), flush=True)
    return info


def run_until(parent, model, tokenizer, pool, backend, sample, size, through, boot):
    import torch
    ids = [r["question_id"] for r in sample["rows"]]
    lengths = {r["question_id"]: r["input_tokens"] for r in sample["rows"]}
    if (pool.inputs["qa_sha256"] != sample["qa_sha256"] or pool.inputs["documents_sha256"] != sample["documents_sha256"]
            or len(ids)!=48 or len(set(ids))!=48 or size not in (1,2,4) or through not in (12,24,36,48)):
        raise ValueError("Unexpected pilot sample or attempt")
    device = "a100" if "A100" in backend["gpu"] else "l4" if "L4" in backend["gpu"] else None
    if device is None:
        raise ValueError(f"Unexpected device {backend['gpu']}")
    dirname = f"{sample['study']}_{device}_b{size}"
    out = Path(parent) / dirname
    runtime = dict(backend, batch_size=size, sampler="per-row pytorch multinomial after HF warpers v1",
                   pilot_sha256=cycle.file_hash(__file__), sample_sha256=cycle.digest(cycle.encoded(sample)))
    before = committed(out)
    todo = [q for q in ids[:through] if q not in before]
    emitted = []
    try:
        for pos in range(0, len(todo), size):
            group = todo[pos:pos+size]
            batch = {}
            def generate(qid, question, context):
                if not batch:
                    batch.update(measure(model, tokenizer, pool, backend, group))
                row = batch[qid]
                if row["input_tokens"] != lengths[qid]:
                    raise ValueError(f"Input tokens changed for {qid}")
                return dict(row, boot=boot)
            summary = cycle.run_batch(out, pool, runtime, generate, question_ids=ids, max_new=len(group))
            if summary["failed"]:
                raise RuntimeError(f"Unusable generation in batch {group}")
            records = committed(out)
            delta = [records[q] for q in group]
            emitted.extend(group)
            print("P48_ROWS", dirname, *pack(cycle.encoded(delta).encode()), flush=True)
            print("P48_PROGRESS", dirname, len(records), f"{delta[0]['batch_seconds']:.2f}s", flush=True)
    except torch.OutOfMemoryError as error:
        print("P48_OOM", dirname, cycle.encoded(dict(through=through, completed=len(committed(out)), message=str(error)[:400])), flush=True)
        raise
    finally:
        if (out / "cycle.sqlite3").is_file():
            raw = (out / "cycle.sqlite3").read_bytes()
            print("P48_CHECK", dirname, len(committed(out)), *pack(raw), flush=True)
    records = committed(out)
    if not set(ids[:through]).issubset(records):
        raise RuntimeError("Incomplete prefix")
    print("P48_END", cycle.encoded(dict(run=dirname, boot=boot, through=through, prior=len(before),
                                          newly_generated=len(emitted), completed=len(records))), flush=True)
