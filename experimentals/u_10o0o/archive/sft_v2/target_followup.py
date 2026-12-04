"""Measure the same nine reproduced failures and revised teacher strings after the frozen SFT run."""
import argparse
import base64
import csv
import json
import os
import sqlite3
import tempfile
import zipfile
import zlib
from importlib import metadata
from pathlib import Path

from colab_run import digest, encoded, hash_file


STAGES = (
    "p0", "original47-step12", "corrected47-step12", "corrected56-step12",
    "corrected56-step14", "expanded180-step45", "low180-step45",
)
INPUT_SHA = "8c811f4ed5d46a86273a4097ce69f31fc54949b9a476ea224efc01bbf026f58e"
SENTINEL = 4200


def inputs(work):
    pack = work / "inputs-v2.zip"
    if hash_file(pack) != INPUT_SHA:
        raise ValueError("Frozen input differs")
    with zipfile.ZipFile(pack) as archive:
        def get(name):
            return json.loads(archive.read(name + ".json"))
        config, hp, prompts, pools = (get(n) for n in ("config", "training", "prompts", "pools"))
        teachers = get("teachers")
        legacy = get("legacy-teachers")
    with (work / "key-aligned.tsv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            teachers[row["question_id"]] = row["answer"]
    edited = [q for q in pools["clean47"] if legacy[str(q)] != teachers[str(q)]]
    examples = pools["augmented9"]
    assert len(edited) == 6 and len(examples) == 9 and SENTINEL in pools["clean47"]
    return config, hp, {r["question_id"]: r for r in prompts}, teachers, edited, examples


def emit(record):
    raw = encoded(record)
    block = base64.b64encode(zlib.compress(raw, 8)).decode()
    print("SFT_TARGET", record["stage"], digest(raw), block, flush=True)


def run(work):
    import torch
    from unsloth import FastLanguageModel
    from transformers import set_seed
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg, hp, prompts, teachers, edited, examples = inputs(work)
    gen = cfg["generation"]
    root = work / "results"
    with zipfile.ZipFile(work / "results.zip") as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert sum(p.endswith("/adapter_model.safetensors") for p in manifest) == 9
    checkpoints = {r["stage"] + "-step" + str(r["step"]).zfill(2): r["weight_sha256"]
                   for r in map(json.loads, (root / "checkpoint.jsonl").read_text().splitlines())}
    with sqlite3.connect((root / "progress.sqlite").as_uri() + "?mode=ro", uri=True) as book:
        anchors = {s: json.loads(v)["answer_sha256"] for s, v in book.execute(
            "SELECT stage,value FROM results WHERE kind='prediction' AND q=?", (str(SENTINEL),))}
    p0_cache = {r["question_id"]: r["answer_sha256"] for r in json.loads((work / "cache-index.json").read_text())
                if r["stage"] == "p0" and r["question_id"] in examples}
    assert len(p0_cache) == 9 and all(s in anchors for s in STAGES)
    dest = work / "target-followup-v1"
    dest.mkdir(exist_ok=True)
    program_hash = hash_file(Path(__file__))
    policy_hash = hash_file(work / "key-aligned.tsv")
    pending = []
    for stage in STAGES:
        path = dest / (stage + ".json")
        if path.is_file():
            saved = json.loads(path.read_text())
            assert saved["program_sha256"] == program_hash and saved["teacher_policy_sha256"] == policy_hash
            assert saved["input_sha256"] == INPUT_SHA and saved["adapter_sha256"] == checkpoints.get(stage)
            emit(saved)
        else:
            pending.append(stage)
    if not pending:
        return
    device = torch.cuda.get_device_name(0)
    assert device == cfg["runtime"]["gpu"] and torch.cuda.is_bf16_supported()
    assert torch.cuda.mem_get_info(0)[0] >= 15 * 1024**3
    versions = {k: metadata.version(k) for k in [*cfg["runtime"]["versions"], "peft"]}
    assert versions == {**cfg["runtime"]["versions"], "peft": "0.22.0"}
    seed = gen["seed_base"]
    set_seed(seed)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg["model"], revision=cfg["revision"], max_seq_length=gen["sequence_budget"],
        dtype=torch.bfloat16, load_in_4bit=True, device_map={"": 0})
    quant = model.config.quantization_config
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    assert model.config._commit_hash == cfg["revision"] and model.is_loaded_in_4bit
    assert quant["bnb_4bit_quant_type"] == "nf4" and str(quant["bnb_4bit_compute_dtype"]).removeprefix("torch.") == "bfloat16"
    ids = [SENTINEL, *examples, *edited]
    prefix = {}
    for q in ids:
        text = tok.apply_chat_template(prompts[q]["messages"], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=gen["thinking"])
        prefix[q] = tok(text)["input_ids"]
        assert len(prefix[q]) + gen["max_new_tokens"] <= gen["sequence_budget"]

    def predict(q):
        x = torch.tensor([prefix[q]], device="cuda")
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), use_cache=True,
                           max_new_tokens=gen["max_new_tokens"], do_sample=gen["do_sample"],
                           repetition_penalty=gen["repetition_penalty"], pad_token_id=tok.eos_token_id)
        tokens = y[0, len(prefix[q]):].tolist()
        answer = tok.decode(tokens, skip_special_tokens=True).strip()
        return dict(question_id=q, answer=answer, answer_sha256=digest(answer.encode()),
                    prompt_sha256=digest(encoded(prompts[q]["messages"])), document_id=prompts[q]["document_id"],
                    generated_tokens=len(tokens),
                    finish_reason="length" if len(tokens)==gen["max_new_tokens"] and tokens[-1]!=tok.eos_token_id else "stop")

    attached = False
    for stage in pending:
        if stage != "p0":
            if not attached:
                model = FastLanguageModel.get_peft_model(
                    model, r=hp["r"], lora_alpha=hp["alpha"], lora_dropout=hp["dropout"],
                    target_modules=hp["target_modules"], bias="none",
                    use_gradient_checkpointing="unsloth", random_state=seed)
                attached = True
            adapter = root / stage / "adapter_model.safetensors"
            assert hash_file(adapter) == checkpoints[stage] == manifest[stage + "/adapter_model.safetensors"]
            state = set_peft_model_state_dict(model, load_file(str(adapter)), adapter_name="default")
            assert not state.unexpected_keys and not any("lora_" in k for k in state.missing_keys)
        model.eval()
        gold = []
        with torch.inference_mode():
            for q in [*edited, *examples]:
                target = teachers[str(q)]
                suffix = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                assert len(prefix[q]) + len(suffix) <= gen["sequence_budget"]
                x = torch.tensor([prefix[q] + suffix], device="cuda")
                labels = torch.tensor([[-100] * len(prefix[q]) + suffix], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=x, attention_mask=torch.ones_like(x), labels=labels, use_cache=False).loss
                assert torch.isfinite(loss).item()
                gold.append(dict(question_id=q, n_tokens=len(suffix), mean_nll=loss.item(),
                                 teacher_sha256=digest(target.encode())))
            FastLanguageModel.for_inference(model)
            model.eval()
            anchor = predict(SENTINEL)
            if anchor["answer_sha256"] != anchors[stage]:
                raise ValueError(f"Training control answer {SENTINEL} did not replay for {stage}")
            predictions = [predict(q) for q in examples]
        rec = dict(stage=stage, input_sha256=INPUT_SHA, teacher_policy_sha256=policy_hash,
                   program_sha256=program_hash, adapter_sha256=checkpoints.get(stage), device=device,
                   model=cfg["model"], revision=cfg["revision"], versions=versions, sentinel=anchor,
                   gold=gold, predictions=predictions)
        if stage == "p0":
            rec["original_replay"] = {r["question_id"]: r["answer_sha256"] == p0_cache[r["question_id"]]
                                      for r in predictions}
        with tempfile.NamedTemporaryFile(dir=dest, delete=False) as stream:
            stream.write(encoded(rec))
        os.replace(stream.name, dest / (stage + ".json"))
        emit(rec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    run(parser.parse_args().work.resolve())
