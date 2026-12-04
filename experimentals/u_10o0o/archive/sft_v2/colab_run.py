"""One isolated GPU phase of the personal P0 investigation. Requires the user's Colab GPU."""

import argparse
import base64
import csv
import gc
import hashlib
import json
import random
import shutil
import sqlite3
import tempfile
import zipfile
import zlib
from importlib import metadata
from pathlib import Path


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(label, obj):
    raw = encoded(obj)
    print(
        "SFTV2 "
        + label
        + " "
        + digest(raw)
        + " "
        + base64.b64encode(zlib.compress(raw, 8)).decode(),
        flush=True,
    )


def open_book(out):
    db = sqlite3.connect(out / "progress.sqlite")
    db.execute(
        "CREATE TABLE IF NOT EXISTS results (kind TEXT, stage TEXT, q TEXT, value TEXT, PRIMARY KEY(kind,stage,q))"
    )
    return db


def put(db, kind, stage, q, record):
    with db:
        db.execute(
            "INSERT OR REPLACE INTO results VALUES(?,?,?,?)",
            (kind, stage, str(q), json.dumps(record, ensure_ascii=False)),
        )


def get(db, kind, stage, q):
    item = db.execute(
        "SELECT value FROM results WHERE kind=? AND stage=? AND q=?",
        (kind, stage, str(q)),
    ).fetchone()
    return json.loads(item[0]) if item else None


def export(out):
    db = open_book(out)
    for kind in ("prediction", "gold", "loss", "checkpoint", "runtime", "reuse"):
        path = out / f"{kind}.jsonl"
        with path.with_suffix(".tmp").open("w", encoding="utf-8") as f:
            for (s,) in db.execute(
                "SELECT value FROM results WHERE kind=? ORDER BY stage,q", (kind,)
            ):
                f.write(s + "\n")
        path.with_suffix(".tmp").replace(path)
    db.close()


def load_legacy(name, expected):
    base = Path("/content/findart-sft-20261203T081044118517Z")
    for path in (base / name, Path("/content") / name):
        if (path / "adapter_model.safetensors").is_file():
            if hash_file(path / "adapter_model.safetensors") == expected:
                return path
    archive = base.with_suffix(".zip")
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            allowed = {
                "adapter_config.json",
                "adapter_model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "README.md",
            }
            path = base / name
            path.mkdir(exist_ok=True, parents=True)
            for member in allowed:
                n = name + "/" + member
                if n in z.namelist():
                    with (
                        z.open(n) as src,
                        (path / (member + ".tmp")).open("wb") as dest,
                    ):
                        shutil.copyfileobj(src, dest)
                    (path / (member + ".tmp")).replace(path / member)
            assert hash_file(path / "adapter_model.safetensors") == expected
            return path
    raise FileNotFoundError(
        f"기존 어댑터 {name}를 찾을 수 없습니다. WSL의 {archive.name}을 기존 Colab /content에 복사하세요."
    )


def run(work, phase):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import set_seed
    from unsloth import FastLanguageModel

    pack = work / "inputs-v2.zip"
    with zipfile.ZipFile(pack) as z:
        cfg, prompts, pools, teachers, old_teachers, legacy_weights, hp = [
            json.loads(z.read(n + ".json"))
            for n in (
                "config",
                "prompts",
                "pools",
                "teachers",
                "legacy-teachers",
                "legacy-weights",
                "training",
            )
        ]
    with (work / "key-aligned.tsv").open(encoding="utf-8") as f:
        patches = {
            r["question_id"]: r["answer"] for r in csv.DictReader(f, delimiter="\t")
        }
    assert len(patches) == 10 and all(q in teachers for q in patches)
    scoped_teachers = teachers
    teachers = {**teachers, **patches}
    g = cfg["generation"]
    seed = g["seed_base"]
    assert (
        Path("/content").is_dir()
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    ), "Colab CUDA BF16 필요"
    device = torch.cuda.get_device_name(0)
    assert device == cfg["runtime"]["gpu"], (
        f"팀 지정 장치는 {cfg['runtime']['gpu']}이며 현재 장치는 {device}"
    )
    versions = {k: metadata.version(k) for k in [*cfg["runtime"]["versions"], "peft"]}
    assert (
        all(versions[k] == v for k, v in cfg["runtime"]["versions"].items())
        and versions["peft"] == "0.22.0"
    ), versions
    free, total = torch.cuda.mem_get_info(0)
    if free < 15 * 1024**3:
        raise RuntimeError(
            f"GPU의 사용 가능한 VRAM이 {free / 1024**3:.1f} GiB입니다. 다른 커널의 점유를 확인하세요."
        )
    (work / "results").mkdir(exist_ok=True)
    out = work / "results"
    db = open_book(out)
    runtime = dict(
        stage=phase,
        gpu=device,
        versions=versions,
        seed=seed,
        model=cfg["model"],
        revision=cfg["revision"],
        input_sha256=hash_file(pack),
        program_sha256=hash_file(Path(__file__)),
        teacher_policy_sha256=hash_file(work / "key-aligned.tsv"),
        free_bytes_at_start=free,
    )
    put(db, "runtime", phase, "meta", runtime)
    emit("runtime", [runtime])
    checked = {"history-1": "adapter-epoch1", "history-2": "adapter-epoch2"}
    external = (
        load_legacy(checked[phase], legacy_weights[checked[phase]])
        if phase in checked
        else None
    )
    set_seed(seed)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg["model"],
        revision=cfg["revision"],
        max_seq_length=g["sequence_budget"],
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )
    assert model.config._commit_hash == cfg["revision"] and model.is_loaded_in_4bit
    quant = model.config.quantization_config
    quant = quant.to_dict() if hasattr(quant, "to_dict") else quant
    assert (
        str(quant["bnb_4bit_compute_dtype"]).removeprefix("torch.") == "bfloat16"
        and quant["bnb_4bit_quant_type"] == "nf4"
    )
    assert set(p.device.type for p in model.parameters()) == {"cuda"}
    byid = {r["question_id"]: r for r in prompts}
    prefix = {}
    for q, r in byid.items():
        text = tok.apply_chat_template(
            r["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=g["thinking"],
        )
        prefix[q] = tok(text)["input_ids"]
        assert len(prefix[q]) + g["max_new_tokens"] <= g["sequence_budget"], q
    cache = json.loads((work / "cache-index.json").read_text())
    cache = {(r["stage"], r["question_id"]): r["answer_sha256"] for r in cache}
    orig = [q for q in pools["clean47"] if q != 3117]
    diag = pools["diagnostic31"] + pools["probe_dev"]
    full = (
        pools["clean47"] + pools["augmented9"] + pools["probe_train"] + pools["extra89"]
    )
    sentinels = [213, 242, 595]

    def tokens(q, target):
        a = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        x = prefix[q] + a
        assert len(x) <= g["sequence_budget"] and a and x[len(prefix[q]) :] == a, q
        return x, [-100] * len(prefix[q]) + a

    def logloss(q, target):
        ids, labels = tokens(q, target)
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                labels=y,
                use_cache=False,
            ).loss
        assert torch.isfinite(loss).item(), q
        return loss

    def gold(stage):
        # Fixed target and fixed prefix at every checkpoint. No model-generated prefix is substituted.
        model.eval()
        chunk = []
        with torch.no_grad():
            for q in orig:
                if get(db, "gold", stage, q):
                    continue
                target = old_teachers[str(q)]
                row = dict(
                    stage=stage,
                    question_id=q,
                    teacher_sha256=digest(target.encode()),
                    mean_nll=logloss(q, target).item(),
                    n_tokens=len(tokens(q, target)[0]) - len(prefix[q]),
                )
                put(db, "gold", stage, q, row)
                chunk.append(row)
                if len(chunk) == 8:
                    emit("gold", chunk)
                    chunk = []
        if chunk:
            emit("gold", chunk)

    def predict(stage, ids, *, allow_history=True):
        FastLanguageModel.for_inference(model)
        model.eval()
        chunk = []
        with torch.inference_mode():
            for q in dict.fromkeys(ids):
                if get(db, "prediction", stage, q):
                    continue
                use = get(db, "reuse", stage, "validation")
                if allow_history and use and use["all_matched"] and (stage, q) in cache:
                    continue
                inp = torch.tensor([prefix[q]], device="cuda")
                predicted = model.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    use_cache=True,
                    max_new_tokens=g["max_new_tokens"],
                    do_sample=g["do_sample"],
                    repetition_penalty=g["repetition_penalty"],
                    pad_token_id=tok.eos_token_id,
                )[0, len(prefix[q]) :].tolist()
                answer = tok.decode(predicted, skip_special_tokens=True).strip()
                row = dict(
                    stage=stage,
                    question_id=q,
                    answer=answer,
                    answer_sha256=digest(answer.encode()),
                    prompt_sha256=digest(encoded(byid[q]["messages"])),
                    document_id=byid[q]["document_id"],
                    input_tokens=len(prefix[q]),
                    generated_tokens=len(predicted),
                    finish_reason="length"
                    if len(predicted) == g["max_new_tokens"]
                    and predicted[-1] != tok.eos_token_id
                    else "stop",
                    source="current_gpu",
                )
                put(db, "prediction", stage, q, row)
                chunk.append(row)
                if len(chunk) == 5:
                    emit("prediction", chunk)
                    chunk = []
            if chunk:
                emit("prediction", chunk)

    def check_replay(stage):
        predict(stage, sentinels, allow_history=False)
        matches = {
            str(q): get(db, "prediction", stage, q)["answer_sha256"] == cache[stage, q]
            for q in sentinels
        }
        rec = dict(stage=stage, matches=matches, all_matched=all(matches.values()))
        put(db, "reuse", stage, "validation", rec)
        emit("reuse", [rec])

    def attach():
        return FastLanguageModel.get_peft_model(
            model,
            r=hp["r"],
            lora_alpha=hp["alpha"],
            lora_dropout=hp["dropout"],
            target_modules=hp["target_modules"],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=seed,
        )

    def set_weights(path):
        config = json.loads((path / "adapter_config.json").read_text())
        assert (
            config["r"] == hp["r"]
            and config["lora_alpha"] == hp["alpha"]
            and set(config["target_modules"]) == set(hp["target_modules"])
        )
        weights = load_file(str(path / "adapter_model.safetensors"))
        loaded = set_peft_model_state_dict(model, weights, adapter_name="default")
        assert not loaded.unexpected_keys and not any(
            "lora_" in key for key in loaded.missing_keys
        )

    try:
        if phase == "base-gold" or phase == "base-all":
            stage = "p0"
            check_replay(stage)
            if phase == "base-gold":
                gold(stage)
                predict(stage, orig)
            else:
                predict(stage, full + diag + pools["general_dev"])
        elif external:
            model = attach()
            set_weights(external)
            stage = "history-e" + phase[-1]
            check_replay(stage)
            gold(stage)
            predict(stage, orig + diag + pools["general_dev"])
        else:
            sets = {
                "original47": pools["clean47"],
                "corrected47": pools["clean47"],
                "scope47": pools["clean47"],
                "corrected56": pools["clean47"] + pools["augmented9"],
                "expanded180": full,
                "low180": full,
            }
            selected = sets[phase]
            rate = 5e-5 if phase == "low180" else hp["lr"]
            targets = {"original47": old_teachers, "scope47": scoped_teachers}.get(
                phase, teachers
            )
            model = attach()
            n = (len(selected) + hp["accumulation"] - 1) // hp["accumulation"]
            steps = sorted({12, n})

            def check_path(step):
                return out / f"{phase}-step{step:02d}"

            if not check_path(n).is_dir():
                FastLanguageModel.for_training(model)
                model.train()
                params = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(params, lr=rate, weight_decay=0)
                order = selected.copy()
                random.Random(seed + 1).shuffle(order)
                count = 0
                for off in range(0, len(order), hp["accumulation"]):
                    group = order[off : off + hp["accumulation"]]
                    opt.zero_grad(set_to_none=True)
                    losses = []
                    for q in group:
                        target = targets[str(q)]
                        loss = logloss(q, target)
                        (loss / len(group)).backward()
                        losses.append(loss.item())
                        count += len(tokens(q, target)[0]) - len(prefix[q])
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    opt.step()
                    step = off // hp["accumulation"] + 1
                    rec = dict(
                        stage=phase,
                        step=step,
                        example_ids=group,
                        loss=sum(losses) / len(losses),
                        cumulative_target_tokens=count,
                        learning_rate=rate,
                    )
                    put(db, "loss", phase, step, rec)
                    emit("loss", [rec])
                    if step in steps:
                        p = check_path(step)
                        tmp = Path(tempfile.mkdtemp(prefix=p.name + "-tmp-", dir=out))
                        model.save_pretrained(tmp)
                        tok.save_pretrained(tmp)
                        h = hash_file(tmp / "adapter_model.safetensors")
                        if p.exists():
                            if hash_file(p / "adapter_model.safetensors") != h:
                                raise RuntimeError(
                                    "Restart produced different adapter weights: "
                                    + p.name
                                )
                            shutil.rmtree(tmp)
                        else:
                            tmp.rename(p)
                        rec = dict(
                            stage=phase,
                            step=step,
                            weight_sha256=h,
                            learning_rate=rate,
                            examples_seen=off + len(group),
                            supervised_tokens_seen=count,
                        )
                        put(db, "checkpoint", phase, step, rec)
                        emit("checkpoint", [rec])
                del opt, loss
                gc.collect()
                torch.cuda.empty_cache()
            for step in steps:
                set_weights(check_path(step))
                stage = f"{phase}-step{step:02d}"
                # Diagnostic response grading is kept separate from independent disclosure evaluation.
                gold(stage)
                eval_ids = diag + orig
                if phase in ("expanded180", "low180") and step == n:
                    eval_ids += pools["general_dev"]
                predict(stage, eval_ids)
    finally:
        db.close()
        export(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "phase",
        choices=[
            "base-gold",
            "history-1",
            "history-2",
            "base-all",
            "original47",
            "corrected47",
            "corrected56",
            "expanded180",
            "low180",
            "scope47",
        ],
    )
    args = parser.parse_args()
    run(args.work, args.phase)
