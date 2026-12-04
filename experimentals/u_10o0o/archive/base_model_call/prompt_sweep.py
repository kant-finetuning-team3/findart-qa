"""Run the personal FinDart prompt comparison in the loaded Colab kernel."""

import base64
import hashlib
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

import torch


def predict(model, tokenizer, question, context, system_prompt, settings):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"공시 지문\n{context}\n\n질문\n{question}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=settings["thinking"]
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_length = inputs["input_ids"].shape[-1]
    budget = min(settings["max_new_tokens"], settings["sequence_budget"] - input_length)
    result = {"input_tokens": input_length, "budget": budget}
    if budget <= 0:
        return dict(result, status="over_budget")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=budget,
            do_sample=settings["do_sample"],
            temperature=settings["temperature"],
            top_p=settings["top_p"],
            top_k=settings["top_k"],
        )
    new_ids = output[0, input_length:].tolist()
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    eos = model.generation_config.eos_token_id
    stop_tokens = eos if isinstance(eos, (list, tuple)) else [eos]
    capped = len(new_ids) == budget and new_ids[-1] not in stop_tokens
    return dict(result, status="ok" if answer else "empty", generated_tokens=len(new_ids),
                at_limit=capped, answer=answer)


def run_sweep(config, model, tokenizer, dev, get_context, jobs, on_row=None):
    """Each job is a (split, prompt) pair. Resume only matching completed rows."""
    gpu = torch.cuda.get_device_name(model.device)
    if "L4" not in gpu or not model.is_loaded_in_4bit or config["settings"]["thinking"]:
        raise ValueError(f"이 실험의 L4·4비트·non-thinking 조건을 확인하세요. GPU {gpu}")
    observed_revision = getattr(model.config, "_commit_hash", None)
    if observed_revision and observed_revision != config["revision"]:
        raise ValueError(f"로드된 모델 리비전이 다릅니다. {observed_revision}")
    by_id = {row["question_id"]: row for row in dev}
    root = Path("/content/findart_runs") / config["study"]
    root.mkdir(exist_ok=True, parents=True)
    for split, arm in jobs:
        tag = f"{split}_{arm}"
        run = root / tag
        run.mkdir(exist_ok=True)
        ids = config["sample"][split]
        settings = dict(model=config["model"], revision=config["revision"],
                        base_commit=config["base_commit"], gpu=gpu, model_commit=observed_revision,
                        system_prompt=config["prompts"][arm], question_ids=ids,
                        generation=config["settings"], run=tag)
        meta = run / "run_settings.json"
        if meta.exists():
            if json.loads(meta.read_text()) != settings:
                raise ValueError(f"기존 실행과 설정이 다릅니다. {run}")
        else:
            meta.write_text(json.dumps(settings, ensure_ascii=False, indent=2))
        path = run / "predictions.jsonl"
        completed = {}
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    completed[row["question_id"]] = row
        with path.open("a", encoding="utf-8") as stream:
            for qid in ids:
                qa = by_id[qid]
                ctx = get_context(qa)
                digest = hashlib.sha256(ctx.encode()).hexdigest()
                if qid in completed:
                    row = completed[qid]
                    if row["context_sha256"] != digest or row["question"] != qa["question"]:
                        raise ValueError(f"저장된 입력이 다릅니다. {tag} {qid}")
                else:
                    torch.manual_seed(config["settings"]["seed_base"] + qid)
                    prediction = predict(model, tokenizer, qa["question"], ctx,
                                         config["prompts"][arm], config["settings"])
                    row = dict(run=tag, question_id=qid, question=qa["question"],
                               document_ids=qa["expected_document_ids"], context_sha256=digest,
                               **prediction)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                if on_row:
                    on_row(row)
        print("F50_DONE", tag, len(ids), datetime.now(timezone.utc).isoformat(), flush=True)


def notebook_log(row):
    """Portable copy of each Colab row in its notebook output, including its complete answer."""
    payload = json.dumps(row, ensure_ascii=False).encode()
    encoded = base64.b64encode(zlib.compress(payload)).decode()
    print("F50_ROW", row["run"], row["question_id"], encoded, flush=True)
