"""GPU 단계: 기준선 v1 모델 로드, P0 생성(팀 oracle 예측 형식), QLoRA 학습. Colab L4에서 실행한다."""
import json
import os
import time

from src.baseline import build_oracle_messages
from src.evaluation import text_hash

from experimentals.Riddlerio.sft.dataset import read_jsonl


def load_model(baseline, max_seq_length, adapter_path=None):
    """v1 고정 모델(4bit NF4, bfloat16). adapter_path가 있으면 학습한 LoRA를 얹는다."""
    import torch
    from unsloth import FastLanguageModel

    torch.manual_seed(baseline["generation"]["seed_base"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"], revision=baseline["revision"],
        max_seq_length=max_seq_length, dtype=torch.bfloat16, load_in_4bit=True)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))
    return model, tokenizer


def prompt_text(tokenizer, messages, baseline):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=baseline["generation"]["thinking"])


def generate(model, tokenizer, corpus, baseline, ids, out_path, run):
    """ids를 P0 + greedy로 생성해 팀 채점기 oracle 형식으로 이어쓴다. 끊겨도 다시 실행하면 이어서 한다."""
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    gen = baseline["generation"]
    done = {r["question_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8", newline="\n") as f:
        for k, q in enumerate(ids, 1):
            if q in done:
                continue
            qa = corpus.qa[q]
            doc = qa["expected_document_ids"][0]
            inputs = tokenizer(prompt_text(tokenizer, build_oracle_messages(qa, corpus.docs, baseline), baseline),
                               return_tensors="pt").to(model.device)
            n_in = inputs["input_ids"].shape[-1]
            assert n_in <= gen["sequence_budget"] - gen["max_new_tokens"], f"입력 초과 {q}"
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=gen["max_new_tokens"], do_sample=False,
                                     repetition_penalty=gen["repetition_penalty"], pad_token_id=tokenizer.eos_token_id)
            new = out[0][n_in:]
            answer = tokenizer.decode(new, skip_special_tokens=True).strip()
            f.write(json.dumps({
                "question_id": q, "question": qa["question"], "run": run, "prompt_id": baseline["prompt_id"],
                "status": "ok" if answer else "empty", "answer": answer, "answer_sha256": text_hash(answer),
                "document_ids": [doc], "context_sha256": text_hash(corpus.docs[doc]["text"]),
                "input_tokens": n_in, "generated_tokens": len(new), "max_new_tokens": gen["max_new_tokens"],
                "finish_reason": "length" if len(new) >= gen["max_new_tokens"] else "stop",
                "elapsed_sec": round(time.perf_counter() - t0, 3)}, ensure_ascii=False) + "\n")
            f.flush()
            if k % 20 == 0:
                print(f"[{k}/{len(ids)}] qid={q} out={len(new)}")
    wanted = set(ids)  # 이전 실행 파일을 재사용할 때 이번 ids 밖의 문항이 섞이지 않게
    return [r for r in read_jsonl(out_path) if r["question_id"] in wanted]


def train(model, tokenizer, baseline, cfg, sft_rows, adapter_dir):
    """QLoRA. 학습 문장 = 평가와 같은 프롬프트(add_generation_prompt) + 정답 + <|im_end|>, 손실은 답변 부분만."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    lora, t = cfg["lora"], cfg["train"]
    # Unsloth 2026.11.13은 packing을 기본으로 켜고(_default_packing_env_on, 기본 "1"), 묶인 행 수에 맞춰
    # grad_accum을 다시 고른다(_default_packing_batch: omission 66행 → 21묶음, accum 8 → 2, 22 step).
    # 팀 Lock(batch 1)·설정값을 그대로 쓰려고 환경변수와 SFTConfig 양쪽에서 끈다.
    os.environ["UNSLOTH_DEFAULT_PACKING"] = "0"
    model = FastLanguageModel.get_peft_model(
        model, r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], bias="none",
        use_gradient_checkpointing="unsloth", random_state=t["seed"])
    texts = [prompt_text(tokenizer, r["messages"][:-1], baseline) + r["messages"][-1]["content"] + "<|im_end|>\n"
             for r in sft_rows]
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=Dataset.from_dict({"text": texts}),
        args=SFTConfig(dataset_text_field="text", max_seq_length=t["max_seq_length"], packing=False,
                       per_device_train_batch_size=t["batch_size"], gradient_accumulation_steps=t["grad_accum"],
                       num_train_epochs=t["epochs"], learning_rate=t["learning_rate"], warmup_ratio=t["warmup_ratio"],
                       weight_decay=t["weight_decay"], lr_scheduler_type=t["lr_scheduler"], optim=t["optim"],
                       bf16=True, logging_steps=1, seed=t["seed"], output_dir=str(adapter_dir / "checkpoints"),
                       save_strategy="no", report_to="none"))
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    # 1차 실행(omission)에서 66행이 21개로 묶이고 accumulation 8이 2로 바뀌어 학습됐다. 설정과 다르면 학습 전에 멈춘다.
    actual = {"examples": len(trainer.train_dataset), "batch_size": trainer.args.per_device_train_batch_size,
              "grad_accum": trainer.args.gradient_accumulation_steps, "epochs": trainer.args.num_train_epochs}
    expected = {"examples": len(texts), "batch_size": t["batch_size"], "grad_accum": t["grad_accum"], "epochs": t["epochs"]}
    if actual != expected:
        raise RuntimeError(f"학습 설정이 설정 파일과 다름: 실제 {actual} / 설정 {expected}")
    stats = trainer.train()
    batches = -(-len(texts) // t["batch_size"])
    expected_steps = max(-(-batches // t["grad_accum"]), 1) * t["epochs"]
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (adapter_dir / "train_log.json").write_text(json.dumps(
        {"actual": {**actual, "global_step": trainer.state.global_step}, "expected_steps": expected_steps,
         "log_history": trainer.state.log_history}, indent=1), encoding="utf-8")
    if trainer.state.global_step != expected_steps:  # 학습 중에 바뀐 경우도 잡는다(어댑터는 저장해 둠)
        raise RuntimeError(f"업데이트 횟수 {trainer.state.global_step} ≠ 예상 {expected_steps}. train_log.json 확인")
    return stats
