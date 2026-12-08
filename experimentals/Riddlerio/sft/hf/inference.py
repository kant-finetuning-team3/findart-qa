"""FinDart QA 최종 어댑터(minedit_think) 추론: 생각은 어댑터를 끈 기본 모델, 답은 어댑터.

왜 2단계인가: 학습 데이터는 "기본 모델(P0)이 쓴 생각(손실 제외) + 모범답안(손실 포함)"이다.
어댑터를 켠 채 thinking on으로 한 번에 생성하면 어댑터가 생각을 건너뛰어(약 3토큰) 학습 형식과 어긋나고 점수가 재현되지 않는다.
그래서 학습 때와 똑같이 ① 어댑터를 끄고 생각(≤512토큰) → ② 어댑터를 켜고 답(≤1024토큰)으로 생성한다. greedy.

사용:
    from inference import load, answer
    model, tok = load("<HF_ID>/<repo>")
    print(answer(model, tok, company="삼성전자", doc_type="사업보고서", context="...", question="...")["answer"])
"""
import time

BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
BASE_REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
SYSTEM_PROMPT = "주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, 본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요."
USER_TEMPLATE = "문서 제목: {company} {doc_type}\n\n본문:\n{context}\n\n질문: {question}"
MAX_SEQ_LENGTH, THINK_MAX, MAX_NEW_TOKENS = 8192, 512, 1024


def load(repo_id, token=None):
    """팀 기준선 v1 모델(4bit NF4, bf16)에 어댑터를 얹는다."""
    import torch
    from peft import PeftModel
    from unsloth import FastLanguageModel

    torch.manual_seed(42)
    model, tok = FastLanguageModel.from_pretrained(model_name=BASE_MODEL, revision=BASE_REVISION, max_seq_length=MAX_SEQ_LENGTH,
                                                   dtype=torch.bfloat16, load_in_4bit=True)
    model = PeftModel.from_pretrained(model, repo_id, token=token)
    FastLanguageModel.for_inference(model)
    return model, tok


def answer(model, tok, company, doc_type, context, question):
    import torch

    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(company=company, doc_type=doc_type, context=context, question=question)}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    x = tok(text, return_tensors="pt").to(model.device)
    n_in = x["input_ids"].shape[-1]
    assert n_in <= MAX_SEQ_LENGTH - MAX_NEW_TOKENS - THINK_MAX, f"입력이 너무 김: {n_in}토큰"
    end = tok.convert_tokens_to_ids("</think>")
    close = tok("\n</think>\n\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        with model.disable_adapter():   # ① 생각 = 기본 모델
            a = model.generate(**x, max_new_tokens=THINK_MAX, do_sample=False, eos_token_id=[end, tok.eos_token_id],
                               pad_token_id=tok.eos_token_id)[0]
        closed = bool((a[n_in:] == end).any())
        seq = a if closed else torch.cat([a, close[0]])   # 예산 안에 못 끝낸 생각은 닫는다
        b = model.generate(input_ids=seq[None], attention_mask=torch.ones_like(seq[None]), max_new_tokens=MAX_NEW_TOKENS,
                           do_sample=False, pad_token_id=tok.eos_token_id)[0]   # ② 답 = 어댑터
    ans = b[len(seq):]
    return {"answer": tok.decode(ans, skip_special_tokens=True).strip(), "think": tok.decode(a[n_in:], skip_special_tokens=True).strip(),
            "think_tokens": len(a) - n_in, "think_closed": closed, "answer_tokens": len(ans),
            "finish_reason": "length" if len(ans) >= MAX_NEW_TOKENS else "stop", "elapsed_sec": round(time.perf_counter() - t0, 3)}
