"""문맥 조립 실험. 계획과 채택 규칙은 report.md.

사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/context-assembly/run_context.py \
    --retrieval <검색 결과 jsonl(R1_R2)> --tokenizer <qwen3-14b tokenizer.json> [--out 폴더]
- 모델은 호출하지 않는다. 입력을 조립해 토큰 수를 맞추고, 근거 수치가 최종 입력에 남았는지만 센다.
- 참고 답변은 근거 수치를 뽑는 데만 쓰고(채점), 조립 로직에는 넘기지 않는다.
"""
import argparse
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
PREPARED = ROOT / "data" / "prepared"
LIMIT = 1792
# 튜터 student-fastapi app.py(vLLM 모드)의 시스템 지시. 1~3차 실험과 같다
SYSTEM = ("주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, "
          "본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요.")
RUNS = {"C0": 1, "C1": 2, "C2": 3, "GOLD": None}
NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{3,}")


def chat(user: str) -> str:  # Qwen 채팅 템플릿(enable_thinking=False)과 같은 모양으로 토큰을 센다
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def user_msg(blocks: list[str], question: str) -> str:
    return "검색 문서:\n" + "\n\n".join(blocks) + f"\n\n질문: {question}"


def assemble(tk, passages, question):
    """passages: [(머리줄, 본문)]. 지문 예산을 개수만큼 나눠 각 본문을 앞에서부터 남긴다."""
    heads = [f"[문서 {i}] {h}\n" for i, (h, _) in enumerate(passages, 1)]
    fixed = len(tk.encode(chat(user_msg(heads, question))).ids)
    budget = LIMIT - fixed
    assert budget > 0, "질문과 틀만으로 한도 초과"
    share = budget // len(passages)
    blocks = []
    for head, (_, text) in zip(heads, passages):
        ids = tk.encode(text, add_special_tokens=False).ids
        blocks.append(head + tk.decode(ids[:share]))
    user = user_msg(blocks, question)
    n = len(tk.encode(chat(user)).ids)
    while n > LIMIT:  # 디코드 후 다시 셀 때 경계 토큰이 달라질 수 있어 넘치면 마지막 지문을 조금 더 자른다
        last = tk.encode(blocks[-1], add_special_tokens=False).ids
        blocks[-1] = tk.decode(last[:-(n - LIMIT) - 2])
        user = user_msg(blocks, question)
        n = len(tk.encode(chat(user)).ids)
    return user, n


def evidence_numbers(ref_answer: str, gold_text: str) -> set[str]:
    return {x for x in NUM.findall(ref_answer) if x in gold_text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "base-run" / "exp_context")
    args = ap.parse_args()
    tk = Tokenizer.from_file(str(args.tokenizer))

    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    qs = {r["question_id"]: r for r in map(json.loads, (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    ret = [json.loads(l) for l in args.retrieval.read_text(encoding="utf-8").splitlines()]
    assert len(ret) == len(qs)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for run, k in RUNS.items():
        target = args.out / f"{run}.jsonl"
        assert not target.exists(), f"{target} 이미 있음(실행 기록은 덮어쓰지 않음)"
        n_ev = full = gold_in = 0
        frac_sum = 0.0
        max_tok = 0
        with target.open("w", encoding="utf-8") as f:
            for r in ret:
                q = qs[r["question_id"]]
                gold = docs[r["gold"]]
                ids = [r["gold"]] if k is None else r["top"][:k]
                user, n = assemble(tk, [(head(docs[i]), docs[i]["text"]) for i in ids], q["question"])
                max_tok = max(max_tok, n)
                refs = q["reference_answers"]
                ref = refs[0]["answer"] if isinstance(refs, list) else str(refs)
                ev = evidence_numbers(ref, gold["text"])
                kept = {x for x in ev if x in user}
                in_ctx = r["gold"] in ids
                gold_in += in_ctx
                if ev:
                    n_ev += 1
                    full += kept == ev
                    frac_sum += len(kept) / len(ev)
                f.write(json.dumps({"question_id": r["question_id"], "passages": ids, "tokens": n, "gold_in_context": in_ctx,
                                    "evidence": sorted(ev), "kept": sorted(kept)}, ensure_ascii=False) + "\n")
        summary[run] = {"passages": k or "gold", "n_questions": len(ret), "n_with_evidence": n_ev,
                        "evidence_all_kept": round(full / n_ev, 4), "evidence_kept_mean": round(frac_sum / n_ev, 4),
                        "gold_in_context": round(gold_in / len(ret), 4), "max_input_tokens": max_tok}
        assert max_tok <= LIMIT
        print(run, json.dumps(summary[run], ensure_ascii=False))
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
