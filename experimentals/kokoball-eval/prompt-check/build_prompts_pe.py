"""④ 프롬프트 실험: 개발 40문항 + 개발 2세트(정답 지문 그대로 1,792토큰 이하) × P0(현재 지시)·P1(새 지시). 계획은 report.md.
question_id: P0 = 800000+원래 ID, P1 = 900000+원래 ID. 사용자 메시지는 1차(run_dev.load_items)와 같은 `문서 제목/본문/질문` 틀.
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/prompt-check/build_prompts_pe.py --tokenizer <tokenizer.json> → base-run/exp_prompt/prompts_pe.jsonl"""
import argparse
import ast
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "base-run"))
from run_dev import GEN, SYSTEM as P0  # 1~3차·RAG 실험과 같은 지시와 생성 설정

P1 = P0 + (" 질문이 여러 항목(각 기간, 각 항목, 증감액과 증감률 등)을 물으면 하나도 빠뜨리지 말고 모두 답하세요."
           " 계산이 필요하면 문서의 숫자로 계산하고, 사용한 숫자와 계산 결과를 함께 쓰세요."
           " 설명은 줄이고 핵심 수치와 결론 위주로 짧게 답하세요.")
PREPARED = ROOT / "findart-qa" / "data" / "prepared"
OUT = ROOT / "base-run" / "exp_prompt" / "prompts_pe.jsonl"
LIMIT = 1792


def chat(system, user):  # Qwen 채팅 템플릿(enable_thinking=False) 모양으로 센다(run_context.chat과 같은 틀)
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT, help="재현 확인용으로 다른 곳에 만들 때")
    a = ap.parse_args()
    out_path = a.out
    assert not out_path.exists(), f"{out_path} 이미 있음"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(str(a.tokenizer))
    docs = {d["document_id"]: d["text"] for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = {r["question_id"]: r for r in map(json.loads, (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    dev40 = json.loads((ROOT / "docs" / "개발문항-40-목록.json").read_text(encoding="utf-8"))["question_ids"]
    dev2 = json.loads((ROOT / "docs" / "개발문항-2세트-목록.json").read_text(encoding="utf-8"))["question_ids"]
    out, skipped = [], []
    for src, qids in (("dev40", dev40), ("dev2", dev2)):
        for qid in sorted(qids):
            r = rows[qid]
            doc_ids = r["expected_document_ids"]
            doc_ids = ast.literal_eval(doc_ids) if isinstance(doc_ids, str) else doc_ids
            title = f"{r['company']} {r['doc_type']}"
            user = f"문서 제목: {title}\n\n본문:\n" + "\n".join(docs[i] for i in doc_ids) + f"\n\n질문: {r['question']}"
            n1 = len(tk.encode(chat(P1, user)).ids)  # 긴 지시(P1) 기준으로 한도를 본다 → 두 지시 모두 같은 문항
            if n1 > LIMIT:
                assert src == "dev2", f"개발 40문항 {qid}가 한도 초과"
                skipped.append(qid)
                continue
            for name, base, system in (("P0", 800000, P0), ("P1", 900000, P1)):
                out.append({"question_id": base + qid, "setting": name, "source": src, "orig_question_id": qid, "company": r["company"],
                            "doc_type": r["doc_type"], "doc_title": title, "expected_document_ids": doc_ids, "user": user,
                            "tokens": len(tk.encode(chat(system, user)).ids), "system": system, "generation": GEN})
    with out_path.open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    n = len(out) // 2
    print(f"문항 {n}개(개발 40 + 2세트 {n - 40}개, 2세트 한도 초과로 제외 {len(skipped)}개) × P0·P1 = {len(out)}개, 최대 입력 {max(o['tokens'] for o in out)}")


if __name__ == "__main__":
    main()
