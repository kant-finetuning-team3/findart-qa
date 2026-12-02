"""청크 단위 검색 + 문맥 조립 실험(CH400, CH800). 계획은 report.md "추가 실험 계획".

사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/context-assembly/run_chunk.py \
    --size 400 --tokenizer <qwen3-14b tokenizer.json> [--out 폴더]
- 모델은 호출하지 않는다. 검색된 청크를 순위대로 1,792토큰 한도까지 채우고, 근거 수치가 남았는지 센다.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_context import LIMIT, chat, evidence_numbers, user_msg  # C0와 같은 틀·한도·근거 수치 정의
from run_retrieval import bigram, expected_id  # R3와 같은 토큰화

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
POOL = 20
MARGIN = 8  # 토큰을 따로 세어 더할 때 경계에서 생기는 차이를 흡수하는 여유
SEP = re.compile(r"^\|[\s\-:|]+\|?\s*$")


def chunk_text(text: str, ntok, size: int) -> list[str]:
    """줄 단위로 size 토큰 이하가 되게 나눈다. 표 중간에서 나뉘면 표 머리글(열 제목+구분선)과 최근 소제목을 다시 붙인다."""
    chunks, cur, cur_tok = [], [], 0
    heading, header, prev_table = None, [], False
    for line in text.split("\n"):
        is_table = line.startswith("|")
        if is_table and not prev_table:
            header = [line]
        elif is_table and len(header) == 1 and SEP.match(line):
            header.append(line)
        elif not is_table:
            header = []
        t = ntok(line) + 1
        if cur and cur_tok + t > size:
            chunks.append("\n".join(cur))
            prefix = ([heading] if heading else []) + (header if is_table and line not in header else [])
            cur, cur_tok = list(prefix), sum(ntok(p) + 1 for p in prefix)
        cur.append(line)
        cur_tok += t
        if line.startswith("#") or (line.startswith("**") and line.rstrip().endswith("**")) or re.match(r"^\(\d+\)|^[가-하]\.\s", line):
            heading = line
        prev_table = is_table
    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if c.strip()]


_t = chunk_text("## 제목\n| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |", lambda s: len(s), 20)
assert all(c.startswith("## 제목") for c in _t[1:]) and "| a | b |" in _t[-1], _t  # 자가 점검: 머리글이 다시 붙는다


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "base-run" / "exp_context")
    args = ap.parse_args()
    tk = Tokenizer.from_file(str(args.tokenizer))
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)
    run = f"CH{args.size}"
    target = args.out / f"{run}.jsonl"
    assert not target.exists(), f"{target} 이미 있음(실행 기록은 덮어쓰지 않음)"

    docs = {d["document_id"]: d for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    chunk_docs = []
    for did, d in docs.items():
        for i, c in enumerate(chunk_text(d["text"], ntok, args.size)):
            chunk_docs.append(Document(page_content=f"{head(d)}\n{c}", metadata={"document_id": did, "chunk": i, "body": c, "head": head(d), "tok": ntok(c)}))
    retriever = BM25Retriever.from_documents(chunk_docs, k=POOL, preprocess_func=bigram)

    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    n_ev = full = gold_in = 0
    frac = 0.0
    max_tok = 0
    args.out.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for r in rows:
            q = r["question"]
            blocks, used = [], []
            total = len(tk.encode(chat(user_msg([], q))).ids) + MARGIN  # 틀+질문. 청크 토큰은 미리 센 값을 더한다(속도)
            for d in retriever.invoke(q):
                block_head = f"[문서 {len(blocks) + 1}] {d.metadata['head']}\n"
                cost = ntok(block_head) + d.metadata["tok"] + 2  # +2: 블록 사이 빈 줄
                if total + cost <= LIMIT:
                    blocks.append(block_head + d.metadata["body"])
                    used.append([d.metadata["document_id"], d.metadata["chunk"]])
                    total += cost
            assert blocks, f"{r['question_id']}: 청크 하나도 한도 안에 안 들어감"  # 청크가 한도보다 작아서 생기지 않아야 함
            user = user_msg(blocks, q)
            n = len(tk.encode(chat(user)).ids)
            while n > LIMIT:  # 따로 센 합과 실제 값이 다를 때만: 마지막 청크를 뺀다
                blocks.pop()
                used.pop()
                user = user_msg(blocks, q)
                n = len(tk.encode(chat(user)).ids)
            max_tok = max(max_tok, n)
            gold = expected_id(r)
            refs = r["reference_answers"]
            ev = evidence_numbers(refs[0]["answer"] if isinstance(refs, list) else str(refs), docs[gold]["text"])
            kept = {x for x in ev if x in user}
            in_ctx = any(u[0] == gold for u in used)
            gold_in += in_ctx
            if ev:
                n_ev += 1
                full += kept == ev
                frac += len(kept) / len(ev)
            f.write(json.dumps({"question_id": r["question_id"], "chunks": used, "tokens": n, "gold_in_context": in_ctx,
                                "evidence": sorted(ev), "kept": sorted(kept)}, ensure_ascii=False) + "\n")
    summary = {"run": run, "chunk_size": args.size, "n_chunks": len(chunk_docs), "n_questions": len(rows), "n_with_evidence": n_ev,
               "evidence_all_kept": round(full / n_ev, 4), "evidence_kept_mean": round(frac / n_ev, 4),
               "gold_in_context": round(gold_in / len(rows), 4), "max_input_tokens": max_tok}
    assert max_tok <= LIMIT
    (args.out / f"{run}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
