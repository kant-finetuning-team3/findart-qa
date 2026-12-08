"""Exp 2 최종 학습셋(sft_train_v2.jsonl) 패키징 + colab_sft_exp2_l4.ipynb 생성 및 검증."""
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from tokenizers import Tokenizer

REPO = Path(r"C:\KANT_LLM\3.LLM_Project\kant_project_4\findart-qa")
PREP = REPO / "data" / "prepared"
SFT_DIR = REPO / "experimentals" / "kokoball-eval" / "sft-data-prep"
EXP1_DIR = REPO / "experimentals" / "kokoball-eval" / "sft-exp1"
EXP2_DIR = REPO / "experimentals" / "kokoball-eval" / "sft-exp2"
REF_OUT = Path(r"C:\Users\rkdwl\.gemini\antigravity\brain\35efc642-3ef0-419c-b272-b6b5844199d8\scratch\exp2_buf51\refine\outputs\ref_buf_00.json")
TK_PATH = Path(r"C:\Users\rkdwl\.cache\huggingface\hub\models--Qwen--Qwen3-14B\snapshots\40c069824f4251a91eefaf281ebe4c544efd3e18\tokenizer.json")


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w가-힣]+", " ", q.lower())).strip()


def has_table(ctx: str) -> bool:
    return ("|---" in ctx) or ("| ---" in ctx) or ("|:" in ctx)


def main() -> None:
    tk = Tokenizer.from_file(str(TK_PATH))
    v1_prompt = json.loads((REPO / "configs" / "sft-baseline" / "v1.json").read_text(encoding="utf-8"))["prompt"]
    docs = {d["document_id"]: d["text"] for d in map(json.loads, (PREP / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    qa_train = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    qa_test = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_test_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    buf_rv = {r["question_id"]: r["result"] for r in json.loads((EXP2_DIR / "buf_2k4k_51_reviews.json").read_text(encoding="utf-8"))["rows"]}

    base_rows = [json.loads(l) for l in (EXP2_DIR / "train_251_upgraded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    buf_refined = [r for r in json.loads(REF_OUT.read_text(encoding="utf-8")) if not r["drop"]]

    extra_rows = []
    for r in buf_refined:
        qid = r["question_id"]
        raw = qa_train[qid]
        ctx = docs[raw["expected_document_ids"][0]]
        user = v1_prompt["user_template"].format(company=raw["company"], doc_type=raw["doc_type"], context=ctx, question=raw["question"])
        extra_rows.append({
            "question_id": qid,
            "source": "buffer_2k4k_refined",
            "errors": buf_rv[qid].get("errors", []),
            "messages": [
                {"role": "system", "content": v1_prompt["system_prompt"]},
                {"role": "user", "content": user},
                {"role": "assistant", "content": r["gold_answer"].strip()},
            ],
        })

    all_rows = sorted(base_rows + extra_rows, key=lambda r: r["question_id"])
    qids = [r["question_id"] for r in all_rows]
    assert len(qids) == len(set(qids)) == 267

    # 3중 누수 검증
    sft_dev_ids = set(json.loads((SFT_DIR / "sft_dev_100_ids.json").read_text(encoding="utf-8")))
    dev120 = set(json.loads((SFT_DIR / "dev_120_ids.json").read_text(encoding="utf-8")))
    cal_ids = set(json.loads((REPO / "configs" / "evaluation" / "v1" / "sets" / "calibration.json").read_text(encoding="utf-8")))
    banned = {**{q: qa_test[q] for q in qa_test}, **{q: qa_train[q] for q in (sft_dev_ids | dev120 | cal_ids)}}

    assert {d for q in qids for d in qa_train[q]["expected_document_ids"]}.isdisjoint(
        {d for r in banned.values() for d in r["expected_document_ids"]}
    )
    assert {qa_train[q]["source_doc_id"] for q in qids}.isdisjoint({r["source_doc_id"] for r in banned.values()})
    assert {norm_q(qa_train[q]["question"]) for q in qids}.isdisjoint({norm_q(r["question"]) for r in banned.values()})

    buckets, companies = Counter(), Counter()
    max_ans, max_tot, tbl_cnt, ann_cnt = 0, 0, 0, 0
    for r in all_rows:
        qid = r["question_id"]
        raw = qa_train[qid]
        ctx = docs[raw["expected_document_ids"][0]]
        sys_c, usr_c, ast_c = r["messages"][0]["content"], r["messages"][1]["content"], r["messages"][2]["content"]
        p_tok = len(tk.encode(f"<|im_start|>system\n{sys_c}<|im_end|>\n<|im_start|>user\n{usr_c}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).ids)
        a_tok = len(tk.encode(ast_c + "<|im_end|>\n", add_special_tokens=False).ids)
        assert a_tok <= 850 and (p_tok + a_tok) <= 8192
        max_ans = max(max_ans, a_tok)
        max_tot = max(max_tot, p_tok + a_tok)
        b = "<=2k" if p_tok <= 2048 else ("2k-4k" if p_tok <= 4096 else ">4k")
        buckets[b] += 1
        companies[raw["company"]] += 1
        tbl_cnt += int(has_table(ctx))
        ann_cnt += int(raw["doc_type"] == "사업보고서")

    out_jsonl = EXP2_DIR / "sft_train_v2.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    v2_sha = sha256(out_jsonl.read_bytes()).hexdigest()
    err_total = sum(r["source"] != "normal_p0" for r in all_rows)
    meta = {
        "total": len(all_rows),
        "error_refined_v1": 163,
        "buffer_2k4k_refined": len(extra_rows),
        "normal_p0": 88,
        "error_ratio": round(err_total / len(all_rows), 3),
        "buckets": dict(buckets),
        "companies": dict(companies.most_common()),
        "table_ratio": round(tbl_cnt / len(all_rows), 3),
        "annual_report_ratio": round(ann_cnt / len(all_rows), 3),
        "max_ans_tokens": max_ans,
        "max_total_tokens": max_tot,
        "sha256": v2_sha,
    }
    (EXP2_DIR / "sft_train_v2_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Exp 2 원스톱 Colab 노트북 생성 (colab_sft_exp1_l4.ipynb 기반)
    nb = json.loads((EXP1_DIR / "colab_sft_exp1_l4.ipynb").read_text(encoding="utf-8"))
    nb["cells"][0]["source"] = [
        "# SFT Exp 2 (`2 epoch`, `lora_dropout=0.05`) — L4 학습 + `SFT Dev 100` 평가 추론\n",
        "\n",
        f"Exp 1 분석(`Ep2 53%` > `Ep3 50%`)을 반영해 **`sft_train_v2.jsonl` (`{len(all_rows)}`건 = 산식·불렛 보강 `{err_total}`오답 + 정상 `88`)** 으로 `2 epoch` 학습하고, `SFT Dev 100`에 동일 조건(`P0 + greedy`)으로 추론합니다.\n",
        "\n",
        "- **실행 전 준비**: `sft_train_v2.jsonl` 파일을 Colab `/content/` 또는 Google Drive `/content/drive/MyDrive/findart_sft_exp2_v1/`에 올려 두세요 (`SHA-256` 자동 검증).\n",
        "- **시작 방법**: 런타임 유형 **`L4 GPU`** 확인 → 맨 마지막 셀 `# results = run_exp1_pipeline()` 의 **`#` 주석 해제** 후 전체 실행."
    ]
    c1 = "".join(nb["cells"][1]["source"])
    c1 = c1.replace('Path("/content/drive/MyDrive/findart_sft_exp1_v1")', 'Path("/content/drive/MyDrive/findart_sft_exp2_v1")')
    c1 = c1.replace('Path("sft_exp1_out")', 'Path("sft_exp2_out")')
    c1 = c1.replace('TRAIN_FILENAME = "sft_train_v1.jsonl"', 'TRAIN_FILENAME = "sft_train_v2.jsonl"')
    c1 = re.sub(r'TRAIN_SHA256 = [^\n]+', f'TRAIN_SHA256 = {v2_sha!r}', c1)
    c1 = c1.replace('"run": "kokoball_sft_exp1_v1"', '"run": "kokoball_sft_exp2_v1"')
    c1 = c1.replace('"lora_dropout": 0,', '"lora_dropout": 0.05,')
    c1 = c1.replace('"num_train_epochs": 3,', '"num_train_epochs": 2,')
    nb["cells"][1]["source"] = c1.splitlines(keepends=True)

    c6 = "".join(nb["cells"][6]["source"]).replace("exp1_dev100_predictions.jsonl", "exp2_dev100_predictions.jsonl")
    nb["cells"][6]["source"] = c6.splitlines(keepends=True)

    out_nb = EXP2_DIR / "colab_sft_exp2_l4.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 노트북 검증
    nb_read = json.loads(out_nb.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb_read["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7
    for src in code_cells:
        ast.parse(src)
    ns = {}
    exec(code_cells[0], ns)
    exec(code_cells[2], ns)
    assert ns["TRAIN_SHA256"] == v2_sha
    assert ns["LORA_CFG"]["lora_dropout"] == 0.05 and ns["TRAIN_CFG"]["num_train_epochs"] == 2
    assert len(ns["SFT_DEV_100_IDS"]) == 100

    print("EXP2_PACKAGED:", json.dumps(meta, ensure_ascii=False))
    print("EXP2_NOTEBOOK_VERIFIED: 7 code_cells AST OK, dropout=0.05, epochs=2, sha match")


if __name__ == "__main__":
    main()
