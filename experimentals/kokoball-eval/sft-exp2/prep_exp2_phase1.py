"""Exp 2 1단계: 2k-4k 버퍼 51건 추출·미니 Colab 노트북 생성 + 기존 Train 251 산식/불렛 보강 배치 분할."""
import ast
import json
from pathlib import Path
import re
from tokenizers import Tokenizer

REPO = Path(r"C:\KANT_LLM\3.LLM_Project\kant_project_4\findart-qa")
PREP = REPO / "data" / "prepared"
SFT_DIR = REPO / "experimentals" / "kokoball-eval" / "sft-data-prep"
EXP1_DIR = REPO / "experimentals" / "kokoball-eval" / "sft-exp1"
EXP2_DIR = REPO / "experimentals" / "kokoball-eval" / "sft-exp2"
SCRATCH = Path(r"C:\Users\rkdwl\.gemini\antigravity\brain\35efc642-3ef0-419c-b272-b6b5844199d8\scratch\exp2_formula_50")
TK_PATH = Path(r"C:\Users\rkdwl\.cache\huggingface\hub\models--Qwen--Qwen3-14B\snapshots\40c069824f4251a91eefaf281ebe4c544efd3e18\tokenizer.json")


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w가-힣]+", " ", q.lower())).strip()


def chat_prompt(sys_p: str, user_p: str) -> str:
    return (
        f"<|im_start|>system\n{sys_p}<|im_end|>\n"
        f"<|im_start|>user\n{user_p}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main() -> None:
    EXP2_DIR.mkdir(parents=True, exist_ok=True)
    (SCRATCH / "batches").mkdir(parents=True, exist_ok=True)
    (SCRATCH / "outputs").mkdir(parents=True, exist_ok=True)

    tk = Tokenizer.from_file(str(TK_PATH))
    v1_prompt = json.loads((REPO / "configs" / "sft-baseline" / "v1.json").read_text(encoding="utf-8"))["prompt"]
    docs = {d["document_id"]: d["text"] for d in map(json.loads, (PREP / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    ak = {k["question_id"]: k for k in json.loads((REPO / "configs" / "evaluation" / "v1" / "answer-key.json").read_text(encoding="utf-8"))["items"]}
    qa_train = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    qa_test = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_test_candidates.jsonl").read_text(encoding="utf-8").splitlines())}

    # 1) 2k-4k 버퍼 51건 추출 & 3중 누수 검증
    manifest = json.loads((SFT_DIR / "p0_mining_manifest.json").read_text(encoding="utf-8"))
    buf_150 = manifest["splits"]["pre_train_buffer_ids"]
    buf_51 = []
    for qid in buf_150:
        r = qa_train[qid]
        user = v1_prompt["user_template"].format(company=r["company"], doc_type=r["doc_type"], context=docs[r["expected_document_ids"][0]], question=r["question"])
        tok = len(tk.encode(chat_prompt(v1_prompt["system_prompt"], user), add_special_tokens=False).ids)
        if 2048 < tok <= 4096:
            buf_51.append(qid)
    buf_51.sort()
    assert len(buf_51) == 51, f"예상 51건 != {len(buf_51)}"

    sft_dev_ids = set(json.loads((SFT_DIR / "sft_dev_100_ids.json").read_text(encoding="utf-8")))
    dev120 = set(json.loads((SFT_DIR / "dev_120_ids.json").read_text(encoding="utf-8")))
    cal_ids = set(json.loads((REPO / "configs" / "evaluation" / "v1" / "sets" / "calibration.json").read_text(encoding="utf-8")))
    train_v1_rows = [json.loads(l) for l in (EXP1_DIR / "sft_train_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_v1_ids = {r["question_id"] for r in train_v1_rows}

    assert set(buf_51).isdisjoint(train_v1_ids)
    banned = {**{q: qa_test[q] for q in qa_test}, **{q: qa_train[q] for q in (sft_dev_ids | dev120 | cal_ids)}}
    b51_docs = {d for q in buf_51 for d in qa_train[q]["expected_document_ids"]}
    b51_sdocs = {qa_train[q]["source_doc_id"] for q in buf_51}
    b51_nqs = {norm_q(qa_train[q]["question"]) for q in buf_51}
    assert b51_docs.isdisjoint({d for r in banned.values() for d in r["expected_document_ids"]})
    assert b51_sdocs.isdisjoint({r["source_doc_id"] for r in banned.values()})
    assert b51_nqs.isdisjoint({norm_q(r["question"]) for r in banned.values()})

    (EXP2_DIR / "buf_2k4k_51_ids.json").write_text(json.dumps(buf_51, indent=2) + "\n", encoding="utf-8")

    # 2) 미니 Colab 노트북 생성 (colab_mine_p0_errors.ipynb 템플릿 기반)
    nb = json.loads((SFT_DIR / "colab_mine_p0_errors.ipynb").read_text(encoding="utf-8"))
    nb["cells"][0]["source"] = [
        "# Exp 2 표적 P0 채굴 — `pre_train_buffer` 중 `2k-4k` 51건 (~7분)\n",
        "\n",
        "`Exp 1`에서 유일하게 정체된 **`2k-4k` 구간(`13→13`)** 을 뚫기 위해, 3중 누수 `0`건이 검증된 예비 버퍼 `51`건만 공식 기준선(`P0 + greedy`)으로 사전 추론합니다.\n",
        "\n",
        "- **소요 시간**: L4 기준 약 7분 (`51`건 × `~8초`)\n",
        "- **저장 경로**: `/content/drive/MyDrive/findart_sft_buf_2k4k_51/predictions.jsonl` (완료 후 내려받아 `sft-exp2/`에 첨부)"
    ]
    c1_lines = "".join(nb["cells"][1]["source"]).splitlines(keepends=True)
    new_c1 = []
    for ln in c1_lines:
        if ln.startswith('RUN_TIER = '):
            new_c1.append('RUN_TIER = "core"\n')
        elif ln.startswith('DRIVE_DIR = '):
            new_c1.append('DRIVE_DIR = Path("/content/drive/MyDrive/findart_sft_buf_2k4k_51")\n')
        elif ln.startswith('CORE_IDS = '):
            new_c1.append(f'CORE_IDS = {buf_51!r}\n')
        elif ln.startswith('BUFFER_IDS = '):
            new_c1.append('BUFFER_IDS = []\n')
        elif '"run":' in ln:
            new_c1.append('    "run": "kokoball_sft_buf_2k4k_51",\n')
        else:
            new_c1.append(ln)
    nb["cells"][1]["source"] = new_c1
    nb_path = EXP2_DIR / "colab_mine_buf_2k4k_51.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 노트북 검증
    nb2 = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb2["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for src in code_cells:
        ast.parse(src)
    ns = {}
    exec(code_cells[0], ns)
    exec(code_cells[2], ns)
    assert ns["TARGET_IDS"] == buf_51 and len(ns["TARGET_IDS"]) == 51
    raw_nb = nb_path.read_text(encoding="utf-8")
    for bad in ("answer-key", "required_facts", "reference_answers"):
        assert bad not in raw_nb

    # 3) 기존 Train 251 중 산식(48) + 장문 누락 불렛(2) 보강 배치 분할
    targets = []
    for r in train_v1_rows:
        if r["source"] != "error_refined":
            continue
        qid = r["question_id"]
        errs = set(r.get("errors", []))
        ans = r["messages"][2]["content"]
        needs_formula = bool(errs & {"계산·방향 오류", "단위·환산 오류"}) and ("=" not in ans) and not re.search(r"\d[\d,.]*\s*[+\-×*/÷]\s*\d", ans)
        raw = qa_train[qid]
        ctx = docs[raw["expected_document_ids"][0]]
        user = v1_prompt["user_template"].format(company=raw["company"], doc_type=raw["doc_type"], context=ctx, question=raw["question"])
        p_tok = len(tk.encode(chat_prompt(v1_prompt["system_prompt"], user), add_special_tokens=False).ids)
        needs_bullet = ("요구 항목 누락" in errs) and (p_tok > 2048) and ("\n-" not in ans and "\n•" not in ans and "\n1." not in ans)
        if needs_formula or needs_bullet:
            ctx_lines = ctx.splitlines()
            kitem = ak[qid]
            targets.append({
                "question_id": qid,
                "company": raw["company"],
                "doc_type": raw["doc_type"],
                "question": raw["question"],
                "context": ctx,
                "facts": kitem["facts"],
                "gold_evidence": [ctx_lines[n - 1] for n in kitem["evidence_lines"]],
                "errors": r["errors"],
                "needs_formula": needs_formula,
                "needs_bullet": needs_bullet,
                "current_gold_answer": ans,
            })

    # 3개 배치 분할 (17, 17, 16)
    n_t = len(targets)
    assert 45 <= n_t <= 55, f"예상 외 보강 대상 수: {n_t}"
    sizes = [n_t // 3 + (1 if i < n_t % 3 else 0) for i in range(3)]
    idx = 0
    for i, sz in enumerate(sizes):
        chunk = targets[idx : idx + sz]
        idx += sz
        (SCRATCH / "batches" / f"f_{i:02d}.json").write_text(json.dumps(chunk, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"PHASE1_OK: buf_51=51 (leak=0), nb_verified=6_cells, formula_bullet_targets={n_t} -> batches={sizes}")


if __name__ == "__main__":
    main()
