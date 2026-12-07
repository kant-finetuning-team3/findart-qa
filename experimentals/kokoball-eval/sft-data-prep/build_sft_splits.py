"""SFT Dev 100 동결 + SFT Train(오답 164 + 정상 88) 확정 + 164건 원문 정제 배치를 생성한다."""
from collections import Counter
import json
from pathlib import Path
import re
from tokenizers import Tokenizer

REPO = Path(r"C:\KANT_LLM\3.LLM_Project\kant_project_4\findart-qa")
PREP = REPO / "data" / "prepared"
SFT_DIR = REPO / "experimentals" / "kokoball-eval" / "sft-data-prep"
SCRATCH = Path(r"C:\Users\rkdwl\.gemini\antigravity\brain\35efc642-3ef0-419c-b272-b6b5844199d8\scratch\sft_refine_164")
TK_PATH = Path(r"C:\Users\rkdwl\.cache\huggingface\hub\models--Qwen--Qwen3-14B\snapshots\40c069824f4251a91eefaf281ebe4c544efd3e18\tokenizer.json")
BUCKETS = ("<=2k", "2k-4k", ">4k")


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w가-힣]+", " ", q.lower())).strip()


def has_table(ctx: str) -> bool:
    return ("|---" in ctx) or ("| ---" in ctx) or ("|:" in ctx)


def chat_prompt(sys_p: str, user_p: str) -> str:
    return (
        f"<|im_start|>system\n{sys_p}<|im_end|>\n"
        f"<|im_start|>user\n{user_p}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def pick_balanced_normals(
    norm_rows: list[dict],
    err_rows: list[dict],
    need_n: int,
    target_buckets: dict[str, int],
    prioritize_companies: tuple[str, ...] = (),
) -> list[dict]:
    """오답 풀의 길이·수치·회사·사업보고서 불균형을 상쇄하도록 정상 대조군을 보완 선별한다."""
    err_b = Counter(r["bucket"] for r in err_rows)
    rem_b = {b: max(0, target_buckets[b] - err_b[b]) for b in BUCKETS}
    assert sum(rem_b.values()) == need_n, f"버킷 합계 불일치: {rem_b} != {need_n}"

    used_docs = Counter(r["doc_id"] for r in err_rows)
    used_comps = Counter(r["company"] for r in err_rows)
    picked: list[dict] = []
    picked_ids: set[int] = set()

    def rank_key(r: dict) -> tuple:
        prio_c = int(r["company"] in prioritize_companies and used_comps[r["company"]] == 0)
        return (
            prio_c,
            int(r["has_num"]),
            int(r["doc_type"] == "사업보고서"),
            -used_docs[r["doc_id"]],
            -used_comps[r["company"]],
            -r["question_id"],
        )

    for b in BUCKETS:
        b_cands = sorted([r for r in norm_rows if r["bucket"] == b], key=rank_key, reverse=True)
        for cand in b_cands:
            if rem_b[b] <= 0:
                break
            if cand["question_id"] in picked_ids:
                continue
            picked.append(cand)
            picked_ids.add(cand["question_id"])
            used_docs[cand["doc_id"]] += 1
            used_comps[cand["company"]] += 1
            rem_b[b] -= 1
        assert rem_b[b] == 0, f"정상 대조군 버킷 {b} 부족: {rem_b[b]}"
    return picked


def main() -> None:
    tk = Tokenizer.from_file(str(TK_PATH))
    v1_prompt = json.loads((REPO / "configs" / "sft-baseline" / "v1.json").read_text(encoding="utf-8"))["prompt"]
    docs = {d["document_id"]: d["text"] for d in map(json.loads, (PREP / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    ak = {k["question_id"]: k for k in json.loads((REPO / "configs" / "evaluation" / "v1" / "answer-key.json").read_text(encoding="utf-8"))["items"]}
    qa_train = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    qa_test = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_test_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    preds = {r["question_id"]: r for r in map(json.loads, (SFT_DIR / "predictions.jsonl").read_text(encoding="utf-8").splitlines())}

    def enrich(qid: int, grade: str, errors: list[str], reason: str) -> dict:
        r = qa_train[qid]
        doc_id = r["expected_document_ids"][0]
        ctx = docs[doc_id]
        user = v1_prompt["user_template"].format(company=r["company"], doc_type=r["doc_type"], context=ctx, question=r["question"])
        tok = len(tk.encode(chat_prompt(v1_prompt["system_prompt"], user), add_special_tokens=False).ids)
        b = "<=2k" if tok <= 2048 else ("2k-4k" if tok <= 4096 else ">4k")
        facts = ak[qid]["facts"]
        return {
            "question_id": qid,
            "doc_id": doc_id,
            "source_doc_id": r["source_doc_id"],
            "company": r["company"],
            "doc_type": r["doc_type"],
            "norm_q": norm_q(r["question"]),
            "bucket": b,
            "tokens": tok,
            "has_table": has_table(ctx),
            "has_num": any(f.get("number") is not None for f in facts),
            "grade": grade,
            "errors": errors,
            "reason": reason,
        }

    # 1) SFT Dev 100 구성
    dv_sc = json.loads((SFT_DIR / "pre_dev_core_score.json").read_text(encoding="utf-8"))["questions"]
    dv_rv = {r["question_id"]: r["result"] for r in json.loads((SFT_DIR / "pre_dev_core_reviews.json").read_text(encoding="utf-8"))["rows"]}
    dv_rows = [enrich(it["question_id"], it["grade"] or "보류", dv_rv[it["question_id"]].get("errors", []), dv_rv[it["question_id"]]["reason"]) for it in dv_sc]
    dv_err = [r for r in dv_rows if r["grade"] in ("부분 충족", "미흡")]
    dv_norm = [r for r in dv_rows if r["grade"] == "완전 충족"]
    assert len(dv_err) == 60
    dv_norm_picked = pick_balanced_normals(dv_norm, dv_err, 40, {"<=2k": 33, "2k-4k": 34, ">4k": 33}, prioritize_companies=("HMM", "기아", "두나무"))
    sft_dev = sorted(dv_err + dv_norm_picked, key=lambda r: r["question_id"])
    assert len(sft_dev) == 100 and all(r["grade"] != "보류" for r in sft_dev)

    # 2) SFT Train 252 후보 (164 오답 + 88 정상)
    tr_sc = json.loads((SFT_DIR / "pre_train_core_score.json").read_text(encoding="utf-8"))["questions"]
    tr_rv = {r["question_id"]: r["result"] for r in json.loads((SFT_DIR / "pre_train_core_reviews.json").read_text(encoding="utf-8"))["rows"]}
    tr_rows = [enrich(it["question_id"], it["grade"] or "보류", tr_rv[it["question_id"]].get("errors", []), tr_rv[it["question_id"]]["reason"]) for it in tr_sc]
    tr_err = sorted([r for r in tr_rows if r["grade"] in ("부분 충족", "미흡")], key=lambda r: r["question_id"])
    tr_norm = [r for r in tr_rows if r["grade"] == "완전 충족"]
    assert len(tr_err) == 164
    tr_norm_picked = sorted(pick_balanced_normals(tr_norm, tr_err, 88, {"<=2k": 84, "2k-4k": 84, ">4k": 84}), key=lambda r: r["question_id"])
    sft_train_cand = tr_err + tr_norm_picked
    assert len(sft_train_cand) == 252 and all(r["grade"] != "보류" for r in sft_train_cand)

    # 3) 3중 누수 검증 (Train vs Dev & External Banned)
    dev120 = set(json.loads((SFT_DIR / "dev_120_ids.json").read_text(encoding="utf-8")))
    cal_ids = set(json.loads((REPO / "configs" / "evaluation" / "v1" / "sets" / "calibration.json").read_text(encoding="utf-8")))
    banned = {**{q: qa_test[q] for q in qa_test}, **{q: qa_train[q] for q in (dev120 | cal_ids)}}
    b_docs = {d for r in banned.values() for d in r["expected_document_ids"]}
    b_sdocs = {r["source_doc_id"] for r in banned.values()}
    b_nqs = {norm_q(r["question"]) for r in banned.values()}

    for label, pool in (("SFT_Dev_100", sft_dev), ("SFT_Train_252", sft_train_cand)):
        assert {r["doc_id"] for r in pool}.isdisjoint(b_docs), f"{label} doc leak"
        assert {r["source_doc_id"] for r in pool}.isdisjoint(b_sdocs), f"{label} sdoc leak"
        assert {r["norm_q"] for r in pool}.isdisjoint(b_nqs), f"{label} norm_q leak"

    assert {r["doc_id"] for r in sft_train_cand}.isdisjoint({r["doc_id"] for r in sft_dev})
    assert {r["source_doc_id"] for r in sft_train_cand}.isdisjoint({r["source_doc_id"] for r in sft_dev})
    assert {r["norm_q"] for r in sft_train_cand}.isdisjoint({r["norm_q"] for r in sft_dev})

    # 4) 저장
    (SFT_DIR / "sft_dev_100_ids.json").write_text(json.dumps([r["question_id"] for r in sft_dev], indent=2) + "\n", encoding="utf-8")
    (SFT_DIR / "sft_train_norm_88_ids.json").write_text(json.dumps([r["question_id"] for r in tr_norm_picked], indent=2) + "\n", encoding="utf-8")

    # 5) 164개 정제 배치 분할 (8개 x 20~21건)
    bdir = SCRATCH / "batches"
    odir = SCRATCH / "outputs"
    bdir.mkdir(parents=True, exist_ok=True)
    odir.mkdir(parents=True, exist_ok=True)
    cases = []
    for r in tr_err:
        q = r["question_id"]
        raw = qa_train[q]
        ctx_lines = docs[r["doc_id"]].splitlines()
        kitem = ak[q]
        cases.append({
            "question_id": q,
            "company": r["company"],
            "doc_type": r["doc_type"],
            "question": raw["question"],
            "context": docs[r["doc_id"]],
            "facts": kitem["facts"],
            "evidence_lines": kitem["evidence_lines"],
            "gold_evidence": [ctx_lines[n - 1] for n in kitem["evidence_lines"]],
            "notes": kitem.get("notes", ""),
            "p0_answer": preds[q]["answer"],
            "p0_grade": r["grade"],
            "p0_errors": r["errors"],
            "p0_reason": r["reason"],
            "reference_answers": [a.get("answer", "") for a in raw["reference_answers"]],
        })
    # 164 -> 4개 21건 + 4개 20건
    idx = 0
    for bi in range(8):
        sz = 21 if bi < 4 else 20
        chunk = cases[idx : idx + sz]
        idx += sz
        (bdir / f"ref_{bi:02d}.json").write_text(json.dumps(chunk, ensure_ascii=False, indent=1), encoding="utf-8")
    assert idx == 164

    print("SFT_DEV_100:", Counter(r["bucket"] for r in sft_dev), "comps:", len({r["company"] for r in sft_dev}), "num:", sum(r["has_num"] for r in sft_dev))
    print("SFT_TRAIN_252:", Counter(r["bucket"] for r in sft_train_cand), "comps:", len({r["company"] for r in sft_train_cand}), "num:", sum(r["has_num"] for r in sft_train_cand))
    print("LEAKAGE_ALL_ZERO=True | REFINE_BATCHES=8 (164 items)")


if __name__ == "__main__":
    main()
