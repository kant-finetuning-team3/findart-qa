"""정제된 오답 163건 + 정상 대조군 88건을 sft_train_v1.jsonl로 패키징하고 발제 필수 선호쌍 5쌍을 추출한다."""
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
SCRATCH = Path(r"C:\Users\rkdwl\.gemini\antigravity\brain\35efc642-3ef0-419c-b272-b6b5844199d8\scratch\sft_refine_164\outputs")
TK_PATH = Path(r"C:\Users\rkdwl\.cache\huggingface\hub\models--Qwen--Qwen3-14B\snapshots\40c069824f4251a91eefaf281ebe4c544efd3e18\tokenizer.json")


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w가-힣]+", " ", q.lower())).strip()


def has_table(ctx: str) -> bool:
    return ("|---" in ctx) or ("| ---" in ctx) or ("|:" in ctx)


def main() -> None:
    EXP1_DIR.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(str(TK_PATH))
    v1_prompt = json.loads((REPO / "configs" / "sft-baseline" / "v1.json").read_text(encoding="utf-8"))["prompt"]
    docs = {d["document_id"]: d["text"] for d in map(json.loads, (PREP / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    qa_train = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    qa_test = {r["question_id"]: r for r in map(json.loads, (PREP / "qa_test_candidates.jsonl").read_text(encoding="utf-8").splitlines())}
    preds = {r["question_id"]: r for r in map(json.loads, (SFT_DIR / "predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    tr_rv = {r["question_id"]: r["result"] for r in json.loads((SFT_DIR / "pre_train_core_reviews.json").read_text(encoding="utf-8"))["rows"]}

    # 1) 정제 결과 8개 배치 병합
    refined_map: dict[int, dict] = {}
    dropped: list[dict] = []
    for i in range(8):
        for row in json.loads((SCRATCH / f"ref_{i:02d}.json").read_text(encoding="utf-8")):
            qid = row["question_id"]
            if row["drop"]:
                dropped.append({"question_id": qid, "drop_reason": row["drop_reason"]})
            else:
                refined_map[qid] = row

    norm_88_ids = json.loads((SFT_DIR / "sft_train_norm_88_ids.json").read_text(encoding="utf-8"))
    sft_dev_ids = set(json.loads((SFT_DIR / "sft_dev_100_ids.json").read_text(encoding="utf-8")))
    dev120 = set(json.loads((SFT_DIR / "dev_120_ids.json").read_text(encoding="utf-8")))
    cal_ids = set(json.loads((REPO / "configs" / "evaluation" / "v1" / "sets" / "calibration.json").read_text(encoding="utf-8")))

    records = []
    buckets = Counter()
    companies = Counter()
    max_ans_tok, max_tot_tok = 0, 0
    tbl_cnt, ann_cnt = 0, 0

    all_train_qids = sorted(list(refined_map.keys()) + norm_88_ids)
    assert len(all_train_qids) == len(set(all_train_qids))

    for qid in all_train_qids:
        raw = qa_train[qid]
        doc_id = raw["expected_document_ids"][0]
        ctx = docs[doc_id]
        user = v1_prompt["user_template"].format(company=raw["company"], doc_type=raw["doc_type"], context=ctx, question=raw["question"])
        if qid in refined_map:
            src = "error_refined"
            ans = refined_map[qid]["gold_answer"].strip()
            errs = tr_rv[qid].get("errors", [])
        else:
            src = "normal_p0"
            ans = preds[qid]["answer"].strip()
            errs = []

        prompt_str = (
            f"<|im_start|>system\n{v1_prompt['system_prompt']}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_tok = len(tk.encode(prompt_str, add_special_tokens=False).ids)
        a_tok = len(tk.encode(ans + "<|im_end|>\n", add_special_tokens=False).ids)
        t_tok = p_tok + a_tok
        assert a_tok <= 850, f"qid={qid}: answer tokens {a_tok} > 850"
        assert t_tok <= 8192, f"qid={qid}: total tokens {t_tok} > 8192"
        max_ans_tok = max(max_ans_tok, a_tok)
        max_tot_tok = max(max_tot_tok, t_tok)

        b = "<=2k" if p_tok <= 2048 else ("2k-4k" if p_tok <= 4096 else ">4k")
        buckets[b] += 1
        companies[raw["company"]] += 1
        tbl_cnt += int(has_table(ctx))
        ann_cnt += int(raw["doc_type"] == "사업보고서")

        records.append({
            "question_id": qid,
            "source": src,
            "errors": errs,
            "messages": [
                {"role": "system", "content": v1_prompt["system_prompt"]},
                {"role": "user", "content": user},
                {"role": "assistant", "content": ans},
            ],
        })

    # 3중 누수 검증
    banned = {**{q: qa_test[q] for q in qa_test}, **{q: qa_train[q] for q in (sft_dev_ids | dev120 | cal_ids)}}
    tr_docs = {d for q in all_train_qids for d in qa_train[q]["expected_document_ids"]}
    tr_sdocs = {qa_train[q]["source_doc_id"] for q in all_train_qids}
    tr_nqs = {norm_q(qa_train[q]["question"]) for q in all_train_qids}
    assert tr_docs.isdisjoint({d for r in banned.values() for d in r["expected_document_ids"]})
    assert tr_sdocs.isdisjoint({r["source_doc_id"] for r in banned.values()})
    assert tr_nqs.isdisjoint({norm_q(r["question"]) for r in banned.values()})

    train_jsonl = EXP1_DIR / "sft_train_v1.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    train_sha = sha256(train_jsonl.read_bytes()).hexdigest()

    meta = {
        "total": len(records),
        "error_refined": len(refined_map),
        "normal_p0": len(norm_88_ids),
        "error_ratio": round(len(refined_map) / len(records), 3),
        "dropped": dropped,
        "buckets": dict(buckets),
        "companies": dict(companies.most_common()),
        "table_ratio": round(tbl_cnt / len(records), 3),
        "annual_report_ratio": round(ann_cnt / len(records), 3),
        "max_ans_tokens": max_ans_tok,
        "max_total_tokens": max_tot_tok,
        "sha256": train_sha,
    }
    (EXP1_DIR / "sft_train_v1_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2) 발제 필수 선호쌍 5쌍 선정 (SFT Train error_refined에서 5대 오류 유형 각 1건)
    target_err_types = [
        "요구 항목 누락",
        "계산·방향 오류",
        "대상·계정 혼동",
        "단위·환산 오류",
        "근거 한계 처리 오류",
    ]
    used_pref_qids: set[int] = set()
    pref_pairs: list[dict] = []
    for err_t in target_err_types:
        cands = [
            q for q in refined_map
            if q not in used_pref_qids and err_t in tr_rv[q].get("errors", [])
            and len(preds[q]["answer"]) <= 900 and len(refined_map[q]["gold_answer"]) <= 900
        ]
        # 가급적 해당 오류가 첫 번째 원인이고 답변이 간결해 비교가 명확한 문항 우선
        cands.sort(key=lambda q: (tr_rv[q].get("errors", [""])[0] != err_t, len(refined_map[q]["gold_answer"])))
        assert cands, f"선호쌍 후보 없음: {err_t}"
        pick_q = cands[0]
        used_pref_qids.add(pick_q)
        raw = qa_train[pick_q]
        pref_pairs.append({
            "question_id": pick_q,
            "target_error": err_t,
            "company": raw["company"],
            "doc_type": raw["doc_type"],
            "question": raw["question"],
            "chosen": refined_map[pick_q]["gold_answer"],
            "rejected": preds[pick_q]["answer"],
            "rationale": f"{refined_map[pick_q]['fix_summary']} (P0 판정 사유: {tr_rv[pick_q]['reason']})",
        })

    (EXP1_DIR / "preference_pairs.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pref_pairs) + "\n", encoding="utf-8"
    )
    md_lines = [
        "# SFT 선호쌍 (Chosen vs Rejected) — 발제 필수 5쌍 (`SFT Train` 전용)",
        "",
        "> `Test` 및 `SFT Dev` 문서가 아닌 **`SFT Train` 내부 정제 문항**에서만 추출했습니다.",
        "",
    ]
    for idx, p in enumerate(pref_pairs, 1):
        md_lines.extend([
            f"## {idx}. `{p['target_error']}` (`qid={p['question_id']}`, {p['company']} {p['doc_type']})",
            f"- **질문**: {p['question']}",
            f"- **Chosen (정제 Gold 정답)**:",
            f"  > {p['chosen'].replace(chr(10), ' ')}",
            f"- **Rejected (실제 Colab L4 `P0 + greedy` 오답)**:",
            f"  > {p['rejected'].replace(chr(10), ' ')}",
            f"- **개선 근거**: {p['rationale']}",
            "",
        ])
    (EXP1_DIR / "preference_pairs.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("PACKAGED:", json.dumps(meta, ensure_ascii=False))
    print("PREF_PAIRS:", [(p["question_id"], p["target_error"]) for p in pref_pairs])


if __name__ == "__main__":
    main()
