"""추가 500건 Base 오답 채굴분으로 Minimal-Edit + Self-distillation을 수행하고 기존 207건과 병합한다."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from build_minedit_dataset import (  # noqa: E402
    MINEDIT_SYSTEM,
    call_luna,
    get_judge_token,
    read_jsonl,
    run_pure_judge,
    write_jsonl,
)
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import corpus as eval_corpus, load  # noqa: E402


def main() -> None:
    """500건 추가 채굴 결과를 정제해 기존 train_minedit_v2.jsonl과 병합한 ~550건 데이터셋을 만든다."""
    parser = argparse.ArgumentParser(description="550건 확장 Minimal-Edit + Self-distill 구축")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=REPO_ROOT / "data/experiments/chanyeongg3-design/sft_3way_20261204",
    )
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--target-total", type=int, default=560)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    token = get_judge_token()
    ds_dir = args.exp_dir / "dataset"
    base_preds_path = args.exp_dir / "evals/baseline_train500_add/predictions.jsonl"
    if not base_preds_path.is_file():
        raise FileNotFoundError(f"500건 추론 파일 없음: {base_preds_path}")

    key_path = ds_dir / "train_500_add_key.json"
    print("[1/5] 추가 500건 Base 추론 pure_llm (6-앵커) 공식 채점 중...", flush=True)
    base_scores = run_pure_judge(
        key_path,
        base_preds_path,
        args.exp_dir / "judged_pure_llm/baseline_train500_add",
        args.model,
        args.workers,
    )

    raw_rows = {int(r["question_id"]): r for r in read_jsonl(ds_dir / "train_500_add_raw.jsonl")}
    base_preds = {int(r["question_id"]): r for r in read_jsonl(base_preds_path)}
    qa_map, docs = eval_corpus(REPO_ROOT / "data/prepared", "dev")
    baseline_cfg = load_baseline(REPO_ROOT / "configs/sft-baseline/v1.json")

    correct_qids = sorted(q for q, s in base_scores.items() if s["grade"] == "완전 충족")
    error_qids = sorted(q for q, s in base_scores.items() if s["grade"] != "완전 충족")
    err_tag_cnt = Counter(e for q in error_qids for e in (base_scores[q].get("errors") or []))
    print(
        f"  추가 500건 분포: 완전충족(Self-distill 풀)={len(correct_qids)}건 | 실제 오답(Minimal-Edit 대상)={len(error_qids)}건",
        flush=True,
    )
    print("  추가 500건 오답 태그:", dict(err_tag_cnt.most_common(6)), flush=True)

    print(f"[2/5] 오답 {len(error_qids)}건 최소 수정(Minimal Edit) 생성 중...", flush=True)
    cache_path = ds_dir / "minedit_500_cache.jsonl"
    edited_map: dict[int, str] = {}
    if cache_path.is_file():
        for row in read_jsonl(cache_path):
            edited_map[int(row["question_id"])] = str(row["answer"])

    def edit_one(qid: int) -> tuple[int, str]:
        row = raw_rows[qid]
        sc = base_scores[qid]
        base_ans = base_preds[qid]["answer"]
        doc_text = docs[row["document_id"]]["text"]
        facts_txt = "\n".join(
            f"- {f['id']} ({f.get('kind', 'fact')}): {f['expect']}"
            + (f" [수치={f['number']['value']} {f['number']['unit']}]" if "number" in f else "")
            for f in row["facts"]
        )
        user_msg = (
            f"[질문]\n{row['question']}\n\n"
            f"[Base 모델의 기존 오답]\n{base_ans}\n\n"
            f"[채점기 판정]\n등급: {sc['grade']} | 오류 태그: {sc.get('errors')} | 사유: {sc.get('reason')}\n\n"
            f"[필수 사실(facts)]\n{facts_txt}\n\n"
            f"[추가 노트]\n{row.get('key_notes') or '없음'}\n\n"
            f"[공시 원문]\n{doc_text}\n\n"
            "Base 기존 답안의 말투·구조를 최대한 유지하면서, 빠진 항목과 틀린 수치/단위/근거만 최소 수정한 최종 답 1개만 출력하세요."
        )
        ans = call_luna(
            token,
            args.model,
            [{"role": "system", "content": MINEDIT_SYSTEM}, {"role": "user", "content": user_msg}],
        )
        return qid, ans

    pending = [q for q in error_qids if q not in edited_map]
    if pending:
        with ThreadPoolExecutor(max_workers=min(12, args.workers)) as pool:
            futs = {pool.submit(edit_one, q): q for q in pending}
            for idx, fut in enumerate(as_completed(futs), 1):
                qid, ans = fut.result()
                edited_map[qid] = ans
                if idx % 40 == 0 or idx == len(pending):
                    write_jsonl(cache_path, [{"question_id": q, "answer": a} for q, a in sorted(edited_map.items())])
                    print(f"  최소 수정 생성 {idx}/{len(pending)}", flush=True)
        write_jsonl(cache_path, [{"question_id": q, "answer": a} for q, a in sorted(edited_map.items())])

    print("[3/5] 최소 수정본 pure_llm 품질 검증 게이트 (Pass 1)...", flush=True)
    gate_p1_path = args.exp_dir / "judged_pure_llm/minedit500_gate_p1_preds.jsonl"
    write_jsonl(
        gate_p1_path,
        [
            {
                "run": "minedit500_gate_p1",
                "question_id": q,
                "status": "ok",
                "answer": edited_map[q],
                "document_ids": [raw_rows[q]["document_id"]],
            }
            for q in error_qids
        ],
    )
    gate_p1_scores = run_pure_judge(
        key_path,
        gate_p1_path,
        args.exp_dir / "judged_pure_llm/minedit500_gate_p1",
        args.model,
        args.workers,
    )

    passed_qids = [q for q in error_qids if gate_p1_scores[q]["grade"] == "완전 충족"]
    failed_qids = [q for q in error_qids if gate_p1_scores[q]["grade"] != "완전 충족"]
    print(f"  Pass 1: {len(passed_qids)}/{len(error_qids)} ({100.0*len(passed_qids)/max(1,len(error_qids)):.1f}%) 완전 충족", flush=True)

    if failed_qids:
        print(f"  미통과 {len(failed_qids)}건 1회 재보정 중...", flush=True)
        repaired: dict[int, str] = {}

        def repair_one(qid: int) -> tuple[int, str]:
            row = raw_rows[qid]
            sc = gate_p1_scores[qid]
            doc_text = docs[row["document_id"]]["text"]
            facts_txt = "\n".join(
                f"- {f['id']}: {f['expect']}"
                + (f" [수치={f['number']['value']} {f['number']['unit']}]" if "number" in f else "")
                for f in row["facts"]
            )
            user_msg = (
                f"직전 최소 수정안이 pure_llm 채점에서 '{sc['grade']}' 판정을 받았습니다.\n"
                f"오류 태그: {sc.get('errors')} | 사유: {sc.get('reason')}\n\n"
                f"[직전 수정안]\n{edited_map[qid]}\n\n"
                f"[질문]\n{row['question']}\n\n[필수 사실]\n{facts_txt}\n\n[공시 원문]\n{doc_text}\n\n"
                "지적된 누락·오류만 보완해 최종 답 1개만 출력하세요."
            )
            ans = call_luna(
                token,
                args.model,
                [{"role": "system", "content": MINEDIT_SYSTEM}, {"role": "user", "content": user_msg}],
            )
            return qid, ans

        with ThreadPoolExecutor(max_workers=min(12, len(failed_qids))) as pool:
            for qid, ans in pool.map(repair_one, failed_qids):
                repaired[qid] = ans

        gate_p2_path = args.exp_dir / "judged_pure_llm/minedit500_gate_p2_preds.jsonl"
        write_jsonl(
            gate_p2_path,
            [
                {
                    "run": "minedit500_gate_p2",
                    "question_id": q,
                    "status": "ok",
                    "answer": repaired[q],
                    "document_ids": [raw_rows[q]["document_id"]],
                }
                for q in failed_qids
            ],
        )
        gate_p2_scores = run_pure_judge(
            key_path,
            gate_p2_path,
            args.exp_dir / "judged_pure_llm/minedit500_gate_p2",
            args.model,
            args.workers,
        )
        for q in failed_qids:
            if gate_p2_scores[q]["grade"] == "완전 충족":
                edited_map[q] = repaired[q]
                passed_qids.append(q)

    passed_qids = sorted(set(passed_qids))
    print(f"[4/5] 신규 교정 통과: {len(passed_qids)}/{len(error_qids)}건", flush=True)

    # 기존 207건(교정 104 + Self-distill 103) 로드 후 합산
    prev_v2 = read_jsonl(ds_dir / "train_minedit_v2.jsonl")
    new_edit_rows: list[dict[str, Any]] = []
    for qid in passed_qids:
        msgs = build_oracle_messages(qa_map[qid], docs, baseline_cfg)
        msgs.append({"role": "assistant", "content": edited_map[qid]})
        new_edit_rows.append(
            {
                "question_id": qid,
                "document_id": raw_rows[qid]["document_id"],
                "bucket": raw_rows[qid]["bucket"],
                "source_type": "minimal_edit_error",
                "base_grade": base_scores[qid]["grade"],
                "base_errors": base_scores[qid].get("errors") or [],
                "gold_answer": edited_map[qid],
                "messages": msgs,
            }
        )

    rng = random.Random(args.seed)
    need_self = max(40, args.target_total - len(prev_v2) - len(new_edit_rows))
    shuffled_correct = list(correct_qids)
    rng.shuffle(shuffled_correct)
    chosen_self = shuffled_correct[: min(need_self, len(shuffled_correct))]

    new_self_rows: list[dict[str, Any]] = []
    for qid in chosen_self:
        base_ans = base_preds[qid]["answer"]
        msgs = build_oracle_messages(qa_map[qid], docs, baseline_cfg)
        msgs.append({"role": "assistant", "content": base_ans})
        new_self_rows.append(
            {
                "question_id": qid,
                "document_id": raw_rows[qid]["document_id"],
                "bucket": raw_rows[qid]["bucket"],
                "source_type": "self_distill_correct",
                "base_grade": "완전 충족",
                "base_errors": [],
                "gold_answer": base_ans,
                "messages": msgs,
            }
        )

    merged = prev_v2 + new_edit_rows + new_self_rows
    # 최종 누수 검증 (Dev 90 및 Test/보정 겹침 0%)
    dev_ids = [int(x) for x in load(ds_dir / "dev_ids.json")]
    merged_ids = [int(r["question_id"]) for r in merged]
    assert len(merged_ids) == len(set(merged_ids)), "중복 question_id 발견!"
    iso = load_train_dev_corpus(include_calibration=True)
    iso.assert_no_leakage(merged_ids, dev_ids)

    rng.shuffle(merged)
    out_path = ds_dir / "train_minedit_v3_550.jsonl"
    write_jsonl(out_path, merged)

    src_counts = Counter(r["source_type"] for r in merged)
    bucket_counts = Counter(r["bucket"] for r in merged)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(merged),
        "prev_v2_rows": len(prev_v2),
        "new_edit_rows": len(new_edit_rows),
        "new_self_distill_rows": len(new_self_rows),
        "source_type_counts": dict(src_counts),
        "bucket_counts": dict(bucket_counts),
        "add500_edit_gate_pass_rate_pct": round(100.0 * len(passed_qids) / max(1, len(error_qids)), 2),
        "leakage_checked": True,
    }
    (ds_dir / "train_minedit_v3_550_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[5/5 DONE] {out_path} 저장 완료: {summary}", flush=True)


if __name__ == "__main__":
    main()
