"""Model E 교정본(403건)의 핵심 사실·수치를 보존한 채 불필요한 부연만 압축하는 Model H 학습셋 구축기."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from build_minedit_dataset import (  # noqa: E402
    call_luna,
    get_judge_token,
    read_jsonl,
    run_pure_judge,
    write_jsonl,
)

COMPACT_SYSTEM = """당신은 한국어 기업공시 QA 정답의 군더더기만 제거하는 압축 편집기입니다.
규칙:
1. [질문]과 [필수 사실(facts)]에 포함된 모든 핵심 수치·단위·부호·회사명·기간·한계 고지는 100% 빠짐없이 유지하세요.
2. 질문 문구 반복("...에 대한 세부사항은 다음과 같습니다"), 불필요한 서두/맺음말, 질문이 묻지 않은 배경·부가 설명, 과도한 마크다운 표·줄바꿈을 제거해 간결한 평문으로 줄이세요.
3. 지문에 없는 내용을 새로 만들거나 수치를 임의로 반올림·생략하지 마세요.
4. 목표 길이는 200자 이내(단, 다항목 전수 나열 문항은 표/줄바꿈 대신 한 줄 쉼표 나열로 최대한 압축)이며, 압축된 최종 답만 출력하세요."""


def load_key_items(exp_dir: Path) -> tuple[dict[int, dict[str, Any]], dict[str, set[int]]]:
    """210건 및 500건 정답 키에서 문항별 필수 사실과 키 파일 매핑을 로드한다."""
    ds_dir = exp_dir / "dataset"
    items_by_qid: dict[int, dict[str, Any]] = {}
    key_qids: dict[str, set[int]] = {}
    for key_name in ("train_210_key.json", "train_500_add_key.json"):
        key_path = ds_dir / key_name
        data = json.loads(key_path.read_text(encoding="utf-8"))
        key_qids[key_name] = set()
        for item in data.get("items", []):
            qid = int(item["question_id"])
            items_by_qid[qid] = item
            key_qids[key_name].add(qid)
    return items_by_qid, key_qids


def format_facts(item: dict[str, Any] | None) -> str:
    """정답 키의 필수 사실 목록을 프롬프트용 문자열로 변환한다."""
    if not item:
        return "없음"
    lines = []
    for fact in item.get("facts", []):
        line = f"- {fact.get('id')} ({fact.get('kind', 'fact')}): {fact.get('expect')}"
        if "number" in fact and isinstance(fact["number"], dict):
            num = fact["number"]
            line += f" [수치={num.get('value')} {num.get('unit', '')}]"
        lines.append(line)
    return "\n".join(lines) if lines else "없음"


def main() -> None:
    """E 교정본 403건 중 180자 초과 문항을 압축·검증해 train_minedit_h_compact.jsonl을 생성한다."""
    parser = argparse.ArgumentParser(description="Model H 길이 다이어트 학습셋 구축")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=REPO_ROOT / "data/experiments/chanyeongg3-design/sft_3way_20261204",
    )
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--min-chars", type=int, default=180)
    args = parser.parse_args()

    token = get_judge_token()
    ds_dir = args.exp_dir / "dataset"
    v3_rows = read_jsonl(ds_dir / "train_minedit_v3_550.jsonl")
    items_by_qid, key_qids = load_key_items(args.exp_dir)

    cache_path = ds_dir / "compact_h_cache.jsonl"
    cached: dict[int, str] = {}
    if cache_path.is_file():
        for row in read_jsonl(cache_path):
            cached[int(row["question_id"])] = str(row["compact_answer"])

    targets = [
        r
        for r in v3_rows
        if r.get("source_type") == "minimal_edit_error"
        and len(str(r["messages"][-1]["content"])) > args.min_chars
        and int(r["question_id"]) not in cached
    ]
    print(f"[1/4] 압축 대상: {len(targets)}건 (캐시 로드 {len(cached)}건)", flush=True)

    def compress_one(row: dict[str, Any]) -> tuple[int, str]:
        qid = int(row["question_id"])
        question = row["messages"][1]["content"].split("질문:")[-1].strip()
        orig_ans = str(row["messages"][-1]["content"]).strip()
        facts_txt = format_facts(items_by_qid.get(qid))
        user_msg = (
            f"[질문]\n{question}\n\n"
            f"[필수 사실(facts)]\n{facts_txt}\n\n"
            f"[기존 교정 답변 ({len(orig_ans)}자)]\n{orig_ans}\n\n"
            "필수 사실의 수치·단위·조건은 빠짐없이 유지하고 군더더기·서두·표 서식만 제거해 간결한 평문으로 압축하세요."
        )
        compact = call_luna(
            token,
            args.model,
            [{"role": "system", "content": COMPACT_SYSTEM}, {"role": "user", "content": user_msg}],
        )
        return qid, compact

    if targets:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(compress_one, r): int(r["question_id"]) for r in targets}
            for idx, fut in enumerate(as_completed(futs), 1):
                qid, compact = fut.result()
                cached[qid] = compact
                if idx % 30 == 0 or idx == len(targets):
                    write_jsonl(
                        cache_path,
                        [{"question_id": k, "compact_answer": v} for k, v in sorted(cached.items())],
                    )
                    print(f"  압축 진행 {idx}/{len(targets)}", flush=True)

    print("[2/4] 압축본 pure_llm (6-앵커) 품질 게이트 검증 중...", flush=True)
    # 기존 Base 예측 파일의 메타데이터(context_ids 등)를 유지한 채 압축 답변으로 교체해 채점
    base_pred_sources = [
        ("train_210_key.json", args.exp_dir / "evals/baseline_train210/predictions.jsonl"),
        ("train_500_add_key.json", args.exp_dir / "evals/baseline_train500_add/predictions.jsonl"),
    ]
    passed_qids: set[int] = set()
    for key_name, base_pred_path in base_pred_sources:
        base_rows = read_jsonl(base_pred_path)
        gate_rows = []
        for brow in base_rows:
            qid = int(brow["question_id"])
            if qid in cached:
                new_brow = dict(brow)
                new_brow["answer"] = cached[qid]
                gate_rows.append(new_brow)
        if not gate_rows:
            continue
        gate_preds_path = args.exp_dir / f"judged_pure_llm/compact_h_gate_{key_name}.jsonl"
        write_jsonl(gate_preds_path, gate_rows)
        scores = run_pure_judge(
            ds_dir / key_name,
            gate_preds_path,
            args.exp_dir / f"judged_pure_llm/compact_h_gate_{key_name.replace('.json', '')}",
            args.model,
            args.workers,
        )
        for qid, sc in scores.items():
            if sc.get("grade") == "완전 충족":
                passed_qids.add(qid)

    print(f"[3/4] 품질 게이트 완전 충족 통과: {len(passed_qids)}/{len(cached)}건", flush=True)

    # 최종 560건 재조합 (게이트 통과 & 더 짧아진 경우만 압축본 채택)
    out_rows: list[dict[str, Any]] = []
    adopted = 0
    orig_edit_lens: list[int] = []
    new_edit_lens: list[int] = []
    for row in v3_rows:
        new_row = json.loads(json.dumps(row, ensure_ascii=False))
        if new_row.get("source_type") == "minimal_edit_error":
            qid = int(new_row["question_id"])
            orig_ans = str(new_row["messages"][-1]["content"])
            orig_edit_lens.append(len(orig_ans))
            cand = cached.get(qid)
            if qid in passed_qids and cand and 0 < len(cand) < len(orig_ans):
                new_row["messages"][-1]["content"] = cand
                new_row["gold_answer"] = cand
                adopted += 1
            new_edit_lens.append(len(str(new_row["messages"][-1]["content"])))
        out_rows.append(new_row)

    out_path = ds_dir / "train_minedit_h_compact.jsonl"
    write_jsonl(out_path, out_rows)
    summary = {
        "total": len(out_rows),
        "adopted_compact": adopted,
        "orig_edit_avg_chars": round(mean(orig_edit_lens), 1),
        "new_edit_avg_chars": round(mean(new_edit_lens), 1),
        "overall_avg_chars": round(mean(len(str(r["messages"][-1]["content"])) for r in out_rows), 1),
        "out_path": str(out_path),
    }
    (ds_dir / "train_minedit_h_compact_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[4/4] 완료 요약:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
