"""실제 Base 오답 기반 최소 수정(Minimal Edit) + Base 정답 Self-distillation 학습 데이터 구축 모듈."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.evaluation import corpus as eval_corpus  # noqa: E402

JUDGE_RUNNER = Path(
    r"C:\Users\chany\.gemini\antigravity\brain\ca11c723-1d63-4a63-ae15-42ca60980648\scratch\run_official_judge_luna.py"
)
JUDGE_CACHE_PURE = Path(
    r"C:\Users\chany\.gemini\antigravity\brain\ca11c723-1d63-4a63-ae15-42ca60980648\scratch\judge_cache_luna6_pure_llm"
)

MINEDIT_SYSTEM = """당신은 한국 기업공시 QA 모델(Qwen3-14B)의 오답을 '최소 수정(Minimal Edit)'해 SFT 학습용 모범 정답을 만드는 교정자입니다.

[절대 원칙 — 최소 수정(Minimal Edit)]
1. [Base 모델의 기존 오답]의 문체·어순·표현을 최대한 그대로 유지하세요. 처음부터 완전히 새로 쓰지 마세요.
2. [채점기 지적(오류 태그·사유)]과 [필수 사실(facts)]에서 빠진 항목, 틀린 수치/단위, 근거 없는 문장만 최소한으로 추가·수정·삭제하세요.
3. 공시 원문에 없는 사실·해석·배경 설명을 절대 덧붙이지 마세요.
4. 서문("문서에 따르면~")이나 불필요한 마크다운 장식을 늘리지 말고, 교정된 최종 답만 간결하게 출력하세요."""


def get_judge_token() -> str:
    """Windows 환경변수 또는 프로세스 환경에서 Judge API 토큰을 조회한다."""
    tok = os.environ.get("FINDART_JUDGE_TOKEN") or os.environ.get("OPENAI_API_KEY")
    if tok:
        return tok
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            val, _ = winreg.QueryValueEx(key, "FINDART_JUDGE_TOKEN")
            if val:
                os.environ["FINDART_JUDGE_TOKEN"] = str(val)
                return str(val)
    raise RuntimeError("FINDART_JUDGE_TOKEN 환경변수가 필요합니다.")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSONL 파일을 읽어 딕셔너리 목록으로 반환한다."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """딕셔너리 목록을 UTF-8 JSONL 파일로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def call_luna(token: str, model: str, messages: list[dict[str, str]], retries: int = 4) -> str:
    """gpt-6-luna API를 temperature 생략 기본 설정으로 호출해 응답 텍스트를 반환한다."""
    body = {"model": model, "messages": messages}
    raw = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = Request("https://api.openai.com/v1/chat/completions", data=raw, headers=headers)
            with urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()
        except HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(20.0, 2.0 * attempt))
                continue
            raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:300]}") from exc
        except (URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(min(10.0, 1.5 * attempt))
                continue
            raise
    raise RuntimeError(f"Luna 호출 실패: {last_err}")


def run_pure_judge(
    key_path: Path,
    preds_path: Path,
    out_dir: Path,
    model: str,
    workers: int,
) -> dict[int, dict[str, Any]]:
    """공식 pure_llm(6-앵커) 채점기를 실행해 문항별 채점 결과를 반환한다."""
    cmd = [
        sys.executable,
        str(JUDGE_RUNNER),
        "--repo-root",
        str(REPO_ROOT),
        "--key",
        str(key_path),
        "--predictions",
        str(preds_path),
        "--out-dir",
        str(out_dir),
        "--cache-dir",
        str(JUDGE_CACHE_PURE),
        "--model",
        model,
        "--revision",
        "openai-api-2026-12-04",
        "--judge-mode",
        "pure_llm",
        "--workers",
        str(workers),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return {int(r["question_id"]): r for r in read_jsonl(out_dir / "scores.jsonl")}


def main() -> None:
    """Base 오답 채굴 결과를 바탕으로 최소 수정 + Self-distillation 학습 데이터를 생성한다."""
    parser = argparse.ArgumentParser(description="Minimal-Edit + Self-distillation SFT 데이터 구축")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=REPO_ROOT / "data/experiments/chanyeongg3-design/sft_3way_20261204",
    )
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    token = get_judge_token()
    ds_dir = args.exp_dir / "dataset"
    base_preds_path = args.exp_dir / "evals/baseline_train210/predictions.jsonl"
    if not base_preds_path.is_file():
        raise FileNotFoundError(f"Base train210 추론 파일 없음: {base_preds_path}")

    key_path = ds_dir / "train_210_key.json"
    judged_base_dir = args.exp_dir / "judged_pure_llm/baseline_train210"
    print("[1/4] Base Train 210 pure_llm (6-앵커) 공식 채점 중...", flush=True)
    base_scores = run_pure_judge(key_path, base_preds_path, judged_base_dir, args.model, args.workers)

    raw_rows = {int(r["question_id"]): r for r in read_jsonl(ds_dir / "train_210_raw.jsonl")}
    base_preds = {int(r["question_id"]): r for r in read_jsonl(base_preds_path)}
    qa_map, docs = eval_corpus(REPO_ROOT / "data/prepared", "dev")
    baseline_cfg = load_baseline(REPO_ROOT / "configs/sft-baseline/v1.json")

    correct_qids = sorted(q for q, s in base_scores.items() if s["grade"] == "완전 충족")
    error_qids = sorted(q for q, s in base_scores.items() if s["grade"] != "완전 충족")
    err_tag_cnt = Counter(e for q in error_qids for e in (base_scores[q].get("errors") or []))
    print(
        f"  Base Train 210 분포: 완전충족(Self-distill)={len(correct_qids)}건 | 오답(Minimal-Edit 대상)={len(error_qids)}건",
        flush=True,
    )
    print("  Base 오답 주요 태그:", dict(err_tag_cnt.most_common(6)), flush=True)

    print(f"[2/4] Base 오답 {len(error_qids)}건에 대해 최소 수정(Minimal Edit) 생성 중...", flush=True)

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
        edited = call_luna(
            token,
            args.model,
            [{"role": "system", "content": MINEDIT_SYSTEM}, {"role": "user", "content": user_msg}],
        )
        return qid, edited

    edited_map: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=min(12, args.workers)) as pool:
        futs = {pool.submit(edit_one, q): q for q in error_qids}
        for idx, fut in enumerate(as_completed(futs), 1):
            qid, ans = fut.result()
            edited_map[qid] = ans
            if idx % 30 == 0 or idx == len(error_qids):
                print(f"  최소 수정 생성 {idx}/{len(error_qids)}", flush=True)

    print("[3/4] 최소 수정 교정본 pure_llm 품질 검증 게이트...", flush=True)
    gate_preds_path = args.exp_dir / "judged_pure_llm/minedit_gate_preds.jsonl"
    gate_rows = [
        {
            "run": "minedit_gate",
            "question_id": qid,
            "status": "ok",
            "answer": edited_map[qid],
            "document_ids": [raw_rows[qid]["document_id"]],
        }
        for qid in error_qids
    ]
    write_jsonl(gate_preds_path, gate_rows)
    gate_scores = run_pure_judge(
        key_path,
        gate_preds_path,
        args.exp_dir / "judged_pure_llm/minedit_gate_p1",
        args.model,
        args.workers,
    )

    passed_edit_qids = [q for q in error_qids if gate_scores[q]["grade"] == "완전 충족"]
    failed_edit_qids = [q for q in error_qids if gate_scores[q]["grade"] != "완전 충족"]
    print(
        f"  품질 게이트 Pass 1: {len(passed_edit_qids)}/{len(error_qids)} ({100.0*len(passed_edit_qids)/max(1,len(error_qids)):.1f}%) 완전 충족",
        flush=True,
    )

    # 1차 실패분은 1회 자동 재보정
    if failed_edit_qids:
        print(f"  미통과 {len(failed_edit_qids)}건 1회 재보정 중...", flush=True)
        repaired_map: dict[int, str] = {}

        def repair_one(qid: int) -> tuple[int, str]:
            row = raw_rows[qid]
            sc = gate_scores[qid]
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
                "지적된 누락·오류만 정확히 보완해 최종 답 1개만 간결하게 출력하세요."
            )
            ans = call_luna(
                token,
                args.model,
                [{"role": "system", "content": MINEDIT_SYSTEM}, {"role": "user", "content": user_msg}],
            )
            return qid, ans

        with ThreadPoolExecutor(max_workers=min(12, len(failed_edit_qids))) as pool:
            for qid, ans in pool.map(repair_one, failed_edit_qids):
                repaired_map[qid] = ans

        gate_p2_preds = args.exp_dir / "judged_pure_llm/minedit_gate_p2_preds.jsonl"
        write_jsonl(
            gate_p2_preds,
            [
                {
                    "run": "minedit_gate_p2",
                    "question_id": qid,
                    "status": "ok",
                    "answer": repaired_map[qid],
                    "document_ids": [raw_rows[qid]["document_id"]],
                }
                for qid in failed_edit_qids
            ],
        )
        gate_p2_scores = run_pure_judge(
            key_path,
            gate_p2_preds,
            args.exp_dir / "judged_pure_llm/minedit_gate_p2",
            args.model,
            args.workers,
        )
        for qid in failed_edit_qids:
            if gate_p2_scores[qid]["grade"] == "완전 충족":
                edited_map[qid] = repaired_map[qid]
                passed_edit_qids.append(qid)

    passed_edit_qids = sorted(set(passed_edit_qids))
    print(
        f"[4/4] 최종 학습 데이터 조립: 교정(Minimal-Edit 완전충족)={len(passed_edit_qids)}건 + 정상(Base Self-distill)={len(correct_qids)}건",
        flush=True,
    )

    final_rows: list[dict[str, Any]] = []
    for qid in passed_edit_qids:
        msgs = build_oracle_messages(qa_map[qid], docs, baseline_cfg)
        msgs.append({"role": "assistant", "content": edited_map[qid]})
        final_rows.append(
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
    for qid in correct_qids:
        base_ans = base_preds[qid]["answer"]
        msgs = build_oracle_messages(qa_map[qid], docs, baseline_cfg)
        msgs.append({"role": "assistant", "content": base_ans})
        final_rows.append(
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

    rng = random.Random(args.seed)
    rng.shuffle(final_rows)

    out_jsonl = ds_dir / "train_minedit_v2.jsonl"
    write_jsonl(out_jsonl, final_rows)

    avg_edit_len = (
        sum(len(r["gold_answer"]) for r in final_rows if r["source_type"] == "minimal_edit_error")
        / max(1, len(passed_edit_qids))
    )
    avg_self_len = (
        sum(len(r["gold_answer"]) for r in final_rows if r["source_type"] == "self_distill_correct")
        / max(1, len(correct_qids))
    )
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(final_rows),
        "minimal_edit_rows": len(passed_edit_qids),
        "self_distill_rows": len(correct_qids),
        "dropped_unverified_errors": len(error_qids) - len(passed_edit_qids),
        "edit_gate_pass_rate_pct": round(100.0 * len(passed_edit_qids) / max(1, len(error_qids)), 2),
        "avg_chars_minimal_edit": round(avg_edit_len, 1),
        "avg_chars_self_distill": round(avg_self_len, 1),
        "base_train210_full_count": len(correct_qids),
        "base_train210_error_tags": dict(err_tag_cnt.most_common()),
    }
    (ds_dir / "train_minedit_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE] {out_jsonl} 저장 완료: {summary}", flush=True)


if __name__ == "__main__":
    main()
