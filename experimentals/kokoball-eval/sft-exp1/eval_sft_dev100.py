"""SFT Dev 100 기준선 추출, 채점 전 검증 및 2x2 비교 도구 (v2)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any

PASS_GRADE = "완전 충족"
PENDING_GRADE = "보류"
THINK_RE = re.compile(r"</?think>", re.IGNORECASE)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_target_ids(path: Path) -> list[int]:
    ids = [int(x) for x in read_json(path)]
    if len(ids) != len(set(ids)):
        raise ValueError(f"중복 ID 존재: {path}")
    return ids


def extract_grade(qrow: dict[str, Any]) -> str:
    grade = qrow.get("grade") or (qrow.get("auto") or {}).get("grade") or "기타"
    return str(grade)


def extract_errors(qrow: dict[str, Any]) -> list[str]:
    auto = qrow.get("auto") or {}
    errs = auto.get("errors")
    if not errs:
        errs = (auto.get("detail") or {}).get("errors") or []
    seen: list[str] = []
    for e in errs:
        s = str(e).strip()
        if s and s not in seen:
            seen.append(s)
    return seen


def extract_reason(qrow: dict[str, Any]) -> str:
    auto = qrow.get("auto") or {}
    return str((auto.get("detail") or {}).get("reason") or "").strip()


def extract_pending_ids(score_obj: dict[str, Any], want_ids: set[int]) -> set[int]:
    pending: set[int] = set()
    rn = score_obj.get("review_needed")
    if isinstance(rn, dict):
        for x in rn.get("question_ids") or []:
            qid = int(x)
            if qid in want_ids:
                pending.add(qid)
    for q in score_obj.get("questions", []):
        qid = int(q["question_id"])
        if qid in want_ids and extract_grade(q) == PENDING_GRADE:
            pending.add(qid)
    return pending


def check_protocol_and_judge(base_obj: dict[str, Any], exp_obj: dict[str, Any]) -> list[str]:
    mismatches: list[str] = []
    bp, ep = base_obj.get("protocol") or {}, exp_obj.get("protocol") or {}
    for k in ("key", "policy", "judge_prompt", "scoring_version", "mode"):
        if k in bp or k in ep:
            if bp.get(k) != ep.get(k):
                mismatches.append(f"protocol.{k}: {bp.get(k)!r} != {ep.get(k)!r}")
    bj, ej = base_obj.get("judge") or {}, exp_obj.get("judge") or {}
    for k in ("model", "revision", "temperature"):
        if k in bj or k in ej:
            if bj.get(k) != ej.get(k):
                mismatches.append(f"judge.{k}: {bj.get(k)!r} != {ej.get(k)!r}")
    return mismatches


def compute_answer_sha(row: dict[str, Any]) -> str:
    if row.get("answer_sha256"):
        return str(row["answer_sha256"])
    return sha256(str(row.get("answer") or "").encode("utf-8")).hexdigest()


def token_stats(values: list[int]) -> dict[str, float | int] | None:
    if not values:
        return None
    return {
        "mean": round(sum(values) / len(values), 1),
        "median": round(float(statistics.median(values)), 1),
        "max": max(values),
    }


def length_bucket(input_tokens: int | None, low: int = 2000, high: int = 4000) -> str:
    if input_tokens is None:
        return "unknown"
    if input_tokens <= low:
        return "<=2k"
    if input_tokens <= high:
        return "2k-4k"
    return ">4k"


def detect_repetition(text: str) -> str | None:
    """모델 출력에서 반복 행이나 n-gram 루프 발생 여부를 감지한다."""
    if not text:
        return None
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 20]
    if lines:
        top_line, cnt = Counter(lines).most_common(1)[0]
        if cnt >= 3:
            return f"동일 행 {cnt}회 반복: {top_line[:40]}"
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) >= 120:
        win = 30
        counts: Counter[str] = Counter()
        for i in range(0, len(compact) - win + 1, 10):
            counts[compact[i : i + win]] += 1
        top_seg, cnt = counts.most_common(1)[0]
        if cnt >= 4:
            return f"구간 {cnt}회 반복: {top_seg}"
    return None


def cmd_extract_base(args: argparse.Namespace) -> int:
    ids = load_target_ids(Path(args.ids))
    want = set(ids)

    score_obj = read_json(Path(args.score))
    q_by_id = {int(q["question_id"]): q for q in score_obj.get("questions", [])}
    missing_score = [qid for qid in ids if qid not in q_by_id]
    if missing_score:
        raise ValueError(f"채점 파일 누락 ID ({len(missing_score)}건): {missing_score[:10]}")

    ordered_questions = [q_by_id[qid] for qid in ids]
    out_score = dict(score_obj)
    out_score["questions"] = ordered_questions
    if "review_needed" in out_score and isinstance(out_score["review_needed"], dict):
        rn_ids = [int(x) for x in out_score["review_needed"].get("question_ids", []) if int(x) in want]
        out_score["review_needed"] = {"count": len(rn_ids), "question_ids": rn_ids}

    out_dir = Path(args.out_dir)
    base_score_path = out_dir / "base_p0_dev100_score.json"
    write_json(base_score_path, out_score)

    preds = read_jsonl(Path(args.preds))
    pred_by_id: dict[int, dict[str, Any]] = {}
    for row in preds:
        qid = int(row["question_id"])
        if qid in want:
            pred_by_id[qid] = row
    missing_pred = [qid for qid in ids if qid not in pred_by_id]
    if missing_pred:
        raise ValueError(f"예측 파일 누락 ID ({len(missing_pred)}건): {missing_pred[:10]}")

    ordered_preds = [pred_by_id[qid] for qid in ids]
    base_pred_path = out_dir / "base_p0_dev100_predictions.jsonl"
    write_jsonl(base_pred_path, ordered_preds)

    grades = Counter(extract_grade(q) for q in ordered_questions)
    err_tags = Counter(e for q in ordered_questions for e in extract_errors(q))
    buckets = Counter(
        length_bucket(pred_by_id[qid].get("input_tokens"), args.bucket_low, args.bucket_high)
        for qid in ids
    )
    pass_cnt = grades.get(PASS_GRADE, 0)

    print(f"[extract-base] OK -> {base_score_path}")
    print(f"[extract-base] OK -> {base_pred_path}")
    print(f"  총원: {len(ids)} | 완전 충족: {pass_cnt}/{len(ids)} ({pass_cnt / len(ids) * 100:.1f}%)")
    print(f"  등급 분포: {dict(grades)}")
    print(f"  길이 버킷(input_tokens {args.bucket_low}/{args.bucket_high}): {dict(buckets)}")
    print(f"  오류 태그(상위): {err_tags.most_common()}")
    return 0


def summarize_train_log(summary_path: Path) -> dict[str, Any]:
    data = read_json(summary_path)
    history = data.get("log_history") or []
    step_logs = [h for h in history if "loss" in h]
    by_epoch: dict[int, list[float]] = defaultdict(list)
    grad_norms: list[tuple[int, float]] = []

    for h in step_logs:
        ep = int(float(h.get("epoch", 0)) - 1e-9) + 1
        by_epoch[max(1, ep)].append(float(h["loss"]))
        if "grad_norm" in h and h["grad_norm"] is not None:
            grad_norms.append((int(h.get("step", 0)), float(h["grad_norm"])))

    epoch_summary = {
        f"epoch_{ep}": {
            "count": len(vals),
            "first": round(vals[0], 4),
            "last": round(vals[-1], 4),
            "min": round(min(vals), 4),
            "mean": round(sum(vals) / len(vals), 4),
        }
        for ep, vals in sorted(by_epoch.items())
    }
    max_gn = max(grad_norms, key=lambda x: x[1]) if grad_norms else None
    spikes = [(s, round(g, 3)) for s, g in grad_norms if g >= 5.0]
    return {
        "global_step": data.get("global_step"),
        "training_loss": data.get("training_loss"),
        "epochs": epoch_summary,
        "max_grad_norm": {"step": max_gn[0], "value": round(max_gn[1], 3)} if max_gn else None,
        "grad_norm_spikes_ge_5": spikes,
    }


def cmd_precheck(args: argparse.Namespace) -> int:
    ids = load_target_ids(Path(args.ids))
    want = set(ids)
    raw_rows = read_jsonl(Path(args.preds))

    seen_counts: Counter[int] = Counter()
    latest_any: dict[int, dict[str, Any]] = {}
    latest_ok: dict[int, dict[str, Any]] = {}
    extra_ids: list[int] = []

    for row in raw_rows:
        qid = int(row["question_id"])
        if qid not in want:
            extra_ids.append(qid)
            continue
        seen_counts[qid] += 1
        latest_any[qid] = row
        if row.get("status") == "ok" and str(row.get("answer", "")).strip():
            latest_ok[qid] = row

    dups = {qid: c for qid, c in seen_counts.items() if c > 1}
    missing = [qid for qid in ids if qid not in latest_any]

    clean_rows: list[dict[str, Any]] = []
    bad_status: list[int] = []
    length_cuts: list[int] = []
    think_leaks: list[int] = []
    rep_issues: list[tuple[int, str]] = []

    for qid in ids:
        row = latest_ok.get(qid) or latest_any.get(qid)
        if row is None:
            continue
        clean_rows.append(row)
        ans = str(row.get("answer") or "")
        if row.get("status") != "ok" or not ans.strip():
            bad_status.append(qid)
        if row.get("finish_reason") == "length":
            length_cuts.append(qid)
        if THINK_RE.search(ans):
            think_leaks.append(qid)
        rep = detect_repetition(ans)
        if rep:
            rep_issues.append((qid, rep))

    sha_mismatches: list[int] = []
    same_answer_ids: list[int] = []
    base_gen_toks: list[int] = []
    exp_gen_toks = [int(r["generated_tokens"]) for r in clean_rows if r.get("generated_tokens") is not None]

    if args.base_preds:
        base_map = {int(r["question_id"]): r for r in read_jsonl(Path(args.base_preds))}
        for row in clean_rows:
            qid = int(row["question_id"])
            b = base_map.get(qid)
            if not b:
                continue
            if row.get("context_sha256") != b.get("context_sha256"):
                sha_mismatches.append(qid)
            if compute_answer_sha(row) == compute_answer_sha(b):
                same_answer_ids.append(qid)
            if b.get("generated_tokens") is not None:
                base_gen_toks.append(int(b["generated_tokens"]))

    out_clean = Path(args.out_clean) if args.out_clean else Path(args.preds).with_name(
        Path(args.preds).stem + "_clean.jsonl"
    )
    write_jsonl(out_clean, clean_rows)

    collapse_ids = sorted(set(bad_status) | set(length_cuts) | set(think_leaks))
    gate_collapse_warn = len(collapse_ids) >= args.collapse_limit

    print(f"[precheck] 원본 행: {len(raw_rows)} -> 정제 저장: {len(clean_rows)}/{len(ids)} ({out_clean})")
    print(f"  중복 ID: {len(dups)}건 {list(dups.items())[:10]}")
    print(f"  누락 ID: {len(missing)}건 {missing[:10]} | 범위 외 ID: {len(extra_ids)}건")
    print(f"  context_sha256 불일치: {len(sha_mismatches)}건 {sha_mismatches[:10]}")
    print(f"  status!=ok/빈답변: {len(bad_status)}건 {bad_status[:10]}")
    print(f"  finish_reason=length: {len(length_cuts)}건 {length_cuts[:10]}")
    print(f"  <think> 태그 누출: {len(think_leaks)}건 {think_leaks[:10]}")
    print(f"  반복 출력 의심: {len(rep_issues)}건 {rep_issues[:5]}")

    exp_tok_stat = token_stats(exp_gen_toks)
    if exp_tok_stat:
        print(f"  출력 토큰(Exp): mean={exp_tok_stat['mean']}, median={exp_tok_stat['median']}, max={exp_tok_stat['max']}")

    if args.base_preds and clean_rows:
        same_ratio = len(same_answer_ids) / len(clean_rows)
        same_warn = same_ratio >= args.same_answer_warn_ratio
        print(
            f"  Base(P0) 완전 동일 답변: {len(same_answer_ids)}/{len(clean_rows)} ({same_ratio * 100:.1f}%)"
            + (" -> WARN: LoRA 미반영/침묵 실패 의심" if same_warn else "")
        )
        base_tok_stat = token_stats(base_gen_toks)
        if base_tok_stat and exp_tok_stat:
            diff_mean = round(float(exp_tok_stat["mean"]) - float(base_tok_stat["mean"]), 1)
            print(
                f"  출력 토큰(Base): mean={base_tok_stat['mean']}, median={base_tok_stat['median']}, "
                f"max={base_tok_stat['max']} (평균 변화 {diff_mean:+.1f} tok)"
            )

    print(
        f"  [사전 게이트] 생성 붕괴 합계={len(collapse_ids)}건 "
        f"(경고선 >={args.collapse_limit}건) -> {'WARN: 학습 불안정 점검 필요' if gate_collapse_warn else 'PASS'}"
    )

    if args.train_summary:
        ts = summarize_train_log(Path(args.train_summary))
        print("\n[train_summary.json 분석]")
        print(f"  global_step={ts['global_step']} | training_loss={ts['training_loss']}")
        for ep, stat in ts["epochs"].items():
            print(f"  {ep}: first={stat['first']}, last={stat['last']}, min={stat['min']}, mean={stat['mean']}")
        print(f"  max_grad_norm={ts['max_grad_norm']} | spikes(>=5.0)={ts['grad_norm_spikes_ge_5']}")

    if missing or sha_mismatches:
        print("\n[ERROR] 누락 ID 또는 context_sha256 불일치가 있어 채점을 중단하세요.", file=sys.stderr)
        return 1
    return 0


def clip_text(text: str, limit: int = 500) -> str:
    text = text.strip().replace("\r\n", "\n")
    return text if len(text) <= limit else text[:limit] + " ... (생략)"


def cmd_compare(args: argparse.Namespace) -> int:
    ids = load_target_ids(Path(args.ids))
    want = set(ids)
    base_score_obj = read_json(Path(args.base_score))
    exp_score_obj = read_json(Path(args.exp_score))

    base_score = {int(q["question_id"]): q for q in base_score_obj.get("questions", [])}
    exp_score = {int(q["question_id"]): q for q in exp_score_obj.get("questions", [])}
    base_preds = {int(r["question_id"]): r for r in read_jsonl(Path(args.base_preds))}
    exp_preds = {int(r["question_id"]): r for r in read_jsonl(Path(args.exp_preds))}

    for name, m in [("base_score", base_score), ("exp_score", exp_score)]:
        miss = [qid for qid in ids if qid not in m]
        if miss:
            raise ValueError(f"{name}에 SFT Dev ID 누락 ({len(miss)}건): {miss[:10]}")

    judge_mismatches = check_protocol_and_judge(base_score_obj, exp_score_obj)
    exp_pending_set = extract_pending_ids(exp_score_obj, want)

    improved: list[int] = []
    regressed: list[int] = []
    stuck: list[int] = []
    kept: list[int] = []
    pending_from_pass: list[int] = []
    pending_from_fail: list[int] = []

    grade_matrix: dict[str, Counter[str]] = defaultdict(Counter)
    bucket_stats: dict[str, Counter[str]] = defaultdict(Counter)

    base_errs: Counter[str] = Counter()
    exp_errs: Counter[str] = Counter()
    resolved_errs: Counter[str] = Counter()
    introduced_errs: Counter[str] = Counter()
    persisted_errs: Counter[str] = Counter()

    for qid in ids:
        bq, eq = base_score[qid], exp_score[qid]
        bg, eg = extract_grade(bq), extract_grade(eq)
        b_pass = bg == PASS_GRADE
        e_pending = qid in exp_pending_set
        e_pass = (eg == PASS_GRADE) and not e_pending

        grade_matrix[bg][eg] += 1
        bkt = length_bucket(
            (base_preds.get(qid) or {}).get("input_tokens"), args.bucket_low, args.bucket_high
        )
        bucket_stats[bkt]["total"] += 1
        if b_pass:
            bucket_stats[bkt]["base_pass"] += 1
        if e_pass:
            bucket_stats[bkt]["exp_pass"] += 1

        if e_pending:
            bucket_stats[bkt]["pending"] += 1
            if b_pass:
                pending_from_pass.append(qid)
            else:
                pending_from_fail.append(qid)
        elif not b_pass and e_pass:
            improved.append(qid)
            bucket_stats[bkt]["improved"] += 1
        elif b_pass and not e_pass:
            regressed.append(qid)
            bucket_stats[bkt]["regressed"] += 1
        elif not b_pass and not e_pass:
            stuck.append(qid)
            bucket_stats[bkt]["stuck"] += 1
        else:
            kept.append(qid)
            bucket_stats[bkt]["kept"] += 1

        b_set = set(extract_errors(bq))
        e_set = set(extract_errors(eq))
        for e in b_set:
            base_errs[e] += 1
        for e in e_set:
            exp_errs[e] += 1
        for e in b_set - e_set:
            resolved_errs[e] += 1
        for e in e_set - b_set:
            introduced_errs[e] += 1
        for e in b_set & e_set:
            persisted_errs[e] += 1

    pending_review = sorted(pending_from_pass + pending_from_fail)
    base_pass_total = len(kept) + len(regressed) + len(pending_from_pass)
    exp_pass_total = len(kept) + len(improved)
    delta = exp_pass_total - base_pass_total

    worst_case_regressed = len(regressed) + len(pending_from_pass)
    rollback_needed = len(regressed) > args.regression_limit
    worst_case_rollback = worst_case_regressed > args.regression_limit

    all_tags = sorted(set(base_errs) | set(exp_errs), key=lambda t: (-base_errs[t], t))

    lines: list[str] = [
        f"# {args.exp_name} vs Base(P0) 비교 리포트 (`SFT Dev {len(ids)}`)",
        "",
    ]
    if judge_mismatches:
        lines.append("> **[WARNING: Judge/Protocol Mismatch]** Base와 Exp 채점 조건이 다릅니다. 채점기 편향 여부를 확인(교차 채점)한 뒤 판정하세요:")
        for m in judge_mismatches:
            lines.append(f"> - `{m}`")
        lines.append("")
    if pending_review:
        lines.append(
            f"> **[PROVISIONAL: 보류 {len(pending_review)}건 포함]** 사람 검토 확정 전 잠정 집계입니다 "
            f"(Base 정답→보류 `{len(pending_from_pass)}`건, Base 오답→보류 `{len(pending_from_fail)}`건: `{pending_review}`)."
        )
        lines.append("")

    gate_label = "ROLLBACK 권고 (Epoch 2 체크포인트 단독 재추론)" if rollback_needed else (
        "PROVISIONAL (보류 확정 결과에 따라 ROLLBACK 가능)" if worst_case_rollback else "PASS"
    )

    lines += [
        "## 1. 핵심 요약 및 사전 게이트 판정",
        f"- **정답률 변화**: `Base(P0)` **{base_pass_total}/{len(ids)} ({base_pass_total / len(ids) * 100:.1f}%)** → `{args.exp_name}` **{exp_pass_total}/{len(ids)} ({exp_pass_total / len(ids) * 100:.1f}%)** (**{delta:+d}건**, 보류 `{len(pending_review)}`건 별도)",
        f"- **2×2 전이**: 개선(오답→정답) **`+{len(improved)}`** | 확정 회귀(정답→오답) **`-{len(regressed)}`** | 고착(오답→오답) `{len(stuck)}` | 유지(정답→정답) `{len(kept)}` | 보류 `{len(pending_review)}`",
        f"- **정상 회귀 게이트 (`<={args.regression_limit}`건)**: **`{gate_label}`** (확정 `{len(regressed)}`건 / 최악 가정 `{worst_case_regressed}`건)",
        "",
        "## 2. 2×2 및 3×3 등급 전이표",
        "",
        "| Base(P0) \\ Exp | 정답 (`완전 충족`) | 확정 오답 (`부분+미흡`) | 보류 (`검토 필요`) | 합계 |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| **정답 (`완전 충족`)** | {len(kept)} (유지) | **{len(regressed)} (회귀)** | {len(pending_from_pass)} | {base_pass_total} |",
        f"| **오답** | **{len(improved)} (개선)** | {len(stuck)} (고착) | {len(pending_from_fail)} | {len(ids) - base_pass_total} |",
        f"| **합계** | {exp_pass_total} | {len(regressed) + len(stuck)} | {len(pending_review)} | {len(ids)} |",
        "",
        "| Base 등급 \\ Exp 등급 | 완전 충족 | 부분 충족 | 미흡 | 보류/기타 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for bg in ["완전 충족", "부분 충족", "미흡"]:
        row = grade_matrix[bg]
        other = sum(v for k, v in row.items() if k not in ("완전 충족", "부분 충족", "미흡"))
        lines.append(f"| **{bg}** | {row['완전 충족']} | {row['부분 충족']} | {row['미흡']} | {other} |")

    lines += [
        "",
        "## 3. 길이 버킷별 성능 변화",
        f"*기준: `Base(P0)` 추론 `input_tokens` (시스템 프롬프트·Qwen3 채팅 템플릿 포함, 경계 `{args.bucket_low}/{args.bucket_high}`)*",
        "",
        "| 길이 버킷 | 문항 수 | Base 정답 | Exp 정답 | 순증감 | 개선 (+) / 회귀 (-) / 보류 |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for bkt in ["<=2k", "2k-4k", ">4k", "unknown"]:
        st = bucket_stats.get(bkt)
        if not st:
            continue
        d = st["exp_pass"] - st["base_pass"]
        lines.append(
            f"| `{bkt}` | {st['total']} | {st['base_pass']} | {st['exp_pass']} | {d:+d} | `+{st['improved']}` / `-{st['regressed']}` / `{st['pending']}` |"
        )

    lines += [
        "",
        "## 4. 오류 태그별 순전이 (중복 태그 기준)",
        "",
        "| 오류 태그 | Base(P0) | Exp | 순증감 | 해결(-) | 신규(+) | 유지 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag in all_tags:
        b_c, e_c = base_errs[tag], exp_errs[tag]
        lines.append(
            f"| {tag} | {b_c} | {e_c} | {e_c - b_c:+d} | -{resolved_errs[tag]} | +{introduced_errs[tag]} | {persisted_errs[tag]} |"
        )

    def append_examples(title: str, qids: list[int]) -> None:
        lines.extend(["", f"## {title} (총 {len(qids)}건 중 최대 {args.max_examples}건)"])
        if not qids:
            lines.append("- 해당 문항 없음")
            return
        for qid in qids[: args.max_examples]:
            bp, ep = base_preds.get(qid, {}), exp_preds.get(qid, {})
            bq, eq = base_score[qid], exp_score[qid]
            q_text = bp.get("question") or ep.get("question") or ""
            lines.extend([
                "",
                f"### `qid={qid}` ({extract_grade(bq)} → {extract_grade(eq)})",
                f"- **질문**: {q_text}",
                f"- **Base(P0) 오류/사유**: `{extract_errors(bq)}` / {extract_reason(bq)}",
                f"- **Base(P0) 답변**: {clip_text(str(bp.get('answer', '')))}",
                f"- **{args.exp_name} 오류/사유**: `{extract_errors(eq)}` / {extract_reason(eq)}",
                f"- **{args.exp_name} 답변**: {clip_text(str(ep.get('answer', '')))}",
            ])

    append_examples("5. 대표 개선 사례 (오답 → 정답)", improved)
    append_examples("6. 대표 회귀 사례 (정답 → 오답)", regressed)
    if pending_review:
        append_examples("6-1. 사람 검토 필요 사례 (보류)", pending_review)

    lines.extend([
        "",
        "## 7. `SFT-실험-일지.md` 6번 비교 보드 붙여넣기용 행",
        f"| **`{args.exp_name}`** | {args.target_desc} | {args.train_desc} / `Dev {len(ids)}` | **`{exp_pass_total}/{len(ids)} ({exp_pass_total / len(ids) * 100:.1f}%)`** *(+{len(improved)} / -{len(regressed)}, 보류 {len(pending_review)})* | 개선 {improved[:5]} / 회귀 {regressed[:5]} |",
    ])

    report_path = Path(args.out_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_json = {
        "exp_name": args.exp_name,
        "total": len(ids),
        "judge_mismatches": judge_mismatches,
        "base_pass": base_pass_total,
        "exp_pass": exp_pass_total,
        "delta": delta,
        "matrix_2x2": {
            "improved": improved,
            "regressed": regressed,
            "stuck": stuck,
            "kept": kept,
            "pending_review": pending_review,
            "pending_from_pass": pending_from_pass,
            "pending_from_fail": pending_from_fail,
        },
        "regression_gate_limit": args.regression_limit,
        "worst_case_regressed": worst_case_regressed,
        "rollback_recommended": rollback_needed,
        "worst_case_rollback": worst_case_rollback,
        "error_tags": {
            t: {
                "base": base_errs[t],
                "exp": exp_errs[t],
                "delta": exp_errs[t] - base_errs[t],
                "resolved": resolved_errs[t],
                "introduced": introduced_errs[t],
                "persisted": persisted_errs[t],
            }
            for t in all_tags
        },
    }
    if args.out_json:
        write_json(Path(args.out_json), summary_json)

    print(f"[compare] OK -> {report_path}")
    if judge_mismatches:
        print(f"  [WARNING: Judge/Protocol Mismatch] {judge_mismatches}")
    if pending_review:
        print(f"  [PROVISIONAL] 보류 {len(pending_review)}건 (Base정답->보류 {len(pending_from_pass)}건): {pending_review}")
    print(f"  Base {base_pass_total}/{len(ids)} -> {args.exp_name} {exp_pass_total}/{len(ids)} ({delta:+d})")
    print(f"  개선 +{len(improved)} | 회귀 -{len(regressed)} | 고착 {len(stuck)} | 유지 {len(kept)} | 보류 {len(pending_review)}")
    print(f"  정상 회귀 게이트: {gate_label}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SFT Dev 100 평가 자동화 유틸리티 (v2)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-base", help="pre_dev_core에서 SFT Dev 100 기준 파일 추출")
    p_ext.add_argument("--ids", required=True)
    p_ext.add_argument("--score", required=True)
    p_ext.add_argument("--preds", required=True)
    p_ext.add_argument("--out-dir", required=True)
    p_ext.add_argument("--bucket-low", type=int, default=2000)
    p_ext.add_argument("--bucket-high", type=int, default=4000)
    p_ext.set_defaults(func=cmd_extract_base)

    p_pre = sub.add_parser("precheck", help="채점 전 예측 파일 정제·무결성·학습로그 검수")
    p_pre.add_argument("--ids", required=True)
    p_pre.add_argument("--preds", required=True)
    p_pre.add_argument("--base-preds")
    p_pre.add_argument("--train-summary")
    p_pre.add_argument("--out-clean")
    p_pre.add_argument("--collapse-limit", type=int, default=2)
    p_pre.add_argument("--same-answer-warn-ratio", type=float, default=0.70)
    p_pre.set_defaults(func=cmd_precheck)

    p_cmp = sub.add_parser("compare", help="Base(P0) vs Exp 2x2 비교 리포트 생성")
    p_cmp.add_argument("--ids", required=True)
    p_cmp.add_argument("--base-score", required=True)
    p_cmp.add_argument("--exp-score", required=True)
    p_cmp.add_argument("--base-preds", required=True)
    p_cmp.add_argument("--exp-preds", required=True)
    p_cmp.add_argument("--out-md", required=True)
    p_cmp.add_argument("--out-json")
    p_cmp.add_argument("--exp-name", default="Exp 1")
    p_cmp.add_argument("--target-desc", default="4대 약점 균형 + 정상 대조")
    p_cmp.add_argument("--train-desc", default="`251`건 (`163` 정제 + `88` 정상)")
    p_cmp.add_argument("--regression-limit", type=int, default=4)
    p_cmp.add_argument("--max-examples", type=int, default=5)
    p_cmp.add_argument("--bucket-low", type=int, default=2000)
    p_cmp.add_argument("--bucket-high", type=int, default=4000)
    p_cmp.set_defaults(func=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())