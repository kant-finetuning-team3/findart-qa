"""Step 8: Aggregate 3-way Dev 90 results, select single winner E*, write report.md (공통 기록 3요소), and validate run_manifest.json."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import load_baseline, validate_run_manifest  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import corpus as eval_corpus, load  # noqa: E402

CONFIG_DEFAULT = Path(__file__).resolve().parent / "configs" / "sft_3way_v1.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize_eval(
    label: str,
    tag: str,
    scores_path: Path,
    preds_path: Path,
    bucket_by_qid: dict[int, str],
    base_scores: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    scores = {int(r["question_id"]): r for r in read_jsonl(scores_path)}
    preds = {int(r["question_id"]): r for r in read_jsonl(preds_path)}
    grade_cnt = Counter(r["grade"] for r in scores.values())
    err_cnt = Counter(err for r in scores.values() for err in (r.get("errors") or []))
    bucket_full: dict[str, int] = defaultdict(int)
    bucket_total: dict[str, int] = defaultdict(int)
    for qid, sc in scores.items():
        b = bucket_by_qid[qid]
        bucket_total[b] += 1
        if sc["grade"] == "완전 충족":
            bucket_full[b] += 1

    improved_qids: list[int] = []
    regressed_qids: list[int] = []
    normal_regressed_qids: list[int] = []
    if base_scores is not None:
        for qid, sc in scores.items():
            bg = base_scores[qid]["grade"]
            cg = sc["grade"]
            if bg != "완전 충족" and cg == "완전 충족":
                improved_qids.append(qid)
            elif bg == "완전 충족" and cg != "완전 충족":
                regressed_qids.append(qid)
                if bucket_by_qid[qid] == "normal":
                    normal_regressed_qids.append(qid)

    out_toks = [int(p.get("generated_tokens") or 0) for p in preds.values()]
    trunc_cnt = sum(1 for p in preds.values() if p.get("generation_truncated"))
    n = len(scores)
    full = grade_cnt.get("완전 충족", 0)
    return {
        "label": label,
        "tag": tag,
        "total": n,
        "full": full,
        "full_pct": round(100.0 * full / n, 1) if n else 0.0,
        "partial": grade_cnt.get("부분 충족", 0),
        "fail": grade_cnt.get("미흡", 0),
        "hold": grade_cnt.get("판정 보류", 0),
        "avg_out_tokens": round(sum(out_toks) / len(out_toks), 1) if out_toks else 0.0,
        "truncated": trunc_cnt,
        "errors": dict(err_cnt),
        "buckets": {
            b: {
                "full": bucket_full[b],
                "total": bucket_total[b],
                "pct": round(100.0 * bucket_full[b] / bucket_total[b], 1) if bucket_total[b] else 0.0,
            }
            for b in sorted(bucket_total)
        },
        "improved_count": len(improved_qids),
        "regressed_count": len(regressed_qids),
        "normal_regressed_count": len(normal_regressed_qids),
        "net_gain": len(improved_qids) - len(regressed_qids),
        "improved_qids": sorted(improved_qids),
        "regressed_qids": sorted(regressed_qids),
        "normal_regressed_qids": sorted(normal_regressed_qids),
        "_scores": scores,
        "_preds": preds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-way Dev 90 comparison report and run_manifest.json.")
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--commit", type=str, default="HEAD")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    data_root = REPO_ROOT / cfg["local_data_dir"]
    ds_dir = data_root / "dataset"
    evals_dir = data_root / "evals"
    judged_dir = data_root / "judged"

    dev_rows = read_jsonl(ds_dir / "dev_90.jsonl")
    bucket_by_qid = {int(r["question_id"]): r["bucket"] for r in dev_rows}
    dev_by_qid = {int(r["question_id"]): r for r in dev_rows}
    train_ids = load(ds_dir / "train_ids.json")
    dev_ids = load(ds_dir / "dev_ids.json")
    ds_summary = load(ds_dir / "dataset_summary.json")
    baseline_cfg = load_baseline(REPO_ROOT / cfg["baseline_config"])

    iso = load_train_dev_corpus(include_calibration=True)
    iso.assert_no_leakage(train_ids, dev_ids)
    _, docs = eval_corpus(REPO_ROOT / "data/prepared", "dev")

    candidates_spec = [
        ("Baseline (P0+greedy)", "baseline_dev90", None),
        ("Model A (단일 결합형 ep1)", "model_a_ep1_dev90", "runs/model_a_single/checkpoints/checkpoint-27"),
        ("Model A (단일 결합형 ep2)", "model_a_ep2_dev90", "runs/model_a_single/checkpoints/checkpoint-54"),
        ("Model A (단일 결합형 ep3)", "model_a_ep3_dev90", "runs/model_a_single/adapter_final"),
        ("Model B (2단계 커리큘럼 s2-ep1)", "model_b_s2ep1_dev90", "runs/model_b_stage2/checkpoints/checkpoint-19"),
        ("Model B (2단계 커리큘럼 s2-ep2)", "model_b_s2ep2_dev90", "runs/model_b_stage2/adapter_final"),
        ("Model C (저강도 표준LoRA ep2)", "model_c_ep2_dev90", "runs/model_c_lowlr_stdlora/adapter_final"),
    ]

    base_entry = summarize_eval(
        candidates_spec[0][0],
        candidates_spec[0][1],
        judged_dir / candidates_spec[0][1] / "scores.jsonl",
        evals_dir / candidates_spec[0][1] / "predictions.jsonl",
        bucket_by_qid,
        None,
    )
    all_entries: list[dict[str, Any]] = [base_entry]
    for label, tag, adapter_rel in candidates_spec[1:]:
        sp = judged_dir / tag / "scores.jsonl"
        pp = evals_dir / tag / "predictions.jsonl"
        if not sp.is_file() or not pp.is_file():
            continue
        ent = summarize_eval(label, tag, sp, pp, bucket_by_qid, base_entry["_scores"])
        ent["adapter_rel"] = adapter_rel
        all_entries.append(ent)

    sft_candidates = all_entries[1:]
    if not sft_candidates:
        raise RuntimeError("비교할 SFT 평가 결과가 없습니다.")

    # Select single winner E*: highest full count -> lowest normal_regressed_count -> lowest total errors
    winner = max(
        sft_candidates,
        key=lambda e: (e["full"], -e["normal_regressed_count"], -sum(e["errors"].values())),
    )

    model_a_best = max(
        [e for e in sft_candidates if e["tag"].startswith("model_a")],
        key=lambda e: (e["full"], -e["normal_regressed_count"]),
    )
    model_b_best = max(
        [e for e in sft_candidates if e["tag"].startswith("model_b")],
        key=lambda e: (e["full"], -e["normal_regressed_count"]),
    )

    # Extract concrete examples (2 improved, 2 regressed/unimproved) for winner
    imp_examples: list[dict[str, Any]] = []
    for qid in winner["improved_qids"][:3]:
        doc_id = dev_by_qid[qid]["expected_document_ids"][0]
        imp_examples.append(
            {
                "question_id": qid,
                "bucket": bucket_by_qid[qid],
                "question": dev_by_qid[qid]["question"],
                "base_grade": base_entry["_scores"][qid]["grade"],
                "base_errors": base_entry["_scores"][qid]["errors"],
                "base_answer": base_entry["_preds"][qid]["answer"],
                "winner_grade": winner["_scores"][qid]["grade"],
                "winner_answer": winner["_preds"][qid]["answer"],
                "doc_excerpt": docs[doc_id]["text"][:400],
            }
        )

    reg_qids = list(winner["regressed_qids"])
    if len(reg_qids) < 2:
        still_bad = [
            qid
            for qid, sc in winner["_scores"].items()
            if sc["grade"] != "완전 충족" and qid not in reg_qids
        ]
        reg_qids.extend(still_bad[: 2 - len(reg_qids)])

    reg_examples: list[dict[str, Any]] = []
    for qid in reg_qids[:3]:
        reg_examples.append(
            {
                "question_id": qid,
                "bucket": bucket_by_qid[qid],
                "question": dev_by_qid[qid]["question"],
                "base_grade": base_entry["_scores"][qid]["grade"],
                "base_answer": base_entry["_preds"][qid]["answer"],
                "winner_grade": winner["_scores"][qid]["grade"],
                "winner_errors": winner["_scores"][qid]["errors"],
                "winner_reason": winner["_scores"][qid]["reason"],
                "winner_answer": winner["_preds"][qid]["answer"],
            }
        )

    # Build run_manifest.json and validate via src.baseline
    manifest = {
        "run_id": f"{cfg['owner']}_{winner['tag']}",
        "base_model": baseline_cfg["model"],
        "revision": baseline_cfg["revision"],
        "adapter_path": f"{cfg['drive_folder']}/{winner['adapter_rel']}",
        "prompt_id": baseline_cfg["prompt_id"],
        "generation": {
            "thinking": baseline_cfg["generation"]["thinking"],
            "do_sample": baseline_cfg["generation"]["do_sample"],
            "temperature": baseline_cfg["generation"]["temperature"],
            "max_new_tokens": baseline_cfg["generation"]["max_new_tokens"],
            "sequence_budget": baseline_cfg["generation"]["sequence_budget"],
            "repetition_penalty": baseline_cfg["generation"]["repetition_penalty"],
            "seed_base": baseline_cfg["generation"]["seed_base"],
        },
        "train_ids": [int(x) for x in train_ids],
        "dev_ids": [int(x) for x in dev_ids],
        "leakage_checked": True,
        "dev_winner": winner["label"],
        "dev_full_rate_pct": winner["full_pct"],
    }
    validate_run_manifest(manifest)
    write_json(data_root / "run_manifest.json", manifest)

    # Clean JSON summary (strip internal dicts)
    clean_entries = [{k: v for k, v in e.items() if not k.startswith("_")} for e in all_entries]
    comparison_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": cfg["experiment_id"],
        "winner_tag": winner["tag"],
        "winner_label": winner["label"],
        "model_a_best_tag": model_a_best["tag"],
        "model_b_best_tag": model_b_best["tag"],
        "dataset_summary": ds_summary,
        "entries": clean_entries,
        "improved_examples": imp_examples,
        "regressed_or_unimproved_examples": reg_examples,
    }
    write_json(data_root / "3way_comparison.json", comparison_payload)

    # Render report.md matching docs/team-rules.md template
    lines: list[str] = [
        f"# 3-Way SFT 통제 비교 실험: Baseline vs 단일 결합형(A) vs 2단계 커리큘럼(B)",
        "",
        f"- **실행 ID / 날짜**: `{cfg['experiment_id']}` · `{cfg['created_date']}`",
        f"- **비교 기준선**: `configs/sft-baseline/v1.json` (`P0 + greedy`, `thinking=False`)",
        f"- **설정 · 코드 커밋**: `experimentals/chanyeongg3-design/sft/configs/sft_3way_v1.json` · `{args.commit}`",
        f"- **실행 산출물**: `{cfg['drive_folder']}/` (로컬: `{cfg['local_data_dir']}/`)",
        f"- **최종 Dev 90 1등 모델 (`E*`)**: **`{winner['label']}`** (`{winner['full']}/90`, `{winner['full_pct']}%`, Baseline 대비 `{winner['full'] - base_entry['full']:+d}`건 / `{winner['full_pct'] - base_entry['full_pct']:+.1f}%p`)",
        "",
        "## 1. 핵심 결과 요약 (동일 Dev 90 · `gpt-6-luna` 공식 채점)",
        "",
        "| 구분 | 세트 / 문항 수 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 개선 / 악화 (순증) | 정상군 회귀 | 평균 토큰 |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for e in all_entries:
        imp_str = "-" if e is base_entry else f"+{e['improved_count']} / -{e['regressed_count']} ({e['net_gain']:+d})"
        norm_str = "-" if e is base_entry else f"{e['normal_regressed_count']}건"
        mark = " **★**" if e is winner else ""
        lines.append(
            f"| {e['label']}{mark} | Dev {e['total']} | **{e['full']} ({e['full_pct']}%)** | {e['partial']} | {e['fail']} | {e['hold']} | {imp_str} | {norm_str} | {e['avg_out_tokens']} |"
        )

    lines.extend(
        [
            "",
            "### 버킷별 완전 충족률 비교 (대표 베스트 체크포인트 기준)",
            "",
            "| 버킷 (Dev 문항 수) | Baseline | Model A Best | Model B Best | 우승 모델 변화 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in sorted(base_entry["buckets"]):
        bt = base_entry["buckets"][b]["total"]
        bf = base_entry["buckets"][b]["full"]
        af = model_a_best["buckets"][b]["full"]
        b2f = model_b_best["buckets"][b]["full"]
        wf = winner["buckets"][b]["full"]
        lines.append(
            f"| `{b}` ({bt}) | {bf}/{bt} ({base_entry['buckets'][b]['pct']}%) | {af}/{bt} ({model_a_best['buckets'][b]['pct']}%) | {b2f}/{bt} ({model_b_best['buckets'][b]['pct']}%) | {wf - bf:+d}건 |"
        )

    all_tags = sorted(set(base_entry["errors"]) | set(model_a_best["errors"]) | set(model_b_best["errors"]))
    lines.extend(
        [
            "",
            "### 오류 태그 변화 (`policy.json` 기준)",
            "",
            "| 오류 태그 | Baseline | Model A Best | Model B Best | 우승 모델 증감 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for tag in all_tags:
        bc = base_entry["errors"].get(tag, 0)
        ac = model_a_best["errors"].get(tag, 0)
        b2c = model_b_best["errors"].get(tag, 0)
        wc = winner["errors"].get(tag, 0)
        lines.append(f"| `{tag}` | {bc} | {ac} | {b2c} | {wc - bc:+d} |")

    lines.extend(
        [
            "",
            "## 2. 공통 기록 3요소 (SFT 필수)",
            "",
            "1. **공략한 오류 유형**: FinDart 4대 약점(`요구 항목 누락`·`대상 행 누락`, `계산·방향 오류`, `대상·계정·사건·기간 혼동`, `단위·환산 오류`) + `지문 밖 주장/근거 한계 처리` 및 정상 대조군 유지.",
            f"2. **데이터 구성과 누수 검증**: `src.corpus.load_train_dev_corpus(include_calibration=True)`로 `Test(1,299)`·`calibration(57)`·이전 실험(`06-SFT-OptionA`) 공시 그룹을 완전 제외하고, `corpus.assert_no_leakage` 통과 (`Train 210` / `Dev 90` 공시 그룹 100% 비중복). 최소 구조화 정답 품질 게이트 `gpt-6-luna` 기준 완전 충족률 `{ds_summary['gold_gate_full_rate_pct']}%` 달성. Model A는 210건 일괄 3ep, Model B는 정상 90건 1ep → 약점 120+정상 리플레이 30건 2ep 분할.",
            "3. **실제 변화 사례 (원문 대조)**:",
        ]
    )
    for ex in imp_examples:
        lines.extend(
            [
                f"   - **개선 사례** (`question_id={ex['question_id']}`, `{ex['bucket']}`): {ex['question']}",
                f"     - Baseline (`{ex['base_grade']}`, 오류={ex['base_errors']}): {ex['base_answer'].replace(chr(10), ' ')}",
                f"     - Winner (`{ex['winner_grade']}`): {ex['winner_answer'].replace(chr(10), ' ')}",
            ]
        )
    for ex in reg_examples:
        lines.extend(
            [
                f"   - **악화·미개선 사례** (`question_id={ex['question_id']}`, `{ex['bucket']}`): {ex['question']}",
                f"     - Baseline (`{ex['base_grade']}`): {ex['base_answer'].replace(chr(10), ' ')}",
                f"     - Winner (`{ex['winner_grade']}`, 오류={ex['winner_errors']}): {ex['winner_answer'].replace(chr(10), ' ')} *(사유: {ex['winner_reason']})*",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. 재현 방법",
            "",
            "- 데이터 구축: `python experimentals/chanyeongg3-design/sft/dataset.py --stage curate` → `--stage refine`",
            "- Colab `L4` 학습: `train_sft.py` (`Assistant-Only Loss`, `use_rslora=True`, `r=16, alpha=32`, `batch=1, grad_accum=8`, `max_seq_len=8192`)",
            "- Colab `L4` 평가 & 로컬 채점: `eval_p0.py` (`configs/sft-baseline/v1.json`) → `run_official_judge_luna.py` (`gpt-6-luna`)",
            "- 다음 단계: 사용자 승인 후 `sft-test-200.json`에 최종 1등 모델 `E*` 딱 1회 평가 진행",
            "",
        ]
    )

    report_path = Path(__file__).resolve().parent / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # Mirror deliverables to 산출물/07-SFT-3Way-20261204/
    mirror_dir = (REPO_ROOT / cfg["local_mirror_dir"]).resolve()
    mirror_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report_path, mirror_dir / "report.md")
    shutil.copy2(data_root / "3way_comparison.json", mirror_dir / "3way_comparison.json")
    shutil.copy2(data_root / "run_manifest.json", mirror_dir / "run_manifest.json")
    shutil.copy2(ds_dir / "dataset_summary.json", mirror_dir / "dataset_summary.json")
    if (ds_dir / "preference_pairs.jsonl").is_file():
        shutil.copy2(ds_dir / "preference_pairs.jsonl", mirror_dir / "preference_pairs.jsonl")

    print(f"[DONE Step 8] Winner E* = {winner['label']} ({winner['full']}/90, {winner['full_pct']}%)")
    print(f"  - report.md: {report_path}")
    print(f"  - run_manifest.json: {data_root / 'run_manifest.json'}")
    print(f"  - mirror_dir: {mirror_dir}")


if __name__ == "__main__":
    main()
