"""v10 순수 SFT용 압축 한국어 4줄 <think> 하이브리드 + 동일 표 대칭 반례 데이터셋 조립기."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v6_targeted import _build_dev_records  # noqa: E402
from build_v8_rs_sft import verify_inline_arithmetic  # noqa: E402
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import digest, load, require, rows, save_new  # noqa: E402

V10_DEFAULT_OUT = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v10_hybrid_cot"

_ENGLISH_CHATTER_RE = re.compile(
    r"\b(?:Okay|Let's|The user|We need to|First,|Looking at|Wait,|So the answer|Let me check|Based on the)\b",
    flags=re.IGNORECASE,
)
# 영문 감탄사 'Hmm,'/'hmm'만 검출하고 상장사명 'HMM'은 오탐하지 않는다.
_ENGLISH_HMM_RE = re.compile(r"\b(?:Hmm|hmm)\b(?![A-Z])")
_HANGUL_CHAR_RE = re.compile(r"[가-힣]")
_ASCII_WORD_RE = re.compile(r"\b[A-Za-z]{4,}\b")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """UTF-8 JSONL 파일을 원자적으로 기록한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _save_overwrite(path: Path, payload: Any) -> None:
    """기존 JSON 파일이 있으면 교체해 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    save_new(path, payload)


def format_hybrid_target(think_text: str, answer_text: str) -> str:
    """Qwen3 enable_thinking=True 학습용 <think>...</think> + 최종답변 타깃 문자열을 조립한다."""
    ans = str(answer_text or "").strip()
    th = str(think_text or "").strip()
    require(bool(ans), "최종 답변 문자열이 비어 있습니다.")
    if not th:
        return f"<think>\n\n</think>\n\n{ans}"
    return f"<think>\n{th}\n</think>\n\n{ans}"


def validate_korean_think_block(
    think_text: str, *, max_chars: int = 380
) -> tuple[bool, list[str]]:
    """압축 한국어 4줄 사고 블록의 영문 수다 부재·길이 상한·태그 무결성을 검증한다."""
    th = str(think_text or "").strip()
    issues: list[str] = []
    if not th:
        return False, ["empty_think"]
    if "<think>" in th or "</think>" in th:
        issues.append("nested_think_tag")
    if len(th) > max_chars:
        issues.append(f"think_too_long:{len(th)}>{max_chars}")
    if _ENGLISH_CHATTER_RE.search(th) or _ENGLISH_HMM_RE.search(th):
        issues.append("english_chatter_in_think")
    kor_cnt = len(_HANGUL_CHAR_RE.findall(th))
    eng_words = _ASCII_WORD_RE.findall(th)
    if kor_cnt < 15:
        issues.append("insufficient_korean")
    if len(eng_words) >= 12 and kor_cnt < len(eng_words) * 3:
        issues.append("english_chatter_in_think")
    math_ok, math_errs = verify_inline_arithmetic(th)
    if not math_ok:
        issues.extend(math_errs)
    return (not issues), issues


def validate_counterfactual_item(
    item: dict[str, Any], *, archetype: str
) -> tuple[bool, list[str]]:
    """동일 공시 표 대칭 반례 쌍 1건의 산술·%p 단위·한국어 사고 품질을 검증한다."""
    issues: list[str] = []
    q = str(item.get("question") or "").strip()
    ans = str(item.get("answer") or "").strip()
    th = str(item.get("korean_think") or "").strip()
    role = str(item.get("pair_role") or "").strip()

    if len(q) < 6:
        issues.append("short_question")
    if len(ans) < 10:
        issues.append("short_answer")
    if "<think>" in ans or "</think>" in ans:
        issues.append("think_tag_leaked_in_answer")

    th_ok, th_errs = validate_korean_think_block(th)
    if not th_ok:
        issues.extend(th_errs)

    ans_math_ok, ans_math_errs = verify_inline_arithmetic(ans)
    if not ans_math_ok:
        issues.extend(ans_math_errs)

    if archetype == "pct_vs_pp" and role == "pair_b":
        if "%p" not in ans and "퍼센트포인트" not in ans:
            issues.append("missing_percent_point_unit")

    return (not issues), issues


def _pack_v10_bundle(out_dir: Path, config_paths: list[Path]) -> Path:
    """Colab L4 단일 세션 v10 3-arm 순차 학습·추론용 경량 업로드 번들을 압축한다."""
    bundle_path = out_dir / "colab_v10_hybrid_cot_bundle.zip"
    include_paths = [
        ROOT / "pyproject.toml",
        ROOT / "src",
        ROOT / "configs/sft-baseline",
        ROOT / "configs/evaluation/v1/policy.json",
        ROOT / "configs/evaluation/v1/pure_judge.md",
        ROOT / "configs/evaluation/v1/calibration-anchors.json",
        ROOT / "configs/evaluation/v1/calibration-policy.json",
        ROOT / "scripts/evaluate.py",
        PIPELINE_DIR / "configs",
        *sorted(PIPELINE_DIR.glob("*.py")),
        PIPELINE_DIR / "tests",
        *config_paths,
        out_dir / "datasets",
    ]

    def _arc_name(p: Path) -> str:
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            rel_out = p.relative_to(out_dir).as_posix()
            return f"data/experiments/u_10o0o/u_10o0o_sft_v10_hybrid_cot/{rel_out}"

    added: set[str] = set()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in include_paths:
            if item.is_file():
                arc = _arc_name(item)
                if arc not in added:
                    zf.write(item, arc)
                    added.add(arc)
            elif item.is_dir():
                for sub in sorted(item.rglob("*")):
                    if (
                        sub.is_file()
                        and "__pycache__" not in sub.parts
                        and not sub.name.endswith(".pyc")
                    ):
                        arc = _arc_name(sub)
                        if arc not in added:
                            zf.write(sub, arc)
                            added.add(arc)
    return bundle_path


def assemble_v10_datasets(
    *,
    config_paths: list[Path],
    gen_inputs_dir: Path = V10_DEFAULT_OUT / "gen_inputs",
    gen_outputs_dir: Path = V10_DEFAULT_OUT / "gen_outputs",
    dev1_ids_path: Path = PIPELINE_DIR / "configs/dev_ids.json",
    dev2_ids_path: Path = PIPELINE_DIR / "configs/dev2_holdout60_ids.json",
    out_dir: Path = V10_DEFAULT_OUT,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """검증된 한국어 4줄 사고·빈 사고 직답·대칭 반례 쌍으로 v10 3-arm 학습셋을 조립한다."""
    corpus = load_train_dev_corpus()
    baseline = load_baseline()
    dev1_ids = [int(x) for x in load(dev1_ids_path)]
    dev2_ids = [int(x) for x in load(dev2_ids_path)]
    all_dev_ids = sorted(set(dev1_ids) | set(dev2_ids))
    blocked_ids = set(all_dev_ids)
    blocked_groups = {corpus.group(q) for q in blocked_ids} | set(
        corpus.protected_groups
    )

    def _is_safe_qid(qid: int) -> bool:
        return (
            qid in corpus.qa
            and qid not in blocked_ids
            and corpus.group(qid) not in blocked_groups
        )

    # 1단계: 빈 <think> 직답군 로드
    fast_records: list[dict[str, Any]] = []
    fast_path = gen_inputs_dir / "fast_pool_85.jsonl"
    if fast_path.is_file():
        for rec in rows(fast_path):
            qid = int(rec["question_id"])
            if not _is_safe_qid(qid):
                continue
            qa_row = corpus.qa[qid]
            fast_records.append(
                {
                    "question_id": qid,
                    "group_id": corpus.group(qid),
                    "document_id": qa_row["expected_document_ids"][0],
                    "tier": "fast_empty_think",
                    "source_kind": f"v10_fast_{rec.get('source_kind', 'c5')}",
                    "target_error": str(rec.get("target_error") or "정상 대조"),
                    "messages": build_oracle_messages(
                        qa_row, corpus.docs, baseline=baseline
                    ),
                    "korean_think": "",
                    "raw_answer": str(rec["teacher_answer"]).strip(),
                    "evfirst_answer": str(rec["teacher_answer"]).strip(),
                }
            )

    # 2단계: 한국어 4줄 압축 <think> + Evidence-First 핵심군 병합 및 검증
    think_inputs_by_qid: dict[int, dict[str, Any]] = {}
    for fp in sorted((gen_inputs_dir / "think_chunks").glob("*.json")):
        for rec in load(fp):
            think_inputs_by_qid[int(rec["question_id"])] = rec

    think_records: list[dict[str, Any]] = []
    rejected_think: list[dict[str, Any]] = []
    for fp in sorted((gen_outputs_dir / "think").glob("out_*.json")):
        for item in load(fp):
            qid = int(item["question_id"])
            if qid not in think_inputs_by_qid or not _is_safe_qid(qid):
                continue
            src_rec = think_inputs_by_qid[qid]
            th = str(item.get("korean_think") or "").strip()
            ev_ans = str(
                item.get("evfirst_answer") or src_rec["teacher_answer"]
            ).strip()
            raw_ans = str(src_rec["teacher_answer"]).strip()

            th_ok, th_errs = validate_korean_think_block(th)
            ev_ok, ev_errs = verify_inline_arithmetic(ev_ans)
            if not th_ok or not ev_ok:
                rejected_think.append({"question_id": qid, "errors": th_errs + ev_errs})
                continue

            qa_row = corpus.qa[qid]
            think_records.append(
                {
                    "question_id": qid,
                    "group_id": corpus.group(qid),
                    "document_id": qa_row["expected_document_ids"][0],
                    "tier": "korean_4line_think",
                    "source_kind": f"v10_think_{src_rec.get('source_kind', 'c5')}",
                    "target_error": str(
                        src_rec.get("target_error") or "요구 항목 누락"
                    ),
                    "messages": build_oracle_messages(
                        qa_row, corpus.docs, baseline=baseline
                    ),
                    "korean_think": th,
                    "raw_answer": raw_ans,
                    "evfirst_answer": ev_ans,
                }
            )

    # 3단계: 동일 공시 표 대칭 반례 쌍 로드 및 쌍 단위 무결성 검증
    cf_meta_by_doc: dict[str, dict[str, Any]] = {}
    for fp in sorted((gen_inputs_dir / "cf_chunks").glob("*.json")):
        for d in load(fp):
            cf_meta_by_doc[str(d["document_id"])] = d

    cf_records: list[dict[str, Any]] = []
    rejected_cf: list[dict[str, Any]] = []
    synthetic_qid_cursor = 900000
    cf_anchor_qids: list[int] = []

    for fp in sorted((gen_outputs_dir / "cf").glob("out_*.json")):
        for doc_out in load(fp):
            did = str(doc_out["document_id"])
            if did not in cf_meta_by_doc:
                continue
            meta = cf_meta_by_doc[did]
            anchor_qid = int(meta["anchor_question_id"])
            if not _is_safe_qid(anchor_qid):
                continue
            archetype = str(meta["archetype"])
            pairs = list(doc_out.get("pairs") or [])

            # 대칭 반례는 pair_a와 pair_b가 모두 검증 통과할 때만 쌍 단위로 채택한다.
            valid_pair_rows: list[dict[str, Any]] = []
            pair_failed = False
            for p_item in pairs:
                ok_p, p_errs = validate_counterfactual_item(p_item, archetype=archetype)
                if not ok_p:
                    rejected_cf.append(
                        {
                            "document_id": did,
                            "archetype": archetype,
                            "pair_role": p_item.get("pair_role"),
                            "errors": p_errs,
                        }
                    )
                    pair_failed = True
                    continue
                synthetic_qid_cursor += 1
                qa_base = corpus.qa[anchor_qid]
                custom_q = str(p_item["question"]).strip()
                msgs = build_oracle_messages(
                    qa_base, corpus.docs, baseline=baseline, question=custom_q
                )
                valid_pair_rows.append(
                    {
                        "question_id": synthetic_qid_cursor,
                        "anchor_question_id": anchor_qid,
                        "group_id": corpus.group(anchor_qid),
                        "document_id": did,
                        "tier": f"cf_{archetype}",
                        "source_kind": f"v10_cf_{archetype}_{p_item['pair_role']}",
                        "target_error": str(
                            p_item.get("target_error") or "단위·환산 오류"
                        ),
                        "messages": msgs,
                        "korean_think": str(p_item["korean_think"]).strip(),
                        "raw_answer": str(p_item["answer"]).strip(),
                        "evfirst_answer": str(p_item["answer"]).strip(),
                    }
                )
            if not pair_failed and len(valid_pair_rows) == 2:
                cf_records.extend(valid_pair_rows)
                cf_anchor_qids.append(anchor_qid)

    # 모든 원문 앵커 문항 ID에 대해 Dev-1·Dev-2·Calibration·Test 누수 0건 확인
    real_qids = (
        [r["question_id"] for r in fast_records]
        + [r["question_id"] for r in think_records]
        + cf_anchor_qids
    )
    corpus.assert_no_leakage(real_qids, all_dev_ids)

    dev1_records = _build_dev_records(dev1_ids, corpus, baseline)
    dev2_records = _build_dev_records(dev2_ids, corpus, baseline)
    _write_jsonl(out_dir / "datasets/dev1_eval/dev.jsonl", dev1_records)
    _write_jsonl(out_dir / "datasets/dev2_eval/dev.jsonl", dev2_records)

    cfg_summaries: list[dict[str, Any]] = []
    for cfg_path in config_paths:
        cfg = load(cfg_path)
        run_id = cfg["run_id"]
        dcfg = cfg["data"]
        train_thinking = bool(cfg["training"].get("train_thinking", False))
        include_cf = bool(dcfg.get("include_cf", False))
        use_evfirst = bool(dcfg.get("use_evfirst", False))
        max_fast = int(dcfg.get("max_fast", 85))
        max_think = int(dcfg.get("max_think_core", 115))
        max_cf = int(dcfg.get("max_cf_pairs", 80))

        rng = random.Random(int(cfg["seed"]))
        picked_fast = fast_records[:max_fast]
        picked_think = think_records[:max_think]
        picked_cf = cf_records[:max_cf] if include_cf else []

        assembled: list[dict[str, Any]] = []
        for rec in picked_fast + picked_think + picked_cf:
            base_ans = rec["evfirst_answer"] if use_evfirst else rec["raw_answer"]
            if train_thinking:
                target_ans = format_hybrid_target(rec["korean_think"], base_ans)
            else:
                target_ans = base_ans
            assembled.append(
                {
                    "question_id": rec["question_id"],
                    "anchor_question_id": rec.get(
                        "anchor_question_id", rec["question_id"]
                    ),
                    "group_id": rec["group_id"],
                    "document_id": rec["document_id"],
                    "tier": rec["tier"],
                    "source_kind": rec["source_kind"],
                    "target_error": rec["target_error"],
                    "messages": rec["messages"],
                    "teacher_answer": target_ans,
                }
            )
        rng.shuffle(assembled)

        ds_dir = out_dir / "datasets" / run_id
        _write_jsonl(ds_dir / "train.jsonl", assembled)
        _write_jsonl(ds_dir / "dev.jsonl", dev1_records)
        manifest = {
            "run_id": run_id,
            "train_thinking": train_thinking,
            "train_count": len(assembled),
            "dev_count": len(dev1_records),
            "dev2_blocked_count": len(dev2_records),
            "train_ids": [int(r["anchor_question_id"]) for r in assembled],
            "dev_ids": dev1_ids,
            "dev2_ids": dev2_ids,
            "train_sha256": digest(assembled),
            "dev_sha256": digest(dev1_records),
            "leakage_checked": True,
        }
        _save_overwrite(ds_dir / "dataset_manifest.json", manifest)

        tiers = Counter(r["tier"] for r in assembled)
        empty_think_n = sum(
            1
            for r in assembled
            if r["teacher_answer"].startswith("<think>\n\n</think>\n\n")
        )
        cfg_summaries.append(
            {
                "run_id": run_id,
                "train_thinking": train_thinking,
                "total": len(assembled),
                "fast_empty_think_count": empty_think_n,
                "tier_counts": dict(tiers),
                "mean_target_chars": round(
                    sum(len(r["teacher_answer"]) for r in assembled)
                    / max(len(assembled), 1),
                    1,
                ),
            }
        )

    bundle_info = None
    if pack_bundle:
        bp = _pack_v10_bundle(out_dir, config_paths)
        bundle_info = {"path": str(bp), "size_bytes": bp.stat().st_size}

    summary = {
        "fast_loaded": len(fast_records),
        "think_loaded": len(think_records),
        "think_rejected": len(rejected_think),
        "cf_loaded": len(cf_records),
        "cf_rejected": len(rejected_cf),
        "rejected_samples": {
            "think": rejected_think[:10],
            "cf": rejected_cf[:10],
        },
        "leakage_checked": True,
        "configs": cfg_summaries,
        "bundle": bundle_info,
    }
    _save_overwrite(out_dir / "v10_curation_summary.json", summary)
    return summary


def main() -> None:
    """명령줄 진입점: 검증된 생성 출력으로부터 v10 3-arm 데이터셋과 Colab 번들을 조립한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=[
            PIPELINE_DIR / "configs/v10_a1_hybrid_cot_core200.json",
            PIPELINE_DIR / "configs/v10_a2_hybrid_cot_cf280.json",
            PIPELINE_DIR / "configs/v10_a3_nothink_evfirst_cf260.json",
        ],
    )
    parser.add_argument("--out-dir", type=Path, default=V10_DEFAULT_OUT)
    parser.add_argument("--no-bundle", action="store_true")
    args = parser.parse_args()
    res = assemble_v10_datasets(
        config_paths=args.configs,
        gen_inputs_dir=args.out_dir / "gen_inputs",
        gen_outputs_dir=args.out_dir / "gen_outputs",
        out_dir=args.out_dir,
        pack_bundle=not args.no_bundle,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
