"""v11 최종 야간 순수 SFT(Post-Think 마스킹·단문 CoT·Soup) + sft-test-200 추론 번들 조립기."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v6_targeted import _build_dev_records  # noqa: E402
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import load, require, rows, save_new, text_hash  # noqa: E402

V11_DEFAULT_OUT = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v11_final"
C5_TRAIN_PATH = (
    ROOT
    / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean/datasets/v5_sft_c5_core150_a16_acc4/train.jsonl"
)
C5_DEV1_PREDS_PATH = (
    ROOT
    / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean/runs/v5_sft_c5_core150_a16_acc4/predictions.jsonl"
)
P0_DEV1_PREDS_PATH = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v4_scaled/eval/p0.predictions.jsonl"
)
V8_TRAIN_PATH = (
    ROOT
    / "data/experiments/u_10o0o/u_10o0o_sft_v8_rs/datasets/v8_sft_b2_rs_tok_b014_lr3e5/train.jsonl"
)
DEV1_KEY_PATH = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean/eval/dev-key.json"
SFT_TEST200_DIR = ROOT / "data/evaluation/sft-test-200-p0-v1"
RAG_DOCS_PATH = ROOT / "data/prepared/rag_documents.jsonl"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """UTF-8 JSONL 파일을 임시 파일 경유로 원자적으로 기록한다."""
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


def encode_post_think_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    think_prefix: str,
    answer: str,
    max_seq_length: int = 9216,
) -> tuple[list[int], list[int]]:
    """<think>...</think> 접두사 구간 전체를 -100으로 마스킹하고 최종 한국어 답변만 학습 토큰으로 인코딩한다."""
    clean_ans = str(answer or "").strip()
    require(bool(clean_ans), "학습할 최종 답변 문자열이 비어 있습니다.")
    clean_think = str(think_prefix or "").strip()

    answer_ids = list(tokenizer(clean_ans, add_special_tokens=False)["input_ids"]) + [
        int(tokenizer.eos_token_id)
    ]

    if not clean_think:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = list(tokenizer(prompt_text, add_special_tokens=True)["input_ids"])
        input_ids = prompt_ids + answer_ids
        require(
            len(input_ids) <= max_seq_length,
            f"비사고 시퀀스가 max_seq_length={max_seq_length}를 초과합니다: {len(input_ids)}",
        )
        labels = [-100] * len(prompt_ids) + answer_ids
        return input_ids, labels

    base_prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    base_prompt_ids = list(
        tokenizer(base_prompt_text, add_special_tokens=True)["input_ids"]
    )
    open_ids = list(tokenizer("<think>\n", add_special_tokens=False)["input_ids"])
    close_ids = list(tokenizer("\n</think>\n\n", add_special_tokens=False)["input_ids"])
    think_body_ids = list(tokenizer(clean_think, add_special_tokens=False)["input_ids"])

    overhead = len(base_prompt_ids) + len(open_ids) + len(close_ids) + len(answer_ids)
    require(
        overhead < max_seq_length,
        f"본문+답변만으로 max_seq_length={max_seq_length}를 초과합니다: {overhead}",
    )

    avail_think = max_seq_length - overhead
    if len(think_body_ids) > avail_think:
        # 초장문 지문에서 시퀀스 한도를 넘길 경우 사고 앞·뒤 맥락을 남기고 중간부만 안전하게 줄인다.
        if avail_think <= 4:
            think_body_ids = think_body_ids[:avail_think]
        else:
            head_n = avail_think // 2
            tail_n = avail_think - head_n
            think_body_ids = think_body_ids[:head_n] + think_body_ids[-tail_n:]

    masked_prefix_ids = base_prompt_ids + open_ids + think_body_ids + close_ids
    input_ids = masked_prefix_ids + answer_ids
    labels = [-100] * len(masked_prefix_ids) + answer_ids
    return input_ids, labels


def _select_targeted_surgical_rows(
    *,
    corpus: Any,
    c5_rows: list[dict[str, Any]],
    blocked_ids: set[int],
    blocked_groups: set[Any],
    target_extra: int = 60,
    max_per_group: int = 3,
) -> list[dict[str, Any]]:
    """v9_arm5 잔여 오답 상위 유형(요구항목누락·계정혼동·근거한계·단위)을 우선해 무누수 Surgical 60건을 선별한다."""
    used_qids = {int(r["question_id"]) for r in c5_rows}
    group_counts = Counter(corpus.group(int(r["question_id"])) for r in c5_rows)

    quotas = {
        "요구 항목 누락": 28,
        "대상·계정 혼동": 12,
        "근거 한계 처리 오류": 10,
        "단위·환산 오류": 6,
        "계산·방향 오류": 2,
        "대상 행 누락": 2,
    }

    by_tag: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
    leftovers: list[dict[str, Any]] = []

    if not V8_TRAIN_PATH.is_file():
        return []

    for rec in rows(V8_TRAIN_PATH):
        if rec.get("tier") != "surgical":
            continue
        qid = int(rec["question_id"])
        if (
            qid in used_qids
            or qid not in corpus.qa
            or qid in blocked_ids
            or corpus.group(qid) in blocked_groups
        ):
            continue
        tag = str(rec.get("target_error") or "기타")
        if tag in by_tag:
            by_tag[tag].append(rec)
        else:
            leftovers.append(rec)

    selected: list[dict[str, Any]] = []
    for tag, quota in quotas.items():
        picked = 0
        for rec in by_tag[tag]:
            if picked >= quota or len(selected) >= target_extra:
                break
            qid = int(rec["question_id"])
            grp = corpus.group(qid)
            if group_counts[grp] >= max_per_group:
                continue
            used_qids.add(qid)
            group_counts[grp] += 1
            picked += 1
            selected.append(rec)

    # 태그별 쿼터 미달분이 있으면 남은 후보에서 채운다.
    remain_pool = [
        r
        for tag_list in by_tag.values()
        for r in tag_list
        if int(r["question_id"]) not in used_qids
    ] + [r for r in leftovers if int(r["question_id"]) not in used_qids]

    for rec in remain_pool:
        if len(selected) >= target_extra:
            break
        qid = int(rec["question_id"])
        grp = corpus.group(qid)
        if group_counts[grp] >= max_per_group:
            continue
        used_qids.add(qid)
        group_counts[grp] += 1
        selected.append(rec)

    return selected


def _build_test200_inference_inputs(baseline: dict[str, Any]) -> list[dict[str, Any]]:
    """sft-test-200 추론 전용 입력 메시지 레코드(정답·채점표 완전 배제) 200건을 생성한다."""
    q_path = SFT_TEST200_DIR / "questions.jsonl"
    require(q_path.is_file(), f"sft-test-200 질문 파일이 없습니다: {q_path}")
    require(RAG_DOCS_PATH.is_file(), f"공시 문서 코퍼스가 없습니다: {RAG_DOCS_PATH}")

    test_questions = list(rows(q_path))
    needed_doc_ids = {did for q in test_questions for did in q["expected_document_ids"]}
    docs_map: dict[str, dict[str, Any]] = {}
    for d in rows(RAG_DOCS_PATH):
        if d["document_id"] in needed_doc_ids:
            docs_map[d["document_id"]] = d

    records: list[dict[str, Any]] = []
    for q in test_questions:
        doc_ids = list(q["expected_document_ids"])
        ctx_text = "\n\n".join(docs_map[did]["text"] for did in doc_ids)
        msgs = build_oracle_messages(q, docs_map, baseline=baseline)
        ctx_hash = text_hash(ctx_text)
        records.append(
            {
                "question_id": int(q["question_id"]),
                "company": q["company"],
                "doc_type": q["doc_type"],
                "source_doc_id": q["source_doc_id"],
                "document_id": doc_ids[0],
                "document_ids": doc_ids,
                "context_sha256": ctx_hash,
                "messages": msgs,
            }
        )
    require(len(records) == 200, f"sft-test-200 문항 수 불일치: {len(records)}")
    return records


def _pack_v11_bundle(out_dir: Path, suite_config_path: Path) -> Path:
    """Colab L4 단일 세션 야간 실행용 경량 업로드 번들 ZIP을 생성한다."""
    bundle_path = out_dir / "colab_v11_final_bundle.zip"
    include_paths = [
        ROOT / "pyproject.toml",
        ROOT / "src",
        ROOT / "configs/sft-baseline",
        ROOT / "configs/evaluation/v1/policy.json",
        ROOT / "configs/evaluation/v1/pure_judge.md",
        ROOT / "configs/evaluation/v1/calibration-anchors.json",
        ROOT / "configs/evaluation/v1/calibration-policy.json",
        ROOT / "configs/evaluation/v1/sets/sft-test-200.json",
        ROOT / "scripts/evaluate.py",
        PIPELINE_DIR / "configs",
        *sorted(PIPELINE_DIR.glob("*.py")),
        PIPELINE_DIR / "tests",
        suite_config_path,
        out_dir / "datasets",
    ]

    def _arc_name(p: Path) -> str:
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            rel_out = p.relative_to(out_dir).as_posix()
            return f"data/experiments/u_10o0o/u_10o0o_sft_v11_final/{rel_out}"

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


def build_v11_datasets_and_bundle(
    *,
    suite_config_path: Path = PIPELINE_DIR / "configs/v11_final_suite.json",
    dev1_ids_path: Path = PIPELINE_DIR / "configs/dev_ids.json",
    dev2_ids_path: Path = PIPELINE_DIR / "configs/dev2_holdout60_ids.json",
    out_dir: Path = V11_DEFAULT_OUT,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """v11 학습 풀(210건), Dev-1 평가/프록시 키, Test-200 추론 입력 및 Colab 번들을 일괄 생성한다."""
    baseline = load_baseline()
    corpus = load_train_dev_corpus()
    raw_dev1 = load(dev1_ids_path)
    dev1_ids = (
        [int(x) for x in raw_dev1]
        if isinstance(raw_dev1, list)
        else [int(x) for v in raw_dev1.values() for x in v]
    )
    dev2_ids = [int(x) for x in load(dev2_ids_path)]
    blocked_ids = set(dev1_ids) | set(dev2_ids)
    blocked_groups = {corpus.group(qid) for qid in blocked_ids}

    c5_raw = list(rows(C5_TRAIN_PATH))
    require(len(c5_raw) == 150, f"c5 학습셋 건수 불일치: {len(c5_raw)}")

    surgical_extra = _select_targeted_surgical_rows(
        corpus=corpus,
        c5_rows=c5_raw,
        blocked_ids=blocked_ids,
        blocked_groups=blocked_groups,
        target_extra=60,
        max_per_group=3,
    )

    pool_records: list[dict[str, Any]] = []
    for r in c5_raw:
        qid = int(r["question_id"])
        qa_row = corpus.qa[qid]
        is_err = str(r.get("target_error") or "") != "정상 대조"
        pool_records.append(
            {
                "question_id": qid,
                "group_id": corpus.group(qid),
                "document_id": qa_row["expected_document_ids"][0],
                "pool_source": "c5_core",
                "target_error": r.get("target_error", "정상 대조"),
                "source_kind": r.get("source_kind", "c5"),
                # 오류 교정 75건은 온폴리시 <think> 추출 대상으로 지정하고 정상 75건은 빠른 비사고 문맥도 겸비하도록 유지한다.
                "needs_think_rollout": bool(is_err),
                "messages": build_oracle_messages(
                    qa_row, corpus.docs, baseline=baseline
                ),
                "teacher_answer": str(r["teacher_answer"]).strip(),
            }
        )

    for r in surgical_extra:
        qid = int(r["question_id"])
        qa_row = corpus.qa[qid]
        pool_records.append(
            {
                "question_id": qid,
                "group_id": corpus.group(qid),
                "document_id": qa_row["expected_document_ids"][0],
                "pool_source": "v8_surgical_extra",
                "target_error": r.get("target_error", "요구 항목 누락"),
                "source_kind": r.get("source_kind", "v8_surgical"),
                "needs_think_rollout": True,
                "messages": build_oracle_messages(
                    qa_row, corpus.docs, baseline=baseline
                ),
                "teacher_answer": str(r["teacher_answer"]).strip(),
            }
        )

    all_train_ids = [int(r["question_id"]) for r in pool_records]
    corpus.assert_no_leakage(all_train_ids, dev1_ids + dev2_ids)

    ds_root = out_dir / "datasets"
    _write_jsonl(ds_root / "train_pool_210.jsonl", pool_records)
    _save_overwrite(
        ds_root / "dataset_manifest.json",
        {
            "suite_id": "u_10o0o_sft_v11_final",
            "total_pool_count": len(pool_records),
            "c5_core_count": len(c5_raw),
            "surgical_extra_count": len(surgical_extra),
            "rollout_target_count": sum(
                1 for r in pool_records if r["needs_think_rollout"]
            ),
            "train_ids": all_train_ids,
            "dev_ids": dev1_ids,
            "dev2_blocked_count": len(dev2_ids),
            "leakage_checked": True,
            "error_distribution": dict(
                Counter(r["target_error"] for r in pool_records)
            ),
        },
    )

    dev1_records = _build_dev_records(dev1_ids, corpus, baseline)
    _write_jsonl(ds_root / "dev1_eval/dev.jsonl", dev1_records)

    # Colab 내부에서 Drive Lock 미도착 시 사용할 경량 Dev-1 프록시 채점용 사실 목록만 저장한다.
    dev_key_raw = load(DEV1_KEY_PATH)
    dev_key_compact = [
        {
            "question_id": int(it["question_id"]),
            "facts": it.get("facts", []),
        }
        for it in dev_key_raw.get("items", [])
    ]
    _save_overwrite(ds_root / "dev1_eval/dev_key_facts.json", dev_key_compact)

    # 라우팅 자동 합성(추가 GPU 0분)을 위한 기존 비사고 예측 사본을 동봉한다.
    base_dir = ds_root / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    for src_p, dst_name in (
        (P0_DEV1_PREDS_PATH, "p0_dev1_nothink.predictions.jsonl"),
        (C5_DEV1_PREDS_PATH, "c5_dev1_nothink.predictions.jsonl"),
        (
            SFT_TEST200_DIR / "predictions.jsonl",
            "p0_test200_nothink.predictions.jsonl",
        ),
    ):
        require(src_p.is_file(), f"기준선 예측 파일 누락: {src_p}")
        _write_jsonl(base_dir / dst_name, list(rows(src_p)))

    test200_records = _build_test200_inference_inputs(baseline)
    _write_jsonl(
        ds_root / "test200_eval/questions_with_messages.jsonl", test200_records
    )

    bundle_info = None
    if pack_bundle:
        bpath = _pack_v11_bundle(out_dir, suite_config_path)
        bundle_info = {"path": str(bpath), "size_bytes": bpath.stat().st_size}

    summary = {
        "total_pool_count": len(pool_records),
        "c5_core_count": len(c5_raw),
        "surgical_extra_count": len(surgical_extra),
        "rollout_target_count": sum(
            1 for r in pool_records if r["needs_think_rollout"]
        ),
        "dev1_count": len(dev1_records),
        "test200_count": len(test200_records),
        "leakage_checked": True,
        "bundle": bundle_info,
    }
    _save_overwrite(out_dir / "v11_prep_summary.json", summary)
    return summary


def main() -> None:
    """명령줄 진입점: v11 데이터셋과 Colab 업로드 번들을 생성한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite-config",
        type=Path,
        default=PIPELINE_DIR / "configs/v11_final_suite.json",
    )
    parser.add_argument("--out-dir", type=Path, default=V11_DEFAULT_OUT)
    parser.add_argument("--no-bundle", action="store_true")
    args = parser.parse_args()
    res = build_v11_datasets_and_bundle(
        suite_config_path=args.suite_config,
        out_dir=args.out_dir,
        pack_bundle=not args.no_bundle,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
