"""v6_targeted 오류유형 쿼터 균형 SFT 데이터셋 및 Colab 실행 번들을 구축한다."""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    digest,
    load,
    load_policy,
    require,
    rows,
    save_new,
    text_hash,
)

DRAFT_KEY_PATH = ROOT / "configs/evaluation/v1/train-dev-answer-key.draft.json"
V5_CLEAN_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean"
V6_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v6_targeted"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _extract_signals(qtxt: str, ctx: str, key_item: dict[str, Any] | None) -> set[str]:
    facts = (key_item or {}).get("facts", [])
    sigs: set[str] = set()
    if any(f.get("kind") == "limit" for f in facts):
        sigs.add("limit")
    if any(
        "%p" in f.get("expect", "")
        or "퍼센트포인트" in f.get("expect", "")
        or (f.get("number") or {}).get("unit") == "%p"
        for f in facts
    ):
        sigs.add("pct_point")
    has_hdr_unit = bool(
        re.search(r"단위\s*[:：]\s*(백만원|천원|원|억원|주|명|천주|백만달러|USD)", ctx)
    )
    q_has_unit = any(u in qtxt for u in ("백만원", "천원", "억원", "달러", "USD", "%p"))
    if has_hdr_unit and not q_has_unit and any(f.get("number") for f in facts):
        sigs.add("unit_header_trap")
    table_rows = ctx.count("\n|")
    if table_rows >= 15 and any(
        w in qtxt
        for w in (
            "모두",
            "각각",
            "어디",
            "가장",
            "최대",
            "최소",
            "비교",
            "임원",
            "법인",
            "종속",
            "특수관계",
            "계열",
            "부문",
            "회사",
        )
    ):
        sigs.add("dense_table_entity")
    if table_rows >= 18 and any(
        w in qtxt
        for w in (
            "모두",
            "각각",
            "전부",
            "목록",
            "나열",
            "가장",
            "최대",
            "최소",
            "어디",
            "누구",
            "있는",
        )
    ):
        sigs.add("exhaustive_table_row")
    if any(
        w in qtxt
        for w in (
            "종속",
            "특수관계",
            "계열",
            "연결",
            "별도",
            "채권",
            "채무",
            "지배",
            "비지배",
            "유동",
            "비유동",
            "부문",
            "계정",
            "차이",
            "비교",
            "구분",
        )
    ):
        sigs.add("entity_account_compare")
    if 3000 <= len(ctx) <= 7200 and len(facts) >= 3:
        sigs.add("midlong_multifact")
    if any(
        w in qtxt
        for w in (
            "증감률",
            "증가율",
            "감소율",
            "비중",
            "비율",
            "차이",
            "증감",
            "몇 %",
            "%p",
        )
    ) and any(re.search(r"\d", f.get("expect", "")) for f in facts):
        sigs.add("calc_rate_diff")
    return sigs


def retag_legacy_other_error(
    *,
    current_tag: str,
    question: str,
    context: str,
    key_item: dict[str, Any] | None,
) -> str:
    """기존 v5 오류 풀의 '기타' 항목을 구조적 신호에 따라 공식 policy.json 오류 태그로 재분류한다."""
    if current_tag != "기타":
        return current_tag
    sigs = _extract_signals(question, context, key_item)
    if "limit" in sigs:
        return "근거 한계 처리 오류"
    if "pct_point" in sigs or "unit_header_trap" in sigs:
        return "단위·환산 오류"
    if "dense_table_entity" in sigs and "entity_account_compare" in sigs:
        return "대상·계정 혼동"
    if "exhaustive_table_row" in sigs:
        return "대상 행 누락"
    if "calc_rate_diff" in sigs:
        return "계산·방향 오류"
    if "midlong_multifact" in sigs:
        return "요구 항목 누락"
    return "기타"


def sample_by_error_quota(
    error_teachers: dict[int, dict[str, Any]],
    corpus: Any,
    *,
    limit: int,
    quotas: dict[str, int],
    max_other: int = 4,
    max_per_group: int = 2,
    seed: int = 42,
    priority_source_kinds: tuple[str, ...] = ("v6_targeted_deficit",),
) -> list[int]:
    """오류 유형별 목표 쿼터와 '기타' 상한·공시 그룹 상한을 지키며 결정론적으로 샘플링한다."""
    require(
        limit >= 0 and max_per_group > 0 and max_other >= 0,
        "limit, max_per_group, max_other 값이 유효하지 않습니다.",
    )
    if limit == 0 or not error_teachers:
        return []

    by_tag: dict[str, list[int]] = {}
    for qid in sorted(error_teachers):
        tag = error_teachers[qid]["target_error"]
        by_tag.setdefault(tag, []).append(qid)

    selected: list[int] = []
    selected_set: set[int] = set()
    group_counts: Counter[Any] = Counter()
    other_count = 0

    def _ordered_candidates(qids: list[int], sub_seed: int) -> list[int]:
        pri = [
            q
            for q in qids
            if error_teachers[q].get("source_kind") in priority_source_kinds
        ]
        rest = [
            q
            for q in qids
            if error_teachers[q].get("source_kind") not in priority_source_kinds
        ]
        rng = random.Random(sub_seed)
        rng.shuffle(pri)
        rng.shuffle(rest)
        return pri + rest

    def _try_add(qid: int) -> bool:
        nonlocal other_count
        if qid in selected_set or len(selected) >= limit:
            return False
        tag = error_teachers[qid]["target_error"]
        if tag == "기타" and other_count >= max_other:
            return False
        grp = corpus.group(qid)
        if group_counts[grp] >= max_per_group:
            return False
        selected.append(qid)
        selected_set.add(qid)
        group_counts[grp] += 1
        if tag == "기타":
            other_count += 1
        return True

    # 1단계: 설정된 오류 태그별 목표 쿼터를 우선 충족한다.
    for idx, (tag, target_n) in enumerate(quotas.items()):
        got = 0
        for qid in _ordered_candidates(by_tag.get(tag, []), seed + 101 + idx):
            if got >= target_n or len(selected) >= limit:
                break
            if _try_add(qid):
                got += 1

    # 2단계: 남는 슬롯은 비-기타 오류를 우선 채우고, 마지막에만 '기타'를 max_other까지 허용한다.
    if len(selected) < limit:
        non_other = [
            q
            for q in sorted(error_teachers)
            if q not in selected_set and error_teachers[q]["target_error"] != "기타"
        ]
        for qid in _ordered_candidates(non_other, seed + 503):
            if len(selected) >= limit:
                break
            _try_add(qid)

    if len(selected) < limit and other_count < max_other:
        other_qids = [
            q
            for q in sorted(error_teachers)
            if q not in selected_set and error_teachers[q]["target_error"] == "기타"
        ]
        for qid in _ordered_candidates(other_qids, seed + 709):
            if len(selected) >= limit or other_count >= max_other:
                break
            _try_add(qid)

    return selected


def sample_normal_with_priority(
    normal_teachers: dict[int, dict[str, Any]],
    corpus: Any,
    *,
    limit: int,
    max_per_group: int = 2,
    seed: int = 42,
    priority_prefixes: tuple[str, ...] = ("v5_onpolicy_",),
) -> list[int]:
    """온폴리시 정상 대조 문항을 우선 배치하며 그룹 상한 내에서 정상 대조 샘플을 뽑는다."""
    if limit <= 0 or not normal_teachers:
        return []
    pri = [
        q
        for q in sorted(normal_teachers)
        if any(
            str(normal_teachers[q].get("source_kind", "")).startswith(p)
            for p in priority_prefixes
        )
    ]
    rest = [q for q in sorted(normal_teachers) if q not in set(pri)]
    rng = random.Random(seed)
    rng.shuffle(pri)
    rng.shuffle(rest)
    selected: list[int] = []
    group_counts: Counter[Any] = Counter()
    for qid in pri + rest:
        if len(selected) >= limit:
            break
        grp = corpus.group(qid)
        if group_counts[grp] >= max_per_group:
            continue
        group_counts[grp] += 1
        selected.append(qid)
    return selected


def _unit_present_in_answer(unit: str, answer: str) -> bool:
    if unit in answer:
        return True
    # 동치 화폐·표기 허용(예: 백만원↔억원, 원↔천원/억원, %p↔퍼센트포인트)
    equiv = {
        "백만원": ("백만원", "억원", "천원", "조원", "원"),
        "천원": ("천원", "백만원", "억원", "원"),
        "원": ("원", "천원", "백만원", "억원", "조원"),
        "억원": ("억원", "백만원", "조원", "원"),
        "%p": ("%p", "퍼센트포인트"),
        "주": ("주", "천주", "백만주"),
    }
    return any(tok in answer for tok in equiv.get(unit, (unit,)))


def validate_teacher_quality(
    teacher_rows: list[dict[str, Any]],
    key_by_qid: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """교사 답안의 금지 태그, 단위 누락, %p 혼용 여부를 자동 검증한다."""
    think_bad: list[int] = []
    empty_bad: list[int] = []
    unit_bad: list[tuple[int, str]] = []
    pp_bad: list[int] = []

    for row in teacher_rows:
        qid = int(row["question_id"])
        ans = str(row.get("answer") or "").strip()
        if not ans:
            empty_bad.append(qid)
            continue
        if "<think>" in ans or "</think>" in ans:
            think_bad.append(qid)
        k = key_by_qid.get(qid)
        if not k:
            continue
        facts = k.get("facts", [])
        expects_pp = any(
            "%p" in f.get("expect", "")
            or "퍼센트포인트" in f.get("expect", "")
            or (f.get("number") or {}).get("unit") == "%p"
            for f in facts
        )
        if expects_pp and ("%p" not in ans and "퍼센트포인트" not in ans):
            pp_bad.append(qid)
        for f in facts:
            num = f.get("number") or {}
            unit = num.get("unit")
            if unit and not num.get("allow_unit_omission"):
                if not _unit_present_in_answer(unit, ans):
                    unit_bad.append((qid, unit))

    return {
        "total": len(teacher_rows),
        "empty_bad": empty_bad,
        "think_bad": think_bad,
        "unit_bad": unit_bad,
        "pp_bad": pp_bad,
        "ok": not (empty_bad or think_bad or unit_bad or pp_bad),
    }


def _load_key_by_qid() -> dict[int, dict[str, Any]]:
    draft = load(DRAFT_KEY_PATH)
    return {int(it["question_id"]): it for it in draft.get("items", [])}


def collect_v6_targeted_pools(
    *,
    dev1_ids: list[int],
    dev2_ids: list[int],
    v5_clean_dir: Path,
    v6_curate_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """v5 자연문 풀과 신규 v6 부족 오류 교사 답안을 통합·재태깅하고 Dev-1/Dev-2 누수를 차단한다."""
    corpus = load_train_dev_corpus()
    allowed_errors = set(load_policy(DEFAULT_CONFIG_DIR)["errors"])
    key_by_qid = _load_key_by_qid()

    blocked_ids = set(dev1_ids) | set(dev2_ids)
    blocked_groups = {corpus.group(q) for q in blocked_ids} | set(
        corpus.protected_groups
    )

    def is_safe(qid: int) -> bool:
        return (
            isinstance(qid, int)
            and qid in corpus.qa
            and qid not in blocked_ids
            and corpus.group(qid) not in blocked_groups
        )

    normal_map: dict[int, dict[str, Any]] = {}
    error_map: dict[int, dict[str, Any]] = {}

    # 1) 신규 v6 표적 부족 오류 교사 답안을 최우선으로 적재한다.
    v6_files = sorted(v6_curate_dir.glob("out_*.json"))
    require(bool(v6_files), f"v6 큐레이션 결과 파일이 없습니다: {v6_curate_dir}")
    for fp in v6_files:
        for row in load(fp):
            qid = int(row["question_id"])
            require(
                is_safe(qid), f"v6 신규 교사 문항 {qid}가 보호/검증 그룹과 겹칩니다."
            )
            tag = str(row["target_error"]).strip()
            require(tag in allowed_errors, f"허용되지 않은 오류 태그입니다: {tag}")
            error_map[qid] = {
                "question_id": qid,
                "answer": str(row["answer"]).strip(),
                "target_error": tag,
                "source_kind": "v6_targeted_deficit",
                "curation_focus": str(row.get("curation_focus") or ""),
            }

    # 2) 기존 v5 오류 교사 풀을 불러오고 '기타' 항목을 구조 신호로 재태깅한다.
    retagged_count = 0
    for row in rows(v5_clean_dir / "error_teachers.jsonl"):
        qid = int(row["question_id"])
        if not is_safe(qid) or qid in error_map:
            continue
        qa_row = corpus.qa[qid]
        ctx = corpus.docs[qa_row["expected_document_ids"][0]]["text"]
        old_tag = str(row.get("target_error") or "기타")
        new_tag = retag_legacy_other_error(
            current_tag=old_tag,
            question=qa_row["question"],
            context=ctx,
            key_item=key_by_qid.get(qid),
        )
        if new_tag != old_tag:
            retagged_count += 1
        error_map[qid] = {
            "question_id": qid,
            "answer": str(row["answer"]).strip(),
            "target_error": new_tag,
            "source_kind": str(row.get("source_kind") or "v5_legacy_err"),
            "curation_focus": "",
        }

    # 3) 기존 v5 정상 대조 풀을 적재한다.
    for row in rows(v5_clean_dir / "normal_teachers.jsonl"):
        qid = int(row["question_id"])
        if not is_safe(qid) or qid in error_map or qid in normal_map:
            continue
        normal_map[qid] = {
            "question_id": qid,
            "answer": str(row["answer"]).strip(),
            "target_error": "정상 대조",
            "source_kind": str(row.get("source_kind") or "v5_normal"),
            "curation_focus": "",
        }

    normal_rows = [normal_map[q] for q in sorted(normal_map)]
    error_rows = [error_map[q] for q in sorted(error_map)]

    q_norm = validate_teacher_quality(normal_rows, key_by_qid)
    q_err = validate_teacher_quality(error_rows, key_by_qid)
    require(
        q_norm["ok"] and q_err["ok"],
        f"교사 답안 품질 검증 실패: normal={q_norm}, error={q_err}",
    )

    _write_jsonl(out_dir / "normal_teachers.jsonl", normal_rows)
    _write_jsonl(out_dir / "error_teachers.jsonl", error_rows)

    return {
        "normal_count": len(normal_rows),
        "error_count": len(error_rows),
        "retagged_from_other": retagged_count,
        "normal_sources": dict(Counter(r["source_kind"] for r in normal_rows)),
        "error_sources": dict(Counter(r["source_kind"] for r in error_rows)),
        "error_targets": dict(Counter(r["target_error"] for r in error_rows)),
        "quality_normal": q_norm,
        "quality_error": q_err,
    }


def _build_dev_records(
    dev_ids: list[int], corpus: Any, baseline: dict[str, Any]
) -> list[dict[str, Any]]:
    dev_records: list[dict[str, Any]] = []
    for qid in sorted(set(dev_ids)):
        qa_row = corpus.qa[qid]
        doc_id = qa_row["expected_document_ids"][0]
        dev_records.append(
            {
                "question_id": qid,
                "group_id": corpus.group(qid),
                "document_id": doc_id,
                "context_sha256": text_hash(corpus.docs[doc_id]["text"]),
                "messages": build_oracle_messages(
                    qa_row, corpus.docs, baseline=baseline
                ),
            }
        )
    return dev_records


def _pack_colab_bundle(out_dir: Path) -> Path:
    """Colab L4 실행에 필요한 경량 코드·설정·데이터셋 번들을 압축한다."""
    bundle_path = out_dir / "colab_v6_targeted_bundle.zip"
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
        PIPELINE_DIR / "build_dataset.py",
        PIPELINE_DIR / "build_v6_targeted.py",
        PIPELINE_DIR / "train_eval.py",
        PIPELINE_DIR / "sweep_eval.py",
        PIPELINE_DIR / "merge_eval.py",
        PIPELINE_DIR / "ab_compare.py",
        out_dir / "datasets",
    ]
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in include_paths:
            if item.is_file():
                zf.write(item, item.relative_to(ROOT).as_posix())
            elif item.is_dir():
                for sub in sorted(item.rglob("*")):
                    if (
                        sub.is_file()
                        and "__pycache__" not in sub.parts
                        and not sub.name.endswith(".pyc")
                    ):
                        zf.write(sub, sub.relative_to(ROOT).as_posix())
    return bundle_path


def build_v6_sweep_datasets(
    *,
    config_paths: list[Path],
    dev1_ids_path: Path,
    dev2_ids_path: Path,
    v5_clean_dir: Path,
    v6_curate_dir: Path,
    out_dir: Path,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """v6_targeted 통합 교사 풀로부터 각 실험 설정별 SFT 데이터셋과 Colab 번들을 생성한다."""
    dev1_ids = [int(x) for x in load(dev1_ids_path)]
    dev2_ids = [int(x) for x in load(dev2_ids_path)]
    all_dev_ids = sorted(set(dev1_ids) | set(dev2_ids))

    pool_summary = collect_v6_targeted_pools(
        dev1_ids=dev1_ids,
        dev2_ids=dev2_ids,
        v5_clean_dir=v5_clean_dir,
        v6_curate_dir=v6_curate_dir,
        out_dir=out_dir,
    )
    corpus = load_train_dev_corpus()
    baseline = load_baseline()

    normal_map = {
        int(r["question_id"]): r for r in rows(out_dir / "normal_teachers.jsonl")
    }
    error_map = {
        int(r["question_id"]): r for r in rows(out_dir / "error_teachers.jsonl")
    }

    dev1_records = _build_dev_records(dev1_ids, corpus, baseline)
    dev2_records = _build_dev_records(dev2_ids, corpus, baseline)
    _write_jsonl(out_dir / "datasets/dev1_eval/dev.jsonl", dev1_records)
    _write_jsonl(out_dir / "datasets/dev2_eval/dev.jsonl", dev2_records)

    configs_summary: list[dict[str, Any]] = []
    for cfg_path in config_paths:
        cfg = load(cfg_path)
        run_id = cfg["run_id"]
        dcfg = cfg["data"]
        seed = int(cfg["seed"])
        max_per_group = int(dcfg["max_per_group"])

        # Arm B1(c5 연속 미세조정)은 신규 v6 표적 오류만 선별할 수 있도록 지원한다.
        if dcfg.get("only_new_v6_errors"):
            err_pool = {
                q: r
                for q, r in error_map.items()
                if r.get("source_kind") == "v6_targeted_deficit"
            }
        else:
            err_pool = error_map

        train_normal = sample_normal_with_priority(
            normal_map,
            corpus,
            limit=int(dcfg["target_normal"]),
            max_per_group=max_per_group,
            seed=seed,
        )
        train_error = sample_by_error_quota(
            err_pool,
            corpus,
            limit=int(dcfg["target_error"]),
            quotas=dict(dcfg.get("error_quotas") or {}),
            max_other=int(dcfg.get("max_other_error", 4)),
            max_per_group=max_per_group,
            seed=seed + 1,
        )
        train_ids = train_normal + train_error
        require(
            len(train_ids) == len(set(train_ids)),
            f"{run_id}: 중복 학습 question_id가 포함되었습니다.",
        )
        # Dev-1과 Dev-2 양쪽 그룹과의 누수 0건을 공식 assert_no_leakage로 검증한다.
        corpus.assert_no_leakage(train_ids, all_dev_ids)

        train_records: list[dict[str, Any]] = []
        for qid in train_ids:
            info = normal_map[qid] if qid in normal_map else error_map[qid]
            qa_row = corpus.qa[qid]
            train_records.append(
                {
                    "question_id": qid,
                    "group_id": corpus.group(qid),
                    "document_id": qa_row["expected_document_ids"][0],
                    "source_kind": info["source_kind"],
                    "target_error": info["target_error"],
                    "messages": build_oracle_messages(
                        qa_row, corpus.docs, baseline=baseline
                    ),
                    "teacher_answer": info["answer"],
                }
            )
        random.Random(seed).shuffle(train_records)

        ds_dir = out_dir / "datasets" / run_id
        _write_jsonl(ds_dir / "train.jsonl", train_records)
        _write_jsonl(ds_dir / "dev.jsonl", dev1_records)
        manifest = {
            "run_id": run_id,
            "train_count": len(train_records),
            "dev_count": len(dev1_records),
            "dev2_blocked_count": len(dev2_records),
            "train_ids": [r["question_id"] for r in train_records],
            "dev_ids": [r["question_id"] for r in dev1_records],
            "dev2_ids": [r["question_id"] for r in dev2_records],
            "train_sha256": digest(train_records),
            "dev_sha256": digest(dev1_records),
            "leakage_checked": True,
        }
        save_new(ds_dir / "dataset_manifest.json", manifest)

        err_dist = Counter(
            r["target_error"] for r in train_records if r["target_error"] != "정상 대조"
        )
        configs_summary.append(
            {
                "run_id": run_id,
                "train_count": len(train_records),
                "normal_count": len(train_normal),
                "error_count": len(train_error),
                "dev1_count": len(dev1_records),
                "dev2_blocked_count": len(dev2_records),
                "error_distribution": dict(
                    sorted(err_dist.items(), key=lambda x: -x[1])
                ),
            }
        )

    bundle_info = None
    if pack_bundle:
        bp = _pack_colab_bundle(out_dir)
        bundle_info = {"path": str(bp), "size_bytes": bp.stat().st_size}

    summary = {
        "pool": pool_summary,
        "configs": configs_summary,
        "bundle": bundle_info,
    }
    save_new(out_dir / "curation_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=sorted((PIPELINE_DIR / "configs").glob("v6_sft_*.json")),
    )
    parser.add_argument(
        "--dev1-ids", type=Path, default=PIPELINE_DIR / "configs/dev_ids.json"
    )
    parser.add_argument(
        "--dev2-ids",
        type=Path,
        default=PIPELINE_DIR / "configs/dev2_holdout60_ids.json",
    )
    parser.add_argument("--v5-clean-dir", type=Path, default=V5_CLEAN_DIR)
    parser.add_argument(
        "--v6-curate-dir", type=Path, default=V6_OUT_DIR / "curate_batches"
    )
    parser.add_argument("--out", type=Path, default=V6_OUT_DIR)
    parser.add_argument("--no-bundle", action="store_true")
    args = parser.parse_args()
    summary = build_v6_sweep_datasets(
        config_paths=args.configs,
        dev1_ids_path=args.dev1_ids,
        dev2_ids_path=args.dev2_ids,
        v5_clean_dir=args.v5_clean_dir,
        v6_curate_dir=args.v6_curate_dir,
        out_dir=args.out,
        pack_bundle=not args.no_bundle,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
