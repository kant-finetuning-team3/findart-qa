"""v12 P0+greedy+thinking=False 최종 풀 스윕 데이터셋(core280/wide420)·Dev1/Dev2·Test200 번들 조립기."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v11_final import (  # noqa: E402
    DEV1_KEY_PATH,
    _build_test200_inference_inputs,
    _save_overwrite,
    _write_jsonl,
)
from build_v6_targeted import _build_dev_records  # noqa: E402
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import load, require, rows, text_hash  # noqa: E402

V12_DEFAULT_OUT = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v12_p0_final"
V6_ERR_PATH = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v6_targeted/error_teachers.jsonl"
)
V5_NORM_PATH = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v5_clean/normal_teachers.jsonl"
)
V7_TRAIN_PATH = (
    ROOT
    / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs/datasets/v7_sft_a1_rs_tok_b0_lr15e6/train.jsonl"
)
V8_TRAIN_PATH = (
    ROOT
    / "data/experiments/u_10o0o/u_10o0o_sft_v8_rs/datasets/v8_sft_b1_rs_tok_b010_lr25e6/train.jsonl"
)
V7_ROLLOUT_PATH = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs/rollouts/rollouts_1200_k4.jsonl"
)
V8_ROLLOUT_PATH = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v8_rs/rollouts/rollouts_800_k4.jsonl"
)
DEV2_KEY_PATH = (
    ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs/eval/dev2/dev2-key.json"
)
CAL_IDS_PATH = ROOT / "configs/evaluation/v1/sets/calibration.json"

MINOR_COMPANIES = frozenset({"두나무", "기아", "HMM", "한국전력", "국민은행"})
BUCKETS = ("<=2k", "2k-4k", ">4k")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _file_sha256(path: Path) -> str:
    """파일 전체의 SHA-256 해시를 계산한다."""
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _doc_text(corpus: Any, qid: int) -> str:
    """문항에 대응하는 원문 지문 문자열을 반환한다."""
    doc_id = corpus.qa[qid]["expected_document_ids"][0]
    raw_doc = corpus.docs[doc_id]
    return raw_doc["text"] if isinstance(raw_doc, dict) else str(raw_doc)


def _has_table(context: str) -> bool:
    """지문에 마크다운 표가 포함되어 있는지 판별한다."""
    return ("|---" in context) or ("| ---" in context) or ("|:" in context)


def _length_bucket(context: str, prompt_tokens: int | None = None) -> str:
    """Qwen3 토큰 수(있으면 실측치, 없으면 보정 글자수) 기준으로 길이 구간을 분류한다."""
    if prompt_tokens is not None:
        if prompt_tokens <= 2048:
            return "<=2k"
        if prompt_tokens <= 4096:
            return "2k-4k"
        return ">4k"
    ch = len(context)
    if ch <= 2760:
        return "<=2k"
    if ch <= 5680:
        return "2k-4k"
    return ">4k"


def _extract_fin_numbers(text: str) -> set[str]:
    """연도(2015~2026)를 제외한 핵심 재무 수치 문자열 집합을 추출한다."""
    out: set[str] = set()
    for raw in _NUM_RE.findall(str(text or "")):
        norm = raw.replace(",", "")
        if len(norm) == 4 and norm.isdigit() and 2015 <= int(norm) <= 2026:
            continue
        out.add(norm)
    return out


def verify_upgraded_answer(
    *,
    original_answer: str,
    upgraded_answer: str,
    context: str,
    max_chars: int = 1050,
) -> tuple[bool, str]:
    """구조화 보강 답변의 무환각·수치 보존·형식 안전 가드레일을 결정론적으로 검증한다."""
    orig = str(original_answer or "").strip()
    cand = str(upgraded_answer or "").strip()
    if not cand:
        return False, "빈 답변"
    if len(cand) > max_chars:
        return False, f"길이 초과({len(cand)}>{max_chars})"
    if _THINK_TAG_RE.search(cand):
        return False, "<think> 태그 혼입"

    # 원본 검증 답변에 있던 핵심 재무 수치(연도 제외)가 유실되지 않았는지 확인한다.
    orig_nums = _extract_fin_numbers(orig)
    cand_compact = cand.replace(",", "")
    if orig_nums:
        kept = 0
        for num in orig_nums:
            if num in cand_compact:
                kept += 1
            else:
                try:
                    fval = float(num)
                    if (
                        abs(fval - round(fval)) < 1e-9
                        and str(int(round(fval))) in cand_compact
                    ):
                        kept += 1
                except ValueError:
                    pass
        recall = kept / len(orig_nums)
        if recall < 0.85:
            return False, f"원본 수치 유실({kept}/{len(orig_nums)}={recall:.2f})"

    # %p 표기가 원본에 있으면 보강본에도 보존되어야 한다.
    if "%p" in orig and "%p" not in cand and "퍼센트포인트" not in cand:
        return False, "%p 단위 유실"

    # 과도한 행 반복(루프)을 차단한다.
    lines = [ln.strip() for ln in cand.splitlines() if len(ln.strip()) >= 20]
    if lines:
        _, top_cnt = Counter(lines).most_common(1)[0]
        if top_cnt >= 3:
            return False, f"동일 행 {top_cnt}회 반복"

    # 지문에도 없고 원본에도 없는 5자리 이상 대형 숫자가 임의로 추가되었는지 감시한다.
    ctx_compact = str(context or "").replace(",", "")
    orig_compact = orig.replace(",", "")
    for num in _extract_fin_numbers(cand):
        digits_only = num.replace(".", "")
        if len(digits_only) >= 5 and num not in ctx_compact and num not in orig_compact:
            # 산식 결과(= 뒤)가 아닌 생소한 대형 숫자는 환각 의심으로 보류한다.
            if "=" not in cand:
                return False, f"근거 미확인 대형 수치({num})"

    return True, "ok"


def _load_upgrade_map(upgrade_dir: Path | None) -> dict[int, str]:
    """로컬 구조화 보강 출력 JSON(upgrade_out_*.json)을 읽어 question_id 매핑으로 병합한다."""
    if upgrade_dir is None or not upgrade_dir.is_dir():
        return {}
    out: dict[int, str] = {}
    for fp in sorted(upgrade_dir.glob("upgrade_out_*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        for row in payload:
            qid = int(row["question_id"])
            ans = str(row.get("upgraded_answer") or "").strip()
            if ans:
                out[qid] = ans
    return out


def _select_wide420_candidates(
    *,
    corpus: Any,
    dev1_ids: set[int],
    dev2_ids: set[int],
    cal_ids: set[int],
    suite_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """누수가 차단된 기존 검증 풀에서 wide420(오답 282 + 정상 138)을 결정론적으로 층화 선별한다."""
    eligible = set(corpus.eligible_ids())
    banned_groups = {
        corpus.group(q) for q in (dev1_ids | dev2_ids | cal_ids) if q in corpus.qa
    }

    def _is_clean(qid: int) -> bool:
        return (
            qid in eligible
            and qid not in dev1_ids
            and qid not in dev2_ids
            and qid not in cal_ids
            and corpus.group(qid) not in banned_groups
        )

    pt_map: dict[int, int] = {}
    for rp in (V7_ROLLOUT_PATH, V8_ROLLOUT_PATH):
        if rp.is_file():
            for rec in rows(rp):
                pt_map[int(rec["question_id"])] = int(rec["prompt_tokens"])

    max_ans_chars = int(suite_cfg["dataset_spec"].get("max_answer_chars", 1250))

    v6_err = [
        r
        for r in rows(V6_ERR_PATH)
        if _is_clean(int(r["question_id"]))
        and 12 <= len(str(r.get("answer") or "").strip()) <= max_ans_chars
    ]
    v8_surg = [
        r
        for r in rows(V8_TRAIN_PATH)
        if "surg" in str(r.get("source_kind", ""))
        and _is_clean(int(r["question_id"]))
        and 12 <= len(str(r.get("teacher_answer") or "").strip()) <= max_ans_chars
    ]
    v7_surg = [
        r
        for r in rows(V7_TRAIN_PATH)
        if "surg" in str(r.get("source_kind", ""))
        and _is_clean(int(r["question_id"]))
        and 12 <= len(str(r.get("teacher_answer") or "").strip()) <= max_ans_chars
    ]

    err_pool: dict[int, dict[str, Any]] = {}
    for src, pool_rows in (
        ("v6_err", v6_err),
        ("v8_surg", v8_surg),
        ("v7_surg", v7_surg),
    ):
        for r in pool_rows:
            qid = int(r["question_id"])
            if qid in err_pool:
                continue
            ctx = _doc_text(corpus, qid)
            ans = str(r.get("teacher_answer") or r.get("answer") or "").strip()
            err_pool[qid] = {
                "question_id": qid,
                "pool_source": src,
                "target_error": str(r.get("target_error") or "기타"),
                "answer": ans,
                "bucket": _length_bucket(ctx, pt_map.get(qid)),
                "has_table": _has_table(ctx),
                "company": corpus.qa[qid]["company"],
                "doc_id": corpus.qa[qid]["expected_document_ids"][0],
                "doc_type": corpus.qa[qid]["doc_type"],
            }

    v5_norm = [
        r
        for r in rows(V5_NORM_PATH)
        if _is_clean(int(r["question_id"]))
        and int(r["question_id"]) not in err_pool
        and 12 <= len(str(r.get("answer") or "").strip()) <= 1100
    ]
    v8_anchor = [
        r
        for r in rows(V8_TRAIN_PATH)
        if r.get("tier") == "anchor"
        and _is_clean(int(r["question_id"]))
        and int(r["question_id"]) not in err_pool
        and 12 <= len(str(r.get("teacher_answer") or "").strip()) <= 1100
    ]
    norm_pool: dict[int, dict[str, Any]] = {}
    for src, pool_rows in (("v5_norm", v5_norm), ("v8_anchor", v8_anchor)):
        for r in pool_rows:
            qid = int(r["question_id"])
            if qid in norm_pool:
                continue
            ctx = _doc_text(corpus, qid)
            ans = str(r.get("teacher_answer") or r.get("answer") or "").strip()
            norm_pool[qid] = {
                "question_id": qid,
                "pool_source": src,
                "target_error": "정상 대조",
                "answer": ans,
                "bucket": _length_bucket(ctx, pt_map.get(qid)),
                "has_table": _has_table(ctx),
                "company": corpus.qa[qid]["company"],
                "doc_id": corpus.qa[qid]["expected_document_ids"][0],
                "doc_type": corpus.qa[qid]["doc_type"],
            }

    wide_spec = suite_cfg["dataset_spec"]["wide420"]
    err_quotas: dict[str, int] = dict(wide_spec["error_quotas"])
    err_total = int(wide_spec["errors"])
    require(
        sum(err_quotas.values()) == err_total, "wide420 오류 쿼터 합계가 불일치합니다."
    )
    err_bucket_target = {b: err_total // 3 for b in BUCKETS}

    selected_err: list[dict[str, Any]] = []
    sel_ids: set[int] = set()
    b_cnt: Counter[str] = Counter()
    e_cnt: Counter[str] = Counter()
    d_cnt: Counter[str] = Counter()
    c_cnt: Counter[str] = Counter()
    non_table_err_cap = 26

    for err_type, need in err_quotas.items():
        cands = [
            r
            for r in err_pool.values()
            if r["target_error"] == err_type and r["question_id"] not in sel_ids
        ]
        while e_cnt[err_type] < need and cands:
            nt_so_far = sum(not x["has_table"] for x in selected_err)
            want_nt = nt_so_far < non_table_err_cap and err_type in (
                "사건·기간 혼동",
                "근거 한계 처리 오류",
                "지문 밖 주장",
                "요구 항목 누락",
                "기타",
            )

            def _score_err(item: dict[str, Any]) -> tuple[Any, ...]:
                b_rem = err_bucket_target[item["bucket"]] - b_cnt[item["bucket"]]
                b_ok = 1 if b_rem > 0 else 0
                doc_ok = 1 if d_cnt[item["doc_id"]] < 3 else 0
                tb_match = (
                    1
                    if (not item["has_table"] if want_nt else item["has_table"])
                    else 0
                )
                src_prio = {"v6_err": 2.0, "v8_surg": 1.8, "v7_surg": 1.0}[
                    item["pool_source"]
                ]
                if (
                    item["pool_source"] == "v8_surg"
                    and "=" in item["answer"]
                    and err_type in ("계산·방향 오류", "단위·환산 오류")
                ):
                    src_prio = 2.2
                minor_bonus = (
                    2
                    if (
                        item["company"] in MINOR_COMPANIES
                        and c_cnt[item["company"]] < 15
                    )
                    else 0
                )
                return (
                    b_ok,
                    doc_ok,
                    b_rem > 10,
                    tb_match,
                    minor_bonus,
                    -d_cnt[item["doc_id"]],
                    src_prio,
                    -c_cnt[item["company"]] * 0.03,
                    -item["question_id"],
                )

            cands.sort(key=_score_err, reverse=True)
            pick = cands.pop(0)
            selected_err.append(pick)
            sel_ids.add(pick["question_id"])
            b_cnt[pick["bucket"]] += 1
            e_cnt[err_type] += 1
            d_cnt[pick["doc_id"]] += 1
            c_cnt[pick["company"]] += 1

    require(
        len(selected_err) == err_total,
        f"wide420 오답 선별 부족: {len(selected_err)}/{err_total}",
    )

    bucket_targets = dict(wide_spec["bucket_targets"])
    selected_norm: list[dict[str, Any]] = []
    non_table_total_target = 40

    for b in BUCKETS:
        need = int(bucket_targets[b]) - b_cnt[b]
        require(need >= 0, f"버킷 {b} 정상 배정 음수: {need}")
        cands = [r for r in norm_pool.values() if r["bucket"] == b]
        while need > 0 and cands:
            nt_all = sum(not x["has_table"] for x in selected_err) + sum(
                not x["has_table"] for x in selected_norm
            )
            want_nt = nt_all < non_table_total_target

            def _score_norm(item: dict[str, Any]) -> tuple[Any, ...]:
                doc_ok = 1 if d_cnt[item["doc_id"]] < 3 else 0
                tb_match = (
                    1
                    if (not item["has_table"] if want_nt else item["has_table"])
                    else 0
                )
                src_prio = 2 if item["pool_source"] == "v5_norm" else 1
                polite = (
                    1
                    if item["answer"].rstrip().endswith(("다.", "니다.", "요."))
                    else 0
                )
                good_len = 1 if 35 <= len(item["answer"]) <= 650 else 0
                minor_bonus = (
                    1
                    if (
                        item["company"] in MINOR_COMPANIES
                        and c_cnt[item["company"]] < 20
                    )
                    else 0
                )
                return (
                    doc_ok,
                    tb_match,
                    good_len,
                    minor_bonus,
                    -d_cnt[item["doc_id"]],
                    src_prio,
                    polite,
                    -c_cnt[item["company"]] * 0.03,
                    -item["question_id"],
                )

            cands.sort(key=_score_norm, reverse=True)
            pick = cands.pop(0)
            selected_norm.append(pick)
            d_cnt[pick["doc_id"]] += 1
            c_cnt[pick["company"]] += 1
            need -= 1
        require(need == 0, f"버킷 {b} 정상 대조군 부족: 남은 {need}건")

    return selected_err, selected_norm


def select_core280_subset(
    *,
    wide_errors: list[dict[str, Any]],
    wide_normals: list[dict[str, Any]],
    suite_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """wide420 내부에서 core280(오답 188 + 정상 92, 길이 균등)을 층화 추출한다."""
    core_spec = suite_cfg["dataset_spec"]["core280"]
    err_quotas: dict[str, int] = dict(core_spec["error_quotas"])
    err_total = int(core_spec["errors"])
    require(
        sum(err_quotas.values()) == err_total, "core280 오류 쿼터 합계가 불일치합니다."
    )

    err_bucket_cap = {"<=2k": 63, "2k-4k": 63, ">4k": 62}
    sel_err: list[dict[str, Any]] = []
    b_cnt: Counter[str] = Counter()
    d_cnt: Counter[str] = Counter()
    c_cnt: Counter[str] = Counter()

    for err_type, need in err_quotas.items():
        cands = [r for r in wide_errors if r["target_error"] == err_type]
        picked_n = 0
        while picked_n < need and cands:

            def _score(item: dict[str, Any]) -> tuple[Any, ...]:
                b_rem = err_bucket_cap[item["bucket"]] - b_cnt[item["bucket"]]
                has_eq = (
                    1
                    if (
                        "=" in item["answer"]
                        and err_type in ("계산·방향 오류", "단위·환산 오류")
                    )
                    else 0
                )
                has_bul = (
                    1 if ("\n-" in item["answer"] or "\n1." in item["answer"]) else 0
                )
                minor = (
                    1
                    if (
                        item["company"] in MINOR_COMPANIES
                        and c_cnt[item["company"]] < 10
                    )
                    else 0
                )
                return (
                    b_rem > 0,
                    b_rem > 8,
                    int(item["has_table"]),
                    has_eq,
                    has_bul,
                    minor,
                    -d_cnt[item["doc_id"]],
                    -c_cnt[item["company"]] * 0.04,
                    -item["question_id"],
                )

            cands.sort(key=_score, reverse=True)
            pick = cands.pop(0)
            sel_err.append(pick)
            b_cnt[pick["bucket"]] += 1
            d_cnt[pick["doc_id"]] += 1
            c_cnt[pick["company"]] += 1
            picked_n += 1
        require(picked_n == need, f"core280 오류 {err_type} 부족: {picked_n}/{need}")

    bucket_targets = dict(core_spec["bucket_targets"])
    sel_norm: list[dict[str, Any]] = []
    for b in BUCKETS:
        need = int(bucket_targets[b]) - b_cnt[b]
        require(need >= 0, f"core280 버킷 {b} 정상 목표 음수: {need}")
        cands = [r for r in wide_normals if r["bucket"] == b]
        while need > 0 and cands:

            def _score_n(item: dict[str, Any]) -> tuple[Any, ...]:
                src_prio = 2 if item["pool_source"] == "v5_norm" else 1
                minor = (
                    1
                    if (
                        item["company"] in MINOR_COMPANIES
                        and c_cnt[item["company"]] < 14
                    )
                    else 0
                )
                return (
                    -d_cnt[item["doc_id"]],
                    minor,
                    src_prio,
                    int(item["has_table"]),
                    -c_cnt[item["company"]] * 0.04,
                    -item["question_id"],
                )

            cands.sort(key=_score_n, reverse=True)
            pick = cands.pop(0)
            sel_norm.append(pick)
            d_cnt[pick["doc_id"]] += 1
            c_cnt[pick["company"]] += 1
            need -= 1
        require(need == 0, f"core280 버킷 {b} 정상 대조 부족: {need}")

    return sel_err, sel_norm


def _to_train_record(
    item: dict[str, Any], corpus: Any, baseline: dict[str, Any]
) -> dict[str, Any]:
    """선별된 학습 문항을 P0 Oracle 메시지 + 모범답안 학습 레코드로 변환한다."""
    qid = int(item["question_id"])
    qa = corpus.qa[qid]
    doc_id = qa["expected_document_ids"][0]
    ctx = _doc_text(corpus, qid)
    messages = build_oracle_messages(qa, corpus.docs, baseline)
    return {
        "question_id": qid,
        "group_id": corpus.group(qid),
        "document_id": doc_id,
        "company": qa["company"],
        "doc_type": qa["doc_type"],
        "tier": "error_refined"
        if item["target_error"] != "정상 대조"
        else "normal_anchor",
        "pool_source": item["pool_source"],
        "target_error": item["target_error"],
        "length_bucket": item["bucket"],
        "has_table": bool(item["has_table"]),
        "upgraded": bool(item.get("upgraded", False)),
        "context_chars": len(ctx),
        "context_sha256": text_hash(ctx),
        "messages": messages,
        "teacher_answer": item["answer"],
    }


def _build_key_facts_payload(
    key_path: Path, target_ids: set[int]
) -> list[dict[str, Any]]:
    """Dev-1/Dev-2 결정론적 프록시 채점용 경량 사실 목록을 추출한다."""
    raw = load(key_path)
    items = raw.get("items") or raw.get("questions") or []
    out: list[dict[str, Any]] = []
    for it in items:
        qid = int(it["question_id"])
        if qid in target_ids:
            out.append({"question_id": qid, "facts": it.get("facts", [])})
    return sorted(out, key=lambda x: x["question_id"])


def _pack_v12_bundle(out_dir: Path, suite_config_path: Path) -> Path:
    """Colab L4 단일 세션 원클릭 실행용 업로드 번들 ZIP을 생성한다(Test 정답표 완전 제외)."""
    bundle_path = out_dir / "colab_v12_p0_final_bundle.zip"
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
        *sorted(PIPELINE_DIR.glob("*.sh")),
        PIPELINE_DIR / "tests",
        suite_config_path,
        out_dir / "datasets",
    ]

    def _arc_name(path: Path) -> str:
        try:
            return path.relative_to(ROOT).as_posix()
        except ValueError:
            rel = path.relative_to(out_dir).as_posix()
            return f"data/experiments/u_10o0o/u_10o0o_sft_v12_p0_final/{rel}"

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


def _summarize_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    """학습 데이터셋의 구간·오류·표·문체 통계를 요약한다."""
    n = len(records)
    anss = [str(r["teacher_answer"]) for r in records]
    return {
        "count": n,
        "error_count": sum(r["tier"] == "error_refined" for r in records),
        "normal_count": sum(r["tier"] == "normal_anchor" for r in records),
        "error_ratio": round(
            sum(r["tier"] == "error_refined" for r in records) / max(1, n), 4
        ),
        "table_count": sum(bool(r["has_table"]) for r in records),
        "table_ratio": round(sum(bool(r["has_table"]) for r in records) / max(1, n), 4),
        "upgraded_count": sum(bool(r["upgraded"]) for r in records),
        "mean_answer_chars": round(sum(len(a) for a in anss) / max(1, n), 1),
        "max_answer_chars": max((len(a) for a in anss), default=0),
        "has_formula_count": sum("=" in a for a in anss),
        "has_bullet_count": sum(
            ("\n-" in a or "\n1." in a or "\n•" in a) for a in anss
        ),
        "has_pctp_count": sum("%p" in a for a in anss),
        "buckets": dict(Counter(r["length_bucket"] for r in records)),
        "target_errors": dict(Counter(r["target_error"] for r in records)),
        "companies": dict(Counter(r["company"] for r in records)),
        "pool_sources": dict(Counter(r["pool_source"] for r in records)),
    }


def build_v12_datasets_and_bundle(
    *,
    suite_config_path: Path = PIPELINE_DIR / "configs/v12_p0_final_suite.json",
    dev1_ids_path: Path = PIPELINE_DIR / "configs/dev_ids.json",
    dev2_ids_path: Path = PIPELINE_DIR / "configs/dev2_holdout60_ids.json",
    upgrade_dir: Path | None = None,
    out_dir: Path = V12_DEFAULT_OUT,
    pack_bundle: bool = True,
) -> dict[str, Any]:
    """v12 core280/wide420 학습셋, Dev-1/Dev-2 평가 입력·프록시 키, Test-200 추론 입력 및 번들을 생성한다."""
    suite_cfg = load(suite_config_path)
    baseline = load_baseline()
    corpus = load_train_dev_corpus()

    raw_dev1 = load(dev1_ids_path)
    dev1_ids = [
        int(x)
        for x in (raw_dev1["question_ids"] if isinstance(raw_dev1, dict) else raw_dev1)
    ]
    raw_dev2 = load(dev2_ids_path)
    dev2_ids = [
        int(x)
        for x in (raw_dev2["question_ids"] if isinstance(raw_dev2, dict) else raw_dev2)
    ]
    cal_ids = [int(x) for x in load(CAL_IDS_PATH)]

    wide_err, wide_norm = _select_wide420_candidates(
        corpus=corpus,
        dev1_ids=set(dev1_ids),
        dev2_ids=set(dev2_ids),
        cal_ids=set(cal_ids),
        suite_cfg=suite_cfg,
    )

    # 구조화 보강 답변이 제공된 경우 가드레일 통과분만 적용하고, 미달 시 검증 원본을 유지한다.
    upgrade_map = _load_upgrade_map(upgrade_dir)
    upgrade_stats = {
        "provided": len(upgrade_map),
        "accepted": 0,
        "rejected": 0,
        "reject_reasons": [],
    }
    for item in wide_err:
        qid = int(item["question_id"])
        if qid not in upgrade_map:
            item["upgraded"] = False
            continue
        ok, reason = verify_upgraded_answer(
            original_answer=item["answer"],
            upgraded_answer=upgrade_map[qid],
            context=_doc_text(corpus, qid),
        )
        if ok:
            item["answer"] = upgrade_map[qid]
            item["upgraded"] = True
            upgrade_stats["accepted"] += 1
        else:
            item["upgraded"] = False
            upgrade_stats["rejected"] += 1
            upgrade_stats["reject_reasons"].append(
                {"question_id": qid, "reason": reason}
            )

    core_err, core_norm = select_core280_subset(
        wide_errors=wide_err,
        wide_normals=wide_norm,
        suite_cfg=suite_cfg,
    )

    wide_items = sorted(wide_err + wide_norm, key=lambda x: int(x["question_id"]))
    core_items = sorted(core_err + core_norm, key=lambda x: int(x["question_id"]))

    wide_ids = [int(x["question_id"]) for x in wide_items]
    core_ids = [int(x["question_id"]) for x in core_items]
    require(
        len(wide_ids) == len(set(wide_ids)) == 420, "wide420 문항 수/중복 검증 실패"
    )
    require(
        len(core_ids) == len(set(core_ids)) == 280, "core280 문항 수/중복 검증 실패"
    )
    require(
        set(core_ids).issubset(set(wide_ids)),
        "core280은 wide420의 부분집합이어야 합니다.",
    )

    # 전이적 공시 그룹 기준 Dev-1, Dev-2, Test, Calibration 완전 무누수 검증.
    corpus.assert_no_leakage(wide_ids, sorted(set(dev1_ids) | set(dev2_ids)))
    corpus.assert_no_leakage(core_ids, sorted(set(dev1_ids) | set(dev2_ids)))

    wide_records = [_to_train_record(x, corpus, baseline) for x in wide_items]
    core_records = [_to_train_record(x, corpus, baseline) for x in core_items]

    ds_dir = out_dir / "datasets"
    wide_path = ds_dir / "wide420/train.jsonl"
    core_path = ds_dir / "core280/train.jsonl"
    _write_jsonl(wide_path, wide_records)
    _write_jsonl(core_path, core_records)

    # Dev-1 (120) · Dev-2 (60) 추론 입력 및 경량 프록시 사실 키 생성.
    dev1_records = _build_dev_records(dev1_ids, corpus, baseline)
    dev2_records = _build_dev_records(dev2_ids, corpus, baseline)
    _write_jsonl(ds_dir / "dev1_eval/dev.jsonl", dev1_records)
    _write_jsonl(ds_dir / "dev2_eval/dev.jsonl", dev2_records)
    _save_overwrite(
        ds_dir / "dev1_eval/dev_key_facts.json",
        _build_key_facts_payload(DEV1_KEY_PATH, set(dev1_ids)),
    )
    _save_overwrite(
        ds_dir / "dev2_eval/dev_key_facts.json",
        _build_key_facts_payload(DEV2_KEY_PATH, set(dev2_ids)),
    )

    # sft-test-200 (200) 추론 전용 입력 생성 (정답표 미포함).
    test200_records = _build_test200_inference_inputs(baseline)
    _write_jsonl(ds_dir / "test200_eval/questions_with_messages.jsonl", test200_records)

    manifest = {
        "suite_id": suite_cfg["suite_id"],
        "leakage_checked": True,
        "dev1_count": len(dev1_records),
        "dev2_count": len(dev2_records),
        "test200_count": len(test200_records),
        "core280_sha256": _file_sha256(core_path),
        "wide420_sha256": _file_sha256(wide_path),
        "core280_stats": _summarize_dataset(core_records),
        "wide420_stats": _summarize_dataset(wide_records),
        "upgrade_stats": upgrade_stats,
        "core280_ids": core_ids,
        "wide420_ids": wide_ids,
    }
    _save_overwrite(ds_dir / "dataset_manifest.json", manifest)

    bundle_path = _pack_v12_bundle(out_dir, suite_config_path) if pack_bundle else None
    summary = {
        "suite_id": suite_cfg["suite_id"],
        "out_dir": str(out_dir),
        "bundle_path": str(bundle_path) if bundle_path else None,
        "bundle_size_kib": round(bundle_path.stat().st_size / 1024, 1)
        if bundle_path
        else None,
        "core280": manifest["core280_stats"],
        "wide420": manifest["wide420_stats"],
        "upgrade_stats": upgrade_stats,
    }
    _save_overwrite(out_dir / "v12_prep_summary.json", summary)
    return summary


def main() -> None:
    """CLI 인자를 파싱해 v12 학습셋 및 Colab 업로드 번들을 조립한다."""
    parser = argparse.ArgumentParser(
        description="v12 P0 고정 최종 스윕 데이터셋·번들 빌더"
    )
    parser.add_argument(
        "--suite-config",
        type=Path,
        default=PIPELINE_DIR / "configs/v12_p0_final_suite.json",
    )
    parser.add_argument("--upgrade-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=V12_DEFAULT_OUT)
    parser.add_argument("--no-bundle", action="store_true")
    args = parser.parse_args()

    summary = build_v12_datasets_and_bundle(
        suite_config_path=args.suite_config,
        upgrade_dir=args.upgrade_dir,
        out_dir=args.out_dir,
        pack_bundle=not args.no_bundle,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
