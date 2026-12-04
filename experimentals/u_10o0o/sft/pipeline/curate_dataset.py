"""SFT v4_scaled용 검증 교정·정상 모범답안 풀 및 선호쌍을 재현 가능하게 구축한다."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import (  # noqa: E402
    build_oracle_messages,
    load_baseline,
    validate_preference_pair,
)
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import (
    CATALOG,
    DEFAULT_CONFIG_DIR,
    load,
    load_policy,
    require,
    save_new,
)  # noqa: E402
from src.evaluation.numeric import normalize_unit  # noqa: E402

_BAD_PHRASES = (
    "<think>",
    "제공된 문서",
    "제공해주신 문서",
    "주어진 문서",
    "질문하신",
    "추정됩니다",
    "시사합니다",
    "일반적으로",
    "것으로 보입니다",
    "볼 수 있습니다",
    "해석할 수 있습니다",
    "기여할 것으로",
    "전망됩니다",
    "알 수 있습니다",
)
_TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9.%]{2,}")

# policy.json 공식 태그 8종을 포괄하는 서로 다른 공시 그룹 8개 기반 선호쌍 표본 정의
_PREFERENCE_SPECS: tuple[tuple[str, int, str], ...] = (
    ("p01", 9836, "단위·환산 오류"),
    ("p02", 14347, "계산·방향 오류"),
    ("p03", 5443, "대상·계정 혼동"),
    ("p04", 1649, "사건·기간 혼동"),
    ("p05", 1361, "요구 항목 누락"),
    ("p06", 13933, "대상 행 누락"),
    ("p07", 14327, "지문 밖 주장"),
    ("p08", 13577, "근거 한계 처리 오류"),
)

_TYPO_FIXES = (
    ("성공가 보고됐다", "성공이 보고됐다"),
    ("개발가 보고됐다", "개발이 보고됐다"),
    ("양산가 보고됐다", "양산이 보고됐다"),
    ("공개가 보고됐다", "공개가 보고됐다"),
)


def synthesize_answer_from_facts(facts: list[dict[str, Any]]) -> str:
    """채점표의 검증된 필수 사실 문장들을 자연스럽게 결합하고 사소한 조사 오탈자를 교정한다."""
    parts: list[str] = []
    for fact in facts:
        text = str(fact["expect"]).strip()
        for src, dst in _TYPO_FIXES:
            text = text.replace(src, dst)
        if text and text[-1] not in ".?!":
            text += "."
        parts.append(text)
    return " ".join(parts)


def _candidate_numeric_forms(num: dict[str, Any]) -> list[str]:
    val = str(num["value"]).lstrip("+")
    forms = [val]
    dec = Decimal(val)
    for places in num.get("round_places") or ():
        q = Decimal(1) if places == 0 else Decimal(f"1e-{places}")
        forms.append(str(dec.quantize(q, rounding=ROUND_HALF_UP)))
    if num.get("unit") == "억원" and dec == dec.to_integral_value():
        eok = int(abs(dec))
        if eok >= 10_000:
            jo, rem = divmod(eok, 10_000)
            forms.append(f"{jo}조 {rem}" if rem else f"{jo}조")
    return forms


def passes_numeric_contract(facts: list[dict[str, Any]], answer: str) -> bool:
    """답변이 채점표의 모든 수치·반올림·조·억 환산·단위 계약을 충족하는지 검사한다."""
    clean = answer.replace(",", "")
    for fact in facts:
        if "number" not in fact:
            continue
        num = fact["number"]
        unit = num.get("unit", "")
        if not any(form in clean for form in _candidate_numeric_forms(num)):
            return False
        if unit == "%p" and "%p" not in answer:
            return False
        if unit and not num.get("allow_unit_omission"):
            if unit not in answer and normalize_unit(unit) not in answer:
                if not (unit == "%" and ("%" in answer or "퍼센트" in answer)):
                    return False
    return True


def min_fact_token_recall(facts: list[dict[str, Any]], answer: str) -> float:
    """각 필수 사실 내 핵심 어휘가 후보 답변에 포함된 최소 비율을 계산한다."""
    clean = answer.replace(",", "")
    recalls: list[float] = []
    for fact in facts:
        toks = [
            tok.rstrip("은는이가을를의로에와과다.")
            for tok in _TOKEN_RE.findall(fact["expect"].replace(",", ""))
        ]
        toks = [tok for tok in toks if len(tok) >= 2]
        if not toks:
            continue
        recalls.append(sum(1 for tok in toks if tok in clean) / len(toks))
    return min(recalls) if recalls else 1.0


def _index_local_p0_answers(
    exp_dir: Path, is_safe: Any
) -> tuple[dict[str, str], dict[int, str]]:
    """로컬 실험 산출물에서 안전 영역의 기존 P0 응답을 SHA-256과 문항 ID로 색인한다."""
    by_sha: dict[str, str] = {}
    by_qid: dict[int, str] = {}
    if not exp_dir.exists():
        return by_sha, by_qid
    for fp in sorted(exp_dir.rglob("*.json*")):
        if fp.name.startswith(".") or fp.suffix not in (".json", ".jsonl"):
            continue
        if "cache" in fp.parts or "checkpoints" in fp.parts or "judge" in fp.name:
            continue
        try:
            raw = fp.read_text(encoding="utf-8")
            rows = (
                [json.loads(line) for line in raw.splitlines() if line.strip()]
                if fp.suffix == ".jsonl"
                else json.loads(raw)
            )
        except (OSError, ValueError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not (
                isinstance(row, dict) and "question_id" in row and row.get("answer")
            ):
                continue
            raw_qid = row["question_id"]
            if type(raw_qid) is int:
                qid = raw_qid
            elif isinstance(raw_qid, str) and raw_qid.isdigit():
                qid = int(raw_qid)
            else:
                continue
            if not is_safe(qid):
                continue
            ans = str(row["answer"]).strip()
            if not ans:
                continue
            sha = row.get("answer_sha256") or hashlib.sha256(ans.encode()).hexdigest()
            by_sha.setdefault(sha, ans)
            by_qid.setdefault(qid, ans)
    return by_sha, by_qid


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def _select_verified_reference(
    qa_row: dict[str, Any],
    facts: list[dict[str, Any]],
    *,
    max_len: int,
    min_recall: float = 0.72,
) -> tuple[str, str] | None:
    best: tuple[str, str] | None = None
    for ref in qa_row.get("reference_answers", []):
        ans = str(ref.get("answer", "")).strip()
        if not (35 <= len(ans) <= max_len):
            continue
        if any(phrase in ans for phrase in _BAD_PHRASES):
            continue
        if not passes_numeric_contract(facts, ans):
            continue
        if min_fact_token_recall(facts, ans) < min_recall:
            continue
        if best is None or len(ans) < len(best[0]):
            best = (ans, str(ref.get("model", "reference")))
    return best


def curate_pools(
    *,
    dev_ids_path: Path,
    out_dir: Path,
    target_normal: int = 350,
    target_error: int = 350,
    max_per_group: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """기존 인간 검수본·실측 P0 오답·안전 Train/Dev 풀을 조합해 균형 모범답안과 선호쌍을 생성한다."""
    corpus = load_train_dev_corpus()
    catalog = {item["question_id"]: item for item in load(CATALOG)["items"]}
    dev_ids = load(dev_ids_path)
    dev_set = set(dev_ids)
    dev_groups = {corpus.group(q) for q in dev_set}
    exp_root = ROOT / "data/experiments"

    def is_safe(qid: int) -> bool:
        return (
            isinstance(qid, int)
            and qid in corpus.qa
            and qid not in dev_set
            and corpus.group(qid) not in dev_groups
            and corpus.group(qid) not in corpus.protected_groups
        )

    p0_by_sha, p0_by_qid = _index_local_p0_answers(exp_root, is_safe)

    normal_map: dict[int, dict[str, Any]] = {}
    error_map: dict[int, dict[str, Any]] = {}
    group_counts: Counter[Any] = Counter()

    def register(target_map: dict[int, dict[str, Any]], row: dict[str, Any]) -> bool:
        qid = row["question_id"]
        if not is_safe(qid) or qid in normal_map or qid in error_map:
            return False
        grp = corpus.group(qid)
        if group_counts[grp] >= max_per_group:
            return False
        target_map[qid] = row
        group_counts[grp] += 1
        return True

    # 1. 기존 인간·원문 검수 완료 171건(v2 + v3 교정) 적재
    with zipfile.ZipFile(exp_root / "sft_p0_v2/inputs-v2.zip") as zf:
        raw_teachers = json.loads(zf.read("teachers.json"))
        pools = json.loads(zf.read("pools.json"))
    edits: dict[int, str] = {}
    with (exp_root / "sft_p0_v3_teacher11/inputs/next-teacher-edits.tsv").open(
        encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            edits[int(row["question_id"])] = row["answer"].strip()

    add_obs = {
        int(r["question_id"]): r
        for r in csv.DictReader(
            (
                ROOT / "experimentals/u_10o0o/archive/sft_v2/additional-p0-review.tsv"
            ).open(encoding="utf-8"),
            delimiter="\t",
        )
    }
    probe_obs = {
        int(r["question_id"]): r
        for r in csv.DictReader(
            (ROOT / "experimentals/u_10o0o/archive/sft_v2/probe-review.tsv").open(
                encoding="utf-8"
            ),
            delimiter="\t",
        )
    }

    for raw_k, raw_ans in sorted(
        raw_teachers.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 10**9
    ):
        if not raw_k.isdigit():
            continue
        qid = int(raw_k)
        ans = edits.get(qid, str(raw_ans)).strip()
        if qid in pools["clean47"]:
            register(
                normal_map,
                {
                    "question_id": qid,
                    "answer": ans,
                    "target_error": "정상 대조",
                    "source_kind": "v2_clean47",
                },
            )
        elif qid in add_obs:
            if add_obs[qid]["observed"] == "정상 대조":
                register(
                    normal_map,
                    {
                        "question_id": qid,
                        "answer": ans,
                        "target_error": "정상 대조",
                        "source_kind": "v2_extra_normal",
                    },
                )
            else:
                register(
                    error_map,
                    {
                        "question_id": qid,
                        "answer": ans,
                        "target_error": add_obs[qid]["selection"],
                        "source_kind": "v2_extra_error",
                    },
                )
        elif qid in probe_obs:
            if (
                probe_obs[qid]["질문 기준"] == "완전 충족"
                and not probe_obs[qid]["관찰 오류"].strip()
            ):
                register(
                    normal_map,
                    {
                        "question_id": qid,
                        "answer": ans,
                        "target_error": "정상 대조",
                        "source_kind": "v2_probe_normal",
                    },
                )
            else:
                register(
                    error_map,
                    {
                        "question_id": qid,
                        "answer": ans,
                        "target_error": probe_obs[qid]["관찰 오류"].strip() or "기타",
                        "source_kind": "v2_probe_error",
                    },
                )
        else:
            register(
                error_map,
                {
                    "question_id": qid,
                    "answer": ans,
                    "target_error": "기타",
                    "source_kind": "v2_curated",
                },
            )

    # 2. 기존 검수 완료 P0 정상 응답(orig_v2, pilot48) 적재
    for line in (
        (exp_root / "sft_original_v2/assessments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = int(row["question_id"])
        if row.get("grade") == "완전 충족" and is_safe(qid):
            ans = p0_by_sha.get(row.get("answer_sha256", "")) or p0_by_qid.get(qid, "")
            if ans:
                register(
                    normal_map,
                    {
                        "question_id": qid,
                        "answer": ans,
                        "target_error": "정상 대조",
                        "source_kind": "orig_v2_p0_pass",
                    },
                )

    for line in (
        (exp_root / "base_gpu_pilot48_v1/quality_labels.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = int(row["question_id"])
        if row.get("grade") == "완전 충족" and is_safe(qid):
            ans = p0_by_sha.get(row.get("answer_sha256", "")) or p0_by_qid.get(qid, "")
            if ans:
                register(
                    normal_map,
                    {
                        "question_id": qid,
                        "answer": ans,
                        "target_error": "정상 대조",
                        "source_kind": "pilot48_p0_pass",
                    },
                )

    # 3. 진단 완료된 실제 P0 오답(errors_134 + pilot48 + orig_v2)을 채점표 사실 기준으로 교정 작성
    p0_rejected_by_qid: dict[int, str] = {}
    diagnosed_rows: list[tuple[int, str, str, str]] = []
    for line in (
        (exp_root / "sft_data_v1/errors_134.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = int(row["question_id"])
        obs_list = row.get("accepted_observations") or row.get("observations") or []
        obs = obs_list[0] if obs_list else {}
        grade_val = obs.get("grade", "")
        p0_ans = p0_by_sha.get(obs.get("answer_sha256", "")) or p0_by_qid.get(qid, "")
        diagnosed_rows.append((qid, row["primary_error"], grade_val, p0_ans))

    for line in (
        (exp_root / "base_gpu_pilot48_v1/quality_labels.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = int(row["question_id"])
        if row.get("grade") in ("부분 충족", "미흡"):
            p0_ans = p0_by_sha.get(row.get("answer_sha256", "")) or p0_by_qid.get(
                qid, ""
            )
            diagnosed_rows.append(
                (qid, row.get("primary_error") or "기타", row["grade"], p0_ans)
            )

    for line in (
        (exp_root / "sft_original_v2/assessments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = int(row["question_id"])
        if row.get("grade") in ("부분 충족", "미흡"):
            p0_ans = p0_by_sha.get(row.get("answer_sha256", "")) or p0_by_qid.get(
                qid, ""
            )
            diagnosed_rows.append(
                (
                    qid,
                    (row.get("observed_errors") or ["기타"])[0],
                    row["grade"],
                    p0_ans,
                )
            )

    for qid, err_label, grade_val, p0_ans in diagnosed_rows:
        if not is_safe(qid) or qid in normal_map or qid in error_map:
            continue
        if p0_ans:
            p0_rejected_by_qid[qid] = p0_ans
        if grade_val == "완전 충족" and p0_ans:
            register(
                normal_map,
                {
                    "question_id": qid,
                    "answer": p0_ans,
                    "target_error": "정상 대조",
                    "source_kind": "diagnosed_p0_pass",
                },
            )
            continue
        facts = catalog[qid]["facts"]
        ans = synthesize_answer_from_facts(facts)
        require(
            passes_numeric_contract(facts, ans), f"{qid}: synthesized numeric mismatch"
        )
        register(
            error_map,
            {
                "question_id": qid,
                "answer": ans,
                "target_error": err_label,
                "source_kind": "p0_error_curated",
            },
        )

    # 4. 미노출 안전 그룹에서 한계 고지(limit)·수치/단위·다중사실 약점 교정 문항 확충
    limit_added = 0
    for qid in sorted(corpus.qa):
        if len(error_map) >= target_error or limit_added >= 30:
            break
        if not is_safe(qid) or qid in normal_map or qid in error_map:
            continue
        if group_counts[corpus.group(qid)] >= 1:
            continue
        facts = catalog[qid]["facts"]
        if not any(f.get("kind") == "limit" for f in facts):
            continue
        doc_text = corpus.docs[catalog[qid]["document_id"]]["text"]
        if len(doc_text) > 10000:
            continue
        ans = synthesize_answer_from_facts(facts)
        if not passes_numeric_contract(facts, ans):
            continue
        if register(
            error_map,
            {
                "question_id": qid,
                "answer": ans,
                "target_error": "근거 한계 처리 오류",
                "source_kind": "limit_curated",
            },
        ):
            limit_added += 1

    # 4-b. 수치·단위(%p 포함) 및 다중사실(3건+) 약점 표적 정제 문항 확충
    for pass_mode, quota in (("number", 115), ("multi", 100)):
        added = 0
        for qid in sorted(corpus.qa):
            if len(error_map) >= target_error or added >= quota:
                break
            if not is_safe(qid) or qid in normal_map or qid in error_map:
                continue
            facts = catalog[qid]["facts"]
            if any(f.get("kind") == "limit" for f in facts):
                continue
            if pass_mode == "number" and not any("number" in f for f in facts):
                continue
            if pass_mode == "multi" and (
                any("number" in f for f in facts) or len(facts) < 3
            ):
                continue
            doc_text = corpus.docs[catalog[qid]["document_id"]]["text"]
            if len(doc_text) > 10000:
                continue
            cand = _select_verified_reference(corpus.qa[qid], facts, max_len=550)
            if cand is None:
                continue
            ans, model_name = cand
            tag = "단위·증감 계산" if pass_mode == "number" else "요구 항목 누락"
            if register(
                error_map,
                {
                    "question_id": qid,
                    "answer": ans,
                    "target_error": tag,
                    "source_kind": f"verified_{pass_mode}:{model_name}",
                },
            ):
                added += 1

    # 부족 시 안전 수치·다중사실 문항은 채점표 사실 기반으로 추가 충원
    if len(error_map) < target_error:
        for qid in sorted(corpus.qa):
            if len(error_map) >= target_error:
                break
            if not is_safe(qid) or qid in normal_map or qid in error_map:
                continue
            facts = catalog[qid]["facts"]
            if any("number" in f for f in facts) or len(facts) >= 3:
                doc_text = corpus.docs[catalog[qid]["document_id"]]["text"]
                if len(doc_text) > 10000:
                    continue
                ans = synthesize_answer_from_facts(facts)
                if not passes_numeric_contract(facts, ans):
                    continue
                register(
                    error_map,
                    {
                        "question_id": qid,
                        "answer": ans,
                        "target_error": "요구 항목 누락",
                        "source_kind": "fact_curated_weakness",
                    },
                )

    # 5. 미노출 안전 그룹에서 정상 대조군(1~2사실 + 3사실 이상 균형) 확충
    for qid in sorted(corpus.qa):
        if len(normal_map) >= target_normal:
            break
        if not is_safe(qid) or qid in normal_map or qid in error_map:
            continue
        facts = catalog[qid]["facts"]
        if any(f.get("kind") == "limit" for f in facts):
            continue
        doc_text = corpus.docs[catalog[qid]["document_id"]]["text"]
        if len(doc_text) > 10000:
            continue
        cand = _select_verified_reference(corpus.qa[qid], facts, max_len=450)
        if cand is None:
            continue
        ans, model_name = cand
        register(
            normal_map,
            {
                "question_id": qid,
                "answer": ans,
                "target_error": "정상 대조",
                "source_kind": f"verified_normal:{model_name}",
            },
        )

    normal_rows = [normal_map[q] for q in sorted(normal_map)]
    error_rows = [error_map[q] for q in sorted(error_map)]

    # 6. 실제 P0 오답 기반 선호쌍(preference_pairs.jsonl) 8건 생성 및 검증
    baseline = load_baseline()
    allowed_errors = set(load_policy(DEFAULT_CONFIG_DIR)["errors"])
    forbidden_docs = {corpus.qa[q]["expected_document_ids"][0] for q in dev_set}
    test_catalog_items = [
        item
        for item in load(CATALOG)["items"]
        if item["question_id"] in corpus.test_ids
    ]
    forbidden_docs.update(item["document_id"] for item in test_catalog_items)

    pref_pairs: list[dict[str, Any]] = []
    for pair_id, qid, tag in _PREFERENCE_SPECS:
        require(tag in allowed_errors, f"Unknown error tag: {tag}")
        require(
            is_safe(qid) and qid in p0_rejected_by_qid,
            f"{qid}: missing safe rejected P0 source",
        )
        qa_row = corpus.qa[qid]
        doc_id = qa_row["expected_document_ids"][0]
        messages = build_oracle_messages(qa_row, corpus.docs, baseline=baseline)
        chosen = (
            error_map[qid]["answer"]
            if qid in error_map
            else synthesize_answer_from_facts(catalog[qid]["facts"])
        )
        pair = {
            "pair_id": pair_id,
            "question_id": qid,
            "document_id": doc_id,
            "split": "train",
            "target_error": tag,
            "prompt": messages[-1]["content"],
            "chosen": chosen,
            "rejected": p0_rejected_by_qid[qid],
        }
        validate_preference_pair(pair, forbidden_doc_ids=forbidden_docs)
        pref_pairs.append(pair)

    normal_path = out_dir / "normal_teachers.jsonl"
    error_path = out_dir / "error_teachers.jsonl"
    pref_path = out_dir / "preference_pairs.jsonl"
    summary_path = out_dir / "curation_summary.json"

    _write_jsonl(normal_path, normal_rows)
    _write_jsonl(error_path, error_rows)
    _write_jsonl(pref_path, pref_pairs)

    if summary_path.exists():
        summary_path.unlink()
    summary = {
        "normal_count": len(normal_rows),
        "error_count": len(error_rows),
        "preference_pairs_count": len(pref_pairs),
        "unique_groups": len(group_counts),
        "max_group_size": max(group_counts.values()) if group_counts else 0,
        "normal_sources": dict(
            Counter(r["source_kind"].split(":")[0] for r in normal_rows)
        ),
        "error_sources": dict(
            Counter(r["source_kind"].split(":")[0] for r in error_rows)
        ),
        "error_targets": dict(Counter(r["target_error"] for r in error_rows)),
        "preference_tags": [p["target_error"] for p in pref_pairs],
    }
    save_new(summary_path, summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    """v4_scaled용 모범답안 풀 및 선호쌍 구축 CLI 진입점."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev-ids",
        type=Path,
        default=PIPELINE_DIR / "configs/dev_ids.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v4_scaled",
    )
    parser.add_argument("--target-normal", type=int, default=350)
    parser.add_argument("--target-error", type=int, default=350)
    parser.add_argument("--max-per-group", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    summary = curate_pools(
        dev_ids_path=args.dev_ids,
        out_dir=args.out_dir,
        target_normal=args.target_normal,
        target_error=args.target_error,
        max_per_group=args.max_per_group,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
