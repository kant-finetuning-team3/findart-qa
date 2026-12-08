"""v13_final 하이브리드 Minimal-Edit 정제셋(compact280/compact360) 및 RunPod 번들 빌더."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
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
from src.evaluation import digest, load, require, rows, text_hash  # noqa: E402
from src.evaluation.catalog import candidate_questions  # noqa: E402

V13_DEFAULT_SUITE = PIPELINE_DIR / "configs/v13_runpod_final_suite.json"
V13_DEFAULT_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v13_final"
DEV1_IDS_PATH = PIPELINE_DIR / "configs/dev_ids.json"
DEV2_IDS_PATH = PIPELINE_DIR / "configs/dev2_holdout60_ids.json"
SFT_TEST200_IDS_PATH = ROOT / "configs/evaluation/v1/sets/sft-test-200.json"
ANSWER_KEY_PATH = ROOT / "configs/evaluation/v1/answer-key.json"

_NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_PREAMBLE_LINE_RE = re.compile(
    r"^[^\n]{4,140}(?:다음과 같습니다|정리하면 다음과 같습니다|확인 내용은 다음과 같습니다|"
    r"현황은 다음과 같습니다|내용은 다음과 같습니다|요약하면 다음과 같습니다|"
    r"아래와 같습니다)\s*[:.]?\s*$"
)
_SOURCE_FOOTER_RE = re.compile(
    r"^(?:※|[*•\-]\s*\**자료\s*출처|[*•\-]\s*\**출처|\**자료\s*출처|\**출처\s*:)[^\n]*$"
)
_LIMIT_CUE_RE = re.compile(
    r"(?:확인할\s*수\s*없|기재되어\s*있지\s*않|명시되어\s*있지\s*않|제시되어\s*있지\s*않|"
    r"파악할\s*수\s*없|알\s*수\s*없|판단할\s*수\s*없|별도로\s*구분되어\s*있지\s*않|근거가\s*없)"
)


def _file_sha256(path: Path) -> str:
    """파일의 SHA-256 해시를 계산한다."""
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _doc_text(corpus: Any, qid: int) -> str:
    """문항에 대응하는 원문 공시 발췌 문자열을 반환한다."""
    doc_id = corpus.qa[qid]["expected_document_ids"][0]
    raw_doc = corpus.docs[doc_id]
    return raw_doc["text"] if isinstance(raw_doc, dict) else str(raw_doc)


def _has_table(context: str) -> bool:
    """발췌 지문에 마크다운 표가 포함되어 있는지 판별한다."""
    return ("|---" in context) or ("| ---" in context) or ("|:" in context)


def _length_bucket(context: str, prompt_tokens: int | None = None) -> str:
    """Qwen3 토큰 실측치 또는 보정 글자 수 기준으로 3개 길이 구간을 분류한다."""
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


def _company_variants(company: str) -> list[str]:
    """회사명 비교를 위한 표기 변형(주식회사·(주)·㈜ 제외/포함) 목록을 생성한다."""
    base = str(company or "").strip()
    if not base:
        return []
    stripped = re.sub(r"(?:주식회사|\(주\)|㈜|\s+)", "", base)
    variants = [base]
    if stripped and stripped not in variants:
        variants.append(stripped)
    return variants


def has_ungrounded_company_prefix(
    answer: str, *, company: str, context: str, window_chars: int = 50
) -> bool:
    """지문 본문에 없는 회사명이 답변 첫 50자 서두에 임의 삽입되었는지 판별한다."""
    ans_head = str(answer or "").strip()[:window_chars]
    ctx = str(context or "")
    variants = _company_variants(company)
    if not ans_head or not variants:
        return False
    in_context = any(v in ctx for v in variants)
    if in_context:
        return False
    return any(v in ans_head for v in variants)


def clean_teacher_answer(answer: str, *, company: str, context: str) -> str:
    """장황한 도입문·지문 미기재 회사명 서두·출처 각주를 결정론적으로 정리한다."""
    text = str(answer or "").strip()
    if not text:
        return ""

    # 1) 끝부분 출처 각주 행을 제거한다.
    lines = text.splitlines()
    while lines and (
        not lines[-1].strip() or _SOURCE_FOOTER_RE.match(lines[-1].strip())
    ):
        lines.pop()

    # 2) 도입부("OOO의 ... 다음과 같습니다.") 1줄이 본문/불렛 앞에 단독으로 있으면 제거한다.
    if len(lines) >= 2:
        first = lines[0].strip()
        rest_nonempty = [ln.strip() for ln in lines[1:] if ln.strip()]
        if rest_nonempty and _PREAMBLE_LINE_RE.match(first):
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines.pop(0)

    cleaned = "\n".join(lines).strip()

    # 3) 지문 본문에 없는 회사명이 문장 첫머리 주어로 붙어 있으면 제거한다.
    if has_ungrounded_company_prefix(cleaned, company=company, context=context):
        for variant in sorted(_company_variants(company), key=len, reverse=True):
            pat = re.compile(
                rf"^(?:\*\*)?{re.escape(variant)}(?:\s*(?:\(주\)|㈜|주식회사))?(?:\*\*)?"
                rf"(?:의|은|는|이|가|에서|에\s*따르면)\s+"
            )
            updated = pat.sub("", cleaned, count=1).strip()
            if updated and updated != cleaned:
                cleaned = updated
                break

    # 4) 지문 미기재 회사명 + 공시 문서 유형 서두 또는 첫 문장 내 수식어("삼성전자 계열사")를 정리한다.
    if has_ungrounded_company_prefix(cleaned, company=company, context=context):
        for variant in sorted(_company_variants(company), key=len, reverse=True):
            pat = re.compile(
                rf"^{re.escape(variant)}(?:\s*(?:\(주\)|㈜|주식회사))?\s+"
                r"(?:사업보고서|반기보고서|분기보고서|기업지배구조보고서|주요사항보고서|공시)[^\s]*\s+"
            )
            updated = pat.sub("", cleaned, count=1).strip()
            if updated and updated != cleaned:
                cleaned = updated
                break
    if has_ungrounded_company_prefix(cleaned, company=company, context=context):
        for variant in sorted(_company_variants(company), key=len, reverse=True):
            pat = re.compile(
                rf"{re.escape(variant)}(?:\s*(?:\(주\)|㈜|주식회사))?\s+(?=계열사|종속기업|이사회|사업부문|임원|공시)"
            )
            updated = pat.sub("", cleaned, count=1).strip()
            if updated and updated != cleaned:
                cleaned = updated
                break

    # 5) 과도한 연속 빈 줄을 단일 빈 줄로 축약한다.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned if cleaned else text


def _extract_fin_numbers(text: str) -> set[str]:
    """연도(2015~2026)를 제외한 핵심 재무 수치 문자열 집합을 추출한다."""
    out: set[str] = set()
    for raw in _NUM_RE.findall(str(text or "")):
        norm = raw.replace(",", "")
        if len(norm) == 4 and norm.isdigit() and 2015 <= int(norm) <= 2026:
            continue
        out.add(norm)
    return out


def verify_refined_answer(
    *,
    original_answer: str,
    refined_answer: str,
    context: str,
    company: str,
    max_chars: int = 750,
    min_number_recall: float = 0.9,
) -> tuple[bool, str]:
    """AI Minimal-Edit 압축 답변의 수치·단위·근거 한계·무환각 안전 가드레일을 검증한다."""
    orig = str(original_answer or "").strip()
    cand = str(refined_answer or "").strip()
    if not cand:
        return False, "빈 답변"
    if len(cand) > max_chars:
        return False, f"길이 초과({len(cand)}>{max_chars})"
    if len(cand) > int(len(orig) * 1.05) + 15:
        return False, f"압축 실패({len(orig)}->{len(cand)})"
    if _THINK_TAG_RE.search(cand):
        return False, "<think> 태그 혼입"
    if has_ungrounded_company_prefix(cand, company=company, context=context):
        return False, f"지문 미기재 회사명 서두({company})"

    # 원본 검증 답변의 핵심 재무 수치 보존율을 점검한다.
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
        if recall < min_number_recall:
            return False, f"원본 수치 유실({kept}/{len(orig_nums)}={recall:.2f})"

    # %p 단위가 원본에 있으면 압축본에도 보존되어야 한다.
    if "%p" in orig and "%p" not in cand and "퍼센트포인트" not in cand:
        return False, "%p 단위 유실"

    # 근거 한계 표현이 원본에 있으면 압축본에도 유지되어야 한다.
    if _LIMIT_CUE_RE.search(orig) and not _LIMIT_CUE_RE.search(cand):
        return False, "근거 한계 고지 유실"

    # 동일 행 3회 이상 반복 루프를 차단한다.
    lines = [ln.strip() for ln in cand.splitlines() if len(ln.strip()) >= 20]
    if lines:
        _, top_cnt = Counter(lines).most_common(1)[0]
        if top_cnt >= 3:
            return False, f"동일 행 {top_cnt}회 반복"

    # 지문과 원본 어디에도 없는 5자리 이상 숫자의 임의 생성을 차단한다.
    ctx_compact = str(context or "").replace(",", "")
    orig_compact = orig.replace(",", "")
    for num in _extract_fin_numbers(cand):
        digits_only = num.replace(".", "")
        if len(digits_only) >= 5 and num not in ctx_compact and num not in orig_compact:
            if "=" not in cand:
                return False, f"근거 미확인 대형 수치({num})"

    return True, "ok"


def _load_candidate_pools(
    corpus: Any,
    *,
    excluded_ids: set[int],
    excluded_groups: set[int],
    max_answer_chars: int,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """기존 u_10o0o 검증 풀(v12/v6/v5/v4)을 우선순위대로 통합해 클리닝된 후보 맵을 만든다."""
    eligible_set = (
        set(corpus.eligible_ids(excluded_groups=excluded_groups)) - excluded_ids
    )
    exp_root = ROOT / "data/experiments/u_10o0o"

    err_pool: dict[int, dict[str, Any]] = {}
    norm_pool: dict[int, dict[str, Any]] = {}

    def _register(
        qid: int,
        raw_ans: str,
        target_error: str,
        source_tag: str,
        priority: int,
        explicit_bucket: str | None = None,
    ) -> None:
        if qid not in eligible_set:
            return
        qa_row = corpus.qa[qid]
        ctx = _doc_text(corpus, qid)
        cleaned = clean_teacher_answer(raw_ans, company=qa_row["company"], context=ctx)
        if (
            not cleaned
            or len(cleaned) > max_answer_chars
            or _THINK_TAG_RE.search(cleaned)
        ):
            return
        bucket = explicit_bucket or _length_bucket(ctx)
        entry = {
            "question_id": qid,
            "group_id": corpus.group(qid),
            "document_id": qa_row["expected_document_ids"][0],
            "company": qa_row["company"],
            "doc_type": qa_row["doc_type"],
            "target_error": target_error,
            "pool_source": source_tag,
            "priority": priority,
            "length_bucket": bucket,
            "has_table": _has_table(ctx),
            "context_chars": len(ctx),
            "raw_answer": str(raw_ans).strip(),
            "clean_answer": cleaned,
            "ungrounded_company": has_ungrounded_company_prefix(
                cleaned, company=qa_row["company"], context=ctx
            ),
        }
        if target_error == "정상 대조":
            if qid not in err_pool and qid not in norm_pool:
                norm_pool[qid] = entry
        else:
            if qid not in err_pool:
                err_pool[qid] = entry
                norm_pool.pop(qid, None)

    # 1순위: v12 wide420 (최신 큐레이션 + 실측 버킷 보유)
    v12_path = exp_root / "u_10o0o_sft_v12_p0_final/datasets/wide420/train.jsonl"
    if v12_path.is_file():
        for rec in rows(v12_path):
            _register(
                int(rec["question_id"]),
                rec["teacher_answer"],
                str(rec.get("target_error") or "기타"),
                f"v12:{rec.get('pool_source', 'wide420')}",
                priority=1,
                explicit_bucket=rec.get("length_bucket"),
            )

    # 2~4순위: v6_targeted -> v5_clean -> v4_scaled
    source_specs = [
        ("v6_err", exp_root / "u_10o0o_sft_v6_targeted/error_teachers.jsonl", False, 2),
        (
            "v6_norm",
            exp_root / "u_10o0o_sft_v6_targeted/normal_teachers.jsonl",
            True,
            2,
        ),
        ("v5_err", exp_root / "u_10o0o_sft_v5_clean/error_teachers.jsonl", False, 3),
        ("v5_norm", exp_root / "u_10o0o_sft_v5_clean/normal_teachers.jsonl", True, 3),
        ("v4_err", exp_root / "u_10o0o_sft_v4_scaled/error_teachers.jsonl", False, 4),
        ("v4_norm", exp_root / "u_10o0o_sft_v4_scaled/normal_teachers.jsonl", True, 4),
    ]
    for tag, path, is_norm, prio in source_specs:
        if not path.is_file():
            continue
        for rec in rows(path):
            err_lbl = "정상 대조" if is_norm else str(rec.get("target_error") or "기타")
            _register(
                int(rec["question_id"]),
                rec.get("answer") or rec.get("teacher_answer") or "",
                err_lbl,
                tag,
                priority=prio,
            )

    return err_pool, norm_pool


def _score_candidate_for_selection(entry: dict[str, Any], *, is_normal: bool) -> tuple:
    """선별 우선순위 키를 계산한다(낮을수록 우선 선택: 무환각·표 포함·고신뢰·간결성)."""
    ans_len = len(entry["clean_answer"])
    if is_normal:
        # 정상 대조군은 간결한 온폴리시 답변(<=300자)과 표 포함을 최우선으로 삼는다.
        len_penalty = 0 if ans_len <= 280 else (1 if ans_len <= 380 else 2)
        return (
            int(entry["ungrounded_company"]),
            len_penalty,
            entry["priority"],
            0 if entry["has_table"] else 1,
            ans_len,
            entry["question_id"],
        )
    # 오류 교정군은 표 포함·고신뢰 소스·지문 무환각·적정 길이를 우선한다.
    len_penalty = 0 if 70 <= ans_len <= 420 else 1
    return (
        int(entry["ungrounded_company"]),
        0 if entry["has_table"] else 1,
        entry["priority"],
        len_penalty,
        abs(ans_len - 240),
        entry["question_id"],
    )


def select_stratified_pool(
    err_pool: dict[int, dict[str, Any]],
    norm_pool: dict[int, dict[str, Any]],
    spec: dict[str, Any],
    *,
    max_per_group: int = 2,
) -> list[dict[str, Any]]:
    """길이 버킷(2k-4k 40%)·오류 유형 쿼터·그룹 상한을 만족하도록 균형 선별한다."""
    bucket_err_targets = dict(spec["bucket_error_targets"])
    bucket_totals = dict(spec["bucket_targets"])
    bucket_norm_targets = {
        b: int(bucket_totals[b]) - int(bucket_err_targets[b]) for b in bucket_totals
    }
    error_quotas = dict(spec["error_quotas"])

    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    group_counts: Counter[int] = Counter()
    err_type_counts: Counter[str] = Counter()
    bucket_err_counts: Counter[str] = Counter()
    bucket_norm_counts: Counter[str] = Counter()

    def _can_pick(entry: dict[str, Any], cap: int) -> bool:
        return (
            entry["question_id"] not in selected_ids
            and group_counts[entry["group_id"]] < cap
        )

    def _pick(entry: dict[str, Any], *, is_normal: bool) -> None:
        selected.append(entry)
        selected_ids.add(entry["question_id"])
        group_counts[entry["group_id"]] += 1
        if is_normal:
            bucket_norm_counts[entry["length_bucket"]] += 1
        else:
            bucket_err_counts[entry["length_bucket"]] += 1
            err_type_counts[entry["target_error"]] += 1

    # 1단계: 오류 문항을 버킷별·오류유형 쿼터에 맞춰 1차 선발(2k-4k 우선)
    err_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in err_pool.values():
        err_by_bucket[entry["length_bucket"]].append(entry)
    for b in err_by_bucket:
        err_by_bucket[b].sort(
            key=lambda e: _score_candidate_for_selection(e, is_normal=False)
        )

    bucket_order = ["2k-4k", "<=2k", ">4k"]
    # 쿼터 미충족 오류 유형부터 우선 채운다.
    for cap in (max_per_group, max_per_group + 1):
        progressed = True
        while progressed:
            progressed = False
            for b in bucket_order:
                if bucket_err_counts[b] >= bucket_err_targets[b]:
                    continue
                for entry in err_by_bucket[b]:
                    if not _can_pick(entry, cap):
                        continue
                    etype = entry["target_error"]
                    if err_type_counts[etype] < error_quotas.get(etype, 0):
                        _pick(entry, is_normal=False)
                        progressed = True
                        break

    # 남은 버킷별 오류 슬롯은 우선순위 순으로 채운다.
    for cap in (max_per_group, max_per_group + 1, max_per_group + 2):
        for b in bucket_order:
            for entry in err_by_bucket[b]:
                if bucket_err_counts[b] >= bucket_err_targets[b]:
                    break
                if _can_pick(entry, cap):
                    _pick(entry, is_normal=False)

    # 2단계: 정상 대조군을 버킷 목표에 맞춰 선발한다.
    norm_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in norm_pool.values():
        norm_by_bucket[entry["length_bucket"]].append(entry)
    for b in norm_by_bucket:
        norm_by_bucket[b].sort(
            key=lambda e: _score_candidate_for_selection(e, is_normal=True)
        )

    for cap in (max_per_group, max_per_group + 1, max_per_group + 2):
        for b in bucket_order:
            for entry in norm_by_bucket[b]:
                if bucket_norm_counts[b] >= bucket_norm_targets[b]:
                    break
                if _can_pick(entry, cap):
                    _pick(entry, is_normal=True)

    require(
        len(selected) == int(spec["total"]),
        f"선발 건수 불일치: 기대 {spec['total']} vs 실제 {len(selected)} "
        f"(err={dict(bucket_err_counts)}, norm={dict(bucket_norm_counts)})",
    )
    return selected


def _load_refined_map(refined_dir: Path | None) -> dict[int, str]:
    """AI Minimal-Edit 압축 출력(refine_out_*.json)을 question_id -> 답변 맵으로 읽는다."""
    if refined_dir is None or not refined_dir.is_dir():
        return {}
    out: dict[int, str] = {}
    for fp in sorted(refined_dir.glob("refine_out_*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        for row in payload:
            qid = int(row["question_id"])
            ans = str(row.get("refined_answer") or "").strip()
            if ans:
                out[qid] = ans
    return out


def _to_train_record(
    entry: dict[str, Any],
    *,
    corpus: Any,
    baseline: dict[str, Any],
    final_answer: str,
    refined: bool,
) -> dict[str, Any]:
    """최종 SFT 학습 JSONL 1행 레코드를 표준 P0 채팅 메시지 형식으로 구성한다."""
    qid = entry["question_id"]
    qa_row = corpus.qa[qid]
    ctx = _doc_text(corpus, qid)
    return {
        "question_id": qid,
        "group_id": entry["group_id"],
        "document_id": entry["document_id"],
        "company": entry["company"],
        "doc_type": entry["doc_type"],
        "pool_source": entry["pool_source"],
        "target_error": entry["target_error"],
        "length_bucket": entry["length_bucket"],
        "has_table": entry["has_table"],
        "refined": refined,
        "context_chars": len(ctx),
        "context_sha256": text_hash(ctx),
        "messages": build_oracle_messages(qa_row, corpus.docs, baseline=baseline),
        "teacher_answer": final_answer,
    }


def _summarize_dataset(records: list[dict[str, Any]], corpus: Any) -> dict[str, Any]:
    """빌드된 학습 데이터셋의 길이·버킷·오류·회사명 서두 통계를 요약한다."""
    n = len(records)
    err_recs = [r for r in records if r["target_error"] != "정상 대조"]
    norm_recs = [r for r in records if r["target_error"] == "정상 대조"]
    ans_lens = [len(r["teacher_answer"]) for r in records]
    err_lens = [len(r["teacher_answer"]) for r in err_recs]
    norm_lens = [len(r["teacher_answer"]) for r in norm_recs]
    ungrounded_comp = sum(
        has_ungrounded_company_prefix(
            r["teacher_answer"],
            company=r["company"],
            context=_doc_text(corpus, r["question_id"]),
        )
        for r in records
    )
    return {
        "count": n,
        "error_count": len(err_recs),
        "normal_count": len(norm_recs),
        "error_ratio": round(len(err_recs) / max(1, n), 4),
        "table_count": sum(1 for r in records if r["has_table"]),
        "table_ratio": round(sum(1 for r in records if r["has_table"]) / max(1, n), 4),
        "refined_count": sum(1 for r in records if r["refined"]),
        "ungrounded_company_prefix_count": ungrounded_comp,
        "mean_answer_chars": round(sum(ans_lens) / max(1, n), 1),
        "mean_error_chars": round(sum(err_lens) / max(1, len(err_lens)), 1),
        "mean_normal_chars": round(sum(norm_lens) / max(1, len(norm_lens)), 1),
        "max_answer_chars": max(ans_lens) if ans_lens else 0,
        "buckets": dict(Counter(r["length_bucket"] for r in records)),
        "target_errors": dict(Counter(r["target_error"] for r in records)),
        "companies": dict(sorted(Counter(r["company"] for r in records).items())),
    }


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    """딕셔너리 목록을 UTF-8 JSONL 파일로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def _build_eval_split_files(
    *,
    qids: list[int],
    qa_map: dict[int, dict[str, Any]],
    docs: dict[str, Any],
    baseline: dict[str, Any],
    answer_key_map: dict[int, dict[str, Any]] | None,
    out_dir: Path,
    filename: str,
) -> dict[str, Any]:
    """Dev-1/Dev-2/Test-200 추론 입력 JSONL과 프록시 키 파일을 저장한다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_rows: list[dict[str, Any]] = []
    key_facts: dict[str, Any] = {}
    for qid in sorted(qids):
        qa_row = qa_map[qid]
        doc_id = qa_row["expected_document_ids"][0]
        raw_doc = docs[doc_id]
        ctx = raw_doc["text"] if isinstance(raw_doc, dict) else str(raw_doc)
        eval_rows.append(
            {
                "question_id": qid,
                "document_id": doc_id,
                "company": qa_row["company"],
                "doc_type": qa_row["doc_type"],
                "context_chars": len(ctx),
                "context_sha256": text_hash(ctx),
                "company_in_context": any(
                    v in ctx for v in _company_variants(qa_row["company"])
                ),
                "messages": build_oracle_messages(qa_row, docs, baseline=baseline),
            }
        )
        if answer_key_map is not None and qid in answer_key_map:
            key_facts[str(qid)] = answer_key_map[qid]

    _write_jsonl(out_dir / filename, eval_rows)
    if key_facts:
        (out_dir / "dev_key_facts.json").write_text(
            json.dumps(key_facts, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return {
        "count": len(eval_rows),
        "sha256": digest(eval_rows),
    }


def _pack_v13_bundle(out_dir: Path, suite_config_path: Path) -> Path:
    """RunPod에서 단일 ZIP 해제만으로 v13 전체를 무인 실행할 수 있는 번들을 생성한다."""
    bundle_path = out_dir / "runpod_v13_final_bundle.zip"
    include_paths: list[Path] = [
        ROOT / "pyproject.toml",
        ROOT / "configs/sft-baseline/v1.json",
        ROOT / "configs/evaluation/v1/policy.json",
        ROOT / "configs/evaluation/v1/pure_judge.md",
        ROOT / "configs/evaluation/v1/calibration-anchors.json",
        ROOT / "configs/evaluation/v1/calibration-policy.json",
        ROOT / "configs/evaluation/v1/sets/sft-test-200.json",
        ROOT / "scripts/evaluate.py",
        suite_config_path,
        DEV1_IDS_PATH,
        DEV2_IDS_PATH,
        PIPELINE_DIR / "build_v13_final.py",
        PIPELINE_DIR / "run_v13_runpod.py",
        PIPELINE_DIR / "runpod_v13_launcher.sh",
        PIPELINE_DIR / "train_eval.py",
        PIPELINE_DIR / "tests/test_v13_final.py",
    ]
    for folder in (ROOT / "src",):
        for fp in sorted(folder.rglob("*")):
            if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
                include_paths.append(fp)

    ds_root = out_dir / "datasets"
    for fp in sorted(ds_root.rglob("*")):
        if fp.is_file():
            include_paths.append(fp)

    seen: set[str] = set()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in include_paths:
            if not fp.is_file():
                continue
            rel = fp.relative_to(ROOT).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            zf.write(fp, rel)
    return bundle_path


def build_v13_datasets(
    *,
    suite_config_path: Path = V13_DEFAULT_SUITE,
    out_dir: Path = V13_DEFAULT_OUT_DIR,
    export_refine_dir: Path | None = None,
    refined_dir: Path | None = None,
    pack_bundle: bool = False,
    batch_size: int = 32,
) -> dict[str, Any]:
    """v13 compact360/compact280 데이터셋과 Dev/Test 입력, 선택적 RunPod 번들을 생성한다."""
    suite = load(suite_config_path)
    baseline = load_baseline()
    corpus = load_train_dev_corpus()
    dev1_ids = [int(x) for x in load(DEV1_IDS_PATH)]
    dev2_ids = [int(x) for x in load(DEV2_IDS_PATH)]
    test200_ids = [int(x) for x in load(SFT_TEST200_IDS_PATH)]

    all_dev_ids = sorted(set(dev1_ids) | set(dev2_ids))
    dev_groups = {corpus.group(qid) for qid in all_dev_ids}

    ds_spec = suite["dataset_spec"]
    err_pool, norm_pool = _load_candidate_pools(
        corpus,
        excluded_ids=set(all_dev_ids),
        excluded_groups=dev_groups,
        max_answer_chars=int(ds_spec["max_answer_chars"]),
    )

    # compact360을 먼저 선발하고, compact280을 compact360의 핵심 부분집합으로 추출한다.
    selected_360 = select_stratified_pool(
        err_pool, norm_pool, ds_spec["compact360"], max_per_group=2
    )
    err_360 = {
        e["question_id"]: e for e in selected_360 if e["target_error"] != "정상 대조"
    }
    norm_360 = {
        e["question_id"]: e for e in selected_360 if e["target_error"] == "정상 대조"
    }
    selected_280 = select_stratified_pool(
        err_360, norm_360, ds_spec["compact280"], max_per_group=2
    )

    # 누수 검증(Test·Calibration·Dev-1·Dev-2 공시 그룹 중복 0건)
    corpus.assert_no_leakage([e["question_id"] for e in selected_360], all_dev_ids)
    corpus.assert_no_leakage([e["question_id"] for e in selected_280], all_dev_ids)
    require(
        {e["question_id"] for e in selected_280}.issubset(
            {e["question_id"] for e in selected_360}
        ),
        "compact280은 compact360의 부분집합이어야 합니다.",
    )

    # 하이브리드 Minimal-Edit 압축 대상(>refine_threshold_chars 오류 문항) 내보내기
    thresh = int(ds_spec.get("refine_threshold_chars", 300))
    refine_targets = [
        e
        for e in sorted(selected_360, key=lambda x: x["question_id"])
        if e["target_error"] != "정상 대조" and len(e["clean_answer"]) > thresh
    ]
    if export_refine_dir is not None:
        export_refine_dir.mkdir(parents=True, exist_ok=True)
        for old in export_refine_dir.glob("refine_in_*.json"):
            old.unlink()
        for b_idx in range(0, len(refine_targets), batch_size):
            chunk = refine_targets[b_idx : b_idx + batch_size]
            payload = []
            for e in chunk:
                qid = e["question_id"]
                qa_row = corpus.qa[qid]
                ctx = _doc_text(corpus, qid)
                payload.append(
                    {
                        "question_id": qid,
                        "company": e["company"],
                        "company_in_context": any(
                            v in ctx for v in _company_variants(e["company"])
                        ),
                        "target_error": e["target_error"],
                        "question": qa_row["question"],
                        "clean_answer": e["clean_answer"],
                        "clean_chars": len(e["clean_answer"]),
                    }
                )
            out_fp = export_refine_dir / f"refine_in_{b_idx // batch_size:02d}.json"
            out_fp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    # 하이브리드 AI Minimal-Edit 결과 로드 및 엄격 검증 게이트 적용
    refined_map = _load_refined_map(refined_dir)
    accepted_refined: dict[int, str] = {}
    rejected_refined: list[dict[str, Any]] = []
    for e in selected_360:
        qid = e["question_id"]
        if qid not in refined_map:
            continue
        ctx = _doc_text(corpus, qid)
        cand = clean_teacher_answer(refined_map[qid], company=e["company"], context=ctx)
        ok, reason = verify_refined_answer(
            original_answer=e["clean_answer"],
            refined_answer=cand,
            context=ctx,
            company=e["company"],
            max_chars=int(ds_spec["max_answer_chars"]),
        )
        if ok:
            accepted_refined[qid] = cand
        else:
            rejected_refined.append({"question_id": qid, "reason": reason})

    seed = int(suite.get("seed", 42))

    def _materialize(
        entries: list[dict[str, Any]], shuffle_seed: int
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for e in entries:
            qid = e["question_id"]
            if qid in accepted_refined:
                ans = accepted_refined[qid]
                is_ref = True
            else:
                ans = e["clean_answer"]
                is_ref = False
            recs.append(
                _to_train_record(
                    e,
                    corpus=corpus,
                    baseline=baseline,
                    final_answer=ans,
                    refined=is_ref,
                )
            )
        random.Random(shuffle_seed).shuffle(recs)
        return recs

    recs_360 = _materialize(selected_360, seed)
    recs_280 = _materialize(selected_280, seed + 1)

    ds_root = out_dir / "datasets"
    _write_jsonl(ds_root / "compact360/train.jsonl", recs_360)
    _write_jsonl(ds_root / "compact280/train.jsonl", recs_280)

    # Dev-1(120), Dev-2(60), Test-200 추론 입력 및 Dev 프록시 키 구성
    raw_ak = load(ANSWER_KEY_PATH)
    ak_items = (
        raw_ak.get("items") or raw_ak.get("questions") or raw_ak
        if isinstance(raw_ak, dict)
        else raw_ak
    )
    ak_map: dict[int, dict[str, Any]] = {}
    if isinstance(ak_items, dict):
        for k, v in ak_items.items():
            if str(k).isdigit():
                ak_map[int(k)] = v
    elif isinstance(ak_items, list):
        for v in ak_items:
            if isinstance(v, dict) and "question_id" in v:
                ak_map[int(v["question_id"])] = v

    dev1_meta = _build_eval_split_files(
        qids=dev1_ids,
        qa_map=corpus.qa,
        docs=corpus.docs,
        baseline=baseline,
        answer_key_map=ak_map,
        out_dir=ds_root / "dev1_eval",
        filename="dev.jsonl",
    )
    dev2_meta = _build_eval_split_files(
        qids=dev2_ids,
        qa_map=corpus.qa,
        docs=corpus.docs,
        baseline=baseline,
        answer_key_map=ak_map,
        out_dir=ds_root / "dev2_eval",
        filename="dev.jsonl",
    )
    test_qa = candidate_questions(ROOT / "data/prepared", "test")
    test200_meta = _build_eval_split_files(
        qids=test200_ids,
        qa_map=test_qa,
        docs=corpus.docs,
        baseline=baseline,
        answer_key_map=None,
        out_dir=ds_root / "test200_eval",
        filename="questions_with_messages.jsonl",
    )

    manifest = {
        "suite_id": suite["suite_id"],
        "leakage_checked": True,
        "compact280_ids": sorted(r["question_id"] for r in recs_280),
        "compact360_ids": sorted(r["question_id"] for r in recs_360),
        "dev1_ids": sorted(dev1_ids),
        "dev2_ids": sorted(dev2_ids),
        "test200_ids": sorted(test200_ids),
        "compact280_sha256": digest(recs_280),
        "compact360_sha256": digest(recs_360),
        "dev1": dev1_meta,
        "dev2": dev2_meta,
        "test200": test200_meta,
    }
    (ds_root / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "suite_id": suite["suite_id"],
        "out_dir": str(out_dir),
        "refine_targets_count": len(refine_targets),
        "refine_stats": {
            "provided": len(refined_map),
            "accepted": len(accepted_refined),
            "rejected": len(rejected_refined),
            "reject_reasons": rejected_refined[:15],
        },
        "compact280": _summarize_dataset(recs_280, corpus),
        "compact360": _summarize_dataset(recs_360, corpus),
    }

    if pack_bundle:
        bundle_path = _pack_v13_bundle(out_dir, suite_config_path)
        summary["bundle_path"] = str(bundle_path)
        summary["bundle_size_kib"] = round(bundle_path.stat().st_size / 1024.0, 1)
        summary["bundle_sha256"] = _file_sha256(bundle_path)

    (out_dir / "v13_prep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """CLI 진입점: v13 정제 배치 내보내기 또는 최종 데이터셋·번들 빌드를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-config", type=Path, default=V13_DEFAULT_SUITE)
    parser.add_argument("--out-dir", type=Path, default=V13_DEFAULT_OUT_DIR)
    parser.add_argument("--export-refine-dir", type=Path, default=None)
    parser.add_argument("--refined-dir", type=Path, default=None)
    parser.add_argument("--pack-bundle", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    summary = build_v13_datasets(
        suite_config_path=args.suite_config,
        out_dir=args.out_dir,
        export_refine_dir=args.export_refine_dir,
        refined_dir=args.refined_dir,
        pack_bundle=args.pack_bundle,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
