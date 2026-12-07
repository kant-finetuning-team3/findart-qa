"""Step 1 & 2: Curate fresh isolated Train 210 / Dev 90 dataset, generate minimal-structured gold, and validate preference pairs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import (  # noqa: E402
    build_oracle_messages,
    load_baseline,
    validate_preference_pair,
)
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import CATALOG, corpus as eval_corpus, load, select_key  # noqa: E402

CONFIG_DEFAULT = Path(__file__).resolve().parent / "configs" / "sft_3way_v1.json"
JUDGE_RUNNER = Path(
    r"C:\Users\chany\.gemini\antigravity\brain\ca11c723-1d63-4a63-ae15-42ca60980648\scratch\run_official_judge_luna.py"
)
JUDGE_CACHE = Path(
    r"C:\Users\chany\.gemini\antigravity\brain\ca11c723-1d63-4a63-ae15-42ca60980648\scratch\judge_cache_luna6"
)

CALC_UNIT_RE = re.compile(
    r"(비중|증감|차이|비율|변동|전년|대비|합계|평균|계산|환산|성장률|감소|증가|%|%p|배|억원|백만원|천원|만원|조원)"
)
EVENT_PERIOD_RE = re.compile(
    r"(기준일|일자|기간|연도|분기|반기|체결|이사회|결의|공시|취득|처분|변동일|언제|시점|예정일)"
)
GROUNDING_RE = re.compile(
    r"(근거|사유|이유|영향|위험|정책|여부|기재|명시|조건|제한|목적|배경|제외|추정)"
)

GRADE_RANK = {"완전 충족": 3, "부분 충족": 2, "미흡": 1, "판정 보류": 0}


def get_judge_token() -> str:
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
    raise RuntimeError("FINDART_JUDGE_TOKEN 환경변수가 설정되어 있지 않습니다.")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_previous_excluded_qids(cfg: dict[str, Any]) -> set[int]:
    excluded: set[int] = set()
    for rel in cfg.get("exclude_previous_dataset_dirs", []):
        folder = (REPO_ROOT / rel).resolve()
        if not folder.exists():
            continue
        for jsonl_file in folder.glob("*.jsonl"):
            for row in read_jsonl(jsonl_file):
                if "question_id" in row:
                    excluded.add(int(row["question_id"]))
    return excluded


def classify_bucket(qa_row: dict[str, Any], key_item: dict[str, Any], ctx_len: int) -> str:
    question = str(qa_row["question"])
    facts = key_item.get("facts") or []
    n_facts = len(facts)
    has_num = any("number" in f for f in facts)
    has_limit = any(f.get("kind") == "limit" for f in facts)

    if n_facts >= 4:
        return "weak_omission"
    if has_num and CALC_UNIT_RE.search(question):
        return "weak_calc_unit"
    if has_limit or GROUNDING_RE.search(question) or (ctx_len >= 6000 and n_facts >= 2):
        return "weak_grounding"
    if EVENT_PERIOD_RE.search(question):
        return "weak_event_period"
    if 1 <= n_facts <= 2:
        return "normal"
    if has_num:
        return "weak_calc_unit"
    return "weak_grounding"


def audit_dev_keys(dev_rows: list[dict[str, Any]], dev_key: dict[str, Any], docs: dict[str, Any]) -> dict[str, Any]:
    key_map = {int(it["question_id"]): it for it in dev_key["items"]}
    issues: list[dict[str, Any]] = []
    numeric_checked = 0
    numeric_found_in_ctx = 0
    samples: list[dict[str, Any]] = []

    for row in dev_rows:
        qid = int(row["question_id"])
        item = key_map.get(qid)
        if not item:
            issues.append({"question_id": qid, "issue": "missing_key_item"})
            continue
        doc_id = item["document_id"]
        ctx = docs[doc_id]["text"]
        lines = ctx.splitlines()
        facts = item.get("facts") or []
        ev_lines = item.get("evidence_lines") or []
        if not facts:
            issues.append({"question_id": qid, "issue": "empty_facts"})
        if not ev_lines or any(n < 1 or n > len(lines) for n in ev_lines):
            issues.append({"question_id": qid, "issue": "invalid_evidence_lines"})

        ctx_norm = re.sub(r"[,\s]", "", ctx)
        for f in facts:
            if "number" in f:
                numeric_checked += 1
                val = str(f["number"]["value"])
                val_norm = val.replace(",", "")
                val_no_neg = val_norm.lstrip("-+")
                if val_no_neg in ctx_norm or val_norm.rstrip("0").rstrip(".") in ctx_norm:
                    numeric_found_in_ctx += 1

        if len(samples) < 5:
            samples.append(
                {
                    "question_id": qid,
                    "bucket": row["bucket"],
                    "question": row["question"],
                    "facts_count": len(facts),
                    "first_fact": facts[0]["expect"] if facts else "",
                    "evidence_preview": lines[ev_lines[0] - 1][:120] if ev_lines else "",
                }
            )

    return {
        "total_dev": len(dev_rows),
        "issues_count": len(issues),
        "issues": issues,
        "numeric_facts_checked": numeric_checked,
        "numeric_found_verbatim_in_ctx": numeric_found_in_ctx,
        "samples": samples,
    }


def stage_curate(cfg: dict[str, Any]) -> None:
    print("[Step 1] 최신 src.corpus 기반 Train/Dev 격리 풀 로딩 중...", flush=True)
    iso = load_train_dev_corpus(include_calibration=True)
    prev_qids = collect_previous_excluded_qids(cfg)
    prev_groups = {iso.group(qid) for qid in prev_qids if qid in iso.qa}
    print(
        f"  protected_groups(Test+Cal)={len(iso.protected_groups)} | prev_06_qids={len(prev_qids)} | prev_06_groups={len(prev_groups)}",
        flush=True,
    )

    eligible_qids = iso.eligible_ids(excluded_groups=prev_groups)
    catalog = load(CATALOG)
    key_by_qid = {int(it["question_id"]): it for it in catalog["items"]}
    max_ctx_chars = int(cfg.get("max_context_chars", 20000))

    bucket_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped = Counter()

    for qid in eligible_qids:
        qa_row = iso.qa[qid]
        doc_ids = qa_row.get("expected_document_ids") or []
        if len(doc_ids) != 1 or doc_ids[0] not in iso.docs:
            skipped["bad_doc_ids"] += 1
            continue
        ctx_text = iso.docs[doc_ids[0]]["text"]
        if len(ctx_text) > max_ctx_chars:
            skipped["ctx_too_long"] += 1
            continue
        key_item = key_by_qid.get(qid)
        if not key_item or not key_item.get("facts"):
            skipped["missing_facts"] += 1
            continue
        refs = [r for r in (qa_row.get("reference_answers") or []) if str(r.get("answer", "")).strip()]
        if not refs:
            skipped["missing_refs"] += 1
            continue

        bucket = classify_bucket(qa_row, key_item, len(ctx_text))
        bucket_pools[bucket].append(
            {
                "question_id": qid,
                "group_id": iso.group(qid),
                "document_id": doc_ids[0],
                "company": qa_row["company"],
                "doc_type": qa_row["doc_type"],
                "question": qa_row["question"],
                "bucket": bucket,
                "context_chars": len(ctx_text),
                "facts_count": len(key_item["facts"]),
                "facts": key_item["facts"],
                "key_notes": key_item.get("notes", ""),
                "evidence_lines": key_item.get("evidence_lines", []),
                "reference_answers": refs,
                "source_doc_id": qa_row["source_doc_id"],
            }
        )

    print("  버킷별 가용 풀 크기:", {b: len(rows) for b, rows in sorted(bucket_pools.items())}, "| skipped:", dict(skipped), flush=True)

    rng = random.Random(int(cfg["seed"]))
    train_groups: set[int] = set()
    dev_groups: set[int] = set()
    group_counts_train: Counter[int] = Counter()
    group_counts_dev: Counter[int] = Counter()
    used_qids: set[int] = set()
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    max_per_group = int(cfg.get("max_per_group_per_split", 1))

    # Allocate rarest buckets first across splits while guaranteeing 0 group overlap between Train and Dev.
    tasks: list[tuple[int, str, str, int]] = []
    for bucket, q_dev in cfg["quotas"]["dev"].items():
        tasks.append((len(bucket_pools[bucket]), "dev", bucket, int(q_dev)))
    for bucket, q_train in cfg["quotas"]["train"].items():
        tasks.append((len(bucket_pools[bucket]), "train", bucket, int(q_train)))
    tasks.sort(key=lambda t: (t[0], t[1]))

    for _, split_name, bucket, target_n in tasks:
        candidates = list(bucket_pools[bucket])
        rng.shuffle(candidates)
        own_counts = train_groups if split_name == "train" else dev_groups
        other_groups = dev_groups if split_name == "train" else train_groups
        counts_map = group_counts_train if split_name == "train" else group_counts_dev
        target_list = train_rows if split_name == "train" else dev_rows

        taken = 0
        # First pass: strictly 1 question per group; fallback pass: up to max_per_group within same split only.
        for cap in (1, max(1, max_per_group)):
            if taken >= target_n:
                break
            for item in candidates:
                qid = int(item["question_id"])
                gid = int(item["group_id"])
                if qid in used_qids or gid in other_groups or counts_map[gid] >= cap:
                    continue
                used_qids.add(qid)
                own_counts.add(gid)
                counts_map[gid] += 1
                item_copy = dict(item)
                item_copy["split"] = split_name
                target_list.append(item_copy)
                taken += 1
                if taken == target_n:
                    break

        if taken < target_n:
            raise RuntimeError(f"[{split_name}] 버킷 '{bucket}' 가용 그룹 부족: {taken} < {target_n}")

    used_groups = train_groups | dev_groups

    train_ids = [int(r["question_id"]) for r in train_rows]
    dev_ids = [int(r["question_id"]) for r in dev_rows]
    iso.assert_no_leakage(train_ids, dev_ids)
    assert set(train_ids).isdisjoint(prev_qids) and set(dev_ids).isdisjoint(prev_qids), "어제 06 데이터와 중복 발생!"

    sft_test_200 = set(load(REPO_ROOT / "configs/evaluation/v1/sets/sft-test-200.json"))
    test_200 = set(load(REPO_ROOT / "configs/evaluation/v1/sets/test-200.json"))
    assert set(train_ids).isdisjoint(sft_test_200) and set(dev_ids).isdisjoint(sft_test_200)
    assert set(train_ids).isdisjoint(test_200) and set(dev_ids).isdisjoint(test_200)
    print(f"  [누수 검증 PASS] Train={len(train_ids)}, Dev={len(dev_ids)}, 공시그룹={len(used_groups)}개 (100% 겹침 없음)", flush=True)

    data_root = REPO_ROOT / cfg["local_data_dir"]
    ds_dir = data_root / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    write_json(ds_dir / "train_ids.json", train_ids)
    write_json(ds_dir / "dev_ids.json", dev_ids)
    write_jsonl(ds_dir / "train_210_raw.jsonl", train_rows)

    # Save dev_90.jsonl matching eval_p0.py expected schema
    dev_eval_rows = [
        {
            "question_id": r["question_id"],
            "question": r["question"],
            "expected_document_ids": [r["document_id"]],
            "source_doc_id": r["source_doc_id"],
            "company": r["company"],
            "doc_type": r["doc_type"],
            "bucket": r["bucket"],
            "group_id": r["group_id"],
        }
        for r in dev_rows
    ]
    write_jsonl(ds_dir / "dev_90.jsonl", dev_eval_rows)

    # Sample 10 train weakness probe rows (3 omission, 3 calc_unit, 2 grounding, 2 event_period) for preference pairs
    probe_quotas = {"weak_omission": 3, "weak_calc_unit": 3, "weak_grounding": 2, "weak_event_period": 2}
    probe_rows: list[dict[str, Any]] = []
    for b, cnt in probe_quotas.items():
        b_items = [r for r in train_rows if r["bucket"] == b][:cnt]
        for r in b_items:
            probe_rows.append(
                {
                    "question_id": r["question_id"],
                    "question": r["question"],
                    "expected_document_ids": [r["document_id"]],
                    "source_doc_id": r["source_doc_id"],
                    "company": r["company"],
                    "doc_type": r["doc_type"],
                    "bucket": r["bucket"],
                    "group_id": r["group_id"],
                }
            )
    write_jsonl(ds_dir / "train_10_pref_probe.jsonl", probe_rows)

    # Freeze official keys via src.evaluation.select_key
    dev_key = select_key(catalog, REPO_ROOT / "data/prepared", "dev", dev_ids)
    train_key = select_key(catalog, REPO_ROOT / "data/prepared", "dev", train_ids)
    write_json(ds_dir / "dev_90_key.json", dev_key)
    write_json(ds_dir / "train_210_key.json", train_key)

    audit = audit_dev_keys(dev_rows, dev_key, iso.docs)
    write_json(ds_dir / "dev_90_key_audit.json", audit)
    print(f"  [Dev 90 Key 검수] issues={audit['issues_count']}, numeric_checked={audit['numeric_facts_checked']}, verbatim_in_ctx={audit['numeric_found_verbatim_in_ctx']}", flush=True)
    for smp in audit["samples"]:
        print(f"    sample qid={smp['question_id']} [{smp['bucket']}]: {smp['first_fact'][:60]}", flush=True)


GOLD_BASE_SYSTEM = """당신은 기업 공시 QA SFT 학습용 모범 정답을 작성하는 한국 금융공시 데이터 큐레이터입니다.
주어진 [공시 원문], [질문], [필수 사실(facts)], [참고 답변]만을 근거로 모범 정답 1개를 작성하세요.

[공통 절대 원칙]
1. 공시 원문에 없는 사실, 숫자, 배경 설명을 절대 추가하지 마세요.
2. [필수 사실(facts)]에 있는 모든 항목, 숫자, 단위(원/천원/백만원/억원/조원/%/%p/주/명 등), 비교 대상(연결/별도, 기간, 계정)을 누락 없이 정확히 포함하세요.
3. 표기·서문("문서에 따르면~", 출처 각주, 마크다운 표 중복 등)을 빼고 바로 답만 간결하게 출력하세요."""

BUCKET_INSTRUCTIONS = {
    "normal": "[형식 규칙 - 단순 사실] 불릿이나 불필요한 구조를 강제하지 말고, 본문 표현을 유지하여 1~2문장으로 간결하게 답하세요.",
    "weak_omission": "[형식 규칙 - 복합 항목] 요구 항목이 빠지지 않도록 `- 항목명: 값(단위)` 형태의 불릿 목록으로 빠짐없이 구조화해 답하세요.",
    "weak_calc_unit": "[형식 규칙 - 계산·단위] 원문 수치를 인용한 1줄 산식(예: `(A - B) / B × 100 = C%`)과 최종 수치+정확한 단위를 명확히 제시하세요.",
    "weak_grounding": "[형식 규칙 - 근거 엄격/한계] 원문에 명시된 사실·조건·사유만 정확히 적고, 원문에 기재되지 않아 확인할 수 없는 항목은 추측 없이 1문장으로 '제시된 문서에 기재되어 있지 않아 확인할 수 없습니다'라고 밝히세요.",
    "weak_event_period": "[형식 규칙 - 사건·시점] 기준일·결의일·기간·회계기준(연결/별도)을 맨 앞에 분명히 적고 해당 사건의 수치를 정확히 연결해 답하세요.",
}


def call_luna(token: str, model: str, messages: list[dict[str, str]], retries: int = 4) -> str:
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
    raise RuntimeError(f"Luna failed: {last_err}")


def run_judge_gate(
    ds_dir: Path,
    judged_dir: Path,
    rows: list[dict[str, Any]],
    answers_by_qid: dict[int, str],
    tag: str,
    model: str,
    workers: int,
) -> dict[int, dict[str, Any]]:
    pred_path = judged_dir / f"{tag}_preds.jsonl"
    out_dir = judged_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_rows = []
    for r in rows:
        qid = int(r["question_id"])
        pred_rows.append(
            {
                "run": tag,
                "question_id": qid,
                "status": "ok",
                "answer": answers_by_qid[qid],
                "document_ids": [r["document_id"]],
            }
        )
    write_jsonl(pred_path, pred_rows)

    cmd = [
        sys.executable,
        str(JUDGE_RUNNER),
        "--repo-root",
        str(REPO_ROOT),
        "--key",
        str(ds_dir / "train_210_key.json"),
        "--predictions",
        str(pred_path),
        "--out-dir",
        str(out_dir),
        "--cache-dir",
        str(JUDGE_CACHE),
        "--model",
        model,
        "--workers",
        str(max(12, workers)),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Judge 실행 실패 ({tag}): returncode={res.returncode}")
    scores = read_jsonl(out_dir / "scores.jsonl")
    return {int(s["question_id"]): s for s in scores}


def stage_refine(cfg: dict[str, Any]) -> None:
    token = get_judge_token()
    data_root = REPO_ROOT / cfg["local_data_dir"]
    ds_dir = data_root / "dataset"
    judged_dir = data_root / "judged"
    raw_rows = read_jsonl(ds_dir / "train_210_raw.jsonl")
    _, docs = eval_corpus(REPO_ROOT / "data/prepared", "dev")
    baseline = load_baseline(REPO_ROOT / cfg["baseline_config"])
    qa_map, _ = eval_corpus(REPO_ROOT / "data/prepared", "dev")

    judge_model = cfg["judge"]["model"]
    workers = int(cfg["judge"].get("workers", 12))

    refine_cache_path = ds_dir / "refine_cache.jsonl"
    cached_drafts: dict[int, str] = {}
    if refine_cache_path.is_file():
        for c in read_jsonl(refine_cache_path):
            cached_drafts[int(c["question_id"])] = str(c["answer"])

    def draft_one(row: dict[str, Any]) -> tuple[int, str]:
        qid = int(row["question_id"])
        if qid in cached_drafts and cached_drafts[qid].strip():
            return qid, cached_drafts[qid]
        doc_text = docs[row["document_id"]]["text"]
        facts_txt = "\n".join(
            f"- {f['id']} ({f.get('kind','fact')}): {f['expect']}"
            + (f" [수치={f['number']['value']} {f['number']['unit']}]" if "number" in f else "")
            for f in row["facts"]
        )
        refs_txt = "\n\n".join(
            f"[참고({ra.get('model','?')})]\n{str(ra.get('answer',''))[:900]}"
            for ra in row["reference_answers"][:2]
        )
        user_msg = (
            f"{BUCKET_INSTRUCTIONS[row['bucket']]}\n\n"
            f"[회사/문서유형] {row['company']} {row['doc_type']}\n"
            f"[질문] {row['question']}\n\n"
            f"[필수 사실(facts)]\n{facts_txt}\n\n"
            f"[추가 노트] {row.get('key_notes') or '없음'}\n\n"
            f"[공시 원문]\n{doc_text}\n\n"
            f"[참고 답변]\n{refs_txt}\n\n"
            "위 규칙을 지켜 최종 SFT 정답 1개만 출력하세요."
        )
        ans = call_luna(
            token,
            judge_model,
            [{"role": "system", "content": GOLD_BASE_SYSTEM}, {"role": "user", "content": user_msg}],
        )
        return qid, ans

    print(f"[Step 2-1] {judge_model}로 Train {len(raw_rows)}건 최소 구조화 정답 생성 중 (cached={len(cached_drafts)})...", flush=True)
    drafts: dict[int, str] = dict(cached_drafts)
    pending = [r for r in raw_rows if int(r["question_id"]) not in drafts]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(draft_one, r): r for r in pending}
        for i, fut in enumerate(as_completed(futs), 1):
            qid, ans = fut.result()
            drafts[qid] = ans
            if i % 30 == 0 or i == len(pending):
                write_jsonl(refine_cache_path, [{"question_id": q, "answer": a} for q, a in sorted(drafts.items())])
                print(f"  초안 생성 {i}/{len(pending)}", flush=True)
    write_jsonl(refine_cache_path, [{"question_id": q, "answer": a} for q, a in sorted(drafts.items())])

    print("[Step 2-2] Train 210 품질 검증 게이트 (Pass 1)...", flush=True)
    scores_p1 = run_judge_gate(ds_dir, judged_dir, raw_rows, drafts, "gold_gate_p1", judge_model, workers)
    bad_rows = [r for r in raw_rows if scores_p1[int(r["question_id"])]["grade"] != "완전 충족"]
    print(f"  Pass 1 완료: 완전 충족 {len(raw_rows) - len(bad_rows)}/{len(raw_rows)} ({100*(len(raw_rows)-len(bad_rows))/len(raw_rows):.1f}%), 보정 대상={len(bad_rows)}건", flush=True)

    final_gold = dict(drafts)
    final_scores = dict(scores_p1)

    if bad_rows:
        print(f"[Step 2-3] 보정 대상 {len(bad_rows)}건 자동 수정 (1회)...", flush=True)
        repaired: dict[int, str] = {}

        def repair_one(row: dict[str, Any]) -> tuple[int, str]:
            qid = int(row["question_id"])
            sc = scores_p1[qid]
            doc_text = docs[row["document_id"]]["text"]
            facts_txt = "\n".join(
                f"- {f['id']}: {f['expect']}" + (f" [수치={f['number']['value']} {f['number']['unit']}]" if "number" in f else "")
                for f in row["facts"]
            )
            user_msg = (
                f"직전 초안이 공식 채점기에서 '{sc['grade']}' 판정을 받았습니다.\n"
                f"오류 태그: {sc.get('errors')}\n채점 사유: {sc.get('reason')}\n\n"
                f"[직전 초안]\n{drafts[qid]}\n\n"
                f"{BUCKET_INSTRUCTIONS[row['bucket']]}\n"
                f"[질문] {row['question']}\n[필수 사실]\n{facts_txt}\n[추가 노트] {row.get('key_notes')}\n\n"
                f"[공시 원문]\n{doc_text}\n\n"
                "지적된 누락/단위/근거 문제를 모두 해결하고 원문 수치와 단위를 정확히 보존해 수정된 정답 1개만 출력하세요."
            )
            ans = call_luna(
                token,
                judge_model,
                [{"role": "system", "content": GOLD_BASE_SYSTEM}, {"role": "user", "content": user_msg}],
            )
            return qid, ans

        with ThreadPoolExecutor(max_workers=min(workers, len(bad_rows))) as pool:
            for qid, ans in pool.map(repair_one, bad_rows):
                repaired[qid] = ans

        scores_p2 = run_judge_gate(ds_dir, judged_dir, bad_rows, repaired, "gold_gate_p2", judge_model, workers)
        still_bad: list[dict[str, Any]] = []
        for r in bad_rows:
            qid = int(r["question_id"])
            s1, s2 = scores_p1[qid], scores_p2[qid]
            if GRADE_RANK.get(s2["grade"], 0) >= GRADE_RANK.get(s1["grade"], 0):
                final_gold[qid] = repaired[qid]
                final_scores[qid] = s2
            if final_scores[qid]["grade"] != "완전 충족":
                still_bad.append(r)

        if still_bad:
            print(f"[Step 2-4] 잔여 {len(still_bad)}건에 대해 원 reference_answer 폴백 점검...", flush=True)
            ref_candidates = {
                int(r["question_id"]): sorted(
                    (str(x["answer"]).strip() for x in r["reference_answers"]),
                    key=len,
                )[0]
                for r in still_bad
            }
            scores_ref = run_judge_gate(ds_dir, judged_dir, still_bad, ref_candidates, "gold_gate_ref", judge_model, workers)
            for r in still_bad:
                qid = int(r["question_id"])
                if GRADE_RANK.get(scores_ref[qid]["grade"], 0) > GRADE_RANK.get(final_scores[qid]["grade"], 0):
                    final_gold[qid] = ref_candidates[qid]
                    final_scores[qid] = scores_ref[qid]

    grade_counts = Counter(final_scores[int(r["question_id"])]["grade"] for r in raw_rows)
    pass_rate = 100.0 * grade_counts.get("완전 충족", 0) / len(raw_rows)
    print(f"  [최종 Gold 품질 게이트] 분포={dict(grade_counts)} | 완전 충족률={pass_rate:.1f}%", flush=True)

    # Export SFT chat datasets
    sft_rows: list[dict[str, Any]] = []
    for r in raw_rows:
        qid = int(r["question_id"])
        qa_row = qa_map[qid]
        msgs = build_oracle_messages(qa_row, docs, baseline)
        msgs.append({"role": "assistant", "content": final_gold[qid]})
        sft_rows.append(
            {
                "question_id": qid,
                "document_id": r["document_id"],
                "group_id": r["group_id"],
                "bucket": r["bucket"],
                "gold_grade": final_scores[qid]["grade"],
                "gold_answer": final_gold[qid],
                "messages": msgs,
            }
        )

    rng = random.Random(int(cfg["seed"]))
    train_210_shuffled = list(sft_rows)
    rng.shuffle(train_210_shuffled)

    stage1_90 = [r for r in sft_rows if r["bucket"] == "normal"]
    weak_120 = [r for r in sft_rows if r["bucket"] != "normal"]
    replay_n = int(cfg["curriculum"]["stage2_normal_replay_count"])
    stage1_copy = list(stage1_90)
    rng.shuffle(stage1_copy)
    replay_30 = stage1_copy[:replay_n]
    stage2_150 = weak_120 + replay_30
    rng.shuffle(stage2_150)

    write_jsonl(ds_dir / "train_210_structured.jsonl", train_210_shuffled)
    write_jsonl(ds_dir / "train_stage1_90.jsonl", stage1_90)
    write_jsonl(ds_dir / "train_stage2_150.jsonl", stage2_150)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_total": len(train_210_shuffled),
        "stage1_total": len(stage1_90),
        "stage2_total": len(stage2_150),
        "stage2_weak": len(weak_120),
        "stage2_replay_normal": len(replay_30),
        "gold_gate_grades": dict(grade_counts),
        "gold_gate_full_rate_pct": round(pass_rate, 2),
        "train_bucket_counts": dict(Counter(r["bucket"] for r in sft_rows)),
        "dev_bucket_counts": dict(Counter(r["bucket"] for r in read_jsonl(ds_dir / "dev_90.jsonl"))),
    }
    write_json(ds_dir / "dataset_summary.json", summary)
    print(f"[DONE Step 2] train_210={len(train_210_shuffled)}, stage1={len(stage1_90)}, stage2={len(stage2_150)}", flush=True)


def stage_pairs(cfg: dict[str, Any]) -> None:
    data_root = REPO_ROOT / cfg["local_data_dir"]
    ds_dir = data_root / "dataset"
    probe_preds_path = data_root / "evals" / "baseline_train10" / "predictions.jsonl"
    if not probe_preds_path.is_file():
        raise FileNotFoundError(f"Base train10 predictions 없음: {probe_preds_path}")

    # Judge baseline_train10 against train_210_key.json
    probe_rows = read_jsonl(ds_dir / "train_10_pref_probe.jsonl")
    train_gold_map = {int(r["question_id"]): r for r in read_jsonl(ds_dir / "train_210_structured.jsonl")}
    probe_preds = {int(r["question_id"]): r for r in read_jsonl(probe_preds_path)}

    answers = {int(r["question_id"]): probe_preds[int(r["question_id"])]["answer"] for r in probe_rows}
    probe_input_rows = [
        {"question_id": int(r["question_id"]), "document_id": r["expected_document_ids"][0]}
        for r in probe_rows
    ]
    scores = run_judge_gate(
        ds_dir,
        data_root / "judged",
        probe_input_rows,
        answers,
        "baseline_train10",
        cfg["judge"]["model"],
        int(cfg["judge"].get("workers", 12)),
    )

    test_qa, _ = eval_corpus(REPO_ROOT / "data/prepared", "test")
    forbidden_doc_ids = {d for row in test_qa.values() for d in row["expected_document_ids"]}

    candidates: list[dict[str, Any]] = []
    for r in probe_rows:
        qid = int(r["question_id"])
        sc = scores[qid]
        if sc["grade"] == "완전 충족":
            continue
        gold = train_gold_map[qid]
        prompt_text = gold["messages"][1]["content"]
        target_err = (sc.get("errors") or [r["bucket"]])[0]
        candidates.append(
            {
                "question_id": qid,
                "document_id": gold["document_id"],
                "split": "train",
                "target_error": target_err,
                "base_grade": sc["grade"],
                "prompt": prompt_text,
                "chosen": gold["gold_answer"],
                "rejected": probe_preds[qid]["answer"],
            }
        )

    # Sort to get up to 5 real Base P0 failures prioritizing 미흡 -> 부분 충족
    candidates.sort(key=lambda x: (GRADE_RANK.get(x["base_grade"], 9), x["question_id"]))
    pairs: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates[:5], 1):
        pair = {
            "pair_id": f"p{idx:02d}",
            "question_id": item["question_id"],
            "document_id": item["document_id"],
            "split": "train",
            "target_error": item["target_error"],
            "base_grade": item["base_grade"],
            "prompt": item["prompt"],
            "chosen": item["chosen"],
            "rejected": item["rejected"],
        }
        validate_preference_pair(pair, forbidden_doc_ids=forbidden_doc_ids)
        pairs.append(pair)

    if len(pairs) < 3:
        raise RuntimeError(f"선호쌍이 3쌍 미만입니다 ({len(pairs)}쌍). probe 문항을 확인하세요.")

    write_jsonl(ds_dir / "preference_pairs.jsonl", pairs)
    print(f"[DONE pairs] {len(pairs)}쌍 저장 및 validate_preference_pair 검증 PASS (errors={[p['target_error'] for p in pairs]})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fresh 3-way SFT dataset curation, gold refinement, and preference pairs.")
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--stage", required=True, choices=["curate", "refine", "pairs"])
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.stage == "curate":
        stage_curate(cfg)
    elif args.stage == "refine":
        stage_refine(cfg)
    elif args.stage == "pairs":
        stage_pairs(cfg)


if __name__ == "__main__":
    main()
