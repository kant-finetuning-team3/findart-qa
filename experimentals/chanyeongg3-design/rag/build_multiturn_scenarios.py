"""Train/Dev 풀에서 동일 공시 기반 2~3턴 대화 시나리오 30세트를 추출하는 스크립트."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import random
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_PARENT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(PACKAGE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.build_rag_dev100 import (  # noqa: E402
    build_company_clue_index,
    classify_question_ambiguity,
    extract_doc_diagnostics,
)
from rag.config import ARTIFACTS_DIR, PREPARED_DIR  # noqa: E402
from rag.corpus_loader import load_isolated_train_dev, load_rag_corpus  # noqa: E402


def build_multiturn_scenarios(
    *,
    num_scenarios: int = 30,
    seed: int = 2026,
    prepared_dir: Path = PREPARED_DIR,
) -> tuple[list[dict[str, Any]], list[int], list[dict[str, Any]]]:
    """보정·테스트·개인Dev100과 격리 또는 문서 단위로 2~3턴 대화 시나리오를 생성한다."""
    isolated, eligible_qids = load_isolated_train_dev(
        prepared_dir=prepared_dir, include_calibration=True
    )
    all_docs = load_rag_corpus(prepared_dir=prepared_dir, verify_hash=True)
    td_doc_ids = {
        did for qid in eligible_qids for did in isolated.qa[qid]["expected_document_ids"]
    }
    td_docs = {did: all_docs[did] for did in td_doc_ids}
    clue_index = build_company_clue_index(td_docs)

    # 문서별로 Turn 1 후보(explicit 또는 missing_generic)와 후속 턴 후보(회사명 누락)를 묶는다.
    by_doc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"explicit": [], "followup": [], "generic": []}
    )
    for qid in eligible_qids:
        row = isolated.qa[qid]
        doc_id = row["expected_document_ids"][0]
        stratum = classify_question_ambiguity(
            row["question"], row["company"], clue_index
        )
        enriched = {**row, "ambiguity_type": stratum}
        if stratum == "explicit":
            by_doc[doc_id]["explicit"].append(enriched)
        elif stratum in ("missing_with_clue", "missing_generic"):
            by_doc[doc_id]["followup"].append(enriched)
            if stratum == "missing_generic":
                by_doc[doc_id]["generic"].append(enriched)

    # 동일 문서에 explicit >= 1 그리고 followup >= 2인 문서 우선 선발 (3턴 구성 가능)
    rng = random.Random(seed)
    eligible_docs = [
        did
        for did, buckets in by_doc.items()
        if len(buckets["explicit"]) >= 1 and len(buckets["followup"]) >= 2
    ]
    rng.shuffle(eligible_docs)

    # 기업 다양성을 위해 기업별 라운드로빈으로 30개 문서 선택
    docs_by_comp: dict[str, list[str]] = defaultdict(list)
    for did in eligible_docs:
        docs_by_comp[all_docs[did].company].append(did)
    comp_keys = sorted(docs_by_comp.keys())
    rng.shuffle(comp_keys)

    picked_docs: list[str] = []
    idx = 0
    while len(picked_docs) < num_scenarios:
        progressed = False
        for c in comp_keys:
            bucket = docs_by_comp[c]
            if idx < len(bucket):
                picked_docs.append(bucket[idx])
                progressed = True
                if len(picked_docs) >= num_scenarios:
                    break
        if not progressed:
            break
        idx += 1

    scenarios: list[dict[str, Any]] = []
    flat_meta: list[dict[str, Any]] = []
    all_qids: list[int] = []

    for s_idx, did in enumerate(picked_docs, start=1):
        buckets = by_doc[did]
        doc = all_docs[did]
        # 80%(24세트)는 1턴에 회사명 명시, 20%(6세트)는 1턴부터 회사명 누락(M1 되묻기 테스트)
        start_ambig = s_idx > int(num_scenarios * 0.8) and len(buckets["generic"]) >= 2
        if start_ambig:
            t1_row = rng.choice(buckets["generic"])
            remaining_follow = [
                r for r in buckets["followup"] if r["question_id"] != t1_row["question_id"]
            ]
        else:
            t1_row = rng.choice(buckets["explicit"])
            remaining_follow = list(buckets["followup"])

        rng.shuffle(remaining_follow)
        # 절반(15세트)은 3턴, 절반(15세트)은 2턴으로 구성 (~75턴)
        n_follow = 2 if (s_idx % 2 == 1 and len(remaining_follow) >= 2) else 1
        turns_rows = [t1_row] + remaining_follow[:n_follow]

        turn_entries: list[dict[str, Any]] = []
        for t_no, row in enumerate(turns_rows, start=1):
            qid = int(row["question_id"])
            all_qids.append(qid)
            diag = extract_doc_diagnostics(doc, row)
            entry = {
                "scenario_id": f"MT_{s_idx:02d}",
                "turn": t_no,
                "total_turns": len(turns_rows),
                "question_id": qid,
                "question": row["question"],
                "company": doc.company,
                "doc_type": doc.doc_type,
                "expected_document_id": did,
                "ambiguity_type": row["ambiguity_type"],
                "start_ambiguous": start_ambig,
                **diag,
            }
            turn_entries.append(entry)
            flat_meta.append(entry)

        scenarios.append(
            {
                "scenario_id": f"MT_{s_idx:02d}",
                "company": doc.company,
                "document_id": did,
                "start_ambiguous": start_ambig,
                "turns": turn_entries,
            }
        )

    isolated.assert_no_leakage(train_ids=[], dev_ids=all_qids)
    return scenarios, sorted(all_qids), flat_meta


def main() -> None:
    """멀티턴 30세트 시나리오 및 메타 JSON을 저장한다."""
    parser = argparse.ArgumentParser(description="FinDart 2~3턴 대화 시나리오 구축기")
    parser.add_argument("--num-scenarios", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    scenarios, qids, flat_meta = build_multiturn_scenarios(
        num_scenarios=args.num_scenarios, seed=args.seed
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "multiturn_scenarios.json").write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "multiturn_ids.json").write_text(
        json.dumps(qids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "multiturn_meta.json").write_text(
        json.dumps(flat_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    t2_plus = sum(1 for m in flat_meta if m["turn"] >= 2)
    print(
        f"멀티턴 시나리오 생성 완료: {len(scenarios)}세트, 총 {len(flat_meta)}턴 (후속 턴 {t2_plus}턴)"
    )


if __name__ == "__main__":
    main()
