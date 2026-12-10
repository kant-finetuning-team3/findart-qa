"""무누수 RAG Dev 세트 추출 및 고정 RAG 평가 입력 생성 CLI."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation.catalog import checked_ids, corpus  # noqa: E402
from src.evaluation.constants import get_config_dir  # noqa: E402
from src.evaluation.io import (  # noqa: E402
    build_run_metadata,
    digest,
    load,
    require,
    rows,
    text_hash,
)
from src.evaluation.reporting import is_stripped_header_artifact  # noqa: E402
from src.rag import (  # noqa: E402
    DEFAULT_RETRIEVE_K,
    DEFAULT_TOP1_MAX_CHARS,
    DEFAULT_TOP3_MAX_CHARS,
    PRESET_TOP1_P0,
    PRESET_TOP3_MULTIDOC,
    BM25RetrieverAssembler,
)

DEFAULT_PREPARED_DIR = ROOT / "data/prepared"
DEFAULT_OUT_DIR = ROOT / "data/evaluation/rag_eval_sets"
DEFAULT_DEV_COUNT = 120
DEFAULT_SEED = 20261208
DEFAULT_MAX_PER_GROUP = 5

_ID_LIST_KEYS = (
    "train_ids",
    "dev_ids",
    "eval_ids",
    "question_ids",
    "ids",
    "selected_ids",
    "exclude_ids",
)
_ITEM_LIST_KEYS = ("dropped", "items", "cases")


def _extract_ids_from_obj(data: Any) -> set[int]:
    """JSON 객체(정수 배열·중첩 매니페스트 *_ids·JSONL 레코드 등)에서 문항 ID를 재귀 수집한다."""
    found: set[int] = set()
    if isinstance(data, list):
        for entry in data:
            if type(entry) is int:
                found.add(entry)
            elif isinstance(entry, dict):
                if type(entry.get("question_id")) is int:
                    found.add(entry["question_id"])
                else:
                    found.update(_extract_ids_from_obj(entry))
        return found

    if isinstance(data, dict):
        if type(data.get("question_id")) is int:
            found.add(data["question_id"])
        for key, value in data.items():
            if isinstance(value, list):
                if key in _ID_LIST_KEYS or key in _ITEM_LIST_KEYS or key.endswith("_ids"):
                    found.update(_extract_ids_from_obj(value))
            elif isinstance(value, dict):
                found.update(_extract_ids_from_obj(value))
    return found


def load_excluded_ids(paths: Iterable[str | Path]) -> set[int]:
    """하나 이상의 JSON·JSONL 파일에서 제외 대상 문항 ID 집합을 읽어 검증·병합한다."""
    excluded: set[int] = set()
    for raw_path in paths:
        path = Path(raw_path)
        payload: Any = list(rows(path)) if path.suffix.lower() == ".jsonl" else load(path)
        file_ids = _extract_ids_from_obj(payload)
        require(
            bool(file_ids),
            f"제외 ID 파일에서 문항 ID를 찾지 못했습니다(요약 메타 파일 여부를 확인하세요): {path}",
        )
        excluded.update(file_ids)
    return excluded


def _is_company_omitted(question: str, company: str) -> bool:
    """질문 문자열에 대상 회사명이 명시적으로 포함되지 않았는지 판별한다."""
    clean_company = (company or "").strip()
    if not clean_company:
        return True
    return clean_company.lower() not in (question or "").lower()


def select_dev_ids(
    *,
    prepared: str | Path = DEFAULT_PREPARED_DIR,
    exclude_paths: Sequence[str | Path] = (),
    count: int = DEFAULT_DEV_COUNT,
    seed: int = DEFAULT_SEED,
    max_per_group: int = DEFAULT_MAX_PER_GROUP,
) -> tuple[list[int], dict[str, Any]]:
    """Test·Calibration·제외 공시 그룹과 헤더 유실 문항을 제외한 층화 Dev ID를 추출한다."""
    require(count > 0, "추출 문항 수(--count)는 1 이상이어야 합니다.")
    require(max_per_group > 0, "공시 그룹당 상한(--max-per-group)은 1 이상이어야 합니다.")

    isolated = load_train_dev_corpus(prepared=prepared, include_calibration=True)
    excluded_qids = load_excluded_ids(exclude_paths)
    excluded_groups = {isolated.group(qid) for qid in excluded_qids if qid in isolated.qa}

    eligible = isolated.eligible_ids(excluded_groups=excluded_groups)
    clean_ids = [
        qid
        for qid in eligible
        if not is_stripped_header_artifact(
            isolated.qa[qid]["question"],
            isolated.docs[isolated.qa[qid]["expected_document_ids"][0]]["text"],
        )
    ]
    require(
        len(clean_ids) >= count,
        f"추출 가능한 정제 문항 수({len(clean_ids)})가 목표 수량({count})보다 적습니다.",
    )

    omitted_pool: list[int] = []
    mentioned_pool: list[int] = []
    for qid in clean_ids:
        row = isolated.qa[qid]
        if _is_company_omitted(row["question"], row["company"]):
            omitted_pool.append(qid)
        else:
            mentioned_pool.append(qid)

    rng = Random(seed)
    rng.shuffle(omitted_pool)
    rng.shuffle(mentioned_pool)

    target_omitted = round(count * len(omitted_pool) / len(clean_ids))
    target_mentioned = count - target_omitted

    selected: list[int] = []
    selected_set: set[int] = set()
    group_counts: Counter[int] = Counter()

    def _pick(pool: list[int], quota: int) -> list[int]:
        leftover: list[int] = []
        picked = 0
        for qid in pool:
            if qid in selected_set:
                continue
            grp = isolated.group(qid)
            if picked < quota and group_counts[grp] < max_per_group:
                selected.append(qid)
                selected_set.add(qid)
                group_counts[grp] += 1
                picked += 1
            else:
                leftover.append(qid)
        return leftover

    leftover_omitted = _pick(omitted_pool, target_omitted)
    leftover_mentioned = _pick(mentioned_pool, target_mentioned)

    # 한 층이 그룹 상한으로 조기 소진된 경우 잔여 후보에서 목표 수량을 보충한다.
    if len(selected) < count:
        remainder = leftover_omitted + leftover_mentioned
        rng.shuffle(remainder)
        _pick(remainder, count - len(selected))

    require(
        len(selected) == count,
        f"그룹 상한({max_per_group}) 제약으로 {count}개 문항을 채우지 못했습니다({len(selected)}개).",
    )
    selected_sorted = checked_ids(sorted(selected))

    # 공용 무누수 검증(Test·Calibration 격리) 및 추가 제외 공시 그룹 비중복 검증
    isolated.assert_no_leakage([], selected_sorted)
    selected_groups = {isolated.group(qid) for qid in selected_sorted}
    require(
        set(selected_sorted).isdisjoint(excluded_qids),
        "추출된 ID가 --exclude-ids와 겹칩니다.",
    )
    require(
        selected_groups.isdisjoint(excluded_groups),
        "추출된 ID가 --exclude-ids의 공시 전이 그룹과 겹칩니다.",
    )

    omitted_selected = sum(
        1
        for qid in selected_sorted
        if _is_company_omitted(isolated.qa[qid]["question"], isolated.qa[qid]["company"])
    )
    summary = {
        "count": len(selected_sorted),
        "seed": seed,
        "max_per_group": max_per_group,
        "unique_groups": len(selected_groups),
        "eligible_before_artifact_filter": len(eligible),
        "clean_pool": len(clean_ids),
        "excluded_ids_count": len(excluded_qids),
        "excluded_groups_count": len(excluded_groups),
        "pool_company_omitted_ratio": round(len(omitted_pool) / len(clean_ids), 4),
        "selected_company_omitted_count": omitted_selected,
        "selected_company_omitted_ratio": round(omitted_selected / len(selected_sorted), 4),
        "ids_sha256": digest(selected_sorted),
    }
    return selected_sorted, summary


_DEFAULT_BUILD_SET_FILES: dict[str, str] = {
    "test": "test-200.json",
    "calibration": "calibration.json",
}


def resolve_build_ids(
    split: str,
    ids_path: str | Path | None = None,
) -> tuple[list[int], str, Path]:
    """분할과 --ids 인자에 따라 RAG 입력 생성 대상 문항 ID, 파일 접두사, 경로를 해석한다."""
    if ids_path is not None:
        resolved = Path(ids_path)
        return checked_ids(load(resolved)), resolved.stem, resolved
    if split == "dev":
        raise ValueError(
            "--split dev에서는 --ids 경로를 반드시 지정해야 합니다 "
            "(개인 Dev ID 파일은 select-dev-ids 명령으로 생성할 수 있습니다)."
        )
    default_filename = _DEFAULT_BUILD_SET_FILES.get(split)
    require(default_filename is not None, f"지원하지 않는 분할입니다: {split}")
    resolved = get_config_dir() / "sets" / default_filename
    return checked_ids(load(resolved)), resolved.stem, resolved


def build_rag_inputs(
    *,
    split: str,
    ids_path: str | Path | None = None,
    preset: str = "both",
    out_dir: str | Path = DEFAULT_OUT_DIR,
    prepared: str | Path = DEFAULT_PREPARED_DIR,
    top1_max_chars: int = DEFAULT_TOP1_MAX_CHARS,
    top3_max_chars: int = DEFAULT_TOP3_MAX_CHARS,
    retrieve_k: int = DEFAULT_RETRIEVE_K,
    use_company_filter: bool = True,
    force: bool = False,
) -> list[dict[str, Any]]:
    """고정 문항 세트에 대해 RAG 평가 입력 JSONL과 매니페스트를 생성한다."""
    require(
        preset in {PRESET_TOP1_P0, PRESET_TOP3_MULTIDOC, "both"},
        f"지원하지 않는 --preset 값입니다: {preset}",
    )
    qids, stem, resolved_ids_path = resolve_build_ids(split, ids_path)
    presets = [PRESET_TOP1_P0, PRESET_TOP3_MULTIDOC] if preset == "both" else [preset]
    out_root = Path(out_dir)
    # --force 미지정 시 기존 산출물 덮어쓰기를 조기에 차단한다.
    if not force:
        existing = [
            str(out_root / f"{stem}.{active_preset}.{suffix}")
            for active_preset in presets
            for suffix in ("inputs.jsonl", "manifest.json")
            if (out_root / f"{stem}.{active_preset}.{suffix}").exists()
        ]
        require(
            not existing,
            f"출력 파일이 이미 존재합니다(--force로 덮어쓰기 가능): {', '.join(existing)}",
        )

    qa, docs = corpus(prepared, split)

    missing = [qid for qid in qids if qid not in qa]
    require(
        not missing,
        f"분할 '{split}'에 존재하지 않는 문항 ID가 있습니다: {missing[:5]}",
    )

    assembler = BM25RetrieverAssembler(docs)
    out_root.mkdir(parents=True, exist_ok=True)
    # 준비된 공시 코퍼스(rag_documents.jsonl)의 SHA-256을 계산해 매니페스트에 고정한다.
    corpus_path = Path(prepared) / "rag_documents.jsonl"
    corpus_hasher = sha256()
    with corpus_path.open("rb") as corpus_file:
        for chunk in iter(lambda: corpus_file.read(1024 * 1024), b""):
            corpus_hasher.update(chunk)
    corpus_sha256 = corpus_hasher.hexdigest()
    base_prompt_id = str(assembler._baseline.get("prompt_id") or "P0")

    manifests: list[dict[str, Any]] = []
    for active_preset in presets:
        max_chars = top1_max_chars if active_preset == PRESET_TOP1_P0 else top3_max_chars
        records: list[dict[str, Any]] = []
        gold_in_contexts_count = 0
        gold_in_retrieved_count = 0
        stripped_count = 0

        for qid in qids:
            row = qa[qid]
            expected_set = set(row["expected_document_ids"])
            assembled = assembler.assemble(
                row["question"],
                preset=active_preset,
                max_chars=max_chars,
                retrieve_k=retrieve_k,
                use_company_filter=use_company_filter,
            )
            gold_in_contexts = any(
                ctx["document_id"] in expected_set for ctx in assembled["contexts"]
            )
            gold_in_retrieved = any(
                doc_id in expected_set for doc_id in assembled["retrieved_document_ids"]
            )
            if gold_in_contexts:
                gold_in_contexts_count += 1
            if gold_in_retrieved:
                gold_in_retrieved_count += 1
            if assembled["stripped_header_artifact"]:
                stripped_count += 1

            records.append(
                {
                    "question_id": qid,
                    "split": split,
                    "preset": active_preset,
                    "question": row["question"],
                    "company": row["company"],
                    "doc_type": row["doc_type"],
                    "source_doc_id": row["source_doc_id"],
                    "expected_document_ids": row["expected_document_ids"],
                    "messages": assembled["messages"],
                    "contexts": assembled["contexts"],
                    "context_sha256": assembled["context_sha256"],
                    "retrieved_document_ids": assembled["retrieved_document_ids"],
                    "filter_company": assembled["filter_company"],
                    "margin_gap": assembled["margin_gap"],
                    "stripped_header_artifact": assembled["stripped_header_artifact"],
                    "gold_in_contexts": gold_in_contexts,
                    "gold_in_retrieved": gold_in_retrieved,
                }
            )

        inputs_path = out_root / f"{stem}.{active_preset}.inputs.jsonl"
        lines = [json.dumps(rec, ensure_ascii=False, separators=(",", ":")) for rec in records]
        payload_text = "\n".join(lines) + "\n"
        inputs_path.write_text(payload_text, encoding="utf-8")

        total = len(records)
        prompt_version = (
            base_prompt_id
            if active_preset == PRESET_TOP1_P0
            else f"{base_prompt_id}+{active_preset}"
        )
        run_meta = build_run_metadata(
            split=split,
            ids=qids,
            git_root=ROOT,
            extra={
                "corpus_sha256": corpus_sha256,
                "bm25_k1": assembler.k1,
                "bm25_b": assembler.b,
                "prompt_version": prompt_version,
            },
        )
        manifest = {
            **run_meta,
            "preset": active_preset,
            "ids_path": str(resolved_ids_path) if resolved_ids_path else None,
            "count": total,
            "max_chars": max_chars,
            "retrieve_k": retrieve_k,
            "use_company_filter": use_company_filter,
            "gold_in_contexts_count": gold_in_contexts_count,
            "gold_in_contexts_rate": round(gold_in_contexts_count / total, 4),
            "gold_in_retrieved_count": gold_in_retrieved_count,
            "gold_in_retrieved_rate": round(gold_in_retrieved_count / total, 4),
            "stripped_header_artifact_count": stripped_count,
            "inputs_path": str(inputs_path),
            "inputs_sha256": text_hash(payload_text),
        }
        manifest_path = out_root / f"{stem}.{active_preset}.manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifests.append(manifest)

    return manifests


def _build_parser() -> argparse.ArgumentParser:
    """prepare_rag_eval CLI 인자 파서를 구성한다."""
    parser = argparse.ArgumentParser(
        description="무누수 RAG Dev 문항 추출 및 고정 RAG 평가 입력 생성 CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_select = sub.add_parser(
        "select-dev-ids",
        help="Test·Calibration 및 기존 실험 공시 그룹을 격리해 RAG Dev ID를 추출한다.",
    )
    p_select.add_argument(
        "--prepared",
        type=Path,
        default=DEFAULT_PREPARED_DIR,
        help="준비된 FinDart 데이터 디렉터리 경로",
    )
    p_select.add_argument(
        "--exclude-ids",
        action="extend",
        nargs="+",
        default=[],
        help="공시 전이 그룹 단위로 제외할 기존 SFT/Dev ID JSON 파일 경로 목록",
    )
    p_select.add_argument(
        "--count",
        type=int,
        default=DEFAULT_DEV_COUNT,
        help="추출할 Dev 문항 수 (기본값: 120)",
    )
    p_select.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="결정론적 추출 시드 (기본값: 20261208)",
    )
    p_select.add_argument(
        "--max-per-group",
        type=int,
        default=DEFAULT_MAX_PER_GROUP,
        help="단일 공시 전이 그룹당 최대 문항 수 (기본값: 5)",
    )
    p_select.add_argument(
        "--out",
        type=Path,
        required=True,
        help="추출된 정렬 정수 ID 배열을 저장할 JSON 경로",
    )
    p_select.add_argument(
        "--force",
        action="store_true",
        help="기존 출력 파일이 있어도 덮어쓴다.",
    )

    p_build = sub.add_parser(
        "build-inputs",
        help="고정 문항 세트에 대해 top1_p0 / top3_multidoc RAG 평가 입력 JSONL을 생성한다.",
    )
    p_build.add_argument(
        "--split",
        choices=("dev", "calibration", "test"),
        required=True,
        help="대상 데이터 분할",
    )
    p_build.add_argument(
        "--ids",
        type=Path,
        default=None,
        help="문항 ID 배열 JSON 경로(dev는 필수, 생략 시 test는 test-200.json, calibration은 calibration.json 사용)",
    )
    p_build.add_argument(
        "--preset",
        choices=(PRESET_TOP1_P0, PRESET_TOP3_MULTIDOC, "both"),
        default="both",
        help="생성할 RAG 문맥 조립 프리셋 (기본값: both)",
    )
    p_build.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="입력 JSONL과 매니페스트 저장 디렉터리 (기본값: data/evaluation/rag_eval_sets)",
    )
    p_build.add_argument(
        "--prepared",
        type=Path,
        default=DEFAULT_PREPARED_DIR,
        help="준비된 FinDart 데이터 디렉터리 경로",
    )
    p_build.add_argument(
        "--top1-max-chars",
        type=int,
        default=DEFAULT_TOP1_MAX_CHARS,
        help="top1_p0 최대 발췌 글자 예산",
    )
    p_build.add_argument(
        "--top3-max-chars",
        type=int,
        default=DEFAULT_TOP3_MAX_CHARS,
        help="top3_multidoc 전체 발췌 글자 예산",
    )
    p_build.add_argument(
        "--retrieve-k",
        type=int,
        default=DEFAULT_RETRIEVE_K,
        help="검색 후보 ID 기록 개수",
    )
    p_build.add_argument(
        "--no-company-filter",
        action="store_true",
        help="질문 내 회사명 사전 필터를 비활성화한다.",
    )
    p_build.add_argument(
        "--force",
        action="store_true",
        help="기존 출력 파일이 있어도 덮어쓴다.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 진입점을 실행하고 요약 JSON을 표준 출력으로 남긴다."""
    args = _build_parser().parse_args(argv)
    if args.command == "select-dev-ids":
        require(
            not args.out.exists() or args.force,
            f"출력 파일이 이미 존재합니다(--force로 덮어쓰기 가능): {args.out}",
        )
        selected, summary = select_dev_ids(
            prepared=args.prepared,
            exclude_paths=args.exclude_ids,
            count=args.count,
            seed=args.seed,
            max_per_group=args.max_per_group,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(selected, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"out": str(args.out), **summary}, ensure_ascii=False))
        return 0

    if args.command == "build-inputs":
        manifests = build_rag_inputs(
            split=args.split,
            ids_path=args.ids,
            preset=args.preset,
            out_dir=args.out_dir,
            prepared=args.prepared,
            top1_max_chars=args.top1_max_chars,
            top3_max_chars=args.top3_max_chars,
            retrieve_k=args.retrieve_k,
            use_company_filter=not args.no_company_filter,
            force=args.force,
        )
        print(json.dumps({"manifests": manifests}, ensure_ascii=False, indent=2))
        return 0

    raise SystemExit(f"알 수 없는 명령입니다: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
