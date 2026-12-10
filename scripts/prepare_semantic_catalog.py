"""H5 Precision-Span용 시맨틱+구조 통합 SQLite 카탈로그(catalog_v2.sqlite3) 준비 CLI."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from dotenv import load_dotenv

from src.rag.crag.semantic_indexer import (
    load_or_build_semantic_db,
    validate_semantic_sqlite,
)
from src.rag.crag.structure_db import StructureCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "prepared" / "rag_documents.jsonl"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "runtime" / "catalog_v2.sqlite3"


def _load_corpus_documents(corpus_path: Path) -> list[dict[str, Any]]:
    """JSONL 공시 코퍼스 파일을 읽어 고유 document_id 순서를 유지한 문서 목록을 반환한다."""
    if not corpus_path.is_file():
        raise FileNotFoundError(f"공시 코퍼스 JSONL 파일을 찾을 수 없습니다: {corpus_path}")
    docs: list[dict[str, Any]] = []
    seen: set[str] = set()
    with corpus_path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            did = str(row["document_id"])
            if did in seen:
                continue
            seen.add(did)
            docs.append(row)
    if not docs:
        raise ValueError(f"공시 코퍼스가 비어 있습니다: {corpus_path}")
    return docs


def _copy_validated_sqlite(source_path: Path, output_path: Path) -> dict[str, Any]:
    """기존 시맨틱 SQLite의 스키마·내용을 검증한 뒤 대상 경로로 원자적 복사한다."""
    summary = validate_semantic_sqlite(source_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.resolve() == output_path.resolve():
        return summary

    with TemporaryDirectory(dir=output_path.parent, prefix=".sem-copy-") as tmp:
        staged = Path(tmp) / output_path.name
        shutil.copy2(source_path, staged)
        staged.replace(output_path)
    return validate_semantic_sqlite(output_path)


def _build_parser() -> argparse.ArgumentParser:
    """시맨틱 카탈로그 준비 CLI 인자 파서를 생성한다."""
    parser = argparse.ArgumentParser(
        description="H5 Precision-Span용 시맨틱+구조 SQLite DB(catalog_v2.sqlite3)를 준비합니다.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--deterministic-only",
        action="store_true",
        help="외부 API 호출 없이 결정론적 규칙 기반으로 시맨틱 SQLite를 생성합니다.",
    )
    mode_group.add_argument(
        "--llm",
        action="store_true",
        help="OpenAI LLM 태깅(캐시 재개 지원)으로 전체 공시 시맨틱 SQLite를 생성합니다.",
    )
    mode_group.add_argument(
        "--copy-from",
        type=Path,
        metavar="SQLITE_PATH",
        help="기존 시맨틱 SQLite를 스키마 검증 후 무과금 복사합니다.",
    )

    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="공시 문서 JSONL 경로 (기본값: data/prepared/rag_documents.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="출력 SQLite 파일 경로 (기본값: runtime/catalog_v2.sqlite3)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-6-luna",
        help="--llm 모드에서 사용할 OpenAI 모델명 (기본값: gpt-6-luna)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="--llm 모드 병렬 워커 수 (기본값: 16)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="--llm 모드 재개용 시맨틱 캐시 디렉터리 (기본값: <output 부모>/semantic_cache)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="선택 OpenAI 호환 엔드포인트 base URL (미지정 시 기본 OpenAI API 사용)",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Any | None = None,
) -> int:
    """시맨틱 카탈로그 준비 CLI 진입점."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    output_path = Path(args.output)

    try:
        if args.copy_from is not None:
            summary = _copy_validated_sqlite(Path(args.copy_from), output_path)
            print(
                f"[copy-from 완료] path={summary['db_path']} "
                f"docs={summary['doc_count']} tables={summary['table_count']} "
                f"llm={summary['llm_count']} fallback={summary['fallback_count']}",
                flush=True,
            )
            return 0

        docs = _load_corpus_documents(Path(args.corpus))
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if args.deterministic_only:
            with TemporaryDirectory(dir=output_path.parent, prefix=".sem-det-") as tmp:
                staged = Path(tmp) / output_path.name
                catalog = StructureCatalog(docs, db_path=staged)
                load_or_build_semantic_db(
                    catalog,
                    {},
                    use_llm=False,
                    db_path=staged,
                    force_rebuild=True,
                )
                staged.replace(output_path)
            summary = validate_semantic_sqlite(output_path)
            print(
                f"[deterministic-only 완료] path={summary['db_path']} "
                f"docs={summary['doc_count']} tables={summary['table_count']} "
                f"fallback={summary['fallback_count']}",
                flush=True,
            )
            return 0

        # --llm 모드: 모듈 최상위가 아닌 실행 시점에만 .env를 로드한다.
        if env is None:
            load_dotenv(override=False)
            source_env: Mapping[str, str] = os.environ
        else:
            source_env = env

        api_key = (source_env.get("OPENAI_API_KEY") or "").strip()
        if not api_key and transport is None:
            raise RuntimeError("--llm 모드에는 OPENAI_API_KEY 환경변수가 필요합니다.")

        cache_dir = (
            Path(args.cache_dir)
            if args.cache_dir is not None
            else (output_path.parent / "semantic_cache")
        )
        with TemporaryDirectory(dir=output_path.parent, prefix=".sem-llm-") as tmp:
            staged = Path(tmp) / output_path.name
            catalog = StructureCatalog(docs, db_path=staged)
            load_or_build_semantic_db(
                catalog,
                {"luna": {"model": args.model}},
                workers=max(1, int(args.workers)),
                use_llm=True,
                db_path=staged,
                cache_dir=cache_dir,
                api_key=api_key or None,
                base_url=args.base_url,
                force_rebuild=True,
                transport=transport,
            )
            staged.replace(output_path)
        summary = validate_semantic_sqlite(output_path)
        print(
            f"[llm 완료] path={summary['db_path']} "
            f"docs={summary['doc_count']} tables={summary['table_count']} "
            f"llm={summary['llm_count']} fallback={summary['fallback_count']}",
            flush=True,
        )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"오류: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
