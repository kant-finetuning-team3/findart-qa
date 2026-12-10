"""시맨틱 DB 표준 CLI(scripts/prepare_semantic_catalog.py) 및 런타임 로더 단위 테스트."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.rag.crag.semantic_indexer import (
    DocumentSemanticTag,
    SemanticStructureDB,
    TableSemanticTag,
    validate_semantic_sqlite,
)
from src.rag.crag.structure_db import StructureCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_docs() -> list[dict]:
    """테스트용 최소 공시 문서 목록을 반환한다."""
    return [
        {
            "document_id": "doc-alpha-001",
            "text": (
                "# 제1장 사업의 개요\n"
                "연결 재무제표 기준 요약 실적입니다.\n"
                "(단위: 억원)\n"
                "| 구분 | 2024년 | 2023년 |\n"
                "| --- | --- | --- |\n"
                "| 매출액 | 1,200 | 1,000 |\n"
                "| 합계 | 1,200 | 1,000 |\n"
            ),
            "source_references": [
                {"source_doc_id": 1001, "company": "테스트전자", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc-beta-002",
            "text": (
                "# 주요 계약 현황\n"
                "별도 기준 공급 계약 내역입니다.\n"
                "2024년 주요 공급처는 해외 법인입니다.\n"
            ),
            "source_references": [
                {"source_doc_id": 1002, "company": "테스트화학", "doc_type": "분기보고서"}
            ],
        },
    ]


def _write_corpus_jsonl(path: Path, docs: list[dict]) -> Path:
    """테스트용 공시 문서 목록을 JSONL 파일로 저장한다."""
    lines = [json.dumps(doc, ensure_ascii=False) for doc in docs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class SemanticCatalogLoaderAndCLITest(unittest.TestCase):
    """SemanticStructureDB 런타임 로더, prepare_semantic_catalog CLI, 배포 스크립트를 검증한다."""

    def test_runtime_loader_loads_valid_sqlite_without_api_and_falls_back_when_missing(
        self,
    ) -> None:
        """유효한 SQLite는 외부 API 없이 즉시 로드하고, 없을 때만 결정론적 fallback으로 생성해야 한다."""
        docs = _sample_docs()
        catalog = StructureCatalog(docs)

        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime" / "catalog_v2.sqlite3"
            self.assertFalse(db_path.exists())

            # 1) 파일이 없을 때: 결정론적 fallback으로 자동 생성하며 OpenAI 호출이 없어야 한다.
            with patch(
                "src.rag.crag.semantic_indexer.SemanticTagger.tag_all",
                side_effect=AssertionError("런타임 fallback에서 LLM API를 호출하면 안 됩니다."),
            ):
                fallback_db = SemanticStructureDB.load_for_runtime(catalog, db_path)

            self.assertTrue(db_path.is_file())
            self.assertEqual(set(fallback_db.doc_tags.keys()), {"doc-alpha-001", "doc-beta-002"})
            self.assertEqual(fallback_db.tags_by_doc["doc-alpha-001"][1], "fallback")

            # 2) 기존 유효 SQLite에 LLM 태그가 있을 때: 덮어쓰지 않고 그대로 즉시 로드해야 한다.
            custom_tags = {
                "doc-alpha-001": (
                    DocumentSemanticTag(
                        doc_summary="테스트전자 2024 연결 매출 1200억원 요약",
                        periods=["2024", "2023"],
                        scopes=["연결"],
                        entities=["매출액"],
                        table_tags=[
                            TableSemanticTag(table_id=0, table_summary="연결 매출액 추이(억원)")
                        ],
                    ),
                    "llm",
                ),
                "doc-beta-002": (
                    DocumentSemanticTag(
                        doc_summary="테스트화학 별도 공급 계약 현황",
                        periods=["2024"],
                        scopes=["별도"],
                        entities=["공급계약"],
                        table_tags=[],
                    ),
                    "llm",
                ),
            }
            SemanticStructureDB(catalog, custom_tags, db_path=db_path)

            with patch(
                "src.rag.crag.semantic_indexer.SemanticTagger.tag_all",
                side_effect=AssertionError("기존 SQLite 로드 시 LLM API를 호출하면 안 됩니다."),
            ):
                loaded_db = SemanticStructureDB.load_for_runtime(catalog, db_path)

            self.assertEqual(loaded_db.tags_by_doc["doc-alpha-001"][1], "llm")
            self.assertEqual(
                loaded_db.doc_tags["doc-alpha-001"].doc_summary,
                "테스트전자 2024 연결 매출 1200억원 요약",
            )
            self.assertEqual(
                loaded_db.table_summary_map[("doc-alpha-001", 0)],
                "연결 매출액 추이(억원)",
            )

    def test_cli_deterministic_only_and_copy_from_modes(self) -> None:
        """--deterministic-only는 API 0회로 DB를 만들고 --copy-from은 스키마 검증 후 복사해야 한다."""
        from scripts.prepare_semantic_catalog import main as cli_main

        docs = _sample_docs()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = _write_corpus_jsonl(root / "rag_documents.jsonl", docs)
            det_out = root / "det_catalog_v2.sqlite3"
            copy_out = root / "copied_catalog_v2.sqlite3"

            with patch(
                "src.rag.crag.semantic_indexer.SemanticTagger.tag_all",
                side_effect=AssertionError("--deterministic-only에서 LLM을 호출하면 안 됩니다."),
            ):
                rc = cli_main(
                    [
                        "--deterministic-only",
                        "--corpus",
                        str(corpus_path),
                        "--output",
                        str(det_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(det_out.is_file())
            summary = validate_semantic_sqlite(det_out)
            self.assertEqual(summary["doc_count"], 2)
            self.assertEqual(summary["fallback_count"], 2)

            # --copy-from 정상 복사
            rc_copy = cli_main(
                [
                    "--copy-from",
                    str(det_out),
                    "--output",
                    str(copy_out),
                ]
            )
            self.assertEqual(rc_copy, 0)
            self.assertTrue(copy_out.is_file())
            copied_summary = validate_semantic_sqlite(copy_out)
            self.assertEqual(copied_summary["doc_count"], 2)

            # 스키마가 없는 손상 SQLite는 --copy-from에서 거부되어야 한다.
            bad_db = root / "bad.sqlite3"
            with closing(sqlite3.connect(bad_db)) as conn, conn:
                conn.execute("CREATE TABLE dummy (id INTEGER PRIMARY KEY)")
            with self.assertRaises(SystemExit) as ctx:
                cli_main(
                    ["--copy-from", str(bad_db), "--output", str(root / "should_fail.sqlite3")]
                )
            self.assertNotEqual(ctx.exception.code, 0)

    def test_cli_llm_mode_uses_tagger_and_resumes_cache(self) -> None:
        """--llm 모드는 OpenAI 태깅과 캐시 재개를 통해 llm 출처 시맨틱 DB를 생성해야 한다."""
        from scripts.prepare_semantic_catalog import main as cli_main

        docs = _sample_docs()
        calls: list[str] = []

        def fake_transport(*, payload: dict) -> str:
            calls.append(payload["document_id"])
            return json.dumps(
                {
                    "doc_summary": f"{payload['document_id']} LLM 요약",
                    "periods": ["2024"],
                    "scopes": ["연결"],
                    "entities": ["매출액"],
                    "table_tags": [
                        {
                            "table_id": tbl["table_id"],
                            "table_summary": f"표 {tbl['table_id']} 요약",
                        }
                        for tbl in payload["tables"]
                    ],
                },
                ensure_ascii=False,
            )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = _write_corpus_jsonl(root / "rag_documents.jsonl", docs)
            out_db = root / "llm_catalog_v2.sqlite3"
            cache_dir = root / "semantic_cache"

            # 1차 실행: 2건 모두 transport 호출
            rc1 = cli_main(
                [
                    "--llm",
                    "--corpus",
                    str(corpus_path),
                    "--output",
                    str(out_db),
                    "--cache-dir",
                    str(cache_dir),
                    "--workers",
                    "1",
                ],
                env={"OPENAI_API_KEY": "sk-dummy-test"},
                transport=fake_transport,
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(len(calls), 2)
            summary = validate_semantic_sqlite(out_db)
            self.assertEqual(summary["doc_count"], 2)
            self.assertEqual(summary["llm_count"], 2)

            # 2차 실행: 캐시 재개로 추가 API 호출 0회
            rc2 = cli_main(
                [
                    "--llm",
                    "--corpus",
                    str(corpus_path),
                    "--output",
                    str(out_db),
                    "--cache-dir",
                    str(cache_dir),
                    "--workers",
                    "1",
                ],
                env={"OPENAI_API_KEY": "sk-dummy-test"},
                transport=fake_transport,
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(len(calls), 2)

    def test_deploy_my_cloud_script_supports_sync_semantic_db_and_passes_bash_n(self) -> None:
        """deployment/deploy_my_cloud.sh가 bash -n 및 --sync-semantic-db --dry-run을 통과해야 한다."""
        script = REPO_ROOT / "deployment" / "deploy_my_cloud.sh"
        syntax = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        with TemporaryDirectory() as tmp:
            dummy_sqlite = Path(tmp) / "catalog_v2.sqlite3"
            dummy_sqlite.write_bytes(b"sqlite-placeholder")
            dry = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--dry-run",
                    "--sync-semantic-db",
                    str(dummy_sqlite),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn("/opt/findart-qa/runtime/catalog_v2.sqlite3", dry.stdout)
            self.assertIn(str(dummy_sqlite), dry.stdout)


if __name__ == "__main__":
    unittest.main()
