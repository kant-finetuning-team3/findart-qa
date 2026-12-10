"""서비스 설정 YAML `documents` 섹션 및 ServiceSettings 바인딩 계약을 검증한다."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from src.service.config import (
    ConfigValidationError,
    DocumentsFileConfig,
    ServiceFileConfig,
    ServiceSettings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_SERVICE_DIR = REPO_ROOT / "configs" / "service"


def _copy_service_configs(dest_dir: Path) -> Path:
    """임시 디렉터리에 configs/service YAML 파일 4종을 복사한다."""
    shutil.copytree(CONFIGS_SERVICE_DIR, dest_dir)
    return dest_dir


class ServiceDocumentsConfigTest(unittest.TestCase):
    """2계층 YAML `documents` 설정 스키마, 오버레이 병합, 경계 검증을 확인한다."""

    def test_base_yaml_exposes_documents_defaults(self) -> None:
        """base.yaml의 documents 섹션 기본값이 스키마와 일치하게 로드되어야 한다."""
        base_cfg = ServiceFileConfig.load_base()
        self.assertIsInstance(base_cfg.documents, DocumentsFileConfig)
        self.assertEqual(
            base_cfg.documents.overlay_db_path,
            Path("runtime/overlay_docs.sqlite3"),
        )
        self.assertTrue(base_cfg.documents.write_enabled)
        self.assertEqual(base_cfg.documents.max_custom_docs, 30)
        self.assertEqual(base_cfg.documents.max_upload_bytes, 5_242_880)
        self.assertEqual(base_cfg.documents.max_pdf_pages, 100)

    def test_documents_section_merges_into_service_settings_and_is_frozen(self) -> None:
        """YAML 프로파일 오버레이의 documents 필드가 ServiceSettings로 반영되고 불변이어야 한다."""
        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n"
                "documents:\n"
                "  overlay_db_path: runtime/custom_overlay.sqlite3\n"
                "  write_enabled: false\n"
                "  max_custom_docs: 12\n",
                encoding="utf-8",
            )
            settings = ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertEqual(
                settings.documents.overlay_db_path,
                Path("runtime/custom_overlay.sqlite3"),
            )
            self.assertEqual(settings.overlay_db_path, Path("runtime/custom_overlay.sqlite3"))
            self.assertFalse(settings.documents.write_enabled)
            self.assertEqual(settings.documents.max_custom_docs, 12)
            # 미지정 형제 필드는 base.yaml 기본값을 상속해야 한다.
            self.assertEqual(settings.documents.max_upload_bytes, 5_242_880)
            self.assertEqual(settings.documents.max_pdf_pages, 100)

            with self.assertRaises(ValidationError):
                settings.documents.write_enabled = True  # type: ignore[misc]

    def test_documents_extra_forbid_and_bounds_rejected(self) -> None:
        """documents 섹션 오타 키, 빈 경로, 비정상 상한값은 ConfigValidationError로 차단되어야 한다."""
        invalid_blocks = [
            ("unknown_doc_flag: true", "unknown_doc_flag"),
            ('overlay_db_path: "   "', "overlay_db_path"),
            ("max_custom_docs: -1", "max_custom_docs"),
            ("max_upload_bytes: 512", "max_upload_bytes"),
            ("max_pdf_pages: 0", "max_pdf_pages"),
        ]
        for line, expected_token in invalid_blocks:
            with TemporaryDirectory() as tmp:
                cfg_dir = _copy_service_configs(Path(tmp) / "service")
                (cfg_dir / "test.yaml").write_text(
                    "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                    "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n"
                    "observability:\n  langfuse_enabled: false\n"
                    "security:\n  require_debug_pin: false\n"
                    f"documents:\n  {line}\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ConfigValidationError) as ctx:
                    ServiceSettings.load("test", config_dir=cfg_dir, env={})
                self.assertIn(expected_token, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
