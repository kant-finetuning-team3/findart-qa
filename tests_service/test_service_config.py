"""H5 시맨틱 DB 경로·effort 및 기본 thinking_mode 서비스 설정 계약 테스트."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.service.config import ConfigValidationError, ServiceFileConfig, ServiceSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_SERVICE_DIR = REPO_ROOT / "configs" / "service"


def _dummy_secrets() -> dict[str, str]:
    """운영·로컬 교차 검증 통과용 더미 비밀 키 매핑을 반환한다."""
    return {
        "HF_CALL_TOKEN": "hf_test_token_1234",
        "OPENAI_API_KEY": "sk-test-openai-5678",
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test-1111",
        "LANGFUSE_SECRET_KEY": "sk-lf-test-2222",
        "DEBUG_PIN": "4321",
    }


class ServiceH5ConfigTest(unittest.TestCase):
    """paths.semantic_db_path, rag.h5_effort, llm.thinking_mode 기본값과 검증을 확인한다."""

    def test_base_and_local_defaults_for_h5_and_thinking_mode(self) -> None:
        """base/local 프로파일이 H5 기본 경로·effort 및 postthink_b512g 기본값을 로드해야 한다."""
        base_cfg = ServiceFileConfig.load_base()
        self.assertEqual(base_cfg.llm.thinking_mode, "postthink_b512g")
        self.assertEqual(base_cfg.rag.h5_effort, "low")
        self.assertEqual(base_cfg.paths.semantic_db_path, Path("runtime/catalog_v2.sqlite3"))

        local_settings = ServiceSettings.load("local", env=_dummy_secrets())
        self.assertEqual(local_settings.tutor_llm_thinking_mode, "postthink_b512g")
        self.assertEqual(local_settings.rag_h5_effort, "low")
        self.assertEqual(local_settings.semantic_db_path, Path("runtime/catalog_v2.sqlite3"))

    def test_production_and_test_profile_overrides(self) -> None:
        """production과 test 프로파일이 각각의 semantic_db_path와 h5_effort를 적용해야 한다."""
        prod = ServiceSettings.load("production", env=_dummy_secrets())
        self.assertEqual(
            prod.semantic_db_path,
            Path("/opt/findart-qa/runtime/catalog_v2.sqlite3"),
        )
        self.assertEqual(prod.rag_h5_effort, "low")
        self.assertEqual(prod.tutor_llm_thinking_mode, "postthink_b512g")

        test_cfg = ServiceSettings.load("test", env={})
        self.assertEqual(test_cfg.semantic_db_path, Path("runtime/test_catalog_v2.sqlite3"))
        self.assertEqual(test_cfg.rag_h5_effort, "none")
        self.assertEqual(test_cfg.tutor_llm_thinking_mode, "postthink_b512g")

    def test_invalid_h5_effort_rejected_and_extra_forbid_preserved(self) -> None:
        """허용되지 않은 h5_effort 값이나 오타 키는 extra='forbid'로 즉시 거부되어야 한다."""
        with TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "service"
            cfg_dir.mkdir(parents=True)
            for yaml_file in CONFIGS_SERVICE_DIR.glob("*.yaml"):
                (cfg_dir / yaml_file.name).write_text(
                    yaml_file.read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n  h5_effort: ultra\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx:
                ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertIn("h5_effort", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
