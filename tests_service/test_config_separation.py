"""2계층 YAML 서비스 설정, SecretStr 비밀 분리 및 기동 시 Fail-Fast 계약 검증."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import SecretStr, ValidationError

from src.service.config import (
    ConfigValidationError,
    ServiceFileConfig,
    ServiceSecrets,
    ServiceSettings,
    validate_runtime_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_SERVICE_DIR = REPO_ROOT / "configs" / "service"


def _prod_secrets(**overrides: str) -> dict[str, str]:
    """운영 프로파일 교차 검증을 통과하는 더미 5종 비밀 매핑을 생성한다."""
    base = {
        "HF_CALL_TOKEN": "hf_secret_token_alpha_9981",
        "OPENAI_API_KEY": "sk-openai-secret-beta-8872",
        "LANGFUSE_PUBLIC_KEY": "pk-lf-secret-gamma-7763",
        "LANGFUSE_SECRET_KEY": "sk-lf-secret-delta-6654",
        "DEBUG_PIN": "948271",
    }
    base.update(overrides)
    return base


def _copy_service_configs(dest_dir: Path) -> Path:
    """임시 디렉터리에 configs/service YAML 파일 4종을 복사한다."""
    shutil.copytree(CONFIGS_SERVICE_DIR, dest_dir)
    return dest_dir


class ServiceConfigSeparationTest(unittest.TestCase):
    """YAML 프로파일 deep-merge, extra=forbid, 별칭 무시, Fail-Fast 및 마스킹을 검증한다."""

    def test_yaml_overlay_deep_merge_mechanism(self) -> None:
        """임시 YAML 오버레이는 중첩 섹션의 지정 키만 덮어쓰고 형제 키는 base.yaml에서 상속해야 한다."""
        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            base_cfg = ServiceFileConfig.load_base(config_dir=cfg_dir)
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: overlay-mock-model\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n  h5_effort: medium\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n  daily_chat_limit: 77\n"
                "paths:\n  semantic_db_path: runtime/custom_semantic.sqlite3\n",
                encoding="utf-8",
            )
            settings = ServiceSettings.load("test", config_dir=cfg_dir, env={})

            # 오버레이 지정 키는 덮어씌워지고, 미지정 형제 키는 base.yaml 값을 그대로 상속해야 한다.
            self.assertEqual(settings.tutor_llm_provider, "mock")
            self.assertEqual(settings.tutor_llm_model, "overlay-mock-model")
            self.assertEqual(settings.tutor_llm_max_model_len, base_cfg.llm.max_model_len)
            self.assertEqual(settings.rag_h5_effort, "medium")
            self.assertEqual(settings.daily_chat_limit, 77)
            self.assertEqual(settings.rate_limit_per_min, base_cfg.security.rate_limit_per_min)
            self.assertEqual(
                settings.semantic_db_path,
                Path("runtime/custom_semantic.sqlite3"),
            )
            self.assertEqual(settings.data_dir, base_cfg.paths.data_dir)

    def test_real_service_profiles_load_and_preserve_structural_flags(self) -> None:
        """실제 local/production/test YAML 프로파일이 오류 없이 로드되고 핵심 구조 플래그를 유지해야 한다."""
        local_env = {
            "HF_CALL_TOKEN": "hf_local_secret_1111",
            "OPENAI_API_KEY": "sk-local-secret-2222",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-local-secret-3333",
            "LANGFUSE_SECRET_KEY": "sk-lf-local-secret-4444",
        }
        # FINDART_ENV 미설정 시 local로 기본 로드되어야 한다.
        local_cfg = ServiceSettings.load(env=local_env)
        self.assertEqual(local_cfg.env_name, "local")
        self.assertTrue(local_cfg.docs_enabled)
        self.assertFalse(local_cfg.serve_static)
        self.assertTrue(local_cfg.langfuse_enabled)
        self.assertFalse(local_cfg.require_debug_pin)
        self.assertFalse(local_cfg.session_cookie_secure)
        self.assertIsInstance(local_cfg.semantic_db_path, Path)
        self.assertIsInstance(local_cfg.documents.overlay_db_path, Path)

        prod_cfg = ServiceSettings.load("production", env=_prod_secrets())
        self.assertEqual(prod_cfg.env_name, "production")
        self.assertFalse(prod_cfg.docs_enabled)
        self.assertTrue(prod_cfg.serve_static)
        self.assertTrue(prod_cfg.langfuse_enabled)
        self.assertTrue(prod_cfg.require_debug_pin)
        self.assertTrue(prod_cfg.session_cookie_secure)
        self.assertIsInstance(prod_cfg.semantic_db_path, Path)
        self.assertIsInstance(prod_cfg.documents.overlay_db_path, Path)

        # test 프로파일은 비밀 0개로 기동 가능해야 한다.
        test_cfg = ServiceSettings.load(env={"FINDART_ENV": "test"})
        self.assertEqual(test_cfg.env_name, "test")
        self.assertFalse(test_cfg.docs_enabled)
        self.assertTrue(test_cfg.serve_static)
        self.assertEqual(test_cfg.tutor_llm_provider, "mock")
        self.assertFalse(test_cfg.langfuse_enabled)
        self.assertFalse(test_cfg.require_debug_pin)
        self.assertFalse(test_cfg.session_cookie_secure)
        self.assertIsInstance(test_cfg.semantic_db_path, Path)
        self.assertIsInstance(test_cfg.documents.overlay_db_path, Path)

    def test_invalid_h5_effort_and_security_bounds_rejected(self) -> None:
        """허용되지 않은 rag.h5_effort 및 보안 경계·쿠키 이름 위반은 즉시 거부되어야 한다."""
        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n  h5_effort: ultra\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx_effort:
                ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertIn("h5_effort", str(ctx_effort.exception))

            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n  dense_dtype: fp8\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx_dtype:
                ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertIn("dense_dtype", str(ctx_dtype.exception))

            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n  dense_dtype: bfloat16\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            bf16_settings = ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertEqual(bf16_settings.dense_dtype, "bfloat16")

        invalid_security_overrides = [
            ("thread_ttl_hours: 8761", "thread_ttl_hours"),
            ("max_threads_per_session: 0", "max_threads_per_session"),
            ("max_threads_per_session: 501", "max_threads_per_session"),
            ('session_cookie_name: ""', "session_cookie_name"),
            ('session_cookie_name: "findart sid"', "session_cookie_name"),
            ('session_cookie_name: " findart_sid"', "session_cookie_name"),
        ]
        for security_line, expected_field in invalid_security_overrides:
            with TemporaryDirectory() as tmp:
                cfg_dir = _copy_service_configs(Path(tmp) / "service")
                (cfg_dir / "test.yaml").write_text(
                    "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                    "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n"
                    "observability:\n  langfuse_enabled: false\n"
                    f"security:\n  require_debug_pin: false\n  {security_line}\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ConfigValidationError) as ctx_sec:
                    ServiceSettings.load("test", config_dir=cfg_dir, env={})
                self.assertIn(expected_field, str(ctx_sec.exception))

    def test_unknown_findart_env_fails_fast(self) -> None:
        """허용 목록(local/production/test) 외의 FINDART_ENV는 즉시 실패해야 한다."""
        with self.assertRaises(ConfigValidationError) as ctx_env:
            ServiceSettings.load(env={"FINDART_ENV": "staging"})
        self.assertIn("staging", str(ctx_env.exception))

        with self.assertRaises(ConfigValidationError):
            ServiceSettings.load("")

        with self.assertRaises(ConfigValidationError):
            ServiceSettings.load("prod")

    def test_yaml_extra_forbid_rejects_typos_and_unknown_sections(self) -> None:
        """YAML에 미정의 섹션이나 필드 오타가 있으면 extra='forbid'로 즉시 차단해야 한다."""
        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  modle: typo-model\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx_typo:
                ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertIn("modle", str(ctx_typo.exception))

        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "test.yaml").write_text(
                "unknown_section:\n  flag: true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx_sec:
                ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertIn("unknown_section", str(ctx_sec.exception))

    def test_models_are_frozen_immutable(self) -> None:
        """ServiceFileConfig와 ServiceSecrets는 frozen=True로 런타임 변조를 차단해야 한다."""
        file_cfg = ServiceFileConfig.load("test")
        secrets = ServiceSecrets.from_mapping(_prod_secrets())
        with self.assertRaises(ValidationError):
            file_cfg.llm = file_cfg.llm  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            secrets.hf_call_token = None  # type: ignore[misc]

    def test_non_secret_env_vars_and_legacy_aliases_are_ignored(self) -> None:
        """ServiceSettings.load()는 비민감 평면 env와 모든 레거시 별칭 키를 무시해야 한다."""
        # 레거시 토큰 별칭 3종만 제공하면 HF_CALL_TOKEN 누락으로 실패해야 한다.
        with self.assertRaises(ConfigValidationError) as ctx_alias:
            ServiceSettings.load(
                "local",
                env={
                    "TUTOR_LLM_API_KEY": "legacy-tutor-key",
                    "SFT_ENDPOINT_TOKEN": "legacy-sft-token",
                    "HF_TOKEN": "legacy-hf-token",
                    "OPENAI_API_KEY": "sk-valid-openai",
                },
            )
        self.assertIn("HF_CALL_TOKEN", str(ctx_alias.exception))

        # 비민감 env 및 레거시 별칭을 넣어도 test.yaml 값이 덮어씌워지지 않아야 한다.
        baseline = ServiceFileConfig.load("test")
        settings = ServiceSettings.load(
            "test",
            env={
                "TUTOR_LLM_PROVIDER": "openai_compat",
                "TUTOR_LLM_MODEL": "should-be-ignored",
                "TUTOR_LLM_API_KEY": "legacy-tutor-key",
                "SFT_ENDPOINT_TOKEN": "legacy-sft-token",
                "HF_TOKEN": "legacy-hf-token",
                "FINDART_DEFAULT_PROFILE": "adaptive_crag",
                "DEFAULT_PROFILE": "adaptive_crag",
                "LANGFUSE_BASE_URL": "https://evil.example.com",
                "LANGFUSE_HOST": "https://evil.example.com",
                "DOCS_ENABLED": "true",
                "DATA_DIR": "/tmp/should-be-ignored",
                "OVERLAY_DB_PATH": "/tmp/evil_overlay.sqlite3",
                "DOCUMENTS_WRITE_ENABLED": "false",
                "MAX_CUSTOM_DOCS": "999",
            },
        )
        self.assertEqual(settings.tutor_llm_provider, baseline.llm.provider)
        self.assertEqual(settings.tutor_llm_model, baseline.llm.model)
        self.assertIsNone(settings.secrets.hf_call_token)
        self.assertIsNone(settings.tutor_llm_api_key)
        self.assertEqual(settings.default_profile, baseline.rag.default_profile)
        self.assertEqual(settings.langfuse_host, baseline.observability.langfuse_host)
        self.assertEqual(settings.docs_enabled, baseline.service.docs_enabled)
        self.assertEqual(settings.data_dir, baseline.paths.data_dir)
        self.assertEqual(settings.documents, baseline.documents)

    def test_cross_validation_fails_fast_with_exact_missing_key_names(self) -> None:
        """활성 프로파일의 모든 교차 검증 위반이 정확한 키 이름과 함께 실패해야 한다."""
        # 1. production에서 비밀 0개 -> 필수 5종 키 이름이 모두 보고되어야 한다.
        with self.assertRaises(ConfigValidationError) as ctx_all:
            ServiceSettings.load("production", env={})
        err_all = str(ctx_all.exception)
        for key in (
            "HF_CALL_TOKEN",
            "OPENAI_API_KEY",
            "LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY",
            "DEBUG_PIN",
        ):
            self.assertIn(key, err_all)

        # 2. llm.model == 'auto' 또는 공백 금지
        for bad_model in ("auto", "AUTO", "   ", ""):
            with TemporaryDirectory() as tmp:
                cfg_dir = _copy_service_configs(Path(tmp) / "service")
                (cfg_dir / "test.yaml").write_text(
                    f'llm:\n  provider: mock\n  model: "{bad_model}"\n'
                    "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n"
                    "observability:\n  langfuse_enabled: false\n"
                    "security:\n  require_debug_pin: false\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ConfigValidationError) as ctx_model:
                    ServiceSettings.load("test", config_dir=cfg_dir, env={})
                self.assertIn("llm.model", str(ctx_model.exception))

        # 3. openai_compat에서 base_url 누락 금지
        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "local.yaml").write_text(
                'llm:\n  base_url: ""\n'
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx_url:
                ServiceSettings.load(
                    "local",
                    config_dir=cfg_dir,
                    env={"HF_CALL_TOKEN": "hf_ok", "OPENAI_API_KEY": "sk_ok"},
                )
            self.assertIn("llm.base_url", str(ctx_url.exception))

        # 4. Post-Think 모드에서 base_model 누락 금지
        for mode in ("postthink_b512g", "adaptive_postthink"):
            with TemporaryDirectory() as tmp:
                cfg_dir = _copy_service_configs(Path(tmp) / "service")
                (cfg_dir / "local.yaml").write_text(
                    f'llm:\n  thinking_mode: "{mode}"\n  base_model: ""\n'
                    "observability:\n  langfuse_enabled: false\n"
                    "security:\n  require_debug_pin: false\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ConfigValidationError) as ctx_bm:
                    ServiceSettings.load(
                        "local",
                        config_dir=cfg_dir,
                        env={"HF_CALL_TOKEN": "hf_ok", "OPENAI_API_KEY": "sk_ok"},
                    )
                self.assertIn("llm.base_model", str(ctx_bm.exception))

        # 5. dense_backend == 'openai'일 때 default_profile이 hybrid_no_luna여도 OPENAI_API_KEY 필수
        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-v1\n"
                "rag:\n  default_profile: hybrid_no_luna\n  dense_backend: openai\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx_oa:
                ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertIn("OPENAI_API_KEY", str(ctx_oa.exception))

        # 6. langfuse_enabled=True일 때 host 누락 금지
        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-v1\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n"
                'observability:\n  langfuse_enabled: true\n  langfuse_host: ""\n'
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx_lf:
                ServiceSettings.load(
                    "test",
                    config_dir=cfg_dir,
                    env={
                        "LANGFUSE_PUBLIC_KEY": "pk-lf-ok",
                        "LANGFUSE_SECRET_KEY": "sk-lf-ok",
                    },
                )
            self.assertIn("observability.langfuse_host", str(ctx_lf.exception))

        # 7. require_debug_pin=True일 때 4자 미만 PIN 거부 및 PIN 평문 비노출
        short_pin = "123"
        with self.assertRaises(ConfigValidationError) as ctx_pin:
            ServiceSettings.load("production", env=_prod_secrets(DEBUG_PIN=short_pin))
        self.assertIn("DEBUG_PIN", str(ctx_pin.exception))
        self.assertNotIn(short_pin, str(ctx_pin.exception))

        # 8. validate_runtime_contract 직접 호출 확인
        prod_file = ServiceFileConfig.load("production")
        validate_runtime_contract(
            prod_file, ServiceSecrets.from_mapping(_prod_secrets()), env_name="production"
        )

    def test_secret_str_masking_in_str_repr_json_and_errors(self) -> None:
        """모든 비밀은 SecretStr로 보호되어 str/repr/JSON/에러 메시지에 평문이 노출되지 않아야 한다."""
        raw_secrets = _prod_secrets()
        settings = ServiceSettings.load("production", env=raw_secrets)

        self.assertIsInstance(settings.secrets.hf_call_token, SecretStr)
        self.assertIsInstance(settings.secrets.openai_api_key, SecretStr)
        self.assertIsInstance(settings.secrets.langfuse_public_key, SecretStr)
        self.assertIsInstance(settings.secrets.langfuse_secret_key, SecretStr)
        self.assertIsInstance(settings.secrets.debug_pin, SecretStr)

        rendered = "\n".join(
            [
                str(settings),
                repr(settings),
                str(settings.secrets),
                repr(settings.secrets),
                settings.model_dump_json(),
            ]
        )
        for secret_val in raw_secrets.values():
            self.assertNotIn(secret_val, rendered)

        # 일부 비밀이 채워진 상태에서 다른 비밀이 누락되어 에러가 나도 기존 비밀은 노출되면 안 된다.
        partial = dict(raw_secrets)
        partial.pop("LANGFUSE_SECRET_KEY")
        with self.assertRaises(ConfigValidationError) as ctx_err:
            ServiceSettings.load("production", env=partial)
        err_text = f"{ctx_err.exception!s}\n{ctx_err.exception!r}"
        self.assertIn("LANGFUSE_SECRET_KEY", err_text)
        for secret_val in partial.values():
            self.assertNotIn(secret_val, err_text)

    def test_gitignore_includes_runtime_directory(self) -> None:
        """루트 .gitignore에 루트 고정 /runtime 항목이 포함되어 로컬 SQLite·로그가 추적되지 않아야 한다."""
        lines = [
            line.strip()
            for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(
            "/runtime" in lines or "/runtime/" in lines,
            "루트 고정 '/runtime' 또는 '/runtime/' 패턴이 .gitignore에 필요합니다",
        )
        self.assertNotIn(
            "runtime",
            lines,
            "비고정 'runtime' 패턴 대신 루트 고정 '/runtime' 패턴을 사용해야 합니다",
        )

    def test_env_example_files_contain_only_six_canonical_keys(self) -> None:
        """루트와 deployment/.env.example은 정확히 6개 표준 키만 포함하고 비민감·별칭·실비밀이 없어야 한다."""
        expected_keys = {
            "FINDART_ENV",
            "HF_CALL_TOKEN",
            "OPENAI_API_KEY",
            "LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY",
            "DEBUG_PIN",
        }
        forbidden_tokens = (
            "TUTOR_LLM_API_KEY",
            "SFT_ENDPOINT_TOKEN",
            "HF_TOKEN",
            "TUTOR_LLM_PROVIDER",
            "TUTOR_LLM_BASE_URL",
            "TUTOR_LLM_MODEL",
            "DEFAULT_PROFILE",
            "DATA_DIR",
            "RUNTIME_DIR",
            "STATIC_DIR",
            "DOCS_ENABLED",
        )
        secret_prefixes = ("hf_", "sk-", "pk-lf-", "sk-lf-")

        for rel_path in (Path(".env.example"), Path("deployment/.env.example")):
            path = REPO_ROOT / rel_path
            self.assertTrue(path.exists(), f"{rel_path} 파일이 존재해야 한다")
            content = path.read_text(encoding="utf-8")

            parsed_keys: list[str] = []
            for raw_line in content.splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                self.assertIn("=", stripped, f"{rel_path}의 잘못된 라인: {stripped}")
                key, value = stripped.split("=", 1)
                parsed_keys.append(key.strip())
                val = value.strip()
                for prefix in secret_prefixes:
                    self.assertFalse(
                        val.startswith(prefix),
                        f"{rel_path}의 {key}에 실제 비밀 형태 값이 포함되면 안 된다",
                    )

            self.assertEqual(
                len(parsed_keys),
                len(set(parsed_keys)),
                f"{rel_path}에 중복 키가 존재한다: {parsed_keys}",
            )
            self.assertEqual(
                set(parsed_keys),
                expected_keys,
                f"{rel_path}의 키 집합이 6개 표준 키와 일치해야 한다",
            )
            for token in forbidden_tokens:
                self.assertNotIn(
                    token,
                    content,
                    f"{rel_path}에 비민감 설정 또는 레거시 별칭({token})이 남아 있다",
                )

    def test_load_llm_only_uses_base_yaml_and_requires_only_hf_call_token(self) -> None:
        """ServiceSettings.load_llm_only()는 프로파일 비밀 없이 base.yaml과 HF_CALL_TOKEN만으로 로드되어야 한다."""
        base_cfg = ServiceFileConfig.load_base()
        settings = ServiceSettings.load_llm_only(
            env={"FINDART_ENV": "production", "HF_CALL_TOKEN": "hf_only_token_1234"}
        )
        self.assertEqual(settings.tutor_llm_provider, base_cfg.llm.provider)
        self.assertEqual(settings.tutor_llm_model, base_cfg.llm.model)
        self.assertEqual(settings.tutor_llm_base_model, base_cfg.llm.base_model)
        self.assertEqual(settings.tutor_llm_api_key, "hf_only_token_1234")
        self.assertIsNone(settings.openai_api_key)

        with self.assertRaises(ConfigValidationError) as ctx_err:
            ServiceSettings.load_llm_only(env={})
        self.assertIn("HF_CALL_TOKEN", str(ctx_err.exception))

        no_token = ServiceSettings.load_llm_only(env={}, require_hf_token=False)
        self.assertEqual(no_token.tutor_llm_model, base_cfg.llm.model)
        self.assertEqual(no_token.tutor_llm_base_model, base_cfg.llm.base_model)
        self.assertIsNone(no_token.tutor_llm_api_key)

    def test_production_profile_requires_each_of_five_secrets(self) -> None:
        """production 프로파일은 더미 5종 비밀로 통과하고 5종 중 어느 하나라도 누락되면 즉시 실패해야 한다."""
        prod = ServiceSettings.load("production", env=_prod_secrets())
        self.assertEqual(prod.env_name, "production")

        for missing_key in (
            "HF_CALL_TOKEN",
            "OPENAI_API_KEY",
            "LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY",
            "DEBUG_PIN",
        ):
            partial = _prod_secrets()
            partial.pop(missing_key)
            with self.assertRaises(ConfigValidationError) as ctx:
                ServiceSettings.load("production", env=partial)
            self.assertIn(missing_key, str(ctx.exception))

    def test_load_base_delegates_to_service_file_config(self) -> None:
        """ServiceSettings.load_base()는 base.yaml을 ServiceFileConfig로 위임 로드해야 한다."""
        loaded = ServiceSettings.load_base()
        expected = ServiceFileConfig.load_base()
        self.assertIsInstance(loaded, ServiceFileConfig)
        self.assertEqual(loaded, expected)
        self.assertIsInstance(loaded.paths.semantic_db_path, Path)

        with TemporaryDirectory() as tmp:
            cfg_dir = _copy_service_configs(Path(tmp) / "service")
            (cfg_dir / "base.yaml").write_text(
                "unknown_root:\n  bad: true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError) as ctx:
                ServiceSettings.load_base(config_dir=cfg_dir)
            self.assertIn("unknown_root", str(ctx.exception))

    def test_service_settings_extra_forbid_preserves_secret_kwarg_and_model_copy(
        self,
    ) -> None:
        """ServiceSettings는 미정의 키를 차단하면서 비밀 평면 인자와 model_copy 호환성을 유지해야 한다."""
        with self.assertRaises(ValidationError):
            ServiceSettings(unknown_typo_field="invalid")  # type: ignore[call-arg]

        direct = ServiceSettings(tutor_llm_api_key="hf_direct_secret_1234")  # type: ignore[call-arg]
        self.assertEqual(direct.tutor_llm_api_key, "hf_direct_secret_1234")
        self.assertIsInstance(direct.secrets.hf_call_token, SecretStr)

        copied = direct.model_copy(update={"tutor_llm_api_key": "hf_copied_secret_5678"})
        self.assertEqual(copied.tutor_llm_api_key, "hf_copied_secret_5678")
        self.assertIsInstance(copied.secrets.hf_call_token, SecretStr)

    def test_rag_openai_clients_ignore_ambient_openai_base_url(self) -> None:
        """OpenAIDenseEncoder·LunaClient·PrecisionToolClient는 명시적 base_url 없이 주변 OPENAI_BASE_URL을 읽지 않아야 한다."""
        import os
        from unittest.mock import patch

        import openai

        from src.rag.crag.encoders import OpenAIDenseEncoder
        from src.rag.crag.luna_client import LunaClient
        from src.rag.crag.precision_graph import PrecisionToolClient

        captured_kwargs: list[dict[str, object]] = []

        def _fake_openai(**kwargs: object) -> object:
            captured_kwargs.append(dict(kwargs))
            return object()

        with (
            patch.dict(os.environ, {"OPENAI_BASE_URL": "https://untrusted.example/v1"}),
            patch.object(openai, "OpenAI", side_effect=_fake_openai),
        ):
            OpenAIDenseEncoder({"model": "text-embedding-3-small"}, api_key="sk-test-enc")
            luna = LunaClient(api_key="sk-test-luna")
            luna._get_client()
            precision = PrecisionToolClient(api_key="sk-test-prec")
            precision._get_client()

        self.assertEqual(len(captured_kwargs), 3)
        for kwargs in captured_kwargs:
            self.assertNotIn("base_url", kwargs)


if __name__ == "__main__":
    unittest.main()
