"""2계층 YAML 서비스 설정, SecretStr 비밀 분리 및 기동 시 Fail-Fast 계약 검증."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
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

    def test_load_local_default_and_deep_merge_values(self) -> None:
        """FINDART_ENV 미설정 시 local로 기본 로드되고 base+local deep-merge가 정확해야 한다."""
        env = {
            "HF_CALL_TOKEN": "hf_local_secret_1111",
            "OPENAI_API_KEY": "sk-local-secret-2222",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-local-secret-3333",
            "LANGFUSE_SECRET_KEY": "sk-lf-local-secret-4444",
        }
        settings = ServiceSettings.load(env=env)

        self.assertEqual(settings.env_name, "local")
        self.assertEqual(settings.service_version, "0.1.0")
        self.assertTrue(settings.docs_enabled)
        self.assertFalse(settings.serve_static)

        self.assertEqual(settings.tutor_llm_provider, "openai_compat")
        self.assertEqual(
            settings.tutor_llm_base_url,
            "https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1",
        )
        self.assertEqual(settings.tutor_llm_model, "v14_a1_postthink_dual")
        self.assertEqual(settings.tutor_llm_base_model, "qwen3-14b-base")
        self.assertEqual(settings.tutor_llm_model_version, "qwen3-14b-postthink-v14")
        self.assertEqual(settings.tutor_llm_thinking_mode, "postthink_b512g")
        self.assertEqual(settings.tutor_llm_think_budget, 512)
        self.assertEqual(settings.tutor_llm_answer_budget, 768)
        self.assertEqual(settings.tutor_llm_max_model_len, 8192)
        self.assertEqual(settings.tutor_llm_max_context_chars, 7200)
        self.assertEqual(settings.tutor_llm_max_tokens, 1024)
        self.assertEqual(settings.tutor_llm_temperature, 0.0)
        self.assertEqual(settings.tutor_llm_timeout_sec, 180.0)
        self.assertEqual(settings.tutor_llm_cold_start_retries, 3)
        self.assertEqual(settings.tutor_llm_max_concurrency, 2)
        self.assertEqual(settings.parsed_tutor_extra_body(), {})

        self.assertEqual(settings.default_profile, "adaptive_crag")
        self.assertEqual(settings.luna_model, "gpt-6-luna")
        self.assertEqual(settings.dense_backend, "kure")
        self.assertEqual(settings.dense_model, "nlpai-lab/KURE-v3")

        self.assertTrue(settings.langfuse_enabled)
        self.assertEqual(settings.langfuse_host, "https://us.cloud.langfuse.com")
        self.assertIsNone(settings.langfuse_project_id)
        self.assertEqual(settings.langfuse_environment, "local")
        self.assertEqual(settings.langfuse_release, "0.1.0")
        self.assertTrue(settings.langfuse_configured)

        self.assertFalse(settings.require_debug_pin)
        self.assertFalse(settings.pin_required)
        self.assertEqual(settings.daily_chat_limit, 300)
        self.assertEqual(settings.rate_limit_per_min, 20)
        self.assertEqual(settings.debug_pin_rate_limit_per_min, 5)
        self.assertEqual(settings.feedback_rate_limit_per_min, 30)
        self.assertEqual(settings.thread_ttl_hours, 168)
        self.assertEqual(settings.max_threads_per_session, 24)
        self.assertEqual(settings.session_cookie_name, "findart_sid")
        self.assertFalse(settings.session_cookie_secure)

        self.assertEqual(settings.data_dir, Path("data"))
        self.assertEqual(settings.runtime_dir, Path("runtime"))
        self.assertEqual(settings.static_dir, Path("web/dist"))
        self.assertEqual(
            settings.dense_cache_dir,
            Path("runtime/vectors"),
        )
        self.assertIsNone(settings.rag_config_path)

    def test_load_production_and_test_profiles(self) -> None:
        """production과 test 프로파일이 각 오버레이 규칙대로 정확히 로드되어야 한다."""
        prod = ServiceSettings.load("production", env=_prod_secrets())
        self.assertEqual(prod.env_name, "production")
        self.assertFalse(prod.docs_enabled)
        self.assertTrue(prod.serve_static)
        self.assertTrue(prod.langfuse_enabled)
        self.assertEqual(prod.langfuse_environment, "production")
        self.assertTrue(prod.langfuse_configured)
        self.assertTrue(prod.require_debug_pin)
        self.assertTrue(prod.pin_required)
        self.assertEqual(prod.thread_ttl_hours, 168)
        self.assertEqual(prod.max_threads_per_session, 24)
        self.assertEqual(prod.session_cookie_name, "findart_sid")
        self.assertTrue(prod.session_cookie_secure)
        self.assertEqual(prod.data_dir, Path("/opt/findart-qa/data"))
        self.assertEqual(prod.runtime_dir, Path("/opt/findart-qa/runtime"))
        self.assertEqual(prod.static_dir, Path("/app/web/dist"))
        self.assertEqual(prod.dense_cache_dir, Path("/opt/findart-qa/runtime/dense-cache"))

        # test 프로파일은 비밀 0개로 기동 가능해야 한다.
        test_cfg = ServiceSettings.load(env={"FINDART_ENV": "test"})
        self.assertEqual(test_cfg.env_name, "test")
        self.assertFalse(test_cfg.docs_enabled)
        self.assertTrue(test_cfg.serve_static)
        self.assertEqual(test_cfg.tutor_llm_provider, "mock")
        self.assertEqual(test_cfg.tutor_llm_model, "mock-grounded-v1")
        self.assertEqual(test_cfg.tutor_llm_model_version, "mock-grounded-v1")
        self.assertEqual(test_cfg.default_profile, "bm25_top3")
        self.assertEqual(test_cfg.dense_backend, "none")
        self.assertFalse(test_cfg.langfuse_enabled)
        self.assertEqual(test_cfg.langfuse_environment, "test")
        self.assertFalse(test_cfg.require_debug_pin)
        self.assertFalse(test_cfg.pin_required)
        self.assertEqual(test_cfg.thread_ttl_hours, 168)
        self.assertEqual(test_cfg.max_threads_per_session, 24)
        self.assertEqual(test_cfg.session_cookie_name, "findart_sid")
        self.assertFalse(test_cfg.session_cookie_secure)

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
            },
        )
        self.assertEqual(settings.tutor_llm_provider, "mock")
        self.assertEqual(settings.tutor_llm_model, "mock-grounded-v1")
        self.assertIsNone(settings.secrets.hf_call_token)
        self.assertIsNone(settings.tutor_llm_api_key)
        self.assertEqual(settings.default_profile, "bm25_top3")
        self.assertEqual(settings.langfuse_host, "https://us.cloud.langfuse.com")
        self.assertFalse(settings.docs_enabled)
        self.assertEqual(settings.data_dir, Path("data"))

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

    def test_compose_production_yaml_uses_findart_env_without_duplicate_path_envs(
        self,
    ) -> None:
        """compose.production.yaml은 FINDART_ENV=production과 HF_HOME만 넘기고 경로·문서 중복 env를 제거해야 한다."""
        compose_path = REPO_ROOT / "deployment" / "compose.production.yaml"
        data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        service = data["services"]["findart-api"]

        env_files = service.get("env_file", [])
        self.assertIn(".env", env_files)

        environment = service.get("environment", {})
        self.assertIsInstance(environment, dict)
        self.assertEqual(environment.get("FINDART_ENV"), "production")
        self.assertEqual(environment.get("HF_HOME"), "/opt/findart-qa/runtime/hf-cache")
        for duplicate_key in ("DATA_DIR", "RUNTIME_DIR", "STATIC_DIR", "DOCS_ENABLED"):
            self.assertNotIn(duplicate_key, environment)
        self.assertEqual(set(environment.keys()), {"FINDART_ENV", "HF_HOME"})

    def test_dockerfile_api_bakes_configs_service(self) -> None:
        """Dockerfile.api는 중복 COPY 없이 configs/(또는 configs/service)를 이미지에 정확히 1회 포함해야 한다."""
        dockerfile_text = (REPO_ROOT / "deployment" / "Dockerfile.api").read_text(encoding="utf-8")
        copy_lines = [
            " ".join(line.strip().split())
            for line in dockerfile_text.splitlines()
            if line.strip().startswith("COPY ")
        ]
        matching = [
            line
            for line in copy_lines
            if line
            in {
                "COPY configs/service ./configs/service",
                "COPY configs/service/ ./configs/service/",
                "COPY configs/service /app/configs/service",
                "COPY configs/service/ /app/configs/service/",
            }
        ]
        self.assertEqual(
            len(matching),
            1,
            f"Dockerfile.api에 configs/service 복사 지시어가 중복 없이 정확히 1개 있어야 합니다: {copy_lines}",
        )
        self.assertNotIn("COPY configs/ ./configs/", copy_lines)
        self.assertNotIn("COPY configs/ /app/configs/", copy_lines)
        self.assertTrue(
            any("configs/sft-baseline" in line for line in copy_lines),
            f"Dockerfile.api에 configs/sft-baseline 복사가 누락되었습니다: {copy_lines}",
        )
        self.assertTrue(
            any("configs/sft-postthink" in line for line in copy_lines),
            f"Dockerfile.api에 configs/sft-postthink 복사가 누락되었습니다: {copy_lines}",
        )

    def test_deployment_loopback_healthchecks_bypass_proxy(self) -> None:
        """compose.production.yaml과 deploy_my_cloud.sh의 루프백 헬스체크는 ProxyHandler({})로 프록시를 우회해야 한다."""
        expected_expr = (
            "urllib.request.build_opener(urllib.request.ProxyHandler({}))."
            "open('http://127.0.0.1:8000/api/health/ready', timeout=5)"
        )
        compose_text = (REPO_ROOT / "deployment" / "compose.production.yaml").read_text(
            encoding="utf-8"
        )
        deploy_sh_text = (REPO_ROOT / "deployment" / "deploy_my_cloud.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(expected_expr, compose_text)
        self.assertIn(expected_expr, deploy_sh_text)

    def test_makefile_check_includes_verify_hf_mock(self) -> None:
        """Makefile의 check 타깃은 verify-hf-mock을 포함해야 한다."""
        makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        check_lines = [line for line in makefile_text.splitlines() if line.startswith("check:")]
        self.assertEqual(len(check_lines), 1)
        self.assertIn("verify-hf-mock", check_lines[0])

    def test_load_llm_only_uses_base_yaml_and_requires_only_hf_call_token(self) -> None:
        """ServiceSettings.load_llm_only()는 프로파일 비밀 없이 base.yaml과 HF_CALL_TOKEN만으로 로드되어야 한다."""
        settings = ServiceSettings.load_llm_only(
            env={"FINDART_ENV": "production", "HF_CALL_TOKEN": "hf_only_token_1234"}
        )
        self.assertEqual(settings.tutor_llm_provider, "openai_compat")
        self.assertEqual(settings.tutor_llm_model, "v14_a1_postthink_dual")
        self.assertEqual(settings.tutor_llm_base_model, "qwen3-14b-base")
        self.assertEqual(settings.tutor_llm_api_key, "hf_only_token_1234")
        self.assertIsNone(settings.openai_api_key)

        with self.assertRaises(ConfigValidationError) as ctx_err:
            ServiceSettings.load_llm_only(env={})
        self.assertIn("HF_CALL_TOKEN", str(ctx_err.exception))

        no_token = ServiceSettings.load_llm_only(env={}, require_hf_token=False)
        self.assertEqual(no_token.tutor_llm_model, "v14_a1_postthink_dual")
        self.assertEqual(no_token.tutor_llm_base_model, "qwen3-14b-base")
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

    def test_local_dev_api_port_defaults_match_between_makefile_and_vite(self) -> None:
        """Makefile과 Vite 개발 프록시의 기본 로컬 API 포트·리로더 감시 범위 계약이 일치해야 한다."""
        makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        vite_text = (REPO_ROOT / "web" / "vite.config.ts").read_text(encoding="utf-8")

        self.assertIn("API_PORT ?= 8001", makefile_text)
        self.assertIn("--reload-dir src --reload-dir configs/service", makefile_text)
        self.assertIn("--port $(API_PORT)", makefile_text)
        self.assertIn("API_PORT=$(API_PORT) npm --prefix web run dev", makefile_text)
        self.assertIn('process.env.API_PORT?.trim() || "8001"', vite_text)
        self.assertIn("target: `http://127.0.0.1:${apiPort}`", vite_text)

    def test_load_base_delegates_to_service_file_config(self) -> None:
        """ServiceSettings.load_base()는 base.yaml을 ServiceFileConfig로 위임 로드해야 한다."""
        loaded = ServiceSettings.load_base()
        expected = ServiceFileConfig.load_base()
        self.assertIsInstance(loaded, ServiceFileConfig)
        self.assertEqual(loaded, expected)
        self.assertEqual(loaded.paths.dense_cache_dir, Path("runtime/vectors"))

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
        """OpenAIDenseEncoder와 LunaClient는 명시적 base_url 없이 주변 OPENAI_BASE_URL을 읽지 않아야 한다."""
        import os
        from unittest.mock import patch

        import openai

        from src.rag.crag.encoders import OpenAIDenseEncoder
        from src.rag.crag.luna_client import LunaClient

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

        self.assertEqual(len(captured_kwargs), 2)
        for kwargs in captured_kwargs:
            self.assertNotIn("base_url", kwargs)


if __name__ == "__main__":
    unittest.main()
