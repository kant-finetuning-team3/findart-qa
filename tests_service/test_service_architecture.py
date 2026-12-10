"""src/service/ 도메인 모듈 아키텍처 핵심 불변식 회귀 테스트."""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi.testclient import TestClient

from src.service import ServiceContainer, create_app
from src.service.chat.run_manager import (
    RunCapacityError,
    RunForbiddenError,
    RunNotFoundError,
)
from src.service.config import ServiceSettings
from src.service.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOverlayError,
    DocumentParseError,
    UploadTooLargeError,
)
from src.service.infra.llm import DeterministicMockTutorLLM
from src.service.threads.repository import ThreadAccessDeniedError

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICE_ROOT = REPO_ROOT / "src" / "service"


def _sample_docs() -> list[dict[str, Any]]:
    """컨테이너 수명주기 검증용 최소 합성 공시 문서 목록을 반환한다."""
    return [
        {
            "document_id": "doc_arch_1",
            "text": "## 1. 실적 요약\n샘플 공시의 2024년 매출액은 1,000억원이다.\n",
            "source_references": [
                {"source_doc_id": 9001, "company": "샘플기업", "doc_type": "사업보고서"}
            ],
        }
    ]


def _build_test_settings(tmp_dir: Path) -> ServiceSettings:
    """오프라인 테스트용 격리 ServiceSettings를 생성한다."""
    return ServiceSettings.load("test", env={}).model_copy(
        update={
            "default_profile": "adaptive_crag",
            "tutor_llm_provider": "mock",
            "dense_backend": "none",
            "langfuse_enabled": False,
            "runtime_dir": tmp_dir / "runtime",
            "static_dir": tmp_dir / "nonexistent_dist",
            "docs_enabled": False,
        }
    )


def _discover_service_modules() -> list[str]:
    """src/service/ 아래 모든 파이썬 서브모듈의 점(.) 표기 경로 목록을 반환한다."""
    modules: list[str] = []
    for path in sorted(SERVICE_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules.append(".".join(parts))
    return modules


class ServiceArchitectureInvariantTests(unittest.TestCase):
    """Composition Root 수명주기, 중앙 예외 매핑, 모듈 독립성 및 private 경계 불변식을 검증한다."""

    def test_service_container_lifecycle_and_create_app_injection(self) -> None:
        """ServiceContainer를 create_app(container=...)에 주입하면 초기화·상태·종료 수명주기가 일관되게 동작해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = _build_test_settings(Path(tmp))
            container = ServiceContainer.build(
                settings=settings,
                docs=_sample_docs(),
                llm_client=DeterministicMockTutorLLM(model_version="mock-arch-v1"),
                use_dense=False,
            )

            self.assertFalse(container.is_ready)
            self.assertIsNone(container.init_error)
            self.assertIn("준비되지 않았습니다", container.resolve_unready_reason())

            application = create_app(container=container, auto_initialize=True)
            self.assertIs(application.state.container, container)
            self.assertIs(application.state.orchestrator, container.orchestrator)
            self.assertIs(application.state.run_manager, container.run_manager)

            with TestClient(application) as client:
                self.assertTrue(container.is_ready)
                ready_resp = client.get("/api/health/ready")
                self.assertEqual(ready_resp.status_code, 200)
                self.assertEqual(ready_resp.json()["status"], "ready")

            # lifespan 종료 후 초기화 태스크가 정리되고 추가 shutdown 호출도 안전하게 멱등 처리되어야 한다.
            self.assertIsNone(container.init_task)
            self.assertIsNone(application.state.init_task)

    def test_central_exception_handlers_map_domain_errors(self) -> None:
        """app.py의 중앙 add_exception_handler가 도메인 예외를 정확한 HTTP 상태 코드와 메시지로 매핑해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = _build_test_settings(Path(tmp))
            application = create_app(settings=settings, auto_initialize=False)

            @application.get("/_test/exc/doc-not-found")
            def _raise_doc_not_found() -> None:
                raise DocumentNotFoundError("문서를 찾을 수 없습니다.")

            @application.get("/_test/exc/upload-too-large")
            def _raise_upload_too_large() -> None:
                raise UploadTooLargeError("파일 크기 초과")

            @application.get("/_test/exc/doc-parse")
            def _raise_doc_parse() -> None:
                raise DocumentParseError("파싱 오류")

            @application.get("/_test/exc/doc-custom")
            def _raise_doc_custom() -> None:
                raise DocumentOverlayError("사용자 지정 상태", status_code=409)

            @application.get("/_test/exc/run-not-found")
            def _raise_run_not_found() -> None:
                raise RunNotFoundError("실행 기록 없음")

            @application.get("/_test/exc/run-forbidden")
            def _raise_run_forbidden() -> None:
                raise RunForbiddenError("실행 권한 없음")

            @application.get("/_test/exc/run-capacity")
            def _raise_run_capacity() -> None:
                raise RunCapacityError("동시 실행 상한 초과")

            @application.get("/_test/exc/thread-permission")
            def _raise_thread_permission() -> None:
                raise ThreadAccessDeniedError("내부 소유권 불일치 원문")

            @application.get("/_test/exc/os-permission")
            def _raise_os_permission() -> None:
                raise PermissionError("OS 파일 권한 오류")

            cases = [
                ("/_test/exc/doc-not-found", 404, "문서를 찾을 수 없습니다."),
                ("/_test/exc/upload-too-large", 413, "파일 크기 초과"),
                ("/_test/exc/doc-parse", 400, "파싱 오류"),
                ("/_test/exc/doc-custom", 409, "사용자 지정 상태"),
                ("/_test/exc/run-not-found", 404, "실행 기록 없음"),
                # RunForbiddenError는 PermissionError 하위 클래스이지만 403으로 분리 매핑되어야 한다.
                ("/_test/exc/run-forbidden", 403, "실행 권한 없음"),
                ("/_test/exc/run-capacity", 429, "동시 실행 상한 초과"),
                # 스레드 전용 ThreadAccessDeniedError만 존재 은폐를 위해 404 고정 메시지로 변환되어야 한다.
                ("/_test/exc/thread-permission", 404, "대화 스레드를 찾을 수 없습니다."),
            ]

            with TestClient(application, raise_server_exceptions=False) as client:
                for route_path, expected_status, expected_detail in cases:
                    with self.subTest(route=route_path):
                        resp = client.get(route_path)
                        self.assertEqual(resp.status_code, expected_status)
                        self.assertEqual(resp.json(), {"detail": expected_detail})
                # 스레드와 무관한 일반 내장 PermissionError는 404로 오매핑되지 않고 500으로 전파되어야 한다.
                os_perm_resp = client.get("/_test/exc/os-permission")
                self.assertEqual(os_perm_resp.status_code, 500)

    def test_all_service_submodules_import_independently_and_events_is_leaf(self) -> None:
        """src/service/ 전 서브모듈이 순환 참조 없이 독립 import되며 chat/events.py가 리프 모듈로 격리되어야 한다."""
        modules = _discover_service_modules()
        self.assertGreaterEqual(len(modules), 10)

        # 1) 모든 src.service.* 서브모듈을 깨끗한 sys.modules 상태에서 순차 독립 import 검증한 뒤 원복한다.
        saved_modules = {
            k: v
            for k, v in sys.modules.items()
            if k == "src.service" or k.startswith("src.service.")
        }
        try:
            for mod_name in modules:
                for loaded in [
                    k for k in sys.modules if k == "src.service" or k.startswith("src.service.")
                ]:
                    sys.modules.pop(loaded, None)
                imported = importlib.import_module(mod_name)
                self.assertIsNotNone(imported, f"모듈 로드 실패: {mod_name}")
        finally:
            for loaded in [
                k for k in sys.modules if k == "src.service" or k.startswith("src.service.")
            ]:
                sys.modules.pop(loaded, None)
            sys.modules.update(saved_modules)

        # 2) 깨끗한 인터프리터 프로세스에서 chat/events.py 단독 import 시 상위 오케스트레이터·앱이 로드되지 않아야 한다.
        probe_code = (
            "import json, sys; "
            "import src.service.chat.events; "
            "loaded = sorted(k for k in sys.modules if k == 'src.service' or k.startswith('src.service.')); "
            "print(json.dumps(loaded))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        loaded_service_modules = set(json.loads(proc.stdout.strip()))
        forbidden_eager_loads = {
            "src.service.app",
            "src.service.container",
            "src.service.dependencies",
            "src.service.chat.orchestrator",
            "src.service.chat.run_manager",
        }
        self.assertEqual(
            loaded_service_modules & forbidden_eager_loads,
            set(),
            f"chat/events.py가 상위 모듈을 즉시 로드했습니다: {sorted(loaded_service_modules)}",
        )

    def test_no_private_cross_module_imports_inside_service(self) -> None:
        """src/service/ 내부 모듈 간 밑줄(_) 시작 private 심볼 크로스-임포트가 0건이어야 한다."""
        violations: list[str] = []

        for py_file in sorted(SERVICE_ROOT.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel_path = py_file.relative_to(REPO_ROOT)

            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                is_service_import = node.level > 0 or (
                    node.module is not None
                    and (node.module == "src.service" or node.module.startswith("src.service."))
                )
                if not is_service_import:
                    continue
                for alias in node.names:
                    name = alias.name
                    if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
                        violations.append(
                            f"{rel_path}:{node.lineno} -> from {node.module or '.'} import {name}"
                        )

        self.assertEqual(
            violations,
            [],
            "src/service/ 내부 private 크로스-임포트 발견:\n" + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()
