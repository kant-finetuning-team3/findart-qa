"""저장소 공용 계층의 핵심 아키텍처·보안 불변식 4종을 강제하는 자동 검사."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 공용 서비스 YAML에서 금지하는 개인 경로 패턴
_PERSONAL_PATH_PATTERNS: tuple[str, ...] = (
    "data/experiments/",
    "/Users/",
    "/home/",
    "C:\\Users\\",
)

# 공용 계층(src/, scripts/)에서 직접 조회를 허용하는 환경변수 키 allowlist(비표준 설정 키 우회 차단)
_ALLOWED_SHARED_ENV_KEYS: frozenset[str] = frozenset(
    {
        # 2계층 계약 허용 6키(프로파일 선택 및 5종 비밀)
        "FINDART_ENV",
        "HF_CALL_TOKEN",
        "OPENAI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "DEBUG_PIN",
        # 공식 평가 CLI 인증 토큰 및 E2E 테스트 강제 플래그
        "FINDART_JUDGE_TOKEN",
        "FINDART_REQUIRE_E2E",
        # 표준 시스템 및 Hugging Face 캐시 환경변수
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "PATH",
        "HOME",
        "TMPDIR",
        "PYTHONPATH",
        "CI",
    }
)


def _imported_roots(py_file: Path) -> set[str]:
    """파일 내 모든 import 문의 최상위 모듈명을 집합으로 추출한다."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def _find_top_level_load_dotenv_calls(
    source: str, filename: str = "<string>"
) -> list[tuple[int, str]]:
    """모듈 최상위(함수·클래스·람다 외부)에서 실행되는 load_dotenv 호출을 AST로 탐지한다."""
    tree = ast.parse(source, filename=filename)
    dotenv_aliases: set[str] = {"load_dotenv"}
    dotenv_module_aliases: set[str] = {"dotenv"}

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "dotenv":
                    dotenv_module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "dotenv":
            for alias in node.names:
                if alias.name == "load_dotenv":
                    dotenv_aliases.add(alias.asname or alias.name)

    hits: list[tuple[int, str]] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.Call):
            fn = node.func
            is_direct = isinstance(fn, ast.Name) and fn.id in dotenv_aliases
            is_attr = (
                isinstance(fn, ast.Attribute)
                and fn.attr == "load_dotenv"
                and (
                    not isinstance(fn.value, ast.Name)
                    or fn.value.id in dotenv_module_aliases
                    or fn.value.id == "dotenv"
                )
            )
            if is_direct or is_attr:
                hits.append((node.lineno, ast.unparse(node)))
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in tree.body:
        visit(stmt)
    return hits


def _extract_str_literal(node: ast.AST | None) -> str | None:
    """AST 노드가 문자열 리터럴이면 값을 반환하고 아니면 None을 반환한다."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _find_disallowed_env_keys(
    source: str,
    allowed_keys: frozenset[str],
    filename: str = "<string>",
) -> list[tuple[int, str]]:
    """os.getenv·os.environ.get·os.environ[...] 리터럴 키 중 허용 목록 외 키를 AST로 찾는다."""
    tree = ast.parse(source, filename=filename)
    os_aliases: set[str] = {"os"}
    getenv_aliases: set[str] = set()
    environ_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name == "getenv":
                    getenv_aliases.add(alias.asname or alias.name)
                elif alias.name == "environ":
                    environ_aliases.add(alias.asname or alias.name)

    def _is_os_environ(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name) and expr.id in environ_aliases:
            return True
        return (
            isinstance(expr, ast.Attribute)
            and expr.attr == "environ"
            and isinstance(expr.value, ast.Name)
            and expr.value.id in os_aliases
        )

    def _first_arg_or_kw(call: ast.Call, kw_name: str) -> str | None:
        if call.args:
            return _extract_str_literal(call.args[0])
        for kw in call.keywords:
            if kw.arg == kw_name:
                return _extract_str_literal(kw.value)
        return None

    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        key: str | None = None
        if isinstance(node, ast.Call):
            fn = node.func
            if (
                (isinstance(fn, ast.Name) and fn.id in getenv_aliases)
                or (
                    isinstance(fn, ast.Attribute)
                    and fn.attr == "getenv"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in os_aliases
                )
                or (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in {"get", "pop", "setdefault"}
                    and _is_os_environ(fn.value)
                )
            ):
                key = _first_arg_or_kw(node, "key")
        elif isinstance(node, ast.Subscript) and _is_os_environ(node.value):
            key = _extract_str_literal(node.slice)

        if key is not None and key not in allowed_keys:
            violations.append((node.lineno, key))
    return violations


class RepositoryConventionsTest(unittest.TestCase):
    def test_shared_packages_do_not_import_experimentals(self):
        """src/·scripts/·tests_service/ 공용 코드가 experimentals를 역임포트하지 않아야 한다."""
        offenders: list[str] = []
        for folder in (ROOT / "src", ROOT / "scripts", ROOT / "tests_service"):
            if not folder.exists():
                continue
            for py_file in sorted(folder.rglob("*.py")):
                if "experimentals" in _imported_roots(py_file):
                    offenders.append(str(py_file.relative_to(ROOT)))
        self.assertEqual(offenders, [], f"공용 코드가 experimentals를 import했습니다: {offenders}")

    def test_service_configs_do_not_reference_personal_paths(self):
        """configs/service/*.yaml 공용 설정(주석 제외)에 개인 경로가 포함되지 않아야 한다."""
        config_dir = ROOT / "configs" / "service"
        self.assertTrue(config_dir.is_dir(), "configs/service 디렉터리가 필요합니다")
        offenders: list[str] = []
        for yaml_file in sorted(config_dir.glob("*.yaml")):
            rel = yaml_file.relative_to(ROOT)
            for lineno, raw_line in enumerate(
                yaml_file.read_text(encoding="utf-8").splitlines(), start=1
            ):
                effective = raw_line.split("#", 1)[0]
                for pattern in _PERSONAL_PATH_PATTERNS:
                    if pattern in effective:
                        offenders.append(f"{rel}:{lineno} ({pattern})")
        self.assertEqual(
            offenders,
            [],
            f"공용 서비스 설정에 개인 경로가 포함되었습니다: {offenders}",
        )

    def test_no_import_time_load_dotenv_in_shared_packages(self):
        """공용 계층(src/, scripts/)에서 모듈 최상위 import-time load_dotenv 호출을 금지한다."""
        offenders: list[str] = []
        for folder in (ROOT / "src", ROOT / "scripts"):
            self.assertTrue(folder.is_dir(), f"검사 대상 디렉터리가 누락되었습니다: {folder}")
            for py_file in sorted(folder.rglob("*.py")):
                source = py_file.read_text(encoding="utf-8")
                rel = py_file.relative_to(ROOT)
                for lineno, expr in _find_top_level_load_dotenv_calls(
                    source, filename=str(py_file)
                ):
                    offenders.append(f"{rel}:{lineno} ({expr})")
        self.assertEqual(
            offenders,
            [],
            "모듈 최상위 import-time load_dotenv 호출이 발견되었습니다:\n" + "\n".join(offenders),
        )

    def test_shared_env_key_allowlist(self):
        """src/ 및 scripts/에서 허용 목록 외 비표준 환경변수 키 직접 조회를 차단한다."""
        offenders: list[str] = []
        for folder in (ROOT / "src", ROOT / "scripts"):
            for py_file in sorted(folder.rglob("*.py")):
                source = py_file.read_text(encoding="utf-8")
                rel = py_file.relative_to(ROOT)
                for lineno, key in _find_disallowed_env_keys(
                    source,
                    _ALLOWED_SHARED_ENV_KEYS,
                    filename=str(py_file),
                ):
                    offenders.append(f"{rel}:{lineno} ({key})")
        self.assertEqual(
            offenders,
            [],
            "공용 계층에서 허용 목록 외 비표준 환경변수 키를 조회했습니다:\n"
            + "\n".join(offenders),
        )


if __name__ == "__main__":
    unittest.main()
