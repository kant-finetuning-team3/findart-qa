"""저장소 디렉터리 경계, AGENTS.md 규칙, 한국어 주석 규약을 강제하는 자동 검사."""

from __future__ import annotations

import ast
import io
from pathlib import Path
import re
import tokenize
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)")
_HANGUL_RE = re.compile(r"[가-힣]")
_ASCII_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
_DIRECTIVE_PREFIXES = ("noqa", "type:", "fmt:", "pylint:", "pragma:")

_KOREAN_ENFORCED_DIRS = (
    ROOT / "src",
    ROOT / "scripts",
    ROOT / "tests",
    ROOT / "tests_service",
    ROOT / "experimentals/u_10o0o/judge_calibration",
    ROOT / "experimentals/u_10o0o/sft/pipeline",
)

# 예외적으로 유지하는 하위 호환 파사드(로직 정의 없이 re-export만 허용)
_ALLOWED_COMPAT_SHIMS: frozenset[str] = frozenset({"evaluation_reports"})

# src/ 최상위 도메인 Allowlist 및 허용 의존성 DAG 매트릭스
_ALLOWED_SRC_DEPS: dict[str, frozenset[str]] = {
    "evaluation": frozenset(),
    "evaluation_reports": frozenset({"evaluation"}),
    "corpus": frozenset({"evaluation"}),
    "baseline": frozenset({"evaluation"}),
    "postthink": frozenset({"baseline", "evaluation"}),
    "rag": frozenset({"baseline", "evaluation"}),
    "service": frozenset({"baseline", "evaluation", "postthink", "rag"}),
}

# src/rag/ 내부 계층 Allowlist 및 의존성 방향(parsing ← bm25/crag, stdlib-only 코어 보호)
_ALLOWED_RAG_LAYER_DEPS: dict[str, frozenset[str]] = {
    "__init__": frozenset({"parsing", "bm25"}),
    "parsing": frozenset(),
    "bm25": frozenset({"parsing"}),
    "crag": frozenset({"parsing"}),
}


def _module_parts_for_src_file(py_file: Path) -> tuple[str, ...]:
    """src/ 하위 파이썬 파일의 정규화된 모듈 경로 토큰(예: ('src', 'rag', 'bm25'))을 반환한다."""
    rel = py_file.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return tuple(parts)


def _iter_src_imports(py_file: Path) -> list[tuple[int, tuple[str, ...], list[str]]]:
    """파일 내 src.* 대상 절대·상대 import를 (줄번호, 대상모듈토큰, 임포트심볼목록)으로 추출한다."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    cur_parts = _module_parts_for_src_file(py_file)
    is_pkg_init = py_file.name == "__init__.py"
    pkg_parts = cur_parts if is_pkg_init else cur_parts[:-1]

    results: list[tuple[int, tuple[str, ...], list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = tuple(alias.name.split("."))
                if parts and parts[0] == "src":
                    results.append((node.lineno, parts, []))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                if up > len(pkg_parts):
                    continue
                base = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
                mod_parts = tuple(node.module.split(".")) if node.module else ()
                target = base + mod_parts
            elif node.module:
                target = tuple(node.module.split("."))
            else:
                continue

            if not target or target[0] != "src":
                continue
            names = [alias.name for alias in node.names]
            results.append((node.lineno, target, names))
    return results


def _find_cycle(graph: dict[str, frozenset[str]]) -> list[str] | None:
    """유향 그래프에서 순환 경로를 탐지해 반환하며, DAG이면 None을 반환한다."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt, 0) == 1:
                idx = stack.index(nxt)
                return stack[idx:] + [nxt]
            if state.get(nxt, 0) == 0:
                found = dfs(nxt)
                if found is not None:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for key in sorted(graph):
        if state.get(key, 0) == 0:
            found = dfs(key)
            if found is not None:
                return found
    return None


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def _is_english_only_prose(text: str) -> bool:
    if _HANGUL_RE.search(text):
        return False
    # 단순 식별자나 URL이 아닌 2단어 이상의 영문 설명 문장만 검출한다.
    cleaned = re.sub(r"https?://\S+", "", text)
    return len(_ASCII_WORD_RE.findall(cleaned)) >= 2


def _find_english_comments(py_file: Path) -> list[str]:
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    rel = str(py_file.relative_to(ROOT))
    offenders: list[str] = []

    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            doc = ast.get_docstring(node, clean=False)
            if doc and _is_english_only_prose(doc):
                lineno = getattr(node, "lineno", 1)
                offenders.append(
                    f"{rel}:{lineno} [docstring] {doc.splitlines()[0][:60]}"
                )

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        comment = tok.string.lstrip("#").strip()
        if comment.startswith(_DIRECTIVE_PREFIXES):
            continue
        if _is_english_only_prose(comment):
            offenders.append(f"{rel}:{tok.start[0]} [comment] {comment[:60]}")

    return offenders


class RepositoryConventionsTest(unittest.TestCase):
    def test_shared_packages_do_not_import_experimentals(self):
        offenders: list[str] = []
        for folder in (ROOT / "src", ROOT / "scripts"):
            for py_file in sorted(folder.rglob("*.py")):
                if "experimentals" in _imported_roots(py_file):
                    offenders.append(str(py_file.relative_to(ROOT)))
        self.assertEqual(
            offenders, [], f"공용 코드가 experimentals를 import했습니다: {offenders}"
        )

    def test_agents_md_exists_within_concise_budget_and_links_core_docs(self):
        agents_path = ROOT / "AGENTS.md"
        self.assertTrue(agents_path.exists(), "루트 AGENTS.md가 필요합니다")
        lines = agents_path.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(
            len(lines), 150, "AGENTS.md는 150줄 이하로 간결하게 유지해야 합니다"
        )
        content = "\n".join(lines)
        self.assertIn("docs/team-rules.md", content)
        self.assertIn("docs/architecture.md", content)
        self.assertIn("experimentals/<github-id>/<track>/", content)

        claude_path = ROOT / "CLAUDE.md"
        self.assertTrue(claude_path.exists(), "루트 CLAUDE.md 브리지가 필요합니다")
        self.assertIn("@AGENTS.md", claude_path.read_text(encoding="utf-8"))

        all_agents = sorted(
            p
            for p in ROOT.rglob("AGENTS.md")
            if "data" not in p.relative_to(ROOT).parts
        )
        total_lines = sum(
            len(p.read_text(encoding="utf-8").splitlines()) for p in all_agents
        )
        self.assertLessEqual(
            total_lines,
            150,
            f"전체 AGENTS.md 합계 분량이 너무 큽니다 ({total_lines}줄)",
        )

    def test_tracked_markdown_relative_links_resolve(self):
        md_files = [ROOT / "README.md", ROOT / "AGENTS.md"]
        md_files.extend(sorted((ROOT / "src").rglob("*.md")))
        md_files.extend(sorted((ROOT / "docs").rglob("*.md")))
        md_files.extend(sorted((ROOT / "experimentals").rglob("*.md")))

        broken: list[tuple[str, str]] = []
        for md_file in md_files:
            if not md_file.exists():
                continue
            text = md_file.read_text(encoding="utf-8")
            for match in _MARKDOWN_LINK_RE.finditer(text):
                link = match.group(1)
                if link.startswith(("http://", "https://", "mailto:", "file://")):
                    continue
                decoded = unquote(link)
                target = (md_file.parent / decoded).resolve()
                try:
                    rel_target = target.relative_to(ROOT)
                except ValueError:
                    rel_target = None
                if (
                    rel_target is not None
                    and len(rel_target.parts) >= 2
                    and rel_target.parts[:2]
                    in {("data", "experiments"), ("data", "evaluation")}
                ):
                    # Git 추적 제외 아티팩트 폴더(data/experiments, data/evaluation) 링크만 클린 워크트리에서 생략한다.
                    continue
                if not target.exists():
                    broken.append((str(md_file.relative_to(ROOT)), link))

        self.assertEqual(broken, [], f"깨진 상대경로 마크다운 링크 발견: {broken}")

    def test_active_python_comments_and_docstrings_are_korean(self):
        offenders: list[str] = []
        for folder in _KOREAN_ENFORCED_DIRS:
            if not folder.exists():
                continue
            for py_file in sorted(folder.rglob("*.py")):
                offenders.extend(_find_english_comments(py_file))
        self.assertEqual(
            offenders,
            [],
            "영문 docstring/주석이 남아 있습니다:\n" + "\n".join(offenders[:20]),
        )

    def test_src_top_level_topology_and_compat_shims(self):
        """src/ 최상위 도메인 Allowlist, 동일 도메인 접두 병존 금지, 파사드 순수성을 검증한다."""
        src_dir = ROOT / "src"
        discovered: dict[str, Path] = {}
        for entry in sorted(src_dir.iterdir()):
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            if entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py":
                discovered[entry.stem] = entry
            elif entry.is_dir() and (entry / "__init__.py").exists():
                discovered[entry.name] = entry

        self.assertEqual(
            set(discovered),
            set(_ALLOWED_SRC_DEPS),
            (
                "src/ 최상위 도메인 구성이 허용 목록과 다릅니다. "
                "기존 도메인 확장은 패키지로 통합하고, 신규 도메인 승격 시 "
                "_ALLOWED_SRC_DEPS와 docs/architecture.md를 함께 갱신하세요.\n"
                f"발견={sorted(discovered)}, 허용={sorted(_ALLOWED_SRC_DEPS)}"
            ),
        )

        # 동일 도메인 접두(<domain>_*)를 가진 형제 모듈·패키지 병존을 화이트리스트 외 전면 금지한다.
        prefix_collisions: list[tuple[str, str]] = []
        names = sorted(discovered)
        for base in names:
            prefix = f"{base}_"
            for other in names:
                if other.startswith(prefix) and other not in _ALLOWED_COMPAT_SHIMS:
                    prefix_collisions.append((base, other))
        self.assertEqual(
            prefix_collisions,
            [],
            f"동일 도메인 형제 모듈/패키지 병존 금지 위반: {prefix_collisions}",
        )

        # 화이트리스트 하위 호환 파사드는 함수·클래스 본체 없이 re-export만 포함해야 한다.
        for shim in sorted(_ALLOWED_COMPAT_SHIMS):
            shim_path = discovered.get(shim)
            self.assertIsNotNone(shim_path, f"등록된 파사드가 누락되었습니다: {shim}")
            assert shim_path is not None
            self.assertTrue(shim_path.is_file(), f"파사드는 단일 파일이어야 합니다: {shim_path}")
            tree = ast.parse(shim_path.read_text(encoding="utf-8"), filename=str(shim_path))
            defs = [
                node.name
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            self.assertEqual(
                defs,
                [],
                f"하위 호환 파사드({shim_path.name})에 실로직 정의가 포함되었습니다: {defs}",
            )

    def test_src_domain_dependency_dag_and_acyclic(self):
        """src/ 최상위 도메인 간 의존성이 허용 매트릭스와 비순환 DAG를 준수하는지 검증한다."""
        cycle = _find_cycle(_ALLOWED_SRC_DEPS)
        self.assertIsNone(cycle, f"_ALLOWED_SRC_DEPS 자체에 순환이 있습니다: {cycle}")

        violations: list[str] = []
        for py_file in sorted((ROOT / "src").rglob("*.py")):
            rel_parts = py_file.relative_to(ROOT / "src").parts
            if rel_parts == ("__init__.py",):
                continue
            src_domain = Path(rel_parts[0]).stem if len(rel_parts) == 1 else rel_parts[0]
            allowed = _ALLOWED_SRC_DEPS.get(src_domain)
            if allowed is None:
                continue

            for lineno, target, names in _iter_src_imports(py_file):
                if len(target) >= 2:
                    dst_domain = target[1]
                    if dst_domain != src_domain and dst_domain not in allowed:
                        rel = py_file.relative_to(ROOT)
                        violations.append(
                            f"{rel}:{lineno} ({src_domain} -> {dst_domain}, "
                            f"허용={sorted(allowed)})"
                        )
                elif target == ("src",):
                    # from src import <domain> 형태도 최상위 도메인 의존성으로 검사한다.
                    for name in names:
                        if name in _ALLOWED_SRC_DEPS and name != src_domain and name not in allowed:
                            rel = py_file.relative_to(ROOT)
                            violations.append(
                                f"{rel}:{lineno} ({src_domain} -> {name}, "
                                f"허용={sorted(allowed)})"
                            )

        self.assertEqual(
            violations,
            [],
            "src/ 도메인 간 허용되지 않은 의존성이 발견되었습니다:\n"
            + "\n".join(violations),
        )

    def test_src_rag_internal_layering_preserves_stdlib_core(self):
        """src/rag/ 내부 계층(parsing ← bm25/crag)과 stdlib-only 코어 격리를 검증한다."""
        rag_dir = ROOT / "src" / "rag"
        self.assertTrue(
            rag_dir.is_dir() and (rag_dir / "__init__.py").exists(),
            "src/rag는 단일 파일이 아닌 패키지(src/rag/)여야 합니다.",
        )

        # src/rag/ 직속 항목이 허용 계층 집합과 일치하는지 확인한다.
        discovered_layers: set[str] = set()
        for entry in sorted(rag_dir.iterdir()):
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            if entry.is_file() and entry.suffix == ".py":
                discovered_layers.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").exists():
                discovered_layers.add(entry.name)

        self.assertEqual(
            discovered_layers,
            set(_ALLOWED_RAG_LAYER_DEPS),
            f"src/rag/ 내부 계층 구성이 허용 목록과 다릅니다: {sorted(discovered_layers)}",
        )

        violations: list[str] = []
        for py_file in sorted(rag_dir.rglob("*.py")):
            rel_parts = py_file.relative_to(rag_dir).parts
            layer = Path(rel_parts[0]).stem if len(rel_parts) == 1 else rel_parts[0]
            allowed = _ALLOWED_RAG_LAYER_DEPS.get(layer, frozenset())

            for lineno, target, names in _iter_src_imports(py_file):
                if len(target) >= 3 and target[:2] == ("src", "rag"):
                    dst_layer = target[2]
                    if dst_layer != layer and dst_layer not in allowed:
                        rel = py_file.relative_to(ROOT)
                        violations.append(
                            f"{rel}:{lineno} (rag.{layer} -> rag.{dst_layer}, "
                            f"허용={sorted(allowed)})"
                        )
                elif target == ("src", "rag"):
                    # from src.rag import <sublayer> 또는 crag 하위 계층이 패키지 루트를 순환 임포트하는지 검사한다.
                    for name in names:
                        if name in _ALLOWED_RAG_LAYER_DEPS and name != layer and name not in allowed:
                            rel = py_file.relative_to(ROOT)
                            violations.append(
                                f"{rel}:{lineno} (rag.{layer} -> rag.{name}, "
                                f"허용={sorted(allowed)})"
                            )
                    if layer == "crag":
                        rel = py_file.relative_to(ROOT)
                        violations.append(
                            f"{rel}:{lineno} (rag.crag는 src.rag 루트 대신 src.rag.parsing을 직접 임포트해야 합니다)"
                        )

        self.assertEqual(
            violations,
            [],
            "src/rag/ 내부 계층 경계 위반이 발견되었습니다:\n" + "\n".join(violations),
        )

    def test_src_modules_do_not_import_private_symbols_across_modules(self):
        """src/ 내부 모듈 간 밑줄(_) 시작 private 심볼 크로스-임포트를 전면 금지한다."""
        violations: list[str] = []
        for py_file in sorted((ROOT / "src").rglob("*.py")):
            cur_mod = _module_parts_for_src_file(py_file)
            for lineno, target, names in _iter_src_imports(py_file):
                if target == cur_mod:
                    continue
                privates = [
                    name
                    for name in names
                    if name.startswith("_") and not (name.startswith("__") and name.endswith("__"))
                ]
                if privates:
                    rel = py_file.relative_to(ROOT)
                    violations.append(
                        f"{rel}:{lineno} <- {'.'.join(target)} : {privates}"
                    )

        self.assertEqual(
            violations,
            [],
            "src/ 내부 모듈 간 private(_) 심볼 크로스-임포트가 발견되었습니다:\n"
            + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()
