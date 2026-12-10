"""저장소 디렉터리 경계, AGENTS.md 규칙, 한국어 주석 규약을 강제하는 자동 검사."""

from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tokenize
import unicodedata
import unittest
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
# README·아키텍처 문서 본문에 누수되면 안 되는 CSS/Tailwind/DOM·픽셀 구현 토큰 정규식
_CSS_UTILITY_RE = re.compile(
    r"(?:"
    r"\b(?:min|max)-[hw]-(?:\d+|\[[^\]]+\])"
    r"|-?m[xytrbl]?-\d+"
    r"|\bp[xytrbl]?-\[\d+px\]"
    r"|\bborder-[trbl]-\[\d+px\]"
    r"|\bword-break\s*:\s*keep-all\b|\bkeep-all\b"
    r"|\bselect-none\b"
    r"|\bline-clamp-\d+\b"
    r"|scrollIntoView\("
    r"|data-active-highlight"
    r"|block:\s*[\"']start[\"']"
    r")"
)
_PIXEL_VALUE_RE = re.compile(r"\b\d{2,4}px\b")
# README 본문에서 금지하는 깊은 내부 구현 모듈 경로 정규식
_DEEP_INTERNAL_PATH_RE = re.compile(
    r"`(?:web/src|frontend/src|client/src|src/[a-zA-Z0-9_-]+)/[^`\s]+\.(?:py|ts|tsx|js|jsx|css)`"
)
_MAX_README_PARAGRAPH_CHARS = 420
_MAX_README_PARAGRAPH_CODE_TOKENS = 9
_HANGUL_RE = re.compile(r"[가-힣]")
_ASCII_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
_DIRECTIVE_PREFIXES = ("noqa", "type:", "fmt:", "pylint:", "pragma:")
_AGENTS_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "node_modules", "data", "runtime"}
)
_STDLIB_ONLY_RAG_FILES: tuple[Path, ...] = (
    ROOT / "src" / "rag" / "__init__.py",
    ROOT / "src" / "rag" / "parsing.py",
    ROOT / "src" / "rag" / "bm25.py",
)

_U10O0O_ACTIVE_TRACK_DIRS: tuple[Path, ...] = (
    ROOT / "experimentals/u_10o0o/rag/adaptive_crag",
    ROOT / "experimentals/u_10o0o/sft/pipeline",
    ROOT / "experimentals/u_10o0o/sft_test_selection",
)

_KOREAN_ENFORCED_DIRS = (
    ROOT / "src",
    ROOT / "scripts",
    ROOT / "tests",
    ROOT / "tests_service",
    *_U10O0O_ACTIVE_TRACK_DIRS,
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

# Makefile check 타깃과 .github/workflows/ci.yml이 공통으로 포함해야 하는 핵심 검증 명령 목록
_REQUIRED_VERIFY_COMMANDS: tuple[str, ...] = (
    "uv run ruff check src scripts tests tests_service",
    "uv run ruff format --check src scripts tests tests_service",
    "npm --prefix web run typecheck",
    "npm --prefix web run build",
    "npm --prefix web test",
    "uv run python -m unittest discover -s tests -v",
    "uv run python -m unittest discover -s tests_service -v",
    "uv run python scripts/verify_live_hf_endpoint.py --mock-local",
)

_MAX_U10O0O_TRACKED_FILE_BYTES = 512 * 1024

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
                return [*stack[idx:], nxt]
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


def _absolute_imported_roots(py_file: Path) -> list[tuple[int, str]]:
    """파일의 절대 import 최상위 모듈명을 (줄번호, 모듈명) 목록으로 추출한다."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    results: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                results.append((node.lineno, alias.name.split(".", 1)[0]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            results.append((node.lineno, node.module.split(".", 1)[0]))
    return results


def _strip_fenced_code_blocks(text: str) -> str:
    """마크다운 텍스트에서 펜스 코드 블록(```/~~~) 내부 줄을 제거한다."""
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if match:
            token = match.group(1)
            stripped = line.strip()
            if not in_fence:
                in_fence = True
                fence_char = token[0]
                fence_len = len(token)
            elif (
                token[0] == fence_char
                and len(token) >= fence_len
                and stripped == fence_char * len(stripped)
            ):
                in_fence = False
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def _strip_fenced_code_blocks_preserve_lines(text: str) -> str:
    """펜스 코드 블록 내부를 빈 줄로 치환해 원본 줄 번호를 유지한다."""
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if match:
            token = match.group(1)
            stripped = line.strip()
            if not in_fence:
                in_fence = True
                fence_char = token[0]
                fence_len = len(token)
                out.append("")
                continue
            if (
                token[0] == fence_char
                and len(token) >= fence_len
                and stripped == fence_char * len(stripped)
            ):
                in_fence = False
                out.append("")
                continue
        out.append("" if in_fence else line)
    return "\n".join(out)


def _iter_markdown_prose_paragraphs(text: str) -> list[tuple[int, str]]:
    """코드 블록·표·목록·헤딩·인용문을 제외한 일반 산문 문단과 시작 줄 번호를 추출한다."""
    clean = _strip_fenced_code_blocks_preserve_lines(text)
    paragraphs: list[tuple[int, str]] = []
    buf: list[str] = []
    start_line = 0

    def _flush() -> None:
        nonlocal buf, start_line
        if buf:
            paragraphs.append((start_line, " ".join(s.strip() for s in buf)))
            buf = []
            start_line = 0

    for lineno, raw in enumerate(clean.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            _flush()
            continue
        if (
            stripped.startswith("#")
            or stripped.startswith("|")
            or stripped.startswith(">")
            or stripped.startswith("<!--")
            or re.match(r"^(?:[-*+]|\d+\.)\s+", stripped)
            or re.match(r"^[-*_]{3,}$", stripped)
        ):
            _flush()
            continue
        if not buf:
            start_line = lineno
        buf.append(stripped)
    _flush()
    return paragraphs


def _find_readme_hygiene_violations(
    text: str,
    *,
    max_paragraph_chars: int = _MAX_README_PARAGRAPH_CHARS,
    max_paragraph_code_tokens: int = _MAX_README_PARAGRAPH_CODE_TOKENS,
) -> list[str]:
    """README.md의 벽 텍스트·인라인 코드 과밀·CSS/픽셀·내부 구현 경로 누수를 탐지한다."""
    violations: list[str] = []
    for start_line, para in _iter_markdown_prose_paragraphs(text):
        if len(para) > max_paragraph_chars:
            violations.append(
                f"L{start_line} [wall-of-text] 단일 문단 {len(para)}자 "
                f"(상한 {max_paragraph_chars}자)"
            )
        code_tokens = _INLINE_CODE_RE.findall(para)
        if len(code_tokens) >= max_paragraph_code_tokens:
            violations.append(
                f"L{start_line} [dense-code] 인라인 코드 토큰 {len(code_tokens)}개 "
                f"(허용 기준 {max_paragraph_code_tokens}개 미만)"
            )

    clean = _strip_fenced_code_blocks_preserve_lines(text)
    for lineno, line in enumerate(clean.splitlines(), start=1):
        css_hits = _CSS_UTILITY_RE.findall(line)
        px_hits = _PIXEL_VALUE_RE.findall(line)
        if css_hits or px_hits:
            tokens = ", ".join(dict.fromkeys(css_hits + px_hits))
            violations.append(f"L{lineno} [ui-tmi] {tokens}")
        deep_hits = _DEEP_INTERNAL_PATH_RE.findall(line)
        if deep_hits:
            violations.append(f"L{lineno} [internal-path] {', '.join(deep_hits)}")
    return violations


def _find_architecture_ui_leak_violations(text: str) -> list[str]:
    """docs/architecture.md 본문의 CSS/Tailwind 유틸리티 및 픽셀 구현 누수를 탐지한다."""
    violations: list[str] = []
    clean = _strip_fenced_code_blocks_preserve_lines(text)
    for lineno, line in enumerate(clean.splitlines(), start=1):
        css_hits = _CSS_UTILITY_RE.findall(line)
        px_hits = _PIXEL_VALUE_RE.findall(line)
        if css_hits or px_hits:
            tokens = ", ".join(dict.fromkeys(css_hits + px_hits))
            violations.append(f"L{lineno} [ui-tmi] {tokens}")
    return violations


def _extract_markdown_heading_slugs(text: str) -> set[str]:
    """마크다운 문서의 제목을 GitHub 스타일 #anchor 슬러그 집합으로 변환한다."""
    clean = _strip_fenced_code_blocks(text)
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for line in clean.splitlines():
        match = _HEADING_LINE_RE.match(line)
        if not match:
            continue
        raw = match.group(1).strip()
        raw = re.sub(r"`([^`]*)`", r"\1", raw)
        raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
        slug_chars: list[str] = []
        for ch in raw.lower():
            if ch in ("-", " "):
                slug_chars.append("-")
            elif ch.isalnum() or ch == "_" or unicodedata.category(ch).startswith(("L", "N")):
                slug_chars.append(ch)
        base_slug = "".join(slug_chars)
        if base_slug in counts:
            counts[base_slug] += 1
            slug = f"{base_slug}-{counts[base_slug]}"
        else:
            counts[base_slug] = 0
            slug = base_slug
        slugs.add(slug)
    return slugs


def _iter_agents_md_files() -> list[Path]:
    """제외 디렉터리(.git/.venv/node_modules/data/runtime)를 건너뛰고 AGENTS.md를 수집한다."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in _AGENTS_EXCLUDED_DIRS)
        if "AGENTS.md" in filenames:
            found.append(Path(dirpath) / "AGENTS.md")
    return sorted(found)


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
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc and _is_english_only_prose(doc):
                lineno = getattr(node, "lineno", 1)
                offenders.append(f"{rel}:{lineno} [docstring] {doc.splitlines()[0][:60]}")

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        comment = tok.string.lstrip("#").strip()
        if comment.startswith(_DIRECTIVE_PREFIXES):
            continue
        if _is_english_only_prose(comment):
            offenders.append(f"{rel}:{tok.start[0]} [comment] {comment[:60]}")

    return offenders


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


def _find_sys_path_references(source: str, filename: str = "<string>") -> list[tuple[int, str]]:
    """파일 내 sys.path 참조 또는 조작(from sys import path 포함)을 AST로 탐지한다."""
    tree = ast.parse(source, filename=filename)
    sys_aliases: set[str] = {"sys"}
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sys":
                    sys_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            for alias in node.names:
                if alias.name == "path":
                    hits.append((node.lineno, "from sys import path"))

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "path"
            and isinstance(node.value, ast.Name)
            and node.value.id in sys_aliases
        ):
            hits.append((node.lineno, ast.unparse(node)))
    return hits


def _collect_makefile_target_commands(makefile_text: str, target_name: str) -> list[str]:
    """Makefile 지정 타깃과 전제 타깃의 모든 레시피 명령줄을 재귀적으로 수집한다."""
    target_re = re.compile(r"^([A-Za-z0-9_.-]+)\s*:(?!=)\s*(.*)$")
    deps: dict[str, list[str]] = {}
    recipes: dict[str, list[str]] = {}
    current_target: str | None = None

    for raw_line in makefile_text.splitlines():
        if raw_line.startswith("\t") and current_target is not None:
            cmd = raw_line.lstrip("\t").strip()
            if cmd and not cmd.startswith("#"):
                recipes[current_target].append(cmd)
            continue
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            if not stripped:
                current_target = None
            continue
        match = target_re.match(raw_line)
        if match:
            name = match.group(1)
            if name.startswith("."):
                current_target = None
                continue
            prereq_part = match.group(2).split("#", 1)[0].strip()
            prereqs = [tok for tok in prereq_part.split() if tok]
            deps.setdefault(name, []).extend(prereqs)
            recipes.setdefault(name, [])
            current_target = name
        else:
            current_target = None

    visited: set[str] = set()
    collected: list[str] = []

    def dfs(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        for prereq in deps.get(name, []):
            dfs(prereq)
        collected.extend(recipes.get(name, []))

    dfs(target_name)
    return collected


def _collect_ci_run_commands(ci_yaml_text: str) -> list[str]:
    """GitHub Actions YAML의 비주석 run: 명령줄을 stdlib만으로 추출한다."""
    commands: list[str] = []
    lines = ci_yaml_text.splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        match = re.match(r"^(\s*)(?:-\s*)?run\s*:\s*(.*)$", raw)
        if not match:
            idx += 1
            continue
        base_indent = len(match.group(1))
        rest = match.group(2).strip()
        if rest in {"|", "|-", "|+", ">", ">-", ">+"}:
            idx += 1
            while idx < len(lines):
                sub = lines[idx]
                sub_stripped = sub.strip()
                if not sub_stripped:
                    idx += 1
                    continue
                sub_indent = len(sub) - len(sub.lstrip(" "))
                if sub_indent <= base_indent:
                    break
                if not sub_stripped.startswith("#"):
                    commands.append(sub_stripped)
                idx += 1
        else:
            cmd = rest.split(" #", 1)[0].strip()
            if cmd and not cmd.startswith("#"):
                commands.append(cmd)
            idx += 1
    return commands


class RepositoryConventionsTest(unittest.TestCase):
    def test_shared_packages_do_not_import_experimentals(self):
        offenders: list[str] = []
        for folder in (ROOT / "src", ROOT / "scripts", ROOT / "tests_service"):
            if not folder.exists():
                continue
            for py_file in sorted(folder.rglob("*.py")):
                if "experimentals" in _imported_roots(py_file):
                    offenders.append(str(py_file.relative_to(ROOT)))
        self.assertEqual(offenders, [], f"공용 코드가 experimentals를 import했습니다: {offenders}")

    def test_agents_md_exists_within_concise_budget_and_links_core_docs(self):
        agents_path = ROOT / "AGENTS.md"
        self.assertTrue(agents_path.exists(), "루트 AGENTS.md가 필요합니다")
        lines = agents_path.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(lines), 150, "AGENTS.md는 150줄 이하로 간결하게 유지해야 합니다")
        content = "\n".join(lines)
        self.assertIn("docs/team-rules.md", content)
        self.assertIn("docs/architecture.md", content)
        self.assertIn("experimentals/<github-id>/<track>/", content)

        claude_path = ROOT / "CLAUDE.md"
        self.assertTrue(claude_path.exists(), "루트 CLAUDE.md 브리지가 필요합니다")
        self.assertIn("@AGENTS.md", claude_path.read_text(encoding="utf-8"))

        all_agents = _iter_agents_md_files()
        total_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in all_agents)
        self.assertLessEqual(
            total_lines,
            150,
            f"전체 AGENTS.md 합계 분량이 너무 큽니다 ({total_lines}줄)",
        )

    def test_tracked_markdown_relative_links_resolve(self):
        md_files = [
            ROOT / "README.md",
            ROOT / "AGENTS.md",
            ROOT / "DESIGN.md",
            ROOT / "CLAUDE.md",
            ROOT / "web" / "AGENTS.md",
        ]
        for folder_name in ("src", "docs", "reports", "deployment", "experimentals"):
            folder = ROOT / folder_name
            if folder.exists():
                md_files.extend(sorted(folder.rglob("*.md")))

        slug_cache: dict[Path, set[str]] = {}
        broken: list[tuple[str, str]] = []
        broken_anchors: list[tuple[str, str]] = []

        for md_file in md_files:
            if not md_file.exists():
                continue
            rel_md = md_file.relative_to(ROOT)
            is_archived_exp = (
                len(rel_md.parts) >= 2
                and rel_md.parts[0] == "experimentals"
                and "archive" in rel_md.parts
            )
            clean_text = _strip_fenced_code_blocks(md_file.read_text(encoding="utf-8"))
            for match in _MARKDOWN_LINK_RE.finditer(clean_text):
                raw_target = match.group(1).strip()
                if not raw_target:
                    continue
                link = raw_target.split()[0].strip("<>")
                if link.startswith(("http://", "https://", "mailto:", "file://")):
                    continue

                path_part, _, anchor = link.partition("#")
                target = (
                    md_file if not path_part else (md_file.parent / unquote(path_part)).resolve()
                )
                try:
                    rel_target = target.relative_to(ROOT)
                except ValueError:
                    rel_target = None
                if (
                    rel_target is not None
                    and len(rel_target.parts) >= 2
                    and rel_target.parts[:2] in {("data", "experiments"), ("data", "evaluation")}
                ):
                    # Git 추적 제외 아티팩트 폴더(data/experiments, data/evaluation) 링크만 클린 워크트리에서 생략한다.
                    continue
                if not target.exists():
                    broken.append((str(rel_md), link))
                    continue

                if (
                    anchor
                    and not is_archived_exp
                    and target.is_file()
                    and target.suffix.lower() == ".md"
                ):
                    if target not in slug_cache:
                        slug_cache[target] = _extract_markdown_heading_slugs(
                            target.read_text(encoding="utf-8")
                        )
                    decoded_anchor = unquote(anchor).lower()
                    if decoded_anchor not in slug_cache[target]:
                        broken_anchors.append((str(rel_md), link))

        self.assertEqual(broken, [], f"깨진 상대경로 마크다운 링크 발견: {broken}")
        self.assertEqual(
            broken_anchors, [], f"존재하지 않는 마크다운 #anchor 링크 발견: {broken_anchors}"
        )

    def test_service_configs_do_not_reference_personal_experiment_paths(self):
        """configs/service/*.yaml 공용 서비스 설정에 개인 실험 경로(data/experiments/)가 없어야 한다."""
        config_dir = ROOT / "configs" / "service"
        self.assertTrue(config_dir.is_dir(), "configs/service 디렉터리가 필요합니다")
        offenders: list[str] = []
        for yaml_file in sorted(config_dir.glob("*.yaml")):
            # 주석('#') 뒷부분은 제외하고 실제 설정 값에 개인 실험 경로가 있는지 검사한다.
            effective_lines = [
                line.split("#", 1)[0] for line in yaml_file.read_text(encoding="utf-8").splitlines()
            ]
            if any("data/experiments" in line for line in effective_lines):
                offenders.append(str(yaml_file.relative_to(ROOT)))
        self.assertEqual(
            offenders,
            [],
            f"공용 서비스 설정에 개인 실험 경로(data/experiments/)가 포함되었습니다: {offenders}",
        )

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
                            f"{rel}:{lineno} ({src_domain} -> {dst_domain}, 허용={sorted(allowed)})"
                        )
                elif target == ("src",):
                    # from src import <domain> 형태도 최상위 도메인 의존성으로 검사한다.
                    for name in names:
                        if name in _ALLOWED_SRC_DEPS and name != src_domain and name not in allowed:
                            rel = py_file.relative_to(ROOT)
                            violations.append(
                                f"{rel}:{lineno} ({src_domain} -> {name}, 허용={sorted(allowed)})"
                            )

        self.assertEqual(
            violations,
            [],
            "src/ 도메인 간 허용되지 않은 의존성이 발견되었습니다:\n" + "\n".join(violations),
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
                        if (
                            name in _ALLOWED_RAG_LAYER_DEPS
                            and name != layer
                            and name not in allowed
                        ):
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

        # stdlib-only RAG 코어(__init__, parsing, bm25)는 표준 라이브러리와 내부 src 모듈만 임포트해야 한다.
        allowed_roots = set(sys.stdlib_module_names) | {"src"}
        stdlib_violations: list[str] = []
        for core_file in _STDLIB_ONLY_RAG_FILES:
            self.assertTrue(
                core_file.is_file(), f"필수 RAG 코어 파일이 누락되었습니다: {core_file}"
            )
            rel = core_file.relative_to(ROOT)
            for lineno, root_mod in _absolute_imported_roots(core_file):
                if root_mod not in allowed_roots:
                    stdlib_violations.append(f"{rel}:{lineno} ({root_mod})")

        self.assertEqual(
            stdlib_violations,
            [],
            "src/rag/ stdlib-only 코어에 외부 서드파티 import가 포함되었습니다:\n"
            + "\n".join(stdlib_violations),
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
                    violations.append(f"{rel}:{lineno} <- {'.'.join(target)} : {privates}")

        self.assertEqual(
            violations,
            [],
            "src/ 내부 모듈 간 private(_) 심볼 크로스-임포트가 발견되었습니다:\n"
            + "\n".join(violations),
        )

    def test_no_import_time_load_dotenv_in_shared_and_u10o0o_active_tracks(self):
        """공용 계층(src/, scripts/)과 u_10o0o 활성 트랙 3곳에서 모듈 최상위 load_dotenv 호출을 금지한다."""
        offenders: list[str] = []
        target_dirs = (ROOT / "src", ROOT / "scripts", *_U10O0O_ACTIVE_TRACK_DIRS)
        for folder in target_dirs:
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
        """src/ 및 scripts/에서 허용 목록 외 비표준 환경변수(DENSE_BACKEND 등) 직접 조회를 차단한다."""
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

    def test_makefile_check_and_ci_workflow_verify_commands_in_sync(self):
        """Makefile check 타깃과 .github/workflows/ci.yml이 핵심 검증 단계를 모두 포함하는지 검사한다."""
        makefile_path = ROOT / "Makefile"
        ci_path = ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(makefile_path.is_file(), "루트 Makefile이 필요합니다")
        self.assertTrue(ci_path.is_file(), ".github/workflows/ci.yml이 필요합니다")

        make_commands = _collect_makefile_target_commands(
            makefile_path.read_text(encoding="utf-8"),
            "check",
        )
        ci_commands = _collect_ci_run_commands(ci_path.read_text(encoding="utf-8"))

        missing_in_make = [cmd for cmd in _REQUIRED_VERIFY_COMMANDS if cmd not in make_commands]
        missing_in_ci = [cmd for cmd in _REQUIRED_VERIFY_COMMANDS if cmd not in ci_commands]

        self.assertEqual(
            missing_in_make,
            [],
            f"Makefile check 타깃에 필수 검증 명령이 누락되었습니다: {missing_in_make}",
        )
        self.assertEqual(
            missing_in_ci,
            [],
            f".github/workflows/ci.yml에 필수 검증 명령이 누락되었습니다: {missing_in_ci}",
        )
        self.assertIn(
            "uv run python scripts/evaluate.py check-key",
            make_commands,
            "Makefile check 타깃에는 채점표 무결성 검증(check-key)이 포함되어야 합니다",
        )

    def test_u10o0o_active_tracks_forbid_sys_path_and_large_or_jsonl_tracked_artifacts(self):
        """u_10o0o 활성 트랙 3곳의 sys.path 조작과 Git 추적 *.jsonl·512KB 초과 산출물을 차단한다."""
        sys_path_offenders: list[str] = []
        rel_track_paths: list[str] = []
        for folder in _U10O0O_ACTIVE_TRACK_DIRS:
            self.assertTrue(
                folder.is_dir(), f"u_10o0o 활성 트랙 디렉터리가 누락되었습니다: {folder}"
            )
            rel_track_paths.append(str(folder.relative_to(ROOT)))
            for py_file in sorted(folder.rglob("*.py")):
                source = py_file.read_text(encoding="utf-8")
                rel = py_file.relative_to(ROOT)
                for lineno, expr in _find_sys_path_references(source, filename=str(py_file)):
                    sys_path_offenders.append(f"{rel}:{lineno} ({expr})")

        self.assertEqual(
            sys_path_offenders,
            [],
            "u_10o0o 활성 트랙에서 sys.path 조작이 발견되었습니다:\n"
            + "\n".join(sys_path_offenders),
        )

        # 타 팀원 폴더(Riddlerio·chanyeongg3-design·kokoball-eval)와 archive/는 제외하고 활성 트랙 3곳만 검사한다.
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--", *rel_track_paths],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        tracked_files = [p for p in proc.stdout.decode("utf-8").split("\0") if p]

        jsonl_offenders: list[str] = []
        oversized_offenders: list[str] = []
        for rel_path in tracked_files:
            if rel_path.endswith(".jsonl"):
                jsonl_offenders.append(rel_path)
            full_path = ROOT / rel_path
            if full_path.is_file():
                size = full_path.stat().st_size
                if size > _MAX_U10O0O_TRACKED_FILE_BYTES:
                    oversized_offenders.append(f"{rel_path} ({size} bytes)")

        self.assertEqual(
            jsonl_offenders,
            [],
            f"u_10o0o 활성 트랙에 Git 추적 *.jsonl 파일이 포함되었습니다: {jsonl_offenders}",
        )
        self.assertEqual(
            oversized_offenders,
            [],
            f"u_10o0o 활성 트랙에 512KB 초과 산출물 파일이 추적되고 있습니다: {oversized_offenders}",
        )

    def test_convention_ast_guardrails_detect_synthetic_violations(self):
        """신규 AST·설정 가드레일 헬퍼가 실제 위반 패턴을 정확히 탐지하고 정상 코드는 통과시키는지 검증한다."""
        # import-time load_dotenv 탐지(최상위는 차단, 함수 내부는 허용)
        bad_dotenv = (
            "from dotenv import load_dotenv\nload_dotenv()\ndef main():\n    load_dotenv()\n"
        )
        self.assertEqual(len(_find_top_level_load_dotenv_calls(bad_dotenv)), 1)
        ok_dotenv = "from dotenv import load_dotenv\ndef main():\n    load_dotenv()\n"
        self.assertEqual(_find_top_level_load_dotenv_calls(ok_dotenv), [])

        # 비표준 환경변수 키 탐지(DENSE_BACKEND 차단, OPENAI_API_KEY 허용)
        bad_env = (
            "import os\n"
            "a = os.getenv('DENSE_BACKEND')\n"
            "b = os.environ.get('CUSTOM_SETTING')\n"
            "c = os.environ['UNLISTED_KEY']\n"
            "ok = os.getenv('OPENAI_API_KEY')\n"
        )
        found_keys = [
            key for _, key in _find_disallowed_env_keys(bad_env, _ALLOWED_SHARED_ENV_KEYS)
        ]
        self.assertEqual(found_keys, ["DENSE_BACKEND", "CUSTOM_SETTING", "UNLISTED_KEY"])

        # sys.path 조작 탐지
        bad_sys = "import sys\nsys.path.insert(0, '/tmp')\n"
        self.assertEqual(len(_find_sys_path_references(bad_sys)), 1)
        ok_sys = "import sys\nversion = sys.version\n"
        self.assertEqual(_find_sys_path_references(ok_sys), [])

        # Makefile check 전제 타깃 전개 및 주석 제외 확인
        sample_mk = "lint:\n\tuv run ruff check src\ncheck: lint\n\tnpm --prefix web test\n"
        self.assertEqual(
            _collect_makefile_target_commands(sample_mk, "check"),
            ["uv run ruff check src", "npm --prefix web test"],
        )

        # CI YAML run 블록 파싱(주석 처리된 명령 제외 확인)
        sample_ci = (
            "jobs:\n"
            "  verify:\n"
            "    steps:\n"
            "      - name: Lint\n"
            "        run: |\n"
            "          # uv run ruff check commented\n"
            "          uv run ruff check src scripts tests tests_service\n"
            "      - name: Test\n"
            "        run: npm --prefix web test\n"
        )
        self.assertEqual(
            _collect_ci_run_commands(sample_ci),
            ["uv run ruff check src scripts tests tests_service", "npm --prefix web test"],
        )

    def test_doc_hygiene_guardrails_detect_synthetic_violations_and_enforce_docs(self):
        """문서 위생 검사 헬퍼가 합성 위반을 정확히 탐지하고 실제 README·아키텍처 문서가 위반 0건인지 검증한다."""
        # 1) 합성 위반 샘플: 장문 벽 텍스트(420자 초과)
        wall_sample = "# 제목\n\n" + ("공시 요약 문장입니다. " * 40) + "\n"
        wall_hits = _find_readme_hygiene_violations(wall_sample)
        self.assertTrue(
            any("[wall-of-text]" in item for item in wall_hits),
            f"장문 벽 텍스트를 탐지하지 못했습니다: {wall_hits}",
        )

        # 2) 합성 위반 샘플: 단일 문단 인라인 코드 과밀(9개 이상)
        dense_sample = "# 제목\n\n" + " ".join(f"`tok{i}`" for i in range(9)) + " 설명입니다.\n"
        dense_hits = _find_readme_hygiene_violations(dense_sample)
        self.assertTrue(
            any("[dense-code]" in item for item in dense_hits),
            f"인라인 코드 과밀 문단을 탐지하지 못했습니다: {dense_hits}",
        )

        # 3) 합성 위반 샘플: README 본문 CSS 유틸리티·픽셀 및 깊은 내부 구현 경로 누수
        readme_leak_sample = (
            "# 제목\n\n"
            "- 버튼 높이는 `min-h-10`과 `390px` 뷰포트를 기준으로 `-mx-4` 여백을 둔다.\n"
            "- 세부 파서는 `web/src/components/rag/markdownParser.ts`와 "
            "`src/service/orchestrator.py`에 구현한다.\n"
        )
        readme_leak_hits = _find_readme_hygiene_violations(readme_leak_sample)
        self.assertTrue(
            any("[ui-tmi]" in item for item in readme_leak_hits),
            f"README CSS/픽셀 누수를 탐지하지 못했습니다: {readme_leak_hits}",
        )
        self.assertTrue(
            any("[internal-path]" in item for item in readme_leak_hits),
            f"README 깊은 내부 구현 경로 누수를 탐지하지 못했습니다: {readme_leak_hits}",
        )

        # 4) 합성 위반 샘플: docs/architecture.md 본문 CSS 유틸리티·픽셀·DOM 구현 누수
        arch_leak_sample = (
            "## 계약\n\n"
            "- 패널은 `border-l-[3px]` 스타일과 `540px` 너비로 `scrollIntoView(` 호출을 수행한다.\n"
        )
        arch_leak_hits = _find_architecture_ui_leak_violations(arch_leak_sample)
        self.assertTrue(
            any("[ui-tmi]" in item for item in arch_leak_hits),
            f"아키텍처 문서 CSS/픽셀 누수를 탐지하지 못했습니다: {arch_leak_hits}",
        )

        # 5) 정상 샘플: 펜스 코드 블록 내부나 간결한 산문은 오탐 없이 통과해야 한다
        clean_sample = (
            "# 프로젝트\n\n"
            "간결한 온보딩 요약과 `make dev` 명령을 안내합니다.\n\n"
            "```text\n"
            "web/src/App.tsx  # 코드 블록 내부 트리는 허용\n"
            "390px min-h-10\n"
            "```\n"
        )
        self.assertEqual(_find_readme_hygiene_violations(clean_sample), [])
        self.assertEqual(_find_architecture_ui_leak_violations(clean_sample), [])

        # 6) 실제 저장소 README.md 및 docs/architecture.md 위반 0건 단언
        readme_path = ROOT / "README.md"
        arch_path = ROOT / "docs" / "architecture.md"
        self.assertTrue(readme_path.is_file(), "루트 README.md가 필요합니다")
        self.assertTrue(arch_path.is_file(), "docs/architecture.md가 필요합니다")

        readme_violations = _find_readme_hygiene_violations(readme_path.read_text(encoding="utf-8"))
        self.assertEqual(
            readme_violations,
            [],
            "README.md 문서 위생 위반이 발견되었습니다:\n" + "\n".join(readme_violations),
        )

        arch_violations = _find_architecture_ui_leak_violations(
            arch_path.read_text(encoding="utf-8")
        )
        self.assertEqual(
            arch_violations,
            [],
            "docs/architecture.md CSS/픽셀 구현 누수가 발견되었습니다:\n"
            + "\n".join(arch_violations),
        )


if __name__ == "__main__":
    unittest.main()
