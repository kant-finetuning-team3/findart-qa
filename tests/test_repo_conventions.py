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


if __name__ == "__main__":
    unittest.main()
