"""Colab 업로드용 zip 만들기(토큰 없이 노트북 [1] 셀에서 올린다).

사용(PC, 저장소 어디서든): python experimentals/Riddlerio/sft/make_colab_zip.py [출력 경로]
- 기본 출력: ~/Downloads/findart-qa-colab.zip
- .git·data·캐시·.env는 넣지 않는다. data는 Colab에서 scripts/prepare_findart.py가 해시를 확인하며 다시 만든다.
- 브랜치·커밋·커밋 안 한 파일 목록을 COMMIT.txt로 함께 넣어, 어느 코드로 돌렸는지 남긴다.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "findart-qa-colab.zip"
SKIP_DIRS = {".git", "data", "__pycache__", ".ipynb_checkpoints", ".pytest_cache", "build", "dist", ".venv"}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, encoding="utf-8").stdout.strip()


stamp = (f"branch: {git('branch', '--show-current')}\ncommit: {git('rev-parse', 'HEAD')}\n"
         f"uncommitted:\n{git('status', '--porcelain') or '(none)'}\n")
count = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(REPO.rglob("*")):
        rel = path.relative_to(REPO)
        if path.is_dir() or any(p in SKIP_DIRS or p.endswith(".egg-info") for p in rel.parts):
            continue
        if rel.name.startswith(".env") and rel.name != ".env.example":
            continue  # 비밀값은 넣지 않는다
        z.write(path, rel.as_posix())
        count += 1
    z.writestr("COMMIT.txt", stamp)

names = zipfile.ZipFile(OUT).namelist()
assert "scripts/prepare_findart.py" in names and "pyproject.toml" in names
assert not any(n.startswith(("data/", ".git/")) for n in names)
print(f"{OUT} ({count} files, {OUT.stat().st_size / 1e6:.1f} MB)\n{stamp}")
