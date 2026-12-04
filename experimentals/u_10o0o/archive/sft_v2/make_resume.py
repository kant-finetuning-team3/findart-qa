"""Build a restart notebook from the checked Colab snapshot taken after history-2."""
import argparse
import base64
import json
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

from make_notebook import PHASES, cell
from prepare import OUT, read, save_once, sha
from restore import KINDS, copy_verified

ARCHIVE = OUT / "through-history-2.zip"
RESUME = OUT / "resume_after_history2_colab.ipynb"
COMPLETED = ["base-gold", "history-1", "history-2"]
FILES = {"progress.sqlite", *(kind + ".jsonl" for kind in KINDS)}
OLD_WORK = "findart-sft-v2-22496784271f"


def receive(notebook):
    """Reassemble the Colab bytes, checking every offset and both archive digests."""
    blocks = {}
    header = footer = None
    for item in read(notebook)["cells"]:
        for output in item.get("outputs", []):
            if output.get("output_type") == "error":
                raise ValueError(output.get("evalue"))
            for line in "".join(output.get("text", [])).splitlines():
                fields = line.split(maxsplit=4)
                if not fields:
                    continue
                if fields[0] == "SFTV2_PAUSE_ARCHIVE":
                    _, name, size, digest, _ = fields
                    if name != ARCHIVE.name:
                        raise ValueError(name)
                    header = (int(size), digest)
                elif fields[0] == "SFTV2_PAUSE_CHUNK":
                    _, offset, digest, payload = fields
                    part = base64.b64decode(payload, validate=True)
                    if sha(part) != digest or blocks.setdefault(int(offset), part) != part:
                        raise ValueError(f"Chunk mismatch at {offset}")
                elif fields[0] == "SFTV2_PAUSE_DONE":
                    footer = fields[1]
    raw = bytearray()
    for offset, part in sorted(blocks.items()):
        if offset != len(raw):
            raise ValueError(f"Missing archive bytes at {len(raw)}")
        raw.extend(part)
    if header != (len(raw), sha(raw)) or footer != sha(raw):
        raise ValueError("Colab archive is incomplete")
    if ARCHIVE.exists():
        if ARCHIVE.read_bytes() != raw:
            raise ValueError("Existing pause archive differs")
    else:
        with ARCHIVE.with_suffix(".partial").open("wb") as stream:
            stream.write(raw)
        ARCHIVE.with_suffix(".partial").replace(ARCHIVE)


def verify_archive(path):
    """Validate the native SQLite checkpoint and its full set of exported observations."""
    restored = copy_verified(path)
    if set(read(restored / "verified-manifest.json")) != FILES:
        raise ValueError("Unexpected members in the pre-training snapshot")
    with sqlite3.connect((restored / "progress.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        rows = db.execute("SELECT kind, value FROM results ORDER BY kind,stage,q").fetchall()
    grouped = {kind: [] for kind in KINDS}
    for kind, value in rows:
        grouped[kind].append(json.loads(value))
    for kind, values in grouped.items():
        exported = [json.loads(s) for s in (restored / (kind + ".jsonl")).read_text().splitlines()]
        if values != exported:
            raise ValueError(f"SQLite and exported {kind} differ")
    if sorted(r["stage"] for r in grouped["runtime"]) != sorted(COMPLETED):
        raise ValueError("Snapshot does not end at the requested phase")
    if grouped["loss"] or grouped["checkpoint"]:
        raise ValueError("Found an unexpected new training step")
    if {r["stage"] for r in grouped["reuse"] if all(r["matches"].values())} != {"p0", "history-e1", "history-e2"}:
        raise ValueError("Historical replay verification incomplete")
    counts = dict(Counter(r["stage"] for r in grouped["prediction"]))
    if counts != {"p0": 49, "history-e1": 139, "history-e2": 139}:
        raise ValueError(f"Freshly generated predictions incomplete: {counts}")
    if Counter(r["stage"] for r in grouped["gold"]) != {"p0": 46, "history-e1": 46, "history-e2": 46}:
        raise ValueError("Gold likelihood panel incomplete")
    return counts


RESTORE_CELL = '''import sqlite3
import tempfile
backup = base64.b64decode(BACKUP_DATA, validate=True)
assert hashlib.sha256(backup).hexdigest() == BACKUP_SHA, "중간 백업 해시 불일치"
with tempfile.TemporaryDirectory(dir=work) as temp_folder:
    staged = Path(temp_folder)/'results'
    staged.mkdir()
    with zipfile.ZipFile(io.BytesIO(backup)) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        expected = {'progress.sqlite', 'prediction.jsonl', 'gold.jsonl', 'loss.jsonl', 'checkpoint.jsonl', 'runtime.jsonl', 'reuse.jsonl'}
        assert set(manifest) == expected and set(archive.namelist()) == expected | {'manifest.json'}
        for name, signature in manifest.items():
            data = archive.read(name)
            assert hashlib.sha256(data).hexdigest() == signature, name
            (staged/name).write_bytes(data)
    target = work/'results'
    if target.exists():
        assert (target/'progress.sqlite').is_file(), "기존 결과 디렉터리의 상태를 확인하세요."
        with sqlite3.connect((target/'progress.sqlite').as_uri()+'?mode=ro',uri=True) as local:
            assert local.execute('PRAGMA integrity_check').fetchone() == ('ok',)
            local.execute('ATTACH DATABASE ? AS frozen', ((staged/'progress.sqlite').as_uri()+'?mode=ro',))
            missing = local.execute('SELECT COUNT(*) FROM (SELECT kind,stage,q,value FROM frozen.results EXCEPT SELECT kind,stage,q,value FROM main.results)').fetchone()[0]
            assert missing == 0, "기존 결과와 재부팅 전 원장 불일치"
    else:
        staged.rename(target)
print('재부팅 전 원장 검증 완료. 다음 새 학습은 original47입니다.')
'''


def build():
    counts = verify_archive(ARCHIVE)
    raw = ARCHIVE.read_bytes()
    signature = sha(raw)
    original = read(OUT / "run_comparison_colab.ipynb")
    cells = original["cells"]
    first = "".join(cells[1]["source"])
    if first.count(repr(OLD_WORK)) != 1:
        raise ValueError("Unexpected original Colab binding")
    new_work = OLD_WORK + "-resume-" + signature[:12]
    first = first.replace(repr(OLD_WORK), repr(new_work))
    restore = RESTORE_CELL.replace("BACKUP_DATA", repr(base64.b64encode(raw).decode())).replace("BACKUP_SHA", repr(signature))
    new = [cell("markdown", "# 재부팅 후 SFT 이어서 실행\n\n기존 2에폭 평가까지의 원장을 WSL 백업에서 복원한다. 사용 가능한 팀 설정의 Colab L4에 연결한 뒤 실행한다. 첫 새 학습은 47개 원문 대조군이다."),
           cell("code", first), cell("markdown", "## 중간 백업 검증과 복원"), cell("code", restore),
           cell("markdown", "".join(cells[2]["source"])), cell("code", "".join(cells[3]["source"]))]
    next_index = next(i for i, c in enumerate(cells) if "".join(c["source"]).strip() == "phase('original47')")
    for old in cells[next_index-1:]:
        new.append(cell(old["cell_type"], "".join(old["source"])))
    for i, c in enumerate(new):
        c["id"] = f"sftv2-resume-{i:02d}"
    save_once(RESUME, dict(cells=new, metadata=original["metadata"], nbformat=4, nbformat_minor=5))
    save_once(OUT / "restart-state.json", dict(through="history-2", next="original47",
              completed=COMPLETED, remaining=PHASES[len(COMPLETED):], remote_directory="/content/"+new_work,
              verified_archive=ARCHIVE.name, archive_sha256=signature, archive_bytes=len(raw),
              fresh_predictions=counts, new_optimizer_steps=0, notebook=RESUME.name, notebook_sha256=sha(RESUME.read_bytes())))
    print(RESUME, signature, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executed-pause-notebook", type=Path)
    args = parser.parse_args()
    if args.executed_pause_notebook:
        receive(args.executed_pause_notebook)
    build()
