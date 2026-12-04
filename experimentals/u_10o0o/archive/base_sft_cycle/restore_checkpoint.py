"""Restore a stage-one notebook checkpoint into a new or identical local run."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import zlib


def restore_checkpoint(notebook, destination, label="final"):
    cells = json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"]
    cell_id = {"partial": "partial", "final": "resume"}[label]
    lines = []
    for cell in cells:
        if cell.get("id") != cell_id:
            continue
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream" and output.get("name") == "stdout":
                lines.extend("".join(output["text"]).splitlines())
    matching = [line.split() for line in lines if line.startswith(f"CYCLE_SNAPSHOT {label} ")]
    if len(matching) != 1 or len(matching[0]) != 4:
        raise ValueError(f"Expected one complete {label} snapshot. Save the executed notebook first.")
    _, _, checksum, data = matching[0]
    raw = zlib.decompress(base64.b64decode(data, validate=True))
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Notebook checkpoint checksum mismatch")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "cycle.sqlite3"
    with TemporaryDirectory(dir=destination) as scratch:
        temp = Path(scratch) / "checkpoint.sqlite3"
        temp.write_bytes(raw)
        db = sqlite3.connect(temp.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("SQLite checkpoint integrity check failed")
            manifest = json.loads(db.execute("SELECT settings FROM run WHERE id=1").fetchone()[0])
            if manifest["run"] != destination.name:
                raise ValueError(f"The destination folder must end with {manifest['run']}")
            count = db.execute("SELECT count(*) FROM predictions").fetchone()[0]
        finally:
            db.close()
        try:
            os.link(temp, target)
        except FileExistsError:
            if target.read_bytes() != raw:
                raise FileExistsError(f"Preserving existing {target}. Choose another parent directory.") from None
    return {"checkpoint": label, "completed": count, "sha256": checksum, "gpu": manifest["backend"]["gpu"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--checkpoint", choices=["partial", "final"], default="final")
    args = parser.parse_args()
    print(json.dumps(restore_checkpoint(args.notebook, args.destination.resolve(), args.checkpoint), ensure_ascii=False))
