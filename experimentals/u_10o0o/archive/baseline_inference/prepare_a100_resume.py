"""Build a private, self-contained A100 continuation notebook from an init Test ZIP."""

import argparse
import base64
import hashlib
import inspect
import json
import re
import tempfile
import textwrap
from pathlib import Path
from zipfile import ZipFile


def restore_checkpoint(encoded, expected_sha, output_root, source_id):
    import base64
    import hashlib
    from io import BytesIO
    import json
    import os
    from tempfile import NamedTemporaryFile
    from zipfile import ZipFile

    data = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("전달된 L4 ZIP의 SHA-256이 다릅니다.")
    root = output_root / source_id
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("ZIP에 같은 경로가 두 번 있습니다.")
        settings_name = f"{source_id}/run_settings.json"
        settings = json.loads(archive.read(settings_name))
        if settings["run"] != source_id or settings["gpu"] != "NVIDIA L4":
            raise ValueError("L4 원본 설정을 확인하세요.")
        row_names = [
            f"rows/{qid}.json"
            for qid in settings["question_ids"]
            if f"{source_id}/rows/{qid}.json" in archive.NameToInfo
        ]
        if not row_names:
            raise ValueError("ZIP에 성공 문항이 없습니다.")
        for relative in ["run_settings.json", *row_names]:
            if relative != "run_settings.json" and not relative[5:-5].isdigit():
                raise ValueError("문항 ID 형식이 다릅니다.")
            payload = archive.read(f"{source_id}/{relative}")
            dest = root / relative
            if dest.exists():
                if dest.read_bytes() != payload:
                    raise ValueError(f"런타임의 L4 원본과 백업이 다릅니다. {relative}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                temp.write(payload)
            try:
                os.link(temp.name, dest)
            finally:
                os.unlink(temp.name)
    print(f"복구 완료 | L4 ZIP 성공 행 {len(row_names)}개", flush=True)
    return settings


def import_l4_answers(parent, child, output_root, saved_row, canonical, replace_text):
    from hashlib import sha256

    original = dict(parent)
    source_id = original.pop("run")
    if (
        source_id
        != "baseline_a_test_" + sha256(canonical(original).encode()).hexdigest()[:16]
    ):
        raise ValueError("L4 원본의 실행 ID와 설정 해시가 다릅니다.")
    if child["resumed_from"] != source_id or "A100" not in child["gpu"]:
        raise ValueError("L4에서 A100으로 잇는 init 실행을 확인하세요.")
    execution_fields = {"run", "resumed_from", "versions", "gpu"}
    for field in sorted((set(parent) | set(child)) - execution_fields):
        if field not in parent or field not in child or parent[field] != child[field]:
            raise ValueError(f"L4와 A100의 생성 조건이 다릅니다. {field}")

    destination = output_root / child["run"]
    inherited = 0
    existing_a100 = 0
    first_missing = None
    for qid in child["question_ids"]:
        old = saved_row(parent, qid)
        current = saved_row(child, qid)
        if current and current["status"] == "ok":
            if current["source_run"] == source_id:
                if (
                    not old
                    or current["answer_sha256"] != old["answer_sha256"]
                    or old["status"] != "ok"
                ):
                    raise ValueError(f"L4 원본과 재사용한 답변이 다릅니다. {qid}")
                inherited += 1
            elif current["source_run"] == child["run"]:
                existing_a100 += 1
            else:
                raise ValueError(f"답변의 출처를 확인하세요. {qid}")
        elif old and old["status"] == "ok":
            if old["seed"] != parent["generation"]["seed_base"] + qid:
                raise ValueError(f"L4 문항 시드가 다릅니다. {qid}")
            row = dict(
                old, run=child["run"], source_run=source_id, source_gpu=parent["gpu"]
            )
            replace_text(destination / "rows" / f"{qid}.json", canonical(row) + "\n")
            inherited += 1
        elif first_missing is None:
            first_missing = qid
    replace_text(destination / "l4_run_settings.json", canonical(parent) + "\n")
    remaining = len(child["question_ids"]) - inherited - existing_a100
    print(
        f"A100 재개 | L4 성공 {inherited} | 기존 A100 성공 {existing_a100} | "
        f"남은 문항 {remaining} | 첫 미완료 ID {first_missing}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="L4 init Test의 문항별 응답을 포함한 ZIP"
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    nb = json.loads((here / "baseline.ipynb").read_bytes())
    payload = args.checkpoint.read_bytes()
    with ZipFile(args.checkpoint) as archive:
        settings_files = [
            p
            for p in archive.namelist()
            if re.fullmatch(r"baseline_a_test_[0-9a-f]{16}/run_settings\.json", p)
        ]
        if len(settings_files) != 1 or archive.testzip() is not None:
            raise ValueError("하나의 온전한 L4 init Test ZIP을 지정하세요.")
        parent = json.loads(archive.read(settings_files[0]))
        source_id = settings_files[0].split("/")[0]
        if (
            parent["run"] != source_id
            or parent["gpu"] != "NVIDIA L4"
            or parent["split"] != "test"
        ):
            raise ValueError("L4 init Test 실행의 ZIP이 필요합니다.")
    cells = {c["id"]: c for c in nb["cells"]}
    for c in cells.values():
        if c["cell_type"] == "code":
            c.update(execution_count=None, outputs=[])
        c["metadata"] = {}
    nb["metadata"]["colab"] = {"gpuType": "A100"}
    nb["metadata"]["kernelspec"] = {
        "name": "python3",
        "language": "python",
        "display_name": "Python 3 (ipykernel)",
    }

    def get(key):
        return "".join(cells[key]["source"])

    def put(key, source):
        cells[key]["source"] = source.splitlines(keepends=True)

    def replace(key, before, after):
        source = get(key)
        if source.count(before) != 1:
            raise ValueError(f"원본 baseline 노트북의 {key} 셀을 확인하세요.")
        put(key, source.replace(before, after))

    put(
        "intro",
        "# FinDart 공통 Test · L4에서 A100으로 재개\n\nA100 커널에서 모두 실행한다. 포함된 L4 백업에서 성공 답변을 확인하고 누락된 문항만 생성한다. 결과 ZIP에는 답변별 생성 GPU와 양쪽 실행 설정이 들어간다.",
    )
    put("install-help", "## 1. A100 확인과 패키지 설치")
    put("install", get("install").replace("L4", "A100"))
    put("settings-help", "## 2. L4 init 설정과 체크포인트 복원")
    put("model-help", "## 4. 고정 리비전의 4비트 모델을 A100에 로드")
    put(
        "export-help",
        "## 6. 결과 내보내기\n\n마지막 셀은 L4와 A100 응답을 문항 순서로 모아 채점용 JSONL과 복구 ZIP을 만든다.",
    )
    encoded = base64.b64encode(payload).decode("ascii")
    literals = "\n".join(f"    {part!r}" for part in textwrap.wrap(encoded, 4096))
    restore = (
        inspect.getsource(restore_checkpoint)
        + f"\nsource_run_id = {source_id!r}\n"
        + f"l4_settings = restore_checkpoint((\n{literals}\n), {hashlib.sha256(payload).hexdigest()!r}, output_root, source_run_id)"
    )
    restore_cell = dict(
        cell_type="code",
        id="restore-l4",
        metadata={"jupyter": {"source_hidden": True}},
        source=restore.splitlines(keepends=True),
        execution_count=None,
        outputs=[],
    )
    nb["cells"].insert(nb["cells"].index(cells["stage"]), restore_cell)

    put(
        "stage",
        get("stage")
        + '\nif FINAL_BASELINE_FILE is not None:\n    raise ValueError("이 재개 노트북은 원본 init용입니다.")\nsample_metadata["resumed_from"] = source_run_id\n',
    )
    replace(
        "checkpoints",
        '    if row["status"] == "over_budget":',
        '    row.update(source_gpu=run["gpu"], source_run=run_id)\n    if row["status"] == "over_budget":',
    )
    put(
        "checkpoints",
        get("checkpoints")
        + "\n\n"
        + inspect.getsource(import_l4_answers)
        + '\nimport_l4_answers(l4_settings, runs["init"], output_root, saved_row, canonical, replace_text)\n',
    )
    replace(
        "export",
        '    if split == "dev":',
        '    files_to_zip.append(run_dir / "l4_run_settings.json")\n    if split == "dev":',
    )
    output = here.parents[3] / "data" / "experiments" / "a100_resume"
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="session-", dir=output))
    target = folder / "a100_resume.ipynb"
    target.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(target)


if __name__ == "__main__":
    main()
