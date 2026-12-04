"""Build the existing-L4 follow-up notebook, or verify its small result records in WSL."""
import argparse
import base64
import json
import math
import zipfile
import zlib
from pathlib import Path

from build import prompt_hash
from make_notebook import cell
from prepare import HERE, OUT, read, save_bytes_once, save_once, sha
from target_followup import INPUT_SHA, SENTINEL, STAGES


PROGRAM = HERE / "target_followup.py"


def make():
    live = OUT / "resume_after_history2_colab-live.ipynb"
    outputs = [line for c in read(live)["cells"] for o in c.get("outputs", [])
               for line in "".join(o.get("text", [])).splitlines() if line.startswith("SFTV2_WORK ")]
    paths = {Path(line.split()[1]) for line in outputs}
    assert len(paths) == 1
    work = paths.pop()
    assert work.parent == Path("/content") and work.name.startswith("findart-sft-v2-")
    assert sha((OUT / "inputs-v2.zip").read_bytes()) == INPUT_SHA
    program_hash = sha(PROGRAM.read_bytes())
    preflight = f"""from pathlib import Path
from importlib.util import find_spec
import hashlib, subprocess, sys, time
work = Path({str(work)!r})
if find_spec('google.colab') is None or not (work/'inputs-v2.zip').is_file():
    raise RuntimeError('이 실험을 실행한 기존 Colab L4를 선택하세요.')
def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
assert file_hash(work/'inputs-v2.zip') == {INPUT_SHA!r}
driver = work/'target_followup.py'
assert not driver.exists() or file_hash(driver) == {program_hash!r}
print('기존 서버', subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'], text=True).strip())
"""
    run = f"""assert file_hash(driver) == {program_hash!r}
print('기본 SFT 9개 체크포인트의 최종 백업을 기다립니다.', flush=True)
deadline = time.monotonic() + 6*3600
def free_mib():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'], text=True).splitlines()[0])
while not (work/'results.zip').is_file() or free_mib() < 15*1024:
    if time.monotonic() >= deadline:
        raise TimeoutError('같은 L4에서 다시 실행하면 저장된 단계부터 이어집니다.')
    time.sleep(25)
print('기본 실험이 끝나 후속 측정을 시작합니다.', flush=True)
proc = subprocess.Popen([sys.executable,'-u',str(driver),str(work)],stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,text=True,bufsize=1)
try:
    for line in proc.stdout:
        if line.startswith('SFT_TARGET '):
            print('측정 결과 저장', line.split()[1], flush=True)
            print(line.rstrip(), flush=True)
        elif not line.startswith('Loading weights:'):
            print(line.rstrip(), flush=True)
    returncode = proc.wait()
except BaseException:
    proc.terminate()
    proc.wait()
    raise
if returncode:
    raise RuntimeError(f'후속 측정 종료 코드 {{returncode}}')
print('SFT_TARGET_DONE', flush=True)
"""
    nb = dict(nbformat=4, nbformat_minor=4, metadata=read(live)["metadata"], cells=[
        cell("markdown", "# 증강 9개와 교정 모범답안의 학습 전후 확인\n\n기존 L4에서 기본 비교가 끝난 뒤 실행한다. 저장된 어댑터로 같은 질문을 다시 풀고 15개 모범답안의 토큰당 손실을 측정한다. 결과는 개인 실험 기록에 사용한다."),
        cell("code", preflight),
        cell("code", "%%writefile " + str(work / "target_followup.py") + "\n" + PROGRAM.read_text()),
        cell("code", run),
    ])
    dest = OUT / "measure_sft_targets_colab.ipynb"
    if dest.exists():
        previous = read(dest)
        assert [c["source"] for c in nb["cells"]] == [c["source"] for c in previous["cells"]]
    else:
        save_once(dest, nb)
    print(dest)


def collect(notebook):
    with notebook.open("rb") as stream:
        if notebook.suffix != ".ipynb":
            stream.readline(8192)
        nb = json.load(stream)
    source = read(OUT / "measure_sft_targets_colab.ipynb")
    assert [c["source"] for c in nb["cells"]] == [c["source"] for c in source["cells"]]
    expected = read(OUT / "aligned-token-audit.json")
    token_audit = {r["question_id"]: r for r in expected["rows"]}
    with zipfile.ZipFile(OUT / "inputs-v2.zip") as archive:
        pools = json.loads(archive.read("pools.json"))
        config = json.loads(archive.read("config.json"))
        prompts = {r["question_id"]: r for r in json.loads(archive.read("prompts.json"))}
    revised = read(OUT / "restored/arm-comparisons.json")["edited_original_ids"]
    examples = pools["augmented9"]
    observations = read(OUT / "restored/observations.json")
    adapters = {r["stage"] + "-step" + str(r["step"]).zfill(2): r["weight_sha256"]
                for r in observations["checkpoint"]}
    p0_refs = {r["question_id"]: r["answer_sha256"] for r in read(OUT / "cache-index.json")
               if r["stage"] == "p0" and r["question_id"] in examples}
    program_hash = sha(PROGRAM.read_bytes())
    out = OUT / "target-followup"
    out.mkdir(exist_ok=True)
    seen = set()
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            for line in "".join(o.get("text", [])).splitlines():
                if not line.startswith("SFT_TARGET "):
                    continue
                _, stage, expected_hash, packed = line.split(" ", 3)
                raw = zlib.decompress(base64.b64decode(packed, validate=True))
                assert sha(raw) == expected_hash
                r = json.loads(raw)
                assert stage in STAGES and r["stage"] == stage and r["input_sha256"] == INPUT_SHA
                assert r["program_sha256"] == program_hash and r["teacher_policy_sha256"] == expected["teacher_policy_sha256"]
                assert stage == "p0" or stage in adapters
                assert r["adapter_sha256"] == adapters.get(stage) and r["device"] == config["runtime"]["gpu"]
                assert r["model"] == config["model"] and r["revision"] == config["revision"]
                assert r["versions"] == {**config["runtime"]["versions"], "peft": "0.22.0"}
                prior = read(OUT / "restored" / (stage + ".predictions.json"))
                sentinel = next(a for a in prior if a["question_id"] == SENTINEL)
                assert r["sentinel"]["answer_sha256"] == sentinel["answer_sha256"]
                assert set(x["question_id"] for x in r["gold"]) == set(examples + revised) and len(r["gold"]) == 15
                for x in r["gold"]:
                    oracle = token_audit[x["question_id"]]
                    assert x["teacher_sha256"] == oracle["teacher_sha256"] and x["n_tokens"] == oracle["supervised"]
                    assert math.isfinite(x["mean_nll"]) and x["mean_nll"] >= 0
                assert [a["question_id"] for a in r["predictions"]] == examples
                for a in [r["sentinel"], *r["predictions"]]:
                    prompt = prompts[a["question_id"]]
                    assert sha(a["answer"].encode()) == a["answer_sha256"] and a["prompt_sha256"] == prompt_hash(prompt["messages"])
                    assert a["document_id"] == prompt["document_id"]
                if stage == "p0":
                    assert r["original_replay"] == {a["question_id"]: a["answer_sha256"] == p0_refs[a["question_id"]]
                                                   for a in r["predictions"]}
                save_bytes_once(out / "colab-originals" / (stage + ".json"), raw)
                save_once(out / (stage + ".json"), r)
                seen.add(stage)
    print("WSL verified", len(seen), "/", len(STAGES), sorted(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="saved output notebook or its VS Code notebook backup")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    else:
        make()
