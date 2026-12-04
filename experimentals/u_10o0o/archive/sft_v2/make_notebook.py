"""Generate an input-embedded Colab notebook from the verified WSL package."""
import base64
import json
import zipfile
from pathlib import Path
from prepare import HERE, OUT, read, sha


PHASES = ["base-gold","history-1","history-2","original47","corrected47","corrected56","expanded180","low180","base-all","scope47"]
TITLES = ["학습 전 Train 자유 생성과 모범답안 손실","저장된 1에폭 어댑터 재검증","저장된 2에폭 어댑터 재검증",
          "47개 기본 모범답안 대조군","같은 47개에서 모범답안만 수정","검증한 증강 9개 추가","원문을 포함한 180개로 확장","같은 180개에서 학습률을 절반으로 변경","P0의 나머지 일반·진단·추가 원문 측정","질문 범위를 우선한 47개 모범답안 비교"]


def cell(kind, source):
    common=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=="code":common.update(execution_count=None, outputs=[])
    return common


def main():
    package=OUT/"inputs-v2.zip"
    index=OUT/"cache-index.json"
    program=HERE/"colab_run.py"
    input_hash=sha(package.read_bytes())
    assert read(OUT/"input-manifest.json")["sha256"]==input_hash
    tracked=[package,index,program,HERE/"key-aligned.tsv"]
    import io
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for p in tracked:z.writestr(zipfile.ZipInfo(p.name,(1980,1,1,0,0,0)),p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    raw=buf.getvalue()
    start = """from pathlib import Path
from importlib.util import find_spec
from importlib import metadata
import hashlib, base64, json, zipfile, io, subprocess, sys, os
if not Path('/content').is_dir() or find_spec('google.colab') is None:
    raise RuntimeError('기존 Colab GPU 커널을 선택하세요.')
work = Path('/content') / 'findart-sft-v2-PACK_ID'
work.mkdir(exist_ok=True)
blob = base64.b64decode(PAYLOAD)
assert hashlib.sha256(blob).hexdigest() == 'BUNDLE_SHA'
with zipfile.ZipFile(io.BytesIO(blob)) as pack:
    for n in ('inputs-v2.zip','cache-index.json','colab_run.py','key-aligned.tsv'):
        b = pack.read(n)
        p = work/n
        if p.is_file() and p.read_bytes() != b: raise RuntimeError('실행 파일 불일치 ' + n)
        if not p.exists(): p.write_bytes(b)
gpu = subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,memory.total','--format=csv,noheader'],text=True,capture_output=True,check=True).stdout.strip()
print('SFTV2_WORK',work,'GPU',gpu, 'existing old adapter',Path('/content/findart-sft-20261203T081044118517Z/adapter-epoch1/adapter_model.safetensors').is_file(),'old ZIP',Path('/content/findart-sft-20261203T081044118517Z.zip').is_file())
"""
    start=start.replace("PACK_ID",sha(raw)[:12]).replace("BUNDLE_SHA",sha(raw)).replace("PAYLOAD",repr(base64.b64encode(raw).decode()))
    env = """with zipfile.ZipFile(work/'inputs-v2.zip') as inputs:
    reference=json.loads(inputs.read('config.json'))['runtime']['versions']
expected={k:v for k,v in reference.items() if k!='torch'} | {'peft':'0.22.0'}
def installed(name):
    try: return metadata.version(name)
    except metadata.PackageNotFoundError: return None
if installed('torch') != reference['torch']:
    raise RuntimeError(f"팀 재현 기준 torch {reference['torch']}, 현재 {installed('torch')}")
if any(installed(k)!=v for k,v in expected.items()):
    subprocess.run([sys.executable,'-m','pip','install',*[f'{k}=={v}' for k,v in expected.items()]],check=True)
def phase(name):
    print('SFTV2_PHASE',name,flush=True)
    proc=subprocess.Popen([sys.executable,'-u',str(work/'colab_run.py'),str(work),name],
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        for line in proc.stdout:
            if not line.startswith('Loading weights:'): print(line.rstrip(),flush=True)
        status=proc.wait()
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    if status:raise RuntimeError(f'{name} 종료 코드 {status}. 완료된 응답과 체크포인트는 같은 작업 폴더에서 재사용됩니다.')
def replay(name,number):
    old=Path('/content/findart-sft-20261203T081044118517Z')
    adapter='adapter-epoch'+str(number)
    if (old/adapter/'adapter_model.safetensors').exists() or old.with_suffix('.zip').is_file() or (Path('/content')/adapter/'adapter_model.safetensors').exists():
        phase(name)
    else:
        print('SFTV2_NEEDS_LEGACY_ZIP',name,old.with_suffix('.zip'))
"""
    pack = """from hashlib import file_digest
results=work/'results'
def filehash(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
files=sorted(p for p in results.rglob('*') if p.is_file() and not any('-tmp-' in a for a in p.parts) and not p.name.endswith('.tmp'))
manifest={str(p.relative_to(results)):filehash(p) for p in files}
archive=work/'results.zip'
tmp=work/'results.zip.partial'
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for p in files:z.write(p,p.relative_to(results).as_posix())
    z.writestr('manifest.json',json.dumps(manifest))
tmp.replace(archive)
print('SFTV2_BACKUP',archive,archive.stat().st_size,filehash(archive))
"""
    cells=[cell("markdown","# FinDart P0 모범답안 재현과 SFT 비교\n\n첫 셀은 입력 복원과 장치 확인이다. 경민님 P0 설정과 기존 L4를 사용한다. 모델을 실행할 때 같은 L4의 다른 작업이 끝났는지 확인한다."),
           cell("code",start),cell("markdown","## 팀 패키지 및 실행 준비"),cell("code",env)]
    for name,title in zip(PHASES,TITLES):
        cells.append(cell("markdown","## "+title))
        code=(f"replay('{name}',{name[-1]})" if name.startswith("history") else f"phase('{name}')")
        cells.append(cell("code",code))
    cells += [cell("markdown","## WSL 백업용 결과와 어댑터 묶기"),cell("code",pack)]
    nb=dict(cells=cells,metadata={"kernelspec":dict(name="python3",language="python",display_name="Python 3"),"language_info":{"name":"python"}},
            nbformat=4,nbformat_minor=5)
    for i,c in enumerate(cells):c["id"]=f"sftv2-{i:02d}"
    path=OUT/"run_comparison_colab.ipynb"
    if path.exists():
        prior=json.loads(path.read_text())
        if prior["cells"]!=cells and any(c.get("outputs") or c.get("execution_count") for c in prior["cells"]):
            raise FileExistsError("실행 결과가 있는 노트북을 덮어쓸 수 없습니다.")
        if all(a["source"]==b["source"] for a,b in zip(prior["cells"],cells)) and len(prior["cells"])==len(cells):
            print(path,work_name(raw));return
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n")
    print(path,work_name(raw))


def work_name(raw):
    return "/content/findart-sft-v2-"+sha(raw)[:12]


if __name__=="__main__":
    main()
