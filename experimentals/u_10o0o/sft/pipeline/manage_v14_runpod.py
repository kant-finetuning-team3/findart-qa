"""로컬 ~/.runpod 인증정보를 사용해 v14 RunPod 인스턴스를 생성·업로드·모니터링·회수하는 관리 도구."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.request

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
V14_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v14_rag_postthink"
BUNDLE_PATH = V14_OUT_DIR / "runpod_v14_rag_postthink_bundle.zip"
RP_DIR = Path.home() / ".runpod"
API_KEY_PATH = RP_DIR / "api_key"
SSH_INFO_PATH = RP_DIR / "v14_ssh.json"
SSH_PRIV_KEY = Path.home() / ".ssh/id_ed25519"
SSH_PUB_KEY = Path.home() / ".ssh/id_ed25519.pub"

# 예산($5) 대비 처리량·VRAM(>=48GB/GPU) 효율 순서의 후보 GPU 목록
DEFAULT_GPU_CANDIDATES = [
    ("NVIDIA L40S", 2, 2.35),
    ("NVIDIA A100-SXM4-80GB", 1, 2.85),
    ("NVIDIA L40S", 1, 4.20),
    ("NVIDIA A40", 1, 4.50),
]


def _read_api_key() -> str:
    """홈 디렉터리(~/.runpod/api_key)에서 RunPod API 키를 안전하게 읽는다."""
    if not API_KEY_PATH.is_file():
        raise FileNotFoundError(f"RunPod API 키 파일이 없습니다: {API_KEY_PATH}")
    key = API_KEY_PATH.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("RunPod API 키가 비어 있습니다.")
    return key


def _gql(query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    """RunPod GraphQL 엔드포인트를 호출하고 응답 데이터를 반환한다."""
    api_key = _read_api_key()
    payload: dict[str, Any] = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "findart-v14/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if body.get("errors"):
        raise RuntimeError(f"GraphQL 오류: {body['errors']}")
    return body["data"]


def _wait_for_ssh(pod_id: str, timeout_sec: int = 420) -> dict[str, Any]:
    """생성된 Pod의 공인 TCP 22번 SSH 포트 매핑이 활성화될 때까지 대기한다."""
    q = """
    query($podId: String!) {
      pod(input: {podId: $podId}) {
        id name desiredStatus costPerHr gpuCount
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        pod = _gql(q, {"podId": pod_id}).get("pod") or {}
        rt = pod.get("runtime") or {}
        for p in rt.get("ports") or []:
            if p.get("privatePort") == 22 and p.get("isIpPublic") and p.get("ip"):
                return {
                    "pod_id": pod_id,
                    "ip": p["ip"],
                    "port": int(p["publicPort"]),
                    "cost_per_hr": pod.get("costPerHr"),
                    "gpu_count": pod.get("gpuCount"),
                }
        print(
            f"  [대기] Pod={pod_id} 상태={pod.get('desiredStatus')} SSH 포트 할당 대기 중...",
            flush=True,
        )
        time.sleep(8)
    raise TimeoutError(f"Pod {pod_id} SSH 포트 활성화 시간 초과 ({timeout_sec}초)")


def _ssh_cmd(info: dict[str, Any], remote_cmd: str) -> subprocess.CompletedProcess[str]:
    """저장된 SSH 연결 정보로 원격 명령을 실행한다."""
    cmd = [
        "ssh",
        "-i",
        str(SSH_PRIV_KEY),
        "-p",
        str(info["port"]),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=15",
        f"root@{info['ip']}",
        remote_cmd,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def cmd_launch(args: argparse.Namespace) -> None:
    """예산 보호 한도 내에서 최적 GPU Pod를 생성하고 v14 번들을 업로드·실행한다."""
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"업로드할 v14 번들이 없습니다: {BUNDLE_PATH}")
    if not SSH_PUB_KEY.is_file():
        raise FileNotFoundError(f"SSH 공개키 파일이 없습니다: {SSH_PUB_KEY}")

    me = _gql("query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus } } }")["myself"]
    balance = float(me["clientBalance"])
    print(f"[계정 확인] 현재 잔액=${balance:.4f} | 활성 Pod={me['pods']}", flush=True)
    if me["pods"]:
        raise RuntimeError(f"이미 존재하는 Pod가 있습니다. 중복 과금 방지를 위해 중단합니다: {me['pods']}")

    api_key = _read_api_key()
    pub_key = SSH_PUB_KEY.read_text(encoding="utf-8").strip()

    deploy_mut = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name imageName costPerHr gpuCount desiredStatus
      }
    }
    """

    deployed = None
    chosen_max_hours = 2.5
    for gpu_id, gpu_cnt, max_hrs in DEFAULT_GPU_CANDIDATES:
        print(f"[배치 시도] {gpu_cnt}x {gpu_id} (워치독={max_hrs}h)...", flush=True)
        inp = {
            "cloudType": "ALL",
            "gpuCount": gpu_cnt,
            "volumeInGb": 45,
            "containerDiskInGb": 40,
            "minVcpuCount": 4,
            "minMemoryInGb": 32,
            "gpuTypeId": gpu_id,
            "name": "findart-v14-rag-postthink",
            "imageName": args.image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "startSsh": True,
            "env": [
                {"key": "PUBLIC_KEY", "value": pub_key},
                {"key": "RUNPOD_API_KEY", "value": api_key},
            ],
        }
        try:
            res = _gql(deploy_mut, {"input": inp})["podFindAndDeployOnDemand"]
            if res and res.get("id"):
                deployed = res
                # 실시간 시간당 단가 기준으로 잔액의 84%(최대 $4.20)를 절대 넘지 않도록 워치독 시간을 재계산한다.
                cost_hr = float(res.get("costPerHr") or 1.5)
                safe_cap = min(balance * 0.84, 4.20)
                chosen_max_hours = round(min(max_hrs, safe_cap / max(cost_hr, 0.2)), 2)
                print(
                    f"[배치 성공] Pod={res['id']} | {res['gpuCount']}x {gpu_id} | "
                    f"단가=${cost_hr:.2f}/hr | 하드 워치독={chosen_max_hours}h (최대 ${cost_hr * chosen_max_hours:.2f})",
                    flush=True,
                )
                break
        except Exception as exc:
            print(f"  [재고 없음/건너뜀] {gpu_cnt}x {gpu_id}: {exc}", flush=True)

    if not deployed:
        raise RuntimeError("가용한 48GB+ GPU 호스트를 찾지 못했습니다.")

    pod_id = deployed["id"]
    ssh_info = _wait_for_ssh(pod_id)
    ssh_info["max_hours"] = chosen_max_hours
    SSH_INFO_PATH.write_text(json.dumps(ssh_info, indent=2), encoding="utf-8")
    print(f"[SSH 연결 정보 저장] {SSH_INFO_PATH}: {ssh_info['ip']}:{ssh_info['port']}", flush=True)

    # SSH 데몬 응답 대기
    for attempt in range(1, 25):
        probe = _ssh_cmd(ssh_info, "echo SSH_READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
        if probe.returncode == 0 and "SSH_READY" in probe.stdout:
            print(f"[SSH 준비 완료]\n{probe.stdout.strip()}", flush=True)
            break
        time.sleep(5)
    else:
        raise RuntimeError("SSH 데몬 접속 확인에 실패했습니다.")

    # 번들 SCP 업로드
    scp_cmd = [
        "scp",
        "-i",
        str(SSH_PRIV_KEY),
        "-P",
        str(ssh_info["port"]),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        str(BUNDLE_PATH),
        f"root@{ssh_info['ip']}:/workspace/runpod_v14_rag_postthink_bundle.zip",
    ]
    subprocess.run(scp_cmd, check=True)
    print("[업로드 완료] /workspace/runpod_v14_rag_postthink_bundle.zip", flush=True)

    # 원격 번들 해제 및 런처 백그라운드 기동
    start_script = (
        "mkdir -p /workspace/findart-qa && "
        "python3 -m zipfile -e /workspace/runpod_v14_rag_postthink_bundle.zip /workspace/findart-qa && "
        f"RUNPOD_POD_ID='{pod_id}' MAX_HOURS='{chosen_max_hours}' POD_FINISH_ACTION='stop' "
        "bash /workspace/findart-qa/experimentals/u_10o0o/sft/pipeline/runpod_v14_launcher.sh"
    )
    launch_res = _ssh_cmd(ssh_info, start_script)
    print(launch_res.stdout)
    if launch_res.returncode != 0:
        print(launch_res.stderr, file=sys.stderr)
        raise RuntimeError("원격 런처 기동 실패")


def cmd_status(_args: argparse.Namespace) -> None:
    """현재 계정 잔액, Pod 상태 및 원격 실행 로그 최근 줄을 조회한다."""
    me = _gql(
        "query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr runtime { uptimeInSeconds } } } }"
    )["myself"]
    print(json.dumps(me, ensure_ascii=False, indent=2))
    if SSH_INFO_PATH.is_file() and me.get("pods"):
        info = json.loads(SSH_INFO_PATH.read_text(encoding="utf-8"))
        res = _ssh_cmd(
            info,
            "tail -n 35 /workspace/v14_rag_postthink.log 2>/dev/null || true; "
            "ls -lh /workspace/v14_*.zip /workspace/v14_rag_postthink_DONE.txt 2>/dev/null || true",
        )
        if res.stdout.strip():
            print("\n--- 원격 로그 최근 35줄 ---\n" + res.stdout.strip())


def cmd_fetch(_args: argparse.Namespace) -> None:
    """원격 Pod의 완료 ZIP 산출물을 로컬 data/experiments 디렉터리로 회수한다."""
    info = json.loads(SSH_INFO_PATH.read_text(encoding="utf-8"))
    V14_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname in (
        "v14_rag_postthink.log",
        "v14_rag_postthink_DONE.txt",
        "v14_dev_predictions.zip",
        "v14_sealed_eval.zip",
        "v14_winner_adapters.zip",
    ):
        subprocess.run(
            [
                "scp",
                "-i",
                str(SSH_PRIV_KEY),
                "-P",
                str(info["port"]),
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                f"root@{info['ip']}:/workspace/{fname}",
                str(V14_OUT_DIR / fname),
            ],
            check=False,
        )
    print(f"[회수 완료] 저장 경로: {V14_OUT_DIR}")


def cmd_stop(args: argparse.Namespace) -> None:
    """지정하거나 저장된 Pod를 즉시 정지(또는 삭제)한다."""
    pod_id = args.pod_id
    if not pod_id and SSH_INFO_PATH.is_file():
        pod_id = json.loads(SSH_INFO_PATH.read_text(encoding="utf-8"))["pod_id"]
    if not pod_id:
        raise ValueError("정지할 pod_id를 찾을 수 없습니다.")
    if args.terminate:
        res = _gql(
            "mutation($id: String!) { podTerminate(input: {podId: $id}) }",
            {"id": pod_id},
        )
    else:
        res = _gql(
            "mutation($id: String!) { podStop(input: {podId: $id}) { id desiredStatus } }",
            {"id": pod_id},
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def _scp_upload(info: dict[str, Any], local_path: Path, remote_path: str) -> None:
    """로컬 단일 파일을 원격 Pod 경로로 안전하게 업로드한다."""
    subprocess.run(
        [
            "scp",
            "-i",
            str(SSH_PRIV_KEY),
            "-P",
            str(info["port"]),
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            str(local_path),
            f"root@{info['ip']}:{remote_path}",
        ],
        check=True,
    )


def cmd_smoke_batch(_args: argparse.Namespace) -> None:
    """배치 추론이 적용된 run_v14_runpod.py를 업로드하고 3문항 GPU 스모크 검증을 수행한다."""
    info = json.loads(SSH_INFO_PATH.read_text(encoding="utf-8"))
    runner_local = PIPELINE_DIR / "run_v14_runpod.py"
    runner_remote = "/workspace/findart-qa/experimentals/u_10o0o/sft/pipeline/run_v14_runpod.py"
    _scp_upload(info, runner_local, runner_remote)
    print("[업로드 완료] run_v14_runpod.py -> 원격 워크스페이스", flush=True)

    smoke_cmd = """
set -euo pipefail
export HF_HOME=/workspace/.cache/huggingface
cd /workspace/findart-qa
python3 experimentals/u_10o0o/sft/pipeline/run_v14_runpod.py --help >/dev/null
python3 - <<'PY'
import tempfile
from pathlib import Path
from src.baseline import load_baseline
from src.evaluation import rows
from experimentals.u_10o0o.sft.pipeline.run_v11_final_overnight import _load_base_4bit_model
from experimentals.u_10o0o.sft.pipeline.run_v14_runpod import generate_v14_predictions

baseline = load_baseline()
sample_rows = list(rows(Path("data/experiments/u_10o0o/u_10o0o_sft_v14_rag_postthink/datasets/dev120_oracle/prompts.jsonl")))[:3]
model, tokenizer = _load_base_4bit_model(baseline, 4096)
with tempfile.TemporaryDirectory() as td:
    preds = generate_v14_predictions(
        model=model,
        tokenizer=tokenizer,
        eval_rows=sample_rows,
        run_id="smoke_batched",
        thinking=True,
        think_budget=64,
        answer_budget=64,
        nothink_max_new_tokens=64,
        baseline=baseline,
        out_dir=Path(td),
    )
    for p in preds:
        assert p["status"] == "ok" and p["answer"].strip(), f"빈 답변: {p}"
        print(f"QID={p['question_id']} THINK={p['think_tokens']} ANS={p['answer_tokens']} TEXT={p['answer'][:70]}")
print("SMOKE_BATCHED_OK")
PY
"""
    res = _ssh_cmd(info, smoke_cmd)
    print(res.stdout)
    if res.returncode != 0 or "SMOKE_BATCHED_OK" not in res.stdout:
        print(res.stderr, file=sys.stderr)
        raise RuntimeError("원격 배치 추론 스모크 테스트 실패")


def cmd_hotswap(args: argparse.Namespace) -> None:
    """Pod 정지(trap EXIT)를 유발하지 않고 기존 워커를 SIGKILL로 교체해 배치 추론 워커로 즉시 재기동한다."""
    info = json.loads(SSH_INFO_PATH.read_text(encoding="utf-8"))
    pod_id = info["pod_id"]
    api_key = _read_api_key()
    runner_local = PIPELINE_DIR / "run_v14_runpod.py"
    runner_remote = "/workspace/findart-qa/experimentals/u_10o0o/sft/pipeline/run_v14_runpod.py"
    _scp_upload(info, runner_local, runner_remote)

    swap_script = f"""
set -euo pipefail
python3 - <<'PY'
import os, signal, subprocess, time

# runpod_v14_launcher.sh --worker, 워치독 sleep, run_v14_runpod.py 프로세스를 찾아 SIGKILL(-9)로 즉시 종료한다.
# SIGKILL은 bash EXIT trap을 실행하지 않으므로 Pod가 멈추지 않고 설치된 unsloth 환경이 그대로 유지된다.
out = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True)
launcher_pids = set()
target_pids = set()
my_pid = os.getpid()
rows_ps = []
ppid_map = dict()
for line in out.splitlines()[1:]:
    parts = line.strip().split(None, 2)
    if len(parts) < 3:
        continue
    pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
    rows_ps.append((pid, ppid, cmd))
    ppid_map[pid] = ppid

ancestors = set([my_pid])
cur = my_pid
while cur in ppid_map and ppid_map[cur] not in ancestors and ppid_map[cur] > 1:
    cur = ppid_map[cur]
    ancestors.add(cur)

for pid, ppid, cmd in rows_ps:
    if pid in ancestors:
        continue
    if "runpod_v14_launcher.sh" in cmd or "run_v14_runpod.py" in cmd:
        target_pids.add(pid)
        launcher_pids.add(pid)

for pid, ppid, cmd in rows_ps:
    if pid not in ancestors and ppid in launcher_pids:
        target_pids.add(pid)

print("SIGKILL 대상 PID:", sorted(target_pids), flush=True)
for pid in sorted(target_pids, reverse=True):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
time.sleep(2)
PY
tmux kill-session -t v14_rag_postthink 2>/dev/null || true
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true
RUNPOD_POD_ID='{pod_id}' RUNPOD_API_KEY='{api_key}' MAX_HOURS='{args.max_hours}' POD_FINISH_ACTION='stop' \\
  bash /workspace/findart-qa/experimentals/u_10o0o/sft/pipeline/runpod_v14_launcher.sh
"""
    res = _ssh_cmd(info, swap_script)
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise RuntimeError("배치 워커 핫스왑 기동 실패")


def cmd_sync(_args: argparse.Namespace) -> None:
    """실행 중인 Pod에서 완료된 중간·최종 산출물을 live_sync 디렉터리로 점진 동기화한다."""
    info = json.loads(SSH_INFO_PATH.read_text(encoding="utf-8"))
    live_dir = V14_OUT_DIR / "live_sync"
    live_dir.mkdir(parents=True, exist_ok=True)
    probe = _ssh_cmd(
        info,
        "cd /workspace/v14_out/runs 2>/dev/null && "
        "find . -maxdepth 4 -type f \\( -name '*.json' -o -name '*.jsonl' -o -name '*.safetensors' \\) "
        "! -name '*.tmp' | sed 's|^\\./||' || true",
    )
    rel_files = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
    synced = 0
    for rel in rel_files:
        if rel.endswith(".partial.jsonl") and not rel.startswith("sealed_eval/"):
            continue
        dst = live_dir / rel
        if dst.is_file() and dst.stat().st_size > 0 and not rel.endswith(".partial.jsonl") and not rel.endswith("v14_winner_selection.json"):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [
                "scp",
                "-i",
                str(SSH_PRIV_KEY),
                "-P",
                str(info["port"]),
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                f"root@{info['ip']}:/workspace/v14_out/runs/{rel}",
                str(dst),
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            synced += 1
    print(f"[점진 동기화] 원격 완료 파일 {len(rel_files)}개 확인 (신규/갱신 {synced}개) -> {live_dir}", flush=True)


def cmd_resume(_args: argparse.Namespace) -> None:
    """EXITED 상태의 Pod를 파일 회수 목적으로 잠시 재개하고 새 SSH 포트를 갱신한다."""
    info = json.loads(SSH_INFO_PATH.read_text(encoding="utf-8"))
    pod_id = info["pod_id"]
    gpu_cnt = int(info.get("gpu_count") or 1)
    res = _gql(
        "mutation($id: String!, $gpus: Int!) { podResume(input: {podId: $id, gpuCount: $gpus}) { id desiredStatus costPerHr } }",
        {"id": pod_id, "gpus": gpu_cnt},
    )
    print("[Pod 재개 요청]", json.dumps(res, ensure_ascii=False), flush=True)
    new_ssh = _wait_for_ssh(pod_id, timeout_sec=300)
    new_ssh["max_hours"] = info.get("max_hours", 1.55)
    SSH_INFO_PATH.write_text(json.dumps(new_ssh, indent=2), encoding="utf-8")
    for _ in range(20):
        pr = _ssh_cmd(new_ssh, "echo SSH_READY")
        if pr.returncode == 0 and "SSH_READY" in pr.stdout:
            print(f"[SSH 재연결 완료] {new_ssh['ip']}:{new_ssh['port']}", flush=True)
            return
        time.sleep(4)
    raise RuntimeError("재개된 Pod의 SSH 연결 확인 실패")


def cmd_finish_sft(args: argparse.Namespace) -> None:
    """이미 학습된 어댑터와 <think> 캐시를 업로드해 sft-test-200(Post-Think + Strict P0 Lock) 추론만 초저비용 완결한다."""
    import zipfile

    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"기본 v14 번들이 없습니다: {BUNDLE_PATH}")
    if not SSH_PUB_KEY.is_file():
        raise FileNotFoundError(f"SSH 공개키 파일이 없습니다: {SSH_PUB_KEY}")

    live_dir = V14_OUT_DIR / "live_sync"
    runs_zip = V14_OUT_DIR / "v14_sft_finish_runs.zip"
    needed_rels = [
        "arms/v14_a1_postthink_dual/adapter/adapter_config.json",
        "arms/v14_a1_postthink_dual/adapter/adapter_model.safetensors",
        "arms/v14_a1_postthink_dual/adapter/tokenizer.json",
        "arms/v14_a1_postthink_dual/adapter/tokenizer_config.json",
        "sealed_eval/cache_oracle_sft_test200_thinks/stage1_thinks.jsonl",
        "sealed_eval/cache_rag_test200_thinks/stage1_thinks.jsonl",
        "sealed_eval/winner_rag_test200_b512g/predictions.partial.jsonl",
    ]
    with zipfile.ZipFile(runs_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in needed_rels:
            src_f = live_dir / rel
            if not src_f.is_file():
                raise FileNotFoundError(f"필수 로컬 체크포인트 누락: {src_f}")
            zf.write(src_f, rel)
    print(f"[체크포인트 번들 생성] {runs_zip} ({runs_zip.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

    me = _gql("query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus } } }")["myself"]
    balance = float(me["clientBalance"])
    print(f"[계정 확인] 현재 잔액=${balance:.4f} | 활성 Pod={me['pods']}", flush=True)
    if me["pods"]:
        raise RuntimeError(f"이미 존재하는 Pod가 있습니다: {me['pods']}")

    api_key = _read_api_key()
    pub_key = SSH_PUB_KEY.read_text(encoding="utf-8").strip()
    deploy_mut = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name imageName costPerHr gpuCount desiredStatus
      }
    }
    """
    finish_gpu_candidates = [
        ("NVIDIA L40S", 1, 0.70),
        ("NVIDIA A40", 1, 0.90),
        ("NVIDIA RTX A6000", 1, 0.90),
        ("NVIDIA A100-SXM4-80GB", 1, 0.55),
    ]
    deployed = None
    chosen_max_hours = 0.70
    for gpu_id, gpu_cnt, max_hrs in finish_gpu_candidates:
        print(f"[배치 시도] {gpu_cnt}x {gpu_id} (워치독={max_hrs}h)...", flush=True)
        inp = {
            "cloudType": "ALL",
            "gpuCount": gpu_cnt,
            "volumeInGb": 40,
            "containerDiskInGb": 40,
            "minVcpuCount": 4,
            "minMemoryInGb": 32,
            "gpuTypeId": gpu_id,
            "name": "findart-v14-sft-test200",
            "imageName": args.image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "startSsh": True,
            "env": [
                {"key": "PUBLIC_KEY", "value": pub_key},
                {"key": "RUNPOD_API_KEY", "value": api_key},
            ],
        }
        try:
            res = _gql(deploy_mut, {"input": inp})["podFindAndDeployOnDemand"]
            if res and res.get("id"):
                deployed = res
                cost_hr = float(res.get("costPerHr") or 1.0)
                chosen_max_hours = max_hrs
                print(
                    f"[배치 성공] Pod={res['id']} | {res['gpuCount']}x {gpu_id} | "
                    f"단가=${cost_hr:.2f}/hr | 워치독={chosen_max_hours}h (최대 ${cost_hr * chosen_max_hours:.2f})",
                    flush=True,
                )
                break
        except Exception as exc:
            print(f"  [재고 없음/건너뜀] {gpu_cnt}x {gpu_id}: {exc}", flush=True)

    if not deployed:
        raise RuntimeError("가용한 48GB+ GPU 호스트를 찾지 못했습니다.")

    pod_id = deployed["id"]
    ssh_info = _wait_for_ssh(pod_id)
    ssh_info["max_hours"] = chosen_max_hours
    SSH_INFO_PATH.write_text(json.dumps(ssh_info, indent=2), encoding="utf-8")
    for _ in range(25):
        probe = _ssh_cmd(ssh_info, "echo SSH_READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
        if probe.returncode == 0 and "SSH_READY" in probe.stdout:
            print(f"[SSH 준비 완료]\n{probe.stdout.strip()}", flush=True)
            break
        time.sleep(5)
    else:
        raise RuntimeError("SSH 데몬 접속 확인 실패")

    _scp_upload(ssh_info, BUNDLE_PATH, "/workspace/runpod_v14_rag_postthink_bundle.zip")
    _scp_upload(ssh_info, runs_zip, "/workspace/v14_sft_finish_runs.zip")
    print("[업로드 완료] 코드·프롬프트 번들 + 학습 완료 어댑터·캐시 번들", flush=True)

    remote_worker = f"""cat > /workspace/run_sft_finish.sh <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
export HF_HOME=/workspace/.cache/huggingface
export PIP_CACHE_DIR=/workspace/.cache/pip
export TMPDIR=/workspace/.tmp
export PYTHONUNBUFFERED=1
mkdir -p "${{HF_HOME}}" "${{PIP_CACHE_DIR}}" "${{TMPDIR}}" /workspace/findart-qa /workspace/v14_out/runs

RUNPOD_POD_ID="{pod_id}"
RUNPOD_API_KEY="{api_key}"
MAX_SEC="{int(chosen_max_hours * 3600)}"
WATCHDOG_PID=""

cleanup_and_stop() {{
  local ec="$1"
  set +eu
  [[ -n "${{WATCHDOG_PID}}" ]] && kill "${{WATCHDOG_PID}}" 2>/dev/null || true
  python3 - "$ec" <<'PY'
import pathlib, sys, time, zipfile
ec = int(sys.argv[1])
out_root = pathlib.Path("/workspace/v14_out/runs/sealed_eval")
sealed_zip = pathlib.Path("/workspace/v14_sealed_eval.zip")
if out_root.is_dir():
    with zipfile.ZipFile(sealed_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in sorted(out_root.rglob("*")):
            if sub.is_file() and sub.suffix in (".jsonl", ".json") and not sub.name.endswith(".partial.jsonl"):
                zf.write(sub, sub.relative_to("/workspace/v14_out").as_posix())
    print(f"[완료 ZIP] {{sealed_zip}} ({{sealed_zip.stat().st_size/1024:.1f}} KiB)", flush=True)
pathlib.Path("/workspace/v14_rag_postthink_DONE.txt").write_text(
    f"finished_at={{time.strftime('%Y-%m-%dT%H:%M:%S%z')}}\\nexit_code={{ec}}\\n", encoding="utf-8"
)
PY
  sync || true
  sleep 15
  python3 - "${{RUNPOD_POD_ID}}" "${{RUNPOD_API_KEY}}" <<'PY'
import json, sys, urllib.request
pod_id, api_key = sys.argv[1], sys.argv[2]
if pod_id and api_key:
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={{api_key}}",
        data=json.dumps({{"query": f'mutation {{ podStop(input: {{podId: "{{pod_id}}"}}) {{ id desiredStatus }} }}'}}).encode(),
        headers={{"Content-Type": "application/json", "User-Agent": "findart-v14/1.0"}},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        print("[GraphQL podStop]", resp.read().decode(), flush=True)
PY
}}
trap 'cleanup_and_stop "$?"' EXIT

( sleep "${{MAX_SEC}}"; echo "[워치독] 최대 시간 도달 -> 안전 종료"; kill -TERM "$$" 2>/dev/null || true ) &
WATCHDOG_PID=$!

python3 -m zipfile -e /workspace/runpod_v14_rag_postthink_bundle.zip /workspace/findart-qa
python3 -m zipfile -e /workspace/v14_sft_finish_runs.zip /workspace/v14_out/runs
cd /workspace/findart-qa
python3 -m pip install -q --no-deps -e .
python3 - <<'PY'
import importlib.util, subprocess, sys
for pkg in ("unsloth", "bitsandbytes", "safetensors"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
try:
    import torchaudio  # noqa: F401
except Exception:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchaudio"])
from unsloth import FastLanguageModel  # noqa: F401
print("  unsloth 임포트 검증 완료", flush=True)
PY

CUDA_VISIBLE_DEVICES=0 python3 experimentals/u_10o0o/sft/pipeline/run_v14_runpod.py \\
  --stage sft_test200_finish \\
  --suite experimentals/u_10o0o/sft/pipeline/configs/v14_rag_postthink_suite.json \\
  --dataset-root data/experiments/u_10o0o/u_10o0o_sft_v14_rag_postthink/datasets \\
  --out-root /workspace/v14_out/runs
echo "[완료] sft_test200_finish 정상 종료 ($(date -Iseconds))"
EOS
chmod +x /workspace/run_sft_finish.sh
rm -f /workspace/v14_rag_postthink_DONE.txt /workspace/v14_rag_postthink.log
if command -v tmux >/dev/null 2>&1; then
  tmux new-session -d -s v14_rag_postthink "bash /workspace/run_sft_finish.sh 2>&1 | tee -a /workspace/v14_rag_postthink.log"
else
  setsid nohup bash /workspace/run_sft_finish.sh </dev/null >>/workspace/v14_rag_postthink.log 2>&1 &
fi
echo "SFT_FINISH_LAUNCHED"
"""
    launch_res = _ssh_cmd(ssh_info, remote_worker)
    print(launch_res.stdout)
    if launch_res.returncode != 0 or "SFT_FINISH_LAUNCHED" not in launch_res.stdout:
        print(launch_res.stderr, file=sys.stderr)
        raise RuntimeError("sft-test-200 마무리 워커 기동 실패")


def main() -> None:
    """CLI 진입점: launch / finish-sft / status / smoke-batch / hotswap / sync / resume / fetch / stop 하위 명령을 처리한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_launch = sub.add_parser("launch", help="Pod 생성·번들 업로드·v14 백그라운드 실행")
    p_launch.add_argument(
        "--image",
        default="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
        help="RunPod 공식 PyTorch 컨테이너 이미지",
    )
    p_launch.set_defaults(func=cmd_launch)

    p_finish = sub.add_parser("finish-sft", help="학습 완료 어댑터로 sft-test-200 추론만 초저비용 완료")
    p_finish.add_argument(
        "--image",
        default="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
        help="RunPod 공식 PyTorch 컨테이너 이미지",
    )
    p_finish.set_defaults(func=cmd_finish_sft)

    p_status = sub.add_parser("status", help="잔액·Pod 상태·원격 로그 확인")
    p_status.set_defaults(func=cmd_status)

    p_smoke = sub.add_parser("smoke-batch", help="배치 추론 스크립트 업로드 및 3문항 GPU 스모크 검증")
    p_smoke.set_defaults(func=cmd_smoke_batch)

    p_swap = sub.add_parser("hotswap", help="Pod 정지 없이 배치 추론 워커로 즉시 교체 재기동")
    p_swap.add_argument("--max-hours", type=float, default=1.55)
    p_swap.set_defaults(func=cmd_hotswap)

    p_sync = sub.add_parser("sync", help="완료된 원격 중간·최종 파일을 live_sync로 점진 동기화")
    p_sync.set_defaults(func=cmd_sync)

    p_resume = sub.add_parser("resume", help="정지된 Pod를 파일 회수용으로 재개하고 SSH 갱신")
    p_resume.set_defaults(func=cmd_resume)

    p_fetch = sub.add_parser("fetch", help="완료된 예측·어댑터 ZIP 로컬 회수")
    p_fetch.set_defaults(func=cmd_fetch)

    p_stop = sub.add_parser("stop", help="Pod 즉시 정지 또는 종료")
    p_stop.add_argument("--pod-id", default="")
    p_stop.add_argument("--terminate", action="store_true")
    p_stop.set_defaults(func=cmd_stop)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
