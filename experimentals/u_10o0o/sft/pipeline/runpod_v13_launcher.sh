#!/usr/bin/env bash
# FinDart QA v13_final — RunPod 멀티 GPU(4×/2× RTX 4090 등) 자동 병렬 실행 + 완료/오류 시 자동 Pod 정지
#
# 사용법 (RunPod 터미널에서 1줄 실행):
#   bash /workspace/findart-qa/experimentals/u_10o0o/sft/pipeline/runpod_v13_launcher.sh
#
# 선택 환경변수:
#   V13_MODE=balanced         (기본값 권장: 8 Arm / 12체크포인트 + Soup · 4×4090 ~1.8h / Community ~$2.6~$3.3)
#                             (full: 8 Arm / 16체크포인트 · budget: 4 Arm / 8체크포인트)
#   POD_FINISH_ACTION=stop    (기본값 권장: 완료/오류 시 GPU 과금 즉시 정지 + /workspace 보존)
#   MAX_HOURS=3.5             (기본 3.5시간 안전 워치독: 잔액 $6.96 초과 방지)
#   SKIP_TEST200=0            (1이면 Dev-1/Dev-2까지만 실행)

set -euo pipefail

if [[ -f /etc/rp_environment ]]; then
  set +u
  # shellcheck disable=SC1091
  source /etc/rp_environment
  set -u
fi
export PIP_BREAK_SYSTEM_PACKAGES=1

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-${WORKSPACE_DIR}/findart-qa}"
RUN_GROUP="u_10o0o_sft_v13_final"
SUITE_CONFIG="experimentals/u_10o0o/sft/pipeline/configs/v13_runpod_final_suite.json"
DATASET_ROOT="data/experiments/u_10o0o/${RUN_GROUP}/datasets"
OUT_ROOT="${OUT_ROOT:-${WORKSPACE_DIR}/v13_final_out/runs}"
LOG_FILE="${LOG_FILE:-${WORKSPACE_DIR}/v13_final.log}"
DONE_FILE="${WORKSPACE_DIR}/v13_final_DONE.txt"
V13_MODE="${V13_MODE:-balanced}"
POD_FINISH_ACTION="${POD_FINISH_ACTION:-stop}"
MAX_HOURS="${MAX_HOURS:-3.5}"
SKIP_TEST200="${SKIP_TEST200:-0}"
TMUX_SESSION="${TMUX_SESSION:-v13_final}"

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# 1) 기본 호출 시 번들 자동 해제 후 tmux(또는 setsid nohup) 백그라운드 워커로 분리한다.
if [[ "${1:-}" != "--worker" ]]; then
  mkdir -p "${WORKSPACE_DIR}" "${OUT_ROOT}"
  if [[ ! -f "${REPO_DIR}/experimentals/u_10o0o/sft/pipeline/run_v13_runpod.py" ]]; then
    BUNDLE_CAND="${WORKSPACE_DIR}/runpod_v13_final_bundle.zip"
    if [[ -f "${BUNDLE_CAND}" ]]; then
      echo "[RunPod v13] 번들 자동 해제: ${BUNDLE_CAND} -> ${REPO_DIR}"
      mkdir -p "${REPO_DIR}"
      python3 -m zipfile -e "${BUNDLE_CAND}" "${REPO_DIR}"
    else
      echo "[오류] ${REPO_DIR} 또는 ${BUNDLE_CAND}를 찾을 수 없습니다." >&2
      exit 1
    fi
  fi

  echo "============================================================"
  echo "[RunPod v13] 멀티 GPU 무인 병렬 실행 준비"
  echo "  - V13_MODE          : ${V13_MODE}"
  echo "  - REPO_DIR          : ${REPO_DIR}"
  echo "  - OUT_ROOT (영구볼륨): ${OUT_ROOT}"
  echo "  - LOG_FILE          : ${LOG_FILE}"
  echo "  - POD_FINISH_ACTION : ${POD_FINISH_ACTION} (RUNPOD_POD_ID=${RUNPOD_POD_ID:-미감지})"
  echo "  - MAX_HOURS 워치독   : ${MAX_HOURS}시간"
  echo "============================================================"

  WORKER_CMD="RUNPOD_POD_ID='${RUNPOD_POD_ID:-}' RUNPOD_API_KEY='${RUNPOD_API_KEY:-}' WORKSPACE_DIR='${WORKSPACE_DIR}' REPO_DIR='${REPO_DIR}' OUT_ROOT='${OUT_ROOT}' LOG_FILE='${LOG_FILE}' V13_MODE='${V13_MODE}' POD_FINISH_ACTION='${POD_FINISH_ACTION}' MAX_HOURS='${MAX_HOURS}' SKIP_TEST200='${SKIP_TEST200}' bash '${SCRIPT_PATH}' --worker"

  if command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
      echo "[경고] 이미 실행 중인 tmux 세션 '${TMUX_SESSION}'이 있습니다."
      echo "       확인: tmux attach -t ${TMUX_SESSION} | 로그: tail -f ${LOG_FILE}"
      exit 0
    fi
    tmux new-session -d -s "${TMUX_SESSION}" "bash -c \"${WORKER_CMD} 2>&1 | tee -a '${LOG_FILE}'\""
    echo "[시작 완료] tmux 세션 '${TMUX_SESSION}'에서 실행 중입니다."
    echo "  - 실시간 로그: tail -f ${LOG_FILE}"
    echo "  - 세션 접속  : tmux attach -t ${TMUX_SESSION} (나갈 때 Ctrl+B 후 D)"
  else
    setsid nohup bash -c "${WORKER_CMD}" </dev/null >>"${LOG_FILE}" 2>&1 &
    echo "[시작 완료] setsid+nohup 백그라운드 실행 중 (PID=$!)."
    echo "  - 실시간 로그: tail -f ${LOG_FILE}"
  fi
  exit 0
fi

# 2) 백그라운드 워커 본문
export HF_HOME="${WORKSPACE_DIR}/.cache/huggingface"
export PIP_CACHE_DIR="${WORKSPACE_DIR}/.cache/pip"
export TMPDIR="${WORKSPACE_DIR}/.tmp"
export PYTHONUNBUFFERED=1
mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}" "${TMPDIR}" "${OUT_ROOT}"

WATCHDOG_PID=""
ACTIVE_PIDS=()

stop_or_remove_pod() {
  local exit_code="$1"
  set +eu
  if [[ -n "${WATCHDOG_PID}" ]]; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
  done

  echo "[RunPod v13] 종료 패키징 시작 (exit_code=${exit_code}, 시각=$(date -Iseconds))"
  python3 - "${OUT_ROOT}" "${WORKSPACE_DIR}" "${exit_code}" "${DONE_FILE}" <<'PY'
import json, pathlib, sys, time, zipfile

out_root = pathlib.Path(sys.argv[1])
ws_dir = pathlib.Path(sys.argv[2])
exit_code = int(sys.argv[3])
done_file = pathlib.Path(sys.argv[4])

dev_zip = ws_dir / "v13_final_dev_predictions.zip"
sealed_zip = ws_dir / "v13_final_sealed_test200.zip"
adapter_zip = ws_dir / "v13_final_shortlist_adapters.zip"

if out_root.is_dir():
    # 1) Dev 예측·가드레일 순위·요약(봉인 Test200 제외)
    with zipfile.ZipFile(dev_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in sorted(out_root.rglob("*")):
            if not sub.is_file():
                continue
            rel = sub.relative_to(out_root)
            if rel.parts and rel.parts[0] == "sealed_test200":
                continue
            if sub.suffix in (".jsonl", ".json", ".md") and not sub.name.endswith(".partial.jsonl"):
                zf.write(sub, sub.relative_to(out_root.parent).as_posix())
    print(f"[RunPod v13] Dev 예측 ZIP 저장: {dev_zip} ({dev_zip.stat().st_size/1024:.1f} KiB)", flush=True)

    # 2) 봉인 Test200 예측 별도 ZIP (로컬 Dev Judge 승자 동결 후에만 개봉)
    sealed_dir = out_root / "sealed_test200"
    if sealed_dir.is_dir():
        with zipfile.ZipFile(sealed_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for sub in sorted(sealed_dir.rglob("*")):
                if sub.is_file() and sub.suffix in (".jsonl", ".json") and not sub.name.endswith(".partial.jsonl"):
                    zf.write(sub, sub.relative_to(out_root.parent).as_posix())
        print(f"[RunPod v13] 봉인 Test200 ZIP 저장: {sealed_zip} ({sealed_zip.stat().st_size/1024:.1f} KiB)", flush=True)

    # 3) 가드레일 상위 K개 어댑터 ZIP
    sl_path = out_root / "v13_shortlist.json"
    if sl_path.is_file():
        shortlist = json.loads(sl_path.read_text(encoding="utf-8")).get("shortlist_run_ids") or []
        with zipfile.ZipFile(adapter_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rid in shortlist:
                ad_dir = out_root / "dev1_runs" / rid / "adapter"
                if ad_dir.is_dir():
                    for sub in sorted(ad_dir.rglob("*")):
                        if sub.is_file():
                            zf.write(sub, sub.relative_to(out_root.parent).as_posix())
        print(f"[RunPod v13] 상위 어댑터 ZIP 저장: {adapter_zip} ({adapter_zip.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

done_file.write_text(
    f"finished_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\nexit_code={exit_code}\n"
    f"dev_zip={dev_zip}\nsealed_zip={sealed_zip}\nadapter_zip={adapter_zip}\n",
    encoding="utf-8",
)
PY
  sync || true

  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "[RunPod v13] 15초 후 Pod 자동 ${POD_FINISH_ACTION} 실행..."
    sleep 15
    if [[ -n "${RUNPOD_API_KEY:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      runpodctl config --apiKey "${RUNPOD_API_KEY}" >/dev/null 2>&1 || true
    fi
    if [[ "${POD_FINISH_ACTION}" == "remove" && "${exit_code}" -eq 0 ]]; then
      runpodctl remove pod "${RUNPOD_POD_ID}" || runpodctl stop pod "${RUNPOD_POD_ID}" || true
    else
      if ! runpodctl stop pod "${RUNPOD_POD_ID}"; then
        python3 - "${RUNPOD_POD_ID}" <<'PY'
import json, os, sys, urllib.request
pod_id = sys.argv[1]
api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
if api_key:
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": f'mutation {{ podStop(input: {{podId: "{pod_id}"}}) {{ id desiredStatus }} }}'}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "findart-qa/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        print("[RunPod GraphQL fallback]", resp.read().decode(), flush=True)
PY
      fi
    fi
  fi
}
trap 'stop_or_remove_pod "$?"' EXIT

# 안전 워치독: MAX_HOURS 초과 시 강제 종료 -> trap으로 Pod 정지
(
  sleep "$(python3 -c "print(int(float('${MAX_HOURS}') * 3600))")"
  echo "[워치독] MAX_HOURS=${MAX_HOURS}시간 도달 -> 안전 종료 신호 전송"
  kill -TERM "$$" 2>/dev/null || true
) &
WATCHDOG_PID=$!

cd "${REPO_DIR}"
echo "[RunPod v13] 환경 점검 및 패키지 정합 시작 ($(date -Iseconds))"
if [[ -f "pyproject.toml" ]]; then
  python3 -m pip install -q --no-deps -e .
fi
python3 - <<'PY'
import importlib.util, subprocess, sys
for pkg in ("unsloth", "bitsandbytes", "safetensors"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
# 텍스트 LLM 학습에 불필요한 torchaudio가 CUDA 불일치로 깨진 경우 제거한다.
try:
    import torchaudio  # noqa: F401
except Exception as exc:
    print(f"  [복구] torchaudio 로드 오류 감지({exc}) -> 미사용 torchaudio 제거", flush=True)
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchaudio"])
try:
    from unsloth import FastLanguageModel  # noqa: F401
    from transformers import get_cosine_schedule_with_warmup  # noqa: F401
    from peft import PeftModel  # noqa: F401
    print("  unsloth + transformers + peft 임포트 검증 통과", flush=True)
except Exception as exc:
    print(f"  [복구] unsloth/torchvision 충돌 감지({exc}) -> torchvision 재정합", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torchvision"])
    from unsloth import FastLanguageModel  # noqa: F401
    from transformers import get_cosine_schedule_with_warmup  # noqa: F401
    from peft import PeftModel  # noqa: F401
    print("  [복구 완료] unsloth + transformers + peft 임포트 검증 통과", flush=True)
PY

# 사전 단위 테스트 실행
python3 -m unittest discover -s experimentals/u_10o0o/sft/pipeline/tests -p "test_v13_final.py" -v

# 가용 GPU 개수 자동 감지
NUM_GPUS="$(python3 -c 'import torch; print(torch.cuda.device_count())')"
echo "[RunPod v13] 감지된 GPU 수: ${NUM_GPUS}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 멀티 GPU 워커 간 다운로드 경합 방지를 위해 베이스 모델을 1회 사전 캐싱한다.
python3 - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
cfg = json.loads(Path("configs/sft-baseline/v1.json").read_text(encoding="utf-8"))
path = snapshot_download(repo_id=cfg["model"], revision=cfg["revision"])
print(f"[RunPod v13] 베이스 모델 사전 캐싱 완료: {cfg['model']}@{cfg['revision'][:8]} -> {path}", flush=True)
PY

# 멀티 GPU 동적 워커 풀 헬퍼: GPU 0..(NUM_GPUS-1)에 1개 작업씩 배타 할당해 병렬 실행한다.
run_parallel_gpu_jobs() {
  local stage_name="$1"
  shift
  local jobs=("$@")
  local total="${#jobs[@]}"
  if [[ "${total}" -eq 0 ]]; then
    return 0
  fi

  echo "[RunPod v13] ${stage_name} 시작: 총 ${total}건 / ${NUM_GPUS} GPU 병렬 ($(date -Iseconds))"
  local next_idx=0
  local failed=0
  declare -A pid_to_gpu=()
  declare -A pid_to_label=()
  declare -A pid_to_log=()
  local free_gpus=()
  for ((g=0; g<NUM_GPUS; g++)); do
    free_gpus+=("${g}")
  done

  while [[ "${next_idx}" -lt "${total}" || "${#pid_to_gpu[@]}" -gt 0 ]]; do
    while [[ "${next_idx}" -lt "${total}" && "${#free_gpus[@]}" -gt 0 ]]; do
      local gpu_id="${free_gpus[0]}"
      free_gpus=("${free_gpus[@]:1}")
      local spec="${jobs[$next_idx]}"
      next_idx=$((next_idx + 1))
      local label="${spec%%|*}"
      local cmd="${spec#*|}"
      local wlog="${WORKSPACE_DIR}/v13_worker_${label}.log"
      local wdir="${WORKSPACE_DIR}/.worker_${label}"
      mkdir -p "${wdir}/.triton" "${wdir}/.tmp"
      (
        cd "${REPO_DIR}"
        CUDA_VISIBLE_DEVICES="${gpu_id}" \
        TRITON_CACHE_DIR="${wdir}/.triton" \
        TMPDIR="${wdir}/.tmp" \
        eval "${cmd}"
      ) >"${wlog}" 2>&1 &
      local pid=$!
      pid_to_gpu["${pid}"]="${gpu_id}"
      pid_to_label["${pid}"]="${label}"
      pid_to_log["${pid}"]="${wlog}"
      ACTIVE_PIDS+=("${pid}")
      echo "  [GPU ${gpu_id}] 시작: ${label} (PID=${pid}, ${next_idx}/${total})"
    done

    sleep 5
    for pid in "${!pid_to_gpu[@]}"; do
      if ! kill -0 "${pid}" 2>/dev/null; then
        local gpu_id="${pid_to_gpu[$pid]}"
        local label="${pid_to_label[$pid]}"
        local wlog="${pid_to_log[$pid]}"
        if wait "${pid}"; then
          echo "  [GPU ${gpu_id}] 완료: ${label} ($(date -Iseconds))"
        else
          echo "  [GPU ${gpu_id}] 실패: ${label} (마지막 30줄):" >&2
          tail -n 30 "${wlog}" >&2 || true
          failed=1
        fi
        unset 'pid_to_gpu[$pid]' 'pid_to_label[$pid]' 'pid_to_log[$pid]'
        free_gpus+=("${gpu_id}")
      fi
    done
  done
  ACTIVE_PIDS=()
  return "${failed}"
}

# Stage 1: 활성 Arm 목록을 모드에서 읽어 전 GPU 병렬 학습 + Dev-1 추론
mapfile -t ACTIVE_ARMS < <(python3 - "${SUITE_CONFIG}" "${V13_MODE}" <<'PY'
import json, sys
suite = json.loads(open(sys.argv[1], encoding="utf-8").read())
for arm in suite["modes"][sys.argv[2]]["arms"]:
    print(arm)
PY
)

STAGE1_JOBS=()
for arm in "${ACTIVE_ARMS[@]}"; do
  STAGE1_JOBS+=("${arm}|python3 experimentals/u_10o0o/sft/pipeline/run_v13_runpod.py --suite-config '${SUITE_CONFIG}' --dataset-root '${DATASET_ROOT}' --out-root '${OUT_ROOT}' --mode '${V13_MODE}' --only-arm '${arm}'")
done
run_parallel_gpu_jobs "Stage 1 (Arm 학습 + Dev-1)" "${STAGE1_JOBS[@]}"

# Stage 2: Top-2 SVD LoRA Soup 생성 + Dev-1 평가 + 가드레일 상위 K 압축
echo "[RunPod v13] Stage 2 (SVD LoRA Soup + 가드레일 상위 K 압축) 시작 ($(date -Iseconds))"
CUDA_VISIBLE_DEVICES=0 python3 experimentals/u_10o0o/sft/pipeline/run_v13_runpod.py \
  --suite-config "${SUITE_CONFIG}" \
  --dataset-root "${DATASET_ROOT}" \
  --out-root "${OUT_ROOT}" \
  --mode "${V13_MODE}" \
  --stage soup

# Stage 3: 상위 K개 후보 Dev-2(60) 및 봉인 Test-200 멀티 GPU 병렬 추론
mapfile -t SHORTLIST_IDS < <(python3 - "${OUT_ROOT}/v13_shortlist.json" <<'PY'
import json, sys
for rid in json.loads(open(sys.argv[1], encoding="utf-8").read())["shortlist_run_ids"]:
    print(rid)
PY
)

STAGE3_JOBS=()
for rid in "${SHORTLIST_IDS[@]}"; do
  if [[ "${SKIP_TEST200}" == "1" ]]; then
    STAGE3_JOBS+=("eval_${rid}|python3 experimentals/u_10o0o/sft/pipeline/run_v13_runpod.py --suite-config '${SUITE_CONFIG}' --dataset-root '${DATASET_ROOT}' --out-root '${OUT_ROOT}' --mode '${V13_MODE}' --stage eval-dev2 --run-id '${rid}'")
  else
    STAGE3_JOBS+=("eval_${rid}|python3 experimentals/u_10o0o/sft/pipeline/run_v13_runpod.py --suite-config '${SUITE_CONFIG}' --dataset-root '${DATASET_ROOT}' --out-root '${OUT_ROOT}' --mode '${V13_MODE}' --stage eval-dev2 --run-id '${rid}' && python3 experimentals/u_10o0o/sft/pipeline/run_v13_runpod.py --suite-config '${SUITE_CONFIG}' --dataset-root '${DATASET_ROOT}' --out-root '${OUT_ROOT}' --mode '${V13_MODE}' --stage eval-test200 --run-id '${rid}'")
  fi
done
run_parallel_gpu_jobs "Stage 3 (상위 K Dev-2 + 봉인 Test-200)" "${STAGE3_JOBS[@]}"

# Stage 4: 최종 요약 생성
python3 experimentals/u_10o0o/sft/pipeline/run_v13_runpod.py \
  --suite-config "${SUITE_CONFIG}" \
  --dataset-root "${DATASET_ROOT}" \
  --out-root "${OUT_ROOT}" \
  --mode "${V13_MODE}" \
  --stage summary

echo "[RunPod v13] 전체 파이프라인 정상 완료 ($(date -Iseconds))"
