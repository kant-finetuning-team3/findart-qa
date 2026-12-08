#!/usr/bin/env bash
# FinDart QA v14_rag_postthink — RunPod 단일/멀티 GPU 자동 병렬 실행 + $5 미만 하드 워치독 & 자동 Pod 정지
#
# 사용법 (RunPod 터미널에서 1줄 실행):
#   bash /workspace/findart-qa/experimentals/u_10o0o/sft/pipeline/runpod_v14_launcher.sh
#
# 선택 환경변수:
#   POD_FINISH_ACTION=stop    (기본값: 완료/오류 시 GPU 과금 즉시 정지 + /workspace 결과 보존)
#   MAX_HOURS=2.3             (기본 2.3시간 하드 워치독: $5 계정 잔액 초과 원천 차단)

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
RUN_GROUP="u_10o0o_sft_v14_rag_postthink"
SUITE_CONFIG="experimentals/u_10o0o/sft/pipeline/configs/v14_rag_postthink_suite.json"
DATASET_ROOT="data/experiments/u_10o0o/${RUN_GROUP}/datasets"
OUT_ROOT="${OUT_ROOT:-${WORKSPACE_DIR}/v14_out/runs}"
LOG_FILE="${LOG_FILE:-${WORKSPACE_DIR}/v14_rag_postthink.log}"
DONE_FILE="${WORKSPACE_DIR}/v14_rag_postthink_DONE.txt"
POD_FINISH_ACTION="${POD_FINISH_ACTION:-stop}"
MAX_HOURS="${MAX_HOURS:-2.8}"
TMUX_SESSION="${TMUX_SESSION:-v14_rag_postthink}"

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# 1) 기본 호출 시 번들 자동 해제 후 tmux(또는 setsid nohup) 백그라운드 워커로 분리한다.
if [[ "${1:-}" != "--worker" ]]; then
  rm -f "${DONE_FILE}"
  mkdir -p "${WORKSPACE_DIR}" "${OUT_ROOT}"
  if [[ ! -f "${REPO_DIR}/experimentals/u_10o0o/sft/pipeline/run_v14_runpod.py" ]]; then
    BUNDLE_CAND="${WORKSPACE_DIR}/runpod_v14_rag_postthink_bundle.zip"
    if [[ -f "${BUNDLE_CAND}" ]]; then
      echo "[RunPod v14] 번들 자동 해제: ${BUNDLE_CAND} -> ${REPO_DIR}"
      mkdir -p "${REPO_DIR}"
      python3 -m zipfile -e "${BUNDLE_CAND}" "${REPO_DIR}"
    else
      echo "[오류] ${REPO_DIR} 또는 ${BUNDLE_CAND}를 찾을 수 없습니다." >&2
      exit 1
    fi
  fi

  echo "============================================================"
  echo "[RunPod v14] 다중 후보 기업 판별 RAG + Post-Think 무인 실행 준비"
  echo "  - REPO_DIR          : ${REPO_DIR}"
  echo "  - OUT_ROOT          : ${OUT_ROOT}"
  echo "  - LOG_FILE          : ${LOG_FILE}"
  echo "  - POD_FINISH_ACTION : ${POD_FINISH_ACTION} (RUNPOD_POD_ID=${RUNPOD_POD_ID:-미감지})"
  echo "  - MAX_HOURS 워치독   : ${MAX_HOURS}시간 (5달러 잔액 보호)"
  echo "============================================================"

  WORKER_CMD="RUNPOD_POD_ID='${RUNPOD_POD_ID:-}' RUNPOD_API_KEY='${RUNPOD_API_KEY:-}' WORKSPACE_DIR='${WORKSPACE_DIR}' REPO_DIR='${REPO_DIR}' OUT_ROOT='${OUT_ROOT}' LOG_FILE='${LOG_FILE}' POD_FINISH_ACTION='${POD_FINISH_ACTION}' MAX_HOURS='${MAX_HOURS}' bash '${SCRIPT_PATH}' --worker"

  if command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
      echo "[경고] 이미 실행 중인 tmux 세션 '${TMUX_SESSION}'이 있습니다."
      exit 0
    fi
    tmux new-session -d -s "${TMUX_SESSION}" "bash -c \"${WORKER_CMD} 2>&1 | tee -a '${LOG_FILE}'\""
    echo "[시작 완료] tmux 세션 '${TMUX_SESSION}'에서 실행 중입니다. (로그: tail -f ${LOG_FILE})"
  else
    setsid nohup bash -c "${WORKER_CMD}" </dev/null >>"${LOG_FILE}" 2>&1 &
    echo "[시작 완료] setsid+nohup 백그라운드 실행 중 (PID=$!). (로그: tail -f ${LOG_FILE})"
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

  echo "[RunPod v14] 종료 패키징 시작 (exit_code=${exit_code}, 시각=$(date -Iseconds))"
  python3 - "${OUT_ROOT}" "${WORKSPACE_DIR}" "${exit_code}" "${DONE_FILE}" <<'PY'
import json, pathlib, sys, time, zipfile

out_root = pathlib.Path(sys.argv[1])
ws_dir = pathlib.Path(sys.argv[2])
exit_code = int(sys.argv[3])
done_file = pathlib.Path(sys.argv[4])

dev_zip = ws_dir / "v14_dev_predictions.zip"
sealed_zip = ws_dir / "v14_sealed_eval.zip"
adapter_zip = ws_dir / "v14_winner_adapters.zip"

if out_root.is_dir():
    with zipfile.ZipFile(dev_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in sorted(out_root.rglob("*")):
            if not sub.is_file():
                continue
            rel = sub.relative_to(out_root)
            if rel.parts and rel.parts[0] == "sealed_eval":
                continue
            if sub.suffix in (".jsonl", ".json", ".md") and not sub.name.endswith(".partial.jsonl"):
                zf.write(sub, sub.relative_to(out_root.parent).as_posix())
    print(f"[RunPod v14] Dev 예측 ZIP 저장: {dev_zip} ({dev_zip.stat().st_size/1024:.1f} KiB)", flush=True)

    sealed_dir = out_root / "sealed_eval"
    if sealed_dir.is_dir():
        with zipfile.ZipFile(sealed_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for sub in sorted(sealed_dir.rglob("*")):
                if sub.is_file() and sub.suffix in (".jsonl", ".json") and not sub.name.endswith(".partial.jsonl"):
                    zf.write(sub, sub.relative_to(out_root.parent).as_posix())
        print(f"[RunPod v14] 봉인 Test200(RAG·Oracle) ZIP 저장: {sealed_zip} ({sealed_zip.stat().st_size/1024:.1f} KiB)", flush=True)

    sel_path = out_root / "v14_winner_selection.json"
    keep_ids = ["v14_a1_postthink_dual", "v14_a2_dualmode_dual"]
    if sel_path.is_file():
        wid = json.loads(sel_path.read_text(encoding="utf-8")).get("winner_run_id")
        if wid and wid not in keep_ids:
            keep_ids.append(wid)
    with zipfile.ZipFile(adapter_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rid in keep_ids:
            ad_dir = out_root / "arms" / rid / "adapter"
            if ad_dir.is_dir():
                for sub in sorted(ad_dir.rglob("*")):
                    if sub.is_file():
                        zf.write(sub, sub.relative_to(out_root.parent).as_posix())
    print(f"[RunPod v14] 우승 어댑터 ZIP 저장: {adapter_zip} ({adapter_zip.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

done_file.write_text(
    f"finished_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\nexit_code={exit_code}\n"
    f"dev_zip={dev_zip}\nsealed_zip={sealed_zip}\nadapter_zip={adapter_zip}\n",
    encoding="utf-8",
)
PY
  sync || true

  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "[RunPod v14] 15초 후 Pod 자동 ${POD_FINISH_ACTION} 실행 (과금 차단)..."
    sleep 15
    if [[ -n "${RUNPOD_API_KEY:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      runpodctl config --apiKey "${RUNPOD_API_KEY}" >/dev/null 2>&1 || true
    fi
    if [[ "${POD_FINISH_ACTION}" == "remove" && "${exit_code}" -eq 0 ]]; then
      runpodctl remove pod "${RUNPOD_POD_ID}" || runpodctl stop pod "${RUNPOD_POD_ID}" || true
    else
      if ! runpodctl stop pod "${RUNPOD_POD_ID}" 2>/dev/null; then
        python3 - "${RUNPOD_POD_ID}" <<'PY'
import json, os, sys, urllib.request
pod_id = sys.argv[1]
api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
if api_key:
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={api_key}",
        data=json.dumps({"query": f'mutation {{ podStop(input: {{podId: "{pod_id}"}}) {{ id desiredStatus }} }}'}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "findart-qa/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        print("[RunPod GraphQL podStop]", resp.read().decode(), flush=True)
PY
      fi
    fi
  fi
}
trap 'stop_or_remove_pod "$?"' EXIT

# 하드 예산 워치독: MAX_HOURS 도달 시 즉시 SIGTERM -> trap 패키징 및 Pod 정지
(
  sleep "$(python3 -c "print(int(float('${MAX_HOURS}') * 3600))")"
  echo "[워치독] MAX_HOURS=${MAX_HOURS}시간 도달 -> 안전 종료 신호 전송"
  kill -TERM "$$" 2>/dev/null || true
) &
WATCHDOG_PID=$!

cd "${REPO_DIR}"
echo "[RunPod v14] 환경 점검 및 패키지 정합 시작 ($(date -Iseconds))"
if [[ -f "pyproject.toml" ]]; then
  python3 -m pip install -q --no-deps -e .
fi
python3 - <<'PY'
import importlib.util, subprocess, sys
for pkg in ("unsloth", "bitsandbytes", "safetensors"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
try:
    import torchaudio  # noqa: F401
except Exception:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchaudio"])
try:
    from unsloth import FastLanguageModel  # noqa: F401
    from transformers import get_cosine_schedule_with_warmup  # noqa: F401
    from peft import PeftModel  # noqa: F401
    print("  unsloth + transformers + peft 임포트 검증 통과", flush=True)
except Exception as exc:
    print(f"  [복구] unsloth/torchvision 재정합({exc})", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torchvision"])
    from unsloth import FastLanguageModel  # noqa: F401
    print("  [복구 완료] unsloth 임포트 통과", flush=True)
PY

python3 -m unittest discover -s experimentals/u_10o0o/sft/pipeline/tests -p "test_v14_rag_postthink.py" -v

NUM_GPUS="$(python3 -c 'import torch; print(torch.cuda.device_count())')"
echo "[RunPod v14] 감지된 GPU 수: ${NUM_GPUS}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 멀티 워커 경합 방지를 위해 베이스 모델 가중치를 1회 사전 캐싱한다.
python3 - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
cfg = json.loads(Path("configs/sft-baseline/v1.json").read_text(encoding="utf-8"))
print(f"[사전 캐싱] {cfg['model']} @ {cfg['revision']}", flush=True)
snapshot_download(repo_id=cfg["model"], revision=cfg["revision"])
PY

RUNNER="experimentals/u_10o0o/sft/pipeline/run_v14_runpod.py"

if [[ "${NUM_GPUS}" -ge 2 ]]; then
  echo "[RunPod v14] 멀티 GPU(${NUM_GPUS}개) 병렬 샤딩 모드 실행"
  # 1단계: Stage-1 <think> 추출 병렬 샤딩
  ACTIVE_PIDS=()
  for ((g = 0; g < NUM_GPUS; g++)); do
    CUDA_VISIBLE_DEVICES="${g}" python3 "${RUNNER}" \
      --stage rollout_think --shard-idx "${g}" --num-shards "${NUM_GPUS}" \
      --suite "${SUITE_CONFIG}" --dataset-root "${DATASET_ROOT}" --out-root "${OUT_ROOT}" &
    ACTIVE_PIDS+=("$!")
  done
  for pid in "${ACTIVE_PIDS[@]}"; do wait "${pid}"; done
  ACTIVE_PIDS=()

  python3 "${RUNNER}" --stage merge_rollouts --num-shards "${NUM_GPUS}" \
    --suite "${SUITE_CONFIG}" --dataset-root "${DATASET_ROOT}" --out-root "${OUT_ROOT}"

  # 2단계: GPU 0에서 v14_a1, GPU 1에서 v14_a2 동시 학습 및 Dev 검증
  CUDA_VISIBLE_DEVICES=0 python3 "${RUNNER}" --stage train_and_dev --run-id "v14_a1_postthink_dual" \
    --suite "${SUITE_CONFIG}" --dataset-root "${DATASET_ROOT}" --out-root "${OUT_ROOT}" &
  PID_A1="$!"
  CUDA_VISIBLE_DEVICES=1 python3 "${RUNNER}" --stage train_and_dev --run-id "v14_a2_dualmode_dual" \
    --suite "${SUITE_CONFIG}" --dataset-root "${DATASET_ROOT}" --out-root "${OUT_ROOT}" &
  PID_A2="$!"
  ACTIVE_PIDS=("${PID_A1}" "${PID_A2}")
  wait "${PID_A1}"
  wait "${PID_A2}"
  ACTIVE_PIDS=()

  # 3단계: GPU 1에서 Base RAG Test-200 통제 추론, GPU 0에서 QR-SVD Soup + 우승자 봉인 평가 동시 실행
  CUDA_VISIBLE_DEVICES=1 python3 "${RUNNER}" --stage base_rag_test200 \
    --suite "${SUITE_CONFIG}" --dataset-root "${DATASET_ROOT}" --out-root "${OUT_ROOT}" &
  PID_BASE="$!"
  CUDA_VISIBLE_DEVICES=0 python3 "${RUNNER}" --stage soup_and_finalize --skip-base-rag \
    --suite "${SUITE_CONFIG}" --dataset-root "${DATASET_ROOT}" --out-root "${OUT_ROOT}" &
  PID_FINAL="$!"
  ACTIVE_PIDS=("${PID_BASE}" "${PID_FINAL}")
  wait "${PID_BASE}"
  wait "${PID_FINAL}"
  ACTIVE_PIDS=()
else
  echo "[RunPod v14] 단일 GPU 순차 체크포인트 실행"
  CUDA_VISIBLE_DEVICES=0 python3 "${RUNNER}" --stage all_single_gpu \
    --suite "${SUITE_CONFIG}" --dataset-root "${DATASET_ROOT}" --out-root "${OUT_ROOT}"
fi

echo "[RunPod v14] 전 단계 정상 완료 ($(date -Iseconds))"
