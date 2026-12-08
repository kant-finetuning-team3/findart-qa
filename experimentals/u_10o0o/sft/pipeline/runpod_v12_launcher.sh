#!/usr/bin/env bash
# FinDart QA v12_p0_final — RunPod 무인 백그라운드 실행 + 대용량 VRAM(RTX PRO 6000 등) 자동 병렬화 + 완료/오류 시 자동 Pod 정지
# 사용법 (RunPod 터미널에서 1줄 실행):
#   bash /workspace/findart-qa/experimentals/u_10o0o/sft/pipeline/runpod_v12_launcher.sh
#
# 선택 환경변수:
#   PARALLEL_WORKERS=auto     (기본값: VRAM>=64GiB면 2병렬, >=90GiB도 안전하게 2병렬; 수동으로 1/2/4 지정 가능)
#   POD_FINISH_ACTION=stop    (기본값, 권장: GPU 요금 즉시 $0 정지 + /workspace 결과 보존)
#   POD_FINISH_ACTION=remove  (Network Volume 사용 시에만 권장: 정상 완료 시 Pod 완전 삭제)
#   MAX_HOURS=10              (기본 10시간 안전 워치독: 초과 시 강제 stop으로 과금 방지)
#   SKIP_TEST200=0            (1이면 Dev-1/Dev-2까지만 실행)

set -euo pipefail

# RunPod 비대화형 SSH에서도 RUNPOD_POD_ID·RUNPOD_API_KEY를 자동 로드한다.
if [[ -f /etc/rp_environment ]]; then
  set +u
  # shellcheck disable=SC1091
  source /etc/rp_environment
  set -u
fi
export PIP_BREAK_SYSTEM_PACKAGES=1

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-${WORKSPACE_DIR}/findart-qa}"
RUN_GROUP="u_10o0o_sft_v12_p0_final"
SUITE_CONFIG="experimentals/u_10o0o/sft/pipeline/configs/v12_p0_final_suite.json"
DATASET_ROOT="data/experiments/u_10o0o/${RUN_GROUP}/datasets"
OUT_ROOT="${OUT_ROOT:-${WORKSPACE_DIR}/v12_p0_final_out/runs}"
LOG_FILE="${LOG_FILE:-${WORKSPACE_DIR}/v12_p0_final.log}"
DONE_FILE="${WORKSPACE_DIR}/v12_p0_final_DONE.txt"
POD_FINISH_ACTION="${POD_FINISH_ACTION:-stop}"
MAX_HOURS="${MAX_HOURS:-10}"
SKIP_TEST200="${SKIP_TEST200:-0}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-auto}"
TMUX_SESSION="${TMUX_SESSION:-v12_p0}"

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# 1) 기본 호출 시 tmux(또는 setsid nohup)로 완전히 분리된 백그라운드 워커를 띄우고 즉시 반환한다.
if [[ "${1:-}" != "--worker" ]]; then
  mkdir -p "${WORKSPACE_DIR}" "${OUT_ROOT}"
  if [[ ! -f "${REPO_DIR}/experimentals/u_10o0o/sft/pipeline/run_v12_p0_final.py" ]]; then
    BUNDLE_CAND="${WORKSPACE_DIR}/colab_v12_p0_final_bundle.zip"
    if [[ -f "${BUNDLE_CAND}" ]]; then
      echo "[RunPod] 번들 자동 해제: ${BUNDLE_CAND} -> ${REPO_DIR}"
      mkdir -p "${REPO_DIR}"
      python3 -m zipfile -e "${BUNDLE_CAND}" "${REPO_DIR}"
    else
      echo "[오류] ${REPO_DIR} 또는 ${BUNDLE_CAND}를 찾을 수 없습니다." >&2
      exit 1
    fi
  fi

  echo "============================================================"
  echo "[RunPod v12] 무인 백그라운드 실행 준비"
  echo "  - REPO_DIR          : ${REPO_DIR}"
  echo "  - OUT_ROOT (영구볼륨): ${OUT_ROOT}"
  echo "  - LOG_FILE          : ${LOG_FILE}"
  echo "  - PARALLEL_WORKERS  : ${PARALLEL_WORKERS}"
  echo "  - POD_FINISH_ACTION : ${POD_FINISH_ACTION} (RUNPOD_POD_ID=${RUNPOD_POD_ID:-미감지})"
  echo "  - MAX_HOURS 워치독   : ${MAX_HOURS}시간"
  echo "============================================================"

  if [[ -z "${RUNPOD_POD_ID:-}" ]]; then
    echo "[경고] RUNPOD_POD_ID 환경변수가 없어 자동 정지가 생략될 수 있습니다(RunPod Pod 내부에서 실행하세요)."
  else
    if [[ -n "${RUNPOD_API_KEY:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      runpodctl config --apiKey "${RUNPOD_API_KEY}" >/dev/null 2>&1 || true
    fi
    echo "[확인] RUNPOD_POD_ID(${RUNPOD_POD_ID}) 감지 완료 — 종료 시 자동 정지 무장됨(runpodctl + GraphQL 이중 안전장치)."
  fi

  WORKER_CMD="RUNPOD_POD_ID='${RUNPOD_POD_ID:-}' WORKSPACE_DIR='${WORKSPACE_DIR}' REPO_DIR='${REPO_DIR}' OUT_ROOT='${OUT_ROOT}' LOG_FILE='${LOG_FILE}' POD_FINISH_ACTION='${POD_FINISH_ACTION}' MAX_HOURS='${MAX_HOURS}' SKIP_TEST200='${SKIP_TEST200}' PARALLEL_WORKERS='${PARALLEL_WORKERS}' bash '${SCRIPT_PATH}' --worker"

  if command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
      echo "[경고] 이미 실행 중인 tmux 세션 '${TMUX_SESSION}'이 있습니다."
      echo "       확인: tmux attach -t ${TMUX_SESSION}  |  로그: tail -f ${LOG_FILE}"
      exit 0
    fi
    tmux new-session -d -s "${TMUX_SESSION}" "bash -c \"${WORKER_CMD} 2>&1 | tee -a '${LOG_FILE}'\""
    echo "[시작 완료] tmux 세션 '${TMUX_SESSION}'에서 백그라운드 실행 중입니다."
    echo "  - 실시간 로그 보기 : tail -f ${LOG_FILE}"
    echo "  - 세션 접속        : tmux attach -t ${TMUX_SESSION} (나갈 때 Ctrl+B 후 D)"
  else
    setsid nohup bash -c "${WORKER_CMD}" </dev/null >>"${LOG_FILE}" 2>&1 &
    WORKER_PID=$!
    echo "[시작 완료] setsid+nohup 백그라운드 실행 중 (PID=${WORKER_PID})."
    echo "  - 실시간 로그 보기 : tail -f ${LOG_FILE}"
  fi

  echo ""
  echo ">>> 이제 브라우저·SSH를 닫고 노트북을 꺼도 끝까지 실행되며,"
  echo ">>> 완료(또는 오류) 시 /workspace에 결과 ZIP 저장 후 Pod가 자동으로 ${POD_FINISH_ACTION} 됩니다."
  exit 0
fi

# 2) 백그라운드 워커 본문: 영구 볼륨 캐시 설정 + Blackwell(sm_120) 자동 점검 + 병렬 실행 + 자동 정지.
export HF_HOME="${WORKSPACE_DIR}/.cache/huggingface"
export PIP_CACHE_DIR="${WORKSPACE_DIR}/.cache/pip"
export TMPDIR="${WORKSPACE_DIR}/.tmp"
export PYTHONUNBUFFERED=1
mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}" "${TMPDIR}" "${OUT_ROOT}"

WATCHDOG_PID=""
CHILD_PIDS=()

stop_or_remove_pod() {
  local exit_code="$1"
  set +eu
  if [[ -n "${WATCHDOG_PID}" ]]; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  for cpid in "${CHILD_PIDS[@]:-}"; do
    if [[ -n "${cpid}" ]]; then
      kill "${cpid}" 2>/dev/null || true
    fi
  done

  echo "[RunPod] 종료 처리 시작 (exit_code=${exit_code}, 시각=$(date -Iseconds))"

  # 완료된 예측·요약·우승 어댑터를 /workspace 영구 볼륨에 ZIP 패키징한다.
  python3 - "${OUT_ROOT}" "${WORKSPACE_DIR}" "${exit_code}" "${DONE_FILE}" <<'PY'
import json, pathlib, sys, time, zipfile

out_root = pathlib.Path(sys.argv[1])
ws_dir = pathlib.Path(sys.argv[2])
exit_code = int(sys.argv[3])
done_file = pathlib.Path(sys.argv[4])

pred_zip = ws_dir / "v12_p0_final_predictions.zip"
if out_root.is_dir():
    with zipfile.ZipFile(pred_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in sorted(out_root.rglob("*")):
            if sub.is_file() and sub.suffix in (".jsonl", ".json", ".md") and not sub.name.endswith(".partial.jsonl"):
                zf.write(sub, sub.relative_to(out_root.parent).as_posix())
    print(f"[RunPod] 경량 예측 ZIP 저장 완료: {pred_zip} ({pred_zip.stat().st_size/1024:.1f} KiB)", flush=True)

    lock_p = out_root / "v12_winner_lock.json"
    if lock_p.is_file():
        winners = json.loads(lock_p.read_text(encoding="utf-8")).get("winners") or []
        ad_zip = ws_dir / "v12_p0_final_winners_adapters.zip"
        with zipfile.ZipFile(ad_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rid in winners:
                ad_dir = out_root / "dev1_runs" / rid / "adapter"
                if ad_dir.is_dir():
                    for sub in sorted(ad_dir.rglob("*")):
                        if sub.is_file():
                            zf.write(sub, sub.relative_to(out_root.parent).as_posix())
        print(f"[RunPod] 우승 어댑터 ZIP 저장 완료: {ad_zip} ({ad_zip.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

done_file.write_text(
    f"finished_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\nexit_code={exit_code}\npred_zip={pred_zip}\n",
    encoding="utf-8",
)
PY
  sync || true

  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "[RunPod] 15초 대기 후 Pod 자동 할당 해제(${POD_FINISH_ACTION})를 실행합니다..."
    sleep 15
    if [[ -n "${RUNPOD_API_KEY:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      runpodctl config --apiKey "${RUNPOD_API_KEY}" >/dev/null 2>&1 || true
    fi
    if [[ "${POD_FINISH_ACTION}" == "remove" && "${exit_code}" -eq 0 ]]; then
      echo "[RunPod] 실행: runpodctl remove pod ${RUNPOD_POD_ID}"
      runpodctl remove pod "${RUNPOD_POD_ID}" || runpodctl delete pod "${RUNPOD_POD_ID}" || runpodctl stop pod "${RUNPOD_POD_ID}" || true
    else
      echo "[RunPod] 실행: runpodctl stop pod ${RUNPOD_POD_ID}"
      if ! runpodctl stop pod "${RUNPOD_POD_ID}"; then
        # runpodctl 실패 시 GraphQL API로 직접 podStop을 호출하는 이중 안전장치.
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
  else
    echo "[RunPod] RUNPOD_POD_ID 미감지로 Pod 자동 정지를 건너뜁니다."
  fi
}

trap 'stop_or_remove_pod $?' EXIT

# 최대 실행 시간 초과 시 무한 과금을 막는 백그라운드 안전 워치독을 띄운다.
if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
  (
    sleep "$((MAX_HOURS * 3600))"
    echo "[RunPod 워치독] 최대 허용 시간(${MAX_HOURS}시간) 초과로 Pod를 강제 정지합니다." >>"${LOG_FILE}"
    runpodctl stop pod "${RUNPOD_POD_ID}" >>"${LOG_FILE}" 2>&1 || true
  ) &
  WATCHDOG_PID=$!
fi

cd "${REPO_DIR}"

echo "[RunPod] GPU · BF16 · CUDA 커널 호환성 점검 ($(date -Iseconds))"
if ! python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA GPU가 감지되지 않았습니다."
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU[{i}]: {p.name} | VRAM={p.total_memory/(1024**3):.1f} GiB | cc={p.major}.{p.minor} | bf16={torch.cuda.is_bf16_supported()}", flush=True)
assert torch.cuda.is_bf16_supported(), "BF16 미지원 GPU입니다."
# RTX PRO 6000(Blackwell sm_120) 등 최신 GPU의 실제 커널 실행 가능 여부를 사전 검증한다.
x = torch.randn((16, 16), device="cuda", dtype=torch.bfloat16)
_ = (x @ x.T).sum().item()
print(f"  CUDA 커널 실행 검증 통과 (torch={torch.__version__}, cuda={torch.version.cuda})", flush=True)
PY
then
  echo "[RunPod] 현재 PyTorch가 이 GPU 아키텍처(예: Blackwell sm_120)를 미지원합니다. CUDA 12.8 PyTorch로 자동 업그레이드합니다..."
  python3 -m pip install -q --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  python3 -m pip install -q --upgrade bitsandbytes
  python3 - <<'PY'
import torch
x = torch.randn((16, 16), device="cuda", dtype=torch.bfloat16)
_ = (x @ x.T).sum().item()
print(f"  업그레이드 후 CUDA 커널 검증 통과 (torch={torch.__version__}, cuda={torch.version.cuda})", flush=True)
PY
fi

echo "[RunPod] 패키지 설치 및 핵심 단위 테스트 점검"
if [[ -f "pyproject.toml" ]]; then
  python3 -m pip install -q --no-deps -e .
fi
python3 - <<'PY'
import importlib.util, subprocess, sys
if importlib.util.find_spec("unsloth") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "unsloth"])
if importlib.util.find_spec("bitsandbytes") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"])
# unsloth가 torch를 업그레이드하면서 torchvision/torchaudio 버전이 어긋난 경우 자동 정합한다.
try:
    from unsloth import FastLanguageModel  # noqa: F401
    print("  unsloth FastLanguageModel 임포트 검증 통과", flush=True)
except Exception as exc:
    print(f"  [복구] unsloth 임포트 충돌 감지({exc}) -> torchvision/torchaudio 재정합 중...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torchvision", "torchaudio"])
    from unsloth import FastLanguageModel  # noqa: F401
    print("  [복구 완료] unsloth FastLanguageModel 임포트 검증 통과", flush=True)
PY

python3 -m unittest discover -s experimentals/u_10o0o/sft/pipeline/tests -k test_v12 -k test_svd_lora_delta -v

# 단일 GPU에서는 Unsloth 스마트 활성화 캐시(31/40층)가 400W 연산과 VRAM 절반 이상을 포화시키므로
# OOM 방지를 위해 기본 1워커로 실행하고, 명시적으로 PARALLEL_WORKERS=2 지정 시에만 병렬화한다.
VRAM_GIB="$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)))')"
if [[ "${PARALLEL_WORKERS}" == "auto" ]]; then
  EFFECTIVE_WORKERS=1
else
  EFFECTIVE_WORKERS="${PARALLEL_WORKERS}"
fi
echo "[RunPod] 감지 VRAM=${VRAM_GIB} GiB -> 실행 워커 수=${EFFECTIVE_WORKERS}"

# 병렬 워커 간 HF 다운로드 경합을 막기 위해 베이스 모델을 1회 사전 캐싱한다.
if [[ "${EFFECTIVE_WORKERS}" -ge 2 ]]; then
  echo "[RunPod] 병렬 실행 전 베이스 모델 사전 캐싱 시작..."
  python3 - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
cfg = json.loads(Path("configs/sft-baseline/v1.json").read_text(encoding="utf-8"))
path = snapshot_download(repo_id=cfg["model"], revision=cfg["revision"])
print(f"  모델 사전 캐싱 완료: {cfg['model']}@{cfg['revision'][:8]} -> {path}", flush=True)
PY

  run_arm_wave() {
    local wave_name="$1"
    shift
    local arms=("$@")
    local pids=()
    local logs=()
    echo "[RunPod] ${wave_name} 병렬 시작: ${arms[*]} ($(date -Iseconds))"
    for arm in "${arms[@]}"; do
      local wlog="${WORKSPACE_DIR}/v12_worker_${arm}.log"
      local wdir="${WORKSPACE_DIR}/.worker_cwd_${arm}"
      mkdir -p "${wdir}/.triton" "${wdir}/.tmp"
      logs+=("${wlog}")
      (
        cd "${wdir}"
        TRITON_CACHE_DIR="${wdir}/.triton" TMPDIR="${wdir}/.tmp" \
          python3 "${REPO_DIR}/experimentals/u_10o0o/sft/pipeline/run_v12_p0_final.py" \
            --suite-config "${REPO_DIR}/${SUITE_CONFIG}" \
            --dataset-root "${REPO_DIR}/${DATASET_ROOT}" \
            --out-root "${OUT_ROOT}" \
            --only-arm "${arm}"
      ) >"${wlog}" 2>&1 &
      local pid=$!
      pids+=("${pid}")
      CHILD_PIDS+=("${pid}")
      echo "  - 워커 시작: ${arm} (PID=${pid}, log=${wlog})"
    done

    local failed=0
    for idx in "${!pids[@]}"; do
      if ! wait "${pids[$idx]}"; then
        echo "[오류] 워커 실패: ${arms[$idx]} (마지막 로그 30줄):" >&2
        tail -n 30 "${logs[$idx]}" >&2 || true
        failed=1
      else
        echo "  - 워커 완료: ${arms[$idx]} ($(date -Iseconds))"
      fi
    done
    CHILD_PIDS=()
    if [[ "${failed}" -ne 0 ]]; then
      return 1
    fi
  }

  if [[ "${EFFECTIVE_WORKERS}" -ge 4 ]]; then
    run_arm_wave "Wave-All(4병렬)" \
      "v12_a1_core280_lr1e4_e2" \
      "v12_a2_core280_lr6e5_e25" \
      "v12_a3_wide420_lr8e5_e2" \
      "v12_a4_wide420_lr1e4_kl002"
  else
    run_arm_wave "Wave-1(2병렬)" \
      "v12_a1_core280_lr1e4_e2" \
      "v12_a2_core280_lr6e5_e25"
    run_arm_wave "Wave-2(2병렬)" \
      "v12_a3_wide420_lr8e5_e2" \
      "v12_a4_wide420_lr1e4_kl002"
  fi
fi

echo "[RunPod] v12_p0_final 통합 단계(Stage 2 Soup · Stage 3 Dev-2 · Stage 4 Test-200) 실행 ($(date -Iseconds))"
if [[ "${SKIP_TEST200}" == "1" ]]; then
  python3 experimentals/u_10o0o/sft/pipeline/run_v12_p0_final.py \
    --suite-config "${SUITE_CONFIG}" \
    --dataset-root "${DATASET_ROOT}" \
    --out-root "${OUT_ROOT}" \
    --skip-test200
else
  python3 experimentals/u_10o0o/sft/pipeline/run_v12_p0_final.py \
    --suite-config "${SUITE_CONFIG}" \
    --dataset-root "${DATASET_ROOT}" \
    --out-root "${OUT_ROOT}"
fi

echo "[RunPod] v12_p0_final 전체 파이프라인 정상 완료 ($(date -Iseconds))"
