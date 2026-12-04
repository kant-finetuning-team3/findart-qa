"""Render the standalone Colab Dev notebook with the Test notebook's inference and checkpoint cells."""
from pathlib import Path
from pprint import pformat
import json

import yaml

HERE = Path(__file__).resolve().parent


def build():
    defaults = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    source = HERE.parent / "baseline_inference" / "baseline.ipynb"
    notebook = json.loads(source.read_bytes())
    notebook["metadata"].get("colab", {}).pop("gpuType", None)
    install_cell = next(cell for cell in notebook["cells"] if cell["id"] == "install")
    install_source = "".join(install_cell["source"])
    package_install = install_source[install_source.index("!pip install "):]
    replacements = {
        "intro": """# FinDart 개인 Dev · 현재 baseline과 후보 비교

첫 라운드의 baseline은 고정 설정 **init**이다. Train/Dev에서 시드로 고른 같은 문항과 지문에 현재 baseline과 새 후보를 적용한다. 두 결과를 WSL에서 채점한 뒤 채택한 Dev 실행 설정을 다음 baseline으로 지정한다. 마지막에 선택한 한 버전만 Test에 넘긴다. [실행·채점·채택 안내](report.md)

VS Code에서 Colab의 L4 또는 A100 GPU 커널을 선택한 뒤 위에서부터 실행한다.""",
        "install-help": """## 1. GPU 확인과 패키지 설치

할당된 GPU를 확인하고 고정 버전의 패키지를 설치한다. Colab이 재시작을 요청하면 커널을 재시작한 뒤 위에서부터 실행한다.""",
        "install": '''import subprocess
from importlib.metadata import version

try:
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
except (FileNotFoundError, subprocess.CalledProcessError) as error:
    raise RuntimeError("Colab에서 L4 또는 A100 GPU 커널을 선택하세요.") from error
print("할당된 GPU", gpu_name, flush=True)
if {"L4", "A100"}.isdisjoint(gpu_name.replace("-", " ").split()):
    raise RuntimeError(f"할당된 GPU는 {gpu_name}입니다. Colab에서 L4 또는 A100을 선택하세요.")

''' + package_install,
        "settings-help": """## 2. Dev 표본과 이번 후보 설정

첫 라운드는 `CURRENT_BASELINE_FILE = None`으로 시작한다. 후보는 현재 baseline의 설정을 상속한다. `DEV_SEED = None`이면 설정 셀을 실행할 때마다 새 표본을 뽑는다. 이전 표본을 재현하거나 중단된 라운드를 재개하려면 출력된 시드 또는 `run_settings.json`의 `dev_seed` 숫자를 입력한다.""",
        "settings": f'''from pathlib import Path
from secrets import randbits

DEV_SIZE = {defaults["dev_size"]}
DEV_SEED = {defaults["dev_seed"]!r}
if DEV_SEED is None:
    DEV_SEED = randbits(32)
print("이번 Dev 표본 시드", DEV_SEED)
CURRENT_BASELINE_FILE = None  # 다음 라운드 예: Path("/content/current_baseline.json")
CANDIDATE_PROMPT = {defaults["candidate_prompt"]!r}       # None이면 현재 baseline의 프롬프트 유지
CANDIDATE_GENERATION = {pformat(defaults["candidate_generation"])}  # 현재 baseline에서 바꿀 항목
SAVE_TO_DRIVE = False
UPLOADED_PREPARED = Path("/content/data/prepared")''',
        "stage": '''import random

split = "dev"
qa_filename = "qa_train_dev_candidates.jsonl"
pool_ids_sha256 = "97c2c978ba3a2cce1f10a5c04c34d97fe0d576f854bab8ffa4cd894865cc5813"
current, selected_dev_run = load_dev_baseline(CURRENT_BASELINE_FILE)
candidate = make_policy(
    current["system_prompt"] if CANDIDATE_PROMPT is None else CANDIDATE_PROMPT,
    {**current["generation"], **CANDIDATE_GENERATION},
)
if current == candidate:
    raise ValueError("후보와 현재 baseline의 설정이 같습니다. 이번 라운드에서 바꿀 값을 지정하세요.")
policies = {"baseline": current, "candidate": candidate}
sample_metadata = {"dev_seed": DEV_SEED, "dev_size": DEV_SIZE}

def select_ids(sorted_pool):
    if type(DEV_SIZE) is not int or not 1 <= DEV_SIZE <= len(sorted_pool) or type(DEV_SEED) is not int:
        raise ValueError("DEV_SIZE는 풀 안의 양의 정수, DEV_SEED는 정수로 지정하세요.")
    return sorted(random.Random(DEV_SEED).sample(sorted_pool, DEV_SIZE))''',
        "data-help": """## 3. Dev 표본 확정

`qa_train_dev_candidates.jsonl`에서 질문 ID 순으로 정렬한 전체 풀을 대상으로 중복 없이 무작위 추출한다. 기본값은 12,016문항 중 30문항이다. 두 실행 ZIP의 `dev_ids.json`에는 똑같은 목록이 저장된다. 동일한 시드·크기·데이터로 다시 열면 같은 문항이 선택된다.""",
        "model-help": """## 4. 모델 로드

선택한 GPU에 고정 리비전의 Qwen3-14B NF4 모델을 BF16 연산으로 로드한다. 모델 로드 길이는 8,192토큰이다.""",
        "predict-help": """## 5. 현재 baseline과 후보 답변 생성

한 GPU에서 모델을 한 번 로드해 기준과 후보를 순서대로 실행한다. 같은 GPU 종류·소프트웨어 버전·설정·표본이면 저장된 성공 응답을 재사용한다. 다른 런타임에서는 같은 Drive를 연결하거나 이전 ZIP을 복원한다.""",
        "export-help": """## 6. 두 결과 채점과 baseline 선택

출력에 표시되는 baseline·candidate 각각의 ZIP을 WSL의 `data/experiments/` 아래에 푼다. 같은 Dev 키로 두 응답을 채점한 뒤 개선·회귀 문항을 확인한다. 후보를 채택하면 그 ZIP의 `run_settings.json`을 다음 라운드의 `CURRENT_BASELINE_FILE`로 사용한다. 기존 baseline을 유지하기로 했으면 기존 설정을 계속 사용한다. [채점과 다음 라운드](report.md#채점하고-다음-baseline-선택)""",
    }
    for cell in notebook["cells"]:
        if cell["id"] in replacements:
            cell["source"] = replacements[cell["id"]].splitlines(keepends=True)
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    (HERE / "dev_tuning.ipynb").write_text(build(), encoding="utf-8")
