"""SFT 노트북 결과 → 팀 채점기(#16 기준) 채점 과제 / 채점 결과 → score.json. 평가 모델은 사람이 돌린다(예: Gemini).

사용(저장소 루트, PC):
  python experimentals/Riddlerio/sft/judge_packets.py export  <Colab에서 받은 zip 또는 폴더>
  python experimentals/Riddlerio/sft/judge_packets.py collect <같은 폴더> --name p0.mine --judged <평가 결과 폴더> --model <평가 모델 이름> [--revision ...]

- export: 폴더 안의 p0.mine / p0.dev / label.mine(교정 정답) / sft.dev 예측 중 있는 것마다 judge/<이름>/judge_input/batch_*.jsonl 을 만든다.
  채점표·등급 정책은 팀 공통(configs/evaluation/v1: answer-key, judge.md, policy.json)을 쓰므로 #16과 같은 기준이다.
- 평가 모델에는 pure_llm 지시(configs/evaluation/v1/pure_judge.md + calibration-anchors.json 6-앵커, PR #18)를
  시스템 지시로 주고, 묶음의 한 줄마다 {"request_id": ..., "result": {...pure_judge.md 형식...}} 한 줄을 *.jsonl 로 돌려받는다.
- collect: 그 결과를 모아 judge/<이름>/score.json 을 만든다. Colab 런타임의 같은 경로(out/judge/<이름>/score.json)에 올리면 노트북이 이어서 돈다.
- P0와 SFT 답은 반드시 같은 평가 모델·설정으로 채점한다(team guide: 같은 Judge로 비교).
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TEAM_JUDGE = REPO / "experimentals/Riddlerio/rag-baseline-14b/team_judge.py"
RUNS = ("p0.mine", "p0.dev", "label.mine", "sft.dev", "p0.train", "sft.train")  # label.mine = 교정 정답 검증용, *.train = 학습 문항 재풀이


def run_dir(path: Path) -> Path:
    """zip이면 옆 폴더에 풀고, 예측 파일이 있는 폴더를 돌려준다."""
    if path.suffix == ".zip":
        dest = path.with_suffix("")
        if not dest.exists():
            zipfile.ZipFile(path).extractall(dest)
        path = dest
    hits = sorted({p.parent for p in path.rglob("*.predictions.jsonl")})
    if len(hits) != 1:
        sys.exit(f"예측 파일 폴더를 하나로 정할 수 없음: {hits or '없음'}")
    return hits[0]


def team(*args: str) -> None:
    subprocess.run([sys.executable, str(TEAM_JUDGE), *args, "--repo", str(REPO)], check=True)


def export(a):
    d = run_dir(Path(a.path))
    done = []
    for name in RUNS:
        pred, out = d / f"{name}.predictions.jsonl", d / "judge" / name
        if not pred.exists() or out.exists():
            continue  # 없는 예측이나 이미 만든 과제는 건너뜀(덮어쓰지 않음)
        team("export", "--mode", "oracle", "--split", "dev", "--run", str(pred), "--out", str(out))
        done.append(name)
    print(f"{d}\n만든 과제: {done or '없음(이미 있거나 예측 없음)'}")


def collect(a):
    out = run_dir(Path(a.path)) / "judge" / a.name
    if not (out / "packet.json").exists():
        sys.exit(f"{out} 에 과제가 없음. export 먼저")
    # 평가 모델에는 pure_llm 지시(pure_judge.md + 6-앵커)를 준다(팀 PR #18). P0·SFT 모두 같은 모드.
    team("collect", "--out", str(out), "--judged", a.judged, "--model", a.model, "--revision", a.revision,
         "--judge-mode", "pure_llm")
    print(f"→ {out / 'score.json'} (Colab: out/judge/{a.name}/score.json 로 올림)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("export"); e.add_argument("path")
    c = s.add_parser("collect"); c.add_argument("path")
    c.add_argument("--name", required=True, choices=RUNS)
    c.add_argument("--judged", required=True); c.add_argument("--model", required=True)
    c.add_argument("--revision", default="manual")
    a = p.parse_args()
    {"export": export, "collect": collect}[a.cmd](a)
