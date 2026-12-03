"""temperature 0.2 확인 입력: 최종 설정(FW) 입력 80개를 글자까지 그대로 두고 generation의 temperature만 0 → 0.2로 바꾼다. 계획은 report.md "새 문항 확인(개발 3세트)과 temperature 0.2 확인".
question_id: T02 = 1600000 + 원래 ID. 호출은 run_dev.py --generation-from-file (seed 42 유지).
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/rag-next/build_prompts_t02.py → base-run/exp_t02/prompts_t02.jsonl (있으면 멈춤)"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "base-run"
OUT = BASE / "exp_t02" / "prompts_t02.jsonl"


def main() -> None:
    assert not OUT.exists(), f"{OUT} 이미 있음"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fw = {}
    for run in ("exp_dev40_new", "exp_rag_next"):
        for l in (BASE / run / "prompts_rn.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r["setting"] == "FW":
                fw[r["orig_question_id"]] = r
    assert len(fw) == 80
    with OUT.open("w", encoding="utf-8") as f:
        for q, r in sorted(fw.items()):
            assert r["generation"]["temperature"] == 0
            f.write(json.dumps({**r, "question_id": 1600000 + q, "setting": "T02", "generation": {**r["generation"], "temperature": 0.2}}, ensure_ascii=False) + "\n")
    print("T02 80개 저장(FW와 입력·지시 같음, temperature만 0.2)")


if __name__ == "__main__":
    main()
