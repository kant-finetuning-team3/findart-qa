"""개발 3세트(40문항) 선정(새 문항 확인용). 규칙은 report.md "새 문항 확인(개발 3세트)"에 실행 전에 적은 그대로다. select_dev2.py와 시드(43)·제외 대상(개발 2세트 추가)만 다르다.
- 검증용 절반(tune_grid.py와 같은 지문 단위 분할, 시드 42) 질문 중
- 개발 40문항·3차 101문항(sft_exclude.json)·개발 2세트의 지문과 겹치지 않음
- 지문당 1문항, 시드 43 무작위 40개. 회사명 유무로 거르지 않는다. 참고 답변·검색 결과는 읽지 않는다.
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/rag-next/select_dev3.py → docs/개발문항-3세트-목록.json (있으면 멈춤)"""
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval-bm25"))
from run_retrieval import expected_id

ROOT = HERE.parents[2]
PREPARED = ROOT / "data" / "prepared"
OUT = ROOT.parent / "docs" / "개발문항-3세트-목록.json"


def main() -> None:
    assert not OUT.exists(), f"{OUT} 이미 있음"
    rows = [json.loads(l) for l in (PREPARED / "qa_train_dev_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    gold_ids = sorted({expected_id(r) for r in rows})
    random.Random(42).shuffle(gold_ids)
    valid_set = set(gold_ids[len(gold_ids) // 2:])
    dev40 = set(json.loads((ROOT.parent / "docs" / "개발문항-40-목록.json").read_text(encoding="utf-8"))["question_ids"])
    dev2 = set(json.loads((ROOT.parent / "docs" / "개발문항-2세트-목록.json").read_text(encoding="utf-8"))["question_ids"])
    banned = {expected_id(r) for r in rows if r["question_id"] in dev40 | dev2}
    banned |= set(json.loads((ROOT.parent / "base-run" / "exp3" / "sft_exclude.json").read_text(encoding="utf-8"))["document_ids"])
    by_passage = {}
    for r in sorted(rows, key=lambda x: x["question_id"]):
        g = expected_id(r)
        if g in valid_set and g not in banned:
            by_passage.setdefault(g, []).append(r["question_id"])
    rng = random.Random(43)
    passages = sorted(by_passage)
    rng.shuffle(passages)
    picked = sorted(rng.choice(by_passage[p]) for p in passages[:40])
    assert len(picked) == len(set(picked)) == 40
    ids_sha = hashlib.sha256(json.dumps(picked).encode()).hexdigest()
    OUT.write_text(json.dumps({"status": "새 문항 확인용 개발 3세트. 결과 보기 전 규칙으로 선정(2026-12-02). SFT 학습에 넣지 않는다",
                               "rule": "검증용 절반 지문, 개발 40·3차 101·개발 2세트 지문 제외, 지문당 1문항, 시드 43 무작위 40개",
                               "pool": {"valid_passages_left": len(by_passage)}, "question_ids": picked, "ids_sha256": ids_sha},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(by_passage), "지문 중 40개 선정", ids_sha[:16])


if __name__ == "__main__":
    main()
