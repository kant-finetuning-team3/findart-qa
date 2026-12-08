"""이미 Gemini로 채점한 P0 답을 실험끼리 모아(pool) 학습 데이터와 공통 Dev를 만든다. GPU 없이 PC에서 실행.

  python -m experimentals.Riddlerio.sft.pooled mine     --config configs/big.yaml --judge-root <SFT_exp_judge> --out <SFT_exp_judge>/pool2
  (Colab notebooks/pool2_mine.ipynb로 P0 생성 → pool2를 Gemini로 채점, judge_packets.py collect)
  python -m experimentals.Riddlerio.sft.pooled prepare  --config <설정> --judge-root <SFT_exp_judge> --out <폴더>
  (out/label.mine 묶음을 Gemini로 채점하고 judge_packets.py collect)
  python -m experimentals.Riddlerio.sft.pooled finalize --config <설정> --judge-root <SFT_exp_judge> --out <폴더>

- 학습 후보: TRAIN_SOURCES의 P0 채점(같은 P0·greedy·Judge)을 합쳐, 대상 오류 태그가 있으면 대상, 대상 태그 없이 완전 충족이면 정상.
- 교정 정답: dataset.build_target. 이미 같은 답이 다른 실험에서 Gemini로 검증됐으면 그 판정을 다시 쓰고, 나머지만 out/label.mine로 채점한다.
- 공통 Dev: DEV_SOURCES의 P0 Dev 답을 합친 세트. 기준선 채점(score)을 그대로 쓰고, 어댑터 답만 새로 생성·채점한다.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from random import Random

from experimentals.Riddlerio.sft import dataset as ds

TRAIN_SOURCES = [("calc_direction", "p0.mine"), ("target_period", "p0.mine"), ("omission_v1", "p0.train")]
DEV_SOURCES = [("calc_direction", "p0.dev"), ("target_period", "p0.dev"), ("omission_v1", "p0.dev")]
PRED_FILE = {"p0.mine": "p0.mine.predictions.jsonl", "p0.dev": "p0.dev.predictions.jsonl",
             "p0.train": "p0.train.predictions.jsonl"}


def pool(root, sources):
    """{question_id: (등급, 오류 태그, P0 예측)} — 앞 출처가 우선. 같은 P0 설정이라 출처가 달라도 같은 답이다."""
    out = {}
    for folder, name in sources:
        score = root / folder / "judge" / name / "score.json"
        if not score.exists():   # mine 단계에서는 새 출처가 아직 채점 전
            continue
        preds = {p["question_id"]: p for p in ds.read_jsonl(root / folder / PRED_FILE[name])}
        for q, (grade, errors) in ds.judge_labels(score).items():
            if q not in out and grade is not None:
                out[q] = (grade, errors, preds[q])
    return out


def known_labels(root):
    """이미 Gemini로 검증한 교정 정답 {(question_id, 답): 등급}."""
    known = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):   # 모든 실험 폴더의 검증 결과를 함께 쓴다
        if not (d / "judge/label.mine/score.json").exists():
            continue
        answers = {p["question_id"]: p["answer"] for p in ds.read_jsonl(d / "label.mine.predictions.jsonl")}
        for q, (grade, _) in ds.judge_labels(d / "judge/label.mine/score.json").items():
            known[(q, answers[q])] = grade
    return known


def setup(a):
    cfg = ds.load_config(a.config)
    corpus, key, baseline = ds.load_inputs(cfg)
    train_ids, dev_ids = ds.make_split(corpus, cfg)
    root, out = Path(a.judge_root), Path(a.out)
    src = cfg.get("pool", {})
    train, dev = pool(root, src.get("train", TRAIN_SOURCES)), pool(root, src.get("dev", DEV_SOURCES))
    ds.require(set(train) <= set(train_ids) and set(dev) <= set(dev_ids), "모은 문항이 현재 train/dev 분리와 다름")
    return cfg, corpus, key, baseline, train, dev, root, out


def targets(cfg, corpus, key, train):
    want = set(cfg["target"]["errors"])
    rows = []
    for q in sorted(q for q, (_, errors, _) in train.items() if want & set(errors)):
        answer, source = ds.build_target(corpus.qa[q], key[q])
        rows.append({"question_id": q, "answer": answer, "source": source})
    return rows


def mine(a):
    """아직 P0로 안 푼 train·dev 문항을 골라 out/mine_ids.json에 쓴다(Colab에서 P0 생성 → Gemini 채점 → pool에 추가).
    수치 사실 문항(②④ 오류가 주로 나옴)을 남김없이 먼저 넣고, 모자라면 나머지에서 무작위로 채운다."""
    cfg, corpus, key, baseline, train, dev, root, out = setup(a)
    train_ids, dev_ids = ds.make_split(corpus, cfg)
    rng, n = Random(cfg["split"]["seed"]), cfg["mine"]

    def choose(ids, used, k):
        fresh = [q for q in ids if q not in used]
        num = [q for q in fresh if ds.numeric_facts(key[q])]
        rest = [q for q in fresh if not ds.numeric_facts(key[q])]
        return sorted(num[:k] + rng.sample(rest, max(k - len(num), 0)))

    ids = {"train": choose(train_ids, set(train), n["train"]), "dev": choose(dev_ids, set(dev), n["dev"])}
    ds.require(not set(ids["train"]) & set(train) and not set(ids["dev"]) & set(dev), "이미 푼 문항이 섞임")
    out.mkdir(parents=True, exist_ok=True)
    (out / "mine_ids.json").write_text(json.dumps(ids))
    print({k: (len(v), sum(bool(ds.numeric_facts(key[q])) for q in v)) for k, v in ids.items()}, "(문항, 수치 사실 문항)")


def prepare(a):
    cfg, corpus, key, baseline, train, dev, root, out = setup(a)
    known = known_labels(root)
    rows = targets(cfg, corpus, key, train)
    todo = [r for r in rows if (r["question_id"], r["answer"]) not in known]
    out.mkdir(parents=True, exist_ok=True)
    msgs = [{"kind": "target", "question_id": r["question_id"],
             "messages": ds.build_oracle_messages(corpus.qa[r["question_id"]], corpus.docs, baseline)
             + [{"role": "assistant", "content": r["answer"]}]} for r in todo]
    ds.write_target_predictions(msgs, corpus, out / "label.mine.predictions.jsonl")
    shutil.copy(root / "omission_v1" / "system_prompt.md", out / "system_prompt.md")
    print(f"학습 후보 {len(train)} · 대상 {len(rows)} (이미 검증 {len(rows) - len(todo)}) · 새로 채점할 교정 정답 {len(todo)} · 공통 Dev {len(dev)}")


def finalize(a):
    cfg, corpus, key, baseline, train, dev, root, out = setup(a)
    grades = known_labels(root)
    new = out / "judge/label.mine/score.json"
    if new.exists():
        answers = {p["question_id"]: p["answer"] for p in ds.read_jsonl(out / "label.mine.predictions.jsonl")}
        grades.update({(q, answers[q]): g for q, (g, _) in ds.judge_labels(new).items()})
    rows = targets(cfg, corpus, key, train)
    ok = [r for r in rows if grades.get((r["question_id"], r["answer"])) == ds.FULL]
    ds.require(all((r["question_id"], r["answer"]) in grades for r in rows), "검증 안 된 교정 정답이 남음: label.mine 채점 먼저")
    want = set(cfg["target"]["errors"])
    normal_pool = sorted(q for q, (g, errors, _) in train.items() if g == ds.FULL and not want & set(errors))
    n_norm = round(len(ok) * cfg["sft_data"]["n_normal"] / cfg["sft_data"]["n_target"])   # 대상:정상 = 60:40
    normals = sorted(Random(cfg["split"]["seed"]).sample(normal_pool, min(n_norm, len(normal_pool))))
    sft = []
    for r in ok:
        sft.append({"question_id": r["question_id"], "kind": "target", "target_source": r["source"],
                    "messages": ds.build_oracle_messages(corpus.qa[r["question_id"]], corpus.docs, baseline)
                    + [{"role": "assistant", "content": r["answer"]}]})
    for q in normals:
        sft.append({"question_id": q, "kind": "normal", "target_source": "p0_answer",
                    "messages": ds.build_oracle_messages(corpus.qa[q], corpus.docs, baseline)
                    + [{"role": "assistant", "content": train[q][2]["answer"]}]})
    p0_preds = [v[2] for v in train.values()]
    pairs = ds.make_pairs(cfg, corpus, sft, p0_preds)
    ds.write_jsonl(out / "sft_train.jsonl", sft)
    ds.write_jsonl(out / "preference_pairs.jsonl", pairs)
    ds.write_jsonl(out / "p0.dev.predictions.jsonl", [dev[q][2] for q in sorted(dev)])
    (out / "ids.json").write_text(json.dumps({"train": sorted(r["question_id"] for r in sft), "dev_eval": sorted(dev),
                                              "train_pool": sorted(train)}))
    # 공통 Dev 기준선 채점: 각 출처 score.json의 문항을 합친 것(같은 P0 답·같은 Judge)
    dev_sources = cfg.get("pool", {}).get("dev", DEV_SOURCES)
    merged = {"questions": [], "sources": [f"{f}/{n}" for f, n in dev_sources]}
    seen = set()
    for folder, name in dev_sources:
        for q in ds.load(root / folder / "judge" / name / "score.json")["questions"]:
            if q["question_id"] not in seen and q.get("auto"):
                seen.add(q["question_id"]); merged["questions"].append(q)
    (out / "judge/p0.dev").mkdir(parents=True, exist_ok=True)
    (out / "judge/p0.dev/score.json").write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    dropped = sorted(r["question_id"] for r in rows if r not in ok)
    print(f"학습 {len(sft)} = 대상 {len(ok)} + 정상 {len(normals)} · 선호쌍 {len(pairs)} · 탈락 교정 정답 {len(dropped)} · 공통 Dev {len(dev)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["mine", "prepare", "finalize"])
    p.add_argument("--config", required=True)
    p.add_argument("--judge-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"mine": mine, "prepare": prepare, "finalize": finalize}[a.cmd](a)
