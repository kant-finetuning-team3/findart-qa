"""오류 유형별 SFT 데이터: 분리 → 오답 후보 선정 → 라벨(Judge 또는 수치 대조) → SFT·선호쌍·매니페스트. GPU 없이 동작한다."""
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from random import Random

import yaml

from src.baseline import build_oracle_messages, load_baseline, validate_preference_pair, validate_run_manifest
from src.corpus import load_train_dev_corpus
from src.evaluation import (AMOUNT, CATALOG, MONEY, POLICY, ROOT, UNIT_PATTERN, candidate_questions, decimal,
                            load, normalize_unit, require)

UNIT_HEAD = re.compile(rf"\s*({UNIT_PATTERN})", re.IGNORECASE)
FULL = "완전 충족"


def load_config(path):
    """오류별 설정은 base.yaml을 extends로 받아 최상위 키만 덮어쓴다."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in cfg:
        base = load_config(path.parent / cfg.pop("extends"))
        cfg = {**base, **{k: ({**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v)
                          for k, v in cfg.items()}}
    if "run_id" not in cfg:   # base.yaml 자체
        return cfg
    cfg["out_dir"] = ROOT / cfg["output_root"] / cfg["run_id"]
    t = cfg.get("target")
    if t:
        require(set(t["errors"]) <= set(POLICY["errors"]), "target.errors는 policy.json 태그여야 함")
        require(t["label_source"] in {"judge", "numeric"}, "label_source는 judge 또는 numeric")
        require(t["label_source"] == "judge" or set(t["errors"]) <= {"요구 항목 누락", "대상 행 누락"},
                "수치 대조 라벨은 누락에만 씀")
    return cfg


def load_inputs(cfg):
    """공용 코퍼스·채점표·기준선을 한 번에 읽는다."""
    corpus = load_train_dev_corpus()
    key = {item["question_id"]: item for item in load(CATALOG)["items"]}
    return corpus, key, load_baseline(ROOT / cfg["baseline"])


def make_split(corpus, cfg):
    """보호 묶음을 뺀 문항을 공시 묶음 단위로 train/dev로 나눈다."""
    ids = corpus.eligible_ids()
    groups = sorted({corpus.group(q) for q in ids})
    Random(cfg["split"]["seed"]).shuffle(groups)
    by_group = {}
    for q in ids:
        by_group.setdefault(corpus.group(q), []).append(q)
    cut, train, dev = cfg["split"]["train_ratio"] * len(ids), [], []
    for g in groups:
        (train if len(train) < cut else dev).extend(by_group[g])
    corpus.assert_no_leakage(train, dev)
    return sorted(train), sorted(dev)


def numeric_facts(item):
    return [f for f in item["facts"] if "number" in f]


def pick(ids, key, sel, seed, extra=()):
    """sel(min_facts·min_numeric_facts·n) 조건의 문항에서 n개를 뽑고, extra(이력 ID) 중 대상에 있는 것을 더한다."""
    pool = [q for q in ids if len(key[q]["facts"]) >= sel.get("min_facts", 1)
            and len(numeric_facts(key[q])) >= sel.get("min_numeric_facts", 0)]
    chosen = set(Random(seed).sample(pool, min(sel["n"], len(pool))))
    return sorted(chosen | (set(extra) & set(ids)))


def history_ids(cfg):
    """u_10o0o 오류 이력에서 대상 오류에 해당하는 ID (없으면 빈 목록)."""
    h = cfg["mining"].get("history")
    if not h:
        return []
    data = json.loads((ROOT / h["path"]).read_text(encoding="utf-8"))
    return [q for t in h["types"] for q in data[t]["current"] + data[t]["historical"]]


def fact_present(answer, number):
    """답 안에 기대 수치가 (단위 환산·반올림 허용) 한 번이라도 나오면 참. 단위 누락은 누락으로 보지 않는다."""
    target, value = number["unit"], decimal(number["value"])
    tol = decimal(number.get("tolerance", "0"))
    for m in AMOUNT.finditer(answer):
        actual = Decimal(m[1].replace(",", "").replace("−", "-"))
        head = UNIT_HEAD.match(m[2] or "")
        unit = normalize_unit(head[1]) if head else ""
        if unit in MONEY and target in MONEY:
            actual = actual * MONEY[unit] / MONEY[target]
        if abs(actual - value) <= tol or abs(abs(actual) - abs(value)) <= tol:
            return True
        for p in number.get("round_places", []):
            if actual == value.quantize(Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP):
                return True
    return False


def screen(answer, item):
    """수치 필수 사실 대조로 1차 분류. omission=일부만 있음, normal=모두 있음, other=하나도 없음.
    shortcut: '26조 6,153억'처럼 쪼갠 한글 금액은 못 읽어 누락으로 잡힐 수 있음, 최종 판정은 Judge로 확인."""
    facts = numeric_facts(item)
    hits = sum(fact_present(answer, f["number"]) for f in facts)
    label = "normal" if hits == len(facts) else "other" if hits == 0 else "omission"
    return {"numeric": len(facts), "present": hits, "label": label}


def judge_labels(score_path):
    """팀 채점기 score.json → {question_id: (등급, 오류 태그)}. 사람 정정 등급이 있으면 그것을 쓴다."""
    score = load(Path(score_path))
    return {q["question_id"]: ((q.get("human") or q["auto"]).get("grade"), (q.get("human") or q["auto"]).get("errors", []))
            for q in score["questions"] if q.get("auto")}


def label(cfg, key, preds, score_path=None):
    """문항별 target(대상 오류)·normal(정상)·other. Judge 라벨이면 score_path가 필요하다."""
    t = cfg["target"]
    if t["label_source"] == "numeric":
        names = {"omission": "target", "normal": "normal", "other": "other"}
        return {p["question_id"]: names[screen(p["answer"], key[p["question_id"]])["label"]] for p in preds}
    require(score_path, "Judge 채점 결과(score.json)를 먼저 받아야 함")
    judged, wanted = judge_labels(score_path), set(t["errors"])
    out = {}
    for p in preds:
        grade, errors = judged.get(p["question_id"], (None, []))
        out[p["question_id"]] = "target" if wanted & set(errors) else "normal" if grade == FULL else "other"
    return out


def clean(text):
    """참조 답변의 마크다운 장식만 걷어 평가 때 원하는 평문 형식에 맞춘다."""
    text = re.sub(r"\*\*|__|^#+\s*", "", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_target(qa_row, item):
    """필수 수치를 모두 포함한 참조 답변 중 가장 짧은 것. 없으면 채점표 expect 문장을 잇는다.
    shortcut: 문장형 사실은 자동 확인이 안 됨, 학습 전 일부를 사람이 검수(2차 기준 라벨 품질)."""
    ok = [clean(r["answer"]) for r in qa_row["reference_answers"] if screen(r["answer"], item)["label"] == "normal"]
    if ok:
        return min(ok, key=len), "reference"
    return " ".join(f["expect"] for f in item["facts"]), "key_expect"


def test_document_ids():
    return {d for r in candidate_questions(ROOT / "data/prepared", "test").values() for d in r["expected_document_ids"]}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def build_sft(cfg, corpus, key, baseline, preds, score_path=None):
    """P0 답(preds)을 라벨대로 나눠 대상 오류·정상 학습 데이터와 선호쌍을 만든다."""
    s, rng = cfg["sft_data"], Random(cfg["split"]["seed"])
    labels = label(cfg, key, preds, score_path)
    by_id = {p["question_id"]: p for p in preds}
    target = rng.sample(sorted(q for q, v in labels.items() if v == "target"),
                        min(s["n_target"], sum(v == "target" for v in labels.values())))
    normal = rng.sample(sorted(q for q, v in labels.items() if v == "normal"),
                        min(s["n_normal"], sum(v == "normal" for v in labels.values())))
    forbidden, tag = test_document_ids(), cfg["target"]["errors"][0]
    rows, pairs = [], []
    for q in target + normal:
        qa = corpus.qa[q]
        messages = build_oracle_messages(qa, corpus.docs, baseline)
        if q in normal and s["normal_target"] == "p0_answer":
            answer, source = by_id[q]["answer"], "p0_answer"
        else:
            answer, source = build_target(qa, key[q])
        rows.append({"question_id": q, "kind": "target" if q in target else "normal", "target_source": source,
                     "messages": messages + [{"role": "assistant", "content": answer}]})
        if q in target and len(pairs) < s["n_preference_pairs"]:
            pair = {"pair_id": f"p{len(pairs) + 1:02d}", "question_id": q, "document_id": qa["expected_document_ids"][0],
                    "split": "train", "target_error": tag, "prompt": messages[-1]["content"],
                    "chosen": answer, "rejected": by_id[q]["answer"]}
            validate_preference_pair(pair, forbidden_doc_ids=forbidden)
            pairs.append(pair)
    counts = {"target": len(target), "normal": len(normal), "labeled": len(preds),
              "labels": {k: sum(v == k for v in labels.values()) for k in ("target", "normal", "other")}}
    return rows, pairs, counts


def compare(cfg, key, base_preds, cand_preds, base_score=None, cand_score=None):
    """같은 Dev 문항의 라벨 변화. 교정=대상 오류→정상, 회귀=정상→비정상."""
    base, cand = label(cfg, key, base_preds, base_score), label(cfg, key, cand_preds, cand_score)
    require(base.keys() == cand.keys(), "기준선과 후보의 문항이 다름")
    return {"n": len(base), **{f"{side}_{k}": sum(v == k for v in labels.values())
                               for side, labels in (("base", base), ("cand", cand)) for k in ("target", "normal")},
            "fixed_ids": sorted(q for q in base if base[q] == "target" and cand[q] == "normal"),
            "regressed_ids": sorted(q for q in base if base[q] == "normal" and cand[q] != "normal")}


def write_manifest(cfg, baseline, train_ids, dev_ids, adapter_path):
    manifest = {"run_id": cfg["run_id"], "base_model": baseline["model"], "revision": baseline["revision"],
                "adapter_path": str(adapter_path), "prompt_id": baseline["prompt_id"],
                "generation": {k: baseline["generation"][k] for k in ("thinking", "do_sample", "temperature", "max_new_tokens")},
                "train_ids": train_ids, "dev_ids": dev_ids, "leakage_checked": True,
                "target_errors": cfg["target"]["errors"], "lora": cfg["lora"], "train": cfg["train"]}
    validate_run_manifest(manifest)
    path = cfg["out_dir"] / "run_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _self_check():
    num = {"value": "10147727", "unit": "백만원", "tolerance": "0"}
    assert fact_present("매출은 10,147,727백만원입니다", num)
    assert fact_present("매출은 10,147,727,000천원", num)
    assert not fact_present("매출은 10,147,728백만원", num)
    item = {"facts": [{"number": num}, {"number": {"value": "86.73", "unit": "%", "tolerance": "0"}}]}
    assert screen("10,147,727백만원, 비중 86.73%", item)["label"] == "normal"
    assert screen("10,147,727백만원", item)["label"] == "omission"
    assert screen("모름", item)["label"] == "other"
    require(clean("**굵게**\n## 제목") == "굵게\n제목", "clean")


_self_check()
