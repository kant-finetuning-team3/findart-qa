"""Bind automatic/human decisions to the saved evidence and compare paired cases."""
from collections import Counter
from .evaluation import FAIL, FULL, PARTIAL, SCORING_VERSION, check_evidence, digest, grade, require, unique, verify_packet

GRADES = (FULL, PARTIAL, FAIL)


def human_sheet(pack, ids=None):
    verify_packet(pack)
    indexed = unique(pack["cases"], "question_id")
    selected = list(indexed) if ids is None else ids
    require(isinstance(selected, list) and selected and len(selected) == len(set(selected))
            and all(type(i) is int and i in indexed for i in selected), "Unknown or duplicate human IDs")
    return [{"question_id": i, "request_id": indexed[i]["request_id"], **indexed[i]["task"],
             "reviewed_by": "", "reason": "", "grade": "", "coverage": "", "grounding": "",
             "evidence": []} for i in selected if indexed[i]["status"] == "ok"]


def human_decision(case, row):
    require(row["grade"] in GRADES and row["reviewed_by"].strip() and row["reason"].strip(),
            "Human decision needs a grade, reviewer and reason")
    require(row["grounding"] in {"grounded", "unsupported_minor", "unsupported_core"}
            and row["coverage"] in {"sufficient", "partial", "absent"}, "Invalid human diagnosis")
    require(isinstance(row["evidence"], list), "Human evidence must be a list")
    for ev in row["evidence"]:
        require(ev is not None, "Empty human evidence")
        check_evidence(ev, case["task"]["contexts"])
    if row["grade"] == FULL:
        require(row["grounding"] == "grounded" and row["coverage"] == "sufficient",
                "Full credit requires sufficient support")
        if any(f.get("kind") != "limit" for f in case["task"]["key"]["facts"]):
            require(row["evidence"], "Full factual answer needs actual source evidence")
    return {k: row[k] for k in ("reviewed_by", "grade", "coverage", "grounding", "reason", "evidence")}


def diagnostics(row, mode):
    tags = []
    length = row["generation"]["length_signal"]
    if length == "confirmed_limit":
        tags.append("출력 한도 종료")
    elif length == "at_cap_only":
        tags.append("출력 한도 도달 추정")
    if row["status"] != "ok":
        tags.append("실행 실패 또는 빈 응답")
    if row.get("coverage") in {"partial", "absent"}:
        tags.append("검색·문맥 근거 부족" if mode == "rag" else "지정 원문 근거 부족")
    if row.get("grounding") in {"unsupported_minor", "unsupported_core"}:
        tags.append("실제 지문 밖 주장")
    if row["grade"] in (PARTIAL, FAIL) and row.get("coverage") == "sufficient":
        tags.append("생성 답변 검토")
    return tags


def agreement(rows):
    paired = [(r["auto"]["grade"], r["human"]["grade"]) for r in rows
              if r["auto"] and r["auto"]["grade"] is not None and r["human"]]
    matrix = Counter(paired)
    return {"paired": len(paired), "exact": sum(matrix[g, g] for g in GRADES),
            "auto_full_human_fail": matrix[FULL, FAIL],
            "matrix_auto_to_human": {a: {b: matrix[a, b] for b in GRADES} for a in GRADES}}


def review_needed(ids):
    questions = sorted(set(ids))
    return {"count": len(questions), "question_ids": questions}


def score(pack, reviews=None, overrides=None):
    verify_packet(pack)
    if reviews is None:
        require(overrides is not None, "Supply automatic or human reviews")
        reviews = {"judge": {"kind": "human_only"}, "rows": [], "protocol": pack["protocol"]}
    else:
        require(isinstance(reviews["judge"], dict) and reviews["judge"]["model"].strip()
                and reviews["judge"]["revision"].strip(), "Record judge model and revision")
    require(reviews["protocol"] == pack["protocol"], "Reviews use another grading protocol")
    auto = unique(reviews["rows"], "request_id")
    people = unique(overrides or [], "request_id")
    ready = {c["request_id"] for c in pack["cases"] if c["status"] == "ok"}
    require(set(auto) <= ready and set(people) <= ready, "Review refers to a stale or unknown answer")
    output = []
    for case in pack["cases"]:
        ident, status = case["request_id"], case["status"]
        contexts = case["task"]["contexts"]
        row = {"question_id": case["question_id"], "request_id": ident, "trace_id": case["trace_id"],
               "context_digest": None if contexts is None else digest(contexts),
               "expected_document": case["expected_document"], "generation": case["generation"],
               "status": status, "auto": None, "human": None, "grade": None}
        if status == "ok":
            review = auto.get(ident, {})
            if "result" in review:
                try:
                    row["auto"] = grade(case, review["result"])
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    row["judge_error"] = str(exc)
            elif reviews["judge"].get("kind") != "human_only":
                row["judge_error"] = review.get("error", "missing judgment")
            if ident in people:
                human = people[ident]
                if any(human.get(k) for k in ("grade", "reviewed_by", "reason", "coverage", "grounding", "evidence")):
                    row["human"] = human_decision(case, human)
            decision = row["human"] or row["auto"]
            if decision:
                row.update({k: decision[k] for k in ("grade", "coverage", "grounding")})
        row["diagnostics"] = diagnostics(row, pack["protocol"]["mode"])
        output.append(row)
    return {"protocol": pack["protocol"], "judge": reviews["judge"], "key_checked": pack["key_checked"],
            "automatic_complete": all(r["status"] == "ok" and r["auto"] is not None for r in output),
            "review_needed": review_needed(r["question_id"] for r in output if r["status"] == "ok" and r["grade"] is None),
            "agreement": agreement(output), "questions": output}


def counts(rows, layer=None):
    values = [(r.get(layer) or {}).get("grade") if layer else r["grade"] for r in rows]
    hist = Counter(values)
    return {"total": len(rows), "fully_met": hist[FULL], "partly_met": hist[PARTIAL],
            "insufficient": hist[FAIL], "execution_failures": sum(r["status"] != "ok" for r in rows),
            "pending": sum(r["status"] == "ok" and v is None for r, v in zip(rows, values)),
            "full_rate": hist[FULL] / len(rows) if rows else None}


def compare(base, candidate, scope="sft"):
    require(scope in {"sft", "pipeline"}, "Invalid comparison scope")
    require(base["protocol"] == candidate["protocol"] and base["judge"] == candidate["judge"],
            "Use the same key, mode, judge model, revision, prompt and settings for both")
    require(base["protocol"]["scoring_version"] == SCORING_VERSION,
            "Prepare and rescore both saved predictions with the current grading version")
    left, right = (unique(r["questions"], "question_id") for r in (base, candidate))
    require(left and left.keys() == right.keys(), "Question lists differ or are empty")
    pairs = {k: [] for k in ("both", "base_only", "candidate_only", "neither", "pending")}
    panel, changed_contexts, conflicting_coverage = [], [], []
    for qid, a in left.items():
        b = right[qid]
        if a["context_digest"] is not None and b["context_digest"] is not None:
            if a["context_digest"] != b["context_digest"]:
                require(scope == "pipeline", f"{qid}: ordered actual inputs differ in SFT comparison")
                changed_contexts.append(qid)
            elif (a.get("coverage") and b.get("coverage") and a["coverage"] != b["coverage"]):
                conflicting_coverage.append(qid)
        cap_a, cap_b = (r["generation"]["max_new_tokens"] for r in (a, b))
        if scope == "sft" and cap_a is not None and cap_b is not None:
            require(cap_a == cap_b, f"{qid}: output token budgets differ in SFT comparison")
        if a["human"] and b["human"]:
            panel.append(qid)
        if any(r["grade"] is None and r["status"] == "ok" for r in (a, b)):
            pairs["pending"].append(qid)
        else:
            passes = (a["grade"] == FULL, b["grade"] == FULL)
            bucket = {(True, True): "both", (True, False): "base_only",
                      (False, True): "candidate_only", (False, False): "neither"}[passes]
            pairs[bucket].append(qid)
    report = {"protocol": base["protocol"], "judge": base["judge"], "scope": scope, "pairs": pairs,
              "different_context_ids": changed_contexts, "coverage_disagreements": conflicting_coverage,
              "automatic_complete": base["automatic_complete"] and candidate["automatic_complete"],
              "review_needed": review_needed(pairs["pending"] + conflicting_coverage),
              "human_pairs": len(panel), "human_ids": panel}
    for name, side in (("base", left), ("candidate", right)):
        data = list(side.values())
        report[name] = {"adjudicated": counts(data), "automatic": counts(data, "auto"),
                        "human_panel": counts([side[q] for q in panel], "human"),
                        "agreement": agreement(data),
                        "diagnostics": dict(Counter(t for r in data for t in r["diagnostics"]))}
    report["final_ready"] = bool(base["protocol"]["split"] == "test" and base["protocol"]["mode"] == "rag"
                                 and not report["review_needed"]["count"])
    return report
