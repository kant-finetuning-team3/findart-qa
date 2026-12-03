"""Shared FinDart evidence checks and deterministic grading. Python 3.10+."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import re

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/evaluation/v1"
CATALOG = CONFIG / "answer-key.json"
ID_FILES = {"dev": "train-dev.json", "test": "test.json", "calibration": "calibration.json"}
SCORING_VERSION = 2
FULL, PARTIAL, FAIL = "완전 충족", "부분 충족", "미흡"
POLICY = json.loads((CONFIG / "policy.json").read_text(encoding="utf-8"))
PROMPT = (CONFIG / "judge.md").read_text(encoding="utf-8")
MONEY = {"원": 1, "천원": 1000, "만원": 10000, "백만원": 10**6, "억원": 10**8, "조원": 10**12}
UNITS = {*MONEY, "%", "%p", "명", "주", "회", "일", "개", "건", "대", "곳", "포인트", "달러", "유로"}
VALUE = r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
AMOUNT = re.compile(rf"({VALUE})(?:\s*([^\d.,]+))?")
ALIASES = {"퍼센트": "%", "퍼센트포인트": "%p", "퍼센트 포인트": "%p", "％": "%", "％p": "%p",
           "%포인트": "%p", "% 포인트": "%p", "프로": "%", "usd": "달러", "eur": "유로", "krw": "원"}
UNIT_PATTERN = "|".join(re.escape(u) for u in sorted(UNITS | ALIASES.keys(), key=len, reverse=True))
PASS_STATES = {"pass", "missing", "wrong", "review", "unit_missing"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text_hash(text)


def text_hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                record = json.loads(line)
                require(isinstance(record, dict), f"{path}:{number}: expected an object")
                yield record


def save_new(path, value):
    """Publish a complete new file. Concurrent writers cannot overwrite a result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    name = Path(tmp.name)
    try:
        with tmp:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        if os.name == "nt":
            # Windows rename fails if the destination already exists.
            name.rename(path)
        else:
            os.link(name, path)
    finally:
        name.unlink(missing_ok=True)


def unique(records, field):
    result = {}
    for row in records:
        key = row[field]
        require(key not in result, f"Duplicate {field}: {key}")
        result[key] = row
    return result


def candidate_questions(prepared, split):
    require(split in ID_FILES, "Unknown split")
    filename = "qa_test_candidates.jsonl" if split == "test" else "qa_train_dev_candidates.jsonl"
    return unique(rows(prepared / filename), "question_id")


def corpus(prepared, split):
    qa = candidate_questions(prepared, split)
    docs = unique(rows(prepared / "rag_documents.jsonl"), "document_id")
    for key, doc in docs.items():
        require(text_hash(doc["text"]) == key, f"Document text/hash mismatch: {key}")
    return qa, docs


def checked_ids(values):
    require(isinstance(values, list) and values and all(type(q) is int for q in values)
            and len(set(values)) == len(values), "IDs must be a nonempty array of unique integers")
    return values


def default_ids(split):
    return checked_ids(load(CONFIG / "sets" / ID_FILES[split]))


def select_key(catalog, prepared, split, ids=None):
    """Freeze only the selected criteria and use a stable order for equivalent ID lists."""
    members = default_ids(split)
    if split == "test" and ids is None:
        ids = load(CONFIG / "sets/test-200.json")
    selected = members if ids is None else checked_ids(ids)
    require(set(selected) <= set(members), f"IDs outside the {split} set")
    indexed = unique(catalog["items"], "question_id")
    require(set(selected) <= indexed.keys(), "Selected IDs are missing from the common answer key")
    key = {"version": catalog["version"], "split": split, "items": [indexed[i] for i in sorted(selected)]}
    check_key(key, *corpus(prepared, split))
    return key


def check_catalog(catalog, prepared, require_reviewed=False):
    dev, docs = corpus(prepared, "dev")
    test = candidate_questions(prepared, "test")
    require(dev.keys().isdisjoint(test), "Dev and Test question IDs overlap")
    dev_docs = {doc for row in dev.values() for doc in row["expected_document_ids"]}
    require(all(dev_docs.isdisjoint(row["expected_document_ids"]) for row in test.values()),
            "Dev and Test document IDs overlap")
    calibration = default_ids("calibration")
    require(set(default_ids("dev")) == dev.keys() and set(default_ids("test")) == test.keys()
            and set(calibration) <= dev.keys(), "ID lists differ from the prepared pools")
    require(len(catalog["items"]) == len(dev) + len(test), "Common answer key must cover both pools")
    summary = check_key(catalog, dev | test, docs, require_reviewed)
    return {**summary, "sets": {"dev": len(dev), "test": len(test), "calibration": len(calibration)}}


def decimal(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal: {value}") from exc
    require(result.is_finite(), "Expected a finite decimal")
    return result


def validate_item(item, source):
    require(isinstance(item["facts"], list) and item["facts"], "No required facts")
    facts = unique(item["facts"], "id")
    for key, fact in facts.items():
        require(isinstance(key, str) and key.strip() and fact["expect"].strip(), "Empty fact")
        require(fact.get("kind", "fact") in {"fact", "limit"}, "Unknown fact kind")
        if "number" in fact:
            num = fact["number"]
            require(fact.get("kind") != "limit" and num["unit"] in UNITS, "Invalid expected unit")
            require(type(num.get("allow_unit_omission", False)) is bool, "Invalid unit omission rule")
            decimal(num["value"])
            require(decimal(num.get("tolerance", "0")) >= 0, "Negative tolerance")
            places = num.get("round_places", [])
            require(isinstance(places, list) and all(type(p) is int and 0 <= p <= 12 for p in places)
                    and len(places) == len(set(places)), "Invalid rounding precision")
    lines = item["evidence_lines"]
    source_lines = source.splitlines()
    require(isinstance(lines, list) and lines and len(lines) == len(set(lines))
            and all(type(n) is int and 1 <= n <= len(source_lines) and source_lines[n - 1].strip() for n in lines),
            "Provide valid 1-based gold evidence line numbers")


def normalize_unit(text):
    unit = "".join(text.lower().split())
    return ALIASES.get(unit, unit)


def number_verdict(check, expected, quote, task):
    literal = check.get("number_quote", "")
    if not isinstance(literal, str) or not literal.strip():
        return "review"
    match = AMOUNT.fullmatch(literal.strip())
    if not match:
        return "review"
    # Do not let the judge quote an unsigned suffix, drop a unit, or turn %p into %.
    next_unit = r"(?:\s*(?:" + UNIT_PATTERN + r"))"
    after = r"(?![\d%％pP]|[.,]\d)" if match[2] else r"(?![\d%％pP]|[.,]\d|" + next_unit + ")"
    pattern = r"(?<![\d.,+−-])" + re.escape(literal.strip()) + after
    matches = list(re.finditer(pattern, task["answer"], re.IGNORECASE))
    positions = [i.start() for i in re.finditer(re.escape(quote), task["answer"])]
    spans = [m for m in matches if any(i <= m.start() and m.end() <= i + len(quote) for i in positions)]
    if not spans:
        return "review"
    for span in spans:
        before, after = task["answer"][:span.start()], task["answer"][span.end():]
        if ((before.endswith("(") and after.startswith(")") and not match[1].startswith(("+", "-", "−")))
                or re.search(r"\d\s*[조억만천]\s*$", before) or re.match(r"\s*\d[\d,]*\s*(?:천|만|억|조|원)", after)):
            return "review"
    actual = decimal(match[1].replace(",", "").replace("−", "-"))
    target = expected["unit"]
    unit = normalize_unit(match[2] or "")
    if not unit and check.get("unit_basis") in {"answer", "question"}:
        evidence = check.get("unit_quote", "")
        container = task[check["unit_basis"]]
        raw_unit = check.get("unit", "")
        if (not evidence.strip() or evidence not in container or not raw_unit.strip()
                or raw_unit not in evidence or normalize_unit(raw_unit) not in UNITS):
            return "review"
        # A short unit such as 원 must not be extracted from 백만원 or 억원.
        unit_spans = list(re.finditer(UNIT_PATTERN, container, re.IGNORECASE))
        positions = [i.start() for i in re.finditer(re.escape(evidence), container)]
        if not any({normalize_unit(m.group()) for m in unit_spans
                    if m.start() < i + len(evidence) and i < m.end()} == {normalize_unit(raw_unit)}
                   for i in positions):
            return "review"
        unit = normalize_unit(raw_unit)
    if unit and unit not in UNITS:
        return "review"
    if unit in MONEY and target in MONEY:
        actual = actual * MONEY[unit] / MONEY[target]
    elif unit and unit != target:
        return "wrong_unit"
    value = decimal(expected["value"])
    matches = abs(actual - value) <= decimal(expected.get("tolerance", "0"))
    for places in expected.get("round_places", []):
        rounded = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        matches = matches or actual == rounded
    unit_known = bool(unit) or expected.get("allow_unit_omission", False)
    if not matches:
        return "wrong" if unit_known else "review"
    return "pass" if unit_known else "unit_missing"


def generation_meta(pred):
    settings, usage = pred.get("generation") or {}, pred.get("usage") or {}
    limit = pred.get("max_new_tokens", pred.get("max_tokens", pred.get("budget")))
    if limit is None:
        limit = settings.get("max_new_tokens", settings.get("max_tokens"))
    tokens = pred.get("generated_tokens", usage.get("completion_tokens"))
    for n in (tokens, limit):
        require(n is None or (type(n) is int and n >= 0), "Token counts must be nonnegative integers")
    reason = pred.get("finish_reason")
    require(reason is None or isinstance(reason, str), "Invalid finish_reason")
    if reason in {"length", "max_new_tokens", "max_tokens"}:
        signal = "confirmed_limit"
    elif reason:
        signal = "other_reason"
    elif pred.get("at_limit") is True or (tokens is not None and limit is not None and tokens >= limit):
        signal = "at_cap_only"
    else:
        signal = "unknown"
    return {"finish_reason": reason, "generated_tokens": tokens, "max_new_tokens": limit,
            "length_signal": signal}


def input_contexts(pred, mode, item, docs):
    supplied = pred.get("contexts")
    if supplied is None:
        require(mode == "oracle", "RAG needs the exact ordered contexts sent, including []")
        ids = pred.get("document_ids")
        require(ids == [item["document_id"]], "Oracle prediction lacks the designated document")
        text = docs[ids[0]]["text"]
        require(pred.get("context_sha256") == text_hash(text), "Oracle context hash mismatch")
        return [{"document_id": ids[0], "text": text}]
    require(isinstance(supplied, list), "contexts must be an ordered list")
    contexts = []
    for entry in supplied:
        require(isinstance(entry["document_id"], str) and entry["document_id"].strip()
                and isinstance(entry["text"], str) and entry["text"].strip(), "Invalid actual context")
        contexts.append({"document_id": entry["document_id"], "text": entry["text"]})
    if pred.get("context_sha256"):
        require(pred["context_sha256"] == text_hash("\n\n".join(c["text"] for c in contexts)),
                "Saved text hash differs from the supplied contexts")
    if mode == "oracle":
        key = item["document_id"]
        require(contexts == [{"document_id": key, "text": docs[key]["text"]}], "Wrong oracle input")
    return contexts


def check_key(key, qa, docs, require_reviewed=False):
    require(isinstance(key["version"], str) and key["version"].strip(), "Empty answer key version")
    items = unique(key["items"], "question_id")
    require(items, "Empty evaluation set")
    for doc, lines in key.get("source_lines", {}).items():
        require(doc in docs and lines == docs[doc]["text"].splitlines(), "Authoring excerpts differ from corpus")
    checked = 0
    for qid, item in items.items():
        require(type(qid) is int and qid in qa and qa[qid]["expected_document_ids"] == [item["document_id"]],
                f"{qid}: question pool or source mismatch")
        require(item.get("question", qa[qid]["question"]) == qa[qid]["question"],
                f"{qid}: key question differs from source")
        try:
            validate_item(item, docs[item["document_id"]]["text"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{qid}: {exc}") from exc
        checked += int(isinstance(item.get("reviewed_by"), str) and bool(item["reviewed_by"].strip()))
    require(not require_reviewed or checked == len(items), "Some answer keys await human review")
    return {"split": key.get("split", "all"), "questions": len(items), "human_reviewed": checked,
            "key_hash": digest(key)}


def packet(key, prepared, predictions, mode, run=None):
    require(mode in {"oracle", "rag"}, "Invalid mode")
    require(key.get("split") in ID_FILES, "Run select-key to freeze the evaluation IDs before prepare")
    items = unique(key["items"], "question_id")
    qa, docs = corpus(prepared, key["split"])
    summary = check_key(key, qa, docs)
    subset = (r for r in rows(predictions) if r["question_id"] in items
              and (run is None or r.get("run") == run))
    preds = unique(subset, "question_id")
    require(preds, "No matching prediction IDs/run (use explicit error rows for a failed run)")
    protocol = {"key": summary["key_hash"], "policy": digest(POLICY), "judge_prompt": text_hash(PROMPT),
                "scoring_version": SCORING_VERSION, "mode": mode, "split": key["split"]}
    key_checked = summary["human_reviewed"] == len(items)
    protocol["key_checked"] = key_checked
    cases = []
    for qid, item in items.items():
        source = docs[item["document_id"]]["text"]
        q = qa[qid]["question"]
        pred = preds.get(qid, {"status": "missing"})
        require(pred.get("question", q) == q, f"{qid}: question changed")
        answer = pred.get("answer", "")
        if answer is None and pred.get("status") != "ok":
            answer = ""
        require(isinstance(answer, str), f"{qid}: answer must be text")
        status = pred["status"]
        require(isinstance(status, str) and status.strip(), "Missing generation status")
        if status == "ok" and not answer.strip():
            status = "empty"
        if pred.get("answer_sha256"):
            require(pred["answer_sha256"] == text_hash(answer), f"{qid}: answer hash mismatch")
        contexts = None
        if status == "ok" or "contexts" in pred:
            contexts = input_contexts(pred, mode, item, docs)
        gold = source.splitlines()
        scope = {field: qa[qid][field] for field in ("company", "doc_type", "source_doc_id") if field in qa[qid]}
        provenance = [docs.get(c["document_id"], {}).get("source_references", []) for c in contexts or []]
        task = {"question": q, "source_scope": scope, "context_sources": provenance, "key": {"facts": item["facts"], "notes": item.get("notes", "")},
                "gold_evidence": [gold[n-1] for n in item["evidence_lines"]],
                "contexts": contexts, "answer": answer}
        inputs = {"in_contexts": None if contexts is None else
                  any(c["document_id"] == item["document_id"] for c in contexts), "retrieved": None}
        if "retrieved_document_ids" in pred:
            ids = pred["retrieved_document_ids"]
            require(isinstance(ids, list) and all(isinstance(i, str) and i.strip() for i in ids),
                    "Invalid retrieved document ID list")
            inputs["retrieved"] = item["document_id"] in ids
        gen = generation_meta(pred)
        ident = digest([protocol, qid, status, task, gen, inputs])
        cases.append({"question_id": qid, "request_id": ident, "status": status,
                      "generation": gen, "expected_document": inputs,
                      "trace_id": pred.get("trace_id"), "task": task})
    return {"protocol": protocol, "key_version": key["version"],
            "key_checked": key_checked, "cases": cases}


def verify_packet(pack):
    protocol = pack["protocol"]
    require(protocol["policy"] == digest(POLICY) and protocol["judge_prompt"] == text_hash(PROMPT)
            and protocol["scoring_version"] == SCORING_VERSION and pack["key_checked"] == protocol["key_checked"], "Regenerate packet for current grading version")
    require(pack["cases"], "Empty packet")
    unique(pack["cases"], "question_id")
    for case in pack["cases"]:
        expected = digest([protocol, case["question_id"], case["status"], case["task"],
                           case["generation"], case["expected_document"]])
        require(expected == case["request_id"], "Changed answer, evidence or packet protocol")


def check_evidence(ev, contexts):
    if ev is not None:
        index = ev["index"]
        require(type(index) is int and 0 <= index < len(contexts) and ev["quote"].strip()
                and ev["quote"] in contexts[index]["text"], "Evidence is absent from actual model input")


def grade(case, result):
    task = case["task"]
    facts = unique(task["key"]["facts"], "id")
    observed = unique(result["facts"], "id")
    require(facts.keys() == observed.keys(), "Judge must assess every required fact exactly once")
    coverage, grounding, extra = result["coverage"], result["grounding"], result["extra_error"]
    require(coverage in {"sufficient", "partial", "absent", "review"}
            and grounding in {"grounded", "unsupported_minor", "unsupported_core", "review"}
            and extra in {"none", "minor", "core", "review"} and result["reason"].strip(),
            "Invalid judge decision")
    tags = result["errors"]
    require(isinstance(tags, list) and all(t in POLICY["errors"] for t in tags)
            and len(tags) == len(set(tags)), "Invalid error tags")
    errors = list(tags)
    verdicts = {}
    for fid, fact in facts.items():
        check = observed[fid]
        verdict = check["verdict"]
        require(verdict in PASS_STATES, "Unknown fact verdict")
        quote, ev = check["answer_quote"], check["evidence"]
        require(isinstance(quote, str) and quote in task["answer"], "Answer quote missing")
        if verdict in {"pass", "wrong", "unit_missing"}:
            require(quote.strip(), "A stated claim needs an answer quote")
        check_evidence(ev, task["contexts"])
        if "number" in fact and verdict in {"pass", "wrong", "unit_missing"}:
            # The judge checks what the figure describes. Mechanical checks can only downgrade a pass.
            numeric = number_verdict(check, fact["number"], quote, task)
            if verdict != "wrong":
                verdict = numeric
            if numeric in {"wrong_unit", "unit_missing"} and "단위·환산 오류" not in errors:
                errors.append("단위·환산 오류")
        if verdict in {"pass", "unit_missing"} and ev is None and fact.get("kind") != "limit" and grounding != "unsupported_core":
            verdict = "review"
        if verdict == "unit_missing" and "단위·환산 오류" not in errors:
            errors.append("단위·환산 오류")
        verdicts[fid] = verdict
    states = set(verdicts.values())
    if "review" in states or "review" in (coverage, grounding, extra):
        label = None
    elif states & {"wrong", "wrong_unit"} or not states & {"pass", "unit_missing"} or grounding == "unsupported_core" or extra == "core":
        label = FAIL
    elif coverage != "sufficient" and states == {"pass"} and grounding == "grounded" and extra == "none":
        label = None
    elif states & {"missing", "unit_missing"} or coverage != "sufficient" or extra == "minor" or grounding == "unsupported_minor":
        label = PARTIAL
    else:
        label = FULL
    if label == FULL and "단위·환산 오류" in errors:
        for fid, fact in facts.items():
            if fact.get("number", {}).get("allow_unit_omission") and observed[fid]["verdict"] == "unit_missing":
                errors.remove("단위·환산 오류")
                break
    return {"grade": label, "fact_verdicts": verdicts, "coverage": coverage,
            "grounding": grounding, "errors": errors, "detail": result}
