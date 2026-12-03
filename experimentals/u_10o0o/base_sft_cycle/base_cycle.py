"""FinDart Base generation, resumable checkpoints, and evidence-linked grading."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import json
import runpy
import sqlite3
import unicodedata


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_rows(path, checksum):
    with path.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            yield json.loads(line)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Pool:
    questions: dict
    documents: dict
    inputs: dict

    def context(self, question_id):
        _, document_ids = self.questions[question_id]
        return "\n\n".join(self.documents[key] for key in document_ids)


def load_pool(prepared):
    prepared = Path(prepared)
    qa_path = prepared / "qa_train_dev_candidates.jsonl"
    doc_path = prepared / "rag_documents.jsonl"
    documents = {}
    doc_hash = sha256()
    for doc in read_rows(doc_path, doc_hash):
        key = doc["document_id"]
        if key in documents or digest(doc["text"]) != key:
            raise ValueError(f"Duplicate or incorrect document hash: {key}")
        documents[key] = doc["text"]

    questions = {}
    texts = Counter()
    qa_hash = sha256()
    for row in read_rows(qa_path, qa_hash):
        qid, question = row["question_id"], row["question"]
        keys = tuple(row["expected_document_ids"])
        if qid in questions or not keys or any(key not in documents for key in keys):
            raise ValueError(f"Duplicate question ID or missing evidence: {qid}")
        questions[qid] = (question, keys)
        texts[" ".join(unicodedata.normalize("NFKC", question).split())] += 1
    if not questions:
        raise ValueError("Empty question pool")
    return Pool(questions, documents, {
        "questions": len(questions),
        "duplicate_question_texts": sum(n - 1 for n in texts.values()),
        "qa_sha256": qa_hash.hexdigest(),
        "documents_sha256": doc_hash.hexdigest(),
    })


def colab_backend(model, tokenizer, baseline_dir):
    """Bind the actual loaded checkpoint to the original D generator."""
    import torch
    import yaml

    baseline_dir = Path(baseline_dir)
    config = yaml.safe_load((baseline_dir / "config.yaml").read_text(encoding="utf-8"))
    helper = baseline_dir / "prompt_sweep.py"
    predict = runpy.run_path(str(helper))["predict"]
    revision = getattr(model.config, "_commit_hash", None)
    quant = model.config.quantization_config
    quant = quant if isinstance(quant, dict) else quant.to_dict()
    dtype = str(quant.get("bnb_4bit_compute_dtype")).removeprefix("torch.")
    if revision != config["revision"] or not model.is_loaded_in_4bit or dtype != "bfloat16":
        raise ValueError(f"Verify revision, 4-bit loading and BF16 compute: {revision}, {dtype}")
    settings = config["settings"]
    prompt = config["prompts"]["D"]
    runtime = {
        "model": config["model"], "revision": revision, "gpu": torch.cuda.get_device_name(model.device),
        "base_commit": config["base_commit"], "compute_dtype": dtype, "load_in_4bit": True,
        "batch_size": 1, "prompt": prompt, "generation": settings, "helper_sha256": file_hash(helper),
        "chat_template_sha256": digest(encoded(tokenizer.chat_template)),
        "versions": {lib: metadata.version(lib) for lib in ("torch", "transformers", "unsloth", "bitsandbytes")},
    }

    def generate(qid, question, context):
        torch.manual_seed(settings["seed_base"] + qid)
        return predict(model, tokenizer, question, context, prompt, settings)

    return runtime, generate


SCHEMA = """
CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id = 1), settings TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS predictions (qid INTEGER PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS grades (
    qid INTEGER NOT NULL REFERENCES predictions(qid), rubric_sha TEXT NOT NULL,
    judge TEXT NOT NULL, record TEXT NOT NULL, PRIMARY KEY(qid, rubric_sha, judge)
);
CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, time TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
"""


def event(db, kind, **detail):
    db.execute("INSERT INTO events(time, kind, detail) VALUES (?, ?, ?)", (timestamp(), kind, encoded(detail)))


def run_batch(directory, pool, runtime, generate, *, question_ids=None, max_new=None):
    """Use the same ordered ID list on resume. max_new only limits this invocation."""
    ids = sorted(pool.questions) if question_ids is None else list(question_ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(pool.questions):
        raise ValueError("Nonempty, distinct candidate question IDs are required")
    if max_new is not None and (type(max_new) is not int or max_new < 1):
        raise ValueError("max_new must be a positive integer")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = encoded({"schema": 1, "run": directory.name, "pool": pool.inputs, "backend": runtime,
                        "runner_sha256": file_hash(__file__), "question_ids": ids})
    db = sqlite3.connect(directory / "cycle.sqlite3", timeout=60)
    try:
        db.executescript(SCHEMA)
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", (manifest,))
            if db.execute("SELECT settings FROM run WHERE id=1").fetchone()[0] != manifest:
                raise ValueError("Run settings, input, code or target IDs changed. Use a separate run directory.")
            event(db, "start", targets=len(ids), max_new=max_new)
        made = skipped = failed = 0
        for qid in ids:
            if max_new is not None and made + failed >= max_new:
                break
            try:
                with db:
                    # Claim one item while inferring. Interruption rolls this item back;
                    # another writer rechecks the committed row before calling the model.
                    db.execute("BEGIN IMMEDIATE")
                    if db.execute("SELECT 1 FROM predictions WHERE qid=?", (qid,)).fetchone():
                        skipped += 1
                        continue
                    question, doc_ids = pool.questions[qid]
                    context = pool.context(qid)
                    start = monotonic()
                    result = generate(qid, question, context)
                    elapsed = round(monotonic() - start, 3)
                    if result["status"] != "ok" or not result.get("answer", "").strip():
                        event(db, "generation_failed", question_id=qid, status=result["status"],
                              elapsed_seconds=elapsed)
                        failed += 1
                        continue
                    row = dict(result, question_id=qid, question=question, document_ids=doc_ids,
                               context_sha256=digest(context), answer_sha256=digest(result["answer"]),
                               elapsed_seconds=elapsed, generated_at=timestamp())
                    db.execute("INSERT INTO predictions VALUES (?, ?)", (qid, encoded(row)))
                    event(db, "generated", question_id=qid, answer_sha256=row["answer_sha256"])
                    made += 1
            except (Exception, KeyboardInterrupt) as error:
                with db:
                    event(db, "interrupted", question_id=qid, error_type=type(error).__name__)
                raise
        total = db.execute("SELECT count(*) FROM predictions").fetchone()[0]
        summary = dict(targets=len(ids), generated=made, skipped=skipped, failed=failed, completed=total)
        with db:
            event(db, "end", **summary)
        return summary
    finally:
        db.close()


def save_reviews(directory, pool, rubric_path, judge, reviews):
    """Import judgments from a named reviewer, bound to the exact answer and evidence."""
    db_path = Path(directory) / "cycle.sqlite3"
    if not db_path.is_file() or not judge.strip():
        raise ValueError("Expected an existing run and a named judge")
    rubric = json.loads(Path(rubric_path).read_text(encoding="utf-8"))
    version = digest(encoded(rubric))
    db = sqlite3.connect(db_path, timeout=60)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            manifest = json.loads(db.execute("SELECT settings FROM run WHERE id=1").fetchone()[0])
            if manifest["pool"] != pool.inputs:
                raise ValueError("Grading pool differs from inference")
            count = 0
            for review in reviews:
                qid = review["question_id"]
                pred = db.execute("SELECT record FROM predictions WHERE qid=?", (qid,)).fetchone()
                if not pred or json.loads(pred[0])["answer_sha256"] != review["answer_sha256"]:
                    raise ValueError(f"Missing or stale prediction: {qid}")
                grade, primary = review["grade"], review["primary_error"]
                secondary = review.get("secondary_errors", [])
                if not isinstance(secondary, list):
                    raise ValueError(f"Secondary error tags must be a list: {qid}")
                tags = ([primary] if primary is not None else []) + secondary
                if (grade not in rubric["grades"] or (grade == "완전 충족") != (primary is None)
                        or (primary is None and secondary) or len(set(tags)) != len(tags)
                        or any(tag not in rubric["errors"] for tag in tags)):
                    raise ValueError(f"Invalid grade/error combination: {qid}")
                evidence = review["evidence"]
                context = pool.context(qid)
                if (not review["reason"].strip() or not isinstance(evidence, list) or not evidence
                        or any(not quote.strip() or quote not in context for quote in evidence)):
                    raise ValueError(f"Grading evidence must quote the supplied context: {qid}")
                record = encoded(dict(review, secondary_errors=secondary, rubric_version=rubric["version"],
                                      rubric_sha256=version, judge=judge))
                key = (qid, version, judge)
                old = db.execute("SELECT record FROM grades WHERE qid=? AND rubric_sha=? AND judge=?", key).fetchone()
                if old and old[0] != record:
                    raise ValueError(f"Existing grade differs: {qid}. Use a new grading revision.")
                if not old:
                    db.execute("INSERT INTO grades VALUES (?, ?, ?, ?)", (*key, record))
                    event(db, "graded", question_id=qid, grade=grade, judge=judge, rubric_sha256=version)
                    count += 1
            return count
    finally:
        db.close()


def export_run(directory):
    """Write human-readable snapshots. SQLite remains the resumable source of truth."""
    directory = Path(directory)
    path = directory / "cycle.sqlite3"
    if not path.is_file():
        raise FileNotFoundError(path)
    db = sqlite3.connect(path)
    try:
        db.execute("BEGIN")
        manifest = json.loads(db.execute("SELECT settings FROM run WHERE id=1").fetchone()[0])
        with TemporaryDirectory(dir=directory) as tmp:
            staging = Path(tmp)
            (staging / "run_settings.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                         encoding="utf-8")
            for filename, table, ordering in (("predictions", "predictions", "qid"), ("grades", "grades", "qid, rubric_sha, judge")):
                with (staging / (filename + ".jsonl")).open("w", encoding="utf-8") as stream:
                    for record, in db.execute(f"SELECT record FROM {table} ORDER BY {ordering}"):
                        stream.write(record + "\n")
            with (staging / "events.jsonl").open("w", encoding="utf-8") as stream:
                for seq, at, kind, detail in db.execute("SELECT seq,time,kind,detail FROM events ORDER BY seq"):
                    stream.write(encoded(dict(seq=seq, time=at, event=kind, **json.loads(detail))) + "\n")
            for snapshot in staging.iterdir():
                snapshot.replace(directory / snapshot.name)
    finally:
        db.close()
