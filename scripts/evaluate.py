"""Prepare answer keys and grade saved FinDart answers. No generation or training."""
import argparse
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import (CATALOG, CONFIG, ID_FILES, POLICY, PROMPT, check_catalog, check_key,
                            checked_ids, corpus, digest, grade, load, packet, require, save_new,
                            select_key, validate_item, verify_packet)
from src.evaluation_reports import compare, human_sheet, score


def api_settings(args):
    url = urlsplit(args.endpoint)
    require(url.scheme in {"http", "https"} and url.netloc and not url.username
            and not url.password and not url.query and not url.fragment,
            "Specify a chat completions URL without credentials or query")
    if url.scheme == "http":
        require(url.hostname in {"localhost", "127.0.0.1", "::1"}, "Remote endpoint needs HTTPS")
    require(args.model and args.revision, "Set --model and the deployed --revision")
    return {"endpoint": args.endpoint, "model": args.model, "revision": args.revision, "temperature": 0}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_json(settings, prompt, payload):
    body = {"model": settings["model"], "temperature": settings["temperature"],
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("FINDART_JUDGE_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["FINDART_JUDGE_TOKEN"]
    req = Request(settings["endpoint"], data=json.dumps(body).encode(), headers=headers)
    with build_opener(NoRedirect()).open(req, timeout=180) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    result = json.loads(content)
    require(isinstance(result, dict), "Judge output must be one JSON object")
    return result


def cached_call(args, settings, prompt, payload, validate):
    key = digest([settings, prompt, payload])
    target = args.cache / (key + ".json")
    if target.exists():
        result = load(target)
        validate(result)
        return result
    result = request_json(settings, prompt, payload)
    validate(result)
    try:
        save_new(target, result)
    except FileExistsError:
        result = load(target)
        validate(result)
    return result


def make_key(args):
    qa, docs = corpus(args.prepared, args.split)
    ids = checked_ids(sorted(qa) if args.ids is None else load(args.ids))
    require(set(ids) <= qa.keys(), "IDs outside the selected pool")
    require(args.endpoint or not (args.model or args.revision), "Specify --endpoint for model drafting")
    require(args.version.strip(), "An answer key needs a version")
    settings = api_settings(args) if args.endpoint else None
    prompt = (CONFIG / "key_prompt.md").read_text(encoding="utf-8")
    items = []
    for qid in ids:
        r = qa[qid]
        doc = r["expected_document_ids"][0]
        source = docs[doc]["text"]
        item = {"question_id": qid, "document_id": doc, "question": r["question"],
                "facts": [], "evidence_lines": [], "notes": "", "reviewed_by": ""}
        if settings:
            payload = {"question": r["question"], "original_document": [
                f"{i}. {s}" for i, s in enumerate(source.splitlines(), 1)]}
            result = cached_call(args, settings, prompt, payload, lambda v: validate_item(v, source))
            item.update({k: result[k] for k in ("facts", "evidence_lines", "notes")})
        items.append(item)
    result = {"version": args.version, "split": args.split, "drafted_with": settings, "items": items}
    if not settings:
        # Keep a single private, line-numbered authoring copy per excerpt.
        result["source_lines"] = {i: docs[i]["text"].splitlines() for i in sorted({r["document_id"] for r in items})}
    return result


def auto_judge(args):
    pack = load(args.packet)
    verify_packet(pack)
    settings = api_settings(args)
    results = []
    for case in pack["cases"]:
        if case["status"] != "ok":
            continue
        row = {"question_id": case["question_id"], "request_id": case["request_id"]}
        try:
            payload = {"allowed_errors": POLICY["errors"], **case["task"]}
            row["result"] = cached_call(args, settings, PROMPT, payload, lambda v: grade(case, v))
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            row["error"] = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        results.append(row)
    return {"protocol": pack["protocol"], "judge": settings, "rows": results}


def add_api(parser, required):
    parser.add_argument("--endpoint", required=required, help="Exact /v1/chat/completions URL")
    parser.add_argument("--model", required=required)
    parser.add_argument("--revision", required=required, help="Pinned deployed grading revision")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/evaluation/cache")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)
    key = cmds.add_parser("make-key", help="Draft a key from questions and documents only")
    key.add_argument("--split", required=True, choices=["dev", "test"])
    key.add_argument("--ids", type=Path, help="JSON array of IDs; defaults to the entire selected pool")
    key.add_argument("--version", required=True)
    add_api(key, False)
    select = cmds.add_parser("select-key", help="Freeze a split or a subset from the common answer key")
    select.add_argument("--split", required=True, choices=list(ID_FILES))
    select.add_argument("--ids", type=Path, help="JSON array within the selected pool (defaults: fixed 200 for test, full list for dev/calibration)")
    check = cmds.add_parser("check-key", help="Validate the common catalog and ID lists, or one frozen key")
    check.add_argument("--key", type=Path, default=CATALOG)
    check.add_argument("--require-reviewed", action="store_true", help="Optional audit of reviewer signatures")
    prep = cmds.add_parser("prepare", help="Bind a frozen answer key to stored predictions")
    prep.add_argument("--key", type=Path, required=True)
    prep.add_argument("--predictions", type=Path, required=True)
    prep.add_argument("--run", help="Select one run from a mixed predictions.jsonl")
    prep.add_argument("--mode", choices=["oracle", "rag"], required=True)
    for sub in (key, select, prep, check):
        sub.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    judge = cmds.add_parser("judge", help="Send blind tasks to an explicitly chosen endpoint")
    judge.add_argument("--packet", type=Path, required=True)
    add_api(judge, True)
    human = cmds.add_parser("human-sheet", help="Create a blind review sheet with optional selected IDs")
    human.add_argument("--packet", type=Path, required=True)
    human.add_argument("--ids", type=Path, help="JSON array of question IDs to review")
    scorer = cmds.add_parser("score", help="Local scoring and optional human adjudication")
    scorer.add_argument("--packet", type=Path, required=True)
    scorer.add_argument("--reviews", type=Path, help="Automatic judgment file")
    scorer.add_argument("--human", type=Path, action="append",
                        help="Review sheet; repeat for separate sets of question IDs")
    pair = cmds.add_parser("compare", help="Paired evaluation retaining the full question denominator")
    pair.add_argument("--base", type=Path, required=True)
    pair.add_argument("--candidate", type=Path, required=True)
    pair.add_argument("--scope", choices=["sft", "pipeline"], default="sft",
                      help="Control the actual contexts for SFT or compare whole pipelines")
    for sub in (key, select, prep, judge, human, scorer, pair):
        sub.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.action == "check-key":
            checked = load(args.key)
            if "split" in checked:
                summary = check_key(checked, *corpus(args.prepared, checked["split"]), args.require_reviewed)
            else:
                summary = check_catalog(checked, args.prepared, args.require_reviewed)
            print(json.dumps(summary))
            return
        require(not args.out.exists(), f"Output exists; choose a new run file: {args.out}")
        if args.action == "make-key":
            result = make_key(args)
        elif args.action == "select-key":
            result = select_key(load(CATALOG), args.prepared, args.split, load(args.ids) if args.ids else None)
        elif args.action == "prepare":
            result = packet(load(args.key), args.prepared, args.predictions, args.mode, args.run)
        elif args.action == "judge":
            result = auto_judge(args)
        elif args.action == "human-sheet":
            result = human_sheet(load(args.packet), load(args.ids) if args.ids else None)
        elif args.action == "score":
            overrides = None
            if args.human:
                overrides = [row for sheet in args.human for row in load(sheet)]
            result = score(load(args.packet), load(args.reviews) if args.reviews else None, overrides)
        else:
            result = compare(load(args.base), load(args.candidate), args.scope)
        save_new(args.out, result)
        print(args.out)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        cli.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
