"""Compare excerpt alternatives and selection instructions with a frozen RRF search history."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

from hybrid import HybridIndex
from luna_tools import FINISH, selected_evidence
from models import Models, compact
from retrieve_eval import RAG_OUT, write_rows
from retrieval import ratio_evidence
from run import FIXTURES, HERE, ROOT, VECTOR_DIR, lines, read, retrieve

OUT = ROOT / "data/experiments/issuer-rag-selection-cross-v1"
ARM = "catalog-first-turn"
URL = "https://api.openai.com/v1/responses"
CONDITIONS = ("control", "selection", "dual", "combined")
SELECTION = """
마지막 출처를 선택할 때 원 질문의 요청 항목별로 직접 입증하는 원문을 대조한다.
발행사나 기간을 사용자가 한정했으면 지킨다. 회사명을 생략한 일반 질문은 발행사 확인을 요구하기 전에
질문의 제도·대상·행위·조건에 직접 답하는 문단을 살핀다. 단어가 같은 일반 설명보다 질문의 조건이나 세부
항목을 함께 제시하는 출처를 우선한다. 서로 다른 공시가 같은 대상·조건인지 확인한다.
원문 하나가 질문 일부를 직접 입증하면 partial로 해당 출처와 남은 항목을 반환한다.
다른 발췌보다 요청을 더 온전히 입증하는 발췌를 고르고, 두 번째 공시는 새 근거를 더할 때만 고른다."""


def digest(value):
    return hashlib.sha256(value).hexdigest()


def ranges(numbers):
    result = []
    for _, group in groupby(enumerate(numbers), lambda pair: pair[1] - pair[0]):
        values = [n for _, n in group]
        result.append([values[0], values[-1]])
    return result


def freeze(row, index, cache, cfg):
    question = row["question"]
    item = {k: row[k] for k in ("question", "question_id", "retrieved_document_ids")}
    planner = row.get("planner") or {}
    calls = planner.get("calls", [])
    if not calls:
        if row["contexts"] or row["retrieved_document_ids"]:
            raise ValueError("Cannot copy an unobserved retrieval")
        return {**item, "body": None, "known": {}, "alternates": []}
    if row["status"] != "ok" or calls[-1]["name"] != FINISH["name"]:
        raise ValueError("A completed source-selection call is required")
    final_call = calls[-1]["id"]
    body = None

    class Capture(Models):
        def call(self, name, url, data, key=None):
            nonlocal body
            response, trace = super().call(name, url, data, key)
            if trace["id"] == final_call:
                body = json.loads(compact(data))
            return response, trace

    replay = retrieve(
        question, {}, ARM, index, Capture(cfg, cache, retrieval_only=True), cfg
    )
    if body is None or replay["contexts"] != row["contexts"]:
        raise ValueError(
            "Cached final request or selected source differs from the frozen run"
        )
    observed = [c for s in planner["searches"] for c in s["ranks"]] + planner.get(
        "reads", []
    )
    records = {r["source_id"]: r for r in observed}
    known, alternates, by_source = {}, [], {}
    plan = json.loads(body["input"][0]["content"])["interpretation"]
    literal = (
        question.replace(plan["raw"], plan["company"])
        if plan.get("raw") and plan["company"]
        else question
    )
    current_scope = planner["searches"][0]
    if any(
        (s["company"], s["doc_type"])
        != (current_scope["company"], current_scope["doc_type"])
        for s in planner["searches"]
    ):
        raise ValueError(
            "Expected the same issuer and filing-type scope throughout the frozen search"
        )
    for msg in body["input"]:
        if msg.get("type") != "function_call_output":
            continue
        for c in json.loads(msg["output"]).get("candidates", []):
            sid = c["source_id"]
            if sid in known:
                continue
            record = records[sid]
            parent = record["document_id"]
            doc = index.docs[index.positions[parent]]
            refs = [
                r
                for r in doc["source_references"]
                if (
                    not current_scope["company"]
                    or r["company"] == current_scope["company"]
                )
                and (
                    not current_scope["doc_type"]
                    or r["doc_type"] == current_scope["doc_type"]
                )
            ]
            if (
                not refs
                or digest(c["excerpt"].encode()) != record["excerpt_sha256"]
                or ranges(record["full_source_lines"]) != c["source_lines"]
            ):
                raise ValueError("Source identity, scope or exact excerpt changed")
            known[sid] = {
                "document_id": parent,
                "block_start": record["block_start"],
                "source_references": refs,
                "text": c["excerpt"],
                "full_source_lines": record["full_source_lines"],
            }
            by_source[(parent, c["excerpt"], tuple(record["full_source_lines"]))] = sid
    if set(known) != set(records):
        raise ValueError("Incomplete observation history")
    for sid, hit in list(known.items()):
        parent = hit["document_id"]
        text, nums = index.excerpt(index.positions[parent], hit["block_start"] - 1)
        signature = (parent, text, tuple(nums))
        if signature in by_source:
            continue
        another = "S" + str(1 + max(int(s[1:]) for s in known))
        by_source[signature] = another
        alternate = {**hit, "text": text, "full_source_lines": nums}
        known[another] = alternate
        card = {
            "source_id": another,
            "same_filing_as": sid,
            "excerpt": text,
            "source_lines": ranges(nums),
        }
        calc = ratio_evidence(literal, [alternate], literal)
        if calc:
            card["table_calculations"] = [
                {k: v[k] for k in ("row", "column", "formula")} for v in calc
            ]
        alternates.append(card)
    return {**item, "body": body, "known": known, "alternates": alternates}


def prepare(args, cfg):
    run = read(args.source / "run.json")
    corpus = ROOT / "data/prepared/rag_documents.jsonl"
    trace = args.source / (ARM + "-dev.jsonl")
    if (
        run["config"] != cfg
        or run["corpus_sha256"] != digest(corpus.read_bytes())
        or any(
            digest((HERE / name).read_bytes()) != h
            for name, h in run["code_sha256"].items()
        )
    ):
        raise ValueError(
            "Original retrieval code, config and corpus must match the frozen source run"
        )
    frozen = args.out / "frozen.jsonl"
    manifest = args.out / "frozen-manifest.json"
    signature = {
        "source_run": digest((args.source / "run.json").read_bytes()),
        "source_traces": digest(trace.read_bytes()),
    }
    if frozen.exists() and manifest.exists():
        if read(manifest) != {**signature, "frozen": digest(frozen.read_bytes())}:
            raise ValueError(
                "Source traces or frozen inputs changed; use a new output directory"
            )
        return list(lines(frozen))
    rows = list(lines(trace))
    if [r["question_id"] for r in rows] != read(FIXTURES / "rag-dev-ids.json"):
        raise ValueError("Expected the project's frozen Dev questions in order")
    idx = HybridIndex(
        list(lines(corpus)),
        cfg,
        None,
        args.vector_dir,
        device=args.device,
        compare_ranks=True,
    )
    if idx.dense.manifest != run["dense"]:
        raise ValueError("Frozen vector index changed")
    # Rebuild the exact original request from cached live responses. This phase has no model network access.
    with (
        patch.dict(os.environ, OPENAI_API_KEY="offline"),
        patch("models.post", side_effect=ValueError("Missing baseline cache")),
    ):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            write_rows(
                frozen,
                pool.map(
                    lambda r: freeze(r, idx, args.source / "planner-cache", cfg), rows
                ),
            )
    manifest.write_text(compact({**signature, "frozen": digest(frozen.read_bytes())}))
    return list(lines(frozen))


def request_for(item, condition):
    body = dict(item["body"])
    # Search history is frozen. Every cell of the experiment ends with the same required tool.
    body["tool_choice"] = {"type": "function", "name": FINISH["name"]}
    if condition in ("selection", "combined"):
        body["instructions"] += "\n" + SELECTION
    ids = {card["source_id"] for card in item["alternates"]}
    if condition in ("dual", "combined") and ids:
        history = list(body["input"])
        last = dict(history[-1])
        if last["type"] != "function_call_output":
            raise ValueError("Expected the last observation before retrieval ended")
        observed = json.loads(last["output"])
        observed["same_filing_alternatives"] = item["alternates"]
        observed["alternative_instruction"] = (
            "같은 공시의 다른 발췌다. same_filing_as와 대조해 한 공시에서 한 발췌만 선택한다."
        )
        history[-1] = {**last, "output": compact(observed)}
        body["input"] = history
        return body, item["known"]
    return body, {sid: v for sid, v in item["known"].items() if sid not in ids}


class Selector(Models):
    def __init__(self, config, cache, *, baseline_cache=None, offline=False):
        super().__init__(config, cache, retrieval_only=True)
        self.baseline_cache = baseline_cache
        self.offline = offline

    def call(self, name, url, body, key=None):
        ident = digest(compact([name, url, body, None]).encode())
        filename = ident + ".json"
        if (
            self.baseline_cache is not None
            and (self.baseline_cache / filename).is_file()
        ):
            return read(self.baseline_cache / filename), {"id": ident, "cached": True}
        if self.offline and not (self.cache / filename).is_file():
            raise ValueError("Missing selector response for offline replay")
        return super().call(name, url, body, key)


def choose(item, condition, client, key):
    basic = {k: item[k] for k in ("question_id", "question", "retrieved_document_ids")}
    if item["body"] is None:
        return {
            **basic,
            "status": "ok",
            "decision": "presearch_clarify",
            "contexts": [],
            "ids": [],
            "calls": [],
        }
    body, known = request_for(item, condition)
    calls = []
    for attempt in range(2):
        response, trace = client.call("rag-tools", URL, body, key)
        calls.append(
            {
                "id": trace["id"],
                "response_id": response["id"],
                "usage": response["usage"],
            }
        )
        if (
            response.get("status") == "incomplete"
            and response.get("incomplete_details", {}).get("reason")
            == "max_output_tokens"
        ):
            # Keep the same live output budget in every condition. This question stays in the denominator.
            return {
                **basic,
                "status": "error",
                "decision": "output_limit",
                "contexts": [],
                "ids": [],
                "calls": calls,
            }
        outputs = [v for v in response["output"] if v["type"] == "function_call"]
        if (
            response.get("status") != "completed"
            or len(outputs) != 1
            or outputs[0]["name"] != FINISH["name"]
        ):
            raise ValueError("Missing completed finish_retrieval function call")
        call = outputs[0]
        try:
            args = json.loads(call["arguments"])
            contexts = selected_evidence(
                args, known, client.config["retrieval"]["context_documents"]
            )
        except ValueError as error:
            if attempt:
                raise ValueError(
                    "Invalid source selection after one correction"
                ) from error
            message = {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": compact({"error": str(error)}),
            }
            body = {**body, "input": [*body["input"], *response["output"], message]}
            continue
        return {
            **basic,
            "status": "ok",
            "decision": args["status"],
            "missing": args.get("missing", []),
            "contexts": contexts,
            "ids": args["source_ids"],
            "calls": calls,
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=RAG_OUT)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--vector-dir", type=Path, default=VECTOR_DIR)
    cli.add_argument("--device", choices=("cpu", "cuda"))
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument("--cached-only", action="store_true")
    cli.add_argument(
        "--repeat-ids",
        type=int,
        nargs="+",
        metavar="ID",
        help="Independently repeat these frozen questions in a separate response cache",
    )
    args = cli.parse_args()
    key = os.environ.get("OPENAI_API_KEY")
    if not (key or args.prepare_only or args.cached_only):
        cli.error("Provide OPENAI_API_KEY for live selection")
    if args.out.resolve() == args.source.resolve():
        cli.error("Choose an experiment directory separate from the source run")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = read(HERE / "config.yaml")
    items = prepare(args, cfg)
    if args.prepare_only:
        return
    if args.repeat_ids:
        subset = set(args.repeat_ids)
        if not subset.issubset(i["question_id"] for i in items):
            cli.error("Repeat IDs must belong to the frozen Dev set")
        items = [i for i in items if i["question_id"] in subset]
        client = Selector(cfg, args.out / "repeat-cache", offline=args.cached_only)
        prefix = "repeat-"
    else:
        client = Selector(
            cfg,
            args.out / "selector-cache",
            baseline_cache=args.source / "planner-cache",
            offline=args.cached_only,
        )
        prefix = ""
    for condition in CONDITIONS:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            write_rows(
                args.out / (prefix + condition + ".jsonl"),
                pool.map(lambda i: choose(i, condition, client, key), items),
            )
    print("Four conditions completed", flush=True)


if __name__ == "__main__":
    main()
