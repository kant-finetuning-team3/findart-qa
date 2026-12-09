"""FinDart 채점표 준비, 블라인드 LLM Judge 호출, 점수 집계·비교 CLI 진입점."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.calibration import (  # noqa: E402
    compare_calibration_reports,
    evaluate_calibration,
    load_calibration_panel,
    render_calibrated_prompt,
    split_anchors_and_eval_panel,
)
from src.evaluation.catalog import (  # noqa: E402
    check_catalog,
    check_key,
    checked_ids,
    corpus,
    select_key,
    validate_item,
)
from src.evaluation.constants import (  # noqa: E402
    CATALOG,
    DEFAULT_CONFIG_DIR,
    ID_FILES,
    get_config_dir,
    load_calibration_anchors,
    load_calibration_policy,
    load_judge_prompt,
    load_policy,
    load_pure_judge_prompt,
)
from src.evaluation.grading import grade, grade_pure_llm  # noqa: E402
from src.evaluation.io import digest, load, require, save_new, text_hash  # noqa: E402
from src.evaluation.packet import packet, verify_packet  # noqa: E402
from src.evaluation.reporting import compare, human_sheet, score  # noqa: E402

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class NoRedirect(HTTPRedirectHandler):
    """Judge 엔드포인트가 다른 곳으로 리다이렉트되지 않도록 HTTP 리다이렉트를 차단한다."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def api_settings(endpoint: str, model: str, revision: str) -> dict[str, Any]:
    """고정된 Judge 엔드포인트 설정과 URL 보안을 검증·정규화한다."""
    url = urlsplit(endpoint)
    require(
        url.scheme in {"http", "https"}
        and bool(url.netloc)
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment,
        "Specify a chat completions URL without credentials or query",
    )
    if url.scheme == "http":
        require(url.hostname in _LOCAL_HOSTS, "Remote endpoint needs HTTPS")
    require(bool(model) and bool(revision), "Set --model and the deployed --revision")
    return {
        "endpoint": endpoint,
        "model": model,
        "revision": revision,
        "temperature": 0,
    }


def request_json(
    settings: dict[str, Any],
    prompt: str,
    payload: dict[str, Any],
    *,
    timeout: int = 180,
) -> dict[str, Any]:
    """결정론적 채팅 완성 요청 1건을 보내 단일 JSON 객체 응답을 파싱한다."""
    body = {
        "model": settings["model"],
        "temperature": settings["temperature"],
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("FINDART_JUDGE_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(
        settings["endpoint"], data=json.dumps(body).encode("utf-8"), headers=headers
    )
    url = urlsplit(settings["endpoint"])
    handlers: list[Any] = [NoRedirect()]
    # 루프백 호스트는 환경 프록시(HTTP_PROXY 등)의 간섭을 받지 않도록 프록시를 우회한다.
    if url.hostname in _LOCAL_HOSTS:
        handlers.append(ProxyHandler({}))

    with build_opener(*handlers).open(request, timeout=timeout) as response:
        try:
            response_obj = json.load(response)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Judge HTTP response is not valid JSON "
                f"(line={exc.lineno}, col={exc.colno}: {exc.msg})"
            ) from None

    content = response_obj["choices"][0]["message"]["content"]
    require(isinstance(content, str), "Judge output content must be a JSON string")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Judge content is not valid JSON "
            f"(line={exc.lineno}, col={exc.colno}: {exc.msg})"
        ) from None
    require(isinstance(parsed, dict), "Judge output must be one JSON object")
    return parsed


def cached_call(
    cache_dir: Path,
    settings: dict[str, Any],
    prompt: str,
    payload: dict[str, Any],
    validate: Callable[[dict[str, Any]], Any],
) -> dict[str, Any]:
    """내용 주소 기반 디스크 캐시 또는 실시간 HTTP 호출로 검증된 Judge JSON 응답을 반환한다."""
    cache_key = digest([settings, prompt, payload])
    target = Path(cache_dir) / f"{cache_key}.json"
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


def make_key(args: argparse.Namespace) -> dict[str, Any]:
    """질문과 공시 원문만으로 채점표 초안 템플릿(또는 모델 보조 초안)을 작성한다."""
    qa, docs = corpus(args.prepared, args.split)
    ids = checked_ids(sorted(qa) if args.ids is None else load(args.ids))
    require(set(ids) <= qa.keys(), "IDs outside the selected pool")
    require(
        args.endpoint or not (args.model or args.revision),
        "Specify --endpoint for model drafting",
    )
    require(args.version.strip(), "An answer key needs a version")

    settings = (
        api_settings(args.endpoint, args.model, args.revision)
        if args.endpoint
        else None
    )
    key_prompt = (
        (get_config_dir() / "key_prompt.md").read_text(encoding="utf-8")
        if settings
        else None
    )

    items: list[dict[str, Any]] = []
    for qid in ids:
        qa_row = qa[qid]
        doc_id = qa_row["expected_document_ids"][0]
        source = docs[doc_id]["text"]
        item: dict[str, Any] = {
            "question_id": qid,
            "document_id": doc_id,
            "question": qa_row["question"],
            "facts": [],
            "evidence_lines": [],
            "notes": "",
            "reviewed_by": "",
        }
        if settings and key_prompt is not None:
            payload = {
                "question": qa_row["question"],
                "original_document": [
                    f"{line_no}. {text}"
                    for line_no, text in enumerate(source.splitlines(), 1)
                ],
            }
            drafted = cached_call(
                args.cache,
                settings,
                key_prompt,
                payload,
                lambda result: validate_item(result, source),
            )
            item.update(
                {
                    field: drafted[field]
                    for field in ("facts", "evidence_lines", "notes")
                }
            )
        items.append(item)

    result: dict[str, Any] = {
        "version": args.version,
        "split": args.split,
        "drafted_with": settings,
        "items": items,
    }
    if not settings:
        result["source_lines"] = {
            doc_id: docs[doc_id]["text"].splitlines()
            for doc_id in sorted({row["document_id"] for row in items})
        }
    return result


def _resolve_catalog_path() -> Path:
    """활성 평가 설정 디렉터리 또는 테스트에서 패치된 CATALOG 경로를 반환한다."""
    if CATALOG != DEFAULT_CONFIG_DIR / "answer-key.json":
        return Path(CATALOG)
    return get_config_dir() / "answer-key.json"


def _resolve_judge_runtime(
    args: argparse.Namespace, settings: dict[str, Any]
) -> tuple[str, Any, dict[str, Any]]:
    """Judge 모드(hybrid / pure_llm)에 따라 프롬프트, 검증 함수, 메타데이터를 결정한다."""
    judge_mode = getattr(args, "judge_mode", "hybrid")
    custom_prompt = getattr(args, "prompt", None)
    cfg_dir = get_config_dir()
    if judge_mode == "pure_llm":
        base_prompt = (
            Path(custom_prompt).read_text(encoding="utf-8")
            if custom_prompt is not None
            else load_pure_judge_prompt(cfg_dir)
        )
        if getattr(args, "no_anchors", False):
            anchors = None
        elif getattr(args, "anchors", None) is not None:
            anchors = load_calibration_panel(args.anchors)
        elif (cfg_dir / "calibration-anchors.json").exists():
            anchors = load_calibration_anchors(cfg_dir)
        else:
            anchors = None
        prompt = render_calibrated_prompt(base_prompt, anchors)
        judge_meta = {
            **settings,
            "judge_mode": "pure_llm",
            "prompt_sha256": text_hash(prompt),
        }
        return prompt, grade_pure_llm, judge_meta

    prompt = (
        Path(custom_prompt).read_text(encoding="utf-8")
        if custom_prompt is not None
        else load_judge_prompt(cfg_dir)
    )
    return prompt, grade, settings


def auto_judge(args: argparse.Namespace) -> dict[str, Any]:
    """검증된 채점 패킷의 모든 'ok' 문항에 대해 고정 LLM Judge 호출을 실행한다."""
    pack = load(args.packet)
    verify_packet(pack)
    settings = api_settings(args.endpoint, args.model, args.revision)
    policy = load_policy(get_config_dir())
    prompt, grader, judge_meta = _resolve_judge_runtime(args, settings)

    results: list[dict[str, Any]] = []
    for case in pack["cases"]:
        if case["status"] != "ok":
            continue
        row: dict[str, Any] = {
            "question_id": case["question_id"],
            "request_id": case["request_id"],
        }
        try:
            payload = {"allowed_errors": policy["errors"], **case["task"]}
            row["result"] = cached_call(
                args.cache,
                settings,
                prompt,
                payload,
                lambda decision, current_case=case: grader(current_case, decision),
            )
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
        ) as exc:
            row["error"] = (
                f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
            )
        results.append(row)

    return {"protocol": pack["protocol"], "judge": judge_meta, "rows": results}


def run_calibrate(args: argparse.Namespace) -> dict[str, Any]:
    """보정 패널 대비 채점 결과의 일치율과 Calibration 게이트 통과 여부를 계산한다."""
    panel = load_calibration_panel(args.panel)
    scored = load(args.score)
    cfg_dir = get_config_dir()
    if args.config is not None:
        thresholds = load(args.config).get("thresholds")
    elif (cfg_dir / "calibration-policy.json").exists():
        thresholds = load_calibration_policy(cfg_dir).get("thresholds")
    else:
        thresholds = None

    report = evaluate_calibration(panel, scored["questions"], thresholds=thresholds)
    if args.baseline_score is not None:
        base_scored = load(args.baseline_score)
        base_report = evaluate_calibration(
            panel, base_scored["questions"], thresholds=thresholds
        )
        report = compare_calibration_reports(base_report, report)
    return report


def _add_api_arguments(parser: argparse.ArgumentParser, required: bool) -> None:
    parser.add_argument(
        "--endpoint", required=required, help="Exact /v1/chat/completions URL"
    )
    parser.add_argument("--model", required=required)
    parser.add_argument(
        "--revision", required=required, help="Pinned deployed grading revision"
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "data/evaluation/cache")


def build_parser() -> argparse.ArgumentParser:
    """공통 평가 CLI 인자 파서를 구성한다."""
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)

    key_cmd = cmds.add_parser(
        "make-key", help="Draft a key from questions and documents only"
    )
    key_cmd.add_argument("--split", required=True, choices=["dev", "test"])
    key_cmd.add_argument(
        "--ids",
        type=Path,
        help="JSON array of IDs; defaults to the entire selected pool",
    )
    key_cmd.add_argument("--version", required=True)
    _add_api_arguments(key_cmd, required=False)

    select_cmd = cmds.add_parser(
        "select-key", help="Freeze a split or a subset from the common answer key"
    )
    select_cmd.add_argument("--split", required=True, choices=list(ID_FILES))
    select_cmd.add_argument(
        "--ids",
        type=Path,
        help="JSON array within the selected pool (defaults: fixed 200 for test, full list for dev/calibration)",
    )

    check_cmd = cmds.add_parser(
        "check-key", help="Validate the common catalog and ID lists, or one frozen key"
    )
    check_cmd.add_argument("--key", type=Path, default=None)
    check_cmd.add_argument(
        "--require-reviewed",
        action="store_true",
        help="Optional audit of reviewer signatures",
    )

    prep_cmd = cmds.add_parser(
        "prepare", help="Bind a frozen answer key to stored predictions"
    )
    prep_cmd.add_argument("--key", type=Path, required=True)
    prep_cmd.add_argument("--predictions", type=Path, required=True)
    prep_cmd.add_argument("--run", help="Select one run from a mixed predictions.jsonl")
    prep_cmd.add_argument("--mode", choices=["oracle", "rag"], required=True)

    for sub in (key_cmd, select_cmd, prep_cmd, check_cmd):
        sub.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")

    judge_cmd = cmds.add_parser(
        "judge", help="Send blind tasks to an explicitly chosen endpoint"
    )
    judge_cmd.add_argument("--packet", type=Path, required=True)
    judge_cmd.add_argument(
        "--judge-mode",
        choices=["hybrid", "pure_llm"],
        default="hybrid",
        help="Hybrid rule+LLM rubric or calibrated pure LLM judge",
    )
    judge_cmd.add_argument(
        "--prompt",
        type=Path,
        help="Override judge prompt file (defaults to judge.md or pure_judge.md)",
    )
    judge_cmd.add_argument(
        "--anchors",
        type=Path,
        help="Calibration anchor JSON/JSONL for pure_llm (defaults to configs calibration-anchors.json)",
    )
    judge_cmd.add_argument(
        "--no-anchors",
        action="store_true",
        help="Run pure_llm without calibration few-shot anchors",
    )
    _add_api_arguments(judge_cmd, required=True)

    human_cmd = cmds.add_parser(
        "human-sheet", help="Create a blind review sheet with optional selected IDs"
    )
    human_cmd.add_argument("--packet", type=Path, required=True)
    human_cmd.add_argument(
        "--ids", type=Path, help="JSON array of question IDs to review"
    )

    score_cmd = cmds.add_parser(
        "score", help="Local scoring and optional human adjudication"
    )
    score_cmd.add_argument("--packet", type=Path, required=True)
    score_cmd.add_argument("--reviews", type=Path, help="Automatic judgment file")
    score_cmd.add_argument(
        "--human",
        type=Path,
        action="append",
        help="Review sheet; repeat for separate sets of question IDs",
    )

    pair_cmd = cmds.add_parser(
        "compare", help="Paired evaluation retaining the full question denominator"
    )
    pair_cmd.add_argument("--base", type=Path, required=True)
    pair_cmd.add_argument("--candidate", type=Path, required=True)
    pair_cmd.add_argument(
        "--scope",
        choices=["sft", "pipeline"],
        default="sft",
        help="Control the actual contexts for SFT or compare whole pipelines",
    )

    split_cmd = cmds.add_parser(
        "split-anchors",
        help="Split calibration panel into disjoint anchors and eval set",
    )
    split_cmd.add_argument("--panel", type=Path, required=True)
    split_cmd.add_argument("--anchors-out", type=Path, required=True)
    split_cmd.add_argument("--eval-out", type=Path, required=True)
    split_cmd.add_argument("--limit", type=int, default=6)
    split_cmd.add_argument("--max-per-grade", type=int, default=2)

    cal_cmd = cmds.add_parser(
        "calibrate",
        help="Evaluate judge score agreement and calibration gate against a panel",
    )
    cal_cmd.add_argument("--panel", type=Path, required=True)
    cal_cmd.add_argument("--score", type=Path, required=True)
    cal_cmd.add_argument("--baseline-score", type=Path)
    cal_cmd.add_argument("--config", type=Path)
    cal_cmd.add_argument("--strict-gate", action="store_true")

    for sub in (
        key_cmd,
        select_cmd,
        prep_cmd,
        judge_cmd,
        human_cmd,
        score_cmd,
        pair_cmd,
        cal_cmd,
    ):
        sub.add_argument("--out", type=Path, required=True)
    return cli


def main(argv: list[str] | None = None) -> None:
    cli = build_parser()
    args = cli.parse_args(argv)
    try:
        if args.action == "check-key":
            key_path = args.key if args.key is not None else _resolve_catalog_path()
            checked = load(key_path)
            if "split" in checked:
                summary = check_key(
                    checked,
                    *corpus(args.prepared, checked["split"]),
                    args.require_reviewed,
                )
            else:
                summary = check_catalog(checked, args.prepared, args.require_reviewed)
            print(json.dumps(summary))
            return

        if args.action == "split-anchors":
            require(
                not args.anchors_out.exists() and not args.eval_out.exists(),
                "Output exists; choose new run files for anchors and eval panel",
            )
            anchors, holdout = split_anchors_and_eval_panel(
                load_calibration_panel(args.panel),
                limit=args.limit,
                max_per_grade=args.max_per_grade,
            )
            save_new(args.anchors_out, anchors)
            save_new(args.eval_out, holdout)
            print(
                json.dumps(
                    {
                        "anchors_out": str(args.anchors_out),
                        "eval_out": str(args.eval_out),
                        "anchors": len(anchors),
                        "eval_panel": len(holdout),
                    }
                )
            )
            return

        require(
            not args.out.exists(), f"Output exists; choose a new run file: {args.out}"
        )
        if args.action == "make-key":
            result: Any = make_key(args)
        elif args.action == "select-key":
            result = select_key(
                load(_resolve_catalog_path()),
                args.prepared,
                args.split,
                load(args.ids) if args.ids else None,
            )
        elif args.action == "prepare":
            result = packet(
                load(args.key), args.prepared, args.predictions, args.mode, args.run
            )
        elif args.action == "judge":
            result = auto_judge(args)
        elif args.action == "human-sheet":
            result = human_sheet(
                load(args.packet), load(args.ids) if args.ids else None
            )
        elif args.action == "score":
            overrides = (
                [row for sheet in args.human for row in load(sheet)]
                if args.human
                else None
            )
            result = score(
                load(args.packet),
                load(args.reviews) if args.reviews else None,
                overrides,
            )
        elif args.action == "calibrate":
            result = run_calibrate(args)
        else:
            result = compare(load(args.base), load(args.candidate), args.scope)

        save_new(args.out, result)
        print(args.out)
        if args.action == "calibrate" and args.strict_gate:
            passed = result.get(
                "candidate_gate_passed", result.get("gate", {}).get("passed")
            )
            require(bool(passed), "Calibration gate failed")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
    ) as exc:
        cli.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
