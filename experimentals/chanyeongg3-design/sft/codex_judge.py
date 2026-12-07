"""Codex 직접 채점(gpt-6.2-sol, xhigh) 인계 패키지 생성 및 판정 결과 수집기.

팀 공식 채점은 API 호출이 아니라 Codex가 직접 판정하는 방식(`codex_direct`)이다.
이 스크립트는 다음 두 가지만 한다.

- `build`: 기존 `judged_pure_llm/<모델>/packet.json`에서 Judge 입력(system 프롬프트 + 문항별 payload)을
  Codex가 읽을 파일로 내보낸다.
- `ingest`: Codex가 만든 `results/<모델>.jsonl`을 공식 검증(`grade_pure_llm`)과 공식 점수 계산(`score`)에 통과시켜
  기존 채점 산출물과 같은 형식(`judge.json`, `score.json`, `scores.jsonl`)으로 저장한다.

API 호출은 하지 않는다. 시험지 `sft-test-200`은 다루지 않는다(Dev 90 전용).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# 저장소 루트: sft -> chanyeongg3-design -> experimentals -> findart-qa
REPO = Path(__file__).resolve().parents[3]
EXP = REPO / "data/experiments/chanyeongg3-design/sft_3way_20261204"
HANDOFF = EXP / "codex_judge_handoff"

MODELS = [
    "baseline",
    "model_a_ep1",
    "model_a_ep2",
    "model_a_ep3",
    "model_b_s2ep1",
    "model_b_s2ep2",
    "model_c_ep2",
    "model_d_minedit_ep2",
]

JUDGE_META = {
    "model": "gpt-6.2-sol",
    "revision": "codex-direct-medium-2026-12-04",
    "method": "codex_direct",
    "reasoning_effort": "medium",
}


def _import_eval():
    """저장소 공용 평가 패키지를 불러온다(복제하지 않고 직접 import)."""
    sys.path.insert(0, str(REPO))
    from src import evaluation as ev
    from src.evaluation_reports import score as build_score

    return ev, build_score


def _packet_path(model: str) -> Path:
    return EXP / "judged_pure_llm" / f"{model}_dev90" / "packet.json"


def cmd_build(args: argparse.Namespace) -> None:
    """Codex가 읽을 입력 파일과 system 프롬프트를 만든다."""
    ev, _ = _import_eval()
    cfg = ev.get_config_dir()
    prompt = ev.render_calibrated_prompt(
        ev.load_pure_judge_prompt(cfg), ev.load_calibration_anchors(cfg)
    )
    (HANDOFF / "inputs").mkdir(parents=True, exist_ok=True)
    (HANDOFF / "results").mkdir(parents=True, exist_ok=True)
    (HANDOFF / "system_prompt.md").write_text(prompt, encoding="utf-8")
    for model in MODELS:
        pack = json.loads(_packet_path(model).read_text(encoding="utf-8"))
        rows = []
        for case in pack["cases"]:
            if case["status"] != "ok":
                continue
            payload = {"allowed_errors": ev.POLICY["errors"], **case["task"]}
            rows.append(
                {
                    "question_id": int(case["question_id"]),
                    "request_id": case["request_id"],
                    "payload": payload,
                }
            )
        out = HANDOFF / "inputs" / f"{model}.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[build] {model}: {len(rows)}문항 -> {out.name}")
    print(f"[build] system 프롬프트: {HANDOFF / 'system_prompt.md'}")


def cmd_add_model(args: argparse.Namespace) -> None:
    """새 모델의 Dev 90 예측을 채점 packet과 Codex·Claude 입력 파일로 등록한다.

    이후 `ingest`가 같은 이름으로 결과를 받을 수 있다. 이름은 `_dev90`을 뺀 모델 이름(예: model_avg_a1_b2)이다.
    """
    import hashlib

    ev, _ = _import_eval()
    name = args.name
    docs: dict[str, str] = {}
    with (REPO / "data/prepared/rag_documents.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                docs[str(d["document_id"])] = str(d["text"])
    work = HANDOFF / "work"
    work.mkdir(parents=True, exist_ok=True)
    oracle = work / f"{name}_oracle_predictions.jsonl"
    count = 0
    with Path(args.predictions).open(encoding="utf-8") as fin, oracle.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            doc_ids = r.get("document_ids") or [c["document_id"] for c in (r.get("contexts") or [])]
            ctx_hash = r.get("context_sha256")
            if not ctx_hash and len(doc_ids) == 1 and doc_ids[0] in docs:
                ctx_hash = hashlib.sha256(docs[doc_ids[0]].encode("utf-8")).hexdigest()
            failed = bool(r.get("generation_error")) or r.get("status") == "error"
            fout.write(
                json.dumps(
                    {
                        "question_id": int(r["question_id"]),
                        "status": "error" if failed else "ok",
                        "answer": r.get("answer", ""),
                        "document_ids": doc_ids,
                        "context_sha256": ctx_hash,
                        "generated_tokens": r.get("generated_tokens"),
                        "max_new_tokens": int(r.get("max_new_tokens") or 1024),
                        "finish_reason": r.get("finish_reason"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
    if count != 90:
        raise ValueError(f"Dev 90 예측이 90건이어야 합니다(현재 {count}건).")
    pack = ev.packet(ev.load(EXP / "dataset/dev_90_key.json"), REPO / "data/prepared", oracle, "oracle", None)
    ev.verify_packet(pack)
    packet_file = _packet_path(name)
    packet_file.parent.mkdir(parents=True, exist_ok=True)
    packet_file.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    (HANDOFF / "inputs").mkdir(parents=True, exist_ok=True)
    (HANDOFF / "results").mkdir(parents=True, exist_ok=True)
    rows = 0
    with (HANDOFF / "inputs" / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
        for case in pack["cases"]:
            if case["status"] != "ok":
                continue
            payload = {"allowed_errors": ev.POLICY["errors"], **case["task"]}
            fh.write(
                json.dumps(
                    {"question_id": int(case["question_id"]), "request_id": case["request_id"], "payload": payload},
                    ensure_ascii=False,
                )
                + "\n"
            )
            rows += 1
    print(f"[add-model] {name}: packet {packet_file}, 입력 {rows}문항 -> inputs/{name}.jsonl")


def _export_scores_jsonl(score_obj: dict, dst: Path) -> None:
    """기존 `scores.jsonl`과 같은 형식으로 문항별 등급을 저장한다."""
    with dst.open("w", encoding="utf-8") as fh:
        for q in score_obj["questions"]:
            auto = q.get("auto") or {}
            errors = auto.get("errors") or []
            detail = auto.get("detail") or {}
            notes = detail.get("notes") or detail.get("summary") or ""
            if not notes:
                notes = f"coverage={q.get('coverage')}, grounding={q.get('grounding')}"
            row = {
                "question_id": int(q["question_id"]),
                "grade": q.get("grade") or "판정 보류",
                "primary_error": errors[0] if errors else None,
                "errors": errors,
                "coverage": q.get("coverage"),
                "grounding": q.get("grounding"),
                "reason": notes,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_results(path: Path) -> dict[int, dict]:
    """Codex 결과 파일(JSONL)을 문항 ID 기준으로 읽는다."""
    out: dict[int, dict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = int(row["question_id"])
        if qid in out:
            raise ValueError(f"{path.name}:{n} 문항 {qid}가 중복되었습니다.")
        out[qid] = row["result"]
    return out


def cmd_ingest(args: argparse.Namespace) -> None:
    """Codex 결과를 공식 검증·점수 계산에 통과시켜 저장한다."""
    ev, build_score = _import_eval()
    cfg = ev.get_config_dir()
    prompt = ev.render_calibrated_prompt(
        ev.load_pure_judge_prompt(cfg), ev.load_calibration_anchors(cfg)
    )
    results_dir = Path(args.results_dir)
    out_root = Path(args.out_root)
    pattern = re.compile(r"^(?P<model>.+?)(?:__(?P<run>r\d+))?\.jsonl$")
    summary = []
    for path in sorted(results_dir.glob("*.jsonl")):
        m = pattern.match(path.name)
        if not m or not _packet_path(m["model"]).is_file():  # add-model로 등록된 모델도 허용
            print(f"[건너뜀] 알 수 없는 파일 이름: {path.name}")
            continue
        model, run = m["model"], m["run"] or "r1"
        pack = json.loads(_packet_path(model).read_text(encoding="utf-8"))
        ev.verify_packet(pack)
        results = _load_results(path)
        ok_cases = [c for c in pack["cases"] if c["status"] == "ok"]
        problems = []
        rows = []
        for case in ok_cases:
            qid = int(case["question_id"])
            res = results.get(qid)
            if res is None:
                problems.append(f"문항 {qid}: 결과 없음")
                continue
            try:
                ev.grade_pure_llm(case, res)
            except Exception as exc:  # 형식·근거 위반은 사유와 함께 모아서 보고한다.
                problems.append(f"문항 {qid}: {str(exc)[:120]}")
                continue
            rows.append({"question_id": case["question_id"], "request_id": case["request_id"], "result": res})
        extra = sorted(set(results) - {int(c["question_id"]) for c in ok_cases})
        if extra:
            problems.append(f"packet에 없는 문항 ID: {extra}")
        if problems:
            print(f"[실패] {path.name}: {len(problems)}건 문제 (점수 계산 안 함)")
            for p in problems[:15]:
                print("   -", p)
            continue
        judge_meta = {
            **JUDGE_META,
            **({"model": args.judge_model} if args.judge_model else {}),
            **({"method": args.judge_method} if args.judge_method else {}),
            **({"revision": args.judge_revision} if args.judge_revision else {}),
            "judge_mode": "pure_llm",
            "prompt_sha256": ev.text_hash(prompt),
        }
        judge_out = {"protocol": pack["protocol"], "judge": judge_meta, "rows": rows}
        score_obj = build_score(pack, judge_out, None)
        dst = out_root / f"{model}_dev90_{run}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "packet.json").write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
        (dst / "judge.json").write_text(json.dumps(judge_out, ensure_ascii=False, indent=2), encoding="utf-8")
        (dst / "score.json").write_text(json.dumps(score_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        _export_scores_jsonl(score_obj, dst / "scores.jsonl")
        counts: dict[str, int] = {}
        for q in score_obj["questions"]:
            g = str(q.get("grade") or "판정 보류")
            counts[g] = counts.get(g, 0) + 1
        summary.append((model, run, counts))
        print(f"[완료] {model} {run}: 완전 충족 {counts.get('완전 충족', 0)}/{len(ok_cases)} {counts}")
    if summary:
        print("\n| 모델 | 채점 | 완전 충족 | 부분 충족 | 미흡 | 보류 |\n|---|---|---:|---:|---:|---:|")
        for model, run, c in summary:
            print(f"| {model} | {run} | {c.get('완전 충족', 0)} | {c.get('부분 충족', 0)} | {c.get('미흡', 0)} | {c.get('판정 보류', 0)} |")


def main() -> None:
    """명령행 진입점."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="Codex 입력 파일 생성").set_defaults(func=cmd_build)
    am = sub.add_parser("add-model", help="새 모델의 Dev 90 예측을 채점 입력으로 등록")
    am.add_argument("--name", required=True, help="모델 이름(예: model_avg_a1_b2)")
    am.add_argument("--predictions", required=True, help="eval_p0.py가 만든 predictions.jsonl")
    am.set_defaults(func=cmd_add_model)
    p = sub.add_parser("ingest", help="Codex 결과 수집·점수 계산")
    p.add_argument("--results-dir", default=str(HANDOFF / "results"))
    p.add_argument("--out-root", default=str(EXP / "judged_codex_sol"))
    p.add_argument("--judge-model", default=None, help="Judge 모델명 표기를 덮어쓴다. 팀 규약 Judge(gpt-6.2-sol)가 아니면 참고용 기록일 뿐 판단 근거로 쓰지 않는다.")
    p.add_argument("--judge-method", default=None, help="기본 채점 방식 이름을 덮어쓴다.")
    p.add_argument("--judge-revision", default=None, help="기본 Judge 리비전 표기를 덮어쓴다.")
    p.set_defaults(func=cmd_ingest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
