"""4종 비교 고정 RAG 입력 내보내기 및 튜터 배포 SFT 엔드포인트 추론·평가 연결 CLI."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from dotenv import load_dotenv

from experimentals.u_10o0o.rag.adaptive_crag.graph import AdaptiveCRAGWorkflow
from experimentals.u_10o0o.rag.adaptive_crag.hybrid_retriever import (
    HybridContextualRetriever,
)
from experimentals.u_10o0o.rag.adaptive_crag.precision_graph import (
    PrecisionSpanWorkflow,
    PrecisionToolClient,
)
from experimentals.u_10o0o.rag.adaptive_crag.run_retrieval_sweep import (
    write_run_metadata,
)
from experimentals.u_10o0o.rag.adaptive_crag.semantic_indexer import (
    load_or_build_semantic_db,
)
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    StructureCatalog,
)
from src.evaluation import is_loopback_url
from src.evaluation.calibration import render_calibrated_prompt
from src.evaluation.catalog import checked_ids, corpus
from src.evaluation.constants import (
    get_config_dir,
    load_calibration_anchors,
    load_policy,
    load_pure_judge_prompt,
)
from src.evaluation.grading import grade_pure_llm
from src.evaluation.io import digest, load, text_hash
from src.evaluation.packet import verify_packet
from src.postthink import strip_think_tags
from src.rag import BM25RetrieverAssembler
from src.rag.crag.luna_client import LunaClient

ROOT = Path(__file__).resolve().parents[4]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")


def export_comparison_suite(args: argparse.Namespace) -> None:
    """H0_top3, H3_HighRecall, H5_Balanced, H5_UltraTight 4종 고정 비교 입력 JSONL을 일괄 생성한다."""
    if args.env_file:
        load_dotenv(args.env_file, override=True)

    cfg = load(ROOT / args.config)
    prepared = ROOT / cfg["prepared_dir"]
    qa, docs = corpus(prepared, args.split)
    doc_list = [docs[did] for did in sorted(docs)]
    out_root = ROOT / cfg["output_root"]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ids_path = Path(args.ids) if args.ids else (ROOT / cfg["dev_ids_path"])
    qids = checked_ids(load(ids_path))

    catalog = StructureCatalog(doc_list, db_path=out_root / "catalog_v2.sqlite3")
    sem_db = load_or_build_semantic_db(catalog, cfg, workers=16, use_llm=True)
    h0 = BM25RetrieverAssembler(docs)
    ret = HybridContextualRetriever(catalog, cfg, chunk_strategy="blocks", use_dense=True)

    wf_h3 = AdaptiveCRAGWorkflow(
        catalog,
        ret,
        cfg,
        luna=LunaClient(
            model=cfg["luna"]["model"],
            cache_dir=out_root / "luna_cache",
            max_output_tokens=int(cfg["luna"]["max_output_tokens"]),
        ),
    )
    wf_h5 = PrecisionSpanWorkflow(
        sem_db,
        ret,
        cfg,
        tool_client=PrecisionToolClient(
            model=cfg["luna"]["model"],
            cache_dir=out_root / "precision_cache",
            max_output_tokens=1400,
        ),
    )

    h0_rows, h3_rows, h5_bal_rows, h5_tight_rows = [], [], [], []

    for qid in qids:
        q = qa[qid]["question"]
        o0 = h0.assemble_top3_multidoc(q)
        h0_rows.append(
            {
                "question_id": qid,
                "question": q,
                "arm": "H0_top3",
                "messages": o0["messages"],
                "contexts": o0["contexts"],
                "context_sha256": o0["context_sha256"],
                "retrieved_document_ids": o0["retrieved_document_ids"],
                "generation_mode": "b512g",
            }
        )

    def _build_h3(qid: int) -> dict[str, Any]:
        q = qa[qid]["question"]
        o3 = wf_h3.run_turn(
            q,
            mode="batch_eval",
            run_options={
                "use_luna": True,
                "luna_strategy": "prune",
                "effort": "none",
                "adaptive_skip": True,
                "allow_section_trim": False,
                "enable_crag": True,
                "top_n": 3,
            },
        )
        p3 = o3["final_payload"]
        return {
            "question_id": qid,
            "question": q,
            "arm": "H3_HighRecall",
            "messages": p3["messages"],
            "contexts": [
                {"document_id": c["document_id"], "text": c["text"]} for c in p3["contexts"]
            ],
            "context_sha256": p3["context_sha256"],
            "retrieved_document_ids": p3["retrieved_document_ids"],
            "generation_mode": o3["generation_mode"],
            "telemetry": o3["telemetry"],
        }

    def _build_h5(qid: int, span_policy: str, arm_prefix: str) -> dict[str, Any]:
        q = qa[qid]["question"]
        o5 = wf_h5.run_question(
            q,
            mode="batch_eval",
            run_options={
                "effort": args.h5_effort,
                "max_steps": 3,
                "preview_chars": 1200,
                "span_policy": span_policy,
            },
        )
        p5 = o5["final_payload"]
        return {
            "question_id": qid,
            "question": q,
            "arm": f"{arm_prefix}_{args.h5_effort}",
            "messages": p5["messages"],
            "contexts": [
                {"document_id": c["document_id"], "text": c["text"]} for c in p5["contexts"]
            ],
            "context_sha256": p5["context_sha256"],
            "retrieved_document_ids": p5["retrieved_document_ids"],
            "generation_mode": o5["generation_mode"],
            "telemetry": o5["telemetry"],
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        h3_rows = list(pool.map(_build_h3, qids))
        h5_bal_rows = list(pool.map(lambda qid: _build_h5(qid, "balanced", "H5_Balanced"), qids))
        h5_tight_rows = list(
            pool.map(lambda qid: _build_h5(qid, "ultra_tight", "H5_Precision"), qids)
        )

    p_h0 = out_dir / f"inputs_{args.split}_h0_top3.jsonl"
    p_h3 = out_dir / f"inputs_{args.split}_h3_high_recall.jsonl"
    p_h5_bal = out_dir / f"inputs_{args.split}_h5_balanced_{args.h5_effort}.jsonl"
    p_h5_tight = out_dir / f"inputs_{args.split}_h5_ultratight_{args.h5_effort}.jsonl"
    _write_jsonl(p_h0, h0_rows)
    _write_jsonl(p_h3, h3_rows)
    _write_jsonl(p_h5_bal, h5_bal_rows)
    _write_jsonl(p_h5_tight, h5_tight_rows)
    write_run_metadata(
        out_dir,
        run_id=out_dir.name,
        split=args.split,
        ids=qids,
        config={"config_path": args.config, "h5_effort": args.h5_effort},
        extra={"script": "run_sft_endpoint_eval.py", "command": "export-suite"},
    )

    print(f"4종 고정 입력 내보내기 완료 ({len(qids)}문항):", flush=True)
    print(f"  - H0 (기준선): {p_h0}", flush=True)
    print(f"  - H3 (고회수): {p_h3}", flush=True)
    print(f"  - H5 Balanced (균형 정밀발췌): {p_h5_bal}", flush=True)
    print(f"  - H5 UltraTight (초압축 정밀발췌): {p_h5_tight}", flush=True)


_VLLM_INPUT_TOKENS_RE = re.compile(
    r"(?:passed|resulted in|request has)\s+(\d+)\s+(?:input\s+)?tokens", re.IGNORECASE
)
_VLLM_MAX_LEN_RE = re.compile(r"maximum context length is\s+(\d+)\s+tokens", re.IGNORECASE)
_STAGE1_CHECKLIST_GUIDE = (
    "\n\n[추론 단계 필수 검증 체크리스트]\n"
    "1) 질문의 모든 세부 요구사항(원수치, 단위, 연결/별도 기준, 날짜, 법령·조문·시행일, '-' 표기, 원인·배경)을 항목별로 빠짐없이 점검하라.\n"
    "2) 비율·증감·비교 질문은 절대 차이(%p·증감액)뿐 아니라 전기 대비 상대 변화율(%)까지 분모·분자 자릿수를 재확인해 소수 둘째 자리 반올림까지 끝까지 검산하라.\n"
    "3) 복수 후보 문서가 주어진 경우 서로 다른 후보 문서의 수치나 명단을 절대 합산·혼합하지 말고, 질문 대상 회사의 단일 문서만 근거로 특정하라.\n"
    "4) 지문에 직접 명시되지 않은 추측·단정·외부 예시는 배제하고, 근거가 부족한 항목은 한계를 명확히 정리하라."
)


def _post_chat_once(
    endpoint: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> tuple[dict[str, Any] | None, str | None, int | None]:
    """단일 HTTP POST 요청을 전송해 (JSON 응답, 에러 메시지, HTTP 코드)를 반환한다."""
    req = Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        # 로컬 루프백 주소는 시스템 HTTP_PROXY 영향을 받지 않도록 ProxyHandler({})로 우회한다.
        if is_loopback_url(endpoint):
            opener = build_opener(ProxyHandler({}))
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8")), None, resp.status
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), None, resp.status
    except HTTPError as exc:
        err_body = exc.read().decode("utf-8", "replace")
        return None, f"HTTP {exc.code}: {err_body[:500]}", exc.code
    except (URLError, TimeoutError) as exc:
        return None, str(exc), None


def _post_with_retry_and_clamp(
    endpoint: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """일시 오류는 재시도하고, vLLM max_model_len(8192) 초과 HTTP 400 시 가용 max_tokens로 1회 보정한다."""
    clamped = False
    cur_body = dict(body)
    for attempt in range(3):
        data, err, code = _post_chat_once(endpoint, cur_body, headers, timeout)
        if data is not None:
            return data, None, clamped
        if code == 400 and err and not clamped:
            m_in = _VLLM_INPUT_TOKENS_RE.search(err)
            m_max = _VLLM_MAX_LEN_RE.search(err)
            if m_in:
                in_toks = int(m_in.group(1))
                max_ctx = int(m_max.group(1)) if m_max else 8192
                avail = max_ctx - in_toks - 16
                if avail >= 64:
                    cur_body = {
                        **cur_body,
                        "max_tokens": min(int(cur_body.get("max_tokens", 1024)), avail),
                    }
                    clamped = True
                    continue
            return None, err, clamped
        if attempt == 2:
            return None, err or "retry_exhausted", clamped
        time.sleep(1.5 * (attempt + 1))
    return None, "retry_exhausted", clamped


def call_chat_endpoint(
    *,
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    thinking_mode: str,
    item_gen_mode: str,
    base_model: str = "qwen3-14b-base",
    think_budget: int = 512,
    answer_budget: int = 768,
    stage1_guide: str = "none",
    api_token: str | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """OpenAI 호환 /v1/chat/completions SFT 엔드포인트(p0lock·2-Stage Post-Think 포함)를 호출한다."""
    headers = {"Content-Type": "application/json"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"

    t0 = time.perf_counter()

    # 정식 2-Stage Post-Think (Base <think> -> LoRA continue_final_message 답변)
    use_two_stage = thinking_mode == "postthink_b512g" or (
        thinking_mode == "adaptive_postthink" and item_gen_mode == "b512g"
    )
    if use_two_stage:
        stage1_messages = [dict(m) for m in messages]
        if stage1_guide == "checklist" and stage1_messages:
            if stage1_messages[0].get("role") == "system":
                stage1_messages[0]["content"] = (
                    str(stage1_messages[0].get("content") or "") + _STAGE1_CHECKLIST_GUIDE
                )
            else:
                stage1_messages.insert(
                    0, {"role": "system", "content": _STAGE1_CHECKLIST_GUIDE.strip()}
                )
        stage1_body: dict[str, Any] = {
            "model": base_model,
            "messages": stage1_messages,
            "temperature": temperature,
            "max_tokens": think_budget,
            "stop": ["</think>"],
            "chat_template_kwargs": {"enable_thinking": True},
        }
        d1, err1, clamp1 = _post_with_retry_and_clamp(endpoint, stage1_body, headers, timeout)
        if d1 is None:
            return {
                "status": "error",
                "error": f"stage1:{err1}",
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "max_tokens_clamped": clamp1,
            }
        raw_think = ((d1.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        think_body = raw_think.strip()
        if think_body.startswith("<think>"):
            think_body = think_body[len("<think>") :].strip()
        if "</think>" in think_body:
            think_body = think_body.split("</think>", 1)[0].strip()

        assistant_prefix = f"<think>\n{think_body}\n</think>\n\n"
        stage2_body: dict[str, Any] = {
            "model": model,
            "messages": list(messages) + [{"role": "assistant", "content": assistant_prefix}],
            "temperature": temperature,
            "max_tokens": answer_budget,
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
        d2, err2, clamp2 = _post_with_retry_and_clamp(endpoint, stage2_body, headers, timeout)
        elapsed_sec = round(time.perf_counter() - t0, 3)
        if d2 is None:
            return {
                "status": "error",
                "error": f"stage2:{err2}",
                "elapsed_sec": elapsed_sec,
                "max_tokens_clamped": clamp1 or clamp2,
            }
        ch2 = (d2.get("choices") or [{}])[0]
        raw_ans = (ch2.get("message") or {}).get("content") or ""
        answer = strip_think_tags(
            raw_ans.split("</think>", 1)[1] if "</think>" in raw_ans else raw_ans
        )
        u1 = d1.get("usage") or {}
        u2 = d2.get("usage") or {}
        return {
            "status": "ok",
            "answer": answer,
            "finish_reason": ch2.get("finish_reason"),
            "generated_tokens": (u1.get("completion_tokens") or 0)
            + (u2.get("completion_tokens") or 0),
            "think_tokens": u1.get("completion_tokens"),
            "answer_tokens": u2.get("completion_tokens"),
            "prompt_tokens": u1.get("prompt_tokens"),
            "elapsed_sec": elapsed_sec,
            "max_tokens_clamped": clamp1 or clamp2,
            "effective_mode": "postthink_b512g",
        }

    # 단일 호출 경로 (p0lock / b512g / adaptive / endpoint_default)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if thinking_mode in {"p0lock", "adaptive_postthink"}:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_mode == "b512g":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    elif thinking_mode == "adaptive":
        body["chat_template_kwargs"] = {"enable_thinking": (item_gen_mode == "b512g")}

    data, err, clamped = _post_with_retry_and_clamp(endpoint, body, headers, timeout)
    elapsed_sec = round(time.perf_counter() - t0, 3)
    if data is None:
        return {
            "status": "error",
            "error": err,
            "elapsed_sec": elapsed_sec,
            "max_tokens_clamped": clamped,
        }
    choice = (data.get("choices") or [{}])[0]
    raw_content = (choice.get("message") or {}).get("content") or ""
    # </think>가 포함된 응답이면 최종 답변부만 깔끔히 분리한다.
    if "</think>" in raw_content:
        answer = strip_think_tags(raw_content.split("</think>", 1)[1])
    else:
        answer = strip_think_tags(raw_content)
    usage = data.get("usage") or {}
    return {
        "status": "ok",
        "answer": answer,
        "finish_reason": choice.get("finish_reason"),
        "generated_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "elapsed_sec": elapsed_sec,
        "max_tokens_clamped": clamped,
        "effective_mode": "p0lock"
        if thinking_mode in {"p0lock", "adaptive_postthink"}
        else thinking_mode,
    }


def run_endpoint_inference(args: argparse.Namespace) -> None:
    """고정 입력 JSONL을 튜터 배포 SFT 엔드포인트로 추론해 공식 predictions.jsonl을 생성한다."""
    if getattr(args, "env_file", ""):
        load_dotenv(args.env_file, override=True)
    in_path = Path(args.inputs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        items = items[: args.limit]

    existing: dict[int, dict[str, Any]] = {}
    if args.resume and out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    existing[int(rec["question_id"])] = rec

    token = (
        args.api_token
        or os.environ.get("HF_CALL_TOKEN")
        or os.environ.get("SFT_ENDPOINT_TOKEN")
        or os.environ.get("OPENAI_API_KEY")
    )

    progress_lock = threading.Lock()
    done_cnt = {"n": 0, "ok": 0, "err": 0, "clamped": 0}
    total_n = len(items)

    def _infer_one(item: dict[str, Any]) -> dict[str, Any]:
        qid = int(item["question_id"])
        if qid in existing:
            rec = existing[qid]
        else:
            res = call_chat_endpoint(
                endpoint=args.endpoint,
                model=args.model,
                messages=item["messages"],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                thinking_mode=args.thinking_mode,
                item_gen_mode=str(item.get("generation_mode", "b512g")),
                base_model=getattr(args, "base_model", "qwen3-14b-base"),
                think_budget=getattr(args, "think_budget", 512),
                answer_budget=getattr(args, "answer_budget", 768),
                stage1_guide=getattr(args, "stage1_guide", "none"),
                api_token=token,
                timeout=args.timeout,
            )
            rec = {
                "question_id": qid,
                "run": args.run_name or item.get("arm", "rag"),
                "status": res["status"],
                "contexts": item["contexts"],
                "context_sha256": item["context_sha256"],
                "retrieved_document_ids": item["retrieved_document_ids"],
                "max_new_tokens": args.max_tokens,
                "thinking_mode_requested": args.thinking_mode,
                "effective_mode": res.get("effective_mode"),
                "generation_mode_hint": item.get("generation_mode"),
                "prompt_tokens": res.get("prompt_tokens"),
                "max_tokens_clamped": bool(res.get("max_tokens_clamped")),
                "elapsed_sec": res.get("elapsed_sec"),
            }
            if res["status"] == "ok":
                rec["answer"] = res["answer"]
                rec["finish_reason"] = res.get("finish_reason")
                rec["generated_tokens"] = res.get("generated_tokens")
                if res.get("think_tokens") is not None:
                    rec["think_tokens"] = res.get("think_tokens")
                    rec["answer_tokens"] = res.get("answer_tokens")
            else:
                rec["error"] = res.get("error")
        with progress_lock:
            done_cnt["n"] += 1
            if rec.get("status") == "ok":
                done_cnt["ok"] += 1
            else:
                done_cnt["err"] += 1
            if rec.get("max_tokens_clamped"):
                done_cnt["clamped"] += 1
            if done_cnt["n"] % 20 == 0 or done_cnt["n"] == total_n:
                print(
                    f"[{args.run_name or 'infer'}] {done_cnt['n']}/{total_n} "
                    f"(ok={done_cnt['ok']}, err={done_cnt['err']}, clamped={done_cnt['clamped']})",
                    flush=True,
                )
        return rec

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            preds = list(pool.map(_infer_one, items))
    else:
        preds = [_infer_one(it) for it in items]

    _write_jsonl(out_path, preds)
    write_run_metadata(
        out_path.parent,
        run_id=args.run_name or out_path.parent.name,
        ids=[int(p["question_id"]) for p in preds if "question_id" in p],
        config={
            "model": args.model,
            "base_model": args.base_model,
            "thinking_mode": args.thinking_mode,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        },
        extra={
            "script": "run_sft_endpoint_eval.py",
            "command": "infer",
            "output_file": out_path.name,
        },
    )
    ok_cnt = sum(p["status"] == "ok" for p in preds)
    clamped_cnt = sum(bool(p.get("max_tokens_clamped")) for p in preds)
    print(
        f"추론 완료: {out_path} (ok={ok_cnt}/{len(preds)}, clamped={clamped_cnt})",
        flush=True,
    )


def run_luna_pure_judge(args: argparse.Namespace) -> None:
    """공식 pure_llm 프롬프트·6-앵커·grade_pure_llm 계약으로 gpt-6-luna 병렬 블라인드 채점을 수행한다."""
    if getattr(args, "env_file", ""):
        load_dotenv(args.env_file, override=True)

    from openai import OpenAI

    pack = load(args.packet)
    verify_packet(pack)
    cfg_dir = get_config_dir()
    policy = load_policy()
    base_prompt = load_pure_judge_prompt(cfg_dir)
    anchors = load_calibration_anchors(cfg_dir)
    prompt = render_calibrated_prompt(base_prompt, anchors)

    settings = {
        "endpoint": "https://api.openai.com/v1/responses",
        "model": args.model,
        "revision": args.revision,
        "reasoning_effort": args.effort,
        "judge_mode": "pure_llm",
        "prompt_sha256": text_hash(prompt),
    }

    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    ok_cases = [c for c in pack["cases"] if c["status"] == "ok"]
    lock = threading.Lock()
    done = {"n": 0, "ok": 0, "err": 0, "hit": 0}

    def _judge_one(case: dict[str, Any]) -> dict[str, Any]:
        payload = {"allowed_errors": policy["errors"], **case["task"]}
        cache_key = digest([settings, prompt, payload])
        cfile = cache_dir / f"{cache_key}.json"
        row: dict[str, Any] = {
            "question_id": case["question_id"],
            "request_id": case["request_id"],
        }
        if cfile.is_file():
            decision = json.loads(cfile.read_text(encoding="utf-8"))
            grade_pure_llm(case, decision)
            row["result"] = decision
            with lock:
                done["n"] += 1
                done["ok"] += 1
                done["hit"] += 1
            return row

        last_err: str | None = None
        for attempt in range(3):
            try:
                req: dict[str, Any] = {
                    "model": args.model,
                    "instructions": prompt,
                    "input": "아래 채점 대상을 평가해 단일 JSON 객체로 반환하세요.\n"
                    + json.dumps(payload, ensure_ascii=False),
                    "text": {"format": {"type": "json_object"}},
                    "max_output_tokens": 1600,
                    "store": False,
                }
                if args.effort != "none":
                    req["reasoning"] = {"effort": args.effort}
                resp = client.responses.create(**req)
                raw_txt = (resp.output_text or "").strip()
                decision = json.loads(raw_txt)
                grade_pure_llm(case, decision)
                # 원자 캐시 기록
                tmp = cfile.with_suffix(".tmp")
                tmp.write_text(json.dumps(decision, ensure_ascii=False), encoding="utf-8")
                tmp.replace(cfile)
                row["result"] = decision
                last_err = None
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))

        if last_err is not None:
            row["error"] = last_err
        with lock:
            done["n"] += 1
            if "result" in row:
                done["ok"] += 1
            else:
                done["err"] += 1
            if done["n"] % 20 == 0 or done["n"] == len(ok_cases):
                print(
                    f"[judge-luna] {done['n']}/{len(ok_cases)} "
                    f"(ok={done['ok']}, err={done['err']}, cache={done['hit']})",
                    flush=True,
                )
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_judge_one, ok_cases))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {"protocol": pack["protocol"], "judge": settings, "rows": rows}
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    write_run_metadata(
        out_path.parent,
        run_id=out_path.parent.name,
        ids=[int(c["question_id"]) for c in ok_cases],
        config={"judge_model": args.model, "revision": args.revision, "effort": args.effort},
        extra={
            "script": "run_sft_endpoint_eval.py",
            "command": "judge-luna",
            "output_file": out_path.name,
        },
    )
    print(
        f"채점 완료: {out_path} (ok={done['ok']}/{len(ok_cases)}, err={done['err']})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="4종 비교 입력 내보내기 및 배포 SFT 추론 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser(
        "export-suite", help="H0/H3/H5_Balanced/H5_UltraTight 4종 고정 비교 입력 JSONL 생성"
    )
    p_exp.add_argument(
        "--config",
        default="experimentals/u_10o0o/rag/adaptive_crag/configs/experiments.json",
    )
    p_exp.add_argument("--env-file", default="")
    p_exp.add_argument("--split", default="dev", choices=["dev", "calibration", "test"])
    p_exp.add_argument("--ids", default="")
    p_exp.add_argument("--h5-effort", default="low", choices=["none", "low", "tiered"])
    p_exp.add_argument("--workers", type=int, default=12)
    p_exp.add_argument(
        "--out-dir",
        default="data/experiments/u_10o0o/rag_adaptive_crag/sft_compare_inputs",
    )

    p_inf = sub.add_parser("infer", help="배포된 SFT HTTP 엔드포인트 추론 실행")
    p_inf.add_argument("--endpoint", required=True, help="OpenAI 호환 /v1/chat/completions URL")
    p_inf.add_argument("--model", required=True, help="배포 모델 이름")
    p_inf.add_argument("--inputs", required=True, help="export-suite로 생성한 입력 JSONL")
    p_inf.add_argument("--out", required=True, help="저장할 predictions.jsonl 경로")
    p_inf.add_argument("--run-name", default="")
    p_inf.add_argument("--env-file", default=".env", help="HF_CALL_TOKEN 등이 담긴 .env 경로")
    p_inf.add_argument(
        "--base-model", default="qwen3-14b-base", help="2-Stage Post-Think Stage-1 Base 모델명"
    )
    p_inf.add_argument("--think-budget", type=int, default=512)
    p_inf.add_argument("--answer-budget", type=int, default=768)
    p_inf.add_argument(
        "--stage1-guide",
        default="none",
        choices=["none", "checklist"],
        help="2-Stage Stage-1 Base <think> 전용 검증 체크리스트 주입 여부(Stage-2 LoRA는 원문 P0 유지)",
    )
    p_inf.add_argument(
        "--thinking-mode",
        default="p0lock",
        choices=[
            "endpoint_default",
            "p0lock",
            "b512g",
            "adaptive",
            "postthink_b512g",
            "adaptive_postthink",
        ],
    )
    p_inf.add_argument("--max-tokens", type=int, default=1024)
    p_inf.add_argument("--temperature", type=float, default=0.0)
    p_inf.add_argument("--workers", type=int, default=4)
    p_inf.add_argument("--timeout", type=float, default=180.0)
    p_inf.add_argument("--api-token", default="")
    p_inf.add_argument("--limit", type=int, default=0)
    p_inf.add_argument("--resume", action="store_true")

    p_jdg = sub.add_parser(
        "judge-luna", help="공식 pure_llm 계약 기반 gpt-6-luna 병렬 블라인드 채점"
    )
    p_jdg.add_argument(
        "--packet", required=True, help="scripts/evaluate.py prepare로 생성한 패킷 JSON"
    )
    p_jdg.add_argument("--out", required=True, help="저장할 공식 reviews JSON 경로")
    p_jdg.add_argument("--cache", required=True, help="내용 주소 기반 캐시 디렉터리")
    p_jdg.add_argument("--env-file", default="", help="OPENAI_API_KEY가 담긴 .env 경로")
    p_jdg.add_argument("--model", default="gpt-6-luna")
    p_jdg.add_argument("--revision", default="gpt-6-luna-responses-v1")
    p_jdg.add_argument("--effort", default="low", choices=["none", "low", "medium"])
    p_jdg.add_argument("--workers", type=int, default=12)

    args = parser.parse_args()
    if args.cmd == "export-suite":
        export_comparison_suite(args)
    elif args.cmd == "infer":
        run_endpoint_inference(args)
    elif args.cmd == "judge-luna":
        run_luna_pure_judge(args)


if __name__ == "__main__":
    main()
