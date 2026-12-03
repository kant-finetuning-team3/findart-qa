"""Standalone FinDart FW + P0 + greedy inference script compatible with PR #6 (`scripts/evaluate.py`).

Implements kokoball-eval's proposed SFT baseline pipeline:
- Search (`F`): BM25Okapi(k1=1.2, b=0.9) with Korean particle stripping + char bigram (`strip_bi`),
  `company doc_type` header line, and exact single-company filter when detected in the question.
- Context (`FW`): top-1 passage; when exceeding 1,792 input tokens, selects the contiguous line window
  with the most query tokens while keeping nearest section heading and Markdown table headers.
- Generation (`P0`): system prompt from student-fastapi/app.py, greedy (temperature=0), max_tokens=256,
  `enable_thinking=False`.

Output JSONL follows `src/evaluation.py` (`contexts`, `context_sha256`, `retrieved_document_ids`,
`finish_reason`, `generated_tokens`, `max_new_tokens`). Does not read `reference_answers`.

Example:
  python3 experimentals/kokoball-eval/run_fw_eval.py --split dev --ids dev_ids.json --dry-run
  python3 experimentals/kokoball-eval/run_fw_eval.py --split test --env .env \\
      --out data/evaluation/kokoball-fw/predictions.jsonl
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

try:
    import numpy as np
    from rank_bm25 import BM25Okapi
    from tokenizers import Tokenizer
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"필수 패키지가 없습니다({exc.name}). "
        "먼저 설치하세요: pip install -r experimentals/kokoball-eval/requirements.txt"
    ) from exc

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPARED = ROOT / "data" / "prepared"
LIMIT = 1792
MARGIN = 8
K1 = 1.2
B = 0.9
SYSTEM = (
    "주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, "
    "본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요."
)
GEN = {
    "max_tokens": 256,
    "temperature": 0,
    "top_p": 1,
    "top_k": -1,
    "repetition_penalty": 1,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "seed": 42,
}
PARTICLES = (
    "에서는", "에서", "으로", "에게", "까지", "부터",
    "의", "은", "는", "이", "가", "을", "를", "에", "와", "과", "로", "도",
)
SEP = re.compile(r"^\|[\s\-:|]+\|?\s*$")
HEADING = re.compile(r"^#|^\(\d+\)|^[가-하]\.\s")


def text_hash(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 text."""
    return sha256(text.encode("utf-8")).hexdigest()


def bigram(text: str) -> list[str]:
    """Split whitespace tokens into overlapping 2-character n-grams."""
    out: list[str] = []
    for tok in text.split():
        out.extend([tok] if len(tok) < 2 else [tok[i:i + 2] for i in range(len(tok) - 1)])
    return out


def strip_particle(tok: str) -> str:
    """Strip one trailing Korean particle when at least 2 stem chars remain."""
    for p in PARTICLES:
        if len(tok) > len(p) + 1 and tok.endswith(p):
            return tok[: -len(p)]
    return tok


def strip_bi(text: str) -> list[str]:
    """Tokenize text with particle stripping followed by 2-character bigrams."""
    return bigram(" ".join(strip_particle(t) for t in text.split()))


def is_heading(line: str) -> bool:
    """Return True if a line looks like a section heading."""
    return bool(HEADING.match(line)) or (line.startswith("**") and line.rstrip().endswith("**"))


def line_context(lines: list[str]) -> list[tuple[int | None, list[int]]]:
    """Track nearest section heading and Markdown table header rows for every line."""
    out: list[tuple[int | None, list[int]]] = []
    heading: int | None = None
    header: list[int] = []
    prev_table = False
    for i, line in enumerate(lines):
        is_table = line.startswith("|")
        if is_table and not prev_table:
            header = [i]
        elif is_table and len(header) == 1 and SEP.match(line):
            header.append(i)
        elif not is_table:
            header = []
        out.append((heading, list(header) if is_table else []))
        if is_heading(line):
            heading = i
        prev_table = is_table
    return out


def detect_company(question: str, companies: list[str]) -> str | None:
    """Return exact company name if unambiguously mentioned in question."""
    hits = [c for c in companies if c in question]
    if not hits:
        return None
    longest = max(hits, key=len)
    others = [c for c in hits if c not in longest]
    return None if others else longest


class Window:
    """Select the contiguous passage line window with the most query tokens."""

    def __init__(self, text: str, ntok):
        self.lines = text.split("\n")
        self.tok = [ntok(l) + 1 for l in self.lines]
        self.sets = [set(strip_bi(l)) for l in self.lines]
        self.ctx = line_context(self.lines)

    def prefix(self, start: int) -> list[int]:
        heading, header = self.ctx[start]
        return ([heading] if heading is not None else []) + [h for h in header if h < start]

    def best(self, qset: set[str], budget: int) -> str | None:
        score = [len(qset & st) for st in self.sets]
        n = len(self.lines)
        best = (-1, 0, 0)
        e = tot = sc = 0
        for s in range(n):
            if e < s:
                e, tot, sc = s, 0, 0
            pre_tok = sum(self.tok[p] for p in self.prefix(s))
            while e < n and pre_tok + tot + self.tok[e] <= budget:
                tot += self.tok[e]
                sc += score[e]
                e += 1
            if e > s and sc > best[0]:
                best = (sc, s, e)
            if e > s:
                tot -= self.tok[s]
                sc -= score[s]
        sc, s, e = best
        if sc < 0:
            return None
        pre = self.prefix(s)
        pre_text = "\n".join(self.lines[i] for i in pre) + ("\n" if pre else "")
        return pre_text + "\n".join(self.lines[s:e])


def chat(user: str) -> str:
    """Format Qwen3 chat template (enable_thinking=False) for exact token counting."""
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def user_msg(blocks: list[str], question: str) -> str:
    """Build user message from formatted passage blocks and question."""
    return "검색 문서:\n" + "\n\n".join(blocks) + f"\n\n질문: {question}"


def fit(tk: Tokenizer, blocks: list[str], question: str) -> tuple[str, int]:
    """Trim trailing lines/tokens on the last block until input fits within LIMIT."""
    user = user_msg(blocks, question)
    n = len(tk.encode(chat(user)).ids)
    while n > LIMIT:
        lines = blocks[-1].split("\n")
        if len(lines) <= 2:
            ids = tk.encode(blocks[-1], add_special_tokens=False).ids
            blocks[-1] = tk.decode(ids[: -(n - LIMIT) - 2])
        else:
            blocks[-1] = "\n".join(lines[:-1])
        user = user_msg(blocks, question)
        n = len(tk.encode(chat(user)).ids)
    return user, n


def assemble_front(tk: Tokenizer, head: str, text: str, question: str) -> tuple[str, str, int]:
    """Truncate a single passage from the front to fit within LIMIT."""
    bh = f"[문서 1] {head}\n"
    fixed = len(tk.encode(chat(user_msg([bh], question))).ids)
    budget = LIMIT - fixed
    if budget <= 0:
        raise ValueError("질문과 프롬프트 틀만으로 입력 토큰 한도를 초과했습니다.")
    ids = tk.encode(text, add_special_tokens=False).ids
    blocks = [bh + tk.decode(ids[:budget])]
    user, n = fit(tk, blocks, question)
    body = blocks[0][len(bh):] if blocks[0].startswith(bh) else blocks[0]
    return user, body, n


def build_fw_input(
    tk: Tokenizer,
    ntok,
    doc: dict,
    question: str,
    windows_cache: dict[str, Window],
) -> tuple[str, str, int, bool]:
    """Build FW prompt and return (user_message, actual_context_body, input_tokens, window_used)."""
    did = doc["document_id"]
    head = f"{doc['source_references'][0]['company']} {doc['source_references'][0]['doc_type']}"
    bh = f"[문서 1] {head}\n"
    budget = LIMIT - len(tk.encode(chat(user_msg([bh], question))).ids) - MARGIN
    if budget <= 0:
        raise ValueError("질문과 프롬프트 틀만으로 입력 토큰 한도를 초과했습니다.")
    if ntok(doc["text"]) <= budget:
        user, body, n = assemble_front(tk, head, doc["text"], question)
        return user, body, n, False
    if did not in windows_cache:
        windows_cache[did] = Window(doc["text"], ntok)
    body = windows_cache[did].best(set(strip_bi(question)), budget)
    if body is None:
        user, body, n = assemble_front(tk, head, doc["text"], question)
        return user, body, n, False
    blocks = [bh + body]
    user, n = fit(tk, blocks, question)
    actual_body = blocks[0][len(bh):] if blocks[0].startswith(bh) else blocks[0]
    if not actual_body.strip():
        user, actual_body, n = assemble_front(tk, head, doc["text"], question)
        return user, actual_body, n, False
    assert actual_body in user, "실제 입력 본문 추출 불일치"
    return user, actual_body, n, True


def compute_margin_gap(scores: np.ndarray, candidate_indices: list[int] | None) -> float:
    """Compute relative score margin (s1 - s2) / s1 among searched candidates."""
    pool = scores if candidate_indices is None else scores[candidate_indices]
    if len(pool) <= 1:
        return 1.0 if len(pool) == 1 and float(pool[0]) > 0 else 0.0
    top2 = np.partition(pool, -2)[-2:]
    s2, s1 = float(min(top2[0], top2[1])), float(max(top2[0], top2[1]))
    if s1 <= 0:
        return 0.0
    return (s1 - s2) / s1


def load_env(path: Path | None) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a dotenv file without executing shell code."""
    if path is None:
        return {}
    env: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def load_ids(path: Path) -> list[int]:
    """Load question IDs from a JSON array `[1, 2]` or `{"question_ids": [...]}`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = data["question_ids"] if isinstance(data, dict) else data
    if not isinstance(ids, list) or not ids or not all(type(x) is int for x in ids):
        raise ValueError(f"유효한 정수 ID 목록이 아닙니다: {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"중복된 문항 ID가 있습니다: {path}")
    return ids


def load_tokenizer(spec: str) -> Tokenizer:
    """Load tokenizers.Tokenizer from a local file path or Hugging Face repo id."""
    p = Path(spec)
    return Tokenizer.from_file(str(p)) if p.is_file() else Tokenizer.from_pretrained(spec)


def chat_completions_url(endpoint: str) -> str:
    """Normalize base endpoint URL to `/v1/chat/completions`."""
    clean = endpoint.rstrip("/")
    return clean if clean.endswith("/v1/chat/completions") else clean + "/v1/chat/completions"


def call_endpoint(
    url: str,
    token: str,
    model: str,
    user: str,
    timeout: int,
) -> tuple[int | None, str | None, str | None, dict | None, str | None]:
    """Send one OpenAI-compatible chat completion request and parse answer + usage."""
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "chat_template_kwargs": {"enable_thinking": False},
        **GEN,
    }
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]
        return (
            200,
            choice["message"]["content"],
            choice.get("finish_reason"),
            body.get("usage"),
            None,
        )
    except urllib.error.HTTPError as e:
        return e.code, None, None, None, f"HTTP {e.code}"
    except Exception as e:
        return None, None, None, None, type(e).__name__


def make_prediction_record(
    qid: int,
    run_name: str,
    top_id: str,
    actual_body: str,
    input_tokens: int,
    company_detected: str | None,
    window_used: bool,
    margin_gap: float,
    model: str,
    answer: str | None,
    finish_reason: str | None,
    usage: dict | None,
    error: str | None,
    latency_s: float,
) -> dict:
    """Build one PR #6 (`src/evaluation.py`) compatible JSONL prediction row."""
    ok = error is None and isinstance(answer, str) and bool(answer.strip())
    ans_text = answer if ok else ""
    status = "ok" if ok else "error"
    comp_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    rec: dict = {
        "question_id": qid,
        "run": run_name,
        "status": status,
        "answer": ans_text,
        "contexts": [{"document_id": top_id, "text": actual_body}],
        "context_sha256": text_hash(actual_body),
        "retrieved_document_ids": [top_id],
        "finish_reason": finish_reason,
        "generated_tokens": comp_tokens,
        "max_new_tokens": GEN["max_tokens"],
        "generation": GEN,
        "input_tokens": input_tokens,
        "company_detected": company_detected,
        "window_used": window_used,
        "margin_gap": round(margin_gap, 4),
        "model": model,
        "latency_s": round(latency_s, 2),
    }
    if ok:
        rec["answer_sha256"] = text_hash(ans_text)
    else:
        rec["error"] = error or "EmptyResponse"
    return rec


def load_questions(prepared: Path, split: str, ids_path: Path | None) -> list[dict]:
    """Load candidate questions for the requested split and optional ID filter."""
    filename = "qa_test_candidates.jsonl" if split == "test" else "qa_train_dev_candidates.jsonl"
    pool = {
        r["question_id"]: r
        for r in (json.loads(l) for l in (prepared / filename).read_text(encoding="utf-8").splitlines() if l.strip())
    }
    if ids_path is not None:
        wanted = load_ids(ids_path)
    elif split == "calibration":
        cal_path = ROOT / "configs" / "evaluation" / "v1" / "sets" / "calibration.json"
        if not cal_path.exists():
            raise FileNotFoundError("calibration.json이 없어 --ids 경로를 지정해야 합니다.")
        wanted = load_ids(cal_path)
    else:
        wanted = sorted(pool)
    missing = [qid for qid in wanted if qid not in pool]
    if missing:
        raise ValueError(f"{split} 풀에 없는 문항 ID가 있습니다: {missing[:5]}")
    return [pool[qid] for qid in wanted]


def main() -> None:
    ap = argparse.ArgumentParser(description="kokoball-eval FW+P0+greedy inference (PR #6 schema)")
    ap.add_argument("--split", choices=["dev", "test", "calibration"], default="test")
    ap.add_argument("--ids", type=Path, help="평가할 문항 정수 ID JSON 배열 경로(생략 시 split 전체)")
    ap.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-14B", help="로컬 tokenizer.json 경로 또는 HF 모델명")
    ap.add_argument("--run", default="kokoball-fw", help="predictions.jsonl 각 행의 run 이름")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "evaluation" / "kokoball-fw" / "predictions.jsonl")
    ap.add_argument("--endpoint", help="OpenAI 호환 서버 URL (없으면 --env 또는 HF_ENDPOINT_URL)")
    ap.add_argument("--model", help="모델 식별자 (없으면 --env SERVICE_MODEL 또는 qwen3-14b-base)")
    ap.add_argument("--env", type=Path, help="HF_ENDPOINT_URL, HF_TOKEN, SERVICE_MODEL이 담긴 .env 경로")
    ap.add_argument("--limit", type=int, help="앞에서 N문항만 실행")
    ap.add_argument("--dry-run", action="store_true", help="API 호출·파일 저장 없이 검색·조립·토큰 한도만 점검")
    ap.add_argument("--resume", action="store_true", help="기존 출력에서 status=ok 행은 재사용하고 미완료만 실행")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--retry-wait", type=int, default=180)
    ap.add_argument("--max-attempts", type=int, default=3)
    args = ap.parse_args()

    tk = load_tokenizer(args.tokenizer)
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids)

    docs = {
        d["document_id"]: d
        for d in (json.loads(l) for l in (args.prepared / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    doc_ids = list(docs)
    head = lambda d: f"{d['source_references'][0]['company']} {d['source_references'][0]['doc_type']}"
    comp_of = [{r["company"] for r in docs[did]["source_references"]} for did in doc_ids]
    companies = sorted(set().union(*comp_of))
    bm25 = BM25Okapi([strip_bi(f"{head(docs[did])}\n{docs[did]['text']}") for did in doc_ids], k1=K1, b=B)

    rows = load_questions(args.prepared, args.split, args.ids)
    if args.limit is not None:
        rows = rows[: args.limit]

    windows_cache: dict[str, Window] = {}
    prepared_items = []
    for r in rows:
        q = r["question"]
        scores = bm25.get_scores(strip_bi(q))
        comp = detect_company(q, companies)
        allowed = [j for j, cs in enumerate(comp_of) if comp in cs] if comp else None
        if allowed:
            top_idx = max(allowed, key=lambda j: scores[j])
        else:
            allowed = None
            top_idx = int(np.argmax(scores))
        top_id = doc_ids[top_idx]
        gap = compute_margin_gap(scores, allowed)
        user, actual_body, n_tok, window_used = build_fw_input(tk, ntok, docs[top_id], q, windows_cache)
        assert n_tok <= LIMIT, (r["question_id"], n_tok)
        prepared_items.append(
            {
                "question_id": r["question_id"],
                "top_id": top_id,
                "user": user,
                "actual_body": actual_body,
                "input_tokens": n_tok,
                "company_detected": comp,
                "window_used": window_used,
                "margin_gap": gap,
            }
        )

    if args.dry_run:
        n_win = sum(it["window_used"] for it in prepared_items)
        n_comp = sum(it["company_detected"] is not None for it in prepared_items)
        max_tok = max((it["input_tokens"] for it in prepared_items), default=0)
        low_gap = sum(it["margin_gap"] < 0.05 for it in prepared_items)
        print(
            json.dumps(
                {
                    "split": args.split,
                    "questions": len(prepared_items),
                    "company_detected": n_comp,
                    "window_used": n_win,
                    "margin_gap_lt_0_05": low_gap,
                    "max_input_tokens": max_tok,
                    "limit": LIMIT,
                },
                ensure_ascii=False,
            )
        )
        return

    if args.out.exists() and not args.resume:
        raise FileExistsError(f"출력 파일이 이미 있습니다(--resume 또는 새 경로 지정): {args.out}")

    env_file = load_env(args.env)
    endpoint = args.endpoint or env_file.get("HF_ENDPOINT_URL") or os.environ.get("HF_ENDPOINT_URL", "")
    token = env_file.get("HF_TOKEN") or os.environ.get("HF_TOKEN", "")
    model = args.model or env_file.get("SERVICE_MODEL") or os.environ.get("SERVICE_MODEL", "qwen3-14b-base")
    if not endpoint:
        raise ValueError("--endpoint 또는 --env / HF_ENDPOINT_URL 환경변수가 필요합니다.")
    url = chat_completions_url(endpoint)

    ok_rows: dict[int, dict] = {}
    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok" and (row.get("run") in (None, args.run)):
                ok_rows[row["question_id"]] = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for it in prepared_items:
            qid = it["question_id"]
            if qid in ok_rows:
                rec = ok_rows[qid]
            else:
                attempts = 0
                t0 = time.time()
                code = text = finish_reason = usage = err = None
                while True:
                    attempts += 1
                    code, text, finish_reason, usage, err = call_endpoint(url, token, model, it["user"], args.timeout)
                    if code in (429, 503) and attempts < args.max_attempts:
                        time.sleep(args.retry_wait)
                        continue
                    break
                rec = make_prediction_record(
                    qid=qid,
                    run_name=args.run,
                    top_id=it["top_id"],
                    actual_body=it["actual_body"],
                    input_tokens=it["input_tokens"],
                    company_detected=it["company_detected"],
                    window_used=it["window_used"],
                    margin_gap=it["margin_gap"],
                    model=model,
                    answer=text,
                    finish_reason=finish_reason,
                    usage=usage,
                    error=err,
                    latency_s=time.time() - t0,
                )
                print(qid, rec["status"], code, f"{rec['latency_s']}s", f"attempts={attempts}", flush=True)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    tmp_out.replace(args.out)


if __name__ == "__main__":
    main()
