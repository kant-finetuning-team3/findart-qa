"""v14 다중 후보 기업 판별 RAG-SFT + Post-Think 무압축 정제 데이터셋 및 RunPod 번들 빌더."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any
import zipfile

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v13_final import (  # noqa: E402
    _file_sha256,
    clean_teacher_answer,
    has_ungrounded_company_prefix,
)
from src.baseline import build_oracle_messages, load_baseline  # noqa: E402
from src.corpus import load_train_dev_corpus  # noqa: E402
from src.evaluation import load, require, rows, text_hash  # noqa: E402
from src.evaluation.catalog import default_ids  # noqa: E402

V14_DEFAULT_SUITE = PIPELINE_DIR / "configs/v14_rag_postthink_suite.json"
V14_DEFAULT_OUT_DIR = ROOT / "data/experiments/u_10o0o/u_10o0o_sft_v14_rag_postthink"
V12_WIDE420_PATH = (
    ROOT
    / "data/experiments/u_10o0o/u_10o0o_sft_v12_p0_final/datasets/wide420/train.jsonl"
)
V8_SURGICAL_PATH = (
    ROOT
    / "data/experiments/u_10o0o/u_10o0o_sft_v8_rs/datasets/v8_sft_b2_rs_tok_b014_lr3e5/train.jsonl"
)
DEV1_IDS_PATH = PIPELINE_DIR / "configs/dev_ids.json"
DEV2_IDS_PATH = PIPELINE_DIR / "configs/dev2_holdout60_ids.json"
RAG_DOCS_PATH = ROOT / "data/prepared/rag_documents.jsonl"
QA_TEST_CAND_PATH = ROOT / "data/prepared/qa_test_candidates.jsonl"
RAG_TEST200_IDS_PATH = ROOT / "configs/evaluation/v1/sets/test-200.json"
SFT_TEST200_IDS_PATH = ROOT / "configs/evaluation/v1/sets/sft-test-200.json"
ANSWER_KEY_PATH = ROOT / "configs/evaluation/v1/answer-key.json"

_WORDS_RE = re.compile(r"[a-z0-9]+|[가-힣]+", re.IGNORECASE)
_PARTICLE_RE = re.compile(
    r"(?:에서의|에서는|에서|으로|으로는|에는|은|는|이|가|을|를|와|과|의|도|만)$"
)
_STRIPPED_HEADER_Q_RE = re.compile(
    r"(?:H2\s*제목|대제목\s*\(?\s*H2|몇\s*번째\s*청크|전체\s*청크|청크\s*순번|청크가\s*포함된\s*대제목)",
    re.IGNORECASE,
)
_ISSUER_META_Q_RE = re.compile(
    r"(?:제출한\s*회사|발표한\s*회사|공시한\s*회사|어느\s*회사(?:의|가)?\s*(?:보고서|공시)|문서\s*유형은\s*무엇)"
)
_RAG_USER_HEADER = (
    "검색 후보 공시 목록 (질문의 조건·기간·계정과 일치하는 공시만 근거로 답하고, "
    "다른 회사의 수치를 혼합하지 마세요)"
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """UTF-8 JSONL 파일을 임시 파일 교체 방식으로 원자적으로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def tokenize_korean_bm25(text: str) -> list[str]:
    """한국어 조사 제거 어간과 2글자 바이그램을 결합한 결정론적 검색 토큰 목록을 생성한다."""
    tokens: list[str] = []
    for word in _WORDS_RE.findall(str(text or "").lower()):
        if "\uac00" <= word[0] <= "\ud7a3":
            stem = _PARTICLE_RE.sub("", word) if len(word) > 2 else word
            stem = stem or word
            tokens.append(stem)
            if len(stem) >= 2:
                tokens.extend(stem[i : i + 2] for i in range(len(stem) - 1))
        else:
            tokens.append(word)
    return tokens


def is_stripped_header_artifact(question: str, context: str) -> bool:
    """HF 원본 헤더 절단으로 인해 본문만으로 해결 불가능한 H2·청크·초단문 표제 문항인지 판별한다."""
    q = str(question or "").strip()
    ctx = str(context or "").strip()
    if _STRIPPED_HEADER_Q_RE.search(q):
        return True
    if len(ctx) < 85 and _ISSUER_META_Q_RE.search(q):
        return True
    if len(ctx) < 45 and ("대제목" in q or "상위 제목" in q):
        return True
    return False


def clean_uncompressed_target(
    answer: str, *, company: str, context: str, question: str = ""
) -> str:
    """답변 본문의 세부 불릿·수치·단위는 압축하지 않고 질문·본문에 모두 없는 비근거 회사명·공시명 서두와 각주만 제거한다."""
    cleaned = clean_teacher_answer(answer, company=company, context=context)
    cleaned = re.sub(
        r"^(?:제시된|제공된|주어진)\s*(?:공시|문서|보고서)(?:\([^)\n]{2,60}\))?(?:에\s*따르면|를\s*보면)\s*,?\s*",
        "",
        cleaned,
    ).strip()
    comp_in_q_or_ctx = any(
        tok and (tok in context or tok in question)
        for tok in {company, re.sub(r"(?:주식회사|\(주\)|㈜|\s+)", "", company)}
    )
    if not comp_in_q_or_ctx and company:
        for token in sorted(
            {company, re.sub(r"(?:주식회사|\(주\)|㈜|\s+)", "", company)},
            key=len,
            reverse=True,
        ):
            if not token:
                continue
            cleaned = re.sub(
                rf"^(?:\*\*)?{re.escape(token)}(?:\*\*)?[^\n,.:]{0,25}(?:에\s*따르면|기준으로|에서는|의)\s*,?\s*",
                "",
                cleaned,
                count=1,
            ).strip()
            # 첫 문단 내 질문·본문 미등장 고유 회사명을 '당사'로 치환해 헤더 미인식 Judge 감점을 차단한다.
            first_nl = cleaned.find("\n")
            head = cleaned if first_nl == -1 else cleaned[:first_nl]
            tail = "" if first_nl == -1 else cleaned[first_nl:]
            if token in head:
                head = re.sub(
                    rf"{re.escape(token)}(?=(?:의|은|는|이|가|에서)\b|\s|\()",
                    "당사",
                    head,
                )
                cleaned = (head + tail).strip()
    return cleaned if cleaned else str(answer or "").strip()


def focus_table_preserving_excerpt(
    text: str,
    query: str,
    max_chars: int,
    idf_map: dict[str, float] | None = None,
) -> str:
    """예산 초과 장문 지문에서 질의 밀집 연속 구간과 상위 섹션 제목·단위·마크다운 표 머리글을 함께 보존한다."""
    raw = str(text or "")
    if len(raw) <= max_chars:
        return raw

    lines = raw.splitlines()
    q_tokens = set(tokenize_korean_bm25(query))
    weights = idf_map or {}
    line_scores = [
        sum(weights.get(t, 1.0) for t in set(tokenize_korean_bm25(ln)) if t in q_tokens)
        for ln in lines
    ]

    win_budget = max(120, int(max_chars * 0.78))
    best_score = -1.0
    best_span = (0, len(lines))
    for start in range(len(lines)):
        used = 0
        acc = 0.0
        end = start
        while end < len(lines) and used + len(lines[end]) + 1 <= win_budget:
            used += len(lines[end]) + 1
            acc += line_scores[end]
            end += 1
        if acc > best_score:
            best_score = acc
            best_span = (start, end)

    s_idx, e_idx = best_span
    prefix_idxs: list[int] = []

    # 1) 직전 상위 섹션 제목(### 또는 **...**) 1줄 보존
    for idx in range(s_idx - 1, -1, -1):
        st = lines[idx].strip()
        if st.startswith("#") or (st.startswith("**") and st.endswith("**")):
            prefix_idxs.append(idx)
            break

    # 2) 직전 단위 표기 줄('(단위 : 백만원)' 등) 보존
    for idx in range(s_idx - 1, max(-1, s_idx - 60), -1):
        if "단위" in lines[idx]:
            prefix_idxs.append(idx)
            break

    # 3) 발췌 시작점이 마크다운 표 내부이면 해당 표의 최상단 머리글·구분선을 보존
    first_table_line = next(
        (
            idx
            for idx in range(s_idx, min(len(lines), s_idx + 4))
            if lines[idx].lstrip().startswith("|")
        ),
        None,
    )
    if first_table_line is not None:
        t_top = first_table_line
        while t_top > 0 and lines[t_top - 1].lstrip().startswith("|"):
            t_top -= 1
        if t_top > 0 and "단위" in lines[t_top - 1]:
            prefix_idxs.append(t_top - 1)
        for h_idx in range(t_top, min(s_idx, t_top + 3)):
            prefix_idxs.append(h_idx)

    unique_prefix = sorted(set(i for i in prefix_idxs if i < s_idx))
    prefix_text = "\n".join(lines[i] for i in unique_prefix)
    prefix_overhead = (len(prefix_text) + 1) if prefix_text else 0
    body_budget = max(80, max_chars - prefix_overhead)

    body_lines: list[str] = []
    used_body = 0
    for idx in range(s_idx, e_idx):
        ln = lines[idx]
        if used_body + len(ln) + (1 if body_lines else 0) > body_budget:
            break
        body_lines.append(ln)
        used_body += len(ln) + (1 if len(body_lines) > 1 else 0)

    assembled = (
        f"{prefix_text}\n" + "\n".join(body_lines)
        if prefix_text
        else "\n".join(body_lines)
    ).strip()
    return assembled[:max_chars] if len(assembled) > max_chars else assembled


class BM25MultiDocAssembler:
    """한국어 조사 제거 + 바이그램 + 발행사 필터 기반 Top-K 표 보존 문맥 조립기."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        *,
        top_k: int = 3,
        total_char_budget: int = 10800,
        shares: list[float] | None = None,
        k1: float = 1.2,
        b: float = 0.9,
    ) -> None:
        """문서 코퍼스로부터 인메모리 역색인과 발행사 메타데이터 사전을 구축한다."""
        self.docs = list(documents)
        self.top_k = int(top_k)
        self.total_char_budget = int(total_char_budget)
        default_shares = [0.48, 0.30, 0.22]
        if shares is not None:
            self.shares = list(shares)
        elif self.top_k <= len(default_shares):
            raw_s = default_shares[: self.top_k]
            s_tot = sum(raw_s)
            self.shares = [x / s_tot for x in raw_s]
        else:
            self.shares = [1.0 / self.top_k] * self.top_k
        self.k1 = float(k1)
        self.b = float(b)

        self.companies = sorted(
            {
                ref["company"]
                for doc in self.docs
                for ref in doc.get("source_references", [])
            }
        )
        self.doc_companies: list[set[str]] = []
        self.doc_headers: list[tuple[str, str]] = []
        self.doc_lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()

        for idx, doc in enumerate(self.docs):
            refs = doc.get("source_references") or []
            comps = sorted({r["company"] for r in refs}) or ["미상"]
            dtypes = sorted({r["doc_type"] for r in refs}) or ["공시"]
            self.doc_companies.append(set(comps))
            self.doc_headers.append((comps[0], dtypes[0]))
            header_prefix = f"{' '.join(comps)} {' '.join(dtypes)}\n"
            tf = Counter(tokenize_korean_bm25(header_prefix + doc["text"]))
            dl = sum(tf.values())
            self.doc_lengths.append(dl)
            for term, freq in tf.items():
                df[term] += 1
                self.postings[term].append((idx, freq))

        n_docs = max(len(self.docs), 1)
        self.avgdl = sum(self.doc_lengths) / n_docs
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def detect_filter_company(self, question: str) -> str | None:
        """질문에 단일 발행사가 명시된 경우(거래상대방·타법인 지분 문맥 제외) 하드 필터 기업명을 반환한다."""
        q = str(question or "")
        q_compact = re.sub(r"\s+", "", q)
        hits: list[str] = []
        for comp in self.companies:
            if comp.isascii():
                if re.search(
                    r"(?<![A-Za-z0-9])" + re.escape(comp) + r"(?![A-Za-z0-9])",
                    q,
                    re.IGNORECASE,
                ):
                    hits.append(comp)
            elif comp in q or comp in q_compact:
                hits.append(comp)
        if len(hits) != 1:
            return None
        comp = hits[0]
        esc = re.escape(comp)
        # 거래상대방·컨소시엄·지분 취득 대상 언급은 발행사 하드 필터에서 제외한다.
        if re.search(
            esc + r"\s*(?:그룹\s*컨소시엄|지분\s*(?:추가\s*)?(?:취득|매입|매각))", q
        ) or re.search(
            r"(?:최대주주인|거래상대방인|거래상대방은|투자대상인)\s*" + esc, q
        ):
            return None
        return comp

    def _allocate_char_budgets(self, raw_lengths: list[int]) -> list[int]:
        """짧은 후보 문서에서 남은 글자 예산을 긴 후보 문서로 이월해 배분한다."""
        if sum(raw_lengths) <= self.total_char_budget:
            return list(raw_lengths)
        k = len(raw_lengths)
        shares = self.shares[:k]
        caps = [int(self.total_char_budget * sh) for sh in shares]
        rem = self.total_char_budget
        final_caps = [0] * k
        unresolved = list(range(k))
        for pos in list(unresolved):
            if raw_lengths[pos] <= caps[pos]:
                final_caps[pos] = raw_lengths[pos]
                rem -= raw_lengths[pos]
                unresolved.remove(pos)
        if unresolved:
            w_sum = sum(shares[u] for u in unresolved) or 1.0
            for u in unresolved:
                final_caps[u] = int(rem * shares[u] / w_sum)
        return final_caps

    def assemble(self, question: str) -> dict[str, Any]:
        """질문에 대해 Top-K 후보 문서를 검색·발췌하고 공식 RAG 패킷 호환 문맥 묶음을 반환한다."""
        filter_comp = self.detect_filter_company(question)
        n_docs = len(self.docs)
        scores = [0.0] * n_docs

        for q_term in tokenize_korean_bm25(question):
            w = self.idf.get(q_term)
            if not w:
                continue
            for doc_idx, freq in self.postings[q_term]:
                if filter_comp and filter_comp not in self.doc_companies[doc_idx]:
                    continue
                dl = self.doc_lengths[doc_idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_idx] += w * (freq * (self.k1 + 1.0)) / denom

        candidates = [
            i
            for i in range(n_docs)
            if (not filter_comp or filter_comp in self.doc_companies[i])
        ]
        ranked = sorted(candidates, key=lambda i: (-scores[i], i))[: self.top_k]
        raw_lengths = [len(self.docs[i]["text"]) for i in ranked]
        caps = self._allocate_char_budgets(raw_lengths)

        s1 = scores[ranked[0]] if ranked else 0.0
        s2 = scores[ranked[1]] if len(ranked) > 1 else 0.0
        margin_gap = ((s1 - s2) / s1) if s1 > 0 else 0.0

        contexts: list[dict[str, Any]] = []
        for rank_no, (doc_idx, cap) in enumerate(zip(ranked, caps), start=1):
            doc = self.docs[doc_idx]
            comp, dtype = self.doc_headers[doc_idx]
            header_line = f"[후보 문서 {rank_no}] 문서 제목: {comp} {dtype}\n"
            body_cap = max(120, cap - len(header_line))
            excerpt = focus_table_preserving_excerpt(
                doc["text"], question, body_cap, idf_map=self.idf
            )
            rendered = header_line + excerpt
            contexts.append(
                {
                    "document_id": doc["document_id"],
                    "company": comp,
                    "doc_type": dtype,
                    "score": round(scores[doc_idx], 4),
                    "text": rendered,
                }
            )

        joined_context = "\n\n".join(c["text"] for c in contexts)
        return {
            "filter_company": filter_comp,
            "margin_gap": round(margin_gap, 4),
            "distinct_companies": sorted({c["company"] for c in contexts}),
            "contexts": contexts,
            "joined_context": joined_context,
            "context_sha256": text_hash(joined_context),
        }


def build_rag_messages(
    question: str,
    assembled: dict[str, Any],
    *,
    baseline: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """P0 시스템 프롬프트와 다중 후보 공시 블록을 결합해 RAG 채팅 메시지를 구성한다."""
    cfg = load_baseline() if baseline is None else baseline
    user_content = (
        f"문서 제목: {_RAG_USER_HEADER}\n\n"
        f"본문:\n{assembled['joined_context']}\n\n"
        f"질문: {question}"
    )
    return [
        {"role": "system", "content": cfg["prompt"]["system_prompt"]},
        {"role": "user", "content": user_content},
    ]


def _synthesize_clean_answer_from_key(item: dict[str, Any]) -> str:
    """공통 채점표의 필수 사실(facts)로부터 지문 근거에 충실한 간결 한국어 기준 답변을 구성한다."""
    facts = item.get("facts") or []
    lines = [str(f.get("expect") or "").strip() for f in facts if f.get("expect")]
    require(bool(lines), f"문항 {item.get('question_id')}의 facts가 비어 있습니다.")
    if len(lines) == 1:
        return lines[0]
    return "\n".join(f"- {ln}" for ln in lines)


def build_v14_datasets_and_eval_prompts(
    *,
    suite_path: Path = V14_DEFAULT_SUITE,
    out_dir: Path = V14_DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """무누수 무압축 Oracle 풀 + 다중 후보 기업 판별 RAG 풀 및 평가용 프롬프트 세트를 생성한다."""
    suite = load(suite_path)
    baseline = load_baseline()
    corpus = load_train_dev_corpus()
    answer_key = {
        int(it["question_id"]): it for it in load(ANSWER_KEY_PATH)["items"]
    }
    rag_docs = list(rows(RAG_DOCS_PATH))
    docs_by_id = {d["document_id"]: d for d in rag_docs}

    ret_cfg = suite["retrieval"]
    assembler = BM25MultiDocAssembler(
        rag_docs,
        top_k=int(ret_cfg["top_k"]),
        total_char_budget=int(ret_cfg["total_char_budget"]),
        shares=list(ret_cfg["shares"]),
        k1=float(ret_cfg["k1"]),
        b=float(ret_cfg["b"]),
    )

    dev1_ids = [int(x) for x in load(DEV1_IDS_PATH)]
    dev2_ids = [int(x) for x in load(DEV2_IDS_PATH)]
    cal_ids = {int(x) for x in default_ids("calibration")}
    blocked_ids = cal_ids | set(dev1_ids) | set(dev2_ids) | set(corpus.test_ids)
    blocked_groups = set(corpus.protected_groups) | {
        corpus.group(qid) for qid in (set(dev1_ids) | set(dev2_ids)) if qid in corpus.qa
    }

    # 1) v12_wide420 기반 무압축 Clean Oracle 풀 정제 (헤더 유실 아티팩트 격리 + 비근거 회사명 서두 0건)
    require(V12_WIDE420_PATH.is_file(), f"필수 원본 데이터셋 누락: {V12_WIDE420_PATH}")
    oracle_rows: list[dict[str, Any]] = []
    used_qids: set[int] = set()
    group_counts: Counter[Any] = Counter()
    quarantined_qids: list[int] = []
    prefix_cleaned_count = 0

    for rec in rows(V12_WIDE420_PATH):
        qid = int(rec["question_id"])
        require(
            qid in corpus.qa
            and qid not in blocked_ids
            and corpus.group(qid) not in blocked_groups,
            f"v12_wide420 격리 위반 감지: qid={qid}",
        )
        qa_row = corpus.qa[qid]
        doc_id = qa_row["expected_document_ids"][0]
        ctx_text = docs_by_id[doc_id]["text"]
        if is_stripped_header_artifact(qa_row["question"], ctx_text):
            quarantined_qids.append(qid)
            continue

        raw_teacher = str(rec["teacher_answer"])
        had_prefix = has_ungrounded_company_prefix(
            raw_teacher, company=qa_row["company"], context=ctx_text
        )
        cleaned_ans = clean_uncompressed_target(
            raw_teacher,
            company=qa_row["company"],
            context=ctx_text,
            question=qa_row["question"],
        )
        if had_prefix:
            prefix_cleaned_count += 1

        messages = build_oracle_messages(qa_row, docs_by_id, baseline=baseline)
        is_normal = rec.get("tier") == "normal_anchor"
        oracle_rows.append(
            {
                "question_id": qid,
                "mode": "oracle",
                "tier": str(rec.get("tier") or "error_refined"),
                "target_error": str(rec.get("target_error") or ""),
                "company": qa_row["company"],
                "doc_type": qa_row["doc_type"],
                "document_id": doc_id,
                "think_budget": int(
                    suite["stage1_think_rollout"][
                        "normal_think_budget" if is_normal else "error_think_budget"
                    ]
                ),
                "messages": messages,
                "teacher_answer": cleaned_ans,
            }
        )
        used_qids.add(qid)
        group_counts[corpus.group(qid)] += 1

    # 2) 다중 후보 기업 판별(Multi-Doc Disambiguation) RAG 학습 풀 마이닝
    v8_clean_answers: dict[int, str] = {}
    if V8_SURGICAL_PATH.is_file():
        for rec in rows(V8_SURGICAL_PATH):
            v8_qid = int(rec["question_id"])
            if rec.get("teacher_answer"):
                v8_clean_answers[v8_qid] = str(rec["teacher_answer"])

    dspec = suite["dataset_spec"]
    rng = random.Random(int(dspec["seed"]))
    max_per_group = int(dspec["max_per_filing_group"])

    candidate_qids = [
        qid
        for qid in sorted(corpus.qa)
        if qid not in used_qids
        and qid not in blocked_ids
        and corpus.group(qid) not in blocked_groups
        and qid in answer_key
    ]
    rng.shuffle(candidate_qids)

    cross_company_pool: list[dict[str, Any]] = []
    same_company_pool: list[dict[str, Any]] = []
    absent_limit_pool: list[dict[str, Any]] = []

    cross_q = int(dspec["rag_cross_company_quota"])
    same_q = int(dspec["rag_same_company_multi_doc_quota"])
    absent_q = int(dspec["rag_absent_limit_quota"])

    for qid in candidate_qids:
        if (
            len(cross_company_pool) >= cross_q * 2
            and len(same_company_pool) >= same_q * 2
            and len(absent_limit_pool) >= absent_q * 2
        ):
            break
        qa_row = corpus.qa[qid]
        gold_doc_id = qa_row["expected_document_ids"][0]
        gold_doc = docs_by_id[gold_doc_id]
        if is_stripped_header_artifact(qa_row["question"], gold_doc["text"]):
            continue

        assembled = assembler.assemble(qa_row["question"])
        ctxs = assembled["contexts"]
        hit_ranks = [
            idx
            for idx, c in enumerate(ctxs, start=1)
            if c["document_id"] == gold_doc_id
        ]
        ak_item = answer_key[qid]
        gold_lines = gold_doc["text"].splitlines()
        ev_lines = [
            gold_lines[ln - 1].strip()
            for ln in ak_item.get("evidence_lines", [])
            if 1 <= ln <= len(gold_lines) and gold_lines[ln - 1].strip()
        ]

        if hit_ranks:
            gold_ctx_text = ctxs[hit_ranks[0] - 1]["text"]
            if ev_lines and not all(ev in gold_ctx_text for ev in ev_lines):
                continue
            raw_ans = v8_clean_answers.get(qid) or _synthesize_clean_answer_from_key(
                ak_item
            )
            clean_ans = clean_uncompressed_target(
                raw_ans,
                company=qa_row["company"],
                context=gold_ctx_text,
                question=qa_row["question"],
            )
            entry = {
                "question_id": qid,
                "mode": "rag",
                "tier": (
                    "rag_cross_company_disambig"
                    if len(assembled["distinct_companies"]) >= 2
                    else "rag_same_company_disambig"
                ),
                "target_error": "대상·계정 혼동",
                "company": qa_row["company"],
                "doc_type": qa_row["doc_type"],
                "document_id": gold_doc_id,
                "gold_rank": hit_ranks[0],
                "distinct_companies": assembled["distinct_companies"],
                "think_budget": int(suite["stage1_think_rollout"]["error_think_budget"]),
                "messages": build_rag_messages(
                    qa_row["question"], assembled, baseline=baseline
                ),
                "teacher_answer": clean_ans,
            }
            if (
                assembled["filter_company"] is None
                and len(assembled["distinct_companies"]) >= 2
            ):
                # 2·3위에 정답 공시가 있는 어려운 기업 판별 사례를 우선 배치한다.
                cross_company_pool.append(entry)
            else:
                same_company_pool.append(entry)
        else:
            # 검색 후보 3개 모두에 해당 기업의 정답 공시가 전혀 없는 경우 근거 부재 고지를 학습한다.
            if assembled["filter_company"] is None and len(absent_limit_pool) < absent_q * 2:
                cand_Summary = ", ".join(
                    f"{c['company']} {c['doc_type']}" for c in ctxs
                )
                abstain_ans = (
                    f"제공된 검색 후보 공시({cand_Summary})에는 질문에서 요구한 조건·지표를 "
                    "직접 확인할 수 있는 해당 공시 근거가 포함되어 있지 않아 수치를 단정할 수 없습니다."
                )
                absent_limit_pool.append(
                    {
                        "question_id": qid,
                        "mode": "rag",
                        "tier": "rag_absent_abstain",
                        "target_error": "근거 한계 처리 오류",
                        "company": qa_row["company"],
                        "doc_type": qa_row["doc_type"],
                        "document_id": gold_doc_id,
                        "gold_rank": 0,
                        "distinct_companies": assembled["distinct_companies"],
                        "think_budget": int(
                            suite["stage1_think_rollout"]["normal_think_budget"]
                        ),
                        "messages": build_rag_messages(
                            qa_row["question"], assembled, baseline=baseline
                        ),
                        "teacher_answer": abstain_ans,
                    }
                )

    # Top-2/3 역전 구제 사례(gold_rank >= 2)를 앞쪽에 우선 정렬해 선별한다.
    cross_company_pool.sort(key=lambda r: (0 if r["gold_rank"] >= 2 else 1))

    rag_rows: list[dict[str, Any]] = []
    for pool, quota in (
        (cross_company_pool, cross_q),
        (same_company_pool, same_q),
        (absent_limit_pool, absent_q),
    ):
        picked = 0
        for item in pool:
            if picked >= quota:
                break
            qid = int(item["question_id"])
            grp = corpus.group(qid)
            if qid in used_qids or group_counts[grp] >= max_per_group:
                continue
            rag_rows.append(item)
            used_qids.add(qid)
            group_counts[grp] += 1
            picked += 1

    train_pool = oracle_rows + rag_rows
    rng.shuffle(train_pool)

    # 최종 무누수 하드 검증 (공용 IsolatedCorpus.assert_no_leakage 직접 호출)
    train_qids = {int(r["question_id"]) for r in train_pool}
    corpus.assert_no_leakage(train_qids, dev1_ids + dev2_ids)

    datasets_dir = out_dir / "datasets"
    _write_jsonl(datasets_dir / "train_pool_dual.jsonl", train_pool)

    # 3) 평가용 프롬프트 세트 4종 생성 (Dev-180 RAG, Dev-120 Oracle, Sealed Test-200 RAG, Sealed SFT-Test-200 Oracle)
    def _make_rag_eval_records(
        qids: list[int], qa_lookup: dict[int, dict[str, Any]], split_name: str
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for qid in qids:
            row = qa_lookup[qid]
            assembled = assembler.assemble(row["question"])
            recs.append(
                {
                    "question_id": qid,
                    "split": split_name,
                    "mode": "rag",
                    "company": row["company"],
                    "doc_type": row["doc_type"],
                    "expected_document_ids": row["expected_document_ids"],
                    "question": row["question"],
                    "filter_company": assembled["filter_company"],
                    "margin_gap": assembled["margin_gap"],
                    "contexts": [
                        {"document_id": c["document_id"], "text": c["text"]}
                        for c in assembled["contexts"]
                    ],
                    "context_sha256": assembled["context_sha256"],
                    "messages": build_rag_messages(
                        row["question"], assembled, baseline=baseline
                    ),
                }
            )
        return recs

    def _make_oracle_eval_records(
        qids: list[int], qa_lookup: dict[int, dict[str, Any]], split_name: str
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for qid in qids:
            row = qa_lookup[qid]
            doc_id = row["expected_document_ids"][0]
            doc_text = docs_by_id[doc_id]["text"]
            recs.append(
                {
                    "question_id": qid,
                    "split": split_name,
                    "mode": "oracle",
                    "company": row["company"],
                    "doc_type": row["doc_type"],
                    "company_in_context": any(
                        v in doc_text for v in (row["company"],) if v
                    ),
                    "document_ids": [doc_id],
                    "context_sha256": text_hash(doc_text),
                    "question": row["question"],
                    "messages": build_oracle_messages(
                        row, docs_by_id, baseline=baseline
                    ),
                }
            )
        return recs

    dev180_ids = dev1_ids + dev2_ids
    # $5 예산 내 빠른 후보 선별을 위해 Dev-2 60건 + Dev-1 전반 30건(총 90건 RAG)과 Dev-1 후반 60건(Oracle)으로 비중복 구성한다.
    dev_rag_eval_ids = dev2_ids + dev1_ids[:30]
    dev_ora_eval_ids = dev1_ids[30:90]
    dev180_rag = _make_rag_eval_records(dev_rag_eval_ids, corpus.qa, "dev90_rag")
    dev120_oracle = _make_oracle_eval_records(dev_ora_eval_ids, corpus.qa, "dev60_oracle")

    qa_test_map = {
        int(r["question_id"]): r for r in rows(QA_TEST_CAND_PATH)
    }
    rag_test200_ids = [int(x) for x in load(RAG_TEST200_IDS_PATH)]
    sft_test200_ids = [int(x) for x in load(SFT_TEST200_IDS_PATH)]
    sealed_rag_test200 = _make_rag_eval_records(
        rag_test200_ids, qa_test_map, "test200_rag"
    )
    sealed_oracle_test200 = _make_oracle_eval_records(
        sft_test200_ids, qa_test_map, "sft_test200_oracle"
    )

    _write_jsonl(datasets_dir / "dev180_rag/prompts.jsonl", dev180_rag)
    _write_jsonl(datasets_dir / "dev120_oracle/prompts.jsonl", dev120_oracle)
    _write_jsonl(datasets_dir / "sealed_test200_rag/prompts.jsonl", sealed_rag_test200)
    _write_jsonl(
        datasets_dir / "sealed_sft_test200_oracle/prompts.jsonl", sealed_oracle_test200
    )

    # Dev 프록시 선별용 키(Test 키는 절대 번들에 포함하지 않는다!)
    dev_key_facts = {
        str(qid): answer_key[qid]["facts"] for qid in dev180_ids if qid in answer_key
    }
    (datasets_dir / "dev180_key_facts.json").write_text(
        json.dumps(dev_key_facts, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tier_counts = Counter(r["tier"] for r in train_pool)
    ungrounded_after = sum(
        1
        for r in oracle_rows
        if has_ungrounded_company_prefix(
            r["teacher_answer"],
            company=r["company"],
            context=(
                docs_by_id[r["document_id"]]["text"]
                + "\n"
                + r["messages"][1]["content"].split("\n\n질문:")[-1]
            ),
        )
    )
    manifest = {
        "suite_id": suite["suite_id"],
        "total_train_rows": len(train_pool),
        "oracle_clean_rows": len(oracle_rows),
        "rag_disambig_rows": len(rag_rows),
        "tier_counts": dict(tier_counts),
        "quarantined_stripped_header_qids": quarantined_qids,
        "prefix_cleaned_oracle_rows": prefix_cleaned_count,
        "remaining_ungrounded_company_prefix_oracle": ungrounded_after,
        "rag_rank2_or_3_recovery_train_rows": sum(
            1 for r in rag_rows if r.get("gold_rank", 0) >= 2
        ),
        "dev180_rag_prompts": len(dev180_rag),
        "dev120_oracle_prompts": len(dev120_oracle),
        "sealed_test200_rag_prompts": len(sealed_rag_test200),
        "sealed_sft_test200_oracle_prompts": len(sealed_oracle_test200),
    }
    (datasets_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def pack_v14_runpod_bundle(
    *,
    out_dir: Path = V14_DEFAULT_OUT_DIR,
) -> Path:
    """RunPod 실행에 필요한 최소 코드·설정·v14 데이터셋만 묶은 무비밀 ZIP 번들을 생성한다."""
    bundle_path = out_dir / "runpod_v14_rag_postthink_bundle.zip"
    include_rels = [
        "pyproject.toml",
        "configs/sft-baseline/v1.json",
        "configs/evaluation/v1/policy.json",
        "src/__init__.py",
        "src/baseline.py",
        "src/corpus.py",
        "src/evaluation/__init__.py",
        "src/evaluation/constants.py",
        "src/evaluation/io.py",
        "src/evaluation/numeric.py",
        "src/evaluation/packet.py",
        "src/evaluation/grading.py",
        "src/evaluation/catalog.py",
        "src/evaluation/calibration.py",
        "src/evaluation/reporting.py",
        "experimentals/u_10o0o/sft/pipeline/configs/v14_rag_postthink_suite.json",
        "experimentals/u_10o0o/sft/pipeline/configs/dev_ids.json",
        "experimentals/u_10o0o/sft/pipeline/configs/dev2_holdout60_ids.json",
        "experimentals/u_10o0o/sft/pipeline/runpod_v14_launcher.sh",
        "experimentals/u_10o0o/sft/pipeline/tests/test_v14_rag_postthink.py",
    ]
    for py_mod in sorted(PIPELINE_DIR.glob("*.py")):
        rel_mod = py_mod.relative_to(ROOT).as_posix()
        if rel_mod not in include_rels:
            include_rels.append(rel_mod)
    datasets_dir = out_dir / "datasets"
    require(
        (datasets_dir / "train_pool_dual.jsonl").is_file(),
        "데이터셋이 먼저 빌드되어야 합니다.",
    )

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_rels:
            full = ROOT / rel
            require(full.is_file(), f"번들 필수 파일 누락: {rel}")
            zf.write(full, rel)
        for sub in sorted(datasets_dir.rglob("*")):
            if sub.is_file():
                rel_ds = sub.relative_to(ROOT).as_posix()
                zf.write(sub, rel_ds)

    return bundle_path


def main() -> None:
    """CLI 진입점: v14 데이터셋 빌드 및 선택적 RunPod 번들 패키징을 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=V14_DEFAULT_SUITE)
    parser.add_argument("--out-dir", type=Path, default=V14_DEFAULT_OUT_DIR)
    parser.add_argument("--pack-bundle", action="store_true")
    args = parser.parse_args()

    manifest = build_v14_datasets_and_eval_prompts(
        suite_path=args.suite, out_dir=args.out_dir
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if args.pack_bundle:
        bpath = pack_v14_runpod_bundle(out_dir=args.out_dir)
        print(
            f"[v14] 번들 생성 완료: {bpath} ({bpath.stat().st_size / (1024 * 1024):.2f} MiB, sha256={_file_sha256(bpath)[:16]})"
        )


if __name__ == "__main__":
    main()
