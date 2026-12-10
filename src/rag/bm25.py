"""표·복수 공시유형·문서 헤더 보존형 공용 BM25 RAG 검색 및 문맥 조립 모듈."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from src.baseline import load_baseline
from src.evaluation.io import require, text_hash
from src.evaluation.reporting import is_stripped_header_artifact
from src.rag.parsing import (
    allocate_char_budgets,
    build_p0_multidoc_user_content,
    detect_filter_company,
    document_source_metadata,
    focus_table_preserving_excerpt,
    tokenize_korean_bigram,
)

PRESET_TOP1_P0 = "top1_p0"
PRESET_TOP3_MULTIDOC = "top3_multidoc"
SUPPORTED_PRESETS = (PRESET_TOP1_P0, PRESET_TOP3_MULTIDOC)

DEFAULT_TOP1_MAX_CHARS = 5200
DEFAULT_TOP3_MAX_CHARS = 10800
DEFAULT_TOP3_SHARES = (0.48, 0.30, 0.22)
DEFAULT_BM25_K1 = 1.2
DEFAULT_BM25_B = 0.9
DEFAULT_RETRIEVE_K = 5

_MULTIDOC_USER_GUIDE = (
    "다음은 질문과 관련해 검색된 상위 후보 공시 문서들입니다. "
    "질문의 대상 회사·항목과 일치하는 후보 문서만 근거로 삼아 답하고, "
    "근거가 없으면 문서에 근거가 없다고 답하세요."
)


class BM25RetrieverAssembler:
    """한국어 조사 제거·바이그램 BM25 검색과 표·헤더 보존형 문맥 조립을 수행한다."""

    def __init__(
        self,
        docs: dict[str, dict[str, Any]] | Iterable[dict[str, Any]],
        *,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        baseline: dict[str, Any] | None = None,
    ) -> None:
        """공시 문서 코퍼스를 색인하고 BM25 IDF 테이블 및 발행사 카탈로그를 구축한다."""
        doc_list = list(docs.values()) if isinstance(docs, dict) else list(docs)
        require(bool(doc_list), "RAG 코퍼스에 색인할 문서가 없습니다.")

        self.k1 = float(k1)
        self.b = float(b)
        self._baseline = load_baseline() if baseline is None else baseline

        self._doc_ids: list[str] = []
        self._docs: dict[str, dict[str, Any]] = {}
        self._doc_company_labels: dict[str, str] = {}
        self._doc_type_labels: dict[str, str] = {}
        self._doc_titles: dict[str, str] = {}
        self._doc_companies: list[set[str]] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []

        doc_freq: Counter[str] = Counter()
        all_companies: set[str] = set()

        for doc in doc_list:
            doc_id = doc["document_id"]
            require(
                isinstance(doc_id, str) and bool(doc_id.strip()),
                "문서에 유효한 document_id가 필요합니다.",
            )
            require(doc_id not in self._docs, f"중복된 document_id입니다: {doc_id}")

            company_label, doc_types_label, company_set = document_source_metadata(doc)
            title = f"{company_label} {doc_types_label}".strip()
            indexed_text = f"{title}\n{doc['text']}" if title else doc["text"]
            tokens = tokenize_korean_bigram(indexed_text)
            tf = Counter(tokens)

            self._doc_ids.append(doc_id)
            self._docs[doc_id] = doc
            self._doc_company_labels[doc_id] = company_label
            self._doc_type_labels[doc_id] = doc_types_label
            self._doc_titles[doc_id] = title
            self._doc_companies.append(company_set)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(tokens))

            all_companies.update(company_set)
            for tok in tf:
                doc_freq[tok] += 1

        n_docs = len(self._doc_ids)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        if self._avgdl <= 0.0:
            self._avgdl = 1.0

        # 소규모 합성 코퍼스에서도 비음수 IDF가 유지되도록 BM25+ 평활화 로그를 사용한다.
        self._idf_map: dict[str, float] = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in doc_freq.items()
        }
        self._companies: tuple[str, ...] = tuple(sorted(all_companies))

    @property
    def idf_map(self) -> dict[str, float]:
        """색인 코퍼스의 토큰별 IDF 가중치 사전을 반환한다."""
        return self._idf_map

    @property
    def companies(self) -> tuple[str, ...]:
        """코퍼스에 등록된 정렬된 고유 발행사 목록을 반환한다."""
        return self._companies

    def detect_filter_company(self, question: str) -> str | None:
        """코퍼스 발행사 목록 기준으로 질문의 단일 하드 필터 발행사를 판별한다."""
        return detect_filter_company(question, self._companies)

    def _bm25_score(self, doc_idx: int, query_tokens: Sequence[str]) -> float:
        """단일 문서에 대한 BM25 점수를 계산한다."""
        tf_map = self._term_freqs[doc_idx]
        dl = self._doc_lens[doc_idx]
        norm = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
        score = 0.0
        for tok in query_tokens:
            tf = tf_map.get(tok, 0)
            if tf <= 0:
                continue
            idf = self._idf_map.get(tok, 0.0)
            score += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        return score

    def search(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """질문에 대해 BM25 순위, 적용된 발행사 필터, 상대 점수 격차(margin_gap)를 반환한다."""
        require(top_k > 0, "top_k must be a positive integer")
        filter_company = self.detect_filter_company(question) if use_company_filter else None
        if filter_company is not None:
            pool_indices = [
                idx
                for idx, comp_set in enumerate(self._doc_companies)
                if filter_company in comp_set
            ]
            if not pool_indices:
                filter_company = None
                pool_indices = list(range(len(self._doc_ids)))
        else:
            pool_indices = list(range(len(self._doc_ids)))

        query_tokens = tokenize_korean_bigram(question)
        scored = [(self._bm25_score(idx, query_tokens), idx) for idx in pool_indices]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))

        if not scored:
            margin_gap = 0.0
        elif len(scored) == 1:
            margin_gap = 1.0 if scored[0][0] > 0.0 else 0.0
        else:
            s1, s2 = scored[0][0], scored[1][0]
            margin_gap = 0.0 if s1 <= 0.0 else round(max(0.0, (s1 - s2) / s1), 6)

        top_results = [(self._doc_ids[idx], round(score, 6)) for score, idx in scored[:top_k]]
        return {
            "results": top_results,
            "filter_company": filter_company,
            "margin_gap": margin_gap,
        }

    def assemble_top1_p0(
        self,
        question: str,
        *,
        max_chars: int = DEFAULT_TOP1_MAX_CHARS,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """단일문서 P0 호환 프리셋(top1_p0)의 메시지·헤더 포함 contexts·해시를 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 1),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        top_doc_id = retrieved_ids[0]
        doc = self._docs[top_doc_id]
        company_label = self._doc_company_labels[top_doc_id]
        doc_types_label = self._doc_type_labels[top_doc_id]
        title = self._doc_titles[top_doc_id]

        excerpt = focus_table_preserving_excerpt(
            doc["text"], question, max_chars=max_chars, idf_map=self._idf_map
        )
        context_text = f"문서 제목: {title}\n\n{excerpt}"
        contexts = [{"document_id": top_doc_id, "text": context_text}]
        context_sha256 = text_hash("\n\n".join(ctx["text"] for ctx in contexts))

        prompt_cfg = self._baseline["prompt"]
        raw_user = prompt_cfg["user_template"].format(
            company=company_label,
            doc_type=doc_types_label,
            context=excerpt,
            question=question,
        )
        # 공시유형이 비어 있을 때 제목 줄 끝 공백이 남지 않도록 정규화한다.
        user_content = raw_user.replace(
            f"문서 제목: {company_label} {doc_types_label}",
            f"문서 제목: {title}",
            1,
        )
        messages = [
            {"role": "system", "content": prompt_cfg["system_prompt"]},
            {"role": "user", "content": user_content},
        ]
        return {
            "preset": PRESET_TOP1_P0,
            "question": question,
            "messages": messages,
            "contexts": contexts,
            "context_sha256": context_sha256,
            "retrieved_document_ids": retrieved_ids,
            "filter_company": search_out["filter_company"],
            "margin_gap": search_out["margin_gap"],
            "stripped_header_artifact": is_stripped_header_artifact(question, contexts),
        }

    def assemble_top3_multidoc(
        self,
        question: str,
        *,
        max_chars: int = DEFAULT_TOP3_MAX_CHARS,
        shares: Sequence[float] = DEFAULT_TOP3_SHARES,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
        service_mode: bool = False,
    ) -> dict[str, Any]:
        """Top-3 다중 후보 프리셋(top3_multidoc)의 메시지·헤더 포함 contexts·해시를 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 3),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        selected_ids = retrieved_ids[:3]
        lengths = [len(self._docs[doc_id]["text"]) for doc_id in selected_ids]
        budgets = allocate_char_budgets(lengths, max_chars, shares)

        contexts: list[dict[str, str]] = []
        titled_excerpts: list[tuple[str, str]] = []
        for rank_idx, (doc_id, budget) in enumerate(zip(selected_ids, budgets, strict=True)):
            doc = self._docs[doc_id]
            title = self._doc_titles[doc_id]
            excerpt = focus_table_preserving_excerpt(
                doc["text"], question, max_chars=budget, idf_map=self._idf_map
            )
            titled_excerpts.append((title, excerpt))
            contexts.append(
                {
                    "document_id": doc_id,
                    "text": f"[후보 문서 {rank_idx + 1}] 문서 제목: {title}\n{excerpt}",
                }
            )

        joined_contexts = "\n\n".join(ctx["text"] for ctx in contexts)
        context_sha256 = text_hash(joined_contexts)
        if service_mode:
            user_content = build_p0_multidoc_user_content(titled_excerpts, question)
        else:
            user_content = f"{_MULTIDOC_USER_GUIDE}\n\n{joined_contexts}\n\n질문: {question}"
        messages = [
            {"role": "system", "content": self._baseline["prompt"]["system_prompt"]},
            {"role": "user", "content": user_content},
        ]
        return {
            "preset": PRESET_TOP3_MULTIDOC,
            "question": question,
            "messages": messages,
            "contexts": contexts,
            "context_sha256": context_sha256,
            "retrieved_document_ids": retrieved_ids,
            "filter_company": search_out["filter_company"],
            "margin_gap": search_out["margin_gap"],
            "stripped_header_artifact": is_stripped_header_artifact(question, contexts),
        }

    def assemble(
        self,
        question: str,
        *,
        preset: str = PRESET_TOP1_P0,
        max_chars: int | None = None,
        shares: Sequence[float] = DEFAULT_TOP3_SHARES,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """지정된 프리셋 이름(top1_p0 또는 top3_multidoc)으로 RAG 입력을 조립한다."""
        require(
            preset in SUPPORTED_PRESETS,
            f"지원하지 않는 RAG 프리셋입니다: {preset} (지원: {SUPPORTED_PRESETS})",
        )
        if preset == PRESET_TOP1_P0:
            return self.assemble_top1_p0(
                question,
                max_chars=DEFAULT_TOP1_MAX_CHARS if max_chars is None else max_chars,
                retrieve_k=retrieve_k,
                use_company_filter=use_company_filter,
            )
        return self.assemble_top3_multidoc(
            question,
            max_chars=DEFAULT_TOP3_MAX_CHARS if max_chars is None else max_chars,
            shares=shares,
            retrieve_k=retrieve_k,
            use_company_filter=use_company_filter,
        )


def assemble_top1_p0(
    assembler: BM25RetrieverAssembler,
    question: str,
    *,
    max_chars: int = DEFAULT_TOP1_MAX_CHARS,
    retrieve_k: int = DEFAULT_RETRIEVE_K,
    use_company_filter: bool = True,
) -> dict[str, Any]:
    """BM25RetrieverAssembler로 top1_p0 프리셋 입력을 조립하는 공용 진입 함수."""
    return assembler.assemble_top1_p0(
        question,
        max_chars=max_chars,
        retrieve_k=retrieve_k,
        use_company_filter=use_company_filter,
    )


def assemble_top3_multidoc(
    assembler: BM25RetrieverAssembler,
    question: str,
    *,
    max_chars: int = DEFAULT_TOP3_MAX_CHARS,
    shares: Sequence[float] = DEFAULT_TOP3_SHARES,
    retrieve_k: int = DEFAULT_RETRIEVE_K,
    use_company_filter: bool = True,
    service_mode: bool = False,
) -> dict[str, Any]:
    """BM25RetrieverAssembler로 top3_multidoc 프리셋 입력을 조립하는 공용 진입 함수."""
    return assembler.assemble_top3_multidoc(
        question,
        max_chars=max_chars,
        shares=shares,
        retrieve_k=retrieve_k,
        use_company_filter=use_company_filter,
        service_mode=service_mode,
    )


__all__ = [
    "DEFAULT_BM25_B",
    "DEFAULT_BM25_K1",
    "DEFAULT_RETRIEVE_K",
    "DEFAULT_TOP1_MAX_CHARS",
    "DEFAULT_TOP3_MAX_CHARS",
    "DEFAULT_TOP3_SHARES",
    "PRESET_TOP1_P0",
    "PRESET_TOP3_MULTIDOC",
    "SUPPORTED_PRESETS",
    "BM25RetrieverAssembler",
    "assemble_top1_p0",
    "assemble_top3_multidoc",
]
