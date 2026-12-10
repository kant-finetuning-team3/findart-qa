"""Base + Overlay 통합 카탈로그·하이브리드 검색기·BM25 조립기 및 불변 스냅샷 뷰 모듈."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.evaluation.io import require, text_hash
from src.evaluation.reporting import is_stripped_header_artifact
from src.rag.bm25 import (
    DEFAULT_RETRIEVE_K,
    DEFAULT_TOP1_MAX_CHARS,
    DEFAULT_TOP3_MAX_CHARS,
    DEFAULT_TOP3_SHARES,
    PRESET_TOP1_P0,
    PRESET_TOP3_MULTIDOC,
    SUPPORTED_PRESETS,
    BM25RetrieverAssembler,
)
from src.rag.crag.chunking import Chunk
from src.rag.crag.hybrid_retriever import DocCandidate, HybridContextualRetriever
from src.rag.crag.precision_graph import PrecisionSpanWorkflow
from src.rag.crag.semantic_indexer import DocumentSemanticTag, SemanticStructureDB
from src.rag.crag.structure_db import (
    VERIFIED_ALIASES,
    FilingStructure,
    keyboard_similarity,
    tokenize_hybrid_lexical,
)
from src.rag.parsing import (
    allocate_char_budgets,
    build_p0_multidoc_user_content,
    detect_filter_company,
    focus_table_preserving_excerpt,
    tokenize_korean_bigram,
)
from src.service.documents.schemas import DocumentStatus
from src.service.documents.store import OverlayChunkRecord, OverlayDocRecord

_MULTIDOC_USER_GUIDE = (
    "다음은 질문과 관련해 검색된 상위 후보 공시 문서들입니다. "
    "질문의 대상 회사·항목과 일치하는 후보 문서만 근거로 삼아 답하고, "
    "근거가 없으면 문서에 근거가 없다고 답하세요."
)


@dataclass(frozen=True)
class ResolvedDocumentMeta:
    """Base와 Overlay를 합산해 API·목록·원문 조회에 노출하는 정규화 문서 메타데이터."""

    document_id: str
    company: str
    doc_type: str
    title: str
    text: str
    status: DocumentStatus
    version: int
    updated_at: str | None
    is_custom: bool
    is_modified: bool
    summary: str
    line_count: int
    source_references: tuple[dict[str, Any], ...]
    filing: FilingStructure


@dataclass(frozen=True)
class CompiledOverlayDoc:
    """단건 파싱·청킹·임베딩·토큰화가 완료된 인메모리 Overlay 문서 산출물."""

    record: OverlayDocRecord
    corpus_doc: dict[str, Any]
    filing: FilingStructure
    semantic_tag: DocumentSemanticTag
    chunk_records: tuple[OverlayChunkRecord, ...]
    chunk_vectors: np.ndarray | None
    bm25_tf: Counter[str]
    bm25_len: int
    codes: frozenset[str]
    acronyms: frozenset[str]


class OverlayCatalogView:
    """Base 905건(불변) + 활성 Overlay 문서를 메모리에서 통합 제공하는 StructureCatalog 호환 뷰."""

    def __init__(
        self,
        *,
        docs: list[dict[str, Any]],
        filings: list[FilingStructure],
        doc_codes: Mapping[str, frozenset[str]],
        doc_acronyms: Mapping[str, frozenset[str]],
    ) -> None:
        self.docs: list[dict[str, Any]] = docs
        self.doc_pos: dict[str, int] = {d["document_id"]: idx for idx, d in enumerate(docs)}
        self.filings: list[FilingStructure] = filings
        self.filings_by_id: dict[str, FilingStructure] = {f.document_id: f for f in filings}

        company_set: set[str] = set()
        doc_type_set: set[str] = set()
        codes_map: dict[str, set[str]] = defaultdict(set)
        body_terms: set[str] = set()
        pair_doc_ids: dict[tuple[str, str], set[str]] = defaultdict(set)

        for doc in docs:
            did = doc["document_id"]
            doc_companies: set[str] = set()
            for ref in doc.get("source_references") or []:
                comp = str(ref.get("company", "")).strip()
                dt = str(ref.get("doc_type", "")).strip()
                if comp:
                    company_set.add(comp)
                    doc_companies.add(comp)
                if dt:
                    doc_type_set.add(dt)
                if comp and dt:
                    pair_doc_ids[(comp, dt)].add(did)
            for code in doc_codes.get(did, ()):
                codes_map[code].update(doc_companies)
            body_terms.update(doc_acronyms.get(did, ()))

        self.companies: list[str] = sorted(company_set)
        self.doc_types: list[str] = sorted(doc_type_set)
        self.codes: dict[str, set[str]] = dict(codes_map)
        self.body_terms: set[str] = body_terms
        self.company_doctype_counts: dict[tuple[str, str], int] = {
            pair: len(dids) for pair, dids in pair_doc_ids.items()
        }

    def lookup_company(
        self,
        raw: str,
        *,
        min_similarity: float = 0.65,
        min_margin: float = 0.15,
        adjacent_key_cost: float = 0.45,
    ) -> tuple[list[dict[str, Any]], bool]:
        """오타·약칭 후보 문자열을 활성 발행사 카탈로그와 대조해 순위와 단독 확정 여부를 반환한다."""
        clean = (raw or "").strip()
        if clean in VERIFIED_ALIASES and VERIFIED_ALIASES[clean] in self.companies:
            mapped = VERIFIED_ALIASES[clean]
            return [{"company": mapped, "similarity": 1.0}], True

        ranks = sorted(
            (
                (comp, keyboard_similarity(clean, comp, adjacent_key_cost))
                for comp in self.companies
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if not ranks:
            return [], False
        top = ranks[0]
        margin = top[1] - ranks[1][1] if len(ranks) > 1 else top[1]
        clear = top[1] >= min_similarity and margin >= min_margin
        return (
            [{"company": name, "similarity": round(score, 3)} for name, score in ranks[:3]],
            clear,
        )

    def count_scope(self, company: str | None, doc_type: str | None) -> int:
        """활성 공시 기준 지정 회사·공시유형 조합에 해당하는 고유 문서 수를 반환한다."""
        if company and doc_type:
            return self.company_doctype_counts.get((company, doc_type), 0)
        if company:
            return sum(
                1 for d in self.docs if any(r["company"] == company for r in d["source_references"])
            )
        if doc_type:
            return sum(
                1
                for d in self.docs
                if any(r["doc_type"] == doc_type for r in d["source_references"])
            )
        return len(self.docs)


class OverlayHybridRetriever:
    """불변 Base HybridContextualRetriever와 증분 Overlay 청크·벡터를 병합 검색하는 뷰."""

    def __init__(
        self,
        *,
        base_retriever: HybridContextualRetriever,
        catalog: OverlayCatalogView,
        masked_base_indices: frozenset[int],
        compiled_overlay_docs: Sequence[CompiledOverlayDoc],
    ) -> None:
        self.base_retriever = base_retriever
        self.catalog = catalog
        self.cfg = base_retriever.cfg
        self.masked_base_indices = masked_base_indices
        self.k1 = base_retriever.k1
        self.b = base_retriever.b
        self.avg_len = base_retriever.avg_len
        self.branch_depth = base_retriever.branch_depth
        self.rrf_constant = base_retriever.rrf_constant
        self.bm25_weight = base_retriever.bm25_weight
        self.dense_weight = base_retriever.dense_weight

        self.overlay_chunks: list[Chunk] = []
        self.overlay_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.overlay_chunk_lens: list[int] = []
        self.overlay_doc_ids_by_chunk: list[str] = []
        self.overlay_doc_refs: dict[str, tuple[dict[str, Any], ...]] = {}

        vec_blocks: list[np.ndarray] = []
        has_dense = base_retriever.dense is not None

        for compiled in compiled_overlay_docs:
            if compiled.record.status != "published":
                continue
            did = compiled.record.logical_doc_id
            doc_idx = catalog.doc_pos[did]
            self.overlay_doc_refs[did] = compiled.record.source_references
            for ch_rec in compiled.chunk_records:
                ov_cid = len(self.overlay_chunks)
                chunk = ch_rec.to_chunk(chunk_id=ov_cid, doc_idx=doc_idx)
                self.overlay_chunks.append(chunk)
                self.overlay_doc_ids_by_chunk.append(did)
                tok_counts = Counter(tokenize_hybrid_lexical(chunk.contextual_text))
                self.overlay_chunk_lens.append(sum(tok_counts.values()))
                for tok, cnt in tok_counts.items():
                    self.overlay_postings[tok].append((ov_cid, cnt))
            if has_dense and compiled.chunk_vectors is not None and len(compiled.chunk_vectors) > 0:
                vec_blocks.append(compiled.chunk_vectors)

        if has_dense and vec_blocks:
            matrix = np.vstack(vec_blocks).astype(np.float32, copy=False)
            self.overlay_vectors: np.ndarray | None = matrix
            self.overlay_norms: np.ndarray | None = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        else:
            self.overlay_vectors = None
            self.overlay_norms = None

        # Base IDF를 그대로 유지하고 Overlay에만 새로 등장한 토큰에 평활화 IDF를 보강한다.
        total_chunks = max(len(base_retriever.chunks) + len(self.overlay_chunks), 1)
        merged_idf = dict(base_retriever.idf_map)
        for tok, hits in self.overlay_postings.items():
            if tok not in merged_idf:
                merged_idf[tok] = math.log(
                    1.0 + (total_chunks - len(hits) + 0.5) / (len(hits) + 0.5)
                )
        self.idf_map: dict[str, float] = merged_idf

    def _eligible_overlay_doc_ids(
        self,
        company: str | None = None,
        doc_type: str | None = None,
    ) -> set[str]:
        if not company and not doc_type:
            return set(self.overlay_doc_refs.keys())
        allowed: set[str] = set()
        for did, refs in self.overlay_doc_refs.items():
            for ref in refs:
                if (not company or ref.get("company") == company) and (
                    not doc_type or ref.get("doc_type") == doc_type
                ):
                    allowed.add(did)
                    break
        return allowed

    def _overlay_bm25_rank(
        self,
        query: str,
        allowed_doc_ids: set[str],
        limit: int,
    ) -> list[tuple[int, float]]:
        if not allowed_doc_ids or not self.overlay_chunks:
            return []
        q_tokens = sorted(set(tokenize_hybrid_lexical(query)))
        scores: dict[int, float] = defaultdict(float)
        for tok in q_tokens:
            hits = self.overlay_postings.get(tok)
            if not hits:
                continue
            idf = self.idf_map.get(tok, 0.0)
            if idf <= 0.0:
                continue
            for ov_cid, tf in hits:
                if self.overlay_doc_ids_by_chunk[ov_cid] not in allowed_doc_ids:
                    continue
                dl = self.overlay_chunk_lens[ov_cid]
                norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_len))
                scores[ov_cid] += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:limit]

    def _overlay_dense_rank(
        self,
        query: str,
        allowed_doc_ids: set[str],
        limit: int,
    ) -> list[tuple[int, float]]:
        if (
            not allowed_doc_ids
            or self.base_retriever.dense is None
            or self.overlay_vectors is None
            or self.overlay_norms is None
            or len(self.overlay_chunks) == 0
        ):
            return []
        q_vec = self.base_retriever.dense.encoder.encode_query(query)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 0.0:
            return []
        allowed_cids = np.asarray(
            [
                idx
                for idx, did in enumerate(self.overlay_doc_ids_by_chunk)
                if did in allowed_doc_ids
            ],
            dtype=np.int32,
        )
        if len(allowed_cids) == 0:
            return []
        products = self.overlay_vectors[allowed_cids] @ q_vec
        denom = self.overlay_norms[allowed_cids] * q_norm
        safe_denom = np.where(denom > 0.0, denom, 1.0)
        cosines = np.where(denom > 0.0, products / safe_denom, 0.0)
        top_n = min(limit, len(allowed_cids))
        order = np.argsort(-cosines, kind="stable")[:top_n]
        return [(int(allowed_cids[i]), float(cosines[i])) for i in order]

    def _resolve_chunk(self, source: str, cid: int) -> Chunk:
        if source == "overlay":
            return self.overlay_chunks[cid]
        base_ch = self.base_retriever.chunks[cid]
        active_doc_idx = self.catalog.doc_pos[base_ch.document_id]
        if active_doc_idx == base_ch.doc_idx:
            return base_ch
        return Chunk(
            chunk_id=base_ch.chunk_id,
            doc_idx=active_doc_idx,
            document_id=base_ch.document_id,
            kind=base_ch.kind,
            start_line=base_ch.start_line,
            end_line=base_ch.end_line,
            anchor_line=base_ch.anchor_line,
            section_id=base_ch.section_id,
            table_id=base_ch.table_id,
            contextual_text=base_ch.contextual_text,
        )

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        doc_type: str | None = None,
        top_k: int | None = None,
        use_company_filter: bool = True,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        mode: str = "rrf",
    ) -> dict[str, Any]:
        """Base(마스킹 적용) + Overlay 청크를 BM25·Dense·RRF로 통합 검색한다."""
        k_out = int(top_k or self.cfg.get("retrieval", {}).get("top_k", 5))
        resolved_company = company
        if resolved_company is None and use_company_filter:
            resolved_company = detect_filter_company(query, self.catalog.companies)

        base_allowed = (
            self.base_retriever.eligible_doc_indices(resolved_company, doc_type)
            - self.masked_base_indices
        )
        overlay_allowed = self._eligible_overlay_doc_ids(resolved_company, doc_type)
        if (
            not base_allowed
            and not overlay_allowed
            and resolved_company is not None
            and company is None
        ):
            resolved_company = None
            base_allowed = (
                self.base_retriever.eligible_doc_indices(None, doc_type) - self.masked_base_indices
            )
            overlay_allowed = self._eligible_overlay_doc_ids(None, doc_type)

        depth = self.branch_depth

        merged_bm25: list[tuple[tuple[str, int], float]] = []
        if mode in {"rrf", "bm25"}:
            if base_allowed:
                for cid, sc in self.base_retriever.bm25_rank_chunks(query, base_allowed, depth):
                    merged_bm25.append((("base", cid), float(sc)))
            if overlay_allowed:
                for cid, sc in self._overlay_bm25_rank(query, overlay_allowed, depth):
                    merged_bm25.append((("overlay", cid), float(sc)))
            merged_bm25.sort(
                key=lambda item: (
                    -item[1],
                    self._resolve_chunk(item[0][0], item[0][1]).document_id,
                    self._resolve_chunk(item[0][0], item[0][1]).start_line,
                )
            )
            merged_bm25 = merged_bm25[:depth]

        merged_dense: list[tuple[tuple[str, int], float]] = []
        if self.base_retriever.dense is not None and mode in {"rrf", "dense"}:
            if base_allowed:
                for cid, sc in self.base_retriever.dense.rank(query, base_allowed, depth):
                    merged_dense.append((("base", cid), float(sc)))
            if overlay_allowed:
                for cid, sc in self._overlay_dense_rank(query, overlay_allowed, depth):
                    merged_dense.append((("overlay", cid), float(sc)))
            merged_dense.sort(
                key=lambda item: (
                    -item[1],
                    self._resolve_chunk(item[0][0], item[0][1]).document_id,
                    self._resolve_chunk(item[0][0], item[0][1]).start_line,
                )
            )
            merged_dense = merged_dense[:depth]

        w_bm25 = self.bm25_weight if bm25_weight is None else float(bm25_weight)
        w_dense = self.dense_weight if dense_weight is None else float(dense_weight)
        if mode == "bm25":
            w_bm25, w_dense = 1.0, 0.0
        elif mode == "dense":
            w_bm25, w_dense = 0.0, 1.0

        rrf_k = self.rrf_constant
        chunk_scores: dict[tuple[str, int], float] = defaultdict(float)
        bm25_rank_map: dict[tuple[str, int], int] = {}
        dense_rank_map: dict[tuple[str, int], int] = {}

        for rank, (key, _) in enumerate(merged_bm25, 1):
            bm25_rank_map[key] = rank
            if w_bm25 > 0:
                chunk_scores[key] += w_bm25 / (rrf_k + rank)

        for rank, (key, _) in enumerate(merged_dense, 1):
            dense_rank_map[key] = rank
            if w_dense > 0:
                chunk_scores[key] += w_dense / (rrf_k + rank)

        resolved_chunks = {key: self._resolve_chunk(key[0], key[1]) for key in chunk_scores}
        sorted_keys = sorted(
            chunk_scores,
            key=lambda key: (
                -chunk_scores[key],
                resolved_chunks[key].document_id,
                resolved_chunks[key].start_line,
            ),
        )

        doc_chunks: dict[str, list[Chunk]] = defaultdict(list)
        doc_best_score: dict[str, float] = {}
        doc_best_bm25: dict[str, int] = {}
        doc_best_dense: dict[str, int] = {}

        for key in sorted_keys:
            ch = resolved_chunks[key]
            did = ch.document_id
            if did not in doc_best_score:
                doc_best_score[did] = chunk_scores[key]
            if key in bm25_rank_map and did not in doc_best_bm25:
                doc_best_bm25[did] = bm25_rank_map[key]
            if key in dense_rank_map and did not in doc_best_dense:
                doc_best_dense[did] = dense_rank_map[key]
            if len(doc_chunks[did]) < 2:
                doc_chunks[did].append(ch)

        ordered_doc_ids = sorted(
            doc_best_score,
            key=lambda did: (-doc_best_score[did], did),
        )

        if len(ordered_doc_ids) >= 2:
            s1 = doc_best_score[ordered_doc_ids[0]]
            s2 = doc_best_score[ordered_doc_ids[1]]
            margin_gap = 0.0 if s1 <= 0 else round(max(0.0, (s1 - s2) / s1), 6)
        elif len(ordered_doc_ids) == 1:
            margin_gap = 1.0
        else:
            margin_gap = 0.0

        bm25_doc_scores: dict[str, float] = {}
        for key, sc in merged_bm25:
            did = self._resolve_chunk(key[0], key[1]).document_id
            if did not in bm25_doc_scores:
                bm25_doc_scores[did] = float(sc)
        dense_doc_scores: dict[str, float] = {}
        for key, sc in merged_dense:
            did = self._resolve_chunk(key[0], key[1]).document_id
            if did not in dense_doc_scores:
                dense_doc_scores[did] = float(sc)

        bm25_sorted = sorted(bm25_doc_scores.values(), reverse=True)
        if len(bm25_sorted) >= 2 and bm25_sorted[0] > 0:
            bm25_margin_gap = round(max(0.0, (bm25_sorted[0] - bm25_sorted[1]) / bm25_sorted[0]), 6)
        elif len(bm25_sorted) == 1 and bm25_sorted[0] > 0:
            bm25_margin_gap = 1.0
        else:
            bm25_margin_gap = 0.0

        bm25_top_doc = (
            self._resolve_chunk(merged_bm25[0][0][0], merged_bm25[0][0][1]).document_id
            if merged_bm25
            else None
        )
        dense_top_doc = (
            self._resolve_chunk(merged_dense[0][0][0], merged_dense[0][0][1]).document_id
            if merged_dense
            else None
        )
        consensus_top1 = (
            bm25_top_doc is not None
            and dense_top_doc is not None
            and bm25_top_doc == dense_top_doc
            and bool(ordered_doc_ids)
            and ordered_doc_ids[0] == bm25_top_doc
        )

        candidates: list[DocCandidate] = []
        for did in ordered_doc_ids[:k_out]:
            d_idx = self.catalog.doc_pos[did]
            doc = self.catalog.docs[d_idx]
            refs = [
                r
                for r in doc["source_references"]
                if (not resolved_company or r["company"] == resolved_company)
                and (not doc_type or r["doc_type"] == doc_type)
            ]
            candidates.append(
                DocCandidate(
                    doc_idx=d_idx,
                    document_id=did,
                    rrf_score=round(doc_best_score[did], 6),
                    bm25_rank=doc_best_bm25.get(did),
                    dense_rank=doc_best_dense.get(did),
                    top_chunks=doc_chunks[did],
                    source_references=refs or list(doc["source_references"]),
                    bm25_score=round(bm25_doc_scores.get(did, 0.0), 6),
                    dense_score=round(dense_doc_scores.get(did, 0.0), 6),
                )
            )

        return {
            "candidates": candidates,
            "retrieved_document_ids": [c.document_id for c in candidates],
            "filter_company": resolved_company,
            "filter_doc_type": doc_type,
            "margin_gap": margin_gap,
            "bm25_margin_gap": bm25_margin_gap,
            "consensus_top1": consensus_top1,
        }


class OverlayBM25Assembler:
    """불변 Base BM25RetrieverAssembler와 활성 Overlay 문서를 통합하는 bm25_top3 검색·조립 뷰."""

    def __init__(
        self,
        *,
        base_bm25: BM25RetrieverAssembler,
        masked_base_ids: frozenset[str],
        compiled_overlay_docs: Sequence[CompiledOverlayDoc],
        baseline: dict[str, Any],
    ) -> None:
        self.k1 = base_bm25.k1
        self.b = base_bm25.b
        self._baseline = baseline
        self._avgdl = base_bm25._avgdl

        self._doc_ids: list[str] = []
        self._docs: dict[str, dict[str, Any]] = {}
        self._doc_company_labels: dict[str, str] = {}
        self._doc_type_labels: dict[str, str] = {}
        self._doc_titles: dict[str, str] = {}
        self._doc_companies: list[set[str]] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []

        all_companies: set[str] = set()
        overlay_df: Counter[str] = Counter()

        # 마스킹되지 않은 Base 문서의 사전 토큰화 결과를 복사 비용 없이 그대로 재사용한다.
        for base_idx, did in enumerate(base_bm25._doc_ids):
            if did in masked_base_ids:
                continue
            self._doc_ids.append(did)
            self._docs[did] = base_bm25._docs[did]
            self._doc_company_labels[did] = base_bm25._doc_company_labels[did]
            self._doc_type_labels[did] = base_bm25._doc_type_labels[did]
            self._doc_titles[did] = base_bm25._doc_titles[did]
            comp_set = base_bm25._doc_companies[base_idx]
            self._doc_companies.append(comp_set)
            self._term_freqs.append(base_bm25._term_freqs[base_idx])
            self._doc_lens.append(base_bm25._doc_lens[base_idx])
            all_companies.update(comp_set)

        # 활성(published) Overlay 문서를 증분 추가한다.
        for compiled in compiled_overlay_docs:
            if compiled.record.status != "published":
                continue
            did = compiled.record.logical_doc_id
            self._doc_ids.append(did)
            self._docs[did] = compiled.corpus_doc
            self._doc_company_labels[did] = compiled.filing.company_label
            self._doc_type_labels[did] = compiled.filing.doc_types_label
            self._doc_titles[did] = compiled.filing.title
            self._doc_companies.append(set(compiled.filing.company_set))
            self._term_freqs.append(compiled.bm25_tf)
            self._doc_lens.append(compiled.bm25_len)
            all_companies.update(compiled.filing.company_set)
            for tok in compiled.bm25_tf:
                overlay_df[tok] += 1

        n_docs = max(len(self._doc_ids), 1)
        merged_idf = dict(base_bm25.idf_map)
        for tok, freq in overlay_df.items():
            if tok not in merged_idf:
                merged_idf[tok] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        self._idf_map: dict[str, float] = merged_idf
        self._companies: tuple[str, ...] = tuple(sorted(all_companies))

    @property
    def idf_map(self) -> dict[str, float]:
        """색인 코퍼스의 토큰별 IDF 가중치 사전을 반환한다."""
        return self._idf_map

    @property
    def companies(self) -> tuple[str, ...]:
        """활성 코퍼스에 등록된 정렬된 고유 발행사 목록을 반환한다."""
        return self._companies

    def detect_filter_company(self, question: str) -> str | None:
        """활성 발행사 목록 기준으로 질문의 단일 하드 필터 발행사를 판별한다."""
        return detect_filter_company(question, self._companies)

    def _bm25_score(self, doc_idx: int, query_tokens: Sequence[str]) -> float:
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
        """활성 Base+Overlay 문서에 대해 BM25 순위와 상대 점수 격차를 반환한다."""
        require(top_k > 0, "top_k must be a positive integer")
        if not self._doc_ids:
            return {"results": [], "filter_company": None, "margin_gap": 0.0}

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
        """단일문서 P0 호환 프리셋(top1_p0) 입력을 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 1),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        if not retrieved_ids:
            return {
                "preset": PRESET_TOP1_P0,
                "question": question,
                "messages": [],
                "contexts": [],
                "context_sha256": text_hash(""),
                "retrieved_document_ids": [],
                "filter_company": search_out["filter_company"],
                "margin_gap": search_out["margin_gap"],
                "stripped_header_artifact": False,
            }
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
        """Top-3 다중 후보 프리셋(top3_multidoc) 입력을 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 3),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        selected_ids = retrieved_ids[:3]
        if not selected_ids:
            return {
                "preset": PRESET_TOP3_MULTIDOC,
                "question": question,
                "messages": [],
                "contexts": [],
                "context_sha256": text_hash(""),
                "retrieved_document_ids": [],
                "filter_company": search_out["filter_company"],
                "margin_gap": search_out["margin_gap"],
                "stripped_header_artifact": False,
            }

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


@dataclass(frozen=True)
class OverlaySearchSnapshot:
    """단일 corpus_rev 시점의 불변 통합 검색·카탈로그·워크플로 스냅샷."""

    corpus_rev: int
    catalog: OverlayCatalogView
    sem_db: SemanticStructureDB
    hybrid_retriever: OverlayHybridRetriever
    bm25_assembler: BM25RetrieverAssembler | OverlayBM25Assembler
    workflow: PrecisionSpanWorkflow | None
    active_doc_ids: frozenset[str]
    all_docs_by_id: Mapping[str, ResolvedDocumentMeta]
    base_doc_count: int
    custom_doc_count: int
    modified_base_count: int
    withdrawn_count: int


__all__ = [
    "CompiledOverlayDoc",
    "OverlayBM25Assembler",
    "OverlayCatalogView",
    "OverlayHybridRetriever",
    "OverlaySearchSnapshot",
    "ResolvedDocumentMeta",
]
