"""Base 불변 보호 + Overlay 단건 증분 재임베딩 및 원자적 스냅샷 교체 엔진 모듈."""

from __future__ import annotations

import re
import threading
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np

from src.evaluation.io import text_hash
from src.rag.bm25 import BM25RetrieverAssembler
from src.rag.crag.chunking import build_chunks
from src.rag.crag.encoders import DenseEncoder
from src.rag.crag.hybrid_retriever import HybridContextualRetriever
from src.rag.crag.precision_graph import PrecisionSpanWorkflow, PrecisionToolClient
from src.rag.crag.semantic_indexer import (
    DocumentSemanticTag,
    SemanticStructureDB,
    deterministic_fallback_tag,
)
from src.rag.crag.structure_db import ACRONYM_RE, FilingStructure, StructureCatalog
from src.rag.parsing import tokenize_korean_bigram
from src.service.documents.exceptions import (
    CustomDocumentLimitError,
    DocumentNotFoundError,
    DocumentOverlayError,
)
from src.service.documents.parser import normalize_newlines
from src.service.documents.retrievers import (
    CompiledOverlayDoc,
    OverlayBM25Assembler,
    OverlayCatalogView,
    OverlayHybridRetriever,
    OverlaySearchSnapshot,
    ResolvedDocumentMeta,
)
from src.service.documents.schemas import DocumentStatus
from src.service.documents.store import OverlayChunkRecord, OverlayDocRecord, OverlayDocumentStore

_CODE_RE = re.compile(r"(?:회사코드|종목코드|기업코드|법인코드)[*\s:：|]*(\d{6})(?!\d)")


def _utc_now_iso() -> str:
    """현재 UTC 시각을 ISO-8601 문자열로 반환한다."""
    return datetime.now(UTC).isoformat()


def _normalize_source_references(
    *,
    company: str,
    doc_type: str,
    existing_refs: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], ...]:
    """발행사·공시유형 변경 시 source_references 계약을 일관되게 정규화한다."""
    clean_company = company.strip()
    clean_doc_type = doc_type.strip()
    first_id = int(existing_refs[0].get("source_doc_id", 0)) if existing_refs else 0
    return (
        {
            "source_doc_id": first_id,
            "company": clean_company,
            "doc_type": clean_doc_type,
        },
    )


class _SingleDocSemanticView:
    """단일 Overlay 문서 청킹 시 _format_context_header에 전달할 경량 시맨틱 뷰."""

    def __init__(self, document_id: str, tag: DocumentSemanticTag) -> None:
        self.doc_tags: dict[str, DocumentSemanticTag] = {document_id: tag}
        self.table_summary_map: dict[tuple[str, int], str] = {
            (document_id, tt.table_id): tt.table_summary for tt in tag.table_tags
        }


class OverlayCorpusEngine:
    """Base 905건 불변 보호 + Overlay 단건 증분 재임베딩 + RLock·스냅샷 교체 통합 엔진."""

    def __init__(
        self,
        *,
        base_catalog: StructureCatalog,
        base_sem_db: SemanticStructureDB,
        base_hybrid: HybridContextualRetriever,
        base_bm25: BM25RetrieverAssembler,
        store: OverlayDocumentStore,
        rag_cfg: dict[str, Any],
        baseline: dict[str, Any],
        tool_client: PrecisionToolClient | None = None,
        max_custom_docs: int = 30,
    ) -> None:
        self.base_catalog = base_catalog
        self.base_sem_db = base_sem_db
        self.base_hybrid = base_hybrid
        self.base_bm25 = base_bm25
        self.store = store
        self.rag_cfg = rag_cfg
        self.baseline = baseline
        self.tool_client = tool_client
        self.max_custom_docs = int(max_custom_docs)

        self._lock = threading.RLock()
        self._base_docs_by_id: dict[str, dict[str, Any]] = {
            d["document_id"]: d for d in base_catalog.docs
        }
        # Base 문서의 종목코드·약어는 초기화 시 1회만 추출해 스냅샷 재구축 비용을 O(1)로 낮춘다.
        self._base_doc_codes: dict[str, frozenset[str]] = {
            d["document_id"]: frozenset(_CODE_RE.findall(d["text"])) for d in base_catalog.docs
        }
        self._base_doc_acronyms: dict[str, frozenset[str]] = {
            d["document_id"]: frozenset(ACRONYM_RE.findall(d["text"])) for d in base_catalog.docs
        }
        self._base_meta_by_id: dict[str, ResolvedDocumentMeta] = {}
        for doc, filing in zip(base_catalog.docs, base_catalog.filings, strict=True):
            did = doc["document_id"]
            tag = base_sem_db.doc_tags.get(did) or deterministic_fallback_tag(filing)
            self._base_meta_by_id[did] = ResolvedDocumentMeta(
                document_id=did,
                company=filing.company_label,
                doc_type=filing.doc_types_label,
                title=filing.title,
                text=filing.raw_text,
                status="published",
                version=1,
                updated_at=None,
                is_custom=False,
                is_modified=False,
                summary=tag.doc_summary,
                line_count=len(filing.raw_lines),
                source_references=tuple(dict(r) for r in (doc.get("source_references") or [])),
                filing=filing,
            )

        self._compiled_overlays: dict[str, CompiledOverlayDoc] = {}
        self._restore_from_store()
        self._snapshot: OverlaySearchSnapshot = self._build_snapshot_locked(
            corpus_rev=self.store.get_corpus_rev()
        )

    @property
    def snapshot(self) -> OverlaySearchSnapshot:
        """현재 활성화된 불변 검색 스냅샷을 락 없이 원자적으로 반환한다."""
        return self._snapshot

    @property
    def _dense_encoder(self) -> DenseEncoder | None:
        return self.base_hybrid.dense.encoder if self.base_hybrid.dense is not None else None

    @property
    def _expected_dense_dim(self) -> int:
        if self.base_hybrid.dense is None:
            return 0
        if self.base_hybrid.dense.vectors.ndim == 2:
            return int(self.base_hybrid.dense.vectors.shape[1])
        return int(self.rag_cfg.get("dense", {}).get("dimensions", 0))

    def _compile_overlay_doc(
        self,
        record: OverlayDocRecord,
        *,
        persisted_chunks: Sequence[OverlayChunkRecord] | None = None,
    ) -> tuple[CompiledOverlayDoc, bool]:
        """단일 Overlay 문서를 파싱·청킹·증분 임베딩·0ms 시맨틱 태깅한다.

        반환값의 두 번째 불리언은 영속 저장소의 청크/임베딩을 갱신해야 하는지 여부를 나타낸다.
        """
        corpus_doc = record.to_corpus_doc()
        filing = FilingStructure(corpus_doc)
        if record.title.strip():
            filing.title = record.title.strip()
        semantic_tag = deterministic_fallback_tag(filing)

        title_for_bm25 = filing.title
        indexed_text = f"{title_for_bm25}\n{record.text}" if title_for_bm25 else record.text
        bm25_tokens = tokenize_korean_bigram(indexed_text)
        bm25_tf = Counter(bm25_tokens)
        codes = frozenset(_CODE_RE.findall(record.text))
        acronyms = frozenset(ACRONYM_RE.findall(record.text))

        # withdrawn 문서는 검색 대상이 아니므로 임베딩 비용을 건너뛴다.
        if record.status == "withdrawn":
            compiled = CompiledOverlayDoc(
                record=record,
                corpus_doc=corpus_doc,
                filing=filing,
                semantic_tag=semantic_tag,
                chunk_records=tuple(persisted_chunks or ()),
                chunk_vectors=None,
                bm25_tf=bm25_tf,
                bm25_len=len(bm25_tokens),
                codes=codes,
                acronyms=acronyms,
            )
            return compiled, False

        encoder = self._dense_encoder
        expected_dim = self._expected_dense_dim

        # 재기동 복원 경로: 저장된 청크와 임베딩 차원이 일치하면 재임베딩을 100% 생략한다.
        if persisted_chunks:
            if encoder is None or expected_dim <= 0:
                compiled = CompiledOverlayDoc(
                    record=record,
                    corpus_doc=corpus_doc,
                    filing=filing,
                    semantic_tag=semantic_tag,
                    chunk_records=tuple(persisted_chunks),
                    chunk_vectors=None,
                    bm25_tf=bm25_tf,
                    bm25_len=len(bm25_tokens),
                    codes=codes,
                    acronyms=acronyms,
                )
                return compiled, False

            expected_bytes = expected_dim * 4
            blobs_valid = all(
                ch.embedding_blob is not None
                and ch.embedding_dim == expected_dim
                and len(ch.embedding_blob) == expected_bytes
                for ch in persisted_chunks
            )
            if blobs_valid:
                vectors = np.vstack(
                    [
                        np.frombuffer(ch.embedding_blob, dtype=np.float32).copy()  # type: ignore[arg-type]
                        for ch in persisted_chunks
                    ]
                ).astype(np.float32, copy=False)
                compiled = CompiledOverlayDoc(
                    record=record,
                    corpus_doc=corpus_doc,
                    filing=filing,
                    semantic_tag=semantic_tag,
                    chunk_records=tuple(persisted_chunks),
                    chunk_vectors=vectors,
                    bm25_tf=bm25_tf,
                    bm25_len=len(bm25_tokens),
                    codes=codes,
                    acronyms=acronyms,
                )
                return compiled, False

        # 단건 증분 청킹 및 상주 인코더 임베딩 수행
        single_sem_view = _SingleDocSemanticView(record.logical_doc_id, semantic_tag)
        built_chunks = build_chunks(
            [filing],
            strategy=self.base_hybrid.chunk_strategy,
            cfg=self.rag_cfg.get("chunking", {}),
            sem_db=single_sem_view,
        )

        chunk_vectors: np.ndarray | None = None
        if encoder is not None and built_chunks:
            raw_vecs = encoder.encode_passages([c.contextual_text for c in built_chunks])
            arr = np.asarray(raw_vecs, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            chunk_vectors = arr

        chunk_records: list[OverlayChunkRecord] = []
        for idx, ch in enumerate(built_chunks):
            if chunk_vectors is not None and idx < len(chunk_vectors):
                vec = np.asarray(chunk_vectors[idx], dtype=np.float32)
                blob: bytes | None = vec.tobytes()
                dim = int(vec.shape[0])
            else:
                blob = None
                dim = 0
            chunk_records.append(
                OverlayChunkRecord(
                    logical_doc_id=record.logical_doc_id,
                    chunk_idx=idx,
                    kind=ch.kind,
                    start_line=ch.start_line,
                    end_line=ch.end_line,
                    anchor_line=ch.anchor_line,
                    section_id=ch.section_id,
                    table_id=ch.table_id,
                    contextual_text=ch.contextual_text,
                    embedding_blob=blob,
                    embedding_dim=dim,
                )
            )

        compiled = CompiledOverlayDoc(
            record=record,
            corpus_doc=corpus_doc,
            filing=filing,
            semantic_tag=semantic_tag,
            chunk_records=tuple(chunk_records),
            chunk_vectors=chunk_vectors,
            bm25_tf=bm25_tf,
            bm25_len=len(bm25_tokens),
            codes=codes,
            acronyms=acronyms,
        )
        return compiled, True

    def _restore_from_store(self) -> None:
        """서버 재기동 시 SQLite에 영속화된 Overlay 문서와 임베딩 BLOB을 무손실 복원한다."""
        all_docs = self.store.list_docs()
        if not all_docs:
            return
        all_chunks = self.store.load_all_chunks()
        for record in all_docs:
            persisted = all_chunks.get(record.logical_doc_id, [])
            compiled, needs_chunk_sync = self._compile_overlay_doc(
                record,
                persisted_chunks=persisted,
            )
            self._compiled_overlays[record.logical_doc_id] = compiled
            if needs_chunk_sync:
                # 임베딩 차원 불일치 또는 누락으로 재임베딩된 경우 새 BLOB만 영속 동기화한다.
                self.store.replace_chunks(record.logical_doc_id, compiled.chunk_records)

    def _build_snapshot_locked(self, *, corpus_rev: int) -> OverlaySearchSnapshot:
        """현재 Base + Overlay 상태로 불변 OverlaySearchSnapshot을 구성한다."""
        masked_base_ids = frozenset(
            did for did in self._compiled_overlays if did in self._base_docs_by_id
        )
        masked_base_indices = frozenset(self.base_catalog.doc_pos[did] for did in masked_base_ids)

        active_docs: list[dict[str, Any]] = []
        active_filings: list[FilingStructure] = []
        merged_tags: dict[str, tuple[DocumentSemanticTag, str]] = {}
        doc_codes: dict[str, frozenset[str]] = {}
        doc_acronyms: dict[str, frozenset[str]] = {}
        all_docs_by_id: dict[str, ResolvedDocumentMeta] = {}

        for doc, filing in zip(self.base_catalog.docs, self.base_catalog.filings, strict=True):
            did = doc["document_id"]
            if did in masked_base_ids:
                continue
            active_docs.append(doc)
            active_filings.append(filing)
            base_tag = self.base_sem_db.tags_by_doc.get(did)
            if base_tag is not None:
                merged_tags[did] = base_tag
            else:
                merged_tags[did] = (deterministic_fallback_tag(filing), "fallback")
            doc_codes[did] = self._base_doc_codes[did]
            doc_acronyms[did] = self._base_doc_acronyms[did]
            all_docs_by_id[did] = self._base_meta_by_id[did]

        compiled_list = [self._compiled_overlays[did] for did in sorted(self._compiled_overlays)]
        custom_count = 0
        modified_base_count = 0
        withdrawn_count = 0

        for compiled in compiled_list:
            rec = compiled.record
            did = rec.logical_doc_id
            if rec.is_custom:
                custom_count += 1
            else:
                modified_base_count += 1
            if rec.status == "withdrawn":
                withdrawn_count += 1
            else:
                active_docs.append(compiled.corpus_doc)
                active_filings.append(compiled.filing)
                merged_tags[did] = (compiled.semantic_tag, "fallback")
                doc_codes[did] = compiled.codes
                doc_acronyms[did] = compiled.acronyms

            all_docs_by_id[did] = ResolvedDocumentMeta(
                document_id=did,
                company=rec.company,
                doc_type=rec.doc_type,
                title=compiled.filing.title,
                text=rec.text,
                status=rec.status,
                version=rec.version,
                updated_at=rec.updated_at,
                is_custom=rec.is_custom,
                is_modified=not rec.is_custom,
                summary=compiled.semantic_tag.doc_summary,
                line_count=len(compiled.filing.raw_lines),
                source_references=rec.source_references,
                filing=compiled.filing,
            )

        catalog_view = OverlayCatalogView(
            docs=active_docs,
            filings=active_filings,
            doc_codes=doc_codes,
            doc_acronyms=doc_acronyms,
        )
        sem_db_view = SemanticStructureDB(
            catalog_view,  # type: ignore[arg-type]
            merged_tags,
            db_path=None,
        )
        hybrid_view = OverlayHybridRetriever(
            base_retriever=self.base_hybrid,
            catalog=catalog_view,
            masked_base_indices=masked_base_indices,
            compiled_overlay_docs=compiled_list,
        )
        bm25_view: BM25RetrieverAssembler | OverlayBM25Assembler = (
            self.base_bm25
            if not compiled_list
            else OverlayBM25Assembler(
                base_bm25=self.base_bm25,
                masked_base_ids=masked_base_ids,
                compiled_overlay_docs=compiled_list,
                baseline=self.baseline,
            )
        )
        workflow_view = (
            PrecisionSpanWorkflow(
                sem_db_view,
                hybrid_view,  # type: ignore[arg-type]
                self.rag_cfg,
                tool_client=self.tool_client,
                corpus_rev=corpus_rev,
            )
            if self.tool_client is not None
            else None
        )

        return OverlaySearchSnapshot(
            corpus_rev=corpus_rev,
            catalog=catalog_view,
            sem_db=sem_db_view,
            hybrid_retriever=hybrid_view,
            bm25_assembler=bm25_view,
            workflow=workflow_view,
            active_doc_ids=frozenset(d["document_id"] for d in active_docs),
            all_docs_by_id=all_docs_by_id,
            base_doc_count=len(self.base_catalog.docs),
            custom_doc_count=custom_count,
            modified_base_count=modified_base_count,
            withdrawn_count=withdrawn_count,
        )

    def create_document(
        self,
        *,
        company: str,
        doc_type: str,
        title: str,
        text: str,
        status: DocumentStatus = "published",
        document_id: str | None = None,
    ) -> tuple[ResolvedDocumentMeta, OverlaySearchSnapshot]:
        """신규 공시 문서를 단건 증분 색인·저장하고 스냅샷을 원자적으로 교체한다."""
        clean_company = (company or "").strip()
        clean_doc_type = (doc_type or "").strip()
        clean_title = (title or "").strip()
        clean_text = normalize_newlines(text or "").strip()
        if not clean_company:
            raise DocumentOverlayError("발행사명(company)은 필수입니다.")
        if not clean_doc_type:
            raise DocumentOverlayError("공시 유형(doc_type)은 필수입니다.")
        if not clean_title:
            raise DocumentOverlayError("문서 제목(title)은 필수입니다.")
        if not clean_text:
            raise DocumentOverlayError("문서 본문(text)은 비어 있을 수 없습니다.")

        with self._lock:
            current_custom = self.store.count_custom_docs()
            if current_custom >= self.max_custom_docs:
                raise CustomDocumentLimitError(
                    f"신규 공시 문서 등록 상한({self.max_custom_docs}건)에 도달했습니다."
                )

            if document_id is not None:
                logical_id = document_id.strip()
                if not logical_id:
                    raise DocumentOverlayError("document_id가 비어 있습니다.")
                if logical_id in self._base_docs_by_id or logical_id in self._compiled_overlays:
                    raise DocumentOverlayError(f"이미 존재하는 document_id입니다: {logical_id}")
            else:
                logical_id = f"custom-{uuid.uuid4().hex[:16]}"

            record = OverlayDocRecord(
                logical_doc_id=logical_id,
                is_custom=True,
                status=status,
                company=clean_company,
                doc_type=clean_doc_type,
                title=clean_title,
                text=clean_text,
                content_hash=text_hash(clean_text),
                version=1,
                updated_at=_utc_now_iso(),
                source_references=_normalize_source_references(
                    company=clean_company,
                    doc_type=clean_doc_type,
                ),
            )
            compiled, _ = self._compile_overlay_doc(record)
            new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
            self._compiled_overlays[logical_id] = compiled
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot.all_docs_by_id[logical_id], new_snapshot

    def update_document(
        self,
        document_id: str,
        *,
        company: str | None = None,
        doc_type: str | None = None,
        title: str | None = None,
        text: str | None = None,
        status: DocumentStatus | None = None,
    ) -> tuple[ResolvedDocumentMeta, OverlaySearchSnapshot]:
        """기존 Base(logical_doc_id 유지) 또는 Custom 문서를 단건 증분 수정·재임베딩한다."""
        with self._lock:
            existing_overlay = self._compiled_overlays.get(document_id)
            base_meta = self._base_meta_by_id.get(document_id)
            if existing_overlay is None and base_meta is None:
                raise DocumentNotFoundError(f"문서를 찾을 수 없습니다: {document_id}")

            if existing_overlay is not None:
                prev = existing_overlay.record
                is_custom = prev.is_custom
                next_company = (company if company is not None else prev.company).strip()
                next_doc_type = (doc_type if doc_type is not None else prev.doc_type).strip()
                next_title = (title if title is not None else prev.title).strip()
                next_text = normalize_newlines(text if text is not None else prev.text).strip()
                next_status: DocumentStatus = status if status is not None else prev.status
                next_version = prev.version + 1
                prev_refs = prev.source_references
            else:
                assert base_meta is not None
                is_custom = False
                next_company = (company if company is not None else base_meta.company).strip()
                next_doc_type = (doc_type if doc_type is not None else base_meta.doc_type).strip()
                next_title = (title if title is not None else base_meta.title).strip()
                next_text = normalize_newlines(text if text is not None else base_meta.text).strip()
                next_status = status if status is not None else base_meta.status
                next_version = base_meta.version + 1
                prev_refs = base_meta.source_references

            if not next_company:
                raise DocumentOverlayError("발행사명(company)은 비어 있을 수 없습니다.")
            if not next_doc_type:
                raise DocumentOverlayError("공시 유형(doc_type)은 비어 있을 수 없습니다.")
            if not next_title:
                raise DocumentOverlayError("문서 제목(title)은 비어 있을 수 없습니다.")
            if not next_text:
                raise DocumentOverlayError("문서 본문(text)은 비어 있을 수 없습니다.")

            if company is None and doc_type is None and prev_refs:
                next_refs = prev_refs
            else:
                next_refs = _normalize_source_references(
                    company=next_company,
                    doc_type=next_doc_type,
                    existing_refs=prev_refs,
                )

            record = OverlayDocRecord(
                logical_doc_id=document_id,
                is_custom=is_custom,
                status=next_status,
                company=next_company,
                doc_type=next_doc_type,
                title=next_title,
                text=next_text,
                content_hash=text_hash(next_text),
                version=next_version,
                updated_at=_utc_now_iso(),
                source_references=next_refs,
            )
            compiled, _ = self._compile_overlay_doc(record)
            new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
            self._compiled_overlays[document_id] = compiled
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot.all_docs_by_id[document_id], new_snapshot

    def set_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
    ) -> tuple[ResolvedDocumentMeta, OverlaySearchSnapshot]:
        """문서 게시/사용 중단 상태('published'|'withdrawn')를 즉시 전환한다."""
        if status not in {"published", "withdrawn"}:
            raise DocumentOverlayError(f"지원하지 않는 문서 상태입니다: {status}")

        with self._lock:
            existing_overlay = self._compiled_overlays.get(document_id)
            base_meta = self._base_meta_by_id.get(document_id)
            if existing_overlay is None and base_meta is None:
                raise DocumentNotFoundError(f"문서를 찾을 수 없습니다: {document_id}")

            if existing_overlay is not None:
                prev = existing_overlay.record
                record = OverlayDocRecord(
                    logical_doc_id=document_id,
                    is_custom=prev.is_custom,
                    status=status,
                    company=prev.company,
                    doc_type=prev.doc_type,
                    title=prev.title,
                    text=prev.text,
                    content_hash=prev.content_hash,
                    version=prev.version + 1,
                    updated_at=_utc_now_iso(),
                    source_references=prev.source_references,
                )
                compiled, _ = self._compile_overlay_doc(
                    record,
                    persisted_chunks=existing_overlay.chunk_records,
                )
                new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
                self._compiled_overlays[document_id] = compiled
            else:
                assert base_meta is not None
                if status == "published":
                    # 미수정 기본 공시에 대한 published 요청은 무손실 멱등 반환한다.
                    return base_meta, self._snapshot
                record = OverlayDocRecord(
                    logical_doc_id=document_id,
                    is_custom=False,
                    status="withdrawn",
                    company=base_meta.company,
                    doc_type=base_meta.doc_type,
                    title=base_meta.title,
                    text=base_meta.text,
                    content_hash=text_hash(base_meta.text),
                    version=base_meta.version + 1,
                    updated_at=_utc_now_iso(),
                    source_references=base_meta.source_references,
                )
                compiled, _ = self._compile_overlay_doc(record)
                new_rev = self.store.upsert_doc(record, compiled.chunk_records, bump_rev=True)
                self._compiled_overlays[document_id] = compiled

            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot.all_docs_by_id[document_id], new_snapshot

    def delete_or_restore_document(
        self,
        document_id: str,
    ) -> tuple[Literal["deleted", "restored"], OverlaySearchSnapshot]:
        """신규 문서는 영구 삭제하고, 수정/중단된 원본 문서는 기본 공시로 복원한다."""
        with self._lock:
            existing_overlay = self._compiled_overlays.get(document_id)
            in_base = document_id in self._base_docs_by_id
            if existing_overlay is None:
                if in_base:
                    raise DocumentOverlayError("수정되지 않은 기본 공시 원본은 삭제할 수 없습니다.")
                raise DocumentNotFoundError(f"문서를 찾을 수 없습니다: {document_id}")

            action: Literal["deleted", "restored"] = (
                "deleted" if existing_overlay.record.is_custom else "restored"
            )
            _, new_rev = self.store.delete_doc(document_id)
            self._compiled_overlays.pop(document_id, None)
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return action, new_snapshot

    def reset_all(self) -> OverlaySearchSnapshot:
        """모든 Overlay 변경분을 초기화해 Base 코퍼스 상태로 원복한다."""
        with self._lock:
            new_rev = self.store.reset_all()
            self._compiled_overlays.clear()
            new_snapshot = self._build_snapshot_locked(corpus_rev=new_rev)
            self._snapshot = new_snapshot
            return new_snapshot


__all__ = [
    "OverlayCorpusEngine",
]
