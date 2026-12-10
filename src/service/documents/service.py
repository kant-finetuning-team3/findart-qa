"""공시 문서 카탈로그 조회·증분 CRUD·파일 파싱·발행사 집계 도메인 서비스 모듈."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from typing import Literal

from src.rag.crag.structure_db import StructureCatalog
from src.service.config import ServiceSettings
from src.service.documents.engine import OverlayCorpusEngine
from src.service.documents.parser import (
    parse_uploaded_document as parse_uploaded_document_bytes,
)
from src.service.documents.retrievers import (
    OverlayCatalogView,
    OverlaySearchSnapshot,
    ResolvedDocumentMeta,
)
from src.service.documents.schemas import (
    CompaniesResponse,
    CompanySummary,
    DocumentCatalogItem,
    DocumentCatalogResponse,
    DocumentCreateRequest,
    DocumentIndexMeta,
    DocumentMutationResponse,
    DocumentOutlineItem,
    DocumentParseResponse,
    DocumentResponse,
    DocumentStatus,
    DocumentUpdateRequest,
)


class DocumentService:
    """공시 카탈로그 필터·정렬·페이지네이션, 증분 CRUD 오프로딩, 파일 파싱 및 발행사 집계 서비스."""

    def __init__(
        self,
        settings: ServiceSettings,
        *,
        overlay_engine: OverlayCorpusEngine | None = None,
        engine_provider: Callable[[], OverlayCorpusEngine | None] | None = None,
        catalog_provider: Callable[[], StructureCatalog | OverlayCatalogView | None] | None = None,
        on_snapshot_updated: Callable[[OverlaySearchSnapshot], None] | None = None,
    ) -> None:
        self.settings = settings
        self._overlay_engine = overlay_engine
        self._engine_provider = engine_provider
        self._catalog_provider = catalog_provider
        self._on_snapshot_updated = on_snapshot_updated

    def _get_overlay_engine(self) -> OverlayCorpusEngine | None:
        """현재 활성 OverlayCorpusEngine 인스턴스를 반환한다."""
        if self._engine_provider is not None:
            return self._engine_provider()
        return self._overlay_engine

    def _require_overlay_engine(self) -> OverlayCorpusEngine:
        """초기화된 OverlayCorpusEngine 인스턴스를 반환하고 미준비 시 RuntimeError를 발생시킨다."""
        engine = self._get_overlay_engine()
        if engine is None:
            raise RuntimeError("OverlayCorpusEngine이 아직 초기화되지 않았습니다.")
        return engine

    def _get_fallback_catalog(self) -> StructureCatalog | OverlayCatalogView | None:
        """Overlay 엔진 미초기화 시 폴백 조회용 카탈로그 뷰를 반환한다."""
        if self._catalog_provider is not None:
            return self._catalog_provider()
        return None

    def _notify_snapshot_updated(self, snapshot: OverlaySearchSnapshot) -> None:
        """문서 변경으로 새 스냅샷이 생성되면 등록된 동기화 콜백에 전파한다."""
        if self._on_snapshot_updated is not None:
            self._on_snapshot_updated(snapshot)

    def build_index_meta(self, snapshot: OverlaySearchSnapshot) -> DocumentIndexMeta:
        """현재 OverlaySearchSnapshot 기준 코퍼스 통계 및 corpus_rev 메타데이터를 구성한다."""
        latest_updated = max(
            (m.updated_at for m in snapshot.all_docs_by_id.values() if m.updated_at),
            default=None,
        )
        return DocumentIndexMeta(
            corpus_rev=snapshot.corpus_rev,
            total_docs=len(snapshot.all_docs_by_id),
            published_docs=len(snapshot.active_doc_ids),
            withdrawn_docs=snapshot.withdrawn_count,
            base_docs=snapshot.base_doc_count,
            custom_docs=snapshot.custom_doc_count,
            modified_base_docs=snapshot.modified_base_count,
            max_custom_docs=self.settings.documents.max_custom_docs,
            last_updated_at=latest_updated,
        )

    @staticmethod
    def meta_to_document_response(meta: ResolvedDocumentMeta) -> DocumentResponse:
        """ResolvedDocumentMeta를 확장된 단건 공시 원문 DocumentResponse로 변환한다."""
        outline = [
            DocumentOutlineItem(
                section_id=sec.section_id,
                title=sec.title,
                level=sec.level,
                start_line=sec.start_line + 1,
                end_line=sec.end_line,
            )
            for sec in meta.filing.sections
        ]
        return DocumentResponse(
            document_id=meta.document_id,
            company=meta.company,
            doc_type=meta.doc_type,
            title=meta.title,
            text=meta.text,
            line_count=meta.line_count,
            outline=outline,
            source_references=[dict(ref) for ref in meta.source_references],
            status=meta.status,
            version=meta.version,
            updated_at=meta.updated_at,
            is_custom=meta.is_custom,
            is_modified=meta.is_modified,
            summary=meta.summary,
        )

    @staticmethod
    def meta_to_catalog_item(meta: ResolvedDocumentMeta) -> DocumentCatalogItem:
        """ResolvedDocumentMeta를 목록 조회용 경량 DocumentCatalogItem으로 변환한다."""
        sections = [sec.title.strip() for sec in meta.filing.sections if sec.title.strip()]
        return DocumentCatalogItem(
            document_id=meta.document_id,
            company=meta.company,
            doc_type=meta.doc_type,
            title=meta.title,
            status=meta.status,
            version=meta.version,
            updated_at=meta.updated_at,
            is_custom=meta.is_custom,
            is_modified=meta.is_modified,
            summary=meta.summary,
            line_count=meta.line_count,
            section_count=len(meta.filing.sections),
            sections=sections[:12],
        )

    def list_documents(
        self,
        *,
        company: str | None = None,
        doc_type: str | None = None,
        q: str | None = None,
        status: DocumentStatus | Literal["all"] | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> DocumentCatalogResponse:
        """발행사·공시유형·키워드·상태 필터와 페이지네이션으로 공시 문서 목록을 조회한다."""
        engine = self._require_overlay_engine()
        snapshot = engine.snapshot
        effective_status: Literal["published", "withdrawn", "all"] = status or "published"

        # 필터 드롭다운 선택지는 상태 범위 내 전체 공시 기준으로 집계한다.
        status_pool: list[ResolvedDocumentMeta] = []
        companies_set: set[str] = set()
        doc_types_set: set[str] = set()
        for meta in snapshot.all_docs_by_id.values():
            if effective_status != "all" and meta.status != effective_status:
                continue
            status_pool.append(meta)
            if meta.company:
                companies_set.add(meta.company)
            if meta.doc_type:
                doc_types_set.add(meta.doc_type)
            for ref in meta.source_references:
                ref_comp = str(ref.get("company", "")).strip()
                ref_dt = str(ref.get("doc_type", "")).strip()
                if ref_comp:
                    companies_set.add(ref_comp)
                if ref_dt:
                    doc_types_set.add(ref_dt)

        clean_company = (company or "").strip().lower()
        clean_doc_type = (doc_type or "").strip().lower()
        query_terms = [tok.lower() for tok in (q or "").split() if tok.strip()]

        filtered: list[ResolvedDocumentMeta] = []
        for meta in status_pool:
            if clean_company:
                comp_candidates = {meta.company.lower()}
                for ref in meta.source_references:
                    rc = str(ref.get("company", "")).strip().lower()
                    if rc:
                        comp_candidates.add(rc)
                if clean_company not in comp_candidates:
                    continue

            if clean_doc_type:
                dt_candidates = {meta.doc_type.lower()}
                for ref in meta.source_references:
                    rd = str(ref.get("doc_type", "")).strip().lower()
                    if rd:
                        dt_candidates.add(rd)
                if clean_doc_type not in dt_candidates:
                    continue

            if query_terms:
                haystack = "\n".join(
                    (
                        meta.document_id,
                        meta.company,
                        meta.doc_type,
                        meta.title,
                        meta.summary,
                        meta.text,
                    )
                ).lower()
                if not all(term in haystack for term in query_terms):
                    continue

            filtered.append(meta)

        # 신규·수정 Overlay 문서를 최신순으로 상단에 배치하고, 미수정 Base 공시는 발행사·유형·제목순으로 정렬한다.
        overlay_docs = [m for m in filtered if m.is_custom or m.is_modified]
        base_docs = [m for m in filtered if not (m.is_custom or m.is_modified)]
        overlay_docs.sort(
            key=lambda m: (m.updated_at or "", m.document_id),
            reverse=True,
        )
        base_docs.sort(key=lambda m: (m.company, m.doc_type, m.title, m.document_id))
        ordered = overlay_docs + base_docs

        safe_offset = max(0, int(offset))
        safe_limit = max(1, min(100, int(limit)))
        page = ordered[safe_offset : safe_offset + safe_limit]

        return DocumentCatalogResponse(
            items=[self.meta_to_catalog_item(m) for m in page],
            total=len(ordered),
            offset=safe_offset,
            limit=safe_limit,
            companies=sorted(companies_set),
            doc_types=sorted(doc_types_set),
            index_meta=self.build_index_meta(snapshot),
            write_enabled=self.settings.documents.write_enabled,
            auth_required=self.settings.pin_required,
        )

    def get_document(self, document_id: str) -> DocumentResponse | None:
        """Overlay 본문·메타를 반영한 단건 공시 원문을 조회한다(withdrawn 상태도 열람 가능)."""
        engine = self._get_overlay_engine()
        if engine is not None:
            meta = engine.snapshot.all_docs_by_id.get(document_id)
            if meta is None:
                return None
            return self.meta_to_document_response(meta)
        catalog = self._get_fallback_catalog()
        if catalog is None:
            return None
        filing = catalog.filings_by_id.get(document_id)
        if filing is None:
            return None
        doc_raw = next(
            (d for d in catalog.docs if d["document_id"] == document_id),
            None,
        )
        outline = [
            DocumentOutlineItem(
                section_id=sec.section_id,
                title=sec.title,
                level=sec.level,
                start_line=sec.start_line + 1,
                end_line=sec.end_line,
            )
            for sec in filing.sections
        ]
        return DocumentResponse(
            document_id=filing.document_id,
            company=filing.company_label,
            doc_type=filing.doc_types_label,
            title=filing.title,
            text=filing.raw_text,
            line_count=len(filing.raw_lines),
            outline=outline,
            source_references=list((doc_raw or {}).get("source_references") or []),
        )

    def list_companies(self) -> CompaniesResponse:
        """현재 활성(published) 공시 문서 기준으로 발행사별 공시 건수 및 공시유형 요약을 집계한다."""
        engine = self._get_overlay_engine()
        active_catalog = (
            engine.snapshot.catalog if engine is not None else self._get_fallback_catalog()
        )
        if active_catalog is None:
            return CompaniesResponse(total_companies=0, total_documents=0, companies=[])
        doc_sets: dict[str, set[str]] = defaultdict(set)
        type_sets: dict[str, set[str]] = defaultdict(set)
        for doc in active_catalog.docs:
            did = doc["document_id"]
            for ref in doc.get("source_references") or []:
                comp = str(ref.get("company", "")).strip()
                dt = str(ref.get("doc_type", "")).strip()
                if comp:
                    doc_sets[comp].add(did)
                    if dt:
                        type_sets[comp].add(dt)
        summaries = [
            CompanySummary(
                company=comp,
                doc_count=len(doc_sets[comp]),
                doc_types=sorted(type_sets[comp]),
            )
            for comp in sorted(doc_sets)
        ]
        return CompaniesResponse(
            total_companies=len(summaries),
            total_documents=len(active_catalog.docs),
            companies=summaries,
        )

    def _create_document_sync(self, payload: DocumentCreateRequest) -> DocumentMutationResponse:
        """신규 공시 문서 단건 증분 색인·저장을 동기 실행한다."""
        engine = self._require_overlay_engine()
        meta, new_snapshot = engine.create_document(
            company=payload.company,
            doc_type=payload.doc_type,
            title=payload.title,
            text=payload.text,
            status=payload.status,
            document_id=payload.document_id,
        )
        self._notify_snapshot_updated(new_snapshot)
        return DocumentMutationResponse(
            action="created",
            document_id=meta.document_id,
            document=self.meta_to_document_response(meta),
            index_meta=self.build_index_meta(new_snapshot),
            message="신규 공시 문서를 등록하고 검색 인덱스에 반영했습니다.",
        )

    async def create_document(self, payload: DocumentCreateRequest) -> DocumentMutationResponse:
        """신규 공시 문서 단건 증분 임베딩·저장을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._create_document_sync, payload)

    def _update_document_sync(
        self,
        document_id: str,
        payload: DocumentUpdateRequest,
    ) -> DocumentMutationResponse:
        """기존 Base(ID 유지) 또는 신규 공시 문서 수정 및 단건 재임베딩을 동기 실행한다."""
        engine = self._require_overlay_engine()
        meta, new_snapshot = engine.update_document(
            document_id,
            company=payload.company,
            doc_type=payload.doc_type,
            title=payload.title,
            text=payload.text,
            status=payload.status,
        )
        self._notify_snapshot_updated(new_snapshot)
        return DocumentMutationResponse(
            action="updated",
            document_id=meta.document_id,
            document=self.meta_to_document_response(meta),
            index_meta=self.build_index_meta(new_snapshot),
            message="공시 문서를 수정하고 검색 인덱스에 즉시 반영했습니다.",
        )

    async def update_document(
        self,
        document_id: str,
        payload: DocumentUpdateRequest,
    ) -> DocumentMutationResponse:
        """공시 문서 수정·단건 재임베딩을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._update_document_sync, document_id, payload)

    def _set_document_status_sync(
        self,
        document_id: str,
        status: DocumentStatus,
    ) -> DocumentMutationResponse:
        """문서 게시/사용 중단 상태 전환을 동기 실행한다."""
        engine = self._require_overlay_engine()
        meta, new_snapshot = engine.set_document_status(document_id, status)
        self._notify_snapshot_updated(new_snapshot)
        message = (
            "공시 문서를 다시 게시 상태로 전환했습니다."
            if status == "published"
            else "공시 문서를 사용 중단 처리해 검색 대상에서 제외했습니다."
        )
        return DocumentMutationResponse(
            action="status_changed",
            document_id=meta.document_id,
            document=self.meta_to_document_response(meta),
            index_meta=self.build_index_meta(new_snapshot),
            message=message,
        )

    async def set_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
    ) -> DocumentMutationResponse:
        """문서 게시/사용 중단 상태 전환을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._set_document_status_sync, document_id, status)

    def _delete_or_restore_document_sync(self, document_id: str) -> DocumentMutationResponse:
        """신규 문서는 영구 삭제하고, 수정·중단된 기본 공시는 원본으로 복원한다."""
        engine = self._require_overlay_engine()
        action, new_snapshot = engine.delete_or_restore_document(document_id)
        self._notify_snapshot_updated(new_snapshot)
        restored_doc: DocumentResponse | None = None
        if action == "restored":
            restored_meta = new_snapshot.all_docs_by_id.get(document_id)
            if restored_meta is not None:
                restored_doc = self.meta_to_document_response(restored_meta)
        message = (
            "신규 공시 문서를 삭제했습니다."
            if action == "deleted"
            else "기본 공시 원본 상태로 복원했습니다."
        )
        return DocumentMutationResponse(
            action=action,
            document_id=document_id,
            document=restored_doc,
            index_meta=self.build_index_meta(new_snapshot),
            message=message,
        )

    async def delete_or_restore_document(self, document_id: str) -> DocumentMutationResponse:
        """단건 문서 삭제 또는 기본 공시 원본 복원을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._delete_or_restore_document_sync, document_id)

    def _reset_documents_sync(self) -> DocumentMutationResponse:
        """모든 Overlay 변경 내역을 초기화하고 Base 코퍼스 상태로 원복한다."""
        engine = self._require_overlay_engine()
        new_snapshot = engine.reset_all()
        self._notify_snapshot_updated(new_snapshot)
        return DocumentMutationResponse(
            action="reset",
            document_id=None,
            document=None,
            index_meta=self.build_index_meta(new_snapshot),
            message="모든 변경 내역을 초기화하고 기본 공시로 복원했습니다.",
        )

    async def reset_documents(self) -> DocumentMutationResponse:
        """전체 Overlay 초기화·기본 공시 복원을 스레드 풀에서 비동기 실행한다."""
        return await asyncio.to_thread(self._reset_documents_sync)

    async def parse_uploaded_document(
        self,
        filename: str,
        raw_bytes: bytes,
    ) -> DocumentParseResponse:
        """업로드된 .md/.txt/.pdf 파일 파싱을 스레드 풀에서 비동기 실행한다."""
        parsed = await asyncio.to_thread(
            parse_uploaded_document_bytes,
            filename,
            raw_bytes,
            self.settings.documents.max_upload_bytes,
            self.settings.documents.max_pdf_pages,
        )
        return DocumentParseResponse(
            filename=parsed.filename,
            format=parsed.format,
            suggested_title=parsed.suggested_title,
            text=parsed.text,
            char_count=parsed.char_count,
            line_count=parsed.line_count,
            page_count=parsed.page_count,
            byte_size=len(raw_bytes),
        )


__all__ = [
    "DocumentService",
]
