"""공시 발췌 라인 스팬 추론, 비연속 구간 분리, 단독 구조 헤더 차단 및 SourceCitation 조립 모듈."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.rag.crag.structure_db import FilingStructure, StructureCatalog, is_table_divider
from src.rag.parsing import is_heading_line, is_unit_line
from src.service.chat.schemas import SourceCitation
from src.service.documents.retrievers import OverlayCatalogView


def infer_line_span(filing: FilingStructure, excerpt: str) -> list[int]:
    """발췌 문자열의 첫·마지막 비공백 줄을 원문에서 찾아 1-based [start, end] 범위를 계산한다."""
    excerpt_lines = [ln.strip() for ln in excerpt.splitlines() if ln.strip()]
    if not excerpt_lines or not filing.raw_lines:
        return []
    first_target = excerpt_lines[0]
    last_target = excerpt_lines[-1]
    start_line: int | None = None
    end_line: int | None = None
    for idx, raw_line in enumerate(filing.raw_lines, 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if start_line is None and stripped == first_target:
            start_line = idx
        if stripped == last_target:
            end_line = idx
    if start_line is not None and end_line is not None and end_line >= start_line:
        return [start_line, end_line]
    if start_line is not None:
        return [start_line, start_line]
    return [1, min(len(filing.raw_lines), max(1, len(excerpt_lines)))]


def split_contiguous_line_spans(
    full_lines: Sequence[int],
    max_gap: int = 5,
) -> list[tuple[int, int]]:
    """정렬된 1-based 줄 번호 목록에서 인접 간격이 max_gap 초과인 비연속 구간을 분리한다."""
    ordered = sorted({int(line) for line in full_lines if int(line) >= 1})
    if not ordered:
        return []
    spans: list[tuple[int, int]] = []
    start = ordered[0]
    prev = ordered[0]
    for line in ordered[1:]:
        if line - prev > max_gap:
            spans.append((start, prev))
            start = line
        prev = line
    spans.append((start, prev))
    return spans


def collect_structural_line_indices(filing: FilingStructure) -> set[int]:
    """공시 원문에서 소제목 시작·조상 헤더·단위·기준줄·표 머리글에 해당하는 0-based 줄 집합을 수집한다."""
    structural: set[int] = set()
    for sec in filing.sections:
        if sec.title.strip() not in {"본문", "서문"}:
            structural.add(sec.start_line)
    for ancestors in filing.line_section_ancestors:
        structural.update(ancestors)
    structural.update(filing.doc_unit_lines)
    structural.update(filing.scope_lines)
    for tbl in filing.tables:
        structural.update(tbl.header_lines)
    return structural


def is_structural_only_span(
    filing: FilingStructure,
    start_line: int,
    end_line: int,
    *,
    structural_lines: set[int],
) -> bool:
    """1-based [start_line, end_line] 구간이 순수 구조 헤더·단위·기준줄·표 구분선만으로 이루어졌는지 판별한다."""
    s_idx = max(0, int(start_line) - 1)
    e_idx = min(len(filing.raw_lines), int(end_line))
    if s_idx >= e_idx:
        return True
    for idx in range(s_idx, e_idx):
        raw = filing.raw_lines[idx]
        stripped = raw.strip()
        if not stripped:
            continue
        if (
            idx in structural_lines
            or is_heading_line(stripped)
            or is_unit_line(stripped)
            or is_table_divider(raw)
        ):
            continue
        return False
    return True


def extract_span_excerpt(
    filing: FilingStructure | None,
    start_line: int,
    end_line: int,
    *,
    fallback_excerpt: str = "",
) -> str:
    """공시 원문에서 1-based [start_line, end_line] 구간의 순수 발췌 문자열을 추출한다."""
    if filing is None or not filing.raw_lines:
        return fallback_excerpt
    s = max(1, int(start_line))
    e = min(len(filing.raw_lines), int(end_line))
    if s > e:
        return fallback_excerpt
    extracted = "\n".join(filing.raw_lines[s - 1 : e]).strip()
    return extracted or fallback_excerpt


def build_excerpt_label(
    filing: FilingStructure | None,
    start_line: int,
    end_line: int,
) -> str:
    """발췌 구간에 대응하는 직전 소제목 및 행 범위 요약 라벨을 생성한다."""
    range_label = f"{start_line}~{end_line}행" if start_line != end_line else f"{start_line}행"
    if filing is not None and 0 <= start_line - 1 < len(filing.raw_lines):
        sec_id = filing.line_to_section.get(start_line - 1)
        if sec_id is not None and 0 <= sec_id < len(filing.sections):
            sec_title = filing.sections[sec_id].title.strip()
            if sec_title and sec_title not in {"본문", "서문"}:
                short_title = sec_title[:24].rstrip() + "…" if len(sec_title) > 24 else sec_title
                return f"{short_title} ({range_label})"
    return range_label


def strip_context_header(context_text: str) -> str:
    """'[후보 문서 k] 문서 제목: ...' 또는 '문서 제목: ...' 헤더 줄을 제거한 순수 발췌를 반환한다."""
    lines = context_text.splitlines()
    if lines and ("문서 제목:" in lines[0]):
        return "\n".join(lines[1:]).lstrip("\n")
    return context_text


def build_sources_from_contexts(
    contexts: list[dict[str, Any]],
    score_map: dict[str, float],
    catalog: StructureCatalog | OverlayCatalogView,
) -> list[SourceCitation]:
    """조립된 문맥 목록을 API 표준 SourceCitation 목록으로 변환한다."""
    sources: list[SourceCitation] = []
    next_rank = 1
    for ctx in contexts:
        doc_id = str(ctx["document_id"])
        filing = catalog.filings_by_id.get(doc_id)
        raw_excerpt = (
            str(ctx["excerpt"])
            if ctx.get("excerpt") is not None
            else strip_context_header(str(ctx.get("text", "")))
        )
        company = filing.company_label if filing else "미상"
        doc_type = filing.doc_types_label if filing else ""
        title = filing.title if filing else doc_id
        score = score_map.get(doc_id)

        full_lines = ctx.get("full_source_lines") or []
        raw_spans = split_contiguous_line_spans(full_lines, max_gap=5) if full_lines else []
        if len(raw_spans) >= 2 and filing is not None:
            # 1~2줄 단독 조상 소제목·단위·기준줄·표 구분선 조각의 독립 SourceCitation 분리를 차단한다.
            structural_lines = collect_structural_line_indices(filing)
            non_structural_spans = [
                span
                for span in raw_spans
                if not is_structural_only_span(
                    filing,
                    span[0],
                    span[1],
                    structural_lines=structural_lines,
                )
            ]
            spans = non_structural_spans or raw_spans
        else:
            spans = raw_spans

        if len(spans) >= 2:
            # 동일 문서 내 비연속 발췌 구간을 번호가 부여된 개별 출처로 분리한다.
            for excerpt_idx, (start_line, end_line) in enumerate(spans, 1):
                sources.append(
                    SourceCitation(
                        source_id=f"S{next_rank}",
                        rank=next_rank,
                        document_id=doc_id,
                        company=company,
                        doc_type=doc_type,
                        title=title,
                        excerpt=extract_span_excerpt(
                            filing,
                            start_line,
                            end_line,
                            fallback_excerpt=raw_excerpt,
                        ),
                        line_span=[start_line, end_line],
                        score=score,
                        excerpt_index=excerpt_idx,
                        excerpt_label=build_excerpt_label(filing, start_line, end_line),
                    )
                )
                next_rank += 1
        else:
            if spans:
                line_span = [spans[0][0], spans[0][1]]
            elif filing is not None:
                line_span = infer_line_span(filing, raw_excerpt)
            else:
                line_span = []

            sources.append(
                SourceCitation(
                    source_id=f"S{next_rank}",
                    rank=next_rank,
                    document_id=doc_id,
                    company=company,
                    doc_type=doc_type,
                    title=title,
                    excerpt=raw_excerpt,
                    line_span=line_span,
                    score=score,
                )
            )
            next_rank += 1
    return sources


__all__ = [
    "build_excerpt_label",
    "build_sources_from_contexts",
    "collect_structural_line_indices",
    "extract_span_excerpt",
    "infer_line_span",
    "is_structural_only_span",
    "split_contiguous_line_spans",
    "strip_context_header",
]
