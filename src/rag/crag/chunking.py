"""Anthropic Contextual Retrieval 및 TableRAG 기반 문맥 보존형 청킹 모듈."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.rag.crag.structure_db import (
    FilingStructure,
    is_table_divider,
)
from src.rag.parsing import is_table_line


@dataclass(frozen=True)
class Chunk:
    """검색 색인(BM25 + Dense) 및 Small-to-Big 원문 조립을 연결하는 청크 단위."""

    chunk_id: int
    doc_idx: int
    document_id: str
    kind: str
    start_line: int
    end_line: int
    anchor_line: int
    section_id: int
    table_id: int | None
    contextual_text: str


def _format_context_header(
    filing: FilingStructure,
    *,
    section_id: int,
    table_id: int | None,
    sem_db: Any | None = None,
) -> str:
    """발행사·공시유형·절 경로·표 단위 및 선택적 오프라인 시맨틱 요약을 문맥 접두사로 결합한다."""
    sec_path = (
        filing.sections[section_id].path if 0 <= section_id < len(filing.sections) else "본문"
    )
    parts = [filing.company_label]
    if filing.doc_types_label:
        parts.append(filing.doc_types_label)
    if sec_path and sec_path not in {"본문", "서문"}:
        parts.append(sec_path[:60])
    if table_id is not None and 0 <= table_id < len(filing.tables):
        tbl = filing.tables[table_id]
        if tbl.unit_line is not None:
            parts.append(filing.norm_lines[tbl.unit_line][:40])
        if sem_db is not None:
            t_sum = sem_db.table_summary_map.get((filing.document_id, table_id))
            if t_sum:
                parts.append(t_sum[:60])
    elif sem_db is not None:
        tag = sem_db.doc_tags.get(filing.document_id)
        if tag is not None and tag.entities:
            parts.append(", ".join(tag.entities[:5])[:60])
    return "[문맥: " + " | ".join(parts) + "]"


def build_contextual_block_chunks(
    filings: list[FilingStructure],
    *,
    block_lines: int = 8,
    stride: int = 4,
    sem_db: Any | None = None,
) -> list[Chunk]:
    """H1a: <br> 정제 후 8줄/4간격 슬라이딩 블록에 [발행사|유형|절|단위] 문맥 헤더를 부착한다."""
    chunks: list[Chunk] = []
    for doc_idx, filing in enumerate(filings):
        n_lines = len(filing.norm_lines)
        if n_lines == 0:
            continue
        starts = list(range(0, n_lines, stride))
        for start in starts:
            end = min(n_lines, start + block_lines)
            body_lines = [ln for ln in filing.norm_lines[start:end] if ln]
            if not body_lines:
                continue
            mid = min(end - 1, start + (end - start) // 2)
            sec_id = filing.line_to_section.get(mid, 0)
            tbl = filing.line_to_table.get(mid)
            if tbl is None:
                for probe in range(start, end):
                    if probe in filing.line_to_table:
                        tbl = filing.line_to_table[probe]
                        break
            tbl_id = tbl.table_id if tbl is not None else None
            header = _format_context_header(
                filing, section_id=sec_id, table_id=tbl_id, sem_db=sem_db
            )
            # 표 중간 블록일 때 첫 헤더 줄을 검색 텍스트에 함께 실어 열 이름 매칭력을 높인다.
            extra_header: list[str] = []
            if tbl is not None and start > tbl.start_line:
                for hi in tbl.header_lines:
                    if hi < start and not is_table_divider(filing.raw_lines[hi]):
                        extra_header.append(filing.norm_lines[hi])
            text_parts = [header, *extra_header, *body_lines]
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    doc_idx=doc_idx,
                    document_id=filing.document_id,
                    kind="block",
                    start_line=start,
                    end_line=end,
                    anchor_line=start,
                    section_id=sec_id,
                    table_id=tbl_id,
                    contextual_text="\n".join(text_parts),
                )
            )
            if end == n_lines:
                break
    return chunks


def _pack_narrative_runs(
    filing: FilingStructure,
    doc_idx: int,
    line_indices: list[int],
    section_id: int,
    max_chars: int,
    chunks: list[Chunk],
) -> None:
    """서술형 연속 문단 줄 묶음을 최대 max_chars 단위로 분할해 청크를 생성한다."""
    non_empty = [i for i in line_indices if filing.norm_lines[i]]
    if not non_empty:
        return
    header = _format_context_header(filing, section_id=section_id, table_id=None)

    cur: list[int] = []
    cur_len = len(header) + 1
    pos = 0
    while pos < len(non_empty):
        li = non_empty[pos]
        line_text = filing.norm_lines[li]
        added = len(line_text) + 1
        if cur and cur_len + added > max_chars:
            body = "\n".join(filing.norm_lines[x] for x in cur)
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    doc_idx=doc_idx,
                    document_id=filing.document_id,
                    kind="narrative",
                    start_line=cur[0],
                    end_line=cur[-1] + 1,
                    anchor_line=cur[0],
                    section_id=section_id,
                    table_id=None,
                    contextual_text=f"{header}\n{body}",
                )
            )
            # 직전 2줄을 겹쳐 문단 경계 단절을 완화한다.
            overlap = cur[-2:] if len(cur) > 2 else cur[-1:]
            cur = list(overlap)
            cur_len = len(header) + 1 + sum(len(filing.norm_lines[x]) + 1 for x in cur)
        cur.append(li)
        cur_len += added
        pos += 1

    if cur:
        body = "\n".join(filing.norm_lines[x] for x in cur)
        chunks.append(
            Chunk(
                chunk_id=len(chunks),
                doc_idx=doc_idx,
                document_id=filing.document_id,
                kind="narrative",
                start_line=cur[0],
                end_line=cur[-1] + 1,
                anchor_line=cur[0],
                section_id=section_id,
                table_id=None,
                contextual_text=f"{header}\n{body}",
            )
        )


def _pack_table_chunks(
    filing: FilingStructure,
    doc_idx: int,
    table_id: int,
    table_max_chars: int,
    row_window: int,
    row_stride: int,
    chunks: list[Chunk],
) -> None:
    """표 블록을 원자 단위로 색인하되, 초대형 표는 헤더+단위를 반복 부착해 행 윈도우로 분할한다."""
    tbl = filing.tables[table_id]
    sec_id = filing.line_to_section.get(tbl.start_line, 0)
    header = _format_context_header(filing, section_id=sec_id, table_id=table_id)

    prefix_lines: list[int] = []
    if tbl.unit_line is not None:
        prefix_lines.append(tbl.unit_line)
    header_only = [hi for hi in tbl.header_lines if not is_table_divider(filing.raw_lines[hi])]
    body_start = (tbl.header_lines[-1] + 1) if tbl.header_lines else tbl.start_line
    body_rows = [
        ri
        for ri in range(body_start, tbl.end_line)
        if not is_table_divider(filing.raw_lines[ri]) and filing.norm_lines[ri]
    ]

    full_indices = prefix_lines + list(range(tbl.start_line, tbl.end_line)) + list(tbl.note_lines)
    full_body = "\n".join(
        filing.norm_lines[x]
        for x in dict.fromkeys(full_indices)
        if filing.norm_lines[x] and not is_table_divider(filing.raw_lines[x])
    )
    if len(full_body) <= table_max_chars or len(body_rows) <= row_window:
        chunks.append(
            Chunk(
                chunk_id=len(chunks),
                doc_idx=doc_idx,
                document_id=filing.document_id,
                kind="table",
                start_line=tbl.start_line,
                end_line=tbl.end_line,
                anchor_line=tbl.start_line,
                section_id=sec_id,
                table_id=table_id,
                contextual_text=f"{header}\n{full_body}",
            )
        )
        return

    # 대형 표는 헤더+단위를 매 윈도우에 복제해 행 그룹 문맥 유실을 방지한다.
    for w_start in range(0, len(body_rows), row_stride):
        win_rows = body_rows[w_start : w_start + row_window]
        if not win_rows:
            break
        inherited_parents = [
            tbl.row_groups[ri]
            for ri in win_rows
            if ri in tbl.row_groups and tbl.row_groups[ri] not in win_rows
        ]
        win_notes = [ni for ri in win_rows for ni in tbl.footnote_links.get(ri, ())]
        ordered = list(
            dict.fromkeys(prefix_lines + header_only + inherited_parents + win_rows + win_notes)
        )
        win_body = "\n".join(filing.norm_lines[x] for x in ordered if filing.norm_lines[x])
        chunks.append(
            Chunk(
                chunk_id=len(chunks),
                doc_idx=doc_idx,
                document_id=filing.document_id,
                kind="table",
                start_line=win_rows[0],
                end_line=win_rows[-1] + 1,
                anchor_line=win_rows[0],
                section_id=sec_id,
                table_id=table_id,
                contextual_text=f"{header}\n{win_body}",
            )
        )
        if w_start + row_window >= len(body_rows):
            break


def build_contextual_atomic_chunks(
    filings: list[FilingStructure],
    *,
    section_max_chars: int = 1500,
    table_max_chars: int = 1800,
    table_row_window: int = 14,
    table_row_stride: int = 10,
) -> list[Chunk]:
    """H1b: 문서를 소제목 절·표 경계 기준의 문맥 단위 원자 청크로 분할한다."""
    chunks: list[Chunk] = []
    for doc_idx, filing in enumerate(filings):
        n_lines = len(filing.raw_lines)
        if n_lines == 0:
            continue

        # 각 절 내부를 서술 구간과 표 블록으로 교차 분리한다.
        seen_tables: set[int] = set()
        for sec in filing.sections:
            narrative_buf: list[int] = []
            for li in range(sec.start_line, sec.end_line):
                tbl = filing.line_to_table.get(li)
                if tbl is not None or is_table_line(filing.raw_lines[li]):
                    if narrative_buf:
                        _pack_narrative_runs(
                            filing,
                            doc_idx,
                            narrative_buf,
                            sec.section_id,
                            section_max_chars,
                            chunks,
                        )
                        narrative_buf = []
                    if tbl is not None and tbl.table_id not in seen_tables:
                        seen_tables.add(tbl.table_id)
                        _pack_table_chunks(
                            filing,
                            doc_idx,
                            tbl.table_id,
                            table_max_chars,
                            table_row_window,
                            table_row_stride,
                            chunks,
                        )
                else:
                    narrative_buf.append(li)
            if narrative_buf:
                _pack_narrative_runs(
                    filing, doc_idx, narrative_buf, sec.section_id, section_max_chars, chunks
                )
    return chunks


def build_chunks(
    filings: list[FilingStructure],
    *,
    strategy: str,
    cfg: dict[str, Any],
    sem_db: Any | None = None,
) -> list[Chunk]:
    """청킹 전략('blocks' 또는 'atomic')에 맞춰 전체 코퍼스 청크 목록을 생성한다."""
    if strategy == "blocks":
        return build_contextual_block_chunks(
            filings,
            block_lines=int(cfg.get("block_lines", 8)),
            stride=int(cfg.get("stride", 4)),
            sem_db=sem_db,
        )
    if strategy == "atomic":
        return build_contextual_atomic_chunks(
            filings,
            section_max_chars=int(cfg.get("section_max_chars", 1500)),
            table_max_chars=int(cfg.get("table_max_chars", 1800)),
            table_row_window=int(cfg.get("table_row_window", 14)),
            table_row_stride=int(cfg.get("table_row_stride", 10)),
        )
    raise ValueError(f"지원하지 않는 청킹 전략입니다: {strategy}")
