"""공시 원문 분할기: 기준선 고정 청커(NaiveChunker) 및 표·단위 보존 구조 청커(StructureAwareChunker)."""

from __future__ import annotations

import hashlib
import re

from .config import Chunk, DocumentRecord

# 백슬래시로 이스케이프된 마크다운 특수문자 정리용 정규식
_ESCAPED_MD_RE = re.compile(r"\\([.\-()\[\]_*+#|`~>])")
# 마크다운 또는 번호·한글 계층형 섹션 제목 감지
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_NUM_HEADING_RE = re.compile(
    r"^((?:[IVX]+|\d+|[가-하])(?:\.\s+|\)\s+)|\([0-9가-하]+\)\s+)(.{2,60})$"
)
# 단위 표기 및 보고 기간 감지 정규식
_UNIT_LINE_RE = re.compile(
    r"\([^\)\n]*단위\s*[:：][^\)\n]*\)|단위\s*[:：][^\n]{1,50}"
)
_PERIOD_RE = re.compile(
    r"(20\d{2}\s*년(?:\s*\d{1,2}\s*월)?(?:\s*\d{1,2}\s*일)?|'\d{2}\.\d{1,2}\.\d{1,2}|\d{4}\.\d{2}\.\d{2}|제\s*\d+\s*기)"
)
_SEP_ROW_RE = re.compile(r"^[\|\s:\-]+$")


def normalize_markdown_escapes(text: str) -> str:
    """공시 원문에 남아 있는 백슬래시 이스케이프 문자를 검색 친화적 형태로 정규화한다."""
    return _ESCAPED_MD_RE.sub(r"\1", text)


def _make_chunk_id(parent_doc_id: str, index: int, suffix: str) -> str:
    digest = hashlib.sha1(f"{parent_doc_id}:{index}:{suffix}".encode("utf-8")).hexdigest()[:10]
    return f"{parent_doc_id[:12]}_{index:03d}_{digest}"


class NaiveChunker:
    """R0~R2 기준선 비교를 위한 원문 기반 고정 길이 슬라이딩 청커."""

    def __init__(self, chunk_chars: int = 1200, overlap: int = 150) -> None:
        self.chunk_chars = chunk_chars
        self.overlap = overlap
        self.key = f"naive_c{chunk_chars}_o{overlap}"

    def chunk_document(self, doc: DocumentRecord) -> list[Chunk]:
        """메타데이터 헤더나 표 파싱 없이 고정 길이 문자 윈도우로 문서를 분할한다."""
        text = doc.text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_chars:
            return [
                Chunk(
                    chunk_id=_make_chunk_id(doc.document_id, 0, "full"),
                    parent_doc_id=doc.document_id,
                    company=doc.company,
                    doc_type=doc.doc_type,
                    section="",
                    unit="",
                    period="",
                    kind="naive",
                    search_text=text,
                    raw_text=text,
                    parent_section_text=text,
                    char_len=len(text),
                )
            ]

        chunks: list[Chunk] = []
        step = max(1, self.chunk_chars - self.overlap)
        start = 0
        idx = 0
        while start < len(text):
            end = min(len(text), start + self.chunk_chars)
            # 단어·줄 중간에서 심하게 잘리지 않도록 끝 경계 주변 공백을 탐색한다.
            if end < len(text):
                nl = text.rfind("\n", start + int(self.chunk_chars * 0.65), end)
                if nl > start:
                    end = nl
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(doc.document_id, idx, "naive"),
                        parent_doc_id=doc.document_id,
                        company=doc.company,
                        doc_type=doc.doc_type,
                        section="",
                        unit="",
                        period="",
                        kind="naive",
                        search_text=piece,
                        raw_text=piece,
                        parent_section_text=piece,
                        char_len=len(piece),
                    )
                )
                idx += 1
            if end >= len(text):
                break
            start = max(start + 1, end - self.overlap)
        return chunks

    def chunk_corpus(self, docs: dict[str, DocumentRecord]) -> list[Chunk]:
        """전체 코퍼스를 고정 길이 청크 목록으로 분할한다."""
        all_chunks: list[Chunk] = []
        for doc_id in sorted(docs):
            all_chunks.extend(self.chunk_document(docs[doc_id]))
        return all_chunks


def _is_table_line(line: str) -> bool:
    return line.strip().count("|") >= 2


def _extract_table_header_rows(table_lines: list[str]) -> tuple[list[str], list[str]]:
    """마크다운 표에서 1행 또는 2단 서브헤더와 구분선을 분리해 반환한다."""
    if len(table_lines) < 2:
        return table_lines[:1], table_lines[1:]
    sep_idx = -1
    for i in range(min(3, len(table_lines))):
        stripped = table_lines[i].strip()
        if _SEP_ROW_RE.fullmatch(stripped) and "-" in stripped:
            sep_idx = i
            break
    if sep_idx == -1:
        return table_lines[:1], table_lines[1:]

    header_end = sep_idx + 1
    # 구분선 직후 행이 2단 서브헤더(첫 칸 공백·텍스트 위주)인지 확인해 함께 보존한다.
    if sep_idx + 1 < len(table_lines):
        next_cells = [c.strip() for c in table_lines[sep_idx + 1].strip("|").split("|")]
        if (
            next_cells
            and next_cells[0] == ""
            and sum(1 for c in next_cells if c and not re.search(r"\d{2,}", c)) >= 2
        ):
            header_end = sep_idx + 2
    return table_lines[:header_end], table_lines[header_end:]


def _build_context_header(
    company: str,
    doc_type: str,
    section: str,
    unit: str,
    period: str,
) -> str:
    """모든 청크 상단에 부착할 공시 메타데이터·단위 헤더 문자열을 생성한다."""
    parts = [f"회사명: {company}", f"공시종류: {doc_type}"]
    if section:
        parts.append(f"섹션: {section}")
    if unit:
        parts.append(f"단위: {unit}")
    if period:
        parts.append(f"기간: {period}")
    return "[" + " | ".join(parts) + "]"


class StructureAwareChunker:
    """R3~R5용 메타데이터 헤더 주입, 표·2단 헤더 보존 및 Parent-Child 분할기."""

    def __init__(
        self,
        max_chunk_chars: int = 1200,
        atomic_table_max_chars: int = 1800,
        parent_section_max_chars: int = 2400,
    ) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.atomic_table_max_chars = atomic_table_max_chars
        self.parent_section_max_chars = parent_section_max_chars
        self.key = (
            f"struct_c{max_chunk_chars}_t{atomic_table_max_chars}_p{parent_section_max_chars}"
        )

    def _split_long_paragraph(self, text: str) -> list[str]:
        if len(text) <= self.max_chunk_chars:
            return [text]
        out: list[str] = []
        start = 0
        while start < len(text):
            end = min(len(text), start + self.max_chunk_chars)
            if end < len(text):
                bp = text.rfind("\n", start + int(self.max_chunk_chars * 0.6), end)
                if bp <= start:
                    bp = text.rfind(". ", start + int(self.max_chunk_chars * 0.6), end)
                if bp > start:
                    end = bp + 1
            piece = text[start:end].strip()
            if piece:
                out.append(piece)
            start = end
        return out

    def chunk_document(self, doc: DocumentRecord) -> list[Chunk]:
        """표·단위·섹션 계층을 추적하며 문맥 헤더가 복제된 자식 청크를 생성한다."""
        raw_lines = doc.text.splitlines()
        # 1단계: 연속된 마크다운 표 블록과 비표 문단 블록으로 분해한다.
        blocks: list[tuple[str, list[str], int]] = []
        i = 0
        while i < len(raw_lines):
            if _is_table_line(raw_lines[i]):
                t_start = i
                t_lines: list[str] = []
                while i < len(raw_lines) and _is_table_line(raw_lines[i]):
                    t_lines.append(raw_lines[i])
                    i += 1
                blocks.append(("table", t_lines, t_start))
            else:
                p_start = i
                p_lines: list[str] = []
                while i < len(raw_lines) and not _is_table_line(raw_lines[i]):
                    p_lines.append(raw_lines[i])
                    i += 1
                if any(ln.strip() for ln in p_lines):
                    blocks.append(("prose", p_lines, p_start))

        current_section = ""
        current_unit = ""
        current_period = ""
        chunks: list[Chunk] = []
        chunk_idx = 0

        for btype, blines, start_line in blocks:
            if btype == "prose":
                # 문단을 빈 줄 기준 소단위로 나누면서 제목·단위·기간 상태를 갱신한다.
                para_buf: list[str] = []
                pending_sections: list[tuple[str, str, str, str]] = []

                def flush_para() -> None:
                    if not para_buf:
                        return
                    joined = "\n".join(para_buf).strip()
                    if joined:
                        pending_sections.append(
                            (joined, current_section, current_unit, current_period)
                        )
                    para_buf.clear()

                for ln in blines:
                    clean_ln = normalize_markdown_escapes(ln).strip()
                    md_m = _MD_HEADING_RE.match(clean_ln)
                    num_m = _NUM_HEADING_RE.match(clean_ln) if not md_m else None
                    if md_m:
                        flush_para()
                        current_section = md_m.group(2).strip()[:80]
                    elif num_m and len(clean_ln) <= 75 and not clean_ln.endswith("."):
                        flush_para()
                        current_section = clean_ln[:80]

                    unit_m = _UNIT_LINE_RE.findall(clean_ln)
                    if unit_m:
                        current_unit = unit_m[-1].strip()
                    period_m = _PERIOD_RE.findall(clean_ln)
                    if period_m:
                        current_period = period_m[-1].strip()

                    if not clean_ln:
                        flush_para()
                    else:
                        para_buf.append(ln)
                flush_para()

                # 작은 문단들을 섹션/단위가 같을 때 최대 청크 예산까지 병합한다.
                grouped_text = ""
                grouped_meta: tuple[str, str, str] | None = None
                for text_part, sec, unit, period in pending_sections:
                    if len(text_part) > self.max_chunk_chars:
                        if grouped_text and grouped_meta is not None:
                            hdr = _build_context_header(
                                doc.company, doc.doc_type, *grouped_meta
                            )
                            raw_full = f"{hdr}\n{grouped_text}"
                            chunks.append(
                                Chunk(
                                    chunk_id=_make_chunk_id(
                                        doc.document_id, chunk_idx, "prose"
                                    ),
                                    parent_doc_id=doc.document_id,
                                    company=doc.company,
                                    doc_type=doc.doc_type,
                                    section=grouped_meta[0],
                                    unit=grouped_meta[1],
                                    period=grouped_meta[2],
                                    kind="prose",
                                    search_text=normalize_markdown_escapes(raw_full),
                                    raw_text=raw_full,
                                    parent_section_text=raw_full[
                                        : self.parent_section_max_chars
                                    ],
                                    char_len=len(raw_full),
                                )
                            )
                            chunk_idx += 1
                            grouped_text = ""
                            grouped_meta = None
                        for sub in self._split_long_paragraph(text_part):
                            hdr = _build_context_header(
                                doc.company, doc.doc_type, sec, unit, period
                            )
                            raw_full = f"{hdr}\n{sub}"
                            chunks.append(
                                Chunk(
                                    chunk_id=_make_chunk_id(
                                        doc.document_id, chunk_idx, "prose"
                                    ),
                                    parent_doc_id=doc.document_id,
                                    company=doc.company,
                                    doc_type=doc.doc_type,
                                    section=sec,
                                    unit=unit,
                                    period=period,
                                    kind="prose",
                                    search_text=normalize_markdown_escapes(raw_full),
                                    raw_text=raw_full,
                                    parent_section_text=f"{hdr}\n{text_part}"[
                                        : self.parent_section_max_chars
                                    ],
                                    char_len=len(raw_full),
                                )
                            )
                            chunk_idx += 1
                        continue

                    candidate = (
                        f"{grouped_text}\n\n{text_part}" if grouped_text else text_part
                    )
                    if grouped_text and (
                        len(candidate) > self.max_chunk_chars
                        or (sec, unit) != (grouped_meta[0], grouped_meta[1])
                    ):
                        hdr = _build_context_header(
                            doc.company, doc.doc_type, *grouped_meta
                        )
                        raw_full = f"{hdr}\n{grouped_text}"
                        chunks.append(
                            Chunk(
                                chunk_id=_make_chunk_id(
                                    doc.document_id, chunk_idx, "prose"
                                ),
                                parent_doc_id=doc.document_id,
                                company=doc.company,
                                doc_type=doc.doc_type,
                                section=grouped_meta[0],
                                unit=grouped_meta[1],
                                period=grouped_meta[2],
                                kind="prose",
                                search_text=normalize_markdown_escapes(raw_full),
                                raw_text=raw_full,
                                parent_section_text=raw_full[
                                    : self.parent_section_max_chars
                                ],
                                char_len=len(raw_full),
                            )
                        )
                        chunk_idx += 1
                        grouped_text = text_part
                        grouped_meta = (sec, unit, period)
                    else:
                        grouped_text = candidate
                        grouped_meta = (sec, unit, period)

                if grouped_text and grouped_meta is not None:
                    hdr = _build_context_header(
                        doc.company, doc.doc_type, *grouped_meta
                    )
                    raw_full = f"{hdr}\n{grouped_text}"
                    chunks.append(
                        Chunk(
                            chunk_id=_make_chunk_id(
                                doc.document_id, chunk_idx, "prose"
                            ),
                            parent_doc_id=doc.document_id,
                            company=doc.company,
                            doc_type=doc.doc_type,
                            section=grouped_meta[0],
                            unit=grouped_meta[1],
                            period=grouped_meta[2],
                            kind="prose",
                            search_text=normalize_markdown_escapes(raw_full),
                            raw_text=raw_full,
                            parent_section_text=raw_full[
                                : self.parent_section_max_chars
                            ],
                            char_len=len(raw_full),
                        )
                    )
                    chunk_idx += 1
            else:
                # 표 바로 위 1~6줄의 단위·기간 표기를 우선 상속한다.
                above_slice = "\n".join(raw_lines[max(0, start_line - 6) : start_line])
                above_units = _UNIT_LINE_RE.findall(normalize_markdown_escapes(above_slice))
                table_unit = above_units[-1].strip() if above_units else current_unit
                above_periods = _PERIOD_RE.findall(above_slice)
                table_text_joined = "\n".join(blines)
                in_table_units = _UNIT_LINE_RE.findall(
                    normalize_markdown_escapes(table_text_joined)
                )
                if in_table_units and not table_unit:
                    table_unit = in_table_units[0].strip()
                in_table_periods = _PERIOD_RE.findall("\n".join(blines[:3]))
                table_period = (
                    in_table_periods[0].strip()
                    if in_table_periods
                    else (
                        above_periods[-1].strip() if above_periods else current_period
                    )
                )

                hdr = _build_context_header(
                    doc.company, doc.doc_type, current_section, table_unit, table_period
                )
                parent_table_text = f"{hdr}\n{table_text_joined}"[
                    : self.parent_section_max_chars
                ]

                if len(table_text_joined) <= self.atomic_table_max_chars:
                    raw_full = f"{hdr}\n{table_text_joined}"
                    chunks.append(
                        Chunk(
                            chunk_id=_make_chunk_id(
                                doc.document_id, chunk_idx, "table"
                            ),
                            parent_doc_id=doc.document_id,
                            company=doc.company,
                            doc_type=doc.doc_type,
                            section=current_section,
                            unit=table_unit,
                            period=table_period,
                            kind="table",
                            search_text=normalize_markdown_escapes(raw_full),
                            raw_text=raw_full,
                            parent_section_text=parent_table_text,
                            char_len=len(raw_full),
                        )
                    )
                    chunk_idx += 1
                else:
                    # 대형 표는 1~2단 헤더와 구분선, 문맥 헤더를 모든 분할 청크에 복제한다.
                    head_rows, body_rows = _extract_table_header_rows(blines)
                    head_block = "\n".join(head_rows)
                    cur_rows: list[str] = []
                    cur_len = len(head_block)
                    for row_line in body_rows:
                        if cur_rows and cur_len + len(row_line) + 1 > self.max_chunk_chars:
                            part_body = head_block + "\n" + "\n".join(cur_rows)
                            raw_full = f"{hdr}\n{part_body}"
                            chunks.append(
                                Chunk(
                                    chunk_id=_make_chunk_id(
                                        doc.document_id, chunk_idx, "table_part"
                                    ),
                                    parent_doc_id=doc.document_id,
                                    company=doc.company,
                                    doc_type=doc.doc_type,
                                    section=current_section,
                                    unit=table_unit,
                                    period=table_period,
                                    kind="table",
                                    search_text=normalize_markdown_escapes(raw_full),
                                    raw_text=raw_full,
                                    parent_section_text=parent_table_text,
                                    char_len=len(raw_full),
                                )
                            )
                            chunk_idx += 1
                            cur_rows = [row_line]
                            cur_len = len(head_block) + len(row_line) + 1
                        else:
                            cur_rows.append(row_line)
                            cur_len += len(row_line) + 1
                    if cur_rows or not body_rows:
                        part_body = (
                            head_block + "\n" + "\n".join(cur_rows)
                            if cur_rows
                            else head_block
                        )
                        raw_full = f"{hdr}\n{part_body}"
                        chunks.append(
                            Chunk(
                                chunk_id=_make_chunk_id(
                                    doc.document_id, chunk_idx, "table_part"
                                ),
                                parent_doc_id=doc.document_id,
                                company=doc.company,
                                doc_type=doc.doc_type,
                                section=current_section,
                                unit=table_unit,
                                period=table_period,
                                kind="table",
                                search_text=normalize_markdown_escapes(raw_full),
                                raw_text=raw_full,
                                parent_section_text=parent_table_text,
                                char_len=len(raw_full),
                            )
                        )
                        chunk_idx += 1

        return chunks

    def chunk_corpus(self, docs: dict[str, DocumentRecord]) -> list[Chunk]:
        """전체 코퍼스를 구조 보존 청크 목록으로 분할한다."""
        all_chunks: list[Chunk] = []
        for doc_id in sorted(docs):
            all_chunks.extend(self.chunk_document(docs[doc_id]))
        return all_chunks
