"""<br> 정규화, 문단·표·상위행·합계행·각주 구조 파싱 및 SQLite 카탈로그 모듈."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any

from src.rag import (
    _is_footnote_line,
    _is_heading_line,
    _is_table_line,
    _is_unit_line,
    document_source_metadata,
    format_document_title,
    strip_particle,
)

# <br> 변형 태그 및 영문·한글·숫자 단어 토큰 정규식
_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_CODE_RE = re.compile(r"(?:회사코드|종목코드|기업코드|법인코드)[*\s:：|]*(\d{6})(?!\d)")
_ACRONYM_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9&]{1,11}(?![A-Za-z0-9])")
_WORD_RE = re.compile(r"[a-z]+(?:&[a-z]+)?|\d+(?:[,.]\d+)*|[가-힣]+", re.I)

_HEADING_LEVEL_RE = re.compile(r"^(#{1,6})\s+(.+)|^\*\*([^*]{2,100})\*\*$")
_KO_ROMAN_HEAD_RE = re.compile(r"^[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩivxIVX]+\\?\.")
_KO_NUM_HEAD_RE = re.compile(r"^\d+\\?\.(?!\d)")
_KO_HANGUL_HEAD_RE = re.compile(r"^[가-힣]\\?\.")
_KO_PAREN_NUM_RE = re.compile(r"^(?:\(\d+\)|\d+\\?\))")
_KO_PAREN_HANGUL_RE = re.compile(r"^(?:\([가-힣]\)|[가-힣]\\?\))")


def _korean_heading_sublevel(title: str) -> int:
    """한국 전자공시 번호 위계(로마자 < 숫자 < 가나다 < 괄호숫자 < 괄호가나다) 세부 레벨을 반환한다."""
    t = title.strip()
    if _KO_ROMAN_HEAD_RE.match(t):
        return 0
    if _KO_NUM_HEAD_RE.match(t):
        return 1
    if _KO_HANGUL_HEAD_RE.match(t):
        return 2
    if _KO_PAREN_NUM_RE.match(t):
        return 3
    if _KO_PAREN_HANGUL_RE.match(t):
        return 4
    return 0
_MARKER_RE = re.compile(r"\(\s*(?:\*+\d*|주\s*\d+)\s*\)")
_UNIT_RE = re.compile(r"^[\s(*（\[]*단\s*위\s*[:：]")
_SCOPE_LINE_RE = re.compile(
    r"(연결\s*재무제표|별도\s*재무제표|연결\s*기준|별도\s*기준|요약\s*(?:연결|별도)\s*재무)"
)
_NOTE_PREFIX_RE = re.compile(r"^\s*(?:\(\s*(?:\*+\d*|주\s*\d+)\s*\)|※|주\s*\d+[.)])")
_SUBHEAD_WORDS = {"금액", "비율", "비중", "수량", "단가", "당기", "전기", "증감", "구성비"}
_GROUP_COL_RE = re.compile(r"구분|부문|분류|품\s*목|항목|사업소|계정|유형|지역")
_TOTAL_ROW_RE = re.compile(r"^(?:합\s*계|총\s*계|소\s*계|계|total)$", re.IGNORECASE)

_QWERTY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
_KEY_COORDS = {
    ch: (2 * idx + shift, row_idx)
    for row_idx, (row_chars, shift) in enumerate(zip(_QWERTY_ROWS, (0, 1, 2)))
    for idx, ch in enumerate(row_chars)
}

# 검증된 한국어 약칭 카탈로그 (모호한 'SK' 등은 의도적으로 제외)
_VERIFIED_ALIASES = {
    "한전": "한국전력",
    "현대차": "현대자동차",
    "엘지전자": "LG전자",
    "삼전": "삼성전자",
    "하닉": "SK하이닉스",
    "에스케이하이닉스": "SK하이닉스",
    "에스케이텔레콤": "SK텔레콤",
}


def normalize_line_for_search(line: str) -> str:
    """원문 줄 번호를 유지한 채 색인·파싱 방해 요소인 <br> 태그와 중복 공백을 정제한다."""
    cleaned = _BR_TAG_RE.sub(" ", line)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def tokenize_hybrid_lexical(text: str) -> list[str]:
    """<br> 정제 후 영문/숫자 단어와 한국어 어간·2글자 바이그램을 함께 추출한다."""
    cleaned = normalize_line_for_search(text).replace("|", " ")
    tokens: list[str] = []
    for raw in _WORD_RE.findall(cleaned.lower()):
        if raw[0] >= "가":
            stem = strip_particle(raw) if len(raw) > 2 else raw
            if len(stem) >= 2:
                tokens.extend(stem[i : i + 2] for i in range(len(stem) - 1))
            tokens.append(stem)
        else:
            tokens.append(raw)
    return tokens


def table_cells(line: str) -> list[str]:
    """마크다운 표 한 줄에서 <br> 정제 후 각 셀 문자열을 추출한다."""
    cleaned = normalize_line_for_search(line)
    return [cell.strip() for cell in cleaned.strip().strip("|").split("|")]


def is_table_divider(line: str) -> bool:
    """마크다운 표 헤더 구분선(| --- | --- |) 여부를 판별한다."""
    vals = table_cells(line)
    return len(vals) >= 2 and all(re.fullmatch(r":?-+:?", cell or "") for cell in vals)


def keyboard_similarity(raw: str, candidate: str, adjacent_cost: float = 0.45) -> float:
    """인접 영문 키보드 오타 감가를 적용한 정규화 편집 유사도를 계산한다."""
    s1, s2 = raw.lower(), candidate.lower()
    prev = list(range(len(s2) + 1))
    for i, a in enumerate(s1, 1):
        curr = [i]
        for j, b in enumerate(s2, 1):
            cost = float(a != b)
            if cost and a in _KEY_COORDS and b in _KEY_COORDS:
                x1, y1 = _KEY_COORDS[a]
                x2, y2 = _KEY_COORDS[b]
                if abs(y1 - y2) <= 1 and abs(x1 - x2) <= (2 if y1 == y2 else 1):
                    cost = adjacent_cost
            curr.append(min(curr[-1] + 1.0, prev[j] + 1.0, prev[j - 1] + cost))
        prev = curr
    return 1.0 - prev[-1] / max(len(s1), len(s2), 1)


@dataclass(frozen=True)
class SectionInfo:
    """문서 내 단일 소제목 절 범위 및 계층 경로 정보."""

    section_id: int
    start_line: int
    end_line: int
    level: int
    title: str
    path: str


@dataclass(frozen=True)
class TableInfo:
    """문서 내 단일 마크다운 표의 헤더·단위·상위행·합계행·각주 구조 정보."""

    table_id: int
    start_line: int
    end_line: int
    header_lines: tuple[int, ...]
    column_paths: tuple[tuple[str, ...], ...]
    unit_line: int | None
    note_lines: tuple[int, ...]
    row_groups: dict[int, int]
    total_rows: tuple[int, ...]
    footnote_links: dict[int, tuple[int, ...]]
    inherited_unit_line: int | None = None


class FilingStructure:
    """단일 FinDart 공시 문서의 원문 줄 단위 절·표·의존성 구조를 색인한다."""

    def __init__(self, doc: dict[str, Any]) -> None:
        self.document_id: str = doc["document_id"]
        self.raw_text: str = doc["text"]
        self.raw_lines: list[str] = self.raw_text.splitlines()
        self.norm_lines: list[str] = [
            normalize_line_for_search(line) for line in self.raw_lines
        ]
        self.company_label, self.doc_types_label, self.company_set = (
            document_source_metadata(doc)
        )
        self.title: str = format_document_title(doc)

        self.line_tokens: list[set[str]] = [
            set(tokenize_hybrid_lexical(line)) for line in self.norm_lines
        ]
        freq: Counter[str] = Counter()
        for toks in self.line_tokens:
            freq.update(toks)
        n_lines = max(len(self.norm_lines), 1)
        self.local_idf: dict[str, float] = {
            tok: (1.0 + (n_lines / count)) for tok, count in freq.items()
        }

        self.sections: list[SectionInfo] = []
        self.line_to_section: dict[int, int] = {}
        self.line_section_ancestors: list[tuple[int, ...]] = []
        self._parse_sections()

        # 문서 상단(L001~L025)의 짧은 연결/별도 기준선 및 문서 전체 단위줄 색인
        self.scope_lines: tuple[int, ...] = tuple(
            i
            for i in range(min(25, len(self.norm_lines)))
            if len(self.norm_lines[i]) <= 120
            and not _is_table_line(self.raw_lines[i])
            and _SCOPE_LINE_RE.search(self.norm_lines[i])
        )
        self.doc_unit_lines: tuple[int, ...] = tuple(
            i
            for i, norm_s in enumerate(self.norm_lines)
            if not _is_table_line(self.raw_lines[i])
            and (_UNIT_RE.match(norm_s) or _is_unit_line(norm_s))
        )

        self.tables: list[TableInfo] = []
        self.line_to_table: dict[int, TableInfo] = {}
        self._parse_tables()

    def _parse_sections(self) -> None:
        """문서 줄을 순회해 계층형 소제목 절 구간과 각 줄의 상위 절 경로를 추출한다."""
        n_lines = len(self.norm_lines)
        heading_points: list[tuple[int, int, str]] = []
        stack: list[tuple[int, int, str]] = []
        ancestors: list[tuple[int, ...]] = []

        for idx, norm in enumerate(self.norm_lines):
            raw_s = self.raw_lines[idx].strip()
            if _is_heading_line(raw_s):
                m = _HEADING_LEVEL_RE.fullmatch(norm)
                if m and m.group(1):
                    title = m.group(2).strip()
                    level = len(m.group(1)) * 10 + _korean_heading_sublevel(title)
                elif m and m.group(3):
                    title = m.group(3).strip()
                    level = 70 + _korean_heading_sublevel(title)
                else:
                    title = norm.strip("#* ").strip()
                    level = 60 + _korean_heading_sublevel(title)
                stack = [(lvl, li, tt) for lvl, li, tt in stack if lvl < level]
                stack.append((level, idx, title))
                heading_points.append((idx, level, title))
            ancestors.append(tuple(li for _, li, _ in stack))

        self.line_section_ancestors = ancestors

        if not heading_points:
            sec = SectionInfo(
                section_id=0,
                start_line=0,
                end_line=n_lines,
                level=1,
                title="본문",
                path="본문",
            )
            self.sections.append(sec)
            for idx in range(n_lines):
                self.line_to_section[idx] = 0
            return

        # 첫 소제목 이전 서문 줄이 있으면 section_id=0으로 보존한다.
        sec_id = 0
        if heading_points[0][0] > 0:
            intro_end = heading_points[0][0]
            self.sections.append(
                SectionInfo(
                    section_id=sec_id,
                    start_line=0,
                    end_line=intro_end,
                    level=1,
                    title="서문",
                    path="서문",
                )
            )
            for idx in range(0, intro_end):
                self.line_to_section[idx] = sec_id
            sec_id += 1

        # 각 소제목 시작점마다 계층 경로 문자열을 조립한다.
        path_stack: list[tuple[int, str]] = []
        for pos, (start_idx, level, title) in enumerate(heading_points):
            end_idx = (
                heading_points[pos + 1][0]
                if pos + 1 < len(heading_points)
                else n_lines
            )
            path_stack = [(lvl, tt) for lvl, tt in path_stack if lvl < level]
            path_stack.append((level, title))
            path_str = " > ".join(tt for _, tt in path_stack)
            self.sections.append(
                SectionInfo(
                    section_id=sec_id,
                    start_line=start_idx,
                    end_line=end_idx,
                    level=level,
                    title=title,
                    path=path_str,
                )
            )
            for idx in range(start_idx, end_idx):
                self.line_to_section[idx] = sec_id
            sec_id += 1

    def _parse_tables(self) -> None:
        """마크다운 파이프 표 블록, 다단 머리글, 단위, 상위행, 합계행, 각주 링크를 파싱한다."""
        n_lines = len(self.raw_lines)
        idx = 0
        table_id = 0
        while idx < n_lines:
            if not _is_table_line(self.raw_lines[idx]):
                idx += 1
                continue
            start = idx
            while idx < n_lines and _is_table_line(self.raw_lines[idx]):
                idx += 1
            end = idx
            table = self._build_table(table_id, start, end)
            self.tables.append(table)
            for row_i in range(start, end):
                self.line_to_table[row_i] = table
            table_id += 1

    def _build_table(self, table_id: int, start: int, end: int) -> TableInfo:
        """단일 표 블록의 내부 메타데이터(머리글·열경로·단위·그룹·합계·각주)를 생성한다."""
        sep = next(
            (i for i in range(start, min(end, start + 5)) if is_table_divider(self.raw_lines[i])),
            None,
        )
        headers: list[int] = list(range(start, sep + 1)) if sep is not None else []
        if headers and sep is not None and sep + 1 < end:
            next_cells = table_cells(self.raw_lines[sep + 1])
            if (
                next_cells
                and not next_cells[0]
                and any(c.strip(" (%)") in _SUBHEAD_WORDS for c in next_cells if c)
            ):
                headers.append(sep + 1)

        labels = [
            table_cells(self.raw_lines[i])
            for i in headers
            if not is_table_divider(self.raw_lines[i])
        ]
        columns: list[tuple[str, ...]] = []
        if labels:
            upper = ""
            for col_i, lbl in enumerate(labels[0]):
                lower = [
                    row[col_i] for row in labels[1:] if col_i < len(row) and row[col_i]
                ]
                if lbl:
                    upper = lbl
                col_tuple = tuple(
                    v for v in (lbl or (upper if lower else ""), *lower) if v
                )
                columns.append(col_tuple)

        group_col = bool(
            columns and _GROUP_COL_RE.search(" ".join(columns[0]))
        )
        row_groups: dict[int, int] = {}
        total_rows: list[int] = []
        current_group: int | None = None
        body_start = (headers[-1] + 1) if headers else start

        for row_i in range(body_start, end):
            if is_table_divider(self.raw_lines[row_i]):
                continue
            row_vals = table_cells(self.raw_lines[row_i])
            first = row_vals[0] if row_vals else ""
            second = row_vals[1] if len(row_vals) > 1 else ""
            clean_first = re.sub(r"\([^)]*\)|[*※\s]", "", first)
            clean_second = re.sub(r"\([^)]*\)|[*※\s]", "", second)
            if _TOTAL_ROW_RE.match(clean_first) or (
                not clean_first and _TOTAL_ROW_RE.match(clean_second)
            ):
                total_rows.append(row_i)

            if first and first not in {"-", "—"}:
                current_group = (
                    row_i
                    if group_col and re.search(r"[A-Za-z가-힣]", first)
                    else None
                )
            elif current_group is not None:
                row_groups[row_i] = current_group

        # 표 상단 5줄 이내 직전 단위/기준일 행 탐색
        unit_line: int | None = None
        for probe in range(start - 1, max(-1, start - 6), -1):
            norm_s = self.norm_lines[probe]
            if _is_table_line(self.raw_lines[probe]) or _is_heading_line(
                self.raw_lines[probe]
            ):
                break
            if _UNIT_RE.match(norm_s) or _is_unit_line(norm_s):
                unit_line = probe
                break

        # 직전 5줄에 단위줄이 없으면 동일 최상위 절(40줄 이내) 또는 문서 상단(L001~L015) 단일 공통 단위줄을 별도 필드로 상속한다.
        inherited_unit_line: int | None = None
        if unit_line is None:
            sec_anc = self.line_section_ancestors[start]
            top_anc = sec_anc[0] if sec_anc else None
            for probe in range(start - 1, max(-1, start - 41), -1):
                p_anc = self.line_section_ancestors[probe]
                if top_anc is not None and p_anc and p_anc[0] != top_anc:
                    break
                if _is_table_line(self.raw_lines[probe]):
                    continue
                norm_s = self.norm_lines[probe]
                if _UNIT_RE.match(norm_s) or _is_unit_line(norm_s):
                    inherited_unit_line = probe
                    break
        if unit_line is None and inherited_unit_line is None and self.doc_unit_lines:
            top_units = [i for i in self.doc_unit_lines if i < 15 and i < start]
            distinct_texts = {
                re.sub(r"\s+", "", self.norm_lines[i]) for i in self.doc_unit_lines
            }
            if top_units and len(distinct_texts) == 1:
                inherited_unit_line = top_units[0]

        # 표 하단 8줄 이내 각주 행 탐색
        note_lines: list[int] = []
        for probe in range(end, min(len(self.raw_lines), end + 8)):
            norm_s = self.norm_lines[probe]
            if not norm_s:
                continue
            if _is_table_line(self.raw_lines[probe]) or _is_heading_line(
                self.raw_lines[probe]
            ):
                break
            if _NOTE_PREFIX_RE.match(norm_s) or _is_footnote_line(norm_s):
                note_lines.append(probe)
            else:
                break

        # 행 내부 각주 기호와 하단 각주 줄 연결
        footnote_links: dict[int, tuple[int, ...]] = {}
        if note_lines:
            note_markers = {
                ni: set(_MARKER_RE.findall(self.norm_lines[ni])) for ni in note_lines
            }
            general_notes = [ni for ni in note_lines if not note_markers[ni]]
            for row_i in range(body_start, end):
                marks = set(_MARKER_RE.findall(self.norm_lines[row_i]))
                if marks:
                    matched = [
                        ni for ni in note_lines if marks & note_markers[ni]
                    ]
                    if matched:
                        footnote_links[row_i] = tuple(matched)
                elif general_notes and len(general_notes) <= 2:
                    footnote_links[row_i] = tuple(general_notes)

        return TableInfo(
            table_id=table_id,
            start_line=start,
            end_line=end,
            header_lines=tuple(headers),
            column_paths=tuple(columns),
            unit_line=unit_line,
            note_lines=tuple(note_lines),
            row_groups=row_groups,
            total_rows=tuple(total_rows),
            footnote_links=footnote_links,
            inherited_unit_line=inherited_unit_line,
        )

    def section_for_line(self, line_idx: int) -> SectionInfo:
        """0-based 줄 번호가 속한 SectionInfo를 반환한다."""
        sec_id = self.line_to_section.get(line_idx, 0)
        return self.sections[sec_id]

    def compact_outline(self, max_items: int = 12) -> dict[str, Any]:
        """Luna 선택기에 전달할 경량 문서 목차(절 목록 및 표 스키마 요약)를 반환한다."""
        sec_items = [
            {
                "section_id": s.section_id,
                "lines": [s.start_line + 1, s.end_line],
                "path": s.path[:64],
            }
            for s in self.sections[:max_items]
        ]
        table_items = [
            {
                "table_id": t.table_id,
                "lines": [t.start_line + 1, t.end_line],
                "unit": self.norm_lines[t.unit_line][:48]
                if t.unit_line is not None
                else None,
                "cols": [" / ".join(c)[:36] for c in t.column_paths[:8]],
                "has_totals": bool(t.total_rows),
                "has_notes": bool(t.note_lines),
            }
            for t in self.tables[:max_items]
        ]
        return {
            "total_lines": len(self.raw_lines),
            "sections": sec_items,
            "tables": table_items,
        }

    def dependencies_for_line(
        self, line_idx: int, *, include_totals: bool = False
    ) -> list[int]:
        """특정 줄을 온전히 해석하기 위해 반드시 동반해야 할 의존 줄 번호를 반환한다."""
        deps: list[int] = list(self.line_section_ancestors[line_idx][-2:])
        table = self.line_to_table.get(line_idx)
        if table is not None:
            deps.extend(table.header_lines)
            eff_unit = (
                table.unit_line
                if table.unit_line is not None
                else table.inherited_unit_line
            )
            if eff_unit is not None:
                deps.append(eff_unit)
            if line_idx in table.row_groups:
                deps.append(table.row_groups[line_idx])
            if line_idx in table.footnote_links:
                deps.extend(table.footnote_links[line_idx])
            if include_totals and table.total_rows:
                deps.extend(table.total_rows)
        return sorted(set(deps))


class StructureCatalog:
    """전체 공시 코퍼스의 SQLite 구조 DB와 발행사·종목코드·본문 약어 카탈로그."""

    def __init__(
        self,
        docs: list[dict[str, Any]],
        db_path: Path | None = None,
    ) -> None:
        self.docs = docs
        self.doc_pos: dict[str, int] = {
            d["document_id"]: idx for idx, d in enumerate(docs)
        }
        self.filings: list[FilingStructure] = [FilingStructure(d) for d in docs]
        self.filings_by_id: dict[str, FilingStructure] = {
            f.document_id: f for f in self.filings
        }

        self.companies: list[str] = []
        self.doc_types: list[str] = []
        self.codes: dict[str, set[str]] = defaultdict(set)
        self.body_terms: set[str] = set()
        self.company_doctype_counts: dict[tuple[str, str], int] = {}

        if db_path is None:
            self._build(":memory:")
        else:
            db_path = Path(db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=db_path.parent, prefix=".cat-") as tmp:
                staged = Path(tmp) / db_path.name
                self._build(staged)
                staged.replace(db_path)

    def _build(self, target: str | Path) -> None:
        """SQLite 카탈로그 및 구조 테이블을 원자적으로 구축한다."""
        sources: list[tuple[str, int, str, str]] = []
        labeled_codes: list[tuple[str, str]] = []
        acronyms: set[str] = set()

        sec_rows: list[tuple[str, int, int, int, str, str]] = []
        tbl_rows: list[tuple[str, int, int, int, str, str, int | None, str, str]] = []
        grp_rows: list[tuple[str, int, int]] = []
        fn_rows: list[tuple[str, int, int]] = []
        tot_rows: list[tuple[str, int, int]] = []

        for doc, filing in zip(self.docs, self.filings):
            did = doc["document_id"]
            for ref in doc["source_references"]:
                sources.append(
                    (did, int(ref["source_doc_id"]), ref["company"], ref["doc_type"])
                )
            for code in set(_CODE_RE.findall(doc["text"])):
                labeled_codes.append((did, code))
            acronyms.update(_ACRONYM_RE.findall(doc["text"]))

            for sec in filing.sections:
                sec_rows.append(
                    (
                        did,
                        sec.section_id,
                        sec.start_line + 1,
                        sec.end_line,
                        sec.title,
                        sec.path,
                    )
                )
            for tbl in filing.tables:
                tbl_rows.append(
                    (
                        did,
                        tbl.table_id,
                        tbl.start_line + 1,
                        tbl.end_line,
                        ",".join(str(x + 1) for x in tbl.header_lines),
                        " | ".join(" / ".join(c) for c in tbl.column_paths),
                        tbl.unit_line + 1 if tbl.unit_line is not None else None,
                        ",".join(str(x + 1) for x in tbl.note_lines),
                        ",".join(str(x + 1) for x in tbl.total_rows),
                    )
                )
                for r_idx, g_idx in tbl.row_groups.items():
                    grp_rows.append((did, r_idx + 1, g_idx + 1))
                for r_idx, n_list in tbl.footnote_links.items():
                    for n_idx in n_list:
                        fn_rows.append((did, r_idx + 1, n_idx + 1))
                for t_idx in tbl.total_rows:
                    tot_rows.append((did, tbl.table_id, t_idx + 1))

        with closing(sqlite3.connect(target)) as db, db:
            db.executescript(
                """
                CREATE TABLE source (
                    document_id TEXT,
                    source_doc_id INTEGER,
                    company TEXT,
                    doc_type TEXT,
                    PRIMARY KEY (document_id, source_doc_id, company, doc_type)
                );
                CREATE TABLE labeled_code (
                    document_id TEXT,
                    code TEXT,
                    PRIMARY KEY (document_id, code)
                );
                CREATE TABLE body_term (
                    term TEXT PRIMARY KEY
                );
                CREATE TABLE section (
                    document_id TEXT,
                    section_id INTEGER,
                    start_line INTEGER,
                    end_line INTEGER,
                    title TEXT,
                    section_path TEXT,
                    PRIMARY KEY (document_id, section_id)
                );
                CREATE TABLE filing_table (
                    document_id TEXT,
                    table_id INTEGER,
                    start_line INTEGER,
                    end_line INTEGER,
                    header_lines TEXT,
                    column_paths TEXT,
                    unit_line INTEGER,
                    note_lines TEXT,
                    total_rows TEXT,
                    PRIMARY KEY (document_id, table_id)
                );
                CREATE TABLE row_group (
                    document_id TEXT,
                    row_line INTEGER,
                    group_line INTEGER,
                    PRIMARY KEY (document_id, row_line)
                );
                CREATE TABLE footnote_link (
                    document_id TEXT,
                    row_line INTEGER,
                    note_line INTEGER,
                    PRIMARY KEY (document_id, row_line, note_line)
                );
                CREATE TABLE total_row (
                    document_id TEXT,
                    table_id INTEGER,
                    row_line INTEGER,
                    PRIMARY KEY (document_id, table_id, row_line)
                );
                """
            )
            db.executemany("INSERT INTO source VALUES (?, ?, ?, ?)", sources)
            db.executemany("INSERT INTO labeled_code VALUES (?, ?)", labeled_codes)
            db.executemany(
                "INSERT INTO body_term VALUES (?)", ((t,) for t in sorted(acronyms))
            )
            db.executemany("INSERT INTO section VALUES (?, ?, ?, ?, ?, ?)", sec_rows)
            db.executemany(
                "INSERT INTO filing_table VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", tbl_rows
            )
            db.executemany("INSERT INTO row_group VALUES (?, ?, ?)", grp_rows)
            db.executemany("INSERT INTO footnote_link VALUES (?, ?, ?)", fn_rows)
            db.executemany("INSERT INTO total_row VALUES (?, ?, ?)", tot_rows)

            self.companies = [
                r[0]
                for r in db.execute(
                    "SELECT DISTINCT company FROM source ORDER BY company"
                )
            ]
            self.doc_types = [
                r[0]
                for r in db.execute(
                    "SELECT DISTINCT doc_type FROM source ORDER BY doc_type"
                )
            ]
            for code, comp in db.execute(
                "SELECT DISTINCT code, company FROM labeled_code JOIN source USING(document_id)"
            ):
                self.codes[code].add(comp)
            self.body_terms = {
                r[0] for r in db.execute("SELECT term FROM body_term")
            }
            for comp, dt, cnt in db.execute(
                "SELECT company, doc_type, COUNT(DISTINCT document_id) FROM source GROUP BY company, doc_type"
            ):
                self.company_doctype_counts[(comp, dt)] = int(cnt)

    def lookup_company(
        self,
        raw: str,
        *,
        min_similarity: float = 0.65,
        min_margin: float = 0.15,
        adjacent_key_cost: float = 0.45,
    ) -> tuple[list[dict[str, Any]], bool]:
        """오타·약칭 후보 문자열을 발행사 카탈로그와 대조해 순위와 단독 확정 여부를 반환한다."""
        clean = (raw or "").strip()
        if clean in _VERIFIED_ALIASES and _VERIFIED_ALIASES[clean] in self.companies:
            mapped = _VERIFIED_ALIASES[clean]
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
        """지정된 회사·공시유형 조합에 해당하는 고유 문서 수를 반환한다."""
        if company and doc_type:
            return self.company_doctype_counts.get((company, doc_type), 0)
        if company:
            return sum(
                1
                for d in self.docs
                if any(r["company"] == company for r in d["source_references"])
            )
        if doc_type:
            return sum(
                1
                for d in self.docs
                if any(r["doc_type"] == doc_type for r in d["source_references"])
            )
        return len(self.docs)
