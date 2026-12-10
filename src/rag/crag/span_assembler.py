"""줄 번호 범위(line_ranges) 기반 정밀 발췌 및 표 불변식 자동 조립 모듈."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.baseline import load_baseline
from src.evaluation.io import text_hash
from src.evaluation.reporting import is_stripped_header_artifact
from src.rag.crag.assembler import assemble_small_to_big_excerpt
from src.rag.crag.chunking import Chunk
from src.rag.crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    table_cells,
    tokenize_hybrid_lexical,
)
from src.rag.parsing import allocate_char_budgets, build_p0_multidoc_user_content

_MULTIDOC_PRECISION_GUIDE = (
    "다음은 질문과 관련해 정밀 발췌된 후보 공시 근거들입니다. "
    "질문의 대상 회사·항목·기간과 일치하는 근거만 사용해 정확히 답하고, "
    "근거가 없으면 문서에 근거가 없다고 답하세요."
)
_RATIO_OR_TOTAL_RE = re.compile(
    r"비중|비율|점유율|합계|총계|소계|전체|총\s*매출|증감|대비|차이|합산"
)
_QUERY_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9&./-]{1,}|[가-힣]{2,}|\d+(?:[./]\d+)?")
_GENERIC_QUERY_WORDS = {
    "얼마",
    "얼마인가",
    "무엇",
    "무엇인가",
    "어떻게",
    "설명",
    "설명하시오",
    "설명하세요",
    "비교",
    "기준",
    "대비",
    "경우",
    "항목",
    "현황",
    "관련",
    "포함",
    "각각",
    "구분",
    "내용",
    "여부",
    "시사점",
    "변화",
    "어떠한가",
    "있는가",
    "있다면",
    "따른",
    "대한",
    "통해",
    "위해",
    "당사",
    "회사",
    "연결",
    "별도",
    "당기",
    "전기",
    "주요",
    "구체적",
    "있는",
    "되는",
    "하는",
    "및",
    "등",
    "수",
    "때",
    "중",
    "간",
    "별",
}


def _extract_rare_query_tokens(
    query: str,
    filing: FilingStructure,
    idf_map: dict[str, float] | None,
) -> dict[str, float]:
    """질문에서 일반 질의어를 제외한 고-IDF 핵심 토큰과 가중치를 추출한다."""
    raw_words = [w.lower() for w in _QUERY_WORD_RE.findall(query)]
    weights: dict[str, float] = {}
    for w in raw_words:
        if w in _GENERIC_QUERY_WORDS or len(w) < 2:
            continue
        toks = tokenize_hybrid_lexical(w)
        # 원형 단어가 문서에 존재하면 단어 자체에 높은 가중치를 부여하고, 바이그램도 보조 반영한다.
        for tok in toks:
            if tok in _GENERIC_QUERY_WORDS or len(tok) < 2:
                continue
            if tok not in filing.local_idf:
                continue
            base_w = idf_map.get(tok, 3.0) if idf_map else 3.0
            # 영문·숫자 혼합 고유 토큰이나 원형 어간(>2자)은 변별력이 높으므로 가산한다.
            if not ("가" <= tok[0] <= "힣"):
                base_w *= 1.35
            elif len(tok) >= 3:
                base_w *= 1.2
            if base_w >= 2.0:
                weights[tok] = max(weights.get(tok, 0.0), base_w)
    return weights


def _find_first_cell_parent_row(
    filing: FilingStructure,
    tbl: Any,
    idx: int,
) -> int | None:
    """표 데이터 행의 첫 셀이 비어 있으면 바로 위 비공백 첫 셀(기간·부문·구분) 상위 행을 찾아 반환한다."""
    if idx in tbl.row_groups:
        return tbl.row_groups[idx]
    if idx in tbl.header_lines or not (tbl.start_line <= idx < tbl.end_line):
        return None
    cells = table_cells(filing.raw_lines[idx])
    if not cells or cells[0].strip():
        return None
    hdr_set = set(tbl.header_lines)
    for probe in range(idx - 1, tbl.start_line - 1, -1):
        if probe in hdr_set:
            break
        p_cells = table_cells(filing.raw_lines[probe])
        if p_cells and p_cells[0].strip():
            return probe
    return None


def _find_parent_table_for_note_line(
    filing: FilingStructure,
    idx: int,
) -> Any | None:
    """표 바깥 각주 줄이 직전 마크다운 표에 종속되는 경우 해당 부모 표를 반환한다."""
    for tbl in filing.tables:
        if idx in tbl.note_lines:
            return tbl
        if tbl.end_line <= idx <= tbl.end_line + 3:
            # 표 종료 직후 3줄 이내에 소제목 경계가 없으면 직전 표의 각주·설명으로 간주한다.
            has_heading = any(
                filing.line_section_ancestors[k] != filing.line_section_ancestors[tbl.end_line - 1]
                for k in range(tbl.end_line, idx + 1)
            )
            if not has_heading:
                return tbl
    return None


def format_numbered_lines(
    filing: FilingStructure,
    start_line_1based: int,
    end_line_1based: int,
    *,
    max_lines: int = 80,
) -> dict[str, Any]:
    """원문에서 1-based [start, end] 구간의 줄 번호가 매겨진 텍스트를 반환한다."""
    n = len(filing.raw_lines)
    if n == 0:
        return {"start_line": 1, "end_line": 0, "total_lines": 0, "text": ""}
    s = max(1, min(int(start_line_1based), n))
    e = max(s, min(int(end_line_1based), n, s + max_lines - 1))
    numbered = [f"[L{ln:03d}] {filing.raw_lines[ln - 1]}" for ln in range(s, e + 1)]
    # 구간에 걸친 표의 단위·각주 위치를 함께 안내해 Luna가 추가 조회를 줄일 수 있게 한다.
    hints: list[str] = []
    seen_tids: set[int] = set()
    for idx in range(s - 1, e):
        tbl = filing.line_to_table.get(idx)
        if tbl is not None and tbl.table_id not in seen_tids:
            seen_tids.add(tbl.table_id)
            parts = [f"table_id={tbl.table_id}(L{tbl.start_line + 1}~L{tbl.end_line})"]
            eff_unit = tbl.unit_line if tbl.unit_line is not None else tbl.inherited_unit_line
            if eff_unit is not None:
                parts.append(f"단위=L{eff_unit + 1}")
            if tbl.total_rows:
                parts.append("합계행=" + ",".join(f"L{r + 1}" for r in tbl.total_rows[:3]))
            if tbl.note_lines:
                parts.append(f"각주=L{tbl.note_lines[0] + 1}~L{tbl.note_lines[-1] + 1}")
            hints.append(" ".join(parts))
    return {
        "doc_id": filing.document_id,
        "title": filing.title,
        "start_line": s,
        "end_line": e,
        "total_lines": n,
        "table_hints": hints,
        "text": "\n".join(numbered),
    }


def format_focused_numbered_preview(
    filing: FilingStructure,
    query: str,
    hit_chunks: list[Chunk],
    *,
    max_chars: int = 1200,
    idf_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """초기 Fast-Path 입력용으로 질의 밀집 구간의 1-based 줄 번호 미리보기를 생성한다."""
    _, lines_1based = assemble_small_to_big_excerpt(
        filing, query, hit_chunks, max_chars=max_chars, idf_map=idf_map
    )
    if not lines_1based:
        return format_numbered_lines(filing, 1, min(30, len(filing.raw_lines)))
    numbered = [f"[L{ln:03d}] {filing.raw_lines[ln - 1]}" for ln in lines_1based]
    return {
        "lines_shown": [lines_1based[0], lines_1based[-1]],
        "total_lines": len(filing.raw_lines),
        "text": "\n".join(numbered),
    }


def _joined_length(raw_lines: list[str], indices: list[int]) -> int:
    """0-based 줄 인덱스 목록을 줄바꿈으로 이어 붙였을 때의 총 문자 길이를 반환한다."""
    if not indices:
        return 0
    return sum(len(raw_lines[i]) for i in indices) + len(indices) - 1


def assemble_line_span_excerpt(
    filing: FilingStructure,
    line_ranges: list[list[int] | tuple[int, int]],
    query: str,
    *,
    max_chars: int = 2800,
    fallback_chunks: list[Chunk] | None = None,
    idf_map: dict[str, float] | None = None,
    span_policy: str = "balanced",
) -> tuple[str, list[int]]:
    """커밋된 1-based line_ranges 원문 줄에 논리 절·표 불변식을 자동 결합해 정밀 발췌한다."""
    raw_lines = filing.raw_lines
    n_lines = len(raw_lines)
    if n_lines == 0:
        return "", []

    # balanced 정책: 원래 짧은 문서(<= min(3000, max_chars))는 60~400자 과절단을 막기 위해 전문 보존한다.
    if span_policy == "balanced" and len(filing.raw_text) <= min(3000, max_chars):
        return filing.raw_text, [i + 1 for i, ln in enumerate(raw_lines) if ln.strip()]

    core_zero: set[int] = set()
    for rng in line_ranges or ():
        if len(rng) != 2:
            continue
        s_raw, e_raw = int(rng[0]), int(rng[1])
        s_i = max(0, min(s_raw - 1, n_lines - 1))
        e_i = max(s_i, min(e_raw - 1, n_lines - 1))
        core_zero.update(range(s_i, e_i + 1))

    if not core_zero:
        return assemble_small_to_big_excerpt(
            filing, query, fallback_chunks or [], max_chars=max_chars, idf_map=idf_map
        )

    # 표 불변식(전체 상위 소제목 경로, 단위, 표 머리글, 상위 그룹행, 연결 각주, 필요 시 합계행)을 자동 부착한다.
    # 핵심 불변식(structural_invariants)과 소형표 전체 확장(table_body_expand)을 분리해
    # 셀이 긴 표가 예산을 넘길 때도 뒤쪽 정답 행이 맹목적 앞단 절단으로 사라지지 않도록 보호한다.
    need_totals = bool(_RATIO_OR_TOTAL_RE.search(query))
    rare_q_weights = _extract_rare_query_tokens(query, filing, idf_map)
    structural_invariants: set[int] = set()
    table_body_expand: set[int] = set()
    touched_tables: set[int] = set()

    def _attach_table_header_invariants(tbl: Any) -> None:
        eff_unit = (
            tbl.unit_line
            if tbl.unit_line is not None
            else getattr(tbl, "inherited_unit_line", None)
        )
        if eff_unit is not None:
            structural_invariants.add(eff_unit)
        structural_invariants.update(tbl.header_lines)
        structural_invariants.update(filing.line_section_ancestors[tbl.start_line])

    for idx in sorted(core_zero):
        # 상위 회사 소제목과 하위 절 제목을 모두 보존하도록 조상 경로 전체를 부착한다.
        structural_invariants.update(filing.line_section_ancestors[idx])
        tbl = filing.line_to_table.get(idx)
        if tbl is not None:
            touched_tables.add(tbl.table_id)
            _attach_table_header_invariants(tbl)
            parent_row = _find_first_cell_parent_row(filing, tbl, idx)
            if parent_row is not None:
                structural_invariants.add(parent_row)
            if idx in tbl.footnote_links:
                structural_invariants.update(tbl.footnote_links[idx])
        else:
            # 표 바깥 각주 줄만 커밋된 경우 바로 위 부모 표의 단위·머리글을 자동 부착한다.
            parent_tbl = _find_parent_table_for_note_line(filing, idx)
            if parent_tbl is not None:
                _attach_table_header_invariants(parent_tbl)

    for tid in sorted(touched_tables):
        tbl = filing.tables[tid]
        tbl_rows = tbl.end_line - tbl.start_line
        if tbl_rows <= 25:
            # 25행 이하 소형·중형 표는 전체 행·각주를 확장 후보에 넣되, 예산 초과 시 질의 점수 기반으로 선별한다.
            table_body_expand.update(range(tbl.start_line, tbl.end_line))
            table_body_expand.update(tbl.note_lines)
            if need_totals and tbl.total_rows:
                structural_invariants.update(tbl.total_rows)
        else:
            if need_totals and tbl.total_rows:
                structural_invariants.update(tbl.total_rows)
            if len(tbl.note_lines) <= 3:
                table_body_expand.update(tbl.note_lines)
            # 대형 표도 커밋된 행 앞뒤 2행을 추가해 인접 비교행 손실을 방지한다.
            for idx in sorted(core_zero):
                if filing.line_to_table.get(idx) == tbl:
                    for off in (-2, -1, 1, 2):
                        nb = idx + off
                        if tbl.start_line <= nb < tbl.end_line:
                            table_body_expand.add(nb)
            # 대형 표 전체에서 질의 핵심어가 강하게 일치하는 누락 행(목록·비교 대상)을 자동 수확한다.
            if rare_q_weights:
                scored_rows: list[tuple[float, int]] = []
                row_freqs: Counter[str] = Counter()
                for r in range(tbl.start_line, tbl.end_line):
                    if r in tbl.header_lines:
                        continue
                    row_freqs.update(filing.line_tokens[r] & set(rare_q_weights))
                max_row_freq = max(3, int(tbl_rows * 0.45))
                for r in range(tbl.start_line, tbl.end_line):
                    if r in core_zero or r in tbl.header_lines:
                        continue
                    matched = [
                        tok
                        for tok in (filing.line_tokens[r] & set(rare_q_weights))
                        if row_freqs[tok] <= max_row_freq
                    ]
                    if not matched:
                        continue
                    score = sum(rare_q_weights[t] for t in matched)
                    if len(matched) >= 2 or score >= 4.0:
                        scored_rows.append((score, r))
                scored_rows.sort(key=lambda x: (-x[0], x[1]))
                if scored_rows:
                    top_score = scored_rows[0][0]
                    harvest_budget = int(max_chars * 0.96)
                    cur_probe = set(core_zero | structural_invariants | table_body_expand)
                    harvested = 0
                    for sc, r in scored_rows:
                        if harvested >= 24 or sc < top_score * 0.55:
                            break
                        add_set = {r}
                        p_row = _find_first_cell_parent_row(filing, tbl, r)
                        if p_row is not None:
                            add_set.add(p_row)
                        if r in tbl.footnote_links:
                            add_set.update(tbl.footnote_links[r])
                        if _joined_length(raw_lines, sorted(cur_probe | add_set)) <= harvest_budget:
                            cur_probe.update(add_set)
                            table_body_expand.update(add_set)
                            harvested += 1

    # 비표 서술 줄은 빈 줄·소제목·표 경계까지 온전한 문단 단위로 확장한다(최대 ±10줄).
    # balanced 정책에서는 커밋된 줄이 속한 논리 절 전체가 2,200자 이내면 절 전체를 보존한다.
    pad_zero: set[int] = set()
    if span_policy == "balanced":
        touched_secs = sorted({filing.line_to_section.get(i, 0) for i in core_zero})
        for sid in touched_secs:
            sec = filing.sections[sid]
            sec_indices = list(range(sec.start_line, sec.end_line))
            if _joined_length(raw_lines, sec_indices) <= 2200:
                pad_zero.update(sec_indices)

    for idx in sorted(core_zero):
        if idx not in filing.line_to_table:
            sec_id = filing.line_to_section.get(idx, 0)
            sec = filing.sections[sec_id]
            lo = idx
            while (
                lo > max(sec.start_line, idx - 10)
                and raw_lines[lo - 1].strip()
                and (lo - 1) not in filing.line_to_table
            ):
                lo -= 1
            hi = idx
            while (
                hi + 1 < min(sec.end_line, idx + 11)
                and raw_lines[hi + 1].strip()
                and (hi + 1) not in filing.line_to_table
            ):
                hi += 1
            pad_zero.update(range(lo, hi + 1))
            if (
                lo > sec.start_line
                and raw_lines[lo - 1].strip() == ""
                and lo - 2 >= sec.start_line
                and (lo - 2) in filing.line_section_ancestors[idx]
            ):
                pad_zero.add(lo - 2)

    # 발췌에 표나 수치 행이 포함되었으나 연결/별도 기준 문구가 빠진 경우 문서 상단 기준선 1줄을 원문 그대로 보존한다.
    if getattr(filing, "scope_lines", ()):
        cur_check = core_zero | structural_invariants
        has_table_or_num = any(
            (i in filing.line_to_table) or bool(re.search(r"\d", raw_lines[i])) for i in cur_check
        )
        has_scope_word = any(("연결" in raw_lines[i] or "별도" in raw_lines[i]) for i in cur_check)
        if has_table_or_num and not has_scope_word:
            min_core = min(core_zero) if core_zero else n_lines
            preceding = [si for si in filing.scope_lines if si <= min_core]
            chosen_scope = preceding[-1] if preceding else filing.scope_lines[0]
            structural_invariants.add(chosen_scope)

    # balanced 정책: 이미 선택된 동일 문서 안에서 질문 핵심어가 누락된 경우,
    # 예산 여유 범위 내에서 그 핵심어가 밀집된 절·표 앵커를 최대 2회 보강한다(타사 노이즈 0% 증가).
    anchor_expand: set[int] = set()
    if span_policy == "balanced" and rare_q_weights:
        cur_base = set(core_zero | structural_invariants | table_body_expand | pad_zero)
        for _ in range(2):
            cur_len = _joined_length(raw_lines, sorted(cur_base))
            if max_chars - cur_len < 220:
                break
            covered_toks: set[str] = set()
            for i in cur_base:
                covered_toks.update(filing.line_tokens[i])
            uncovered = {t: w for t, w in rare_q_weights.items() if t not in covered_toks}
            if not uncovered:
                break
            best_score = 0.0
            best_i = -1
            for i in range(n_lines):
                if i in cur_base or not raw_lines[i].strip():
                    continue
                hit_t = filing.line_tokens[i] & set(uncovered)
                if not hit_t:
                    continue
                sc = sum(uncovered[t] for t in hit_t)
                if sc > best_score and (len(hit_t) >= 2 or sc >= 3.6):
                    best_score = sc
                    best_i = i
            if best_i < 0:
                break
            cand_add: set[int] = {best_i}
            cand_add.update(filing.line_section_ancestors[best_i])
            t2 = filing.line_to_table.get(best_i)
            if t2 is not None:
                eff_u2 = (
                    t2.unit_line
                    if t2.unit_line is not None
                    else getattr(t2, "inherited_unit_line", None)
                )
                if eff_u2 is not None:
                    cand_add.add(eff_u2)
                cand_add.update(t2.header_lines)
                cand_add.update(filing.line_section_ancestors[t2.start_line])
                p_row2 = _find_first_cell_parent_row(filing, t2, best_i)
                if p_row2 is not None:
                    cand_add.add(p_row2)
                if t2.end_line - t2.start_line <= 12:
                    full_t2 = cand_add | set(range(t2.start_line, t2.end_line)) | set(t2.note_lines)
                    if _joined_length(raw_lines, sorted(cur_base | full_t2)) <= max_chars:
                        cand_add = full_t2
                    else:
                        for off in (-1, 1, 2):
                            nb = best_i + off
                            if t2.start_line <= nb < t2.end_line:
                                cand_add.add(nb)
                else:
                    for off in (-1, 1, 2):
                        nb = best_i + off
                        if t2.start_line <= nb < t2.end_line:
                            cand_add.add(nb)
            else:
                sec2 = filing.sections[filing.line_to_section.get(best_i, 0)]
                sec2_indices = list(range(sec2.start_line, sec2.end_line))
                # 앵커가 소제목 시작 줄이면 바로 아래 표·본문을 포함한 절 전체(<=1,100자)를 함께 확보한다.
                if (
                    best_i == sec2.start_line
                    and _joined_length(raw_lines, sec2_indices) <= 1100
                    and _joined_length(raw_lines, sorted(cur_base | cand_add | set(sec2_indices)))
                    <= max_chars
                ):
                    cand_add.update(sec2_indices)
                else:
                    lo2 = best_i
                    while (
                        lo2 > max(sec2.start_line, best_i - 4)
                        and raw_lines[lo2 - 1].strip()
                        and (lo2 - 1) not in filing.line_to_table
                    ):
                        lo2 -= 1
                    hi2 = best_i
                    while (
                        hi2 + 1 < min(sec2.end_line, best_i + 5)
                        and raw_lines[hi2 + 1].strip()
                        and (hi2 + 1) not in filing.line_to_table
                    ):
                        hi2 += 1
                    cand_add.update(range(lo2, hi2 + 1))
            if _joined_length(raw_lines, sorted(cur_base | cand_add)) <= max_chars:
                cur_base.update(cand_add)
                anchor_expand.update(cand_add)
            else:
                break

    combined = sorted(
        core_zero | structural_invariants | table_body_expand | pad_zero | anchor_expand
    )
    if span_policy == "balanced" and _joined_length(raw_lines, combined) < 1100:
        # 발췌가 너무 좁아 인접 항목·조건을 놓치지 않도록 커밋 범위 앞뒤를 최대 1,600자까지 확장한다.
        lo = min(combined)
        hi = max(combined)
        cur = set(combined)
        target_floor = min(1600, max_chars)
        while _joined_length(raw_lines, sorted(cur)) < target_floor and (
            lo > 0 or hi < n_lines - 1
        ):
            progressed = False
            if hi + 1 < n_lines:
                hi += 1
                if _joined_length(raw_lines, sorted(cur | {hi})) <= target_floor:
                    cur.add(hi)
                    progressed = True
            if lo - 1 >= 0:
                lo -= 1
                if _joined_length(raw_lines, sorted(cur | {lo})) <= target_floor:
                    cur.add(lo)
                    progressed = True
            if not progressed:
                break
        combined = sorted(cur)

    if _joined_length(raw_lines, combined) > max_chars:
        # 우선 패딩을 덜어내고, 여전히 초과하면 불변식(헤더·단위·조상 소제목)만 고정한 채
        # 질의 핵심어 점수가 낮은 행부터 제거해 정답 행이 앞단 절단으로 잘리지 않도록 한다.
        trimmed = sorted(core_zero | structural_invariants | table_body_expand | anchor_expand)
        if _joined_length(raw_lines, trimmed) <= max_chars:
            combined = trimmed
        else:
            q_tokens = set(tokenize_hybrid_lexical(query))
            must_keep = set(structural_invariants)
            cur_set = set(trimmed)

            def _line_priority(i: int) -> tuple[float, int, int]:
                rare_sc = sum(
                    rare_q_weights[t] for t in (filing.line_tokens[i] & set(rare_q_weights))
                )
                base_sc = len(q_tokens & filing.line_tokens[i])
                in_core = 1 if (i in core_zero or i in anchor_expand) else 0
                return (rare_sc * 2.0 + base_sc, in_core, -i)

            removable = sorted((cur_set - must_keep), key=_line_priority)
            for drop_i in removable:
                if _joined_length(raw_lines, sorted(cur_set)) <= max_chars:
                    break
                if len(cur_set) <= len(must_keep) + 1:
                    break
                cur_set.discard(drop_i)
            combined = sorted(cur_set)

    # 표 내부는 마크다운 연속성을 유지하고, 멀리 떨어진 비표 구간 사이만 빈 줄로 구분한다.
    rendered_parts: list[str] = []
    prev_idx: int | None = None
    for idx in combined:
        if prev_idx is not None and idx > prev_idx + 1:
            same_table = (
                prev_idx in filing.line_to_table
                and idx in filing.line_to_table
                and filing.line_to_table[prev_idx].table_id == filing.line_to_table[idx].table_id
            )
            if not same_table and rendered_parts and rendered_parts[-1] != "":
                rendered_parts.append("")
        rendered_parts.append(raw_lines[idx])
        prev_idx = idx

    excerpt = "\n".join(rendered_parts)
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars]

    full_lines = [
        i + 1 for i in combined if raw_lines[i].strip() and raw_lines[i].strip() in excerpt
    ]
    return excerpt, full_lines


def assemble_precision_payload(
    evidences: list[dict[str, Any]],
    catalog: StructureCatalog,
    query: str,
    *,
    confidence: str = "high",
    fallback_candidates: list[Any] | None = None,
    retrieved_document_ids: list[str] | None = None,
    idf_map: dict[str, float] | None = None,
    single_doc_max_chars: int = 3600,
    multi_doc_total_chars: int = 5400,
    multi_doc_per_doc_cap: int = 2600,
    span_policy: str = "balanced",
    baseline: dict[str, Any] | None = None,
    service_mode: bool = False,
) -> dict[str, Any]:
    """확신도 적응형 정책으로 정밀 발췌된 근거들을 최종 14B 입력 페이로드로 조립한다."""
    valid_evs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ev in evidences:
        did = ev.get("doc_id")
        if did and did in catalog.filings_by_id and did not in seen:
            seen.add(did)
            valid_evs.append(ev)

    # 질문에 복수 발행사가 명시된 비교 문항은 high 확신도에서도 최대 2문서를 허용한다.
    mentioned_companies = [c for c in catalog.companies if c in query]
    is_multi_company = len(mentioned_companies) >= 2

    if confidence == "high" and not is_multi_company:
        selected_evs = valid_evs[:1]
    elif confidence == "high" and is_multi_company:
        selected_evs = valid_evs[:2]
    else:
        selected_evs = valid_evs[:3]

    cand_map = {c.document_id: c for c in (fallback_candidates or ())}
    if not selected_evs and fallback_candidates:
        # 커밋이 비어 있을 때의 안전 폴백
        top_fb = fallback_candidates[:2]
        selected_evs = [{"doc_id": c.document_id, "line_ranges": []} for c in top_fb]

    if not selected_evs:
        return {
            "question": query,
            "messages": [],
            "contexts": [],
            "context_sha256": text_hash(""),
            "retrieved_document_ids": retrieved_document_ids or [],
            "stripped_header_artifact": False,
        }

    filings = [catalog.filings_by_id[ev["doc_id"]] for ev in selected_evs]
    if len(selected_evs) == 1:
        budgets = [single_doc_max_chars]
    else:
        raw_lens = [len(f.raw_text) for f in filings]
        if (
            span_policy == "balanced"
            and len(selected_evs) == 2
            and not selected_evs[1].get("line_ranges")
        ):
            # 주 문서(Luna 커밋)와 검색 보조 2위 문서에 비대칭 캡을 적용하되 총 예산 상한을 넘지 않게 제한한다.
            if multi_doc_total_chars >= 4400:
                budgets = [min(raw_lens[0], 2800), min(raw_lens[1], 1600)]
            else:
                budgets = [
                    min(b, multi_doc_per_doc_cap)
                    for b in allocate_char_budgets(raw_lens, multi_doc_total_chars, (0.64, 0.36))
                ]
        else:
            shares = (0.60, 0.40) if len(selected_evs) == 2 else (0.48, 0.30, 0.22)
            budgets = [
                min(b, multi_doc_per_doc_cap)
                for b in allocate_char_budgets(raw_lens, multi_doc_total_chars, shares)
            ]

    contexts: list[dict[str, Any]] = []
    for rank_idx, (ev, filing, budget) in enumerate(
        zip(selected_evs, filings, budgets, strict=True), 1
    ):
        fb_chunks = cand_map[ev["doc_id"]].top_chunks if ev["doc_id"] in cand_map else []
        excerpt, full_lines = assemble_line_span_excerpt(
            filing,
            ev.get("line_ranges") or [],
            query,
            max_chars=budget,
            fallback_chunks=fb_chunks,
            idf_map=idf_map,
            span_policy=span_policy,
        )
        prefix = (
            f"문서 제목: {filing.title}\n\n"
            if len(selected_evs) == 1
            else f"[후보 문서 {rank_idx}] 문서 제목: {filing.title}\n"
        )
        full_text = f"{prefix}{excerpt}"
        src_refs = (
            cand_map[ev["doc_id"]].source_references
            if ev["doc_id"] in cand_map
            else list(catalog.docs[catalog.doc_pos[ev["doc_id"]]]["source_references"])
        )
        contexts.append(
            {
                "document_id": ev["doc_id"],
                "text": full_text,
                "excerpt": excerpt,
                "full_source_lines": full_lines,
                "source_references": src_refs,
            }
        )

    joined = "\n\n".join(c["text"] for c in contexts)
    base_cfg = load_baseline() if baseline is None else baseline
    sys_prompt = base_cfg["prompt"]["system_prompt"]

    if len(selected_evs) == 1:
        f0 = filings[0]
        raw_user = base_cfg["prompt"]["user_template"].format(
            company=f0.company_label,
            doc_type=f0.doc_types_label,
            context=contexts[0]["excerpt"],
            question=query,
        )
        user_content = raw_user.replace(
            f"문서 제목: {f0.company_label} {f0.doc_types_label}",
            f"문서 제목: {f0.title}",
            1,
        )
    elif service_mode:
        user_content = build_p0_multidoc_user_content(
            [(f.title, c["excerpt"]) for f, c in zip(filings, contexts, strict=True)],
            query,
        )
    else:
        user_content = f"{_MULTIDOC_PRECISION_GUIDE}\n\n{joined}\n\n질문: {query}"

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]
    return {
        "question": query,
        "messages": messages,
        "contexts": contexts,
        "context_sha256": text_hash(joined),
        "retrieved_document_ids": retrieved_document_ids
        if retrieved_document_ids is not None
        else [ev["doc_id"] for ev in selected_evs],
        "stripped_header_artifact": is_stripped_header_artifact(query, contexts),
    }
