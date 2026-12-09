"""줄 번호 범위(line_ranges) 기반 정밀 발췌 및 표 불변식 자동 조립 모듈."""

from __future__ import annotations

import re
from typing import Any

from experimentals.u_10o0o.rag.adaptive_crag.assembler import (
    assemble_small_to_big_excerpt,
)
from experimentals.u_10o0o.rag.adaptive_crag.chunking import Chunk
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    tokenize_hybrid_lexical,
)
from src.baseline import load_baseline
from src.evaluation.io import text_hash
from src.evaluation.reporting import is_stripped_header_artifact
from src.rag import _allocate_char_budgets

_MULTIDOC_PRECISION_GUIDE = (
    "다음은 질문과 관련해 정밀 발췌된 후보 공시 근거들입니다. "
    "질문의 대상 회사·항목·기간과 일치하는 근거만 사용해 정확히 답하고, "
    "근거가 없으면 문서에 근거가 없다고 답하세요."
)
_RATIO_OR_TOTAL_RE = re.compile(
    r"비중|비율|점유율|합계|총계|소계|전체|총\s*매출|증감|대비|차이|합산"
)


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
            parts = [f"table_id={tbl.table_id}(L{tbl.start_line+1}~L{tbl.end_line})"]
            if tbl.unit_line is not None:
                parts.append(f"단위=L{tbl.unit_line+1}")
            if tbl.total_rows:
                parts.append("합계행=" + ",".join(f"L{r+1}" for r in tbl.total_rows[:3]))
            if tbl.note_lines:
                parts.append(f"각주=L{tbl.note_lines[0]+1}~L{tbl.note_lines[-1]+1}")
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

    # balanced 정책: 원래 짧은 문서(<= min(2600, max_chars))는 60~400자 과절단을 막기 위해 전문 보존한다.
    if span_policy == "balanced" and len(filing.raw_text) <= min(2600, max_chars):
        return filing.raw_text, [
            i + 1 for i, ln in enumerate(raw_lines) if ln.strip()
        ]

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

    # 표 불변식(소제목, 단위, 표 머리글, 상위 그룹행, 연결 각주, 필요 시 합계행)을 자동 부착한다.
    # 소형·중형 표(<= 25행)는 부분 행만 잘리지 않도록 표 전체 + 단위 + 각주를 원자 단위로 보존한다.
    need_totals = bool(_RATIO_OR_TOTAL_RE.search(query))
    invariant_zero: set[int] = set()
    touched_tables: set[int] = set()

    for idx in sorted(core_zero):
        if filing.line_section_ancestors[idx]:
            invariant_zero.add(filing.line_section_ancestors[idx][-1])
        tbl = filing.line_to_table.get(idx)
        if tbl is not None:
            touched_tables.add(tbl.table_id)
            if tbl.unit_line is not None:
                invariant_zero.add(tbl.unit_line)
            invariant_zero.update(tbl.header_lines)
            if idx in tbl.row_groups:
                invariant_zero.add(tbl.row_groups[idx])
            if idx in tbl.footnote_links:
                invariant_zero.update(tbl.footnote_links[idx])

    for tid in sorted(touched_tables):
        tbl = filing.tables[tid]
        tbl_rows = tbl.end_line - tbl.start_line
        if tbl_rows <= 25:
            # 25행 이하 소형·중형 표는 전체 행·단위·각주를 통째로 보존해 행 누락을 차단한다.
            invariant_zero.update(range(tbl.start_line, tbl.end_line))
            invariant_zero.update(tbl.note_lines)
        else:
            if need_totals and tbl.total_rows:
                invariant_zero.update(tbl.total_rows)
            if len(tbl.note_lines) <= 3:
                invariant_zero.update(tbl.note_lines)
            # 대형 표도 커밋된 행 앞뒤 2행을 추가해 인접 비교행 손실을 방지한다.
            for idx in sorted(core_zero):
                if filing.line_to_table.get(idx) == tbl:
                    for off in (-2, -1, 1, 2):
                        nb = idx + off
                        if tbl.start_line <= nb < tbl.end_line:
                            invariant_zero.add(nb)

    # 비표 서술 줄은 빈 줄·소제목·표 경계까지 온전한 문단 단위로 확장한다(최대 ±8줄).
    # balanced 정책에서는 커밋된 줄이 속한 논리 절 전체가 2,200자 이내면 절 전체를 보존하고,
    # 최종 스팬이 지나치게 짧으면(< 900자) 커밋 중심 주변 문맥을 부드럽게 보강해 행 누락을 줄인다.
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
            if lo > sec.start_line and raw_lines[lo - 1].strip() == "" and lo - 2 >= sec.start_line:
                if lo - 2 in filing.line_section_ancestors[idx]:
                    pad_zero.add(lo - 2)

    combined = sorted(core_zero | invariant_zero | pad_zero)
    if span_policy == "balanced" and _joined_length(raw_lines, combined) < 1100:
        # 발췌가 너무 좁아 인접 항목·조건을 놓치지 않도록 커밋 범위 앞뒤를 최대 1,600자까지 확장한다.
        lo = min(combined)
        hi = max(combined)
        cur = set(combined)
        target_floor = min(1600, max_chars)
        while _joined_length(raw_lines, sorted(cur)) < target_floor and (lo > 0 or hi < n_lines - 1):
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
        combined = sorted(core_zero | invariant_zero)

    if _joined_length(raw_lines, combined) > max_chars:
        # 여전히 예산을 넘으면 불변식(헤더·단위)을 고정하고 핵심 줄을 질의 점수로 선별 축소한다.
        q_tokens = set(tokenize_hybrid_lexical(query))
        must_keep = set(invariant_zero)
        removable = sorted(
            (core_zero - must_keep),
            key=lambda i: (len(q_tokens & filing.line_tokens[i]), -i),
        )
        cur_set = set(combined)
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
                and filing.line_to_table[prev_idx].table_id
                == filing.line_to_table[idx].table_id
            )
            if not same_table and rendered_parts and rendered_parts[-1] != "":
                rendered_parts.append("")
        rendered_parts.append(raw_lines[idx])
        prev_idx = idx

    excerpt = "\n".join(rendered_parts)
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars]

    full_lines = [
        i + 1
        for i in combined
        if raw_lines[i].strip() and raw_lines[i].strip() in excerpt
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
    single_doc_max_chars: int = 3200,
    multi_doc_total_chars: int = 5200,
    multi_doc_per_doc_cap: int = 2400,
    span_policy: str = "balanced",
    baseline: dict[str, Any] | None = None,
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
        if span_policy == "balanced" and len(selected_evs) == 2 and not selected_evs[1].get("line_ranges"):
            # 주 문서(Luna 커밋)는 최대 2,800자, 검색 보조 2위 문서는 1,200자로 비대칭 캡을 적용해 노이즈를 억제한다.
            budgets = [min(raw_lens[0], 2800), min(raw_lens[1], 1200)]
        else:
            shares = (0.60, 0.40) if len(selected_evs) == 2 else (0.48, 0.30, 0.22)
            budgets = [
                min(b, multi_doc_per_doc_cap)
                for b in _allocate_char_budgets(raw_lens, multi_doc_total_chars, shares)
            ]

    contexts: list[dict[str, Any]] = []
    for rank_idx, (ev, filing, budget) in enumerate(zip(selected_evs, filings, budgets), 1):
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
