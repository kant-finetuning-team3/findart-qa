"""표 불변식 Small-to-Big 문맥 조립 및 H3 1-Hop 구조 DB 확장 모듈."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.baseline import load_baseline
from src.evaluation.io import text_hash
from src.evaluation.reporting import is_stripped_header_artifact
from src.rag.crag.chunking import Chunk
from src.rag.crag.hybrid_retriever import DocCandidate
from src.rag.crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    tokenize_hybrid_lexical,
)
from src.rag.parsing import allocate_char_budgets, build_p0_multidoc_user_content

_MULTIDOC_GUIDE = (
    "다음은 질문과 관련해 검색된 상위 후보 공시 문서들입니다. "
    "질문의 대상 회사·항목과 일치하는 후보 문서만 근거로 삼아 답하고, "
    "근거가 없으면 문서에 근거가 없다고 답하세요."
)
_RATIO_OR_TOTAL_RE = re.compile(r"비중|비율|점유율|합계|총계|소계|전체|총\s*매출|증감|대비|차이")
_RARE_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9&./-]{1,}|[가-힣]{2,}|\d+(?:[./]\d+)?")
_GENERIC_STOPWORDS = {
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


def _rare_query_weights(
    query: str,
    filing: FilingStructure,
    idf_map: dict[str, float] | None,
) -> dict[str, float]:
    """질문에서 일반 질의어를 제외한 고-IDF 변별 토큰과 가중치를 계산한다."""
    weights: dict[str, float] = {}
    for w in (m.lower() for m in _RARE_WORD_RE.findall(query)):
        if w in _GENERIC_STOPWORDS or len(w) < 2:
            continue
        for tok in tokenize_hybrid_lexical(w):
            if tok in _GENERIC_STOPWORDS or len(tok) < 2 or tok not in filing.local_idf:
                continue
            base_w = float(idf_map[tok]) if (idf_map and tok in idf_map) else 3.0
            if not ("가" <= tok[0] <= "힣"):
                base_w *= 1.35
            elif len(tok) >= 3:
                base_w *= 1.2
            if base_w >= 2.0:
                weights[tok] = max(weights.get(tok, 0.0), base_w)
    return weights


def _joined_raw_length(raw_lines: list[str], indices: list[int]) -> int:
    """0-based 줄 인덱스 목록을 줄바꿈으로 결합했을 때의 원문 문자 길이를 계산한다."""
    if not indices:
        return 0
    return sum(len(raw_lines[i]) for i in indices) + len(indices) - 1


def _table_prefix_for_line(
    filing: FilingStructure,
    line_idx: int,
    *,
    include_heading: bool = True,
) -> list[int]:
    """특정 줄 앞에 반드시 보존해야 할 소제목·단위·표 머리글·상위 그룹행 인덱스를 반환한다."""
    prefix: list[int] = []
    if include_heading and filing.line_section_ancestors[line_idx]:
        prefix.append(filing.line_section_ancestors[line_idx][-1])
    tbl = filing.line_to_table.get(line_idx)
    if tbl is not None:
        if tbl.unit_line is not None and tbl.unit_line < line_idx:
            prefix.append(tbl.unit_line)
        for hi in tbl.header_lines:
            if hi < line_idx:
                prefix.append(hi)
        if line_idx in tbl.row_groups and tbl.row_groups[line_idx] < line_idx:
            prefix.append(tbl.row_groups[line_idx])
    return sorted(set(i for i in prefix if 0 <= i < len(filing.raw_lines)))


def _fit_prefix_within_budget(
    filing: FilingStructure,
    start_idx: int,
    max_chars: int,
) -> list[int]:
    """예산 범위 안에서 소제목→단위→표머리글·상위행 순으로 우선 보존할 접두 줄을 선택한다."""
    raw_lines = filing.raw_lines
    heading = [anc for anc in filing.line_section_ancestors[start_idx] if anc < start_idx]
    tbl = filing.line_to_table.get(start_idx)
    unit = (
        [tbl.unit_line]
        if tbl is not None and tbl.unit_line is not None and tbl.unit_line < start_idx
        else []
    )
    headers = [hi for hi in tbl.header_lines if hi < start_idx] if tbl is not None else []
    group_row = (
        [tbl.row_groups[start_idx]]
        if tbl is not None and start_idx in tbl.row_groups and tbl.row_groups[start_idx] < start_idx
        else []
    )

    candidates = (
        heading + unit + headers + group_row,
        unit + headers + group_row,
        headers + group_row,
        headers,
        [],
    )
    for grp in candidates:
        uniq = sorted(set(grp))
        if _joined_raw_length(raw_lines, [*uniq, start_idx]) <= max_chars:
            return uniq
    return []


def assemble_small_to_big_excerpt(
    filing: FilingStructure,
    query: str,
    hit_chunks: list[Chunk],
    max_chars: int,
    *,
    idf_map: dict[str, float] | None = None,
) -> tuple[str, list[int]]:
    """질의 어휘 점수 + RRF 대표 청크 보너스를 결합해 표 불변식을 보존하는 연속 발췌를 생성한다."""
    raw_lines = filing.raw_lines
    n_lines = len(raw_lines)
    if n_lines == 0:
        return "", []
    if len(filing.raw_text) <= max_chars:
        return filing.raw_text, [i + 1 for i, ln in enumerate(raw_lines) if ln.strip()]

    q_tokens = set(tokenize_hybrid_lexical(query))
    weights = {
        tok: (float(idf_map[tok]) if idf_map and tok in idf_map else 1.0) for tok in q_tokens
    }

    # 1순위·2순위 대표 청크 구간에 시맨틱 보너스를 부여해 동의어 표·문단이 밀려나지 않게 한다.
    chunk_bonus = [0.0] * n_lines
    for rank_idx, ch in enumerate(hit_chunks[:2]):
        bonus = 2.5 if rank_idx == 0 else 1.1
        for li in range(max(0, ch.start_line), min(n_lines, ch.end_line)):
            chunk_bonus[li] = max(chunk_bonus[li], bonus)

    line_scores = [
        sum(weights[tok] for tok in (q_tokens & filing.line_tokens[i])) + chunk_bonus[i]
        for i in range(n_lines)
    ]

    # 최고 점수 연속 구간을 슬라이딩 윈도우로 탐색한다.
    best_key: tuple[float, int, int] | None = None
    best_span: tuple[list[int], int, int] = ([], 0, 0)
    end = 0
    win_chars = 0
    win_score = 0.0

    for start in range(n_lines):
        if end < start:
            end = start
            win_chars = 0
            win_score = 0.0

        prefix = _fit_prefix_within_budget(filing, start, max_chars)
        pre_len = (_joined_raw_length(raw_lines, prefix) + 1) if prefix else 0
        pre_score = sum(line_scores[idx] for idx in prefix)

        while end > start and pre_len + win_chars - 1 > max_chars:
            end -= 1
            win_chars -= len(raw_lines[end]) + 1
            win_score -= line_scores[end]

        while end < n_lines:
            added = len(raw_lines[end]) + 1
            if pre_len + win_chars + added - 1 > max_chars:
                break
            win_chars += added
            win_score += line_scores[end]
            end += 1

        if end > start:
            total_score = round(win_score + pre_score, 9)
            key = (total_score, (end - start) if total_score > 0 else 0, -start)
            if best_key is None or key > best_key:
                best_key = key
                best_span = (prefix, start, end)

        if end > start:
            win_chars -= len(raw_lines[start]) + 1
            win_score -= line_scores[start]

    if best_key is None:
        best_line = max(range(n_lines), key=lambda i: (line_scores[i], -i))
        text = raw_lines[best_line][:max_chars]
        lines_1based = [best_line + 1] if text == raw_lines[best_line].strip() else []
        return text, lines_1based

    cur_prefix, cur_start, cur_end = best_span
    win_set = set(range(cur_start, cur_end))

    # 선택 구간에 포함된 표의 합계행(비율/비중/합계 질의 시)과 연결 각주를 예산 안에서 추가 보존한다.
    need_totals = bool(_RATIO_OR_TOTAL_RE.search(query))
    extra_suffix: list[int] = []
    seen_tables = {filing.line_to_table[i].table_id for i in win_set if i in filing.line_to_table}
    for tid in sorted(seen_tables):
        tbl = filing.tables[tid]
        if need_totals:
            for tr in tbl.total_rows:
                if tr not in win_set:
                    extra_suffix.append(tr)
        for ri in sorted(win_set):
            if ri in tbl.footnote_links:
                for ni in tbl.footnote_links[ri]:
                    if ni not in win_set:
                        extra_suffix.append(ni)
        # 일반 각주가 소수(1~2줄)이면 함께 보존한다.
        if len(tbl.note_lines) <= 2:
            for ni in tbl.note_lines:
                if ni not in win_set:
                    extra_suffix.append(ni)

    extra_suffix = sorted(set(extra_suffix))
    kept_suffix: list[int] = []
    if extra_suffix:
        trial_prefix = list(cur_prefix)
        trial_start = cur_start
        trial_end = cur_end

        def _merged(pre: list[int], s_i: int, e_i: int, suf: list[int]) -> list[int]:
            return sorted(set(pre) | set(range(s_i, e_i)) | set(suf))

        while (
            _joined_raw_length(
                raw_lines, _merged(trial_prefix, trial_start, trial_end, extra_suffix)
            )
            > max_chars
            and trial_end - trial_start > 1
        ):
            if line_scores[trial_start] <= line_scores[trial_end - 1]:
                trial_start += 1
                trial_prefix = _fit_prefix_within_budget(filing, trial_start, max_chars)
            else:
                trial_end -= 1

        if (
            _joined_raw_length(
                raw_lines, _merged(trial_prefix, trial_start, trial_end, extra_suffix)
            )
            <= max_chars
        ):
            cur_prefix, cur_start, cur_end = trial_prefix, trial_start, trial_end
            kept_suffix = extra_suffix
        else:
            for ni in extra_suffix:
                cand = [*kept_suffix, ni]
                if (
                    _joined_raw_length(raw_lines, _merged(cur_prefix, cur_start, cur_end, cand))
                    <= max_chars
                ):
                    kept_suffix = cand

    selected_set = set(cur_prefix) | set(range(cur_start, cur_end)) | set(kept_suffix)

    # 문서가 예산으로 잘린 경우, 멀리 떨어진 대형 표 일치 행과 동일 문서 내 미커버 핵심어 앵커를
    # 윈도우 내 저점수 비핵심 줄과 교체해 비교·목록형 누락을 추가 비용 없이 보완한다.
    rare_w = _rare_query_weights(query, filing, idf_map)
    if rare_w:
        protected = set(cur_prefix) | set(kept_suffix)
        for tid in sorted(seen_tables):
            tbl = filing.tables[tid]
            if tbl.unit_line is not None and tbl.unit_line in selected_set:
                protected.add(tbl.unit_line)
            protected.update(hi for hi in tbl.header_lines if hi in selected_set)

        def _rare_score(li: int) -> float:
            return sum(rare_w[t] for t in (filing.line_tokens[li] & set(rare_w)))

        def _swap_in(add_lines: set[int]) -> bool:
            new_only = add_lines - selected_set
            if not new_only:
                return False
            trial = set(selected_set | new_only)
            if _joined_raw_length(raw_lines, sorted(trial)) <= max_chars:
                selected_set.update(new_only)
                protected.update(new_only)
                return True
            # 교체 후보: 보호 집합·추가 집합·강한 핵심어 일치 줄을 제외한 저점수 줄부터 제거
            add_score = sum(_rare_score(li) for li in new_only)
            evictable = sorted(
                (i for i in selected_set if i not in protected and i not in new_only),
                key=lambda i: (_rare_score(i), line_scores[i], -i),
            )
            evicted: set[int] = set()
            evicted_rare = 0.0
            for cand_i in evictable:
                if _joined_raw_length(raw_lines, sorted(trial - evicted)) <= max_chars:
                    break
                r_sc = _rare_score(cand_i)
                # 추가하려는 앵커보다 더 강한 핵심어 줄을 밀어내지 않도록 상한을 둔다.
                if evicted_rare + r_sc >= add_score and add_score > 0:
                    break
                evicted.add(cand_i)
                evicted_rare += r_sc
            final_set = trial - evicted
            if _joined_raw_length(raw_lines, sorted(final_set)) <= max_chars:
                selected_set.clear()
                selected_set.update(final_set)
                protected.update(new_only)
                return True
            return False

        # (1) 대형 표(>25행) 내 윈도우 바깥의 질의 핵심어 일치 행 수확
        for tid in sorted(seen_tables):
            tbl = filing.tables[tid]
            tbl_rows = tbl.end_line - tbl.start_line
            if tbl_rows <= 25:
                continue
            row_freqs: Counter[str] = Counter()
            for r in range(tbl.start_line, tbl.end_line):
                if r not in tbl.header_lines:
                    row_freqs.update(filing.line_tokens[r] & set(rare_w))
            max_freq = max(3, int(tbl_rows * 0.45))
            cand_rows: list[tuple[float, int]] = []
            for r in range(tbl.start_line, tbl.end_line):
                if r in selected_set or r in tbl.header_lines:
                    continue
                matched = [
                    t for t in (filing.line_tokens[r] & set(rare_w)) if row_freqs[t] <= max_freq
                ]
                if not matched:
                    continue
                sc = sum(rare_w[t] for t in matched)
                if len(matched) >= 2 or sc >= 4.0:
                    cand_rows.append((sc, r))
            cand_rows.sort(key=lambda x: (-x[0], x[1]))
            if cand_rows:
                top_sc = cand_rows[0][0]
                pulled = 0
                for sc, r in cand_rows:
                    if pulled >= 20 or sc < top_sc * 0.55:
                        break
                    add_s = {r}
                    if r in tbl.row_groups:
                        add_s.add(tbl.row_groups[r])
                    if r in tbl.footnote_links:
                        add_s.update(tbl.footnote_links[r])
                    if _swap_in(add_s):
                        pulled += 1

        # (2) 동일 문서 내 완전히 누락된 희귀 질의 핵심어 앵커 보강(최대 2회)
        for _ in range(2):
            covered: set[str] = set()
            for i in selected_set:
                covered.update(filing.line_tokens[i])
            uncovered = {t: w for t, w in rare_w.items() if t not in covered}
            if not uncovered:
                break
            best_i, best_sc = -1, 0.0
            for i in range(n_lines):
                if i in selected_set or not raw_lines[i].strip():
                    continue
                hit = filing.line_tokens[i] & set(uncovered)
                if not hit:
                    continue
                sc = sum(uncovered[t] for t in hit)
                if sc > best_sc and (len(hit) >= 2 or sc >= 3.6):
                    best_sc, best_i = sc, i
            if best_i < 0:
                break
            anchor_add: set[int] = {best_i}
            anchor_add.update(filing.line_section_ancestors[best_i])
            t2 = filing.line_to_table.get(best_i)
            if t2 is not None:
                if t2.unit_line is not None:
                    anchor_add.add(t2.unit_line)
                anchor_add.update(t2.header_lines)
                if best_i in t2.row_groups:
                    anchor_add.add(t2.row_groups[best_i])
                if t2.end_line - t2.start_line <= 10:
                    anchor_add.update(range(t2.start_line, t2.end_line))
                    anchor_add.update(t2.note_lines)
                else:
                    for off in (-1, 1, 2):
                        nb = best_i + off
                        if t2.start_line <= nb < t2.end_line:
                            anchor_add.add(nb)
            else:
                for off in (-1, 1, 2):
                    nb = best_i + off
                    if 0 <= nb < n_lines and raw_lines[nb].strip():
                        anchor_add.add(nb)
            if not _swap_in(anchor_add):
                break

    selected = sorted(selected_set)
    excerpt = "\n".join(raw_lines[i] for i in selected)
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars]
    # score_retrieval/오프라인 검증과 호환되도록 실제 발췌에 온전히 포함된 1-based 줄 번호를 기록한다.
    full_lines = [
        i + 1 for i in selected if raw_lines[i].strip() and raw_lines[i].strip() in excerpt
    ]
    return excerpt, full_lines


def assemble_sections_or_tables_excerpt(
    filing: FilingStructure,
    query: str,
    *,
    section_ids: list[int] | None = None,
    table_ids: list[int] | None = None,
    max_chars: int = 5200,
    fallback_chunks: list[Chunk] | None = None,
    idf_map: dict[str, float] | None = None,
) -> tuple[str, list[int]]:
    """Luna가 지정한 유효 절·표 ID 집합과 표 불변식을 결합해 원문 발췌를 조립한다."""
    raw_lines = filing.raw_lines
    if len(filing.raw_text) <= max_chars:
        return filing.raw_text, [i + 1 for i, ln in enumerate(raw_lines) if ln.strip()]

    target_indices: set[int] = set()
    for sid in section_ids or ():
        if 0 <= sid < len(filing.sections):
            sec = filing.sections[sid]
            target_indices.update(range(sec.start_line, sec.end_line))
    for tid in table_ids or ():
        if 0 <= tid < len(filing.tables):
            tbl = filing.tables[tid]
            if tbl.unit_line is not None:
                target_indices.add(tbl.unit_line)
            target_indices.update(range(tbl.start_line, tbl.end_line))
            target_indices.update(tbl.note_lines)

    if not target_indices:
        return assemble_small_to_big_excerpt(
            filing, query, fallback_chunks or [], max_chars, idf_map=idf_map
        )

    ordered = sorted(target_indices)
    # 지정된 절·표 전체가 예산 이내면 원문 그대로 반환한다.
    if _joined_raw_length(raw_lines, ordered) <= max_chars:
        excerpt = "\n".join(raw_lines[i] for i in ordered)
        return excerpt, [i + 1 for i in ordered if raw_lines[i].strip()]

    # 예산 초과 시 지정된 구간 내 줄만 높은 가중치로 슬라이딩 발췌해 표 불변식을 유지한다.
    pseudo_chunks = list(fallback_chunks or ())
    if ordered:
        pseudo_chunks.insert(
            0,
            Chunk(
                chunk_id=-1,
                doc_idx=0,
                document_id=filing.document_id,
                kind="focused",
                start_line=ordered[0],
                end_line=ordered[-1] + 1,
                anchor_line=ordered[0],
                section_id=filing.line_to_section.get(ordered[0], 0),
                table_id=None,
                contextual_text="",
            ),
        )
    return assemble_small_to_big_excerpt(filing, query, pseudo_chunks, max_chars, idf_map=idf_map)


def expand_document_context(
    filing: FilingStructure,
    current_lines_1based: list[int],
    *,
    action: str,
    target_id: int | None = None,
    query: str = "",
    max_chars: int = 5200,
) -> tuple[str, list[int]]:
    """H3 Bounded CRAG: SQLite 구조 DB 메타데이터를 이용해 최대 1-Hop 결정론적 확장을 수행한다."""
    raw_lines = filing.raw_lines
    n_lines = len(raw_lines)
    if len(filing.raw_text) <= max_chars:
        return filing.raw_text, [i + 1 for i, ln in enumerate(raw_lines) if ln.strip()]

    cur_zero = {li - 1 for li in current_lines_1based if 1 <= li <= n_lines}
    added: set[int] = set(cur_zero)

    if action == "expand_table_totals":
        # 현재 발췌에 걸친 표 또는 지정 table_id의 합계행·단위·헤더·각주를 추가한다.
        target_tids = (
            {target_id}
            if target_id is not None and 0 <= target_id < len(filing.tables)
            else {filing.line_to_table[i].table_id for i in cur_zero if i in filing.line_to_table}
        )
        for tid in target_tids:
            tbl = filing.tables[tid]
            if tbl.unit_line is not None:
                added.add(tbl.unit_line)
            added.update(tbl.header_lines)
            added.update(tbl.total_rows)
            added.update(tbl.note_lines)
            # 행 수가 적당하면 표 전체를 병합한다.
            if tbl.end_line - tbl.start_line <= 45:
                added.update(range(tbl.start_line, tbl.end_line))

    elif action == "expand_footnotes":
        target_tids = (
            {target_id}
            if target_id is not None and 0 <= target_id < len(filing.tables)
            else {filing.line_to_table[i].table_id for i in cur_zero if i in filing.line_to_table}
        )
        for tid in target_tids:
            tbl = filing.tables[tid]
            added.update(tbl.note_lines)
            if tbl.unit_line is not None:
                added.add(tbl.unit_line)
            # 표 직후 12줄까지의 설명 문단도 함께 탐색한다.
            for probe in range(tbl.end_line, min(n_lines, tbl.end_line + 12)):
                if filing.line_to_table.get(probe) is None and raw_lines[probe].strip():
                    added.add(probe)
                else:
                    break

    elif action == "expand_adjacent_section":
        if target_id is not None and 0 <= target_id < len(filing.sections):
            sids = [target_id, max(0, target_id - 1), min(len(filing.sections) - 1, target_id + 1)]
        else:
            cur_sids = sorted({filing.line_to_section.get(i, 0) for i in cur_zero})
            sids = []
            for sid in cur_sids:
                sids.extend([max(0, sid - 1), sid, min(len(filing.sections) - 1, sid + 1)])
        for sid in dict.fromkeys(sids):
            sec = filing.sections[sid]
            added.update(range(sec.start_line, sec.end_line))

    else:
        # 기본 확장: 현재 줄 앞뒤 15줄 및 속한 절 전체 포함 시도
        if cur_zero:
            lo = max(0, min(cur_zero) - 15)
            hi = min(n_lines, max(cur_zero) + 16)
            added.update(range(lo, hi))

    ordered = sorted(added)
    if _joined_raw_length(raw_lines, ordered) <= max_chars:
        excerpt = "\n".join(raw_lines[i] for i in ordered)
        return excerpt, [i + 1 for i in ordered if raw_lines[i].strip()]

    # 예산 초과 시 새로 추가된 줄과 기존 줄 중 질의 관련성이 높은 부분으로 재조립한다.
    chunk_hint = [
        Chunk(
            chunk_id=-1,
            doc_idx=0,
            document_id=filing.document_id,
            kind="expanded",
            start_line=ordered[0],
            end_line=ordered[-1] + 1,
            anchor_line=ordered[0],
            section_id=filing.line_to_section.get(ordered[0], 0),
            table_id=None,
            contextual_text="",
        )
    ]
    return assemble_small_to_big_excerpt(filing, query, chunk_hint, max_chars)


def assemble_multidoc_payload(
    candidates: list[DocCandidate],
    catalog: StructureCatalog,
    query: str,
    *,
    top_n: int = 3,
    total_budget: int = 10800,
    shares: tuple[float, ...] = (0.48, 0.30, 0.22),
    max_doc_chars: int = 5200,
    idf_map: dict[str, float] | None = None,
    selection_overrides: dict[str, dict[str, Any]] | None = None,
    baseline: dict[str, Any] | None = None,
    retrieved_document_ids: list[str] | None = None,
    service_mode: bool = False,
) -> dict[str, Any]:
    """선택된 후보 문서들을 src/rag/bm25.py 호환 [후보 문서 k] 포맷과 메시지로 조립한다."""
    selected = candidates[: max(top_n, 1)]
    if not selected:
        return {
            "question": query,
            "messages": [],
            "contexts": [],
            "context_sha256": text_hash(""),
            "retrieved_document_ids": retrieved_document_ids or [],
            "stripped_header_artifact": False,
        }

    filings = [catalog.filings_by_id[c.document_id] for c in selected]
    raw_lengths = [len(f.raw_text) for f in filings]
    # Pruner로 후보가 1~2문서로 줄면 총 예산 범위 안에서 문서당 캡을 7,000자까지 열어 끝단 절단을 방지한다.
    effective_doc_cap = (
        min(total_budget, max(max_doc_chars, 7000))
        if len(selected) <= 2
        else min(total_budget, max_doc_chars)
    )
    shares_eff = (0.55, 0.45) if len(selected) == 2 else shares
    if len(selected) == 1:
        budgets = [min(raw_lengths[0], effective_doc_cap)]
    else:
        budgets = [
            min(b, effective_doc_cap)
            for b in allocate_char_budgets(raw_lengths, total_budget, shares_eff)
        ]

    contexts: list[dict[str, Any]] = []
    for rank_idx, (cand, filing, budget) in enumerate(
        zip(selected, filings, budgets, strict=True), 1
    ):
        override = (selection_overrides or {}).get(cand.document_id)
        if override and (override.get("section_ids") or override.get("table_ids")):
            excerpt, full_lines = assemble_sections_or_tables_excerpt(
                filing,
                query,
                section_ids=override.get("section_ids"),
                table_ids=override.get("table_ids"),
                max_chars=budget,
                fallback_chunks=cand.top_chunks,
                idf_map=idf_map,
            )
        else:
            excerpt, full_lines = assemble_small_to_big_excerpt(
                filing, query, cand.top_chunks, budget, idf_map=idf_map
            )

        prefix = (
            f"문서 제목: {filing.title}\n\n"
            if len(selected) == 1
            else f"[후보 문서 {rank_idx}] 문서 제목: {filing.title}\n"
        )
        full_text = f"{prefix}{excerpt}"
        contexts.append(
            {
                "document_id": cand.document_id,
                "text": full_text,
                "excerpt": excerpt,
                "full_source_lines": full_lines,
                "source_references": cand.source_references,
            }
        )

    joined = "\n\n".join(c["text"] for c in contexts)
    base_cfg = load_baseline() if baseline is None else baseline
    sys_prompt = base_cfg["prompt"]["system_prompt"]

    if len(selected) == 1:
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
        user_content = f"{_MULTIDOC_GUIDE}\n\n{joined}\n\n질문: {query}"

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
        else [c.document_id for c in candidates],
        "stripped_header_artifact": is_stripped_header_artifact(query, contexts),
    }
