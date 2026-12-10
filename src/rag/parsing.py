"""공시 문서 메타데이터 추출, 한국어 조사·바이그램 토큰화, 표·각주 판별 및 발췌 예산 배분 공통 기반 모듈."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from src.evaluation.io import require

# 한국어 어절 끝 조사 목록(긴 조사 우선 일치)
_KOREAN_PARTICLES = (
    "에서는",
    "에서의",
    "으로는",
    "에서",
    "으로",
    "에게",
    "까지",
    "부터",
    "에는",
    "의",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "에",
    "와",
    "과",
    "로",
    "도",
)
_EDGE_PUNCTUATION = ".,?!:;()[]{}'\"`~<>|·•※"

# 소제목, 표 구분선 및 표 하단 기준 각주 판별 정규식
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s\-:|]+\|?\s*$")
_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s*\S|\d+\.\s+\S|\(\d+\)\s*\S|[가-하]\.\s*\S|\([가-하]\)\s*\S"
    r"|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+\.\s+\S|[■□◆◇▶▷●○]\s*\S|\[[^\]]{1,40}\]\s*$)"
)
_FOOTNOTE_PREFIX_RE = re.compile(
    r"^(?:※|\*+|주\s*\d*\s*[\)\.:]|[\(\[]\s*주\s*\d*\s*[\)\]]|참고\s*[:\)]|비고\s*[:\)])"
)
_FOOTNOTE_KEYWORD_RE = re.compile(r"(?:별도|연결|단위|자체결산)")
_BASE_DATE_UNIT_RE = re.compile(r"^\([^)]{1,78}기준[^)]{0,78}\)$")


def strip_particle(token: str) -> str:
    """어간이 2글자 이상 남는 경우에 한해 어절 말미 한국어 조사를 1회 제거한다."""
    for particle in _KOREAN_PARTICLES:
        if len(token) > len(particle) + 1 and token.endswith(particle):
            return token[: -len(particle)]
    return token


def tokenize_korean_bigram(text: str) -> list[str]:
    """한국어 조사 제거 후 2글자 문자 바이그램으로 텍스트를 토큰화한다."""
    tokens: list[str] = []
    for raw in text.replace("|", " ").split():
        cleaned = raw.strip(_EDGE_PUNCTUATION)
        if not cleaned:
            continue
        stem = strip_particle(cleaned).lower()
        if len(stem) < 2:
            tokens.append(stem)
        else:
            tokens.extend(stem[i : i + 2] for i in range(len(stem) - 1))
    return tokens


def document_source_metadata(doc: dict[str, Any]) -> tuple[str, str, set[str]]:
    """문서의 source_references에서 고유 회사명, 슬래시 병기 공시유형, 회사 집합을 추출한다."""
    refs = doc.get("source_references") or []
    companies = sorted(
        {
            ref["company"].strip()
            for ref in refs
            if isinstance(ref, dict)
            and isinstance(ref.get("company"), str)
            and ref["company"].strip()
        }
    )
    doc_types = sorted(
        {
            ref["doc_type"].strip()
            for ref in refs
            if isinstance(ref, dict)
            and isinstance(ref.get("doc_type"), str)
            and ref["doc_type"].strip()
        }
    )
    company_label = " / ".join(companies) if companies else "미상"
    doc_types_label = " / ".join(doc_types)
    return company_label, doc_types_label, set(companies)


def format_document_title(doc: dict[str, Any]) -> str:
    """고유 회사명과 정렬·슬래시 병기된 모든 공시유형으로 문서 제목 문자열을 구성한다."""
    company_label, doc_types_label, _ = document_source_metadata(doc)
    return f"{company_label} {doc_types_label}".strip()


def _company_match_pattern(company: str) -> re.Pattern[str]:
    """영문·숫자 경계를 보호하는 기업명 탐색 정규식을 컴파일한다."""
    prefix = r"(?<![A-Za-z0-9])" if company[0].isascii() and company[0].isalnum() else ""
    suffix = r"(?![A-Za-z0-9])" if company[-1].isascii() and company[-1].isalnum() else ""
    flags = re.IGNORECASE if company.isascii() else 0
    return re.compile(prefix + re.escape(company) + suffix, flags)


def detect_filter_company(question: str, companies: Iterable[str]) -> str | None:
    """질문에서 단일 발행사가 명확히 지목된 경우에만 하드 필터 대상 회사명을 반환한다."""
    if not isinstance(question, str) or not question.strip():
        return None

    ordered = sorted(
        {c.strip() for c in companies if isinstance(c, str) and c.strip()},
        key=lambda name: (-len(name), name),
    )
    if not ordered:
        return None

    occupied: list[tuple[int, int]] = []
    matched: list[str] = []
    for company in ordered:
        pattern = _company_match_pattern(company)
        found_non_overlap = False
        for match in pattern.finditer(question):
            start, end = match.span()
            if any(start < prev_end and prev_start < end for prev_start, prev_end in occupied):
                continue
            occupied.append((start, end))
            found_non_overlap = True
        if found_non_overlap:
            matched.append(company)

    if len(matched) != 1:
        return None

    company = matched[0]
    escaped = re.escape(company)
    flags = re.IGNORECASE if company.isascii() else 0

    # 발행사 본인이 공시를 제출·발행한 주체로 명시되면 거래상대방 제외 규칙보다 우선한다.
    if re.search(escaped + r"(?:\s*\(주\))?\s*(?:이|가)\s*(?:제출|공시|발행)", question, flags):
        return company

    # 거래상대방·최대주주·투자대상·컨소시엄·지분 취득/매각 문맥은 발행사 하드 필터에서 제외한다.
    counterparty_patterns = (
        r"(?:최대주주인|거래상대방인|거래상대방은|투자대상인)\s*" + escaped,
        escaped
        + r"\s*(?:그룹\s*컨소시엄|(?:의\s*)?지분(?:을)?\s*(?:추가\s*)?(?:취득|매입|매각)|의\s*계열사\s*계\s*지분율)",
        r"(?:예시?|예를\s*들면)\s*[:：]\s*" + escaped,
    )
    if any(re.search(pat, question, flags) for pat in counterparty_patterns):
        return None
    return company


def is_table_line(line: str) -> bool:
    """마크다운 파이프 표 행 여부를 판별한다."""
    return line.lstrip().startswith("|")


def is_heading_line(line: str) -> bool:
    """마크다운·굵은 글씨·번호·한글 번호 소제목 여부를 판별한다."""
    stripped = line.strip()
    if not stripped or is_table_line(stripped):
        return False
    if stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4:
        return True
    return bool(_HEADING_RE.match(stripped))


def is_unit_line(line: str) -> bool:
    """표 상단 단위 또는 기준일 표기 줄 여부를 판별한다."""
    stripped = line.strip()
    if not stripped or is_table_line(stripped) or len(stripped) > 120:
        return False
    if "단위" in stripped:
        return True
    return bool(_BASE_DATE_UNIT_RE.match(stripped))


def is_footnote_line(line: str) -> bool:
    """표 하단 기준 각주(※, *, 주, 별도/연결/단위/자체결산) 여부를 판별한다."""
    stripped = line.strip()
    if not stripped or is_table_line(stripped) or is_heading_line(stripped):
        return False
    if _FOOTNOTE_PREFIX_RE.match(stripped):
        return True
    return len(stripped) <= 160 and bool(_FOOTNOTE_KEYWORD_RE.search(stripped))


def _compute_line_context(
    lines: list[str],
) -> list[tuple[int | None, int | None, list[int]]]:
    """각 줄에 대해 직전 소제목, 직전 단위 줄, 마크다운 표 머리글 줄 번호를 추적한다."""
    contexts: list[tuple[int | None, int | None, list[int]]] = []
    current_heading: int | None = None
    current_unit: int | None = None
    table_header: list[int] = []
    prev_table = False

    for idx, line in enumerate(lines):
        is_table = is_table_line(line)
        if is_table and not prev_table:
            table_header = [idx]
        elif is_table and len(table_header) == 1 and _TABLE_SEP_RE.match(line):
            table_header.append(idx)
        elif not is_table:
            table_header = []

        contexts.append((current_heading, current_unit, list(table_header) if is_table else []))

        if is_heading_line(line):
            current_heading = idx
            current_unit = None
        elif is_unit_line(line):
            current_unit = idx
        prev_table = is_table

    return contexts


def _fit_prefix_indices(
    start: int,
    lines: list[str],
    line_ctx: list[tuple[int | None, int | None, list[int]]],
    max_chars: int,
) -> list[int]:
    """시작 줄 이전에 보존할 소제목·단위·표 머리글 줄 번호를 예산 내에서 선택한다."""
    heading, unit, header = line_ctx[start]
    header_before = [h for h in header if h < start]
    unit_before = [unit] if unit is not None and unit < start else []
    heading_before = [heading] if heading is not None and heading < start else []

    # 전체 보존을 우선 시도하고, 예산이 극도로 작을 때만 소제목→단위→머리글 순으로 양보한다.
    candidates = (
        heading_before + unit_before + header_before,
        unit_before + header_before,
        header_before,
        [],
    )
    start_len = len(lines[start])
    for group in candidates:
        uniq = sorted(set(group))
        pre_len = sum(len(lines[idx]) + 1 for idx in uniq)
        if pre_len + start_len <= max_chars:
            return uniq
    return []


def _joined_length(lines: list[str], indices: Sequence[int]) -> int:
    """줄 번호 목록을 줄바꿈으로 결합했을 때의 정확한 문자 길이를 계산한다."""
    if not indices:
        return 0
    return sum(len(lines[idx]) for idx in indices) + len(indices) - 1


def focus_table_preserving_excerpt(
    text: str,
    query: str,
    max_chars: int,
    idf_map: dict[str, float] | None = None,
) -> str:
    """예산 초과 시 질의 밀집 구간과 직전 소제목·단위·표 머리글·하단 각주를 함께 보존한다."""
    require(max_chars > 0, "max_chars must be a positive integer")
    if len(text) <= max_chars:
        return text

    lines = text.splitlines()
    if not lines:
        return text[:max_chars]

    q_tokens = set(tokenize_korean_bigram(query))
    weights = {
        tok: (float(idf_map[tok]) if idf_map and tok in idf_map else 1.0) for tok in q_tokens
    }
    line_scores = [
        sum(weights[tok] for tok in (q_tokens & set(tokenize_korean_bigram(line))))
        for line in lines
    ]
    line_ctx = _compute_line_context(lines)
    num_lines = len(lines)

    best_key: tuple[float, int, int] | None = None
    best_span: tuple[list[int], int, int] = ([], 0, 0)
    end = 0
    win_chars = 0
    win_score = 0.0

    for start in range(num_lines):
        if end < start:
            end = start
            win_chars = 0
            win_score = 0.0

        prefix = _fit_prefix_indices(start, lines, line_ctx, max_chars)
        pre_len = sum(len(lines[idx]) + 1 for idx in prefix)
        pre_score = sum(line_scores[idx] for idx in prefix)

        while end > start and pre_len + win_chars - 1 > max_chars:
            end -= 1
            win_chars -= len(lines[end]) + 1
            win_score -= line_scores[end]

        while end < num_lines:
            added = len(lines[end]) + 1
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
            win_chars -= len(lines[start]) + 1
            win_score -= line_scores[start]

    if best_key is None:
        # 단일 줄 자체가 예산보다 긴 초장문은 최고 점수 줄을 예산만큼 안전 절단한다.
        best_line_idx = max(range(num_lines), key=lambda i: (line_scores[i], -i))
        return lines[best_line_idx][:max_chars]

    cur_prefix, cur_start, cur_end = best_span

    # 종료점 직후 3줄 이내의 표 하단 기준 각주를 탐색해 예산 안에서 함께 보존한다.
    suffix_candidates: list[int] = []
    for idx in range(cur_end, min(num_lines, cur_end + 3)):
        if is_heading_line(lines[idx]):
            break
        if is_footnote_line(lines[idx]):
            suffix_candidates.append(idx)

    kept_suffix: list[int] = []
    if suffix_candidates:
        trial_prefix = list(cur_prefix)
        trial_start = cur_start
        trial_end = cur_end

        def _combined_indices(
            pre_idx: list[int], s_idx: int, e_idx: int, suf_idx: list[int]
        ) -> list[int]:
            return sorted(set(pre_idx) | set(range(s_idx, e_idx)) | set(suf_idx))

        # 각주 포함 시 예산을 넘으면 본문 가장자리 저점수 줄을 축소해 공간을 확보한다.
        while (
            _joined_length(
                lines,
                _combined_indices(trial_prefix, trial_start, trial_end, suffix_candidates),
            )
            > max_chars
            and trial_end - trial_start > 1
        ):
            if line_scores[trial_start] <= line_scores[trial_end - 1]:
                trial_start += 1
                trial_prefix = _fit_prefix_indices(trial_start, lines, line_ctx, max_chars)
            else:
                trial_end -= 1

        if (
            _joined_length(
                lines,
                _combined_indices(trial_prefix, trial_start, trial_end, suffix_candidates),
            )
            <= max_chars
        ):
            cur_prefix, cur_start, cur_end = trial_prefix, trial_start, trial_end
            kept_suffix = suffix_candidates
        else:
            # 전체 각주가 들어가지 않으면 원 구간에 수용 가능한 각주 줄만 순차 추가한다.
            for idx in suffix_candidates:
                candidate = [*kept_suffix, idx]
                if (
                    _joined_length(
                        lines,
                        _combined_indices(cur_prefix, cur_start, cur_end, candidate),
                    )
                    <= max_chars
                ):
                    kept_suffix = candidate

    selected_indices = sorted(set(cur_prefix) | set(range(cur_start, cur_end)) | set(kept_suffix))
    excerpt = "\n".join(lines[idx] for idx in selected_indices)
    return excerpt[:max_chars] if len(excerpt) > max_chars else excerpt


def allocate_char_budgets(
    lengths: Sequence[int], total_budget: int, shares: Sequence[float]
) -> list[int]:
    """문서별 실제 길이와 비중(shares)에 따라 짧은 문서의 잔여 예산을 이월 배분한다."""
    count = len(lengths)
    if count == 0:
        return []
    weights = list(shares[:count])
    if len(weights) < count:
        weights.extend([weights[-1] if weights else 1.0] * (count - len(weights)))
    weight_sum = sum(weights) or float(count)

    alloc = [int(total_budget * (weight / weight_sum)) for weight in weights]
    alloc[0] += total_budget - sum(alloc)

    for _ in range(count):
        surplus = 0
        needy: list[int] = []
        for idx, (doc_len, budget) in enumerate(zip(lengths, alloc, strict=True)):
            if doc_len < budget:
                surplus += budget - doc_len
                alloc[idx] = doc_len
            elif doc_len > budget:
                needy.append(idx)
        if surplus <= 0 or not needy:
            break
        needy_weight = sum(weights[idx] for idx in needy) or float(len(needy))
        distributed = 0
        for idx in needy:
            add = int(surplus * (weights[idx] / needy_weight))
            alloc[idx] += add
            distributed += add
        alloc[needy[0]] += surplus - distributed

    return [max(1, budget) for budget in alloc]


def build_p0_multidoc_user_content(
    titled_excerpts: Sequence[tuple[str, str]],
    question: str,
) -> str:
    """SFT P0 템플릿(문서 제목 / 본문 / 질문)에 정렬된 서비스용 사용자 메시지를 생성한다.

    메타 판정형 지시문으로 인한 14B 프롬프트 반향("후보 공시 모두 근거가 포함되어 있습니다")을
    차단하기 위해 추가 지시문 없이 `문서 제목 -> 본문 -> 질문` 구조를 유지한다.
    """
    items = [(str(title or "").strip(), str(excerpt or "")) for title, excerpt in titled_excerpts]
    if len(items) == 1:
        title, excerpt = items[0]
        header = f"문서 제목: {title}\n\n" if title else ""
        return f"{header}본문:\n{excerpt}\n\n질문: {question}"

    titles = ", ".join(dict.fromkeys(title for title, _ in items if title))
    sections = [
        f"[문서 {idx}] {title}\n{excerpt}" if title else f"[문서 {idx}]\n{excerpt}"
        for idx, (title, excerpt) in enumerate(items, 1)
    ]
    body = "\n\n".join(sections)
    header = f"문서 제목: {titles}\n\n" if titles else ""
    return f"{header}본문:\n{body}\n\n질문: {question}"


__all__ = [
    "allocate_char_budgets",
    "build_p0_multidoc_user_content",
    "detect_filter_company",
    "document_source_metadata",
    "focus_table_preserving_excerpt",
    "format_document_title",
    "is_footnote_line",
    "is_heading_line",
    "is_table_line",
    "is_unit_line",
    "strip_particle",
    "tokenize_korean_bigram",
]
