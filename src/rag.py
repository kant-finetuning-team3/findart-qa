"""표·복수 공시유형·문서 헤더 보존형 공용 BM25 RAG 검색 및 문맥 조립 모듈."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
import math
import re
from typing import Any

from src.baseline import load_baseline
from src.evaluation.io import require, text_hash
from src.evaluation.reporting import is_stripped_header_artifact

PRESET_TOP1_P0 = "top1_p0"
PRESET_TOP3_MULTIDOC = "top3_multidoc"
SUPPORTED_PRESETS = (PRESET_TOP1_P0, PRESET_TOP3_MULTIDOC)

DEFAULT_TOP1_MAX_CHARS = 5200
DEFAULT_TOP3_MAX_CHARS = 10800
DEFAULT_TOP3_SHARES = (0.48, 0.30, 0.22)
DEFAULT_BM25_K1 = 1.2
DEFAULT_BM25_B = 0.9
DEFAULT_RETRIEVE_K = 5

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

_MULTIDOC_USER_GUIDE = (
    "다음은 질문과 관련해 검색된 상위 후보 공시 문서들입니다. "
    "질문의 대상 회사·항목과 일치하는 후보 문서만 근거로 삼아 답하고, "
    "근거가 없으면 문서에 근거가 없다고 답하세요."
)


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


def _is_table_line(line: str) -> bool:
    """마크다운 파이프 표 행 여부를 판별한다."""
    return line.lstrip().startswith("|")


def _is_heading_line(line: str) -> bool:
    """마크다운·굵은 글씨·번호·한글 번호 소제목 여부를 판별한다."""
    stripped = line.strip()
    if not stripped or _is_table_line(stripped):
        return False
    if stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4:
        return True
    return bool(_HEADING_RE.match(stripped))


def _is_unit_line(line: str) -> bool:
    """표 상단 단위 또는 기준일 표기 줄 여부를 판별한다."""
    stripped = line.strip()
    if not stripped or _is_table_line(stripped) or len(stripped) > 120:
        return False
    if "단위" in stripped:
        return True
    return bool(_BASE_DATE_UNIT_RE.match(stripped))


def _is_footnote_line(line: str) -> bool:
    """표 하단 기준 각주(※, *, 주, 별도/연결/단위/자체결산) 여부를 판별한다."""
    stripped = line.strip()
    if not stripped or _is_table_line(stripped) or _is_heading_line(stripped):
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
        is_table = _is_table_line(line)
        if is_table and not prev_table:
            table_header = [idx]
        elif is_table and len(table_header) == 1 and _TABLE_SEP_RE.match(line):
            table_header.append(idx)
        elif not is_table:
            table_header = []

        contexts.append(
            (current_heading, current_unit, list(table_header) if is_table else [])
        )

        if _is_heading_line(line):
            current_heading = idx
            current_unit = None
        elif _is_unit_line(line):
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
        tok: (float(idf_map[tok]) if idf_map and tok in idf_map else 1.0)
        for tok in q_tokens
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
        if _is_heading_line(lines[idx]):
            break
        if _is_footnote_line(lines[idx]):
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
                trial_prefix = _fit_prefix_indices(
                    trial_start, lines, line_ctx, max_chars
                )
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
                candidate = kept_suffix + [idx]
                if (
                    _joined_length(
                        lines,
                        _combined_indices(cur_prefix, cur_start, cur_end, candidate),
                    )
                    <= max_chars
                ):
                    kept_suffix = candidate

    selected_indices = sorted(
        set(cur_prefix) | set(range(cur_start, cur_end)) | set(kept_suffix)
    )
    excerpt = "\n".join(lines[idx] for idx in selected_indices)
    return excerpt[:max_chars] if len(excerpt) > max_chars else excerpt


def _allocate_char_budgets(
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
        for idx, (doc_len, budget) in enumerate(zip(lengths, alloc)):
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


class BM25RetrieverAssembler:
    """한국어 조사 제거·바이그램 BM25 검색과 표·헤더 보존형 문맥 조립을 수행한다."""

    def __init__(
        self,
        docs: dict[str, dict[str, Any]] | Iterable[dict[str, Any]],
        *,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        baseline: dict[str, Any] | None = None,
    ) -> None:
        """공시 문서 코퍼스를 색인하고 BM25 IDF 테이블 및 발행사 카탈로그를 구축한다."""
        doc_list = list(docs.values()) if isinstance(docs, dict) else list(docs)
        require(bool(doc_list), "RAG 코퍼스에 색인할 문서가 없습니다.")

        self.k1 = float(k1)
        self.b = float(b)
        self._baseline = load_baseline() if baseline is None else baseline

        self._doc_ids: list[str] = []
        self._docs: dict[str, dict[str, Any]] = {}
        self._doc_company_labels: dict[str, str] = {}
        self._doc_type_labels: dict[str, str] = {}
        self._doc_titles: dict[str, str] = {}
        self._doc_companies: list[set[str]] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []

        doc_freq: Counter[str] = Counter()
        all_companies: set[str] = set()

        for doc in doc_list:
            doc_id = doc["document_id"]
            require(
                isinstance(doc_id, str) and bool(doc_id.strip()),
                "문서에 유효한 document_id가 필요합니다.",
            )
            require(doc_id not in self._docs, f"중복된 document_id입니다: {doc_id}")

            company_label, doc_types_label, company_set = document_source_metadata(doc)
            title = f"{company_label} {doc_types_label}".strip()
            indexed_text = f"{title}\n{doc['text']}" if title else doc["text"]
            tokens = tokenize_korean_bigram(indexed_text)
            tf = Counter(tokens)

            self._doc_ids.append(doc_id)
            self._docs[doc_id] = doc
            self._doc_company_labels[doc_id] = company_label
            self._doc_type_labels[doc_id] = doc_types_label
            self._doc_titles[doc_id] = title
            self._doc_companies.append(company_set)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(tokens))

            all_companies.update(company_set)
            for tok in tf:
                doc_freq[tok] += 1

        n_docs = len(self._doc_ids)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        if self._avgdl <= 0.0:
            self._avgdl = 1.0

        # 소규모 합성 코퍼스에서도 비음수 IDF가 유지되도록 BM25+ 평활화 로그를 사용한다.
        self._idf_map: dict[str, float] = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in doc_freq.items()
        }
        self._companies: tuple[str, ...] = tuple(sorted(all_companies))

    @property
    def idf_map(self) -> dict[str, float]:
        """색인 코퍼스의 토큰별 IDF 가중치 사전을 반환한다."""
        return self._idf_map

    @property
    def companies(self) -> tuple[str, ...]:
        """코퍼스에 등록된 정렬된 고유 발행사 목록을 반환한다."""
        return self._companies

    def detect_filter_company(self, question: str) -> str | None:
        """코퍼스 발행사 목록 기준으로 질문의 단일 하드 필터 발행사를 판별한다."""
        return detect_filter_company(question, self._companies)

    def _bm25_score(self, doc_idx: int, query_tokens: Sequence[str]) -> float:
        """단일 문서에 대한 BM25 점수를 계산한다."""
        tf_map = self._term_freqs[doc_idx]
        dl = self._doc_lens[doc_idx]
        norm = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
        score = 0.0
        for tok in query_tokens:
            tf = tf_map.get(tok, 0)
            if tf <= 0:
                continue
            idf = self._idf_map.get(tok, 0.0)
            score += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        return score

    def search(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """질문에 대해 BM25 순위, 적용된 발행사 필터, 상대 점수 격차(margin_gap)를 반환한다."""
        require(top_k > 0, "top_k must be a positive integer")
        filter_company = (
            self.detect_filter_company(question) if use_company_filter else None
        )
        if filter_company is not None:
            pool_indices = [
                idx
                for idx, comp_set in enumerate(self._doc_companies)
                if filter_company in comp_set
            ]
            if not pool_indices:
                filter_company = None
                pool_indices = list(range(len(self._doc_ids)))
        else:
            pool_indices = list(range(len(self._doc_ids)))

        query_tokens = tokenize_korean_bigram(question)
        scored = [
            (self._bm25_score(idx, query_tokens), idx) for idx in pool_indices
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))

        if not scored:
            margin_gap = 0.0
        elif len(scored) == 1:
            margin_gap = 1.0 if scored[0][0] > 0.0 else 0.0
        else:
            s1, s2 = scored[0][0], scored[1][0]
            margin_gap = 0.0 if s1 <= 0.0 else round(max(0.0, (s1 - s2) / s1), 6)

        top_results = [
            (self._doc_ids[idx], round(score, 6)) for score, idx in scored[:top_k]
        ]
        return {
            "results": top_results,
            "filter_company": filter_company,
            "margin_gap": margin_gap,
        }

    def assemble_top1_p0(
        self,
        question: str,
        *,
        max_chars: int = DEFAULT_TOP1_MAX_CHARS,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """단일문서 P0 호환 프리셋(top1_p0)의 메시지·헤더 포함 contexts·해시를 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 1),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        top_doc_id = retrieved_ids[0]
        doc = self._docs[top_doc_id]
        company_label = self._doc_company_labels[top_doc_id]
        doc_types_label = self._doc_type_labels[top_doc_id]
        title = self._doc_titles[top_doc_id]

        excerpt = focus_table_preserving_excerpt(
            doc["text"], question, max_chars=max_chars, idf_map=self._idf_map
        )
        context_text = f"문서 제목: {title}\n\n{excerpt}"
        contexts = [{"document_id": top_doc_id, "text": context_text}]
        context_sha256 = text_hash("\n\n".join(ctx["text"] for ctx in contexts))

        prompt_cfg = self._baseline["prompt"]
        raw_user = prompt_cfg["user_template"].format(
            company=company_label,
            doc_type=doc_types_label,
            context=excerpt,
            question=question,
        )
        # 공시유형이 비어 있을 때 제목 줄 끝 공백이 남지 않도록 정규화한다.
        user_content = raw_user.replace(
            f"문서 제목: {company_label} {doc_types_label}",
            f"문서 제목: {title}",
            1,
        )
        messages = [
            {"role": "system", "content": prompt_cfg["system_prompt"]},
            {"role": "user", "content": user_content},
        ]
        return {
            "preset": PRESET_TOP1_P0,
            "question": question,
            "messages": messages,
            "contexts": contexts,
            "context_sha256": context_sha256,
            "retrieved_document_ids": retrieved_ids,
            "filter_company": search_out["filter_company"],
            "margin_gap": search_out["margin_gap"],
            "stripped_header_artifact": is_stripped_header_artifact(
                question, contexts
            ),
        }

    def assemble_top3_multidoc(
        self,
        question: str,
        *,
        max_chars: int = DEFAULT_TOP3_MAX_CHARS,
        shares: Sequence[float] = DEFAULT_TOP3_SHARES,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """Top-3 다중 후보 프리셋(top3_multidoc)의 메시지·헤더 포함 contexts·해시를 조립한다."""
        search_out = self.search(
            question,
            top_k=max(retrieve_k, 3),
            use_company_filter=use_company_filter,
        )
        retrieved_ids = [doc_id for doc_id, _ in search_out["results"]]
        selected_ids = retrieved_ids[:3]
        lengths = [len(self._docs[doc_id]["text"]) for doc_id in selected_ids]
        budgets = _allocate_char_budgets(lengths, max_chars, shares)

        contexts: list[dict[str, str]] = []
        for rank_idx, (doc_id, budget) in enumerate(zip(selected_ids, budgets)):
            doc = self._docs[doc_id]
            title = self._doc_titles[doc_id]
            excerpt = focus_table_preserving_excerpt(
                doc["text"], question, max_chars=budget, idf_map=self._idf_map
            )
            contexts.append(
                {
                    "document_id": doc_id,
                    "text": f"[후보 문서 {rank_idx + 1}] 문서 제목: {title}\n{excerpt}",
                }
            )

        joined_contexts = "\n\n".join(ctx["text"] for ctx in contexts)
        context_sha256 = text_hash(joined_contexts)
        user_content = f"{_MULTIDOC_USER_GUIDE}\n\n{joined_contexts}\n\n질문: {question}"
        messages = [
            {"role": "system", "content": self._baseline["prompt"]["system_prompt"]},
            {"role": "user", "content": user_content},
        ]
        return {
            "preset": PRESET_TOP3_MULTIDOC,
            "question": question,
            "messages": messages,
            "contexts": contexts,
            "context_sha256": context_sha256,
            "retrieved_document_ids": retrieved_ids,
            "filter_company": search_out["filter_company"],
            "margin_gap": search_out["margin_gap"],
            "stripped_header_artifact": is_stripped_header_artifact(
                question, contexts
            ),
        }

    def assemble(
        self,
        question: str,
        *,
        preset: str = PRESET_TOP1_P0,
        max_chars: int | None = None,
        shares: Sequence[float] = DEFAULT_TOP3_SHARES,
        retrieve_k: int = DEFAULT_RETRIEVE_K,
        use_company_filter: bool = True,
    ) -> dict[str, Any]:
        """지정된 프리셋 이름(top1_p0 또는 top3_multidoc)으로 RAG 입력을 조립한다."""
        require(
            preset in SUPPORTED_PRESETS,
            f"지원하지 않는 RAG 프리셋입니다: {preset} (지원: {SUPPORTED_PRESETS})",
        )
        if preset == PRESET_TOP1_P0:
            return self.assemble_top1_p0(
                question,
                max_chars=DEFAULT_TOP1_MAX_CHARS if max_chars is None else max_chars,
                retrieve_k=retrieve_k,
                use_company_filter=use_company_filter,
            )
        return self.assemble_top3_multidoc(
            question,
            max_chars=DEFAULT_TOP3_MAX_CHARS if max_chars is None else max_chars,
            shares=shares,
            retrieve_k=retrieve_k,
            use_company_filter=use_company_filter,
        )


def assemble_top1_p0(
    assembler: BM25RetrieverAssembler,
    question: str,
    *,
    max_chars: int = DEFAULT_TOP1_MAX_CHARS,
    retrieve_k: int = DEFAULT_RETRIEVE_K,
    use_company_filter: bool = True,
) -> dict[str, Any]:
    """BM25RetrieverAssembler로 top1_p0 프리셋 입력을 조립하는 공용 진입 함수."""
    return assembler.assemble_top1_p0(
        question,
        max_chars=max_chars,
        retrieve_k=retrieve_k,
        use_company_filter=use_company_filter,
    )


def assemble_top3_multidoc(
    assembler: BM25RetrieverAssembler,
    question: str,
    *,
    max_chars: int = DEFAULT_TOP3_MAX_CHARS,
    shares: Sequence[float] = DEFAULT_TOP3_SHARES,
    retrieve_k: int = DEFAULT_RETRIEVE_K,
    use_company_filter: bool = True,
) -> dict[str, Any]:
    """BM25RetrieverAssembler로 top3_multidoc 프리셋 입력을 조립하는 공용 진입 함수."""
    return assembler.assemble_top3_multidoc(
        question,
        max_chars=max_chars,
        shares=shares,
        retrieve_k=retrieve_k,
        use_company_filter=use_company_filter,
    )
