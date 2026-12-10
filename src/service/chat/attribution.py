"""14B P0 프롬프트 불변 결정론적 사후 근거 귀속 및 근거 부재 감지·보정 모듈."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from src.rag.parsing import strip_particle
from src.service.chat.schemas import ChatStatus, SourceCitation

# 짧은 근거 부재 단답에 덧붙이는 구체화 안내 문구
_NO_EVIDENCE_GUIDANCE = (
    "발행사명, 공시 유형(사업보고서·반기보고서 등), 조회할 항목과 기간을 "
    "구체적으로 입력해 주시면 다시 찾아보겠습니다."
)

# 이미 구체화 안내가 포함되어 있는지 판별하는 패턴
_ALREADY_GUIDED_RE = re.compile(
    r"(?:발행사|기업명|공시\s*유형|구체적|입력해\s*주|알려\s*주|알려주|다시\s*(?:질문|찾아))"
)

# 문장 및 마크다운 장식 정리 정규식
_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<!\d)[.!?](?!\d)\s+|\n+)")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:"
    r"(?:(?<=입니다)|(?<=이다)|(?<=이며)|(?<=이나)|(?<=지만)|(?<=는데)|"
    r"(?<=였으며)|(?<=이었으며)|(?<=했으나)|(?<=했습니다))\s*[,;]?\s+"
    r"|\s+(?:다만|그러나|하지만|반면|한편)[,\s]+"
    r"|,\s*(?=(?:다만|그러나|하지만|반면|한편)\b)"
    r")"
)
_LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")
_MARKDOWN_DECO_RE = re.compile(r"[*_`~]+")

# 사과·완충 서두(사실 진술로 오인하지 않음)
_FILLER_CLAUSE_RE = re.compile(
    r"^(?:죄송하지만|죄송합니다|안타깝게도|확인해\s*본\s*결과|"
    r"(?:제공된\s*)?(?:공시\s*)?(?:문서|자료)(?:를|을)\s*(?:확인|검토)한\s*결과)[\s,!.]*$"
)

# 보충 안내 문구(근거 부재 절과 함께 등장할 때만 허용)
_GUIDANCE_CLAUSE_RE = re.compile(
    r"(?:발행사|기업명|공시\s*유형|기간|항목|구체적|다시\s*(?:질문|입력|찾아)|"
    r"입력해\s*주|알려\s*주|알려주|추가로\s*확인)"
)

# 문서·공시·자료 위치를 명시하는 주어 패턴(부정형 사실 오탐 방지용 앵커)
_DOC_SUBJECT_RE_SRC = (
    r"(?:(?:제공된|주어진)\s*)?(?:공시\s*)?"
    r"(?:문서|공시|자료|본문|발췌|보고서)"
    r"(?:에|에는|에서|에서는|내에|내에는|상|만으로|만으로는)"
)

# 근거 부재를 직접 서술하는 메타 표현만 매칭(맨 '없습니다'/'없어'·무주어 '포함/기재되지 않' 단독 매칭 금지)
_NO_EVIDENCE_CLAUSE_RE = re.compile(
    r"(?:"
    r"근거(?:가|를|는|도)?\s*(?:없|찾을\s*수\s*없|찾지\s*못|부족|충분하지\s*않|확인할\s*수\s*없|확인되지\s*않)"
    r"|(?:확인할\s*수\s*없|확인이\s*(?:어렵|불가|되지\s*않)|확인되지\s*않|"
    r"파악할\s*수\s*없|알\s*수\s*없|판단할\s*수\s*없|"
    r"답변할\s*수\s*없|답변(?:하기|드리기)\s*(?:어렵|불가)|제시하기\s*어렵|"
    r"찾을\s*수\s*없|찾지\s*못했|찾지\s*못하였)"
    r"|(?:" + _DOC_SUBJECT_RE_SRC + r"\s*[^.!?\n]{0,40}?"
    r"(?:"
    r"기재되어\s*있지\s*않|기재되지\s*않|포함되어\s*있지\s*않|포함되지\s*않|"
    r"명시되어\s*있지\s*않|명시되지\s*않|언급되어\s*있지\s*않|언급되지\s*않|"
    r"나와\s*있지\s*않|나타나\s*있지\s*않|수록되어\s*있지\s*않|"
    r"제시되어\s*있지\s*않|기록되어\s*있지\s*않|"
    r"(?:근거|정보|내용|수치|자료|항목|데이터|언급|기재|설명)[이가은는도]?\s*"
    r"(?:없습니다|없어요|없어|없다|존재하지\s*않)"
    r"))"
    r"|(?:(?:해당|관련|요청하신|질문하신|문의하신)\s*"
    r"(?:내용|정보|수치|사항|항목|데이터|근거)[이가은는도]?\s*"
    r"(?:기재되어\s*있지\s*않|기재되지\s*않|명시되어\s*있지\s*않|명시되지\s*않|"
    r"언급되어\s*있지\s*않|언급되지\s*않|나와\s*있지\s*않|수록되어\s*있지\s*않))"
    r")"
)

# 한 절 안에 실제 공시 수치(금액·비율·수량)가 서술된 경우 부분 답변 보호용 가드
_FACTUAL_METRIC_RE = re.compile(
    r"\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%p|%|조원|억원|백만원|천원|원|달러|대|주|건|명|배|톤)"
)

# 숫자·기간·어휘 추출 정규식
_NUMBER_RE = re.compile(
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{2,}|(?<!\d)\d(?=\s*(?:%p|%|조|억|만|천|원|대|주|건|배))"
)
_YEAR_ONLY_RE = re.compile(r"^(?:19|20)\d{2}$")
_PERIOD_RE = re.compile(r"20\d{2}\s*년(?:\s*[1-4]\s*분기)?|제\s*\d+\s*기|[1-4]\s*분기|20\d{2}")
_WORD_TOKEN_RE = re.compile(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9&]{1,}")

# 후보 간 변별력이 낮은 한국어 일반 어휘 불용어
_STOPWORDS: frozenset[str] = frozenset(
    {
        "있습니다",
        "입니다",
        "합니다",
        "됩니다",
        "없습니다",
        "있으며",
        "이며",
        "이다",
        "기준",
        "기준으로",
        "해당",
        "대한",
        "통해",
        "관련",
        "내용",
        "항목",
        "문서",
        "공시",
        "자료",
        "보고서",
        "경우",
        "단위",
        "구분",
        "비고",
        "합계",
        "당기",
        "전기",
        "전전기",
        "금액",
        "확인",
        "설명",
        "포함",
        "기재",
        "명시",
        "알려줘",
        "알려주세요",
        "얼마",
        "얼마인가요",
        "무엇",
        "비교",
        "비교해줘",
        "함께",
        "요약",
        "요약해줘",
        "정리",
        "정상",
        "처리",
        "반영",
        "제시",
        "따라",
        "바탕으로",
        "세부",
        "기록",
        "제공된",
        "확인된",
        "제시된",
        "기준대로",
        "처리되었습니다",
        "반영되었습니다",
        "확인한",
        "핵심",
        "대비",
        "기준일",
        "현재",
        "이상",
        "이하",
        "미만",
        "초과",
        "약",
        "총",
    }
)


def _clean_clause(raw: str) -> str:
    """마크다운 장식과 불릿 기호를 제거한 순수 절 문자열을 반환한다."""
    text = _LEADING_BULLET_RE.sub("", raw.strip())
    text = _MARKDOWN_DECO_RE.sub("", text).strip()
    return text.strip(".,;:!? ")


def is_no_evidence_answer(answer: str) -> bool:
    """답변 전체가 순수 근거 부재·확인 불가 서술로만 구성되었는지 판별한다.

    맨 '없습니다'/'없어' 단독 매칭을 금지하며, 앞부분에 실제 공시 수치·사실이
    포함된 부분 답변이나 '당기 중 중단영업손익은 없습니다.' 같은 공시 기반
    부정형 사실 답변은 반드시 ``False``로 보존한다.
    """
    cleaned_answer = (answer or "").strip()
    if not cleaned_answer:
        return False

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned_answer) if s.strip()]
    if not sentences:
        return False

    no_evidence_count = 0
    factual_count = 0

    for sentence in sentences:
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
        for raw_clause in clauses:
            clause = _clean_clause(raw_clause)
            if not clause:
                continue

            if _FILLER_CLAUSE_RE.fullmatch(clause):
                continue

            no_ev_match = _NO_EVIDENCE_CLAUSE_RE.search(clause)
            if no_ev_match:
                # 같은 절 앞부분에 구체적 공시 수치·단위가 서술되어 있으면 부분 답변으로 보존한다.
                prefix = clause[: no_ev_match.start()]
                if _FACTUAL_METRIC_RE.search(prefix):
                    return False
                no_evidence_count += 1
                continue

            if _GUIDANCE_CLAUSE_RE.search(clause):
                continue

            factual_count += 1

    return no_evidence_count >= 1 and factual_count == 0


def enrich_short_no_evidence_answer(answer: str) -> str:
    """짧은 근거 부재 단답일 때만 발행사명·공시 유형·항목·기간 구체화 안내를 보강한다.

    스트리밍 중 추가 ``delta`` 송출과 ``done.answer`` 일치를 보장하기 위해
    보강 시 원본 ``answer`` 문자열을 접두사로 그대로 유지한다.
    """
    if not answer or not answer.strip():
        return answer

    stripped = answer.strip()
    if len(stripped) >= 60 or _ALREADY_GUIDED_RE.search(stripped):
        return answer

    sep = "\n" if answer.endswith("\n") else "\n\n"
    return f"{answer}{sep}{_NO_EVIDENCE_GUIDANCE}"


def _canonical_number(raw: str) -> str:
    """쉼표를 제거하고 소수점 끝자리 0을 정규화한 숫자 문자열을 반환한다."""
    norm = raw.replace(",", "").strip()
    if "." in norm:
        norm = norm.rstrip("0").rstrip(".")
    return norm


def _extract_metric_numbers(text: str) -> set[str]:
    """연도(19xx/20xx)를 제외한 수치·비율·금액 토큰을 정규화해 추출한다."""
    nums: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        canon = _canonical_number(match.group(0))
        if not canon or _YEAR_ONLY_RE.fullmatch(canon):
            continue
        nums.add(canon)
    return nums


def _extract_periods(text: str) -> set[str]:
    """연도·기수·분기 등 기간 표현을 정규화해 추출한다."""
    periods: set[str] = set()
    for match in _PERIOD_RE.finditer(text):
        norm = re.sub(r"\s+", "", match.group(0))
        periods.add(norm)
        year_match = re.match(r"^(20\d{2})", norm)
        if year_match:
            periods.add(year_match.group(1))
    return periods


def _extract_lexical_sequence(text: str) -> list[str]:
    """불용어 제거 및 한국어 조사 정제를 거친 순서 보존 어휘 목록을 반환한다."""
    cleaned = text.replace("|", " ")
    tokens: list[str] = []
    for raw in _WORD_TOKEN_RE.findall(cleaned):
        if raw[0] >= "가":
            stem = strip_particle(raw) if len(raw) > 2 else raw
            if len(stem) < 2 or stem in _STOPWORDS or raw in _STOPWORDS:
                continue
            tokens.append(stem)
        else:
            lowered = raw.lower()
            if len(lowered) < 2 or lowered in _STOPWORDS:
                continue
            tokens.append(lowered)
    return tokens


def _extract_phrases(tokens: Sequence[str]) -> set[str]:
    """인접한 2개 유의미 어휘로 구성된 구절 바이그램 집합을 생성한다."""
    if len(tokens) < 2:
        return set()
    return {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}


def _entity_mentioned(text: str, entity: str) -> bool:
    """발행사명·공시유형이 영문/숫자 단어 경계를 지켜 문자열에 등장하는지 판별한다."""
    target = (entity or "").strip()
    if not target or target == "미상":
        return False
    if target.isascii():
        return bool(
            re.search(
                r"(?<![A-Za-z0-9])" + re.escape(target) + r"(?![A-Za-z0-9])",
                text,
                re.IGNORECASE,
            )
        )
    return target in text


def _idf_table(token_sets: Sequence[set[str]]) -> dict[str, float]:
    """후보 집합 내 문서 빈도(DF) 기반 역빈도 가중치(IDF) 사전을 계산한다."""
    n = max(len(token_sets), 1)
    df: Counter[str] = Counter()
    for tset in token_sets:
        df.update(tset)
    return {tok: math.log((n + 1.0) / (cnt + 0.5)) + 0.5 for tok, cnt in df.items()}


@dataclass
class _SourceFeatures:
    """사후 근거 귀속 점수 계산용 단일 SourceCitation 특징 컨테이너."""

    index: int
    source: SourceCitation
    nums: set[str]
    periods: set[str]
    lex: set[str]
    phrases: set[str]
    content_score: float = 0.0
    entity_score: float = 0.0
    answer_score: float = 0.0
    think_score: float = 0.0
    total_score: float = 0.0
    within_doc_score: float = 0.0
    company_in_answer: bool = False


def _score_against_text(
    *,
    feat: _SourceFeatures,
    target_nums: set[str],
    novel_nums: set[str],
    target_periods: set[str],
    target_lex: set[str],
    novel_lex: set[str],
    target_phrases: set[str],
    target_text: str,
    idf_nums: dict[str, float],
    idf_periods: dict[str, float],
    idf_lex: dict[str, float],
    idf_phrases: dict[str, float],
    idf_companies: dict[str, float],
    idf_doc_types: dict[str, float],
) -> tuple[float, float, bool]:
    """단일 출처 특징을 대상 텍스트(답변 또는 thinking)와 대조해 (본문 점수, 메타 점수, 발행사 일치 여부)를 계산한다."""
    content = 0.0

    for num in target_nums & feat.nums:
        weight = 4.5 if num in novel_nums else 2.0
        content += weight * idf_nums.get(num, 1.0)

    for per in target_periods & feat.periods:
        content += 0.9 * idf_periods.get(per, 0.8)

    for tok in target_lex & feat.lex:
        weight = 1.6 if tok in novel_lex else 0.55
        content += weight * idf_lex.get(tok, 1.0)

    for ph in target_phrases & feat.phrases:
        content += 2.2 * idf_phrases.get(ph, 1.0)

    entity = 0.0
    company_in_target = _entity_mentioned(target_text, feat.source.company)
    if company_in_target:
        entity += 4.5 * idf_companies.get(feat.source.company, 1.0)
    if feat.source.doc_type and _entity_mentioned(target_text, feat.source.doc_type):
        # 후보 문서 간 공시유형이 서로 다를 때만 의미 있는 변별 보너스를 부여한다.
        dt_idf = idf_doc_types.get(feat.source.doc_type, 0.5)
        if dt_idf > 0.9:
            entity += 1.4 * dt_idf

    return content, entity, company_in_target


def _reindex_sources(selected: Sequence[SourceCitation]) -> list[SourceCitation]:
    """선별된 출처 목록의 source_id(S1..Sn), rank(1..n), 동일 문서 excerpt_index를 순차 재정렬한다."""
    doc_counts: Counter[str] = Counter(src.document_id for src in selected)
    doc_seen: Counter[str] = Counter()
    reindexed: list[SourceCitation] = []
    for new_rank, src in enumerate(selected, 1):
        doc_seen[src.document_id] += 1
        new_excerpt_idx = doc_seen[src.document_id] if doc_counts[src.document_id] >= 2 else None
        reindexed.append(
            src.model_copy(
                update={
                    "source_id": f"S{new_rank}",
                    "rank": new_rank,
                    "excerpt_index": new_excerpt_idx,
                }
            )
        )
    return reindexed


def attribute_sources_to_answer(
    question: str,
    answer: str,
    sources: Sequence[SourceCitation],
    *,
    thinking: str | None = None,
) -> list[SourceCitation]:
    """14B P0 프롬프트 변경 없이 답변 본문과 후보 출처를 대조해 실제 참고 문서·발췌만 선별한다.

    고유 수치·비율·기간·발행사·공시유형·고-IDF 어휘·구절 중복도(및 선택적 내부
    ``thinking`` 보조 신호)를 기반으로 2단계(문서 단위 -> 발췌 단위) 선별을 수행하며,
    모든 후보 점수가 0이거나 경계가 극도로 모호한 경우에만 1순위 출처를 안전 보존한다.
    """
    if not sources:
        return []
    if len(sources) == 1:
        return _reindex_sources(sources)

    q_text = question or ""
    a_text = answer or ""
    t_text = (thinking or "").strip()

    q_nums = _extract_metric_numbers(q_text)
    q_lex_seq = _extract_lexical_sequence(q_text)
    q_lex = set(q_lex_seq)

    a_nums = _extract_metric_numbers(a_text)
    a_periods = _extract_periods(a_text)
    a_lex_seq = _extract_lexical_sequence(a_text)
    a_lex = set(a_lex_seq)
    a_phrases = _extract_phrases(a_lex_seq)

    novel_nums = a_nums - q_nums
    novel_lex = a_lex - q_lex

    t_nums = _extract_metric_numbers(t_text) if t_text else set()
    t_periods = _extract_periods(t_text) if t_text else set()
    t_lex_seq = _extract_lexical_sequence(t_text) if t_text else []
    t_lex = set(t_lex_seq)
    t_phrases = _extract_phrases(t_lex_seq) if t_text else set()

    # 1) 각 후보 발췌의 특징 추출
    features: list[_SourceFeatures] = []
    for idx, src in enumerate(sources):
        excerpt_text = src.excerpt or ""
        lex_seq = _extract_lexical_sequence(excerpt_text)
        features.append(
            _SourceFeatures(
                index=idx,
                source=src,
                nums=_extract_metric_numbers(excerpt_text),
                periods=_extract_periods(f"{src.title} {excerpt_text}"),
                lex=set(lex_seq),
                phrases=_extract_phrases(lex_seq),
            )
        )

    # 문서 단위로 합집합 특징을 모아 문서 간 IDF를 계산한다.
    doc_groups: dict[str, list[_SourceFeatures]] = defaultdict(list)
    doc_order: list[str] = []
    for feat in features:
        did = feat.source.document_id
        if did not in doc_groups:
            doc_order.append(did)
        doc_groups[did].append(feat)

    doc_num_sets = [set().union(*(f.nums for f in doc_groups[d])) for d in doc_order]
    doc_period_sets = [set().union(*(f.periods for f in doc_groups[d])) for d in doc_order]
    doc_lex_sets = [set().union(*(f.lex for f in doc_groups[d])) for d in doc_order]
    doc_phrase_sets = [set().union(*(f.phrases for f in doc_groups[d])) for d in doc_order]
    doc_company_sets = [{doc_groups[d][0].source.company} for d in doc_order]
    doc_type_sets = [{doc_groups[d][0].source.doc_type} for d in doc_order]

    idf_nums = _idf_table(doc_num_sets)
    idf_periods = _idf_table(doc_period_sets)
    idf_lex = _idf_table(doc_lex_sets)
    idf_phrases = _idf_table(doc_phrase_sets)
    idf_companies = _idf_table(doc_company_sets)
    idf_doc_types = _idf_table(doc_type_sets)

    # 2) 답변 본문 기준 점수 + 내부 thinking 보조 점수 계산
    max_answer_score = 0.0
    for feat in features:
        content, entity, company_hit = _score_against_text(
            feat=feat,
            target_nums=a_nums,
            novel_nums=novel_nums,
            target_periods=a_periods,
            target_lex=a_lex,
            novel_lex=novel_lex,
            target_phrases=a_phrases,
            target_text=a_text,
            idf_nums=idf_nums,
            idf_periods=idf_periods,
            idf_lex=idf_lex,
            idf_phrases=idf_phrases,
            idf_companies=idf_companies,
            idf_doc_types=idf_doc_types,
        )
        feat.content_score = content
        feat.entity_score = entity
        feat.answer_score = content + entity
        feat.company_in_answer = company_hit
        if feat.answer_score > max_answer_score:
            max_answer_score = feat.answer_score

        if t_text:
            t_content, t_entity, _ = _score_against_text(
                feat=feat,
                target_nums=t_nums,
                novel_nums=t_nums - q_nums,
                target_periods=t_periods,
                target_lex=t_lex,
                novel_lex=t_lex - q_lex,
                target_phrases=t_phrases,
                target_text=t_text,
                idf_nums=idf_nums,
                idf_periods=idf_periods,
                idf_lex=idf_lex,
                idf_phrases=idf_phrases,
                idf_companies=idf_companies,
                idf_doc_types=idf_doc_types,
            )
            feat.think_score = (t_content + t_entity) * 0.35

    for feat in features:
        if max_answer_score > 0.0:
            # 답변 근거가 있는 후보의 동점·경계 보강에만 thinking 보조 신호를 제한적으로 더한다.
            think_bonus = min(feat.think_score, 1.5) if feat.answer_score > 0.0 else 0.0
            feat.total_score = feat.answer_score + think_bonus
        else:
            # 답변 본문이 모호해 점수가 모두 0이면 내부 thinking 보조 신호로 선별한다.
            feat.total_score = feat.think_score

    # 모든 후보 점수가 0이면 1순위 출처 1건만 안전 보존한다.
    if max(f.total_score for f in features) <= 0.0:
        return _reindex_sources([sources[0]])

    # 3) 문서 단위 선별
    doc_stats: list[dict[str, object]] = []
    for pos, did in enumerate(doc_order):
        group = doc_groups[did]
        best_total = max(f.total_score for f in group)
        best_content = max(f.content_score for f in group)
        all_nums = set().union(*(f.nums for f in group))
        all_lex = set().union(*(f.lex for f in group))
        all_phrases = set().union(*(f.phrases for f in group))
        doc_stats.append(
            {
                "doc_id": did,
                "pos": pos,
                "company": group[0].source.company,
                "company_in_answer": any(f.company_in_answer for f in group),
                "best_total": best_total,
                "best_content": best_content,
                "covered_novel_nums": novel_nums & all_nums,
                "covered_all_nums": a_nums & all_nums,
                "covered_novel_lex": novel_lex & all_lex,
                "covered_phrases": a_phrases & all_phrases,
            }
        )

    ranked_docs = sorted(
        doc_stats,
        key=lambda d: (float(d["best_total"]), float(d["best_content"]), -int(d["pos"])),  # type: ignore[arg-type]
        reverse=True,
    )

    top_doc = ranked_docs[0]
    top_total = float(top_doc["best_total"])  # type: ignore[arg-type]
    top_content = float(top_doc["best_content"])  # type: ignore[arg-type]

    selected_doc_ids: set[str] = {str(top_doc["doc_id"])}
    selected_companies: set[str] = (
        {str(top_doc["company"])} if bool(top_doc["company_in_answer"]) else set()
    )
    covered_nums: set[str] = set(top_doc["covered_novel_nums"])  # type: ignore[arg-type]
    covered_all_nums: set[str] = set(top_doc["covered_all_nums"])  # type: ignore[arg-type]
    covered_lex: set[str] = set(top_doc["covered_novel_lex"])  # type: ignore[arg-type]
    covered_phrases: set[str] = set(top_doc["covered_phrases"])  # type: ignore[arg-type]

    for doc in ranked_docs[1:]:
        did = str(doc["doc_id"])
        score = float(doc["best_total"])  # type: ignore[arg-type]
        content_sc = float(doc["best_content"])  # type: ignore[arg-type]
        if score <= 0.0:
            continue

        added_novel_nums = set(doc["covered_novel_nums"]) - covered_nums  # type: ignore[arg-type]
        added_all_nums = set(doc["covered_all_nums"]) - covered_all_nums  # type: ignore[arg-type]
        added_lex = set(doc["covered_novel_lex"]) - covered_lex  # type: ignore[arg-type]
        added_phrases = set(doc["covered_phrases"]) - covered_phrases  # type: ignore[arg-type]
        comp = str(doc["company"])
        unique_company = bool(doc["company_in_answer"]) and comp not in selected_companies

        should_keep = (
            (
                unique_company
                and (content_sc >= 1.5 or bool(added_novel_nums) or bool(added_all_nums))
            )
            or (bool(added_novel_nums) and score >= max(2.5, top_total * 0.25))
            or (bool(added_phrases) and content_sc >= max(3.0, top_content * 0.35))
            or (len(added_lex) >= 2 and score >= max(4.0, top_total * 0.45))
        )

        if should_keep:
            selected_doc_ids.add(did)
            if bool(doc["company_in_answer"]):
                selected_companies.add(comp)
            covered_nums.update(added_novel_nums)
            covered_all_nums.update(added_all_nums)
            covered_lex.update(added_lex)
            covered_phrases.update(added_phrases)

    # 4) 채택된 각 문서 내부의 발췌 단위 선별(원본 등장 순서 유지)
    kept_features: list[_SourceFeatures] = []
    for did in doc_order:
        if did not in selected_doc_ids:
            continue
        group = doc_groups[did]
        if len(group) == 1:
            kept_features.append(group[0])
            continue

        # 동일 문서 내부 발췌 간 IDF를 별도 산출해 발췌별 고유 근거를 정밀 구분한다.
        ex_idf_nums = _idf_table([f.nums for f in group])
        ex_idf_periods = _idf_table([f.periods for f in group])
        ex_idf_lex = _idf_table([f.lex for f in group])
        ex_idf_phrases = _idf_table([f.phrases for f in group])

        for feat in group:
            ex_content, _, _ = _score_against_text(
                feat=feat,
                target_nums=a_nums,
                novel_nums=novel_nums,
                target_periods=a_periods,
                target_lex=a_lex,
                novel_lex=novel_lex,
                target_phrases=a_phrases,
                target_text=a_text,
                idf_nums=ex_idf_nums,
                idf_periods=ex_idf_periods,
                idf_lex=ex_idf_lex,
                idf_phrases=ex_idf_phrases,
                idf_companies={},
                idf_doc_types={},
            )
            if ex_content <= 0.0 and max_answer_score <= 0.0 and t_text:
                t_ex_content, _, _ = _score_against_text(
                    feat=feat,
                    target_nums=t_nums,
                    novel_nums=t_nums - q_nums,
                    target_periods=t_periods,
                    target_lex=t_lex,
                    novel_lex=t_lex - q_lex,
                    target_phrases=t_phrases,
                    target_text=t_text,
                    idf_nums=ex_idf_nums,
                    idf_periods=ex_idf_periods,
                    idf_lex=ex_idf_lex,
                    idf_phrases=ex_idf_phrases,
                    idf_companies={},
                    idf_doc_types={},
                )
                ex_content = t_ex_content * 0.35
            feat.within_doc_score = ex_content

        if max(f.within_doc_score for f in group) <= 0.0:
            kept_features.append(group[0])
            continue

        ranked_ex = sorted(
            group,
            key=lambda f: (f.within_doc_score, -f.index),
            reverse=True,
        )
        best_ex = ranked_ex[0]
        chosen_ex_indices: set[int] = {best_ex.index}
        ex_cov_nums = set(a_nums & best_ex.nums)
        ex_cov_lex = set(a_lex & best_ex.lex)
        ex_cov_phrases = set(a_phrases & best_ex.phrases)

        for ex in ranked_ex[1:]:
            if ex.within_doc_score <= 0.0:
                continue
            add_ex_nums = (a_nums & ex.nums) - ex_cov_nums
            add_ex_lex = (a_lex & ex.lex) - ex_cov_lex
            add_ex_phrases = (a_phrases & ex.phrases) - ex_cov_phrases
            has_unique = bool(add_ex_nums) or bool(add_ex_phrases) or len(add_ex_lex) >= 2
            if has_unique and ex.within_doc_score >= max(2.0, best_ex.within_doc_score * 0.30):
                chosen_ex_indices.add(ex.index)
                ex_cov_nums.update(add_ex_nums)
                ex_cov_lex.update(add_ex_lex)
                ex_cov_phrases.update(add_ex_phrases)

        for feat in group:
            if feat.index in chosen_ex_indices:
                kept_features.append(feat)

    return _reindex_sources([f.source for f in kept_features])


def finalize_answer_attribution(
    question: str,
    answer: str,
    sources: Sequence[SourceCitation],
    *,
    thinking: str | None = None,
) -> tuple[ChatStatus, str, list[SourceCitation]]:
    """답변 완료 후 근거 부재 사후 보정 또는 결정론적 사후 근거 귀속 결과를 반환한다."""
    if is_no_evidence_answer(answer):
        enriched = enrich_short_no_evidence_answer(answer)
        suffix = ""
        if enriched != answer:
            suffix = enriched[len(answer) :] if enriched.startswith(answer) else f"\n\n{enriched}"
        return "evidence_insufficient", suffix, []
    attributed = attribute_sources_to_answer(question, answer, sources, thinking=thinking)
    return "sufficient", "", attributed
