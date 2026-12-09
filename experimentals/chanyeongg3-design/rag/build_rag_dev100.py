"""Train/Dev 풀에서 4개 모호성 계층으로 층화 추출한 개인 Dev 100 문항 구축 스크립트."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import random
import re
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_PARENT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(PACKAGE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rag.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DEV100_TARGETS,
    PREPARED_DIR,
    DocumentRecord,
)
from rag.corpus_loader import (  # noqa: E402
    load_isolated_train_dev,
    load_rag_corpus,
)

# 정확 회사명 및 단일 기업 약칭 정규식
STRICT_COMPANY_PATTERNS: dict[str, list[str]] = {
    "삼성전자": [r"삼성\s*전자", r"삼전", r"Samsung\s*Electronics"],
    "LG전자": [r"LG\s*전자", r"엘지\s*전자", r"(?<![A-Za-z])LGE(?![A-Za-z])"],
    "SK텔레콤": [
        r"SK\s*텔레콤",
        r"(?<![A-Za-z])SKT(?![A-Za-z])",
        r"에스케이\s*텔레콤",
    ],
    "SK하이닉스": [r"SK\s*하이닉스", r"에스케이\s*하이닉스", r"하이닉스"],
    "현대자동차": [r"현대\s*자동차(?!\s*그룹)", r"현대차(?!\s*그룹)", r"Hyundai\s*Motor"],
    "기아": [
        r"기아\s*자동차",
        r"기아차",
        r"(?<![가-힣A-Za-z])기아(?![가-힣])",
        r"(?<![A-Za-z])(?:KIA|Kia)(?![A-Za-z])",
    ],
    "한국전력": [
        r"한국\s*전력\s*공사",
        r"한국\s*전력",
        r"한전(?!KPS|KDN|기술|MCS|원자력)",
        r"(?<![A-Za-z])KEPCO(?![A-Za-z])",
    ],
    "국민은행": [r"KB\s*국민\s*은행", r"국민\s*은행", r"케이비\s*국민\s*은행"],
    "HMM": [r"(?<![A-Za-z])HMM(?![A-Za-z])", r"에이치엠엠", r"현대상선"],
    "두나무": [r"두나무", r"Dunamu"],
}

SINGLE_ALIAS_PATTERNS: dict[str, list[str]] = {
    "삼성전자": [
        r"삼성(?!\s*(?:전자|증권|생명|화재|물산|SDI|SDS|전기|디스플레이|바이오|카드|중공업|엔지니어링|자산|E&A|그룹|글로벌))"
    ],
    "LG전자": [
        r"(?<![A-Za-z])LG(?!\s*(?:전자|화학|에너지|디스플레이|이노텍|유플러스|U\+|CNS|생활건강|헬로비전|그룹|마그나|사이언스파크|경영개발원|[A-Za-z]))"
    ],
    "국민은행": [
        r"(?<![A-Za-z])KB(?!\s*(?:국민|금융|증권|손해|카드|캐피탈|생명|라이프|자산|저축|부동산|데이타|[A-Za-z]))"
    ],
}

# 복수 기업 그룹 약칭 및 종속·계열사 패턴
GROUP_AMBIG_PATTERNS: list[str] = [
    r"(?<![A-Za-z])SK(?!\s*(?:텔레콤|하이닉스|T(?![A-Za-z])|브로드밴드|스퀘어|텔링크|플래닛|온|이노베이션|실트론|네트웍스|에너지|바이오|케미칼|렌터카|매직|쉴더스|에코|가스|C&C|증권|디스커버리|지오센트릭|넥실리스|open|[A-Za-z]))",
    r"SK\s*그룹",
    r"현대\s*(?:차\s*그룹|자동차\s*그룹|그룹)|(?<![가-힣])현대(?![가-힣A-Za-z])",
]

AFFILIATE_PATTERNS: list[str] = [
    r"SK\s*(?:브로드밴드|스퀘어|텔링크|플래닛|온|이노베이션|실트론|네트웍스|에너지|바이오|케미칼|렌터카|매직|쉴더스|에코|가스|C&C|증권|디스커버리|지오센트릭|넥실리스|스토아|커뮤니케이션즈|인포섹)",
    r"현대\s*(?:모비스|글로비스|위아|트랜시스|로템|건설|제철|캐피탈|카드|엔지니어링|오토에버|케피코|파워텍|다이모스|제네시스)",
    r"LG\s*(?:화학|에너지솔루션|디스플레이|이노텍|유플러스|U\+|CNS|생활건강|헬로비전|마그나|사이언스파크|경영개발원)",
    r"삼성\s*(?:증권|생명|화재|물산|SDI|SDS|전기|디스플레이|바이오|카드|중공업|엔지니어링|자산|E&A|글로벌)",
    r"KB\s*(?:금융|증권|손해보험|카드|캐피탈|생명|라이프|자산운용|저축은행|부동산신탁|데이타)",
    r"한전\s*(?:KPS|KDN|기술|MCS|원자력연료)|한국\s*수력\s*원자력|한수원|남동발전|중부발전|서부발전|남부발전|동서발전|한국전력기술",
]

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-\+&\.]{1,}|[가-힣]{2,}")
GENERIC_TAIL_RE = re.compile(
    r"(하는|되는|하며|하여|에서|으로|까지|부터|에게|에는|에도|과는|와는|이나|거나)$"
)
UNIT_FULL_RE = re.compile(r"\([^\)\n]*단위\s*[:：][^\)\n]*\)|단위\s*[:：][^\n]{1,50}")
UNIT_ITEM_RE = re.compile(
    r"(조원|십억원|억원|백만원|천원|(?<![가-힣백천억조])원(?![가-힣])|천\s*달러|백만\s*달러|USD|MW|MWh|GWh|kWh|TEU|톤|%|주(?![가-힣])|명(?![가-힣])|건(?![가-힣])|대(?![가-힣])|개(?![가-힣]))"
)
NUMBER_TOKEN_RE = re.compile(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?%?")

# 범용 회계·공시 용어 불용어 집합 (고유 단서 판별 시 제외)
GENERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "있다", "있는", "하는", "하며", "하여", "된다", "되는", "대한", "위한", "통한",
        "따른", "관련", "기준", "경우", "이상", "이하", "미만", "초과", "포함", "제외",
        "구분", "합계", "총계", "계정", "항목", "내용", "사항", "현황", "금액", "비율",
        "비중", "증감", "변동", "내역", "결과", "계획", "목적", "방법", "대상", "범위",
        "시기", "기간", "연도", "분기", "반기", "누적", "당기", "전기", "전전기", "연결",
        "별도", "개별", "재무", "제표", "보고서", "사업", "회사", "기업", "당사", "동사",
        "주요", "기타", "전체", "평균", "최대", "최소", "각각", "모두", "해당", "정리",
        "설명", "제시", "작성", "비교", "계산", "산출", "파악", "확인", "분석", "요약",
        "기술", "서술", "알려", "무엇", "얼마", "어떻게", "언제", "어디", "어떤",
        "매출", "매출액", "영업이익", "당기순이익", "순이익", "자산", "부채", "자본",
        "현금", "배당", "주식", "주주", "이사", "사외이사", "감사", "위원회", "이사회",
        "대표이사", "임원", "직원", "급여", "보수", "보상", "거래", "계약", "투자",
        "차입", "사채", "유상증자", "자기주식", "취득", "처분", "소각", "지분", "소유",
        "백만원", "천원", "억원", "조원", "단위", "달러", "퍼센트", "기준일", "주석",
        "공시", "신고", "결의", "정기", "임시", "주주총회", "소집", "의결권", "안건",
        "선임", "해임", "퇴임", "후보", "추천", "독립성", "준수", "여부", "시행",
        "운영", "지배구조", "내부", "통제", "감사인", "외부감사", "회계", "손익",
        "포괄손익", "재무상태표", "현금흐름표", "자본변동표", "유동", "비유동",
        "유형자산", "무형자산", "재고자산", "매출채권", "매입채무", "금융", "리스",
        "충당부채", "법인세", "감가상각", "연구개발", "판매비", "관리비", "원가",
        "비용", "수익", "특수관계인", "종속기업", "관계기업", "공동기업", "계열회사",
        "최대주주", "지배기업", "매각", "임차", "임대", "매도", "매수", "증여", "출자",
        "대여", "보증", "담보", "소송", "우발부채", "약정", "위험", "리스크", "ESG",
        "배당금", "배당성향", "배당수익률", "시가배당률", "액면가", "구체적", "구체적인",
        "대비", "전년", "당해", "연간", "매년", "총액", "잔액", "변화", "추이", "원인",
    }
)


def build_company_clue_index(
    train_dev_docs: dict[str, DocumentRecord],
) -> dict[str, Counter[str]]:
    """Train/Dev 공시 문서만으로 토큰별 기업 출현 빈도 색인을 구축한다."""
    token_comp_docs: dict[str, Counter[str]] = defaultdict(Counter)
    for doc in train_dev_docs.values():
        toks = set(TOKEN_RE.findall(doc.text))
        for tok in toks:
            tl = tok.lower()
            if tl in GENERIC_STOPWORDS or tok in GENERIC_STOPWORDS:
                continue
            token_comp_docs[tl][doc.company] += 1
    return token_comp_docs


def classify_question_ambiguity(
    question: str,
    true_company: str,
    token_comp_docs: dict[str, Counter[str]],
) -> str:
    """질문 문자열과 코퍼스 고유 단서를 바탕으로 4개 모호성 계층 중 하나를 반환한다."""
    m_strict = [
        comp
        for comp, pats in STRICT_COMPANY_PATTERNS.items()
        if any(re.search(pat, question) for pat in pats)
    ]
    m_single = [
        comp
        for comp, pats in SINGLE_ALIAS_PATTERNS.items()
        if any(re.search(pat, question) for pat in pats)
    ]
    m_ambig = any(re.search(pat, question) for pat in GROUP_AMBIG_PATTERNS)
    m_affil = any(re.search(pat, question) for pat in AFFILIATE_PATTERNS)

    if true_company in m_strict:
        return "explicit"
    if true_company in m_single and not m_strict and not m_ambig:
        return "explicit"
    if m_strict or m_ambig or m_affil:
        return "alias_affiliate"

    # 회사명·약칭이 전혀 없는 경우 Train/Dev 코퍼스 내 기업 고유 단서 보유 여부 판정
    for tok in set(TOKEN_RE.findall(question)):
        tl = tok.lower()
        if tl in GENERIC_STOPWORDS or tok in GENERIC_STOPWORDS:
            continue
        if len(tl) < 2 or re.fullmatch(r"\d+", tl) or GENERIC_TAIL_RE.search(tok):
            continue
        comp_counts = token_comp_docs.get(tl)
        if not comp_counts:
            continue
        tot = sum(comp_counts.values())
        if len(comp_counts) == 1 and true_company in comp_counts:
            return "missing_with_clue"
        if len(comp_counts) <= 2 and tot >= 2 and comp_counts.get(true_company, 0) / tot >= 0.9:
            return "missing_with_clue"
    return "missing_generic"


def extract_doc_diagnostics(
    doc: DocumentRecord, row: dict[str, Any]
) -> dict[str, Any]:
    """Dev 100 문항의 표 유무, 단위 목록, 참고답변 핵심 숫자를 정리한다."""
    txt = doc.text
    has_table = any(ln.strip().count("|") >= 2 for ln in txt.splitlines())
    units: list[str] = []
    for match in UNIT_FULL_RE.findall(txt):
        for unit in UNIT_ITEM_RE.findall(match):
            u_clean = unit.replace(" ", "")
            if u_clean not in units:
                units.append(u_clean)

    # 참고답변들에서 공통 또는 다빈도 핵심 수치 추출 (단위·연도 제외 보정)
    num_counts: Counter[str] = Counter()
    refs = row.get("reference_answers", [])
    for ref in refs:
        ans = ref.get("answer", "")
        seen_in_ans = set()
        for num in NUMBER_TOKEN_RE.findall(ans):
            norm = num.replace(",", "")
            if norm in {"1", "2", "3", "4", "2022", "2023", "2024", "2025"}:
                continue
            seen_in_ans.add(norm)
        for norm in seen_in_ans:
            num_counts[norm] += 1

    min_agree = 2 if len(refs) >= 2 else 1
    ref_numbers = sorted(
        num for num, cnt in num_counts.items() if cnt >= min_agree
    )[:20]

    return {
        "has_table": has_table,
        "doc_chars": len(txt),
        "doc_units": units,
        "ref_numbers": ref_numbers,
    }


def sample_stratified_dev100(
    seed: int = 42,
    max_per_doc: int = 2,
    prepared_dir: Path = PREPARED_DIR,
) -> tuple[list[int], list[dict[str, Any]]]:
    """격리된 Train/Dev 풀에서 4개 모호성 계층별 목표 수량에 맞춰 100문항을 추출한다."""
    isolated, eligible_qids = load_isolated_train_dev(
        prepared_dir=prepared_dir, include_calibration=True
    )
    all_docs = load_rag_corpus(prepared_dir=prepared_dir, verify_hash=True)
    td_doc_ids = {
        did
        for qid in eligible_qids
        for did in isolated.qa[qid]["expected_document_ids"]
    }
    td_docs = {did: all_docs[did] for did in td_doc_ids}
    clue_index = build_company_clue_index(td_docs)

    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qid in eligible_qids:
        row = isolated.qa[qid]
        stratum = classify_question_ambiguity(
            row["question"], row["company"], clue_index
        )
        pools[stratum].append(row)

    rng = random.Random(seed)
    doc_used: Counter[str] = Counter()
    selected_rows: list[tuple[str, dict[str, Any]]] = []

    for stratum, target in DEV100_TARGETS.items():
        candidates = list(pools[stratum])
        rng.shuffle(candidates)
        # 기업 다양성을 높이기 위해 기업별 라운드로빈 순서로 재배치
        by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in candidates:
            by_comp[item["company"]].append(item)
        comp_order = list(by_comp.keys())
        rng.shuffle(comp_order)
        interleaved: list[dict[str, Any]] = []
        idx = 0
        while len(interleaved) < len(candidates):
            progressed = False
            for comp in comp_order:
                bucket = by_comp[comp]
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
                    progressed = True
            if not progressed:
                break
            idx += 1

        picked: list[dict[str, Any]] = []
        cap = max_per_doc
        while len(picked) < target:
            added_this_round = False
            for row in interleaved:
                if row in picked:
                    continue
                doc_id = row["expected_document_ids"][0]
                if doc_used[doc_id] < cap:
                    picked.append(row)
                    doc_used[doc_id] += 1
                    added_this_round = True
                    if len(picked) >= target:
                        break
            if not added_this_round:
                cap += 1
                if cap > 10:
                    raise RuntimeError(f"계층 {stratum} 목표 수량({target}) 추출 실패")

        for row in picked:
            selected_rows.append((stratum, row))

    selected_rows.sort(key=lambda pair: int(pair[1]["question_id"]))
    selected_ids = [int(row["question_id"]) for _, row in selected_rows]

    # 최종 격리 누수 검증 (보정·테스트 그룹과의 완전 분리 보장)
    isolated.assert_no_leakage(train_ids=[], dev_ids=selected_ids)

    meta_list: list[dict[str, Any]] = []
    for stratum, row in selected_rows:
        qid = int(row["question_id"])
        doc_id = row["expected_document_ids"][0]
        doc = all_docs[doc_id]
        diag = extract_doc_diagnostics(doc, row)
        meta_list.append(
            {
                "question_id": qid,
                "question": row["question"],
                "company": row["company"],
                "doc_type": row["doc_type"],
                "source_doc_id": int(row["source_doc_id"]),
                "expected_document_id": doc_id,
                "ambiguity_type": stratum,
                **diag,
            }
        )
    return selected_ids, meta_list


def main() -> None:
    """Dev 100 ID 및 진단 메타 JSON 파일을 생성하고 분포 요약을 출력한다."""
    parser = argparse.ArgumentParser(
        description="Train/Dev 풀 기반 개인 RAG Dev 100 문항 구축기"
    )
    parser.add_argument("--seed", type=int, default=42, help="추출 랜덤 시드")
    parser.add_argument(
        "--max-per-doc", type=int, default=2, help="문서당 최대 문항 수"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Dev 100 산출물 저장 디렉터리",
    )
    args = parser.parse_args()

    selected_ids, meta_list = sample_stratified_dev100(
        seed=args.seed, max_per_doc=args.max_per_doc
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids_path = args.out_dir / "dev100_ids.json"
    meta_path = args.out_dir / "dev100_meta.json"

    ids_path.write_text(
        json.dumps(selected_ids, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    meta_path.write_text(
        json.dumps(meta_list, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    strata_cnt = Counter(m["ambiguity_type"] for m in meta_list)
    comp_cnt = Counter(m["company"] for m in meta_list)
    table_cnt = sum(1 for m in meta_list if m["has_table"])
    unit_cnt = sum(1 for m in meta_list if m["doc_units"])
    print(f"Dev 100 생성 완료: {ids_path}")
    print("계층별 분포:", dict(strata_cnt))
    print("기업별 분포:", dict(comp_cnt))
    print(f"표 포함 문항: {table_cnt}/100 | 단위 표기 포함 문항: {unit_cnt}/100")
    print(f"고유 기대 문서 수: {len({m['expected_document_id'] for m in meta_list})}")


if __name__ == "__main__":
    main()
