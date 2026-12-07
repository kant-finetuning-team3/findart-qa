"""SFT 2A단계(v2): Train_7903을 회사별 연결 성분 단위로 Pre-Train / Pre-Dev로 나누고 P0 채굴 후보(600+200)를 층화 추출한다.

사용(findart-qa 루트에서):
  <venv>/python experimentals/kokoball-eval/sft-data-prep/select_p0_mining_pool.py --tokenizer <tokenizer.json>

원칙:
- SoC: answer-key.json을 읽지 않는다. reference_answers는 Train_7903 내부 불일치 점수 계산에만 쓰고 저장하지 않는다.
- ponytail: ID·구간·태그·해시·통계만 저장하고 원문·질문·답변 텍스트는 저장하지 않는다.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PREPARED = REPO / "data" / "prepared"
TRAIN_IDS_PATH = HERE / "train_pool_ids.json"
V1_PATH = REPO / "configs" / "sft-baseline" / "v1.json"
OUT = HERE / "p0_mining_manifest.json"

NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
WEAK_ORDER = ("calc_num", "calc_num", "unit", "omission", "calc_num", "table_acc", "limit")
BUCKETS = ("<=2k", "2k-4k", ">4k")
ANNUAL_BUCKET_RATE = {"<=2k": 0.36, "2k-4k": 0.52, ">4k": 0.20}
NON_TABLE_RATE = 0.11
MINOR_COMPANIES = ("두나무", "기아", "HMM")

OMISSION_RE = re.compile(
    r"모두|각각|항목별|목록|구분하여|구분해|정리하|나열|세부\s*내용|비교하여|두\s*가지|세\s*가지|모든|전부|각\s*(?:부문|사업|연도|항목)|(?:무엇이며|얼마이며|어떻게\s*되며).*(?:무엇|얼마|어떻게)|차이|증감|영업이익|배당금"
)
CALC_NUM_RE = re.compile(
    r"얼마|몇\s*(?:원|명|주|건|개|회|배|%|퍼센트)|비중|합계|총액|총\s*금액|매출액|당기순이익|지분율|배당률|%p"
)
TABLE_ACC_RE = re.compile(
    r"연결|별도|기말|전기|당기|계정|부문|자회사|종속|지분|재무상태표|손익계산서|현금흐름표|차입금|주요\s*주주|임원.*보수|투자실적"
)
UNIT_RE = re.compile(r"단위|백만원|천원|억원|조원|달러|USD|KRW|%|퍼센트|몇\s*원|얼마.*원|원\s*단위")
LIMIT_RE = re.compile(
    r"알\s*수\s*있|확인할\s*수|명시되어|기재되어|포함되어|언급되어|여부|가능한가|가능한지|제시되어|근거로|판단할\s*수|추정|전망|옵션|예외|한계|없는지"
)


# ---- 순수 함수 (파일·모델 접근 없음) ----
def format_qwen3_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def norm_question(question: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w가-힣]+", " ", question.lower())).strip()


def length_bucket(tokens: int) -> str:
    if tokens <= 2048:
        return "<=2k"
    if tokens <= 4096:
        return "2k-4k"
    return ">4k"


def has_table(context: str) -> bool:
    return ("|---" in context) or ("| ---" in context) or ("|:" in context)


def weakness_tags(question: str, context: str) -> tuple[str, ...]:
    tags = []
    if OMISSION_RE.search(question):
        tags.append("omission")
    if CALC_NUM_RE.search(question):
        tags.append("calc_num")
    if has_table(context) and TABLE_ACC_RE.search(question):
        tags.append("table_acc")
    if UNIT_RE.search(question):
        tags.append("unit")
    if LIMIT_RE.search(question):
        tags.append("limit")
    return tuple(tags)


def disagreement_score(ref_answers: list[dict]) -> float:
    sets = [set(NUM_RE.findall(a["answer"])) for a in ref_answers if a.get("answer")]
    if len(sets) < 2:
        return 0.0
    union = set().union(*sets)
    if not union:
        lens = [len(a["answer"]) for a in ref_answers if a.get("answer")]
        return (max(lens) - min(lens)) / max(max(lens), 1)
    return 1.0 - (len(set.intersection(*sets)) / len(union))


def split_connected_components(rows: list[dict], dev_ratio: float = 0.28, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """(source_doc_id, document_id, norm_question) 연결 성분 단위로 회사별 층화 분리한다."""
    parent: dict[tuple, tuple] = {}

    def find(x: tuple) -> tuple:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple, b: tuple) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for r in rows:
        s_node = ("s", r["source_doc_id"])
        union(s_node, ("q", r["norm_question"]))
        for d in r["expected_document_ids"]:
            union(s_node, ("d", d))

    comps: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        comps[find(("s", r["source_doc_id"]))].append(r)

    by_company: dict[str, list[list[dict]]] = defaultdict(list)
    for k in sorted(comps, key=str):
        comp = comps[k]
        dom_comp = Counter(r["company"] for r in comp).most_common(1)[0][0]
        by_company[dom_comp].append(comp)

    rng = Random(seed)
    dev_rows, train_rows = [], []
    for comp_name in sorted(by_company):
        c_list = sorted(by_company[comp_name], key=len, reverse=True)
        if len(c_list) == 1:
            train_rows.extend(c_list[0])
            continue
        # 가장 큰 성분은 Train으로 두고, 나머지 성분 중 최소 1개를 Dev에 배정해 전 회사 양측 존재 보장
        biggest, rest = c_list[0], c_list[1:]
        rng.shuffle(rest)
        target_dev = max(1, int(round(sum(len(c) for c in c_list) * dev_ratio)))
        comp_dev, comp_train = [], [biggest]
        cur_dev = 0
        for c in rest:
            if cur_dev == 0 or cur_dev + len(c) <= target_dev + 5:
                comp_dev.append(c)
                cur_dev += len(c)
            else:
                comp_train.append(c)
        for c in comp_dev:
            dev_rows.extend(c)
        for c in comp_train:
            train_rows.extend(c)

    tr_d = {d for r in train_rows for d in r["expected_document_ids"]}
    dv_d = {d for r in dev_rows for d in r["expected_document_ids"]}
    tr_s = {r["source_doc_id"] for r in train_rows}
    dv_s = {r["source_doc_id"] for r in dev_rows}
    tr_q = {r["norm_question"] for r in train_rows}
    dv_q = {r["norm_question"] for r in dev_rows}
    assert tr_d.isdisjoint(dv_d), "Pre-Train / Pre-Dev document_id 겹침"
    assert tr_s.isdisjoint(dv_s), "Pre-Train / Pre-Dev source_doc_id 겹침"
    assert tr_q.isdisjoint(dv_q), "Pre-Train / Pre-Dev norm_question 겹침"

    tr_c, dv_c = {r["company"] for r in train_rows}, {r["company"] for r in dev_rows}
    for comp_name, c_list in by_company.items():
        if len(c_list) >= 2:
            assert comp_name in tr_c and comp_name in dv_c, f"회사 {comp_name} 양쪽 분할 실패"
    return train_rows, dev_rows


def _pick_one(
    pool: list[dict],
    picked_ids: set[int],
    used_docs: Counter,
    used_sdocs: Counter,
    used_comps: Counter,
    company_cap: int,
    sdoc_cap: int,
    doc_cap_other: int,
    doc_cap_annual: int,
    relax_level: int = 0,
) -> dict | None:
    for cand in pool:
        qid = cand["question_id"]
        if qid in picked_ids:
            continue
        did = cand["expected_document_ids"][0]
        sdoc = cand["source_doc_id"]
        comp = cand["company"]
        d_cap = (doc_cap_annual if cand["doc_type"] == "사업보고서" else doc_cap_other) + (1 if relax_level >= 2 else 0) + (2 if relax_level >= 4 else 0)
        s_cap = sdoc_cap + (1 if relax_level >= 1 else 0) + (2 if relax_level >= 4 else 0)
        c_cap = company_cap + (5 if relax_level >= 3 else 0) + (10 if relax_level >= 4 else 0)
        if used_docs[did] < d_cap and used_sdocs[sdoc] < s_cap and used_comps[comp] < c_cap:
            return cand
    return None


def stratified_pick(
    rows: list[dict],
    target_n: int,
    hard_ratio: float = 0.75,
    seed: int = 42,
) -> tuple[list[dict], dict[str, int]]:
    """버킷(1:1:1)·비표(12%)·사업보고서·소수회사·5대약점·회사/지문/원천공시 상한을 반영해 통합 층화 추출한다."""
    rng = Random(seed)
    company_cap = max(int(round(target_n * 0.17)), 12)
    sdoc_cap, doc_cap_other, doc_cap_annual = 2, 2, 3

    used_docs, used_sdocs, used_comps = Counter(), Counter(), Counter()
    picked: list[dict] = []
    picked_ids: set[int] = set()
    relaxations = Counter()

    base = target_n // len(BUCKETS)
    quotas = {b: base + (1 if i < target_n % len(BUCKETS) else 0) for i, b in enumerate(BUCKETS)}

    def hard_rank(r: dict) -> tuple:
        t = set(r["tags"])
        return (
            int("unit" in t or "calc_num" in t),
            int(len(t) >= 2),
            int(r["has_table"]),
            int("omission" in t),
            round(r["disagree"], 3),
            rng.random(),
        )

    def norm_rank(r: dict) -> tuple:
        return (int(r["has_table"]), round(1.0 - r["disagree"], 3), rng.random())

    # 1) 소수 회사(두나무/기아/HMM) 존재 시 각 회사 최소 쿼터 시딩 (pre_dev/pre_train 균등 분산)
    avail_comps = {r["company"] for r in rows}
    minor_min = max(4, int(round(target_n * 0.02)))
    b_counts = Counter()
    for mc in MINOR_COMPANIES:
        if mc not in avail_comps:
            continue
        mc_cands = sorted(
            [r for r in rows if r["company"] == mc],
            key=lambda r: (int(bool(r["tags"])), hard_rank(r)),
            reverse=True,
        )
        for cand in mc_cands:
            if used_comps[mc] >= minor_min:
                break
            b = cand["bucket"]
            if b_counts[b] >= quotas[b]:
                continue
            pick = _pick_one([cand], picked_ids, used_docs, used_sdocs, used_comps, company_cap, sdoc_cap, doc_cap_other, doc_cap_annual, 0)
            if pick:
                picked.append(pick)
                picked_ids.add(pick["question_id"])
                used_docs[pick["expected_document_ids"][0]] += 1
                used_sdocs[pick["source_doc_id"]] += 1
                used_comps[mc] += 1
                b_counts[b] += 1

    # 2) 버킷별 명시적 쿼터(비표 12% + 사업보고서 목표 + Hard 75% / Normal 25%)
    for b in BUCKETS:
        b_cands = [r for r in rows if r["bucket"] == b and r["question_id"] not in picked_ids]
        b_picked = [r for r in picked if r["bucket"] == b]
        need = quotas[b] - len(b_picked)
        if need <= 0:
            continue

        non_tbl_target = max(int(round(quotas[b] * NON_TABLE_RATE)) - sum(not r["has_table"] for r in b_picked), 0)
        annual_target = max(int(round(quotas[b] * ANNUAL_BUCKET_RATE[b])) - sum(r["doc_type"] == "사업보고서" for r in b_picked), 0)
        hard_target = max(int(round(quotas[b] * hard_ratio)) - sum(bool(r["tags"]) for r in b_picked), 0)

        def add_cand(cand: dict, relax: int = 0) -> bool:
            nonlocal non_tbl_target, annual_target, hard_target
            picked.append(cand)
            picked_ids.add(cand["question_id"])
            b_picked.append(cand)
            used_docs[cand["expected_document_ids"][0]] += 1
            used_sdocs[cand["source_doc_id"]] += 1
            used_comps[cand["company"]] += 1
            if not cand["has_table"] and non_tbl_target > 0:
                non_tbl_target -= 1
            if cand["doc_type"] == "사업보고서" and annual_target > 0:
                annual_target -= 1
            if cand["tags"] and hard_target > 0:
                hard_target -= 1
            if relax > 0:
                relaxations[f"relax_{relax}"] += 1
            return True

        # 2a) 비표(non-table) 우선 보장 (Hard 75% 비율 유지)
        nt_hard = sorted([r for r in b_cands if not r["has_table"] and r["tags"]], key=hard_rank, reverse=True)
        nt_norm = sorted([r for r in b_cands if not r["has_table"] and not r["tags"]], key=norm_rank, reverse=True)
        nt_seq = nt_hard[: max(1, int(round(non_tbl_target * hard_ratio)))] + nt_norm + nt_hard
        for cand in nt_seq:
            if non_tbl_target <= 0 or len(b_picked) >= quotas[b]:
                break
            pick = _pick_one([cand], picked_ids, used_docs, used_sdocs, used_comps, company_cap, sdoc_cap, doc_cap_other, doc_cap_annual, 0)
            if pick:
                add_cand(pick)

        # 2b) 사업보고서 우선 보장 (표 우선 + 5대 약점)
        ann_hard = sorted([r for r in b_cands if r["doc_type"] == "사업보고서" and r["has_table"] and r["tags"]], key=hard_rank, reverse=True)
        ann_norm = sorted([r for r in b_cands if r["doc_type"] == "사업보고서" and r["has_table"] and not r["tags"]], key=norm_rank, reverse=True)
        for cand in ann_hard + ann_norm:
            if annual_target <= 0 or len(b_picked) >= quotas[b]:
                break
            if not cand["tags"] and hard_target >= (quotas[b] - len(b_picked)):
                continue
            pick = _pick_one([cand], picked_ids, used_docs, used_sdocs, used_comps, company_cap, sdoc_cap, doc_cap_other, doc_cap_annual, 0)
            if pick:
                add_cand(pick)

        # 2c) 잔여 Hard: 표 지문 우선으로 5대 약점 가중 라운드 로빈
        hard_tbl = sorted([r for r in b_cands if r["has_table"] and r["tags"]], key=hard_rank, reverse=True)
        by_tag = {t: [r for r in hard_tbl if t in r["tags"]] for t in set(WEAK_ORDER)}
        idx = 0
        while hard_target > 0 and len(b_picked) < quotas[b]:
            progressed = False
            for _ in range(len(WEAK_ORDER)):
                tag = WEAK_ORDER[idx % len(WEAK_ORDER)]
                idx += 1
                pick = _pick_one(by_tag[tag], picked_ids, used_docs, used_sdocs, used_comps, company_cap, sdoc_cap, doc_cap_other, doc_cap_annual, 0)
                if pick:
                    add_cand(pick)
                    progressed = True
                    break
            if not progressed:
                break

        # 2d) Normal + 잔여 슬롯 채우기 (표 지문 우선, 부족 시 비표/완화 허용)
        norm_tbl = sorted([r for r in b_cands if r["has_table"] and not r["tags"]], key=norm_rank, reverse=True)
        hard_rest = sorted([r for r in b_cands if not r["has_table"] and r["tags"]], key=hard_rank, reverse=True)
        norm_rest = sorted([r for r in b_cands if not r["has_table"] and not r["tags"]], key=norm_rank, reverse=True)
        fallback_pool = norm_tbl + hard_tbl + norm_rest + hard_rest
        for relax in (0, 1, 2, 3, 4):
            for cand in fallback_pool:
                if len(b_picked) >= quotas[b]:
                    break
                pick = _pick_one([cand], picked_ids, used_docs, used_sdocs, used_comps, company_cap, sdoc_cap, doc_cap_other, doc_cap_annual, relax)
                if pick:
                    add_cand(pick, relax)
            if len(b_picked) >= quotas[b]:
                break

        assert len(b_picked) == quotas[b], f"버킷 {b} 쿼터 미달: {len(b_picked)} < {quotas[b]}"

    return sorted(picked, key=lambda r: r["question_id"]), dict(relaxations)


def split_core_buffer(rows: list[dict], core_n: int, buf_n: int) -> tuple[list[dict], list[dict]]:
    """통합 추출된 풀을 (bucket, has_table, 사업보고서, tags유무, company) 순으로 층화 분배해 core/buffer 분포를 일치시킨다."""
    assert len(rows) == core_n + buf_n
    ordered = sorted(
        rows,
        key=lambda r: (
            BUCKETS.index(r["bucket"]),
            int(r["has_table"]),
            int(r["doc_type"] == "사업보고서"),
            int("calc_num" in r["tags"] or "unit" in r["tags"]),
            int("limit" in r["tags"]),
            int(bool(r["tags"])),
            r["company"],
            r["question_id"],
        ),
    )
    step = len(ordered) / buf_n
    buf_idx = {int(round(i * step)) for i in range(buf_n)}
    # 인덱스 충돌 보정 + 버킷별 정확 수량 보장
    while len(buf_idx) < buf_n:
        for k in range(len(ordered)):
            if k not in buf_idx:
                buf_idx.add(k)
                break
    core = [r for i, r in enumerate(ordered) if i not in buf_idx]
    buf = [r for i, r in enumerate(ordered) if i in buf_idx]
    assert len(core) == core_n and len(buf) == buf_n
    return sorted(core, key=lambda r: r["question_id"]), sorted(buf, key=lambda r: r["question_id"])


def summarize(rows: list[dict], relaxations: dict[str, int] | None = None) -> dict:
    n = len(rows)
    comp_dist = dict(Counter(r["company"] for r in rows).most_common())
    tag_counts = Counter(t for r in rows for t in r["tags"])
    return {
        "n": n,
        "unique_docs": len({r["expected_document_ids"][0] for r in rows}),
        "unique_source_docs": len({r["source_doc_id"] for r in rows}),
        "companies": len(comp_dist),
        "company_dist": comp_dist,
        "max_company_share": round(max(comp_dist.values()) / n, 3),
        "buckets": {b: sum(r["bucket"] == b for r in rows) for b in BUCKETS},
        "max_tokens": max(r["tokens"] for r in rows),
        "table_ratio": round(sum(r["has_table"] for r in rows) / n, 3),
        "non_table_count": sum(not r["has_table"] for r in rows),
        "annual_report_ratio": round(sum(r["doc_type"] == "사업보고서" for r in rows) / n, 3),
        "hard_tagged": sum(bool(r["tags"]) for r in rows),
        "tag_counts": dict(tag_counts),
        "relaxations": relaxations or {},
    }


def _self_check() -> None:
    sample = [
        {"question_id": 1, "source_doc_id": 10, "expected_document_ids": ["d1"], "bucket": "<=2k",
         "has_table": True, "doc_type": "사업보고서", "tags": ("omission",), "disagree": 0.8, "company": "A",
         "norm_question": norm_question("매출은 얼마인가?")},
        {"question_id": 2, "source_doc_id": 20, "expected_document_ids": ["d2"], "bucket": "2k-4k",
         "has_table": True, "doc_type": "사업보고서", "tags": ("calc_num",), "disagree": 0.6, "company": "A",
         "norm_question": norm_question("매출은 얼마인가?")},  # 같은 norm_question -> 같은 성분!
        {"question_id": 3, "source_doc_id": 30, "expected_document_ids": ["d3"], "bucket": ">4k",
         "has_table": False, "doc_type": "투자설명서", "tags": (), "disagree": 0.1, "company": "A",
         "norm_question": norm_question("비표 질문은?")},
        {"question_id": 4, "source_doc_id": 40, "expected_document_ids": ["d4"], "bucket": "<=2k",
         "has_table": True, "doc_type": "사업보고서", "tags": ("unit",), "disagree": 0.7, "company": "B",
         "norm_question": norm_question("B사 질문 1?")},
        {"question_id": 5, "source_doc_id": 50, "expected_document_ids": ["d5"], "bucket": "2k-4k",
         "has_table": True, "doc_type": "사업보고서", "tags": ("limit",), "disagree": 0.5, "company": "B",
         "norm_question": norm_question("B사 질문 2?")},
    ]
    tr, dv = split_connected_components(sample, dev_ratio=0.35, seed=1)
    assert {r["source_doc_id"] for r in tr}.isdisjoint({r["source_doc_id"] for r in dv})
    assert {r["norm_question"] for r in tr}.isdisjoint({r["norm_question"] for r in dv})
    # 1번과 2번은 서로 다른 sdoc/did지만 norm_question이 같으므로 반드시 한쪽 풀에 함께 있어야 함
    assert sum(r["question_id"] in (1, 2) for r in tr) in (0, 2)
    assert "A" in {r["company"] for r in tr} and "A" in {r["company"] for r in dv}
    assert "B" in {r["company"] for r in tr} and "B" in {r["company"] for r in dv}
    p = format_qwen3_prompt("sys", "usr")
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n" in p


# ---- 입출력 ----
def main() -> None:
    _self_check()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    args = ap.parse_args()
    assert not OUT.exists(), f"{OUT.name} 이미 있음 (기존 파일 삭제 후 실행하세요)"

    tk = Tokenizer.from_file(str(args.tokenizer))
    v1_prompt = json.loads(V1_PATH.read_text(encoding="utf-8"))["prompt"]
    docs = {d["document_id"]: d["text"] for d in map(json.loads, (PREPARED / "rag_documents.jsonl").read_text(encoding="utf-8").splitlines())}
    allowed_ids = set(json.loads(TRAIN_IDS_PATH.read_text(encoding="utf-8")))

    rows = []
    with (PREPARED / "qa_train_dev_candidates.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["question_id"] not in allowed_ids:
                continue
            ctx = docs[r["expected_document_ids"][0]]
            user = v1_prompt["user_template"].format(company=r["company"], doc_type=r["doc_type"], context=ctx, question=r["question"])
            n_tok = len(tk.encode(format_qwen3_prompt(v1_prompt["system_prompt"], user), add_special_tokens=False).ids)
            assert n_tok <= 8192, f"8192 토큰 초과: {r['question_id']} ({n_tok})"
            rows.append({
                "question_id": r["question_id"],
                "expected_document_ids": r["expected_document_ids"],
                "source_doc_id": r["source_doc_id"],
                "company": r["company"],
                "doc_type": r["doc_type"],
                "norm_question": norm_question(r["question"]),
                "tokens": n_tok,
                "bucket": length_bucket(n_tok),
                "has_table": has_table(ctx),
                "tags": weakness_tags(r["question"], ctx),
                "disagree": disagreement_score(r["reference_answers"]),
            })

    pre_train, pre_dev = split_connected_components(rows, dev_ratio=0.28, seed=42)
    tr_all, tr_relax = stratified_pick(pre_train, 590, hard_ratio=0.75, seed=42)
    dv_all, dv_relax = stratified_pick(pre_dev, 210, hard_ratio=0.75, seed=42)
    tr_core, tr_buf = split_core_buffer(tr_all, 440, 150)
    dv_core, dv_buf = split_core_buffer(dv_all, 160, 50)

    payload = {
        "purpose": "Stratified P0 error mining pool v2 (600 core + 200 buffer) from clean Train_7903",
        "splits": {
            "pre_train_total": len(pre_train),
            "pre_dev_total": len(pre_dev),
            "pre_train_core_ids": [r["question_id"] for r in tr_core],
            "pre_dev_core_ids": [r["question_id"] for r in dv_core],
            "pre_train_buffer_ids": [r["question_id"] for r in tr_buf],
            "pre_dev_buffer_ids": [r["question_id"] for r in dv_buf],
        },
        "summary": {
            "pre_train_core": summarize(tr_core, tr_relax),
            "pre_dev_core": summarize(dv_core, dv_relax),
            "pre_train_buffer": summarize(tr_buf, tr_relax),
            "pre_dev_buffer": summarize(dv_buf, dv_relax),
        },
        "train_pool_sha256": sha256(TRAIN_IDS_PATH.read_bytes()).hexdigest(),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("OK:", json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
