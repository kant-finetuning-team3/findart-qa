"""SFT 1단계: 옵션 A 개인 Dev(120문항) 고정 및 순수 Train 가용 풀 분리·검증.

사용(findart-qa 루트에서):
  <venv>/python experimentals/kokoball-eval/sft-data-prep/prepare_sft_split.py

원칙:
- SoC: answer-key.json 및 reference_answers에 접근하지 않는다.
- ponytail: 기존 data/prepared/*.jsonl 및 docs 목록에서 ID·해시·통계만 생성하며 원문은 저장하지 않는다.
- 2일차 교안: 결함 주입(fault injection)으로 겹침 검사 함수가 실제로 실패를 잡는지 먼저 검증한다.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PREPARED = REPO / "data" / "prepared"
EVAL_SETS = REPO / "configs" / "evaluation" / "v1" / "sets"
LOCAL_DOCS = REPO.parent / "docs"

DEV_OUT = HERE / "dev_120_ids.json"
TRAIN_OUT = HERE / "train_pool_ids.json"
INFO_OUT = HERE / "dataset_info.json"


# ---- 순수 함수 (파일·모델·정답 접근 없음) ----
def norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_clean_train_pool(
    td_rows: list[dict],
    banned_qids: set[int],
    banned_docs: set[str],
) -> tuple[list[dict], set[str], set[int]]:
    """금지 문항이 사용하는 지문(document_id)과 원천 공시(source_doc_id)까지 모두 제외한다."""
    expanded_docs = set(banned_docs) | {
        doc_id
        for row in td_rows
        if row["question_id"] in banned_qids
        for doc_id in row["expected_document_ids"]
    }
    expanded_src = {
        row["source_doc_id"]
        for row in td_rows
        if row["question_id"] in banned_qids or (set(row["expected_document_ids"]) & expanded_docs)
    }
    pool = [
        row for row in td_rows
        if row["source_doc_id"] not in expanded_src
        and not (set(row["expected_document_ids"]) & expanded_docs)
    ]
    return pool, expanded_docs, expanded_src


def check_split_overlap(
    train_rows: list[dict],
    dev_rows: list[dict],
    test_rows: list[dict],
    cal_ids: set[int],
    sft_test_ids: set[int],
) -> dict:
    """Train / Dev / Test 분할 간 ID·지문·원천문서·정규화 질문 겹침이 0인지 검증한다."""
    tr_q = {r["question_id"] for r in train_rows}
    dv_q = {r["question_id"] for r in dev_rows}
    te_q = {r["question_id"] for r in test_rows}
    assert len(tr_q) == len(train_rows) and len(dv_q) == len(dev_rows) and len(te_q) == len(test_rows), "중복 question_id"
    assert tr_q.isdisjoint(dv_q), f"Train-Dev question_id 겹침: {tr_q & dv_q}"
    assert tr_q.isdisjoint(te_q), f"Train-Test question_id 겹침: {tr_q & te_q}"
    assert dv_q.isdisjoint(te_q), f"Dev-Test question_id 겹침: {dv_q & te_q}"
    assert tr_q.isdisjoint(cal_ids), f"Train-Calibration question_id 겹침: {tr_q & cal_ids}"
    assert sft_test_ids <= te_q and tr_q.isdisjoint(sft_test_ids), "sft-test-200 분리 위반"

    tr_d = {d for r in train_rows for d in r["expected_document_ids"]}
    dv_d = {d for r in dev_rows for d in r["expected_document_ids"]}
    te_d = {d for r in test_rows for d in r["expected_document_ids"]}
    assert tr_d.isdisjoint(dv_d), f"Train-Dev document_id 겹침: {len(tr_d & dv_d)}"
    assert tr_d.isdisjoint(te_d), f"Train-Test document_id 겹침: {len(tr_d & te_d)}"
    assert dv_d.isdisjoint(te_d), f"Dev-Test document_id 겹침: {len(dv_d & te_d)}"

    tr_s = {r["source_doc_id"] for r in train_rows}
    dv_s = {r["source_doc_id"] for r in dev_rows}
    te_s = {r["source_doc_id"] for r in test_rows}
    assert tr_s.isdisjoint(dv_s), f"Train-Dev source_doc_id 겹침: {tr_s & dv_s}"
    assert tr_s.isdisjoint(te_s), f"Train-Test source_doc_id 겹침: {tr_s & te_s}"
    assert dv_s.isdisjoint(te_s), f"Dev-Test source_doc_id 겹침: {dv_s & te_s}"

    tr_nq = {norm_question(r["question"]) for r in train_rows}
    te_nq = {norm_question(r["question"]) for r in test_rows}
    assert tr_nq.isdisjoint(te_nq), f"Train-Test 정규화 질문 겹침: {len(tr_nq & te_nq)}"

    return {
        "train_questions": len(train_rows),
        "train_documents": len(tr_d),
        "train_source_docs": len(tr_s),
        "dev_questions": len(dev_rows),
        "dev_documents": len(dv_d),
        "dev_source_docs": len(dv_s),
        "test_questions": len(test_rows),
        "test_documents": len(te_d),
        "overlap_all_zero": True,
    }


def _fault_injection_self_check() -> None:
    """교안 2일차 결함 주입: 겹침 검사가 3종 결함을 실제로 거부하는지 확인한다."""
    tr = [{"question_id": 1, "expected_document_ids": ["d1"], "source_doc_id": 10, "question": "Q1"}]
    dv = [{"question_id": 2, "expected_document_ids": ["d2"], "source_doc_id": 20, "question": "Q2"}]
    te = [{"question_id": 3, "expected_document_ids": ["d3"], "source_doc_id": 30, "question": "Q3"}]
    assert check_split_overlap(tr, dv, te, {99}, {3})["overlap_all_zero"] is True

    faults = [
        ("중복 ID", tr + [{"question_id": 1, "expected_document_ids": ["d4"], "source_doc_id": 40, "question": "Q4"}], dv, te),
        ("지문 공유", tr + [{"question_id": 4, "expected_document_ids": ["d2"], "source_doc_id": 40, "question": "Q4"}], dv, te),
        ("원천 공시 공유", tr + [{"question_id": 4, "expected_document_ids": ["d4"], "source_doc_id": 20, "question": "Q4"}], dv, te),
        ("Test 질문 혼입", tr + [{"question_id": 3, "expected_document_ids": ["d4"], "source_doc_id": 40, "question": "Q4"}], dv, te),
    ]
    for label, f_tr, f_dv, f_te in faults:
        try:
            check_split_overlap(f_tr, f_dv, f_te, {99}, {3})
            raise RuntimeError(f"결함 주입 미탐지: {label}")
        except AssertionError:
            pass


# ---- 입출력 ----
def read_jsonl_meta(path: Path) -> list[dict]:
    """정답(reference_answers)은 읽지 않고 분할·검증 메타데이터만 적재한다."""
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({
                "question_id": r["question_id"],
                "question": r["question"],
                "expected_document_ids": r["expected_document_ids"],
                "source_doc_id": r["source_doc_id"],
                "doc_type": r["doc_type"],
            })
    return rows


def ids_of(path: Path) -> list[int]:
    val = json.loads(path.read_text(encoding="utf-8"))
    return val["question_ids"] if isinstance(val, dict) else val


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    _fault_injection_self_check()
    for out in (DEV_OUT, TRAIN_OUT, INFO_OUT):
        assert not out.exists(), f"{out.name} 이미 있음 (기록 불변 원칙)"

    td_path = PREPARED / "qa_train_dev_candidates.jsonl"
    te_path = PREPARED / "qa_test_candidates.jsonl"
    td_rows = read_jsonl_meta(td_path)
    te_rows = read_jsonl_meta(te_path)
    td_map = {r["question_id"]: r for r in td_rows}

    dev_ids = sorted(
        set(ids_of(LOCAL_DOCS / "개발문항-40-목록.json"))
        | set(ids_of(LOCAL_DOCS / "개발문항-2세트-목록.json"))
        | set(ids_of(LOCAL_DOCS / "개발문항-3세트-목록.json"))
    )
    assert len(dev_ids) == 120, f"예상 Dev 120 != {len(dev_ids)}"
    dev_rows = [td_map[qid] for qid in dev_ids]

    cal_ids = set(ids_of(EVAL_SETS / "calibration.json"))
    sft_test_ids = set(ids_of(EVAL_SETS / "sft-test-200.json"))
    excl = json.loads((LOCAL_DOCS / "sft_exclude.json").read_text(encoding="utf-8"))
    banned_qids = set(dev_ids) | cal_ids | set(excl["question_ids"])

    train_rows, expanded_docs, expanded_src = build_clean_train_pool(td_rows, banned_qids, set(excl["document_ids"]))
    train_ids = sorted(r["question_id"] for r in train_rows)
    summary = check_split_overlap(train_rows, dev_rows, te_rows, cal_ids, sft_test_ids)

    DEV_OUT.write_text(json.dumps(dev_ids, indent=2) + "\n", encoding="utf-8")
    TRAIN_OUT.write_text(json.dumps(train_ids, indent=2) + "\n", encoding="utf-8")

    info = {
        "purpose": "Option A personal Dev (120) and clean Train pool split for SFT",
        "fault_injection_check": "passed",
        "inputs_sha256": {
            "qa_train_dev_candidates.jsonl": file_sha256(td_path),
            "qa_test_candidates.jsonl": file_sha256(te_path),
            "sft-test-200.json": file_sha256(EVAL_SETS / "sft-test-200.json"),
        },
        "outputs_sha256": {
            DEV_OUT.name: file_sha256(DEV_OUT),
            TRAIN_OUT.name: file_sha256(TRAIN_OUT),
        },
        "banned_document_count": len(expanded_docs),
        "banned_source_doc_count": len(expanded_src),
        "summary": summary,
        "train_doc_types_top6": dict(Counter(r["doc_type"] for r in train_rows).most_common(6)),
        "dev_doc_types_top6": dict(Counter(r["doc_type"] for r in dev_rows).most_common(6)),
    }
    INFO_OUT.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OK: Dev {summary['dev_questions']}건({summary['dev_documents']}지문) / Train {summary['train_questions']}건({summary['train_documents']}지문) / overlap_all_zero={summary['overlap_all_zero']}")


if __name__ == "__main__":
    main()
